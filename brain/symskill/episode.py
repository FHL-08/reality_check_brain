"""One demonstration type for sim and real, and its storage format — the perception contract.

PERCEPTION CONTRACT (the `.tracks.npz` file)
--------------------------------------------
Object pose estimates NEVER live in the episode file. They live in a sibling file
`<root>/<episode_id>.tracks.npz` with keys `<instance_name>/{mesh_id,pos,quat_xyzw,cov,valid}`:

- frame: robot base frame (UR base_link, z up; see brain/symskill/cell.py) for pos and the
  covariance translation block; orientation quat_xyzw rotates the object body frame (the mesh
  frame of `mesh_id` as loaded by cell.mesh_path) into the base frame.
- units: metres, radians.
- cov: (T, 6, 6) covariance of the pose error [dp, dtheta] where dp is the translation error
  in the base frame (m) and dtheta the rotation-vector error in the base frame (rad), as a
  left perturbation of the estimated orientation: R_true = exp(dtheta^) R_est.
- valid: (T,) bool; frames without an estimate carry valid=False and undefined pose values.
- mesh_id: key into brain.symskill.cell.mesh_path — the physical model this track is of
  (e.g. "bolt_m16x50", "nut_m30", "fixture"). No symbolic labels anywhere: the mesh id IS the
  identity of the object class.

Writers: Track A's offline multi-view FoundationPose smoother writes `<episode_id>.tracks.npz`
next to real episodes; sim ground truth is written through the same `write_tracks` with
cov = zeros (a noiseless estimate). `load_episode` merges the tracks file when it exists;
episodes without one simply have objects == {} — downstream code never branches on source.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "symskill.episode/1"


@dataclass(frozen=True)
class ObjectTrack:
    """Per-frame object pose estimate + uncertainty, robot base frame."""

    mesh_id: str  # key into cell.mesh_path (the physical model this track is of)
    pos: np.ndarray  # (T,3) m
    quat_xyzw: np.ndarray  # (T,4)
    cov: np.ndarray  # (T,6,6) covariance of [dp (base frame, m), dtheta (rotvec, base frame, left perturbation, rad)]
    valid: np.ndarray  # (T,) bool, frames where an estimate exists


@dataclass(frozen=True)
class Episode:
    episode_id: str
    source: str  # provenance only; code must never branch on it
    task_id: str
    fps: float
    q: np.ndarray  # (T,6) rad, measured
    qdot: np.ndarray  # (T,6) rad/s, measured
    gripper_cmd: np.ndarray  # (T,) commanded, 0 closed..1 open
    gripper_open: np.ndarray  # (T,) measured opening, 0 closed..1 open
    objects: dict[str, ObjectTrack] = field(default_factory=dict)  # instance name -> track
    contacts: np.ndarray | None = None  # sim-only analysis record: structured array (t:int32, a:U32, b:U32)
    meta: dict = field(default_factory=dict)  # JSON-serialisable

    _tcp_cache: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        """(pos(T,3), quat_xyzw(T,4)) from q via kinematics.tcp_poses — same function for every source."""
        if self._tcp_cache is None:
            from brain.symskill.kinematics import tcp_poses  # noqa: PLC0415

            object.__setattr__(self, "_tcp_cache", tcp_poses(self.q))
        return self._tcp_cache  # type: ignore[return-value]

    @property
    def T(self) -> int:
        return int(self.q.shape[0])


def episode_path(root: Path | str, episode_id: str) -> Path:
    return Path(root) / f"{episode_id}.npz"


def tracks_path(root: Path | str, episode_id: str) -> Path:
    return Path(root) / f"{episode_id}.tracks.npz"


def save_episode(ep: Episode, root: Path | str) -> Path:
    """Write `<root>/<episode_id>.npz` (everything except objects) and, when the episode has
    object tracks, the sibling `.tracks.npz` through write_tracks."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = episode_path(root, ep.episode_id)
    np.savez_compressed(
        path,
        schema=np.array(SCHEMA),
        episode_id=np.array(ep.episode_id),
        source=np.array(ep.source),
        task_id=np.array(ep.task_id),
        fps=np.array(ep.fps, dtype=np.float64),
        q=np.asarray(ep.q, dtype=np.float64),
        qdot=np.asarray(ep.qdot, dtype=np.float64),
        gripper_cmd=np.asarray(ep.gripper_cmd, dtype=np.float64),
        gripper_open=np.asarray(ep.gripper_open, dtype=np.float64),
        has_contacts=np.array(ep.contacts is not None),
        contacts=np.asarray(ep.contacts) if ep.contacts is not None else np.zeros(0),
        meta=np.array(json.dumps(ep.meta)),
    )
    if ep.objects:
        write_tracks(root, ep.episode_id, ep.objects)
    return path


def write_tracks(root: Path | str, episode_id: str, objects: dict[str, ObjectTrack]) -> Path:
    """Write the perception-contract file `<root>/<episode_id>.tracks.npz`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = tracks_path(root, episode_id)
    arrays: dict[str, np.ndarray] = {}
    for name, tr in objects.items():
        arrays[f"{name}/mesh_id"] = np.array(tr.mesh_id)
        arrays[f"{name}/pos"] = np.asarray(tr.pos, dtype=np.float64)
        arrays[f"{name}/quat_xyzw"] = np.asarray(tr.quat_xyzw, dtype=np.float64)
        arrays[f"{name}/cov"] = np.asarray(tr.cov, dtype=np.float64)
        arrays[f"{name}/valid"] = np.asarray(tr.valid, dtype=bool)
    np.savez_compressed(path, **arrays)
    return path


def load_tracks(path: Path) -> dict[str, ObjectTrack]:
    data = np.load(path, allow_pickle=False)
    out: dict[str, ObjectTrack] = {}
    names = sorted({k.split("/", 1)[0] for k in data.files})
    for name in names:
        out[name] = ObjectTrack(
            mesh_id=str(data[f"{name}/mesh_id"]),
            pos=data[f"{name}/pos"],
            quat_xyzw=data[f"{name}/quat_xyzw"],
            cov=data[f"{name}/cov"],
            valid=data[f"{name}/valid"].astype(bool),
        )
    return out


def load_episode(path: Path | str) -> Episode:
    """Load an episode, merging the sibling `.tracks.npz` when it exists."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    schema = str(data["schema"])
    if schema != SCHEMA:
        raise ValueError(f"{path}: unsupported schema {schema!r}")
    tp = path.with_suffix(".tracks.npz")
    objects = load_tracks(tp) if tp.is_file() else {}
    contacts = data["contacts"] if bool(data["has_contacts"]) else None
    return Episode(
        episode_id=str(data["episode_id"]),
        source=str(data["source"]),
        task_id=str(data["task_id"]),
        fps=float(data["fps"]),
        q=data["q"],
        qdot=data["qdot"],
        gripper_cmd=data["gripper_cmd"],
        gripper_open=data["gripper_open"],
        objects=objects,
        contacts=contacts,
        meta=json.loads(str(data["meta"])),
    )


def iter_episodes(root: Path | str):
    """Yield every episode under root (files ending in .npz but not .tracks.npz)."""
    root = Path(root)
    for p in sorted(root.glob("*.npz")):
        if p.name.endswith(".tracks.npz"):
            continue
        yield load_episode(p)
