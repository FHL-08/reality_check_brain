"""Runtime belief through the perception contract, and its abstract (symbolic) state.

The runtime consumes the field layout of Track A's scene contract
(brain/perception/scene_contract.py: SceneObject{id, type_id, pose, pose_covariance,
class_distribution, symmetry_modes}, TablePlane{normal, offset, covariance}) and nothing else.
`Scene`, `SceneObject` and `TablePlane` below carry exactly those fields so the sim stand-in and
Track A's ViabilityScene are interchangeable: code here only reads those attributes.

SIM STAND-IN (stated plainly): `sim_scene` fills the contract from the simulator's true object
poses (part bodies, fixture mocap) and a one-hot class distribution. The covariance is not zero:
`perception_covariance()` publishes Track A's fitted joint perception covariance
(`brain/perception/joint_covariance.json`: 173 matched simulator objects, seed-split conformal
fit). This exercises planning and execution under the uncertainty Track F's world-model filter
will publish through the same contract; it does not perturb the mean or claim real perception.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from brain.symskill.invention import TABLE, class_model, inv
from brain.symskill.kinematics import mat_to_quat_xyzw
from brain.symskill.learn import RelRecord, classify_grasp, state_from_records
from brain.symskill.segmentation import support_poses
from brain.types import PoseSE3

FIXTURE = "fixture"


@lru_cache(maxsize=1)
def perception_covariance() -> np.ndarray:
    """Track A's measured/calibrated 6x6 pose-error covariance [dp, dtheta] (data, not tuning)."""
    p = Path(__file__).resolve().parents[1] / "perception" / "joint_covariance.json"
    v = json.loads(p.read_text())["variance"]
    return np.diag(np.asarray(v, dtype=np.float64))


@dataclass(frozen=True)
class SceneObject:
    id: str
    type_id: str
    pose: PoseSE3
    pose_covariance: np.ndarray
    class_distribution: dict
    symmetry_modes: dict
    pose_modes: tuple = ()
    existence_probability: float = 1.0


@dataclass(frozen=True)
class TablePlane:
    normal: np.ndarray
    offset: float  # plane: normal . x + offset = 0 (robot base frame)
    covariance: np.ndarray


@dataclass(frozen=True)
class Scene:
    objects: tuple
    table: TablePlane
    timestamps: dict
    cross_covariance: dict[tuple[str, str], np.ndarray] | None = None


def scene_cross_covariance(scene, first: str, second: str) -> np.ndarray | None:
    """Cross-covariance Cov(error_first, error_second), respecting stored key order."""
    cross = getattr(scene, "cross_covariance", None) or {}
    if (first, second) in cross:
        return np.asarray(cross[(first, second)], dtype=np.float64)
    if (second, first) in cross:
        return np.asarray(cross[(second, first)], dtype=np.float64).T
    return None


def sim_scene(env) -> Scene:
    """Sim stand-in for perception (see module docstring): true mean poses, measured covariance."""
    from rc_engine.cell import BASE_Z

    objs = []
    names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
    for name in names:
        pos, R = env.part_pose(name)
        mid = env._parts[name].part.part_id
        cm = class_model(mid)
        objs.append(
            SceneObject(
                name,
                mid,
                PoseSE3.from_matrix(_T(R, np.asarray(pos) - [0, 0, BASE_Z])),
                perception_covariance(),
                {mid: 1.0},
                {"family": cm.family, "axis": cm.axis.tolist(), "order": cm.order, "flip": cm.flip},
            )
        )
    fid = env.model.body("fixture").id
    Tf = _T(np.array(env.data.xmat[fid]).reshape(3, 3), np.array(env.data.xpos[fid]) - [0, 0, BASE_Z])
    from brain.symskill.real_tracks import fixture_prior

    _Tfix_prior, fixture_cov = fixture_prior()
    objs.append(
        SceneObject(FIXTURE, FIXTURE, PoseSE3.from_matrix(Tf), fixture_cov, {FIXTURE: 1.0}, {"family": "C1"})
    )
    from brain.symskill.cell import table_top_z_base

    table = TablePlane(np.array([0.0, 0.0, 1.0]), -table_top_z_base(), np.zeros((4, 4)))
    return Scene(tuple(objs), table, {"step": int(env.step_count)})


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def object_poses(scene) -> dict:
    """{id: (type_id, T_base_object 4x4, 6x6 covariance)} from any contract scene."""
    out = {}
    for o in scene.objects:
        T = o.pose.to_matrix() if hasattr(o.pose, "to_matrix") else np.asarray(o.pose)
        out[o.id] = (
            o.type_id,
            np.asarray(T, dtype=np.float64),
            np.asarray(o.pose_covariance, dtype=np.float64),
        )
    return out


def plane_height(scene) -> float:
    """Table height along base z from the contract plane n.x + offset = 0 (n ~ +z)."""
    n = np.asarray(scene.table.normal, dtype=np.float64)
    return float(-scene.table.offset / n[2])


def relation_records_scene(scene, skip: set) -> list[RelRecord]:
    poses = object_poses(scene)
    posed = {n: (mid, T[:3, 3], mat_to_quat_xyzw(T[:3, :3])) for n, (mid, T, _c) in poses.items()}
    out = []
    for name, (mid, T, cov) in poses.items():
        if name in skip or mid == FIXTURE:
            continue
        ref = support_poses(posed, name, table_plane=scene.table)
        cm = class_model(mid)
        if ref == TABLE:
            out.append(RelRecord("runtime", "runtime", 0, name, mid, cm.family, TABLE, TABLE, None, T, cov))
        else:
            rmid, Tr, rcov = poses[ref]
            out.append(RelRecord("runtime", "runtime", 0, name, mid, cm.family, ref, rmid, Tr, T, cov + rcov))
    return out


def held_object(scene, lib, T_tcp: np.ndarray) -> tuple[str | None, str | None]:
    """The part in the hand: the object whose pose in the TCP frame falls in an invented grasp
    mode (closest by likelihood). Called only while the gripper model reports holding."""
    best = (None, None)
    for name, (mid, T, cov) in object_poses(scene).items():
        if mid == FIXTURE:
            continue
        g = classify_grasp(lib.grasps, mid, inv(T_tcp) @ T, cov)
        if g is not None and (
            best[0] is None
            or np.linalg.norm(T[:3, 3] - T_tcp[:3, 3])
            < np.linalg.norm(object_poses(scene)[best[0]][1][:3, 3] - T_tcp[:3, 3])
        ):
            best = (name, g)
    return best


def abstract_state(scene, lib, holding: bool, T_tcp: np.ndarray):
    """(atoms, supports, held) of a contract scene: the same classification as learning."""
    held, grasp = held_object(scene, lib, T_tcp) if holding else (None, None)
    recs = relation_records_scene(scene, skip={held} if held else set())
    R0 = {k: v for k, v in lib.R0.items() if k[0] != "grasp"}
    atoms, sup = state_from_records(recs, lib.relations, R0, plane_height(scene), held=held, held_grasp=grasp)
    if holding and held is None:
        atoms = atoms - {("F0", ())}  # something blocks the fingers but no grasp mode explains it
    return atoms, sup, held
