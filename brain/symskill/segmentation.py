"""Gripper/contact event segmentation from proprioception alone (SymSkill arXiv:2510.01661 Sec V-A).

Splits each demonstration into premotion segments [t0, t_start) (gripper acting alone) and motion
segments [t_start, t_stop] (gripper + object in contact). Everything is derived from the episode
data itself:

- noise floor: robust scale of the measured-opening first difference. Estimated as
  1.4826 x MAD over the lower half of |d open| values (a robust noise-scale estimator valid when
  at least half the frames are stationary — teleop grippers are); when quantised data makes that
  MAD exactly zero, the estimator returns the smallest nonzero |d open| (the measurement
  quantum). stationary(t) = |d open| <= noise floor.
- residual r = gripper_open - gripper_cmd on stationary frames: an object between the fingers
  blocks closure, so the measured opening stays above the command. A 1-D GMM with BIC model
  selection (k in 1..4, a documented numerical constant of the method) is fit to r; the
  free-tracking component is the one with the lowest |mean|; a component is "blocked" when its
  mean exceeds the free mean by more than 2x the pooled standard deviation (a 2-sigma separation,
  standard statistical constant). holding(t) = posterior(blocked | r_t) > 0.5 (MAP), debounced
  by requiring persistence for at least the median gripper settle time measured from the data
  (command edge -> opening stationary).
- boundaries: grasp_k = first frame of holding interval k; release_k = the frame where the
  command starts opening at the end of interval k (or end of holding if earlier);
  premotion_k = [release_{k-1} (or 0), grasp_k), motion_k = [grasp_k, release_k],
  post_k = (release_k, next grasp or T-1].

When object tracks exist they only ADD fields (o_int, o_ref, o_support_before); the event
structure above never changes. No field ever branches on the episode source.
"""
from __future__ import annotations

import math
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np
from sklearn.mixture import GaussianMixture

from brain.symskill.kinematics import quat_xyzw_to_mat

GAUSSIAN_APPROX_MAD = 1.4826  # consistency constant making MAD a std estimator for gaussian noise
STATIONARY_SIGMAS = 3.0  # noise-floor multiplier (standard 3-sigma statistical constant)
GMM_MAX_COMPONENTS = 4  # documented numerical constant: BIC search range 1..4
BLOCKED_SEPARATION_SIGMAS = 2.0  # 2-sigma mean separation marking a blocked component


@dataclass(frozen=True)
class GripperModel:
    noise_floor: float  # rad of opening units; stationary threshold on |d open|
    means: np.ndarray  # GMM component means of stationary residual
    covs: np.ndarray  # GMM component variances
    weights: np.ndarray
    blocked: np.ndarray  # bool per component: True = object blocks closure
    settle_frames: int  # debounce persistence: median gripper settle time in frames
    fps: float

    def posterior_blocked(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        out = np.zeros_like(r)
        for k in range(len(self.means)):
            if not self.blocked[k]:
                continue
            var = max(float(self.covs[k]), 1e-12)
            out += self.weights[k] * np.exp(-0.5 * (r - self.means[k]) ** 2 / var) / math.sqrt(2 * math.pi * var)
        return out

    def _density(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        out = np.zeros_like(r)
        for k in range(len(self.means)):
            var = max(float(self.covs[k]), 1e-12)
            out += self.weights[k] * np.exp(-0.5 * (r - self.means[k]) ** 2 / var) / math.sqrt(2 * math.pi * var)
        return np.maximum(out, 1e-300)

    def holding(self, gripper_open: np.ndarray, gripper_cmd: np.ndarray) -> np.ndarray:
        """Per-frame holding detection: MAP posterior of blocked components, debounced by
        requiring persistence for at least the median settle time measured at fit time. An
        object can only stop the fingers from closing, so a residual at or below the free
        component's mean (fingers lagging an opening command) is never blocked."""
        r = gripper_open - gripper_cmd
        p = self.posterior_blocked(r) / self._density(r)
        free_mean = float(self.means[~self.blocked].max()) if (~self.blocked).any() else 0.0
        raw = (p > 0.5) & (r > free_mean)
        return _debounce(raw, max(1, self.settle_frames))

    @staticmethod
    def fit(episodes, fps: float | None = None) -> "GripperModel":
        opens = [np.asarray(e.gripper_open, dtype=np.float64) for e in episodes]
        cmds = [np.asarray(e.gripper_cmd, dtype=np.float64) for e in episodes]
        ep_fps = np.array([float(e.fps) for e in episodes], dtype=np.float64)
        fps = float(fps or np.median(ep_fps))  # model rate; settle time is estimated in seconds below

        # noise floor per recording (each episode is its own sensor stream): robust scale of the
        # first difference, lower-half MAD (see module docstring)
        floors = [_noise_floor(np.abs(np.diff(o))) for o in opens]
        noise_floor = float(np.median(floors))

        # settle time: command edge -> opening stationary, median over all edges. Frames are
        # converted to seconds within each episode before pooling; pooling frame counts would make
        # the answer depend on the first episode's FPS whenever rates differ.
        settle_s = []
        for o, c, nf, rate in zip(opens, cmds, floors, ep_fps):
            dc = np.abs(np.diff(c))
            if len(dc) == 0:
                continue
            edge_scale = np.median(dc[dc > 0]) if np.any(dc > 0) else 0.0
            if edge_scale <= 0:
                continue
            edges = np.nonzero(dc >= edge_scale)[0]
            do = np.abs(np.diff(o))
            for t in edges:
                s = 0
                for u in range(t + 1, len(do)):
                    if do[u] <= nf:
                        s += 1
                        if s >= 2:  # two consecutive stationary frames: settled
                            settle_s.append((u - t - 1) / float(rate))
                            break
                    else:
                        s = 0
        settle_frames = int(round(float(np.median(settle_s)) * fps)) if settle_s else 1

        # stationary-frame residuals
        res = []
        for o, c, nf in zip(opens, cmds, floors):
            do = np.abs(np.diff(o, prepend=o[0]))
            stat = do <= nf
            r = o - c
            res.append(r[stat])
        r_all = np.concatenate(res).reshape(-1, 1)

        best = None
        for k in range(1, GMM_MAX_COMPONENTS + 1):
            gmm = GaussianMixture(n_components=k, covariance_type="spherical", random_state=0)
            gmm.fit(r_all)
            bic = gmm.bic(r_all)
            if best is None or bic < best[0]:
                best = (bic, gmm)
        assert best is not None
        gmm = best[1]
        means = gmm.means_.ravel()
        covs = gmm.covariances_.ravel()
        weights = gmm.weights_.ravel()
        free = int(np.argmin(np.abs(means)))
        # A component is "blocked" when its mean lies above the free-tracking component's upper
        # 2-sigma bound (BLOCKED_SEPARATION_SIGMAS is a standard statistical constant): on
        # stationary frames the free gripper tracks its command tightly, so any residual
        # component clearly positive of that bound is an object physically blocking closure.
        free_upper = means[free] + BLOCKED_SEPARATION_SIGMAS * math.sqrt(covs[free])
        blocked = np.array([means[k] > free_upper for k in range(len(means))])
        return GripperModel(
            noise_floor=noise_floor,
            means=means,
            covs=covs,
            weights=weights,
            blocked=blocked,
            settle_frames=max(1, settle_frames),
            fps=fps,
        )

    def describe(self) -> str:
        lines = [
            f"noise_floor={self.noise_floor:.3e}, settle_frames={self.settle_frames} "
            f"({self.settle_frames / self.fps:.2f}s), components:"
        ]
        for k in range(len(self.means)):
            tag = "blocked" if self.blocked[k] else "free"
            lines.append(
                f"  [{tag}] mean={self.means[k]:+.4f} sd={math.sqrt(self.covs[k]):.4f} weight={self.weights[k]:.3f}"
            )
        return "\n".join(lines)


def _noise_floor(d: np.ndarray) -> float:
    """Robust noise scale of |first differences|: 3 x 1.4826 x MAD of the lower half; the
    smallest nonzero difference (the measurement quantum) when that MAD is exactly zero."""
    if len(d) == 0:
        return 1e-9
    med = np.median(d)
    lower = d[d <= med]
    mad = np.median(np.abs(lower - np.median(lower)))
    if mad == 0.0:
        nz = d[d > 0]
        return float(nz.min()) if len(nz) else 1e-9
    return float(STATIONARY_SIGMAS * GAUSSIAN_APPROX_MAD * mad)


def _debounce(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Persistence debounce in both directions: bridge False-gaps shorter than min_len (the
    state persists through brief flicker), then drop True-runs shorter than min_len."""
    out = mask.copy()
    # bridge short false gaps
    t = 0
    while t < len(out):
        if out[t]:
            t += 1
            continue
        t1 = t
        while t1 < len(out) and not out[t1]:
            t1 += 1
        if 0 < t and t1 < len(out) and t1 - t < min_len:
            out[t:t1] = True
        t = t1
    res = np.zeros_like(mask)
    t = 0
    while t < len(out):
        if not out[t]:
            t += 1
            continue
        t1 = t
        while t1 < len(out) and out[t1]:
            t1 += 1
        if t1 - t >= min_len:
            res[t:t1] = True
        t = t1
    return res


@dataclass(frozen=True)
class Segment:
    kind: str  # "premotion" | "motion" | "post"
    t0: int
    t1: int  # inclusive end frame
    duration: float  # seconds
    mean_residual: float  # mean (open - cmd) over the segment: proxy for grasped object width in motion segments
    tcp_path_len: float  # m
    tcp_displacement: float  # m
    tcp_pose_start: tuple  # (pos, quat_xyzw)
    tcp_pose_end: tuple
    o_int: str | None = None  # the manipulated object instance (motion segments, when tracks exist)
    o_ref: str | None = None  # support object after release
    o_support_before: str | None = None  # support object before grasp
    grasp_index: int = -1


def _holding_intervals(holding: np.ndarray) -> list[tuple[int, int]]:
    out = []
    t = 0
    while t < len(holding):
        if not holding[t]:
            t += 1
            continue
        t1 = t
        while t1 < len(holding) and holding[t1]:
            t1 += 1
        out.append((t, t1 - 1))
        t = t1
    return out


def _release_frame(ep, grasp: int, hold_end: int) -> int:
    """The frame where the command starts opening at the end of the holding interval (or end of
    holding if earlier). The release rise is the LAST contiguous run of rising command frames in
    [grasp, hold_end]; release is its onset, or hold_end when no rise exists (the object left
    the fingers without an opening command). The command noise scale uses the same robust
    lower-half-MAD estimator as the opening measurement."""
    cmd = np.asarray(ep.gripper_cmd, dtype=np.float64)
    n = len(cmd)
    hold_end = min(hold_end, n - 1)
    if n < 2 or grasp >= hold_end:
        return hold_end
    dc = np.diff(cmd)
    mag = np.abs(dc)
    med = np.median(mag)
    lower = mag[mag <= med]
    mad = np.median(np.abs(lower - np.median(lower)))
    if mad == 0.0:
        nz = mag[mag > 0]
        noise = float(nz.min()) if len(nz) else 1e-9
    else:
        noise = float(STATIONARY_SIGMAS * GAUSSIAN_APPROX_MAD * mad)

    rising = dc > noise  # dc[t] = cmd[t+1] - cmd[t]; a rising edge at frame t
    # contiguous rising runs inside (grasp, hold_end]
    last_onset = None
    t = grasp
    while t < hold_end:
        if t < len(rising) and rising[t]:
            onset = t
            while t < len(rising) and rising[t]:
                t += 1
            last_onset = onset
        else:
            t += 1
    if last_onset is None:
        return hold_end
    return max(min(last_onset, hold_end), grasp)


def _seg_stats(ep, kind: str, t0: int, t1: int, grasp_index: int = -1) -> Segment:
    pos, quat = ep.tcp
    t0c = max(0, min(t0, len(pos) - 1))
    t1c = max(0, min(t1, len(pos) - 1))
    pts = pos[t0c : t1c + 1]
    path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
    disp = float(np.linalg.norm(pts[-1] - pts[0])) if len(pts) > 1 else 0.0
    r = ep.gripper_open[t0c : t1c + 1] - ep.gripper_cmd[t0c : t1c + 1]
    return Segment(
        kind=kind,
        t0=t0c,
        t1=t1c,
        duration=(t1c - t0c + 1) / ep.fps,
        mean_residual=float(np.mean(r)) if len(r) else 0.0,
        tcp_path_len=path,
        tcp_displacement=disp,
        tcp_pose_start=(pos[t0c].copy(), quat[t0c].copy()),
        tcp_pose_end=(pos[t1c].copy(), quat[t1c].copy()),
        grasp_index=grasp_index,
    )


def segment(ep, model: GripperModel) -> list[Segment]:
    """Split one episode into premotion/motion/post segments from proprioception."""
    holding = model.holding(ep.gripper_open, ep.gripper_cmd)
    intervals = _holding_intervals(holding)
    n = ep.T
    if not intervals:
        return [_seg_stats(ep, "premotion", 0, n - 1)]

    events = []  # (grasp, release) per holding interval
    for k, (g, he) in enumerate(intervals):
        rel = _release_frame(ep, g, he)
        events.append((g, max(rel, g)))

    segments: list[Segment] = []
    prev_release = 0
    for k, (g, rel) in enumerate(events):
        if g > prev_release:
            segments.append(_seg_stats(ep, "premotion", prev_release, g - 1, grasp_index=k))
        segments.append(_seg_stats(ep, "motion", g, rel, grasp_index=k))
        prev_release = rel + 1
        if k + 1 < len(events):
            nxt = events[k + 1][0]
            if nxt - 1 >= prev_release:
                segments.append(_seg_stats(ep, "post", prev_release, nxt - 1, grasp_index=k))
    if prev_release <= n - 1:
        segments.append(_seg_stats(ep, "post", prev_release, n - 1, grasp_index=len(events) - 1))

    if ep.objects:
        _fill_object_fields(ep, segments)
    return segments


def _fill_object_fields(ep, segments: list[Segment]) -> None:
    """Object relations from geometry alone.

    o_int: the tracked object whose position expressed in the TCP frame has the smallest spread
    over the motion segment — a carried object is rigid in the TCP frame, anything else is not.
    support(o, t): argmin over candidates (every other tracked object + the table plane) of the
    surface-to-surface distance at frame t, restricted to candidates whose closest surface point
    lies below o's centroid. o_ref = support at the last frame of the post segment (object at
    rest), o_support_before = support at grasp frame - 1. No thresholds anywhere: support always
    returns the nearest supporting surface."""
    tcp_pos, tcp_quat = ep.tcp
    for i, seg in enumerate(segments):
        if seg.kind != "motion" or seg.t1 - seg.t0 < 2:
            continue
        best = None
        for name, tr in ep.objects.items():
            if not tr.valid[seg.t0 : seg.t1 + 1].all():
                continue
            spread = 0.0
            rels = []
            for t in range(seg.t0, seg.t1 + 1):
                R = quat_xyzw_to_mat(tcp_quat[t])
                rels.append(R.T @ (tr.pos[t] - tcp_pos[t]))
            rel = np.array(rels)
            spread = float(np.mean(np.linalg.norm(rel - rel.mean(axis=0), axis=1)))
            if best is None or spread < best[0]:
                best = (spread, name)
        if best is None:
            continue
        o_int = best[1]
        post_end = seg.t1
        for j in range(i + 1, len(segments)):
            if segments[j].kind == "post":
                post_end = segments[j].t1
                break
        support_after = support(ep, o_int, post_end)
        support_before = support(ep, o_int, max(seg.t0 - 1, 0))
        segments[i] = Segment(
            **{**seg.__dict__, "o_int": o_int, "o_ref": support_after, "o_support_before": support_before}
        )


SUPPORT_SAMPLE_N = 2000  # dense surface samples per mesh for surface-to-surface distance


@lru_cache(maxsize=None)
def _mesh_samples(mesh_id: str) -> np.ndarray:
    """Dense contact-mesh surface samples in the object body frame (cached)."""
    import trimesh  # noqa: PLC0415

    from brain.symskill.cell import contact_mesh_path  # noqa: PLC0415

    mesh = trimesh.load(str(contact_mesh_path(mesh_id)), force="mesh")
    if mesh_id == "fixture":
        mesh.apply_scale(0.001)  # fixture STL is authored in millimetres
    pts, _ = trimesh.sample.sample_surface(mesh, SUPPORT_SAMPLE_N, seed=0)
    return np.asarray(pts, dtype=np.float64)


def _posed_samples(mesh_id: str, pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    return _mesh_samples(mesh_id) @ quat_xyzw_to_mat(quat_xyzw).T + pos


@lru_cache(maxsize=None)
def surface_sample_resolution(mesh_id: str) -> float:
    """Mean surface sampling spacing sqrt(area/N): the geometric resolution of _posed_samples."""
    from brain.symskill.cell import load_mesh  # noqa: PLC0415

    return float(np.sqrt(float(load_mesh(mesh_id).area) / SUPPORT_SAMPLE_N))


def support(ep, o_int: str, t: int) -> str | None:
    """The nearest supporting surface for object o_int at frame t of an episode (see
    support_poses). None only when the track is invalid."""
    tr = ep.objects[o_int]
    if not tr.valid[t]:
        return None
    poses = {n: (o.mesh_id, o.pos[t], o.quat_xyzw[t]) for n, o in ep.objects.items() if o.valid[t]}
    return support_poses(poses, o_int)


def support_poses(poses: dict, o_int: str, table_plane=None) -> str:
    """The nearest supporting surface of o_int among posed objects {name: (mesh_id, pos,
    quat_xyzw)} and the table plane: the candidate with the smallest surface-to-surface
    distance whose closest point lies below o_int's centroid. Always returns the nearest."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    mesh_id, pos, quat = poses[o_int]
    own = _posed_samples(mesh_id, np.asarray(pos), np.asarray(quat))
    centroid_z = float(pos[2])
    best = None
    for name, (mid, p, q) in poses.items():
        if name == o_int:
            continue
        cand = _posed_samples(mid, np.asarray(p), np.asarray(q))
        d, idx = cKDTree(cand).query(own)
        k = int(np.argmin(d))
        if cand[idx[k]][2] >= centroid_z:
            continue  # not a support: the closest surface is not below the centroid
        if best is None or float(d[k]) < best[0]:
            best = (float(d[k]), name)
    if table_plane is not None:
        n = np.asarray(table_plane.normal, dtype=np.float64)
        norm = float(np.linalg.norm(n))
        n = n / max(norm, 1e-12)
        offset = float(table_plane.offset) / max(norm, 1e-12)
        if n[2] < 0.0:
            n, offset = -n, -offset
        plane_d = float((own @ n + offset).min())
    else:
        from brain.symskill.cell import table_top_z_base  # noqa: PLC0415

        plane_d = float(own[:, 2].min() - table_top_z_base())
    if best is None or plane_d < best[0]:
        best = (plane_d, "table")
    return best[1]
