"""SymSkill Offline Symbol-and-Skill Co-Invention Pipeline (Upgraded).

Implements SymSkill Sec. V-A through V-D with key robustness upgrades for cluttered
tabletop manipulation (UR12e + Robotiq 2F-140 on emerald poker mat):
1. Unsegmented demonstration velocity segmenter (`DemonstrationSegmenter`) into
   PreMotion (gripper approaches o_int) and Motion (gripper + o_int move wrt o_ref),
   upgraded with **gripper-proximity contact filtering** so incidental clutter bumps
   (nudging a playing card or chip) never corrupt segmentation.
2. Pluggable reference-frame selector (`ReferenceObjectSelector`): accepts an open-source
   VLM selector from `brain/vlm/ref_object_selector.py` OR deterministic geometric/spatial
   support selection during fast offline training.
3. Typed STRIPS/NSRT operator learner (`OperatorLearner`) with **spurious-precondition pruning**
   (fixes SymSkill Table III `Op9` over-specialization bug where unrelated background objects
   leaked into preconditions).
4. Complete `SymSkillCoInventor` + serializable `SymSkillLibrary` (pickleable to
   `assets/models/symskill_library.pkl`).
"""
from __future__ import annotations

import logging
import math
import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from brain.symskill.lpv_ds import (
    GripperProfile,
    SE3LPVDSPolicy,
    relative_pose,
    so3_log,
)
from brain.symskill.predicates import (
    DEFAULT_SYMMETRY_BY_TYPE,
    Atom,
    PredicateEvaluator,
    SE3RelativePosePredicate,
    size_compatible,
)
from brain.types import FIXTURE_SLOTS, DetectedObject, PoseSE3, SceneBelief

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Unsegmented Demonstration Data Structures
# ---------------------------------------------------------------------------

@dataclass
class DemoFrame:
    """Single timestep of a robot manipulation demonstration."""

    timestamp: float
    ee_pose: PoseSE3
    gripper_norm: float
    object_poses: dict[str, PoseSE3]
    object_types: dict[str, str]
    object_extents: dict[str, np.ndarray] = field(default_factory=dict)
    object_symmetries: dict[str, str] = field(default_factory=dict)
    rgb_frame: np.ndarray | None = None

    def to_scene_belief(self) -> SceneBelief:
        objs: list[DetectedObject] = []
        for name, pose in self.object_poses.items():
            otype = self.object_types.get(name, "object")
            ext = self.object_extents.get(name, np.array([0.02, 0.02, 0.01], dtype=np.float64))
            sym = self.object_symmetries.get(name, DEFAULT_SYMMETRY_BY_TYPE.get(otype, "C1"))
            if sym not in ("C1", "C2", "C6", "SO2"):
                sym = "C1"
            objs.append(
                DetectedObject(
                    id=name,
                    name=name,
                    obj_type=otype,
                    material="unknown",
                    color="unknown",
                    pose=pose,
                    bbox_extents=ext,
                    symmetry=sym,  # type: ignore[arg-type]
                )
            )
        return SceneBelief(
            timestamp=self.timestamp,
            objects=objs,
            obstacles=[],
            ee_pose=self.ee_pose,
            gripper_norm=self.gripper_norm,
            source_mode="sim_demo",
            apriltags_used=False,
        )


@dataclass
class Demonstration:
    """Unsegmented demonstration trajectory containing one or more manipulation episodes."""

    demo_id: str
    frames: list[DemoFrame]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentedEpisode:
    """One extracted (PreMotion -> Motion) manipulation episode from an unsegmented demo."""

    demo_id: str
    o_int: str
    o_int_type: str
    o_ref: str
    o_ref_type: str
    t0: int
    t_start: int
    t_stop: int
    t_post: int
    action_kind: str  # "pick_place" or "push"
    premotion_ee_in_oint_pos: np.ndarray       # (T_pre, 3)
    premotion_ee_in_oint_quat: np.ndarray      # (T_pre, 4)
    motion_ee_in_oref_pos: np.ndarray          # (T_mot, 3)
    motion_ee_in_oref_quat: np.ndarray         # (T_mot, 4)
    motion_oint_in_oref_pos: np.ndarray        # (T_post_len, 3)
    motion_oint_in_oref_quat: np.ndarray       # (T_post_len, 4)
    motion_ee_in_oint_pos: np.ndarray          # (T_mot, 3)
    motion_ee_in_oint_quat: np.ndarray         # (T_mot, 4)
    premotion_gripper_seq: np.ndarray          # (T_pre,)
    motion_gripper_seq: np.ndarray             # (T_mot,)
    s_before_pre: frozenset[Atom] = field(default_factory=frozenset)
    s_between: frozenset[Atom] = field(default_factory=frozenset)
    s_after_mot: frozenset[Atom] = field(default_factory=frozenset)
    pre_maintain: frozenset[Atom] = field(default_factory=frozenset)
    mot_maintain: frozenset[Atom] = field(default_factory=frozenset)


# ---------------------------------------------------------------------------
# Reference-Object Selector Interface (VLM or Spatial Fallback)
# ---------------------------------------------------------------------------

class ReferenceObjectSelector(Protocol):
    def select(
        self,
        demo: Demonstration,
        o_int: str,
        t_start: int,
        t_stop: int,
    ) -> str: ...


class SpatialProximityRefSelector:
    """Deterministic offline reference-object selector based on geometric support & proximity.

    Used during fast offline training or when no RGB video / VLM is supplied.
    Checks whether o_int lands on a fixture/card/stack, moves away from an initially covered
    surface (e.g., clearing a fastener off a card), or settles on the green poker mat.
    """

    def select(
        self,
        demo: Demonstration,
        o_int: str,
        t_start: int,
        t_stop: int,
    ) -> str:
        end_frame = demo.frames[min(t_stop, len(demo.frames) - 1)]
        start_frame = demo.frames[max(0, t_start)]
        if o_int not in end_frame.object_poses:
            return "mat"

        end_p = end_frame.object_poses[o_int].pos
        end_q = end_frame.object_poses[o_int].quat_xyzw
        end_ext = end_frame.object_extents.get(o_int, np.array([0.02, 0.02, 0.01]))
        o_int_type = end_frame.object_types.get(o_int, "object")

        # 0. Check if o_int landed inside one of the Competition Fixture CAD slots (tray / hole / hex_pocket)
        if o_int_type in ("bolt", "nut", "washer") and "fixture_plate" in end_frame.object_poses:
            fix_pose = end_frame.object_poses["fixture_plate"]
            best_slot: str | None = None
            best_slot_dist = np.inf
            for sname, slot in FIXTURE_SLOTS.items():
                if not size_compatible(o_int, sname):
                    continue
                if slot.kind == "hole" and o_int_type not in ("bolt", "washer"):
                    continue
                if slot.kind == "hex_pocket" and o_int_type != "nut":
                    continue
                spose = slot.world_pose(fix_pose)
                rel_p, _ = relative_pose(spose.pos, spose.quat_xyzw, end_p, end_q)
                if slot.kind == "tray" and slot.extents_xy is not None:
                    hx, hy = 0.5 * slot.extents_xy[0] + 0.002, 0.5 * slot.extents_xy[1] + 0.002
                    if abs(rel_p[0]) <= hx and abs(rel_p[1]) <= hy and -0.004 <= rel_p[2] <= (slot.depth_m + 0.016):
                        d = float(math.hypot(rel_p[0], rel_p[1])) + 0.02  # prefer specific hole/hex if inside both
                        if d < best_slot_dist:
                            best_slot_dist = d
                            best_slot = sname
                else:
                    r_xy = float(math.hypot(rel_p[0], rel_p[1]))
                    if r_xy <= max(slot.radius_m + 0.007, 0.012) and -0.005 <= rel_p[2] <= (slot.depth_m + 0.015):
                        if r_xy < best_slot_dist:
                            best_slot_dist = r_xy
                            best_slot = sname
            if best_slot is not None:
                return best_slot

        # 1. Check if o_int landed directly on top of a stationary surface/base object
        best_ref: str | None = None
        best_score = np.inf
        valid_ref_types = {"fixture", "card", "deck"}
        if o_int_type == "chip":
            valid_ref_types.add("chip")
        for name, pose in end_frame.object_poses.items():
            if name == o_int:
                continue
            otype = end_frame.object_types.get(name, "object")
            if otype not in valid_ref_types:
                continue
            ref_ext = end_frame.object_extents.get(name, np.array([0.04, 0.04, 0.01]))
            rel_p, _ = relative_pose(pose.pos, pose.quat_xyzw, end_p, end_frame.object_poses[o_int].quat_xyzw)
            hx = 0.5 * float(ref_ext[0]) + 0.012
            hy = 0.5 * float(ref_ext[1]) + 0.012
            dz = float(rel_p[2])
            expected_dz = 0.5 * float(ref_ext[2]) + 0.5 * float(end_ext[2])
            if abs(rel_p[0]) <= hx and abs(rel_p[1]) <= hy and (expected_dz - 0.015) <= dz <= (expected_dz + 0.030):
                score = float(math.hypot(rel_p[0], rel_p[1]))
                # Prefer fixture/deck/chip/card surfaces directly supporting o_int
                if score < best_score:
                    best_score = score
                    best_ref = name
        if best_ref is not None:
            return best_ref

        # 2. Check if metadata hints a clearing/pushing target surface
        hint = demo.metadata.get("o_ref")
        if isinstance(hint, str) and (hint == "mat" or hint in end_frame.object_poses):
            return hint

        # 3. Check if o_int started on a card/fixture and moved clear onto mat
        if o_int in start_frame.object_poses:
            start_p = start_frame.object_poses[o_int].pos
            for name, pose in start_frame.object_poses.items():
                if name == o_int:
                    continue
                otype = start_frame.object_types.get(name, "object")
                if otype in ("card", "fixture"):
                    ref_ext = start_frame.object_extents.get(name, np.array([0.06, 0.08, 0.002]))
                    rel_s, _ = relative_pose(pose.pos, pose.quat_xyzw, start_p, start_frame.object_poses[o_int].quat_xyzw)
                    if abs(rel_s[0]) <= 0.5 * float(ref_ext[0]) + 0.015 and abs(rel_s[1]) <= 0.5 * float(ref_ext[1]) + 0.015:
                        return "mat"

        return "mat"


class VLMSelectorAdapter:
    """Adapter wrapping `brain/vlm/ref_object_selector.py` (`ReferenceObjectSelector`) or callable."""

    def __init__(
        self,
        vlm_fn: Any,
        fallback: ReferenceObjectSelector | None = None,
    ) -> None:
        self.vlm_fn = vlm_fn
        self.fallback = fallback or SpatialProximityRefSelector()

    def select(self, demo: Demonstration, o_int: str, t_start: int, t_stop: int) -> str:
        hi = min(len(demo.frames) - 1, max(t_start, t_stop))
        lo = max(0, min(t_start, hi))
        avail = [t for t in range(lo, hi + 1) if demo.frames[t].rgb_frame is not None]
        if len(avail) >= 4:
            picks = np.linspace(0, len(avail) - 1, 4, dtype=int)
            keyframes = [demo.frames[avail[i]].rgb_frame for i in picks]
        else:
            keyframes = [demo.frames[t].rgb_frame for t in avail]
        candidates = sorted(
            [n for n in demo.frames[hi].object_poses.keys() if n != o_int] + ["mat"]
        )
        if len(keyframes) >= 2:
            try:
                if hasattr(self.vlm_fn, "select_ref_object"):
                    traj = np.array(
                        [demo.frames[t].object_poses[o_int].pos for t in range(lo, hi + 1) if o_int in demo.frames[t].object_poses],
                        dtype=np.float64,
                    )
                    res = self.vlm_fn.select_ref_object(
                        keyframes,
                        moved_object_id=o_int,
                        scene_or_candidates=demo.frames[hi].to_scene_belief(),
                        moved_obj_trajectory=traj if len(traj) > 0 else None,
                    )
                    chosen = getattr(res, "ref_object_id", None)
                else:
                    chosen = self.vlm_fn(keyframes, candidates, o_int)
                if chosen and chosen in candidates:
                    return chosen
            except Exception as exc:
                logger.warning("VLM o_ref selector failed (%s); using spatial fallback", exc)
        return self.fallback.select(demo, o_int, t_start, t_stop)


# ---------------------------------------------------------------------------
# Upgraded Demonstration Velocity Segmenter (Gripper-Proximity Contact Filter)
# ---------------------------------------------------------------------------

class DemonstrationSegmenter:
    """Segments unsegmented demos into (PreMotion, Motion) episodes.

    Upgrade over vanilla SymSkill Sec. V-A:
    Uses **gripper-proximity contact filtering** + minimum sustained displacement so
    incidental clutter bumps (e.g., brushing a playing card or poker chip) do not
    trigger false motion segments or corrupt `o_int` identification!
    """

    def __init__(
        self,
        lin_vel_thresh: float = 0.018,
        ang_vel_thresh: float = 0.30,
        contact_radius_m: float = 0.075,
        min_motion_steps: int = 5,
        min_displacement_m: float = 0.038,
        post_window_steps: int = 8,
        merge_gap_steps: int = 4,
    ) -> None:
        self.lin_vel_thresh = lin_vel_thresh
        self.ang_vel_thresh = ang_vel_thresh
        self.contact_radius_m = contact_radius_m
        self.min_motion_steps = min_motion_steps
        self.min_displacement_m = min_displacement_m
        self.post_window_steps = post_window_steps
        self.merge_gap_steps = merge_gap_steps

    def _compute_object_velocities(
        self, demo: Demonstration
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return (lin_speeds, ang_speeds, ee_distances) dicts keyed by object name."""
        T = len(demo.frames)
        if T < 2:
            return {}, {}, {}
        names = list(demo.frames[0].object_poses.keys())
        lin_speeds: dict[str, np.ndarray] = {n: np.zeros(T) for n in names}
        ang_speeds: dict[str, np.ndarray] = {n: np.zeros(T) for n in names}
        ee_dists: dict[str, np.ndarray] = {n: np.full(T, np.inf) for n in names}

        for t in range(T):
            ee_p = demo.frames[t].ee_pose.pos
            for n in names:
                if n in demo.frames[t].object_poses:
                    ee_dists[n][t] = float(np.linalg.norm(ee_p - demo.frames[t].object_poses[n].pos))

        for t in range(1, T):
            dt = max(demo.frames[t].timestamp - demo.frames[t - 1].timestamp, 1e-4)
            for n in names:
                if n not in demo.frames[t].object_poses or n not in demo.frames[t - 1].object_poses:
                    continue
                p0 = demo.frames[t - 1].object_poses[n]
                p1 = demo.frames[t].object_poses[n]
                lin_speeds[n][t] = float(np.linalg.norm(p1.pos - p0.pos)) / dt
                ang_speeds[n][t] = float(np.linalg.norm(so3_log(p1.rot_matrix() @ p0.rot_matrix().T))) / dt
        return lin_speeds, ang_speeds, ee_dists

    def _extract_intervals(self, mask: np.ndarray) -> list[tuple[int, int]]:
        T = len(mask)
        raw: list[tuple[int, int]] = []
        t = 0
        while t < T:
            if mask[t]:
                s = t
                while t < T and mask[t]:
                    t += 1
                raw.append((s, t - 1))
            else:
                t += 1
        # Merge small gaps (e.g., brief pause mid-transport)
        if not raw:
            return []
        merged = [raw[0]]
        for s, e in raw[1:]:
            ps, pe = merged[-1]
            if s - pe <= self.merge_gap_steps:
                merged[-1] = (ps, e)
            else:
                merged.append((s, e))
        return merged

    def segment(
        self,
        demo: Demonstration,
        ref_selector: ReferenceObjectSelector | None = None,
    ) -> list[SegmentedEpisode]:
        selector = ref_selector or SpatialProximityRefSelector()
        T = len(demo.frames)
        if T < 6:
            return []

        lin_speeds, ang_speeds, ee_dists = self._compute_object_velocities(demo)

        # Find candidate contact-filtered motion intervals for each movable object
        candidates: list[tuple[int, int, str, float]] = []  # (t_start, t_stop, obj_name, score)
        for name in lin_speeds:
            otype = demo.frames[0].object_types.get(name, "object")
            if otype in ("mat", "table", "aruco"):
                continue
            ext = demo.frames[0].object_extents.get(name, np.array([0.02, 0.02, 0.01]))
            obj_rad = 0.5 * float(np.max(ext[:2]))
            prox_limit = self.contact_radius_m + obj_rad

            moving = (lin_speeds[name] >= self.lin_vel_thresh) | (ang_speeds[name] >= self.ang_vel_thresh)
            for t_start, t_stop in self._extract_intervals(moving):
                length = t_stop - t_start + 1
                if length < self.min_motion_steps:
                    continue
                p_start = demo.frames[max(0, t_start - 1)].object_poses[name].pos
                p_stop = demo.frames[t_stop].object_poses[name].pos
                disp = float(np.linalg.norm(p_stop - p_start))
                if disp < self.min_displacement_m:
                    continue
                # Gripper-proximity contact filter:
                # Object must be near the gripper at motion onset AND remain close during motion
                onset_win = ee_dists[name][max(0, t_start - 3) : min(T, t_start + 4)]
                min_onset_d = float(np.min(onset_win))
                med_mot_d = float(np.median(ee_dists[name][t_start : t_stop + 1]))
                if min_onset_d > prox_limit:
                    continue
                if med_mot_d > prox_limit * 1.45:
                    # Incidental brief bump that drifted away while gripper moved elsewhere
                    continue
                # Score favors sustained displacement + tight gripper contact
                score = disp / (0.01 + med_mot_d)
                candidates.append((t_start, t_stop, name, score))

        if not candidates:
            return []

        # Resolve overlapping intervals: keep the dominant interacted object o_int
        candidates.sort(key=lambda c: c[0])
        selected: list[tuple[int, int, str, float]] = []
        for cand in candidates:
            if not selected:
                selected.append(cand)
                continue
            ps, pe, pn, pscore = selected[-1]
            cs, ce, cn, cscore = cand
            overlap = min(pe, ce) - max(ps, cs)
            if overlap >= 2:
                # Overlapping motion (e.g., adjacent chip bumped while carrying bolt) -> keep higher contact score
                if cscore > pscore:
                    selected[-1] = cand
            else:
                selected.append(cand)

        episodes: list[SegmentedEpisode] = []
        prev_stop = 0
        for t_start, t_stop, o_int, _ in selected:
            # t0 is maximal earlier boundary after previous motion stopped
            t0 = prev_stop
            if t_start - t0 < 2:
                t0 = max(0, t_start - 2)
            t_post = min(T - 1, t_stop + self.post_window_steps)
            prev_stop = t_stop

            o_ref = selector.select(demo, o_int, t_start, t_stop)
            o_int_type = demo.frames[t_start].object_types.get(o_int, "object")
            if o_ref in FIXTURE_SLOTS:
                o_ref_type = FIXTURE_SLOTS[o_ref].kind
            elif o_ref == "mat":
                o_ref_type = "mat"
            else:
                o_ref_type = demo.frames[t_stop].object_types.get(o_ref, "object")

            def _get_ref_pose(frame: DemoFrame, rname: str) -> PoseSE3:
                if rname in FIXTURE_SLOTS and "fixture_plate" in frame.object_poses:
                    return FIXTURE_SLOTS[rname].world_pose(frame.object_poses["fixture_plate"])
                if rname == "mat" or rname not in frame.object_poses:
                    return PoseSE3(pos=np.array([0.0, 0.0, 0.0025]), quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]))
                return frame.object_poses[rname]

            # Refine PreMotion endpoint to the grasp dwell frame (minimum EE-to-o_int distance
            # just before lift-off) so PreMotion attractor isn't biased upward by early lift!
            pre_lo = max(t0, t_start - 10)
            t_pre_end = min(
                range(pre_lo, t_start + 1),
                key=lambda idx: float(
                    np.linalg.norm(
                        demo.frames[idx].ee_pose.pos - demo.frames[idx].object_poses[o_int].pos
                    )
                ),
            )
            if t_pre_end - t0 < 2:
                t_pre_end = t_start

            # Extract PreMotion relative trajectories: ^{o_int}T_{ee}(t)
            pre_pos, pre_quat, pre_g = [], [], []
            for t in range(t0, t_pre_end + 1):
                fr = demo.frames[t]
                rp, rq = relative_pose(
                    fr.object_poses[o_int].pos, fr.object_poses[o_int].quat_xyzw,
                    fr.ee_pose.pos, fr.ee_pose.quat_xyzw,
                )
                pre_pos.append(rp)
                pre_quat.append(rq)
                pre_g.append(fr.gripper_norm)

            # For pick_place, refine Motion endpoint to the placement dwell right over o_ref
            # (closest XY to o_ref + lowest Z near t_stop, strictly before upward post-release retreat!)
            mot_hi = min(T - 1, t_stop + 2)
            mot_lo = max(t_start + max(1, (t_stop - t_start) // 2), t_stop - 8)
            if mot_lo <= mot_hi:
                ref_p_end = _get_ref_pose(demo.frames[t_stop], o_ref).pos
                mot_end = min(
                    range(mot_lo, mot_hi + 1),
                    key=lambda idx: (
                        float(math.hypot(
                            demo.frames[idx].ee_pose.pos[0] - ref_p_end[0],
                            demo.frames[idx].ee_pose.pos[1] - ref_p_end[1],
                        ))
                        + 0.5 * float(demo.frames[idx].ee_pose.pos[2])
                    ),
                )
            else:
                mot_end = t_stop
            if mot_end <= t_start:
                mot_end = t_stop

            # Extract Motion relative trajectories: ^{o_ref}T_{ee}(t) and ^{o_int}T_{ee}(t)
            mot_ee_ref_p, mot_ee_ref_q, mot_ee_int_p, mot_ee_int_q, mot_g = [], [], [], [], []
            for t in range(t_start, mot_end + 1):
                fr = demo.frames[t]
                ref_pose = _get_ref_pose(fr, o_ref)
                p_er, q_er = relative_pose(ref_pose.pos, ref_pose.quat_xyzw, fr.ee_pose.pos, fr.ee_pose.quat_xyzw)
                p_ei, q_ei = relative_pose(
                    fr.object_poses[o_int].pos, fr.object_poses[o_int].quat_xyzw,
                    fr.ee_pose.pos, fr.ee_pose.quat_xyzw,
                )
                mot_ee_ref_p.append(p_er)
                mot_ee_ref_q.append(q_er)
                mot_ee_int_p.append(p_ei)
                mot_ee_int_q.append(q_ei)
                mot_g.append(fr.gripper_norm)

            # Extract object-in-reference trajectory including post-motion stabilization window
            post_int_ref_p, post_int_ref_q = [], []
            for t in range(t_stop, t_post + 1):
                fr = demo.frames[t]
                ref_pose = _get_ref_pose(fr, o_ref)
                p_ir, q_ir = relative_pose(
                    ref_pose.pos, ref_pose.quat_xyzw,
                    fr.object_poses[o_int].pos, fr.object_poses[o_int].quat_xyzw,
                )
                post_int_ref_p.append(p_ir)
                post_int_ref_q.append(q_ir)

            # Classify pick_place vs non-prehensile push based on gripper closure during motion
            med_g_mot = float(np.median(mot_g))
            action_kind = "pick_place" if med_g_mot > 0.25 else "push"

            episodes.append(
                SegmentedEpisode(
                    demo_id=demo.demo_id,
                    o_int=o_int,
                    o_int_type=o_int_type,
                    o_ref=o_ref,
                    o_ref_type=o_ref_type,
                    t0=t0,
                    t_start=t_start,
                    t_stop=t_stop,
                    t_post=t_post,
                    action_kind=action_kind,
                    premotion_ee_in_oint_pos=np.asarray(pre_pos, dtype=np.float64),
                    premotion_ee_in_oint_quat=np.asarray(pre_quat, dtype=np.float64),
                    motion_ee_in_oref_pos=np.asarray(mot_ee_ref_p, dtype=np.float64),
                    motion_ee_in_oref_quat=np.asarray(mot_ee_ref_q, dtype=np.float64),
                    motion_oint_in_oref_pos=np.asarray(post_int_ref_p, dtype=np.float64),
                    motion_oint_in_oref_quat=np.asarray(post_int_ref_q, dtype=np.float64),
                    motion_ee_in_oint_pos=np.asarray(mot_ee_int_p, dtype=np.float64),
                    motion_ee_in_oint_quat=np.asarray(mot_ee_int_q, dtype=np.float64),
                    premotion_gripper_seq=np.asarray(pre_g, dtype=np.float64),
                    motion_gripper_seq=np.asarray(mot_g, dtype=np.float64),
                )
            )
        return episodes


# ---------------------------------------------------------------------------
# Typed STRIPS / NSRT Symbolic Operator + Spurious-Precondition Pruning
# ---------------------------------------------------------------------------

@dataclass
class SymbolicOperator:
    """Typed SymSkill operator alpha = <params, pre, add, delete, maintain, skill>."""

    name: str
    params: list[tuple[str, str]]  # [(var_name, type_name), ...] e.g. [("?obj", "fastener"), ("?ref", "fixture")]
    pre: list[Atom]                # Lifted preconditions
    add: list[Atom]                # Lifted add effects
    delete: list[Atom]             # Lifted delete effects
    maintain: list[Atom]           # Lifted maintain conditions monitored online
    skill: SE3LPVDSPolicy          # Trained SE(3) LPV-DS + Quaternion-DS policy
    ref_var: str                   # Parameter variable supplying the policy's reference frame
    target_var: str | None = None  # Parameter variable representing o_int (excluded from obstacle modulation)
    effect_predicate_name: str | None = None  # Learned predicate for online attractor resampling
    op_kind: str = "motion"        # "premotion" | "motion" | "push"
    cost: float = 1.0
    support_count: int = 1

    def ground(self, binding: dict[str, str]) -> tuple[frozenset[Atom], frozenset[Atom], frozenset[Atom], frozenset[Atom]]:
        def _sub(atoms: Sequence[Atom]) -> frozenset[Atom]:
            out: set[Atom] = set()
            for atom in atoms:
                out.add(tuple(binding.get(tok, tok) for tok in atom))
            return frozenset(out)

        return _sub(self.pre), _sub(self.add), _sub(self.delete), _sub(self.maintain)


def _generalize_type(otype: str) -> str:
    """Group fastener subtypes under 'fastener' while keeping distinct geometry classes separate."""
    if otype in ("bolt", "nut", "washer"):
        return "fastener"
    return otype


def _consensus_atoms(atom_sets: list[set[Atom]], min_frac: float = 0.8) -> set[Atom]:
    """Return atoms holding across at least `min_frac` of episodes (robust to 1 noisy demo)."""
    if not atom_sets:
        return set()
    n = len(atom_sets)
    if n <= 2:
        return set.intersection(*atom_sets)
    counts: dict[Atom, int] = {}
    for s in atom_sets:
        for a in s:
            counts[a] = counts.get(a, 0) + 1
    thresh = math.ceil(min_frac * n - 1e-9)
    return {a for a, c in counts.items() if c >= thresh}


def _prune_spurious_atoms(
    atoms: set[Atom],
    bound_vars: set[str],
    effect_predicates: set[str],
    op_kind: str = "motion",
    is_pre_or_mnt: bool = False,
) -> list[Atom]:
    """Prune spurious preconditions/maintain atoms that cause SymSkill Table III `Op9` bugs.

    Rules:
    1. Drop any atom referencing an object/variable NOT in `bound_vars` (eliminates accidental
       correlations with unrelated background objects like `Thing-in-container` in Op9!).
    2. Drop incidental static-background conditions on `?ref` (e.g., `OnSurface(?ref, mat)`)
       so stacking onto an already-stacked chip or clearing a raised surface stays composable.
    3. Drop vacuous `ClearOf` preconditions unless `ClearOf` is causally part of the effects,
       and enforce GripperOpen / Holding mutual exclusion.
    """
    pruned: list[Atom] = []
    for atom in sorted(atoms):
        pname = atom[0]
        args = atom[1:]
        # Every non-constant argument must be in bound_vars
        if not all((a == "ee" or a == "mat" or a in bound_vars) for a in args):
            continue
        # Avoid spurious ClearOf preconditions on pick/place ops (only Push/Clear uses ClearOf as an effect)
        if pname == "ClearOf" and op_kind != "push":
            continue
        # Never over-constrain reference object support surface (breaks multi-level stacking!)
        if pname == "OnSurface" and len(args) == 2 and args[0] == "?ref":
            continue
        # Avoid fragile learned GraspRelPose / PlaceRelPose predicates as hard symbolic preconditions
        # (learned predicates serve as continuous samplers & effect monitors)
        if is_pre_or_mnt and pname.startswith(("GraspRelPose_", "PlaceRelPose_", "PushRelPose_")):
            continue
        # Enforce GripperOpen vs Holding consistency
        if op_kind == "motion" and pname == "GripperOpen" and "GripperOpen" not in effect_predicates:
            continue
        if op_kind == "premotion" and pname == "Holding" and "Holding" not in effect_predicates:
            continue
        pruned.append(atom)
    return pruned


@dataclass
class SymSkillLibrary:
    """Complete trained SymSkill library saved to `assets/models/symskill_library.pkl`."""

    predicates: dict[str, SE3RelativePosePredicate]
    operators: list[SymbolicOperator]
    metadata: dict[str, Any] = field(default_factory=dict)

    def make_evaluator(self) -> PredicateEvaluator:
        return PredicateEvaluator(learned_predicates=list(self.predicates.values()))

    def verify_all_lyapunov(self) -> dict[str, dict[str, Any]]:
        return {op.name: op.skill.check_lyapunov_stability() for op in self.operators}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, path: str | Path) -> SymSkillLibrary:
        with Path(path).open("rb") as f:
            lib = pickle.load(f)
        if not isinstance(lib, cls):
            raise TypeError(f"Expected SymSkillLibrary in {path}, got {type(lib)}")
        return lib


# ---------------------------------------------------------------------------
# Full Offline Co-Invention Orchestrator
# ---------------------------------------------------------------------------

class SymSkillCoInventor:
    """End-to-end offline SymSkill co-invention pipeline.

    Pipeline:
      Unsegmented Demos
        -> Gripper-Proximity Velocity Segmentation (PreMotion + Motion)
        -> Reference-Frame Selection (VLM or Spatial)
        -> Symmetry-Aware SE(3) Relative-Pose Predicate Fitting
        -> Symbolic Abstraction + Transition Grouping + Spurious-Precondition Pruning
        -> Certified Open-Source SE(3) LPV-DS + Quaternion-DS SDP Policy Fitting
        -> SymSkillLibrary
    """

    def __init__(
        self,
        segmenter: DemonstrationSegmenter | None = None,
        ref_selector: ReferenceObjectSelector | None = None,
        dt: float = 1.0 / 30.0,
    ) -> None:
        self.segmenter = segmenter or DemonstrationSegmenter()
        self.ref_selector = ref_selector or SpatialProximityRefSelector()
        self.dt = dt

    def learn(self, demonstrations: Sequence[Demonstration]) -> SymSkillLibrary:
        if not demonstrations:
            raise ValueError("SymSkillCoInventor.learn requires at least one demonstration.")

        # 1. Segment all unsegmented demonstrations
        all_episodes: list[SegmentedEpisode] = []
        demo_by_id = {d.demo_id: d for d in demonstrations}
        for demo in demonstrations:
            eps = self.segmenter.segment(demo, ref_selector=self.ref_selector)
            all_episodes.extend(eps)

        if not all_episodes:
            raise RuntimeError("DemonstrationSegmenter found 0 valid manipulation episodes.")

        # 2. Fit symmetry-aware SE(3) relative-pose predicates (SymSkill Sec. V-B)
        learned_preds: dict[str, SE3RelativePosePredicate] = {}

        # Group premotion grasp poses by generalized o_int type;
        # for precision hole/hex_pocket seating keep exact fastener subtype (bolt / nut / washer)!
        pre_groups: dict[str, list[SegmentedEpisode]] = {}
        mot_groups: dict[tuple[str, str, str], list[SegmentedEpisode]] = {}
        for ep in all_episodes:
            g_int = _generalize_type(ep.o_int_type)
            pre_groups.setdefault(g_int, []).append(ep)
            mot_int_type = ep.o_int_type if ep.o_ref_type in ("hole", "hex_pocket") else g_int
            mot_groups.setdefault((ep.action_kind, mot_int_type, ep.o_ref_type), []).append(ep)

        for g_int, eps in pre_groups.items():
            # Collect ^{o_int}T_{ee} samples during grasp/motion engagement
            rel_p = np.vstack([ep.motion_ee_in_oint_pos[: max(1, len(ep.motion_ee_in_oint_pos) // 2)] for ep in eps])
            rel_q = np.vstack([ep.motion_ee_in_oint_quat[: max(1, len(ep.motion_ee_in_oint_quat) // 2)] for ep in eps])
            sym = DEFAULT_SYMMETRY_BY_TYPE.get(eps[0].o_int_type, "C1")
            pname = f"GraspRelPose_{g_int}"
            learned_preds[pname] = SE3RelativePosePredicate.fit(
                name=pname,
                ref_type=g_int,
                target_type="ee",
                rel_positions=rel_p,
                rel_quats=rel_q,
                symmetry=sym,
                pos_reg=6e-5,
                ori_reg=0.025,
                eps_pos=3.5,
                eps_ori=3.8,
                max_pos_radius_m=0.065,
            )

        for (akind, g_int, ref_type), eps in mot_groups.items():
            rel_p = np.vstack([ep.motion_oint_in_oref_pos for ep in eps])
            rel_q = np.vstack([ep.motion_oint_in_oref_quat for ep in eps])
            sym = DEFAULT_SYMMETRY_BY_TYPE.get(eps[0].o_int_type, "C1")
            pname = f"{'Push' if akind == 'push' else 'Place'}RelPose_{g_int}_on_{ref_type}"
            learned_preds[pname] = SE3RelativePosePredicate.fit(
                name=pname,
                ref_type=ref_type,
                target_type=g_int,
                rel_positions=rel_p,
                rel_quats=rel_q,
                symmetry=sym,
                pos_reg=1.5e-4,
                ori_reg=0.04,
                eps_pos=3.5,
                eps_ori=4.0,
                max_pos_radius_m=0.14 if ref_type != "mat" else 0.35,
            )

        evaluator = PredicateEvaluator(learned_predicates=list(learned_preds.values()))

        # 3. Evaluate symbolic states at segment boundaries & along segments (SymSkill Sec. V-C)
        for ep in all_episodes:
            demo = demo_by_id[ep.demo_id]
            rel_objs = [ep.o_int, ep.o_ref, "mat"]
            if "fixture_plate" in demo.frames[0].object_poses:
                rel_objs.append("fixture_plate")

            ep.s_before_pre = evaluator.abstract_state(demo.frames[ep.t0].to_scene_belief(), rel_objs)
            # For pick_place, evaluate s_between at the first frame where grasp is actively engaged
            if ep.action_kind == "pick_place":
                engaged = [t for t in range(ep.t_start, ep.t_stop + 1) if demo.frames[t].gripper_norm > 0.25]
                t_mid_grasp = engaged[min(2, len(engaged) - 1)] if engaged else min(ep.t_start + 2, ep.t_stop)
            else:
                t_mid_grasp = min(ep.t_start + 2, ep.t_stop)
            ep.s_between = evaluator.abstract_state(demo.frames[t_mid_grasp].to_scene_belief(), rel_objs)
            ep.s_after_mot = evaluator.abstract_state(demo.frames[ep.t_post].to_scene_belief(), rel_objs)

            # Maintain intersection across PreMotion [t0, t_pre_end)
            t_pre_end = ep.t0 + len(ep.premotion_ee_in_oint_pos) - 1
            pre_m = set(ep.s_before_pre)
            for t in range(ep.t0, max(ep.t0 + 1, t_pre_end)):
                pre_m &= set(evaluator.abstract_state(demo.frames[t].to_scene_belief(), rel_objs))
            ep.pre_maintain = frozenset(pre_m)

            # Maintain intersection across active Motion [t_mid_grasp, t_mot_end - 1) strictly before release
            t_mot_end = min(ep.t_stop, ep.t_start + len(ep.motion_ee_in_oref_pos) - 1)
            mot_m = set(ep.s_between)
            mot_hi_m = max(t_mid_grasp + 1, t_mot_end - 1)
            step_stride = max(1, (mot_hi_m - t_mid_grasp) // 6)
            for t in range(t_mid_grasp, mot_hi_m, step_stride):
                mot_m &= set(evaluator.abstract_state(demo.frames[t].to_scene_belief(), rel_objs))
            ep.mot_maintain = frozenset(mot_m)

        # 4. Lift transitions, prune spurious preconditions, and fit SE(3) LPV-DS skills (Sec. V-C + V-D)
        operators: list[SymbolicOperator] = []

        # 4a. Learn PreMotion (Pick / Approach) operators
        for g_int, eps in pre_groups.items():
            pick_eps = [e for e in eps if e.action_kind == "pick_place"]
            if not pick_eps:
                continue

            lifted_pre_sets: list[set[Atom]] = []
            lifted_add_sets: list[set[Atom]] = []
            lifted_del_sets: list[set[Atom]] = []
            lifted_mnt_sets: list[set[Atom]] = []

            for ep in pick_eps:
                # Identify starting support surface for o_int if any
                start_surf = "mat"
                for a in ep.s_before_pre:
                    if a[0] == "OnSurface" and a[1] == ep.o_int:
                        start_surf = a[2]
                        break
                sub_map = {ep.o_int: "?obj", start_surf: "?from"}

                def _lift(st: frozenset[Atom]) -> set[Atom]:
                    out: set[Atom] = set()
                    for atom in st:
                        if all(tok in sub_map or tok in ("ee", "mat") for tok in atom[1:]):
                            out.add((atom[0],) + tuple(sub_map.get(tok, tok) for tok in atom[1:]))
                    return out

                s0 = _lift(ep.s_before_pre)
                s1 = _lift(ep.s_between)
                m = _lift(ep.pre_maintain)
                lifted_pre_sets.append(s0)
                lifted_add_sets.append(s1 - s0)
                lifted_del_sets.append(s0 - s1)
                lifted_mnt_sets.append(m)

            raw_pre = _consensus_atoms(lifted_pre_sets, min_frac=0.8)
            raw_add = _consensus_atoms(lifted_add_sets, min_frac=0.8)
            raw_del = _consensus_atoms(lifted_del_sets, min_frac=0.8)
            raw_mnt = _consensus_atoms(lifted_mnt_sets, min_frac=0.8)

            # Parameterize (?obj, g_int) cleanly without fragile ?from surface constraints
            # (so Pick works whether ?obj starts on mat, fixture, card, or atop a chip stack!)
            params = [("?obj", g_int)]
            bound_vars = {v for v, _ in params}
            eff_pred_names = {a[0] for a in raw_add | raw_del}

            pruned_pre = _prune_spurious_atoms(raw_pre, bound_vars, eff_pred_names, op_kind="premotion", is_pre_or_mnt=True)
            pruned_add = _prune_spurious_atoms(raw_add, bound_vars, eff_pred_names, op_kind="premotion", is_pre_or_mnt=False)
            pruned_del = _prune_spurious_atoms(raw_del, bound_vars, eff_pred_names, op_kind="premotion", is_pre_or_mnt=False)
            pruned_mnt = _prune_spurious_atoms(raw_mnt, bound_vars, eff_pred_names, op_kind="premotion", is_pre_or_mnt=True)

            # Continuous gripper profile from demonstrations (calibrated up to 0.98 for tiny M6 nuts)
            g_approach = float(np.clip(np.percentile([e.premotion_gripper_seq[0] for e in pick_eps], 50), 0.0, 0.22))
            g_target = float(np.clip(np.median([np.max(e.motion_gripper_seq) for e in pick_eps]), 0.55, 0.98))
            skill = SE3LPVDSPolicy.fit(
                name=f"Pick_{g_int}",
                rel_pos_trajs=[e.premotion_ee_in_oint_pos for e in pick_eps],
                rel_quat_trajs=[e.premotion_ee_in_oint_quat for e in pick_eps],
                gripper=GripperProfile(
                    g_approach=g_approach,
                    g_target=g_target,
                    engage_radius_m=0.018,
                    blend_width_m=0.012,
                ),
                dt=self.dt,
                frame_role="object",
                max_speed=0.95,
                max_ang_speed=2.6,
            )
            # Lift over 18 mm fixture & neighboring clutter before descending onto target fastener
            skill.transit_clearance_z = 0.125
            skill.descent_radius_xy = 0.025
            operators.append(
                SymbolicOperator(
                    name=f"Pick_{g_int}",
                    params=params,
                    pre=pruned_pre,
                    add=pruned_add,
                    delete=pruned_del,
                    maintain=pruned_mnt,
                    skill=skill,
                    ref_var="?obj",
                    target_var="?obj",
                    effect_predicate_name=f"GraspRelPose_{g_int}",
                    op_kind="premotion",
                    cost=1.0,
                    support_count=len(pick_eps),
                )
            )

        # 4b. Learn Motion (Place / Stack / Clear / Push) operators
        for (akind, g_int, ref_type), eps in mot_groups.items():
            lifted_pre_sets = []
            lifted_add_sets = []
            lifted_del_sets = []
            lifted_mnt_sets = []

            for ep in eps:
                sub_map = {ep.o_int: "?obj", ep.o_ref: "?ref"}

                def _lift_m(st: frozenset[Atom]) -> set[Atom]:
                    out: set[Atom] = set()
                    for atom in st:
                        if all(tok in sub_map or tok in ("ee", "mat") for tok in atom[1:]):
                            out.add((atom[0],) + tuple(sub_map.get(tok, tok) for tok in atom[1:]))
                    return out

                # For pick_place, motion starts from grasped state s_between; for push, it starts from open-gripper s_before_pre
                s0 = _lift_m(ep.s_between if akind == "pick_place" else ep.s_before_pre)
                s1 = _lift_m(ep.s_after_mot)
                m = _lift_m(ep.mot_maintain)
                lifted_pre_sets.append(s0)
                lifted_add_sets.append(s1 - s0)
                lifted_del_sets.append(s0 - s1)
                lifted_mnt_sets.append(m)

            raw_pre = _consensus_atoms(lifted_pre_sets, min_frac=0.8)
            raw_add = _consensus_atoms(lifted_add_sets, min_frac=0.8)
            raw_del = _consensus_atoms(lifted_del_sets, min_frac=0.8)
            raw_mnt = _consensus_atoms(lifted_mnt_sets, min_frac=0.8)

            if akind == "pick_place":
                is_precision_seat = ref_type in ("hole", "hex_pocket")
                if ref_type == "hole" and g_int == "bolt":
                    op_name = "Seat_bolt_in_hole"
                elif ref_type == "hole" and g_int == "washer":
                    op_name = "Seat_washer_in_hole"
                elif ref_type == "hex_pocket" and g_int == "nut":
                    op_name = "Seat_nut_in_hex_pocket"
                elif ref_type == "tray" and g_int == "fastener":
                    op_name = "Place_in_tray"
                else:
                    op_name = f"Place_{g_int}_on_{ref_type}"
                params = [("?obj", g_int), ("?ref", ref_type)]
                g_hold = float(np.clip(np.median([np.max(e.motion_gripper_seq) for e in eps]), 0.55, 0.98))
                gripper_prof = GripperProfile(
                    g_approach=g_hold,
                    g_target=0.0,  # Smooth release once arrived at placement/seating attractor
                    engage_radius_m=0.010 if is_precision_seat else 0.016,
                    blend_width_m=0.008 if is_precision_seat else 0.010,
                )
                eff_pred = f"PlaceRelPose_{g_int}_on_{ref_type}"
                op_kind_str = "precision_seat" if is_precision_seat else "motion"
            else:
                op_name = f"Push_{g_int}_clear_{ref_type}"
                params = [("?obj", g_int), ("?ref", ref_type)]
                gripper_prof = GripperProfile(
                    g_approach=0.18,  # Semi-open pusher blade for clean non-prehensile sweep
                    g_target=0.18,
                    engage_radius_m=0.020,
                    blend_width_m=0.010,
                )
                eff_pred = f"PushRelPose_{g_int}_on_{ref_type}"
                op_kind_str = "push"

            bound_vars = {v for v, _ in params}
            eff_pred_names = {a[0] for a in raw_add | raw_del}
            op_k = "push" if akind == "push" else "motion"
            pruned_pre = _prune_spurious_atoms(raw_pre, bound_vars, eff_pred_names, op_kind=op_k, is_pre_or_mnt=True)
            pruned_add = _prune_spurious_atoms(raw_add, bound_vars, eff_pred_names, op_kind=op_k, is_pre_or_mnt=False)
            pruned_del = _prune_spurious_atoms(raw_del, bound_vars, eff_pred_names, op_kind=op_k, is_pre_or_mnt=False)
            pruned_mnt = _prune_spurious_atoms(raw_mnt, bound_vars, eff_pred_names, op_kind=op_k, is_pre_or_mnt=True)
            # Drop noisy accidental RelPose(ee, ?ref) from add effects of Place (ee moves away right after release!)
            pruned_add = [a for a in pruned_add if not (a[0] == "RelPose" and a[1] == "ee" and a[2] == "?ref")]
            # Also drop spurious RelPose(ee, ?obj) / GraspRelPose from Push add effects and StackedOn from non-chip mat ops
            if akind == "push":
                pruned_add = [a for a in pruned_add if a[0] not in ("RelPose",) and not a[0].startswith("GraspRelPose_")]
            if akind == "pick_place" and ref_type == "chip":
                pruned_add = [a for a in pruned_add if a != ("OnSurface", "?obj", "mat")]
            # Drop single-occurrence accidental operators that don't have a core state transition effect
            core_effs = [
                a for a in pruned_add
                if a[0] in ("OnSurface", "StackedOn", "ClearOf", "Holding", "GripperOpen", "SeatedInHole", "SeatedInHexPocket", "InTray")
            ]
            if not core_effs or (akind == "push" and ("ClearOf", "?obj", "?ref") not in pruned_add):
                continue

            skill = SE3LPVDSPolicy.fit(
                name=op_name,
                rel_pos_trajs=[e.motion_ee_in_oref_pos for e in eps],
                rel_quat_trajs=[e.motion_ee_in_oref_quat for e in eps],
                gripper=gripper_prof,
                dt=self.dt,
                frame_role="reference",
                max_speed=0.85 if op_kind_str == "precision_seat" else 0.95,
                max_ang_speed=2.6,
            )
            if op_kind_str == "precision_seat":
                skill.convergence_pos_tol = 0.006
                skill.convergence_ori_tol = 0.06
                # Safe high-clearance transit over 18 mm concave fixture walls before pure vertical insertion
                skill.transit_clearance_z = 0.145 if op_name == "Seat_bolt_in_hole" else 0.130
                skill.descent_radius_xy = 0.022
            elif op_kind_str == "motion":
                skill.transit_clearance_z = 0.130
                skill.descent_radius_xy = 0.025
            else:
                skill.transit_clearance_z = 0.0
            operators.append(
                SymbolicOperator(
                    name=op_name,
                    params=params,
                    pre=pruned_pre,
                    add=pruned_add,
                    delete=pruned_del,
                    maintain=pruned_mnt,
                    skill=skill,
                    ref_var="?ref",
                    target_var="?obj",
                    effect_predicate_name=eff_pred,
                    op_kind=op_kind_str,
                    cost=1.0 if akind == "pick_place" else 1.2,
                    support_count=len(eps),
                )
            )

        # Also add a dedicated ClearOff operator if Place_*_on_mat was learned so clearing an
        # object off a card/fixture directly satisfies ClearOf(?obj, ?blocked) in planning!
        for op in list(operators):
            if op.name.startswith("Place_") and op.name.endswith("_on_mat"):
                g_int = op.params[0][1]
                clear_name = f"Clear_{g_int}_off_surface"
                if not any(o.name == clear_name for o in operators):
                    operators.append(
                        SymbolicOperator(
                            name=clear_name,
                            params=[("?obj", g_int), ("?surf", "surface")],
                            pre=[("Holding", "?obj")],
                            add=[("GripperOpen",), ("OnSurface", "?obj", "mat"), ("ClearOf", "?obj", "?surf")],
                            delete=[("Holding", "?obj"), ("RelPose", "ee", "?obj"), ("OnSurface", "?obj", "?surf")],
                            maintain=[("Holding", "?obj")],
                            skill=op.skill,
                            ref_var="mat",
                            target_var="?obj",
                            effect_predicate_name=op.effect_predicate_name,
                            op_kind="motion",
                            cost=1.1,
                            support_count=op.support_count,
                        )
                    )

        return SymSkillLibrary(
            predicates=learned_preds,
            operators=operators,
            metadata={
                "num_demos": len(demonstrations),
                "num_episodes": len(all_episodes),
                "dt": self.dt,
                "lyapunov_verified": all(op.skill.check_lyapunov_stability()["stable"] for op in operators),
            },
        )
