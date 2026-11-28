"""Upgraded Symmetry-Aware SE(3) Relative-Pose Predicates & Scene Abstraction.

Implements SymSkill Sec. V-B with a key geometric upgrade for tabletop fasteners and poker items:
- Translation Gaussian N(mu_pos, Sigma_pos) in R^3 + orientation Gaussian N(mu_ori, Sigma_ori)
  in tangent space so(3) with Mahalanobis thresholds (eps_pos, eps_ori).
- **Symmetry-group invariance** modulo the object's intrinsic Z-axis symmetry group:
    * 'SO2' : continuous Z rotation (washers, poker chips) — exact closed-form optimal angle
    * 'C6'  : 60-deg Z rotations (hex nuts)
    * 'C2'  : 180-deg Z rotations (hex bolts, playing cards)
    * 'C1'  : no symmetry (aluminum fixture plate, card deck, ArUco markers)
  Both predicate fitting (Karcher mean + sample canonicalization) and online evaluation compute
  orientation residuals modulo the symmetry group so rotated/flipped nuts, washers, bolts, and
  cards never cause false predicate negatives!
- Gaussian SE(3) pose sampler for online attractor resampling during failure recovery.
- Clean semantic predicates for planning & monitoring:
    GripperOpen, Holding(obj), RelPose(ee, obj), OnSurface(obj, ref),
    ClearOf(obj, ref), StackedOn(obj, base)
  plus learned relative-pose predicates from demonstrations.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from brain.symskill.lpv_ds import (
    _extract_pose_arrays,
    frechet_mean_rotations,
    quat_to_rotmat,
    relative_pose,
    rotmat_to_quat,
    so3_exp,
    so3_log,
)
from brain.types import FIXTURE_SLOTS, PoseSE3, SymbolicGoal

# Canonical type-level symmetry defaults for our UR12e tabletop cell
DEFAULT_SYMMETRY_BY_TYPE: dict[str, str] = {
    "washer": "SO2",
    "chip": "SO2",
    "nut": "C6",
    "bolt": "C2",
    "card": "C2",
    "deck": "C1",
    "fixture": "C1",
    "aruco": "C1",
    "mat": "C1",
    "table": "C1",
    "ee": "C1",
    "tray": "C1",
    "hole": "SO2",
    "hex_pocket": "C6",
}

# Supertype membership so operators generalize across fastener/clutter/slot categories
TYPE_HIERARCHY: dict[str, set[str]] = {
    "fastener": {"bolt", "nut", "washer"},
    "manipulable": {"bolt", "nut", "washer", "chip", "card"},
    "clutter": {"card", "chip", "deck"},
    "surface": {"fixture", "mat", "table", "card", "deck", "tray"},
    "slot": {"tray", "hole", "hex_pocket"},
    "object": {
        "bolt", "nut", "washer", "chip", "card", "deck", "fixture", "aruco", "mat", "table",
        "tray", "hole", "hex_pocket",
    },
}

MAT_SURFACE_Z = 0.0025  # sim/config.py TableConfig.mat_thickness


def size_class_of(name: str) -> str:
    """Extract fastener/slot metric size class ('m6', 'm8', 'm10', or 'any')."""
    nl = name.lower()
    if "m10" in nl:
        return "m10"
    if "m8" in nl:
        return "m8"
    if "m6" in nl:
        return "m6"
    slot = FIXTURE_SLOTS.get(name)
    if slot is not None:
        return slot.size_class
    return "any"


def size_compatible(obj_name: str, slot_name: str) -> bool:
    """Check whether a fastener's metric size matches a fixture slot's size class."""
    slot = FIXTURE_SLOTS.get(slot_name)
    if slot is None or slot.size_class == "any":
        return True
    obj_sz = size_class_of(obj_name)
    return obj_sz == "any" or obj_sz == slot.size_class


def type_matches(obj_type: str, required_type: str) -> bool:
    if required_type == obj_type or required_type == "any":
        return True
    return obj_type in TYPE_HIERARCHY.get(required_type, set())


# ---------------------------------------------------------------------------
# Symmetry-Aware SO(3) Orientation Error
# ---------------------------------------------------------------------------

def _rot_z(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def canonicalize_rotation_modulo_symmetry(
    R_rel: np.ndarray,
    R_mean: np.ndarray,
    symmetry: str = "C1",
    inv_cov_ori: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find R_canon = R_rel @ R_sym closest to R_mean under object's symmetry group.

    Returns (R_canon, log_err) where log_err = so3_log(R_mean.T @ R_canon) in R^3.

    For 'SO2', maximizes tr(R_mean^T R_rel R_z(theta)) in closed form:
        theta* = atan2(M_01 - M_10, M_00 + M_11)
    where M = R_mean^T R_rel.
    For 'C2' / 'C6', evaluates all discrete rotations R_z(2*pi*k/n) and selects the minimum
    orientation distance (Mahalanobis if inv_cov_ori is provided, else geodesic angle).
    """
    sym = (symmetry or "C1").upper()
    R_rel = np.asarray(R_rel, dtype=np.float64).reshape(3, 3)
    R_mean = np.asarray(R_mean, dtype=np.float64).reshape(3, 3)

    if sym == "C1":
        err = so3_log(R_mean.T @ R_rel)
        return R_rel, err

    if sym == "SO2":
        M = R_mean.T @ R_rel
        # tr(M @ R_z(theta)) = (M00 + M11)*cos(theta) + (M01 - M10)*sin(theta) + M22
        theta_star = math.atan2(float(M[0, 1] - M[1, 0]), float(M[0, 0] + M[1, 1]))
        R_best = R_rel @ _rot_z(theta_star)
        err_best = so3_log(R_mean.T @ R_best)
        return R_best, err_best

    n_fold = {"C2": 2, "C3": 3, "C4": 4, "C6": 6}.get(sym, 1)
    if n_fold == 1:
        err = so3_log(R_mean.T @ R_rel)
        return R_rel, err

    best_score = np.inf
    R_best = R_rel
    err_best = so3_log(R_mean.T @ R_rel)
    for k in range(n_fold):
        theta = (2.0 * math.pi * k) / n_fold
        R_cand = R_rel @ _rot_z(theta)
        err = so3_log(R_mean.T @ R_cand)
        if inv_cov_ori is not None:
            score = float(err @ inv_cov_ori @ err)
        else:
            score = float(np.dot(err, err))
        if score < best_score:
            best_score = score
            R_best = R_cand
            err_best = err
    return R_best, err_best


def symmetry_orientation_distance(
    q_rel: np.ndarray,
    q_ref: np.ndarray,
    symmetry: str = "C1",
) -> float:
    """Geodesic angle (radians) between q_rel and q_ref modulo object symmetry group."""
    _, err = canonicalize_rotation_modulo_symmetry(
        quat_to_rotmat(q_rel), quat_to_rotmat(q_ref), symmetry=symmetry
    )
    return float(np.linalg.norm(err))


# ---------------------------------------------------------------------------
# Learned SE(3) Relative-Pose Gaussian Predicate (SymSkill Sec. V-B)
# ---------------------------------------------------------------------------

@dataclass
class SE3RelativePosePredicate:
    """Learned SE(3) relative-pose predicate psi(ref, target) with symmetry invariance.

    Models relative pose ^{ref}T_{target} with:
      - Translation Gaussian N(mu_pos, cov_pos) in R^3
      - Orientation Gaussian N(0, cov_ori) in tangent space around R_mean (modulo symmetry)
    Predicate holds iff:
      d_pos <= eps_pos  AND  d_ori <= eps_ori
    where d_pos, d_ori are Mahalanobis distances (with safe floor regularization on covariances).
    """

    name: str
    ref_type: str
    target_type: str
    mu_pos: np.ndarray           # (3,)
    cov_pos: np.ndarray          # (3, 3)
    mean_quat: np.ndarray        # (4,) xyzw representing R_mean
    cov_ori: np.ndarray          # (3, 3)
    eps_pos: float = 3.2         # Mahalanobis threshold in position
    eps_ori: float = 3.5         # Mahalanobis threshold in orientation
    symmetry: str = "C1"         # Symmetry of the target frame (or symmetric pair)
    max_pos_radius_m: float | None = None   # Optional hard Euclidean safety cap
    max_ori_angle_rad: float | None = None  # Optional hard geodesic angle cap
    _inv_cov_pos: np.ndarray = field(default_factory=lambda: np.eye(3), repr=False)
    _inv_cov_ori: np.ndarray = field(default_factory=lambda: np.eye(3), repr=False)
    _R_mean: np.ndarray = field(default_factory=lambda: np.eye(3), repr=False)

    def __post_init__(self) -> None:
        self.mu_pos = np.asarray(self.mu_pos, dtype=np.float64).reshape(3)
        self.cov_pos = np.asarray(self.cov_pos, dtype=np.float64).reshape(3, 3)
        self.cov_pos = 0.5 * (self.cov_pos + self.cov_pos.T) + 1e-6 * np.eye(3)
        self.mean_quat = np.asarray(self.mean_quat, dtype=np.float64).reshape(4)
        self.cov_ori = np.asarray(self.cov_ori, dtype=np.float64).reshape(3, 3)
        self.cov_ori = 0.5 * (self.cov_ori + self.cov_ori.T) + 1e-4 * np.eye(3)
        self._inv_cov_pos = np.linalg.inv(self.cov_pos)
        self._inv_cov_ori = np.linalg.inv(self.cov_ori)
        self._R_mean = quat_to_rotmat(self.mean_quat)

    def distances(
        self,
        ref_pose: Any,
        target_pose: Any,
        symmetry_override: str | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute (maha_pos, maha_ori, euclid_pos_m, geodesic_ori_rad)."""
        ref_p, ref_q = _extract_pose_arrays(ref_pose)
        tgt_p, tgt_q = _extract_pose_arrays(target_pose)
        rel_p, rel_q = relative_pose(ref_p, ref_q, tgt_p, tgt_q)

        dp = rel_p - self.mu_pos
        maha_pos = float(math.sqrt(max(0.0, float(dp @ self._inv_cov_pos @ dp))))
        euclid_pos = float(np.linalg.norm(dp))

        sym = symmetry_override if symmetry_override is not None else self.symmetry
        _, ori_err = canonicalize_rotation_modulo_symmetry(
            quat_to_rotmat(rel_q),
            self._R_mean,
            symmetry=sym,
            inv_cov_ori=self._inv_cov_ori,
        )
        maha_ori = float(math.sqrt(max(0.0, float(ori_err @ self._inv_cov_ori @ ori_err))))
        geo_ori = float(np.linalg.norm(ori_err))
        return maha_pos, maha_ori, euclid_pos, geo_ori

    def evaluate(
        self,
        ref_pose: Any,
        target_pose: Any,
        symmetry_override: str | None = None,
    ) -> bool:
        # Fast-path position rejection before expensive SO(3) log / symmetry loop
        ref_p, ref_q = _extract_pose_arrays(ref_pose)
        tgt_p, tgt_q = _extract_pose_arrays(target_pose)
        R_ref = quat_to_rotmat(ref_q)
        rel_p = R_ref.T @ (tgt_p - ref_p)
        dp = rel_p - self.mu_pos
        euclid_pos = float(np.linalg.norm(dp))
        if self.max_pos_radius_m is not None and euclid_pos > self.max_pos_radius_m:
            return False
        maha_pos_sq = float(dp @ self._inv_cov_pos @ dp)
        if maha_pos_sq > self.eps_pos * self.eps_pos:
            return False

        R_rel = R_ref.T @ quat_to_rotmat(tgt_q)
        sym = symmetry_override if symmetry_override is not None else self.symmetry
        _, ori_err = canonicalize_rotation_modulo_symmetry(
            R_rel,
            self._R_mean,
            symmetry=sym,
            inv_cov_ori=self._inv_cov_ori,
        )
        maha_ori_sq = float(ori_err @ self._inv_cov_ori @ ori_err)
        if maha_ori_sq > self.eps_ori * self.eps_ori:
            return False
        if self.max_ori_angle_rad is not None and float(np.linalg.norm(ori_err)) > self.max_ori_angle_rad:
            return False
        return True

    def sample_relative_pose(
        self,
        rng: np.random.Generator | None = None,
        scale: float = 0.65,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a relative pose ^{ref}T_{target} from the learned SE(3) Gaussian ellipsoid.

        Used during SymSkill online failure recovery to resample skill attractors (Sec. V-E).
        """
        gen = rng if rng is not None else np.random.default_rng()
        pos_sample = gen.multivariate_normal(self.mu_pos, (scale * scale) * self.cov_pos)
        ori_tangent = gen.multivariate_normal(np.zeros(3), (scale * scale) * self.cov_ori)
        # Clamp sampled tangent norm to avoid extreme flips
        ori_norm = float(np.linalg.norm(ori_tangent))
        if ori_norm > 0.35:
            ori_tangent = ori_tangent * (0.35 / ori_norm)
        R_sample = self._R_mean @ so3_exp(ori_tangent)
        return pos_sample, rotmat_to_quat(R_sample)

    @classmethod
    def fit(
        cls,
        name: str,
        ref_type: str,
        target_type: str,
        rel_positions: Sequence[np.ndarray],
        rel_quats: Sequence[np.ndarray],
        symmetry: str | None = None,
        pos_reg: float = 4e-5,   # ~6.3 mm std floor
        ori_reg: float = 0.015,  # ~7 deg std floor
        eps_pos: float = 3.2,
        eps_ori: float = 3.5,
        max_pos_radius_m: float | None = None,
        max_ori_angle_rad: float | None = None,
    ) -> SE3RelativePosePredicate:
        """Fit symmetry-aware translation and orientation Gaussians to relative-pose samples."""
        P = np.asarray(rel_positions, dtype=np.float64).reshape(-1, 3)
        Q = np.asarray(rel_quats, dtype=np.float64).reshape(-1, 4)
        if len(P) == 0:
            raise ValueError("Cannot fit SE3RelativePosePredicate on empty samples.")

        sym = symmetry if symmetry is not None else DEFAULT_SYMMETRY_BY_TYPE.get(target_type, "C1")

        mu_pos = np.mean(P, axis=0)
        if len(P) > 1:
            cov_pos = np.cov(P.T) + pos_reg * np.eye(3)
        else:
            cov_pos = pos_reg * np.eye(3)

        # Symmetry-aware iterative Karcher mean on SO(3)
        R_list = [quat_to_rotmat(q) for q in Q]
        R_mean = R_list[0].copy()
        for _ in range(5):
            aligned = [canonicalize_rotation_modulo_symmetry(R, R_mean, symmetry=sym)[0] for R in R_list]
            R_mean = frechet_mean_rotations(aligned)

        ori_errs = np.array(
            [canonicalize_rotation_modulo_symmetry(R, R_mean, symmetry=sym)[1] for R in R_list],
            dtype=np.float64,
        )
        if len(ori_errs) > 1:
            cov_ori = np.cov(ori_errs.T) + ori_reg * np.eye(3)
        else:
            cov_ori = ori_reg * np.eye(3)

        return cls(
            name=name,
            ref_type=ref_type,
            target_type=target_type,
            mu_pos=mu_pos,
            cov_pos=cov_pos,
            mean_quat=rotmat_to_quat(R_mean),
            cov_ori=cov_ori,
            eps_pos=eps_pos,
            eps_ori=eps_ori,
            symmetry=sym,
            max_pos_radius_m=max_pos_radius_m,
            max_ori_angle_rad=max_ori_angle_rad,
        )


# ---------------------------------------------------------------------------
# Scene Belief Abstraction -> Ground Symbolic State (set of atoms)
# ---------------------------------------------------------------------------

Atom = tuple[str, ...]


@dataclass
class SceneObjectView:
    """Lightweight internal object view compatible with brain.types.DetectedObject."""

    name: str
    obj_type: str
    pos: np.ndarray
    quat_xyzw: np.ndarray
    bbox_extents: np.ndarray
    symmetry: str = "C1"


def normalize_scene_objects(scene_belief: Any) -> tuple[dict[str, SceneObjectView], tuple[np.ndarray, np.ndarray], float]:
    """Extract normalized (objects_by_name, (ee_pos, ee_quat), gripper_norm) from SceneBelief or dict."""
    objs: dict[str, SceneObjectView] = {}
    if isinstance(scene_belief, dict):
        ee_p, ee_q = _extract_pose_arrays(scene_belief["ee_pose"])
        g_norm = float(scene_belief.get("gripper_norm", 0.0))
        raw_objs = scene_belief.get("objects", [])
    else:
        ee_p, ee_q = _extract_pose_arrays(scene_belief.ee_pose)
        g_norm = float(getattr(scene_belief, "gripper_norm", 0.0))
        raw_objs = getattr(scene_belief, "objects", [])

    for o in raw_objs:
        if isinstance(o, dict):
            name = str(o.get("name", o.get("id")))
            otype = str(o.get("obj_type", o.get("kind", "object")))
            pos, quat = _extract_pose_arrays(o["pose"])
            ext = np.asarray(o.get("bbox_extents", [0.02, 0.02, 0.01]), dtype=np.float64).reshape(3)
            sym = str(o.get("symmetry", DEFAULT_SYMMETRY_BY_TYPE.get(otype, "C1")))
        else:
            name = str(getattr(o, "name", getattr(o, "id", "")))
            otype = str(getattr(o, "obj_type", getattr(o, "kind", "object")))
            pos, quat = _extract_pose_arrays(o.pose)
            ext = np.asarray(getattr(o, "bbox_extents", [0.02, 0.02, 0.01]), dtype=np.float64).reshape(3)
            sym = str(getattr(o, "symmetry", DEFAULT_SYMMETRY_BY_TYPE.get(otype, "C1")))
        objs[name] = SceneObjectView(
            name=name,
            obj_type=otype,
            pos=pos,
            quat_xyzw=quat,
            bbox_extents=ext,
            symmetry=sym,
        )

    # Always ensure virtual 'mat' surface frame is present for OnSurface(obj, mat)
    if "mat" not in objs:
        objs["mat"] = SceneObjectView(
            name="mat",
            obj_type="mat",
            pos=np.array([0.0, 0.0, MAT_SURFACE_Z], dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            bbox_extents=np.array([0.56, 0.90, 0.0025], dtype=np.float64),
            symmetry="C1",
        )

    # Materialize FIXTURE_SLOTS as first-class world-frame targets whenever fixture or slot_poses exist
    slot_poses_raw = (
        scene_belief.get("slot_poses", {})
        if isinstance(scene_belief, dict)
        else getattr(scene_belief, "slot_poses", {})
    )
    fix_view = objs.get("fixture_plate")
    if fix_view is None:
        for ov in objs.values():
            if ov.obj_type == "fixture":
                fix_view = ov
                break
    fix_pose = PoseSE3(pos=fix_view.pos, quat_xyzw=fix_view.quat_xyzw) if fix_view is not None else None

    for sname, slot in FIXTURE_SLOTS.items():
        if sname in objs:
            continue
        spose: PoseSE3 | None = None
        if slot_poses_raw and sname in slot_poses_raw:
            sp, sq = _extract_pose_arrays(slot_poses_raw[sname])
            spose = PoseSE3(pos=sp, quat_xyzw=sq)
        elif fix_pose is not None:
            spose = slot.world_pose(fix_pose)
        if spose is not None:
            if slot.extents_xy is not None:
                ext = np.array([slot.extents_xy[0], slot.extents_xy[1], slot.depth_m], dtype=np.float64)
            else:
                ext = np.array([2.0 * slot.radius_m, 2.0 * slot.radius_m, slot.depth_m], dtype=np.float64)
            objs[sname] = SceneObjectView(
                name=sname,
                obj_type=slot.kind,
                pos=spose.pos,
                quat_xyzw=spose.quat_xyzw,
                bbox_extents=ext,
                symmetry=DEFAULT_SYMMETRY_BY_TYPE.get(slot.kind, "C1"),
            )

    return objs, (ee_p, ee_q), g_norm


class PredicateEvaluator:
    """Evaluates both core semantic predicates and learned SE(3) relative-pose predicates.

    Core semantic predicates:
      - ("GripperOpen",)
      - ("Holding", obj)
      - ("RelPose", "ee", obj)
      - ("OnSurface", obj, ref)        # ref in {fixture_plate, mat, card_*, card_deck}
      - ("ClearOf", obj, ref)          # obj is not covering/blocking ref (e.g., fastener clear of card)
      - ("StackedOn", obj, base)       # obj resting directly atop base (e.g. chips or fastener on fixture)
    Learned SymSkill predicates:
      - (pred.name, ref_name, target_name) for every SE3RelativePosePredicate in `learned_predicates`
    """

    def __init__(
        self,
        learned_predicates: Sequence[SE3RelativePosePredicate] = (),
        gripper_open_thresh: float = 0.25,
        holding_dist_m: float = 0.048,
        ee_near_dist_m: float = 0.040,
        clearance_margin_m: float = 0.022,
    ) -> None:
        self.learned_predicates: dict[str, SE3RelativePosePredicate] = {
            p.name: p for p in learned_predicates
        }
        self.gripper_open_thresh = gripper_open_thresh
        self.holding_dist_m = holding_dist_m
        self.ee_near_dist_m = ee_near_dist_m
        self.clearance_margin_m = clearance_margin_m
        # 2F-140 silicone pads are 70 mm long; lower pinch tip sits ~36 mm along ee +Z below TCP (tool0+0.217)
        self.pad_tip_offset_z_m = 0.036

    def _ee_to_obj_dist(self, ee_p: np.ndarray, ee_q: np.ndarray, obj_p: np.ndarray) -> float:
        """Distance from object to gripper pinch zone (min of TCP center and lower 2F-140 pad tip)."""
        d_tcp = float(np.linalg.norm(ee_p - obj_p))
        R_ee = quat_to_rotmat(ee_q)
        pinch_p = ee_p + R_ee[:, 2] * self.pad_tip_offset_z_m
        d_tip = float(np.linalg.norm(pinch_p - obj_p))
        return min(d_tcp, d_tip)

    def add_predicate(self, pred: SE3RelativePosePredicate) -> None:
        self.learned_predicates[pred.name] = pred

    def _is_on_surface(self, obj: SceneObjectView, ref: SceneObjectView) -> bool:
        if obj.name == ref.name:
            return False
        if ref.obj_type in ("mat", "table"):
            # Resting near mat height and inside mat footprint
            top_z = MAT_SURFACE_Z
            obj_bottom = float(obj.pos[2]) - 0.5 * float(obj.bbox_extents[2])
            return (
                abs(obj.pos[0]) <= 0.30
                and abs(obj.pos[1]) <= 0.47
                and -0.012 <= (obj_bottom - top_z) <= 0.018
            )
        # Transform obj center into ref's local frame so rotated fixtures/cards work accurately!
        rel_p, _ = relative_pose(ref.pos, ref.quat_xyzw, obj.pos, obj.quat_xyzw)
        hx = 0.5 * float(ref.bbox_extents[0]) + 0.006
        hy = 0.5 * float(ref.bbox_extents[1]) + 0.006
        expected_dz = 0.5 * float(ref.bbox_extents[2]) + 0.5 * float(obj.bbox_extents[2])
        return (
            abs(rel_p[0]) <= hx
            and abs(rel_p[1]) <= hy
            and (expected_dz - 0.012) <= float(rel_p[2]) <= (expected_dz + 0.022)
        )

    def _is_stacked_on(self, obj: SceneObjectView, base: SceneObjectView) -> bool:
        if obj.name == base.name or base.obj_type in ("mat", "table"):
            return False
        rel_p, _ = relative_pose(base.pos, base.quat_xyzw, obj.pos, obj.quat_xyzw)
        xy_rad = max(0.018, 0.55 * max(float(base.bbox_extents[0]), float(base.bbox_extents[1])))
        expected_dz = 0.5 * float(base.bbox_extents[2]) + 0.5 * float(obj.bbox_extents[2])
        min_dz = max(0.001, expected_dz - 0.004)
        return (
            math.hypot(float(rel_p[0]), float(rel_p[1])) <= xy_rad
            and min_dz <= float(rel_p[2]) <= (expected_dz + 0.018)
        )

    def _is_clear_of(self, obj: SceneObjectView, ref: SceneObjectView) -> bool:
        if obj.name == ref.name:
            return True
        rel_p, _ = relative_pose(ref.pos, ref.quat_xyzw, obj.pos, obj.quat_xyzw)
        hx = 0.5 * float(ref.bbox_extents[0]) + 0.5 * float(obj.bbox_extents[0]) + self.clearance_margin_m
        hy = 0.5 * float(ref.bbox_extents[1]) + 0.5 * float(obj.bbox_extents[1]) + self.clearance_margin_m
        return (abs(rel_p[0]) > hx) or (abs(rel_p[1]) > hy)

    def _is_seated_in_hole(self, obj: SceneObjectView, slot_view: SceneObjectView) -> bool:
        """Check `SeatedInHole(obj, slot)` for cylindrical bolt/washer holes (`hole_m6/m8/m10`)."""
        slot = FIXTURE_SLOTS.get(slot_view.name)
        if slot is None or slot.kind != "hole":
            return False
        if obj.obj_type not in ("bolt", "washer"):
            return False
        if not size_compatible(obj.name, slot.name):
            return False
        rel_p, rel_q = relative_pose(slot_view.pos, slot_view.quat_xyzw, obj.pos, obj.quat_xyzw)
        r_xy = math.hypot(float(rel_p[0]), float(rel_p[1]))
        rad_tol = max(slot.radius_m + 0.0055, 0.0105)
        if r_xy > rad_tol:
            return False
        R_rel = quat_to_rotmat(rel_q)
        if obj.obj_type == "washer":
            # Washer sits flat & concentric on top deck (`rel_z ~ slot.depth_m + 0.0012`)
            if not (slot.depth_m - 0.004 <= float(rel_p[2]) <= slot.depth_m + 0.009):
                return False
            return abs(float(R_rel[2, 2])) >= 0.85
        # Bolt: shank seated vertically into bore (`rel_z` between floor and deck + head)
        if not (-0.004 <= float(rel_p[2]) <= slot.depth_m + 0.013):
            return False
        # Bolt mesh has shank along local +X (upright => |R_rel[2, 0]| ~ 1) or Z-aligned (|R_rel[2, 2]| ~ 1)
        return max(abs(float(R_rel[2, 0])), abs(float(R_rel[2, 2]))) >= 0.72

    def _is_seated_in_hex_pocket(
        self,
        obj: SceneObjectView,
        slot_view: SceneObjectView,
        max_c6_deg: float = 15.0,
    ) -> bool:
        """Check `SeatedInHexPocket(obj, slot)` enforcing radial, flush recessed depth, and C6 hex-flat alignment."""
        slot = FIXTURE_SLOTS.get(slot_view.name)
        if slot is None or slot.kind != "hex_pocket":
            return False
        if obj.obj_type != "nut":
            return False
        if not size_compatible(obj.name, slot.name):
            return False
        rel_p, rel_q = relative_pose(slot_view.pos, slot_view.quat_xyzw, obj.pos, obj.quat_xyzw)
        r_xy = math.hypot(float(rel_p[0]), float(rel_p[1]))
        rad_tol = max(slot.radius_m * 0.72, 0.0055)
        if r_xy > rad_tol:
            return False
        # Require the hex nut to be genuinely recessed/flush inside the pocket cavity (NOT sitting proud
        # on top of the fixture deck at `slot.depth_m + 0.5 * nut_h` = 8.6 / 10.4 / 12.2 mm!).
        nut_h = 0.0052 if "m6" in obj.name else (0.0068 if "m8" in obj.name else 0.0084)
        max_flush_z = 0.5 * nut_h + 0.0032
        if not (-0.002 <= float(rel_p[2]) <= max_flush_z):
            return False
        # Enforce C6 hex-flat alignment modulo 60 deg AND flat tilt!
        c6_err_rad = symmetry_orientation_distance(rel_q, np.array([0.0, 0.0, 0.0, 1.0]), symmetry="C6")
        return c6_err_rad <= math.radians(max_c6_deg)

    def _is_in_tray(self, obj: SceneObjectView, slot_view: SceneObjectView) -> bool:
        """Check `InTray(obj, slot)` for fasteners inside the fixture's recessed sorting tray."""
        slot = FIXTURE_SLOTS.get(slot_view.name)
        if slot is None or slot.kind != "tray" or slot.extents_xy is None:
            return False
        if obj.obj_type not in ("bolt", "nut", "washer"):
            return False
        rel_p, _ = relative_pose(slot_view.pos, slot_view.quat_xyzw, obj.pos, obj.quat_xyzw)
        hx = 0.5 * slot.extents_xy[0] + 0.002
        hy = 0.5 * slot.extents_xy[1] + 0.002
        return (
            abs(float(rel_p[0])) <= hx
            and abs(float(rel_p[1])) <= hy
            and -0.004 <= float(rel_p[2]) <= (slot.depth_m + 0.015)
        )

    def abstract_state(
        self,
        scene_belief: Any,
        relevant_objects: Sequence[str] | None = None,
        include_learned: bool = True,
    ) -> frozenset[Atom]:
        """Compute symbolic state s = set of true ground atoms from continuous SceneBelief.

        If `relevant_objects` is provided, restricts pairwise predicates to those objects
        (plus surfaces/fixture/mat) so grounding stays O(k^2) < 1 ms even in a 56-object scene!
        """
        objs, (ee_p, ee_q), g_norm = normalize_scene_objects(scene_belief)
        atoms: set[Atom] = set()

        if relevant_objects is not None:
            rel_set = set(relevant_objects) | {"mat"}
            if "fixture_plate" in objs:
                rel_set.add("fixture_plate")
            # Keep any fixture slots referenced in relevant_objects (or if fixture_plate is relevant)
            active_objs = {k: v for k, v in objs.items() if k in rel_set}
        else:
            active_objs = objs

        gripper_open = g_norm <= self.gripper_open_thresh
        if gripper_open:
            atoms.add(("GripperOpen",))

        # Determine held object (at most one: closest manipulable object within holding_dist_m while closed)
        held_name: str | None = None
        if not gripper_open:
            best_d = self.holding_dist_m
            for name, o in active_objs.items():
                if o.obj_type in ("mat", "table", "aruco", "fixture"):
                    continue
                d = self._ee_to_obj_dist(ee_p, ee_q, o.pos)
                if d < best_d:
                    best_d = d
                    held_name = name
            if held_name is not None:
                atoms.add(("Holding", held_name))
                atoms.add(("RelPose", "ee", held_name))

        # EE relative-pose predicates (both semantic RelPose(ee, obj) and learned ee-object predicates)
        for name, o in active_objs.items():
            if o.obj_type in ("mat", "table", "aruco"):
                continue
            d_ee = self._ee_to_obj_dist(ee_p, ee_q, o.pos)
            if d_ee <= self.ee_near_dist_m:
                atoms.add(("RelPose", "ee", name))

            if include_learned:
                for pred in self.learned_predicates.values():
                    if pred.target_type == "ee" and type_matches(o.obj_type, pred.ref_type):
                        if pred.evaluate((o.pos, o.quat_xyzw), (ee_p, ee_q), symmetry_override=o.symmetry):
                            atoms.add((pred.name, name, "ee"))

        # Object-surface, slot-seating, stacking, clearance, and learned object-object predicates
        surface_objs = [o for o in active_objs.values() if o.obj_type in ("fixture", "mat", "table", "card", "deck")]
        slot_objs = [o for o in active_objs.values() if o.obj_type in ("tray", "hole", "hex_pocket")]
        manip_objs = [o for o in active_objs.values() if o.obj_type in ("bolt", "nut", "washer", "chip", "card")]

        for o in manip_objs:
            if o.name == held_name:
                continue
            # Generalized 3D resting-posture predicates (enables SymSkill reorientation planning for unknown tasks!)
            R_o = quat_to_rotmat(o.quat_xyzw)
            if o.obj_type == "nut":
                if abs(float(R_o[2, 2])) < 0.45:
                    atoms.add(("OnEdge", o.name))
                else:
                    atoms.add(("FlatResting", o.name))
            elif o.obj_type == "bolt":
                # Body +X points toward hex head: R_o[2, 0] < -0.55 => standing/leaning head-down (needs lay-flat/flip)
                if float(R_o[2, 0]) < -0.55:
                    atoms.add(("StandingInverted", o.name))
                elif abs(float(R_o[2, 0])) < 0.35:
                    atoms.add(("FlatResting", o.name))
            elif o.obj_type == "washer":
                if abs(float(R_o[2, 2])) >= 0.70:
                    atoms.add(("FlatResting", o.name))
                else:
                    atoms.add(("OnEdge", o.name))
            # Competition fixture slot predicates: SeatedInHole, SeatedInHexPocket, InTray
            for sl in slot_objs:
                if sl.obj_type == "hole" and self._is_seated_in_hole(o, sl):
                    atoms.add(("SeatedInHole", o.name, sl.name))
                elif sl.obj_type == "hex_pocket" and self._is_seated_in_hex_pocket(o, sl):
                    atoms.add(("SeatedInHexPocket", o.name, sl.name))
                elif sl.obj_type == "tray" and self._is_in_tray(o, sl):
                    atoms.add(("InTray", o.name, sl.name))
            on_non_mat = False
            for ref in surface_objs:
                if ref.name == o.name or ref.obj_type in ("mat", "table"):
                    continue
                if self._is_on_surface(o, ref):
                    atoms.add(("OnSurface", o.name, ref.name))
                    on_non_mat = True
                if self._is_clear_of(o, ref):
                    atoms.add(("ClearOf", o.name, ref.name))
            # Check mat placement (resting on mat and not on fixture)
            if not on_non_mat and "mat" in active_objs and self._is_on_surface(o, active_objs["mat"]):
                atoms.add(("OnSurface", o.name, "mat"))

            # Stacking among chips or fasteners on top of other objects
            for base in active_objs.values():
                if base.name == o.name or base.obj_type in ("mat", "table", "aruco"):
                    continue
                if self._is_stacked_on(o, base):
                    atoms.add(("StackedOn", o.name, base.name))

            # Learned object-object relative-pose predicates
            if include_learned:
                for pred in self.learned_predicates.values():
                    if pred.target_type == "ee":
                        continue
                    if not type_matches(o.obj_type, pred.target_type):
                        continue
                    for ref in active_objs.values():
                        if ref.name == o.name or not type_matches(ref.obj_type, pred.ref_type):
                            continue
                        if pred.evaluate((ref.pos, ref.quat_xyzw), (o.pos, o.quat_xyzw), symmetry_override=o.symmetry):
                            atoms.add((pred.name, ref.name, o.name))

        # Also add ClearOf(held_obj, ref) while holding an object lifted away from ref
        if held_name is not None and held_name in active_objs:
            ho = active_objs[held_name]
            for ref in surface_objs:
                if ref.name != held_name and ref.obj_type not in ("mat", "table"):
                    if self._is_clear_of(ho, ref) or float(ho.pos[2] - ref.pos[2]) > 0.04:
                        atoms.add(("ClearOf", held_name, ref.name))

        return frozenset(atoms)

    def check_atom(self, atom: Atom, scene_belief: Any) -> bool:
        """Fast single-atom check without grounding the entire 56-object scene."""
        objs, (ee_p, ee_q), g_norm = normalize_scene_objects(scene_belief)
        pname = atom[0]
        if pname == "GripperOpen":
            return g_norm <= self.gripper_open_thresh
        if pname == "Holding":
            if g_norm <= self.gripper_open_thresh or atom[1] not in objs:
                return False
            return self._ee_to_obj_dist(ee_p, ee_q, objs[atom[1]].pos) <= self.holding_dist_m
        if pname == "RelPose" and len(atom) == 3 and atom[1] == "ee":
            if atom[2] not in objs:
                return False
            return self._ee_to_obj_dist(ee_p, ee_q, objs[atom[2]].pos) <= self.ee_near_dist_m
        if pname == "OnSurface" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            # Not resting on surface if currently held
            if g_norm > self.gripper_open_thresh and self._ee_to_obj_dist(ee_p, ee_q, objs[atom[1]].pos) <= self.holding_dist_m:
                return False
            return self._is_on_surface(objs[atom[1]], objs[atom[2]])
        if pname == "StackedOn" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            return self._is_stacked_on(objs[atom[1]], objs[atom[2]])
        if pname == "ClearOf" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            return self._is_clear_of(objs[atom[1]], objs[atom[2]])
        if pname == "SeatedInHole" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            if g_norm > self.gripper_open_thresh and self._ee_to_obj_dist(ee_p, ee_q, objs[atom[1]].pos) <= self.holding_dist_m:
                return False
            return self._is_seated_in_hole(objs[atom[1]], objs[atom[2]])
        if pname == "SeatedInHexPocket" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            if g_norm > self.gripper_open_thresh and self._ee_to_obj_dist(ee_p, ee_q, objs[atom[1]].pos) <= self.holding_dist_m:
                return False
            return self._is_seated_in_hex_pocket(objs[atom[1]], objs[atom[2]])
        if pname == "InTray" and len(atom) == 3:
            if atom[1] not in objs or atom[2] not in objs:
                return False
            if g_norm > self.gripper_open_thresh and self._ee_to_obj_dist(ee_p, ee_q, objs[atom[1]].pos) <= self.holding_dist_m:
                return False
            return self._is_in_tray(objs[atom[1]], objs[atom[2]])
        if pname in self.learned_predicates and len(atom) == 3:
            pred = self.learned_predicates[pname]
            ref_name, tgt_name = atom[1], atom[2]
            if ref_name not in objs:
                return False
            ref_o = objs[ref_name]
            if tgt_name == "ee":
                return pred.evaluate((ref_o.pos, ref_o.quat_xyzw), (ee_p, ee_q), symmetry_override=ref_o.symmetry)
            if tgt_name not in objs:
                return False
            tgt_o = objs[tgt_name]
            return pred.evaluate((ref_o.pos, ref_o.quat_xyzw), (tgt_o.pos, tgt_o.quat_xyzw), symmetry_override=tgt_o.symmetry)
        return False


# ---------------------------------------------------------------------------
# Continuous Competition Seating Precision Metric in [0, 1]
# ---------------------------------------------------------------------------

def compute_seating_precision_details(
    scene_belief: Any,
    goal: SymbolicGoal | Sequence[Atom],
    evaluator: PredicateEvaluator | None = None,
) -> dict[str, Any]:
    """Compute per-atom continuous seating precision in [0, 1] for competition scoring.

    Measures exact radial, depth, and orientation precision (including exact C6 hex-flat
    alignment for `SeatedInHexPocket` and vertical shank / flat washer alignment for
    `SeatedInHole`), returning both overall mean `precision` and per-atom breakdown.
    """
    ev = evaluator or PredicateEvaluator()
    atoms: list[Atom] = (
        [tuple(a) for a in goal.target_atoms]
        if isinstance(goal, SymbolicGoal)
        else [tuple(a) for a in goal]
    )
    if not atoms:
        return {"precision": 1.0, "satisfied_fraction": 1.0, "all_satisfied": True, "per_atom": {}}

    objs, (ee_p, ee_q), g_norm = normalize_scene_objects(scene_belief)
    per_atom: dict[str, dict[str, Any]] = {}
    scores: list[float] = []
    satisfied_count = 0

    for atom in atoms:
        key = f"{atom[0]}({', '.join(atom[1:])})" if len(atom) > 1 else atom[0]
        pname = atom[0]

        if pname in ("SeatedInHole", "SeatedInHexPocket", "InTray") and len(atom) == 3:
            obj_name, slot_name = atom[1], atom[2]
            if obj_name not in objs or slot_name not in objs or slot_name not in FIXTURE_SLOTS:
                per_atom[key] = {"precision": 0.0, "satisfied": False, "reason": "missing_object_or_slot"}
                scores.append(0.0)
                continue

            obj = objs[obj_name]
            slot_view = objs[slot_name]
            slot = FIXTURE_SLOTS[slot_name]

            # Still held in gripper -> not seated yet
            is_held = g_norm > ev.gripper_open_thresh and ev._ee_to_obj_dist(ee_p, ee_q, obj.pos) <= ev.holding_dist_m
            if is_held:
                per_atom[key] = {"precision": 0.0, "satisfied": False, "reason": "still_held"}
                scores.append(0.0)
                continue

            rel_p, rel_q = relative_pose(slot_view.pos, slot_view.quat_xyzw, obj.pos, obj.quat_xyzw)
            R_rel = quat_to_rotmat(rel_q)
            r_xy = math.hypot(float(rel_p[0]), float(rel_p[1]))

            if pname == "SeatedInHole":
                sat = ev._is_seated_in_hole(obj, slot_view)
                if not size_compatible(obj_name, slot_name):
                    prec = 0.0
                    ori_err_deg = 90.0
                else:
                    p_xy = float(np.clip(1.0 - max(0.0, r_xy - 0.001) / 0.010, 0.0, 1.0))
                    if obj.obj_type == "washer":
                        z_ideal = slot.depth_m + 0.0012
                        ori_err_rad = math.acos(float(np.clip(abs(R_rel[2, 2]), 0.0, 1.0)))
                    else:
                        z_ideal = slot.depth_m + 0.003
                        align_cos = max(abs(float(R_rel[2, 0])), abs(float(R_rel[2, 2])))
                        ori_err_rad = math.acos(float(np.clip(align_cos, 0.0, 1.0)))
                    ori_err_deg = math.degrees(ori_err_rad)
                    p_z = float(np.clip(1.0 - max(0.0, abs(float(rel_p[2]) - z_ideal) - 0.002) / 0.012, 0.0, 1.0))
                    p_ori = float(np.clip(1.0 - max(0.0, ori_err_deg - 2.0) / 28.0, 0.0, 1.0))
                    prec = (0.45 * p_xy + 0.30 * p_z + 0.25 * p_ori) if r_xy <= max(slot.radius_m + 0.012, 0.018) else 0.0
                per_atom[key] = {
                    "precision": round(prec, 4),
                    "satisfied": bool(sat),
                    "radial_mm": round(r_xy * 1000.0, 2),
                    "ori_err_deg": round(ori_err_deg, 2),
                }
                scores.append(prec)
                satisfied_count += int(bool(sat))

            elif pname == "SeatedInHexPocket":
                sat = ev._is_seated_in_hex_pocket(obj, slot_view)
                c6_err_deg = math.degrees(
                    symmetry_orientation_distance(rel_q, np.array([0.0, 0.0, 0.0, 1.0]), symmetry="C6")
                )
                if not size_compatible(obj_name, slot_name):
                    prec = 0.0
                else:
                    nut_h = 0.0052 if "m6" in obj_name else (0.0068 if "m8" in obj_name else 0.0084)
                    z_ideal = 0.5 * nut_h
                    p_xy = float(np.clip(1.0 - max(0.0, r_xy - 0.0008) / 0.008, 0.0, 1.0))
                    p_z = float(np.clip(1.0 - max(0.0, abs(float(rel_p[2]) - z_ideal) - 0.0015) / 0.009, 0.0, 1.0))
                    p_c6 = float(np.clip(1.0 - max(0.0, c6_err_deg - 1.5) / 18.0, 0.0, 1.0))
                    prec = (0.35 * p_xy + 0.25 * p_z + 0.40 * p_c6) if r_xy <= max(slot.radius_m * 1.4, 0.014) else 0.0
                per_atom[key] = {
                    "precision": round(prec, 4),
                    "satisfied": bool(sat),
                    "radial_mm": round(r_xy * 1000.0, 2),
                    "c6_err_deg": round(c6_err_deg, 2),
                }
                scores.append(prec)
                satisfied_count += int(bool(sat))

            else:  # InTray
                sat = ev._is_in_tray(obj, slot_view)
                assert slot.extents_xy is not None
                hx, hy = 0.5 * slot.extents_xy[0], 0.5 * slot.extents_xy[1]
                # Full precision when comfortably inside recessed tray walls on floor
                margin_x = hx - abs(float(rel_p[0]))
                margin_y = hy - abs(float(rel_p[1]))
                in_z = -0.004 <= float(rel_p[2]) <= (slot.depth_m + 0.015)
                if margin_x >= 0.0 and margin_y >= 0.0 and in_z:
                    wall_score = float(np.clip(min(margin_x, margin_y) / 0.006, 0.75, 1.0))
                    z_score = float(np.clip(1.0 - max(0.0, float(rel_p[2]) - 0.009) / 0.012, 0.5, 1.0))
                    prec = 0.65 * wall_score + 0.35 * z_score
                else:
                    prec = 0.0
                per_atom[key] = {
                    "precision": round(prec, 4),
                    "satisfied": bool(sat),
                    "rel_xy_mm": [round(float(rel_p[0]) * 1000.0, 1), round(float(rel_p[1]) * 1000.0, 1)],
                }
                scores.append(prec)
                satisfied_count += int(bool(sat))
        else:
            sat = ev.check_atom(atom, scene_belief)
            prec = 1.0 if sat else 0.0
            per_atom[key] = {"precision": prec, "satisfied": bool(sat)}
            scores.append(prec)
            satisfied_count += int(bool(sat))

    return {
        "precision": float(np.clip(np.mean(scores), 0.0, 1.0)),
        "satisfied_fraction": satisfied_count / max(1, len(atoms)),
        "all_satisfied": satisfied_count == len(atoms),
        "per_atom": per_atom,
    }


def compute_seating_precision(
    scene_belief: Any,
    goal: SymbolicGoal | Sequence[Atom],
    evaluator: PredicateEvaluator | None = None,
) -> float:
    """Return continuous seating precision in `[0.0, 1.0]` for the competition scoring formula."""
    return float(compute_seating_precision_details(scene_belief, goal, evaluator=evaluator)["precision"])
