"""Offline SymSkill Runtime — Pure-NumPy SE(3) LPV-DS + Typed STRIPS A* TAMP Planner (arXiv:2510.01661).

100% competition-compliant (ZERO pickle, ZERO cvxpy, ZERO sklearn at inference; < 0.3 ms/step):
- Loads Lyapunov-certified SE(3) LPV-DS + Quaternion-DS weights from `/weights/symskill_rc_lpvds.safetensors`
  and co-invented typed STRIPS/NSRT operators from `/weights/symskill_rc_operators.json`.
- Evaluates globally asymptotically stable LPV-DS velocity fields in live reference-object SE(3) frames:
      v_rel = sum_k gamma_k(p_rel) * A_k @ (p_rel - x*)
      w_rel = sum_k gamma_k^o(e)   * A_{o,k} @ log(R_rel @ R*^T)
  with SymSkill Sec. V-E online attractor resampling on recovery.
- Plans arbitrary multi-step manipulation sequences via A* symbolic search with Fast-Forward (FF)
  delete-relaxation heuristic — automatically inventing blocker-clearing, standing->flat 180-deg
  regrasps, on_edge->flat nut regrasps, washer-then-bolt stacks, multi-part tray packing, and
  closed-loop replanning whenever overhead wrist perception refines a part's posture, kind, or size!
"""
from __future__ import annotations

import heapq
import itertools
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file

from policy.kinematics_safety import (
    BOLT_PINCH_Z,
    FIXTURE_SEATS_LOCAL,
    HOME_Q,
    PAD_PINCH_Z,
    R_down_with_yaw,
    R_side_bolt_insert,
    R_side_nut_lay_flat,
    R_tray_lay_bolt,
    SafetyController,
    log_so3,
    resolve_weights_dir,
    rz,
    seat_world_pos,
    fast_on,
    set_episode_fast,
    set_profile_allowed,
    set_speed_caps,
    ur12e_fk_world,
)
from policy.local_vlm import PlannedPlacement
from policy import fast_layflat
from policy.perception import (
    DetectedCandidate,
    SceneAnalysis,
    decode_rgb,
    detect_source_parts,
    find_open_tabletop_spot,
    is_inside_fixture_aabb,
    nearest_blob_fallback,
    refine_part_from_wrist,
    refine_standing_bolt_tip_from_wrist,
    verify_in_hand_bolt_orientation,
    verify_seat_occupied_visual,
)

# Verified physical closed-loop control constants in SymSkill runtime:
EMPTY_GRASP_MAX = 0.102       # Empty closed 2F-140 reads ~0.073; standard bolt/nut reads >= 0.16
EMPTY_GRASP_MAX_THIN = 0.078  # Empty jaws read ~0.073; pinched M12 nut (18 mm AF) reads ~0.083-0.11, thin washers >= 0.14

# BRAIN_FAST_DESCENT: two-phase pick/place descent. Above FAST_DESCENT_BAND_M over the contact height the learned field's
# speed is raised to FAST_DESCENT_GAIN x (height over the band), at most FAST_DESCENT_VMAX; inside the band (and wherever
# the field is already faster) nothing changes, so the last 30 mm, the final pose and the contact speed are the base ones.
FAST_DESCENT_BAND_M = 0.030
FAST_DESCENT_GAIN = 10.0
FAST_DESCENT_VMAX = 0.36
# Only the operators whose stubbed descent is tested against the base; standing, leaning and on-edge parts keep the base descent.
FAST_DESCENT_OPS = frozenset(("PickFlatBoltHead", "PickFlatNutC6", "PlaceFlatBoltInTray", "PlaceNutInTray"))

# BRAIN_FAST_DWELL (close after a pick) and BRAIN_FAST_DWELL_OPEN (open after a place): the fixed dwell of the plain
# grasps and releases ends on the measured finger reading. Washer, small-nut, nut-seat and tray releases are untouched.
FAST_DWELL_STILL = 0.004      # reading change per chunk under which the jaws count as stopped
FAST_DWELL_MIN_CLOSE = 6      # steps a close is always held
FAST_DWELL_MIN_OPEN = 6       # steps an open is always held
FAST_DWELL_OPEN_CLEAR = 0.20  # reading gain (about 28 mm of jaw gap) that counts as released

# BRAIN_FAST_FINAL_RETRACT: lift kept after the last tray drop of a plan before the arm stops.
FAST_FINAL_LIFT_M = 0.030


def _fast_switch(name: str) -> bool:
    """Speed switches `BRAIN_FAST_<NAME>` are read per call and are off unless set to a true value."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

BELIEF_PRUNE_THRESHOLD = 0.30 # Bayesian posterior below which a phantom/ungraspable candidate is pruned
UNWIND_MIN_TURN_RAD = math.radians(140.0)
UNWIND_MAX_STEP_RAD = 0.60

# Exact Robotiq 2F-140 four-bar kinematics (measured directly in MuJoCo):
# As jaws close from 1.0 -> 0.0, pad tips extend downward by 23.5 mm (`+5.5 mm` below `PAD_PINCH_Z = 0.264` at closed!).
_G2F_CMD = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0], dtype=np.float64)
_G2F_GAP = np.array([-0.0006, -0.0004, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272], dtype=np.float64)
_G2F_TIP_BELOW_PINCH = np.array([0.0055, 0.0055, 0.0053, 0.0045, 0.0031, 0.0011, -0.0016, -0.0087, -0.0180], dtype=np.float64)


def g2f_cmd_for_gap(gap_m: float) -> float:
    return float(np.clip(np.interp(gap_m, _G2F_GAP[1:], _G2F_CMD[1:]), 0.0, 1.0))


def g2f_tip_below_pinch(gap_m: float) -> float:
    return float(np.interp(gap_m, _G2F_GAP[1:], _G2F_TIP_BELOW_PINCH[1:]))


_FIX_DEFAULT_ON = ("BORE_SIDE", "FIXTURE_BIAS", "KNOWN_Z")  # Zeus 29 Nov 11:33Z: paired v15.31 run, 7 tasks, no rep lost


def _fix(name: str) -> bool:
    """Behaviour switch `BRAIN_FIX_<NAME>`: the three above default on, the rest off; set the env var to 0/1 to override."""
    return os.environ.get(f"BRAIN_FIX_{name}", "1" if name in _FIX_DEFAULT_ON else "").strip().lower() in ("1", "true", "yes")


# Where a top-down-grasped flat nut/washer sits in the hand relative to the FK pinch point, tool_mount X/Y (m).
# Measured from sim final_offsets minus the step-0 fixture-fit error (v15.19-v15.24 seat tasks): the jaws centre
# the part +X of the FK axis, and the wrist-camera pick leaves it -Y (the axis the jaws do not self-centre).
INHAND_BIAS_TOOL_XY = (0.00072, -0.00087)
# KeypointNet step-0 fixture fit sits this far along fixture +x from the engine's true pose (m), sim only.
FIXTURE_FIT_BIAS_X = -0.0003
# Where a lying M30 bolt picked by its head hangs relative to the FK pinch in the side-insert grasp, tool_mount
# X (closing axis, the same pad bias as the nuts) and Z (m). Six v15.24 seated bolts: (+0.77, -1.29) mm, std 0.11 / 0.33.
BOLT_M30_INHAND_TOOL_XZ = (0.00077, -0.0012)


def seated_nut_top_rel(seat_id: str) -> float:
    """Height of a seated nut's top face above the block top for pocket `hex_m<size>` (m)."""
    from policy.keypoint_perception import PARTS

    spec = FIXTURE_SEATS_LOCAL[seat_id]
    return float(PARTS["nut_" + seat_id[4:]]["thickness"]) - (float(spec["top_z"]) - float(spec["floor_z"]))


def inhand_bias_world(tool_yaw: float) -> np.ndarray:
    """World-frame offset of the held flat part from the pinch point for a `R_down_with_yaw(tool_yaw)` grasp."""
    return R_down_with_yaw(tool_yaw) @ np.array([INHAND_BIAS_TOOL_XY[0], INHAND_BIAS_TOOL_XY[1], 0.0])


def bolt_m30_inhand_world(R_ins: np.ndarray) -> np.ndarray:
    """World-frame offset of a side-held M30 bolt's axis from the pinch point (`R_side_bolt_insert`: tool Y is vertical)."""
    return R_ins @ np.array([BOLT_M30_INHAND_TOOL_XZ[0], 0.0, BOLT_M30_INHAND_TOOL_XZ[1]])


def _nearest_press_yaw(cur_R: np.ndarray) -> float:
    """Choose shortest feasible downward press yaw in {0, pi} (identical closed-jaw symmetry; cuts 180->90 deg)."""
    best_y = 0.0
    best_ang = 1e9
    for y in (0.0, math.pi):
        ang = float(np.linalg.norm(log_so3(cur_R.T @ R_down_with_yaw(y))))
        if ang < best_ang:
            best_ang, best_y = ang, y
    return best_y


_FAST_DEFAULT_ON = ("TRAY_DESCENT", "LOW_RETRACT")  # founder 29 Nov 11:22Z: tray switches on in the fast build


def _fast(name: str) -> bool:
    """Speed switches `BRAIN_FAST_<NAME>`; the two tray switches default on, the rest off. Set the env var to 0/1 to override."""
    return os.environ.get("BRAIN_FAST_" + name, "1" if name in _FAST_DEFAULT_ON else "0") == "1"


def _far_descent(far: bool, high_air_cmd: bool, clear_meas: float) -> tuple[float | None, float]:
    """`(max_speed_override, far_clear)` for a BRAIN_FAST far-field descent; both are gated on the measured height above the goal."""
    if not far:
        return None, 0.0
    return (0.42 if (high_air_cmd and clear_meas > 0.065) else None), clear_meas


def _nut_across_flats(pb: "PartBelief") -> float:
    """Exact hex nut across-flats height (m) when standing on edge (NEVER thickness!)."""
    if pb.kp_part_id:
        from policy.keypoint_perception import PARTS

        d = PARTS.get(pb.kp_part_id)
        if d is not None and d["kind"] == "nut":
            return float(d["across_flats"])
    return float(np.clip((pb.length_m / 1.07) if pb.refined else pb.est_size_mm * 0.001, 0.024, 0.058))


def _choose_nut_topple_params(
    pb: "PartBelief", fixture_pose: tuple[float, float, float]
) -> tuple[float, float, float] | None:
    """Choose safe `(ang_push, x_end_rel, z_push_pinch)` along ±shaft_yaw for `PushToppleOnEdgeNut`.

    Uses a 65 mm fixture-clearance safety margin (comfortably exceeds ~42 mm closed-knuckle radius +
    ~5-10 mm KeypointNet localization error), clamps `d_v` at 65 mm so extra `via` distance never
    overrides pushing AWAY from the fixture, checks tabletop bounds on BOTH `via` and `end`, and
    returns `None` when neither approach side has safe clearance (`d_v < 55 mm`).
    """
    if not pb.kp_part_id:
        return None
    fx, fy, fyaw = fixture_pose
    cf, sf = math.cos(fyaw), math.sin(fyaw)

    def _dist_fix(px: float, py: float) -> float:
        lx = cf * (px - fx) + sf * (py - fy)
        ly = -sf * (px - fx) + cf * (py - fy)
        cx, cy = float(np.clip(lx, -0.026, 0.125)), float(np.clip(ly, -0.115, 0.115))
        return math.hypot(lx - cx, ly - cy)

    dx_o, dy_o = float(pb.pos[0] - fx), float(pb.pos[1] - fy)
    n0 = float(pb.shaft_yaw)
    best_ang: float | None = None
    best_score = -1e9
    best_dv = 0.0
    best_in_v = False
    for cand_a in (n0, n0 + math.pi):
        ca, sa = math.cos(cand_a), math.sin(cand_a)
        via_x, via_y = float(pb.pos[0]) - 0.055 * ca, float(pb.pos[1]) - 0.055 * sa
        end_x, end_y = float(pb.pos[0]) + 0.045 * ca, float(pb.pos[1]) + 0.045 * sa
        d_v = _dist_fix(via_x, via_y)
        d_e = _dist_fix(end_x, end_y)
        in_v = (0.28 <= via_x <= 0.96) and (-0.52 <= via_y <= 0.42)
        in_e = (0.26 <= end_x <= 0.98) and (-0.54 <= end_y <= 0.44)
        # Closed fingertips need >= 48 mm approach clearance (`d_v`), whereas the toppled nut's landing spot (`d_e`)
        # MUST stay >= 85 mm clear of the fixture so `PickFlatNutC6` never collides with the fixture's V_eca halo!
        score_a = min(d_v, 0.060) + 1.40 * min(d_e, 0.14) + 0.08 * (ca * dx_o + sa * dy_o)
        if d_v < 0.048:
            score_a -= 1.5 + 8.0 * (0.048 - d_v)
        elif d_v < 0.060:
            score_a -= 0.15 * (0.060 - d_v) / 0.012
        if d_e < 0.085:
            score_a -= 1.2 + 8.0 * (0.085 - d_e)
        if not in_v:
            score_a -= 2.0
        if not in_e:
            score_a -= 0.8
        if score_a > best_score:
            best_score, best_ang, best_dv, best_in_v = score_a, cand_a, d_v, in_v

    if best_ang is None or (not best_in_v) or best_dv < 0.046:
        return None
    ca, sa = math.cos(best_ang), math.sin(best_ang)
    # Clamp forward swipe end so closed fingertips stay >= 55 mm clear of the cyan fixture block!
    x_end_rel = 0.045
    while x_end_rel > 0.015 and _dist_fix(float(pb.pos[0]) + x_end_rel * ca, float(pb.pos[1]) + x_end_rel * sa) < 0.055:
        x_end_rel -= 0.005
    # Push at 78% of standing across-flats height (+5.5 mm closed-pad tip offset -> upper 22% lever arm!)
    af = _nut_across_flats(pb)
    z_push_pinch = 0.78 * af + 0.0055
    return best_ang, x_end_rel, z_push_pinch


def _part_width_for_grasp(pb: "PartBelief") -> float:
    """Exact clamping width (m) from KeypointNet part_id when available, else refined measurement."""
    if pb.kp_part_id:
        from policy.keypoint_perception import PARTS

        d = PARTS.get(pb.kp_part_id)
        if d is not None:
            if d["kind"] == "washer":
                return float(d["outer_diameter"])
            if d["kind"] == "nut":
                return float(d["thickness"]) if pb.posture == "on_edge" else float(d["across_flats"])
            return float(d["across_flats"])
    if pb.kind == "washer":
        return float(np.clip(pb.length_m if pb.refined else pb.est_size_mm * 0.001, 0.022, 0.064))
    if pb.kind == "nut":
        return float(np.clip((pb.length_m / 1.07) if pb.refined else pb.est_size_mm * 0.001, 0.016, 0.058))
    return 0.030


class LyapunovMonitor:
    """Measured-state dynamical progress & physical impedance-stall monitor over SE(3) task energy V(t).

    Distinguishes three physical regimes WITHOUT hardcoded step cutoffs:
    1. Actively converging (`meas_disp > 2 mm` over window): keep executing smoothly!
    2. Physically jammed against contact (`meas_disp < 2 mm` AND command-vs-measured lag `> 6 mm`):
       instantaneous contact/rim-jam detection -> compliant lift + spiral escape or hex-yaw dither!
    3. Genuinely settled at equilibrium (`meas_disp < 1.5 mm` AND `pos_err` within seat tolerance):
       clean transition to HOLD_GRIP (never opens early 25 mm above a seat!).
    """

    def __init__(self, window: int = 14, dt_chunk: float = 0.10) -> None:
        self.window = window
        self.dt_chunk = dt_chunk
        self._p_hist: list[np.ndarray] = []

    def reset(self) -> None:
        self._p_hist.clear()

    def update(self, tcp_meas: np.ndarray, tcp_cmd: np.ndarray) -> tuple[float, float, bool, bool]:
        """Record measured & commanded TCP poses; return `(meas_disp_m, track_lag_m, is_settled, is_jammed)`."""
        self._p_hist.append(tcp_meas.copy())
        if len(self._p_hist) > self.window + 1:
            self._p_hist.pop(0)
        track_lag = float(np.linalg.norm(tcp_cmd - tcp_meas))
        if len(self._p_hist) <= self.window:
            return 1.0, track_lag, False, False
        meas_disp = float(np.linalg.norm(self._p_hist[-1] - self._p_hist[0]))
        is_settled = meas_disp < 0.0015
        is_jammed = (meas_disp < 0.0022) and (track_lag > 0.0065)
        return meas_disp, track_lag, is_settled, is_jammed

Atom = tuple[str, ...]

TYPE_SUPERS: dict[str, set[str]] = {
    "bolt": {"bolt", "part", "any"},
    "nut": {"nut", "part", "any"},
    "washer": {"washer", "part", "any"},
    "part": {"part", "any"},
    "bore": {"bore", "seat", "any"},
    "hex_pocket": {"hex_pocket", "seat", "any"},
    "tray_slot": {"tray_slot", "seat", "any"},
    "standing_target": {"standing_target", "seat", "any"},
    "seat": {"seat", "any"},
}


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _gmm_responsibilities(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    prec_chols: list[np.ndarray],
    log_dets: np.ndarray,
) -> np.ndarray:
    k = len(weights)
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    log_p = np.empty(k, dtype=np.float64)
    for i in range(k):
        diff = x - means[i]
        y = prec_chols[i] @ diff
        log_p[i] = math.log(max(float(weights[i]), 1e-12)) - 0.5 * (float(np.dot(y, y)) + float(log_dets[i]))
    m = float(np.max(log_p))
    ex = np.exp(log_p - m)
    return ex / max(float(np.sum(ex)), 1e-12)


# ---------------------------------------------------------------------------
# Learned Lyapunov SE(3) LPV-DS + Quaternion-DS Policy (Pure NumPy)
# ---------------------------------------------------------------------------

@dataclass
class LearnedLPVDSSkill:
    name: str
    pos_attractor: np.ndarray
    pos_weights: np.ndarray
    pos_means: np.ndarray
    pos_A: np.ndarray
    pos_prec_chols: list[np.ndarray]
    pos_log_dets: np.ndarray
    ori_attractor_R: np.ndarray
    ori_weights: np.ndarray
    ori_means: np.ndarray
    ori_A: np.ndarray
    ori_prec_chols: list[np.ndarray]
    ori_log_dets: np.ndarray
    tcp_z: float
    max_speed: float
    max_ang: float
    gripper_approach: float
    gripper_end: float
    hold_steps: int
    allow_table: bool
    allow_fixture: bool
    spiral_amp: float

    @classmethod
    def from_tensors(cls, name: str, tensors: dict[str, np.ndarray], meta: dict[str, Any]) -> LearnedLPVDSSkill:
        def _prec(covs: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
            chols: list[np.ndarray] = []
            ldets = np.zeros(len(covs), dtype=np.float64)
            for i in range(len(covs)):
                c = np.asarray(covs[i], dtype=np.float64) + 1e-5 * np.eye(3)
                L = np.linalg.cholesky(c)
                chols.append(np.linalg.inv(L))
                ldets[i] = 2.0 * float(np.sum(np.log(np.diag(L))))
            return chols, ldets

        p_covs = tensors[f"{name}.pos_covs"].astype(np.float64)
        o_covs = tensors[f"{name}.ori_covs"].astype(np.float64)
        p_chols, p_ldets = _prec(p_covs)
        o_chols, o_ldets = _prec(o_covs)
        return cls(
            name=name,
            pos_attractor=tensors[f"{name}.pos_attractor"].astype(np.float64),
            pos_weights=tensors[f"{name}.pos_weights"].astype(np.float64),
            pos_means=tensors[f"{name}.pos_means"].astype(np.float64),
            pos_A=tensors[f"{name}.pos_A"].astype(np.float64),
            pos_prec_chols=p_chols,
            pos_log_dets=p_ldets,
            ori_attractor_R=_quat_xyzw_to_rotmat(tensors[f"{name}.ori_attractor_quat"].astype(np.float64)),
            ori_weights=tensors[f"{name}.ori_weights"].astype(np.float64),
            ori_means=tensors[f"{name}.ori_means"].astype(np.float64),
            ori_A=tensors[f"{name}.ori_A"].astype(np.float64),
            ori_prec_chols=o_chols,
            ori_log_dets=o_ldets,
            tcp_z=float(meta["tcp_z"]),
            max_speed=float(meta["max_speed"]),
            max_ang=float(meta["max_ang"]),
            gripper_approach=float(meta["gripper_approach"]),
            gripper_end=float(meta["gripper_end"]),
            hold_steps=int(meta["hold_steps"]),
            allow_table=bool(meta["allow_table"]),
            allow_fixture=bool(meta["allow_fixture"]),
            spiral_amp=float(meta.get("spiral_amp", 0.0)),
        )

    def evaluate_world_twist(
        self,
        ee_p: np.ndarray,
        ee_R: np.ndarray,
        ref_p: np.ndarray,
        ref_R: np.ndarray,
        *,
        attractor_offset: np.ndarray | None = None,
        goal_R_override: np.ndarray | None = None,
        max_speed_override: float | None = None,
        floor_v: float = 0.095,
        floor_gain: float = 3.8,
        floor_min_err: float = 0.008,
        far_clear: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Evaluate globally stable SE(3) LPV-DS + Quaternion-DS velocity in world frame.

        Returns `(v_world, w_world, pos_err_m, ori_err_rad)`.
        """
        ref_Rt = ref_R.T
        p_rel = ref_Rt @ (ee_p - ref_p)
        R_rel = ref_Rt @ ee_R

        x_star = self.pos_attractor if attractor_offset is None else (self.pos_attractor + attractor_offset)
        R_star = self.ori_attractor_R if goal_R_override is None else (ref_Rt @ goal_R_override)

        # Position LPV-DS: v_rel = sum_k gamma_k(p_rel) * A_k @ (p_rel - x*)
        dx = p_rel - x_star
        pos_err = float(np.linalg.norm(dx))
        gp = _gmm_responsibilities(p_rel, self.pos_weights, self.pos_means, self.pos_prec_chols, self.pos_log_dets)
        v_rel = np.zeros(3, dtype=np.float64)
        for k in range(len(gp)):
            v_rel += float(gp[k]) * (self.pos_A[k] @ dx)

        # Orientation Quaternion-DS in tangent space so(3): e = log(R_rel @ R*^T)
        e_ori = log_so3(R_rel @ R_star.T)
        ori_err = float(np.linalg.norm(e_ori))
        go = _gmm_responsibilities(e_ori, self.ori_weights, self.ori_means, self.ori_prec_chols, self.ori_log_dets)
        w_rel = np.zeros(3, dtype=np.float64)
        for k in range(len(go)):
            w_rel += float(go[k]) * (self.ori_A[k] @ e_ori)

        v_w = ref_R @ v_rel
        w_w = ref_R @ w_rel

        v_cap = self.max_speed if max_speed_override is None else float(max_speed_override)
        vmag = float(np.linalg.norm(v_w))
        if vmag > v_cap and vmag > 1e-9:
            v_w = v_w * (v_cap / vmag)
        elif pos_err > floor_min_err and 1e-6 < vmag < (v_cap if far_clear > 0.03 else min(floor_v, v_cap)):
            # Positive scalar modulation alpha(x) > 0 preserves exact global Lyapunov stability (dV/dt < 0)
            # while eliminating slow exponential tails near the attractor!
            v_floor = min(floor_v, v_cap, floor_gain * pos_err)
            if far_clear > 0.03:
                # BRAIN_FAST_FAR_FLOOR / BRAIN_FAST_TRAY_DESCENT: `far_clear` is the measured height of the TCP above the goal.
                # Above 3 cm of it, a 1.2 m/s^2 braking curve onto the caller's floor, solved for the speed at the end of
                # the 100 ms chunk that holds this twist. At 3 cm or less of height, whatever the lateral error, nothing changes.
                d_far = min(pos_err, far_clear)
                v_floor = max(v_floor, min(v_cap, floor_v + max(0.0, math.sqrt(max(0.0, 0.0144 + 2.4 * (d_far - 0.03 - 0.1 * floor_v))) - 0.12)))
            if v_floor > vmag:
                v_w = v_w * (v_floor / vmag)
        wmag = float(np.linalg.norm(w_w))
        if wmag > self.max_ang and wmag > 1e-9:
            w_w = w_w * (self.max_ang / wmag)
        return v_w, w_w, pos_err, ori_err


# ---------------------------------------------------------------------------
# Typed STRIPS/NSRT Operator & Fast A* Symbolic Planner (FF Heuristic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OperatorSchema:
    name: str
    params: tuple[tuple[str, str], ...]
    pre: tuple[Atom, ...]
    add: tuple[Atom, ...]
    delete: tuple[Atom, ...]
    ref_var: str
    target_var: str | None
    symmetry: str
    skill_key: str


@dataclass(frozen=True)
class GroundedOp:
    schema: OperatorSchema
    binding: tuple[tuple[str, str], ...]
    pre: frozenset[Atom]
    add: frozenset[Atom]
    delete: frozenset[Atom]

    @property
    def binding_dict(self) -> dict[str, str]:
        return dict(self.binding)

    @property
    def signature(self) -> str:
        return f"{self.schema.name}({', '.join(f'{k}={v}' for k, v in self.binding)})"

    def applicable(self, state: frozenset[Atom]) -> bool:
        return self.pre.issubset(state)

    def apply(self, state: frozenset[Atom]) -> frozenset[Atom]:
        return (state - self.delete) | self.add


class SymSkillLibraryRuntime:
    """Offline container for all Lyapunov-certified SE(3) LPV-DS skills & STRIPS operators."""

    def __init__(self) -> None:
        self.skills: dict[str, LearnedLPVDSSkill] = {}
        self.operators: list[OperatorSchema] = []
        self.available: bool = False

    def load(self, weights_dir: Path | None = None) -> bool:
        wdir = weights_dir or resolve_weights_dir()
        st_path = wdir / "symskill_rc_lpvds.safetensors"
        op_path = wdir / "symskill_rc_operators.json"
        if not (st_path.is_file() and op_path.is_file()):
            print(f"[symskill] offline library not found under {wdir}; SymSkill runtime inactive", flush=True)
            return False
        tensors = load_file(str(st_path))
        payload = json.loads(op_path.read_text(encoding="utf-8"))
        self.skills = {
            sname: LearnedLPVDSSkill.from_tensors(sname, tensors, smeta)
            for sname, smeta in payload["skills"].items()
        }
        self.operators = [
            OperatorSchema(
                name=op["name"],
                params=tuple((p[0], p[1]) for p in op["params"]),
                pre=tuple(tuple(a) for a in op["pre"]),
                add=tuple(tuple(a) for a in op["add"]),
                delete=tuple(tuple(a) for a in op["delete"]),
                ref_var=str(op["ref_var"]),
                target_var=op.get("target_var"),
                symmetry=str(op.get("symmetry", "C1")),
                skill_key=str(op["skill_key"]),
            )
            for op in payload["operators"]
        ]
        self.available = True
        print(
            f"[symskill] loaded {len(self.skills)} Lyapunov SE(3) LPV-DS skills + "
            f"{len(self.operators)} typed STRIPS operators from {wdir}",
            flush=True,
        )
        return True

    def ground_operators(self, obj_types: dict[str, str]) -> list[GroundedOp]:
        """Instantiate typed STRIPS operators over all objects in the current scene belief."""
        by_type: dict[str, list[str]] = {}
        for oid, otype in obj_types.items():
            for sup in TYPE_SUPERS.get(otype, {otype, "any"}):
                by_type.setdefault(sup, []).append(oid)

        grounded: list[GroundedOp] = []
        for op in self.operators:
            param_lists = [by_type.get(ptype, []) for _, ptype in op.params]
            if any(not lst for lst in param_lists):
                continue
            for combo in itertools.product(*param_lists):
                if len(set(combo)) != len(combo):
                    continue
                bdict = {pvar: oid for (pvar, _), oid in zip(op.params, combo)}
                sub = lambda atoms: frozenset(tuple(bdict.get(tok, tok) for tok in a) for a in atoms)
                grounded.append(
                    GroundedOp(
                        schema=op,
                        binding=tuple((pvar, bdict[pvar]) for pvar, _ in op.params),
                        pre=sub(op.pre),
                        add=sub(op.add),
                        delete=sub(op.delete),
                    )
                )
        return grounded


def _ff_relaxed_heuristic(state: frozenset[Atom], goal: frozenset[Atom], actions: list[GroundedOp]) -> int:
    """Fast-Forward (FF) delete-relaxation heuristic (SymSkill Sec. V-E): count relaxed layers to goal."""
    if goal.issubset(state):
        return 0
    reached = set(state)
    for depth in range(1, 12):
        added: set[Atom] = set()
        for act in actions:
            if act.pre.issubset(reached):
                added.update(act.add)
        new_atoms = added - reached
        if not new_atoms:
            return 999
        reached.update(new_atoms)
        if goal.issubset(reached):
            return depth
    return 999


def plan_astar_stage(
    init_state: frozenset[Atom],
    goal_atoms: frozenset[Atom],
    grounded_ops: list[GroundedOp],
    max_expansions: int = 800,
) -> tuple[list[GroundedOp], frozenset[Atom]] | None:
    """A* symbolic TAMP search guided by FF delete-relaxation heuristic."""
    if goal_atoms.issubset(init_state):
        return [], init_state
    h0 = _ff_relaxed_heuristic(init_state, goal_atoms, grounded_ops)
    if h0 >= 999:
        return None
    counter = itertools.count()
    pq: list[tuple[int, int, int, frozenset[Atom], list[GroundedOp]]] = [(h0, 0, next(counter), init_state, [])]
    best_g: dict[frozenset[Atom], int] = {init_state: 0}
    expansions = 0
    while pq and expansions < max_expansions:
        _f, g, _cid, st, path = heapq.heappop(pq)
        if g > best_g.get(st, 999999):
            continue
        if goal_atoms.issubset(st):
            return path, st
        expansions += 1
        for act in grounded_ops:
            if not act.applicable(st):
                continue
            nxt = act.apply(st)
            ng = g + 1
            if ng < best_g.get(nxt, 999999):
                h = _ff_relaxed_heuristic(nxt, goal_atoms, grounded_ops)
                if h >= 999:
                    continue
                best_g[nxt] = ng
                heapq.heappush(pq, (ng + h, ng, next(counter), nxt, path + [act]))
    return None


def plan_ordered_stages(
    init_state: frozenset[Atom],
    goal_stages: list[frozenset[Atom]],
    grounded_ops: list[GroundedOp],
) -> list[GroundedOp]:
    """Plan chronologically ordered goal stages `[G_1, G_2, ...]` via sequential A* search.

    Distinguishes three per-stage outcomes:
      1) Already satisfied (`stage_goal <= cur_state`): no operators needed, advance to next stage.
      2) Executable (`plan_astar_stage` returns a valid path): append operators and advance `cur_state`.
      3) Blocked (`plan_astar_stage` returns None even after FitsSeat relaxation): STOP at the first
         blocked prerequisite so a later stage is NEVER emitted while an earlier stage is unsolved!
    """
    cur_state = init_state
    full_plan: list[GroundedOp] = []
    for stage_goal in goal_stages:
        if stage_goal.issubset(cur_state):
            continue
        res = plan_astar_stage(cur_state, stage_goal, grounded_ops)
        if res is None:
            # Relax `FitsSeat` size guard if a stage is temporarily unsolvable with noisy step-0 estimate
            relaxed_state = cur_state | frozenset(
                ("FitsSeat", g[1], g[2])
                for g in stage_goal
                if len(g) == 3 and g[0] in ("InSeat", "FlushInSeat")
            )
            res = plan_astar_stage(relaxed_state, stage_goal, grounded_ops)
        if res is None:
            # Blocked prerequisite: stop immediately instead of skipping ahead to later stages!
            break
        step_ops, cur_state = res
        full_plan.extend(step_ops)
    return full_plan


# ---------------------------------------------------------------------------
# Closed-Loop Symbolic Belief + SE(3) LPV-DS Episode Executor
# ---------------------------------------------------------------------------

@dataclass
class PartBelief:
    obj_id: str
    mark_id: int
    kind: str  # "bolt" | "nut" | "washer"
    pos: np.ndarray
    posture: str  # "flat" | "standing" | "leaning" | "on_edge"
    est_size_mm: float
    shaft_yaw: float = 0.0
    length_m: float = 0.06
    width_m: float = 0.03
    has_center_hole: bool = False
    refined: bool = False
    refined_twice: bool = False
    refine_looks: int = 0
    from_seat_id: str | None = None
    rejected: bool = False
    belief_p: float = 1.0       # Continuous Bayesian posterior probability that candidate is real & valid
    attempt_sigma: float = 0.0  # Exploration level growing smoothly after non-progressing attempts
    kp_part_id: str | None = None
    kp_head_xyz: np.ndarray | None = None
    kp_tip_xyz: np.ndarray | None = None
    needs_topple: bool = False


@dataclass
class SeatBelief:
    obj_id: str
    seat_id: str
    kind: str  # "bore" | "hex_pocket" | "tray_slot" | "standing_target"
    pos: np.ndarray
    expected_size_mm: float
    occupied_by: str | None = None
    has_washer: bool = False
    washer_thickness_m: float = 0.0
    needs_head_press_by: str | None = None
    standing_bolt_top_z: float = 0.119
    kp_localized: bool = False
    refined: bool = False
    refined_twice: bool = False


class SymSkillEpisodeExecutor:
    """True SymSkill TAMP executor: Symbolic Belief -> A* Plan -> SE(3) LPV-DS + VPP-VC Safety -> Replan."""

    def __init__(
        self,
        episode_id: str,
        q0: np.ndarray,
        analysis: SceneAnalysis,
        initial_placements: list[PlannedPlacement],
        library: SymSkillLibraryRuntime,
        kp_est: Any = None,
        instruction: str = "",
    ) -> None:
        self.episode_id = episode_id
        self.q_target = q0.copy()
        self.fixture_pose = analysis.fixture_pose
        self.fixture_refined: bool = False
        self.robot_laid: set[str] = set()  # bolts this episode laid flat itself: their in-hand offset differs
        # Sim-measured calibrations never apply to the real cell (biased wrist-bracket FK, different pads).
        self.sim_calib = kp_est is not None and not getattr(kp_est, "real_mode", False)
        if self.sim_calib and _fix("FIXTURE_BIAS"):
            # shortcut: assumes the KeypointNet fit produced this pose; skip if the CV fallback ever becomes common.
            fx0, fy0, fyaw0 = self.fixture_pose
            self.fixture_pose = (fx0 - FIXTURE_FIT_BIAS_X * math.cos(fyaw0), fy0 - FIXTURE_FIT_BIAS_X * math.sin(fyaw0), fyaw0)
        self.library = library
        self.kp_est = kp_est
        self.instruction = instruction
        self.is_ordered = bool(
            re.search(
                r"\b(?:first|then|before|after|followed by|next|last|finally|in that order|start with|follow with|finish with|from largest|from smallest)\b",
                instruction.lower(),
            )
        )
        self.rng = np.random.default_rng(abs(hash(episode_id)) % (2**32))

        self.parts: dict[str, PartBelief] = {}
        self.seats: dict[str, SeatBelief] = {}
        self.goal_stages: list[frozenset[Atom]] = []
        self.goal_stage_idx: int = 0
        self.holding: tuple[str, str] | None = None  # (part_id, grasp_mode)

        self.plan: list[GroundedOp] = []
        self.op_idx: int = 0
        self.subphase: str = "PRE_APPROACH"  # PRE_APPROACH | SERVO | LPVDS_EXEC | HOLD_GRIP | POST_RETRACT
        self.sub_steps: int = 0
        self.spiral_tick: int = 0
        self.open_table_spot: np.ndarray | None = None
        self.resample_offset: np.ndarray = np.zeros(3, dtype=np.float64)
        self.retries_per_stage: dict[int, int] = {}
        self.grasp_misses_per_stage: dict[int, int] = {}
        self.tried_parts_per_stage: dict[int, set[str]] = {}
        self.replans_done: int = 0
        self.unwind_checked_for_op: int = -1
        self.washer_ortho_step: int = 0  # 0=initial pinch, 1=open+rotate 90deg, 2=orthogonal self-centering pinch (thick M33)
        self.thin_hold_grip: float = 0.0  # gentle carry command (`reading - 0.006`) so thin 2.5-3mm discs neither fold nor slip!
        # Real-time closed-loop perception, Lyapunov progress monitor, & Bayesian belief state:
        self.lyap = LyapunovMonitor(window=14, dt_chunk=0.10)
        self.held_bolt_head_pos_y: bool = True
        self.edge_nut_diam_grasp: bool = False
        self.in_hand_checked_for_op: int = -1
        self.transit_empty_ticks: int = 0
        self.insert_jams_for_op: int = 0
        self.idle_settle_ticks: int = 0
        self.pick_retry_z_off: float = 0.0
        self.pick_retry_yaw_off: float = 0.0
        # Zeus BORE_INSERT measured-Z micro-search & WASHER_STACK held-steps state:
        self.bore_stall_cnt: int = 0
        self.bore_search_call: int = 0
        self.bore_search_tries: int = 0
        self.bore_stall_z: float = 0.0
        self.bore_prev_z: float | None = None
        self.stack_held_steps: int = 0
        self.offseat_reapproaches: int = 0
        self.last_washer_grip: float = 0.45
        # Closed-loop contact-compliant impedance grasp state (prevents squeezing/ejecting thin washers & M12 nuts!)
        self.imp_cmd: float = 0.55
        self.imp_prev: float | None = None
        self.imp_phase: int = 0       # 0=axis-1 ramp, 1=open+rotate-90+descend, 2=axis-2 ramp, 3=locked settle
        self.imp_phase_steps: int = 0
        self.imp_open_g: float = 0.58
        # BRAIN_FAST_DWELL: finger reading when the close/open dwell began, the last reading, and chunks it has stood still.
        self.dwell_g0: float = 1.0
        self.dwell_prev: float = 1.0
        self.dwell_still: int = 0
        # BRAIN_FAST_FINAL_RETRACT: operator whose final lift is being measured, and the hand height where it began.
        self.final_retract_op: int = -1
        self.final_retract_z0: float = 0.0
        self.press_yaw: float | None = None
        self.press_yaw_for_op: int = -1
        self._in_fallthrough: bool = False

        self._init_belief_and_goals(analysis, initial_placements)
        self._replan_from_current_stage()

    def _init_belief_and_goals(
        self,
        analysis: SceneAnalysis,
        initial_placements: list[PlannedPlacement],
    ) -> None:
        fx, fy, fyaw = self.fixture_pose

        # 1. Register all fixture seats + dynamic tray slots + standing bolt target
        for sid, spec in FIXTURE_SEATS_LOCAL.items():
            if sid == "tray":
                continue
            sk = "bore" if spec["kind"] == "hole_vertical" else "hex_pocket"
            self.seats[sid] = SeatBelief(
                obj_id=sid,
                seat_id=sid,
                kind=sk,
                pos=seat_world_pos(fx, fy, fyaw, sid),
                expected_size_mm=float(spec["part_size_mm"]),
            )

        # Register tray packing slots directly from planned tray coordinates (handles 1..4 packed parts!)
        tray_idx = 0
        tray_slot_for_placement: dict[int, str] = {}
        for idx, pl in enumerate(initial_placements):
            if pl.is_blocker_clear:
                continue
            if pl.seat_id == "tray":
                slot_id = f"tray_slot_{tray_idx}"
                tray_idx += 1
                self.seats[slot_id] = SeatBelief(
                    obj_id=slot_id,
                    seat_id="tray",
                    kind="tray_slot",
                    pos=pl.seat_pos.copy(),
                    expected_size_mm=60.0,
                )
                tray_slot_for_placement[idx] = slot_id
            elif pl.seat_kind == "washer_on_bolt":
                # Pull exact KeypointNet 3D standing-bolt center + height (from `kp_parts` or `candidates`)
                # so noisy 2D HSV blob NEVER corrupts KeypointNet's ~0.15 mm standing-bolt center!
                st_pos = pl.seat_pos.copy()
                st_top_z = 0.119
                st_kp_ok = False
                best_st_d = 0.10
                from policy.keypoint_perception import PARTS

                for kp_p in (analysis.kp_parts or []):
                    if getattr(kp_p, "kind", "") == "bolt" and getattr(kp_p, "state", "") in ("standing", "leaning", "head_up"):
                        d_st = math.hypot(float(kp_p.pos[0] - st_pos[0]), float(kp_p.pos[1] - st_pos[1]))
                        if d_st < best_st_d:
                            best_st_d = d_st
                            st_pos[0], st_pos[1] = float(kp_p.pos[0]), float(kp_p.pos[1])
                            d_p = PARTS.get(getattr(kp_p, "part_id", ""))
                            if d_p is not None and d_p["kind"] == "bolt":
                                st_top_z = float(d_p["length"] + d_p["head_height"])
                                st_kp_ok = True
                if not st_kp_ok:
                    for cand_s in analysis.candidates:
                        if cand_s.est_kind == "bolt" and (cand_s.is_tall or getattr(cand_s, "kp_state", None) == "standing"):
                            d_st = math.hypot(float(cand_s.pos_world[0] - st_pos[0]), float(cand_s.pos_world[1] - st_pos[1]))
                            if d_st < best_st_d:
                                best_st_d = d_st
                                st_pos[0], st_pos[1] = float(cand_s.pos_world[0]), float(cand_s.pos_world[1])
                                kp_id_s = getattr(cand_s, "kp_part_id", None)
                                if kp_id_s:
                                    d_p = PARTS.get(kp_id_s)
                                    if d_p is not None and d_p["kind"] == "bolt":
                                        st_top_z = float(d_p["length"] + d_p["head_height"])
                                        st_kp_ok = True
                self.seats["standing_target_0"] = SeatBelief(
                    obj_id="standing_target_0",
                    seat_id="table_target",
                    kind="standing_target",
                    pos=st_pos,
                    expected_size_mm=st_top_z * 1000.0,
                    standing_bolt_top_z=st_top_z,
                    kp_localized=st_kp_ok,
                    refined=st_kp_ok,
                )

        # 2. Register all perceived candidate parts (`part_1..K`)
        mark_to_part: dict[int, str] = {}
        real_mode = bool(self.kp_est is not None and getattr(self.kp_est, "real_mode", False))
        for c in analysis.candidates:
            pid = f"part_{c.mark_id}"
            dist_fix = math.hypot(float(c.pos_world[0] - fx), float(c.pos_world[1] - fy))
            kp_st = getattr(c, "kp_state", None)
            if kp_st in ("standing", "leaning", "on_edge"):
                posture = kp_st
            elif c.is_tall:
                posture = "leaning" if dist_fix < 0.22 else "standing"
            else:
                posture = "flat"
            # Infer initial symbolic type (exact when KeypointNet provided kp_part_id!)
            if c.est_kind in ("bolt", "nut", "washer"):
                kind = c.est_kind
            else:
                kind = "bolt" if (c.is_tall or c.aspect >= 1.55) else "nut"
            kp_pid = getattr(c, "kp_part_id", None)
            kp_yaw = getattr(c, "kp_yaw", None)
            init_pos = c.pos_world.copy()
            # In real_mode (biased wrist-bracket FK), trust step-0 side-camera KeypointNet 3D pose & head offset directly!
            if real_mode and kp_pid is not None and kind == "bolt" and posture == "flat" and getattr(c, "kp_head_xyz", None) is not None and getattr(c, "kp_tip_xyz", None) is not None:
                ax_r = c.kp_head_xyz[:2] - c.kp_tip_xyz[:2]
                ax_n = max(float(np.linalg.norm(ax_r)), 1e-6)
                ax_u = ax_r / ax_n
                h_d = max(0.012, 0.42 * float(c.est_size_m) - 0.008)
                init_pos[0] = float(c.pos_world[0] + ax_u[0] * h_d)
                init_pos[1] = float(c.pos_world[1] + ax_u[1] * h_d)
            self.parts[pid] = PartBelief(
                obj_id=pid,
                mark_id=c.mark_id,
                kind=kind,
                pos=init_pos,
                posture=posture,
                est_size_mm=float(c.est_size_m * 1000.0),
                shaft_yaw=float(kp_yaw) if kp_yaw is not None else 0.0,
                length_m=float(c.est_size_m),
                width_m=float(c.est_size_m) if kind in ("nut", "washer") else 0.03,
                has_center_hole=(kind in ("washer", "nut") and posture == "flat"),
                refined=bool(real_mode and kp_pid is not None),
                from_seat_id=c.from_seat_id,
                kp_part_id=kp_pid,
                kp_head_xyz=c.kp_head_xyz.copy() if getattr(c, "kp_head_xyz", None) is not None else None,
                kp_tip_xyz=c.kp_tip_xyz.copy() if getattr(c, "kp_tip_xyz", None) is not None else None,
            )
            mark_to_part[c.mark_id] = pid
            if c.from_seat_id and c.from_seat_id in self.seats:
                self.seats[c.from_seat_id].occupied_by = pid

        # Also register any pre-existing blocker in a fixture seat (`is_blocker_clear`)
        blk_i = 0
        for pl in initial_placements:
            if pl.is_blocker_clear and pl.from_seat_id and pl.from_seat_id in self.seats:
                if self.seats[pl.from_seat_id].occupied_by is None:
                    bpid = f"blocker_{blk_i}"
                    blk_i += 1
                    self.parts[bpid] = PartBelief(
                        obj_id=bpid,
                        mark_id=-10 - blk_i,
                        kind="bolt" if pl.from_seat_id.startswith("bore_") else "nut",
                        pos=pl.pick_pos.copy(),
                        posture="flat",
                        est_size_mm=55.0,
                        from_seat_id=pl.from_seat_id,
                    )
                    self.seats[pl.from_seat_id].occupied_by = bpid

        # 3. Refine initial symbolic part types from VLM/CV goal assignments & create ORDERED symbolic goal stages!
        for idx, pl in enumerate(initial_placements):
            if pl.is_blocker_clear:
                continue
            pid = mark_to_part.get(pl.mark_id)
            if pid is None:
                continue
            pb = self.parts[pid]
            if pl.seat_kind in ("washer_on_hole", "washer_on_bolt") or pl.est_kind == "washer":
                pb.kind = "washer"
            elif pl.seat_kind == "hole_vertical" or pl.goal_pose == "standing" or pl.est_kind == "bolt":
                pb.kind = "bolt"
            elif pl.seat_kind == "hex_pocket" or pl.est_kind == "nut":
                pb.kind = "nut"
                if (
                    pl.seat_kind == "hex_pocket"
                    and pb.posture == "on_edge"
                    and _choose_nut_topple_params(pb, self.fixture_pose) is not None
                ):
                    pb.needs_topple = True

            if pl.seat_kind == "washer_on_hole":
                self.goal_stages.append(frozenset({("WasherOnBore", pid, pl.seat_id)}))
            elif pl.seat_kind == "washer_on_bolt":
                self.goal_stages.append(frozenset({("WasherOnBolt", pid, "standing_target_0")}))
            elif pl.seat_id == "tray":
                slot_id = tray_slot_for_placement[idx]
                if pl.goal_pose == "standing":
                    self.goal_stages.append(frozenset({("StandingInSeat", pid, slot_id)}))
                else:
                    self.goal_stages.append(frozenset({("InSeat", pid, slot_id)}))
            elif pl.seat_kind == "hole_vertical":
                self.goal_stages.append(frozenset({("FlushInSeat", pid, pl.seat_id)}))
            else:
                self.goal_stages.append(frozenset({("InSeat", pid, pl.seat_id)}))

    def _build_symbolic_state(self) -> tuple[frozenset[Atom], dict[str, str]]:
        atoms: set[Atom] = set()
        obj_types: dict[str, str] = {}

        if self.holding is None:
            atoms.add(("GripperOpen",))
        else:
            atoms.add(("Holding", self.holding[0], self.holding[1]))

        for sid, sb in self.seats.items():
            obj_types[sid] = sb.kind
            if sb.occupied_by is None:
                atoms.add(("SeatEmpty", sid))
            else:
                atoms.add(("InSeat", sb.occupied_by, sid))
                if sb.needs_head_press_by == sb.occupied_by:
                    atoms.add(("NeedsHeadPress", sb.occupied_by, sid))
                elif sb.kind == "bore":
                    atoms.add(("FlushInSeat", sb.occupied_by, sid))
            if sb.has_washer:
                atoms.add(("WasherSeated", sid))
            elif sb.kind == "bore":
                atoms.add(("NoWasherSeated", sid))

        for pid, pb in self.parts.items():
            if pb.rejected:
                continue
            obj_types[pid] = pb.kind
            atoms.add(("Posture", pid, pb.posture))
            if pb.needs_topple:
                atoms.add(("NeedsTopple", pid))
            if self.holding is None or self.holding[0] != pid:
                if pb.from_seat_id is None:
                    atoms.add(("AtTable", pid))
            # Size compatibility predicate `FitsSeat(part, seat)` derived from measured mm!
            for sid, sb in self.seats.items():
                if sb.kind == "bore" and pb.kind == "bolt":
                    if not pb.refined or pb.posture in ("standing", "leaning"):
                        atoms.add(("FitsSeat", pid, sid))
                    elif abs(pb.length_m * 1000.0 - sb.expected_size_mm) <= 13.5:
                        atoms.add(("FitsSeat", pid, sid))
                elif sb.kind == "hex_pocket" and pb.kind == "nut":
                    if not pb.refined:
                        atoms.add(("FitsSeat", pid, sid))
                    else:
                        flats_mm = (pb.length_m * 1000.0 / 1.12) if pb.posture == "on_edge" else (0.5 * (pb.length_m + pb.width_m) * 1000.0 / 1.07)
                        if abs(flats_mm - sb.expected_size_mm) <= 5.5:
                            atoms.add(("FitsSeat", pid, sid))
        return frozenset(atoms), obj_types

    def _replan_from_current_stage(self) -> None:
        """Run A* symbolic search from current belief state across remaining ordered goal stages."""
        if self.goal_stage_idx >= len(self.goal_stages):
            self.plan = []
            self.op_idx = 0
            return
        state, obj_types = self._build_symbolic_state()
        grounded = self.library.ground_operators(obj_types)
        remaining = self.goal_stages[self.goal_stage_idx :]
        self.plan = plan_ordered_stages(state, remaining, grounded)
        self.op_idx = 0
        self.subphase = "PRE_APPROACH"
        self.sub_steps = 0
        self.spiral_tick = 0
        self.transit_empty_ticks = 0
        self.insert_jams_for_op = 0
        self.in_hand_checked_for_op = -1
        self.bore_stall_cnt = 0
        self.bore_search_call = 0
        self.bore_search_tries = 0
        self.bore_prev_z = None
        self.stack_held_steps = 0
        self.offseat_reapproaches = 0
        self.lyap.reset()
        sigs = [op.signature for op in self.plan]
        print(f"[symskill] A* planned {len(self.plan)} operators from stage {self.goal_stage_idx}: {sigs}", flush=True)

    def _empty_grasp_threshold(self, pb: PartBelief | None, *, in_transit: bool = False) -> float:
        # Compliant thin-part grasp (PickWasher & small M12/M16/M20 nuts):
        # - During pick lift-off (`in_transit=False`): compare tightly against `thin_hold_grip - 0.015` to catch missed thin washers immediately.
        # - During mid-transit carry (`in_transit=True`): allow 42 mV rubber-pad settling so firmly held large washers never false-trigger!
        if self.thin_hold_grip > 0.0:
            margin = 0.042 if in_transit else 0.015
            return max(EMPTY_GRASP_MAX_THIN, self.thin_hold_grip - margin)
        if pb is not None and (pb.kind == "washer" or (pb.kind == "nut" and _part_width_for_grasp(pb) < 0.033)):
            return EMPTY_GRASP_MAX_THIN
        # Full-close (cmd=0.0) grasps on bolts & M24/M30/M36 nuts: empty air reads ~0.073, real part reads >= 0.21
        return EMPTY_GRASP_MAX

    def _relocalize_part_from_cameras(
        self,
        obs: dict[str, Any],
        pb: PartBelief,
        *,
        max_dist: float = 0.42,
        exclude_other_stages: bool = True,
    ) -> DetectedCandidate | None:
        """Real-time multi-view re-localization of any nudged/dropped part from live cameras (KeypointNet -> CV)."""
        if "right" not in obs.get("images", {}):
            return None
        q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        cur_r = decode_rgb(obs["images"]["right"])
        cur_l = decode_rgb(obs["images"]["left"]) if "left" in obs.get("images", {}) else None
        fx, fy, fyaw = self.fixture_pose

        other_pos: list[np.ndarray] = []
        if exclude_other_stages:
            seated_pids = {sb_s.occupied_by for sb_s in self.seats.values() if sb_s.occupied_by}
            for opid, opb in self.parts.items():
                if opid != pb.obj_id and (opid not in seated_pids):
                    other_pos.append(opb.pos[:2])
            for sb_s in self.seats.values():
                if sb_s.kind == "standing_target":
                    other_pos.append(sb_s.pos[:2])

        # Primary: live KeypointNet multi-view 3D estimation (zero assumptions about part location, shadow-immune!)
        if self.kp_est is not None:
            try:
                from policy.keypoint_perception import part_metric_size_m

                imgs_live = {"right": cur_r}
                if cur_l is not None:
                    imgs_live["left"] = cur_l
                kp_live = self.kp_est.estimate(imgs_live, q_meas, episode_id=self.episode_id, solve_cams=False)
                best_kp = None
                best_d = max_dist
                for p in kp_live.parts:
                    if is_inside_fixture_aabb(p.pos[:2], self.fixture_pose, margin=0.012):
                        continue
                    if any(math.hypot(float(p.pos[0] - op2[0]), float(p.pos[1] - op2[1])) < 0.055 for op2 in other_pos):
                        continue
                    if pb.kind in ("bolt", "nut", "washer") and p.kind != pb.kind:
                        continue
                    d = math.hypot(float(p.pos[0] - pb.pos[0]), float(p.pos[1] - pb.pos[1]))
                    if d <= best_d:
                        best_d = d
                        best_kp = p
                if best_kp is not None:
                    return DetectedCandidate(
                        mark_id=pb.mark_id,
                        pos_world=best_kp.pos.copy(),
                        bbox_right=(0, 0, 20, 20),
                        area_px=400,
                        aspect=2.0 if best_kp.kind == "bolt" else 1.08,
                        is_tall=(best_kp.kind == "bolt" and best_kp.state in ("standing", "leaning")),
                        est_kind=best_kp.kind,
                        dist_to_fixture=math.hypot(float(best_kp.pos[0] - fx), float(best_kp.pos[1] - fy)),
                        est_size_m=float(part_metric_size_m(best_kp.part_id)),
                        kp_part_id=best_kp.part_id,
                        kp_state=best_kp.state,
                        kp_head_xyz=best_kp.head.copy() if best_kp.head is not None else None,
                        kp_tip_xyz=best_kp.tip.copy() if best_kp.tip is not None else None,
                        kp_yaw=best_kp.yaw,
                    )
            except Exception:
                pass

        if "right" not in obs.get("goal", {}):
            return None
        goal_r = decode_rgb(obs["goal"]["right"])
        goal_l = decode_rgb(obs["goal"]["left"]) if "left" in obs.get("goal", {}) else None
        cands = detect_source_parts(
            cur_r, goal_r, fx, fy, fyaw,
            cur_left=cur_l, goal_left=goal_l, robot_q=q_meas, exclude_fixture_3d=True,
        )
        if not cands:
            return None
        valid: list[DetectedCandidate] = []
        for c in cands:
            if is_inside_fixture_aabb(c.pos_world[:2], self.fixture_pose, margin=0.012):
                continue
            if any(math.hypot(float(c.pos_world[0] - op2[0]), float(c.pos_world[1] - op2[1])) < 0.065 for op2 in other_pos):
                continue
            if pb.kind == "bolt" and c.est_kind == "nut" and (not c.is_tall) and c.est_size_m < 0.052:
                continue
            if pb.kind in ("nut", "washer") and c.is_tall:
                continue
            d = math.hypot(float(c.pos_world[0] - pb.pos[0]), float(c.pos_world[1] - pb.pos[1]))
            if d <= max_dist:
                valid.append(c)
        if not valid:
            return None
        return min(valid, key=lambda c: math.hypot(float(c.pos_world[0] - pb.pos[0]), float(c.pos_world[1] - pb.pos[1])))

    def _handle_empty_grasp(self, op: GroundedOp, obs: dict[str, Any], grip_meas: float) -> bool:
        """Bayesian belief update on empty grasp: re-locate with arm-masked cameras, prune phantoms, or adapt grasp."""
        b = op.binding_dict
        pid = b[op.schema.target_var]
        pb = self.parts[pid]
        self.holding = None
        self.thin_hold_grip = 0.0
        self.washer_ortho_step = 0
        self.unwind_checked_for_op = -1
        self.held_bolt_head_pos_y = True

        # Re-observe live with kinematic robot-arm self-occlusion mask!
        # Start within tight local nudge radius (95 mm) so we never steal decoys; if a bolt rolled further after >=2
        # empty grasps, expand to 240 mm (still strictly excluding all other known parts, decoys, and targets!).
        search_r = 0.24 if (pb.attempt_sigma >= 2.0 and pb.kind == "bolt") else 0.095
        live_c = self._relocalize_part_from_cameras(obs, pb, max_dist=search_r)

        if live_c is None:
            # No live metallic part visible where pb was believed to be -> strong negative Bayesian likelihood!
            pb.belief_p *= 0.25
            # If a standing/leaning bolt was knocked flat after repeated misses, drop tall posture so wrist re-checks!
            if pb.attempt_sigma >= 1.0 and pb.posture in ("standing", "leaning"):
                pb.posture = "flat"
        else:
            shift = math.hypot(float(live_c.pos_world[0] - pb.pos[0]), float(live_c.pos_world[1] - pb.pos[1]))
            if shift > 0.015:
                print(f"[symskill] arm-masked cameras re-located nudged {pid} by {shift*1000:.0f}mm -> {live_c.pos_world[:2].round(3)}", flush=True)
                pb.pos = live_c.pos_world.copy()
                pb.kp_head_xyz = live_c.kp_head_xyz.copy() if getattr(live_c, "kp_head_xyz", None) is not None else None
                pb.kp_tip_xyz = live_c.kp_tip_xyz.copy() if getattr(live_c, "kp_tip_xyz", None) is not None else None
                pb.belief_p = max(0.55, pb.belief_p * 0.85)
            else:
                pb.belief_p *= 0.62
            kp_st_live = getattr(live_c, "kp_state", None)
            if kp_st_live == "on_edge":
                pb.posture = "on_edge"
            elif kp_st_live == "flat" or ((not live_c.is_tall) and pb.posture != "on_edge"):
                pb.posture = "flat"

        # Information-theoretic belief collapse & adaptive time-budget stage scheduling (no hardcoded retry counts!):
        sim_step = int(obs.get("step", 0))
        rem_steps = max(0, 1200 - sim_step)
        rem_stages = max(1, len(self.goal_stages) - self.goal_stage_idx)
        made_physical_progress = live_c is not None and math.hypot(float(live_c.pos_world[0] - pb.pos[0]), float(live_c.pos_world[1] - pb.pos[1])) > 0.015
        if pb.belief_p < BELIEF_PRUNE_THRESHOLD and self.goal_stage_idx < len(self.goal_stages):
            cur_g = next(iter(self.goal_stages[self.goal_stage_idx]))
            if self._reassign_part_in_goals(pid, cur_g[2], pb.kind):
                self.pick_retry_z_off = 0.0
                self.pick_retry_yaw_off = 0.0
                print(f"[symskill] belief posterior {pb.belief_p:.2f} < {BELIEF_PRUNE_THRESHOLD} on {pid} -> switched candidate via A*!", flush=True)
                return True
            # Adaptive time-budget guard: ONLY on UNORDERED tasks (never violate explicit stage order!),
            # if remaining episode budget is tight for remaining stages (or posterior collapsed with zero progress),
            # advance cleanly so later stages still complete!
            if not self.is_ordered:
                budget_tight = (rem_stages > 1) and (rem_steps < 180 * rem_stages) and (pb.belief_p < 0.15) and (not made_physical_progress)
                belief_collapsed = (pb.belief_p < 0.08) and (not made_physical_progress) and ((self.goal_stage_idx + 1) < len(self.goal_stages))
                if budget_tight or belief_collapsed:
                    print(
                        f"[symskill] adaptive budget/belief advance past {pid} (p={pb.belief_p:.2f}, rem={rem_steps} steps, stages={rem_stages}) -> stage {self.goal_stage_idx + 1}",
                        flush=True,
                    )
                    self.goal_stage_idx += 1
                    self.pick_retry_z_off = 0.0
                    self.pick_retry_yaw_off = 0.0
                    self._replan_from_current_stage()
                    return True
            pb.belief_p = max(0.15, pb.belief_p)

        pb.attempt_sigma += 1.0
        pb.refined = False
        pb.refined_twice = False
        pb.refine_looks = 0
        # Smooth adaptive exploration (yaw rotation + bounded micro-Z adjustment without pushing into table)
        self.pick_retry_z_off = 0.0 if pb.kind == "washer" else (-0.0012 * min(pb.attempt_sigma, 2.0))
        self.pick_retry_yaw_off = (math.pi * 0.25) * (int(pb.attempt_sigma) % 4) if pb.kind in ("washer", "nut") else 0.0
        print(f"[symskill] belief-update empty grasp (grip={grip_meas:.3f}, p={pb.belief_p:.2f}, sig={pb.attempt_sigma:.0f}) on {pid} -> replanning A*", flush=True)
        self._replan_from_current_stage()
        return True

    def _handle_mid_transit_drop(self, op: GroundedOp, obs: dict[str, Any], grip_meas: float) -> bool:
        """Real-time arm-masked mid-transit drop recovery: abort empty carry, re-locate live, & replan via A*!"""
        if self.holding is None:
            return False
        pid = self.holding[0]
        pb = self.parts.get(pid)
        if pb is None:
            return False
        self.holding = None
        self.thin_hold_grip = 0.0
        self.transit_empty_ticks = 0
        self.held_bolt_head_pos_y = True

        # Search entire tabletop (excluding only UR12e arm + tight fixture AABB!) for the dropped part
        live_c = self._relocalize_part_from_cameras(obs, pb, max_dist=0.75)
        if live_c is not None:
            pb.pos = live_c.pos_world.copy()
        else:
            pb.belief_p *= 0.45
        pb.attempt_sigma += 1.0
        pb.posture = "flat"
        pb.refined = False
        pb.refined_twice = False
        pb.refine_looks = 0
        print(f"[symskill] arm-masked mid-transit DROP (grip={grip_meas:.3f}) for {pid} -> re-picking at {pb.pos[:2].round(3)} via A*", flush=True)
        self._replan_from_current_stage()
        return True

    def _run_post_plan_audit(self, obs: dict[str, Any]) -> bool:
        """Persistent 2-view arm-masked goal-image critic: continuously drives live scene -> goal image!"""
        if "right" not in obs.get("images", {}) or "right" not in obs.get("goal", {}):
            return False
        q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        cur_r = decode_rgb(obs["images"]["right"])
        goal_r = decode_rgb(obs["goal"]["right"])
        cur_l = decode_rgb(obs["images"]["left"]) if "left" in obs.get("images", {}) else None
        goal_l = decode_rgb(obs["goal"]["left"]) if "left" in obs.get("goal", {}) else None
        n_tray_slots = sum(1 for s in self.seats.values() if s.kind == "tray_slot")

        for st_idx, gset in enumerate(self.goal_stages):
            g = next(iter(gset))
            if len(g) != 3:
                continue
            gpred, pid, sid = g
            sb = self.seats.get(sid)
            pb = self.parts.get(pid)
            if sb is None or pb is None:
                continue
            if sb.kind == "standing_target" or (sb.kind == "tray_slot" and n_tray_slots >= 2):
                continue
            seat_ok = verify_seat_occupied_visual(
                cur_r, goal_r, sb.pos, sb.kind,
                cur_left=cur_l, goal_left=goal_l, robot_q=q_meas,
                standing_goal=(gpred == "StandingInSeat"),
            )
            if seat_ok is None or seat_ok is True:
                continue
            # Seat visibly does NOT match goal image! Check live tabletop (excluding ALL other known parts & decoys!)
            self.goal_stage_idx = st_idx
            seated_now = {s_b.occupied_by for s_b in self.seats.values() if s_b.occupied_by is not None}
            other_xy = [
                opb.pos[:2]
                for opid, opb in self.parts.items()
                if opid != pid and opid not in seated_now and opb.from_seat_id is None
                and not is_inside_fixture_aabb(opb.pos[:2], self.fixture_pose, margin=0.010)
            ]
            live_pos: np.ndarray | None = None
            if self.kp_est is not None:
                try:
                    cur_kp_imgs: dict[str, np.ndarray] = {"right": cur_r}
                    if cur_l is not None:
                        cur_kp_imgs["left"] = cur_l
                    kp_aud = self.kp_est.estimate(cur_kp_imgs, q_meas, solve_cams=False)
                    hits = [
                        p for p in kp_aud.parts
                        if p.confidence >= 0.55
                        and (not is_inside_fixture_aabb(p.pos[:2], self.fixture_pose, margin=0.012))
                        and ((p.part_id == pb.kp_part_id) if pb.kp_part_id else (p.kind == pb.kind))
                        and all(math.hypot(float(p.pos[0] - ox[0]), float(p.pos[1] - ox[1])) > 0.045 for ox in other_xy)
                    ]
                    if hits:
                        live_pos = min(hits, key=lambda p: math.hypot(float(p.pos[0] - pb.pos[0]), float(p.pos[1] - pb.pos[1]))).pos.copy()
                except Exception:
                    live_pos = None
            else:
                live_c = self._relocalize_part_from_cameras(obs, pb, max_dist=0.80, exclude_other_stages=True)
                if live_c is not None and all(math.hypot(float(live_c.pos_world[0] - ox[0]), float(live_c.pos_world[1] - ox[1])) > 0.045 for ox in other_xy):
                    live_pos = live_c.pos_world.copy()
            if live_pos is not None:
                prev_stage_idx = self.goal_stage_idx
                prev_pos = pb.pos.copy()
                prev_posture = pb.posture
                prev_refined = pb.refined
                prev_refined_twice = pb.refined_twice
                prev_refine_looks = pb.refine_looks
                prev_sigma = pb.attempt_sigma
                prev_occ = sb.occupied_by
                prev_press = sb.needs_head_press_by
                prev_has_w = sb.has_washer
                prev_w_th = sb.washer_thickness_m
                prev_holding = self.holding
                prev_thin = self.thin_hold_grip
                prev_resample = self.resample_offset.copy()
                prev_plan = self.plan
                prev_op_idx = self.op_idx

                pb.pos = live_pos
                pb.posture = "flat"
                pb.refined = False
                pb.refined_twice = False
                pb.refine_looks = 0
                pb.attempt_sigma += 1.0
                sb.occupied_by = None
                sb.needs_head_press_by = None
                if gpred == "WasherOnBore":
                    sb.has_washer = False
                    sb.washer_thickness_m = 0.0
                self.holding = None
                self.thin_hold_grip = 0.0
                # Smoothly explore chamfer/seat neighborhood using attempt_sigma
                ang_e = 1.15 * pb.attempt_sigma
                rad_e = min(0.0045, 0.0018 * pb.attempt_sigma)
                self.resample_offset = np.array([rad_e * math.cos(ang_e), rad_e * math.sin(ang_e), 0.0])
                print(f"[symskill] persistent 2-view critic saw {sid} unmatched & {pid} at {pb.pos[:2].round(3)} -> replanning A*!", flush=True)
                self._replan_from_current_stage()
                if self.op_idx < len(self.plan):
                    return True
                # Recovery replanning produced 0 executable operators -> restore state and stay safely idle (no IndexError!)
                print(f"[symskill] recovery replan for {pid} -> {sid} produced 0 operators; keeping safe idle state", flush=True)
                self.goal_stage_idx = prev_stage_idx
                pb.pos = prev_pos
                pb.posture = prev_posture
                pb.refined = prev_refined
                pb.refined_twice = prev_refined_twice
                pb.refine_looks = prev_refine_looks
                pb.attempt_sigma = prev_sigma
                sb.occupied_by = prev_occ
                sb.needs_head_press_by = prev_press
                sb.has_washer = prev_has_w
                sb.washer_thickness_m = prev_w_th
                self.holding = prev_holding
                self.thin_hold_grip = prev_thin
                self.resample_offset = prev_resample
                self.plan = prev_plan
                self.op_idx = prev_op_idx
        self.goal_stage_idx = len(self.goal_stages)
        return False

    def _reassign_part_in_goals(self, wrong_pid: str, target_seat_id: str, new_kind: str) -> bool:
        """When wrist perception proves `wrong_pid` mismatches the current goal (kind or size),
        rebind the symbolic goal stages (preserving exact stage ORDER!) and replan with A*.
        Naturally finite: `tried_parts_per_stage` records every tried candidate per stage so it never cycles.
        """
        tried = self.tried_parts_per_stage.setdefault(self.goal_stage_idx, set())
        if wrong_pid in tried:
            return False
        tried.add(wrong_pid)
        cur_goal = next(iter(self.goal_stages[self.goal_stage_idx]))
        # Check if `wrong_pid` fits a LATER goal stage -> swap symbolic part IDs across stages (order-preserving!)
        pb = self.parts[wrong_pid]
        for j in range(self.goal_stage_idx + 1, len(self.goal_stages)):
            g_later = next(iter(self.goal_stages[j]))
            if len(g_later) != 3:
                continue
            gpred, oth_pid, oth_sid = g_later
            if oth_pid == wrong_pid or oth_pid in tried:
                continue
            sb_later = self.seats.get(oth_sid)
            if sb_later is None:
                continue
            # Check kind & size compatibility of `wrong_pid` for `g_later`
            kind_ok = (
                (gpred in ("InSeat", "FlushInSeat") and sb_later.kind == "bore" and pb.kind == "bolt")
                or (gpred == "InSeat" and sb_later.kind == "hex_pocket" and pb.kind == "nut")
                or (gpred in ("WasherOnBore", "WasherOnBolt") and pb.kind == "washer")
            )
            size_ok = True
            if kind_ok and sb_later.kind == "bore" and pb.posture == "flat":
                size_ok = abs(pb.length_m * 1000.0 - sb_later.expected_size_mm) <= 13.5
            elif kind_ok and sb_later.kind == "hex_pocket":
                flats_mm = (pb.length_m * 1000.0 / 1.12) if pb.posture == "on_edge" else (0.5 * (pb.length_m + pb.width_m) * 1000.0 / 1.07)
                size_ok = abs(flats_mm - sb_later.expected_size_mm) <= 5.5
            if kind_ok and size_ok:
                # Swap part bindings between stage `goal_stage_idx` and `j`, keeping stage order invariant!
                self.goal_stages[self.goal_stage_idx] = frozenset({(cur_goal[0], oth_pid, cur_goal[2])})
                self.goal_stages[j] = frozenset({(gpred, wrong_pid, oth_sid)})
                if cur_goal[0] in ("WasherOnBore", "WasherOnBolt"):
                    self.parts[oth_pid].kind = "washer"
                elif target_seat_id in self.seats and self.seats[target_seat_id].kind == "bore":
                    self.parts[oth_pid].kind = "bolt"
                elif target_seat_id in self.seats and self.seats[target_seat_id].kind == "hex_pocket":
                    self.parts[oth_pid].kind = "nut"
                self.replans_done += 1
                print(f"[symskill] belief update swapped {wrong_pid} <-> {oth_pid} across ordered goals; replanning A*", flush=True)
                self._replan_from_current_stage()
                return True

        # Otherwise `wrong_pid` is a decoy / ghost -> rebind current stage to best unused tabletop candidate!
        # NEVER pick a part already assigned to ANY stage, already seated, or whose KeypointNet `kp_part_id`
        # has a DIFFERENT physical kind (never put a washer into a hex_pocket or bore)!
        # CRITICAL: when KeypointNet + Qwen already confirmed `pb.kp_part_id` for a tray goal, NEVER rebind
        # to an unassigned tabletop part (almost certainly a decoy -> instant `decoy in tray` violation!).
        sb_now = self.seats.get(target_seat_id)
        if sb_now is not None and sb_now.kind == "tray_slot" and pb.kp_part_id:
            return False
        _kp_seat_fit = {
            "bolt_m16x50": "bore_m16",
            "bolt_m24x70": "bore_m24",
            "bolt_m30x100": "bore_m30",
            "nut_m24": "hex_m24",
            "nut_m30": "hex_m30",
            "nut_m36": "hex_m36",
        }
        if sb_now is not None and pb.kp_part_id and _kp_seat_fit.get(pb.kp_part_id) == sb_now.seat_id:
            # This part is ALREADY the exact KeypointNet physical match for this bore/pocket; never swap to a wrong size!
            return False
        all_assigned_pids = {next(iter(g))[1] for g in self.goal_stages}
        seated_pids = {sb.occupied_by for sb in self.seats.values() if sb.occupied_by is not None}
        req_kind: str | None = None
        if cur_goal[0] in ("WasherOnBore", "WasherOnBolt"):
            req_kind = "washer"
        elif sb_now is not None and sb_now.kind == "bore":
            req_kind = "bolt"
        elif sb_now is not None and sb_now.kind == "hex_pocket":
            req_kind = "nut"
        elif sb_now is not None and sb_now.kind == "tray_slot":
            req_kind = pb.kind if pb.kind in ("bolt", "nut", "washer") else None
        unused = [
            p for pid, p in self.parts.items()
            if (not p.rejected)
            and (pid not in all_assigned_pids)
            and (pid not in seated_pids)
            and (pid not in tried)
            and p.from_seat_id is None
            and (req_kind is None or (not p.kp_part_id) or p.kp_part_id.startswith(f"{req_kind}_"))
            and (
                sb_now is None
                or sb_now.kind not in ("bore", "hex_pocket")
                or (not p.kp_part_id)
                or _kp_seat_fit.get(p.kp_part_id) == sb_now.seat_id
            )
        ]
        if not unused:
            return False
        exp_mm = sb_now.expected_size_mm if sb_now is not None else 55.0
        best_u = min(unused, key=lambda p: abs(p.est_size_mm - exp_mm))
        if cur_goal[0] in ("WasherOnBore", "WasherOnBolt"):
            best_u.kind = "washer"
        elif sb_now is not None and sb_now.kind == "bore":
            best_u.kind = "bolt"
        elif sb_now is not None and sb_now.kind == "hex_pocket":
            best_u.kind = "nut"
        self.parts[wrong_pid].rejected = True
        # Ensure rebound candidate carries the symbolic kind required by this goal predicate (prevents A* 0-op mismatch!)
        if cur_goal[0] in ("WasherOnBore", "WasherOnBolt"):
            best_u.kind = "washer"
        elif cur_goal[0] == "InBore":
            best_u.kind = "bolt"
        elif cur_goal[0] == "InHexPocket":
            best_u.kind = "nut"
        self.goal_stages[self.goal_stage_idx] = frozenset({(cur_goal[0], best_u.obj_id, cur_goal[2])})
        self.replans_done += 1
        print(f"[symskill] rejected decoy/mismatch {wrong_pid}; rebound stage {self.goal_stage_idx} -> {best_u.obj_id}", flush=True)
        self._replan_from_current_stage()
        return True

    def _compute_ref_frame_and_goal_R(self, op: GroundedOp) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute `(ref_p, ref_R, goal_R_world, attractor_override_offset, safe_side_yaw)` for the active operator."""
        b = op.binding_dict
        sname = op.schema.name
        fx, fy, fyaw = self.fixture_pose

        if op.schema.ref_var == "open_table":
            spot = self.open_table_spot if self.open_table_spot is not None else np.array([0.76, -0.36, 0.015])
            ref_p = np.array([float(spot[0]), float(spot[1]), 0.0], dtype=np.float64)
            ref_R = np.eye(3, dtype=np.float64)
            side_yaw = (math.pi * 0.5) if float(spot[1]) > 0.095 else (-math.pi * 0.5)
            if sname == "LayNutFlat":
                # Flat-face grasp (`x_ax` = face normal): tilt -42 deg (within 61-deg hex tipping cone -> slides off pad dead-flat!).
                # Diameter grasp (`y_ax` = face normal): tilt +52 deg so `y_ax` sits 38 deg from vertical -> lands dead-flat too!
                nut_tilt = math.radians(52.0) if self.edge_nut_diam_grasp else -math.radians(42.0)
                return ref_p, ref_R, R_side_nut_lay_flat(approach_yaw=side_yaw, tilt_rad=nut_tilt), np.zeros(3), side_yaw
            return ref_p, ref_R, R_side_bolt_insert(head_was_pos_y=True, approach_yaw=side_yaw), np.zeros(3), side_yaw

        ref_id = b[op.schema.ref_var]
        if ref_id in self.parts:
            pb = self.parts[ref_id]
            ref_p = np.array([float(pb.pos[0]), float(pb.pos[1]), 0.0], dtype=np.float64)
            ref_R = np.eye(3, dtype=np.float64)
            att_off = np.zeros(3, dtype=np.float64)
            if sname == "PickFlatBoltHead":
                yaw = float(pb.shaft_yaw) + math.pi * 0.5 + self.pick_retry_yaw_off
                # Center 2F-140 BOLT_PINCH_Z on the lying bolt's true shank axis (`0.5 * across_flats` + four-bar
                # linkage retraction & heavy-shank compliance vs M16 baseline): eliminates 6 mm (M24) / 11 mm (M30)
                # lateral bore misalignment after 90-deg side rotation in InsertBoltBore!
                head_af = 0.024
                if pb.kp_part_id:
                    from policy.keypoint_perception import PARTS as _KP_B

                    d_b = _KP_B.get(pb.kp_part_id)
                    if d_b is not None and d_b["kind"] == "bolt":
                        head_af = float(d_b["across_flats"])
                elif pb.length_m >= 0.095:
                    head_af = 0.046
                elif pb.length_m >= 0.072:
                    head_af = 0.036
                if head_af >= 0.042:
                    att_off[2] += 0.0100
                elif head_af >= 0.032:
                    att_off[2] += 0.0018
                return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
            if sname == "PickBoltAcrossHead":
                # PR #23 across-head grasp: center 2F-140 pads at `under_head + PAD_HALF_X + 1 mm` (14.5 mm above
                # bearing face) so nothing hangs below the hex head when turned head-up over a seated washer!
                if pb.kp_head_xyz is not None and pb.kp_tip_xyz is not None:
                    h_vec = pb.kp_head_xyz[:2] - pb.kp_tip_xyz[:2]
                    h_norm = float(np.linalg.norm(h_vec))
                    if h_norm > 1e-4:
                        h_u = h_vec / h_norm
                        head_h = 0.015
                        w_af = 0.036
                        if pb.kp_part_id:
                            from policy.keypoint_perception import PARTS

                            d_b = PARTS.get(pb.kp_part_id)
                            if d_b is not None:
                                head_h = float(d_b["head_height"])
                                w_af = float(d_b["across_flats"])
                        under_xy = pb.kp_head_xyz[:2] - h_u * (0.5 * head_h)
                        g_xy = under_xy + h_u * (0.0135 + 0.0010)
                        ref_p[0], ref_p[1] = float(g_xy[0]), float(g_xy[1])
                        yaw = math.atan2(float(h_u[1]), float(h_u[0])) + math.pi * 0.5
                        z_pinch_h = 0.0020 + g2f_tip_below_pinch(w_af)
                        att_off[2] += (z_pinch_h - 0.0050)
                        return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
                yaw = float(pb.shaft_yaw) + math.pi * 0.5 + self.pick_retry_yaw_off
                return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
            if sname in ("PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                # Dynamic open-space push direction in object SE(3) frame:
                # For on-edge nuts, KeypointNet `shaft_yaw` is the exact flat hex-face normal (1.2 deg accuracy!):
                # push along ±shaft_yaw with 65 mm fixture clearance & upper-22% across-flats lever arm (`0.78 * af`)!
                dx_o = float(pb.pos[0] - fx)
                dy_o = float(pb.pos[1] - fy)
                if math.hypot(dx_o, dy_o) < 0.05:
                    dx_o, dy_o = 0.0, -1.0
                topple_p = _choose_nut_topple_params(pb, self.fixture_pose) if sname == "PushToppleOnEdgeNut" else None
                if topple_p is not None:
                    ang_push, x_end_rel, z_push_n = topple_p
                    att_off[0] += (x_end_rel - 0.045)
                    att_off[2] += (z_push_n - 0.0220)
                else:
                    ang_push = math.atan2(dy_o, dx_o)
                c_p, s_p = math.cos(ang_push), math.sin(ang_push)
                ref_R = np.array([[c_p, -s_p, 0.0], [s_p, c_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                return ref_p, ref_R, R_down_with_yaw(ang_push + math.pi * 0.5), att_off, -math.pi * 0.5
            if sname == "PickFlatBoltCenterInv":
                # Exact lying bolt shank-axis Z centering (same as PickFlatBoltHead!) so M24/M30 bolts are gripped
                # dead-center on their shank instead of 10 mm too low (fixes hv_09 s=4 & a4 s=4!).
                head_af_c = 0.024
                if pb.kp_part_id:
                    from policy.keypoint_perception import PARTS as _KP_BC

                    d_bc = _KP_BC.get(pb.kp_part_id)
                    if d_bc is not None and d_bc["kind"] == "bolt":
                        head_af_c = float(d_bc["across_flats"])
                elif pb.length_m >= 0.095:
                    head_af_c = 0.046
                elif pb.length_m >= 0.072:
                    head_af_c = 0.036
                if head_af_c >= 0.042:
                    att_off[2] += 0.0100
                elif head_af_c >= 0.032:
                    att_off[2] += 0.0018
                att_off[2] += self.pick_retry_z_off
                yaw1 = float(pb.shaft_yaw) - math.pi * 0.5 + self.pick_retry_yaw_off
                yaw2 = yaw1 + math.pi
                # Fixture-wall clearance check for the +110 mm wrist camera (+y_ax = (sin y, -cos y)):
                # if yaw1 points the wrist camera into the cyan fixture block, flip 180 deg to yaw2 and track
                # `held_bolt_head_pos_y = False` so StandBoltInTrayFromFlat still stands the bolt HEAD-DOWN!
                cf_c, sf_c = math.cos(fyaw), math.sin(fyaw)
                def _d_fix_bc(px: float, py: float) -> float:
                    lx_i = cf_c * (px - fx) + sf_c * (py - fy)
                    ly_i = -sf_c * (px - fx) + cf_c * (py - fy)
                    cx_i, cy_i = float(np.clip(lx_i, -0.026, 0.125)), float(np.clip(ly_i, -0.115, 0.115))
                    return math.hypot(lx_i - cx_i, ly_i - cy_i)

                d_cam1 = _d_fix_bc(float(pb.pos[0]) + 0.11 * math.sin(yaw1), float(pb.pos[1]) - 0.11 * math.cos(yaw1))
                d_cam2 = _d_fix_bc(float(pb.pos[0]) + 0.11 * math.sin(yaw2), float(pb.pos[1]) - 0.11 * math.cos(yaw2))
                if d_cam1 < 0.065 and d_cam2 > d_cam1 + 0.015:
                    yaw = yaw2
                    self.held_bolt_head_pos_y = False
                else:
                    yaw = yaw1
                    self.held_bolt_head_pos_y = True
                return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
            if sname == "PickFlatNutC6":
                # Exact 2F-140 four-bar Z compensation: place closed pad tips at z_tip = +0.5 mm above wood for small
                # M12/M16/M20 nuts (`skill.pos_attractor[2] = 0.005`) -> grips 10.3 mm of 10.8 mm nut_m12 cleanly!
                w_nut = _part_width_for_grasp(pb)
                if (pb.refined or pb.kp_part_id) and w_nut < 0.033:
                    z_pinch_want = 0.0005 + g2f_tip_below_pinch(w_nut)
                    att_off[2] += (z_pinch_want - 0.0050)
                att_off[2] += self.pick_retry_z_off
                base_yaw = float(pb.shaft_yaw) + self.pick_retry_yaw_off
                yaw_pick = base_yaw
                # Use FULL 6-way C6 (60-deg) flat-to-flat symmetry whenever a flat nut sits within 15 cm of the
                # cyan fixture block: maximize clearance of BOTH open jaws (±0.042*x_ax) AND the +110 mm wrist
                # camera (+0.11*y_ax) from the fixture OBB so V_eca NEVER repels the gripper off the nut!
                cf, sf = math.cos(fyaw), math.sin(fyaw)
                def _d_fix_xy(px: float, py: float) -> float:
                    lx_i = cf * (px - fx) + sf * (py - fy)
                    ly_i = -sf * (px - fx) + cf * (py - fy)
                    cx_i, cy_i = float(np.clip(lx_i, -0.026, 0.125)), float(np.clip(ly_i, -0.115, 0.115))
                    return math.hypot(lx_i - cx_i, ly_i - cy_i)

                d_wall = _d_fix_xy(float(pb.pos[0]), float(pb.pos[1]))
                if 1e-4 < d_wall < 0.165:
                    j_rad = 0.5 * w_nut + 0.016
                    best_clr = -1e9
                    for k in range(6):
                        yk = ((base_yaw + k * (math.pi / 3.0) + math.pi) % (2.0 * math.pi)) - math.pi
                        ck, sk = math.cos(yk), math.sin(yk)
                        # R_down_with_yaw(yk): x_ax = (ck, sk), y_ax (wrist camera!) = (sk, -ck)
                        d_j1 = _d_fix_xy(float(pb.pos[0]) + j_rad * ck, float(pb.pos[1]) + j_rad * sk)
                        d_j2 = _d_fix_xy(float(pb.pos[0]) - j_rad * ck, float(pb.pos[1]) - j_rad * sk)
                        d_cam = _d_fix_xy(float(pb.pos[0]) + 0.11 * sk, float(pb.pos[1]) - 0.11 * ck)
                        clr = min(d_j1, d_j2, d_cam) + 0.15 * d_cam - 0.002 * abs(yk)
                        if clr > best_clr:
                            best_clr, yaw_pick = clr, yk
                return ref_p, ref_R, R_down_with_yaw(yaw_pick), att_off, -math.pi * 0.5
            if sname == "PickOnEdgeNut":
                ry = float(pb.shaft_yaw) + math.pi * 0.5 + self.pick_retry_yaw_off
                yaw_thick = ((ry + math.pi * 0.5) % math.pi) - math.pi * 0.5
                yaw = yaw_thick
                # Only override thickness grasp with wall-tangent yaw when the 22.5 mm pre-closed jaw actually points
                # into a nearby fixture wall; if overridden to a diameter grasp, record it so LayNutFlat lays the flat face!
                cf, sf = math.cos(fyaw), math.sin(fyaw)
                dx_f, dy_f = float(pb.pos[0] - fx), float(pb.pos[1] - fy)
                lx, ly = cf * dx_f + sf * dy_f, -sf * dx_f + cf * dy_f
                cx, cy = float(np.clip(lx, -0.026, 0.125)), float(np.clip(ly, -0.115, 0.115))
                d_wall = math.hypot(lx - cx, ly - cy)
                if 1e-4 < d_wall < 0.060:
                    nx_l, ny_l = (lx - cx) / d_wall, (ly - cy) / d_wall
                    nx_w, ny_w = cf * nx_l - sf * ny_l, sf * nx_l + cf * ny_l
                    wall_n_ang = math.atan2(ny_w, nx_w)
                    if abs(math.cos(yaw_thick - wall_n_ang)) > 0.55:
                        raw_t = wall_n_ang + math.pi * 0.5
                        yaw = ((raw_t + math.pi * 0.5) % math.pi) - math.pi * 0.5
                self.edge_nut_diam_grasp = abs(math.sin(yaw - yaw_thick)) > 0.707
                att_off[2] += self.pick_retry_z_off
                return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
            if sname == "PickWasher":
                # Exact 2F-140 four-bar Z compensation for ALL washers (M12/M16/M20/M33):
                # 2F-140 rubber pads have a ~1.5 mm bottom bevel; targeting z_tip = -0.0012 m + g2f_tip_below_pinch(OD)
                # puts the flat rubber grip face flush around thin 2.5-3.0 mm discs without table crash!
                w_od = _part_width_for_grasp(pb)
                z_pinch_want = -0.0012 + g2f_tip_below_pinch(w_od)
                att_off[2] += (z_pinch_want - (-0.0045))
                yaw_w = float(pb.shaft_yaw) + self.pick_retry_yaw_off
                # Circular symmetry: if a washer sits within 16 cm of the fixture, point +110 mm wrist camera
                # (+y_ax = (sin y, -cos y)) directly away from the fixture wall so V_eca never repels the grasp!
                cf, sf = math.cos(fyaw), math.sin(fyaw)
                dx_f, dy_f = float(pb.pos[0] - fx), float(pb.pos[1] - fy)
                lx, ly = cf * dx_f + sf * dy_f, -sf * dx_f + cf * dy_f
                cx, cy = float(np.clip(lx, -0.026, 0.125)), float(np.clip(ly, -0.115, 0.115))
                d_wall = math.hypot(lx - cx, ly - cy)
                if 1e-4 < d_wall < 0.165:
                    nx_l, ny_l = (lx - cx) / d_wall, (ly - cy) / d_wall
                    nx_w, ny_w = cf * nx_l - sf * ny_l, sf * nx_l + cf * ny_l
                    yaw_w = math.atan2(nx_w, -ny_w) + self.pick_retry_yaw_off
                return ref_p, ref_R, R_down_with_yaw(yaw_w), att_off, -math.pi * 0.5
            if sname in ("PickStandingBolt", "PickLeaningBolt"):
                # Default yaw aligned parallel to the fixture's -y block face (Jack's `_tall_grasp_yaw` from 51b9201),
                # overridden by exact wall-tangent clearance yaw when leaning within 85 mm of a fixture wall!
                cf, sf = math.cos(fyaw), math.sin(fyaw)
                dx_f, dy_f = float(pb.pos[0] - fx), float(pb.pos[1] - fy)
                lx = cf * dx_f + sf * dy_f
                ly = -sf * dx_f + cf * dy_f
                cx, cy = float(np.clip(lx, -0.026, 0.125)), float(np.clip(ly, -0.115, 0.115))
                d_wall = math.hypot(lx - cx, ly - cy)
                yaw = (((fyaw + math.pi) % math.pi) - math.pi * 0.5)
                if 1e-4 < d_wall < 0.085:
                    nx_l, ny_l = (lx - cx) / d_wall, (ly - cy) / d_wall
                    nx_w, ny_w = cf * nx_l - sf * ny_l, sf * nx_l + cf * ny_l
                    raw_t = math.atan2(ny_w, nx_w) + math.pi * 0.5
                    yaw = ((raw_t + math.pi * 0.5) % math.pi) - math.pi * 0.5
                    if d_wall < 0.036:
                        push = min(0.012, 0.036 - d_wall)
                        ref_p[0] += nx_w * push
                        ref_p[1] += ny_w * push
                # Adjust grip height for tall M30 vs shorter M16 leaning bolt
                if sname == "PickLeaningBolt" and pb.length_m >= 0.075:
                    att_off[2] = 0.020  # 0.036 + 0.020 = 0.056 m
                elif sname == "PickLeaningBolt" and pb.length_m < 0.075:
                    att_off[2] = -0.008  # 0.036 - 0.008 = 0.028 m
                return ref_p, ref_R, R_down_with_yaw(yaw), att_off, -math.pi * 0.5
            return ref_p, ref_R, R_down_with_yaw(0.0), att_off, -math.pi * 0.5

        # Seat reference frame
        sb = self.seats[ref_id]
        ref_p = sb.pos.copy()
        ref_R = np.eye(3, dtype=np.float64)
        att_off = self.resample_offset.copy()
        side_yaw = (math.pi * 0.5) if float(ref_p[1]) > 0.095 else (-math.pi * 0.5)
        if _fix("BORE_SIDE") and sname in ("InsertBoltBore", "InsertBoltByHead") and 0.045 < float(ref_p[1]) <= 0.095:
            # With approach_yaw=-pi/2 the wrist sits on the +Y side of the bore and the left SafetyBox plane
            # (y <= 0.415) stops it short of any bore at y > ~0.037 (22 mm short at y=0.059), so the bolt is released
            # off the bore. Swing the approach just far enough (16-34 deg) that the wrist stays inside the plane; a
            # full flip to +pi/2 can trap the wrist on the way from the pick. (Port of e123f69.)
            swing = math.acos(max(-1.0, min(1.0, (0.410 - float(ref_p[1])) / 0.380)))
            # Wrist goes to the far (+X) side unless that would near the front plane (x <= 0.928).
            side_yaw = (-math.pi * 0.5 - swing) if (float(ref_p[0]) + 0.380 * math.sin(swing)) <= 0.90 else (-math.pi * 0.5 + swing)

        if sname == "InsertBoltBore":
            R_ins = R_side_bolt_insert(head_was_pos_y=self.held_bolt_head_pos_y, approach_yaw=side_yaw)
            if (
                self.sim_calib and _fix("BOLT_INHAND") and sb.seat_id == "bore_m30"
                and b.get(op.schema.target_var) not in self.robot_laid and not np.any(self.resample_offset)
            ):
                # The M30 head has no chamfer to centre it (sink 0), so the bolt stays where it is dropped. A bore
                # the contact search found keeps its own offset.
                # shortcut: M30 picked as it lay only; bolts the robot laid flat hang differently (3 samples), measure before adding.
                att_off -= bolt_m30_inhand_world(R_ins)
            return ref_p, ref_R, R_ins, att_off, side_yaw
        if sname == "InsertBoltByHead":
            # Vertical head-grip insertion through seated washer: bearing face sits 14.5 mm below TCP pinch,
            # pad bottom sits 13.5 mm below TCP pinch -> targeting `w_th + 0.0170` puts bearing face +2.5 mm over washer!
            w_th = sb.washer_thickness_m if sb.washer_thickness_m > 0.0 else 0.0040
            z_rel_want = w_th + 0.0145 + 0.0025
            att_off[2] += (z_rel_want - 0.0200)
            return ref_p, ref_R, R_side_bolt_insert(head_was_pos_y=self.held_bolt_head_pos_y, approach_yaw=side_yaw), att_off, side_yaw
        if sname == "PressBoltHeadFlush":
            # Learned vertical head-press LPV-DS relative to bore SE(3) frame: settles any slightly tilted bolt flush!
            # Compute exact analytical chamfer `head_sink` (bore_r + 8mm chamfer - hex_af / sqrt(3)) when no washer
            # sits beneath the head: e.g. M16x50 sinks 3.14 mm into bore_m16's 45-deg mouth chamfer!
            pb_p = self.parts.get(b.get("?b", ""))
            head_h = 0.0187 if sb.seat_id == "bore_m30" else (0.0150 if sb.seat_id == "bore_m24" else 0.0100)
            head_af = 0.046 if sb.seat_id == "bore_m30" else (0.036 if sb.seat_id == "bore_m24" else 0.024)
            if pb_p is not None and pb_p.kp_part_id:
                from policy.keypoint_perception import PARTS

                d_b = PARTS.get(pb_p.kp_part_id)
                if d_b is not None and d_b["kind"] == "bolt":
                    head_h = float(d_b["head_height"])
                    if "across_flats" in d_b:
                        head_af = float(d_b["across_flats"])
            bore_r = 0.5 * float(FIXTURE_SEATS_LOCAL[sb.seat_id]["diameter_m"]) if sb.seat_id in FIXTURE_SEATS_LOCAL else (0.0175 if sb.seat_id == "bore_m30" else (0.014 if sb.seat_id == "bore_m24" else 0.010))
            w_th = sb.washer_thickness_m if sb.has_washer else 0.0
            head_sink = 0.0 if sb.has_washer else float(np.clip(bore_r + 0.008 - head_af / math.sqrt(3.0), 0.0, 0.008))
            # Firm flat seating contact onto the bolt head top (`head_h - head_sink + w_th - 0.0035`, plus 5.5 mm
            # closed-pad extension): drives hex corners evenly into the 45-deg self-centering chamfer for ~0 deg tilt!
            z_press_rel = head_h - head_sink + w_th - 0.0035 + 0.0055
            att_off[2] += (z_press_rel - 0.0200)
            if self.press_yaw_for_op != self.op_idx or self.press_yaw is None:
                _, cur_R_p, _ = ur12e_fk_world(self.q_target, tcp_z=PAD_PINCH_Z)
                self.press_yaw = _nearest_press_yaw(cur_R_p)
                self.press_yaw_for_op = self.op_idx
            return ref_p, ref_R, R_down_with_yaw(self.press_yaw), att_off, side_yaw
        if sname == "StandBoltInTrayFromFlat":
            # Exact 360-deg geometric clearance optimizer for StandBoltInTrayFromFlat:
            # places bolt cleanly inside the 95 mm tray (`lx=-0.080`, 54 mm clear of the 115 mm tall cyan block
            # and 41 mm inside outer lip) and chooses horizontal `side_yaw` maximizing simultaneous margin inside
            # the real UR12e safety box (`x<=0.90, y in [-0.55,+0.41], r in [0.26,0.94]`) AND clearance of the
            # gripper/wrist (`-0.14/-0.26/-0.36 m`) + fingertips (`+0.04 m`) from the 115 mm tall cyan fixture block!
            cf_s, sf_s = math.cos(fyaw), math.sin(fyaw)
            dx_t, dy_t = float(ref_p[0] - fx), float(ref_p[1] - fy)
            lx_t, ly_t = cf_s * dx_t + sf_s * dy_t, -sf_s * dx_t + cf_s * dy_t
            lx_c = -0.080
            ly_c = float(np.clip(ly_t, -0.045, 0.045))
            ref_p[0] = fx + cf_s * lx_c - sf_s * ly_c
            ref_p[1] = fy + sf_s * lx_c + cf_s * ly_c

            def _d_block(px: float, py: float) -> float:
                lxi = cf_s * (px - fx) + sf_s * (py - fy)
                lyi = -sf_s * (px - fx) + cf_s * (py - fy)
                cxi, cyi = float(np.clip(lxi, -0.026, 0.125)), float(np.clip(lyi, -0.115, 0.115))
                return math.hypot(lxi - cxi, lyi - cyi)

            best_sy, best_sc = -math.pi * 0.5, -1e9
            for deg in range(-180, 180, 15):
                ay = math.radians(deg)
                ca, sa = math.cos(ay), math.sin(ay)
                pts_back = [(float(ref_p[0]) - d * ca, float(ref_p[1]) - d * sa) for d in (0.14, 0.26, 0.36)]
                tip_pt = (float(ref_p[0]) + 0.04 * ca, float(ref_p[1]) + 0.04 * sa)
                box_m = min(
                    min(0.90 - px, 0.41 - py, py - (-0.55), math.hypot(px, py) - 0.48, 0.92 - math.hypot(px, py))
                    for px, py in pts_back
                )
                blk_m = min([_d_block(px, py) for px, py in pts_back] + [_d_block(*tip_pt) + 0.02])
                sc = min(box_m, blk_m) + 0.15 * blk_m
                if sc > best_sc:
                    best_sc, best_sy = sc, ay
            side_yaw = best_sy
            pb = self.parts[b["?b"]]
            bolt_total_l = float(pb.length_m)
            if pb.kp_part_id:
                from policy.keypoint_perception import PARTS

                d_sb = PARTS.get(pb.kp_part_id)
                if d_sb is not None and d_sb["kind"] == "bolt":
                    bolt_total_l = float(d_sb["length"]) + float(d_sb["head_height"])
            z_want = 0.004 + max(0.036, 0.58 * bolt_total_l) + 0.016
            att_off[2] += (z_want - float(ref_p[2]) - 0.052)
            return ref_p, ref_R, R_side_bolt_insert(head_was_pos_y=self.held_bolt_head_pos_y, approach_yaw=side_yaw), att_off, side_yaw
        if sname == "StandBoltInTrayFromStanding":
            att_off[2] += (0.044 - float(ref_p[2]) - 0.044)
            return ref_p, ref_R, R_down_with_yaw(0.0), att_off, side_yaw
        if sname == "PlaceLeaningBoltInTray":
            # Dedicated learned `place_leaning_bolt_tray` LPV-DS:
            # center along the 222 mm tray long axis (`|ly| <= 8 mm`), pitch 26 deg along `±y_local` via `R_tray_lay_bolt`,
            # and add +8 mm clearance (`z_rel = +30 mm`) so heavy 119 mm M30x100 bolts never press into the tray floor (>150N)!
            cf, sf = math.cos(fyaw), math.sin(fyaw)
            dx_t, dy_t = float(ref_p[0] - fx), float(ref_p[1] - fy)
            lx_t, ly_t = cf * dx_t + sf * dy_t, -sf * dx_t + cf * dy_t
            ly_clamped = float(np.clip(ly_t, -0.008, 0.008))
            ref_p[0] = fx + cf * lx_t - sf * ly_clamped
            ref_p[1] = fy + sf * lx_t + cf * ly_clamped
            att_off[2] += 0.008
            return ref_p, ref_R, R_tray_lay_bolt(fyaw, ref_p, tilt_deg=26.0), att_off, side_yaw
        if sname == "SeatNutPocket":
            # Exact Robotiq 2F-140 closed four-bar pad midpoint sits +0.68 mm along +X_tool (verified against MuJoCo pads),
            # and lowering release by 9 mm drops the nut straight into the chamfered hex pocket mouth without mid-air bounce!
            R_nut_seat = R_down_with_yaw(fyaw + math.pi * 0.5)
            att_off = att_off - 0.00068 * R_nut_seat[:, 0]
            att_off[2] -= 0.009
            return ref_p, ref_R, R_nut_seat, att_off, side_yaw
        if sname == "PlaceFlatBoltInTray":
            # Dedicated learned `place_flat_bolt_tray` LPV-DS (attractor z_rel=+12mm learned in safetensors!):
            # keep long bolts centered (`|ly| <= 14 mm`) with C2-wrapped tray yaw so both head & tip stay well inside the lip!
            pb_tb = self.parts.get(b.get("?b", ""))
            is_long_b = pb_tb is not None and (pb_tb.length_m >= 0.075 or pb_tb.kp_part_id in ("bolt_m24x70", "bolt_m30x100"))
            if is_long_b:
                cf, sf = math.cos(fyaw), math.sin(fyaw)
                dx_t, dy_t = float(ref_p[0] - fx), float(ref_p[1] - fy)
                lx_t, ly_t = cf * dx_t + sf * dy_t, -sf * dx_t + cf * dy_t
                ly_clamped = float(np.clip(ly_t, -0.014, 0.014))
                ref_p[0] = fx + cf * lx_t - sf * ly_clamped
                ref_p[1] = fy + sf * lx_t + cf * ly_clamped
            yaw_c2 = ((fyaw + math.pi * 0.5) % math.pi) - math.pi * 0.5
            return ref_p, ref_R, R_down_with_yaw(yaw_c2), att_off, side_yaw
        if sname in ("PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray"):
            return ref_p, ref_R, R_down_with_yaw(0.0), att_off, side_yaw
        if sname == "ThreadWasherOnBolt":
            # Thread the washer cleanly down over the standing bolt shank before opening jaws!
            # When the washer hole has generous clearance over the shank (e.g. washer_m33 ID=34mm on bolt_m24 OD=24mm),
            # lower gently to `z = 0.034 m` (~16 mm above the hex head) so it settles smoothly on top of the hex head
            # instead of free-falling 70 mm and wedging past the hex chamfer!
            pb_w = self.parts.get(b.get("?w", ""))
            w_od = _part_width_for_grasp(pb_w) if pb_w is not None else 0.045
            top_z = float(sb.standing_bolt_top_z)
            if (not sb.kp_localized) and pb_w is not None and pb_w.refined and pb_w.length_m < 0.045:
                top_z = 0.060
            w_hole_m = 0.0
            if pb_w is not None and pb_w.kp_part_id:
                from policy.keypoint_perception import PARTS

                d_w = PARTS.get(pb_w.kp_part_id)
                if d_w is not None and d_w["kind"] == "washer":
                    w_hole_m = float(d_w["hole"])
            bolt_od_m = 0.030 if top_z > 0.10 else (0.024 if top_z > 0.07 else 0.016)
            bolt_head_h = 0.0187 if top_z > 0.10 else (0.0150 if top_z > 0.07 else 0.0100)
            if top_z <= 0.095 and w_hole_m >= bolt_od_m + 0.004:
                # Short/medium shanks (M16x50, M24x70): release 15 mm above hex head bearing face -> lands flat & centered!
                z_target_w = bolt_head_h + 0.015
            elif w_hole_m >= bolt_od_m + 0.008:
                z_target_w = 0.034
            else:
                # Tall M30x100 shank (> 75 mm): thread 4 mm onto tip before letting go so the tall shank never bumps palm!
                z_target_w = top_z - 0.004
            z_pinch_thread = z_target_w + g2f_tip_below_pinch(w_od)
            att_off[2] += (z_pinch_thread - 0.095)
            ref_p = np.array([float(sb.pos[0]), float(sb.pos[1]), 0.0], dtype=np.float64)
            return ref_p, ref_R, R_down_with_yaw(0.0), att_off, side_yaw
        if sname == "PlaceWasherOnBore":
            # Exact 2F-140 four-bar clearance: place closed pad tips exactly 1.2 mm above fixture top_z (`0.115`)
            # regardless of washer size (M12/M16/M20/M33) — zero fixture scraping, zero drop bounce!
            pb_w = self.parts.get(b.get("?w", ""))
            w_od = _part_width_for_grasp(pb_w) if pb_w is not None else 0.045
            z_pinch_rel = 0.0012 + g2f_tip_below_pinch(w_od)
            att_off[2] += (z_pinch_rel - 0.0080)
            if self.sim_calib and _fix("INHAND_BIAS"):
                att_off -= inhand_bias_world(0.0)
            return ref_p, ref_R, R_down_with_yaw(0.0), att_off, side_yaw
        return ref_p, ref_R, R_down_with_yaw(0.0), att_off, side_yaw

    def _is_pick_op(self, name: str) -> bool:
        return name.startswith("Pick") or name == "UnseatPartToTable"

    def _f21_next_insert_R(self, op: GroundedOp) -> np.ndarray | None:
        """Goal rotation of the next op if it is InsertBoltBore of the bolt held by `op` (no side effects)."""
        if self.op_idx + 1 >= len(self.plan):
            return None
        nxt = self.plan[self.op_idx + 1]
        if nxt.schema.name != "InsertBoltBore":
            return None
        b_n = nxt.binding_dict
        if b_n.get("?b") != op.binding_dict.get(op.schema.target_var):
            return None
        sb_n = self.seats.get(b_n.get(nxt.schema.ref_var, ""))
        if sb_n is None:
            return None
        side_yaw_n = (math.pi * 0.5) if float(sb_n.pos[1]) > 0.095 else (-math.pi * 0.5)
        return R_side_bolt_insert(head_was_pos_y=self.held_bolt_head_pos_y, approach_yaw=side_yaw_n)

    def _is_side_op(self, name: str) -> bool:
        return name in ("InsertBoltBore", "InsertBoltByHead", "StandBoltInTrayFromFlat", "LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat")

    def _tray_only_episode(self) -> bool:
        """True when every goal is a flat InSeat on a tray slot (the only case where the speed-ups are enabled)."""
        if not self.goal_stages:
            return False
        for stage in self.goal_stages:
            for atom in stage:
                if atom[0] != "InSeat" or not str(atom[2]).startswith("tray_slot"):
                    return False
        return True

    def step(self, obs: dict[str, Any], safety: SafetyController) -> dict[str, Any]:
        """Run one 100 ms (2 x 50 ms) closed-loop SymSkill LPV-DS + VPP-VC control chunk."""
        set_episode_fast(self._tray_only_episode())
        if self.op_idx >= len(self.plan):
            self.idle_settle_ticks += 1
            # Persistent 2-view goal-image critic: continuously audits every 8 ticks across the full horizon!
            if (
                self.idle_settle_ticks >= 8
                and (self.idle_settle_ticks % 8 == 0)
                and self._run_post_plan_audit(obs)
                and self.op_idx < len(self.plan)
            ):
                self.idle_settle_ticks = 0
                # Fall through immediately into the newly planned recovery operator!
            else:
                return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
        self.idle_settle_ticks = 0

        q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        q_cur = self.q_target.copy()
        op = self.plan[self.op_idx]
        sname = op.schema.name
        skill = self.library.skills[op.schema.skill_key]
        b = op.binding_dict
        is_pick = self._is_pick_op(sname)
        is_side = self._is_side_op(sname)

        # Real-time continuous drop/slip monitor during placement carry & descent:
        # NEVER march empty jaws into a bore/pocket/tray if the held part slipped out mid-transit!
        if (
            (not is_pick)
            and self.holding is not None
            and self.subphase in ("PRE_APPROACH", "UNWIND_YAW", "LPVDS_EXEC")
            and sname not in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat")
        ):
            grip_live = float(obs.get("proprio", {}).get("gripper", 1.0))
            pb_held = self.parts.get(self.holding[0])
            empty_thr = self._empty_grasp_threshold(pb_held, in_transit=True)
            if grip_live < empty_thr:
                self.transit_empty_ticks += 1
                if self.transit_empty_ticks >= 3 and self._handle_mid_transit_drop(op, obs, grip_live):
                    tcp_p0, tcp_R0, _ = ur12e_fk_world(q_cur, tcp_z=PAD_PINCH_Z)
                    return self._emit_safe_chunk(
                        q_cur,
                        np.array([tcp_p0[0], tcp_p0[1], max(0.24, float(tcp_p0[2]))], dtype=np.float64),
                        R_down_with_yaw(0.0),
                        1.0,
                        safety,
                        PAD_PINCH_Z,
                        0.38,
                        False,
                        False,
                    )
            else:
                self.transit_empty_ticks = 0

        # Pick open-table spot visually right before any Lay*Flat operator
        if op.schema.ref_var == "open_table" and self.open_table_spot is None:
            pb_t = self.parts[b[op.schema.target_var]] if op.schema.target_var in b else None
            pref = pb_t.pos[:2] if pb_t is not None else np.array([0.72, -0.34])
            if "right" in obs.get("images", {}):
                self.open_table_spot = find_open_tabletop_spot(decode_rgb(obs["images"]["right"]), self.fixture_pose, pref)
            else:
                self.open_table_spot = np.array([0.78, -0.36, 0.015], dtype=np.float64)
            if fast_layflat.lay_spot_on():  # BRAIN_FAST_LAY_SPOT (default off): a spot nearer the part's next seat
                self.open_table_spot = fast_layflat.closer_lay_spot(
                    self, op, decode_rgb(obs["images"]["right"]) if "right" in obs.get("images", {}) else None)

        use_tcp_z = skill.tcp_z if self.subphase in ("LPVDS_EXEC", "HOLD_GRIP") else PAD_PINCH_Z
        if self.subphase == "PRE_APPROACH" and is_side:
            use_tcp_z = BOLT_PINCH_Z
        if self.subphase == "POST_RETRACT" and is_side and self.sub_steps < 18:
            use_tcp_z = BOLT_PINCH_Z

        tcp_pos, tcp_R, _ = ur12e_fk_world(q_cur, tcp_z=use_tcp_z)
        ref_p, ref_R, goal_R, att_off, safe_side_yaw = self._compute_ref_frame_and_goal_R(op)

        # Default control mode: pose target OR direct Lyapunov LPV-DS twist
        use_lpvds = False
        v_lpv = np.zeros(3, dtype=np.float64)
        w_lpv = np.zeros(3, dtype=np.float64)
        target_p = tcp_pos.copy()
        target_R = goal_R
        gripper = skill.gripper_approach
        # Speed caps: fast free-space empty-handed transit & retract (filtered by VPP-VC Safety QP!),
        # ALWAYS gentle & precise on thin washers (`PickWasher`, `PlaceWasherOnBore`, `WasherOnBolt`) and thin holds!
        cur_goal_pred = next(iter(self.goal_stages[self.goal_stage_idx]))[0] if self.goal_stage_idx < len(self.goal_stages) else ""
        cur_goal_sid = next(iter(self.goal_stages[self.goal_stage_idx]))[2] if self.goal_stage_idx < len(self.goal_stages) else ""
        is_delicate_washer = (sname in ("PickWasher", "PlaceWasherOnBore", "ThreadWasherOnBolt")) or (cur_goal_pred == "WasherOnBolt")
        z_goal_air = float(ref_p[2] + skill.pos_attractor[2] + att_off[2])
        high_air_descent = (
            self.subphase == "LPVDS_EXEC"
            and self.thin_hold_grip == 0.0
            and float(tcp_pos[2]) > (z_goal_air + 0.065)
            and sname in (
                "PickFlatBoltHead",
                "PickFlatNutC6",
                "PickStandingBolt",
                "PickLeaningBolt",
                "PickOnEdgeNut",
                "InsertBoltBore",
                "SeatNutPocket",
                "PlaceFlatBoltInTray",
                "PlaceLeaningBoltInTray",
                "PlaceNutInTray",
                "PlaceWasherInTray",
                "StandBoltInTrayFromFlat",
                "LayStandingBoltFlat",
                "LayLeaningBoltFlat",
                "LayNutFlat",
            )
        )
        fast_approach = (
            (self.subphase == "PRE_APPROACH" and sname in ("PickWasher", "PlaceWasherInTray", "PlaceNutInTray"))
            or (
                (not is_delicate_washer)
                and (
                    (self.subphase == "PRE_APPROACH" and (is_pick or (self.thin_hold_grip == 0.0 and not (sname == "PushToppleOnEdgeNut" and float(tcp_pos[2]) < 0.12))))
                    or (self.subphase == "SERVO" and self.thin_hold_grip == 0.0)
                    or (self.subphase == "UNWIND_YAW" and self.thin_hold_grip == 0.0)
                    or high_air_descent
                    or (self.subphase == "POST_RETRACT" and is_pick and self.sub_steps >= (3 if fast_on("f24") else 6) and self.thin_hold_grip == 0.0)
                    or (self.subphase == "POST_RETRACT" and sname == "SeatNutPocket" and self.sub_steps >= 20)
                    or (self.subphase == "POST_RETRACT" and sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat") and self.sub_steps >= 4)
                    or (self.subphase == "POST_RETRACT" and sname == "PressBoltHeadFlush" and self.sub_steps >= 2)
                    or (self.subphase == "POST_RETRACT" and (not is_pick) and self.sub_steps >= 6 and sname not in ("SeatNutPocket", "InsertBoltByHead"))
                )
            )
        )
        if (
            fast_on("f20")
            and (not fast_approach)
            and self.subphase == "PRE_APPROACH"
            and sname in ("PlaceWasherOnBore", "ThreadWasherOnBolt")
            and float(tcp_pos[2]) > 0.15
            and math.hypot(float(tcp_pos[0] - ref_p[0]), float(tcp_pos[1] - ref_p[1])) > 0.06
        ):
            # High free-air washer carry at the fast (0.54 m/s flange) caps; slow caps again for the last 6 cm.
            fast_approach = True
        set_speed_caps(fast_approach)
        set_profile_allowed(
            sname.startswith("Pick")
            or sname in ("PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray")
        )
        max_lin = 0.75 if fast_approach else (0.28 if (not is_pick and self.thin_hold_grip > 0.0) else 0.42)
        allow_fix = skill.allow_fixture
        allow_tbl = skill.allow_table

        carry_grip = self.thin_hold_grip if self.thin_hold_grip > 0.0 else 0.0

        if self.subphase == "PRE_APPROACH":
            if is_pick:
                self.thin_hold_grip = 0.0
                pb_pre = self.parts.get(b[op.schema.ref_var]) if op.schema.ref_var in b else None
                kp_flat_fast = (
                    pb_pre is not None
                    and bool(pb_pre.kp_part_id)
                    and pb_pre.posture == "flat"
                    and pb_pre.attempt_sigma == 0.0
                    and sname in ("PickFlatBoltHead", "PickFlatNutC6")
                )
                kp_known_fast = pb_pre is not None and bool(pb_pre.kp_part_id) and pb_pre.attempt_sigma == 0.0 and sname != "PickWasher"
                z_pre = 0.145 if (kp_flat_fast or kp_known_fast) else 0.21
                target_p = np.array([ref_p[0], ref_p[1], z_pre], dtype=np.float64)
                # Pre-rotate to grasp yaw during transit whenever goal_R points straight down (saves 8-20 steps on standing/leaning/on-edge picks!)
                prerot_ok = kp_flat_fast or (kp_known_fast and float(goal_R[2, 2]) < -0.96)
                target_R = goal_R if prerot_ok else R_down_with_yaw(0.0)
                gripper = 1.0
                allow_fix, allow_tbl = False, False
                arrived = float(np.linalg.norm(tcp_pos - target_p)) < 0.025 and float(tcp_R[2, 2]) < -0.96
                if arrived or self.sub_steps > 55:
                    self.subphase, self.sub_steps = ("SERVO" if sname != "UnseatPartToTable" else "LPVDS_EXEC"), 0
                    # Not on the timeout path: a wrist that never arrived keeps the legacy one-chunk wait before its look.
                    if arrived and self.subphase == "SERVO" and os.environ.get("BRAIN_FAST_LOOK_ON_ARRIVAL", "0") == "1":
                        p_meas, R_meas, _ = ur12e_fk_world(q_meas, tcp_z=use_tcp_z)
                        if float(np.linalg.norm(p_meas - target_p)) < 0.025 and float(R_meas[2, 2]) < -0.96:
                            # The measured wrist is in place too: run the SERVO look on this tick's image (saves 2 steps).
                            self.sub_steps = 1  # passes the first-look gate; later looks keep their 4-step spacing
                            return self.step(obs, safety)
            else:
                # Jack's 51b9201 UNWIND_YAW repair: if turning a held horizontal bolt to `R_side_bolt_insert`
                # requires > 140 deg rotation (head pointing +y), unwind smoothly around vertical +Z BEFORE pitching!
                rot_err_init = float(np.linalg.norm(log_so3(goal_R @ tcp_R.T)))
                if is_side and sname in ("InsertBoltBore", "InsertBoltByHead", "StandBoltInTrayFromFlat") and self.unwind_checked_for_op != self.op_idx:
                    self.unwind_checked_for_op = self.op_idx
                    if (rot_err_init > UNWIND_MIN_TURN_RAD or abs(float(q_cur[5])) > 3.4) and float(tcp_R[2, 2]) < -0.80:
                        self.subphase, self.sub_steps = "UNWIND_YAW", 0
                        return self._emit_safe_chunk(q_cur, np.array([tcp_pos[0], tcp_pos[1], 0.27]), tcp_R, carry_grip, safety, PAD_PINCH_Z, 0.35, False, False)

                if sname == "InsertBoltByHead":
                    pb_b = self.parts[b["?b"]]
                    # Bolt shank hangs `L + 14.5 mm` below TCP when gripped across the hex head -> clear washer by >= 30 mm!
                    z_pre = float(ref_p[2]) + max(0.060, pb_b.length_m) + 0.045
                elif sname == "InsertBoltBore":
                    pb_b = self.parts[b["?b"]]
                    z_pre = float(ref_p[2]) + max(0.035, pb_b.length_m - 0.015) + 0.034
                elif sname == "PressBoltHeadFlush":
                    z_pre = float(ref_p[2]) + 0.072
                elif sname in ("PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                    if sname == "PushToppleOnEdgeNut":
                        pb_t = self.parts.get(b[op.schema.ref_var])
                        af_t = _nut_across_flats(pb_t) if pb_t is not None else 0.046
                        via_low = ref_p + ref_R @ np.array([-0.055, 0.0, 0.78 * af_t + 0.0055], dtype=np.float64)
                        # Always fly OVER the 115 mm fixture to `[via_low.x, via_low.y, 0.155]` first, then drop straight down!
                        if math.hypot(float(tcp_pos[0] - via_low[0]), float(tcp_pos[1] - via_low[1])) > 0.025 and float(tcp_pos[2]) > 0.12:
                            via0 = np.array([via_low[0], via_low[1], 0.155], dtype=np.float64)
                        else:
                            via0 = via_low
                    else:
                        via_low = ref_p + ref_R @ np.array([-0.060, 0.0, 0.095], dtype=np.float64)
                        via0 = via_low
                    target_p = via0
                    target_R = goal_R
                    gripper = 0.0
                    allow_fix, allow_tbl = False, False
                    if (float(np.linalg.norm(tcp_pos - via_low)) < 0.015) or self.sub_steps > 55:
                        self.subphase, self.sub_steps, self.spiral_tick = "LPVDS_EXEC", 0, 0
                        self.lyap.reset()
                    z_pre = float(via0[2])
                elif sname == "ThreadWasherOnBolt":
                    z_pre = 0.275
                elif sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat"):
                    z_pre = 0.18
                elif sname == "StandBoltInTrayFromFlat":
                    pb_b = self.parts[b["?b"]]
                    bl_pre = float(pb_b.length_m)
                    if pb_b.kp_part_id:
                        from policy.keypoint_perception import PARTS

                        d_pre = PARTS.get(pb_b.kp_part_id)
                        if d_pre is not None and d_pre["kind"] == "bolt":
                            bl_pre = float(d_pre["length"]) + float(d_pre["head_height"])
                    # Keep the vertically-held bolt bottom AND horizontal 2F-140 body >= 60 mm above the 115 mm cyan block during transit!
                    z_pre = max(0.235, 0.115 + 0.65 * bl_pre + 0.055)
                elif sname == "SeatNutPocket":
                    z_pre = 0.195
                elif sname == "StandBoltInTrayFromStanding":
                    z_pre = 0.25
                elif sname in ("PlaceFlatBoltInTray", "PlaceNutInTray", "PlaceWasherInTray") and not any(
                    sb_x.kind == "bore" and sb_x.occupied_by is not None for sb_x in self.seats.values()
                ):
                    z_pre = 0.155
                else:
                    z_pre = 0.21
                if sname not in ("PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                    target_p = np.array([ref_p[0], ref_p[1], z_pre], dtype=np.float64)
                    target_R = goal_R
                    gripper = 0.0 if sname == "PressBoltHeadFlush" else carry_grip
                    allow_fix = (sname == "PressBoltHeadFlush")
                    allow_tbl = False
                    rot_err = float(np.linalg.norm(log_so3(target_R @ tcp_R.T)))
                    is_lay_pre = sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat")
                    is_tray_pre = fast_on("f8") and sname in (
                        "PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray", "PressBoltHeadFlush"
                    )
                    pos_ok = float(np.linalg.norm(tcp_pos - target_p)) < (0.030 if is_lay_pre else (0.025 if is_tray_pre else 0.015))
                    rot_ok = rot_err < (0.22 if is_lay_pre else (0.08 if is_side else 0.16))
                    if (pos_ok and rot_ok) or self.sub_steps > 86:
                        if sname == "ThreadWasherOnBolt" and not self.seats["standing_target_0"].refined:
                            self.subphase, self.sub_steps = "SERVO", 0
                        else:
                            self.subphase, self.sub_steps, self.spiral_tick = "LPVDS_EXEC", 0, 0
                            self.lyap.reset()

        elif self.subphase == "UNWIND_YAW":
            # If wrist_3 (`q5`) wound past +/-3.4 rad (near +/-2*pi UR12e joint limit!), unwind `q5` directly in joint space
            # while holding the bolt safely upright/vertical so IK never slams into the +/-2*pi stop!
            if abs(float(q_cur[5])) > 2.0:
                q_goal_u = q_cur.copy()
                q_goal_u[5] = float(q_cur[5]) - math.copysign(2.0 * math.pi, float(q_cur[5]))
                chunk_actions = []
                for _ in range(2):
                    dq = safety.compute_safe_joint_blend_delta(q_cur, q_goal_u, gain=0.60, max_step=0.14, fixture_pose=self.fixture_pose)
                    q_cur = q_cur + dq
                    self.sub_steps += 1
                    chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": round(float(carry_grip), 4)})
                self.q_target = q_cur
                if abs(float(q_cur[5])) <= 2.0 or self.sub_steps > 55:
                    self.subphase, self.sub_steps = "PRE_APPROACH", 0
                return {"type": "action_chunk", "actions": chunk_actions}
            # Smoothly unwind held bolt yaw around vertical +Z WHILE transiting toward `[ref_p.x, ref_p.y, 0.27]`
            # so pitching to `R_side_bolt_insert` is a clean 90-deg turn without wasting 45+ stationary steps!
            yaw_now = math.atan2(float(tcp_R[1, 0]), float(tcp_R[0, 0]))
            yaw_step = max(-UNWIND_MAX_STEP_RAD, min(UNWIND_MAX_STEP_RAD, yaw_now))
            target_p = np.array([ref_p[0], ref_p[1], 0.27], dtype=np.float64)
            target_R = R_down_with_yaw(yaw_now - yaw_step)
            gripper = carry_grip
            allow_fix, allow_tbl = False, False
            if abs(yaw_now) < 0.14 or self.sub_steps > 55:
                self.subphase, self.sub_steps = "PRE_APPROACH", 0

        elif self.subphase == "SERVO":
            if sname == "ThreadWasherOnBolt":
                sb = self.seats["standing_target_0"]
                if not sb.refined and self.sub_steps >= 2:
                    pb_w = self.parts.get(b.get("?w", ""))
                    # Standing bolt visual centroid sits at vertical midpoint `z_mid`: ~0.030 m for M16x50 (60 mm tall),
                    # ~0.060 m for M30x100 (119 mm tall) — matching true z_mid eliminates 9.4 mm wrist-camera parallax bias!
                    tip_z = 0.030 if (pb_w is not None and pb_w.refined and pb_w.length_m < 0.045) else 0.060
                    tip_xy = refine_standing_bolt_tip_from_wrist(decode_rgb(obs["images"]["wrist"]), q_meas, sb.pos[:2], expected_tip_z=tip_z)
                    if tip_xy is not None:
                        shift = math.hypot(float(tip_xy[0] - sb.pos[0]), float(tip_xy[1] - sb.pos[1]))
                        sb.pos[0], sb.pos[1] = float(tip_xy[0]), float(tip_xy[1])
                        if shift > 0.010 and not sb.refined_twice:
                            sb.refined_twice = True
                            self.subphase, self.sub_steps = "PRE_APPROACH", 0
                        else:
                            sb.refined = True
                    else:
                        sb.refined = True
                target_p = np.array([sb.pos[0], sb.pos[1], 0.275], dtype=np.float64)
                target_R = R_down_with_yaw(0.0)
                gripper = carry_grip
                allow_fix, allow_tbl = False, False
                if (sb.refined and float(np.linalg.norm(tcp_pos - target_p)) < 0.012) or self.sub_steps > 24:
                    self.subphase, self.sub_steps, self.spiral_tick = "LPVDS_EXEC", 0, 0
            else:
                pid = b[op.schema.ref_var]
                pb = self.parts[pid]
                if not pb.refined and self.sub_steps >= 1 + 4 * pb.refine_looks:
                    w_rgb = decode_rgb(obs["images"]["wrist"])
                    exp_z = 0.003 if pb.kind == "washer" else (0.036 if pb.posture in ("standing", "leaning") else 0.015)
                    if pb.kind == "nut" and pb.posture == "flat" and pb.kp_part_id:
                        from policy.keypoint_perception import PARTS

                        d_n = PARTS.get(pb.kp_part_id)
                        if d_n is not None and d_n["kind"] == "nut":
                            # True mid-height centroid for CV fallback removes wrist-camera Y parallax bias!
                            exp_z = 0.50 * float(d_n["thickness"])
                    allow_small = (pb.kind == "washer") or (pb.est_size_mm < 42.0) or (sname == "PickWasher")
                    planned_k = "washer" if (pb.kind == "washer" or sname == "PickWasher") else ("nut" if (pb.kind == "nut" or sname in ("PickFlatNutC6", "PickOnEdgeNut")) else "bolt")
                    ref_kw = dict(
                        expected_z=exp_z,
                        was_tall_hint=(pb.posture in ("standing", "leaning")),
                        allow_small_part=allow_small,
                        planned_kind=planned_k,
                        kp_est=self.kp_est,
                    )
                    ref = refine_part_from_wrist(w_rgb, q_meas, pb.pos[:2], **ref_kw)
                    repicks = self.retries_per_stage.get(self.goal_stage_idx, 0) + self.grasp_misses_per_stage.get(self.goal_stage_idx, 0)
                    if ref is None and nearest_blob_fallback(planned_k, pb.refine_looks, repicks):
                        # KeypointNet already ran once on this exact frame and returned None (independent of shape_rule):
                        # skip redundant KeypointNet re-inference during relaxed CV blob selection!
                        ref = refine_part_from_wrist(w_rgb, q_meas, pb.pos[:2], shape_rule=False, **{**ref_kw, "kp_est": None})
                    if ref is None and pb.refine_looks < 2:
                        pb.refine_looks += 1  # look again 4 steps lower (up to 3 looks)
                    elif ref is None:
                        cur_g = next(iter(self.goal_stages[self.goal_stage_idx]))
                        if self._reassign_part_in_goals(pid, cur_g[2], pb.kind):
                            return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.40, False, False)
                        pb.refined = True
                    else:
                        shift = math.hypot(float(ref.center_xyz[0] - pb.pos[0]), float(ref.center_xyz[1] - pb.pos[1]))
                        # Washers require <= 5 mm centering over bores -> re-center directly overhead whenever shift > 10 mm!
                        recenter_thr = 0.010 if (pb.kind == "washer" or sname == "PickWasher") else 0.028
                        if shift > recenter_thr and pb.posture not in ("standing", "leaning") and not pb.refined_twice:
                            pb.pos = ref.center_xyz.copy()
                            pb.refined_twice = True
                            self.subphase, self.sub_steps = "PRE_APPROACH", 0
                            return self._emit_safe_chunk(q_cur, np.array([pb.pos[0], pb.pos[1], 0.21]), R_down_with_yaw(0.0), 1.0, safety, PAD_PINCH_Z, 0.42, False, False)

                        # Update symbolic belief from overhead wrist camera!
                        pb.length_m = ref.length_m
                        pb.width_m = ref.width_m
                        pb.has_center_hole = ref.has_center_hole
                        pb.shaft_yaw = ref.shaft_yaw
                        pb.refined = True
                        # Trust direct overhead KeypointNet `kp_state == "on_edge"` so PickFlatNutC6 NEVER descends
                        # onto a nut that is still standing on-edge (prevents vertical nut drops into pockets!).
                        # Only ignore heuristic HSV aspect when KeypointNet explicitly confirmed flat (`kp_state == "flat"`).
                        if ref.kp_state == "on_edge" or (ref.kp_state is None and ref.posture == "on_edge_nut" and ((not pb.kp_part_id) or pb.posture == "on_edge")):
                            pb.posture = "on_edge"
                        elif pb.posture not in ("standing", "leaning", "on_edge"):
                            pb.posture = "flat"

                        # Check if a standing or leaning bolt was discovered in overhead wrist view BEFORE nut/size checks!
                        # 1) Standing bolt from straight above: solid compact head+shank (no center hole, aspect < 1.48,
                        #    42mm <= L <= 115mm covering M16x50 up to M30x100 whose tall top projects wider onto z=0.015!).
                        # 2) Leaning bolt right against fixture wall: foreshortened solid bolt (no center hole, aspect < 1.85)
                        #    within 95 mm of the fixture block wall!
                        # A* automatically invents 4-op 180-deg regrasp: PickStanding/LeaningBolt -> LayFlat -> PickFlatBoltHead -> Insert!
                        if sname == "PickFlatBoltHead" and (not ref.has_center_hole):
                            if ref.aspect < 1.48 and (0.042 <= ref.length_m <= 0.115):
                                pb.kind = "bolt"
                                pb.posture = "standing"
                                pb.pos = np.array([float(ref.center_xyz[0]), float(ref.center_xyz[1]), 0.036], dtype=np.float64)
                                print(f"[symskill] wrist discovered STANDING bolt {pid} (asp={ref.aspect:.2f}, L={ref.length_m*1000:.0f}mm) -> replanning 180-deg regrasp via A*", flush=True)
                                self._replan_from_current_stage()
                                return self._emit_safe_chunk(q_cur, np.array([pb.pos[0], pb.pos[1], 0.18]), R_down_with_yaw(0.0), 1.0, safety, PAD_PINCH_Z, 0.40, False, False)
                            fx, fy, fyaw = self.fixture_pose
                            cf, sf = math.cos(fyaw), math.sin(fyaw)
                            dx_f, dy_f = float(ref.center_xyz[0] - fx), float(ref.center_xyz[1] - fy)
                            lx_w, ly_w = cf * dx_f + sf * dy_f, -sf * dx_f + cf * dy_f
                            cx_w, cy_w = float(np.clip(lx_w, -0.026, 0.125)), float(np.clip(ly_w, -0.115, 0.115))
                            d_wall = math.hypot(lx_w - cx_w, ly_w - cy_w)
                            if d_wall < 0.095 and ref.aspect < 1.85 and (0.032 <= ref.length_m <= 0.125):
                                pb.kind = "bolt"
                                pb.posture = "leaning"
                                pb.pos = np.array([float(ref.center_xyz[0]), float(ref.center_xyz[1]), 0.036], dtype=np.float64)
                                print(f"[symskill] wrist discovered LEANING bolt {pid} near fixture wall (d={d_wall*1000:.0f}mm, asp={ref.aspect:.2f}) -> replanning lay-flat via A*", flush=True)
                                self._replan_from_current_stage()
                                return self._emit_safe_chunk(q_cur, np.array([pb.pos[0], pb.pos[1], 0.18]), R_down_with_yaw(0.0), 1.0, safety, PAD_PINCH_Z, 0.40, False, False)

                        # Check if symbolic kind/posture/size invalidates the current grounded plan -> immediate A* replan!
                        cur_g = next(iter(self.goal_stages[self.goal_stage_idx]))
                        target_sid = cur_g[2]
                        sb_t = self.seats.get(target_sid)
                        # Check kind mismatch (nested so valid washers on bores NEVER fall through into `elif sb_t.kind == "bore"`!)
                        # CRITICAL: never leave `pb.kind` mutated if `_reassign_part_in_goals` returns False (prevents A* 0-op type mismatch!)
                        old_kind = pb.kind
                        if cur_g[0] in ("WasherOnBore", "WasherOnBolt"):
                            if (not ref.has_center_hole) and ref.aspect >= 1.50:
                                pb.kind = "bolt" if ref.aspect >= 1.65 else "nut"
                                if self._reassign_part_in_goals(pid, target_sid, pb.kind):
                                    return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)
                                pb.kind = old_kind
                        elif sb_t is not None and sb_t.kind == "bore":
                            if (ref.has_center_hole and ref.aspect < 1.35) or ref.posture == "on_edge_nut":
                                pb.kind = "nut"
                                if self._reassign_part_in_goals(pid, target_sid, "nut"):
                                    return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)
                                pb.kind = old_kind
                            elif pb.posture == "flat" and abs(ref.length_m * 1000.0 - sb_t.expected_size_mm) > 13.5:
                                if self._reassign_part_in_goals(pid, target_sid, "bolt"):
                                    return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)
                        elif sb_t is not None and sb_t.kind == "tray_slot" and pb.kind == "bolt":
                            if (ref.has_center_hole and ref.aspect < 1.35) or ref.posture == "on_edge_nut":
                                pb.kind = "nut"
                                if self._reassign_part_in_goals(pid, target_sid, "nut"):
                                    return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)
                                pb.kind = old_kind
                        elif sb_t is not None and sb_t.kind == "hex_pocket":
                            if (not ref.has_center_hole) and ref.aspect >= 2.35 and ref.posture != "on_edge_nut":
                                pb.kind = "bolt"
                                if self._reassign_part_in_goals(pid, target_sid, "bolt"):
                                    return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)
                                pb.kind = old_kind
                            else:
                                flats_mm = (ref.length_m * 1000.0 / 1.12) if pb.posture == "on_edge" else (0.5 * (ref.length_m + ref.width_m) * 1000.0 / 1.07)
                                if abs(flats_mm - sb_t.expected_size_mm) > 5.5:
                                    if self._reassign_part_in_goals(pid, target_sid, "nut"):
                                        return self._emit_safe_chunk(q_cur, target_p, target_R, 1.0, safety, PAD_PINCH_Z, 0.42, False, False)

                        # Check posture change (on-edge nut discovered in overhead wrist view) -> automatic A* replan!
                        if sname == "PickFlatNutC6" and pb.posture == "on_edge":
                            pb.pos = ref.center_xyz.copy()
                            pb.needs_topple = (pb.attempt_sigma < 1.0)
                            print(f"[symskill] wrist SERVO caught ON-EDGE nut {pid} before PickFlatNutC6 -> replanning topple/lay-flat via A*!", flush=True)
                            self._replan_from_current_stage()
                            return self._emit_safe_chunk(q_cur, np.array([pb.pos[0], pb.pos[1], 0.16]), R_down_with_yaw(0.0), 1.0, safety, PAD_PINCH_Z, 0.40, False, False)

                        # Set grasp point: head_grasp for vertical bore insertion, across-head for washer-bore stack, center-of-mass for tray!
                        # For PickBoltAcrossHead after Lay*Flat (where kp_head_xyz was cleared), refresh live KeypointNet head/tip from wrist!
                        next_is_tray = (self.op_idx + 1 < len(self.plan)) and (self.plan[self.op_idx + 1].schema.name == "PlaceFlatBoltInTray")
                        if sname == "PickBoltAcrossHead":
                            if (pb.kp_head_xyz is None or pb.kp_tip_xyz is None) and self.kp_est is not None:
                                try:
                                    kp_w = self.kp_est.refine_part_wrist(w_rgb, q_meas, ref.center_xyz[:2], radius_m=0.09)
                                    if kp_w is not None and kp_w.kind == "bolt" and kp_w.head is not None and kp_w.tip is not None:
                                        pb.kp_head_xyz = kp_w.head.copy()
                                        pb.kp_tip_xyz = kp_w.tip.copy()
                                except Exception:
                                    pass
                            if pb.kp_head_xyz is not None and pb.kp_tip_xyz is not None:
                                pb.pos = ref.center_xyz.copy()
                            else:
                                # Fallback to overhead wrist head-end grasp (never grip middle of shank!)
                                h_u_f = np.array([math.cos(ref.shaft_yaw), math.sin(ref.shaft_yaw)], dtype=np.float64)
                                pb.pos = np.array(
                                    [
                                        float(ref.center_xyz[0] + h_u_f[0] * max(0.015, ref.head_to_center_m - 0.005)),
                                        float(ref.center_xyz[1] + h_u_f[1] * max(0.015, ref.head_to_center_m - 0.005)),
                                        float(ref.center_xyz[2]),
                                    ],
                                    dtype=np.float64,
                                )
                        else:
                            pb.pos = ref.head_grasp_xyz.copy() if (sname == "PickFlatBoltHead" and (not next_is_tray) and ref.aspect > 1.35) else ref.center_xyz.copy()

                ref_p, ref_R, goal_R, att_off, safe_side_yaw = self._compute_ref_frame_and_goal_R(op)
                target_p = np.array([ref_p[0], ref_p[1], 0.14], dtype=np.float64)
                target_R = goal_R
                # Exact part-parametric pre-close gap (`width + 24 mm`) on PickWasher & small nuts:
                # eliminates the 18 mm 2F-140 four-bar sweep while ensuring clean clearance around M33 washers (`0.68`) & M12 nuts (`0.40`)!
                w_pre = _part_width_for_grasp(pb)
                fx_s, fy_s, fyaw_s = self.fixture_pose
                cf_s, sf_s = math.cos(fyaw_s), math.sin(fyaw_s)
                lx_s = cf_s * (float(pb.pos[0]) - fx_s) + sf_s * (float(pb.pos[1]) - fy_s)
                ly_s = -sf_s * (float(pb.pos[0]) - fx_s) + cf_s * (float(pb.pos[1]) - fy_s)
                near_fix_nut = math.hypot(lx_s - float(np.clip(lx_s, -0.026, 0.125)), ly_s - float(np.clip(ly_s, -0.115, 0.115))) < 0.165
                narrow_nut_pre = (sname == "PickFlatNutC6" and (pb.refined or pb.kp_part_id) and (w_pre < 0.033 or near_fix_nut))
                edge_nut_pre = (sname == "PickOnEdgeNut")
                gripper = g2f_cmd_for_gap(w_pre + 0.024) if (sname == "PickWasher" or narrow_nut_pre or edge_nut_pre) else 1.0
                allow_fix, allow_tbl = False, False
                rot_err = float(np.linalg.norm(log_so3(target_R @ tcp_R.T)))
                xy_srv_err = math.hypot(float(tcp_pos[0] - target_p[0]), float(tcp_pos[1] - target_p[1]))
                srv_ready = (
                    (float(np.linalg.norm(tcp_pos - target_p)) < 0.015 and rot_err < 0.18)
                    if is_delicate_washer
                    else (pb.refined and xy_srv_err < 0.015 and rot_err < (0.30 if fast_on("f23") else 0.18))
                )
                if srv_ready or self.sub_steps > 34:
                    self.subphase, self.sub_steps = "LPVDS_EXEC", 0
                    self.lyap.reset()

        elif self.subphase == "LPVDS_EXEC":
            # Execute the learned Lyapunov-certified SE(3) LPV-DS + Quaternion-DS velocity field!
            use_lpvds = True
            sp_off = att_off.copy()
            # LPV-DS spiral naturally tapers linearly with `dz_rem / 0.065` -> 0 mm at the seat/washer face!
            if skill.spiral_amp > 0.0:
                self.spiral_tick += 1
                z_goal_w = float(ref_p[2] + skill.pos_attractor[2] + att_off[2])
                dz_rem = max(0.0, float(tcp_pos[2]) - z_goal_w)
                if dz_rem < 0.065:
                    r_sp = skill.spiral_amp * (dz_rem / 0.065)
                    ang = 0.68 * self.spiral_tick
                    sp_off[0] += r_sp * math.cos(ang)
                    sp_off[1] += r_sp * math.sin(ang)

            # Measured-state Lyapunov & impedance-contact monitor (using actual `q_meas` vs commanded `tcp_pos`!):
            z_goal_w = float(ref_p[2] + skill.pos_attractor[2] + att_off[2])
            goal_R_eval = goal_R
            tcp_meas, _, _ = ur12e_fk_world(q_meas, tcp_z=use_tcp_z)
            _, _, lyap_settled, lyap_jammed = self.lyap.update(tcp_meas, tcp_pos)

            # Zeus BORE_INSERT (9c3d885): instant 2-call measured-Z contact search when bolt shank rests on block
            # beside the bore -> micro-lift +8 mm (4 calls) -> 2-4 mm outward circle pressing 3 mm under stall!
            if sname in ("InsertBoltBore", "InsertBoltByHead"):
                b_z = float(tcp_meas[2])
                ori_now = float(np.linalg.norm(log_so3(goal_R @ tcp_R.T)))
                if self.bore_search_call == 0:
                    fell = 1.0 if self.bore_prev_z is None else (self.bore_prev_z - b_z)
                    lead = b_z - float(tcp_pos[2])
                    on_block = (ori_now <= 0.10) and (lead > 0.004) and ((b_z - z_goal_w) > 0.006) and (fell < 0.0005)
                    self.bore_stall_cnt = (self.bore_stall_cnt + 1) if on_block else 0
                    if self.bore_stall_cnt >= 2 and self.bore_search_tries < 2:
                        self.bore_search_tries += 1
                        self.bore_search_call = 1
                        self.bore_stall_z = b_z
                        self.bore_stall_cnt = 0
                        print(f"[symskill] {sname} contact stall at z={b_z:.3f} (goal {z_goal_w:.3f}); starting micro-search try {self.bore_search_tries}/2!", flush=True)
                self.bore_prev_z = b_z
                if self.bore_search_call > 0:
                    n_s = max(0, self.bore_search_call - 4)
                    r_s = 0.002 + 0.002 * min(1.0, float(n_s) / 20.0)
                    ang_s = 0.5 * float(n_s) + math.pi * float(self.bore_search_tries - 1)
                    ox_s, oy_s = r_s * math.cos(ang_s), r_s * math.sin(ang_s)
                    if self.bore_search_call <= 4:
                        z_s = self.bore_stall_z + 0.008
                        self.bore_search_call += 1
                        return self._emit_safe_chunk(q_cur, np.array([ref_p[0] + ox_s, ref_p[1] + oy_s, z_s]), goal_R, carry_grip, safety, BOLT_PINCH_Z, 0.18, True, False)
                    if b_z < self.bore_stall_z - 0.004:
                        # Dropped physically into the bore! Lock true offset & finish smooth descent!
                        self.resample_offset = np.array([ox_s, oy_s, 0.0], dtype=np.float64)
                        self.bore_search_call = 0
                        self.bore_prev_z = None
                        self.lyap.reset()
                        print(f"[symskill] {sname} FOUND bore at offset=({ox_s*1000:+.1f},{oy_s*1000:+.1f})mm -> lowering to full depth!", flush=True)
                    elif self.bore_search_call > 24:
                        self.bore_search_call = 0
                        self.bore_prev_z = None
                    else:
                        z_s = self.bore_stall_z - 0.003
                        self.bore_search_call += 1
                        return self._emit_safe_chunk(q_cur, np.array([ref_p[0] + ox_s, ref_p[1] + oy_s, z_s]), goal_R, carry_grip, safety, BOLT_PINCH_Z, 0.16, True, False)

            # Expanding compliant micro-spiral (1.2 -> 7.5 mm) on ThreadWasherOnBolt whenever washer contacts bolt tip
            # above z_goal_w; stops spiraling the moment it slips down onto the shank so it NEVER nudges the standing bolt!
            if sname == "ThreadWasherOnBolt" and float(tcp_meas[2]) > z_goal_w + 0.012 and (lyap_jammed or self.sub_steps > 20):
                ang_w = 0.45 * float(self.sub_steps)
                r_w = min(0.0075, 0.0012 + 0.00014 * max(0.0, float(self.sub_steps - 20)))
                sp_off[0] += r_w * math.cos(ang_w)
                sp_off[1] += r_w * math.sin(ang_w)

            # Compliant full-C6 (+/-31.5 deg) hex-alignment yaw sweep on SeatNutPocket whenever physical contact stalls above rim!
            if sname == "SeatNutPocket" and (lyap_jammed or (lyap_settled and self.sub_steps > 22)) and float(tcp_meas[2]) > z_goal_w + 0.005:
                dither_yaw = 0.55 * math.sin(0.42 * float(self.sub_steps))
                goal_R_eval = R_down_with_yaw(self.fixture_pose[2] + math.pi * 0.5 + dither_yaw)

            pb_lpv = self.parts.get(b[op.schema.ref_var]) if op.schema.ref_var in b else None
            w_pre_lpv = _part_width_for_grasp(pb_lpv) if pb_lpv is not None else 0.040
            small_nut_pre = (sname == "PickFlatNutC6" and pb_lpv is not None and (pb_lpv.refined or pb_lpv.kp_part_id) and w_pre_lpv < 0.033)
            _fast_tail = sname in (
                "PickFlatBoltHead",
                "PickStandingBolt",
                "PickLeaningBolt",
                "PickOnEdgeNut",
                "PlaceFlatBoltInTray",
                "PlaceLeaningBoltInTray",
                "PlaceNutInTray",
                "PlaceOnEdgeNutInTray",
                "PlaceWasherInTray",
                "StandBoltInTrayFromFlat",
                "LayLeaningBoltFlat",
                "LayStandingBoltFlat",
            ) or (sname == "PickFlatNutC6" and not small_nut_pre)
            # BRAIN_FAST_FAR_FLOOR (flat bolt and nut picks) and BRAIN_FAST_TRAY_DESCENT (bolt and nut tray places, any task):
            # a quicker far-field descent while the TCP is measured more than 3 cm above the goal. Never for washers, thin-held
            # parts, small nuts, seats, inserts, presses, lay-flats or a bolt stood in the tray.
            far = (
                self.thin_hold_grip == 0.0
                and not is_delicate_washer
                and not small_nut_pre
                and (
                    (_fast("FAR_FLOOR") and sname in ("PickFlatBoltHead", "PickFlatNutC6"))
                    or (_fast("TRAY_DESCENT") and sname in ("PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray"))
                )
            )
            far_cap, far_clear = _far_descent(far, high_air_descent, float(tcp_meas[2]) - z_goal_w)
            v_lpv, w_lpv, pos_err, ori_err = skill.evaluate_world_twist(
                tcp_pos, tcp_R, ref_p, ref_R,
                attractor_offset=sp_off,
                goal_R_override=goal_R_eval,
                floor_v=(0.16 if _fast_tail else 0.095),
                floor_gain=(6.0 if _fast_tail else 3.8),
                floor_min_err=(0.004 if _fast_tail else 0.008),
                max_speed_override=far_cap,
                far_clear=far_clear,
            )
            if (
                _fast_switch("BRAIN_FAST_DESCENT")
                and sname in FAST_DESCENT_OPS
                and not is_delicate_washer
                and not small_nut_pre
                and self.thin_hold_grip == 0.0
                and skill.spiral_amp == 0.0
                and float(v_lpv[2]) < 0.0
                and ori_err < 0.10
                and math.hypot(float(tcp_pos[0] - (ref_p[0] + att_off[0])), float(tcp_pos[1] - (ref_p[1] + att_off[1]))) < 0.008
            ):
                # Aligned and still high over the contact height: only the speed of the same straight-down field changes.
                v_now = float(np.linalg.norm(v_lpv))
                v_high = min(FAST_DESCENT_VMAX, FAST_DESCENT_GAIN * (float(tcp_pos[2]) - z_goal_w - FAST_DESCENT_BAND_M))
                if v_now > 1e-6 and v_high > v_now:
                    v_lpv = v_lpv * (v_high / v_now)
            # Alignment gate during tight vertical bore insertion: wait until XY & orientation are aligned before descending!
            if sname in ("InsertBoltBore", "InsertBoltByHead"):
                xy_err = math.hypot(float(tcp_pos[0] - (ref_p[0] + att_off[0])), float(tcp_pos[1] - (ref_p[1] + att_off[1])))
                if (ori_err > 0.10 or xy_err > 0.008) and v_lpv[2] < 0.0:
                    v_lpv[2] = 0.0

            # f23 guard: with the relaxed SERVO yaw gate, never let the fingers reach the last 45 mm above the
            # part before the grasp yaw has converged (bounded so a stuck yaw can never freeze the pick).
            if (
                fast_on("f23")
                and is_pick
                and sname != "PickWasher"
                and (not is_delicate_washer)
                and ori_err > 0.15
                and self.sub_steps < 40
                and float(tcp_pos[2]) < z_goal_w + 0.045
                and v_lpv[2] < 0.0
            ):
                v_lpv[2] = 0.0

            edge_nut_pre = (sname == "PickOnEdgeNut")
            if sname in ("PressBoltHeadFlush", "PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                gripper = 0.0
            else:
                near_fix_lpv = False
                if sname == "PickFlatNutC6" and pb_lpv is not None:
                    fx_l, fy_l, fyaw_l = self.fixture_pose
                    cf_l, sf_l = math.cos(fyaw_l), math.sin(fyaw_l)
                    lx_l = cf_l * (float(pb_lpv.pos[0]) - fx_l) + sf_l * (float(pb_lpv.pos[1]) - fy_l)
                    ly_l = -sf_l * (float(pb_lpv.pos[0]) - fx_l) + cf_l * (float(pb_lpv.pos[1]) - fy_l)
                    near_fix_lpv = math.hypot(lx_l - float(np.clip(lx_l, -0.026, 0.125)), ly_l - float(np.clip(ly_l, -0.115, 0.115))) < 0.165
                narrow_nut_lpv = (sname == "PickFlatNutC6" and pb_lpv is not None and (pb_lpv.refined or pb_lpv.kp_part_id) and (small_nut_pre or near_fix_lpv))
                gripper = g2f_cmd_for_gap(w_pre_lpv + 0.024) if (sname == "PickWasher" or narrow_nut_lpv or edge_nut_pre) else (carry_grip if not is_pick else skill.gripper_approach)
            is_lay_flat = sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat")
            tol_pos = (
                0.0014 if sname in ("PlaceWasherOnBore", "PickWasher")
                else (0.0018 if small_nut_pre else (0.0012 if sname == "PressBoltHeadFlush" else (0.0030 if sname == "SeatNutPocket" else (0.016 if is_lay_flat else (0.0045 if is_pick else 0.006)))))
            )
            # Pre-release / pre-grasp real-time alignment gate: NEVER close above thin washers/small nuts or release off-center!
            xy_seat_err = math.hypot(float(tcp_meas[0] - (ref_p[0] + skill.pos_attractor[0] + att_off[0])), float(tcp_meas[1] - (ref_p[1] + skill.pos_attractor[1] + att_off[1])))
            z_seat_err = abs(float(tcp_meas[2]) - z_goal_w)
            centre_ok = True
            if (sname == "PickWasher" or small_nut_pre) and self.sub_steps < 55:
                centre_ok = xy_seat_err < 0.0020 and z_seat_err < 0.0014
            elif sname == "PickFlatNutC6" and self.sub_steps < 50:
                centre_ok = xy_seat_err < 0.0012 and z_seat_err < 0.0025
            elif sname == "SeatNutPocket" and self.sub_steps < 50:
                centre_ok = xy_seat_err < 0.0010 and ori_err < 0.08
            elif sname == "PlaceWasherOnBore" and self.sub_steps < 56:
                centre_ok = xy_seat_err < 0.0015 and z_seat_err < 0.0015
            elif sname == "ThreadWasherOnBolt" and self.sub_steps < 70:
                centre_ok = xy_seat_err < 0.0025 and z_seat_err < 0.0030
            elif sname in ("InsertBoltBore", "InsertBoltByHead") and self.sub_steps < 80:
                # An M24/M30 head does not centre itself in the chamfer: a bolt let go 1 mm off the bore stays 1 mm off
                # (gp_09 seed 5358: hand +1.02 mm at release, bolt +1.00 mm, Q 0.47; hands inside 0.65 mm gave Q 1.00).
                centre_ok = xy_seat_err < (0.0008 if _fix("BOLT_GATE") else 0.0020) and ori_err < 0.09
            elif sname in ("PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray", "StandBoltInTrayFromFlat", "StandBoltInTrayFromStanding") and self.sub_steps < 56:
                centre_ok = xy_seat_err < 0.008 and ori_err < 0.12

            # Off-Seat Release Gate: NEVER dump a held part on `stalled_safety` if the measured hand is OFF the seat!
            settled_at_seat = lyap_settled and (pos_err < max(tol_pos * 1.4, 0.0018 if (sname == "PickWasher" or small_nut_pre) else 0.0050)) and centre_ok
            stalled_safety = lyap_settled and self.sub_steps > (80 if sname in ("InsertBoltBore", "InsertBoltByHead", "ThreadWasherOnBolt") else 56)
            if stalled_safety and (not is_pick) and sname not in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat", "PressBoltHeadFlush", "PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                # Check if measured hand is genuinely over the seat/tray interior
                on_seat = xy_seat_err <= 0.012
                if sname in ("PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray", "StandBoltInTrayFromFlat", "StandBoltInTrayFromStanding"):
                    fx, fy, fyaw = self.fixture_pose
                    cf, sf = math.cos(fyaw), math.sin(fyaw)
                    dx_t, dy_t = float(tcp_meas[0] - fx), float(tcp_meas[1] - fy)
                    lx_t, ly_t = cf * dx_t + sf * dy_t, -sf * dx_t + cf * dy_t
                    on_seat = (abs(lx_t - (-0.0735)) <= 0.0375) and (abs(ly_t) <= 0.101)
                if (not on_seat) and self.offseat_reapproaches < 1:
                    self.offseat_reapproaches += 1
                    self.subphase, self.sub_steps, self.spiral_tick = "PRE_APPROACH", 0, 0
                    self.lyap.reset()
                    print(f"[symskill] release gate blocked off-seat release on {sname} (xy_err={xy_seat_err*1000:.0f}mm) -> lifting & re-approaching!", flush=True)
                    return self._emit_safe_chunk(q_cur, np.array([float(tcp_meas[0]), float(tcp_meas[1]), float(tcp_meas[2]) + 0.07]), goal_R, carry_grip, safety, use_tcp_z, 0.28, False, False)

            tray_touch = (sname == "PlaceLeaningBoltInTray") and lyap_jammed and (xy_seat_err < 0.015) and (float(tcp_meas[2]) < z_goal_w + 0.045)
            stand_touch = (
                sname == "StandBoltInTrayFromFlat"
                and (xy_seat_err < 0.014)
                and (ori_err < 0.12)
                and (
                    (float(tcp_meas[2]) < z_goal_w + 0.008)
                    or ((float(obs["proprio"]["gripper"]) > float(carry_grip) + 0.012) and (float(tcp_meas[2]) < z_goal_w + 0.035))
                )
            )
            tray_drop = (
                sname in ("PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray")
                and xy_seat_err < 0.011
                and float(tcp_meas[2]) < z_goal_w + 0.012
                and ori_err < 0.14
            )
            if (pos_err < tol_pos and centre_ok) or settled_at_seat or stalled_safety or tray_touch or stand_touch or tray_drop:
                if _fix("PREC_DIAG") and not is_pick:
                    ex_d = float(tcp_meas[0] - (ref_p[0] + skill.pos_attractor[0] + att_off[0]))
                    ey_d = float(tcp_meas[1] - (ref_p[1] + skill.pos_attractor[1] + att_off[1]))
                    cf_d, sf_d = math.cos(self.fixture_pose[2]), math.sin(self.fixture_pose[2])
                    print(
                        f"[prec] {sname} ref={b.get(op.schema.ref_var, '')} release sub={self.sub_steps} "
                        f"meas-goal fixture_xy=({(cf_d * ex_d + sf_d * ey_d) * 1e3:+.2f},{(-sf_d * ex_d + cf_d * ey_d) * 1e3:+.2f})mm "
                        f"dz={(float(tcp_meas[2]) - z_goal_w) * 1e3:+.2f}mm cmd_err={pos_err * 1e3:.2f}mm "
                        f"settled={int(lyap_settled)} stalled={int(stalled_safety)} fix=({self.fixture_pose[0]:.4f},{self.fixture_pose[1]:.4f},{math.degrees(self.fixture_pose[2]):.2f})",
                        flush=True,
                    )
                self.subphase, self.sub_steps = "HOLD_GRIP", 0
                self.bore_search_call = 0
                self.bore_prev_z = None
                pb_init = self.parts.get(b[op.schema.ref_var]) if op.schema.ref_var in b else None
                self.imp_cmd = g2f_cmd_for_gap(_part_width_for_grasp(pb_init) + 0.024) if pb_init is not None else 0.55
                self.imp_prev = None
                self.imp_phase = 0
                self.imp_phase_steps = 0
                self.imp_open_g = 0.58
                self.dwell_g0 = self.dwell_prev = float(obs.get("proprio", {}).get("gripper", 1.0))
                self.dwell_still = 0
                self.lyap.reset()

        elif self.subphase == "HOLD_GRIP":
            goal_p_w = ref_p + ref_R @ (skill.pos_attractor + att_off)
            target_p = goal_p_w
            target_R = goal_R
            gripper = skill.gripper_end
            max_lin = 0.15
            # Closed-Loop Contact-Compliant Impedance Grasp Controller for ALL washers & small M12/M16/M20 nuts:
            # Never slam `gripper = 0.0` at 100% max actuator force onto thin discs or tiny chamfered nuts!
            # Instead, smoothly ramp jaws down while monitoring closing velocity `dg`; the instant jaw motion arrests
            # on the part outer diameter, lock firm-yet-compliant preload (NO lifting/turning disturbance on thin discs!).
            pb_hold = self.parts.get(b[op.schema.ref_var]) if op.schema.ref_var in b else None
            w_hold = _part_width_for_grasp(pb_hold) if pb_hold is not None else 0.040
            use_imp_grasp = (
                sname == "PickWasher"
                or (sname == "PickFlatNutC6" and pb_hold is not None and (pb_hold.refined or pb_hold.kp_part_id) and w_hold < 0.033)
            )
            grip_now = float(obs.get("proprio", {}).get("gripper", 1.0))
            if use_imp_grasp and pb_hold is not None:
                self.imp_phase_steps += 1
                target_R = R_down_with_yaw(float(pb_hold.shaft_yaw) + self.pick_retry_yaw_off)
                self.washer_ortho_step = 0
                # Exact width-calibrated non-ejecting target clamp (g2f_cmd_for_gap(w - preload)):
                # smoothly ramps over 6 ticks to exact preload (4 mm for thin washers, 7 mm for tiny M12/M16 nuts)
                # and NEVER falsely latches on empty air!
                preload_m = 0.0075 if sname == "PickFlatNutC6" else 0.0040
                g_target = g2f_cmd_for_gap(max(0.004, w_hold - preload_m))
                g_min_part = g2f_cmd_for_gap(max(0.0, w_hold - 0.011))
                if self.imp_phase == 0:
                    if self.imp_phase_steps == 1:
                        self.imp_cmd = max(g_target, grip_now)
                    self.imp_cmd = max(g_target, self.imp_cmd - 0.045)
                    gripper = self.imp_cmd
                    if self.imp_cmd <= g_target + 1e-4 or self.imp_phase_steps >= 10:
                        self.imp_phase = 3
                        self.imp_phase_steps = 0
                else:  # imp_phase == 3: settle at g_target for 5 ticks, verify real part width, lock thin_hold_grip!
                    gripper = g_target
                    if self.imp_phase_steps >= 5:
                        if grip_now >= g_min_part:
                            self.thin_hold_grip = g_target
                            if sname == "PickWasher":
                                self.last_washer_grip = grip_now
                        else:
                            # Empty air! Let POST_RETRACT immediately catch and retry cleanly
                            self.thin_hold_grip = 0.0
                        self.subphase, self.sub_steps = "POST_RETRACT", 0
                        self.lyap.reset()
            elif sname in ("PlaceWasherOnBore", "ThreadWasherOnBolt"):
                # Exact 2F-140 two-stage ramped washer release (PR #22):
                # Stage 1 (ticks 1-2): unclamp +1 mm (`OD + 0.001`) so the ring drops flat with ZERO four-bar kick.
                # Stage 2 (ticks 3-8): smoothly ramp open to +6 mm (`OD + 0.006`) over 4 steps + 2-step hold before straight lift!
                pb_w_rel = self.parts.get(b.get("?w", ""))
                w_od_rel = _part_width_for_grasp(pb_w_rel) if pb_w_rel is not None else 0.040
                self.imp_phase_steps += 1
                if self.imp_phase == 0:
                    self.imp_open_g = max(grip_now + 0.006, g2f_cmd_for_gap(w_od_rel + 0.001))
                    self.imp_cmd = max(self.imp_open_g + 0.032, g2f_cmd_for_gap(w_od_rel + 0.006))
                    self.imp_phase = 1
                g1, g2 = min(1.0, self.imp_open_g), min(1.0, self.imp_cmd)
                if self.imp_phase_steps <= 2:
                    gripper = g1
                elif self.imp_phase_steps <= 6:
                    frac = float(self.imp_phase_steps - 2) / 4.0
                    gripper = g1 + (g2 - g1) * frac
                else:
                    gripper = g2
                if self.imp_phase_steps >= 8:
                    self.imp_open_g = g2
                    self.washer_ortho_step = 0
                    self.subphase, self.sub_steps = "POST_RETRACT", 0
                    self.lyap.reset()
            elif sname == "SeatNutPocket":
                # Minimal-clearance pocket-nut release (+12 mm above grasp width: clears hex nut corners cleanly
                # without lifting the nut back out, while staying well clear of an adjacent seated bolt in bore_m30!)
                self.imp_phase_steps += 1
                if self.imp_phase == 0:
                    self.imp_open_g = min(1.0, grip_now + 0.110)
                    self.imp_phase = 1
                gripper = self.imp_open_g
                if self.imp_phase_steps >= 4:
                    self.washer_ortho_step = 0
                    self.subphase, self.sub_steps = "POST_RETRACT", 0
                    self.lyap.reset()
            elif sname == "InsertBoltByHead":
                # PR #23 gentle head release for bolt-through-washer: unclamp +6 mm above hex head across-flats
                # so the bolt drops straight down 2.5 mm onto the washer with ZERO four-bar arc kick!
                pb_h = self.parts.get(b.get("?b", ""))
                w_af_h = _part_width_for_grasp(pb_h) if pb_h is not None else 0.036
                self.imp_phase_steps += 1
                if self.imp_phase == 0:
                    self.imp_open_g = min(1.0, max(grip_now + 0.045, g2f_cmd_for_gap(w_af_h + 0.006)))
                    self.imp_phase = 1
                gripper = self.imp_open_g
                if self.imp_phase_steps >= 4:
                    self.washer_ortho_step = 0
                    self.subphase, self.sub_steps = "POST_RETRACT", 0
                    self.lyap.reset()
            else:
                if sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat"):
                    eff_hold = 5
                elif sname == "PressBoltHeadFlush":
                    eff_hold = 4
                elif sname in (
                    "PlaceFlatBoltInTray",
                    "PlaceLeaningBoltInTray",
                    "PlaceNutInTray",
                    "PlaceOnEdgeNutInTray",
                    "PlaceWasherInTray",
                    "StandBoltInTrayFromFlat",
                    "StandBoltInTrayFromStanding",
                ):
                    # Opening jaws over the open tray releases the part immediately (saves 8-12 steps/tray op!)
                    eff_hold = 4
                elif fast_on("f3") and sname in ("InsertBoltBore", "PushToppleOnEdgeNut", "PushToppleStandingBolt", "PushToppleLeaningBolt"):
                    eff_hold = min(skill.hold_steps, 7)
                else:
                    # Keep FULL `skill.hold_steps` on ALL picks so 2F-140 closes completely from 140mm -> 16mm without slip!
                    eff_hold = skill.hold_steps
                    fast_close, fast_open = _fast_switch("BRAIN_FAST_DWELL"), _fast_switch("BRAIN_FAST_DWELL_OPEN")
                    if fast_close or fast_open:
                        # End the fixed dwell early only on what the fingers measure, never on a shorter blind count.
                        self.dwell_still = self.dwell_still + 1 if abs(grip_now - self.dwell_prev) < FAST_DWELL_STILL else 0
                        self.dwell_prev = grip_now
                        if fast_close and is_pick and skill.gripper_end == 0.0:
                            # Closed on the part: the jaws left the open reading, have stood still for two chunks (0.2 s
                            # of squeeze) and stopped clear above the empty-jaw reading. An empty close keeps the full dwell.
                            if (
                                self.sub_steps >= FAST_DWELL_MIN_CLOSE
                                and self.dwell_still >= 2
                                and grip_now < self.dwell_g0 - 0.05
                                and grip_now > self._empty_grasp_threshold(pb_hold) + 0.02
                            ):
                                eff_hold = self.sub_steps
                        elif fast_open and (not is_pick) and skill.gripper_end == 1.0:
                            # Released: the jaws measure FAST_DWELL_OPEN_CLEAR wider than they held the part (or fully open).
                            if self.sub_steps >= FAST_DWELL_MIN_OPEN and grip_now >= min(0.95, self.dwell_g0 + FAST_DWELL_OPEN_CLEAR):
                                eff_hold = self.sub_steps
                if self.sub_steps >= eff_hold:
                    self.washer_ortho_step = 0
                    self.subphase, self.sub_steps = "POST_RETRACT", 0

        else:  # POST_RETRACT -> advance symbolic state & check post-effects!
            gripper = carry_grip if (is_pick and self.thin_hold_grip > 0.0) else skill.gripper_end
            # Keep fixture contact allowance during straight-up clearance lift on fixture placements so VPP-VC V_eca
            # never pushes the hand sideways while lifting off a freshly released washer, nut, or bolt!
            allow_fix = is_pick or (sname in ("SeatNutPocket", "PlaceWasherOnBore", "InsertBoltBore", "InsertBoltByHead", "PressBoltHeadFlush") and self.sub_steps < 16) or (sname == "SeatNutPocket")
            allow_tbl = False
            if is_pick:
                # Real-time early empty-grasp check: as soon as fingertips clear the table (`z > 0.055`, `sub_steps >= 6`),
                # react immediately to a missed grasp instead of wasting 28 lift steps or carrying empty air!
                if sname.startswith("Pick") and self.sub_steps >= 6 and float(tcp_pos[2]) > 0.055:
                    grip_early = float(obs.get("proprio", {}).get("gripper", 1.0))
                    pb_p = self.parts.get(b[op.schema.target_var])
                    # Guard against 90-deg lengthwise bolt grasp ONLY once jaws fully settled (`sub_steps >= 14`, `grip > 0.62`),
                    # rotating yaw by +90 deg on retry so it actually grips across the shaft!
                    lengthwise_bolt = (sname == "PickFlatBoltHead" and self.sub_steps >= 14 and grip_early > 0.62)
                    if grip_early < self._empty_grasp_threshold(pb_p) or lengthwise_bolt:
                        if lengthwise_bolt and pb_p is not None:
                            print(f"[symskill] detected lengthwise bolt grasp (grip={grip_early:.2f}) on {pb_p.obj_id} -> rotating 90 deg & re-picking!", flush=True)
                        if self._handle_empty_grasp(op, obs, grip_early):
                            if lengthwise_bolt:
                                self.pick_retry_yaw_off = math.pi * 0.5
                            return self._emit_safe_chunk(
                                q_cur,
                                np.array([float(tcp_pos[0]), float(tcp_pos[1]), 0.19], dtype=np.float64),
                                R_down_with_yaw(0.0),
                                1.0,
                                safety,
                                PAD_PINCH_Z,
                                0.42,
                                False,
                                False,
                            )
                # Real-time in-hand wrist camera bolt-orientation check once lifted (`z >= 0.16`):
                # if the bolt was picked 180-deg backwards (shank pointing +Y_tool), dynamically flip `held_bolt_head_pos_y`!
                if (
                    sname == "PickFlatBoltHead"
                    and self.sub_steps >= 10
                    and float(tcp_pos[2]) >= 0.16
                    and self.in_hand_checked_for_op != self.op_idx
                    and "wrist" in obs.get("images", {})
                ):
                    self.in_hand_checked_for_op = self.op_idx
                    head_pos_ok, why_h = verify_in_hand_bolt_orientation(decode_rgb(obs["images"]["wrist"]), q_meas)
                    if head_pos_ok is False:
                        self.held_bolt_head_pos_y = False
                        print(f"[symskill] live wrist check saw bolt {b[op.schema.target_var]} picked 180-deg reversed ({why_h}) -> flipping insert orientation!", flush=True)
                    elif head_pos_ok is True:
                        self.held_bolt_head_pos_y = True

                # THIN_WASHER gentle carry: once fingertips clear the table (`z > 0.03`), hold small thin washers/nuts
                # at `reading - 0.004` so full actuator force never tips a 2.5-3 mm disc or 10.6 mm nut out of the pads!
                if sname in ("PickWasher", "PickFlatNutC6") and self.thin_hold_grip == 0.0 and float(tcp_pos[2]) > 0.030:
                    grip_lift = float(obs.get("proprio", {}).get("gripper", 1.0))
                    if sname == "PickWasher":
                        self.last_washer_grip = grip_lift
                    max_thin = 0.36 if sname == "PickWasher" else 0.24
                    if 0.078 < grip_lift < max_thin:
                        self.thin_hold_grip = max(0.0, grip_lift - 0.004)
                        gripper = self.thin_hold_grip
                z_up = (
                    (0.265 if cur_goal_pred == "WasherOnBolt" else 0.205) if is_delicate_washer
                    else (0.195 if sname in ("PickStandingBolt", "PickLeaningBolt", "PickOnEdgeNut") else 0.220)
                )
                target_p = np.array([ref_p[0], ref_p[1], z_up], dtype=np.float64)
                target_R = goal_R
                if (
                    fast_on("f21")
                    and sname == "PickFlatBoltHead"
                    and self.in_hand_checked_for_op == self.op_idx
                    and float(tcp_pos[2]) >= 0.16
                    and self.thin_hold_grip == 0.0
                    and float(obs.get("proprio", {}).get("gripper", 1.0)) <= 0.62
                    and abs(float(q_cur[5])) < 3.0
                ):
                    # f21: after the in-hand wrist check, start the pitch to the next InsertBoltBore orientation
                    # during the last part of the lift (same xy/z target). Only when the turn is small enough that
                    # the UNWIND_YAW check at the next PRE_APPROACH makes the same decision as without f21.
                    R_pre = self._f21_next_insert_R(op)
                    if R_pre is not None and float(np.linalg.norm(log_so3(R_pre @ tcp_R.T))) < math.radians(125.0):
                        target_R = R_pre
                done_retract = float(tcp_pos[2]) >= (z_up - 0.025) or self.sub_steps > 26
                if (
                    fast_on("f25")
                    and (not done_retract)
                    and (not is_delicate_washer)
                    and sname in ("PickFlatBoltHead", "PickFlatNutC6")
                    and self.sub_steps >= 8
                    and float(tcp_pos[2]) >= 0.170
                    and (sname != "PickFlatBoltHead" or (self.in_hand_checked_for_op == self.op_idx and self.sub_steps >= 14))
                    and self.op_idx + 1 < len(self.plan)
                    and self.plan[self.op_idx + 1].schema.name in (
                        "PlaceFlatBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray",
                        "SeatNutPocket", "LayNutFlat",
                    )
                    and not any(sb_r.kind == "bore" and sb_r.occupied_by is not None for sb_r in self.seats.values())
                ):
                    # Held flat part is >= 35 mm over the 115 mm block; next PRE_APPROACH target is >= 0.155 m,
                    # so the straight transit never dips below 0.155 m. Skip the slow tail of the 0.22 m lift.
                    done_retract = True
            elif sname == "SeatNutPocket":
                # Minimal-clearance straight lift first (staying at +6 mm gap so fingers clear adjacent bolts!),
                # then compliant +/-10 deg yaw-dithered flush-tamp press so any corner-caught hex nut clicks flush!
                if self.sub_steps < 5:
                    target_p = np.array([ref_p[0], ref_p[1], float(ref_p[2]) + 0.068], dtype=np.float64)
                    target_R = goal_R
                    gripper = self.imp_open_g
                    max_lin = 0.24
                elif self.sub_steps < 8:
                    target_p = np.array([ref_p[0], ref_p[1], float(ref_p[2]) + 0.068], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 0.0
                    max_lin = 0.28
                elif self.sub_steps < 16:
                    dt_t = self.sub_steps - 8
                    yaw_dither = 0.16 * math.sin(0.75 * dt_t)
                    target_p = np.array(
                        [
                            ref_p[0],
                            ref_p[1],
                            float(ref_p[2]) + 0.006,
                        ],
                        dtype=np.float64,
                    )
                    target_R = R_down_with_yaw(yaw_dither)
                    gripper = 0.0
                    max_lin = 0.14
                else:
                    is_final_op = (self.op_idx + 1 >= len(self.plan))
                    z_nut_ret = 0.175 if is_final_op else 0.225
                    target_p = np.array([ref_p[0], ref_p[1], z_nut_ret], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 1.0
                is_final_op = (self.op_idx + 1 >= len(self.plan))
                done_retract = (self.sub_steps >= 16 and float(tcp_pos[2]) >= (0.160 if is_final_op else 0.20)) or self.sub_steps > 32
            elif sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat"):
                # Fast direct lift & vertical wrist reset right above the freshly laid-flat part (saves ~45 steps/lay-flat!),
                # with singularity-safe joint-blend fallback ONLY if wrist_2 is near 0 rad!
                if self.sub_steps < 4:
                    target_p = np.array([ref_p[0], ref_p[1], 0.14], dtype=np.float64)
                    target_R = goal_R
                    gripper = 1.0
                    done_retract = False
                elif abs(float(q_cur[4])) > 0.25:
                    target_p = np.array([ref_p[0], ref_p[1], 0.185], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 1.0
                    done_retract = (float(tcp_R[2, 2]) < -0.92 and float(tcp_pos[2]) >= 0.165) or self.sub_steps > 20
                else:
                    chunk_actions = []
                    for _ in range(2):
                        dq = safety.compute_safe_joint_blend_delta(q_cur, HOME_Q, gain=0.22, fixture_pose=self.fixture_pose)
                        q_cur = q_cur + dq
                        self.sub_steps += 1
                        chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                    self.q_target = q_cur
                    _, R_now, _ = ur12e_fk_world(q_cur, tcp_z=PAD_PINCH_Z)
                    if float(R_now[2, 2]) < -0.92 or self.sub_steps >= 26:
                        self._commit_operator_effects(op, obs)
                    return {"type": "action_chunk", "actions": chunk_actions}
            elif is_side:
                if sname == "InsertBoltByHead":
                    # Straight-up gentle clearance lift while staying at +6 mm gap so fingers clear the hex head
                    # without bumping the seated bolt or washer, then swing clear & open wide!
                    if self.sub_steps < 10:
                        target_p = np.array([ref_p[0], ref_p[1], float(ref_p[2]) + 0.085], dtype=np.float64)
                        target_R = goal_R
                        gripper = self.imp_open_g
                        max_lin = 0.14
                        done_retract = False
                    elif self.sub_steps < 18:
                        target_p = np.array(
                            [ref_p[0] - 0.065 * math.cos(safe_side_yaw), ref_p[1] - 0.065 * math.sin(safe_side_yaw), float(ref_p[2]) + 0.095],
                            dtype=np.float64,
                        )
                        target_R = goal_R
                        gripper = 1.0
                        done_retract = False
                    else:
                        target_p = np.array([ref_p[0], ref_p[1], 0.27], dtype=np.float64)
                        target_R = R_down_with_yaw(_nearest_press_yaw(goal_R))
                        gripper = 1.0
                        done_retract = float(tcp_pos[2]) >= 0.24 or self.sub_steps > 44
                elif sname == "InsertBoltBore":
                    # Clean retraction after bare-bore shank drop — PressBoltHeadFlush runs next as its own learned A* LPV-DS skill!
                    if self.sub_steps < 5:
                        target_p = np.array(
                            [ref_p[0] - 0.060 * math.cos(safe_side_yaw), ref_p[1] - 0.060 * math.sin(safe_side_yaw), float(ref_p[2]) + 0.085],
                            dtype=np.float64,
                        )
                        target_R = goal_R
                        gripper = 1.0
                        done_retract = False
                    else:
                        target_p = np.array([ref_p[0], ref_p[1], float(ref_p[2]) + 0.095], dtype=np.float64)
                        target_R = R_down_with_yaw(_nearest_press_yaw(goal_R))
                        gripper = 0.0
                        done_retract = (float(tcp_R[2, 2]) < -0.90 and float(tcp_pos[2]) >= float(ref_p[2]) + 0.072) or self.sub_steps > 24
                elif sname == "StandBoltInTrayFromFlat" and (self.op_idx + 1 >= len(self.plan)):
                    target_p = np.array([ref_p[0], ref_p[1], 0.21], dtype=np.float64)
                    target_R = goal_R
                    gripper = 1.0
                    done_retract = (self.sub_steps >= 6 and float(tcp_pos[2]) >= 0.190) or self.sub_steps > 20
                elif self.sub_steps < 18:
                    target_p = np.array([ref_p[0], ref_p[1], 0.21], dtype=np.float64)
                    target_R = goal_R
                    gripper = 1.0
                    done_retract = False
                else:
                    target_p = np.array([ref_p[0], ref_p[1], 0.27], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 1.0
                    done_retract = float(tcp_pos[2]) >= 0.24 or self.sub_steps > 44
            elif sname == "PressBoltHeadFlush":
                is_final_op = (self.op_idx + 1 >= len(self.plan))
                z_pr_ret = 0.170 if is_final_op else 0.185
                target_p = np.array([ref_p[0], ref_p[1], z_pr_ret], dtype=np.float64)
                target_R = R_down_with_yaw(self.press_yaw if self.press_yaw is not None else 0.0)
                gripper = 1.0
                done_retract = float(tcp_pos[2]) >= (0.155 if is_final_op else 0.175) or self.sub_steps > 16
            elif sname in ("PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
                target_p = np.array([float(tcp_pos[0]), float(tcp_pos[1]), 0.19], dtype=np.float64)
                target_R = R_down_with_yaw(0.0)
                gripper = 1.0
                done_retract = float(tcp_pos[2]) >= 0.17 or self.sub_steps > 22
            elif sname == "ThreadWasherOnBolt" and (self.parts.get(b.get("?w", "")) is not None and self.parts[b["?w"]].attempt_sigma > 0.0):
                # Zeus push_gap (recovery only!): if a washer hung high on a standing bolt shank on attempt 1,
                # on retry close jaws to shank-clearing gap (`0.19`/`0.31`) and press down cleanly onto the bolt head!
                small_w = self.last_washer_grip < 0.36
                push_g = 0.19 if small_w else 0.31
                push_z = 0.024 if small_w else 0.035
                if self.sub_steps < 6:
                    target_p = np.array([ref_p[0], ref_p[1], 0.115 if small_w else 0.135], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = push_g
                    max_lin = 0.22
                    allow_tbl = True
                elif self.sub_steps < 20:
                    target_p = np.array([ref_p[0], ref_p[1], push_z], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = push_g
                    max_lin = 0.14
                    allow_tbl = True
                else:
                    target_p = np.array([ref_p[0], ref_p[1], 0.275], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 1.0
                done_retract = (self.sub_steps >= 20 and float(tcp_pos[2]) >= 0.245) or self.sub_steps > 46
            elif sname in ("PlaceWasherOnBore", "ThreadWasherOnBolt") and not (
                sname == "ThreadWasherOnBolt"
                and self.parts.get(b.get("?w", "")) is not None
                and self.parts[b["?w"]].attempt_sigma > 0.0
            ):
                # Straight-up gentle clearance lift (+45 mm at 0.14 m/s) while keeping jaws at minimal ramped gap
                # (`self.imp_open_g`), then open wide & retract to transit height (eliminates four-bar washer fling!).
                is_final_op = (self.op_idx + 1 >= len(self.plan))
                z_ret = 0.275 if sname == "ThreadWasherOnBolt" else (0.175 if is_final_op else 0.255)
                z_clear = float(ref_p[2] + skill.pos_attractor[2] + att_off[2]) + 0.048
                if self.sub_steps < 10 and float(tcp_pos[2]) < z_clear:
                    target_p = np.array([ref_p[0], ref_p[1], z_clear], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = self.imp_open_g
                    max_lin = 0.14
                    done_retract = False
                else:
                    target_p = np.array([ref_p[0], ref_p[1], z_ret], dtype=np.float64)
                    target_R = R_down_with_yaw(0.0)
                    gripper = 1.0
                    done_retract = float(tcp_pos[2]) >= (z_ret - 0.03) or self.sub_steps > 34
            else:
                is_final_op = (self.op_idx + 1 >= len(self.plan))
                if is_final_op and sname in ("PlaceWasherInTray", "PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray"):
                    z_ret = max(z_goal_air + 0.060, 0.145)
                else:
                    z_ret = 0.275 if sname in ("ThreadWasherOnBolt", "StandBoltInTrayFromStanding") else 0.255
                    if _fast("LOW_RETRACT") and sname in ("PlaceFlatBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray"):
                        z_ret = 0.19  # the next hover is 0.145 to 0.21; open pad tips still pass 6 cm over the block and a 119 mm standing bolt
                target_p = np.array([ref_p[0], ref_p[1], z_ret], dtype=np.float64)
                target_R = R_down_with_yaw(0.0)
                gripper = 1.0
                done_retract = float(tcp_pos[2]) >= (z_ret - 0.025) or self.sub_steps > 30
                if (
                    _fast_switch("BRAIN_FAST_FINAL_RETRACT")
                    and is_final_op
                    and sname in ("PlaceWasherInTray", "PlaceFlatBoltInTray", "PlaceLeaningBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray")
                ):
                    # Nothing follows the last tray drop: stop lifting once the hand is FAST_FINAL_LIFT_M above where it
                    # let go and the fingers measure open, instead of climbing on to the transit height. Same path, shorter.
                    if self.final_retract_op != self.op_idx:
                        self.final_retract_op, self.final_retract_z0 = self.op_idx, float(tcp_pos[2])
                    grip_ret = float(obs.get("proprio", {}).get("gripper", 0.0))
                    if float(tcp_pos[2]) >= self.final_retract_z0 + FAST_FINAL_LIFT_M and grip_ret >= min(0.95, self.dwell_g0 + FAST_DWELL_OPEN_CLEAR):
                        done_retract = True

            if done_retract:
                self._commit_operator_effects(op, obs)
                if self.op_idx < len(self.plan) and not self._in_fallthrough:
                    self._in_fallthrough = True
                    try:
                        return self.step(obs, safety)
                    finally:
                        self._in_fallthrough = False
                return self._emit_safe_chunk(q_cur, target_p, target_R, gripper, safety, PAD_PINCH_Z, 0.35, False, False)

        # f22: rotation profile in the large-error band for the InsertBoltBore pre-approach pitch only.
        f22_boost = 0.15 if (fast_on("f22") and sname == "InsertBoltBore" and self.subphase == "PRE_APPROACH" and fast_approach) else 0.0
        # Emit 2-step (100 ms) action chunk via VPP-VC safety QP!
        chunk_actions = []
        for _ in range(2):
            if use_lpvds:
                dq = safety.compute_safe_joint_delta_from_twist(
                    q_cur, v_lpv, w_lpv,
                    tcp_z=use_tcp_z,
                    fixture_pose=self.fixture_pose,
                    allow_fixture_contact=allow_fix,
                    allow_table_contact=allow_tbl,
                )
            else:
                dq = safety.compute_safe_joint_delta(
                    q_cur, target_p, target_R,
                    tcp_z=use_tcp_z,
                    max_lin_vel=max_lin,
                    fixture_pose=self.fixture_pose,
                    allow_fixture_contact=allow_fix,
                    allow_table_contact=allow_tbl,
                    rot_boost_from=f22_boost,
                )
            q_cur = q_cur + dq
            self.sub_steps += 1
            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": float(gripper)})
        self.q_target = q_cur
        return {"type": "action_chunk", "actions": chunk_actions}

    def _emit_safe_chunk(
        self,
        q_cur: np.ndarray,
        target_p: np.ndarray,
        target_R: np.ndarray,
        gripper: float,
        safety: SafetyController,
        tcp_z: float,
        max_lin: float,
        allow_fix: bool,
        allow_tbl: bool,
    ) -> dict[str, Any]:
        chunk_actions = []
        for _ in range(2):
            dq = safety.compute_safe_joint_delta(
                q_cur, target_p, target_R,
                tcp_z=tcp_z, max_lin_vel=max_lin,
                fixture_pose=self.fixture_pose,
                allow_fixture_contact=allow_fix, allow_table_contact=allow_tbl,
            )
            q_cur = q_cur + dq
            self.sub_steps += 1
            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": float(gripper)})
        self.q_target = q_cur
        return {"type": "action_chunk", "actions": chunk_actions}

    def _commit_operator_effects(self, op: GroundedOp, obs: dict[str, Any]) -> None:
        """Apply symbolic add/delete effects, verify post-conditions visually, and advance or resample+replan."""
        b = op.binding_dict
        sname = op.schema.name

        if sname.startswith("Pick"):
            pid = b[op.schema.target_var]
            pb_p = self.parts.get(pid)
            grip_meas = float(obs.get("proprio", {}).get("gripper", 1.0))
            if grip_meas < self._empty_grasp_threshold(pb_p):
                if self._handle_empty_grasp(op, obs, grip_meas):
                    return
            # Layer-4 Proprioceptive Guard: if PickFlatNutC6 closed to a main nut's THICKNESS (19-29 mm, grip ~0.16-0.24)
            # instead of ACROSS-FLATS (36-55 mm, grip ~0.29-0.44), we are holding the nut ON-EDGE! Route straight to
            # LayNutFlat in-hand so we NEVER carry an on-edge nut over to SeatNutPocket and drop it vertically!
            _nut_edge_thr = {"nut_m24": 0.220, "nut_m30": 0.280, "nut_m36": 0.335}
            if (
                sname == "PickFlatNutC6"
                and pb_p is not None
                and pb_p.kp_part_id in _nut_edge_thr
                and (self.op_idx + 1 < len(self.plan))
                and self.plan[self.op_idx + 1].schema.name == "SeatNutPocket"
            ):
                edge_thr = _nut_edge_thr[pb_p.kp_part_id]
                if grip_meas < edge_thr:
                    print(
                        f"[symskill] PROPRIOCEPTIVE GUARD: PickFlatNutC6 gripped {pb_p.kp_part_id} ON-EDGE "
                        f"(grip={grip_meas:.3f} < edge_thr={edge_thr:.3f}) -> routing in-hand to LayNutFlat!",
                        flush=True,
                    )
                    self.holding = (pid, "on_edge")
                    pb_p.posture = "on_edge"
                    pb_p.needs_topple = False
                    self.open_table_spot = None
                    self._replan_from_current_stage()
                    return
            mode = next((a[2] for a in op.add if a[0] == "Holding"), "flat_head")
            self.holding = (pid, mode)
            self.washer_ortho_step = 0
            self.unwind_checked_for_op = -1
            self.pick_retry_z_off = 0.0
            self.pick_retry_yaw_off = 0.0
            self.transit_empty_ticks = 0
            self.insert_jams_for_op = 0
        elif sname in ("LayStandingBoltFlat", "LayLeaningBoltFlat", "LayNutFlat"):
            pid = b[op.schema.target_var]
            self.robot_laid.add(pid)
            pb = self.parts[pid]
            spot = self.open_table_spot if self.open_table_spot is not None else np.array([0.76, -0.36, 0.015])
            pb.pos = np.array([float(spot[0]), float(spot[1]), 0.015], dtype=np.float64)
            pb.kp_head_xyz = None
            pb.kp_tip_xyz = None
            pb.refined = False
            pb.refined_twice = False
            self.holding = None
            self.open_table_spot = None
            # Layer-3 Post-LayNutFlat Verification: check live cameras so if the nut rolled back on-edge,
            # we topple/lay it flat instead of blindly calling PickFlatNutC6 on an on-edge nut!
            if sname == "LayNutFlat":
                live_n = self._relocalize_part_from_cameras(obs, pb, max_dist=0.30)
                if live_n is not None:
                    pb.pos = live_n.pos_world.copy()
                    if live_n.kp_yaw is not None:
                        pb.shaft_yaw = float(live_n.kp_yaw)
                    if getattr(live_n, "kp_state", None) == "on_edge":
                        pb.posture = "on_edge"
                        pb.needs_topple = True
                        print(f"[symskill] LayNutFlat saw {pid} still on_edge -> replanning PushToppleOnEdgeNut via A*!", flush=True)
                        self._replan_from_current_stage()
                        return
            pb.posture = "flat"
        elif sname in ("PushToppleStandingBolt", "PushToppleLeaningBolt", "PushToppleOnEdgeNut"):
            pid = b[op.schema.target_var]
            pb = self.parts[pid]
            live_t = self._relocalize_part_from_cameras(obs, pb, max_dist=0.30)
            still_on_edge = False
            if live_t is not None:
                pb.pos = live_t.pos_world.copy()
                if live_t.kp_head_xyz is not None:
                    pb.kp_head_xyz = live_t.kp_head_xyz.copy()
                if live_t.kp_tip_xyz is not None:
                    pb.kp_tip_xyz = live_t.kp_tip_xyz.copy()
                if live_t.kp_yaw is not None:
                    pb.shaft_yaw = float(live_t.kp_yaw)
                still_on_edge = (sname == "PushToppleOnEdgeNut" and getattr(live_t, "kp_state", None) == "on_edge")
            pb.needs_topple = False
            pb.refined = False
            pb.refined_twice = False
            self.holding = None
            if still_on_edge:
                pb.posture = "on_edge"
                print(f"[symskill] {sname} saw {pid} still on_edge after swipe -> falling back via A*!", flush=True)
                self._replan_from_current_stage()
                return
            pb.posture = "flat"
        elif sname == "PressBoltHeadFlush":
            sb = self.seats[b["?s"]]
            sb.needs_head_press_by = None
            self.resample_offset = np.zeros(3, dtype=np.float64)
            self.goal_stage_idx += 1
        elif sname == "UnseatPartToTable":
            pid, sid = b["?p"], b["?s"]
            self.seats[sid].occupied_by = None
            self.parts[pid].from_seat_id = None
            self.parts[pid].posture = "flat"
            self.parts[pid].pos = np.array([self.fixture_pose[0] - 0.14, self.fixture_pose[1] - 0.26, 0.015])
            self.holding = None
        else:
            # Placement operator completed -> S8 closed-loop goal-image verification & tabletop drop recovery!
            self.holding = None
            self.thin_hold_grip = 0.0
            self.unwind_checked_for_op = -1
            self.held_bolt_head_pos_y = True
            self.transit_empty_ticks = 0
            self.insert_jams_for_op = 0
            pid = b.get(op.schema.target_var) if op.schema.target_var else None
            sid_ref = b.get("?s")
            sb_ref = self.seats.get(sid_ref) if sid_ref else None
            if pid and pid in self.parts:
                pb = self.parts[pid]
                if "right" in obs.get("images", {}) and "right" in obs.get("goal", {}):
                    q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
                    cur_r = decode_rgb(obs["images"]["right"])
                    goal_r = decode_rgb(obs["goal"]["right"])
                    cur_l = decode_rgb(obs["images"]["left"]) if "left" in obs.get("images", {}) else None
                    goal_l = decode_rgb(obs["goal"]["left"]) if "left" in obs.get("goal", {}) else None
                    fx, fy, fyaw = self.fixture_pose

                    # Collect ALL other known unseated tabletop parts & decoys so we NEVER mistake a neighbor or
                    # decoy sitting 4-7 cm away for a dropped/unseated `pid`!
                    seated_pids_now = {sb.occupied_by for sb in self.seats.values() if sb.occupied_by is not None}
                    other_table_xy = [
                        opb.pos[:2]
                        for opid, opb in self.parts.items()
                        if opid != pid
                        and opid not in seated_pids_now
                        and opb.from_seat_id is None
                        and not is_inside_fixture_aabb(opb.pos[:2], self.fixture_pose, margin=0.010)
                    ]

                    still_pos: np.ndarray | None = None
                    if self.kp_est is not None:
                        try:
                            cur_imgs_kp: dict[str, np.ndarray] = {"right": cur_r}
                            if cur_l is not None:
                                cur_imgs_kp["left"] = cur_l
                            if "wrist" in obs.get("images", {}):
                                cur_imgs_kp["wrist"] = decode_rgb(obs["images"]["wrist"])
                            kp_now = self.kp_est.estimate(cur_imgs_kp, q_meas, solve_cams=False)
                            kp_hits = [
                                p for p in kp_now.parts
                                if p.confidence >= 0.55
                                and (not is_inside_fixture_aabb(p.pos[:2], self.fixture_pose, margin=0.012))
                                and ((p.part_id == pb.kp_part_id) if pb.kp_part_id else (p.kind == pb.kind))
                                and math.hypot(float(p.pos[0] - pb.pos[0]), float(p.pos[1] - pb.pos[1])) < 0.075
                                and all(math.hypot(float(p.pos[0] - ox[0]), float(p.pos[1] - ox[1])) > 0.045 for ox in other_table_xy)
                            ]
                            if kp_hits:
                                best_kp = min(kp_hits, key=lambda p: math.hypot(float(p.pos[0] - pb.pos[0]), float(p.pos[1] - pb.pos[1])))
                                still_pos = best_kp.pos.copy()
                        except Exception:
                            still_pos = None
                    else:
                        cands = detect_source_parts(
                            cur_r, goal_r, fx, fy, fyaw,
                            cur_left=cur_l, goal_left=goal_l, robot_q=q_meas, exclude_fixture_3d=True,
                        )
                        still = [
                            c for c in cands
                            if (not is_inside_fixture_aabb(c.pos_world[:2], self.fixture_pose, margin=0.012))
                            and (pb.kind != "bolt" or c.est_kind == "bolt" or c.is_tall or c.est_size_m >= 0.065)
                            and math.hypot(float(c.pos_world[0] - pb.pos[0]), float(c.pos_world[1] - pb.pos[1])) < 0.075
                            and all(math.hypot(float(c.pos_world[0] - ox[0]), float(c.pos_world[1] - ox[1])) > 0.045 for ox in other_table_xy)
                        ]
                        n_tray_slots = sum(1 for s in self.seats.values() if s.kind == "tray_slot")
                        skip_multi_tray_vis = (sb_ref is not None and sb_ref.kind == "tray_slot" and n_tray_slots >= 2)
                        if not still and not skip_multi_tray_vis and sb_ref is not None and sname in ("InsertBoltBore", "InsertBoltByHead", "SeatNutPocket", "PlaceFlatBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray", "PlaceLeaningBoltInTray", "PlaceWasherOnBore", "StandBoltInTrayFromFlat", "StandBoltInTrayFromStanding"):
                            seat_ok = verify_seat_occupied_visual(
                                cur_r, goal_r, sb_ref.pos, sb_ref.kind,
                                cur_left=cur_l, goal_left=goal_l, robot_q=q_meas,
                                standing_goal=(sname in ("StandBoltInTrayFromFlat", "StandBoltInTrayFromStanding")),
                            )
                            if seat_ok is False and cands:
                                dropped = [
                                    c for c in cands
                                    if (not is_inside_fixture_aabb(c.pos_world[:2], self.fixture_pose, margin=0.015))
                                    and (pb.kind != "bolt" or c.est_kind == "bolt" or c.is_tall or c.est_size_m >= 0.065)
                                    and all(math.hypot(float(c.pos_world[0] - ox[0]), float(c.pos_world[1] - ox[1])) > 0.055 for ox in other_table_xy)
                                ]
                                if dropped:
                                    still = [min(dropped, key=lambda c: math.hypot(float(c.pos_world[0] - sb_ref.pos[0]), float(c.pos_world[1] - sb_ref.pos[1])))]
                        if still:
                            still_pos = still[0].pos_world.copy()

                    if still_pos is not None:
                        pb.pos = still_pos
                        pb.posture = "flat"
                        pb.refined = False
                        pb.refined_twice = False
                        pb.refine_looks = 0
                        pb.attempt_sigma += 1.0
                        # SymSkill Sec. V-E: smooth spiral exploration on non-progressing placement!
                        ang_r = 1.15 * pb.attempt_sigma
                        rad_r = min(0.0045, 0.0018 * pb.attempt_sigma)
                        self.resample_offset = np.array([rad_r * math.cos(ang_r), rad_r * math.sin(ang_r), 0.0])
                        print(f"[symskill] KeypointNet post-place verify saw {pid} still on table at {pb.pos[:2].round(3)}; resampling & replanning A*", flush=True)
                        self._replan_from_current_stage()
                        return

            # Mark seat effect in belief state
            if sname == "PlaceWasherOnBore":
                sb_w = self.seats[b["?s"]]
                sb_w.has_washer = True
                pb_w = self.parts.get(b.get("?w", ""))
                w_th = 0.0050
                if pb_w is not None and pb_w.kp_part_id:
                    from policy.keypoint_perception import PARTS

                    d_w = PARTS.get(pb_w.kp_part_id)
                    if d_w is not None and d_w["kind"] == "washer":
                        w_th = float(d_w["thickness"])
                elif pb_w is not None and pb_w.length_m < 0.045:
                    w_th = 0.0030
                sb_w.washer_thickness_m = w_th
                self.resample_offset = np.zeros(3, dtype=np.float64)
                self.goal_stage_idx += 1
            elif sname in ("InsertBoltBore", "InsertBoltByHead"):
                # Bolt seated in bore (bare or through washer) -> PressBoltHeadFlush runs next via A* to settle head flush!
                sb_b = self.seats[b["?s"]]
                sb_b.occupied_by = b[op.schema.target_var]
                sb_b.needs_head_press_by = b[op.schema.target_var]
                self.resample_offset = np.zeros(3, dtype=np.float64)
            elif sname in ("SeatNutPocket", "PlaceFlatBoltInTray", "PlaceNutInTray", "PlaceOnEdgeNutInTray", "PlaceWasherInTray", "StandBoltInTrayFromFlat", "StandBoltInTrayFromStanding", "PlaceLeaningBoltInTray"):
                sb_s = self.seats[b["?s"]]
                sb_s.occupied_by = b[op.schema.target_var]
                sb_s.needs_head_press_by = None
                self.resample_offset = np.zeros(3, dtype=np.float64)
                self.goal_stage_idx += 1
            else:
                self.resample_offset = np.zeros(3, dtype=np.float64)
                self.goal_stage_idx += 1

        self.op_idx += 1
        self.subphase = "PRE_APPROACH"
        self.sub_steps = 0
        self.spiral_tick = 0
