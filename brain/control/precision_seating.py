"""Precision Compliant Seating & Spiral-Search Insertion Controller.

Designed for high-precision, jam-free seating of M6/M8/M10 bolts, washers, and
hex nuts into cylindrical holes and 6-sided hex pockets:
- Symmetry-aware orientation alignment (`C6` 60-deg hex-flat alignment, `C2` 180-deg
  bolt alignment, `SO2` minimal-twist axial alignment for washers, `C1` exact).
- Alignment-gated vertical descent: snaps XY (< 1 mm) and roll/pitch/yaw (< 1.5 deg)
  before descending so fasteners enter chamfers cleanly without bouncing or jamming.
- Anisotropic compliance: high lateral XY & yaw stiffness paired with soft vertical Z
  compliance (low Z QP tracking weight and low Z damping) so parts seat flush.
- Automatic Archimedean spiral-search + torsional chamfer wiggle if vertical descent
  stalls on a hole rim or hex-pocket corner, disengaging immediately on slip-in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brain.types import PoseSE3, SymmetryType, TwistCommand, exp_so3, log_so3

SEATING_SKILL_KEYWORDS: tuple[str, ...] = (
    "seat",
    "insert",
    "hole",
    "hex",
    "pocket",
    "precision",
)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def infer_symmetry_from_skill(skill_name: str) -> SymmetryType:
    """Infer rotational symmetry around target Z axis from skill name."""
    s = skill_name.lower()
    if "hex" in s or "nut" in s:
        return "C6"
    if "washer" in s or "chip" in s:
        return "SO2"
    if "bolt" in s or "card" in s:
        return "C2"
    return "C1"


def symmetry_aligned_target_pose(
    ee_pose: PoseSE3,
    target_pose: PoseSE3,
    symmetry: SymmetryType = "C1",
) -> PoseSE3:
    """Return symmetry-equivalent target `PoseSE3` minimizing geodesic SO(3) distance from `ee_pose`."""
    if symmetry == "C1":
        return target_pose

    R_ee = ee_pose.rot_matrix()
    R_tgt = target_pose.rot_matrix()

    if symmetry == "SO2":
        # Minimal-twist swing rotation aligning EE local +Z to target local +Z
        z_cur = R_ee[:, 2]
        z_des = R_tgt[:, 2]
        dot = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
        if dot > 1.0 - 1e-10:
            R_best = R_ee
        elif dot < -1.0 + 1e-10:
            # 180 deg flip around orthogonal axis
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(z_cur, ref)
            axis /= max(float(np.linalg.norm(axis)), 1e-12)
            R_best = exp_so3(math.pi * axis) @ R_ee
        else:
            axis = np.cross(z_cur, z_des)
            n = float(np.linalg.norm(axis))
            angle = math.acos(dot)
            R_best = exp_so3((angle / max(n, 1e-12)) * axis) @ R_ee
        return PoseSE3.from_pos_rot(target_pose.pos, R_best)

    n_fold = 6 if symmetry == "C6" else 2
    best_R = R_tgt
    best_err = float("inf")
    step = 2.0 * math.pi / n_fold
    for k in range(n_fold):
        R_cand = R_tgt @ _rz(k * step)
        err = float(np.linalg.norm(log_so3(R_cand @ R_ee.T)))
        if err < best_err:
            best_err = err
            best_R = R_cand
    return PoseSE3.from_pos_rot(target_pose.pos, best_R)


@dataclass
class PrecisionSeatingConfig:
    """Parameters governing precision compliant seating and spiral search."""

    enabled: bool = True
    # Capture cylinder around ds_attractor where compliant seating engages
    capture_xy_m: float = 0.045
    capture_z_above_m: float = 0.080
    capture_z_below_m: float = 0.015

    # Tight XY & orientation tracking gains + soft compliant Z descent
    kp_xy: float = 20.0
    kp_rot: float = 14.0
    kp_z_descend: float = 5.5
    max_xy_vel_mps: float = 0.28
    max_z_descend_mps: float = 0.11
    max_z_ascend_mps: float = 0.14
    max_rot_vel_rps: float = 2.20

    # Alignment gate: hold vertical plunge until XY & roll/pitch/yaw align within chamfer envelope
    align_xy_gate_m: float = 0.004
    align_rot_gate_rad: float = 0.060  # ~3.4 deg
    min_descend_gate: float = 0.08

    # Automatic Archimedean spiral search on rim/corner contact stall
    enable_spiral_search: bool = True
    jam_detect_time_s: float = 0.10
    jam_min_z_vel_mps: float = 0.008
    spiral_max_radius_m: float = 0.0035
    spiral_ramp_s: float = 0.85
    spiral_omega_rps: float = 14.0
    spiral_yaw_amp_rad: float = 0.045  # +/- 2.6 deg hex-flat chamfer wiggle
    spiral_yaw_omega_rps: float = 11.0
    slip_release_z_vel_mps: float = 0.015

    # Seated precision convergence criteria (< 1 mm XY, < 1.5 deg rot)
    seated_xy_tol_m: float = 0.0012
    seated_z_tol_m: float = 0.0025
    seated_rot_tol_rad: float = 0.026  # 1.5 deg

    # Anisotropic QP tracking weights & compliance gains when active
    xy_track_weight: float = 280.0
    z_track_weight: float = 34.0
    rot_track_weight: float = 115.0
    k_vel_xy: float = 52.0
    k_vel_z: float = 16.0
    k_rot_vel: float = 34.0
    # Torque-mode anisotropic damping (stiff XY, compliant Z)
    d_pos_xy_torque: float = 175.0
    d_pos_z_torque: float = 32.0
    d_rot_torque: float = 26.0


@dataclass
class SeatingTelemetry:
    """Live telemetry from the precision compliant seating controller."""

    active: bool = False
    phase: str = "inactive"  # inactive | align | descend | spiral_search | seated
    symmetry: SymmetryType = "C1"
    xy_err_m: float = 0.0
    z_err_m: float = 0.0
    rot_err_rad: float = 0.0
    yaw_err_rad: float = 0.0
    spiral_active: bool = False
    spiral_offset_xy: tuple[float, float] = (0.0, 0.0)
    seated: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "active": self.active,
            "phase": self.phase,
            "symmetry": self.symmetry,
            "xy_err_mm": round(self.xy_err_m * 1000.0, 3),
            "z_err_mm": round(self.z_err_m * 1000.0, 3),
            "rot_err_deg": round(math.degrees(self.rot_err_rad), 3),
            "yaw_err_deg": round(math.degrees(self.yaw_err_rad), 3),
            "spiral_active": self.spiral_active,
            "seated": self.seated,
        }


@dataclass
class SeatingOutput:
    """Twist and anisotropic compliance overrides emitted by `PrecisionSeatingController`."""

    active: bool
    v_cmd: np.ndarray
    w_cmd: np.ndarray
    track_weights_diag: np.ndarray | None
    vel_gains_xyz_rot: tuple[float, float, float, float] | None
    torque_damping_xyz_rot: tuple[float, float, float, float] | None
    telemetry: SeatingTelemetry


class PrecisionSeatingController:
    """Compliant alignment + vertical seating + Archimedean spiral-search controller."""

    def __init__(self, config: PrecisionSeatingConfig | None = None) -> None:
        self.cfg = config if config is not None else PrecisionSeatingConfig()
        self._last_skill: str = ""
        self._stall_timer_s: float = 0.0
        self._spiral_active: bool = False
        self._spiral_elapsed_s: float = 0.0
        self._slip_timer_s: float = 0.0
        self._last_z: float | None = None

    def reset(self) -> None:
        self._last_skill = ""
        self._stall_timer_s = 0.0
        self._spiral_active = False
        self._spiral_elapsed_s = 0.0
        self._slip_timer_s = 0.0
        self._last_z = None

    def is_seating_skill(self, skill_name: str) -> bool:
        low = skill_name.lower()
        return any(kw in low for kw in SEATING_SKILL_KEYWORDS)

    def compute(
        self,
        ee_pose: PoseSE3,
        ee_vel_lin: np.ndarray,
        twist_cmd: TwistCommand,
        dt: float,
        *,
        symmetry: SymmetryType | None = None,
        force_enable: bool = False,
    ) -> SeatingOutput:
        """Evaluate precision seating mode; returns pass-through output when inactive."""
        c = self.cfg
        if twist_cmd.active_skill != self._last_skill:
            self.reset()
            self._last_skill = twist_cmd.active_skill

        explicit_flag = bool(getattr(twist_cmd, "precision_seating", False))
        should_check = c.enabled and (
            force_enable or explicit_flag or self.is_seating_skill(twist_cmd.active_skill)
        )
        attractor = getattr(twist_cmd, "seating_target_pose", None) or twist_cmd.ds_attractor
        if not should_check or attractor is None:
            return SeatingOutput(
                active=False,
                v_cmd=twist_cmd.linear_vel.copy(),
                w_cmd=twist_cmd.angular_vel.copy(),
                track_weights_diag=None,
                vel_gains_xyz_rot=None,
                torque_damping_xyz_rot=None,
                telemetry=SeatingTelemetry(active=False, phase="inactive"),
            )

        diff = attractor.pos - ee_pose.pos
        xy_err = float(math.hypot(float(diff[0]), float(diff[1])))
        z_above = float(ee_pose.pos[2] - attractor.pos[2])

        in_capture = (
            xy_err <= c.capture_xy_m
            and (-c.capture_z_below_m <= z_above <= c.capture_z_above_m)
        )
        if not in_capture and not force_enable:
            self._stall_timer_s = 0.0
            self._spiral_active = False
            self._spiral_elapsed_s = 0.0
            self._last_z = float(ee_pose.pos[2])
            return SeatingOutput(
                active=False,
                v_cmd=twist_cmd.linear_vel.copy(),
                w_cmd=twist_cmd.angular_vel.copy(),
                track_weights_diag=None,
                vel_gains_xyz_rot=None,
                torque_damping_xyz_rot=None,
                telemetry=SeatingTelemetry(
                    active=False,
                    phase="inactive",
                    xy_err_m=xy_err,
                    z_err_m=abs(z_above),
                ),
            )

        sym: SymmetryType = symmetry if symmetry is not None else infer_symmetry_from_skill(twist_cmd.active_skill)
        aligned_target = symmetry_aligned_target_pose(ee_pose, attractor, symmetry=sym)
        e_rot = ee_pose.so3_error_to(aligned_target)
        rot_err = float(np.linalg.norm(e_rot))
        # World-Z component of rotation error (for vertical insertion, this is the exact yaw/hex-flat error)
        yaw_err = abs(float(e_rot[2]))

        # Actual downward velocity estimate (combines kinematic vel + position finite-diff)
        vz_kin = float(ee_vel_lin[2])
        vz_fd = (
            (float(ee_pose.pos[2]) - self._last_z) / max(dt, 1e-4)
            if self._last_z is not None
            else vz_kin
        )
        self._last_z = float(ee_pose.pos[2])
        vz_actual = 0.5 * (vz_kin + vz_fd)

        # Check seated convergence
        is_seated = (
            xy_err <= c.seated_xy_tol_m
            and abs(z_above) <= c.seated_z_tol_m
            and rot_err <= c.seated_rot_tol_rad
        )

        # Alignment gate for safe chamfer entry (smooth Gaussian gate)
        xy_gate = math.exp(-((xy_err / max(c.align_xy_gate_m, 1e-4)) ** 2))
        rot_gate = math.exp(-((rot_err / max(c.align_rot_gate_rad, 1e-4)) ** 2))
        descend_gate = max(c.min_descend_gate, xy_gate * rot_gate)

        # Jam detection & Archimedean spiral-search state machine
        want_descend = (z_above > c.seated_z_tol_m) and (xy_err <= 0.008) and (rot_err <= 0.12)
        if c.enable_spiral_search and want_descend and not is_seated:
            if not self._spiral_active:
                # Stalled descent: downward speed < jam_min_z_vel_mps while actively pushing down
                if (-vz_actual) < c.jam_min_z_vel_mps:
                    self._stall_timer_s += dt
                    if self._stall_timer_s >= c.jam_detect_time_s:
                        self._spiral_active = True
                        self._spiral_elapsed_s = 0.0
                        self._slip_timer_s = 0.0
                else:
                    self._stall_timer_s = max(0.0, self._stall_timer_s - 2.0 * dt)
            else:
                self._spiral_elapsed_s += dt
                # Disengage spiral immediately once fastener slips smoothly down into chamfer!
                if (-vz_actual) >= c.slip_release_z_vel_mps:
                    self._slip_timer_s += dt
                    if self._slip_timer_s >= 0.025:
                        self._spiral_active = False
                        self._stall_timer_s = 0.0
                else:
                    self._slip_timer_s = 0.0
        else:
            self._stall_timer_s = 0.0
            self._spiral_active = False
            self._spiral_elapsed_s = 0.0

        # Spiral-search XY offset + gentle torsional hex-flat chamfer dither
        spiral_dx = 0.0
        spiral_dy = 0.0
        spiral_dyaw = 0.0
        if self._spiral_active:
            ramp = min(1.0, self._spiral_elapsed_s / max(c.spiral_ramp_s, 1e-3))
            r_sp = c.spiral_max_radius_m * ramp
            theta_sp = c.spiral_omega_rps * self._spiral_elapsed_s
            spiral_dx = r_sp * math.cos(theta_sp)
            spiral_dy = r_sp * math.sin(theta_sp)
            if sym in ("C6", "C2", "C1"):
                spiral_dyaw = c.spiral_yaw_amp_rad * math.sin(c.spiral_yaw_omega_rps * self._spiral_elapsed_s)

        # Compute compliant seating linear velocity
        xy_target = attractor.pos[:2] + np.array([spiral_dx, spiral_dy], dtype=np.float64)
        v_xy = c.kp_xy * (xy_target - ee_pose.pos[:2])
        v_xy_norm = float(np.linalg.norm(v_xy))
        if v_xy_norm > c.max_xy_vel_mps:
            v_xy *= c.max_xy_vel_mps / v_xy_norm

        if z_above > 0.0:
            # Soft compliant vertical descent gated by alignment
            v_z_raw = -c.kp_z_descend * z_above * descend_gate
            # Keep gentle seating pressure during spiral search so part drops in on chamfer hit
            if self._spiral_active:
                v_z_raw = min(v_z_raw, -0.025)
            v_z = float(np.clip(v_z_raw, -c.max_z_descend_mps, 0.0))
        else:
            # Slightly below target depth: gentle upward compliance (never bounce!)
            v_z = float(np.clip(-c.kp_z_descend * z_above, 0.0, c.max_z_ascend_mps))

        v_cmd = np.array([float(v_xy[0]), float(v_xy[1]), v_z], dtype=np.float64)

        # Angular velocity: crisp roll/pitch + symmetry-aligned yaw (+ spiral hex-chamfer wiggle)
        e_rot_cmd = e_rot.copy()
        e_rot_cmd[2] += spiral_dyaw
        w_cmd = c.kp_rot * e_rot_cmd
        w_norm = float(np.linalg.norm(w_cmd))
        if w_norm > c.max_rot_vel_rps:
            w_cmd *= c.max_rot_vel_rps / w_norm

        if is_seated:
            phase = "seated"
        elif self._spiral_active:
            phase = "spiral_search"
        elif descend_gate < 0.45:
            phase = "align"
        else:
            phase = "descend"

        weights_diag = np.array(
            [
                c.xy_track_weight,
                c.xy_track_weight,
                c.z_track_weight,
                c.rot_track_weight,
                c.rot_track_weight,
                c.rot_track_weight,
            ],
            dtype=np.float64,
        )
        vel_gains = (c.k_vel_xy, c.k_vel_xy, c.k_vel_z, c.k_rot_vel)
        torque_damp = (c.d_pos_xy_torque, c.d_pos_xy_torque, c.d_pos_z_torque, c.d_rot_torque)
        telem = SeatingTelemetry(
            active=True,
            phase=phase,
            symmetry=sym,
            xy_err_m=xy_err,
            z_err_m=abs(z_above),
            rot_err_rad=rot_err,
            yaw_err_rad=yaw_err,
            spiral_active=self._spiral_active,
            spiral_offset_xy=(spiral_dx, spiral_dy),
            seated=is_seated,
        )
        return SeatingOutput(
            active=True,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            track_weights_diag=weights_diag,
            vel_gains_xyz_rot=vel_gains,
            torque_damping_xyz_rot=torque_damp,
            telemetry=telem,
        )
