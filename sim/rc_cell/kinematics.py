"""Pure-NumPy/SciPy UR12e + Robotiq Wrist Camera + Robotiq 2F-140 kinematics.

Matches the exact joint transforms in `assets/robot/ur12e_wristcam_2f140.urdf`:
  world -> base_link -> base_link_inertia (Rz(pi))
        -> shoulder_pan_joint    (xyz=[0, 0, 0.1807],        rpy=[0, 0, 0])
        -> shoulder_lift_joint   (xyz=[0, 0, 0],             rpy=[pi/2, 0, 0])
        -> elbow_joint           (xyz=[-0.6127, 0, 0],       rpy=[0, 0, 0])
        -> wrist_1_joint         (xyz=[-0.57155, 0, 0.17415],rpy=[0, 0, 0])
        -> wrist_2_joint         (xyz=[0, -0.11985, 0],      rpy=[pi/2, 0, 0])
        -> wrist_3_joint         (xyz=[0, 0.11655, 0],       rpy=[pi/2, pi, pi])
        -> tool0                 (identity from wrist_3_link)
        -> robotiq_wrist_cam     (+0.0224 m along tool0 +Z)
        -> robotiq_2f_140 TCP    (+tcp_gripper_z along tool0 +Z, default 0.220 m)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

UR12E_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Exact URDF joint angle limits (rad)
UR12E_JOINT_LOWER = np.array(
    [-2 * math.pi, -2 * math.pi, -math.pi, -2 * math.pi, -2 * math.pi, -2 * math.pi],
    dtype=np.float64,
)
UR12E_JOINT_UPPER = np.array(
    [2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi],
    dtype=np.float64,
)

# Practical tabletop working limits (keeps arm elbow-up above the bench)
UR12E_SAFE_LOWER = np.array([-2.6, -2.75, 0.15, -3.14, -2.6, -3.14], dtype=np.float64)
UR12E_SAFE_UPPER = np.array([2.6, -0.20, 2.85, 0.50, -0.50, 3.14], dtype=np.float64)

# URDF velocity limits (rad/s)
UR12E_JOINT_VEL_LIMITS = np.array(
    [2.0943951, 2.0943951, 3.14159265, 3.14159265, 3.14159265, 3.14159265],
    dtype=np.float64,
)

DEFAULT_HOME_JOINTS = np.array([0.0, -1.78, 1.92, -1.71, -1.5708, 0.0], dtype=np.float64)

# Hardware offsets from tool0
WRIST_CAM_THICKNESS_M = 0.0224
# 2F-140 pinch zone center-to-lower-pad offset in robotiq_140_base_link frame.
# Pad center at closed (0.70 rad) is 0.2007 m, fingertip is 0.2332 m.
# 0.220 m places the TCP right at the small-object pinch point (13 mm above fingertip).
GRIPPER_2F140_TCP_Z_M = 0.220
DEFAULT_TCP_OFFSET_Z = WRIST_CAM_THICKNESS_M + GRIPPER_2F140_TCP_Z_M  # 0.2424 m

# Exact UR12e URDF joint specs: (xyz, rpy) for each of the 6 revolute joints
_UR12E_JOINT_ORIGINS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((0.0, 0.0, 0.1807), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (math.pi / 2.0, 0.0, 0.0)),
    ((-0.6127, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.57155, 0.0, 0.17415), (0.0, 0.0, 0.0)),
    ((0.0, -0.11985, 0.0), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, 0.11655, 0.0), (math.pi / 2.0, math.pi, math.pi)),
)


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned TCP workspace safety bounds (meters, world frame)."""

    x_min: float = 0.26
    x_max: float = 0.86
    y_min: float = -0.44
    y_max: float = 0.44
    z_min: float = 0.008
    z_max: float = 0.65

    def clamp(self, pos: np.ndarray) -> np.ndarray:
        p = np.asarray(pos, dtype=np.float64).copy()
        p[0] = np.clip(p[0], self.x_min, self.x_max)
        p[1] = np.clip(p[1], self.y_min, self.y_max)
        p[2] = np.clip(p[2], self.z_min, self.z_max)
        return p

    def contains(self, pos: np.ndarray, margin: float = 0.0) -> bool:
        p = np.asarray(pos, dtype=np.float64)
        return bool(
            (self.x_min - margin <= p[0] <= self.x_max + margin)
            and (self.y_min - margin <= p[1] <= self.y_max + margin)
            and (self.z_min - margin <= p[2] <= self.z_max + margin)
        )


DEFAULT_WORKSPACE_BOUNDS = WorkspaceBounds()


# ---------------------------------------------------------------------------
# Rotation & SE(3) conversion utilities
# ---------------------------------------------------------------------------

def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF extrinsic XYZ RPY rotation matrix: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """Extract extrinsic XYZ (roll, pitch, yaw) from 3x3 rotation matrix."""
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_euler("xyz", degrees=False)


def rot_to_6d(R: np.ndarray) -> np.ndarray:
    """Zhou et al. continuous 6D rotation representation (first two columns of R)."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0)


def rot_from_6d(d6: np.ndarray) -> np.ndarray:
    """Reconstruct valid SO(3) rotation matrix from 6D representation via Gram-Schmidt."""
    d6 = np.asarray(d6, dtype=np.float64).reshape(6)
    a1 = d6[:3]
    a2 = d6[3:6]
    n1 = np.linalg.norm(a1)
    b1 = a1 / max(n1, 1e-12)
    b2 = a2 - np.dot(b1, a2) * b1
    n2 = np.linalg.norm(b2)
    if n2 < 1e-9:
        # Degenerate fallback orthogonal to b1
        ref = np.array([1.0, 0.0, 0.0]) if abs(b1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        b2 = np.cross(b1, ref)
        n2 = np.linalg.norm(b2)
    b2 = b2 / max(n2, 1e-12)
    b3 = np.cross(b1, b2)
    return np.column_stack([b1, b2, b3])


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    return np.array([qw, qx, qy, qz], dtype=np.float64)


def quat_wxyz_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = map(float, quat_wxyz)
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_rotvec()


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_matrix()


def rotation_error_vec(R_curr: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """Orientation error vector in world frame rotating R_curr -> R_target (rad)."""
    R_err = np.asarray(R_target, dtype=np.float64) @ np.asarray(R_curr, dtype=np.float64).T
    return Rotation.from_matrix(R_err).as_rotvec()


def top_down_rotation(yaw_rad: float = 0.0) -> np.ndarray:
    """Top-down TCP orientation matching home posture at yaw_rad=0.

    At yaw_rad=0:
      TCP +Z = [ 0,  0, -1] (pointing straight down onto the green mat)
      TCP +X = [ 0, -1,  0]
      TCP +Y = [-1,  0,  0]
    Rotating by `yaw_rad` rotates around world +Z (counter-clockwise viewed from above).
    """
    R_home = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ R_home


def _se3_from_xyz_rpy(xyz: Iterable[float], rpy: Iterable[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(*rpy)
    T[:3, 3] = list(xyz)
    return T


def _se3_rotz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _se3_rot_axis(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    return T


# ---------------------------------------------------------------------------
# UR12e + Wrist Cam + 2F-140 Kinematics & Damped-Least-Squares IK
# ---------------------------------------------------------------------------

class UR12eKinematics:
    """Exact FK, analytic geometric Jacobian, and fast DLS-IK for UR12e + 2F-140."""

    def __init__(
        self,
        tcp_offset_z: float = DEFAULT_TCP_OFFSET_Z,
        base_pos: Iterable[float] = (0.0, 0.0, 0.0),
        workspace_bounds: WorkspaceBounds = DEFAULT_WORKSPACE_BOUNDS,
        use_safe_limits: bool = True,
    ):
        self.tcp_offset_z = float(tcp_offset_z)
        self.base_pos = np.asarray(list(base_pos), dtype=np.float64)
        self.workspace_bounds = workspace_bounds
        self.joint_lower = (UR12E_SAFE_LOWER if use_safe_limits else UR12E_JOINT_LOWER).copy()
        self.joint_upper = (UR12E_SAFE_UPPER if use_safe_limits else UR12E_JOINT_UPPER).copy()
        self.vel_limits = UR12E_JOINT_VEL_LIMITS.copy()

        # Precompute static base and joint origin transforms
        self._T_base = np.eye(4, dtype=np.float64)
        self._T_base[:3, 3] = self.base_pos
        # base_link -> base_link_inertia is Rz(pi)
        self._T_base_inertia = self._T_base @ _se3_from_xyz_rpy((0.0, 0.0, 0.0), (0.0, 0.0, math.pi))
        self._joint_fixed = [_se3_from_xyz_rpy(xyz, rpy) for xyz, rpy in _UR12E_JOINT_ORIGINS]
        self._T_tool0_tcp = np.eye(4, dtype=np.float64)
        self._T_tool0_tcp[2, 3] = self.tcp_offset_z

    @staticmethod
    def finger_pad_geometry(gripper_closed_frac: float) -> dict[str, float]:
        """Exact URDF 2F-140 finger pad center, fingertip Z, and jaw opening in tool0 frame.

        Args:
            gripper_closed_frac: 0.0 = fully open (finger_joint=0.0), 1.0 = closed (0.70 rad).
        """
        qf = float(np.clip(gripper_closed_frac, 0.0, 1.0)) * 0.70
        T = (
            _se3_from_xyz_rpy((0.0, -0.030601, 0.054905), (2.2957963267948966, 0.0, 0.0))
            @ _se3_rot_axis((-1.0, 0.0, 0.0), qf)
            @ _se3_from_xyz_rpy((0.0, 0.01821998610742, 0.0260018192872234), (0.0, 0.0, 0.0))
            @ _se3_from_xyz_rpy((0.0, 0.0817554015893473, -0.0282203446692936), (-0.725, 0.0, 0.0))
            @ _se3_rot_axis((1.0, 0.0, 0.0), qf)
            @ _se3_from_xyz_rpy((0.0, 0.0457554015893473, -0.0272203446692936), (0.0, 0.0, 0.0))
        )
        pad_center_z = WRIST_CAM_THICKNESS_M + float(T[2, 3])
        tip_pos = T[:3, 3] + 0.0325 * T[:3, 1]
        tip_z = WRIST_CAM_THICKNESS_M + float(tip_pos[2])
        half_opening = max(0.0, abs(float(T[1, 3])) - 0.00375)
        return {
            "pad_center_z_tool0": pad_center_z,
            "tip_z_tool0": tip_z,
            "jaw_opening_m": 2.0 * half_opening,
        }

    def fk_chain(self, q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """Compute transforms for all 6 joints, tool0, and TCP.

        Returns:
            joint_frames: list of 6 (4x4) transforms at each joint frame AFTER rotation
            T_tool0: (4x4) world -> tool0
            T_tcp: (4x4) world -> TCP
        """
        q = np.asarray(q, dtype=np.float64).reshape(6)
        T = self._T_base_inertia.copy()
        frames: list[np.ndarray] = []
        for i in range(6):
            T = T @ self._joint_fixed[i] @ _se3_rotz(float(q[i]))
            frames.append(T)
        # wrist_3_link -> tool0 is identity in ur12e_wristcam_2f140.urdf
        T_tool0 = frames[-1]
        T_tcp = T_tool0 @ self._T_tool0_tcp
        return frames, T_tool0, T_tcp

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Forward kinematics: returns 4x4 homogeneous transform T_world_tcp."""
        _, _, T_tcp = self.fk_chain(q)
        return T_tcp

    def fk_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics: returns (pos (3,), R (3, 3)) of TCP in world frame."""
        T = self.fk(q)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def fk_tool0(self, q: np.ndarray) -> np.ndarray:
        """Forward kinematics to UR12e tool0 flange (before wrist cam & gripper)."""
        _, T_tool0, _ = self.fk_chain(q)
        return T_tool0

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Exact 6x6 geometric Jacobian J = [Jv; Jw] mapping q_dot -> [v_tcp; omega_tcp] in world frame."""
        frames, _, T_tcp = self.fk_chain(q)
        p_tcp = T_tcp[:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z_i = frames[i][:3, 2]
            p_i = frames[i][:3, 3]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return J

    def gripper_closing_axis_world(self, q: np.ndarray) -> np.ndarray:
        """Unit vector in world frame along which the 2F-140 fingers close/open.

        In `robotiq_140_base_link`, fingers open along +/-Y. Because `robotiq_base_joint`
        rotates +pi/2 around Z relative to `tool0`, robotiq +Y aligns with tool0 -X.
        """
        _, T_tool0, _ = self.fk_chain(q)
        axis = -T_tool0[:3, 0]
        return axis / max(np.linalg.norm(axis), 1e-12)

    def _nullspace_gradient(
        self,
        q: np.ndarray,
        q_nominal: np.ndarray,
        joint_limit_weight: float,
        posture_weight: float,
    ) -> np.ndarray:
        """Joint-limit avoidance + nominal-posture gradient for nullspace projection."""
        mid = 0.5 * (self.joint_lower + self.joint_upper)
        half_span = np.maximum(0.5 * (self.joint_upper - self.joint_lower), 1e-3)
        norm_err = (q - mid) / half_span
        # Cubic barrier pushes smoothly away from joint limits
        grad_limit = -joint_limit_weight * (norm_err**3)
        grad_posture = -posture_weight * (q - q_nominal)
        return grad_limit + grad_posture

    def ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        *,
        max_iters: int = 120,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        damping: float = 1e-3,
        joint_limit_weight: float = 0.04,
        posture_weight: float = 0.01,
        q_nominal: np.ndarray | None = None,
        enforce_workspace: bool = True,
        restarts: int = 3,
    ) -> tuple[np.ndarray, bool, dict[str, float]]:
        """Damped-least-squares (Levenberg-Marquardt) IK with joint-limit avoidance.

        Args:
            target_pos: desired TCP position (3,) in world frame (m).
            target_rot: optional desired TCP 3x3 rotation matrix. If None, solves 3-DoF position IK.
            q_init: warm-start joint angles (6,). Defaults to DEFAULT_HOME_JOINTS.
            max_iters: max iterations per attempt.
            pos_tol: convergence threshold for position error (m). Default 0.1 mm.
            rot_tol: convergence threshold for orientation error (rad). Default ~0.06 deg.
            damping: base Levenberg-Marquardt damping factor lambda.
            joint_limit_weight: nullspace weight avoiding joint limits.
            posture_weight: nullspace weight pulling toward q_nominal.
            q_nominal: preferred joint posture (defaults to DEFAULT_HOME_JOINTS).
            enforce_workspace: if True, clamps target_pos inside workspace_bounds.
            restarts: additional seeds to try if warm-start doesn't converge.

        Returns:
            (q_sol (6,), converged (bool), info dict with pos_err_m, rot_err_rad, iters)
        """
        t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        if enforce_workspace:
            t_pos = self.workspace_bounds.clamp(t_pos)
        t_rot = None if target_rot is None else np.asarray(target_rot, dtype=np.float64).reshape(3, 3)

        q_nom = DEFAULT_HOME_JOINTS.copy() if q_nominal is None else np.asarray(q_nominal, dtype=np.float64).reshape(6)
        q_start = q_nom.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(6)

        # Build candidate seeds: warm start, analytic base-pan estimate, home, slight perturbations
        pan_est = math.atan2(t_pos[1], max(t_pos[0], 1e-4))
        seeds = [q_start]
        if restarts > 0:
            q_pan = q_nom.copy()
            q_pan[0] = np.clip(pan_est, self.joint_lower[0] + 0.1, self.joint_upper[0] - 0.1)
            seeds.append(q_pan)
        if restarts > 1:
            seeds.append(q_nom.copy())
        if restarts > 2:
            rng = np.random.default_rng(0)
            for _ in range(restarts - 2):
                jitter = rng.uniform(-0.35, 0.35, size=6)
                seeds.append(np.clip(q_pan + jitter, self.joint_lower + 0.05, self.joint_upper - 0.05))

        best_q = q_start.copy()
        best_cost = float("inf")
        best_info = {"pos_err_m": float("inf"), "rot_err_rad": float("inf"), "iters": 0}

        for seed in seeds:
            q = np.clip(seed.copy(), self.joint_lower, self.joint_upper)
            lam = float(damping)
            for it in range(1, max_iters + 1):
                p_cur, R_cur = self.fk_pose(q)
                e_pos = t_pos - p_cur
                pos_err = float(np.linalg.norm(e_pos))

                if t_rot is not None:
                    e_rot = rotation_error_vec(R_cur, t_rot)
                    rot_err = float(np.linalg.norm(e_rot))
                    err = np.concatenate([e_pos, e_rot])
                else:
                    rot_err = 0.0
                    err = e_pos

                cost = pos_err + 0.25 * rot_err
                if cost < best_cost:
                    best_cost = cost
                    best_q = q.copy()
                    best_info = {"pos_err_m": pos_err, "rot_err_rad": rot_err, "iters": it}

                if pos_err <= pos_tol and (t_rot is None or rot_err <= rot_tol):
                    return q.astype(np.float64), True, {
                        "pos_err_m": pos_err,
                        "rot_err_rad": rot_err,
                        "iters": it,
                    }

                J_full = self.jacobian(q)
                J = J_full if t_rot is not None else J_full[:3, :]
                m = J.shape[0]

                # Adaptive damping scales up slightly near singularities / large errors
                lam_eff = lam + 0.02 * min(cost, 0.5)
                JJt = J @ J.T + (lam_eff**2) * np.eye(m)
                try:
                    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(m))
                except np.linalg.LinAlgError:
                    J_pinv = np.linalg.pinv(J, rcond=1e-4)

                dq_task = J_pinv @ err

                # Nullspace motion for joint-limit avoidance & elbow-up posture
                if joint_limit_weight > 0.0 or posture_weight > 0.0:
                    N = np.eye(6) - J_pinv @ J
                    dq_null = N @ self._nullspace_gradient(q, q_nom, joint_limit_weight, posture_weight)
                else:
                    dq_null = np.zeros(6)

                dq = dq_task + dq_null
                # Clamp max step per iteration for numerical stability
                max_dq = float(np.max(np.abs(dq)))
                if max_dq > 0.35:
                    dq *= 0.35 / max_dq

                q_next = np.clip(q + dq, self.joint_lower, self.joint_upper)

                # Line-search / Levenberg-Marquardt damping adjustment
                p_n, R_n = self.fk_pose(q_next)
                err_n = float(np.linalg.norm(t_pos - p_n)) + (
                    0.25 * float(np.linalg.norm(rotation_error_vec(R_n, t_rot))) if t_rot is not None else 0.0
                )
                if err_n < cost:
                    q = q_next
                    lam = max(lam * 0.7, 1e-5)
                else:
                    # Try half step before increasing damping
                    q_half = np.clip(q + 0.5 * dq, self.joint_lower, self.joint_upper)
                    p_h, R_h = self.fk_pose(q_half)
                    err_h = float(np.linalg.norm(t_pos - p_h)) + (
                        0.25 * float(np.linalg.norm(rotation_error_vec(R_h, t_rot))) if t_rot is not None else 0.0
                    )
                    if err_h < cost:
                        q = q_half
                    else:
                        lam = min(lam * 2.5, 0.5)
                        q = q_half

        converged = best_info["pos_err_m"] <= pos_tol * 5.0 and (
            t_rot is None or best_info["rot_err_rad"] <= rot_tol * 5.0
        )
        return best_q.astype(np.float64), converged, best_info

    def apply_ee_delta(
        self,
        q_curr: np.ndarray,
        delta_pos: np.ndarray,
        delta_rot: np.ndarray | None = None,
        *,
        rot_mode: str = "rotvec",
        dt: float = 0.05,
        max_lin_vel: float = 0.45,
        max_ang_vel: float = 1.8,
        max_joint_vel_scale: float = 0.85,
        enforce_workspace: bool = True,
    ) -> tuple[np.ndarray, bool, dict[str, float]]:
        """Apply a single 20 Hz EE-delta step with velocity & workspace safety clamps.

        Args:
            q_curr: current 6 arm joint angles (rad).
            delta_pos: desired TCP translation delta (3,) in world frame (m).
            delta_rot: desired TCP rotation delta in `rot_mode` ("rotvec", "euler_xyz", "rot6d", "matrix")
                       or None to hold current orientation.
            dt: control step duration (0.05 s = 20 Hz).
            max_lin_vel: max TCP linear speed (m/s).
            max_ang_vel: max TCP angular speed (rad/s).
            max_joint_vel_scale: fraction of URDF joint velocity limits allowed.
        """
        q_curr = np.asarray(q_curr, dtype=np.float64).reshape(6)
        p_cur, R_cur = self.fk_pose(q_curr)

        dp = np.asarray(delta_pos, dtype=np.float64).reshape(3)
        max_dp = max_lin_vel * dt
        dp_norm = float(np.linalg.norm(dp))
        if dp_norm > max_dp and dp_norm > 1e-12:
            dp = dp * (max_dp / dp_norm)

        target_pos = p_cur + dp
        if enforce_workspace:
            target_pos = self.workspace_bounds.clamp(target_pos)

        if delta_rot is None:
            target_rot = R_cur
        else:
            if rot_mode == "rotvec":
                rv = np.asarray(delta_rot, dtype=np.float64).reshape(3)
                rv_norm = float(np.linalg.norm(rv))
                max_ang = max_ang_vel * dt
                if rv_norm > max_ang and rv_norm > 1e-12:
                    rv = rv * (max_ang / rv_norm)
                R_delta = rotvec_to_matrix(rv)
                target_rot = R_delta @ R_cur
            elif rot_mode == "euler_xyz":
                eul = np.asarray(delta_rot, dtype=np.float64).reshape(3)
                R_delta = rpy_to_matrix(*eul)
                rv = matrix_to_rotvec(R_delta)
                rv_norm = float(np.linalg.norm(rv))
                max_ang = max_ang_vel * dt
                if rv_norm > max_ang and rv_norm > 1e-12:
                    R_delta = rotvec_to_matrix(rv * (max_ang / rv_norm))
                target_rot = R_delta @ R_cur
            elif rot_mode == "rot6d":
                R_delta = rot_from_6d(np.asarray(delta_rot, dtype=np.float64).reshape(6))
                rv = matrix_to_rotvec(R_delta)
                rv_norm = float(np.linalg.norm(rv))
                max_ang = max_ang_vel * dt
                if rv_norm > max_ang and rv_norm > 1e-12:
                    R_delta = rotvec_to_matrix(rv * (max_ang / rv_norm))
                target_rot = R_delta @ R_cur
            elif rot_mode == "matrix":
                target_rot = np.asarray(delta_rot, dtype=np.float64).reshape(3, 3) @ R_cur
            else:
                raise ValueError(f"Unsupported rot_mode={rot_mode!r}")

        q_sol, ok, info = self.ik(
            target_pos,
            target_rot,
            q_init=q_curr,
            max_iters=40,
            pos_tol=1e-4,
            rot_tol=1e-3,
            restarts=1,
            enforce_workspace=enforce_workspace,
        )

        # Joint-space velocity clamp for smooth physical execution
        dq = q_sol - q_curr
        max_dq = self.vel_limits * max_joint_vel_scale * dt
        scale = float(np.max(np.abs(dq) / np.maximum(max_dq, 1e-6)))
        if scale > 1.0:
            dq = dq / scale
            q_sol = np.clip(q_curr + dq, self.joint_lower, self.joint_upper)

        return q_sol, ok, info


# ---------------------------------------------------------------------------
# Smooth minimum-jerk trajectory interpolation & jerk metrics
# ---------------------------------------------------------------------------

def minimum_jerk_scalar(s: np.ndarray | float) -> np.ndarray | float:
    """5th-order minimum-jerk profile s in [0, 1] -> [0, 1] with zero vel/acc endpoints."""
    s_clip = np.clip(s, 0.0, 1.0)
    return s_clip**3 * (10.0 - 15.0 * s_clip + 6.0 * s_clip**2)


def interpolate_pose_min_jerk(
    pos0: np.ndarray,
    R0: np.ndarray,
    pos1: np.ndarray,
    R1: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth minimum-jerk Cartesian trajectory (positions [N, 3], rotations [N, 3, 3])."""
    p0 = np.asarray(pos0, dtype=np.float64).reshape(3)
    p1 = np.asarray(pos1, dtype=np.float64).reshape(3)
    R0 = np.asarray(R0, dtype=np.float64).reshape(3, 3)
    R1 = np.asarray(R1, dtype=np.float64).reshape(3, 3)
    n_steps = max(int(n_steps), 1)

    if n_steps == 1:
        return p1[None, :], R1[None, :, :]

    tau = np.linspace(1.0 / n_steps, 1.0, n_steps)
    alpha = minimum_jerk_scalar(tau)
    positions = p0[None, :] + alpha[:, None] * (p1 - p0)[None, :]

    key_rots = Rotation.from_matrix(np.stack([R0, R1], axis=0))
    slerp = Slerp([0.0, 1.0], key_rots)
    rotations = slerp(alpha).as_matrix()
    return positions, rotations


def interpolate_joints_min_jerk(
    q0: np.ndarray,
    q1: np.ndarray,
    n_steps: int,
    max_joint_vel: np.ndarray | None = None,
    dt: float = 0.05,
) -> np.ndarray:
    """Generate smooth minimum-jerk joint trajectory [N, 6], optionally extending steps for vel limits."""
    q0 = np.asarray(q0, dtype=np.float64).reshape(6)
    q1 = np.asarray(q1, dtype=np.float64).reshape(6)
    n = max(int(n_steps), 1)
    if max_joint_vel is not None:
        # Peak derivative of minimum-jerk profile is 1.875 / T
        dq_abs = np.abs(q1 - q0)
        min_T = float(np.max(1.875 * dq_abs / np.maximum(max_joint_vel, 1e-6)))
        n = max(n, int(math.ceil(min_T / max(dt, 1e-6))))
    if n == 1:
        return q1[None, :]
    tau = np.linspace(1.0 / n, 1.0, n)
    alpha = minimum_jerk_scalar(tau)
    return q0[None, :] + alpha[:, None] * (q1 - q0)[None, :]


def compute_trajectory_jerk(positions: np.ndarray, dt: float = 0.05) -> float:
    """Compute RMS 3D Cartesian jerk (m/s^3) of a position trajectory [T, 3]."""
    pts = np.asarray(positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return 0.0
    vel = np.diff(pts, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return float(np.sqrt(np.mean(np.sum(jerk**2, axis=-1))))
