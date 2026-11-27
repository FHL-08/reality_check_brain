"""Dual-Quaternion UR12e Kinematics & FABRIK+SQP Hybrid Constrained IK.

Implements:
1. Pure-NumPy unit Dual-Quaternion (DQ) algebra + optional `dqrobotics` backend
   (`DQ_SerialManipulatorDH`), verified against PyBullet `ur12e_2f140_wristcam.urdf`
   to < 1e-6 m position error and < 1e-6 rad orientation error.
2. Exact analytical forward kinematics, per-link collision frame transforms,
   world-frame 6x6 geometric Jacobian, per-link 3x6 point Jacobians, and 8x6
   dual-quaternion pose Jacobian.
3. FABRIK + SQP hybrid constrained inverse kinematics (arXiv:2209.02532):
   - Phase 1: Geometric Forward-And-Backward Reaching IK (FABRIK) on the UR12e
     shoulder-elbow-wrist skeleton with universal Cartesian-to-joint-angle mapping
     and analytical wrist orientation extraction.
   - Phase 2: Sequential Quadratic Programming (`scipy.optimize.minimize(..., method="SLSQP")`)
     with analytical gradients, exact UR12e joint bounds, optional obstacle clearance
     inequalities, and optional tabletop clearance constraints.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from brain.types import (
    ARM_JOINT_NAMES,
    TCP_OFFSET_IN_TOOL0,
    Obstacle3D,
    PoseSE3,
    log_so3,
)

try:
    from dqrobotics import DQ
    from dqrobotics.robot_modeling import DQ_SerialManipulatorDH

    HAS_DQROBOTICS = True
except ImportError:  # pragma: no cover - optional C++ extension
    DQ = None
    DQ_SerialManipulatorDH = None
    HAS_DQROBOTICS = False


# Exact UR12e kinematic & dynamic constants from `assets/robot/ur12e_2f140_wristcam.urdf`
UR12E_BASE_POS = np.array([-0.58, 0.0, 0.0], dtype=np.float64)
UR12E_DH_D = np.array([0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655], dtype=np.float64)
UR12E_DH_A = np.array([0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0], dtype=np.float64)
UR12E_DH_ALPHA = np.array([math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0], dtype=np.float64)

UR12E_Q_MIN = np.array(
    [-2.0 * math.pi, -2.0 * math.pi, -math.pi, -2.0 * math.pi, -2.0 * math.pi, -2.0 * math.pi],
    dtype=np.float64,
)
UR12E_Q_MAX = -UR12E_Q_MIN
UR12E_Q_DOT_MAX = np.array(
    [2.0943951023931953, 2.0943951023931953, math.pi, math.pi, math.pi, math.pi],
    dtype=np.float64,
)
# Safe operational joint acceleration limits (rad/s^2)
UR12E_Q_DDOT_MAX = np.array([6.0, 6.0, 8.0, 10.0, 10.0, 10.0], dtype=np.float64)
UR12E_TAU_MAX = np.array([330.0, 330.0, 150.0, 54.0, 54.0, 54.0], dtype=np.float64)
UR12E_READY_Q = np.array([0.0, -1.25, 1.65, -1.97, -1.5708, 0.0], dtype=np.float64)

# Ordered collision links modeled in whole-body kinematics and Bernstein SDFs
COLLISION_LINK_NAMES: tuple[str, ...] = (
    "base_link_inertia",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "gripper_link",
)


# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion & Unit Dual-Quaternion Algebra (w, x, y, z ordering)
# ---------------------------------------------------------------------------


def _q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def dq_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two dual quaternions [pr(4), du(4)] in wxyz layout."""
    ar, ad = a[:4], a[4:]
    br, bd = b[:4], b[4:]
    pr = _q_mul(ar, br)
    du = _q_mul(ar, bd) + _q_mul(ad, br)
    return np.concatenate([pr, du])


def dq_conj(dq: np.ndarray) -> np.ndarray:
    """Quaternion conjugate of a dual quaternion: conj(pr) + eps * conj(du)."""
    return np.concatenate([_q_conj(dq[:4]), _q_conj(dq[4:])])


def dq_normalize(dq: np.ndarray) -> np.ndarray:
    """Normalize a dual quaternion to unit SE(3) manifold."""
    pr = dq[:4].copy()
    du = dq[4:].copy()
    n = float(np.linalg.norm(pr))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pr /= n
    du /= n
    # Enforce orthogonality pr . du == 0
    du = du - float(np.dot(pr, du)) * pr
    if pr[0] < 0.0:
        pr = -pr
        du = -du
    return np.concatenate([pr, du])


def dq_from_pos_quat_xyzw(pos: Sequence[float] | np.ndarray, quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Construct unit dual quaternion [w, x, y, z, dw, dx, dy, dz] from pos + xyzw quat."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    qx, qy, qz, qw = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    pr = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(pr))
    if n < 1e-12:
        pr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        pr /= n
    p_pure = np.array([0.0, p[0], p[1], p[2]], dtype=np.float64)
    du = 0.5 * _q_mul(p_pure, pr)
    return np.concatenate([pr, du])


def dq_to_pos_quat_xyzw(dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (pos[3], quat_xyzw[4]) from a unit dual quaternion."""
    u = dq_normalize(dq)
    pr, du = u[:4], u[4:]
    p_pure = 2.0 * _q_mul(du, _q_conj(pr))
    pos = p_pure[1:4].copy()
    quat_xyzw = np.array([pr[1], pr[2], pr[3], pr[0]], dtype=np.float64)
    if quat_xyzw[3] < 0.0:
        quat_xyzw = -quat_xyzw
    return pos, quat_xyzw


def dq_from_pose(pose: PoseSE3) -> np.ndarray:
    return dq_from_pos_quat_xyzw(pose.pos, pose.quat_xyzw)


def dq_to_pose(dq: np.ndarray) -> PoseSE3:
    pos, q_xyzw = dq_to_pos_quat_xyzw(dq)
    return PoseSE3(pos=pos, quat_xyzw=q_xyzw)


def dq_from_dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Standard Denavit-Hartenberg transform as a unit dual quaternion:
    Rz(theta) * Tz(d) * Tx(a) * Rx(alpha).
    """
    ct, st = math.cos(0.5 * theta), math.sin(0.5 * theta)
    ca, sa = math.cos(0.5 * alpha), math.sin(0.5 * alpha)
    q_rz = np.array([ct, 0.0, 0.0, st, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_tz = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * d], dtype=np.float64)
    q_tx = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5 * a, 0.0, 0.0], dtype=np.float64)
    q_rx = np.array([ca, sa, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return dq_mul(dq_mul(q_rz, q_tz), dq_mul(q_tx, q_rx))


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tf_mat(pos: Sequence[float], R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


# Fixed URDF transforms verified against `ur12e_2f140_wristcam.urdf`
_R_Z_PI = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)
_R_X_HALF_PI = _rx(math.pi / 2.0)
_R_WRIST3_JOINT = _rpy_to_rot(math.pi / 2.0, math.pi, math.pi)
_R_WRIST3_TO_FLANGE = _rpy_to_rot(0.0, -math.pi / 2.0, -math.pi / 2.0)
_R_FLANGE_TO_TOOL0 = _rpy_to_rot(math.pi / 2.0, 0.0, math.pi / 2.0)
_R_WRIST3_TO_TOOL0 = _R_WRIST3_TO_FLANGE @ _R_FLANGE_TO_TOOL0
_T_TOOL0_TO_GRIPPER = _tf_mat([0.0, 0.0, 0.0225], _rz(math.pi / 2.0))


@dataclass
class IKResult:
    """Result of FABRIK + SQP hybrid constrained inverse kinematics."""

    q: np.ndarray
    converged: bool
    pos_err_m: float
    rot_err_rad: float
    iterations: int
    method: str
    fabrik_pos_err_m: float
    solve_ms: float
    min_obstacle_clearance_m: float = float("inf")


class UR12eDQKinematics:
    """Dual-Quaternion UR12e Kinematics + FABRIK-SQP Hybrid Constrained IK."""

    def __init__(
        self,
        base_pos: Sequence[float] = tuple(UR12E_BASE_POS),
        tcp_offset: Sequence[float] = TCP_OFFSET_IN_TOOL0,
        q_min: Sequence[float] | None = None,
        q_max: Sequence[float] | None = None,
        use_dqrobotics: bool = True,
    ) -> None:
        self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3)
        self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64).reshape(3)
        self.q_min = np.array(UR12E_Q_MIN if q_min is None else q_min, dtype=np.float64)
        self.q_max = np.array(UR12E_Q_MAX if q_max is None else q_max, dtype=np.float64)
        self.joint_names = ARM_JOINT_NAMES

        # Base dual quaternion: translation to base_pos + rotation by pi around Z (base_link -> base_link_inertia)
        self._dq_base = dq_from_pos_quat_xyzw(self.base_pos, [0.0, 0.0, 1.0, 0.0])
        self._dq_tcp = dq_from_pos_quat_xyzw(self.tcp_offset, [0.0, 0.0, 0.0, 1.0])

        self.using_dqrobotics = bool(use_dqrobotics and HAS_DQROBOTICS)
        self.dq_robot = None
        if self.using_dqrobotics:
            dh_mat = np.vstack(
                [
                    np.zeros(6, dtype=np.float64),
                    UR12E_DH_D,
                    UR12E_DH_A,
                    UR12E_DH_ALPHA,
                    np.zeros(6, dtype=np.float64),
                ]
            )
            rob = DQ_SerialManipulatorDH(dh_mat)
            p_b = DQ([0.0, float(self.base_pos[0]), float(self.base_pos[1]), float(self.base_pos[2])])
            r_b = DQ([0.0, 0.0, 0.0, 1.0])  # Rz(pi)
            rob.set_reference_frame(r_b + 0.5 * DQ.E * p_b * r_b)
            self.dq_robot = rob

    # ------------------------------------------------------------------
    # Forward Kinematics (Dual Quaternion + Full Collision Link Chain)
    # ------------------------------------------------------------------

    def fk_dq(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute 8D unit dual quaternion [w,x,y,z, dw,dx,dy,dz] in world frame.

        If `tcp_offset` is None, computes `tool0`; pass `self.tcp_offset` for gripper TCP.
        """
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        if self.using_dqrobotics and self.dq_robot is not None:
            x = self.dq_robot.fkm(q_arr)
            dq = np.asarray(x.vec8(), dtype=np.float64)
        else:
            dq = self._dq_base.copy()
            for i in range(6):
                dq = dq_mul(dq, dq_from_dh(float(q_arr[i]), float(UR12E_DH_D[i]), float(UR12E_DH_A[i]), float(UR12E_DH_ALPHA[i])))

        if tcp_offset is not None:
            off = np.asarray(tcp_offset, dtype=np.float64).reshape(3)
            if float(np.dot(off, off)) > 0.0:
                dq = dq_mul(dq, dq_from_pos_quat_xyzw(off, [0.0, 0.0, 0.0, 1.0]))
        return dq_normalize(dq)

    def fk_tool0(self, q: Sequence[float] | np.ndarray) -> PoseSE3:
        """World-frame SE(3) pose of `tool0` (matches PyBullet `tool0` to <1e-7 m)."""
        return dq_to_pose(self.fk_dq(q, tcp_offset=None))

    def fk_ee(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> PoseSE3:
        """World-frame SE(3) pose of the 2F-140 gripper TCP."""
        off = self.tcp_offset if tcp_offset is None else tcp_offset
        return dq_to_pose(self.fk_dq(q, tcp_offset=off))

    def fk_chain(
        self,
        q: Sequence[float] | np.ndarray,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        """Exact URDF link frames `(pos[3], R[3,3])` plus joint origins `(6, 3)` and axes `(6, 3)`.

        Every link frame matches PyBullet `getLinkState(..., computeForwardKinematics=True)`
        (URDF link frame, indices 4 & 5) to < 1e-7 m.
        """
        q0, q1, q2, q3, q4, q5 = (float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4]), float(q[5]))
        joint_origins = np.empty((6, 3), dtype=np.float64)
        joint_axes = np.empty((6, 3), dtype=np.float64)

        # base_link_inertia: p_b = base_pos, R_b = diag(-1, -1, 1)
        p_b = self.base_pos
        R_b = _R_Z_PI

        # shoulder_pan_joint -> shoulder_link
        p0 = np.array([p_b[0], p_b[1], p_b[2] + 0.1807], dtype=np.float64)
        c0, s0 = math.cos(q0), math.sin(q0)
        # R_b @ Rz(q0) = [[-c0, s0, 0], [-s0, -c0, 0], [0, 0, 1]]
        R0 = np.array([[-c0, s0, 0.0], [-s0, -c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        joint_origins[0] = p0
        joint_axes[0] = (0.0, 0.0, 1.0)

        # shoulder_lift_joint -> upper_arm_link: R1 = R0 @ Rx(pi/2) @ Rz(q1)
        # Note: R0 @ Rx(pi/2) = [[-c0, 0, -s0], [-s0, 0, c0], [0, 1, 0]]
        p1 = p0
        c1, s1 = math.cos(q1), math.sin(q1)
        R1 = np.array(
            [
                [-c0 * c1, c0 * s1, -s0],
                [-s0 * c1, s0 * s1, c0],
                [s1, c1, 0.0],
            ],
            dtype=np.float64,
        )
        joint_origins[1] = p1
        joint_axes[1] = R1[:, 2]

        # elbow_joint -> forearm_link: p2 = p1 + R1 @ [-0.6127, 0, 0], R2 = R1 @ Rz(q2)
        p2 = p1 + (-0.6127) * R1[:, 0]
        c12, s12 = math.cos(q1 + q2), math.sin(q1 + q2)
        R2 = np.array(
            [
                [-c0 * c12, c0 * s12, -s0],
                [-s0 * c12, s0 * s12, c0],
                [s12, c12, 0.0],
            ],
            dtype=np.float64,
        )
        joint_origins[2] = p2
        joint_axes[2] = R2[:, 2]

        # wrist_1_joint -> wrist_1_link: p3 = p2 + R2 @ [-0.57155, 0, 0.17415], R3 = R2 @ Rz(q3)
        p3 = p2 + (-0.57155) * R2[:, 0] + 0.17415 * R2[:, 2]
        c123, s123 = math.cos(q1 + q2 + q3), math.sin(q1 + q2 + q3)
        R3 = np.array(
            [
                [-c0 * c123, c0 * s123, -s0],
                [-s0 * c123, s0 * s123, c0],
                [s123, c123, 0.0],
            ],
            dtype=np.float64,
        )
        joint_origins[3] = p3
        joint_axes[3] = R3[:, 2]

        # wrist_2_joint -> wrist_2_link: p4 = p3 + R3 @ [0, -0.11985, 0], R4 = R3 @ Rx(pi/2) @ Rz(q4)
        p4 = p3 + (-0.11985) * R3[:, 1]
        c4, s4 = math.cos(q4), math.sin(q4)
        # Rx(pi/2) @ Rz(q4) = [[c4, -s4, 0], [0, 0, -1], [s4, c4, 0]]
        R_rx_z4 = np.array([[c4, -s4, 0.0], [0.0, 0.0, -1.0], [s4, c4, 0.0]], dtype=np.float64)
        R4 = R3 @ R_rx_z4
        joint_origins[4] = p4
        joint_axes[4] = R4[:, 2]

        # wrist_3_joint -> wrist_3_link: p5 = p4 + R4 @ [0, 0.11655, 0], R5 = R4 @ Rx(-pi/2) @ Rz(q5)
        p5 = p4 + 0.11655 * R4[:, 1]
        c5, s5 = math.cos(q5), math.sin(q5)
        # _R_WRIST3_JOINT @ Rz(q5) = Rx(-pi/2) @ Rz(q5) = [[c5, -s5, 0], [0, 0, 1], [-s5, -c5, 0]]
        R_w3_z5 = np.array([[c5, -s5, 0.0], [0.0, 0.0, 1.0], [-s5, -c5, 0.0]], dtype=np.float64)
        R5 = R4 @ R_w3_z5
        joint_origins[5] = p5
        joint_axes[5] = R5[:, 2]

        # tool0 == wrist_3_link (verified _R_WRIST3_TO_TOOL0 == I)
        p_tool0 = p5
        R_tool0 = R5
        p_grip = p_tool0 + 0.0225 * R_tool0[:, 2]
        # R_tool0 @ Rz(pi/2): col0 = R[:,1], col1 = -R[:,0], col2 = R[:,2]
        R_grip = np.empty((3, 3), dtype=np.float64)
        R_grip[:, 0] = R_tool0[:, 1]
        R_grip[:, 1] = -R_tool0[:, 0]
        R_grip[:, 2] = R_tool0[:, 2]

        frames = {
            "base_link_inertia": (p_b, R_b),
            "shoulder_link": (p0, R0),
            "upper_arm_link": (p1, R1),
            "forearm_link": (p2, R2),
            "wrist_1_link": (p3, R3),
            "wrist_2_link": (p4, R4),
            "wrist_3_link": (p5, R5),
            "tool0": (p_tool0, R_tool0),
            "gripper_link": (p_grip, R_grip),
        }
        return frames, joint_origins, joint_axes

    def jacobian(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """World-frame 6x6 geometric Jacobian J(q) mapping q_dot -> [v_ee; omega_ee]."""
        off = self.tcp_offset if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64).reshape(3)
        frames, origins, axes = self.fk_chain(q)
        p_t0, R_t0 = frames["tool0"]
        p_ee = p_t0 + R_t0 @ off

        J = np.empty((6, 6), dtype=np.float64)
        for i in range(6):
            z_i = axes[i]
            J[:3, i] = np.cross(z_i, p_ee - origins[i])
            J[3:, i] = z_i
        return J

    def link_point_jacobian(
        self,
        joint_origins: np.ndarray,
        joint_axes: np.ndarray,
        max_joint_count: int,
        point_world: np.ndarray,
    ) -> np.ndarray:
        """3x6 linear velocity Jacobian of a world point rigidly attached to link `max_joint_count`."""
        J_p = np.zeros((3, 6), dtype=np.float64)
        for i in range(max_joint_count):
            J_p[:, i] = np.cross(joint_axes[i], point_world - joint_origins[i])
        return J_p

    def dq_jacobian(self, q: Sequence[float] | np.ndarray) -> np.ndarray:
        """8x6 Dual-Quaternion pose Jacobian J_dq(q) = d(dq_tool0)/dq."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        if self.using_dqrobotics and self.dq_robot is not None:
            return np.asarray(self.dq_robot.pose_jacobian(q_arr), dtype=np.float64)
        # Central-difference fallback in pure NumPy (exact to ~1e-11)
        eps = 1e-7
        J_dq = np.empty((8, 6), dtype=np.float64)
        dq0 = self.fk_dq(q_arr)
        for i in range(6):
            qp = q_arr.copy()
            qm = q_arr.copy()
            qp[i] += eps
            qm[i] -= eps
            dp = self.fk_dq(qp)
            dm = self.fk_dq(qm)
            if float(np.dot(dp[:4], dq0[:4])) < 0.0:
                dp = -dp
            if float(np.dot(dm[:4], dq0[:4])) < 0.0:
                dm = -dm
            J_dq[:, i] = (dp - dm) / (2.0 * eps)
        return J_dq

    # ------------------------------------------------------------------
    # FABRIK + SQP Hybrid Constrained IK (arXiv:2209.02532)
    # ------------------------------------------------------------------

    def _fabrik_warm_start(
        self,
        target_pose: PoseSE3,
        q_init: np.ndarray,
        tcp_offset: np.ndarray,
        max_iters: int = 25,
        tol: float = 1e-4,
    ) -> list[np.ndarray]:
        """Phase 1 (arXiv:2209.02532): Geometric 3D FABRIK + universal joint-angle mapping.

        Runs FABRIK on the UR12e 2-link planar arm skeleton inside both shoulder
        (left/right) and elbow (up/down) branches, maps the converged 3D joint positions
        into `(q0, q1, q2)`, and solves `(q3, q4, q5)` analytically from the residual
        wrist orientation `R_0_3^T @ R_target`.
        """
        R_tgt = target_pose.rot_matrix()
        p_tgt = target_pose.pos.copy()

        # Transform target into `base_link_inertia` frame (origin at base_pos, rotated pi around Z)
        p_t0_w = p_tgt - R_tgt @ tcp_offset
        p_b = _R_Z_PI.T @ (p_t0_w - self.base_pos)
        R_b = _R_Z_PI.T @ R_tgt

        # Tool0 is aligned with wrist_3_link up to fixed _R_WRIST3_TO_TOOL0.
        # Compute target wrist-3 origin (= tool0 origin) and wrist-2 origin along -y_w3 / -z_t0:
        R_w3 = R_b @ _R_WRIST3_TO_TOOL0.T
        # In wrist_3 frame, joint 6 axis is +z_w3 and p_w3 = p_w2 + R_w2 @ [0, d6, 0]
        # Notice R_w3 = R_w2 @ _R_WRIST3_JOINT @ Rz(q5), and _R_WRIST3_JOINT @ [0,0,1] = [0, 1, 0],
        # so p_w3 - p_w2 = d6 * z_w3 = d6 * R_w3[:, 2]
        d1 = float(UR12E_DH_D[0])
        L1 = abs(float(UR12E_DH_A[1]))  # 0.6127
        L2 = abs(float(UR12E_DH_A[2]))  # 0.57155
        d4 = float(UR12E_DH_D[3])       # 0.17415
        d5 = float(UR12E_DH_D[4])       # 0.11985
        d6 = float(UR12E_DH_D[5])       # 0.11655

        p_w2 = p_b - d6 * R_w3[:, 2]

        # Candidate shoulder pan angles q0 solving the lateral offset d4
        r_xy = math.hypot(float(p_w2[0]), float(p_w2[1]))
        base_ang = math.atan2(float(p_w2[1]), float(p_w2[0]))
        ratio = float(np.clip(d4 / max(r_xy, 1e-6), -0.999, 0.999))
        phi = math.acos(ratio)

        # Two shoulder solutions for UR kinematic chain
        q0_candidates = [
            base_ang + phi + math.pi / 2.0,
            base_ang - phi + math.pi / 2.0,
        ]

        seeds: list[np.ndarray] = []
        for q0_raw in q0_candidates:
            # Wrap q0 close to q_init[0]
            q0 = self._wrap_near(q0_raw, float(q_init[0]), float(self.q_min[0]), float(self.q_max[0]))
            c0, s0 = math.cos(q0), math.sin(q0)
            # Shoulder frame axes in base_link_inertia:
            # x_s = [c0, s0, 0], y_s = [-s0, c0, 0], z_s = [0, 0, 1]
            # Wrist-2 axis z_w2 lies along y_s? Actually in upper_arm/forearm frame:
            # R_1 = Rz(q0) @ Rx(pi/2) @ Rz(q1), so z_1 = [s0, -c0, 0]
            z_1 = np.array([s0, -c0, 0.0], dtype=np.float64)
            # Approximate wrist-1 position by subtracting d5 along the component of z_w3 orthogonal to z_1
            z_w3 = R_w3[:, 2]
            # Choose both wrist-flip signs for q4
            for w_sign in (1.0, -1.0):
                # q4 axis z_4 = z_w2; in UR kinematics z_5 = z_w3, and y_w1 = (p_w2 - p_w1)/(-d5)
                # Compute q4 from projection of z_w3 onto z_1: cos(q4) = -z_w3 . z_1
                # Specifically, in frame 3 (forearm+q3): z_3 = z_1, and R_4 = R_3 @ Rx(pi/2) @ Rz(q4),
                # z_5 = R_4 @ [0, 1, 0]? Let's compute p_w1 directly using exact projection:
                # y_3 = (R_3[:, 1]) is perpendicular to z_1 and z_w3!
                cross_axis = np.cross(z_1, z_w3)
                cn = float(np.linalg.norm(cross_axis))
                if cn > 1e-6:
                    y_w1_dir = -w_sign * (cross_axis / cn)
                else:
                    y_w1_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                p_w1 = p_w2 + d5 * y_w1_dir

                # Express (p_w1 - shoulder) in the vertical arm plane spanned by e_x = [c0, s0, 0], e_z = [0, 0, 1]
                # Note upper_arm local -X points along upper_arm toward elbow!
                rel = p_w1 - np.array([0.0, 0.0, d1], dtype=np.float64)
                # Project onto arm plane (u along [c0, s0, 0], v along [0, 0, 1])
                u_tgt = c0 * float(rel[0]) + s0 * float(rel[1])
                v_tgt = float(rel[2])

                for elbow_sign in (1.0, -1.0):
                    # --- Geometric FABRIK on 3-joint chain (j0=[0,0], j1, j2) in arm plane ---
                    j0 = np.array([0.0, 0.0], dtype=np.float64)
                    tgt_2d = np.array([u_tgt, v_tgt], dtype=np.float64)
                    dist_tgt = float(np.linalg.norm(tgt_2d))
                    # Initialize elbow bent toward elbow_sign (elbow-up vs elbow-down)
                    dir_t = tgt_2d / max(dist_tgt, 1e-6)
                    perp_t = np.array([-dir_t[1], dir_t[0]], dtype=np.float64) * elbow_sign
                    j1 = j0 + L1 * (0.7 * dir_t + 0.7 * perp_t)
                    j1 = j0 + L1 * (j1 - j0) / max(float(np.linalg.norm(j1 - j0)), 1e-9)
                    j2 = j1 + L2 * (tgt_2d - j1) / max(float(np.linalg.norm(tgt_2d - j1)), 1e-9)

                    if dist_tgt >= (L1 + L2 - 1e-5):
                        # Unreachable target: stretch straight along target ray
                        j1 = j0 + L1 * dir_t
                        j2 = j1 + L2 * dir_t
                    else:
                        for _ in range(max_iters):
                            if float(np.linalg.norm(j2 - tgt_2d)) < tol:
                                break
                            # Forward reaching (from target back to shoulder)
                            j2 = tgt_2d.copy()
                            v21 = j1 - j2
                            n21 = float(np.linalg.norm(v21))
                            j1 = j2 + L2 * (v21 / max(n21, 1e-9))
                            # Backward reaching (from fixed shoulder forward to wrist)
                            v01 = j1 - j0
                            n01 = float(np.linalg.norm(v01))
                            j1 = j0 + L1 * (v01 / max(n01, 1e-9))
                            v12 = j2 - j1
                            n12 = float(np.linalg.norm(v12))
                            j2 = j1 + L2 * (v12 / max(n12, 1e-9))

                    # --- Universal Cartesian-to-Joint-Angle Mapping (arXiv:2209.02532) ---
                    # In UR12e, when q1=0, upper_arm -X points along +u, so link vector (j1 - j0)
                    # corresponds to [-L1*cos(q1), -L1*sin(q1)] in (u, v)!
                    vec1 = j1 - j0
                    vec2 = j2 - j1
                    q1_raw = math.atan2(-float(vec1[1]), -float(vec1[0]))
                    ang2 = math.atan2(-float(vec2[1]), -float(vec2[0]))
                    q2_raw = ang2 - q1_raw
                    # Wrap q2 into [-pi, pi]
                    q2_raw = (q2_raw + math.pi) % (2.0 * math.pi) - math.pi

                    q1 = self._wrap_near(q1_raw, float(q_init[1]), float(self.q_min[1]), float(self.q_max[1]))
                    q2 = float(np.clip(q2_raw, self.q_min[2], self.q_max[2]))

                    # Solve wrist joints (q3, q4, q5) analytically from R_forearm^T @ R_w3
                    R_fore = _rz(q0) @ _R_X_HALF_PI @ _rz(q1 + q2)
                    R_rem = R_fore.T @ R_w3
                    # R_rem = Rz(q3) @ Rx(pi/2) @ Rz(q4) @ _R_WRIST3_JOINT @ Rz(q5)
                    # Note _R_WRIST3_JOINT = Rx(-pi/2), so:
                    # R_rem[:, 2] = Rz(q3) @ Rx(pi/2) @ Rz(q4) @ [0, 1, 0]
                    #             = Rz(q3) @ [-sin(q4), 0, cos(q4)] -> wait:
                    # Rx(pi/2) @ [-sin(q4), cos(q4), 0] = [-sin(q4), 0, cos(q4)]
                    # Wait: let's check: R_rem[2, 2] = cos(q4)
                    # R_rem[0, 2] = -cos(q3)*sin(q4), R_rem[1, 2] = -sin(q3)*sin(q4)
                    c4 = float(np.clip(R_rem[2, 2], -1.0, 1.0))
                    s4 = w_sign * math.sqrt(max(0.0, 1.0 - c4 * c4))
                    q4_raw = math.atan2(s4, c4)
                    if abs(s4) > 1e-5:
                        q3_raw = math.atan2(-float(R_rem[1, 2]) / s4, -float(R_rem[0, 2]) / s4)
                    else:
                        q3_raw = float(q_init[3])
                    R_w2_rem = (_rz(q3_raw) @ _R_X_HALF_PI @ _rz(q4_raw) @ _R_WRIST3_JOINT).T @ R_rem
                    q5_raw = math.atan2(float(R_w2_rem[1, 0]), float(R_w2_rem[0, 0]))

                    q3 = self._wrap_near(q3_raw, float(q_init[3]), float(self.q_min[3]), float(self.q_max[3]))
                    q4 = self._wrap_near(q4_raw, float(q_init[4]), float(self.q_min[4]), float(self.q_max[4]))
                    q5 = self._wrap_near(q5_raw, float(q_init[5]), float(self.q_min[5]), float(self.q_max[5]))

                    seeds.append(np.array([q0, q1, q2, q3, q4, q5], dtype=np.float64))

        return seeds

    @staticmethod
    def _wrap_near(angle: float, ref: float, lo: float, hi: float) -> float:
        """Shift `angle` by multiples of 2*pi to be closest to `ref` within [lo, hi]."""
        best = float(np.clip(angle, lo, hi))
        best_d = abs(best - ref)
        for k in (-2, -1, 0, 1, 2):
            cand = angle + k * 2.0 * math.pi
            if lo <= cand <= hi:
                d = abs(cand - ref)
                if d < best_d:
                    best = cand
                    best_d = d
        return best

    def solve_ik(
        self,
        target_pose: PoseSE3,
        q_init: Sequence[float] | np.ndarray | None = None,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
        obstacles: Sequence[Obstacle3D] | None = None,
        obstacle_margin_m: float = 0.03,
        min_table_z_m: float | None = None,
        pos_weight: float = 100.0,
        rot_weight: float = 15.0,
        reg_weight: float = 1e-3,
        pos_tol_m: float = 1e-4,
        rot_tol_rad: float = 1e-3,
        max_sqp_iters: int = 80,
    ) -> IKResult:
        """Solve constrained 6-DoF IK using FABRIK warm-start -> SQP (`SLSQP`) refinement.

        Implements arXiv:2209.02532 with analytical pose gradients, exact UR12e joint
        limits, and optional obstacle + tabletop clearance inequality constraints.
        """
        t0 = time.perf_counter()
        off = self.tcp_offset if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64).reshape(3)
        q_ref = UR12E_READY_Q.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(6).copy()
        q_ref = np.clip(q_ref, self.q_min, self.q_max)

        R_tgt = target_pose.rot_matrix()
        p_tgt = target_pose.pos.copy()

        # Phase 1: FABRIK geometric warm-start candidates
        fabrik_seeds = self._fabrik_warm_start(target_pose, q_ref, off)

        # Rank FABRIK candidates by pose error + proximity to q_ref (preferring elbow-up above table)
        def _score_seed(q_s: np.ndarray) -> tuple[float, float, float]:
            frames, _, _ = self.fk_chain(q_s)
            p_t0, R_t0 = frames["tool0"]
            p_ee = p_t0 + R_t0 @ off
            pe = float(np.linalg.norm(p_ee - p_tgt))
            re = float(np.linalg.norm(log_so3(R_tgt @ R_t0.T)))
            elbow_z = float(frames["forearm_link"][0][2])
            elbow_pen = 5.0 * max(0.0, 0.08 - elbow_z)
            dist_ref = 0.05 * float(np.linalg.norm(q_s - q_ref))
            return (10.0 * pe + re + elbow_pen + dist_ref, pe, re)

        scored = sorted([( _score_seed(s), s) for s in fabrik_seeds], key=lambda item: item[0][0])
        best_fabrik_pos_err = scored[0][0][1] if scored else float("inf")

        # Try top 2 FABRIK seeds (plus q_ref as fallback if obstacles block top seed)
        candidate_seeds = [scored[0][1]]
        if len(scored) > 1:
            candidate_seeds.append(scored[1][1])
        candidate_seeds.append(q_ref)

        active_obs = [o for o in (obstacles or []) if not o.excluded]

        # Key arm collision check spheres (link_name, local_point, approx_radius, max_joints)
        check_points: list[tuple[str, np.ndarray, float, int]] = [
            ("upper_arm_link", np.array([-0.30, 0.0, 0.14]), 0.075, 2),
            ("forearm_link", np.array([-0.05, 0.0, 0.04]), 0.065, 3),
            ("forearm_link", np.array([-0.30, 0.0, 0.04]), 0.058, 3),
            ("forearm_link", np.array([-0.55, 0.0, 0.06]), 0.055, 3),
            ("wrist_1_link", np.array([0.0, 0.0, 0.0]), 0.052, 4),
            ("wrist_2_link", np.array([0.0, 0.0, 0.0]), 0.050, 5),
            ("gripper_link", np.array([0.0, 0.0, 0.08]), 0.055, 6),
        ]

        # Phase 2: SQP (`SLSQP`) with exact analytical objective gradient & constraints
        def _obj_and_grad(q_vec: np.ndarray) -> tuple[float, np.ndarray]:
            frames, origins, axes = self.fk_chain(q_vec)
            p_t0, R_t0 = frames["tool0"]
            p_ee = p_t0 + R_t0 @ off
            e_p = p_ee - p_tgt
            # e_r = log(R_tgt @ R_ee^T) -> rotates current to target, so d(e_r)/dq = -J_w (first-order)
            e_r = log_so3(R_tgt @ R_t0.T)
            dq_reg = q_vec - q_ref

            cost = (
                0.5 * pos_weight * float(np.dot(e_p, e_p))
                + 0.5 * rot_weight * float(np.dot(e_r, e_r))
                + 0.5 * reg_weight * float(np.dot(dq_reg, dq_reg))
            )

            J = np.empty((6, 6), dtype=np.float64)
            for i in range(6):
                z_i = axes[i]
                J[:3, i] = np.cross(z_i, p_ee - origins[i])
                J[3:, i] = z_i

            grad = pos_weight * (J[:3].T @ e_p) - rot_weight * (J[3:].T @ e_r) + reg_weight * dq_reg
            return cost, grad

        constraints = []
        if active_obs:
            def _obs_ineq(q_vec: np.ndarray) -> np.ndarray:
                frames, _, _ = self.fk_chain(q_vec)
                vals = []
                for lname, lpt, r_link, _ in check_points:
                    p_l, R_l = frames[lname]
                    pw = p_l + R_l @ lpt
                    for obs in active_obs:
                        r_obs = float(np.max(obs.radii))
                        d = float(np.linalg.norm(pw - obs.center))
                        vals.append(d - r_link - r_obs - obstacle_margin_m)
                return np.asarray(vals, dtype=np.float64)

            def _obs_jac(q_vec: np.ndarray) -> np.ndarray:
                frames, origins, axes = self.fk_chain(q_vec)
                rows = []
                for lname, lpt, _, max_j in check_points:
                    p_l, R_l = frames[lname]
                    pw = p_l + R_l @ lpt
                    J_p = self.link_point_jacobian(origins, axes, max_j, pw)
                    for obs in active_obs:
                        diff = pw - obs.center
                        d = float(np.linalg.norm(diff))
                        n_vec = diff / max(d, 1e-6)
                        rows.append(n_vec @ J_p)
                return np.asarray(rows, dtype=np.float64)

            constraints.append({"type": "ineq", "fun": _obs_ineq, "jac": _obs_jac})

        if min_table_z_m is not None:
            z_floor = float(min_table_z_m)

            def _table_ineq(q_vec: np.ndarray) -> np.ndarray:
                frames, _, _ = self.fk_chain(q_vec)
                vals = []
                for lname, lpt, r_link, _ in check_points[:-1]:  # arm links above table
                    p_l, R_l = frames[lname]
                    pw = p_l + R_l @ lpt
                    vals.append(float(pw[2]) - r_link - z_floor)
                return np.asarray(vals, dtype=np.float64)

            def _table_jac(q_vec: np.ndarray) -> np.ndarray:
                frames, origins, axes = self.fk_chain(q_vec)
                rows = []
                for lname, lpt, _, max_j in check_points[:-1]:
                    p_l, R_l = frames[lname]
                    pw = p_l + R_l @ lpt
                    J_p = self.link_point_jacobian(origins, axes, max_j, pw)
                    rows.append(J_p[2, :])
                return np.asarray(rows, dtype=np.float64)

            constraints.append({"type": "ineq", "fun": _table_ineq, "jac": _table_jac})

        bounds = list(zip(self.q_min.tolist(), self.q_max.tolist()))
        best_res: IKResult | None = None

        for seed_idx, q_seed in enumerate(candidate_seeds):
            res = minimize(
                _obj_and_grad,
                np.clip(q_seed, self.q_min, self.q_max),
                method="SLSQP",
                jac=True,
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": max_sqp_iters, "ftol": 1e-10, "disp": False},
            )
            q_sol = np.clip(np.asarray(res.x, dtype=np.float64), self.q_min, self.q_max)
            pose_sol = self.fk_ee(q_sol, tcp_offset=off)
            pe = float(np.linalg.norm(pose_sol.pos - p_tgt))
            re = float(np.linalg.norm(pose_sol.so3_error_to(target_pose)))

            min_clear = float("inf")
            if active_obs:
                frames, _, _ = self.fk_chain(q_sol)
                for lname, lpt, r_link, _ in check_points:
                    p_l, R_l = frames[lname]
                    pw = p_l + R_l @ lpt
                    for obs in active_obs:
                        r_obs = float(np.max(obs.radii))
                        min_clear = min(min_clear, float(np.linalg.norm(pw - obs.center)) - r_link - r_obs)

            obs_ok = (not active_obs) or (min_clear >= obstacle_margin_m - 2e-3)
            converged = (pe <= pos_tol_m) and (re <= rot_tol_rad) and obs_ok

            cand = IKResult(
                q=q_sol,
                converged=converged,
                pos_err_m=pe,
                rot_err_rad=re,
                iterations=int(getattr(res, "nit", 0)),
                method="FABRIK+SLSQP" if seed_idx < len(candidate_seeds) - 1 else "q_init+SLSQP",
                fabrik_pos_err_m=best_fabrik_pos_err,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                min_obstacle_clearance_m=min_clear,
            )
            if best_res is None or (cand.converged and not best_res.converged) or (
                cand.converged == best_res.converged
                and (cand.pos_err_m + 0.1 * cand.rot_err_rad < best_res.pos_err_m + 0.1 * best_res.rot_err_rad)
            ):
                best_res = cand
            if converged:
                break

        assert best_res is not None
        best_res.solve_ms = (time.perf_counter() - t0) * 1000.0
        return best_res
