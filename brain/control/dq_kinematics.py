"""Unit dual-quaternion UR12e kinematics and analytic-seeded constrained IK."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from brain.types import (
    ARM_JOINT_NAMES,
    TCP_OFFSET_IN_TOOL0,
    PoseSE3,
    quat_xyzw_to_rot,
)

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
# Acceleration used to train the existing viability models (rad/s²).
UR12E_Q_DDOT_MAX = np.array([6.0, 6.0, 8.0, 10.0, 10.0, 10.0], dtype=np.float64)
UR12E_TAU_MAX = np.array([330.0, 330.0, 150.0, 54.0, 54.0, 54.0], dtype=np.float64)
UR12E_READY_Q = np.array([0.0, -1.25, 1.65, -1.97, -1.5708, 0.0], dtype=np.float64)

# Reality Check tabletop cell calibration (cell.json, embodiment.py, SAFETY.md).
CELL_BASE_POS = (0.0, 0.0, 0.187)
CELL_HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
CELL_TOOL_MOUNT_YAW = 7 * math.pi / 8
CELL_BRACKET_SPACER = 0.0244
CELL_GRIPPER_BASE_Z = CELL_BRACKET_SPACER + 0.007  # gripper model's base_mount offset
CELL_TCP_OFFSET = (0.0, 0.0, CELL_GRIPPER_BASE_Z + 0.100)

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


def dq_from_pos_quat_xyzw(
    pos: Sequence[float] | np.ndarray, quat_xyzw: Sequence[float] | np.ndarray
) -> np.ndarray:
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
    real = np.array([ct * ca, ct * sa, st * sa, st * ca])
    translation = np.array([0.0, a * (ct * ct - st * st), a * (2 * ct * st), d])
    return np.concatenate((real, 0.5 * _q_mul(translation, real)))


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


_R_Z_PI = np.diag([-1.0, -1.0, 1.0])
_LINK_FROM_DH = np.array([_rx(-alpha) for alpha in UR12E_DH_ALPHA])
_R_FLANGE_IN_TOOL0 = np.eye(3)[:, [2, 0, 1]]
_WRIST_IMAGE_Y = np.array([0.0, 0.92388, 0.38268])
_WRIST_IMAGE_Y /= np.linalg.norm(_WRIST_IMAGE_Y)
_WRIST_IMAGE_X = np.array([-1.0, 0.0, 0.0])
_R_WRIST_CAMERA_IN_MOUNT = np.column_stack(
    (_WRIST_IMAGE_X, _WRIST_IMAGE_Y, np.cross(_WRIST_IMAGE_X, _WRIST_IMAGE_Y))
)


@dataclass
class IKResult:
    q: np.ndarray
    converged: bool
    pos_err_m: float
    rot_err_rad: float
    iterations: int
    method: str
    seed_pos_err_m: float
    solve_ms: float


class UR12eDQKinematics:
    """UR12e kinematics with the base origin and TCP fixed by the cell calibration."""

    def __init__(
        self,
        base_pos: Sequence[float] = tuple(UR12E_BASE_POS),
        tcp_offset: Sequence[float] = TCP_OFFSET_IN_TOOL0,
        q_min: Sequence[float] | None = None,
        q_max: Sequence[float] | None = None,
        *,
        tcp_yaw: float = 0.0,
    ) -> None:
        self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3)
        self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64).reshape(3)
        self.q_min = np.asarray(UR12E_Q_MIN if q_min is None else q_min, dtype=np.float64)
        self.q_max = np.asarray(UR12E_Q_MAX if q_max is None else q_max, dtype=np.float64)
        self.joint_names = ARM_JOINT_NAMES
        self.tcp_yaw = tcp_yaw
        self._dq_base = dq_from_pos_quat_xyzw(self.base_pos, [0.0, 0.0, 1.0, 0.0])
        self._tcp_quat = Rotation.from_rotvec([0.0, 0.0, tcp_yaw]).as_quat()
        self._chain_sample: tuple[tuple[float, ...], list[np.ndarray]] | None = None

    @classmethod
    def official_cell(cls, base_pos: Sequence[float] = CELL_BASE_POS) -> UR12eDQKinematics:
        """Official palm site. Use a zero base origin for base-frame coordinates."""
        from brain.control.engine_limits import engine_limits

        limits = engine_limits()
        return cls(
            base_pos,
            CELL_TCP_OFFSET,
            limits.joint_min,
            limits.joint_max,
            tcp_yaw=CELL_TOOL_MOUNT_YAW - math.pi / 2,
        )

    def _chain_dq(self, q: Sequence[float] | np.ndarray) -> list[np.ndarray]:
        sample = tuple(q)
        cached = self._chain_sample
        if cached is not None and cached[0] == sample:
            return cached[1]
        chain = [self._dq_base]
        for angle, d, a, alpha in zip(sample, UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA, strict=True):
            chain.append(dq_mul(chain[-1], dq_from_dh(angle, d, a, alpha)))
        self._chain_sample = sample, chain
        return chain

    def _tcp_dq(self, offset: Sequence[float]) -> np.ndarray:
        return dq_from_pos_quat_xyzw(offset, self._tcp_quat)

    def _fast_chain(self, q: Sequence[float] | np.ndarray):
        """Matrix forward pass returning tool0 pose, joint origins and joint axes."""
        sample = np.asarray(q, dtype=np.float64)
        transform = np.array(
            [
                [-1.0, 0.0, 0.0, self.base_pos[0]],
                [0.0, -1.0, 0.0, self.base_pos[1]],
                [0.0, 0.0, 1.0, self.base_pos[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        origins = np.empty((6, 3))
        axes = np.empty((6, 3))
        for joint, (angle, d, a, alpha) in enumerate(
            zip(sample, UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA, strict=True)
        ):
            ct, st = math.cos(angle), math.sin(angle)
            ca, sa = math.cos(alpha), math.sin(alpha)
            local = np.array(
                [
                    [ct, -st * ca, st * sa, a * ct],
                    [st, ct * ca, -ct * sa, a * st],
                    [0.0, sa, ca, d],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            transform = transform @ local
            rotation = transform[:3, :3]
            origins[joint] = transform[:3, 3] - a * rotation[:, 0]
            axes[joint] = (rotation @ _rx(-alpha))[:, 2]
        return transform[:3, 3], transform[:3, :3], origins, axes

    def fk_dq(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute tool0, or the calibrated TCP with the supplied translation."""
        dq = self._chain_dq(q)[-1]
        if tcp_offset is not None:
            dq = dq_mul(dq, self._tcp_dq(tcp_offset))
        return dq_normalize(dq)

    def fk_tool0(self, q: Sequence[float] | np.ndarray) -> PoseSE3:
        return dq_to_pose(self.fk_dq(q))

    def fk_ee(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> PoseSE3:
        off = self.tcp_offset if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64)
        point, rotation, _origins, _axes = self._fast_chain(q)
        pose_rotation = rotation @ _rz(self.tcp_yaw)
        return PoseSE3.from_pos_rot(point + rotation @ off, pose_rotation)

    def official_tool_frames(self, q: Sequence[float] | np.ndarray) -> dict[str, PoseSE3]:
        """Calibrated rigid frames. The wrist camera uses MuJoCo/GL optical axes."""
        tool = self.fk_tool0(q)
        rotation = tool.rot_matrix()
        mount = rotation @ _rz(CELL_TOOL_MOUNT_YAW)
        return {
            "flange": PoseSE3.from_pos_rot(tool.pos, rotation @ _R_FLANGE_IN_TOOL0),
            "tool_mount": PoseSE3.from_pos_rot(tool.pos, mount),
            "gripper/base_mount": PoseSE3.from_pos_rot(
                tool.pos + mount @ [0.0, 0.0, CELL_GRIPPER_BASE_Z], mount
            ),
            "wrist_mount_puck_collision": PoseSE3.from_pos_rot(tool.pos + mount @ [0.0, 0.0, 0.0058], mount),
            "wrist_camera_collision": PoseSE3.from_pos_rot(
                tool.pos
                + mount
                @ (
                    np.array([0.00027, 0.12209, 0.04292 - 0.0064])
                    + np.array([0.0, -0.38268, 0.92388]) * 0.01535
                ),
                mount @ _rx(math.pi / 8),
            ),
            "wrist": PoseSE3.from_pos_rot(
                tool.pos + mount @ [0.0140, 0.1103, 0.0649], mount @ _R_WRIST_CAMERA_IN_MOUNT
            ),
        }

    def _link_frames(
        self,
        chain: list[np.ndarray],
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        frames = {"base_link_inertia": (self.base_pos, _R_Z_PI)}
        origins = np.empty((6, 3))
        axes = np.empty((6, 3))
        for i, name in enumerate(COLLISION_LINK_NAMES[1:7]):
            p, quat = dq_to_pos_quat_xyzw(chain[i + 1])
            rotation = quat_xyzw_to_rot(quat)
            origins[i] = p - UR12E_DH_A[i] * rotation[:, 0]
            link_rotation = rotation @ _LINK_FROM_DH[i]
            axes[i] = link_rotation[:, 2]
            frames[name] = (origins[i], link_rotation)
        p, R = frames["wrist_3_link"]
        frames["tool0"] = (p, R)
        # Keep the link frame used to fit the existing Bernstein SDF assets.
        frames["gripper_link"] = (p + 0.0225 * R[:, 2], R @ _rz(math.pi / 2))
        return frames, origins, axes

    def fk_chain(
        self,
        q: Sequence[float] | np.ndarray,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        """URDF link poses, the six joint origins, and their world-frame axes."""
        return self._link_frames(self._chain_dq(q))

    def jacobian(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """World-frame geometric Jacobian mapping joint rates to [TCP linear, angular]."""
        off = self.tcp_offset if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64)
        point, rotation, origins, axes = self._fast_chain(q)
        return np.vstack((self.link_point_jacobian(origins, axes, 6, point + rotation @ off), axes.T))

    def link_point_jacobian(
        self,
        joint_origins: np.ndarray,
        joint_axes: np.ndarray,
        max_joint_count: int,
        point_world: np.ndarray,
    ) -> np.ndarray:
        """Linear velocity Jacobian for a point attached downstream of the given joints."""
        J = np.zeros((3, 6))
        J[:, :max_joint_count] = np.cross(
            joint_axes[:max_joint_count], point_world - joint_origins[:max_joint_count]
        ).T
        return J

    def pose_and_jacobians(
        self,
        q: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        """TCP dual quaternion and its differential data from a single forward pass."""
        chain = self._chain_dq(q)
        x = dq_normalize(dq_mul(chain[-1], self._tcp_dq(self.tcp_offset)))
        frames, origins, axes = self._link_frames(chain)
        p, R = frames["tool0"]
        J = np.vstack((self.link_point_jacobian(origins, axes, 6, p + R @ self.tcp_offset), axes.T))
        return x, J, frames, origins, axes

    @staticmethod
    def twist_to_dq_rate(x: np.ndarray, twist: np.ndarray) -> np.ndarray:
        """Differentiate x = r + ε p r/2 under world-frame [point velocity, angular velocity]."""
        r, d = x[:4], x[4:]
        v, w = twist[:3], twist[3:]
        r_dot = 0.5 * _q_mul(np.r_[0.0, w], r)
        p = 2 * _q_mul(d, _q_conj(r))
        return np.concatenate((r_dot, 0.5 * (_q_mul(np.r_[0.0, v], r) + _q_mul(p, r_dot))))

    def dq_jacobian(
        self,
        q: Sequence[float] | np.ndarray,
        tcp_offset: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Analytic pose derivative, on the local quaternion sheet returned by FK."""
        x = self.fk_dq(q, tcp_offset)
        J = self.jacobian(q, np.zeros(3) if tcp_offset is None else tcp_offset)
        return np.column_stack([self.twist_to_dq_rate(x, twist) for twist in J.T])

    @staticmethod
    def _nearest_turn(
        angles: np.ndarray, reference: np.ndarray, lo: np.ndarray, hi: np.ndarray
    ) -> np.ndarray:
        turns = 2 * math.pi
        nearest = angles + turns * np.round((reference - angles) / turns)
        choices = nearest + turns * np.arange(-1, 2)[:, None]
        bounded = np.clip(choices, lo, hi)
        error = np.abs(choices - bounded)
        indices = np.lexsort((np.abs(reference - bounded), error), axis=0)[0]
        return bounded[indices, np.arange(6)]

    def _analytic_seeds(
        self,
        p: np.ndarray,
        R: np.ndarray,
        q_ref: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> list[np.ndarray]:
        """UR shoulder/wrist branches and a closed-form two-link elbow solve.

        Clamping inverse-trig domains projects unreachable geometry onto the
        nearest endpoint for the initializer. At wrist lock the free pitch
        starts at the current arm-plane pitch.
        """
        d1, _, _, d4, d5, d6 = UR12E_DH_D
        l1, l2 = -UR12E_DH_A[1:3]
        p = _R_Z_PI.T @ (p - self.base_pos)
        R = _R_Z_PI.T @ R
        wrist = p - d6 * R[:, 2]
        azimuth = math.atan2(wrist[1], wrist[0])
        spread = math.acos(min(1.0, d4 / max(d4, np.linalg.norm(wrist[:2]))))
        seeds = []
        for q0 in (azimuth + math.pi / 2 + spread, azimuth + math.pi / 2 - spread):
            radial = np.array([math.cos(q0), math.sin(q0), 0.0])
            normal = np.array([radial[1], -radial[0], 0.0])
            cross = np.cross(normal, R[:, 2])
            sine = np.linalg.norm(cross)
            for sign in (1, -1):
                if sine <= np.sqrt(np.finfo(float).eps):
                    pitch = q_ref[1:4].sum()
                else:
                    y3 = -sign * cross / sine
                    pitch = math.atan2(-radial @ y3, y3[2])
                q4 = math.atan2(sign * sine, normal @ R[:, 2])
                arm_plane = _rz(q0) @ _rx(math.pi / 2) @ _rz(pitch)
                shoulder_to_wrist = wrist + d5 * arm_plane[:, 1] - [0.0, 0.0, d1]
                u, z = -radial @ shoulder_to_wrist, -shoulder_to_wrist[2]
                cosine = (u * u + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
                elbow = math.acos(np.clip(cosine, -1.0, 1.0))
                residual = (arm_plane @ _rx(math.pi / 2) @ _rz(q4) @ _rx(-math.pi / 2)).T @ R
                q5 = math.atan2(residual[1, 0], residual[0, 0])
                for q2 in (elbow, -elbow):
                    q1 = math.atan2(z, u) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
                    q = np.array([q0, q1, q2, pitch - q1 - q2, q4, q5])
                    seeds.append(self._nearest_turn(q, q_ref, lo, hi))
        return seeds

    def solve_goal_configuration(
        self,
        T_goal: PoseSE3 | np.ndarray,
        q_current: Sequence[float] | np.ndarray,
        *,
        pos_tol_m: float = 1e-6,
        rot_tol_rad: float = 1e-6,
        max_sqp_iters: int = 80,
    ) -> IKResult:
        """Find a joint-bounded TCP goal and rank accurate branches by squared joint travel time."""
        goal = T_goal if isinstance(T_goal, PoseSE3) else PoseSE3.from_matrix(T_goal)
        q_current = np.asarray(q_current, dtype=float).reshape(6)
        if not np.isfinite(q_current).all() or not np.isfinite(goal.pos).all():
            raise ValueError("IK requires finite joint and goal coordinates")
        start = time.perf_counter()
        target_R = goal.rot_matrix()
        tool_R = target_R @ _rz(-self.tcp_yaw)
        seeds = self._analytic_seeds(
            goal.pos - tool_R @ self.tcp_offset, tool_R, q_current, self.q_min, self.q_max
        )
        bounds = list(zip(self.q_min, self.q_max, strict=True))
        length = np.abs(UR12E_DH_A).sum() + UR12E_DH_D.sum() + np.linalg.norm(self.tcp_offset)

        def errors(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            x, J, _, _, _ = self.pose_and_jacobians(q)
            pos, quat = dq_to_pos_quat_xyzw(x)
            e_p = pos - goal.pos
            e_r = (Rotation.from_quat(quat) * Rotation.from_matrix(target_R.T)).as_rotvec()
            return e_p, e_r, J

        def pose_cost(q: np.ndarray) -> tuple[float, np.ndarray]:
            e_p, e_r, J = errors(q)
            return (
                0.5 * ((e_p @ e_p) / length**2 + e_r @ e_r),
                J[:3].T @ e_p / length**2 + J[3:].T @ e_r,
            )

        candidates = []
        for seed in seeds:
            solution = minimize(
                pose_cost,
                seed,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                options={"ftol": np.finfo(float).eps, "maxiter": max_sqp_iters},
            )
            e_p, e_r, _ = errors(solution.x)
            pe, re = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            accurate = pe <= pos_tol_m and re <= rot_tol_rad
            travel_time = np.linalg.norm((solution.x - q_current) / UR12E_Q_DOT_MAX)
            key = (not accurate, travel_time if accurate else np.hypot(pe / length, re))
            candidates.append((key, solution, pe, re, float(np.linalg.norm(errors(seed)[0]))))

        key, best, pe, re, seed_err = min(candidates, key=lambda candidate: candidate[0])
        return IKResult(
            best.x,
            not key[0],
            pe,
            re,
            best.nit,
            "analytic UR + SLSQP",
            seed_err,
            (time.perf_counter() - start) * 1000,
        )
