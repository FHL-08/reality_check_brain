"""Real-Time Viability-Preserving Passive Controller (VPP-TC & VPP-VC).

Implements Zhang et al. (arXiv:2510.03367, "Viability-Preserving Passive Torque Control")
for our 6-DoF UR12e + Robotiq 2F-140 manipulator, supporting BOTH:
1. Torque Mode (`mode="torque"`, VPP-TC, Eq. 16):
   Uses exact UR12e rigid-body dynamics `M(q), C(q, q_dot) q_dot + G(q)` from PyBullet,
   Kronander & Billard (2015) anisotropic passive DS damping `D(x) = V Lambda V^T`,
   damped pseudoinverse `J_hat(q)`, and fast OSQP/Clarabel QP enforcement of
   `V_jnt` (Eq. 15), `V_sca` (Eq. 7), and `V_eca` (Eq. 11).
2. Acceleration / Velocity Mode (`mode="velocity"`, VPP-VC):
   Enforces the exact same `V_jnt`, `V_sca`, and `V_eca` linear constraints directly on
   joint acceleration `q_ddot` with anisotropic passive DS tracking and jerk regularization,
   integrating smooth jerk-limited `(q_dot_cmd, q_cmd)` for UR12e `speedj` / PyBullet
   velocity-position servoing at >= 200 Hz.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import sparse

try:
    import pybullet as p
except ImportError:  # Optional inside Isaac Sim 6.2 PhysX containers (VPP-VC needs zero PyBullet)
    p = None  # type: ignore[assignment]

from brain.control.dq_kinematics import (
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    UR12E_TAU_MAX,
    UR12eDQKinematics,
)
from brain.control.precision_seating import (
    PrecisionSeatingConfig,
    PrecisionSeatingController,
    SeatingTelemetry,
)
from brain.control.viability_models import (
    DEFAULT_SCA_MODEL_PATH,
    DEFAULT_SDF_MODEL_PATH,
    JointViabilityModel,
    SelfCollisionViabilityModel,
    WholeBodyBernsteinSDF,
)
from brain.types import (
    ARM_JOINT_NAMES,
    ROBOTIQ_2F140_MIMIC,
    TCP_OFFSET_IN_TOOL0,
    Obstacle3D,
    RobotState,
    SafetyStatus,
    SymmetryType,
    TwistCommand,
)

try:
    import osqp

    HAS_OSQP = True
except ImportError:  # pragma: no cover
    osqp = None
    HAS_OSQP = False

try:
    import clarabel

    HAS_CLARABEL = True
except ImportError:  # pragma: no cover
    clarabel = None
    HAS_CLARABEL = False

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_URDF_PATH = REPO_ROOT / "assets" / "robot" / "ur12e_2f140_wristcam.urdf"


class UR12eDynamics:
    """Exact UR12e + WristCam + 2F-140 rigid-body dynamics `M(q)` and `C(q, q_dot)q_dot + G(q)`.

    Uses a private headless `pybullet.DIRECT` physics client so manipulator inertia,
    Coriolis, and gravity torques match the URDF identically without interfering with
    any external simulation server.
    """

    def __init__(self, urdf_path: str | Path = DEFAULT_URDF_PATH) -> None:
        if p is None:
            raise RuntimeError("PyBullet is not installed; UR12eDynamics requires PyBullet or an injected dynamics model.")
        self.urdf_path = Path(urdf_path)
        self.cid = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.cid)
        self.rid = p.loadURDF(
            str(self.urdf_path),
            basePosition=[-0.58, 0.0, 0.0],
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=True,
            physicsClientId=self.cid,
        )

        # Build mapping from PyBullet movable-DoF index (0..n_dof-1) to URDF joint names
        self.movable_joints: list[tuple[int, str]] = []
        self.arm_dof_indices: list[int] = []
        self.gripper_dof_mimic: list[tuple[int, float]] = []
        arm_name_to_dof: dict[str, int] = {}

        for j in range(p.getNumJoints(self.rid, physicsClientId=self.cid)):
            info = p.getJointInfo(self.rid, j, physicsClientId=self.cid)
            jname = info[1].decode("utf-8")
            jtype = info[2]
            if jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                dof_idx = len(self.movable_joints)
                self.movable_joints.append((j, jname))
                if jname in ARM_JOINT_NAMES:
                    arm_name_to_dof[jname] = dof_idx
                elif jname in ROBOTIQ_2F140_MIMIC:
                    self.gripper_dof_mimic.append((dof_idx, ROBOTIQ_2F140_MIMIC[jname]))

        self.n_dof = len(self.movable_joints)
        self.arm_dof_indices = [arm_name_to_dof[n] for n in ARM_JOINT_NAMES]
        self._zero_acc = [0.0] * self.n_dof

    def _pack_full(self, q: np.ndarray, q_dot: np.ndarray, gripper_norm: float = 0.0) -> tuple[list[float], list[float]]:
        q_full = [0.0] * self.n_dof
        qd_full = [0.0] * self.n_dof
        for i, dof_idx in enumerate(self.arm_dof_indices):
            q_full[dof_idx] = float(q[i])
            qd_full[dof_idx] = float(q_dot[i])
        g_rad = float(np.clip(gripper_norm, 0.0, 1.0)) * 0.695
        for dof_idx, mult in self.gripper_dof_mimic:
            q_full[dof_idx] = g_rad * mult
        return q_full, qd_full

    def compute(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        gripper_norm: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(M, h, G)` for the 6 arm joints:
        - `M`: `(6, 6)` symmetric positive-definite mass/inertia matrix `M(q)`
        - `h`: `(6,)` Coriolis + centrifugal + gravity torque `C(q, q_dot) q_dot + G(q)`
        - `G`: `(6,)` pure gravity torque `G(q)`
        """
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        qd_arr = np.asarray(q_dot, dtype=np.float64).reshape(6)
        q_full, qd_full = self._pack_full(q_arr, qd_arr, gripper_norm)

        M_full = np.asarray(
            p.calculateMassMatrix(self.rid, q_full, physicsClientId=self.cid),
            dtype=np.float64,
        )
        idx = self.arm_dof_indices
        M = M_full[np.ix_(idx, idx)]
        # Symmetrize and add tiny numerical regularization for guaranteed invertibility
        M = 0.5 * (M + M.T) + 1e-6 * np.eye(6, dtype=np.float64)

        h_full = p.calculateInverseDynamics(
            self.rid, q_full, qd_full, self._zero_acc, physicsClientId=self.cid
        )
        g_full = p.calculateInverseDynamics(
            self.rid, q_full, self._zero_acc, self._zero_acc, physicsClientId=self.cid
        )
        h = np.array([h_full[i] for i in idx], dtype=np.float64)
        G = np.array([g_full[i] for i in idx], dtype=np.float64)
        return M, h, G

    def close(self) -> None:
        if getattr(self, "cid", -1) >= 0:
            if p.isConnected(self.cid):
                p.disconnect(self.cid)
            self.cid = -1

    def __del__(self) -> None:
        self.close()


# =============================================================================
# Passive Anisotropic DS Damping (Kronander & Billard 2015, VPP-TC Eq. 2)
# =============================================================================


def build_anisotropic_damping(
    desired_vel: np.ndarray,
    lambda_parallel: float,
    lambda_orthogonal: float,
) -> np.ndarray:
    """Construct positive-definite anisotropic damping matrix `D(x) = V(x) Lambda V(x)^T`.

    `v_1 = f(x) / ||f(x)||` aligns with the desired DS direction; `v_2, v_3` span its
    orthogonal complement (VPP-TC Assumption 1).
    """
    f = np.asarray(desired_vel, dtype=np.float64).reshape(3)
    norm_f = float(np.linalg.norm(f))
    if norm_f < 1e-6:
        return np.diag([lambda_orthogonal, lambda_orthogonal, lambda_orthogonal]).astype(np.float64)

    v1 = f / norm_f
    # Pick axis least aligned with v1 for numerically rock-solid Gram-Schmidt
    ref = np.zeros(3, dtype=np.float64)
    ref[int(np.argmin(np.abs(v1)))] = 1.0
    v2 = ref - float(np.dot(ref, v1)) * v1
    v2 /= max(float(np.linalg.norm(v2)), 1e-12)
    v3 = np.cross(v1, v2)

    V = np.column_stack([v1, v2, v3])
    Lam = np.diag([float(lambda_parallel), float(lambda_orthogonal), float(lambda_orthogonal)])
    return V @ Lam @ V.T


# =============================================================================
# Fast QP Solver (OSQP primary -> Clarabel fallback)
# =============================================================================


def _solve_qp(
    P: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Solve `min 0.5 x^T P x + q^T x  s.t.  l <= A x <= u` using OSQP (or Clarabel fallback)."""
    P_sym = 0.5 * (P + P.T)
    n = P_sym.shape[0]
    P_sym[np.diag_indices(n)] += 1e-9

    if HAS_OSQP:
        try:
            P_csc = sparse.csc_matrix(np.triu(P_sym))
            A_csc = sparse.csc_matrix(A)
            prob = osqp.OSQP()
            prob.setup(
                P=P_csc,
                q=q,
                A=A_csc,
                l=l,
                u=u,
                verbose=False,
                eps_abs=1e-5,
                eps_rel=1e-5,
                max_iter=200,
                polishing=False,
                adaptive_rho=True,
            )
            res = prob.solve(raise_error=False)
            status = str(res.info.status)
            if res.x is not None and ("solved" in status) and np.all(np.isfinite(res.x)):
                return np.asarray(res.x, dtype=np.float64), "optimal" if status == "solved" else status
        except (ValueError, RuntimeError):
            pass

    if HAS_CLARABEL:
        try:
            # Convert double-sided l <= Ax <= u into Clarabel conic form G x + s = h, s >= 0
            rows_G = []
            rows_h = []
            for i in range(A.shape[0]):
                if np.isfinite(u[i]):
                    rows_G.append(A[i])
                    rows_h.append(u[i])
                if np.isfinite(l[i]):
                    rows_G.append(-A[i])
                    rows_h.append(-l[i])
            G_csc = sparse.csc_matrix(np.vstack(rows_G))
            h_vec = np.asarray(rows_h, dtype=np.float64)
            P_csc = sparse.csc_matrix(np.triu(P_sym))
            cones = [clarabel.NonnegativeConeT(len(h_vec))]
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            solver = clarabel.DefaultSolver(P_csc, q, G_csc, h_vec, cones, settings)
            sol = solver.solve()
            if sol.x is not None and np.all(np.isfinite(sol.x)):
                return np.asarray(sol.x, dtype=np.float64), str(sol.status).lower()
        except (ValueError, RuntimeError):
            pass

    return None, "failed"


# =============================================================================
# VPP-TC / VPP-VC Controller
# =============================================================================


# High-speed smooth competition transit joint limits (respecting UR12e safety + smooth braking)
COMPETITION_Q_DOT_MAX: tuple[float, ...] = (
    2.50,
    2.50,
    math.pi,
    math.pi,
    math.pi,
    math.pi,
)
COMPETITION_Q_DDOT_MAX: tuple[float, ...] = (9.5, 9.5, 12.0, 14.0, 14.0, 14.0)


@dataclass
class VPPConfig:
    """Hyperparameters for VPP-TC (torque) and VPP-VC (velocity/acceleration) control."""

    mode: Literal["velocity", "torque"] = "velocity"
    dt: float = 1.0 / 200.0
    tcp_offset: tuple[float, float, float] = TCP_OFFSET_IN_TOOL0

    # Joint limits (V_jnt) — tuned for fast 7.5-15s competition transit with zero violations
    q_min: tuple[float, ...] = tuple(UR12E_Q_MIN.tolist())
    q_max: tuple[float, ...] = tuple(UR12E_Q_MAX.tolist())
    q_dot_max: tuple[float, ...] = COMPETITION_Q_DOT_MAX
    q_ddot_max: tuple[float, ...] = COMPETITION_Q_DDOT_MAX
    tau_max: tuple[float, ...] = tuple(UR12E_TAU_MAX.tolist())
    jnt_pos_margin_rad: float = 0.03

    # Self-collision avoidance (V_sca)
    enable_sca: bool = True
    eps_sca: float = 5.0
    sca_barrier_rate: float = 0.5
    sca_slack_weight: float = 1e6

    # External collision avoidance (V_eca)
    enable_eca: bool = True
    eca_safety_margin_m: float = 0.035
    eca_activation_buffer_m: float = 0.08
    eca_barrier_rate: float = 5.0
    eca_slack_weight: float = 1e6

    # Passive anisotropic DS damping gains (Kronander & Billard 2015)
    # Torque mode (N*s/m and N*m*s/rad)
    d_pos_parallel: float = 85.0
    d_pos_orthogonal: float = 155.0
    d_rot: float = 20.0
    # Velocity/acceleration mode anisotropic damping rates (1/s)
    k_vel_parallel: float = 28.0
    k_vel_orthogonal: float = 46.0
    k_rot_vel: float = 26.0

    # QP weights & singularity damping
    lin_track_weight: float = 140.0
    rot_track_weight: float = 45.0
    acc_reg_weight: float = 0.045
    jerk_reg_weight: float = 0.075
    torque_reg_weight: float = 1e-3
    jacobian_damping_sigma: float = 0.03

    # High-speed transit envelope + distance-aware terminal braking curve
    max_linear_vel_mps: float = 1.10
    max_angular_vel_rps: float = 2.60
    braking_zone_m: float = 0.065
    braking_decel_mps2: float = 3.20
    braking_vel_floor_mps: float = 0.05

    # Built-in compliant seating & spiral-search insertion controller
    seating: PrecisionSeatingConfig = field(default_factory=PrecisionSeatingConfig)

    @classmethod
    def competition_fast(cls, **overrides: object) -> VPPConfig:
        """Preset tuned for 7.5-15s competition sorting + sub-mm compliant seating."""
        return cls(**overrides)  # type: ignore[arg-type]


@dataclass
class VPPCommand:
    """Safe low-level joint command output from a single VPP controller tick."""

    q_cmd: np.ndarray          # (6,) smooth next joint position target (rad)
    q_dot_cmd: np.ndarray      # (6,) smooth next joint velocity target (rad/s)
    q_ddot_cmd: np.ndarray     # (6,) optimal viable joint acceleration (rad/s^2)
    tau_cmd: np.ndarray        # (6,) optimal/inverse-dynamics joint torque (N*m)
    gripper_norm: float        # [0.0 open .. 1.0 closed]
    safety: SafetyStatus
    seating: SeatingTelemetry | None = None


class VPPController:
    """Unified Viability-Preserving Passive Controller supporting VPP-TC & VPP-VC."""

    def __init__(
        self,
        config: VPPConfig | None = None,
        kinematics: UR12eDQKinematics | None = None,
        jnt_model: JointViabilityModel | None = None,
        sca_model: SelfCollisionViabilityModel | None = None,
        eca_model: WholeBodyBernsteinSDF | None = None,
        dynamics: UR12eDynamics | None = None,
        sca_model_path: str | Path = DEFAULT_SCA_MODEL_PATH,
        sdf_model_path: str | Path = DEFAULT_SDF_MODEL_PATH,
        sca_device: str = "cpu",
    ) -> None:
        self.cfg = config if config is not None else VPPConfig()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics(tcp_offset=self.cfg.tcp_offset)
        self.jnt_model = (
            jnt_model
            if jnt_model is not None
            else JointViabilityModel(
                q_min=self.cfg.q_min,
                q_max=self.cfg.q_max,
                q_dot_max=self.cfg.q_dot_max,
                q_ddot_max=self.cfg.q_ddot_max,
                pos_margin_rad=self.cfg.jnt_pos_margin_rad,
            )
        )
        self.sca_model: SelfCollisionViabilityModel | None = sca_model
        if self.sca_model is None and self.cfg.enable_sca:
            self.sca_model = SelfCollisionViabilityModel(model_path=sca_model_path, device=sca_device)

        self.eca_model: WholeBodyBernsteinSDF | None = eca_model
        if self.eca_model is None and self.cfg.enable_eca:
            self.eca_model = WholeBodyBernsteinSDF(
                sdf_path=sdf_model_path,
                kinematics=self.kin,
                q_ddot_max=self.cfg.q_ddot_max,
            )

        self._dynamics: UR12eDynamics | None = dynamics
        self._q_ddot_prev = np.zeros(6, dtype=np.float64)
        self._tau_max = np.asarray(self.cfg.tau_max, dtype=np.float64).reshape(6)
        self.seating_ctrl = PrecisionSeatingController(self.cfg.seating)
        # Persistent warm-started OSQP workspace for fast 6-var box-constrained VPP-VC ticks
        self._osqp_box6: object | None = None
        self._triu6_idx = np.triu_indices(6)

    def _solve_box6_osqp(
        self,
        P: np.ndarray,
        q_lin: np.ndarray,
        l_vec: np.ndarray,
        u_vec: np.ndarray,
    ) -> tuple[np.ndarray | None, str]:
        """Fast persistent warm-started OSQP update for 6-DoF box-constrained QP (~0.04 ms)."""
        P_sym = 0.5 * (P + P.T)
        P_sym[np.diag_indices(6)] += 1e-9
        # Column-major upper-triangular values for CSC matrix of 6x6 dense triu
        px_vals = np.array([P_sym[r, c] for c in range(6) for r in range(c + 1)], dtype=np.float64)
        if HAS_OSQP:
            try:
                if self._osqp_box6 is None:
                    P_csc = sparse.csc_matrix(np.triu(np.ones((6, 6), dtype=np.float64)))
                    P_csc.data[:] = px_vals
                    A_csc = sparse.eye(6, format="csc")
                    prob = osqp.OSQP()
                    prob.setup(
                        P=P_csc,
                        q=q_lin,
                        A=A_csc,
                        l=l_vec,
                        u=u_vec,
                        verbose=False,
                        eps_abs=1e-5,
                        eps_rel=1e-5,
                        max_iter=150,
                        polishing=False,
                        warm_starting=True,
                        adaptive_rho=True,
                    )
                    self._osqp_box6 = prob
                else:
                    self._osqp_box6.update(Px=px_vals, q=q_lin, l=l_vec, u=u_vec)  # type: ignore[attr-defined]
                res = self._osqp_box6.solve(raise_error=False)  # type: ignore[attr-defined]
                status = str(res.info.status)
                if res.x is not None and ("solved" in status) and np.all(np.isfinite(res.x)):
                    return np.asarray(res.x, dtype=np.float64), "optimal" if status == "solved" else status
            except (ValueError, RuntimeError):
                self._osqp_box6 = None
        return _solve_qp(P, q_lin, np.eye(6, dtype=np.float64), l_vec, u_vec)

    @property
    def dynamics(self) -> UR12eDynamics:
        if self._dynamics is None:
            self._dynamics = UR12eDynamics()
        return self._dynamics

    def reset(self) -> None:
        """Reset internal jerk-smoothing and spiral-search state between episodes."""
        self._q_ddot_prev = np.zeros(6, dtype=np.float64)
        self.seating_ctrl.reset()

    def _clip_twist(
        self,
        twist_cmd: TwistCommand,
        ee_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        v_d = twist_cmd.linear_vel.copy()
        w_d = twist_cmd.angular_vel.copy()
        v_cap = self.cfg.max_linear_vel_mps

        # Smooth distance-aware terminal braking near DS attractor (prevents overshoot at 1.1 m/s)
        if ee_pos is not None and twist_cmd.ds_attractor is not None and self.cfg.braking_zone_m > 1e-4:
            d_att = float(np.linalg.norm(twist_cmd.ds_attractor.pos - ee_pos))
            if d_att < self.cfg.braking_zone_m:
                v_brake = math.sqrt(
                    2.0 * self.cfg.braking_decel_mps2 * max(d_att, 0.0)
                    + self.cfg.braking_vel_floor_mps ** 2
                )
                v_cap = min(v_cap, v_brake)

        vn = float(np.linalg.norm(v_d))
        if vn > v_cap:
            v_d *= v_cap / vn
        wn = float(np.linalg.norm(w_d))
        if wn > self.cfg.max_angular_vel_rps:
            w_d *= self.cfg.max_angular_vel_rps / wn
        return v_d, w_d

    def step(
        self,
        state: RobotState,
        twist_cmd: TwistCommand,
        obstacles: Sequence[Obstacle3D] = (),
        dt: float | None = None,
        mode: Literal["velocity", "torque"] | None = None,
        *,
        symmetry: SymmetryType | None = None,
        force_seating: bool = False,
    ) -> VPPCommand:
        """Compute one real-time viability-preserving passive control step."""
        t0 = time.perf_counter()
        dt_s = float(self.cfg.dt if dt is None else dt)
        ctrl_mode = self.cfg.mode if mode is None else mode

        q = state.q.astype(np.float64)
        q_dot = state.q_dot.astype(np.float64)
        stiff = float(twist_cmd.stiffness_scale)

        # 1. Kinematics Jacobian J(q) & Precision Compliant Seating / Spiral Search
        J = self.kin.jacobian(q, tcp_offset=self.cfg.tcp_offset)
        ee_vel_lin = J[:3] @ q_dot
        seat_out = self.seating_ctrl.compute(
            ee_pose=state.ee_pose,
            ee_vel_lin=ee_vel_lin,
            twist_cmd=twist_cmd,
            dt=dt_s,
            symmetry=symmetry,
            force_enable=force_seating,
        )
        if seat_out.active:
            v_d = seat_out.v_cmd
            w_d = seat_out.w_cmd
            track_weights_diag = seat_out.track_weights_diag
            seating_vel_gains = seat_out.vel_gains_xyz_rot
            seating_torque_damp = seat_out.torque_damping_xyz_rot
        else:
            v_d, w_d = self._clip_twist(twist_cmd, ee_pos=state.ee_pose.pos)
            track_weights_diag = None
            seating_vel_gains = None
            seating_torque_damp = None

        # 2. Analytical Joint Viability V_jnt (Del Prete 2018 / Eqs. 12-14)
        q_ddot_lb, q_ddot_ub, jnt_active = self.jnt_model.compute_acceleration_bounds(q, q_dot, dt_s)

        # 3. Learned Self-Collision Viability V_sca (Transformer + autograd Eq. 6)
        sca_active = False
        min_sca_score = float("inf")
        g_se: np.ndarray | None = None
        b_s = 0.0
        if self.cfg.enable_sca and self.sca_model is not None:
            sca_active, min_sca_score, g_se, b_s = self.sca_model.linear_constraint(
                q,
                q_dot,
                dt=dt_s,
                eps_sca=self.cfg.eps_sca,
                barrier_rate=self.cfg.sca_barrier_rate,
            )

        # 4. Whole-Body Bernstein SDF External Collision Viability V_eca (Eqs. 8-10)
        eca_constraints: list[tuple[str, float, np.ndarray, float]] = []
        min_eca_dist = float("inf")
        if self.cfg.enable_eca and self.eca_model is not None and obstacles:
            eca_constraints, min_eca_dist = self.eca_model.linear_constraints(
                obstacles=obstacles,
                q=q,
                q_dot=q_dot,
                dt=dt_s,
                safety_margin_m=self.cfg.eca_safety_margin_m,
                eps_eca_m=self.cfg.eca_activation_buffer_m,
                barrier_rate=self.cfg.eca_barrier_rate,
            )
        eca_active = len(eca_constraints) > 0

        if ctrl_mode == "torque":
            q_ddot_cmd, tau_cmd, total_slack, solver_status = self._solve_torque_qp(
                q=q,
                q_dot=q_dot,
                gripper_norm=state.gripper_norm,
                J=J,
                v_d=v_d,
                w_d=w_d,
                stiffness_scale=stiff,
                q_ddot_lb=q_ddot_lb,
                q_ddot_ub=q_ddot_ub,
                sca_active=sca_active,
                g_se=g_se,
                b_s=b_s,
                eca_constraints=eca_constraints,
                seating_torque_damp=seating_torque_damp,
            )
        else:
            q_ddot_cmd, total_slack, solver_status = self._solve_velocity_qp(
                q_dot=q_dot,
                dt=dt_s,
                J=J,
                v_d=v_d,
                w_d=w_d,
                stiffness_scale=stiff,
                q_ddot_lb=q_ddot_lb,
                q_ddot_ub=q_ddot_ub,
                sca_active=sca_active,
                g_se=g_se,
                b_s=b_s,
                eca_constraints=eca_constraints,
                track_weights_diag=track_weights_diag,
                seating_vel_gains=seating_vel_gains,
            )
            tau_cmd = np.zeros(6, dtype=np.float64)

        # Enforce hard V_jnt acceleration box on final output for numerical hygiene
        q_ddot_cmd = np.clip(q_ddot_cmd, q_ddot_lb, q_ddot_ub)
        self._q_ddot_prev = q_ddot_cmd.copy()

        # Smooth discrete-time integration respecting joint limits
        q_dot_cmd = np.clip(
            q_dot + dt_s * q_ddot_cmd,
            -self.jnt_model.q_dot_max,
            self.jnt_model.q_dot_max,
        )
        q_cmd = np.clip(
            q + dt_s * q_dot + 0.5 * (dt_s * dt_s) * q_ddot_cmd,
            self.jnt_model.q_min,
            self.jnt_model.q_max,
        )

        qp_ms = (time.perf_counter() - t0) * 1000.0
        sca_safe = (not self.cfg.enable_sca) or (self.sca_model is None) or (min_sca_score > 0.0)
        eca_safe = (not self.cfg.enable_eca) or (min_eca_dist > 0.0)
        jnt_safe = self.jnt_model.is_viable(q_cmd, q_dot_cmd)

        status = SafetyStatus(
            qp_ms=qp_ms,
            min_sca_score=min_sca_score if np.isfinite(min_sca_score) else 10.0,
            min_eca_dist_m=min_eca_dist if np.isfinite(min_eca_dist) else 10.0,
            jnt_active=jnt_active,
            sca_active=sca_active,
            eca_active=eca_active,
            safe=bool(sca_safe and eca_safe and jnt_safe and total_slack < 1e-2),
            slack=total_slack,
            solver_status=solver_status,
        )
        return VPPCommand(
            q_cmd=q_cmd,
            q_dot_cmd=q_dot_cmd,
            q_ddot_cmd=q_ddot_cmd,
            tau_cmd=tau_cmd,
            gripper_norm=twist_cmd.gripper_norm,
            safety=status,
            seating=seat_out.telemetry,
        )

    def _solve_velocity_qp(
        self,
        q_dot: np.ndarray,
        dt: float,
        J: np.ndarray,
        v_d: np.ndarray,
        w_d: np.ndarray,
        stiffness_scale: float,
        q_ddot_lb: np.ndarray,
        q_ddot_ub: np.ndarray,
        sca_active: bool,
        g_se: np.ndarray | None,
        b_s: float,
        eca_constraints: list[tuple[str, float, np.ndarray, float]],
        track_weights_diag: np.ndarray | None = None,
        seating_vel_gains: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, float, str]:
        """Solve VPP-VC acceleration QP with anisotropic passive DS damping + jerk smoothing."""
        twist_meas = J @ q_dot
        v_meas, w_meas = twist_meas[:3], twist_meas[3:]

        if seating_vel_gains is not None:
            kx, ky, kz, k_rot = seating_vel_gains
            K_pos = np.diag([kx * stiffness_scale, ky * stiffness_scale, kz * stiffness_scale])
            a_pos_des = -K_pos @ (v_meas - v_d)
            a_rot_des = -(k_rot * stiffness_scale) * (w_meas - w_d)
            max_gain = max(kx, ky, kz, k_rot) * stiffness_scale
        else:
            # Passive anisotropic DS damping in task velocity space (Kronander & Billard 2015)
            K_pos = build_anisotropic_damping(
                v_d,
                lambda_parallel=self.cfg.k_vel_parallel * stiffness_scale,
                lambda_orthogonal=self.cfg.k_vel_orthogonal * stiffness_scale,
            )
            a_pos_des = -K_pos @ (v_meas - v_d)
            a_rot_des = -(self.cfg.k_rot_vel * stiffness_scale) * (w_meas - w_d)
            max_gain = max(self.cfg.k_vel_orthogonal, self.cfg.k_rot_vel) * stiffness_scale

        # Target next twist `twist_target = twist_meas + dt * a_des` (damped so dt*K <= 0.95)
        max_gain_step = dt * max_gain
        if max_gain_step >= 0.95:
            scale = 0.95 / max_gain_step
            a_pos_des *= scale
            a_rot_des *= scale
        twist_target = twist_meas + dt * np.concatenate([a_pos_des, a_rot_des])

        # Tracking residual: J * (q_dot + dt * q_ddot) - twist_target = (dt * J) * q_ddot - r
        r = twist_target - twist_meas  # = dt * a_des
        a_des = r / max(dt, 1e-5)

        if track_weights_diag is not None:
            W = np.diag(track_weights_diag)
        else:
            W = np.diag(
                [
                    self.cfg.lin_track_weight,
                    self.cfg.lin_track_weight,
                    self.cfg.lin_track_weight,
                    self.cfg.rot_track_weight,
                    self.cfg.rot_track_weight,
                    self.cfg.rot_track_weight,
                ]
            )

        # Decision vector: [q_ddot (6), delta_sca (0 or 1), delta_eca (n_eca)]
        n_sca = 1 if (sca_active and g_se is not None) else 0
        n_eca = len(eca_constraints)
        n_var = 6 + n_sca + n_eca

        P = np.zeros((n_var, n_var), dtype=np.float64)
        q_lin = np.zeros(n_var, dtype=np.float64)

        # 0.5 * (J q_ddot - a_des)^T W (J q_ddot - a_des)
        # + 0.5 * w_acc * ||q_ddot||^2 + 0.5 * w_jerk * ||q_ddot - q_ddot_prev||^2
        P[:6, :6] = (
            J.T @ W @ J
            + (self.cfg.acc_reg_weight + self.cfg.jerk_reg_weight) * np.eye(6, dtype=np.float64)
        )
        q_lin[:6] = -(J.T @ (W @ a_des)) - self.cfg.jerk_reg_weight * self._q_ddot_prev

        if n_sca:
            P[6, 6] = self.cfg.sca_slack_weight
        for k in range(n_eca):
            P[6 + n_sca + k, 6 + n_sca + k] = self.cfg.eca_slack_weight

        if n_var == 6:
            sol, status = self._solve_box6_osqp(P, q_lin, q_ddot_lb, q_ddot_ub)
        else:
            A_rows: list[np.ndarray] = []
            l_vals: list[float] = []
            u_vals: list[float] = []

            # (1) V_jnt box: q_ddot_lb <= q_ddot <= q_ddot_ub
            for i in range(6):
                row = np.zeros(n_var, dtype=np.float64)
                row[i] = 1.0
                A_rows.append(row)
                l_vals.append(float(q_ddot_lb[i]))
                u_vals.append(float(q_ddot_ub[i]))

            # (2) Non-negative slacks
            for s_i in range(n_sca + n_eca):
                row = np.zeros(n_var, dtype=np.float64)
                row[6 + s_i] = 1.0
                A_rows.append(row)
                l_vals.append(0.0)
                u_vals.append(np.inf)

            # (3) V_sca (Eq. 6): normalized (g_se / ||g_se||)^T q_ddot + delta_sca >= -b_s / ||g_se||
            # Normalizing by ||g_se|| preserves the EXACT feasible half-space while keeping slack
            # in O(1) rad/s^2 units so `sca_slack_weight` always dominates tracking!
            if n_sca and g_se is not None:
                s_sca = max(float(np.linalg.norm(g_se)), 1e-6)
                row = np.zeros(n_var, dtype=np.float64)
                row[:6] = g_se / s_sca
                row[6] = 1.0
                A_rows.append(row)
                l_vals.append(float(-b_s / s_sca))
                u_vals.append(np.inf)

            # (4) V_eca (Eq. 10): normalized (g_ee / ||g_ee||)^T q_ddot + delta_eca_k >= -b_e / ||g_ee||
            for k, (_, _, g_ee, b_e) in enumerate(eca_constraints):
                s_eca = max(float(np.linalg.norm(g_ee)), 1e-6)
                row = np.zeros(n_var, dtype=np.float64)
                row[:6] = g_ee / s_eca
                row[6 + n_sca + k] = 1.0
                A_rows.append(row)
                l_vals.append(float(-b_e / s_eca))
                u_vals.append(np.inf)

            A = np.vstack(A_rows)
            l_vec = np.asarray(l_vals, dtype=np.float64)
            u_vec = np.asarray(u_vals, dtype=np.float64)
            sol, status = _solve_qp(P, q_lin, A, l_vec, u_vec)
        if sol is None:
            # Emergency viable braking fallback
            q_ddot_safe = np.clip(-q_dot / max(dt, 1e-4), q_ddot_lb, q_ddot_ub)
            return q_ddot_safe, 1.0, "fallback_brake"

        q_ddot_sol = sol[:6]
        total_slack = float(np.sum(np.maximum(0.0, sol[6:]))) if n_var > 6 else 0.0
        return q_ddot_sol, total_slack, status

    def _solve_torque_qp(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        gripper_norm: float,
        J: np.ndarray,
        v_d: np.ndarray,
        w_d: np.ndarray,
        stiffness_scale: float,
        q_ddot_lb: np.ndarray,
        q_ddot_ub: np.ndarray,
        sca_active: bool,
        g_se: np.ndarray | None,
        b_s: float,
        eca_constraints: list[tuple[str, float, np.ndarray, float]],
        seating_torque_damp: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        """Solve exact VPP-TC torque QP (Zhang et al. Eq. 16)."""
        M, h, G = self.dynamics.compute(q, q_dot, gripper_norm=gripper_norm)
        M_inv = np.linalg.inv(M)
        M_inv_h = M_inv @ h

        # Damped Jacobian transpose inverse J_hat^{-T} = (J J^T + sigma^2 I)^{-1} J (Eq. 16)
        sigma2 = self.cfg.jacobian_damping_sigma ** 2
        J_hat_T_inv = np.linalg.solve(J @ J.T + sigma2 * np.eye(6, dtype=np.float64), J)

        # Task-space passive DS wrench F_c = G_x - D(x)(x_dot - f(x)) (Eq. 2)
        twist_meas = J @ q_dot
        if seating_torque_damp is not None:
            dx, dy, dz, drot = seating_torque_damp
            D_pos = np.diag([dx * stiffness_scale, dy * stiffness_scale, dz * stiffness_scale])
            F_pos = -D_pos @ (twist_meas[:3] - v_d)
            F_rot = -(drot * stiffness_scale) * (twist_meas[3:] - w_d)
        else:
            D_pos = build_anisotropic_damping(
                v_d,
                lambda_parallel=self.cfg.d_pos_parallel * stiffness_scale,
                lambda_orthogonal=self.cfg.d_pos_orthogonal * stiffness_scale,
            )
            F_pos = -D_pos @ (twist_meas[:3] - v_d)
            F_rot = -(self.cfg.d_rot * stiffness_scale) * (twist_meas[3:] - w_d)
        G_x = J_hat_T_inv @ G
        F_c = G_x + np.concatenate([F_pos, F_rot])

        n_sca = 1 if (sca_active and g_se is not None) else 0
        n_eca = len(eca_constraints)
        n_var = 6 + n_sca + n_eca

        P = np.zeros((n_var, n_var), dtype=np.float64)
        q_lin = np.zeros(n_var, dtype=np.float64)

        # 0.5 ||J_hat^{-T} tau - F_c||^2 + alpha_1 ||tau - G||^2 + alpha_2 ||delta||^2
        # (Regularizing tau around G keeps gravity compensation crisp with small alpha_1)
        alpha1 = self.cfg.torque_reg_weight
        P[:6, :6] = J_hat_T_inv.T @ J_hat_T_inv + 2.0 * alpha1 * np.eye(6, dtype=np.float64)
        q_lin[:6] = -(J_hat_T_inv.T @ F_c) - 2.0 * alpha1 * G

        if n_sca:
            P[6, 6] = self.cfg.sca_slack_weight
        for k in range(n_eca):
            P[6 + n_sca + k, 6 + n_sca + k] = self.cfg.eca_slack_weight

        A_rows: list[np.ndarray] = []
        l_vals: list[float] = []
        u_vals: list[float] = []

        # (1) Torque actuator bounds: -tau_max <= tau <= tau_max
        for i in range(6):
            row = np.zeros(n_var, dtype=np.float64)
            row[i] = 1.0
            A_rows.append(row)
            l_vals.append(float(-self._tau_max[i]))
            u_vals.append(float(self._tau_max[i]))

        # (2) V_jnt torque bounds (Eq. 15): q_ddot_lb + M^{-1}h <= M^{-1} tau <= q_ddot_ub + M^{-1}h
        for i in range(6):
            row = np.zeros(n_var, dtype=np.float64)
            row[:6] = M_inv[i, :]
            A_rows.append(row)
            l_vals.append(float(q_ddot_lb[i] + M_inv_h[i]))
            u_vals.append(float(q_ddot_ub[i] + M_inv_h[i]))

        # (3) Non-negative slacks
        for s_i in range(n_sca + n_eca):
            row = np.zeros(n_var, dtype=np.float64)
            row[6 + s_i] = 1.0
            A_rows.append(row)
            l_vals.append(0.0)
            u_vals.append(np.inf)

        # (4) V_sca torque constraint (Eq. 7) - unit-normalized row so slack is O(1) N*m
        if n_sca and g_se is not None:
            a_sca = g_se @ M_inv
            s_sca = max(float(np.linalg.norm(a_sca)), 1e-6)
            row = np.zeros(n_var, dtype=np.float64)
            row[:6] = a_sca / s_sca
            row[6] = 1.0
            A_rows.append(row)
            l_vals.append(float((np.dot(g_se, M_inv_h) - b_s) / s_sca))
            u_vals.append(np.inf)

        # (5) V_eca torque constraints (Eq. 11) - unit-normalized rows
        for k, (_, _, g_ee, b_e) in enumerate(eca_constraints):
            a_eca = g_ee @ M_inv
            s_eca = max(float(np.linalg.norm(a_eca)), 1e-6)
            row = np.zeros(n_var, dtype=np.float64)
            row[:6] = a_eca / s_eca
            row[6 + n_sca + k] = 1.0
            A_rows.append(row)
            l_vals.append(float((np.dot(g_ee, M_inv_h) - b_e) / s_eca))
            u_vals.append(np.inf)

        A = np.vstack(A_rows)
        l_vec = np.asarray(l_vals, dtype=np.float64)
        u_vec = np.asarray(u_vals, dtype=np.float64)

        sol, status = _solve_qp(P, q_lin, A, l_vec, u_vec)
        if sol is None:
            q_ddot_safe = np.clip(-q_dot / max(self.cfg.dt, 1e-4), q_ddot_lb, q_ddot_ub)
            tau_safe = np.clip(M @ q_ddot_safe + h, -self._tau_max, self._tau_max)
            return q_ddot_safe, tau_safe, 1.0, "fallback_brake"

        tau_sol = np.clip(sol[:6], -self._tau_max, self._tau_max)
        q_ddot_sol = M_inv @ (tau_sol - h)
        total_slack = float(np.sum(np.maximum(0.0, sol[6:]))) if n_var > 6 else 0.0
        return q_ddot_sol, tau_sol, total_slack, status
