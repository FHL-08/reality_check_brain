"""Single joint-rate QP for the Reality Check tabletop cell."""

from __future__ import annotations

import itertools
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import clarabel
import numpy as np
from scipy import sparse

from brain.control.dq_kinematics import (
    CELL_Q_MAX,
    CELL_Q_MIN,
    UR12E_DH_A,
    UR12E_DH_D,
    UR12E_Q_DOT_MAX,
    UR12eDQKinematics,
)
from brain.control.env_viability import ContactPair, EnvViability, ViabilityLinearization
from brain.control.viability_models import DEFAULT_SCA_MODEL_PATH, SelfCollisionViabilityModel
from brain.types import RobotState, SafetyStatus, TwistCommand

if TYPE_CHECKING:
    from brain.control.cell_clearance import CellClearance

# The official command period, joint step cap, and servoj lookahead are pack data.
CONTROL_DT = 0.05
JOINT_STEP_CAP = 0.05
SERVO_LOOKAHEAD = 0.1
FLANGE_SPEED_LIMIT = 0.6
ELBOW_SPEED_LIMIT = 1.5
TCP_SPEED_LIMIT = 1.5
# SafetyBox planes in base_link coordinates (SAFETY.md).
_BOX_AXES = np.array([2, 1, 1, 0, 0])
_BOX_SIGNS = np.array([1, -1, 1, 1, -1])
_BOX_BOUNDS = np.array([-0.20, 0.45, -0.60, -0.50, 0.95])
_BOX_BODIES = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "tool0",
)

# Configuration-independent upper bounds on each point-Jacobian column norm.
# Each coefficient sums downstream link translations. J6 lies on the flange
# and palm axis, and J3's origin is the elbow. J2 is parallel to translation d4.
_a2, _a3 = abs(UR12E_DH_A[1]), abs(UR12E_DH_A[2])
_d4, _d5, _d6 = UR12E_DH_D[3:]
_FLANGE_LEVER = np.array(
    [_a2 + _a3 + _d4 + _d5 + _d6, _a2 + _a3 + _d5 + _d6, _a3 + _d5 + _d6, _d5 + _d6, _d6, 0.0]
)
_ELBOW_LEVER = np.array([_a2, _a2, 0.0, 0.0, 0.0, 0.0])


def _sign_rows(joints: int) -> np.ndarray:
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=joints)))
    return np.pad(signs, ((0, 0), (0, 6 - joints)))


_FLANGE_SIGNS = _sign_rows(5)
_ELBOW_SIGNS = _sign_rows(2)
_TCP_SIGNS = _sign_rows(6)
_NUMERIC_TOL = np.sqrt(np.finfo(float).eps)


def _stopping_distance(speed: np.ndarray, slew: np.ndarray, dt: float) -> np.ndarray:
    """Distance including the proposed tick, with maximum braking on later ticks."""
    ticks = np.ceil(speed / slew)
    return dt * ticks * (speed - 0.5 * (ticks - 1.0) * slew)


def _stoppable_rate(gap: np.ndarray, slew: np.ndarray, dt: float) -> np.ndarray:
    """Inverse of the piecewise-linear discrete stopping distance for gap >= 0."""
    ticks = np.floor((np.sqrt(1.0 + 8.0 * gap / (dt * slew)) - 1.0) / 2.0) + 1.0
    return gap / (dt * ticks) + 0.5 * (ticks - 1.0) * slew


@dataclass(frozen=True)
class VPPConfig:
    dt: float = CONTROL_DT


@dataclass(frozen=True)
class VPPCommand:
    """Position target and rate for the same discrete step."""

    q_cmd: np.ndarray
    q_dot_cmd: np.ndarray
    q_ddot_cmd: np.ndarray
    gripper_norm: float
    safety: SafetyStatus
    flange_bound_mps: float
    elbow_bound_mps: float
    safety_box_margin_m: float
    predicted_sca_margin: float
    max_constraint_residual: float


class VPPController:
    """Track an LPV-DS twist subject to a braking-invariant command envelope.

    Reset at rest at the actuator's initial target. Feed back encoder position and
    velocity each tick. The previous commanded position and rate are controller
    state because joint-delta actuators integrate relative to their last target.
    """

    def __init__(
        self,
        config: VPPConfig | None = None,
        kinematics: UR12eDQKinematics | None = None,
        *,
        env_viability: EnvViability | None = None,
        cell_clearance: CellClearance | None = None,
        sca_model_path: str | Path = DEFAULT_SCA_MODEL_PATH,
        sca_device: str = "cpu",
    ) -> None:
        self.cfg = config if config is not None else VPPConfig()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics.official_cell()
        self.sca_model = SelfCollisionViabilityModel(sca_model_path, sca_device)
        self.env_viability = env_viability
        self.cell_clearance = cell_clearance
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.max_threads = 1
        self.settings.tol_feas = _NUMERIC_TOL
        self.settings.tol_gap_abs = _NUMERIC_TOL
        self.settings.tol_gap_rel = _NUMERIC_TOL
        self.reset()

    def reset(self, q_reference: np.ndarray | None = None) -> None:
        """Reset the joint-delta reference at rest."""
        self._q_ref = None if q_reference is None else np.asarray(q_reference, dtype=float).reshape(6).copy()
        self._previous_rate = np.zeros(6)

    @staticmethod
    def _viability_row(
        value: ViabilityLinearization,
        measured_rate: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, float]:
        # Discrete next-state linearization. Retain the viable sign, or avoid
        # lowering the predicted margin if the state is already below it.
        normal = value.grad_qdot + dt * value.grad_q
        lower = value.grad_qdot @ measured_rate - max(0.0, value.margin)
        return normal, float(lower)

    def step(
        self,
        state: RobotState,
        twist_cmd: TwistCommand,
        *,
        scene: object = None,
        allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
    ) -> VPPCommand:
        """Advance one QP step using proprioception, skill twist and estimated scene."""
        dt = self.cfg.dt
        measured_q, measured_rate = state.q, state.q_dot
        reference = measured_q if self._q_ref is None else self._q_ref
        previous = self._previous_rate
        twist = np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]
        if (
            not np.isfinite(np.r_[reference, measured_q, measured_rate, twist]).all()
            or not 0 < dt <= SERVO_LOOKAHEAD
        ):
            raise ValueError("control requires finite proprioception and twist, and a valid command period")

        rate_cap = np.minimum(UR12E_Q_DOT_MAX, JOINT_STEP_CAP / dt)
        # Allow a full-scale command change over the prescribed servo lookahead.
        slew = dt * rate_cap / SERVO_LOOKAHEAD
        # Leave a full lookahead of maximum position-target travel for servo tracking error.
        q_min = np.maximum(self.kin.q_min, CELL_Q_MIN) + SERVO_LOOKAHEAD * rate_cap
        q_max = np.minimum(self.kin.q_max, CELL_Q_MAX) - SERVO_LOOKAHEAD * rate_cap
        if np.any(reference < q_min) or np.any(reference > q_max):
            raise ValueError("joint command reference starts outside the braking envelope")

        v_min = np.maximum.reduce(
            (
                -rate_cap * (1.0 - _NUMERIC_TOL),
                previous - slew,
                -_stoppable_rate(reference - q_min, slew, dt),
            )
        )
        v_max = np.minimum.reduce(
            (
                rate_cap * (1.0 - _NUMERIC_TOL),
                previous + slew,
                _stoppable_rate(q_max - reference, slew, dt),
            )
        )
        brake = np.sign(previous) * np.maximum(np.abs(previous) - slew, 0.0)

        tcp_lever = (
            _FLANGE_LEVER
            + np.r_[
                np.repeat(np.linalg.norm(self.kin.tcp_offset), 5), np.linalg.norm(self.kin.tcp_offset[:2])
            ]
        )
        eye = np.eye(6)
        # Sign enumeration gives the weighted L1 norm as linear inequalities.
        hard_rows = np.vstack(
            (eye, -eye, _FLANGE_SIGNS * _FLANGE_LEVER, _ELBOW_SIGNS * _ELBOW_LEVER, _TCP_SIGNS * tcp_lever)
        )
        hard_bounds = np.r_[
            v_max,
            -v_min,
            np.repeat(
                [FLANGE_SPEED_LIMIT, ELBOW_SPEED_LIMIT, TCP_SPEED_LIMIT],
                [len(_FLANGE_SIGNS), len(_ELBOW_SIGNS), len(_TCP_SIGNS)],
            )
            * (1.0 - _NUMERIC_TOL),
        ]

        _, J, frames, origins, axes = self.kin.pose_and_jacobians(measured_q)
        # Both task twist and differential live at the same TCP. Cartesian
        # scales are the flange limit and the maximum combined joint rate.
        scale = np.r_[np.full(3, FLANGE_SPEED_LIMIT), np.full(3, rate_cap.sum())]
        task_J = J / scale[:, None]
        desired = twist / scale
        # Dimensionless ridge encodes first-order kinematic model uncertainty
        # over a tick. The total possible joint displacement bounds axis rotation.
        ridge = (dt * rate_cap.sum() / rate_cap) ** 2
        P = task_J.T @ task_J + np.diag(ridge)
        linear = -task_J.T @ desired

        # Predict each cell plane at the measured pose and at the command
        # reference, including room for travel across one servo lookahead.
        _, _, ref_frames, ref_origins, ref_axes = self.kin.pose_and_jacobians(reference)
        box_normals, box_distances = [], []
        for f, o, a in ((frames, origins, axes), (ref_frames, ref_origins, ref_axes)):
            for i, name in enumerate(_BOX_BODIES):
                point = f[name][0]
                offset = point - self.kin.base_pos
                point_J = self.kin.link_point_jacobian(o, a, min(i + 1, 6), point)
                box_normals.extend(_BOX_SIGNS[:, None] * point_J[_BOX_AXES])
                box_distances.extend(_BOX_SIGNS * (offset[_BOX_AXES] - _BOX_BOUNDS))
        box_margin = float(min(box_distances))
        horizon = dt + SERVO_LOOKAHEAD
        normals = []
        lower_bounds = []

        def add_clearance(normal: np.ndarray, distance: float) -> None:
            # Reserve the maximum first-order closing distance during the
            # controller lookahead. This accounts for any bounded joint-rate
            # direction, including a change in the active closest feature.
            reserve = SERVO_LOOKAHEAD * (np.abs(normal) @ rate_cap)
            normals.append(horizon * normal)
            lower_bounds.append(-max(0.0, distance - reserve))

        for normal, distance in zip(box_normals, box_distances, strict=True):
            add_clearance(normal, distance)

        gamma, grad_q, grad_qdot = self.sca_model.score_and_grad(measured_q, measured_rate)
        sca = ViabilityLinearization(gamma - self.sca_model.gamma_thr, grad_q, grad_qdot)
        sca_row, sca_lb = self._viability_row(sca, measured_rate, dt)
        normals.append(sca_row)
        lower_bounds.append(sca_lb)

        static_distances = []
        if self.cell_clearance is not None:
            for q in (measured_q, reference):
                for row in self.cell_clearance.rows(q, allowed_contact_pairs):
                    add_clearance(row.grad_q, row.distance_m)
                    static_distances.append(row.distance_m)

        env = (
            {}
            if self.env_viability is None
            else self.env_viability.linearize(
                measured_q,
                measured_rate,
                scene,
                allowed_contact_pairs,
            )
        )
        for value in env.values():
            row, lower = self._viability_row(value, measured_rate, dt)
            normals.append(row)
            lower_bounds.append(lower)

        guards = np.asarray(normals)
        requested = np.asarray(lower_bounds)
        # Scale each row by its range over the rate box, so slack telemetry is
        # dimensionless for rows expressed in metres and in learned-score units.
        row_scale = np.maximum(np.abs(requested), np.abs(guards) @ rate_cap)
        row_scale[row_scale == 0.0] = 1.0
        guards = guards / row_scale[:, None]
        requested = requested / row_scale
        # Relax each local prediction only as much as required to admit the
        # common braking witness. These fixed slacks cannot trade against tracking.
        effective = np.minimum(requested, guards @ brake)
        A = sparse.csc_matrix(np.vstack((hard_rows, -guards)))
        b = np.r_[hard_bounds, -effective]
        if not np.isfinite(np.r_[A.data, b, P.ravel(), linear]).all():
            raise ValueError("QP model and linearizations must be finite")
        solver = clarabel.DefaultSolver(
            sparse.csc_matrix(np.triu(P)), linear, A, b, [clarabel.NonnegativeConeT(len(b))], self.settings
        )
        start = time.perf_counter()
        result = solver.solve()
        qp_ms = 1000.0 * (time.perf_counter() - start)
        rate = np.asarray(result.x)
        residual = np.max(A @ rate - b)
        if (
            result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
            or residual > _NUMERIC_TOL
        ):
            raise RuntimeError(f"joint-rate QP failed: {result.status}, residual={residual:g}")

        q_cmd = reference + dt * rate
        acceleration = (rate - previous) / dt
        self._q_ref = q_cmd.copy()
        self._previous_rate = rate.copy()

        slack = np.maximum(0.0, requested - guards @ rate)
        sca_idx = len(box_distances)
        env_margin = min((value.margin for value in env.values()), default=float("inf"))
        static_distance = min(static_distances, default=float("inf"))
        return VPPCommand(
            q_cmd,
            rate,
            acceleration,
            twist_cmd.gripper_norm,
            SafetyStatus(
                qp_ms=qp_ms,
                min_sca_score=gamma,
                min_eca_dist_m=static_distance,
                jnt_active=bool(np.any(np.isclose(rate, v_min) | np.isclose(rate, v_max))),
                sca_active=bool(guards[sca_idx] @ rate <= effective[sca_idx] + _NUMERIC_TOL),
                eca_active=bool(env or static_distances),
                safe=bool(
                    np.max(slack) <= _NUMERIC_TOL
                    and box_margin >= 0
                    and sca.margin >= 0
                    and env_margin >= 0
                    and static_distance >= 0
                ),
                slack=float(np.max(slack)),
                solver_status=str(result.status),
            ),
            float(_FLANGE_LEVER @ np.abs(rate)),
            float(_ELBOW_LEVER @ np.abs(rate)),
            box_margin,
            float(sca.margin + sca_row @ rate - grad_qdot @ measured_rate),
            float(max(0.0, residual)),
        )
