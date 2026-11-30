"""One hard joint-rate QP over an invariant discrete braking envelope."""

from __future__ import annotations

import itertools
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse

from brain.control.braking import brake, stoppable_rate
from brain.control.dq_kinematics import (
    UR12E_DH_A,
    UR12E_DH_D,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12eDQKinematics,
)
from brain.control.engine_limits import EngineLimits, engine_limits
from brain.control.env_viability import ContactPair, EnvViability, ViabilityScene
from brain.control.hard_barrier import box_rows, braking_chart, learned_rows
from brain.control.learned_envelope import MarginEnvelope, load_envelope
from brain.control.servo_filter import ServoEstimate, filtered_substeps
from brain.types import RobotState, SafetyStatus, TwistCommand

_MODEL_DIR = Path(__file__).resolve().parents[2] / "assets" / "models"
DEFAULT_SCA_ENVELOPE_PATH = _MODEL_DIR / "ur12e_sca_envelope.pt"
DEFAULT_ENV_ENVELOPE_PATH = _MODEL_DIR / "ur12e_env_envelope.pt"

_a2, _a3 = abs(UR12E_DH_A[1]), abs(UR12E_DH_A[2])
_d4, _d5, _d6 = UR12E_DH_D[3:]
_FLANGE_LEVER = np.array(
    [_a2 + _a3 + _d4 + _d5 + _d6, _a2 + _a3 + _d5 + _d6, _a3 + _d5 + _d6, _d5 + _d6, _d6, 0.0]
)
_ELBOW_LEVER = np.array([_a2, _a2, 0.0, 0.0, 0.0, 0.0])
_NUMERIC_TOL = np.sqrt(np.finfo(float).eps)


def _sign_rows(joints: int) -> np.ndarray:
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=joints)))
    return np.pad(signs, ((0, 0), (0, 6 - joints)))


@dataclass(frozen=True)
class VPPCommand:
    q_cmd: np.ndarray
    q_dot_cmd: np.ndarray
    q_ddot_cmd: np.ndarray
    gripper_norm: float
    safety: SafetyStatus
    flange_bound_mps: float
    elbow_bound_mps: float
    safety_box_margin_m: float
    brake_sca_margin: float
    brake_env_margin: float
    max_constraint_residual: float
    servo: ServoEstimate
    next_filtered_target: np.ndarray


class CommandKernelError(ValueError):
    """The supplied command reference and scene admit no certified brake witness."""


class VPPController:
    """Track the skill twist from an admitted stationary command reference."""

    def __init__(
        self,
        kinematics: UR12eDQKinematics | None = None,
        *,
        limits: EngineLimits | None = None,
        sca: MarginEnvelope | None = None,
        environment: EnvViability | None = None,
        sca_model_path: str | Path = DEFAULT_SCA_ENVELOPE_PATH,
        env_model_path: str | Path = DEFAULT_ENV_ENVELOPE_PATH,
    ) -> None:
        self.limits = engine_limits() if limits is None else limits
        self.kin = kinematics or UR12eDQKinematics.official_cell()
        self.sca = sca if sca is not None else load_envelope(str(sca_model_path))
        self.environment = environment if environment is not None else EnvViability(env_model_path)
        for envelope in (self.sca, self.environment.envelope):
            if envelope.dt is not None and (
                envelope.dt != self.limits.dt or not np.array_equal(envelope.acceleration, UR12E_Q_DDOT_MAX)
            ):
                raise ValueError("learned envelope was calibrated under a different braking law")
        self.rate_cap = np.minimum(UR12E_Q_DOT_MAX, self.limits.joint_step_cap / self.limits.dt)
        self.slew = self.limits.dt * UR12E_Q_DDOT_MAX
        self.q_min = np.maximum(self.kin.q_min, self.limits.joint_min)
        self.q_max = np.minimum(self.kin.q_max, self.limits.joint_max)
        tcp = (
            _FLANGE_LEVER
            + np.r_[
                np.repeat(np.linalg.norm(self.kin.tcp_offset), 5), np.linalg.norm(self.kin.tcp_offset[:2])
            ]
        )
        levers = (
            (5, _FLANGE_LEVER, self.limits.flange_mps),
            (2, _ELBOW_LEVER, self.limits.elbow_mps),
            (6, tcp, self.limits.tcp_mps),
        )
        self.speed_rows = np.concatenate([_sign_rows(n) * lever for n, lever, _ in levers])
        self.speed_bounds = np.concatenate([np.full(2**n, cap) for n, _, cap in levers]) * (1 - _NUMERIC_TOL)
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.max_threads = 1
        self.settings.tol_feas = _NUMERIC_TOL
        self.settings.tol_gap_abs = _NUMERIC_TOL
        self.settings.tol_gap_rel = _NUMERIC_TOL
        self.reset()

    def reset(self, q_reference: np.ndarray | None = None) -> None:
        self._q_ref = None if q_reference is None else np.asarray(q_reference, dtype=float).reshape(6).copy()
        self._previous_rate = np.zeros(6)
        self._filtered_target = self._q_ref
        self._filtered_rate = np.zeros(6)
        self.environment.reset()

    def step(
        self,
        state: RobotState,
        twist_cmd: TwistCommand,
        *,
        scene: ViabilityScene,
        allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
    ) -> VPPCommand:
        """Solve one program with no slack variables on safety rows."""
        dt = self.limits.dt
        q = state.q if self._q_ref is None else self._q_ref
        previous = self._previous_rate
        filtered = q if self._filtered_target is None else self._filtered_target
        servo = ServoEstimate(
            filtered.copy(),
            self._filtered_rate.copy(),
            state.q - filtered,
            state.q_dot - self._filtered_rate,
        )
        twist = np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]
        if not np.isfinite(np.r_[q, state.q, state.q_dot, twist]).all():
            raise ValueError("controller requires finite joint coordinates and twist")
        # A zero rate at an exact hard joint limit is admissible. Model the
        # actuator's velocity feed-forward as position lead, which vanishes at rest.
        lower_gap, upper_gap = q - self.q_min, self.q_max - q
        if np.any(lower_gap < -_NUMERIC_TOL) or np.any(upper_gap < -_NUMERIC_TOL):
            raise ValueError("initial actuator reference is outside engine joint limits")
        lead = self.limits.servo_lead_s
        # Do not spend the last physics substep of travel on outward motion.
        # A resting reference in that strip retains the admissible zero rate.
        substep_travel = self.limits.physics_dt * self.rate_cap
        vmax = np.minimum.reduce(
            (
                self.rate_cap * (1 - _NUMERIC_TOL),
                previous + self.slew,
                stoppable_rate(np.maximum(0, upper_gap - substep_travel), self.slew, dt, lead),
            )
        )
        vmin = np.maximum.reduce(
            (
                -self.rate_cap * (1 - _NUMERIC_TOL),
                previous - self.slew,
                -stoppable_rate(np.maximum(0, lower_gap - substep_travel), self.slew, dt, lead),
            )
        )
        witness = brake(previous, self.slew)
        chart = braking_chart(q, witness, vmin, vmax, self.slew, dt, round(dt / self.limits.physics_dt))
        q_width = (chart.q_slope + chart.q_radius) * chart.width
        box_a, box_b, box_margin = box_rows(self.kin, self.limits, chart, witness)
        sca = self.sca.jets(chart.q, np.empty((len(chart.q), 0)), q_width)
        env = self.environment.jets(chart.q, q_width, scene, allowed_contact_pairs)
        sca_a, sca_b = learned_rows(sca, chart, witness)
        env_a, env_b = learned_rows(env, chart, witness)

        eye = np.eye(6)
        rate_rows = np.vstack((eye, -eye, self.speed_rows))
        A = sparse.csc_matrix(
            np.vstack(
                (
                    np.pad(rate_rows, ((0, 0), (0, 6))),
                    np.column_stack((eye, -eye)),
                    np.column_stack((-eye, -eye)),
                    np.column_stack((np.zeros((6, 6)), eye)),
                    box_a,
                    sca_a,
                    env_a,
                )
            )
        )
        b = np.r_[vmax, -vmin, self.speed_bounds, witness, -witness, chart.width, box_b, sca_b, env_b]
        J = self.kin.jacobian(state.q)
        scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, self.rate_cap.sum())]
        task_J = J / scale[:, None]
        ridge = (dt * self.rate_cap.sum() / self.rate_cap) ** 2
        P = np.pad(np.triu(task_J.T @ task_J + np.diag(ridge)), ((0, 6), (0, 6)))
        cost = np.r_[-task_J.T @ (twist / scale), np.zeros(6)]
        if not np.isfinite(np.r_[A.data, b, P.ravel(), cost]).all():
            raise ValueError("QP requires finite constraints and objectives")
        # The reference, previous command and current scene must belong to the
        # kernel. Inconsistent perception or externally disturbed states are inadmissible.
        witness_error = float(np.max(A @ np.r_[witness, np.zeros(6)] - b))
        if witness_error > _NUMERIC_TOL:
            raise CommandKernelError(
                f"braking state outside certified command kernel, residual={witness_error:g}"
            )
        solver = clarabel.DefaultSolver(
            sparse.csc_matrix(P), cost, A, b, [clarabel.NonnegativeConeT(len(b))], self.settings
        )
        start = time.perf_counter()
        result = solver.solve()
        qp_ms = 1000 * (time.perf_counter() - start)
        variables = np.asarray(result.x)
        residual = max(0.0, float(np.max(A @ variables - b)))
        if (
            result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
            or residual > _NUMERIC_TOL
        ):
            raise RuntimeError(f"joint-rate QP failed: {result.status}, residual={residual:g}")
        u = variables[:6]
        q_cmd = q + dt * u
        positions, rates = filtered_substeps(filtered, q_cmd, self.limits)
        self._q_ref = q_cmd.copy()
        self._previous_rate = u.copy()
        self._filtered_target = positions[-1].copy()
        self._filtered_rate = rates[-1].copy()
        sca_margin = float(sca.values.min())
        env_margin = float(env.values.min(initial=np.inf))
        return VPPCommand(
            q_cmd,
            u,
            (u - previous) / dt,
            twist_cmd.gripper_norm,
            SafetyStatus(
                qp_ms,
                sca_margin,
                float("inf"),
                bool(np.any(np.isclose(u, vmin) | np.isclose(u, vmax))),
                bool(len(sca_b)),
                bool(len(env_b)),
                True,
                solver_status=str(result.status),
                min_env_margin=env_margin if np.isfinite(env_margin) else None,
            ),
            float(_FLANGE_LEVER @ np.abs(u)),
            float(_ELBOW_LEVER @ np.abs(u)),
            box_margin,
            sca_margin,
            env_margin,
            residual,
            servo,
            positions[-1].copy(),
        )
