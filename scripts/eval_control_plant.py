"""Exercise the conditional hold-reference QP against the full cell plant."""

from __future__ import annotations

import time
from types import SimpleNamespace

import clarabel
import numpy as np
from scipy import sparse

from brain.control.dq_kinematics import UR12E_Q_DOT_MAX
from brain.control.hard_barrier import box_geometry
from brain.control.payload_bounds import rigid_payload_bounds
from brain.control.plant_barrier import plant_rows
from brain.control.plant_prediction import PlantPredictor
from brain.control.rigid_dynamics import RigidToolInertia
from brain.control.servo_chart import ServoJChart, servo_chart_rows
from brain.control.servo_filter import ServoEstimate, filtered_substeps
from brain.control.vpp_controller import (
    _ELBOW_LEVER,
    _FLANGE_LEVER,
    _NUMERIC_TOL,
    CommandKernelError,
    VPPCommand,
    VPPController,
)
from brain.types import SafetyStatus


class PlantRateExperiment(VPPController):
    """Offline experiment with a stated test disturbance, separate from deployment."""

    def __init__(self, kinematics, *, servoj=None) -> None:
        super().__init__(kinematics=kinematics)
        self.predictor = PlantPredictor(self.limits, RigidToolInertia(), servoj=servoj)
        if servoj is not None:
            self.limits = self.predictor.limits
            self.rate_cap = UR12E_Q_DOT_MAX
        # Exercise the tube against a force budget equal to the gravitational
        # load of any catalogue part at the grasp site. The live replay must
        # check whether it covers this full plant. It is a test premise.
        shapes = ("bolt", "nut", "washer")
        hypotheses = [
            SimpleNamespace(object_id=shape, T_hand_object=np.eye(4), pose_covariance=np.zeros((6, 6)), probability=1.0)
            for shape in shapes
        ]
        parts = [SimpleNamespace(id=shape, type_id=shape) for shape in shapes]
        self.test_torque = rigid_payload_bounds(
            SimpleNamespace(objects=parts, held_parts=hypotheses),
            self.kin.tcp_offset,
            np.linalg.norm(self.predictor.tool.model.opt.gravity),
        ).gravity

    def reset(self, q_reference: np.ndarray | None = None) -> None:
        super().reset(q_reference)
        self._certificate = None
        self._measurement_box = None
        self._exemptions = frozenset()

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset()) -> VPPCommand:
        dt = self.limits.dt
        reference = state.q if self._q_ref is None else self._q_ref
        filtered = reference if self._filtered_target is None else self._filtered_target
        servo = ServoEstimate(filtered.copy(), self._filtered_rate.copy(), state.q - filtered,
                              state.q_dot - self._filtered_rate)
        if self._measurement_box is not None:
            centre, radius = self._measurement_box
            if np.any(np.abs(np.r_[state.q, state.q_dot] - centre) > radius + _NUMERIC_TOL):
                raise CommandKernelError("measured arm left the previously bounded plant state")
        try:
            predicted = self.predictor.predict(
                state.q, state.q_dot, filtered, reference, self.rate_cap, self.test_torque,
            )
        except ValueError as exc:
            raise CommandKernelError(str(exc)) from exc
        carried = self._certificate
        if carried is not None and allowed_contact_pairs != self._exemptions:
            carried = {key: value for key, value in carried.items() if key != "environment"}
        program = plant_rows(
            predicted, self.predictor, self.kin, self.sca, self.environment, scene,
            allowed_contact_pairs, self.speed_rows, self.speed_bounds, carried,
        )
        a, b = program.matrices()
        a = np.vstack((a, np.pad(self.speed_rows, ((0, 0), (0, 1)))))
        b = np.r_[b, self.speed_bounds]
        if (b < -_NUMERIC_TOL).any():
            raise CommandKernelError(f"held-reference plant witness fails a hard row by {-b.min():g}")
        j = self.kin.jacobian(state.q)
        scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, self.rate_cap.sum())]
        normalized = j / scale[:, None]
        ridge = (dt * self.rate_cap.sum() / self.rate_cap) ** 2
        p = np.pad(np.triu(normalized.T @ normalized + np.diag(ridge)), ((0, 1), (0, 1)))
        twist = np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]
        linear = np.r_[-normalized.T @ (twist / scale), 0.0]
        solver = clarabel.DefaultSolver(
            sparse.csc_matrix(p), linear, sparse.csc_matrix(a), b, [clarabel.NonnegativeConeT(len(b))], self.settings
        )
        start = time.perf_counter()
        result = solver.solve()
        solve_ms = (time.perf_counter() - start) * 1000
        variables = np.asarray(result.x)
        residual = max(0.0, float(np.max(a @ variables - b)))
        if (
            result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
            or residual > _NUMERIC_TOL
        ):
            raise RuntimeError(f"plant QP failed: {result.status}, residual={residual:g}")
        u, fraction = variables[:6], variables[6]
        q_cmd = reference + dt * u
        decel = (u - self._previous_rate) / dt
        if self.predictor.servoj is None:
            f, v = filtered_substeps(filtered, q_cmd, self.limits)
        else:
            f, v = q_cmd[None], u[None]
        self._q_ref, self._previous_rate = q_cmd.copy(), u.copy()
        self._filtered_target, self._filtered_rate = f[-1].copy(), v[-1].copy()
        self._certificate = program.continuation(variables, self.predictor.substeps)
        self._exemptions = frozenset(allowed_contact_pairs)
        sample = self.predictor.substeps - 1
        q_u = np.r_[1.0, u]
        pos, rate = predicted.position, predicted.velocity
        self._measurement_box = (
            np.r_[pos.affine[sample] @ q_u, rate.affine[sample] @ q_u],
            np.r_[
                pos.witness_error[sample] + fraction * pos.change_error[sample],
                rate.witness_error[sample] + fraction * rate.change_error[sample],
            ],
        )
        sca = float(program.dynamic["sca"][1].min())
        env = float(program.dynamic["environment"][1].min(initial=np.inf))
        rate = predicted.velocity
        worst_rate = (
            np.abs(rate.affine @ q_u) + rate.witness_error + fraction * rate.change_error
        )
        return VPPCommand(
            q_cmd, u, decel, twist_cmd.gripper_norm,
            SafetyStatus(solve_ms, sca, np.inf, True, True, True, True,
                         solver_status=str(result.status), min_env_margin=env),
            float((worst_rate @ _FLANGE_LEVER).max()),
            float((worst_rate @ _ELBOW_LEVER).max()),
            float(program.dynamic["box"][1].min()),
            sca, env, residual, servo, f[-1].copy(),
        )


class CachedPlantRateExperiment(PlantRateExperiment):
    """Measure the fast QP with an explicitly refreshed plant chart."""

    def __init__(self, kinematics, *, servoj, refresh_ticks: int) -> None:
        super().__init__(kinematics, servoj=servoj)
        self.refresh_ticks = refresh_ticks
        self.uniform_rate = float(np.min(self.speed_bounds / np.abs(self.speed_rows).sum(axis=1)))
        self.settings.tol_feas = np.finfo(float).eps ** (2 / 3)

    def reset(self, q_reference=None) -> None:
        super().reset(q_reference)
        self.chart = None

    def refresh_due(self) -> bool:
        return self.chart is None or self.chart.elapsed == self.chart.refresh_ticks

    def refresh(self, state, scene, allowed_contact_pairs=frozenset()) -> None:
        reference = state.q if self._q_ref is None else self._q_ref
        try:
            chart = ServoJChart(
                self.predictor.tool.local(state.q), self.predictor.servoj, state.q, state.q_dot, reference,
                # The maximum uniform joint-rate box inside the Cartesian
                # speed rows determines the reference support of one chart.
                self.refresh_ticks * self.limits.dt * np.minimum(self.rate_cap, self.uniform_rate),
                self.test_torque, self.refresh_ticks,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise CommandKernelError(str(exc)) from exc
        q, width = chart.q[None], chart.joint_width[None]
        sca = self.sca.jets(q, np.empty((1, 0)), width)
        env = self.environment.jets(q, width, scene, allowed_contact_pairs)
        tool = self.predictor.tool
        chart.attach(
            servo_chart_rows(chart, self.kin, self.limits, tool.force_low, tool.force_high,
                             self.speed_rows, self.speed_bounds, sca, env)
        )
        a, b = chart.matrices(self.rate_cap)
        excess = float(np.max(a @ chart.witness() - b))
        if excess > _NUMERIC_TOL:
            raise CommandKernelError(f"new servoJ chart does not admit the held reference, residual={excess:g}")
        self.chart = chart
        self.sca_margin = float(sca.values.min())
        self.environment_margin = float(env.values.min(initial=np.inf))
        self.safety_box_margin = float(box_geometry(self.kin, self.limits, q)[0].min())
        self._exemptions = frozenset(allowed_contact_pairs)

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset()):
        chart = self.chart
        if chart is None or allowed_contact_pairs != self._exemptions:
            raise CommandKernelError("servoJ plant chart requires the current scene and planner contact pairs")
        self.environment.checked_context(scene, allowed_contact_pairs)
        if not chart.contains_measurement(state.q, state.q_dot, _NUMERIC_TOL * self.limits.dt):
            raise CommandKernelError("encoder state left the certified servoJ refresh tube")
        dt = self.limits.dt
        reference = chart.applied_reference.copy()
        servo = ServoEstimate(reference, self._previous_rate, state.q - reference, state.q_dot - self._previous_rate)
        a, b = chart.matrices(self.rate_cap)
        witness_excess = float((a @ chart.witness() - b).max())
        if witness_excess > _NUMERIC_TOL:
            raise CommandKernelError(f"servoJ chart lost its held-reference continuation, residual={witness_excess:g}")
        jacobian = self.kin.jacobian(state.q)
        scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, self.rate_cap.sum())]
        normalized = jacobian / scale[:, None]
        ridge = (dt * self.rate_cap.sum() / self.rate_cap) ** 2
        variables = a.shape[1]
        p = np.pad(np.triu(normalized.T @ normalized + np.diag(ridge)), ((0, variables - 6), (0, variables - 6)))
        twist = np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]
        linear = np.r_[-normalized.T @ (twist / scale), np.zeros(variables - 6)]
        solver = clarabel.DefaultSolver(
            sparse.csc_matrix(p), linear, sparse.csc_matrix(a), b, [clarabel.NonnegativeConeT(len(b))], self.settings
        )
        started = time.perf_counter()
        result = solver.solve()
        solve_ms = (time.perf_counter() - started) * 1000
        decision = np.asarray(result.x)
        residual = max(0.0, float(np.max(a @ chart.decision(decision[:6]) - b)))
        if (
            result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
            or residual > _NUMERIC_TOL
        ):
            raise RuntimeError(f"cached servoJ plant QP failed: {result.status}, residual={residual:g}")
        u = decision[:6]
        q_cmd = chart.advance(u)
        acceleration = (u - self._previous_rate) / dt
        self._q_ref, self._previous_rate = q_cmd.copy(), u.copy()
        speed = (np.abs(chart.x[6:]) + chart.error[chart.elapsed, 6:]) / dt
        return VPPCommand(
            q_cmd, u, acceleration, twist_cmd.gripper_norm,
            SafetyStatus(solve_ms, self.sca_margin, np.inf, True, True, True, True,
                         solver_status=str(result.status), min_env_margin=self.environment_margin),
            float(_FLANGE_LEVER @ speed), float(_ELBOW_LEVER @ speed), self.safety_box_margin,
            self.sca_margin, self.environment_margin, residual, servo, q_cmd.copy(),
        )
