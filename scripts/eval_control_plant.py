"""Exercise the conditional hold-reference QP against the full cell plant."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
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
from scripts.eval_control_legacy import (
    _ELBOW_LEVER,
    _FLANGE_LEVER,
    _NUMERIC_TOL,
    CommandKernelError,
    VPPCommand,
    LegacyRateFilter,
)
from brain.types import SafetyStatus


class PlantRateExperiment(LegacyRateFilter):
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


_refresh_model = None


def _init_refresh_model(kinematics, servoj, cpu):
    global _refresh_model
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    _refresh_model = PlantRateExperiment(kinematics, servoj=servoj)


def _prepare_servoj_chart(q, velocity, reference, width, radius, refresh_ticks, context, scene_radius, scale, ridge):
    model = _refresh_model

    def learned(q, q_width):
        return (
            model.sca.jets(q, np.empty((1, 0)), q_width),
            model.environment.envelope.jets(
                np.repeat(q, len(context), axis=0), context, np.repeat(q_width, len(context), axis=0), scene_radius,
            ),
        )

    return prepare_servoj_chart(model, q, velocity, reference, width, radius, refresh_ticks, scale, ridge, learned)


def prepare_servoj_chart(model, q, velocity, reference, width, radius, refresh_ticks, scale, ridge, learned, payload=None):
    started = time.perf_counter()
    tool = model.predictor.tool
    try:
        chart = ServoJChart(
            tool.local(q), model.predictor.servoj, q, velocity, reference,
            width, model.test_torque, refresh_ticks, payload, entry_radius=radius,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CommandKernelError(str(exc)), (time.perf_counter() - started) * 1000
    q = chart.q[None]
    sca, env = learned(q, chart.joint_width[None])
    chart.attach(
        servo_chart_rows(chart, model.kin, model.limits, tool.force_low, tool.force_high,
                         model.speed_rows, model.speed_bounds, sca, env)
    )
    normalized = model.kin.jacobian(chart.q) / scale[:, None]
    tracking = (normalized.T / scale, normalized.T @ normalized + ridge)
    prepared = (chart, float(sca.values.min()), float(env.values.min(initial=np.inf)),
                float(box_geometry(model.kin, model.limits, q)[0].min()), tracking)
    return prepared, (time.perf_counter() - started) * 1000


class CachedPlantRateExperiment(PlantRateExperiment):
    """Measure the fast QP with an explicitly refreshed plant chart."""

    def __init__(self, kinematics, *, servoj, refresh_ticks: int, reference_ticks: int = 1, refresh_cpu=None) -> None:
        self._worker = ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"),
            initializer=_init_refresh_model, initargs=(kinematics, servoj, refresh_cpu),
        )
        self._pending = None
        super().__init__(kinematics, servoj=servoj)
        self.refresh_ticks = refresh_ticks
        self.uniform_rate = float(np.min(self.speed_bounds / np.abs(self.speed_rows).sum(axis=1)))
        self.reference_width = reference_ticks * self.limits.dt * np.minimum(self.rate_cap, self.uniform_rate)
        self.settings.tol_feas = np.finfo(float).eps ** (2 / 3)
        self.settings.presolve_enable = False
        self.settings.input_sparse_dropzeros = False
        self._scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, self.rate_cap.sum())]
        self._ridge = np.diag((self.limits.dt * self.rate_cap.sum() / self.rate_cap) ** 2)
        columns, rows = np.tril_indices(6)
        self._box_hessian_entries = (rows, columns)  # Upper triangle in CSC order.
        self._box_solver = None
        self._box_hessian = None

    def reset(self, q_reference=None) -> None:
        if self._pending is not None:
            self._pending.result()
        self._pending = None
        self._tick = 0
        self._next_refresh = 0
        self.refresh_times = []
        self.late_refreshes = 0
        self.rejected_refreshes = 0
        super().reset(q_reference)
        self.chart = None

    def close(self) -> None:
        self._worker.shutdown(wait=True)

    def refresh(self, state, scene, allowed_contact_pairs=frozenset()) -> None:
        reference = state.q if self._q_ref is None else self._q_ref
        self._check_scene, self._context, self._scene_radius = self.environment.bind_support(scene, allowed_contact_pairs)
        prepared, elapsed_ms = self._submit(state, reference, None).result()
        if isinstance(prepared, CommandKernelError):
            raise prepared
        if not self._admit(prepared, state, reference, allowed_contact_pairs):
            raise CommandKernelError("initial servoJ chart cannot certify the held reference")
        self.refresh_times.append(elapsed_ms)
        self._next_refresh = self.refresh_ticks

    def _submit(self, state, reference, radius):
        return self._worker.submit(
            _prepare_servoj_chart, state.q, state.q_dot, reference, self.reference_width,
            radius, self.refresh_ticks, self._context, self._scene_radius, self._scale, self._ridge,
        )

    def _admit(self, prepared, state, reference, pairs) -> bool:
        chart, sca_margin, environment_margin, box_margin, tracking = prepared
        if not chart.enter(state.q, state.q_dot, reference, _NUMERIC_TOL * self.limits.dt):
            return False
        a, b = chart.matrices(self.rate_cap, rate_tolerance=_NUMERIC_TOL)
        if np.max(a @ chart.witness(a.shape[1]) - b) > _NUMERIC_TOL:
            return False
        self.chart = chart
        tracking[1].setflags(write=False)
        self._tracking = tracking
        self.sca_margin, self.environment_margin, self.safety_box_margin = sca_margin, environment_margin, box_margin
        self._exemptions = frozenset(pairs)
        return True

    def _poll_refresh(self, state, pairs, reference):
        if self._pending is not None and self._pending.done():
            prepared, elapsed_ms = self._pending.result()
            self._pending = None
            self.refresh_times.append(elapsed_ms)
            late = self._tick > self._refresh_deadline or elapsed_ms > self.refresh_ticks * self.limits.dt * 1000
            self.late_refreshes += int(late)
            if late or isinstance(prepared, CommandKernelError) or not self._admit(prepared, state, reference, pairs):
                self.rejected_refreshes += 1
        if self._pending is None and self._tick >= self._next_refresh:
            self._refresh_anchor = reference
            self._refresh_deadline = self._tick + self.refresh_ticks
            self._next_refresh = self._refresh_deadline
            radius = self.chart.handoff_radius(state.q, state.q_dot, self.reference_width, self.refresh_ticks)
            self._pending = self._submit(state, reference, radius)
        return (
            ((self._refresh_anchor, self.reference_width),)
            if self._pending is not None and self._tick < self._refresh_deadline else ()
        )

    def _solver(self, hessian, linear, a, b):
        if a.shape == (12, 6):
            # When all certificate rows are proven redundant, matrices() returns the fixed ±I rate box.
            if self._box_solver is None:
                values = hessian[self._box_hessian_entries]
                p = sparse.csc_matrix((values, self._box_hessian_entries), shape=(6, 6))
                self._box_solver = clarabel.DefaultSolver(
                    p, linear, sparse.csc_matrix(a), b, [clarabel.NonnegativeConeT(12)], self.settings,
                )
            elif hessian is self._box_hessian and not hessian.flags.writeable:
                self._box_solver.update(q=linear, b=b)
            else:
                self._box_solver.update(P=hessian[self._box_hessian_entries], q=linear, b=b)
            self._box_hessian = hessian
            return self._box_solver
        variables = a.shape[1]
        p = np.pad(np.triu(hessian), ((0, variables - 6), (0, variables - 6)))
        return clarabel.DefaultSolver(
            sparse.csc_matrix(p), np.pad(linear, (0, variables - 6)), sparse.csc_matrix(a), b,
            [clarabel.NonnegativeConeT(len(b))], self.settings,
        )

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset()):
        chart = self.chart
        if chart is None or allowed_contact_pairs != self._exemptions:
            raise CommandKernelError("servoJ plant chart requires the current scene and planner contact pairs")
        self._check_scene(scene)
        if not chart.contains_measurement(state.q, state.q_dot, _NUMERIC_TOL * self.limits.dt):
            raise CommandKernelError("encoder state left the certified servoJ refresh tube")
        reference = chart.applied_reference.copy()
        handoff_start = time.perf_counter()
        boxes = self._poll_refresh(state, allowed_contact_pairs, reference)
        self.handoff_ms = (time.perf_counter() - handoff_start) * 1000
        return self._solve_chart(state, twist_cmd, boxes)

    def _solve_chart(self, state, twist_cmd, boxes=()):
        """Solve one tick of the admitted chart with an already checked scene support."""
        dt = self.limits.dt
        chart = self.chart
        reference = chart.applied_reference
        servo = ServoEstimate(reference, self._previous_rate, state.q - reference, state.q_dot - self._previous_rate)
        if chart.elapsed >= chart.horizon:
            raise CommandKernelError("servoJ exhausted its certified prefix before a chart handoff")
        a, b = chart.matrices(self.rate_cap, boxes, rate_tolerance=_NUMERIC_TOL)
        witness_excess = float((a @ chart.witness(a.shape[1]) - b).max())
        if witness_excess > _NUMERIC_TOL:
            raise CommandKernelError(f"servoJ chart lost its held-reference continuation, residual={witness_excess:g}")
        twist_to_linear, hessian = self._tracking
        variables = a.shape[1]
        twist = np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]
        solver = self._solver(hessian, -twist_to_linear @ twist, a, b)
        started = time.perf_counter()
        result = solver.solve()
        solve_ms = (time.perf_counter() - started) * 1000
        decision = np.asarray(result.x)
        residual = max(0.0, float(np.max(a @ chart.decision(decision[:6], variables) - b)))
        if (
            result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
            or residual > _NUMERIC_TOL
        ):
            raise RuntimeError(f"cached servoJ plant QP failed: {result.status}, residual={residual:g}")
        u = decision[:6]
        q_cmd = chart.advance(u)
        acceleration = (u - self._previous_rate) / dt
        self._q_ref, self._previous_rate = q_cmd.copy(), u.copy()
        self._tick += 1
        speed = (np.abs(chart.x[6:]) + chart.error[chart.elapsed, 6:]) / dt
        return VPPCommand(
            q_cmd, u, acceleration, twist_cmd.gripper_norm,
            SafetyStatus(solve_ms, self.sca_margin, np.inf, True, True, True, True,
                         solver_status=str(result.status), min_env_margin=self.environment_margin),
            float(_FLANGE_LEVER @ speed), float(_ELBOW_LEVER @ speed), self.safety_box_margin,
            self.sca_margin, self.environment_margin, residual, servo, q_cmd.copy(),
        )
