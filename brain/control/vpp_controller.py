"""Asynchronous plant certificates and a hard servoJ rate QP."""

from __future__ import annotations

import gc
import os
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from brain.control.dq_kinematics import UR12E_Q_DOT_MAX, UR12E_TAU_MAX, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import SceneSupportError
from brain.control.hard_barrier import box_geometry
from brain.control.payload_bounds import rigid_payload_bounds
from brain.control.rigid_dynamics import RigidToolInertia
from brain.control.servo_chart import ServoJChart, servo_chart_rows, speed_enclosure
from brain.control.servo_energy import warm_grouped_step_compiler
from brain.control.servo_filter import ServoEstimate
from brain.control.servo_identification import ServoIdentification
from brain.control.servo_recovery import certify_relative_degree_two_recovery
from brain.control.servo_safety import MODEL_DIR, ServoSafety, payload_hypothesis
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from brain.types import SafetyStatus

DEFAULT_SCA_ENVELOPE_PATH = MODEL_DIR / "unladen" / "sca.pt"
DEFAULT_ENV_ENVELOPE_PATH = MODEL_DIR / "unladen" / "env.pt"
_NUMERIC_TOL = np.sqrt(np.finfo(float).eps)
_SOLVER_TOL = np.sqrt(np.finfo(float).eps)
# Clarabel feasibility tolerance is certified in scaled-row space. Twice that
# tolerance is the strict interior reserve: any result inside one tolerance of
# the tightened rows still satisfies the original rows.
_STRICT_ROW_MARGIN = 2 * _SOLVER_TOL
_INERTIA_CELL = 0.01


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
    """The measured state or its command receipt is outside the certificate."""


def _limits(servo):
    return replace(
        engine_limits(), dt=UR_SERVO_DT, physics_dt=UR_SERVO_DT, servo_lookahead_s=servo.lookahead_s,
        servo_lead_s=np.zeros(6), joint_step_cap=float(UR12E_Q_DOT_MAX.max() * UR_SERVO_DT),
    )


_worker = None


def _init_refresh(kin, servo, model_paths, cpu, disturbance):
    global _worker
    if cpu is not None:
        cpus = {cpu} if isinstance(cpu, int) else set(cpu)
        os.sched_setaffinity(0, cpus)
    warm_grouped_step_compiler()
    laws = {held: ServoSafety(*paths) for held, paths in model_paths.items()}
    _worker = _ChartCompiler(kin, servo, laws, disturbance)


def _bind_worker(scene, nominal):
    return _worker.bind_plant(scene, nominal)


def _prepare_worker(*args):
    return _worker.prepare(*args)


def _negative_margins(jets_list):
    negative = []
    for jets in jets_list:
        for value, gradient in zip(jets.values, jets.gradients, strict=True):
            if value < 0:
                negative.append((float(value), np.asarray(gradient, dtype=float)))
    return negative


def _joint_recovery_direction(negative, rate_cap):
    """Find one unit rate direction increasing every negative margin."""
    gradients = np.array([gradient for _value, gradient in negative])
    a = np.column_stack((-gradients, np.ones(len(gradients))))
    c = np.r_[np.zeros(6), -1.0]
    bounds = [(-float(cap), float(cap)) for cap in rate_cap] + [(0.0, None)]
    result = linprog(c, A_ub=a, b_ub=np.zeros(len(gradients)), bounds=bounds, method="highs")
    if result.status != 0 or result.x[-1] <= 1e-12:
        return None
    direction = result.x[:6]
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        return None
    return direction / norm


def _estimate_recovery_rate(negative, direction, local, tool, disturbance):
    """Estimate the braking-derived joint rate needed before chart construction."""
    projections = np.array([gradient @ direction for _value, gradient in negative])
    if not np.all(projections > 1e-12):
        return 0.0
    critical = int(np.argmax(np.array([-value for value, _gradient in negative]) / projections))
    h0 = negative[critical][0]
    projection = float(projections[critical])
    torque_room = np.minimum(tool.force_high - disturbance, -tool.force_low - disturbance)
    required = np.abs(local.mass @ direction)
    possible = required > 1e-12
    if not np.any(possible):
        return 0.0
    joint_acceleration = np.min(torque_room[possible] / required[possible])
    acceleration = projection * joint_acceleration
    if not np.isfinite(acceleration) or acceleration <= 0:
        return 0.0
    return float(np.sqrt(acceleration * (-h0)) / projection)


def _attach_recovery_certificate(chart, jets_list, local, tool, payload, disturbance):
    """Attach one rest-recovery certificate covering all negative margins."""
    negative = _negative_margins(jets_list)
    if not negative:
        return None
    direction = _joint_recovery_direction(negative, chart.reference_rate)
    if direction is None:
        return "negative margins have no common positive-rate recovery direction"
    projections = np.array([gradient @ direction for _value, gradient in negative])
    positive = projections > 1e-12
    if not np.all(positive):
        return "negative margins have no common positive-rate recovery direction"
    critical = int(np.argmax(np.array([-value for value, _gradient in negative]) / projections))
    h0, _gradient = negative[critical]
    projection = float(projections[critical])

    # The maximum scalar speed along the unit direction is instead limited by
    # the most restrictive nonzero joint component.
    nonzero = np.abs(direction) > 1e-12
    joint_scale = np.min(chart.reference_rate[nonzero] / np.abs(direction[nonzero]))
    strict_joint_scale = joint_scale - _STRICT_ROW_MARGIN / float(np.max(np.abs(direction)))
    normal_rate_cap = projection * strict_joint_scale
    if normal_rate_cap <= 0:
        return "negative margin direction has no strictly interior certified rate cap"

    mass_upper = local.mass + chart.mass_variation_matrix
    torque_room = np.minimum(
        tool.force_high - disturbance,
        -tool.force_low - disturbance,
    )
    required = np.abs(mass_upper @ direction)
    possible = required > 1e-12
    if not np.any(possible):
        return "negative margin direction has no inertial acceleration model"
    joint_acceleration = np.min(torque_room[possible] / required[possible])
    acceleration = projection * joint_acceleration
    if not np.isfinite(acceleration) or acceleration <= 0:
        return "negative margin direction has no residual acceleration authority"

    uncertainty = chart.servo_uncertainty
    # Collapse the joint servo to a conservative normal-coordinate gain. The
    # torque-derived authority above remains the braking authority; these
    # coefficients model only the slowest tracking realisation of that authority.
    directional_mass = float(direction @ mass_upper @ direction)
    mass_low = max(chart.energy_tube.mass_floor, 0.5 * directional_mass)
    mass_high = max(directional_mass, mass_low)
    stiffness = float(np.min(chart.nominal_kp) / mass_high)
    damping = float(np.max(chart.nominal_kv) / mass_low)
    try:
        certificate = certify_relative_degree_two_recovery(
            h0,
            stiffness_box=(stiffness * float(np.min(uncertainty.stiffness_low)),
                           stiffness * float(np.max(uncertainty.stiffness_high))),
            damping_box=(damping * float(np.min(uncertainty.damping_low)),
                         damping * float(np.max(uncertainty.damping_high))),
            mass_box=(1.0, 1.0),
            acceleration_authority=acceleration,
            rate_cap=normal_rate_cap,
            delay_ticks=uncertainty.delay_ticks,
            horizon_ticks=max(chart.horizon, 4500),
        )
    except ValueError as error:
        return str(error)
    chart.recovery_certificate = certificate
    chart.recovery_direction = direction
    chart.recovery_rate = certificate.class_k_rate / projection
    return None


@dataclass(frozen=True)
class PreparedChart:
    chart: ServoJChart
    tracking: tuple
    margins: np.ndarray
    seconds: float
    finished: float


class _ChartCompiler:
    def __init__(self, kin, servo, laws, disturbance=None):
        self.kin, self.servo, self.laws = kin, servo, laws
        self.limits = _limits(servo)
        self.scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, UR12E_Q_DOT_MAX.sum())]
        self.ridge = np.diag((self.limits.dt * UR12E_Q_DOT_MAX.sum() / UR12E_Q_DOT_MAX) ** 2)
        self.tool = None
        self.nominal = None
        self.reference_samples = None
        self.disturbance = np.zeros(6) if disturbance is None else np.asarray(disturbance)

    def bind_plant(self, scene, nominal):
        start = time.perf_counter()
        same = (self.tool is not None and self.nominal is None and nominal is None) or (
            self.nominal is not None and nominal is not None and self.nominal[0] == nominal[0]
            and np.array_equal(self.nominal[1], nominal[1])
        )
        if not same:
            self.tool = RigidToolInertia(rigid_payload=nominal)
            self.reference_samples = None
        self.nominal = nominal
        self.payload = rigid_payload_bounds(scene, self.kin.tcp_offset, np.linalg.norm(self.tool.model.opt.gravity),
                                             nominal=nominal is not None)
        return time.perf_counter() - start

    def prepare(self, q, velocity, reference, entry_radius, ticks, twist, compiled, landing=None, servo_uncertainty=None, rate_scale=1.0, horizon_ticks=None):
        started = time.perf_counter()
        debug_timing = bool(os.environ.get("RC_CHART_TIMING"))
        if debug_timing:
            print(f"chart prepare entry refresh_ticks={ticks} landing={landing is not None}", flush=True)
        servo, tool = self.servo, self.tool
        # Mass is invariant to base rotation and smoothly dependent on joints
        # 1..5. Certify one inertia centre per small posture cell and charge
        # the half-cell in the mass-variation width. This makes the expensive
        # vertex coefficients reusable without dropping any posture inside
        # the cell; the Taylor/hessian mass bound already covers that width.
        inertia_q = np.asarray(q, dtype=float).copy()
        inertia_q[1:] = np.round(inertia_q[1:] / _INERTIA_CELL) * _INERTIA_CELL
        local = tool.local(inertia_q)
        inertia_cell_width = np.zeros(6)
        inertia_cell_width[1:] = 0.5 * _INERTIA_CELL
        objective = self.kin.jacobian(q) / self.scale[:, None]
        tracking = objective.T / self.scale, objective.T @ objective + self.ridge
        preferred = rate_scale * np.linalg.solve(tracking[1], tracking[0] @ twist)
        # Cover the next chart's construction and the subsequent handoff.
        # Extra travel past those two measured windows slows certification
        # and increases the interval remainder without increasing throughput.
        # The search resolution is the travel of one actuator sample.
        _, _, levers = speed_enclosure(self.kin, self.limits, q, np.zeros(6))
        cap = np.minimum(UR12E_Q_DOT_MAX, np.min(np.divide(
            np.array([self.limits.flange_mps, self.limits.elbow_mps, self.limits.tcp_mps])[:, None],
            levers, out=np.full_like(levers, np.inf), where=levers > 0,
        ), axis=0))
        law = self.laws[self.nominal is not None]
        reference_rate = np.minimum(np.abs(preferred), cap)
        initial_jets = law.jets(compiled, q[None], np.zeros((1, 6)))
        initial_negative = _negative_margins(initial_jets)
        recovery_direction = None
        if initial_negative:
            recovery_direction = _joint_recovery_direction(initial_negative, cap)
            if recovery_direction is not None:
                recovery_disturbance = self.disturbance + (self.payload.gravity if self.payload is not None else 0.0)
                needed = _estimate_recovery_rate(
                    initial_negative, recovery_direction, local, tool, recovery_disturbance,
                )
                nonzero = np.abs(recovery_direction) > 1e-12
                directional_scale = np.min(cap[nonzero] / np.abs(recovery_direction[nonzero]))
                scalar_rate = min(directional_scale, 1.1 * needed)
                reference_rate = np.abs(recovery_direction) * scalar_rate
        direction = reference_rate * self.limits.dt
        entry_width = np.zeros(6) if landing is None else landing
        upper = min(2 * ticks, int(np.ceil(servo.lookahead_s / self.limits.dt)))
        reason = ""
        certificate_ticks = max(1, int(ticks if horizon_ticks is None else horizon_ticks))

        def candidate(samples):
            nonlocal reason
            candidate_started = time.perf_counter()
            if debug_timing:
                print(f"chart candidate start samples={samples} refresh_ticks={ticks}", flush=True)
            try:
                chart = ServoJChart(
                    local, servo, q, velocity, reference, np.maximum(entry_width, direction * samples),
                    self.disturbance, certificate_ticks, self.payload, entry_radius=entry_radius,
                    reference_rate=reference_rate, servo_uncertainty=servo_uncertainty,
                    monotone_target=recovery_direction is not None,
                    mass_uncertainty_width=search_mass_width,
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                reason = str(error)
                if debug_timing:
                    print(f"chart candidate fail samples={samples} stage=construct reason={reason}", flush=True)
                return None
            jets = law.jets(compiled, q[None], chart.joint_width[None])
            chart.reference_rate = reference_rate
            recovery_reason = _attach_recovery_certificate(
                chart, jets, local, tool, self.payload,
                self.disturbance + (self.payload.gravity if self.payload is not None else 0.0),
            )
            if recovery_reason is not None and any(jet.values.min(initial=np.inf) < 0 for jet in jets):
                reason = "recovery certificate: " + recovery_reason
                if debug_timing:
                    print(f"chart candidate fail samples={samples} stage=recovery reason={reason}", flush=True)
                return None
            speeds, limits, chart.levers = speed_enclosure(self.kin, self.limits, q, chart.joint_width)
            rows = servo_chart_rows(chart, self.kin, self.limits, tool.force_low, tool.force_high, speeds, limits, *jets)
            if not chart.certifies_anchor_hold(rows):
                detail = getattr(chart, "last_hold_rejection", None)
                reason = "hard hold rows" if detail is None else (
                    "hard hold rows: {kind} row {row} {label} step {step} excess {excess:.6g} "
                    "limit {limit:.6g} nominal {nominal:.6g} tube {tube:.6g} pos {tube_pos:.6g} vel {tube_vel:.6g}".format(**detail)
                )
                if debug_timing:
                    print(f"chart candidate fail samples={samples} stage=hold reason={reason}", flush=True)
                return None
            margins = np.array([jet.values.min(initial=np.inf) for jet in jets] +
                               [box_geometry(self.kin, self.limits, q[None])[0].min()])
            if debug_timing:
                print(f"chart candidate samples={samples} refresh_ticks={ticks} horizon={chart.horizon} seconds={time.perf_counter() - candidate_started:.6f}", flush=True)
            return chart, rows, margins

        # Track the largest useful box online. At a warm handoff try
        # one more actuator sample than the preceding enclosure.
        probe = upper if self.reference_samples is None else min(upper, self.reference_samples + 1)
        # Cache coefficients at one extra actuator sample of mass width. The
        # warm width search itself grows by at most one sample; the small
        # constant absorbs centre-shift roundoff without becoming a free
        # performance margin. This width is inside the certificate, so reuse
        # remains a conservative superset rather than a numerical shortcut.
        search_mass_width = (
            np.maximum(entry_width, direction * probe)
            + inertia_cell_width + direction + 1e-4
        )
        best = candidate(probe)
        chosen = probe
        if best is None:
            chosen = max(0, probe - 1)
            best = candidate(chosen)
            if best is None:
                lo, hi = (1 if initial_negative else 0), chosen
                best = candidate(lo)
                if best is None:
                    if rate_scale > 1e-5:
                        return self.prepare(
                            q, velocity, reference, entry_radius, ticks, twist,
                            compiled, landing, servo_uncertainty, 0.5 * rate_scale, horizon_ticks,
                        )
                    return CommandKernelError(f"no chart certifies the current held reference: {reason}")
                while hi - lo > 1:
                    middle = (lo + hi) // 2
                    next_chart = candidate(middle)
                    if next_chart is None:
                        hi = middle
                    else:
                        lo, best = middle, next_chart
                chosen = lo

        self.reference_samples = chosen
        chart, rows, margins = best
        chart.attach(rows)
        finished = time.perf_counter()
        if debug_timing:
            print(f"chart prepare exit samples={chosen} refresh_ticks={ticks} horizon={chart.horizon} seconds={finished - started:.6f}", flush=True)
        return PreparedChart(chart, tracking, margins, finished - started, finished)


def _certificate_row_count(chart, row_count: int) -> int:
    """Count rows owned by the physical certificate before command-only rows.

    The final twelve rows are the controller's rate box. When a certified
    one-sided input direction exists, its nonzero joint sign rows are inserted
    immediately before that rate box. Those rows restrict commands exactly;
    they are not plant/safety residuals and are not tightened as approximate
    solver feasibility rows.
    """
    command_rows = 12
    direction = getattr(chart, "recovery_direction", None)
    if direction is not None:
        command_rows += int(np.count_nonzero(np.asarray(direction) != 0.0))
    return row_count - command_rows


class VPPController:
    """Track a twist relative to the receiver's acknowledged servoJ target."""

    def __init__(self, kinematics=None, *, servoj=None, refresh_cpu=None,
                 refresh_cpus=None, disturbance_torque=None,
                 sca_model_path=DEFAULT_SCA_ENVELOPE_PATH, env_model_path=DEFAULT_ENV_ENVELOPE_PATH):
        # The control process allocates no cyclic objects in its steady-state
        # receipt/QP path. Freeze import-time objects and stop cyclic GC there;
        # refresh compilation happens in the separate worker process.
        gc.freeze()
        gc.disable()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics.official_cell()
        self.servo = servoj or ServoJ.cell_model()
        self.limits = _limits(self.servo)
        self.rate_cap = UR12E_Q_DOT_MAX
        self.q_min = np.maximum(self.limits.joint_min, self.kin.q_min)
        self.q_max = np.minimum(self.limits.joint_max, self.kin.q_max)
        model_paths = {
            False: (Path(env_model_path), Path(sca_model_path)),
            True: (MODEL_DIR / "held" / "env.pt", MODEL_DIR / "held" / "sca.pt"),
        }
        self.laws = {held: ServoSafety(*paths) for held, paths in model_paths.items()}
        if disturbance_torque is not None:
            disturbance_torque = np.asarray(disturbance_torque, dtype=float)
            if (disturbance_torque.shape != (6,) or not np.isfinite(disturbance_torque).all()
                    or np.any(disturbance_torque < 0)):
                raise ValueError("disturbance envelope requires six finite nonnegative efforts")
        self._worker = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"),
                                           initializer=_init_refresh,
                                           initargs=(self.kin, self.servo, model_paths,
                                                     refresh_cpus if refresh_cpus is not None else refresh_cpu,
                                                     disturbance_torque))
        self.identification = ServoIdentification(self.servo.stiffness, self.servo.damping, torque_limit=UR12E_TAU_MAX)
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.max_threads = 1
        self.settings.time_limit = 0.0015
        self.settings.tol_feas = _SOLVER_TOL
        self.settings.tol_gap_abs = _SOLVER_TOL
        self.settings.tol_gap_rel = _SOLVER_TOL
        self.settings.presolve_enable = False
        self.settings.input_sparse_dropzeros = False
        columns, rows = np.tril_indices(6)
        self._box_hessian_entries = (rows, columns)
        self._box_solver = self._box_hessian = self._pending = None
        self.reset()

    def observe(self, state):
        """Feed one applied-target actuator measurement to slow servo identification."""
        if state.servo_reference is not None and state.tau is not None:
            if state.actuator_q is None or state.actuator_q_dot is None or state.actuator_reference is None:
                raise CommandKernelError("servo identification requires synchronized pre-step actuator state")
            self.identification.observe(
                state.actuator_q, state.actuator_q_dot, state.actuator_reference, state.tau,
                timestamp=state.timestamp,
            )

    def reset(self, q_reference=None):
        if self._pending is not None:
            self._pending.result()
        self._pending = self.chart = None
        self._reference = None if q_reference is None else np.asarray(q_reference).copy()
        self._last_sent = None if q_reference is None else np.asarray(q_reference).copy()
        self._tick = self.dropped_ticks = 0
        self.late_refreshes = self.rejected_refreshes = self.handoffs = 0
        self.refresh_times, self.reference_widths = [], []
        self.refresh_rejections = Counter()
        self._latency = deque()
        self._outstanding = deque()
        self._command_seq = 0
        self._pipeline_horizon_ticks = None
        self._cold_compile_s = 0.0
        self.receiver_fault = None
        self._previous_rate = np.zeros(6)
        self.handoff_ms = 0.

    def close(self):
        self._worker.shutdown(wait=True)

    @staticmethod
    def _twist(command):
        return np.r_[command.linear_vel, command.angular_vel] if command is not None else np.zeros(6)

    def refresh(self, state, scene, allowed_contact_pairs=frozenset(), *, twist_cmd=None):
        """Admit a phase before pacing, using physical encoder and target feedback."""
        reference = state.servo_reference
        if reference is None:
            raise CommandKernelError("servoJ requires the receiver's applied target feedback")
        self.observe(state)
        if self.chart is not None:
            self._receive(state)
        if self._pending is not None:
            self._pending.result()
            self._pending = None
        held = payload_hypothesis(scene)
        nominal = None if held is None else (held[0], np.asarray(held[1].T_hand_object))
        law = self.laws[held is not None]
        # The measured aperture is a state input, not a free full-range
        # uncertainty. These deliberately small tracking widths are local
        # assumptions until gripper actuator identification replaces them.
        if held is None:
            aperture, aperture_radius = 1 - state.gripper_norm, 0.01
        else:
            aperture, aperture_radius = state.gripper_aperture_m, 0.002
        self._scene = law.bind(scene, allowed_contact_pairs, held, aperture, aperture_radius)
        self._scene.check(scene, state)
        self._worker.submit(_bind_worker, scene, nominal).result()
        # Warm startup includes process imports and one-time inertia compilation.
        # Measure warm IPC separately from those costs.
        sent = time.perf_counter()
        in_worker = self._worker.submit(_bind_worker, scene, nominal).result()
        self._ipc_s = max(0., time.perf_counter() - sent - in_worker)
        self._reference = self._last_sent = reference.copy()
        self._outstanding.clear()
        self._stamp = state.timestamp
        bootstrap_ticks = int(np.ceil(self._ipc_s / self.limits.dt)) + 1
        twist = self._twist(twist_cmd)
        bootstrap = self._worker.submit(_prepare_worker, state.q, state.q_dot, reference, None, bootstrap_ticks,
                                        twist, self._scene.context, None,
                                        self.identification.current).result()
        if isinstance(bootstrap, CommandKernelError):
            raise bootstrap
        # No actuator tick has executed during synchronous admission. Use
        # calibration compiles to find a fixed point of compile time and
        # certified prefix length. If compilation of horizon H takes T, the
        # bootstrap horizon must cover T plus the servo lookahead. Iterating
        # that measured bound avoids the previous positive-feedback case in
        # which the first handoff needed a longer horizon than the cached
        # bootstrap series. The rate scale is likewise derived from the compile
        # lead: target motion during one compile interval is at most one
        # actuator tick of ordinary motion. This affects performance only;
        # every candidate still passes the same exact certificate rows.
        calibrated_ticks = int(np.ceil((bootstrap.seconds + self._ipc_s) / self.limits.dt)) + 1
        cold_compile_s = bootstrap.seconds + self._ipc_s
        for _calibration in range(6):
            rate_scale = min(1.0, 1.0 / max(1, calibrated_ticks))
            recalibrated = self._worker.submit(
                _prepare_worker, state.q, state.q_dot, reference, None,
                calibrated_ticks, twist, self._scene.context, None,
                self.identification.current, rate_scale,
            ).result()
            if isinstance(recalibrated, CommandKernelError):
                raise recalibrated
            bootstrap = recalibrated
            cold_compile_s = recalibrated.seconds + self._ipc_s
            measured_ticks = int(np.ceil(cold_compile_s / self.limits.dt)) + 1
            if measured_ticks <= calibrated_ticks:
                break
            calibrated_ticks = measured_ticks

        # The first handoff uses the same mass/Θ vertex key and no longer a
        # longer horizon: the fixed-point bootstrap deliberately covers the
        # cold compile interval. Measure that guaranteed cache-hit path during
        # admission rather than seeding the pipeline with the cold fixed-point
        # latency. Three pre-motion hits use the maximum, avoiding a lucky
        # single measurement while costing only tens of milliseconds.
        hit_latencies = []
        for _hit_calibration in range(3):
            hit = self._worker.submit(
                _prepare_worker, state.q, state.q_dot, reference, None,
                calibrated_ticks, twist, self._scene.context, None,
                self.identification.current, rate_scale,
            ).result()
            if isinstance(hit, CommandKernelError):
                raise hit
            hit_latencies.append(hit.seconds + self._ipc_s)
            bootstrap = hit
        cache_hit_compile_s = max(hit_latencies)
        self._pipeline_horizon_ticks = calibrated_ticks
        self._cold_compile_s = cold_compile_s

        if not self._admit(bootstrap, state, reference):
            reasons = "+".join(sorted(self.refresh_rejections)) or "unspecified admission failure"
            raise CommandKernelError(f"initial servoJ chart cannot certify the held reference: {reasons}")
        self._latency.clear()
        # The fixed-point prefix already accounts for cold-miss compilation.
        # Its first replacement is a measured cache hit, so the initial lead
        # uses that measured hit latency rather than the much longer cold
        # calibration time. A later genuinely cold mass/Θ miss is still safe:
        # it is rejected when late rather than installed outside its proof.
        self._latency.append((time.perf_counter(), cache_hit_compile_s))
        self.refresh_times.append(bootstrap.seconds * 1000)
        self._pairs = frozenset(allowed_contact_pairs)

    def _coverage_time(self, state):
        return state.timestamp + (self.identification.current.delay_ticks + 1) * self.limits.dt

    def _chart_covers_application(self, chart, state):
        # The chart enumerates vertices of the estimator's current certified
        # set. Its tube separately inflates convolution and entry terms for
        # bounded dwell drift and one bounded jump over the certified horizon.
        # Requiring coverage of current_at here would double-count that same
        # evolution and make every cache key time-dependent.
        return chart.servo_uncertainty is not None and chart.servo_uncertainty.covers(
            self.identification.current
        )

    def _admit(self, prepared, state, reference):
        chart = prepared.chart
        if not self._chart_covers_application(chart, state):
            self.refresh_rejections["reachable servo parameters"] += 1
            return False
        if not chart.enter(state.q, state.q_dot, reference, _NUMERIC_TOL * self.limits.dt):
            self.refresh_rejections["entry state or reference"] += 1
            return False
        a, b = chart.matrices(
            chart.reference_rate, rate_tolerance=_NUMERIC_TOL, predecessor=self._last_sent,
        )
        witness_rate = (self._last_sent - reference) / self.limits.dt
        if getattr(chart, "recovery_direction", None) is not None:
            witness_rate = chart.recovery_direction * chart.recovery_rate
        witness = chart.decision(witness_rate, a.shape[1])
        scale = np.max(np.abs(a), axis=1)
        scale[scale == 0.] = 1.
        residual = (a @ witness - b) / scale
        hard_rows = _certificate_row_count(chart, len(b))
        witness_excess = residual.copy()
        witness_excess[:hard_rows] += _STRICT_ROW_MARGIN
        self.entry_witness_excess_max = float(witness_excess.max(initial=-np.inf))
        self.entry_witness_violations = int(np.count_nonzero(witness_excess > 0))
        if witness_excess.max(initial=-np.inf) > 0 or residual.max(initial=-np.inf) > _NUMERIC_TOL:
            self.refresh_rejections["entry hold witness"] += 1
            return False
        self.chart = chart
        prepared.tracking[1].setflags(write=False)
        self._tracking = prepared.tracking
        self._margins = prepared.margins
        # Build and factor the cached small-box solver before the first actuator
        # tick. This is warm-start initialization only: admission remains the
        # strict witness check above, and every issued target is solved and
        # validated again in the control tick.
        inner = b / scale
        inner[:hard_rows] -= _STRICT_ROW_MARGIN
        upper, negative_lower = b[-12:-6], b[-6:]
        quantum = np.spacing(np.maximum(np.abs(reference), 1.)) / self.limits.dt
        fixed = (upper >= 0) & (negative_lower >= 0) & (upper + negative_lower <= quantum)
        solver = self._solver(prepared.tracking[1], np.zeros(6), a / scale[:, None], inner, fixed)
        solver.solve()
        self.reference_widths.append(chart.reference_width.copy())
        return True

    def receive_receipt(self, state):
        """Consume one exact actuator-tick applied-target receipt."""
        self._receive(state)

    def _receive(self, state):
        reference = state.servo_reference
        if reference is None:
            raise CommandKernelError("servoJ requires the receiver's applied target feedback")
        self.observe(state)
        dt = self.limits.dt
        elapsed = state.timestamp - self._stamp
        ticks = round(elapsed / dt)
        if ticks == 0 and abs(elapsed) <= _NUMERIC_TOL * max(1., abs(state.timestamp)):
            return
        if ticks < 1 or abs(ticks * dt - elapsed) > _NUMERIC_TOL * max(1., abs(state.timestamp)):
            raise CommandKernelError("servoJ encoder samples must align with the actuator clock")
        if ticks != 1:
            # The certificate requires exact per-tick receipts. Validate before
            # mutating the queue; an unobserved FIFO history is never guessed.
            raise CommandKernelError("servoJ exact receiver receipt gap")

        new_tick = self._tick + 1
        delay = self.identification.current.delay_ticks
        outstanding = deque(self._outstanding)
        old_reference = self._reference
        # Leading duplicates of the old target are physically indistinguishable
        # from repeating that target. They do not affect order or position.
        while outstanding and np.array_equal(outstanding[0][2], old_reference):
            send_tick = outstanding[0][1]
            if new_tick - send_tick > delay:
                raise CommandKernelError("receiver exceeded the assumed servoJ command delay bound")
            outstanding.popleft()
        if np.array_equal(reference, old_reference):
            if outstanding and new_tick - outstanding[-1][1] > delay:
                # Once the newest command is older than the application bound
                # and the receiver still repeats the previous target, none of
                # the outstanding commands became plant input. They were dropped
                # or overwritten before actuation. Any later appearance is then
                # an uncertified/out-of-contract target and is rejected below.
                outstanding.clear()
        else:
            matches = [index for index, entry in enumerate(outstanding) if np.array_equal(entry[2], reference)]
            if not matches:
                raise CommandKernelError("receiver acknowledged an uncertified target")
            match = matches[0]
            send_tick = outstanding[match][1]
            if send_tick > new_tick:
                raise CommandKernelError("receiver acknowledged a target before it was sent")
            if new_tick - send_tick > delay:
                raise CommandKernelError("receiver exceeded the assumed servoJ command delay bound")
            # Receiver actuation is ordered overwrite. Acknowledging this newer
            # target discharges every older outstanding target, whether that
            # older command actuated for a prefix or was overwritten first.
            for _ in range(match + 1):
                outstanding.popleft()

        if self.chart.elapsed >= self.chart.horizon:
            raise CommandKernelError("servoJ exhausted the admitted plant prefix")
        self.chart.advance((reference - self.chart.applied_reference) / dt)
        self.dropped_ticks += int(np.array_equal(reference, old_reference) and not np.array_equal(self._last_sent, reference))
        self._tick = new_tick
        self._stamp = state.timestamp
        self._reference = reference.copy()
        self._outstanding = outstanding
        if not self.chart.contains_measurement(state.q, state.q_dot, _NUMERIC_TOL * dt):
            raise CommandKernelError("encoder state left the certified servoJ refresh tube")

    def _poll_refresh(self, state, twist):
        now = time.perf_counter()
        if (
            self._pending is not None and self._pending.done()
            and self._tick >= self._refresh_deadline
        ):
            if os.environ.get("RC_CHART_TIMING"):
                print(f"chart done tick={self._tick} wall={(now - self._sent):.6f}", flush=True)
            prepared = self._pending.result()
            self._pending = None
            self._latency.append((now, now - self._sent))
            if isinstance(prepared, CommandKernelError):
                self.rejected_refreshes += 1
                self.refresh_rejections[str(prepared)] += 1
            else:
                self.refresh_times.append(prepared.seconds * 1000)
                late = self._tick > self._refresh_deadline or prepared.finished > self._deadline_wall
                self.late_refreshes += int(late)
                if late or not self._admit(prepared, state, self._reference):
                    if late:
                        self.refresh_rejections["late"] += 1
                    self.rejected_refreshes += 1
                else:
                    self.handoffs += 1
        if self._pending is None:
            while len(self._latency) > 1 and now - self._latency[0][0] > self.servo.lookahead_s:
                self._latency.popleft()
            latency = max(duration for _, duration in self._latency)
            ticks = int(np.ceil(latency / self.limits.dt)) + 1
            current_uncertainty = self.identification.current
            chart_uncertainty = getattr(self.chart, "servo_uncertainty", current_uncertainty)
            same_uncertainty = (
                chart_uncertainty is not None
                and chart_uncertainty.covers(current_uncertainty)
                and current_uncertainty.covers(chart_uncertainty)
            )
            if not same_uncertainty:
                # An estimator update replaces the vertex key. Old wider-Θ
                # charts remain sound, but the first chart compiled at the new
                # key is a measured cold cache miss. Give it the fixed-point
                # compile lead instead of incorrectly predicting a cache hit.
                ticks = max(ticks, int(np.ceil(self._cold_compile_s / self.limits.dt)) + 1)
            ticks = min(ticks, self.chart.horizon - self.chart.elapsed)
            if ticks < 1:
                raise CommandKernelError("no certified interval remains for servoJ refresh")
            ref = self._reference
            preferred = np.linalg.solve(self._tracking[1], self._tracking[0] @ twist)
            cap = self.chart.reference_rate
            travel = np.clip(preferred, -cap, cap) * (self.limits.dt * ticks)
            lower = np.maximum(self.chart.reference - self.chart.reference_width - ref, np.minimum(travel, 0.))
            upper = np.minimum(self.chart.reference + self.chart.reference_width - ref, np.maximum(travel, 0.))
            midpoint, landing = (lower + upper) / 2, (upper - lower) / 2
            transition = np.linalg.matrix_power(self.chart.transition, ticks)
            relative = np.r_[state.q - ref - midpoint, self.limits.dt * state.q_dot]
            center_shift = (transition @ relative - relative) / 2
            radius = self.chart.handoff_radius(state.q, state.q_dot, landing, ticks, midpoint, center_shift)
            if os.environ.get("RC_CHART_TIMING"):
                print("handoff radius maxima state={:.6g} radius={:.6g} landing={:.6g} midpoint={:.6g} shift={:.6g} rpos={} rvel={}".format(
                    float(np.max(self.chart.state_width)), float(np.max(radius)), float(np.max(landing)),
                    float(np.max(np.abs(midpoint))), float(np.max(np.abs(center_shift))),
                    np.array2string(radius[:6], precision=4), np.array2string(radius[6:], precision=4)), flush=True)
            self._landing = ref + midpoint, landing
            self._sent = now
            self._refresh_deadline = self._tick + ticks
            self._deadline_wall = now + ticks * self.limits.dt
            if os.environ.get("RC_CHART_TIMING"):
                print(f"chart submit tick={self._tick} ticks={ticks} elapsed={self.chart.elapsed} horizon={self.chart.horizon}", flush=True)
            self._pending = self._worker.submit(
                _prepare_worker, state.q + center_shift[:6], state.q_dot + center_shift[6:] / self.limits.dt,
                ref + midpoint, radius, ticks, twist, self._scene.context, landing,
                # The vertex certificate uses the estimator's current certified
                # set. Bounded dwell drift and jumps are charged explicitly in
                # the tube inflation factors; adding current_at here would
                # double-count them and defeat reuse between estimator updates.
                self.identification.current,
                # A chart must remain chainable while its replacement is
                # compiled. Limiting preferred rate by the measured compile
                # lead keeps target motion during that interval at the scale
                # of one actuator tick; the exact certificate rows still decide
                # the admissible width and may reduce rate further.
                min(1.0, 1.0 / max(1, ticks)),
                self._pipeline_horizon_ticks,
            )

    def _solver(self, hessian, linear, a, b, fixed=None):
        fixed = np.zeros(6, dtype=bool) if fixed is None else fixed
        if a.shape == (12, 6) and not fixed.any():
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
        keep = np.r_[np.ones(len(a) - 12, dtype=bool), ~fixed, ~fixed]
        equalities = np.pad(np.eye(6)[fixed], ((0, 0), (0, variables - 6)))
        a = np.vstack((equalities, a[keep]))
        b = np.r_[np.zeros(fixed.sum()), b[keep]]
        cones = [clarabel.ZeroConeT(int(fixed.sum()))] if fixed.any() else []
        cones.append(clarabel.NonnegativeConeT(int(keep.sum())))
        return clarabel.DefaultSolver(
            sparse.csc_matrix(p), np.pad(linear, (0, variables - 6)), sparse.csc_matrix(a), b,
            cones, self.settings,
        )

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset()):
        if self.chart is None:
            self.refresh(state, scene, allowed_contact_pairs, twist_cmd=twist_cmd)
        elif self._pairs != allowed_contact_pairs:
            raise SceneSupportError("planner permissions require phase admission")
        self._scene.check(scene, state)
        try:
            self._receive(state)
        except CommandKernelError as exc:
            self.receiver_fault = str(exc)
        start = time.perf_counter()
        self._poll_refresh(state, self._twist(twist_cmd))
        self.handoff_ms = (time.perf_counter() - start) * 1000
        return self._solve_chart(state, twist_cmd)


    def margins_at(self, q):
        """Evaluate the frozen scene margins at one measured encoder posture."""
        if self._scene is None:
            raise CommandKernelError("servoJ margins require an admitted scene")
        law = self.laws[self._scene.held is not None]
        jets = law.jets(self._scene.context, np.asarray(q)[None], np.zeros((1, 6)))
        return np.array([jet.values.min(initial=np.inf) for jet in jets])

    def _solve_chart(self, state, twist_cmd):
        chart = self.chart
        dt, reference = self.limits.dt, self._reference
        covered = chart.servo_uncertainty is not None and chart.servo_uncertainty.covers(
            self.identification.current
        )
        estimate = ServoEstimate(reference, self._previous_rate, state.q - reference, state.q_dot - self._previous_rate)
        boxes = (self._landing,) if self._pending is not None and self._tick < self._refresh_deadline else ()
        a, b = chart.matrices(
            chart.reference_rate, boxes, rate_tolerance=_NUMERIC_TOL, predecessor=self._last_sent,
        )
        self.row_count, self.variable_count = len(b), a.shape[1]
        twist_to_linear, hessian = self._tracking
        scale = np.max(np.abs(a), axis=1)
        scale[scale == 0.] = 1.
        witness_rate = (self._last_sent - reference) / dt
        if getattr(chart, "recovery_direction", None) is not None:
            witness_rate = chart.recovery_direction * chart.recovery_rate
        witness = chart.decision(witness_rate, a.shape[1])
        witness_excess = (a @ witness - b) / scale
        clearance = -witness_excess
        # Reparameterize the epigraph at the known feasible hold. Treat the
        # admission tolerance as numerical zero, then reserve rounding room
        # only where the certified hold has positive clearance.
        positive = np.maximum(0., clearance)
        inner = b / scale
        inner[:_certificate_row_count(chart, len(b))] -= _STRICT_ROW_MARGIN
        upper, negative_lower = b[-12:-6], b[-6:]
        quantum = np.spacing(np.maximum(np.abs(reference), 1.)) / dt
        fixed = (upper >= 0) & (negative_lower >= 0) & (upper + negative_lower <= quantum)
        started = time.perf_counter()
        try:
            if not covered:
                raise CommandKernelError("active servoJ chart does not cover the reachable parameter set")
            solver = self._solver(
                hessian, -twist_to_linear @ self._twist(twist_cmd), a / scale[:, None], inner, fixed
            )
            result = solver.solve()
            solve_ms = (time.perf_counter() - started) * 1000
            solver_status = str(result.status)
            if solver_status not in ("Solved", "AlmostSolved"):
                raise CommandKernelError(f"servoJ admission solver status {solver_status}")
            proposed_rate = np.asarray(result.x[:6])
            if proposed_rate.shape != (6,) or not np.isfinite(proposed_rate).all():
                raise CommandKernelError("servoJ admission solver returned a malformed rate")
            proposal = chart.decision(proposed_rate, a.shape[1])
        except (ValueError, RuntimeError, FloatingPointError, CommandKernelError) as error:
            raise CommandKernelError(f"servoJ admission solve failed: {error}") from error
        if getattr(self, "receiver_fault", None) is not None:
            raise CommandKernelError(f"servoJ receiver fault: {self.receiver_fault}")
        proposal_excess = (a @ proposal - b) / scale
        direction = proposal_excess - witness_excess
        limiting = direction > 0
        alpha = 0.0
        if proposal is not witness:
            alpha = 1.0
            if limiting.any():
                alpha = min(1.0, float(np.min(-witness_excess[limiting] / direction[limiting])))
            # Back off by a few roundoffs so the reconstructed nonlinear epigraph
            # cannot cross a row because of the final addition order.
            alpha = max(0.0, alpha - 8 * np.finfo(float).eps)
        blended = witness + alpha * (proposal - witness)
        rate = blended[:6]
        decision = chart.decision(rate, a.shape[1])
        excess = (a @ decision - b) / scale
        residual = max(0., float(excess.max()))
        # Clarabel's interior-point solution can land a few roundoffs outside
        # the reconstructed epigraph even when the certified witness is
        # strictly interior. Move a Newton-scaled distance back toward that
        # witness inside the same convex constraint set. This is not a row
        # tolerance increase: the issued decision still must satisfy the
        # original rows within the pre-existing numerical validation bound.
        slope = float(np.max(np.abs(direction))) if len(direction) else 0.0
        for _ in range(8):
            if residual <= _NUMERIC_TOL:
                break
            if alpha <= 0.0:
                break
            step = residual / max(slope, np.finfo(float).tiny) if slope > 0 else 1.0
            alpha = max(0.0, alpha - step - 8 * np.finfo(float).eps)
            blended = witness + alpha * (proposal - witness)
            rate = blended[:6]
            decision = chart.decision(rate, a.shape[1])
            excess = (a @ decision - b) / scale
            residual = max(0., float(excess.max()))
        if residual > _NUMERIC_TOL:
            raise CommandKernelError(f"servoJ hard-row residual {residual:.6g} before target issue")
        target = reference + dt * rate
        acceleration = (rate - self._previous_rate) / dt
        self._command_seq = getattr(self, "_command_seq", 0) + 1
        self._outstanding.append((self._command_seq, self._tick + 1, target.copy()))
        self._last_sent, self._previous_rate = target.copy(), rate.copy()
        predicted = chart.transition @ chart.x + chart.position_input @ (target - chart.reference)
        speed = (np.abs(predicted[6:]) + chart.error[chart.elapsed + 1, 6:]) / dt
        sca_margin, env_margin, box_margin = self._margins
        return VPPCommand(
            target, rate, acceleration, twist_cmd.gripper_norm,
            SafetyStatus(solve_ms, sca_margin, np.inf, True, True, True, True,
                         solver_status=f"{solver_status};alpha={alpha:.6g}",
                         min_env_margin=env_margin, slack=alpha),
            float(chart.levers[0] @ speed), float(chart.levers[1] @ speed), box_margin,
            sca_margin, env_margin, residual, estimate, target.copy(),
        )
