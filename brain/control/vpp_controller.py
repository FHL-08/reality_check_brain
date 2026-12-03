"""Statistically calibrated servoJ viability QP.

One 500 Hz QP owns joint limits, braking viability, hard geometry, learned
margins, actuator effort and speed limits. Servo tracking uncertainty enters
through scenario-calibrated margins; there is no per-chart reachability compile.
"""

from __future__ import annotations

import gc
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import daqp
import os

import numpy as np

from brain.control.braking import brake, stoppable_rate
from brain.control.dq_kinematics import (
    UR12E_DH_A,
    UR12E_DH_D,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_TAU_MAX,
    UR12eDQKinematics,
)
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import SceneSupportError
from brain.control.hard_barrier import box_rows, braking_chart, learned_rows
from brain.control.rigid_dynamics import RigidToolInertia
from brain.control.servo_filter import ServoEstimate, filtered_substeps
from brain.control.servo_identification import ServoIdentification
from brain.control.servo_scenarios import ScenarioMargins, calibrate_scenario_margins, load_or_calibrate
from brain.control.servo_safety import MODEL_DIR, ServoSafety, payload_hypothesis
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from brain.types import SafetyStatus

DEFAULT_SCA_ENVELOPE_PATH = MODEL_DIR / "unladen" / "sca.pt"
DEFAULT_ENV_ENVELOPE_PATH = MODEL_DIR / "unladen" / "env.pt"
_NUMERIC_TOL = np.sqrt(np.finfo(float).eps)
_SOLVER_TOL = 1e-6
_a2, _a3 = abs(UR12E_DH_A[1]), abs(UR12E_DH_A[2])
_d4, _d5, _d6 = UR12E_DH_D[3:]
_FLANGE_LEVER = np.array(
    [_a2 + _a3 + _d4 + _d5 + _d6, _a2 + _a3 + _d5 + _d6, _a3 + _d5 + _d6, _d5 + _d6, _d6, 0.0]
)
_ELBOW_LEVER = np.array([_a2, _a2, 0.0, 0.0, 0.0, 0.0])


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


def _decimate_chart(chart, stride):
    if stride <= 1 or len(chart.q) <= 2:
        return chart
    indices = np.arange(0, len(chart.q), stride)
    if indices[-1] != len(chart.q) - 1:
        indices = np.r_[indices, len(chart.q) - 1]
    return replace(
        chart,
        q=chart.q[indices], rate=chart.rate[indices],
        q_slope=chart.q_slope[indices], q_radius=chart.q_radius[indices],
        rate_slope=chart.rate_slope[indices], rate_radius=chart.rate_radius[indices],
    )


def _sign_rows(joints: int) -> np.ndarray:
    signs = np.array(list(product((-1.0, 1.0), repeat=joints)))
    return np.pad(signs, ((0, 0), (0, 6 - joints)))


def _calibrate_worker(uncertainty):
    return calibrate_scenario_margins(uncertainty, workers=4, output=None)


class VPPController:
    """Track a twist with statistically tightened servoJ braking rows."""

    def __init__(self, kinematics=None, *, servoj=None, refresh_cpu=None,
                 refresh_cpus=None, disturbance_torque=None,
                 sca_model_path=DEFAULT_SCA_ENVELOPE_PATH, env_model_path=DEFAULT_ENV_ENVELOPE_PATH):
        gc.freeze()
        gc.disable()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics.official_cell()
        self.servo = servoj or ServoJ.cell_model()
        self.limits = _limits(self.servo)
        self.rate_cap = UR12E_Q_DOT_MAX.copy()
        self.slew = UR_SERVO_DT * UR12E_Q_DDOT_MAX
        self.q_min = np.maximum(self.limits.joint_min, self.kin.q_min)
        self.q_max = np.minimum(self.limits.joint_max, self.kin.q_max)
        model_paths = {
            False: (Path(env_model_path), Path(sca_model_path)),
            True: (MODEL_DIR / "held" / "env.pt", MODEL_DIR / "held" / "sca.pt"),
        }
        self.laws = {held: ServoSafety(*paths) for held, paths in model_paths.items()}
        self.identification = ServoIdentification(
            self.servo.stiffness, self.servo.damping, torque_limit=UR12E_TAU_MAX,
        )
        self.margins = load_or_calibrate(self.identification.current)
        self.margins.validate()
        self._margin_worker = ProcessPoolExecutor(max_workers=1, mp_context=get_context("fork"))
        self._margin_future = None
        self._margin_updates = self.identification.updates
        tcp = (
            _FLANGE_LEVER
            + np.r_[np.repeat(np.linalg.norm(self.kin.tcp_offset), 5), np.linalg.norm(self.kin.tcp_offset[:2])]
        )
        levers = (
            (5, _FLANGE_LEVER, self.limits.flange_mps),
            (2, _ELBOW_LEVER, self.limits.elbow_mps),
            (6, tcp, self.limits.tcp_mps),
        )
        self.speed_rows = np.concatenate([_sign_rows(n) * lever for n, lever, _ in levers])
        self.speed_bounds = np.concatenate([np.full(2**n, cap) for n, _, cap in levers]) * (1 - _NUMERIC_TOL)
        self._qp_primal_start = None
        self._qp_trace = [] if os.environ.get("RC_QP_TRACE_NPZ") else None
        # The control process owns its deadline: cyclic GC is the dominant
        # source of multi-millisecond pauses in a tight numpy loop. Freeze the
        # startup heap and disable periodic collection; transient tick garbage
        # is acyclic and reclaimed by refcounting.
        self._warm_compiled_paths()
        gc.freeze()
        gc.disable()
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
        self._poll_margins()
        if self.identification.updates != self._margin_updates:
            self._margin_updates = self.identification.updates
            # A wider artifact is sound for every shrunk reachable Θ. Dynamic
            # measured-error margins supply online tightening without putting a
            # 2,995-scenario recalibration inside the 500 Hz control process.
            # Recalibrate only if a jump/inflation ever escapes the active cover.
            if self._margin_future is None and not self.margins.covers(self.identification.current):
                self._margin_future = self._margin_worker.submit(_calibrate_worker, self.identification.current)

    def _poll_margins(self):
        if self._margin_future is not None and self._margin_future.done():
            candidate = self._margin_future.result()
            self._margin_future = None
            candidate.validate()
            if candidate.covers(self.identification.current):
                # One object assignment is the atomic runtime swap. The old wide
                # margins remain active throughout background recomputation.
                self.margins = candidate

    def reset(self, q_reference=None):
        self._reference = None if q_reference is None else np.asarray(q_reference).copy()
        self._last_sent = None if q_reference is None else np.asarray(q_reference).copy()
        self._previous_rate = np.zeros(6)
        self._filtered_target = self._reference
        self._filtered_rate = np.zeros(6)
        self._tick = self.dropped_ticks = 0
        self.late_refreshes = self.rejected_refreshes = self.handoffs = 0
        self.refresh_times, self.reference_widths = [], []
        self.refresh_rejections = Counter()
        self._outstanding = deque()
        self._command_seq = 0
        self._scene = self._pairs = self._scene_twist = self._active_scene = None
        self._stamp = None
        self.chart = None
        self.receiver_fault = None

    def _warm_compiled_paths(self):
        """Trigger numba JIT compilation outside the deadline clock."""
        try:
            from brain.control.fastpath import box_geometry, box_rows_kernel, jets_kernel
        except ImportError:
            return
        try:
            law = self.laws[False]
            envelope = next(iter(law.models.values()))
            q = np.zeros((1, 6))
            context = np.zeros((1, envelope._W.shape[1] - 12))
            width = np.zeros((1, 6))
            remainder = np.zeros((1, envelope._W.shape[0]))
            covariance = np.zeros((1, 0, 0))
            jets_kernel(q, context, width, envelope._W, envelope._bias, envelope._out_w,
                        envelope._out_bias, envelope.amplitude, envelope.out_abs, covariance, remainder)
            covariance = np.zeros((1, envelope._W.shape[0], envelope._W.shape[0]))
            jets_kernel(q, context, width, envelope._W, envelope._bias, envelope._out_w,
                        envelope._out_bias, envelope.amplitude, envelope.out_abs, covariance, remainder)
            g, grad, jc = box_geometry(
                q, np.zeros(3), np.array([0]), np.zeros((1, 3)), np.ones(1),
                np.zeros(1), np.zeros(6), np.zeros(6), np.zeros(6),
            )
            box_rows_kernel(
                g, grad, jc, np.zeros((1, 6)), np.zeros((1, 6)), np.zeros(6),
                np.zeros(6), np.zeros((1, 6)), 1.0,
            )
        except Exception:
            # Warmup is opportunistic; the exactness of the kernels is tested
            # against the numpy reference in the test suite.
            pass

    def close(self):
        self.identification.close()
        if self._margin_future is not None:
            self._margin_future.cancel()
            self._margin_future = None
        self._margin_worker.shutdown(wait=False, cancel_futures=True)

    def refresh(self, state, scene, allowed_contact_pairs=frozenset(), *, twist_cmd=None):
        """Admit a scene phase and synchronize to the receiver's applied target."""
        reference = state.servo_reference
        if reference is None:
            raise CommandKernelError("servoJ requires the receiver's applied target feedback")
        self.observe(state)
        held = payload_hypothesis(scene)
        law = self.laws[held is not None]
        # The aperture is plant state, not a settled constant: admission
        # certifies the whole trajectory the current gripper command produces.
        # Gripper convergence is monotone, so the span between the measured
        # aperture and the commanded aperture covers every intermediate and
        # contact-shortened settling value. 0.14 m is the 2F-140 full stroke.
        closure = float(getattr(twist_cmd, "gripper_norm", 0.0) or 0.0) if twist_cmd is not None else state.gripper_norm
        if held is None:
            aperture = 1 - state.gripper_norm
            commanded_aperture = 1 - closure
            aperture_radius = 0.01 + abs(commanded_aperture - aperture)
        else:
            aperture = state.gripper_aperture_m
            commanded_aperture = 0.14 * (1 - closure)
            aperture_radius = 0.002 + abs(commanded_aperture - aperture)
        self._scene = law.bind(scene, allowed_contact_pairs, held, aperture, aperture_radius)
        self._scene.check(scene, state)
        self._reference = reference.copy()
        self._last_sent = reference.copy()
        self._previous_rate = np.zeros(6)
        self._filtered_target = reference.copy()
        self._filtered_rate = np.zeros(6)
        self._outstanding.clear()
        self._stamp = state.timestamp
        self._tick = 0
        self._pairs = frozenset(allowed_contact_pairs)
        self._scene_twist = self._twist(twist_cmd) if twist_cmd is not None else np.zeros(6)
        self._active_scene = scene
        self.chart = SimpleNamespace(reference_width=np.zeros(6), reference_rate=self.rate_cap.copy())
        capture_dir = os.environ.get("RC_CAPTURE_DIR")
        if capture_dir:
            self._capture(capture_dir, state, scene, held, aperture, aperture_radius)
        # Admission is feasibility of the same certified QP, not a separate mode.
        probe = self._solve_qp(state, self._scene_twist, commit=False)
        self.refresh_times.append(probe[0])

    def _capture(self, capture_dir, state, scene, held, aperture, aperture_radius):
        import json as _json
        objects = []
        for obj in getattr(scene, "objects", ()):
            objects.append({
                "name": getattr(obj, "name", ""), "pose_pos": obj.pose.pos.tolist(),
                "pose_rot": obj.pose.rot_matrix().tolist(),
                "covariance": np.asarray(obj.pose_covariance).tolist()
                if getattr(obj, "pose_covariance", None) is not None else None,
            })
        table = getattr(scene, "table", None)
        record = {
            "q": np.asarray(state.q).tolist(), "q_dot": np.asarray(state.q_dot).tolist(),
            "servo_reference": np.asarray(state.servo_reference).tolist(),
            "previous_rate": self._previous_rate.tolist(),
            "aperture": aperture, "aperture_radius": aperture_radius,
            "gripper_norm": float(state.gripper_norm),
            "held": held is not None, "tick": self._tick,
            "objects": objects,
            "table": None if table is None else {
                "normal": np.asarray(table.normal).tolist(), "offset": float(table.offset),
            },
            "scene_twist": self._scene_twist.tolist(),
        }
        count = getattr(self, "_capture_count", 0)
        self._capture_count = count + 1
        path = os.path.join(capture_dir, f"{os.getpid()}_{count:05d}.json")
        with open(path, "w") as stream:
            stream.write(_json.dumps(record))

    def receive_receipt(self, state):
        self._receive(state)

    def _receive(self, state):
        reference = state.servo_reference
        if reference is None:
            raise CommandKernelError("servoJ requires the receiver's applied target feedback")
        self.observe(state)
        if self._stamp is None:
            raise CommandKernelError("servoJ receipt before phase admission")
        dt = self.limits.dt
        elapsed = state.timestamp - self._stamp
        ticks = round(elapsed / dt)
        if ticks == 0 and abs(elapsed) <= _NUMERIC_TOL * max(1.0, abs(state.timestamp)):
            return
        if ticks < 1 or abs(ticks * dt - elapsed) > _NUMERIC_TOL * max(1.0, abs(state.timestamp)):
            raise CommandKernelError("servoJ encoder samples must align with the actuator clock")
        if ticks != 1:
            raise CommandKernelError("servoJ exact receiver receipt gap")

        new_tick = self._tick + 1
        delay = self.identification.current.delay_ticks
        outstanding = deque(self._outstanding)
        old_reference = self._reference
        while outstanding and np.array_equal(outstanding[0][2], old_reference):
            send_tick = outstanding[0][1]
            if new_tick - send_tick > delay + 1:
                raise CommandKernelError("receiver exceeded the assumed servoJ command delay bound")
            outstanding.popleft()
        if np.array_equal(reference, old_reference):
            if outstanding and new_tick - outstanding[-1][1] > delay + 1:
                outstanding.clear()
        else:
            matches = [index for index, entry in enumerate(outstanding) if np.array_equal(entry[2], reference)]
            if not matches:
                raise CommandKernelError("receiver acknowledged an uncertified target")
            match = matches[0]
            send_tick = outstanding[match][1]
            if send_tick > new_tick:
                raise CommandKernelError("receiver acknowledged a target before it was sent")
            if new_tick - send_tick > delay + 1:
                raise CommandKernelError("receiver exceeded the assumed servoJ command delay bound")
            for _ in range(match + 1):
                outstanding.popleft()
        self.dropped_ticks += int(np.array_equal(reference, old_reference) and not np.array_equal(self._last_sent, reference))
        self._tick = new_tick
        self._stamp = state.timestamp
        self._reference = reference.copy()
        self._outstanding = outstanding

    def _twist(self, twist_cmd):
        if twist_cmd is None:
            return np.zeros(6)
        return np.r_[twist_cmd.linear_vel, twist_cmd.angular_vel]

    def _scenario_error(self, vmin, vmax, state=None, reference=None):
        braking_rate = brake(self._previous_rate, self.slew)
        speed = np.abs(braking_rate)
        accel = np.where(speed > 0.0, self.slew / self.limits.dt, 0.0)
        position = self.margins.position(speed, accel)
        if state is not None and reference is not None:
            initial = np.abs(state.q - reference)
            initial_rate = np.abs(state.q_dot - braking_rate)
            position = (
                self.margins.position_decay[1] * initial
                + self.margins.velocity_decay[1] * initial_rate
                + self.margins.growth(speed, accel)
            )
        return (
            position,
            self.margins.velocity(speed, accel),
            speed,
            accel,
        )

    def _solve_qp(self, state, twist, *, commit=True, gripper_norm=0.0):
        dt = self.limits.dt
        q_reference = self._last_sent if self._last_sent is not None else state.servo_reference
        if q_reference is None:
            raise CommandKernelError("servoJ requires phase admission")
        previous = self._previous_rate.copy()
        lower_gap = q_reference - self.q_min
        upper_gap = self.q_max - q_reference
        if np.any(lower_gap < -_NUMERIC_TOL) or np.any(upper_gap < -_NUMERIC_TOL):
            raise CommandKernelError("command reference is outside engine joint limits")
        substep_travel = self.limits.physics_dt * self.rate_cap
        vmax = np.minimum.reduce(
            (
                self.rate_cap * (1 - _NUMERIC_TOL),
                previous + self.slew,
                stoppable_rate(np.maximum(0, upper_gap - substep_travel), self.slew, dt),
            )
        )
        vmin = np.maximum.reduce(
            (
                -self.rate_cap * (1 - _NUMERIC_TOL),
                previous - self.slew,
                -stoppable_rate(np.maximum(0, lower_gap - substep_travel), self.slew, dt),
            )
        )
        position_error, velocity_error, lookup_speed, lookup_accel = self._scenario_error(vmin, vmax, state, q_reference)
        vmax = np.minimum(
            vmax,
            stoppable_rate(np.maximum(0, upper_gap - substep_travel - position_error), self.slew, dt),
        )
        vmin = np.maximum(
            vmin,
            -stoppable_rate(np.maximum(0, lower_gap - substep_travel - position_error), self.slew, dt),
        )
        position_error, velocity_error, lookup_speed, lookup_accel = self._scenario_error(vmin, vmax, state, q_reference)
        witness = brake(previous, self.slew)
        witness = np.minimum(np.maximum(witness, vmin), vmax)
        chart = braking_chart(q_reference, witness, vmin, vmax, self.slew, dt, 1)
        full_speed = np.abs(chart.rate)
        full_accel = np.where(full_speed > 0.0, self.slew / dt, 0.0)
        # Direct along-tail excess envelope replaces per-tick increment
        # compounding. The statistical guarantee is unchanged: both are
        # order-statistic maxima over the same scenario draws, but the direct
        # measurement does not assume worst-case increments can compound every
        # tick — measured braking-tail error never exceeds its initial value.
        # Levels are ceiling-binned on the fastest rate in the action box so
        # cross-joint coupling at any covered maneuver intensity is included.
        # Braking-tail error is history-dependent, not state-dependent: a slow
        # state late in a fast tail carries the tail's accumulated error. The
        # certificate is re-solved every tick, so the braking entry speed of
        # any certified trajectory is bounded by the current braking witness
        # plus one slew tick of action freedom; sustained acceleration is
        # recharged at the higher witness on the next tick. Binning the direct
        # along-tail envelope by that entry speed keeps slow rest admissions
        # on slow evidence while hard braking keeps its honest magnitudes.
        initial_speed = float(np.max(np.abs(witness)) + np.max(self.slew))
        excess_table = self.margins.tail_excess_profile(initial_speed)
        tail_index = np.minimum(np.arange(len(chart.q)), excess_table.shape[0] - 1)
        tail_profile = excess_table[tail_index]
        decay_index = np.minimum(np.arange(len(chart.q)), len(self.margins.position_decay) - 1)
        initial_position_error = np.abs(state.q - q_reference)
        initial_velocity_error = np.abs(state.q_dot - witness)
        full_position_profile = (
            self.margins.position_decay[decay_index] * initial_position_error
            + self.margins.velocity_decay[decay_index] * initial_velocity_error
            + tail_profile
        )
        # Offline sensitivity instrumentation only; must remain unset in production.
        import os as _os
        if "RC_WIDTH_SCALE" in _os.environ:
            full_position_profile = full_position_profile * float(_os.environ["RC_WIDTH_SCALE"])
        stride = 8
        indices = np.arange(0, len(chart.q), stride)
        if indices[-1] != len(chart.q) - 1:
            indices = np.r_[indices, len(chart.q) - 1]
        rate_bound = np.maximum(np.abs(vmin), np.abs(vmax))
        interpolation_error = rate_bound * dt * (stride - 1)
        chart = _decimate_chart(chart, stride)
        position_profile = full_position_profile[indices] + interpolation_error
        # Ownership split: learned jets already lower-bound the posterior margin
        # over the action-independent servo tracking displacement. The braking
        # rows below own only the action-dependent epigraph displacement.
        box_a, box_b, box_margin = box_rows(self.kin, self.limits, chart, witness, position_profile)
        held = payload_hypothesis(self._active_scene)
        law = self.laws[held is not None]
        jets = law.jets(self._scene.context, chart.q, position_profile)
        kinds = [entry[0] for entry in self._scene.context]
        sca_jets = jets[kinds.index("sca")]
        env_jets = jets[kinds.index("env")]
        one_tick_reach = dt * rate_bound
        sca_a, sca_b = learned_rows(sca_jets, chart, witness, one_tick_reach=one_tick_reach)
        env_a, env_b = learned_rows(env_jets, chart, witness, one_tick_reach=one_tick_reach)
        active_pairs = getattr(self, "_pairs", frozenset())
        env_pair_labels = [
            f"{group}:{name}" for name in self._scene.names for group in law.groups
            if frozenset((group, name)) not in active_pairs
        ]

        eye = np.eye(6)
        speed_maximum = np.maximum(self.speed_rows @ vmax, self.speed_rows @ vmin)
        speed_active = speed_maximum > self.speed_bounds
        speed_rows = self.speed_rows[speed_active]
        rate_rows = np.vstack((eye, -eye, speed_rows))
        rows = [np.pad(rate_rows, ((0, 0), (0, 6)))]
        bounds = [np.r_[vmax, -vmin, self.speed_bounds[speed_active]]]
        rows.extend((np.column_stack((eye, -eye)), np.column_stack((-eye, -eye)), np.column_stack((np.zeros((6, 6)), eye))))
        bounds.extend((witness, -witness, chart.width))
        rows.extend((box_a, sca_a, env_a))
        bounds.extend((box_b, sca_b, env_b))

        # Statistical actuator-effort envelope, represented exactly as the four
        # sign combinations of |u| and |(u-previous)/dt| for each joint.
        torque_rows = []
        torque_bounds = []
        accel_scale = self.margins.torque_accel / dt
        for joint in range(6):
            for speed_sign, accel_sign in product((-1.0, 1.0), repeat=2):
                row = np.zeros(12)
                row[joint] = speed_sign * self.margins.torque_speed[joint] + accel_sign * accel_scale[joint]
                torque_rows.append(row)
                torque_bounds.append(
                    UR12E_TAU_MAX[joint] - self.margins.torque_base[joint]
                    + accel_sign * accel_scale[joint] * previous[joint]
                )
        rows.append(np.asarray(torque_rows))
        bounds.append(np.asarray(torque_bounds))

        a_raw = np.asarray(np.vstack(rows), dtype=np.float64)
        b_raw = np.concatenate(bounds)
        if not (np.isfinite(a_raw).all() and np.isfinite(b_raw).all()):
            raise ValueError("QP requires finite constraints")
        row_scale = np.linalg.norm(a_raw, axis=1)
        row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
        a = np.ascontiguousarray(a_raw / row_scale[:, None])
        b = np.ascontiguousarray(b_raw / row_scale)
        witness_variables = np.r_[witness, np.abs(witness - witness)]
        witness_residual = a_raw @ witness_variables - b_raw
        witness_error = float(np.max(witness_residual))
        if self._qp_trace is not None:
            self._qp_trace.append({
                "a": a_raw.copy(), "b": b_raw.copy(), "witness": witness.copy(),
                "vmin": vmin.copy(), "vmax": vmax.copy(), "q": np.asarray(state.q).copy(),
                "q_dot": np.asarray(state.q_dot).copy(), "q_reference": np.asarray(q_reference).copy(),
                "witness_error": witness_error,
            })
        if witness_error > 0.01:
            index = int(np.argmax(witness_residual))
            spans = []
            start_row = 0
            for name, group in zip(
                ("rate", "epigraph", "box", "sca", "env", "torque"),
                (rate_rows, np.zeros((18, 12)), box_a, sca_a, env_a, np.asarray(torque_rows)),
                strict=True,
            ):
                spans.append((name, start_row, start_row + len(group)))
                start_row += len(group)
            owner = next(f"{name}[{index - lo}]" for name, lo, hi in spans if lo <= index < hi)
            raise CommandKernelError(
                f"braking state outside certified command kernel, residual={witness_error:g}, row={owner}"
            )
        jacobian = self.kin.jacobian(state.q)
        scale = np.r_[np.full(3, self.limits.flange_mps), np.full(3, self.rate_cap.sum())]
        task_j = jacobian / scale[:, None]
        ridge = (dt * self.rate_cap.sum() / self.rate_cap) ** 2
        hessian = task_j.T @ task_j + np.diag(ridge)
        linear = -task_j.T @ (twist / scale)
        variables_count = 12
        p = np.zeros((variables_count, variables_count), dtype=np.float64)
        p[:6, :6] = hessian
        p[6:, 6:] = 1e-9 * np.eye(6)
        cost = np.r_[linear, 1e-6 * np.ones(6)]
        kwargs = {}
        if self._qp_primal_start is not None:
            initial = self._qp_primal_start
            kwargs["primal_start"] = initial
            kwargs["sense"] = (a @ initial >= b - 1e-7).astype(np.int32)
        start = time.perf_counter()
        solution, _fval, exitflag, info = daqp.solve(
            p, cost, a, b, **kwargs,
            primal_tol=1e-9, dual_tol=1e-8, iter_limit=1000,
        )
        warm_retried = False
        if exitflag != 1 and kwargs:
            # A warm start whose active-set guess straddles the new constraint
            # boundary can fail where the identical cold problem solves. The
            # certificate rows are unchanged by the retry; only the numerical
            # path differs.
            solution, _fval, exitflag, info = daqp.solve(
                p, cost, a, b,
                primal_tol=1e-9, dual_tol=1e-8, iter_limit=1000,
            )
            warm_retried = True
        qp_ms = 1000 * (time.perf_counter() - start)
        variables = np.asarray(solution, dtype=np.float64)
        residual = max(0.0, float(np.max(a_raw @ variables - b_raw)))
        if exitflag != 1 or residual > _SOLVER_TOL:
            self.qp_failure_debug = {
                "a": a_raw.copy(), "b": b_raw.copy(), "p": p.copy(), "cost": cost.copy(),
                "solution": variables.copy(), "witness": witness.copy(), "vmin": vmin.copy(), "vmax": vmax.copy(),
                "q": np.asarray(state.q).copy(), "q_dot": np.asarray(state.q_dot).copy(),
                "q_reference": np.asarray(q_reference).copy(), "residual": float(residual), "exitflag": int(exitflag),
                "env_pairs": np.asarray(env_pair_labels), "env_rows": np.asarray(len(env_a)),
                "admitted_pairs": np.asarray(sorted("+".join(sorted(pair)) for pair in active_pairs)),
            }
            trace_path = os.environ.get("RC_QP_TRACE_NPZ")
            if trace_path and self._qp_trace:
                np.savez_compressed(trace_path, trace=np.asarray(self._qp_trace, dtype=object))
            finite = np.isfinite(a_raw).all() and np.isfinite(b_raw).all() and np.isfinite(p).all()
            degenerate = int((np.abs(a_raw).sum(axis=1) == 0).sum())
            raise RuntimeError(
                f"joint-rate QP failed: exitflag={exitflag}, residual={residual:g} "
                f"rows={a_raw.shape[0]} finite={finite} zero_rows={degenerate} "
                f"warm={self._qp_primal_start is not None} cold_retried={warm_retried} "
                f"b_range=({float(b_raw.min(initial=0)):.4g},{float(b_raw.max(initial=0)):.4g})"
            )
        self._qp_primal_start = variables.copy()
        u = variables[:6]
        target = q_reference + dt * u
        positions, rates = filtered_substeps(
            q_reference if self._filtered_target is None else self._filtered_target, target, self.limits,
        )
        sca_margin = float(sca_jets.values.min())
        env_margin = float(env_jets.values.min(initial=np.inf))
        servo = ServoEstimate(
            positions[-2].copy() if len(positions) > 1 else positions[-1].copy(),
            rates[-1].copy(), state.q - positions[-1], state.q_dot - rates[-1],
        )
        command = VPPCommand(
            target, u, (u - previous) / dt, float(gripper_norm),
            SafetyStatus(
                qp_ms, sca_margin, float("inf"), bool(np.any(np.isclose(u, vmin) | np.isclose(u, vmax))),
                bool(len(sca_b)), bool(len(env_b)), True, solver_status=f"daqp:{exitflag}",
                min_env_margin=env_margin if np.isfinite(env_margin) else None,
            ),
            float(_FLANGE_LEVER @ np.abs(u)), float(_ELBOW_LEVER @ np.abs(u)),
            float(box_margin), sca_margin, env_margin, residual, servo, positions[-1].copy(),
        )
        if commit:
            self._last_sent = target.copy()
            self._previous_rate = u.copy()
            self._filtered_target = positions[-1].copy()
            self._filtered_rate = rates[-1].copy()
            self._outstanding.append((self._command_seq, self._tick, target.copy()))
            self._command_seq += 1
        return qp_ms, command

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset()):
        self._active_scene = scene
        if self._scene is None:
            self.refresh(state, scene, allowed_contact_pairs, twist_cmd=twist_cmd)
        elif self._pairs != frozenset(allowed_contact_pairs):
            raise SceneSupportError("planner permissions require phase admission")
        self._scene.check(scene, state)
        try:
            self._receive(state)
        except CommandKernelError as exc:
            self.receiver_fault = str(exc)
            raise
        start = time.perf_counter()
        closure = float(getattr(twist_cmd, "gripper_norm", 0.0) or 0.0) if twist_cmd is not None else 0.0
        _qp_ms, command = self._solve_qp(state, self._twist(twist_cmd), commit=True, gripper_norm=closure)
        self.handoff_ms = (time.perf_counter() - start) * 1000
        return command

    def margins_at(self, q):
        if self._scene is None:
            raise SceneSupportError("servoJ scene is not admitted")
        width = np.zeros((1, 6))
        held = payload_hypothesis(self._active_scene)
        jets = self.laws[held is not None].jets(self._scene.context, np.asarray(q)[None], width)
        return np.array([jet.values.min(initial=np.inf) for jet in jets])
