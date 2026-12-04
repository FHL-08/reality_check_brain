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
from brain.control.hard_barrier import BrakingChart, box_rows, braking_chart, learned_rows
from brain.control.rigid_dynamics import RigidToolInertia
from brain.control.servo_filter import ServoEstimate, filtered_substeps
from brain.control.servo_identification import ServoIdentification
from brain.control.servo_scenarios import ScenarioMargins, calibrate_scenario_margins, load_or_calibrate
from brain.control.servo_safety import MODEL_DIR, ServoSafety, payload_hypothesis
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from brain.types import SafetyStatus

DEFAULT_SCA_ENVELOPE_PATH = MODEL_DIR / "unladen" / "sca.pt"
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
                 sca_model_path=DEFAULT_SCA_ENVELOPE_PATH):
        gc.freeze()
        gc.disable()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics.official_cell()
        self.servo = servoj or ServoJ.cell_model()
        self.limits = _limits(self.servo)
        self.rate_cap = UR12E_Q_DOT_MAX.copy()
        self.slew = UR_SERVO_DT * UR12E_Q_DDOT_MAX
        self.q_min = np.maximum(self.limits.joint_min, self.kin.q_min)
        self.q_max = np.minimum(self.limits.joint_max, self.kin.q_max)
        sca_paths = {
            False: Path(sca_model_path),
            True: MODEL_DIR / "held" / "sca.pt",
        }
        self.laws = {held: ServoSafety(path) for held, path in sca_paths.items()}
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
        self._certified_tube = None
        self.last_env_query_ms = 0.0

    def _warm_compiled_paths(self):
        """Trigger numba JIT compilation outside the deadline clock."""
        try:
            from brain.control.fastpath import box_geometry, box_rows_kernel, jets_kernel
        except ImportError:
            return
        try:
            law = self.laws[False]
            envelope = next((m for m in law.models.values() if not m.fk_features), None)
            if envelope is not None:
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

    def refresh(self, state, scene, allowed_contact_pairs=frozenset(), *, twist_cmd=None, pair_force_limits=None):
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
        self._scene = law.bind(
            scene, allowed_contact_pairs, held, aperture, aperture_radius,
            pair_force_limits=pair_force_limits,
        )
        self._scene.check(scene, state)
        continuous = (
            self._stamp is not None
            and self._last_sent is not None
            and 0.0 < (state.timestamp - self._stamp) <= 2.5 * self.limits.dt
            and np.allclose(reference, self._last_sent, atol=1e-3)
        )
        if not continuous:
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
        self._certified_tube = None
        self._qp_primal_start = None
        self.chart = SimpleNamespace(reference_width=np.zeros(6), reference_rate=self.rate_cap.copy())
        capture_dir = os.environ.get("RC_CAPTURE_DIR")
        if capture_dir:
            self._capture(capture_dir, state, scene, held, aperture, aperture_radius)
        # Admission is feasibility of the same certified QP, not a separate mode.
        probe = self._solve_qp(state, self._scene_twist, commit=False, gripper_norm=closure)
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
            e0 = np.asarray(state.q, dtype=float) - reference
            v0 = np.asarray(state.q_dot, dtype=float)
            signed_center = (
                self.margins.position_decay_center[1] * e0
                + self.margins.velocity_decay_center[1] * v0
            )
            residual_radius = (
                self.margins.position_decay_radius[1] * np.abs(e0)
                + self.margins.velocity_decay_radius[1] * np.abs(v0)
                + self.margins.growth(speed, accel)
            )
            position = (
                np.maximum(0.0, signed_center + residual_radius),
                np.maximum(0.0, -signed_center + residual_radius),
            )
        return (
            position,
            self.margins.velocity(speed, accel),
            speed,
            accel,
        )

    def _physical_braking_chart(self, state, q_reference, ref_chart, witness, vmin, vmax, dt):
        """Propagate the measured signed tracking lag through the servo decay model.

        The signed tracking error e0 = q - r and velocity v0 are known state,
        propagated through the midpoint servo decay envelope over the braking
        and settling horizon. The statistical scenario margin covers only the
        residual: Θ-uncertainty in that decay plus calibrated unmodelled tail
        error. Intersecting with the shifted prior certified tube enforces
        forward nesting of the braking witness across consecutive ticks.
        """
        n_brake = len(ref_chart.q)
        phi_p_c = self.margins.position_decay_center
        phi_p_r = self.margins.position_decay_radius
        phi_v_c = self.margins.velocity_decay_center
        phi_v_r = self.margins.velocity_decay_radius
        witness_speed = float(np.max(np.abs(witness)))
        box_speed = float(np.max(np.maximum(np.abs(vmin), np.abs(vmax))))
        res_table, res_speed_slope = self.margins.tail_residual_envelope(witness_speed, box_speed)
        n_decay = len(phi_p_c)
        horizon = max(n_decay, n_brake)
        if horizon > n_decay:
            pad = horizon - n_decay
            phi_p_c = np.vstack((phi_p_c, np.repeat(phi_p_c[-1:], pad, axis=0)))
            phi_p_r = np.vstack((phi_p_r, np.repeat(phi_p_r[-1:], pad, axis=0)))
            phi_v_c = np.vstack((phi_v_c, np.repeat(phi_v_c[-1:], pad, axis=0)))
            phi_v_r = np.vstack((phi_v_r, np.repeat(phi_v_r[-1:], pad, axis=0)))
            res_table = np.vstack((res_table, np.repeat(res_table[-1:], pad, axis=0)))
            res_speed_slope = np.vstack((res_speed_slope, np.repeat(res_speed_slope[-1:], pad, axis=0)))

        e0 = np.asarray(state.q, dtype=float) - q_reference
        v0 = np.asarray(state.q_dot, dtype=float)
        step_c = 1.0 - phi_p_c
        step_pos = np.maximum(step_c, 0.0)
        step_neg = np.minimum(step_c, 0.0)
        dr_w = dt * ref_chart.rate
        abs_dr_w = np.abs(dr_w)
        dr_smin = dt * (ref_chart.rate_slope - ref_chart.rate_radius)
        dr_smax = dt * (ref_chart.rate_slope + ref_chart.rate_radius)

        q_mid = np.empty((horizon, 6), dtype=float)
        q_rad = np.empty((horizon, 6), dtype=float)
        smin = np.empty((horizon, 6), dtype=float)
        smax = np.empty((horizon, 6), dtype=float)
        rad_slope = np.empty((horizon, 6), dtype=float)
        for joint in range(6):
            q_mid[:, joint] = (
                q_reference[joint]
                + phi_p_c[:, joint] * e0[joint]
                + phi_v_c[:, joint] * v0[joint]
                + np.convolve(dr_w[:, joint], step_c[:, joint])[:horizon]
            )
            q_rad[:, joint] = (
                phi_p_r[:, joint] * abs(e0[joint])
                + phi_v_r[:, joint] * abs(v0[joint])
                + np.convolve(abs_dr_w[:, joint], phi_p_r[:, joint])[:horizon]
                + res_table[:, joint]
            )
            smin[:, joint] = (
                np.convolve(dr_smin[:, joint], step_pos[:, joint])[:horizon]
                + np.convolve(dr_smax[:, joint], step_neg[:, joint])[:horizon]
            )
            smax[:, joint] = (
                np.convolve(dr_smax[:, joint], step_pos[:, joint])[:horizon]
                + np.convolve(dr_smin[:, joint], step_neg[:, joint])[:horizon]
            )
            rad_slope[:, joint] = np.convolve(dr_smax[:, joint], phi_p_r[:, joint])[:horizon]

        # Offline sensitivity instrumentation only; must remain unset in production.
        if "RC_WIDTH_SCALE" in os.environ:
            scale_w = float(os.environ["RC_WIDTH_SCALE"])
            q_rad = q_rad * scale_w
            rad_slope = rad_slope * scale_w
            res_speed_slope = res_speed_slope * scale_w

        # Forward-invariant nesting: for the same fixed episode parameter in Θ,
        # the physical trajectory under witness = brake(u_{t-1}) lies in both
        # tick t's fresh residual tube and tick (t-1)'s shifted certified tube.
        if (
            self._certified_tube is not None
            and np.allclose(witness, brake(self._previous_rate, self.slew), atol=1e-12)
        ):
            prev_lo, prev_hi, prev_stop_lo, prev_stop_hi = self._certified_tube
            if len(prev_lo) > 1:
                pad = max(0, horizon - (len(prev_lo) - 1))
                sh_lo = np.vstack((prev_lo[1:], np.repeat(prev_stop_lo[None, :], pad, axis=0)))[:horizon]
                sh_hi = np.vstack((prev_hi[1:], np.repeat(prev_stop_hi[None, :], pad, axis=0)))[:horizon]
            else:
                sh_lo = np.repeat(prev_stop_lo[None, :], horizon, axis=0)
                sh_hi = np.repeat(prev_stop_hi[None, :], horizon, axis=0)
            fresh_lo = q_mid - q_rad
            fresh_hi = q_mid + q_rad
            inter_lo = np.maximum(fresh_lo, sh_lo)
            inter_hi = np.minimum(fresh_hi, sh_hi)
            valid = inter_lo <= inter_hi + 1e-9
            q_mid = np.where(valid, 0.5 * (inter_lo + inter_hi), q_mid)
            q_rad = np.where(valid, 0.5 * np.maximum(0.0, inter_hi - inter_lo), q_rad)

        # Clock-aligned dyadic partition: k=0 and k=1 are exact single ticks,
        # and every coarser boundary sits on a power-of-2 multiple of the
        # absolute tick clock so every segment (and the settling tail) at tick
        # t+1 maps to a strict subset of a single certified segment at tick t.
        tick_now = self._tick
        def _ceil_m(x, m):
            return ((x + m - 1) // m) * m
        def _floor_m(x, m):
            return (x // m) * m
        grid = [0]
        for idx in (1, 2):
            if idx < horizon:
                grid.append(idx)
        abs_cuts = []
        end_abs = _floor_m(tick_now + horizon - 1, 16)
        c8 = _ceil_m(tick_now + 32, 8)
        c16 = _ceil_m(tick_now + 96, 16)
        t_cur = _ceil_m(tick_now + 3, 4)
        while t_cur <= min(c8, end_abs):
            abs_cuts.append(t_cur)
            t_cur += 4
        t_cur = max(c8 + 8, _ceil_m(t_cur, 8))
        while t_cur <= min(c16, end_abs):
            abs_cuts.append(t_cur)
            t_cur += 8
        t_cur = max(c16 + 16, _ceil_m(t_cur, 16))
        while t_cur <= end_abs:
            abs_cuts.append(t_cur)
            t_cur += 16
        for t_abs in abs_cuts:
            k = t_abs - tick_now
            if 2 < k < horizon and k > grid[-1]:
                grid.append(k)
        tail_start = grid[-1]

        seg_q = []
        seg_rad = []
        seg_smin = []
        seg_smax = []
        seg_rslope = []
        seg_speed_slope = []
        seg_rate = []
        seg_rs = []
        seg_rr = []
        for start, stop in zip(grid[:-1], grid[1:], strict=True):
            if stop == start + 1:
                seg_q.append(q_mid[start])
                seg_rad.append(q_rad[start])
                seg_smin.append(smin[start])
                seg_smax.append(smax[start])
                seg_rslope.append(rad_slope[start])
                seg_speed_slope.append(res_speed_slope[start])
            else:
                lo_box = (q_mid[start:stop] - q_rad[start:stop]).min(axis=0)
                hi_box = (q_mid[start:stop] + q_rad[start:stop]).max(axis=0)
                seg_q.append(0.5 * (lo_box + hi_box))
                seg_rad.append(0.5 * (hi_box - lo_box))
                seg_smin.append(smin[start:stop].min(axis=0))
                seg_smax.append(smax[start:stop].max(axis=0))
                seg_rslope.append(rad_slope[start:stop].max(axis=0))
                seg_speed_slope.append(res_speed_slope[start:stop].max(axis=0))
            r_idx = min(start, n_brake - 1)
            seg_rate.append(ref_chart.rate[r_idx])
            seg_rs.append(ref_chart.rate_slope[r_idx])
            seg_rr.append(ref_chart.rate_radius[r_idx])

        # Settling tail box covering [tail_start, inf] and exact terminal rest.
        r_stop = ref_chart.q[-1]
        r_smin = ref_chart.q_slope[-1] - ref_chart.q_radius[-1]
        r_smax = ref_chart.q_slope[-1] + ref_chart.q_radius[-1]
        r_rad = res_table[-1]
        r_rslope = res_speed_slope[-1]
        if "RC_WIDTH_SCALE" in os.environ:
            r_rad = r_rad * float(os.environ["RC_WIDTH_SCALE"])
        tail_lo = np.minimum((q_mid[tail_start:] - q_rad[tail_start:]).min(axis=0), r_stop - r_rad)
        tail_hi = np.maximum((q_mid[tail_start:] + q_rad[tail_start:]).max(axis=0), r_stop + r_rad)
        seg_q.append(0.5 * (tail_lo + tail_hi))
        seg_rad.append(0.5 * (tail_hi - tail_lo))
        seg_smin.append(np.minimum(smin[tail_start:].min(axis=0), r_smin))
        seg_smax.append(np.maximum(smax[tail_start:].max(axis=0), r_smax))
        seg_rslope.append(rad_slope[tail_start:].max(axis=0))
        seg_speed_slope.append(np.maximum(res_speed_slope[tail_start:].max(axis=0), r_rslope))
        seg_rate.append(ref_chart.rate[min(tail_start, n_brake - 1)])
        seg_rs.append(ref_chart.rate_slope[min(tail_start, n_brake - 1)])
        seg_rr.append(ref_chart.rate_radius[min(tail_start, n_brake - 1)])

        seg_q.append(r_stop)
        seg_rad.append(r_rad)
        seg_smin.append(r_smin)
        seg_smax.append(r_smax)
        seg_rslope.append(np.zeros(6))
        seg_speed_slope.append(r_rslope)
        seg_rate.append(ref_chart.rate[-1])
        seg_rs.append(ref_chart.rate_slope[-1])
        seg_rr.append(ref_chart.rate_radius[-1])

        smin_arr = np.asarray(seg_smin)
        smax_arr = np.asarray(seg_smax)
        rslope_arr = np.asarray(seg_rslope)
        phys_chart = BrakingChart(
            np.asarray(seg_q),
            np.asarray(seg_rate),
            0.5 * (smin_arr + smax_arr),
            0.5 * (smax_arr - smin_arr) + rslope_arr,
            np.asarray(seg_rs),
            np.asarray(seg_rr),
            ref_chart.width,
        )
        tube_state = (
            q_mid, q_rad, smin, smax, rad_slope, res_speed_slope,
            r_stop, ref_chart.q_slope[-1], ref_chart.q_radius[-1], r_rad, r_rslope,
            tail_start,
        )
        return phys_chart, np.asarray(seg_rad), np.asarray(seg_speed_slope), tube_state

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
        upper_err, lower_err = position_error if isinstance(position_error, tuple) else (position_error, position_error)
        vmax = np.minimum(
            vmax,
            stoppable_rate(np.maximum(0, upper_gap - substep_travel - upper_err), self.slew, dt),
        )
        vmin = np.maximum(
            vmin,
            -stoppable_rate(np.maximum(0, lower_gap - substep_travel - lower_err), self.slew, dt),
        )
        witness = brake(previous, self.slew)
        witness = np.minimum(np.maximum(witness, vmin), vmax)
        ref_chart = braking_chart(q_reference, witness, vmin, vmax, self.slew, dt, 1)
        chart, position_profile, speed_slope, tube_state = self._physical_braking_chart(
            state, q_reference, ref_chart, witness, vmin, vmax, dt,
        )
        box_a, box_b, box_margin = box_rows(self.kin, self.limits, chart, witness, position_profile)
        held = payload_hypothesis(self._active_scene)
        law = self.laws[held is not None]
        active_pairs = getattr(self, "_pairs", frozenset())
        env_pair_labels = [
            f"{group}:{name}" for name in self._scene.names for group in law.groups
        ]
        eye = np.eye(6)
        speed_maximum = np.maximum(self.speed_rows @ vmax, self.speed_rows @ vmin)
        speed_active = speed_maximum > self.speed_bounds
        speed_rows = self.speed_rows[speed_active]
        rate_rows = np.vstack((eye, -eye, speed_rows))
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
        torque_rows_arr = np.asarray(torque_rows)
        torque_bounds_arr = np.asarray(torque_bounds)
        base_width = chart.width
        witness_variables = np.r_[witness, np.abs(witness - witness)]

        # Update live gripper opening & monotone-stroke uncertainty span in-place so settled
        # fingers are not penalized by an old opening/closing transition window.
        if held is None:
            m_open = 1.0 - float(state.gripper_norm)
        elif state.gripper_aperture_m is not None:
            m_open = float(state.gripper_aperture_m) / 0.14
        else:
            m_open = 1.0 - float(state.gripper_norm)
        cmd_open = 1.0 - float(gripper_norm)
        live_opening = 0.5 * (m_open + cmd_open)
        live_ap_rad_m = 0.5 * abs(cmd_open - m_open) * 0.14 + 0.002
        self._scene.geometry.update_aperture(live_opening, live_ap_rad_m)

        # Exact perceived-scene geometry at chart.q depends only on q (independent of
        # trust_scale), so evaluate signed distances, gradients, and kinematic Hessian
        # bounds ONCE per tick with stiffness upper bound from the active Θ box.
        stiffness_max = self.identification.current.stiffness_high * self.identification.nominal_stiffness
        full_jets_width = (
            position_profile
            + (chart.q_slope + chart.q_radius) * base_width
            + speed_slope * float(np.max(base_width))
        )
        env_eval = self._scene.geometry.evaluate_postures(chart.q, full_jets_width, stiffness_max)
        self.last_env_query_ms = float(env_eval["query_ms"])

        # Shrink the Taylor trust-region around the braking witness only when the
        # full one-tick action box inflates the SCA affine chord enough to push
        # the witness outside the linearized kernel; the QP epigraph bound t <= W
        # enforces the exact same shrunk trust region, preserving 100% soundness.
        trial_records = []
        for trust_scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
            trial_width = base_width * trust_scale
            trial_chart = BrakingChart(
                chart.q, chart.rate, chart.q_slope, chart.q_radius,
                chart.rate_slope, chart.rate_radius, trial_width,
            )
            max_speed_delta = float(np.max(trial_width))
            jets_width = position_profile + (trial_chart.q_slope + trial_chart.q_radius) * trial_width + speed_slope * max_speed_delta
            sca_jets = law.sca_jets(self._scene.sca_context, trial_chart.q, jets_width)
            sca_a, sca_b = learned_rows(sca_jets, trial_chart, witness, fixed_error=position_profile, speed_residual_slope=speed_slope)
            env_a, env_b, env_margin_val, worst_env_info = self._scene.geometry.qp_rows(
                env_eval, trial_chart, witness, position_profile, speed_residual_slope=speed_slope,
            )

            rows = [np.pad(rate_rows, ((0, 0), (0, 6)))]
            bounds = [np.r_[vmax, -vmin, self.speed_bounds[speed_active]]]
            rows.extend((np.column_stack((eye, -eye)), np.column_stack((-eye, -eye)), np.column_stack((np.zeros((6, 6)), eye))))
            bounds.extend((witness, -witness, trial_width))
            rows.extend((box_a, sca_a, env_a, torque_rows_arr))
            bounds.extend((box_b, sca_b, env_b, torque_bounds_arr))

            a_raw = np.asarray(np.vstack(rows), dtype=np.float64)
            b_raw = np.concatenate(bounds)
            if not (np.isfinite(a_raw).all() and np.isfinite(b_raw).all()):
                raise ValueError("QP requires finite constraints")
            witness_residual = a_raw @ witness_variables - b_raw
            witness_error = float(np.max(witness_residual))
            trial_records.append((
                trust_scale, trial_chart, sca_jets, sca_a, sca_b, env_a, env_b,
                env_margin_val, worst_env_info, a_raw, b_raw, witness_residual, witness_error,
            ))
            if witness_error <= 1e-7:
                chart = trial_chart
                break
        else:
            # If sub-millimeter facet-normal variation puts the braking witness slightly
            # outside b_raw (<= 0.5 mm) independent of trust_scale, keep the largest
            # non-degenerate trust_scale with matching witness error so DAQP can solve
            # directly into the strictly feasible certified interior a_raw @ x <= b_raw.
            if witness_error <= 5e-4:
                for rec in trial_records:
                    if rec[0] > 0.0 and rec[-1] <= witness_error + 1e-6:
                        (
                            trust_scale, chart, sca_jets, sca_a, sca_b, env_a, env_b,
                            env_margin_val, worst_env_info, a_raw, b_raw, witness_residual, witness_error,
                        ) = rec
                        break

        row_scale = np.linalg.norm(a_raw, axis=1)
        row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
        a = np.ascontiguousarray(a_raw / row_scale[:, None])
        b = np.ascontiguousarray(b_raw / row_scale)
        if self._qp_trace is not None:
            self._qp_trace.append({
                "a": a_raw.copy(), "b": b_raw.copy(), "witness": witness.copy(),
                "vmin": vmin.copy(), "vmax": vmax.copy(), "q": np.asarray(state.q).copy(),
                "q_dot": np.asarray(state.q_dot).copy(), "q_reference": np.asarray(q_reference).copy(),
                "witness_error": witness_error,
            })
        if witness_error > 5e-4:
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
            detail = ""
            if owner.startswith("env[") and worst_env_info is not None:
                wi = worst_env_info
                detail = (
                    f", pair={wi['pair']}, seg={wi['seg']}/{wi['n_seg']}, "
                    f"margin={wi['margin']:.5g}m, dist={wi['dist']:.5g}m, "
                    f"m_pose={wi['m_pose']:.5g}m, p_allow={wi['p_allow']:.5g}m, "
                    f"fl={wi['fl']:.5g}m, fq={wi['fq']:.5g}m, max_pos_err={wi['max_pos_err']:.4g}rad"
                )
            raise CommandKernelError(
                f"braking state outside certified command kernel, residual={witness_error:g}, row={owner}{detail}"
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
        if trust_scale == 0.0:
            # Feasible set is the exact singleton {u == witness, t == 0}.
            variables = witness_variables.copy()
            exitflag = 1
            warm_retried = False
            qp_ms = 0.0
            residual = max(0.0, witness_error)
        else:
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
        env_margin = float(env_margin_val)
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
            (
                q_mid, q_rad, smin, smax, rad_slope, res_speed_slope,
                r_stop, r_slope, r_qrad, r_rad, r_rslope, tail_start,
            ) = tube_state
            du = u - witness
            abs_du = np.abs(du)
            max_abs_du = float(np.max(abs_du))
            center_u = q_mid + 0.5 * (smin + smax) * du
            rad_u = q_rad + (0.5 * (smax - smin) + rad_slope) * abs_du + res_speed_slope * max_abs_du
            lo_u = center_u - rad_u
            hi_u = center_u + rad_u
            stop_u = r_stop + r_slope * du
            stop_rad_u = r_rad + r_qrad * abs_du + r_rslope * max_abs_du
            tail_lo_u = np.minimum(lo_u[tail_start:].min(axis=0), stop_u - stop_rad_u)
            tail_hi_u = np.maximum(hi_u[tail_start:].max(axis=0), stop_u + stop_rad_u)
            self._certified_tube = (lo_u, hi_u, tail_lo_u, tail_hi_u)
            self._last_sent = target.copy()
            self._previous_rate = u.copy()
            self._filtered_target = positions[-1].copy()
            self._filtered_rate = rates[-1].copy()
            self._outstanding.append((self._command_seq, self._tick, target.copy()))
            self._command_seq += 1
        return qp_ms, command

    def step(self, state, twist_cmd, *, scene, allowed_contact_pairs=frozenset(), pair_force_limits=None):
        self._active_scene = scene
        if self._scene is None:
            self.refresh(
                state, scene, allowed_contact_pairs,
                twist_cmd=twist_cmd, pair_force_limits=pair_force_limits,
            )
        elif self._pairs != frozenset(allowed_contact_pairs) or pair_force_limits is not None:
            self._pairs = frozenset(allowed_contact_pairs)
            self._scene.geometry.update_pair_force_limits(allowed_contact_pairs, pair_force_limits)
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
        q_arr = np.asarray(q, dtype=np.float64)[None]
        width = np.zeros((1, 6))
        held = payload_hypothesis(self._active_scene)
        sca_val = float(self.laws[held is not None].sca_jets(self._scene.sca_context, q_arr, width).values.min())
        stiffness_max = self.identification.current.stiffness_high * self.identification.nominal_stiffness
        ev = self._scene.geometry.evaluate_postures(q_arr, width, stiffness_max)
        env_val = float(ev["min_margin_per_u"][0])
        return np.array([sca_val, env_val], dtype=np.float64)
