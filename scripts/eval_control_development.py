"""Closed-loop production-controller certification episodes in Modal CPU containers."""

from __future__ import annotations

import gzip
import json
import os
import time
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import modal
import numpy as np
import torch

from scripts.eval_control_modal import (
    CONTAINER_LIMIT,
    DATA,
    PACK,
    POPULATIONS,
    REMOTE_PACK,
    ROOT,
    app,
    image,
    score_shard,
    track_b_job,
    volume,
)

if modal.is_local():
    image = image.add_local_file(PACK / "PUBLISHED_FROM", f"{REMOTE_PACK}/PUBLISHED_FROM")
    for name in ("scripts/eval_control_modal.py", "scripts/eval_control_development.py"):
        image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")

PROTOCOL = "production-vpp-live-v4"
CPU_PER_CONTAINER = 2
TIMING_BINS = 1001  # 0.1 ms bins, with the last bin collecting >=100 ms.
NEAR_THRESHOLD_LOGIT = 0.20067


def _hash_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _production_artifacts():
    from brain.control.servo_safety import MODEL_DIR

    result = {}
    for held in (False, True):
        directory = MODEL_DIR / ("held" if held else "unladen")
        cuts = json.loads((directory / "cuts.json").read_text())
        result[held] = {
            "cuts": cuts,
            "hashes": {kind: _hash_file(directory / f"{kind}.pt") for kind in ("env", "sca")},
            "fit_seeds": set().union(*(torch.load(directory / f"{kind}.pt", weights_only=True, map_location="cpu")["fit_seeds"]
                                       for kind in ("env", "sca"))),
        }
    return result


def _decode_covariance(encoded, size):
    row, col = np.triu_indices(size)
    cov = np.zeros((size, size))
    cov[row, col] = cov[col, row] = encoded * np.abs(encoded)
    cov = (cov + cov.T) / 2
    # The audit distribution stores signed square roots in float32. Squaring
    # them can lose positive semidefiniteness by a few ulps when the sampled
    # covariance is nearly singular. Pad below that quantization scale; the
    # added posterior uncertainty is orders of magnitude below the millimetre
    # and degree scale variances being certified.
    scale = max(float(np.max(np.abs(cov))), np.finfo(np.float32).tiny)
    padding = 4 * np.finfo(np.float32).eps * scale
    minimum = float(np.linalg.eigvalsh(cov)[0])
    if minimum < 0:
        cov += np.eye(size) * (padding - minimum)
    return cov


def _audit_scene(scene_features, rank, copies, drift, carried):
    """Rebuild the production scene contract with exact catalogue identities."""
    from eval_control_env_labels import _ranked_parts
    from rc_engine.tasks.tabletop import KIT
    from scipy.spatial.transform import Rotation

    from brain.control.env_viability import SCENE_TYPES, SceneObject, TablePlane, ViabilityScene
    from brain.types import PoseSE3

    table, fixture, *part_rows = scene_features
    sign = np.array([1, 1, 1, -1])
    plane = TablePlane(table[:3], -table[3], _decode_covariance(table[9:19], 4) * np.outer(sign, sign))

    def decode(row, name, kind, catalogue_id=None, object_drift=0.):
        x, y = row[3:9].reshape(2, 3)
        rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
        return SceneObject(
            name, kind, PoseSE3(row[:3], rotation.as_quat()), _decode_covariance(row[9:30], 6),
            object_drift, catalogue_id,
        )

    objects = [decode(fixture, "fixture", "fixture")]
    parts = _ranked_parts(KIT, rank, copies)
    families = len(SCENE_TYPES) - 2
    for index, (part, row) in enumerate(zip(parts, part_rows, strict=True)):
        copy = index // families
        name = part.shape if copies == 1 else f"{part.shape}_{copy}"
        objects.append(decode(row, name, part.shape, part.part_id, drift))
    held_parts = ()
    if carried is not None:
        part, transform, _ = carried
        payload = SceneObject(
            "payload", part.shape, PoseSE3(np.zeros(3), np.array([0., 0., 0., 1.])), np.zeros((6, 6)),
            catalogue_id=part.part_id,
        )
        objects.append(payload)
        grasp_pose, grasp_covariance = transform
        held_parts = (SimpleNamespace(
            object_id="payload", T_hand_object=np.asarray(grasp_pose).copy(),
            pose_covariance=np.asarray(grasp_covariance).copy(), probability=1.,
        ),)
    return ViabilityScene(tuple(objects), plane, held_parts=held_parts)


def _histogram_add(hist, values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return
    indices = np.clip((values * 10).astype(int), 0, TIMING_BINS - 1)
    np.add.at(hist, indices, 1)


def _histogram_stats(hist, maximum):
    total = int(hist.sum())
    if not total:
        return []
    cumulative = np.cumsum(hist)
    return [float(np.searchsorted(cumulative, max(1, int(np.ceil(total * q / 100)))) / 10)
            for q in (50, 95, 99)] + [float(maximum)]


class ProductionVisits:
    """Drive one independent episode with the production controller and receiver model."""

    powered_hold = False
    episode_ticks = (240, 600)  # 0.48-1.2 s of actuator time.
    refresh_ticks = episode_ticks[1]  # Compatibility with the older label callback.

    def __init__(self, held, *, drop_every=43, servo_stiffness_scale=None, servo_damping_scale=None, actuator_delay_ticks=0,
                 control_cpu=None, refresh_cpu=None):
        self.held = held
        self.drop_every = drop_every
        self.control_cpu = control_cpu
        self.refresh_cpu = refresh_cpu
        self.servo_stiffness_scale = servo_stiffness_scale
        self.servo_damping_scale = servo_damping_scale
        self.actuator_delay_ticks = actuator_delay_ticks
        self.admission = Counter()
        self.terminations = Counter()
        self.records = []
        self.histograms = {name: np.zeros(TIMING_BINS, dtype=np.int64)
                           for name in ("compute", "qp", "receipt", "cycle", "refresh")}
        self.maxima = Counter()
        self.attempts = 0
        self.solver_failure_ticks = frozenset()
        self.probe_rejected_hold = False

    def start(self, model, data, part_bodies, carried):
        from brain.control.dq_kinematics import UR12eDQKinematics
        from brain.control.mujoco_driver import MujocoURDriver
        from brain.control.payload_bounds import rigid_payload_bounds
        from brain.control.ur_servo import ServoJ
        from brain.control.vpp_controller import VPPController

        if self.control_cpu is not None:
            os.sched_setaffinity(0, {self.control_cpu})
        self.kin = UR12eDQKinematics.official_cell()
        self.servo = ServoJ.cell_model()
        shapes = ("bolt", "nut", "washer")
        hypotheses = [SimpleNamespace(object_id=shape, T_hand_object=np.eye(4), pose_covariance=np.zeros((6, 6)),
                                      probability=1.) for shape in shapes]
        parts = [SimpleNamespace(id=shape, type_id=shape) for shape in shapes]
        disturbance = rigid_payload_bounds(
            SimpleNamespace(objects=parts, held_parts=hypotheses), self.kin.tcp_offset,
            np.linalg.norm(model.opt.gravity),
        ).gravity
        # This is the Round 4 production rollout configuration: adaptive refresh,
        # receiver target feedback, catalogue-payload disturbance reserve, without CPU pinning inside Modal.
        self.control = VPPController(self.kin, servoj=self.servo, refresh_cpu=self.refresh_cpu,
                                     disturbance_torque=disturbance)
        self.driver = MujocoURDriver(
            model, data, part_bodies, self.servo, kinematics=self.kin,
            rigid_payload_body=None if carried is None else carried[2],
            servo_stiffness_scale=self.servo_stiffness_scale,
            servo_damping_scale=self.servo_damping_scale,
            actuator_delay_ticks=self.actuator_delay_ticks,
        )

    def _desired_rate(self, q, rate, boundary_target):
        from brain.control.dq_kinematics import UR12E_Q_DOT_MAX

        if boundary_target is None:
            return np.clip(rate, -UR12E_Q_DOT_MAX, UR12E_Q_DOT_MAX)
        return np.clip((boundary_target - q) / self.servo.lookahead_s, -UR12E_Q_DOT_MAX, UR12E_Q_DOT_MAX)

    def _intent(self, q, rate, boundary_target, closure):
        from brain.types import TwistCommand

        desired = self._desired_rate(q, rate, boundary_target)
        twist = self.kin.jacobian(q) @ desired
        return TwistCommand(twist[:3], twist[3:], closure, "production certification episode")

    @staticmethod
    def _draw_grasp(rng, transform):
        from eval_control_env_labels import draw_grasp_posterior

        return draw_grasp_posterior(rng, transform)

    def _append_margin(self, record, q):
        # These are the production chart's certified margins: SCA, environment,
        # then SafetyBox. They are not another model or a separate audit controller.
        margins = np.asarray(self.control.margins_at(q), dtype=float)
        record["min_margin"] = min(record["min_margin"], float(margins[:2].min(initial=np.inf)))
        positive = margins[:2] > 0
        if positive.all() and margins[:2].min() <= NEAR_THRESHOLD_LOGIT:
            record["positive_band"] = True
        if (margins[:2] <= 0).any():
            record["nonpositive_margin"] = True

    def _observe_tick(self, record, state, label_live):
        from brain.control.vpp_controller import CommandKernelError

        if self.control.chart is not None:
            try:
                self.control.receive_receipt(state)
            except CommandKernelError as exc:  # receiver faults are solved as zero-alpha commands in step
                self.control.receiver_fault = str(exc)
        label_live()
        record["flange_peak_mps"] = max(record["flange_peak_mps"], self.driver.box.speed(self.driver.data))
        record["torque_peak_ratio"] = max(
            record["torque_peak_ratio"], float(np.max(np.abs(state.tau) / self.driver.model.actuator_forcerange[:6, 1]))
        )


    def _probe_rejected_hold(self, record, state, closure, label_live, ticks):
        """Replay the true plant under the constant acknowledged target."""
        start_q = state.q.copy()
        initial_speed = float(np.max(np.abs(state.q_dot)))
        hits = np.zeros(2, dtype=bool)
        for _ in range(ticks):
            state = self.driver.servoj(self.driver.reference, gripper_closure=closure)
            labelled = label_live()
            if labelled is not None:
                hits |= np.asarray(labelled, dtype=bool)
            if self.driver.stop:
                break
        record["rejection_probe"] = {
            "ticks": int(_ + 1),
            "entry_speed_radps": initial_speed,
            "travel_rad": float(np.max(np.abs(state.q - start_q))),
            "final_speed_radps": float(np.max(np.abs(state.q_dot))),
            "environment_contact": bool(hits[0]),
            "self_contact": bool(hits[1]),
            "protective_stop": "" if self.driver.stop is None else self.driver.stop.limit,
        }

    def run(self, data, scene, ticks, closure, rank, copies, rate, boundary_target, label_live, lead_ticks, episode_seed):
        import mujoco

        from brain.control.env_viability import SceneSupportError
        from brain.control.vpp_controller import CommandKernelError

        self.attempts += 1
        record = {
            "admitted": False, "ticks": 0, "control_attempts": 0, "late_commands": 0,
            "injected_drops": 0, "deadline_drops": 0, "catchup_repeats": 0, "receiver_repeats": 0,
            "protective_stop": "", "termination": "completed", "positive_band": False,
            "nonpositive_margin": False, "min_margin": np.inf, "flange_peak_mps": 0., "torque_peak_ratio": 0.,
            "refreshes": 0, "late_refreshes": 0, "rejected_refreshes": 0, "handoffs": 0,
            "lead_ticks": int(lead_ticks), "episode_seed": int(episode_seed), "solver_failures": 0,
            "repeat_burst": 0, "max_repeat_burst": 0,
            "lead_failure_tick": None, "initial_q": None, "initial_reference": None,
            "lead_q_tail": [], "lead_rate_tail": [], "lead_reference_tail": [],
            "solver_statuses": [], "command_alpha": [],
            "refresh_ms": [], "compute_ms": [], "qp_ms": [], "receipt_ms": [], "cycle_ms": [],
        }
        self.records.append(record)
        episode_rng = np.random.default_rng(episode_seed)
        carried = None
        if self.held:
            part, transform, body = self._carried
            carried = part, self._draw_grasp(episode_rng, transform), body
        audit_scene = _audit_scene(scene, rank, copies, self._drift(data), carried)

        encoder = self.driver.read()
        # Episodes are independent cabinet power cycles. Resetting MuJoCo does
        # not clear the driver latch or model a receiver target by itself. The
        # audited receiver starts powered with its current posture as the
        # acknowledged target.
        self.driver.stop = None
        self.driver.speed_reference = None
        self.driver.reference = encoder.q.copy()
        data.ctrl[self.driver.actuators] = encoder.q
        state = self.driver.read()
        record["initial_q"] = state.q.tolist()
        record["initial_reference"] = state.servo_reference.tolist()
        dt = self.control.limits.dt
        initial_q = state.q.copy()
        lead_failure_tick = -1
        try:
            lead_alpha = []
            lead_rate = []
            lead_goal = boundary_target
            if lead_goal is None:
                lead_goal = state.q.copy()
                sign = np.sign(state.q[0]) or 1.0
                lead_goal[0] -= sign * min(np.pi / 2, abs(state.q[0]) + 0.05)
            # Per-joint identification is a deliberate pre-certification
            # calibration segment. It is small, slow and documented as an
            # ASSUMED-safe maintenance motion; it is not certified evidence.
            # The certificate starts only after the moving-state admission below.
            identification_q = state.q.copy()
            record["identification_ticks"] = 0
            for joint in range(6):
                centre_sign = -1.0 if identification_q[joint] > (self.control.q_min[joint] + self.control.q_max[joint]) / 2 else 1.0
                amplitude = 0.02 * centre_sign
                frequency = 0.35 + 0.05 * joint
                for identification_tick in range(500):
                    target = identification_q.copy()
                    phase = 2 * np.pi * frequency * identification_tick * dt
                    target[joint] += amplitude * np.sin(phase)
                    state = self.driver.servoj(target, gripper_closure=closure)
                    self.control.observe(state)
                    record["identification_ticks"] += 1
                    if self.driver.stop:
                        break
                if self.driver.stop:
                    break
            if not self.driver.stop:
                for _ in range(100):
                    state = self.driver.servoj(identification_q, gripper_closure=closure)
                    self.control.observe(state)
                    if self.driver.stop:
                        break
            # The lead-in generates a representative servoJ skill trajectory.
            # It is not controller evidence and not deadline evidence: the
            # audited certificate begins when the independently selected cut
            # re-admits the measured moving state below. Command the receiver's
            # target directly at the task rate so the sampled speed distribution
            # does not depend on this host's refresh timing.
            for lead_tick in range(lead_ticks):
                desired = self._desired_rate(state.q, rate, lead_goal)
                from brain.control.servo_chart import speed_enclosure

                _, _, levers = speed_enclosure(self.kin, self.control.limits, state.q, np.zeros(6))
                cap = np.minimum(np.abs(rate), np.min(np.divide(
                    np.array([
                        self.control.limits.flange_mps,
                        self.control.limits.elbow_mps,
                        self.control.limits.tcp_mps,
                    ])[:, None],
                    levers, out=np.full_like(levers, np.inf), where=levers > 0,
                ), axis=0))
                desired = np.clip(desired, -cap, cap)
                lead_failure_tick = lead_tick
                target = state.servo_reference + dt * desired
                lead_alpha.append(1.0)
                lead_rate.append(float(np.max(np.abs(desired))))
                state = self.driver.servoj(target, gripper_closure=closure)
                # The direct skill lead-in is also the local servo excitation
                # segment. Adaptation observes the applied target and actuator
                # force but issues no command before certificate admission.
                self.control.observe(state)
                lead_q_tail = record["lead_q_tail"]
                lead_q_tail.append(state.q.tolist())
                del lead_q_tail[:-4]
                lead_rate_tail = record["lead_rate_tail"]
                lead_rate_tail.append(state.q_dot.tolist())
                del lead_rate_tail[:-4]
                lead_reference_tail = record["lead_reference_tail"]
                lead_reference_tail.append(state.servo_reference.tolist())
                del lead_reference_tail[:-4]
                if self.driver.stop:
                    break
            if self.driver.stop:
                raise CommandKernelError(f"protective stop: {self.driver.stop.limit}")
        except (CommandKernelError, SceneSupportError) as exc:
            record["lead_failure_tick"] = lead_failure_tick
            reason = "lead-in " + str(exc).split("\n", 1)[0]
            self.admission[reason] += 1
            if self.probe_rejected_hold and isinstance(exc, CommandKernelError):
                self._probe_rejected_hold(record, state, closure, label_live, ticks)
            self.control.reset()
            return None
        self.control.reset()
        record["entry_speed_radps"] = float(np.max(np.abs(state.q_dot)))
        record["lead_alpha_min_mean_max"] = [float(np.min(lead_alpha)), float(np.mean(lead_alpha)), float(np.max(lead_alpha))]
        record["lead_command_rate_max"] = float(np.max(lead_rate))
        record["lead_command_rate_mean"] = float(np.mean(lead_rate))
        record["lead_command_rate_tail"] = lead_rate[-10:]
        record["entry_desired_radps"] = 0.0
        record["entry_target_lag_rad"] = float(np.max(np.abs(state.servo_reference - state.q)))
        uncertainty = self.control.identification.current
        record["servo_uncertainty"] = {
            "stiffness_low": uncertainty.stiffness_low.tolist(),
            "stiffness_high": uncertainty.stiffness_high.tolist(),
            "damping_low": uncertainty.damping_low.tolist(),
            "damping_high": uncertainty.damping_high.tolist(),
            "delay_ticks": uncertainty.delay_ticks,
            "inflation": uncertainty.inflation,
            "updates": self.control.identification.updates,
            "inconsistencies": self.control.identification.inconsistencies,
        }
        from brain.types import TwistCommand

        cmd = TwistCommand(np.zeros(3), np.zeros(3), closure, "powered hold after skill lead-in")
        mujoco.mj_kinematics(self.driver.model, data)
        mujoco.mj_comPos(self.driver.model, data)
        mujoco.mj_collision(self.driver.model, data)
        label_live()
        try:
            self.control.refresh(state, audit_scene, twist_cmd=cmd)
        except (CommandKernelError, SceneSupportError) as exc:
            reason = str(exc).split("\n", 1)[0]
            self.admission[reason] += 1
            record["moving_reject_reason"] = reason
            record["moving_witness_excess_max"] = getattr(self.control, "entry_witness_excess_max", None)
            record["moving_witness_violations"] = getattr(self.control, "entry_witness_violations", None)
            record["moving_margins"] = (
                np.asarray(self.control.margins_at(state.q), dtype=float).tolist()
                if getattr(self.control, "_scene", None) is not None else None
            )
            if self.probe_rejected_hold and isinstance(exc, CommandKernelError):
                self._probe_rejected_hold(record, state, closure, label_live, ticks)
            self.control.reset()
            return None
        record["admitted"] = True
        self._append_margin(record, state.q)

        release = time.perf_counter()
        sim_tick = 0
        next_control_tick = 0
        try:
            while sim_tick < ticks:
                now = time.perf_counter()
                wall_tick = int(np.floor((now - release) / dt + 1e-9))
                if wall_tick > sim_tick:
                    # While the control thread is occupied or late, the receiver
                    # repeats its last acknowledged target on real actuator ticks.
                    missing = min(wall_tick, ticks) - sim_tick
                    for _ in range(missing):
                        state = self.driver.servoj(self.driver.reference, drop=True)
                        sim_tick += 1
                        record["ticks"] += 1
                        record["catchup_repeats"] += 1
                        record["repeat_burst"] += 1
                        record["max_repeat_burst"] = max(record["max_repeat_burst"], record["repeat_burst"])
                        self._observe_tick(record, state, label_live)
                        if self.driver.stop:
                            record["protective_stop"] = self.driver.stop.limit
                            record["termination"] = "protective_stop"
                            break
                    if self.driver.stop or sim_tick >= ticks:
                        break
                if sim_tick < next_control_tick:
                    state = self.driver.servoj(self.driver.reference, drop=True)
                    sim_tick += 1
                    record["ticks"] += 1
                    record["repeat_burst"] += 1
                    record["max_repeat_burst"] = max(record["max_repeat_burst"], record["repeat_burst"])
                    self._observe_tick(record, state, label_live)
                    if self.driver.stop:
                        record["protective_stop"] = self.driver.stop.limit
                        record["termination"] = "protective_stop"
                    continue

                target_time = release + sim_tick * dt
                while time.perf_counter() < target_time:
                    pass
                started = time.perf_counter()
                control_index = record["control_attempts"] + 1
                inject_solver = control_index in self.solver_failure_ticks
                original_solver = self.control._solver
                if inject_solver:
                    def crashed_solver(*args, **kwargs):
                        raise RuntimeError("injected solver crash")
                    self.control._solver = crashed_solver
                try:
                    command = self.control.step(state, cmd, scene=audit_scene)
                except (CommandKernelError, SceneSupportError) as exc:
                    record["termination"] = f"{type(exc).__name__}:{str(exc).splitlines()[0]}"
                    break
                finally:
                    self.control._solver = original_solver
                command_time = time.perf_counter()
                compute_ms = (command_time - started) * 1000
                finish_tick = int(np.floor((command_time - release) / dt + 1e-9))
                record["solver_failures"] += int(inject_solver)
                if len(record["solver_statuses"]) < 8:
                    record["solver_statuses"].append(command.safety.solver_status)
                    record["command_alpha"].append(command.safety.slack)
                injected = bool(self.drop_every and control_index % self.drop_every == 0)
                deadline_miss = finish_tick != sim_tick
                apply = not injected and not deadline_miss
                state = self.driver.servoj(
                    command.q_cmd, gripper_closure=command.gripper_norm, drop=not apply,
                )
                finished = time.perf_counter()
                record["repeat_burst"] = 0 if apply else record["repeat_burst"] + 1
                record["max_repeat_burst"] = max(record["max_repeat_burst"], record["repeat_burst"])
                record["control_attempts"] = control_index
                record["late_commands"] += int(deadline_miss)
                record["injected_drops"] += int(injected)
                record["deadline_drops"] += int(deadline_miss)
                record["compute_ms"].append(compute_ms)
                record["qp_ms"].append(command.safety.qp_ms)
                record["receipt_ms"].append((command_time - target_time) * 1000)
                record["cycle_ms"].append((finished - target_time) * 1000)
                sim_tick += 1
                record["ticks"] += 1
                next_control_tick = finish_tick + 1
                self._observe_tick(record, state, label_live)
                self._append_margin(record, state.q)
                if self.driver.stop:
                    record["protective_stop"] = self.driver.stop.limit
                    record["termination"] = "protective_stop"
                    break
        finally:
            record["travel_rad"] = float(np.max(np.abs(state.q - initial_q)))
            record["final_speed_radps"] = float(np.max(np.abs(state.q_dot)))
            self.terminations[record["termination"]] += 1
            record["receiver_repeats"] = self.control.dropped_ticks
            record["refreshes"] = len(self.control.refresh_times)
            record["late_refreshes"] = self.control.late_refreshes
            record["rejected_refreshes"] = self.control.rejected_refreshes
            record["handoffs"] = self.control.handoffs
            record["refresh_ms"] = list(self.control.refresh_times)
            for name in ("compute", "qp", "receipt", "cycle", "refresh"):
                values = record[f"{name}_ms"]
                _histogram_add(self.histograms[name], values)
                if values:
                    self.maxima[name] = max(self.maxima[name], max(values))
            self.control.reset()
        return self.driver.reference.copy()

    def _drift(self, data):
        # Moving loose objects use the same passive-slide displacement support as
        # the development audit. It is a declared input to the production scene contract.
        from eval_control_env_labels import SLIDE_MPS
        from rc_engine import cell

        gravity = np.linalg.norm(self.driver.model.opt.gravity)
        slope = np.arctan(np.sqrt(2) * 0.02 / np.linalg.norm(np.asarray(cell.TABLE["size"]) / 2))
        friction = self.driver.model.geom("table").friction[0]
        return SLIDE_MPS**2 / (gravity * (friction * np.cos(slope) - np.sin(slope)))

    @property
    def _carried(self):
        return self._carried_value

    @_carried.setter
    def _carried(self, value):
        self._carried_value = value

    def close(self):
        if hasattr(self, "control"):
            self.control.close()


# The label callback passes the carried tuple only to start(). Keep it there without
# leaking it into the scene decoder for unladen populations.
_original_start = ProductionVisits.start


def _start_with_carried(self, model, data, part_bodies, carried):
    self._carried = carried
    _original_start(self, model, data, part_bodies, carried)


ProductionVisits.start = _start_with_carried


def _population_name(population, held):
    return f"{'held' if held else 'unladen'}/{population}"


def _shard_path(run, population, held, boundary, index):
    prefix = "boundary" if boundary else "ordinary"
    return DATA / run / prefix / _population_name(population, held) / f"{index:06d}.json.gz"


def _write_shard(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(gzip.compress(json.dumps(payload).encode()))
    partial.replace(path)


def _read_shard(path, expected):
    try:
        payload = json.loads(gzip.decompress(path.read_bytes()).decode())
    except (OSError, EOFError, json.JSONDecodeError):
        return None
    if payload.get("protocol") != PROTOCOL or payload.get("metadata") != expected:
        raise ValueError(f"{path} was produced under a different certification protocol")
    return payload


@app.function(image=image, max_containers=CONTAINER_LIMIT, cpu=CPU_PER_CONTAINER, memory=3072, timeout=300,
              volumes={str(DATA): volume})
def episode_shard(run: str, population: str, index: int, count: int, seed: int, held: bool, boundary: bool,
                  min_ticks: int, max_ticks: int, drop_every: int):
    import sys

    sys.path.insert(0, "/opt/track-b/scripts")
    from eval_control_env_labels import label_scene_block

    from brain.control.engine_limits import engine_limits
    from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES

    engine_limits()
    expected = {
        "run": run, "population": population, "index": index, "count": count, "seed": seed, "held": held,
        "boundary": boundary, "ticks": [min_ticks, max_ticks], "drop_every": drop_every,
    }
    path = _shard_path(run, population, held, boundary, index)
    cached = _read_shard(path, expected) if path.exists() else None
    if cached is not None:
        return cached["summary"]

    ProductionVisits.episode_ticks = (min_ticks, max_ticks)
    visits = ProductionVisits(held, drop_every=drop_every)
    copies = 2 if held else 1
    rank = index % 6
    if held:
        from rc_engine.tasks.tabletop import KIT
        held_variant = len(KIT)
        rank = (index // held_variant + index) % 6
    started = time.perf_counter()
    try:
        data = label_scene_block(
            (index, count, seed, None, True, POPULATIONS[population], rank, True, copies, held),
            servoj=True, posterior_orientations=True, visit=visits, hard_boundaries=boundary,
            boundary_role="nut/forearm" if boundary and not held else "",
        )
    except RuntimeError as exc:
        raise RuntimeError(f"{population}/{index}, count={count}, seed={seed}: {exc}") from exc
    finally:
        visits.close()
    container_seconds = time.perf_counter() - started

    admitted = [record for record in visits.records if record["admitted"]]
    if len(admitted) != len(data["q"]):
        raise RuntimeError(f"admitted episode records do not align with labels: {len(admitted)} != {len(data['q'])}")
    contacts = data["collision"]
    if held:
        contacts = np.concatenate((contacts, data["payload_collision"][..., None]), axis=-1)
    catalogue = Counter({f"loose-rank-{rank}": len(admitted)})
    if held:
        catalogue.update(data["payload_type"].tolist())
    roles = (*ARM_CONTACT_GROUPS, "payload") if held else ARM_CONTACT_GROUPS
    kinds = [0, 1] + list(range(2, len(SCENE_TYPES))) * copies
    role_counts = {
        f"{kind}/{role}": int(contacts[:, np.asarray(kinds) == i, j].any(axis=1).sum())
        for i, kind in enumerate(SCENE_TYPES) for j, role in enumerate(roles)
    }
    environment = contacts.any(axis=(1, 2))
    sca = data["self_collision"]
    any_contact = environment | sca
    for record, env_hit, sca_hit, any_hit in zip(admitted, environment, sca, any_contact, strict=True):
        record["environment_contact"] = bool(env_hit)
        record["sca_contact"] = bool(sca_hit)
        record["any_contact"] = bool(any_hit)
    positive_band = np.array([record["positive_band"] for record in admitted], dtype=bool)
    band_contacts = int((positive_band & any_contact).sum()) if len(admitted) else 0
    summary = {
        "population": _population_name(population, held), "index": index, "attempts": count,
        "episodes": len(admitted), "admission": dict(visits.admission), "terminations": dict(visits.terminations),
        "environment": int(environment.sum()), "sca": int(sca.sum()), "any_contact": int(any_contact.sum()),
        "roles": role_counts, "catalogue": dict(catalogue),
        "positive_band": int(positive_band.sum()), "positive_band_contacts": band_contacts,
        "nonpositive_margin": sum(record["nonpositive_margin"] for record in admitted),
        "min_margin": min((record["min_margin"] for record in admitted), default=None),
        "ticks": sum(record["ticks"] for record in admitted),
        "control_attempts": sum(record["control_attempts"] for record in admitted),
        "late_commands": sum(record["late_commands"] for record in admitted),
        "injected_drops": sum(record["injected_drops"] for record in admitted),
        "deadline_drops": sum(record["deadline_drops"] for record in admitted),
        "catchup_repeats": sum(record["catchup_repeats"] for record in admitted),
        "receiver_repeats": sum(record["receiver_repeats"] for record in admitted),
        "protective_stops": sum(bool(record["protective_stop"]) for record in admitted),
        "flange_peak_mps": max((record["flange_peak_mps"] for record in admitted), default=0.),
        "torque_peak_ratio": max((record["torque_peak_ratio"] for record in admitted), default=0.),
        "travel_rad_min_mean_max": [
            min((record["travel_rad"] for record in admitted), default=0.),
            float(np.mean([record["travel_rad"] for record in admitted])) if admitted else 0.,
            max((record["travel_rad"] for record in admitted), default=0.),
        ],
        "low_travel_episodes": sum(record["travel_rad"] < 0.01 for record in admitted),
        "histograms": {name: hist.tolist() for name, hist in visits.histograms.items()},
        "timing_maxima_ms": dict(visits.maxima),
        "container_seconds": container_seconds, "cpu_per_container": CPU_PER_CONTAINER,
    }
    # Per-tick timing remains in the fixed-resolution histograms. Do not ship or
    # persist hundreds of redundant scalars for every episode.
    for episode in admitted:
        for name in ("compute_ms", "qp_ms", "receipt_ms", "cycle_ms", "refresh_ms"):
            episode.pop(name, None)
    payload = {"protocol": PROTOCOL, "metadata": expected, "summary": summary, "episodes": admitted}
    _write_shard(path, payload)
    return summary


def _upper(misses, n, alpha=.05):
    """Upper confidence bound for independent episodes with possibly unequal risks."""
    from scipy.optimize import brentq
    from scipy.special import rel_entr

    if n == 0:
        return None
    if misses == n:
        return 1.
    if misses == 0:
        return float(-np.expm1(np.log(alpha) / n))
    rate = misses / n
    return float(brentq(lambda p: rel_entr(rate, p) + rel_entr(1 - rate, 1 - p) + np.log(alpha) / n, rate, 1.))


def _validate_certification_inputs(seed, boundary_seed_offset=100_000):
    artifacts = _production_artifacts()
    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    forbidden = set()
    for held, item in artifacts.items():
        if item["cuts"]["pack"] != pack or item["cuts"]["held_part"] != held:
            raise ValueError("production model cuts do not match the installed pack and payload schema")
        if item["cuts"]["model_sha256"] != item["hashes"]:
            raise ValueError("production weights differ from their frozen calibration hashes")
        forbidden.update(item["cuts"]["calibration_seeds"])
        forbidden.update(item["fit_seeds"])
    seeds = {
        seed + aperture + 10 * int(held) + boundary_seed_offset * int(boundary)
        for boundary in (False, True) for held in (False, True) for aperture in range(len(POPULATIONS))
    }
    if seeds & forbidden:
        raise ValueError("certification seeds overlap training or calibration seeds")
    return artifacts


def _merge_summary(stats, summary):
    counters = {"admission", "terminations", "roles", "catalogue"}
    additive = {
        "attempts", "environment", "sca", "any_contact", "positive_band",
        "positive_band_contacts", "nonpositive_margin", "ticks", "control_attempts", "late_commands",
        "injected_drops", "deadline_drops", "catchup_repeats", "receiver_repeats", "protective_stops",
        "container_seconds",
    }
    maxima = {"flange_peak_mps", "torque_peak_ratio"}
    stats["episodes"] += summary["episodes"]
    for key in additive:
        stats[key] += summary[key]
    for key in maxima:
        stats[key] = max(stats[key], summary[key])
    if summary["min_margin"] is not None:
        stats["min_margin"] = summary["min_margin"] if stats["min_margin"] == np.inf else min(
            stats["min_margin"], summary["min_margin"]
        )
    for key in counters:
        stats[key].update(summary[key])
    stats["low_travel_episodes"] += summary["low_travel_episodes"]
    if summary["episodes"]:
        shard_travel = summary["travel_rad_min_mean_max"]
        if not stats.get("travel_extrema"):
            stats["travel_extrema"] = [shard_travel[0], shard_travel[2]]
        else:
            stats["travel_extrema"] = [min(stats["travel_extrema"][0], shard_travel[0]),
                                       max(stats["travel_extrema"][1], shard_travel[2])]
    for name, value in summary["timing_maxima_ms"].items():
        stats["timing_maxima_ms"][name] = max(stats["timing_maxima_ms"][name], value)
    for name, hist in summary["histograms"].items():
        stats["histograms"][name] += np.asarray(hist, dtype=np.int64)


def _new_stats():
    return Counter(
        episodes=0, attempts=0, environment=0, sca=0, any_contact=0, positive_band=0,
        positive_band_contacts=0, nonpositive_margin=0, ticks=0, control_attempts=0, late_commands=0,
        injected_drops=0, deadline_drops=0, catchup_repeats=0, receiver_repeats=0, protective_stops=0,
        container_seconds=0., flange_peak_mps=0., torque_peak_ratio=0., min_margin=np.inf,
    ) | {
        "roles": Counter(), "catalogue": Counter(), "admission": Counter(), "terminations": Counter(),
        "timing_maxima_ms": Counter(), "low_travel_episodes": 0, "travel_extrema": [],
        "histograms": {name: np.zeros(TIMING_BINS, dtype=np.int64) for name in ("compute", "qp", "receipt", "cycle", "refresh")},
    }


def _execute_phase(run, seed, boundary, target_episodes, max_attempts, shard_size, min_ticks, max_ticks,
                   drop_every, budget_hours, cost_state, wave_shards=3):
    """Run bounded waves until every load/aperture population reaches its target or a cap."""
    populations = [(pop, held) for held in (False, True) for pop in POPULATIONS]
    stats = {_population_name(pop, held): _new_stats() for pop, held in populations}
    next_index = {(pop, held): 0 for pop, held in populations}
    attempts = Counter()
    episodes = Counter()
    seeds = {}
    for pop, held in populations:
        seeds[_population_name(pop, held)] = seed + list(POPULATIONS).index(pop) + 10 * int(held) + 100_000 * int(boundary)

    done_cache = {(pop, held): set() for pop, held in populations}
    while True:
        work = []
        for pop, held in populations:
            key = _population_name(pop, held)
            if episodes[key] >= target_episodes or attempts[key] >= max_attempts:
                continue
            for _ in range(wave_shards):
                index = next_index[(pop, held)]
                while index in done_cache[(pop, held)]:
                    index += 1
                count = min(shard_size, max_attempts - attempts[key])
                if count <= 0:
                    break
                work.append((run, pop, index, count, seeds[key], held, boundary, min_ticks, max_ticks, drop_every))
                next_index[(pop, held)] = index + 1
                attempts[key] += count
        if not work:
            break
        worst_hours = len(work) * 300 * CPU_PER_CONTAINER / 3600
        if cost_state["hours"] + worst_hours > budget_hours:
            cost_state["stopped_for_budget"] = True
            break
        for summary in episode_shard.starmap(work, order_outputs=False):
            key = summary["population"]
            _merge_summary(stats[key], summary)
            episodes[key] += summary["episodes"]
            boot_allowance_seconds = 15.0
            cost_state["hours"] += (summary["container_seconds"] + boot_allowance_seconds) * summary["cpu_per_container"] / 3600
            cost_state["container_seconds"] += summary["container_seconds"]
            cost_state["function_cpu_seconds"] = cost_state.get("function_cpu_seconds", 0.) + (
                summary["container_seconds"] * summary["cpu_per_container"]
            )
            cost_state["boot_allowance_cpu_seconds"] = cost_state.get("boot_allowance_cpu_seconds", 0.) + (
                boot_allowance_seconds * summary["cpu_per_container"]
            )
            cost_state["cpu_hours_measured"] = cost_state["hours"]
            print(f"{key}: {episodes[key]}/{target_episodes} episodes, "
                  f"{cost_state['hours']:.3f} cpu-hours", flush=True)
            if cost_state["hours"] >= budget_hours:
                cost_state["stopped_for_budget"] = True
                break
        if cost_state["stopped_for_budget"]:
            break

    report = {}
    for key, table in stats.items():
        n = table["episodes"]
        roles = table["roles"]
        upper_roles = {role: _upper(misses, n) for role, misses in roles.items()}
        positive_n = table["positive_band"]
        report[key] = {
            **{k: v for k, v in table.items() if k not in {"roles", "catalogue", "admission", "terminations",
                                                           "histograms", "timing_maxima_ms", "travel_extrema"}},
            "travel_rad_min_max": table["travel_extrema"], "catalogue": dict(table["catalogue"]),
            "roles": dict(roles), "role_upper_95": upper_roles,
            "environment_upper_95": _upper(table["environment"], n),
            "sca_upper_95": _upper(table["sca"], n),
            "any_contact_upper_95": _upper(table["any_contact"], n),
            "any_contact_upper_bonferroni95": _upper(table["any_contact"], n, alpha=0.05 / len(stats)),
            "positive_band_upper_95": _upper(table["positive_band_contacts"], positive_n),
            "admission": dict(table["admission"]), "terminations": dict(table["terminations"]),
            "histograms": {name: hist.tolist() for name, hist in table["histograms"].items()},
            "timing_ms_p50_p95_p99_max": {
                name: _histogram_stats(table["histograms"][name], table["timing_maxima_ms"][name])
                for name in ("compute", "qp", "cycle", "refresh")
            },
        }
        if report[key]["min_margin"] == np.inf:
            report[key]["min_margin"] = None
    marginal_uppers = [table["any_contact_upper_95"] for table in report.values()]
    bonferroni_uppers = [table["any_contact_upper_bonferroni95"] for table in report.values()]
    incomplete = {
        key: {"episodes": table["episodes"], "target": target_episodes, "attempts": table["attempts"]}
        for key, table in stats.items() if table["episodes"] < target_episodes
    }
    return {"populations": report, "incomplete": incomplete, "boundary": boundary,
            "common_marginal_upper_95": max(marginal_uppers) if None not in marginal_uppers else None,
            "common_bonferroni_upper_95": max(bonferroni_uppers) if None not in bonferroni_uppers else None,
            "target_episodes_per_population": target_episodes, "max_attempts_per_population": max_attempts,
            "seeds": seeds}


@app.local_entrypoint()
@track_b_job
def certify(run: str, output: str, seed: int = 917341, target_episodes: int = 3000,
            max_attempts: int = 15000, shard_size: int = 128, boundary_target_episodes: int = 300,
            boundary_max_attempts: int = 2000, min_ticks: int = 240, max_ticks: int = 600,
            drop_every: int = 43, budget_container_hours: float = 24.0):
    """Run the unified ordinary and boundary production-controller certification."""
    artifacts = _validate_certification_inputs(seed)
    if not run.replace("-", "").isalnum() or min(shard_size, target_episodes, max_attempts, min_ticks) <= 0:
        raise ValueError("use an alphanumeric run name and positive episode bounds")
    if min_ticks > max_ticks or max_ticks > 1000:
        raise ValueError("episode tick bounds must be ordered and bounded")
    cost = {"hours": 0., "container_seconds": 0., "cpu_hours_measured": 0., "stopped_for_budget": False}
    ordinary = _execute_phase(run, seed, False, target_episodes, max_attempts, shard_size, min_ticks, max_ticks,
                              drop_every, budget_container_hours, cost)
    boundary = _execute_phase(run, seed, True, boundary_target_episodes, boundary_max_attempts, shard_size,
                              min_ticks, max_ticks, drop_every, budget_container_hours, cost)
    result = {
        "protocol": PROTOCOL, "run": run, "seed": seed, "pack": (PACK / "PUBLISHED_FROM").read_text().strip(),
        "model_sha256": {str(held): item["hashes"] for held, item in artifacts.items()},
        "configuration": {
            "controller": "brain.control.vpp_controller.VPPController",
            "receiver": "MuJoCoURDriver servoJ target feedback with repeated-target drops",
            "cpu_per_container": CPU_PER_CONTAINER, "max_containers": CONTAINER_LIMIT,
            "episode_ticks": [min_ticks, max_ticks], "drop_every_control_attempts": drop_every,
            "disturbance_torque": "round4 catalogue payload gravity envelope",
            "cpu_affinity": "none; Modal cpu=2 quota shared by control, physics and refresh worker",
            "payload_grasp": "noisy rigid grasp estimate with posterior covariance; true plant uses the synthetic transform",
        },
        "cost": cost, "ordinary": ordinary, "boundary": boundary,
    }
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
@track_b_job
def fill_unladen(run: str, output: str, seed: int = 917341, target_episodes: int = 3000,
                 open_episodes: int = 0, half_episodes: int = 0, closed_episodes: int = 0,
                 start_index: int = 118, shard_size: int = 128, max_new_attempts: int = 1024,
                 min_ticks: int = 240, max_ticks: int = 600, drop_every: int = 43,
                 budget_container_hours: float = 1.0, count_completed_only: bool = False):
    """Add independent ordinary unladen shards after an attempt-capped certification run."""
    _validate_certification_inputs(seed)
    current = {"open": open_episodes, "half": half_episodes, "closed": closed_episodes}
    if set(current) != set(POPULATIONS) or min(current.values()) < 0 or start_index < 0:
        raise ValueError("current episode counts must cover the ordinary aperture populations")
    cost = {"hours": 0., "container_seconds": 0., "cpu_hours_measured": 0., "stopped_for_budget": False,
            "function_cpu_seconds": 0., "boot_allowance_cpu_seconds": 0.}
    admitted = Counter()
    attempts = Counter()
    next_index = {pop: start_index for pop in POPULATIONS}
    summaries = []
    while True:
        work = []
        for pop in POPULATIONS:
            if current[pop] + admitted[pop] >= target_episodes or attempts[pop] >= max_new_attempts:
                continue
            count = min(shard_size, max_new_attempts - attempts[pop])
            index = next_index[pop]
            work.append((run, pop, index, count, seed + list(POPULATIONS).index(pop), False, False,
                         min_ticks, max_ticks, drop_every))
            next_index[pop] += 1
            attempts[pop] += count
        if not work:
            break
        worst_hours = len(work) * 300 * CPU_PER_CONTAINER / 3600
        if cost["hours"] + worst_hours > budget_container_hours:
            cost["stopped_for_budget"] = True
            break
        for summary in episode_shard.starmap(work, order_outputs=False):
            summaries.append(summary)
            completed = summary["terminations"].get("completed", 0) if count_completed_only else summary["episodes"]
            admitted[summary["population"].split("/", 1)[1]] += completed
            boot_allowance_seconds = 15.0
            cost["hours"] += (summary["container_seconds"] + boot_allowance_seconds) * summary["cpu_per_container"] / 3600
            cost["container_seconds"] += summary["container_seconds"]
            cost["function_cpu_seconds"] += summary["container_seconds"] * summary["cpu_per_container"]
            cost["boot_allowance_cpu_seconds"] += boot_allowance_seconds * summary["cpu_per_container"]
            cost["cpu_hours_measured"] = cost["hours"]
            print(f"{summary['population']}: +{admitted[summary['population'].split('/', 1)[1]]} fill episodes, "
                  f"{cost['hours']:.3f} cpu-hours", flush=True)

    result = {"protocol": PROTOCOL, "run": run, "purpose": "ordinary unladen attempt-cap fill",
              "seed": seed, "target_episodes": target_episodes, "start_index": start_index,
              "prior_episodes": current, "new_episodes": dict(admitted), "new_attempts": dict(attempts),
              "count_completed_only": count_completed_only,
              "next_index": next_index, "cost": cost, "summaries": summaries}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(output)


@app.local_entrypoint()
@track_b_job
def calibrate(run: str, output: str, held_part: bool = False, shards: int = 12):
    """Freeze per-role cuts using only small prefixes of existing label sets."""
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    rows = [(run, pop, index, None, pack, SERVOJ_BRAKE_POLICY) for pop in POPULATIONS for index in range(shards)]
    role, contact_role, sca, counts, calibration_seeds = None, None, -np.inf, Counter(), set()
    for population, count, item in score_shard.starmap(rows, order_outputs=False):
        if item["held"] != held_part or item["copies"] != (2 if held_part else 1):
            raise ValueError("calibration data do not match the payload and repeat-object configuration")
        role = np.asarray(item["role"]) if role is None else np.maximum(role, item["role"])
        contact_role = (np.asarray(item["contact_role"]) if contact_role is None
                        else np.maximum(contact_role, item["contact_role"]))
        sca = max(sca, item["sca"])
        counts[population] += count
        calibration_seeds.add(item["seed"])
    if held_part:
        pooled_contact_cut = contact_role.max()
        if not np.isfinite(pooled_contact_cut):
            raise ValueError("held calibration requires at least one contact")
        role = np.where(np.isfinite(contact_role), contact_role, pooled_contact_cut)
    hashes = {}
    for kind in ("env", "sca"):
        with Path(os.environ[f"TRACK_B_{kind.upper()}_MODEL"]).open("rb") as weight:
            hashes[kind] = file_digest(weight, "sha256").hexdigest()
    Path(output).write_text(json.dumps({"cuts": {"role": role.tolist(), "sca": sca}, "pack": pack,
                                       "model_sha256": hashes, "calibration": dict(counts), "held_part": held_part,
                                       "calibration_seeds": sorted(calibration_seeds)}, indent=2))
