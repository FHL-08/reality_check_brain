"""Offline dynamic braking labels from independent copies of the live cell state."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.special import logit

from brain.control.braking import brake
from brain.control.engine_limits import EngineLimits
from brain.control.env_viability import ARM_CONTACT_GROUPS, ContactPair
from brain.control.servo_filter import filtered_substeps
from brain.control.ur_servo import UR_SERVO_DT, ServoJ

# Both learned models use logit units. This band is five probability points
# around the nominal decision midpoint; it changes reporting only.
NEAR_THRESHOLD_LOGIT = float(logit(0.55))


@dataclass(frozen=True)
class DynamicBrakeLabel:
    self_contact: bool
    env_contact: bool
    tool_internal_contact: bool
    stop_reason: str | None
    flange_peak: float
    environment_pairs: frozenset[ContactPair]
    plant_path: np.ndarray
    opening_path: np.ndarray
    joint_min: np.ndarray
    joint_max: np.ndarray


def arm_contact_group(name: str) -> str:
    if name.startswith("gripper/"):
        return "gripper"
    if "wrist" in name or name in ("tool0", "flange"):
        return "wrist"
    if name == "forearm_link":
        return "forearm"
    if name == "upper_arm_link":
        return "upper_arm"
    return "shoulder"


class ServoBrakeReplay:
    """Drive the same filtered, clipped joint targets as the final engine."""

    def __init__(self, model, limits: EngineLimits) -> None:
        from rc_engine.arm_limits import SpeedScaler
        from rc_engine.embodiment import ARM_KP, ARM_KV

        self.model = model
        self.limits = limits
        self.scaler = SpeedScaler(model, limits.dt)
        self.lead = np.asarray(ARM_KV) / np.asarray(ARM_KP)
        self.control_min, self.control_max = model.actuator_ctrlrange[:6].T
        self.substeps = round(limits.dt / limits.physics_dt)
        self.settle_ticks = int(
            np.ceil(
                np.log(np.sqrt(np.finfo(float).eps))
                / (self.substeps * np.log1p(-limits.physics_dt / limits.servo_lookahead_s))
            )
        )

    def replay(self, data, reference, filtered, rate, slew, observe):
        """Sample the current plant and every subsequent braking substep."""
        steps = int(np.ceil(np.max(np.abs(rate) / slew))) + self.settle_ticks
        dt = self.limits.dt
        # mj_step computes the contacts at the start of each substep. Read
        # the last integrated state's contacts explicitly as well.
        for _ in range(steps):
            rate = brake(rate, slew)
            values = np.clip(dt * rate, -self.limits.joint_step_cap, self.limits.joint_step_cap)
            target = np.clip(reference + values, self.control_min, self.control_max)
            scale, _, _ = self.scaler.scale_step(reference, target - reference)
            reference = reference + scale * (target - reference)
            positions, _ = filtered_substeps(filtered, reference, self.limits)
            filtered = positions[-1]
            for position in positions:
                data.ctrl[:6] = np.clip(
                    position + self.lead * scale * values / dt, self.control_min, self.control_max
                )
                position_before_step = data.qpos.copy()
                mujoco.mj_step(self.model, data)
                observe(data, position_before_step, False)
        mujoco.mj_forward(self.model, data)
        observe(data, data.qpos, True)


class ServoJBrakeReplay:
    """Sample the 2 ms powered hold before applying any cabinet trip."""

    substeps = 1

    def __init__(self, model, servo: ServoJ) -> None:
        self.model = model
        servo.configure_actuators(model, np.arange(6))
        # Use a lookahead-scaled observation window. The label observes the
        # entire prefix and the terminal sample. The predictor's invariant
        # tail supplies a separate infinite-horizon enclosure.
        self.settle_ticks = int(np.ceil(-servo.lookahead_s * np.log(np.sqrt(np.finfo(float).eps)) / UR_SERVO_DT))

    def replay(self, data, reference, observe):
        data.ctrl[:6] = reference
        for _ in range(self.settle_ticks):
            position_before_step = data.qpos.copy()
            mujoco.mj_step(self.model, data)
            observe(data, position_before_step, False)
        mujoco.mj_forward(self.model, data)
        observe(data, data.qpos, True)


class DynamicBrakeAudit:
    """Replay the actual motor update in a snapshot, including filter coasting."""

    def __init__(self, env, limits: EngineLimits, *, servoj: ServoJ | None = None) -> None:
        self.env = env
        self.data = mujoco.MjData(env.model)
        self.replay = ServoBrakeReplay(env.model, limits) if servoj is None else ServoJBrakeReplay(env.model, servoj)
        object_ids = {env.model.body("fixture").id: "fixture"}
        object_ids.update({int(body): name for name, body in env.part_body.items()})
        self.objects = [object_ids.get(body) for body in env.model.geom_bodyid]
        self.objects[env.model.geom("table").id] = "table"
        self.groups = [arm_contact_group(env.model.body(body).name) for body in env.model.geom_bodyid]
        assert set(self.groups).issubset(ARM_CONTACT_GROUPS)

    def label(self, rate: np.ndarray, slew: np.ndarray, closure: float) -> DynamicBrakeLabel:
        from rc_engine.arm_limits import SAFETY_LIMITS, over_limit

        env, data = self.env, self.data
        mujoco.mj_copyData(data, env.model, env.data)
        data.ctrl[env.grip_act] = env.grip_open_ctrl + closure * (env.grip_closed_ctrl - env.grip_open_ctrl)
        sca_contact = env_contact = tool_contact = False
        stop = None
        peak = 0.0
        pairs: set[ContactPair] = set()
        path, openings = [], []
        samples = np.zeros(len(SAFETY_LIMITS))
        def observe(data, position_before_step, terminal):
            nonlocal sca_contact, env_contact, tool_contact, stop, peak
            path.append(position_before_step[:6].copy())
            openings.append(
                np.clip(
                    (position_before_step[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q),
                    0, 1,
                )
            )
            if stop is None and (hit := env._box.check(data)):
                stop = hit[0]
            peak = max(peak, env._box.speed(data))
            for c in data.contact:
                if c.dist < 0:
                    first, second = c.geom
                    arm1, arm2 = env._robot_geom[c.geom]
                    tool1, tool2 = env.tool_geom[c.geom]
                    sca_contact |= bool(arm1 and arm2 and not (tool1 and tool2))
                    env_contact |= bool(arm1 != arm2)
                    tool_contact |= bool(tool1 and tool2)
                    if arm1 != arm2:
                        robot, other = (first, second) if arm1 else (second, first)
                        if obj_id := self.objects[other]:
                            pairs.add(frozenset((self.groups[robot], obj_id)))
            if terminal:
                return
            samples[:] += env._safety.measure(data)
            if len(path) % self.replay.substeps == 0:
                means = dict(zip(SAFETY_LIMITS, samples / self.replay.substeps, strict=True))
                if env.enforce_safety_stop and stop is None and (hit := over_limit(means)):
                    stop = hit[0]
                samples.fill(0)

        if isinstance(self.replay, ServoJBrakeReplay):
            self.replay.replay(data, env.target, observe)
        else:
            self.replay.replay(data, env.target, env.q_cmd, rate, slew, observe)
        path = np.asarray(path)
        return DynamicBrakeLabel(
            sca_contact, env_contact, tool_contact, stop, peak, frozenset(pairs),
            path, np.asarray(openings), path.min(axis=0), path.max(axis=0),
        )


def save_brake_records(output, records, pack_sha, brake_policy):
    """Save variable-length current and future plant states without object arrays."""
    if not records:
        raise ValueError("no dynamic brake records were collected")
    traces = [label for _, _, _, _, label in records]
    sample_count = np.asarray([len(label.plant_path) for label in traces])
    pair_count = np.asarray([len(context) for _, _, context, _, _ in records])
    path = np.empty((len(records), sample_count.max(), 6), dtype=np.float32)
    opening = np.empty(path.shape[:2], dtype=np.float32)
    contexts = np.zeros((len(records), pair_count.max(), records[0][2].shape[1]), dtype=np.float32)
    contacts = np.zeros(contexts.shape[:2], dtype=bool)
    keys = [[""] * pair_count.max() for _ in records]
    for i, (_, _, context, pairs, label) in enumerate(records):
        n, p = sample_count[i], pair_count[i]
        path[i, :n], path[i, n:] = label.plant_path, label.plant_path[-1]
        opening[i, :n], opening[i, n:] = label.opening_path, label.opening_path[-1]
        contexts[i, :p] = context
        contacts[i, :p] = [pair in label.environment_pairs for pair in pairs]
        keys[i][:p] = ["/".join(sorted(pair)) for pair in pairs]
    np.savez_compressed(
        output,
        pack=pack_sha,
        brake_policy=brake_policy,
        episode=[episode for episode, _, _, _, _ in records],
        tick=[tick for _, tick, _, _, _ in records],
        sample_count=sample_count,
        pair_count=pair_count,
        path=path,
        opening=opening,
        context=contexts,
        pair=keys,
        environment_contact=contacts,
        environment_any_contact=[label.env_contact for label in traces],
        self_contact=[label.self_contact for label in traces],
        stop_reason=[label.stop_reason or "" for label in traces],
    )


def dynamic_counts(label: DynamicBrakeLabel, sca_margin: float, env_margin: float) -> dict[str, int]:
    output = {
        "snapshots": 1,
        "protective_stops": int(label.stop_reason is not None),
        "tool_internal_contact": int(label.tool_internal_contact),
    }
    if label.stop_reason is not None:
        output[f"stop:{label.stop_reason}"] = 1
    for name, collision, margin in (
        ("sca", label.self_contact, sca_margin),
        ("env", label.env_contact, env_margin),
    ):
        accepted = margin >= 0.0
        near = accepted and margin <= NEAR_THRESHOLD_LOGIT
        output.update(
            {
                f"{name}_accepted": int(accepted),
                f"{name}_false_viable": int(accepted and collision),
                f"{name}_near_accepted": int(near),
                f"{name}_near_false_viable": int(near and collision),
            }
        )
    return output
