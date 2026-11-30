"""Offline dynamic braking labels from independent copies of the live cell state."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.special import logit

from brain.control.braking import brake
from brain.control.engine_limits import EngineLimits
from brain.control.servo_filter import filtered_substeps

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


class DynamicBrakeAudit:
    """Replay the actual motor update in a snapshot, including filter coasting."""

    def __init__(self, env, limits: EngineLimits) -> None:
        from rc_engine.embodiment import ARM_KP, ARM_KV

        self.env = env
        self.limits = limits
        self.feedforward = np.asarray(ARM_KV) / np.asarray(ARM_KP)
        self.data = mujoco.MjData(env.model)
        self.settle_ticks = int(
            np.ceil(
                np.log(np.sqrt(np.finfo(float).eps))
                / (
                    round(limits.dt / limits.physics_dt)
                    * np.log1p(-limits.physics_dt / limits.servo_lookahead_s)
                )
            )
        )

    def label(self, rate: np.ndarray, slew: np.ndarray, closure: float) -> DynamicBrakeLabel:
        from rc_engine.arm_limits import SAFETY_LIMITS, over_limit

        env, data = self.env, self.data
        mujoco.mj_copyData(data, env.model, env.data)
        dt = self.limits.dt
        reference, filtered = env.target.copy(), env.q_cmd.copy()
        control_min, control_max = env.ctrl_range[:6].T
        data.ctrl[env.grip_act] = env.grip_open_ctrl + closure * (env.grip_closed_ctrl - env.grip_open_ctrl)
        sca_contact = env_contact = tool_contact = False
        stop = None
        peak = 0.0
        steps = int(np.ceil(np.max(np.abs(rate) / slew))) + self.settle_ticks
        for _ in range(steps):
            rate = brake(rate, slew)
            values = np.clip(dt * rate, -self.limits.joint_step_cap, self.limits.joint_step_cap)
            target = np.clip(reference + values, control_min, control_max)
            scale, _, _ = env._speed.scale_step(reference, target - reference)
            reference = reference + scale * (target - reference)
            positions, _ = filtered_substeps(filtered, reference, self.limits)
            filtered = positions[-1]
            samples = np.zeros(len(SAFETY_LIMITS))
            for position in positions:
                data.ctrl[:6] = np.clip(
                    position + self.feedforward * scale * values / dt, control_min, control_max
                )
                mujoco.mj_step(env.model, data)
                samples += env._safety.measure(data)
                if stop is None and (hit := env._box.check(data)):
                    stop = hit[0]
                peak = max(peak, env._box.speed(data))
                for c in data.contact:
                    if c.dist < 0:
                        arm1, arm2 = env._robot_geom[c.geom]
                        tool1, tool2 = env.tool_geom[c.geom]
                        sca_contact |= bool(arm1 and arm2 and not (tool1 and tool2))
                        env_contact |= bool(arm1 != arm2)
                        tool_contact |= bool(tool1 and tool2)
            if env.enforce_safety_stop and stop is None:
                means = dict(zip(SAFETY_LIMITS, samples / len(positions), strict=True))
                if hit := over_limit(means):
                    stop = hit[0]
        return DynamicBrakeLabel(sca_contact, env_contact, tool_contact, stop, peak)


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
