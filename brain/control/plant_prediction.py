"""Hold-reference plant predictions under a declared external torque bound."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from brain.control.engine_limits import EngineLimits
from brain.control.payload_bounds import PayloadBounds
from brain.control.plant_servo import AffineServo
from brain.control.rigid_dynamics import RigidToolInertia, christoffel
from brain.control.ur_servo import UR_SERVO_DT, ServoJ


@dataclass(frozen=True)
class PlantOutput:
    affine: np.ndarray
    witness_error: np.ndarray
    box_error: np.ndarray
    change_error: np.ndarray


@dataclass(frozen=True)
class PlantPrediction:
    position: PlantOutput
    velocity: PlantOutput
    torque: PlantOutput
    actuator_target: np.ndarray
    action_width: np.ndarray


class PlantPredictor:
    """Enclose the next action followed by a constant actuator reference."""

    def __init__(self, limits: EngineLimits, tool: RigidToolInertia, *, servoj: ServoJ | None = None) -> None:
        self.servoj = servoj
        self.tool = tool
        if servoj is None:
            from rc_engine.embodiment import ARM_KP, ARM_KV

            self.limits = limits
            self.kp, self.kv = np.asarray(ARM_KP), np.asarray(ARM_KV)
            self.substeps = round(limits.dt / limits.physics_dt)
            self.alpha = limits.physics_dt / limits.servo_lookahead_s
            decay = np.log1p(-self.alpha)
            # Sample until the filter leaves no more than one substep of
            # its initial error, then use the infinite-tail enclosure.
            self.horizon = max(self.substeps, int(np.ceil(np.log(self.alpha) / decay)))
        else:
            from brain.control.dq_kinematics import UR12E_Q_DOT_MAX

            self.limits = replace(
                limits, dt=UR_SERVO_DT, physics_dt=UR_SERVO_DT,
                joint_step_cap=float(UR12E_Q_DOT_MAX.max() * UR_SERVO_DT),
                servo_lookahead_s=servoj.lookahead_s, servo_lead_s=np.zeros(6),
            )
            self.kp, self.kv = servoj.stiffness, servoj.damping
            self.substeps, self.alpha = 1, 1.0
            self.horizon = int(np.ceil(servoj.lookahead_s / UR_SERVO_DT))
            # This only chooses where to split the prefix and tail
            # calculations. The Lyapunov metric proves the tail.
            decay = -UR_SERVO_DT / servoj.lookahead_s
        self.prefix_steps = int(np.ceil(np.log(np.sqrt(np.finfo(float).eps)) / decay))

    def predict(
        self,
        q: np.ndarray,
        velocity: np.ndarray,
        filtered: np.ndarray,
        reference: np.ndarray,
        action_width: np.ndarray,
        external_torque: np.ndarray,
        payload: PayloadBounds | None = None,
    ) -> PlantPrediction:
        local = self.tool.local(q)
        servo = AffineServo(
            local.mass, self.kp, self.kv, self.limits.physics_dt, self.alpha,
            velocity_feedforward=self.servoj is None,
        )
        path = servo.predict(
            q, velocity, filtered, reference, np.zeros(6), self.substeps, self.horizon,
            coriolis=christoffel(local.gradient),
        )
        witness_width = np.zeros_like(action_width)
        witness, witness_force = local.servo_tube(servo, path, q, velocity, witness_width, external_torque, payload)
        witness_tail, witness_tail_force = local.terminal_tube(
            servo, path, q, witness_width, witness[-1], external_torque, self.prefix_steps, np.zeros(18),
            payload,
        )
        for _ in range(np.finfo(float).nmant):
            try:
                box, _ = local.servo_tube(servo, path, q, velocity, action_width, external_torque, payload)
                box_tail, _ = local.terminal_tube(
                    servo, path, q, action_width, box[-1], external_torque, self.prefix_steps, witness_tail,
                    payload,
                )
                difference, difference_tail = local.difference_tube(
                    servo, path, q, velocity, action_width, witness, witness_force, box,
                    witness_tail, witness_tail_force, box_tail, self.prefix_steps, payload,
                )
                break
            except (ValueError, np.linalg.LinAlgError):
                # Find the domain on which the interval dynamics are
                # provable before forming any QP rows.
                action_width = action_width / 2
        else:
            raise ValueError("no action box satisfies the local rigid plant model")

        def with_tail(samples, equilibrium, start_error, box_error, change_error, tail_start, tail_box, tail_change):
            return PlantOutput(
                np.concatenate((samples, equilibrium[None])),
                np.vstack((start_error, tail_start)),
                np.vstack((box_error, tail_box)),
                np.vstack((change_error, tail_change)),
            )

        def torque_error(error):
            return self.kp * error[..., :6] + self.kv * error[..., 6:12] / servo.dt

        zero = np.zeros_like(path.equilibrium)
        position = with_tail(
            path.position, path.equilibrium, witness[1:, :6], box[1:, :6], difference[1:, :6],
            witness_tail[:6], box_tail[:6], difference_tail[:6],
        )
        velocity_output = with_tail(
            path.velocity, zero,
            witness[1:, 6:12] / servo.dt, box[1:, 6:12] / servo.dt, difference[1:, 6:12] / servo.dt,
            witness_tail[6:12] / servo.dt, box_tail[6:12] / servo.dt, difference_tail[6:12] / servo.dt,
        )
        effort = with_tail(
            path.torque, zero, torque_error(witness[:-1]), torque_error(box[:-1]), torque_error(difference[:-1]),
            torque_error(witness_tail) + self.kp * witness_tail[12:],
            torque_error(box_tail) + self.kp * box_tail[12:],
            torque_error(difference_tail) + self.kp * difference_tail[12:],
        )
        actuator_targets = path.target[:self.substeps].copy()
        if self.servoj is None:
            actuator_targets[:, :, 1:] += np.diag(self.kv / self.kp)
        actuator_targets = np.concatenate((actuator_targets, path.reference[None]))
        return PlantPrediction(position, velocity_output, effort, actuator_targets, action_width)
