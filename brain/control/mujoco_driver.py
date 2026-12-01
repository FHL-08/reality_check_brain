"""A 500 Hz servo driver for the official UR12e MuJoCo cell."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from brain.control.dq_kinematics import (
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    UR12E_TAU_MAX,
    UR12eDQKinematics,
)
from brain.control.engine_limits import engine_limits
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from brain.types import RobotState


@dataclass(frozen=True)
class ProtectiveStop:
    limit: str
    value: float
    time_s: float


class MujocoURDriver:
    """Advance official geometry by one servo and physics tick."""

    dt = UR_SERVO_DT

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        part_bodies: Mapping[str, int],
        servo: ServoJ,
        *,
        kinematics: UR12eDQKinematics | None = None,
        rigid_payload_body: str | None = None,
    ) -> None:
        engine_limits()
        from rc_engine.arm_limits import SafetyBox, SafetyMeter
        from rc_engine.embodiment import ARM_JOINTS, GRIPPER_ACTUATOR, GRIPPER_JOINT

        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
            raise ValueError("the UR servo model requires the implicitfast integrator")
        self.model, self.data, self.servo = model, data, servo
        joints = np.array([model.joint(name).id for name in ARM_JOINTS])
        self.qadr = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        transmissions = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
        self.actuators = np.array([
            np.flatnonzero(transmissions & (model.actuator_trnid[:, 0] == joint)).item() for joint in joints
        ])
        if not (
            np.all(model.actuator_forcelimited[self.actuators])
            and np.array_equal(model.actuator_forcerange[self.actuators], np.column_stack((-UR12E_TAU_MAX, UR12E_TAU_MAX)))
            and np.all(model.actuator_gear[self.actuators, 0] == 1.0)
        ):
            raise ValueError("official arm actuator transmissions or effort limits do not match the UR12e")
        self.gripper = model.actuator(GRIPPER_ACTUATOR).id
        self.gripper_pos = int(model.joint(GRIPPER_JOINT).qposadr[0])
        self.gripper_range = model.joint(GRIPPER_JOINT).range.copy()
        self.pads = np.array([model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")])
        self.pad_thickness = model.geom_size[self.pads, 2].sum()
        self.kinematics = UR12eDQKinematics.official_cell() if kinematics is None else kinematics
        self.box = SafetyBox(model)
        self.meter = SafetyMeter(model, part_bodies)
        if rigid_payload_body is not None:
            payload = model.body(rigid_payload_body).id
            mount = model.body("gripper/base_mount").id
            if model.body_parentid[payload] != mount or model.body_weldid[payload] != model.body_weldid[mount]:
                raise ValueError("force measurement requires a payload rigidly attached to the gripper mount")
            # The transducer encloses the rigid hand assembly. Its internal
            # reactions cancel and payload contacts with the cell count.
            self.meter.gripper_geom |= model.geom_bodyid == payload
        self._original_timestep = model.opt.timestep
        self._original_gain = model.actuator_gainprm[self.actuators].copy()
        self._original_bias = model.actuator_biasprm[self.actuators].copy()
        self._original_ctrllimited = model.actuator_ctrllimited[self.actuators].copy()
        # speedJ writes an equivalent force command through the same PD
        # actuator. The joint range applies to servoJ's real position target.
        servo.configure_actuators(model, self.actuators)
        self.reference = data.qpos[self.qadr].copy()
        self.speed_reference: np.ndarray | None = None
        self.stop: ProtectiveStop | None = None
        self.box_checks = 0

    def close(self) -> None:
        """Restore the cell's original motor settings before its scenario reset."""
        model = self.model
        model.opt.timestep = self._original_timestep
        model.actuator_gainprm[self.actuators] = self._original_gain
        model.actuator_biasprm[self.actuators] = self._original_bias
        model.actuator_ctrllimited[self.actuators] = self._original_ctrllimited

    def read(self) -> RobotState:
        data, q = self.data, self.data.qpos[self.qadr]
        closed, opened = self.gripper_range
        closure = (opened - data.qpos[self.gripper_pos]) / (opened - closed)
        left, right = self.pads
        normal = -data.geom_xmat[left].reshape(3, 3)[:, 2]
        aperture = max(0., normal @ (data.geom_xpos[right] - data.geom_xpos[left]) - self.pad_thickness)
        return RobotState(
            q, data.qvel[self.dofs], self.kinematics.fk_ee(q), closure, data.time,
            tau=data.actuator_force[self.actuators], servo_reference=self.reference, gripper_aperture_m=aperture,
        )

    def servoj(self, q: np.ndarray, *, gripper_closure: float | None = None, drop: bool = False) -> RobotState:
        target = self._joint_vector(q)
        if np.any((target < UR12E_Q_MIN) | (target > UR12E_Q_MAX)):
            raise ValueError("servoJ position is outside the model's joint range")
        self.speed_reference = None
        return self._step(self.reference if drop else target, None if drop else gripper_closure)

    def speedj(
        self, qdot: np.ndarray, acceleration: float, *, gripper_closure: float | None = None,
    ) -> RobotState:
        target = self._joint_vector(qdot)
        if not np.isfinite(acceleration) or acceleration <= 0:
            raise ValueError("speedJ requires positive leading-axis acceleration")
        if np.any(np.abs(target) > UR12E_Q_DOT_MAX):
            raise ValueError("speedJ target is outside the model's joint speed limit")
        speed = self.data.qvel[self.dofs] if self.speed_reference is None else self.speed_reference
        delta = target - speed
        peak = np.max(np.abs(delta))
        self.speed_reference = speed + delta * (self.dt * acceleration / max(peak, self.dt * acceleration))
        return self._step(self.data.qpos[self.qadr] + self.servo.lookahead_s * self.speed_reference, gripper_closure)

    @staticmethod
    def _joint_vector(value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (6,) or not np.isfinite(vector).all():
            raise ValueError("UR commands require six finite joint coordinates")
        return vector

    def _step(self, target: np.ndarray, closure: float | None) -> RobotState:
        from rc_engine.arm_limits import SAFETY_LIMITS, over_limit

        if closure is not None and not 0 <= closure <= 1:
            raise ValueError("gripper closure must be in [0, 1]")
        m, d = self.model, self.data
        if self.stop is None:
            self.reference = target.copy()
            if closure is not None:
                opened, closed = m.actuator_ctrlrange[self.gripper]
                d.ctrl[self.gripper] = opened + closure * (closed - opened)
        d.ctrl[self.actuators] = self.reference
        mujoco.mj_step(m, d)
        # Force data belong to the integrated tick's contact solve.
        safety = self.meter.measure(d)
        # Position and velocity checks use the endpoint of the 2 ms step.
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        if self.stop is None:
            self.box_checks += 1
            violation = self.box.check(d) or over_limit(dict(zip(SAFETY_LIMITS, safety, strict=True)))
            speed = np.abs(d.qvel[self.dofs])
            exceeded = np.flatnonzero(speed > UR12E_Q_DOT_MAX)
            if violation is None and exceeded.size:
                i = exceeded[0]
                violation = (f"speed:J{i + 1}", float(speed[i]))
            if violation is not None:
                self.stop = ProtectiveStop(*violation, d.time)
                # The simulated cabinet stops at the measured posture and
                # keeps drive power on until the episode is reset.
                self.reference = d.qpos[self.qadr].copy()
        return self.read()
