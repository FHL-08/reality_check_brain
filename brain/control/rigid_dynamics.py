"""Trigonometric inertia bounds for the cell with a rigid tool configuration."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from brain.control.engine_limits import engine_limits
from brain.control.payload_bounds import PayloadBounds


def christoffel(gradient: np.ndarray) -> np.ndarray:
    """Convert [mass row, mass column, derivative axis] to Coriolis coefficients."""
    return 0.5 * (gradient + gradient.swapaxes(1, 2) - gradient.transpose(2, 0, 1))


def positive_inverse(gain: np.ndarray) -> np.ndarray:
    """Inverse of a nonsingular M-matrix, checked by positivity."""
    identity = np.eye(len(gain))
    inverse = np.linalg.solve(identity - gain, identity)
    if not np.isfinite(inverse).all() or np.any(inverse < 0):
        raise ValueError("local dynamics do not have a nonnegative comparison inverse")
    return inverse


@dataclass(frozen=True)
class LocalInertia:
    mass: np.ndarray
    gradient: np.ndarray
    hessian_bound: np.ndarray

    def mass_variation(self, width: np.ndarray) -> np.ndarray:
        return np.abs(self.gradient) @ width + (
            0.5 * np.einsum("ijkl,k,l->ij", self.hessian_bound, width, width)
        )

    def coriolis(self, velocity: np.ndarray) -> np.ndarray:
        return np.einsum("ijk,j,k->i", christoffel(self.gradient), velocity, velocity)

    def coriolis_variation(
        self, angle_width: np.ndarray, velocity: np.ndarray, velocity_width: np.ndarray
    ) -> np.ndarray:
        gradient_width = self.hessian_bound @ angle_width
        connection_width = 0.5 * (
            gradient_width + gradient_width.swapaxes(1, 2) + gradient_width.transpose(2, 0, 1)
        )
        v0 = np.abs(velocity)
        v_max = v0 + velocity_width
        vv_width = np.outer(velocity_width, v_max) + np.outer(v0, velocity_width)
        return (
            np.einsum("ijk,jk->i", np.abs(christoffel(self.gradient)), vv_width)
            + np.einsum("ijk,j,k->i", connection_width, v_max, v_max)
        )

    def torque_error(
        self,
        servo,
        angle_width: np.ndarray,
        initial_velocity: np.ndarray,
        velocity_width: np.ndarray,
        acceleration: np.ndarray,
        state_error: np.ndarray,
        external_torque: np.ndarray,
        payload: PayloadBounds | None,
    ) -> np.ndarray:
        """Enclose the force residual driving the frozen servo's error system."""
        mass_error = self.mass_variation(angle_width)
        other = external_torque
        if payload is not None:
            mass_error = mass_error + payload.mass_matrix
            v_max = np.abs(initial_velocity) + velocity_width
            other = external_torque + payload.gravity + np.einsum("ijk,j,k->i", payload.connection, v_max, v_max)
        inverse = np.abs(servo.gain) / servo.dt**2
        velocity_error = state_error[6:12] / servo.dt
        feedback_error = servo.kp * state_error[:6] + servo.kv * velocity_error
        forcing = (
            mass_error @ (acceleration + inverse @ feedback_error)
            + self.coriolis_variation(angle_width, initial_velocity, velocity_width)
            + other
        )
        # d = (M0 - M) a + C0 - C + external. The actual implicit
        # acceleration changes by (M0 + dt Kv)^-1 d. A nonnegative
        # inverse certifies the componentwise Neumann majorant.
        majorant = positive_inverse(mass_error @ inverse)
        return majorant @ forcing

    def servo_tube(
        self,
        servo,
        path,
        q: np.ndarray,
        v: np.ndarray,
        action_width: np.ndarray,
        external_torque: np.ndarray,
        payload: PayloadBounds | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate the torque residual and its accumulated ISS tube."""
        horizon = len(path.position)
        response = servo.force_response(horizon)
        forces = np.empty((horizon, 6))
        errors = np.zeros((horizon + 1, 18))
        q_base = np.column_stack((q, np.zeros((6, 6))))
        v_base = np.column_stack((v, np.zeros((6, 6))))
        for s in range(horizon):
            acceleration = (path.velocity[s] - v_base) / servo.dt
            errors_s = errors[s]
            angle_width = np.abs(q_base[:, 0] - q) + np.abs(q_base[:, 1:]) @ action_width + errors_s[:6]
            velocity_width = (
                np.abs(v_base[:, 1:]) @ action_width + errors_s[6:12] / servo.dt
            )
            forces[s] = self.torque_error(
                servo, angle_width, v_base[:, 0], velocity_width,
                np.abs(acceleration[:, 0]) + np.abs(acceleration[:, 1:]) @ action_width,
                errors_s, external_torque, payload,
            )
            errors[s + 1] = np.einsum("sij,sj->i", response[:s + 1], forces[s::-1])
            q_base = path.position[s]
            v_base = path.velocity[s]
        return errors, forces

    def terminal_tube(
        self,
        servo,
        path,
        q: np.ndarray,
        action_width: np.ndarray,
        error_at_last_step: np.ndarray,
        external_torque: np.ndarray,
        prefix_steps: int,
        minimum_radius: np.ndarray,
        payload: PayloadBounds | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Verify a forward-invariant error box around the held equilibrium."""
        final_state = np.vstack((
            path.position[-1] - path.equilibrium,
            servo.dt * path.velocity[-1],
            path.target[-1] - path.reference,
        ))
        initial, gain = servo.tail_gains(final_state, error_at_last_step, action_width, prefix_steps)
        equilibrium_radius = np.abs(path.equilibrium[:, 0] - q) + np.abs(path.equilibrium[:, 1:]) @ action_width
        radius = np.maximum(minimum_radius, initial + gain @ external_torque)
        inverse = np.abs(servo.gain) / servo.dt**2
        zero_state = np.zeros(18)
        zero_velocity = np.zeros(6)
        # The final inequality verifies this candidate independently of
        # the iteration used to find it. A failure admits no tail proof.
        for _ in range(np.finfo(float).nmant):
            pos, velocity, filtered = np.split(radius, 3)
            velocity = velocity / servo.dt
            nominal_acceleration = inverse @ (servo.kp * (pos + filtered) + servo.kv * velocity)
            residual = self.torque_error(
                servo, equilibrium_radius + pos, zero_velocity, velocity,
                nominal_acceleration, zero_state, external_torque, payload,
            )
            needed = np.maximum(minimum_radius, initial + gain @ residual)
            if np.all(needed <= radius):
                return radius, residual
            radius += 2 * np.maximum(needed - radius, 0)
        raise ValueError("local rigid dynamics do not admit a bounded terminal tube")

    def difference_tube(
        self,
        servo,
        path,
        q: np.ndarray,
        velocity: np.ndarray,
        width: np.ndarray,
        witness_error: np.ndarray,
        witness_force: np.ndarray,
        full_error: np.ndarray,
        witness_tail: np.ndarray,
        witness_tail_force: np.ndarray,
        full_tail: np.ndarray,
        prefix_steps: int,
        payload: PayloadBounds | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound the error of the change from the hold action under matched disturbances."""
        inverse = np.abs(servo.gain) / servo.dt**2
        connection = np.abs(christoffel(self.gradient))
        hessian = self.hessian_bound
        if payload is not None:
            connection = connection + payload.connection
            hessian = hessian + payload.inertia_hessian
        connection_rate = 0.5 * (hessian + hessian.swapaxes(1, 2) + hessian.transpose(2, 0, 1, 3))

        def gains(q_region, v_region, acceleration):
            mass = self.mass_variation(q_region)
            gradient = np.abs(self.gradient) + self.hessian_bound @ q_region
            if payload is not None:
                mass = mass + payload.mass_matrix
                gradient = gradient + payload.connection + payload.connection.swapaxes(0, 1)
            majorant = positive_inverse(mass @ inverse)
            position = np.einsum("ijk,j->ik", gradient, acceleration) + (
                np.einsum("ijkh,j,k->ih", connection_rate, v_region, v_region)
            )
            rate = 2 * (connection + connection_rate @ q_region) @ v_region
            return majorant @ mass, majorant @ position, majorant @ rate

        def feedback(r):
            return servo.kp * r[:6] + servo.kv * r[6:12] / servo.dt

        n = len(path.position)
        response = servo.force_response(n)
        forces = np.empty((n, 6))
        changes = np.zeros((n + 1, 18))
        q0 = np.column_stack((q, np.zeros((6, 6))))
        v0 = np.column_stack((velocity, np.zeros((6, 6))))
        for s in range(n):
            error = changes[s]
            dq = np.abs(q0[:, 1:]) @ width
            dv = np.abs(v0[:, 1:]) @ width
            q_region = np.abs(q0[:, 0] - q) + dq + full_error[s, :6]
            v_region = np.abs(v0[:, 0]) + dv + full_error[s, 6:12] / servo.dt
            acceleration = (path.velocity[s] - v0) / servo.dt
            a_witness = np.abs(acceleration[:, 0]) + inverse @ (feedback(witness_error[s]) + witness_force[s])
            mass, angle, rate = gains(q_region, v_region, a_witness)
            forces[s] = (
                mass @ (np.abs(acceleration[:, 1:]) @ width + inverse @ feedback(error))
                + angle @ (dq + error[:6])
                + rate @ (dv + error[6:12] / servo.dt)
            )
            changes[s + 1] = np.einsum("sij,sj->i", response[:s + 1], forces[s::-1])
            q0, v0 = path.position[s], path.velocity[s]

        equilibrium = path.equilibrium[:, 1:]
        q_region = np.abs(path.equilibrium[:, 0] - q) + np.abs(equilibrium) @ width + full_tail[:6]
        v_region = full_tail[6:12] / servo.dt
        a_witness = inverse @ (feedback(witness_tail) + servo.kp * witness_tail[12:] + witness_tail_force)
        mass, angle, rate = gains(q_region, v_region, a_witness)
        deviation = np.vstack((
            path.position[-1, :, 1:] - equilibrium,
            servo.dt * path.velocity[-1, :, 1:],
            path.target[-1, :, 1:] - path.reference[:, 1:],
        ))
        start, gain = servo.tail_gains(
            np.column_stack((np.zeros(18), deviation)), changes[-1], width, prefix_steps,
        )
        torque_gain = mass @ inverse
        stiffness = torque_gain * servo.kp
        damping = (torque_gain * servo.kv + rate) / servo.dt
        coupling = np.column_stack((stiffness + angle, damping, stiffness))
        tail = positive_inverse(gain @ coupling) @ (start + gain @ angle @ (np.abs(equilibrium) @ width))
        return changes, tail


class RigidToolInertia:
    """Mass matrix for the official links at one fixed gripper configuration."""

    def __init__(
        self, gripper_q: np.ndarray | None = None, *, rigid_payload: tuple[str, np.ndarray] | None = None,
    ) -> None:
        engine_limits()
        from rc_engine.embodiment import robot_spec

        spec = robot_spec()
        if rigid_payload is not None:
            from rc_engine.embodiment import GRIPPERFRAME_POS, GRIPPERFRAME_QUAT
            from rc_engine.tasks.tabletop import KIT, PART_DENSITY

            part_id, hand_object = rigid_payload
            mount_hand = Rotation.from_quat(np.roll(GRIPPERFRAME_QUAT, -1))
            mount_object = mount_hand * Rotation.from_matrix(hand_object[:3, :3])
            part = spec.body("gripper/base_mount").add_body(
                name="inertial_payload",
                pos=GRIPPERFRAME_POS + mount_hand.apply(hand_object[:3, 3]),
                quat=np.roll(mount_object.as_quat(), 1),
            )
            part.explicitinertial = 1
            part.mass, part.ipos, part.fullinertia = KIT[part_id].mass_properties(PART_DENSITY)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.matrix = np.empty((self.model.nv, self.model.nv))
        if gripper_q is not None:
            self.data.qpos[6:] = gripper_q
        self.force_low, self.force_high = self.model.actuator_forcerange[:6].T.copy()
        self.control_low, self.control_high = self.model.actuator_ctrlrange[:6].T.copy()
        self.hessian_bound = self._inertia_hessian_bound()

    def mass_at(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_makeM(self.model, self.data)
        mujoco.mj_fullM(self.model, self.data, self.matrix)
        return self.matrix[:6, :6].copy()

    def _inertia_hessian_bound(self) -> np.ndarray:
        # M combines products of rigid-body Jacobian entries. To avoid
        # redundant rotations, form each body's Jacobian in its own frame.
        # Every angle then has Fourier degree <= 2. J1 is a common rigid
        # rotation of the whole chain, so kinetic energy is invariant to it.
        samples = 2 * np.pi * np.arange(5) / 5
        lattice = np.stack(np.meshgrid(*([samples] * 5), indexing="ij"), axis=-1)
        values = np.array([self.mass_at(np.r_[0.0, angles]) for angles in lattice.reshape(-1, 5)])
        values = values.reshape(5, 5, 5, 5, 5, 6, 6)
        amplitude = np.abs(np.fft.fftn(values, axes=tuple(range(5)), norm="forward")).reshape(-1, 6, 6)
        harmonics = np.abs(5 * np.fft.fftfreq(5))
        frequencies = np.stack(np.meshgrid(*([harmonics] * 5), indexing="ij"), axis=-1).reshape(-1, 5)
        hessian = np.zeros((6, 6, 6, 6))
        hessian[..., 1:, 1:] = np.einsum("nij,nk,nl->ijkl", amplitude, frequencies, frequencies)
        # Bound the numerical transform rounding as well as the coefficients.
        return hessian + np.finfo(float).eps * values.size * np.max(np.abs(values))

    def local(self, q: np.ndarray) -> LocalInertia:
        # Interpolate the odd part in each angle. For degree two, the
        # differences at pi/2 and pi/4 recover both sine coefficients.
        gradient = np.zeros((6, 6, 6))
        for i in range(1, 6):
            axis = np.eye(6)[i]
            half = (self.mass_at(q + np.pi / 2 * axis) - self.mass_at(q - np.pi / 2 * axis)) / 2
            quarter = (self.mass_at(q + np.pi / 4 * axis) - self.mass_at(q - np.pi / 4 * axis)) / 2
            gradient[..., i] = half + 2 * (quarter - half / np.sqrt(2))
        return LocalInertia(self.mass_at(q), gradient, self.hessian_bound)
