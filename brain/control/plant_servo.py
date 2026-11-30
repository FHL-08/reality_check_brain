"""Affine implicitfast servo response and its bounded torque-input tube."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov


@dataclass(frozen=True)
class ServoPath:
    """Arrays have one constant column followed by six rate coefficients."""

    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray
    target: np.ndarray
    equilibrium: np.ndarray
    reference: np.ndarray


class AffineServo:
    """Frozen inertia, frozen bias, exact target filter, and unclipped PD."""

    def __init__(
        self, mass: np.ndarray, kp: np.ndarray, kv: np.ndarray, dt: float, alpha: float,
        *, velocity_feedforward: bool = True,
    ) -> None:
        self.dt = dt
        self.alpha = alpha
        self.kp = kp
        self.kv = kv
        self.velocity_feedforward = velocity_feedforward
        self.gain = dt**2 * np.linalg.solve(mass + dt * np.diag(kv), np.eye(6))
        # Use displacement per physics step as the velocity coordinate.
        # This gives all state coordinates the same units.
        p = self.gain * kp
        v = np.eye(6) - self.gain * (kv / dt)
        top = np.column_stack((np.eye(6) - p, v, (1 - alpha) * p))
        middle = np.column_stack((-p, v, (1 - alpha) * p))
        bottom = np.column_stack((np.zeros((6, 12)), (1 - alpha) * np.eye(6)))
        self.transition = np.vstack((top, middle, bottom))
        self.force_input = np.vstack((self.gain, self.gain, np.zeros((6, 6))))

    def predict(
        self,
        q: np.ndarray,
        v: np.ndarray,
        filtered: np.ndarray,
        reference: np.ndarray,
        bias: np.ndarray,
        substeps: int,
        horizon: int,
        coriolis: np.ndarray | None = None,
    ) -> ServoPath:
        h = self.dt * substeps
        zero = np.zeros((6, 6))
        rate = np.column_stack((np.zeros(6), np.eye(6)))
        target = np.column_stack((reference, h * np.eye(6)))
        # q_eq = r_next - Kp^-1 bias, v_eq = 0, f_eq = r_next.
        equilibrium = target.copy()
        equilibrium[:, 0] -= bias / self.kp
        shift = np.vstack((equilibrium, np.zeros_like(target), target))
        state = np.column_stack((np.r_[q, self.dt * v, filtered], np.vstack((zero, zero, zero)))) - shift
        command_force = self.force_input @ (self.kv[:, None] * rate)
        positions, velocities, torques, targets = [], [], [], []
        for index in range(horizon):
            driven = self.velocity_feedforward and index < substeps
            feedforward = rate if driven else np.zeros_like(rate)
            current = state + shift
            next_f = (1 - self.alpha) * current[12:] + self.alpha * target
            torques.append(
                self.kp[:, None] * (next_f - current[:6])
                + self.kv[:, None] * (feedforward - current[6:12] / self.dt)
            )
            state = self.transition @ state
            if coriolis is not None:
                velocity = current[6:12, 0] / self.dt
                state[:, 0] -= self.force_input @ np.einsum("ijk,j,k->i", coriolis, velocity, velocity)
            if driven:
                state += command_force
            current = state + shift
            positions.append(current[:6])
            velocities.append(current[6:12] / self.dt)
            targets.append(current[12:])
        return ServoPath(
            np.asarray(positions), np.asarray(velocities), np.asarray(torques), np.asarray(targets),
            equilibrium, target,
        )

    def force_response(self, horizon: int) -> np.ndarray:
        """Absolute impulse response, in state coordinates [q, dt*v, f]."""
        impulse = self.force_input
        response = np.empty((horizon, *impulse.shape))
        for i in range(horizon):
            response[i] = np.abs(impulse)
            impulse = self.transition @ impulse
        return response

    def tail_gains(
        self, state: np.ndarray, state_radius: np.ndarray, action_width: np.ndarray, prefix_steps: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound the homogeneous response and the infinite absolute force gain."""
        metric = solve_discrete_lyapunov(self.transition.T, np.eye(self.transition.shape[0]))
        transform = cholesky(metric)
        inverse = np.linalg.solve(transform, np.eye(len(transform)))
        contraction = np.linalg.norm(transform @ self.transition @ inverse, ord=2)
        if not contraction < 1.0:
            raise ValueError("held-reference servo is not contractive in the Lyapunov metric")
        axis = np.linalg.norm(inverse, axis=1)
        powers = np.empty((prefix_steps + 1, *self.transition.shape))
        powers[0] = np.eye(len(metric))
        stride = 1
        block = self.transition
        while stride <= prefix_steps:
            count = min(stride, prefix_steps + 1 - stride)
            powers[stride:stride + count] = powers[:count] @ block
            block = block @ block
            stride *= 2
        samples = powers[:-1]
        moved = samples @ state
        initial = (
            np.abs(moved[..., 0]) + np.abs(moved[..., 1:]) @ action_width + np.abs(samples) @ state_radius
        ).max(axis=0, initial=0)
        force_gain = np.abs(samples @ self.force_input).sum(axis=0)
        weighted = transform @ powers[-1]
        tail_state = weighted @ state
        initial_tail = (
            np.linalg.norm(tail_state[:, 0])
            + np.linalg.norm(tail_state[:, 1:], axis=0) @ action_width
            + np.linalg.norm(weighted, axis=0) @ state_radius
        )
        force_tail = np.linalg.norm(weighted @ self.force_input, axis=0) / (1 - contraction)
        return np.maximum(initial, axis * initial_tail), force_gain + np.outer(axis, force_tail)
