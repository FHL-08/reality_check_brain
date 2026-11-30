"""Affine implicitfast servo response and its bounded torque-input tube."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def matrix_powers(matrix: np.ndarray, count: int) -> np.ndarray:
    powers = np.empty((count + 1, *matrix.shape))
    powers[0] = np.eye(len(matrix))
    stride = 1
    block = matrix
    while stride <= count:
        length = min(stride, count + 1 - stride)
        powers[stride:stride + length] = powers[:length] @ block
        block = block @ block
        stride *= 2
    return powers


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
        return held_tail_bounds(
            matrix_powers(self.transition, prefix_steps), self.force_input, state, state_radius, action_width,
        )


def held_tail_bounds(
    powers: np.ndarray, force_input: np.ndarray, state: np.ndarray, state_radius: np.ndarray,
    action_width: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Componentwise infinite-horizon bounds from the powers A^0 .. A^N.

    With R = |A^N| (elementwise), |A^(mN + j)| <= R^m |A^j| for every m >= 0,
    so the componentwise supremum of the homogeneous response and the l1
    force gain over the infinite horizon are at most (I - R)^-1 times their
    values over the first N steps. The Neumann series is nonnegative exactly
    when the spectral radius of R is below one. Unlike a Lyapunov ball, the
    bound is componentwise and does not mix the slow position mode into the
    velocity coordinates.
    """
    remainder = np.abs(powers[-1])
    if not np.max(np.abs(np.linalg.eigvals(remainder))) < 1.0:
        raise ValueError("held-reference servo prefix does not contract componentwise")
    neumann = np.linalg.solve(np.eye(len(remainder)) - remainder, np.eye(len(remainder)))
    if np.any(neumann < 0):
        raise ValueError("held-reference servo tail has no nonnegative Neumann majorant")
    samples = powers[:-1]
    moved = samples @ state
    initial = (
        np.abs(moved[..., 0]) + np.abs(moved[..., 1:]) @ action_width + np.abs(samples) @ state_radius
    ).max(axis=0, initial=0)
    force_gain = np.abs(samples @ force_input).sum(axis=0)
    return neumann @ initial, neumann @ force_gain
