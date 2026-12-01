"""Hard servoJ rows cached for multiple control ticks on one bounded domain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D, UR12E_Q_DOT_MAX
from brain.control.hard_barrier import box_geometry
from brain.control.plant_servo import AffineServo, held_tail_bounds, matrix_powers
from brain.control.ur_servo import UR_SERVO_DT

_RATE_SIGNS = np.vstack((np.eye(6), -np.eye(6)))


@dataclass(frozen=True)
class ServoChartRows:
    plant: np.ndarray
    reference: np.ndarray
    limits: np.ndarray


class ServoJChart:
    """Enclose any history of references inside one refresh interval.

    The nominal state is [q - anchor_reference, dt * qdot]. Its additive
    torque error bound is shared by every fast tick and hold continuation.
    """

    def __init__(
        self, inertia, servo, q, velocity, reference, reference_width,
        external_torque, refresh_ticks, payload=None, *, entry_radius=None,
    ) -> None:
        if refresh_ticks < 1:
            raise ValueError("servoJ chart requires a positive refresh interval")
        self.q = np.asarray(q, dtype=float).copy()
        self.reference = np.asarray(reference, dtype=float).copy()
        self.reference_width = np.asarray(reference_width, dtype=float).copy()
        self.kp, self.kv = servo.stiffness, servo.damping
        self.refresh_ticks = refresh_ticks
        self.elapsed = 0
        self.x = np.r_[self.q - self.reference, UR_SERVO_DT * velocity]
        self.entry = self.x.copy()
        self.entry_radius = np.zeros(12) if entry_radius is None else np.asarray(entry_radius).copy()
        self.applied_reference = self.reference.copy()
        self.lti = AffineServo(inertia.mass, self.kp, self.kv, UR_SERVO_DT, 1.0, velocity_feedforward=False)
        self.transition = self.lti.transition[:12, :12]
        self.force_input = self.lti.force_input[:12]
        self.position_input = self.force_input * self.kp
        prefix = int(np.ceil(-servo.lookahead_s * np.log(np.sqrt(np.finfo(float).eps)) / UR_SERVO_DT))
        # Use a lookahead-scaled prefix. The Neumann check independently
        # verifies contraction across the chosen block of steps.
        self.horizon = refresh_ticks + prefix
        self.powers = matrix_powers(self.transition, self.horizon)
        base, gain = held_tail_bounds(
            self.powers[:prefix + 1], self.force_input, self.x[:, None], self.entry_radius, np.empty(0),
        )
        force = np.asarray(external_torque, dtype=float).copy()
        inverse = np.abs(self.lti.gain) / UR_SERVO_DT**2
        equilibrium_offset = np.abs(self.reference - self.q)
        for _ in range(np.finfo(float).nmant):
            reachable = base + gain @ (self.kp * self.reference_width + force)
            position, velocity = reachable[:6], reachable[6:12] / UR_SERVO_DT
            nominal_acceleration = inverse @ (
                self.kp * (position + self.reference_width) + self.kv * velocity
            )
            needed = inertia.torque_error(
                self.lti, equilibrium_offset + position, np.zeros(6), velocity, nominal_acceleration,
                np.zeros(18), external_torque, payload,
            )
            if np.all(needed <= force):
                break
            force += 2 * np.maximum(needed - force, 0)
        else:
            raise ValueError("servoJ refresh interval has no certified inertia tube")
        self.state_width = reachable[:12]
        self.joint_width = equilibrium_offset + self.state_width[:6]
        self.force = force
        self.infinite_error = gain @ force
        p = solve_discrete_lyapunov(self.transition.T, np.eye(12))
        self.metric = cholesky(p)
        self.metric_inverse = np.linalg.solve(self.metric, np.eye(12))
        if np.linalg.norm(self.metric @ self.transition @ self.metric_inverse, ord=2) >= 1:
            raise ValueError("servoJ refresh interval has no contractive tail metric")
        impulse = self.powers[:-1] @ self.force_input
        self.error = np.vstack((np.zeros(12), (np.abs(impulse) @ force).cumsum(axis=0)))

    def attach(self, rows: ServoChartRows) -> None:
        """Cache the plant rows that can become active over this chart."""
        plant, direct, limit = rows.plant, rows.reference, rows.limits
        keep = np.abs(plant) @ self.state_width + np.abs(direct) @ self.reference_width > limit
        c, d, limit = plant[keep], direct[keep], limit[keep]
        state_rows = c @ self.powers[:-1]
        self.steady_rows = c[:, :6] + d
        deviation = self.state_width + np.r_[self.reference_width, np.zeros(6)]
        steady = np.abs(self.steady_rows) @ self.reference_width + np.abs(c) @ self.infinite_error
        possible = np.abs(state_rows) @ deviation + steady
        self.sample_index, self.sample_channel = np.nonzero(possible > limit)
        self.state_rows = state_rows[self.sample_index, self.sample_channel]
        self.target_rows = self.steady_rows[self.sample_channel] - self.state_rows[:, :6]
        self.sample_bounds = limit - self.error @ np.abs(c).T
        self.tail_bounds = limit - np.abs(c) @ self.infinite_error
        self.tail_rows = np.linalg.norm(c @ self.metric_inverse, axis=1)
        self.epigraph_scale = max(1.0, float(self.tail_rows.max(initial=0)))
        self._handoff_powers = self.powers[:self.refresh_ticks + 1].copy()
        del self.powers
        self._tail_elapsed = None

    def _tail_gradient(self) -> np.ndarray:
        if self._tail_elapsed != self.elapsed:
            self._tail_elapsed = self.elapsed
            remaining = self.horizon - self.elapsed
            self._gradient = self.epigraph_scale * self.metric @ np.linalg.matrix_power(self.transition, remaining)
        return self._gradient

    def matrices(self, rate_cap: np.ndarray, boxes=(), *, rate_tolerance: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Return the hard inequalities over [rate, tail norm epigraph].

        ``boxes`` holds further (anchor, half-width) reference domains that
        the next reference must also satisfy, such as the domain of a chart
        whose computation started at an earlier tick.
        """
        if self.elapsed >= self.horizon:
            raise ValueError("servoJ plant chart exhausted its certified prefix")
        remaining = self.horizon - self.elapsed
        ref = self.applied_reference - self.reference
        lower = np.maximum(-rate_cap, (-self.reference_width - ref) / UR_SERVO_DT)
        upper = np.minimum(rate_cap, (self.reference_width - ref) / UR_SERVO_DT)
        for anchor, half_width in boxes:
            lower = np.maximum(lower, (anchor - half_width - self.applied_reference) / UR_SERVO_DT)
            upper = np.minimum(upper, (anchor + half_width - self.applied_reference) / UR_SERVO_DT)
        rate_bounds = np.r_[upper, -lower] - rate_tolerance
        if not self.tail_rows.size:
            return _RATE_SIGNS, rate_bounds
        centre = (lower + upper) / 2
        width = np.maximum(0, (upper - lower) / 2)
        end = np.searchsorted(self.sample_index, remaining)
        targets = self.target_rows[:end]
        samples = UR_SERVO_DT * targets
        rhs = self.sample_bounds[self.elapsed + self.sample_index[:end], self.sample_channel[:end]]
        rhs -= self.state_rows[:end] @ self.x + targets @ ref
        keep = samples @ centre + np.abs(samples) @ width > rhs
        a, b = samples[keep], rhs[keep]
        tail_gradient = self._tail_gradient()
        tail_center = tail_gradient @ np.r_[self.x[:6] - ref, self.x[6:]]
        tail_epigraph = np.column_stack((-UR_SERVO_DT * tail_gradient[:, :6], -np.eye(12)))
        tail_upper = np.column_stack((
            UR_SERVO_DT * self.steady_rows, np.repeat(self.tail_rows[:, None] / self.epigraph_scale, 12, axis=1),
        ))
        tail_rhs = self.tail_bounds - self.steady_rows @ ref
        eta_upper = np.abs(tail_center + tail_epigraph[:, :6] @ centre) + np.abs(tail_epigraph[:, :6]) @ width
        tail_keep = (
            tail_upper[:, :6] @ centre + np.abs(tail_upper[:, :6]) @ width
            + tail_upper[:, 6:] @ eta_upper > tail_rhs
        )
        if not tail_keep.any():
            return np.vstack((a, _RATE_SIGNS)), np.r_[b, rate_bounds]
        a = np.pad(a, ((0, 0), (0, 12)))
        rate_box = np.pad(_RATE_SIGNS, ((0, 0), (0, 12)))
        constraints = np.vstack((a, tail_epigraph, np.c_[-tail_epigraph[:, :6], tail_epigraph[:, 6:]],
                                 tail_upper[tail_keep], rate_box))
        bounds = np.r_[b, -tail_center, tail_center, tail_rhs[tail_keep], rate_bounds]
        return constraints, bounds

    def decision(self, rate: np.ndarray, variables: int) -> np.ndarray:
        if variables == 6:
            return rate
        ref = self.applied_reference - self.reference + UR_SERVO_DT * rate
        tail = self._tail_gradient() @ np.r_[self.x[:6] - ref, self.x[6:]]
        return np.r_[rate, np.abs(tail)]

    def witness(self, variables: int) -> np.ndarray:
        return self.decision(np.zeros(6), variables)

    def handoff_radius(self, q: np.ndarray, velocity: np.ndarray, width: np.ndarray, ticks: int) -> np.ndarray:
        """Bound changes from this encoder sample during chart preparation."""
        initial = np.r_[q - self.applied_reference, UR_SERVO_DT * velocity]
        powers = self._handoff_powers[:ticks + 1]
        drift = np.abs(powers @ initial - initial)
        impulse = powers[:-1] @ self.force_input
        forcing = self.force + self.kp * width
        reach = np.vstack((np.zeros_like(initial), (np.abs(impulse) @ forcing).cumsum(axis=0)))
        return (drift + reach).max(axis=0)

    def enter(self, q: np.ndarray, velocity: np.ndarray, reference: np.ndarray, tolerance: float) -> bool:
        """Start a prepared chart from an encoder state in its proven entry set."""
        state = np.r_[q - self.reference, UR_SERVO_DT * velocity]
        if np.any(np.abs(state - self.entry) > self.entry_radius + tolerance):
            return False
        if np.any(np.abs(reference - self.reference) > self.reference_width):
            return False
        self.x = state
        self.applied_reference = reference.copy()
        return True

    def contains_measurement(self, q: np.ndarray, velocity: np.ndarray, tolerance: float) -> bool:
        measurement = np.r_[q - self.reference, UR_SERVO_DT * velocity]
        return bool(np.all(np.abs(measurement - self.x) <= self.error[self.elapsed] + tolerance))

    def advance(self, rate: np.ndarray) -> np.ndarray:
        self.applied_reference += UR_SERVO_DT * rate
        self.x = self.transition @ self.x + self.position_input @ (self.applied_reference - self.reference)
        self.elapsed += 1
        return self.applied_reference.copy()


def servo_chart_rows(chart, kin, limits, force_low, force_high, speed_rows, speed_bounds, *margin_jets):
    """Compile bounds before the fast loop, including the learned Taylor remainder."""
    eye = np.eye(6)
    joints = np.vstack((eye, -eye))
    c_torque = np.column_stack((-np.diag(chart.kp), -np.diag(chart.kv / UR_SERVO_DT)))
    plant = [
        np.pad(joints, ((0, 0), (0, 6))),
        np.pad(joints / UR_SERVO_DT, ((0, 0), (6, 0))),
        np.pad(speed_rows / UR_SERVO_DT, ((0, 0), (6, 0))),
        np.vstack((c_torque, -c_torque)),
    ]
    reference = [
        np.zeros((12, 6)), np.zeros((12, 6)), np.zeros_like(speed_rows),
        np.vstack((np.diag(chart.kp), -np.diag(chart.kp))),
    ]
    bounds = [
        np.r_[kin.q_max - chart.reference, chart.reference - kin.q_min],
        np.tile(UR12E_Q_DOT_MAX, 2),
        speed_bounds,
        np.r_[force_high, -force_low],
    ]

    def add_margin(value, gradient, remainder):
        plant.append(np.pad(-gradient, ((0, 0), (0, 6))))
        reference.append(np.zeros_like(gradient))
        bounds.append(value + gradient @ (chart.reference - chart.q) - remainder)

    box, gradient, joint_count = box_geometry(kin, limits, chart.q[None])
    active = np.arange(6) < joint_count[:, None]
    length = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
    box_error = 0.5 * length * (active @ chart.joint_width) ** 2
    add_margin(box.ravel(), gradient.reshape(-1, 6), np.repeat(box_error, len(limits.box_axes)))
    for jets in margin_jets:
        remainder = 0.5 * np.einsum("i,nij,j->n", chart.joint_width, jets.hessians, chart.joint_width)
        add_margin(jets.values, jets.gradients, remainder)
    return ServoChartRows(np.vstack(plant), np.vstack(reference), np.concatenate(bounds))
