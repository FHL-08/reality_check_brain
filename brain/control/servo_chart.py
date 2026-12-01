"""Hard servoJ rows cached for multiple control ticks on one bounded domain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D, UR12E_Q_DOT_MAX
from brain.control.hard_barrier import box_geometry
from brain.control.plant_servo import AffineServo, held_tail_bounds, matrix_powers
from brain.control.servo_uncertainty import ServoUncertaintySet
from brain.control.ur_servo import UR_SERVO_DT

_RATE_SIGNS = np.vstack((np.eye(6), -np.eye(6)))
_CHAIN_LENGTH = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()


def speed_enclosure(kin, limits, q, joint_width):
    """Bound Cartesian speed by a local weighted one-norm of encoder rates."""
    frames, origins, axes = kin.fk_chain(q)
    tcp = frames["tool0"][0] + frames["tool0"][1] @ kin.tcp_offset
    flange = np.array([
        -UR12E_DH_A[1] - UR12E_DH_A[2] + UR12E_DH_D[3:6].sum(),
        -UR12E_DH_A[1] - UR12E_DH_A[2] + UR12E_DH_D[4:6].sum(),
        -UR12E_DH_A[2] + UR12E_DH_D[4:6].sum(),
        UR12E_DH_D[4:6].sum(), UR12E_DH_D[5], 0.,
    ])
    palm = flange + np.r_[np.repeat(np.linalg.norm(kin.tcp_offset), 5), np.linalg.norm(kin.tcp_offset[:2])]
    elbow = np.r_[np.repeat(abs(UR12E_DH_A[1]), 2), np.zeros(4)]
    levers, rows, bounds = [], [], []
    joints = np.arange(6)
    for point, global_bound, limit in (
        (frames["tool0"][0], flange, limits.flange_mps),
        (frames["forearm_link"][0], elbow, limits.elbow_mps),
        (tcp, palm, limits.tcp_mps),
    ):
        active = np.flatnonzero(global_bound)
        jacobian = kin.link_point_jacobian(origins, axes, active[-1] + 1, point)
        # Upstream rotations, including joint i, preserve the length of
        # column i. A downstream rotation translates the endpoint by no
        # more than its own lever times its angular displacement.
        downstream = np.triu(np.broadcast_to(global_bound * joint_width, (6, 6)), k=1).sum(axis=1)
        lever = np.minimum(global_bound, np.linalg.norm(jacobian, axis=0) + downstream)
        n = 2 ** len(active)
        signs = 2 * ((np.arange(n)[:, None] >> joints[None, :len(active)]) & 1) - 1
        rows.append(np.pad(signs, ((0, 0), (0, 6 - len(active)))) * lever)
        bounds.append(np.full(n, limit * (1 - np.sqrt(np.finfo(float).eps))))
        levers.append(lever)
    return np.vstack(rows), np.concatenate(bounds), np.array(levers)


def _dominated_hold_rows(rows, bounds, channels, centre, width, channel_count):
    """Identify rows implied by a tighter sample of the same physical limit."""
    slack = bounds - rows @ centre
    minimum = np.full(channel_count, np.inf)
    np.minimum.at(minimum, channels, slack)
    indices = np.arange(len(rows))
    reference = np.full(channel_count, len(rows), dtype=int)
    tied = slack == minimum[channels]
    np.minimum.at(reference, channels[tied], indices[tied])
    chosen = reference[channels]
    variation = np.abs(rows - rows[chosen]) @ width
    clearance = slack - slack[chosen]
    rounding = np.finfo(float).eps * (np.abs(slack) + np.abs(slack[chosen]) + variation)
    dominated = (variation + rounding < clearance) | ((variation == 0) & (clearance == 0))
    return (indices != chosen) & dominated


def _hold_envelopes(rows, bounds, channels):
    """Enclose the time-varying row normal of each physical limit."""
    _, inverse = np.unique(channels, return_inverse=True)
    n = int(inverse.max()) + 1
    low, high = np.full((n, 6), np.inf), np.full((n, 6), -np.inf)
    upper = np.full(n, np.inf)
    np.minimum.at(low, inverse, rows)
    np.maximum.at(high, inverse, rows)
    np.minimum.at(upper, inverse, bounds)
    centre = (low + high) / 2
    radius = np.maximum(high - centre, centre - low)
    return centre, radius, upper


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
        external_torque, refresh_ticks, payload=None, *, entry_radius=None, reference_rate=None,
        servo_uncertainty: ServoUncertaintySet | None = None,
    ) -> None:
        if refresh_ticks < 1:
            raise ValueError("servoJ chart requires a positive refresh interval")
        self.q = np.asarray(q, dtype=float).copy()
        self.reference = np.asarray(reference, dtype=float).copy()
        self.reference_width = np.asarray(reference_width, dtype=float).copy()
        self.servo_uncertainty = servo_uncertainty
        self.nominal_kp, self.nominal_kv = servo.stiffness, servo.damping
        self.kp, self.kv = self.nominal_kp.copy(), self.nominal_kv.copy()
        if servo_uncertainty is not None:
            # The adaptive nominal is the centre of the current certified set.
            # Only the remaining half-width is unknown torque mismatch.
            self.kp = self.kp * (servo_uncertainty.stiffness_low + servo_uncertainty.stiffness_high) / 2
            self.kv = self.kv * (servo_uncertainty.damping_low + servo_uncertainty.damping_high) / 2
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
        reference_input = -self.transition[:, :6]
        base, combined_gain = held_tail_bounds(
            self.powers[:prefix + 1], np.column_stack((self.force_input, reference_input)),
            self.x[:, None], self.entry_radius, np.empty(0),
        )
        gain, rate_gain = np.split(combined_gain, 2, axis=1)
        force = np.asarray(external_torque, dtype=float).copy()
        inverse = self.lti.gain / UR_SERVO_DT**2
        acceleration_map = -np.column_stack((inverse * self.kp, inverse * (self.kv / UR_SERVO_DT)))
        equilibrium_offset = np.abs(self.reference - self.q)
        homogeneous = self.powers[:prefix + 1] @ self.x
        prefix_displacement = (
            np.abs(homogeneous[:, :6] - self.x[:6])
            + np.abs(self.powers[:prefix + 1, :6]) @ self.entry_radius
        ).max(axis=0)
        tail_displacement = equilibrium_offset + np.abs(self.powers[prefix, :6]) @ base
        angle_base = np.maximum(prefix_displacement, tail_displacement)
        projected_acceleration = acceleration_map @ self.powers[:prefix + 1]
        # Preserve the position/velocity correlation of the servo. Bounding
        # the P and D torques separately counts the tracking lag twice.
        acceleration_base = np.maximum(
            (np.abs(projected_acceleration @ self.x) + np.abs(projected_acceleration) @ self.entry_radius).max(axis=0),
            np.abs(projected_acceleration[-1]) @ base,
        )
        acceleration_gain = (
            np.abs(projected_acceleration[:-1] @ self.force_input).sum(axis=0)
            + np.abs(projected_acceleration[-1]) @ gain
        )
        acceleration_rate_gain = (
            np.abs(projected_acceleration[:-1] @ reference_input).sum(axis=0)
            + np.abs(projected_acceleration[-1]) @ rate_gain
        )
        rate_width = UR_SERVO_DT * (UR12E_Q_DOT_MAX if reference_rate is None else reference_rate)
        rate_reachable = base + rate_gain @ rate_width
        reference_force = self.kp * self.reference_width
        acceleration_change = np.abs(inverse * self.kp)
        for _ in range(np.finfo(float).nmant):
            forcing = reference_force + force
            reachable = base + gain @ forcing
            joint_width = angle_base + gain[:6] @ forcing
            # A second enclosure expresses the state relative to the last
            # applied target. Its input is the certified target increment,
            # so it never assumes a full-box reference jump in one tick.
            rate_state = rate_reachable + gain @ force
            joint_width = np.minimum(joint_width, equilibrium_offset + self.reference_width + rate_state[:6])
            velocity = np.minimum(reachable[6:12], rate_state[6:12]) / UR_SERVO_DT
            nominal_acceleration = acceleration_base + acceleration_gain @ force + np.minimum(
                acceleration_change @ self.reference_width + acceleration_gain @ reference_force,
                (acceleration_change + acceleration_rate_gain) @ rate_width,
            )
            additive_torque = external_torque
            if servo_uncertainty is not None:
                tracking_width = equilibrium_offset + joint_width + self.reference_width
                additive_torque = external_torque + servo_uncertainty.torque_error_width(
                    self.nominal_kp, self.nominal_kv, tracking_width, velocity, rate_width,
                )
            needed = inertia.torque_error(
                self.lti, joint_width, np.zeros(6), velocity, nominal_acceleration,
                np.zeros(18), additive_torque, payload,
            )
            if np.all(needed <= force):
                break
            force += 2 * np.maximum(needed - force, 0)
        else:
            raise ValueError("servoJ refresh interval has no certified inertia tube")
        self.servo_torque_width = np.zeros(6) if servo_uncertainty is None else servo_uncertainty.torque_error_width(
            self.nominal_kp, self.nominal_kv,
            equilibrium_offset + joint_width + self.reference_width, velocity, rate_width,
        )
        self.state_width = reachable[:12]
        self.joint_width = joint_width
        self.force = force
        self.infinite_error = gain @ force
        p = solve_discrete_lyapunov(self.transition.T, np.eye(12))
        self.metric = cholesky(p)
        self.metric_inverse = np.linalg.solve(self.metric, np.eye(12))
        if np.linalg.norm(self.metric @ self.transition @ self.metric_inverse, ord=2) >= 1:
            raise ValueError("servoJ refresh interval has no contractive tail metric")
        impulse = self.powers[:-1] @ self.force_input
        self.error = np.vstack((np.zeros(12), (np.abs(impulse) @ force).cumsum(axis=0)))

    def certifies_anchor_hold(self, rows: ServoChartRows) -> bool:
        """Check the preparation snapshot's hold before caching its rows."""
        plant = rows.plant
        absolute = np.abs(plant)
        state = self.powers @ self.x
        if np.any(state @ plant.T + self.error @ absolute.T > rows.limits):
            return False
        terminal = np.sum(np.abs(self.metric @ state[-1]))
        upper = np.linalg.norm(plant @ self.metric_inverse, axis=1) * terminal + absolute @ self.infinite_error
        return bool(np.all(upper <= rows.limits))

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
        del self.powers
        self._tail_elapsed = None

    def _tail_gradient(self) -> np.ndarray:
        if self._tail_elapsed != self.elapsed:
            self._tail_elapsed = self.elapsed
            remaining = self.horizon - self.elapsed
            self._gradient = self.epigraph_scale * self.metric @ np.linalg.matrix_power(self.transition, remaining)
        return self._gradient

    def matrices(self, rate_cap: np.ndarray, boxes=(), *, rate_tolerance: float = 0.0, predecessor=None) -> tuple[np.ndarray, np.ndarray]:
        """Return the hard inequalities over [rate, tail norm epigraph].

        ``boxes`` holds further (anchor, half-width) reference domains that
        the next reference must also satisfy, such as the domain of a chart
        whose computation started at an earlier tick.
        """
        if self.elapsed >= self.horizon:
            raise ValueError("servoJ plant chart exhausted its certified prefix")
        remaining = self.horizon - self.elapsed
        ref = self.applied_reference - self.reference
        predecessor = self.applied_reference if predecessor is None else np.asarray(predecessor, dtype=float)
        predecessor_rate = (self.applied_reference - predecessor) / UR_SERVO_DT
        lower = np.maximum(-rate_cap - predecessor_rate, (-self.reference_width - ref) / UR_SERVO_DT)
        upper = np.minimum(rate_cap - predecessor_rate, (self.reference_width - ref) / UR_SERVO_DT)
        for anchor, half_width in boxes:
            lower = np.maximum(lower, (anchor - half_width - self.applied_reference) / UR_SERVO_DT)
            upper = np.minimum(upper, (anchor + half_width - self.applied_reference) / UR_SERVO_DT)
        rate_bounds = np.r_[upper, -lower]
        rate_bounds -= np.minimum(rate_tolerance, np.maximum(0., rate_bounds) / 2)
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
        channels = self.sample_channel[:end][keep]
        if len(b):
            retained = ~_dominated_hold_rows(a, b, channels, centre, width, len(self.steady_rows))
            a, b, channels = a[retained], b[retained], channels[retained]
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
        group = len(a) > len(np.unique(channels)) + 2 * len(rate_cap)
        tail = bool(tail_keep.any())
        if not tail and not group:
            return np.vstack((a, _RATE_SIGNS)), np.r_[b, rate_bounds]
        tail_count, group_count = 12 * tail, 6 * group
        if group:
            a, variation, b = _hold_envelopes(a, b, channels)
        a = np.pad(a, ((0, 0), (0, tail_count)))
        if group:
            a = np.column_stack((a, variation))
        constraints, bounds = [a], [b]
        if tail:
            rows = np.vstack((tail_epigraph, np.c_[-tail_epigraph[:, :6], tail_epigraph[:, 6:]],
                              tail_upper[tail_keep]))
            constraints.append(np.pad(rows, ((0, 0), (0, group_count))))
            bounds.append(np.r_[-tail_center, tail_center, tail_rhs[tail_keep]])
        if group:
            constraints.append(np.column_stack((_RATE_SIGNS, np.zeros((12, tail_count)), -np.tile(np.eye(6), (2, 1)))))
            bounds.append(np.zeros(12))
        constraints.append(np.pad(_RATE_SIGNS, ((0, 0), (0, tail_count + group_count))))
        bounds.append(rate_bounds)
        return np.vstack(constraints), np.concatenate(bounds)

    def decision(self, rate: np.ndarray, variables: int) -> np.ndarray:
        blocks = [rate]
        if variables >= 18:
            ref = self.applied_reference - self.reference + UR_SERVO_DT * rate
            tail = self._tail_gradient() @ np.r_[self.x[:6] - ref, self.x[6:]]
            blocks.append(np.abs(tail))
        if variables in (12, 24):
            blocks.append(np.abs(rate))
        return np.concatenate(blocks) if len(blocks) > 1 else rate

    def witness(self, variables: int) -> np.ndarray:
        return self.decision(np.zeros(6), variables)

    def handoff_radius(self, q: np.ndarray, velocity: np.ndarray, width: np.ndarray, ticks: int,
                       midpoint: np.ndarray | None = None, center_shift=None) -> np.ndarray:
        """Bound changes from this encoder sample during chart preparation."""
        initial = np.r_[q - self.applied_reference, UR_SERVO_DT * velocity]
        if not 0 <= ticks <= self.horizon - self.elapsed:
            raise ValueError("handoff radius requires the full requested interval")
        powers = matrix_powers(self.transition, ticks)
        drift = powers @ initial - initial
        if midpoint is not None:
            steady = np.r_[midpoint, np.zeros(6)]
            drift += steady - powers @ steady
        if center_shift is not None:
            drift -= center_shift
        impulse = powers[:-1] @ self.force_input
        forcing = self.force + self.kp * width
        reach = np.vstack((np.zeros_like(initial), (np.abs(impulse) @ forcing).cumsum(axis=0)))
        return (np.abs(drift) + reach).max(axis=0)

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
        np.zeros((12, 12)),
        np.pad(joints / UR_SERVO_DT, ((0, 0), (6, 0))),
        np.pad(speed_rows / UR_SERVO_DT, ((0, 0), (6, 0))),
        np.vstack((c_torque, -c_torque)),
    ]
    reference = [
        np.zeros((12, 6)), joints, np.zeros((12, 6)), np.zeros_like(speed_rows),
        np.vstack((np.diag(chart.kp), -np.diag(chart.kp))),
    ]
    bounds = [
        np.r_[kin.q_max - chart.reference, chart.reference - kin.q_min],
        np.r_[kin.q_max - chart.reference, chart.reference - kin.q_min],
        np.tile(UR12E_Q_DOT_MAX, 2),
        speed_bounds,
        np.r_[force_high - chart.servo_torque_width, -force_low - chart.servo_torque_width],
    ]

    def add_margin(value, gradient, remainder):
        plant.append(np.pad(-gradient, ((0, 0), (0, 6))))
        reference.append(np.zeros_like(gradient))
        bounds.append(value + gradient @ (chart.reference - chart.q) - remainder)

    box, gradient, joint_count = box_geometry(kin, limits, chart.q[None])
    active = np.arange(6) < joint_count[:, None]
    box_error = 0.5 * _CHAIN_LENGTH * (active @ chart.joint_width) ** 2
    add_margin(box.ravel(), gradient.reshape(-1, 6), np.repeat(box_error, len(limits.box_axes)))
    for jets in margin_jets:
        remainder = 0.5 * np.einsum("i,nij,j->n", chart.joint_width, jets.hessians, chart.joint_width)
        add_margin(jets.values, jets.gradients, remainder)
    return ServoChartRows(np.vstack(plant), np.vstack(reference), np.concatenate(bounds))
