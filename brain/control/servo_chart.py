"""Hard servoJ rows cached for multiple control ticks on one bounded domain."""

from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D, UR12E_Q_DOT_MAX
from brain.control.hard_barrier import box_geometry
from brain.control.plant_servo import AffineServo, matrix_powers
from brain.control.servo_energy import certify_lifted_impulse_tube
from brain.control.servo_uncertainty import ServoUncertaintySet
from brain.control.ur_servo import UR_SERVO_DT

_RATE_SIGNS = np.vstack((np.eye(6), -np.eye(6)))
_CHAIN_LENGTH = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
_MASS_WIDTH_QUANTUM = 0.001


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
        conservative = np.pad(signs, ((0, 0), (0, 6 - len(active)))) * lever
        # Also constrain the signed local Jacobian rows directly. The Euclidean
        # speed cap is hard; bounding every Cartesian coordinate by limit/sqrt(3)
        # is a sound polyhedral inner approximation, while the lever-sign rows
        # above retain the nonlinear joint-width enclosure.
        exact = np.zeros((6, 6))
        exact[:3, :jacobian.shape[1]] = jacobian
        exact[3:, :jacobian.shape[1]] = -jacobian
        rows.append(np.vstack((conservative, exact)))
        bounds.append(np.r_[
            np.full(n, limit * (1 - np.sqrt(np.finfo(float).eps))),
            np.full(6, limit / np.sqrt(3) * (1 - np.sqrt(np.finfo(float).eps))),
        ])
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
    labels: tuple[str, ...] = ()


class ServoJChart:
    """Enclose any history of references inside one refresh interval.

    The nominal state is [q - anchor_reference, dt * qdot]. Its additive
    torque error bound is shared by every fast tick and hold continuation.
    """

    def __init__(
        self, inertia, servo, q, velocity, reference, reference_width,
        external_torque, refresh_ticks, payload=None, *, entry_radius=None, reference_rate=None,
        servo_uncertainty: ServoUncertaintySet | None = None,
        monotone_target: bool = False, mass_uncertainty_width=None,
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
        rate_width = UR_SERVO_DT * (UR12E_Q_DOT_MAX if reference_rate is None else reference_rate)
        equilibrium_offset = np.abs(self.reference - self.q)
        # reference_width is the whole certified target box for this chart. The
        # rate cap constrains motion inside that box; it is not extra travel.
        angle_base = equilibrium_offset + self.reference_width

        # Reachability is certified in energy coordinates, not by an additive
        # comparison inverse. Payload posterior inertia enters the symmetric
        # mass spectral interval. Coriolis forces are energy-neutral in the
        # mechanical plant; remaining matched inputs are payload gravity and
        # explicitly bounded external torque.
        mass_width = angle_base if mass_uncertainty_width is None else (
            equilibrium_offset + np.asarray(mass_uncertainty_width, dtype=float)
        )
        # Vertex convolution is cached behind a conservative outward lattice.
        # Without this, insignificant floating-point drift in a width vector
        # forces a full recompute even when the physical certificate is
        # effectively unchanged. Rounding upward never narrows the mass interval.
        mass_width = np.ceil(mass_width / _MASS_WIDTH_QUANTUM) * _MASS_WIDTH_QUANTUM
        mass_variation = inertia.mass_variation(mass_width)
        mass_radius = float(np.linalg.eigvalsh(mass_variation)[-1])
        if os.environ.get("RC_CHART_TIMING"):
            print("mass key widthmax={:.6g} radius={:.6g} equilibrium={:.6g}".format(
                float(np.max(mass_width)), mass_radius, float(np.max(equilibrium_offset))), flush=True)
        payload_gravity = np.zeros(6)
        if payload is not None:
            mass_variation = mass_variation + payload.mass_matrix
            mass_radius += float(np.linalg.eigvalsh(payload.mass_matrix)[-1])
            payload_gravity = payload.gravity
        disturbance = np.asarray(external_torque, dtype=float) + payload_gravity
        uncertainty = servo_uncertainty or ServoUncertaintySet(
            np.ones(6), np.ones(6), np.ones(6), np.ones(6), 0,
        )
        if os.environ.get("RC_CHART_TIMING"):
            print(f"chart construct tube start refresh={refresh_ticks} widthmax={float(np.max(self.reference_width)):.6g}", flush=True)
        tube = certify_lifted_impulse_tube(
            inertia.mass, mass_radius, self.kp, self.kv, uncertainty,
            horizon=self.horizon,
            reference_rate=UR12E_Q_DOT_MAX if reference_rate is None else reference_rate,
            reference_width=self.reference_width,
            disturbance_torque=disturbance,
            mass_variation_matrix=mass_variation,
            initial_state=np.zeros(12), initial_radius=self.entry_radius,
            delay_ticks=uncertainty.delay_ticks, monotone_target=monotone_target,
            entry_vertex_steps=self.horizon,
        )
        if os.environ.get("RC_CHART_TIMING"):
            print("chart construct tube end", flush=True)
        self.energy_tube = tube
        self.mass_variation_matrix = mass_variation
        tube_error = np.column_stack((tube.position_radius, UR_SERVO_DT * tube.velocity_radius))
        tube_max = tube_error.max(axis=0)
        joint_width = angle_base + tube_max[:6]
        velocity = tube_max[6:] / UR_SERVO_DT
        tracking_width = joint_width
        self.servo_torque_width = np.zeros(6) if servo_uncertainty is None else servo_uncertainty.torque_error_width(
            self.nominal_kp, self.nominal_kv, tracking_width, velocity, rate_width,
        )
        if os.environ.get("RC_CHART_TIMING"):
            print("chart widths entry={:.6g} tube_pos={:.6g} tube_vel={:.6g} joint={:.6g} torquewidth={:.6g}".format(
                float(np.max(self.entry_radius)), float(np.max(tube_max[:6])), float(np.max(tube_max[6:])),
                float(np.max(joint_width)), float(np.max(self.servo_torque_width))), flush=True)
        self.state_width = tube_max
        self.joint_width = joint_width
        self.force = disturbance
        tail_error = np.r_[tube.tail_position_radius, UR_SERVO_DT * tube.tail_velocity_radius]
        if not np.isfinite(tail_error).all():
            raise ValueError("servoJ energy tube has no finite invariant tail")
        self.infinite_error = tail_error
        # The nominal transition still carries the optimized command response.
        # The energy tube is the additive uncertainty radius around it.
        self.error = tube_error[:self.horizon + 1].copy()
        p = solve_discrete_lyapunov(self.transition.T, np.eye(12))
        self.metric = cholesky(p)
        self.metric_inverse = np.linalg.solve(self.metric, np.eye(12))
        if np.linalg.norm(self.metric @ self.transition @ self.metric_inverse, ord=2) >= 1:
            raise ValueError("servoJ refresh interval has no contractive tail metric")

    def certifies_anchor_hold(self, rows: ServoChartRows) -> bool:
        """Check the preparation snapshot's hold before caching its rows."""
        plant = rows.plant
        absolute = np.abs(plant)
        state = self.powers @ self.x
        finite = state @ plant.T + self.error @ absolute.T - rows.limits
        terminal = np.sum(np.abs(self.metric @ state[-1]))
        upper = np.linalg.norm(plant @ self.metric_inverse, axis=1) * terminal + absolute @ self.infinite_error
        tail = upper - rows.limits
        worst_finite = float(finite.max(initial=-np.inf))
        worst_tail = float(tail.max(initial=-np.inf))
        if worst_finite > 0 or worst_tail > 0:
            kind = "finite" if worst_finite >= worst_tail else "tail"
            excess = finite if kind == "finite" else tail
            step, row = np.unravel_index(int(np.argmax(excess)), excess.shape) if kind == "finite" else (0, int(np.argmax(tail)))
            self.last_hold_rejection = {
                "kind": kind, "row": int(row), "step": int(step), "excess": float(excess.max()),
                "limit": float(rows.limits[row]),
                "label": rows.labels[row] if rows.labels else "unknown",
                "nominal": float((state @ plant.T)[step, row] if kind == "finite" else np.linalg.norm(plant[row] @ self.metric_inverse) * terminal),
                "tube": float((self.error @ absolute.T)[step, row] if kind == "finite" else absolute[row] @ self.infinite_error),
                "tube_pos": float((self.error[:, :6] @ absolute[:, :6].T)[step, row] if kind == "finite" else 0.0),
                "tube_vel": float((self.error[:, 6:] @ absolute[:, 6:].T)[step, row] if kind == "finite" else 0.0),
            }
            return False
        self.last_hold_rejection = None
        return True

    def attach(self, rows: ServoChartRows) -> None:
        """Cache the plant rows that can become active over this chart."""
        plant, direct, limit = rows.plant, rows.reference, rows.limits
        activation_width = self.state_width + np.r_[self.reference_width, np.zeros(6)]
        keep = np.abs(plant) @ activation_width + np.abs(direct) @ self.reference_width > limit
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
        powers = matrix_powers(self.transition, self.horizon)
        self._tail_gradients = self.epigraph_scale * np.einsum("ij,njk->nik", self.metric, powers)
        del self.powers

    def _tail_gradient(self) -> np.ndarray:
        return self._tail_gradients[self.horizon - self.elapsed]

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
        def with_recovery(constraints, bounds):
            if getattr(self, "recovery_direction", None) is None:
                return constraints, bounds
            # A certified recovery is one-sided in every actuated joint. This
            # is part of the hard QP, not a separate mode: it lets the plant
            # certificate use the monotone-target convolution and prevents
            # high-frequency target reversal inside the chart. There is no
            # minimum-rate floor: progress is imposed by the negative-margin
            # rows themselves over the certified braking horizon.
            extra_rows = []
            extra_bounds = []
            sign_rows = np.zeros((6, constraints.shape[1]))
            for joint in range(6):
                if self.recovery_direction[joint] > 0:
                    sign_rows[joint, joint] = -1.0
                elif self.recovery_direction[joint] < 0:
                    sign_rows[joint, joint] = 1.0
                else:
                    continue
                extra_rows.append(sign_rows[joint])
                extra_bounds.append(0.0)
            extra_a = np.asarray(extra_rows)
            return np.vstack((constraints[:-12], extra_a, constraints[-12:])), np.r_[
                bounds[:-12], np.asarray(extra_bounds), bounds[-12:]
            ]

        if not self.tail_rows.size:
            return with_recovery(_RATE_SIGNS, rate_bounds)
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
            return with_recovery(np.vstack((a, _RATE_SIGNS)), np.r_[b, rate_bounds])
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
        return with_recovery(np.vstack(constraints), np.concatenate(bounds))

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
        rate = np.zeros(6)
        if getattr(self, "recovery_direction", None) is not None:
            rate = self.recovery_direction * self.recovery_rate
        return self.decision(rate, variables)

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
        # The active chart already certifies a time-indexed error series. Use
        # the error at the actual preparation ticks rather than its lifetime
        # maximum: both are valid upper bounds, but the lifetime maximum can be
        # reached hundreds of ticks away and is needlessly conservative here.
        future_error = self.error[self.elapsed:self.elapsed + ticks + 1].max(axis=0)
        return (np.abs(drift) + reach).max(axis=0) + future_error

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
    uncertainty = chart.servo_uncertainty
    if uncertainty is None:
        k_factors = d_factors = [np.ones(6)]
    else:
        k_center = (uncertainty.stiffness_low + uncertainty.stiffness_high) / 2
        d_center = (uncertainty.damping_low + uncertainty.damping_high) / 2
        k_factors = [uncertainty.stiffness_low / k_center, uncertainty.stiffness_high / k_center]
        d_factors = [uncertainty.damping_low / d_center, uncertainty.damping_high / d_center]
    torque_plant_rows = []
    torque_reference_rows = []
    torque_bounds = []
    torque_row_count = 0
    for joint in range(6):
        combinations = sorted({(float(kf[joint]), float(df[joint])) for kf in k_factors for df in d_factors})
        for k_factor, d_factor in combinations:
            kp = chart.kp[joint] * k_factor
            kv = chart.kv[joint] * d_factor / UR_SERVO_DT
            upper_plant = np.zeros(12)
            upper_plant[joint] = -kp
            upper_plant[6 + joint] = -kv
            upper_reference = np.zeros(6)
            upper_reference[joint] = kp
            torque_plant_rows.extend((upper_plant, -upper_plant))
            torque_reference_rows.extend((upper_reference, -upper_reference))
            torque_bounds.extend((force_high[joint], -force_low[joint]))
            torque_row_count += 2
    torque_plant = np.asarray(torque_plant_rows)
    torque_reference = np.asarray(torque_reference_rows)
    plant = [
        np.pad(joints, ((0, 0), (0, 6))),
        np.zeros((12, 12)),
        np.pad(joints / UR_SERVO_DT, ((0, 0), (6, 0))),
        np.pad(speed_rows / UR_SERVO_DT, ((0, 0), (6, 0))),
        torque_plant,
    ]
    labels = [
        ["joint-position"] * 12,
        ["joint-reference"] * 12,
        ["joint-speed"] * 12,
        ["cartesian-speed"] * len(speed_rows),
        ["actuator-torque"] * torque_row_count,
    ]
    reference = [
        np.zeros((12, 6)), joints, np.zeros((12, 6)), np.zeros_like(speed_rows),
        torque_reference,
    ]
    bounds = [
        np.r_[kin.q_max - chart.reference, chart.reference - kin.q_min],
        np.r_[kin.q_max - chart.reference, chart.reference - kin.q_min],
        np.tile(UR12E_Q_DOT_MAX, 2),
        speed_bounds,
        np.asarray(torque_bounds),
    ]

    def add_margin(value, gradient, remainder, recoverable=False, label="scene-margin"):
        margin_bounds = value + gradient @ (chart.reference - chart.q) - remainder
        plant.append(np.pad(-gradient, ((0, 0), (0, 6))))
        reference.append(np.zeros_like(gradient))
        bounds.append(margin_bounds)
        labels.append([label] * len(margin_bounds))

    box, gradient, joint_count = box_geometry(kin, limits, chart.q[None])
    active = np.arange(6) < joint_count[:, None]
    box_error = 0.5 * _CHAIN_LENGTH * (active @ chart.joint_width) ** 2
    add_margin(box.ravel(), gradient.reshape(-1, 6), np.repeat(box_error, len(limits.box_axes)), recoverable=False, label="safety-box")
    for jets in margin_jets:
        remainder = 0.5 * np.einsum("i,nij,j->n", chart.joint_width, jets.hessians, chart.joint_width)
        add_margin(jets.values, jets.gradients, remainder, recoverable=True)
    plant = [rows for rows in plant if len(rows)]
    reference = [rows for rows in reference if len(rows)]
    bounds = [rows for rows in bounds if len(rows)]
    return ServoChartRows(
        np.vstack(plant), np.vstack(reference), np.concatenate(bounds),
        tuple(label for group in labels for label in group),
    )
