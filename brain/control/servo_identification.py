"""Slow online identification of servo stiffness and damping ratios."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.control.servo_uncertainty import ServoUncertaintySet


@dataclass
class ServoIdentification:
    """Recursive per-joint linear regression with monotone set shrinkage.

    Regression model: tau = K (r - q) - D qdot. The torque noise width is a
    measurement-model assumption. It is appropriate for the MuJoCo force
    readout used in the local audit and must be recalibrated from the real
    arm's current/torque sensing before hardware certification.
    """

    nominal_stiffness: np.ndarray
    nominal_damping: np.ndarray
    prior: ServoUncertaintySet = field(default_factory=ServoUncertaintySet.wide_assumption)
    torque_noise: float = 0.05
    posterior_widths: int = 3
    min_new_samples: int = 100
    torque_limit: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.nominal_stiffness = np.asarray(self.nominal_stiffness, dtype=float).copy()
        self.nominal_damping = np.asarray(self.nominal_damping, dtype=float).copy()
        if self.nominal_stiffness.shape != (6,) or self.nominal_damping.shape != (6,):
            raise ValueError("servo identification requires six joints")
        if not np.isfinite(self.torque_noise) or self.torque_noise <= 0:
            raise ValueError("torque noise width must be positive")
        if self.torque_limit is None:
            self.torque_limit = np.full(6, np.inf)
        else:
            self.torque_limit = np.asarray(self.torque_limit, dtype=float).copy()
            if self.torque_limit.shape != (6,) or np.any(self.torque_limit <= 0):
                raise ValueError("torque limits require six positive coefficients")
        self.current = self.prior
        self.xtx = np.zeros((6, 2, 2))
        self.xty = np.zeros((6, 2))
        self.samples = 0
        self.pending = 0
        self.updates = 0
        self.inconsistencies = 0
        self.last_residual_max = 0.0

    def observe(self, q, velocity, reference, torque) -> None:
        """Add one actuator sample and shrink only after a slow batch."""
        q = np.asarray(q, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        reference = np.asarray(reference, dtype=float)
        torque = np.asarray(torque, dtype=float)
        x = np.column_stack((reference - q, -velocity))
        unsaturated = np.abs(torque) < 0.999 * self.torque_limit
        for joint in range(6):
            if unsaturated[joint]:
                self.xtx[joint] += np.outer(x[joint], x[joint])
                self.xty[joint] += x[joint] * torque[joint]
        self.samples += 1
        self.pending += 1
        self._check_consistency(x, torque, unsaturated)
        if self.pending >= self.min_new_samples:
            self.pending = 0
            self.update()

    def _prediction_interval(self, x):
        kl, kh = self.current.stiffness_low * self.nominal_stiffness, self.current.stiffness_high * self.nominal_stiffness
        dl, dh = self.current.damping_low * self.nominal_damping, self.current.damping_high * self.nominal_damping
        low = np.where(x[:, 0] >= 0, kl * x[:, 0], kh * x[:, 0])
        high = np.where(x[:, 0] >= 0, kh * x[:, 0], kl * x[:, 0])
        low += np.where(x[:, 1] >= 0, dl * x[:, 1], dh * x[:, 1])
        high += np.where(x[:, 1] >= 0, dh * x[:, 1], dl * x[:, 1])
        return low, high

    def _check_consistency(self, x, torque, unsaturated) -> None:
        low, high = self._prediction_interval(x)
        noise = 5 * self.torque_noise
        residual = np.maximum(np.maximum(low - torque, torque - high) - noise, 0.0)
        residual = np.where(unsaturated, residual, 0.0)
        self.last_residual_max = max(self.last_residual_max, float(residual.max(initial=0.0)))
        if np.any(residual > 0):
            self.inconsistencies += 1
            # Represent falsification in the belief itself: move explicitly
            # halfway back toward the documented wide prior. This is not a
            # fallback mode and it does not widen beyond Θ₀.
            self.current = self.current.inflated(self.prior, 0.5)

    def update(self) -> bool:
        """Fit coefficients and intersect the resulting credible box with Θ_t."""
        changed = False
        stiffness_low = self.current.stiffness_low.copy()
        stiffness_high = self.current.stiffness_high.copy()
        damping_low = self.current.damping_low.copy()
        damping_high = self.current.damping_high.copy()
        ridge = 1e-12 * np.eye(2)
        for joint in range(6):
            information = self.xtx[joint]
            if np.min(np.linalg.eigvalsh(information)) <= 1e-12:
                continue
            inverse = np.linalg.inv(information + ridge)
            estimate = inverse @ self.xty[joint]
            radius = self.posterior_widths * self.torque_noise * np.sqrt(np.diag(inverse))
            actual_low, actual_high = estimate - radius, estimate + radius
            ratio_low = actual_low / np.array([self.nominal_stiffness[joint], self.nominal_damping[joint]])
            ratio_high = actual_high / np.array([self.nominal_stiffness[joint], self.nominal_damping[joint]])
            stiffness_low[joint] = max(stiffness_low[joint], ratio_low[0])
            stiffness_high[joint] = min(stiffness_high[joint], ratio_high[0])
            damping_low[joint] = max(damping_low[joint], ratio_low[1])
            damping_high[joint] = min(damping_high[joint], ratio_high[1])
        if (
            np.any(stiffness_low > self.current.stiffness_low)
            or np.any(stiffness_high < self.current.stiffness_high)
            or np.any(damping_low > self.current.damping_low)
            or np.any(damping_high < self.current.damping_high)
        ):
            try:
                candidate = ServoUncertaintySet(
                    stiffness_low, stiffness_high, damping_low, damping_high,
                    self.current.delay_ticks, self.current.inflation,
                )
            except ValueError:
                return False
            # Never widen after an inflation event: intersection with the
            # existing set is the only accepted update.
            candidate = candidate.shrunk(
                self.current.stiffness_low, self.current.stiffness_high,
                self.current.damping_low, self.current.damping_high,
                self.current.delay_ticks,
            )
            self.current = candidate
            changed = True
            self.updates += 1
        return changed
