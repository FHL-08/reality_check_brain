"""Explicit assumed and adaptive servo parameter uncertainty sets.

The wide initial set is an ASSUMPTION, not an identified property of any
manufacturer servo. It exists so certificates do not silently use certainty
equivalence. Hardware identification must validate or falsify it before use
on a real arm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ServoUncertaintySet:
    """Per-joint intervals for actual/nominal stiffness and damping ratios."""

    stiffness_low: np.ndarray
    stiffness_high: np.ndarray
    damping_low: np.ndarray
    damping_high: np.ndarray
    delay_ticks: int
    inflation: float = 0.0
    drift_ratio_per_s: float = 0.001
    jump_ratio: float = 0.01

    def __post_init__(self) -> None:
        for name in ("stiffness_low", "stiffness_high", "damping_low", "damping_high"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError(f"{name} requires six finite coefficients")
            object.__setattr__(self, name, value)
        if np.any(self.stiffness_low <= 0) or np.any(self.damping_low < 0):
            raise ValueError("servo uncertainty ratios must keep passive positive feedback")
        if np.any(self.stiffness_low > self.stiffness_high) or np.any(self.damping_low > self.damping_high):
            raise ValueError("servo uncertainty lower ratios exceed upper ratios")
        if not 0 <= self.delay_ticks <= 8:
            raise ValueError("servo delay assumption requires 0..8 actuator ticks")
        if not 0 <= self.inflation < 1:
            raise ValueError("servo uncertainty inflation must be in [0, 1)")
        if not np.isfinite(self.drift_ratio_per_s) or self.drift_ratio_per_s < 0:
            raise ValueError("servo drift ratio must be finite and nonnegative")
        if not np.isfinite(self.jump_ratio) or self.jump_ratio < 0:
            raise ValueError("servo jump ratio must be finite and nonnegative")

    @classmethod
    def wide_assumption(cls) -> ServoUncertaintySet:
        """Return the documented deliberately wide ASSUMED Θ₀.

        Width rationale: ±50% covers large unit-to-unit and installation
        variation without turning the actuator into an adversarial torque
        source. Two extra 2 ms ticks cover one control-cycle quantization
        plus one command/receipt pipeline tick. These are assumptions pending
        the documented real-arm step/chirp identification segment.
        """
        ones = np.ones(6)
        return cls(0.5 * ones, 1.5 * ones, 0.5 * ones, 1.5 * ones, 2)

    def shrunk(self, stiffness_low, stiffness_high, damping_low, damping_high, delay_ticks) -> ServoUncertaintySet:
        """Intersect with Θ₀; adaptation may shrink but never widen online."""
        return ServoUncertaintySet(
            np.maximum(self.stiffness_low, stiffness_low),
            np.minimum(self.stiffness_high, stiffness_high),
            np.maximum(self.damping_low, damping_low),
            np.minimum(self.damping_high, damping_high),
            min(self.delay_ticks, int(delay_ticks)),
            self.inflation, self.drift_ratio_per_s, self.jump_ratio,
        )

    def inflated(self, prior: ServoUncertaintySet, fraction: float) -> ServoUncertaintySet:
        """Move explicitly toward the documented wide prior after inconsistency."""
        if not 0 <= fraction <= 1:
            raise ValueError("inflation fraction must be in [0, 1]")
        mix = lambda narrow, wide: (1 - fraction) * narrow + fraction * wide
        return ServoUncertaintySet(
            mix(self.stiffness_low, prior.stiffness_low),
            mix(self.stiffness_high, prior.stiffness_high),
            mix(self.damping_low, prior.damping_low),
            mix(self.damping_high, prior.damping_high),
            max(self.delay_ticks, int(np.ceil(fraction * prior.delay_ticks))),
            fraction, self.drift_ratio_per_s, self.jump_ratio,
        )

    def covers(self, other: ServoUncertaintySet) -> bool:
        """Return whether this parameter box contains another reachable box."""
        return bool(
            np.all(self.stiffness_low <= other.stiffness_low)
            and np.all(self.stiffness_high >= other.stiffness_high)
            and np.all(self.damping_low <= other.damping_low)
            and np.all(self.damping_high >= other.damping_high)
            and self.delay_ticks >= other.delay_ticks
        )

    def torque_error_width(
        self,
        nominal_stiffness: np.ndarray,
        nominal_damping: np.ndarray,
        tracking_width: np.ndarray,
        velocity_width: np.ndarray,
        reference_travel_per_tick: np.ndarray,
    ) -> np.ndarray:
        """Worst additive torque caused by every parameter in this set."""
        stiffness_error = (self.stiffness_high - self.stiffness_low) / 2
        damping_error = (self.damping_high - self.damping_low) / 2
        # Command-pipeline delay is represented in the receiver's applied-target
        # acknowledgement and repetition, not as hidden actuator torque. The
        # certificate never uses an unacknowledged target as plant input.
        return (
            nominal_stiffness * stiffness_error * tracking_width
            + nominal_damping * damping_error * velocity_width
        )
