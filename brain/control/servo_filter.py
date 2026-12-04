"""Reference-filter reconstruction from the final engine's command protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.control.engine_limits import EngineLimits


@dataclass(frozen=True)
class ServoEstimate:
    filtered_target: np.ndarray
    filtered_rate: np.ndarray
    tracking_error: np.ndarray
    tracking_error_rate: np.ndarray


def filtered_substeps(
    start: np.ndarray,
    target: np.ndarray,
    limits: EngineLimits,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the engine's low-pass update, with rates from its substep increments."""
    steps = round(limits.dt / limits.physics_dt)
    alpha = limits.physics_dt / limits.servo_lookahead_s
    positions = np.empty((steps, len(start)))
    rates = np.empty_like(positions)
    current = start.copy()
    for i in range(steps):
        increment = alpha * (target - current)
        current += increment
        positions[i] = current
        rates[i] = increment / limits.physics_dt
    return positions, rates
