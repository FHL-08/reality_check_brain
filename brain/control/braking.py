"""Discrete joint-rate braking shared by the controller and offline labels."""

from __future__ import annotations

import numpy as np


def brake(rate: np.ndarray, slew: np.ndarray) -> np.ndarray:
    return np.sign(rate) * np.maximum(np.abs(rate) - slew, 0.0)


def stop_distance(
    speed: np.ndarray, slew: np.ndarray, dt: float, lead_s: np.ndarray | float = 0.0
) -> np.ndarray:
    """Travel from the proposed tick through rest, including velocity-proportional position lead."""
    ticks = np.ceil(speed / slew)
    return dt * ticks * (speed - 0.5 * (ticks - 1.0) * slew) + lead_s * speed


def stoppable_rate(
    gap: np.ndarray, slew: np.ndarray, dt: float, lead_s: np.ndarray | float = 0.0
) -> np.ndarray:
    """Invert the piecewise-linear, strictly increasing stopping distance."""
    offset = 1.0 + 2.0 * lead_s / dt
    ticks = np.floor((np.sqrt(offset * offset + 8.0 * gap / (dt * slew)) - offset) / 2.0) + 1.0
    return (gap + 0.5 * dt * ticks * (ticks - 1.0) * slew) / (dt * ticks + lead_s)


def torch_braking_positions(q, rate, slew, dt, ticks, substeps):
    """Differentiable samples of the same brake law, including the current state."""
    import torch

    k = torch.arange(1, ticks + 1, device=q.device, dtype=q.dtype)[:, None]
    v = rate[..., None, :]
    braking_rates = v.sign() * (v.abs() - k * slew).clamp_min(0)
    future = q[..., None, :] + (dt * braking_rates).cumsum(dim=-2)
    start = torch.cat((q[..., None, :], future[..., :-1, :]), dim=-2)
    phase = (torch.arange(1, substeps + 1, device=q.device, dtype=q.dtype) / substeps)[:, None]
    path = start[..., None, :] + (dt * braking_rates[..., None, :]) * phase
    return torch.cat((q[..., None, :], path.flatten(-3, -2)), dim=-2)
