"""Braking-trajectory affine lower bounds for hard, discrete safety rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D, UR12eDQKinematics
from brain.control.engine_limits import EngineLimits


@dataclass(frozen=True)
class BrakingChart:
    q: np.ndarray
    rate: np.ndarray
    q_slope: np.ndarray
    q_radius: np.ndarray
    rate_slope: np.ndarray
    rate_radius: np.ndarray
    width: np.ndarray


def braking_chart(reference, anchor, lo, hi, slew, dt, substeps):
    """Bound the separable stopping trajectory's slopes over the action box.

    The positions include every substep of every nonstationary command. Rates
    include the trailing zero-rate state. Each diagonal secant slope lies in
    [slope-radius, slope+radius], including across a braking-law kink.
    """
    ticks = max(1, int(np.ceil(np.max(np.maximum(np.abs(lo), np.abs(hi)) / slew))))
    k = np.arange(ticks)[:, None]
    rate = np.sign(anchor) * np.maximum(np.abs(anchor) - k * slew, 0.0)
    abs_min = np.maximum.reduce((lo, -hi, np.zeros_like(lo)))
    abs_max = np.maximum(np.abs(lo), np.abs(hi))
    slope_min = (abs_min > k * slew).astype(float)
    slope_max = (abs_max >= k * slew).astype(float)
    slope_min[0] = 1.0
    slope_max[0] = 1.0

    fractions = np.arange(1, substeps + 1)[None, :, None] / substeps

    def integral(values):
        previous = np.vstack((np.zeros_like(values[:1]), np.cumsum(values[:-1], axis=0)))
        return dt * (previous[:, None, :] + fractions * values[:, None, :]).reshape(-1, len(anchor))

    minimum, maximum = integral(slope_min), integral(slope_max)
    return BrakingChart(
        reference + integral(rate),
        np.repeat(rate, substeps, axis=0),
        (minimum + maximum) / 2,
        (maximum - minimum) / 2,
        np.repeat((slope_min + slope_max) / 2, substeps, axis=0),
        np.repeat((slope_max - slope_min) / 2, substeps, axis=0),
        np.maximum(anchor - lo, hi - anchor),
    )


def box_rows(
    kin: UR12eDQKinematics,
    limits: EngineLimits,
    chart: BrakingChart,
    anchor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hard kernel rows over [u, t] with t >= |u - anchor|, in <= form."""
    g, grad, joint_count = box_geometry(kin, limits, chart.q)
    scale = chart.q_slope[:, None, None, :]
    radius = chart.q_radius[:, None, None, :]
    length = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
    active_axes = np.arange(len(anchor)) < joint_count[:, None]
    max_slope = (scale + radius) * active_axes[None, :, None, :]
    curvature = 0.5 * length * (max_slope @ chart.width)[..., None] * max_slope
    slope = grad * scale
    error = np.abs(grad) * radius + curvature
    keep = g < (np.abs(slope) + error) @ chart.width
    return np.column_stack((-slope[keep], error[keep])), (g - slope @ anchor)[keep], float(g.min())


def box_geometry(kin: UR12eDQKinematics, limits: EngineLimits, angles: np.ndarray):
    """Engine SafetyBox signed margins and point Jacobians for each arm pose."""
    points, index = np.unique(angles, axis=0, return_inverse=True)
    margins, gradients = [], []
    joint_count = np.minimum(np.arange(1, len(limits.box_bodies) + 1), angles.shape[1])
    for q in points:
        frames, origins, axes = kin.fk_chain(q)
        pos = np.stack([frames[name][0] for name in limits.box_bodies])
        J = np.stack(
            [
                kin.link_point_jacobian(origins, axes, n, point)
                for n, point in zip(joint_count, pos, strict=True)
            ]
        )
        margins.append(limits.box_signs * ((pos - kin.base_pos)[:, limits.box_axes] - limits.box_bounds))
        gradients.append(limits.box_signs[None, :, None] * J[:, limits.box_axes])
    return np.asarray(margins)[index], np.asarray(gradients)[index], joint_count


def learned_rows(jets, chart: BrakingChart, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply interval chain-rule and certified Hessian remainder to learned margins."""
    count = len(jets.values) // len(chart.q)
    scale = np.repeat(chart.q_slope, count, axis=0)
    radius = np.repeat(chart.q_radius, count, axis=0)
    max_slope = scale + radius
    displacement = max_slope * chart.width
    curvature = 0.5 * np.einsum("ni,nij->nj", displacement, jets.hessians) * max_slope
    grad = jets.gradients
    penalty = np.abs(grad) * radius + curvature
    normal = grad * scale
    keep = jets.values < (np.abs(normal) + penalty) @ chart.width
    return np.column_stack((-normal[keep], penalty[keep])), (jets.values - normal @ anchor)[keep]
