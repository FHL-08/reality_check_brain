"""Braking-trajectory affine lower bounds for hard, discrete safety rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_ALPHA, UR12E_DH_D, UR12eDQKinematics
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




_CANONICAL_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                     "wrist_2_link", "wrist_3_link", "tool0")


def _compiled_box_rows(kin, limits, chart, anchor, fixed, inverse_q, unique_q):
    """Numba fast path for box_rows; None when the inputs leave its envelope."""
    try:
        from brain.control.fastpath import _DH_A, _DH_ALPHA, _DH_D, box_geometry, box_rows_kernel
    except ImportError:
        return None
    if fixed.ndim != 2:
        fixed = np.broadcast_to(fixed, (len(chart.q), 6)).copy()
    body_index = getattr(limits, "_box_body_index", None)
    if body_index is None:
        body_index = np.array([_CANONICAL_BODIES.index(name) for name in limits.box_bodies])
        try:
            limits._box_body_index = body_index
        except (AttributeError, TypeError):
            pass
    g_u, grad_u, joint_count = box_geometry(
        np.ascontiguousarray(unique_q), np.asarray(kin.base_pos, dtype=np.float64),
        body_index, np.asarray(limits.box_axes), np.asarray(limits.box_signs, dtype=np.float64),
        np.asarray(limits.box_bounds), _DH_D, _DH_A, _DH_ALPHA,
    )
    g = g_u[inverse_q]
    grad = grad_u[inverse_q]
    length = float(np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum())
    rows, bounds, keep, gmin = box_rows_kernel(
        np.ascontiguousarray(g), np.ascontiguousarray(grad), np.asarray(joint_count),
        np.ascontiguousarray(chart.q_slope), np.ascontiguousarray(chart.q_radius),
        np.ascontiguousarray(chart.width), np.ascontiguousarray(anchor),
        np.ascontiguousarray(fixed), length,
    )
    return rows, bounds, float(gmin)


def box_rows(
    kin: UR12eDQKinematics,
    limits: EngineLimits,
    chart: BrakingChart,
    anchor: np.ndarray,
    fixed_error: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hard kernel rows over [u, t] with t >= |u - anchor|, in <= form."""
    unique_q, inverse_q = np.unique(chart.q, axis=0, return_inverse=True)
    fixed = np.zeros_like(anchor) if fixed_error is None else np.asarray(fixed_error, dtype=float)
    compiled = _compiled_box_rows(kin, limits, chart, anchor, fixed, inverse_q, unique_q)
    if compiled is not None:
        return compiled
    g_u, grad_u, joint_count = box_geometry_fast(kin, limits, unique_q)
    g, grad = g_u[inverse_q], grad_u[inverse_q]
    scale = chart.q_slope[:, None, None, :]
    radius = chart.q_radius[:, None, None, :]
    length = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
    active_axes = np.arange(len(anchor)) < joint_count[:, None]
    max_slope = (scale + radius) * active_axes[None, :, None, :]
    curvature = 0.5 * length * (max_slope @ chart.width)[..., None] * max_slope
    slope = grad * scale
    error = np.abs(grad) * radius + curvature
    # Tracking error is an action-independent displacement around every
    # nominal braking pose. Charge its first-order term exactly and use the
    # maximum action displacement for the cross curvature, which is
    # conservative for smaller commands.
    if fixed.ndim == 1:
        fixed_linear = np.einsum("...j,j->...", np.abs(grad), fixed)
    else:
        fixed_linear = np.sum(np.abs(grad) * fixed[:, None, None, :], axis=-1)
    fixed_total = float(np.sum(np.abs(fixed), axis=-1).max(initial=0.0)) if fixed.ndim > 1 else float(np.sum(np.abs(fixed)))
    # The action-dependent part of z^T H e is linear in each epigraph
    # variable because |z_i| <= max_slope_i t_i. Charging it as a constant
    # would reject even the zero-deviation braking witness.
    deduction = fixed_linear
    keep = g < (np.abs(slope) + error) @ chart.width + deduction
    return (np.column_stack((-slope[keep], error[keep])),
            (g - deduction - slope @ anchor)[keep], float(g.min()))


def _batch_ur_chain(kin: UR12eDQKinematics, angles: np.ndarray):
    """Vectorized standard-DH link origins, axes and safety-body points."""
    q = np.asarray(angles, dtype=float)
    n = len(q)
    c, s = np.cos(q), np.sin(q)
    base = np.array([[-1.0, 0.0, 0.0, kin.base_pos[0]],
                     [0.0, -1.0, 0.0, kin.base_pos[1]],
                     [0.0, 0.0, 1.0, kin.base_pos[2]],
                     [0.0, 0.0, 0.0, 1.0]])
    transforms = np.repeat(base[None], n, axis=0)
    origins = np.empty((n, 6, 3))
    axes = np.empty((n, 6, 3))
    link_points = np.empty((n, 7, 3))
    eye = np.eye(4)
    for joint, (d, a, alpha) in enumerate(zip(UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA, strict=True)):
        ca, sa = np.cos(alpha), np.sin(alpha)
        local = np.repeat(eye[None], n, axis=0)
        ct, st = c[:, joint], s[:, joint]
        local[:, 0, 0] = ct
        local[:, 0, 1] = -st * ca
        local[:, 0, 2] = st * sa
        local[:, 0, 3] = a * ct
        local[:, 1, 0] = st
        local[:, 1, 1] = ct * ca
        local[:, 1, 2] = -ct * sa
        local[:, 1, 3] = a * st
        local[:, 2, 1] = sa
        local[:, 2, 2] = ca
        local[:, 2, 3] = d
        transforms = transforms @ local
        rotation = transforms[:, :3, :3]
        point = transforms[:, :3, 3]
        origins[:, joint] = point - a * rotation[:, :, 0]
        link_rotation = rotation @ np.array([[1.0, 0.0, 0.0], [0.0, ca, sa], [0.0, -sa, ca]])
        axes[:, joint] = link_rotation[:, :, 2]
        link_points[:, joint] = origins[:, joint]
    link_points[:, 6] = transforms[:, :3, 3]
    return link_points, origins, axes


def box_geometry_fast(kin: UR12eDQKinematics, limits: EngineLimits, angles: np.ndarray):
    """Vectorized equivalent of box_geometry for the configured hard-box bodies."""
    all_points, origins, axes = _batch_ur_chain(kin, angles)
    canonical = (
        "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
        "wrist_2_link", "wrist_3_link", "tool0",
    )
    body_index = np.array([canonical.index(name) for name in limits.box_bodies])
    all_count = np.r_[np.arange(1, 7), 6]
    count = all_count[body_index]
    points = all_points[:, body_index]
    displaced = (points - kin.base_pos)[:, :, limits.box_axes]
    margins = limits.box_signs * (displaced - limits.box_bounds)
    gradients = np.zeros((len(angles), len(body_index), len(limits.box_axes), 6))
    for output_body, source_body in enumerate(body_index):
        active = np.arange(6) < count[output_body]
        lever = points[:, output_body, None, :] - origins
        linear = np.cross(axes, lever)
        linear[:, ~active] = 0.0
        gradients[:, output_body] = limits.box_signs[None, :, None] * linear.transpose(0, 2, 1)[:, limits.box_axes]
    return margins, gradients, count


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


def learned_rows(
    jets,
    chart: BrakingChart,
    anchor: np.ndarray,
    fixed_error: np.ndarray | None = None,
    one_tick_reach: np.ndarray | None = None,
    speed_residual_slope: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply interval chain-rule and certified Hessian remainder to learned margins."""
    count = len(jets.values) // len(chart.q)
    fixed = np.zeros_like(anchor) if fixed_error is None else np.asarray(fixed_error, dtype=float)
    if fixed.ndim == 2:
        if len(fixed) != len(chart.q):
            raise ValueError("per-sample scenario error must match braking chart length")
        fixed = np.repeat(fixed, count, axis=0)
    scale = np.repeat(chart.q_slope, count, axis=0)
    radius = np.repeat(chart.q_radius, count, axis=0)
    max_slope = scale + radius
    displacement = max_slope * chart.width
    curvature = 0.5 * np.einsum("ni,nij->nj", displacement, jets.hessians) * max_slope
    grad = jets.gradients
    penalty = np.abs(grad) * radius + curvature
    normal = grad * scale
    if fixed.ndim == 2:
        fixed_linear = np.sum(np.abs(grad) * fixed, axis=1)
        fixed_quadratic = 0.5 * np.einsum("ni,nij,nj->n", fixed, jets.hessians, fixed)
        fixed_cross = np.einsum("nij,nj->ni", jets.hessians, fixed) * max_slope
    else:
        fixed_linear = np.abs(grad) @ fixed
        fixed_quadratic = 0.5 * np.einsum("i,nij,j->n", fixed, jets.hessians, fixed)
        fixed_cross = np.einsum("nij,j->ni", jets.hessians, fixed) * max_slope
    # For symmetric Hessian bounds, (z+e)^T H (z+e)/2 expands to
    # z^T H z/2 + z^T H e + e^T H e/2. Since |z_i| <= max_slope_i t_i,
    # the cross term z^T H e enters the epigraph coefficient on t, while
    # |grad|·e + e^T H e/2 is the constant deduction at the witness (t = 0).
    penalty = penalty + fixed_cross
    if speed_residual_slope is not None:
        ss = np.asarray(speed_residual_slope, dtype=float)
        if len(ss) != len(chart.q):
            raise ValueError("speed residual slope must match braking chart length")
        ss_rep = np.repeat(ss, count, axis=0)
        # Cross-joint coupling: any joint accelerating increases max_j |u_j| by
        # at most sum_j t_j, enlarging every joint's tail residual linearly
        # (both linear gradient and quadratic Hessian remainder).
        max_du = float(np.max(chart.width))
        fixed_2d = fixed if fixed.ndim == 2 else np.broadcast_to(fixed, ss_rep.shape)
        ss_quad = np.einsum("ni,nij,nj->n", fixed_2d + 0.5 * ss_rep * max_du, jets.hessians, ss_rep)
        ss_cross = np.einsum("ni,nij,nj->n", displacement, jets.hessians, ss_rep)
        penalty = penalty + (np.sum(np.abs(grad) * ss_rep, axis=1) + ss_quad + ss_cross)[:, None]
    deduction = fixed_linear + fixed_quadratic
    if one_tick_reach is not None:
        reach = np.asarray(one_tick_reach, dtype=float)
        if reach.shape != anchor.shape:
            raise ValueError("one-tick reach must match the joint count")
        reach = np.repeat(reach[None, :], len(jets.values), axis=0)
        # Re-solving one tick later shifts every reachable posture by at most
        # one_tick_reach. Tighten each learned margin by its certified first-order
        # change plus the same elementwise Hessian remainder used for the
        # action epigraph.
        quadratic = 0.5 * np.einsum("ni,nij,nj->n", reach, jets.hessians, reach)
        recursion = np.sum(np.abs(grad) * reach, axis=1) + quadratic
        deduction = deduction + recursion
    keep = jets.values < (np.abs(normal) + penalty) @ chart.width + deduction
    return (np.column_stack((-normal[keep], penalty[keep])),
            (jets.values - deduction - normal @ anchor)[keep])
