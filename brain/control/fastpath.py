"""Compiled control hot path.

Numerically identical ports of the per-tick numpy kernels. Python per-op
overhead dominates the control step; numba nopython removes it. Every
kernel here is verified bitwise-comparable against its numpy reference in
tests, and the references remain for that purpose.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_ALPHA, UR12E_DH_D

_DH_D = np.asarray(UR12E_DH_D, dtype=np.float64)
_DH_A = np.asarray(UR12E_DH_A, dtype=np.float64)
_DH_ALPHA = np.asarray(UR12E_DH_ALPHA, dtype=np.float64)


@njit(cache=True)
def ur_chain(q, dh_d, dh_a, dh_alpha, base_pos):
    """Compiled equivalent of hard_barrier._batch_ur_chain."""
    n = q.shape[0]
    c = np.cos(q)
    s = np.sin(q)
    transforms = np.zeros((n, 4, 4))
    for r in range(n):
        transforms[r, 0, 0] = -1.0
        transforms[r, 0, 3] = base_pos[0]
        transforms[r, 1, 1] = -1.0
        transforms[r, 1, 3] = base_pos[1]
        transforms[r, 2, 2] = 1.0
        transforms[r, 2, 3] = base_pos[2]
        transforms[r, 3, 3] = 1.0
    origins = np.empty((n, 6, 3))
    axes = np.empty((n, 6, 3))
    link_points = np.empty((n, 7, 3))
    for joint in range(6):
        d = dh_d[joint]
        a = dh_a[joint]
        alpha = dh_alpha[joint]
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        newt = np.empty((n, 4, 4))
        for r in range(n):
            ct = c[r, joint]
            st = s[r, joint]
            l00 = ct
            l01 = -st * ca
            l02 = st * sa
            l03 = a * ct
            l10 = st
            l11 = ct * ca
            l12 = -ct * sa
            l13 = a * st
            l21 = sa
            l22 = ca
            l23 = d
            for i in range(4):
                ti0 = transforms[r, i, 0]
                ti1 = transforms[r, i, 1]
                ti2 = transforms[r, i, 2]
                ti3 = transforms[r, i, 3]
                newt[r, i, 0] = ti0 * l00 + ti1 * l10
                newt[r, i, 1] = ti0 * l01 + ti1 * l11 + ti2 * l21
                newt[r, i, 2] = ti0 * l02 + ti1 * l12 + ti2 * l22
                newt[r, i, 3] = ti0 * l03 + ti1 * l13 + ti2 * l23 + ti3
        transforms = newt
        for r in range(n):
            px = transforms[r, 0, 3]
            py = transforms[r, 1, 3]
            pz = transforms[r, 2, 3]
            ox = px - a * transforms[r, 0, 0]
            oy = py - a * transforms[r, 1, 0]
            oz = pz - a * transforms[r, 2, 0]
            origins[r, joint, 0] = ox
            origins[r, joint, 1] = oy
            origins[r, joint, 2] = oz
            ax = transforms[r, 0, 1] * sa + transforms[r, 0, 2] * ca
            ay = transforms[r, 1, 1] * sa + transforms[r, 1, 2] * ca
            az = transforms[r, 2, 1] * sa + transforms[r, 2, 2] * ca
            axes[r, joint, 0] = ax
            axes[r, joint, 1] = ay
            axes[r, joint, 2] = az
            link_points[r, joint, 0] = ox
            link_points[r, joint, 1] = oy
            link_points[r, joint, 2] = oz
    for r in range(n):
        link_points[r, 6, 0] = transforms[r, 0, 3]
        link_points[r, 6, 1] = transforms[r, 1, 3]
        link_points[r, 6, 2] = transforms[r, 2, 3]
    return link_points, origins, axes


@njit(cache=True)
def box_geometry(q, base_pos, box_bodies_index, box_axes, box_signs, box_bounds, dh_d, dh_a, dh_alpha):
    """Compiled equivalent of box_geometry_fast.

    box_bodies_index: canonical body indices (0..6) for the configured
    bodies. box_axes selects the constrained Cartesian directions.
    """
    link_points, origins, axes = ur_chain(q, dh_d, dh_a, dh_alpha, base_pos)
    n = q.shape[0]
    nb = len(box_bodies_index)
    na = len(box_axes)
    all_count = np.array([1, 2, 3, 4, 5, 6, 6])
    count = np.empty(nb, dtype=np.int64)
    for i in range(nb):
        count[i] = all_count[box_bodies_index[i]]
    margins = np.empty((n, nb, na))
    gradients = np.zeros((n, nb, na, 6))
    for r in range(n):
        for bi in range(nb):
            body = box_bodies_index[bi]
            for ai in range(na):
                axis = box_axes[ai]
                displaced = link_points[r, body, axis] - base_pos[axis]
                margins[r, bi, ai] = box_signs[ai] * (displaced - box_bounds[ai])
            for ai in range(na):
                axis = box_axes[ai]
                for j in range(6):
                    if j < count[bi]:
                        lx = link_points[r, body, 0] - origins[r, j, 0]
                        ly = link_points[r, body, 1] - origins[r, j, 1]
                        lz = link_points[r, body, 2] - origins[r, j, 2]
                        axx = axes[r, j, 0]
                        axy = axes[r, j, 1]
                        axz = axes[r, j, 2]
                        cx = axy * lz - axz * ly
                        cy = axz * lx - axx * lz
                        cz = axx * ly - axy * lx
                        if axis == 0:
                            gradients[r, bi, ai, j] = box_signs[ai] * cx
                        elif axis == 1:
                            gradients[r, bi, ai, j] = box_signs[ai] * cy
                        else:
                            gradients[r, bi, ai, j] = box_signs[ai] * cz
    return margins, gradients, count


@njit(cache=True)
def box_rows_kernel(g, grad, joint_count, q_slope, q_radius, width, anchor, fixed, length):
    """Compiled algebra of hard_barrier.box_rows after geometry evaluation.

    Returns row blocks in <= form over [u, t], the bound vector, the keep
    mask and the minimum raw margin.
    """
    n = g.shape[0]
    nb = g.shape[1]
    na = g.shape[2]
    scale = q_slope
    radius = q_radius
    slope = np.empty((n, nb, na, 6))
    error = np.empty((n, nb, na, 6))
    fixed_linear = np.zeros((n, nb, na))
    ga = np.empty((n, nb, na))
    for r in range(n):
        for b in range(nb):
            active = joint_count[b]
            for a in range(na):
                acc_slope = 0.0
                acc_err = 0.0
                acc_fixed = 0.0
                for j in range(6):
                    act = 1.0 if j < active else 0.0
                    ms = (scale[r, j] + radius[r, j]) * act
                    curv = 0.0
                    for jj in range(6):
                        actj = 1.0 if jj < active else 0.0
                        msj = (scale[r, jj] + radius[r, jj]) * actj
                        curv += msj * width[jj]
                    curv = 0.5 * length * curv * ms
                    gj = grad[r, b, a, j]
                    slope[r, b, a, j] = gj * scale[r, j]
                    error[r, b, a, j] = abs(gj) * radius[r, j] + curv
                    acc_slope += abs(slope[r, b, a, j]) * width[j]
                    acc_err += error[r, b, a, j] * width[j]
                    acc_fixed += abs(gj) * fixed[r, j]
                fixed_linear[r, b, a] = acc_fixed
                ga[r, b, a] = acc_slope + acc_err
    keep = np.zeros((n, nb, na), dtype=np.bool_)
    total = 0
    for r in range(n):
        for b in range(nb):
            for a in range(na):
                if g[r, b, a] < ga[r, b, a] + fixed_linear[r, b, a]:
                    keep[r, b, a] = True
                    total += 1
    rows = np.empty((total, 12))
    bounds = np.empty(total)
    idx = 0
    gmin = 1e30
    for r in range(n):
        for b in range(nb):
            for a in range(na):
                if g[r, b, a] < gmin:
                    gmin = g[r, b, a]
                if not keep[r, b, a]:
                    continue
                rhs = g[r, b, a] - fixed_linear[r, b, a]
                for j in range(6):
                    rows[idx, j] = -slope[r, b, a, j]
                    rows[idx, 6 + j] = error[r, b, a, j]
                    rhs -= slope[r, b, a, j] * anchor[j]
                bounds[idx] = rhs
                idx += 1
    return rows, bounds, keep, gmin




@njit(cache=True)
def jets_kernel(q, context, q_width, W, bias, out_w, out_bias, amplitude, out_abs,
                covariance, remainder):
    """Compiled MarginEnvelope.jets (pre-threshold values, gradients, Hessians).

    q: (n,6); context: (n,ctx) tiled; q_width: (n,6); covariance: (n,H,H)
    or empty (n,0,0); remainder: (n,H). Mirrors the numpy reference
    operation for operation, row by row.
    """
    n = q.shape[0]
    H = W.shape[0]
    has_cov = covariance.ndim == 3 and covariance.shape[1] > 0
    sine = np.sin(q)
    cosine = np.cos(q)
    values = np.empty(n)
    gradients = np.zeros((n, 6))
    Hout = np.zeros((n, 6, 6))
    inv_sqrt3 = 0.5773502691896258
    tiny = 2.220446049250313e-16
    for r in range(n):
        hidden = np.empty(H)
        for h in range(H):
            acc = bias[h]
            for j in range(6):
                acc += sine[r, j] * W[h, j] + cosine[r, j] * W[h, 6 + j]
            for k in range(context.shape[1]):
                acc += context[r, k] * W[h, 12 + k]
            hidden[h] = acc
        # Independent-strip certificate.
        ind_hidden = np.empty(H)
        ind_deriv = np.empty(H)
        marg = np.empty(H)
        ind_val = out_bias
        for h in range(H):
            m = remainder[r, h]
            if has_cov:
                m = np.sqrt(max(0.0, covariance[r, h, h])) + remainder[r, h]
            marg[h] = m
            sgn = 1.0 if out_w[h] > 0.0 else (-1.0 if out_w[h] < 0.0 else 0.0)
            z = hidden[h] - sgn * m
            ind_hidden[h] = z
            t = np.tanh(z)
            ind_val += t * out_w[h]
            ind_deriv[h] = out_w[h] * (1.0 - t * t)
        # Affine covariance certificate.
        aff_val = -1e30
        aff_linear = np.zeros(H)
        if has_cov:
            constant = out_bias
            uncorr = 0.0
            for h in range(H):
                rad = 0.0
                for j in range(6):
                    rad += q_width[r, j] * amplitude[h, j]
                affine_radius = rad + marg[h]
                lower_z = hidden[h] - affine_radius
                upper_z = hidden[h] + affine_radius
                span = upper_z - lower_z
                tanh_nom = np.tanh(hidden[h])
                if span > 0.0:
                    slope = (np.tanh(upper_z) - np.tanh(lower_z)) / max(span, tiny)
                else:
                    slope = 1.0 - tanh_nom * tanh_nom
                slope = min(1.0, max(tiny, slope))
                critical = np.arccosh(1.0 / np.sqrt(slope))
                low_b = 1e30
                high_b = -1e30
                c3 = min(max(critical, lower_z), upper_z)
                c4 = min(max(-critical, lower_z), upper_z)
                for cand in (lower_z, upper_z, c3, c4):
                    err = np.tanh(cand) - slope * cand
                    if err < low_b:
                        low_b = err
                    if err > high_b:
                        high_b = err
                intercept = low_b if out_w[h] >= 0.0 else high_b
                lin = out_w[h] * slope
                aff_linear[h] = lin
                constant += lin * hidden[h] + out_w[h] * intercept
                uncorr += abs(lin) * remainder[r, h]
            quad = 0.0
            for h1 in range(H):
                acc = 0.0
                for h2 in range(H):
                    acc += covariance[r, h1, h2] * aff_linear[h2]
                quad += aff_linear[h1] * acc
            aff_val = constant - np.sqrt(max(0.0, quad)) - uncorr
        use_affine = False
        aff_H = np.zeros((6, 6))
        ind_H = np.zeros((6, 6))
        have_ind_H = False
        if has_cov:
            aff_quad = 0.0
            for j in range(6):
                accs = 0.0
                accc = 0.0
                for h in range(H):
                    accs += aff_linear[h] * W[h, j]
                    accc += aff_linear[h] * W[h, 6 + j]
                dj = np.hypot(accs, accc)
                aff_H[j, j] = dj
                aff_quad += 0.5 * q_width[r, j] * dj * q_width[r, j]
            if aff_val - aff_quad >= ind_val:
                use_affine = True
            else:
                have_ind_H = True
                tanh_first = np.empty(H)
                tanh_second = np.empty(H)
                for h in range(H):
                    rad = 0.0
                    for j in range(6):
                        rad += q_width[r, j] * amplitude[h, j]
                    z_min = ind_hidden[h] - rad
                    z_max = ind_hidden[h] + rad
                    closest = max(z_min, -z_max, 0.0)
                    farthest = max(abs(z_min), abs(z_max))
                    tl = np.tanh(closest)
                    th = np.tanh(farthest)
                    extremum = min(max(inv_sqrt3, tl), th)
                    tanh_first[h] = (1.0 - tl * tl) * out_abs[h]
                    tanh_second[h] = 2.0 * extremum * (1.0 - extremum * extremum) * out_abs[h]
                ind_quad = 0.0
                for i in range(6):
                    for j in range(6):
                        acc = 0.0
                        for h in range(H):
                            acc += tanh_second[h] * amplitude[h, i] * amplitude[h, j]
                        if i == j:
                            for h in range(H):
                                acc += tanh_first[h] * amplitude[h, j]
                        ind_H[i, j] = acc
                        ind_quad += 0.5 * q_width[r, i] * acc * q_width[r, j]
                use_affine = (aff_val - aff_quad) >= (ind_val - ind_quad)
        values[r] = aff_val if use_affine else ind_val
        # Gradients: trig chain rule of the selected preactivation weights.
        for j in range(6):
            acc = 0.0
            for h in range(H):
                coeff = aff_linear[h] if use_affine else ind_deriv[h]
                acc += coeff * W[h, j]
            accc = 0.0
            for h in range(H):
                coeff = aff_linear[h] if use_affine else ind_deriv[h]
                accc += coeff * W[h, 6 + j]
            gradients[r, j] = cosine[r, j] * acc - sine[r, j] * accc
        if use_affine:
            for i in range(6):
                for j in range(6):
                    Hout[r, i, j] = aff_H[i, j]
        elif have_ind_H:
            for i in range(6):
                for j in range(6):
                    Hout[r, i, j] = ind_H[i, j]
        else:
            # trig_hessian over the independent shifted hidden range.
            tanh_first = np.empty(H)
            tanh_second = np.empty(H)
            for h in range(H):
                rad = 0.0
                for j in range(6):
                    rad += q_width[r, j] * amplitude[h, j]
                z_min = ind_hidden[h] - rad
                z_max = ind_hidden[h] + rad
                closest = max(z_min, -z_max, 0.0)
                farthest = max(abs(z_min), abs(z_max))
                tl = np.tanh(closest)
                th = np.tanh(farthest)
                extremum = min(max(inv_sqrt3, tl), th)
                tanh_first[h] = (1.0 - tl * tl) * out_abs[h]
                tanh_second[h] = 2.0 * extremum * (1.0 - extremum * extremum) * out_abs[h]
            for i in range(6):
                for j in range(6):
                    acc = 0.0
                    for h in range(H):
                        acc += tanh_second[h] * amplitude[h, i] * amplitude[h, j]
                    Hout[r, i, j] = acc
            for j in range(6):
                acc = 0.0
                for h in range(H):
                    acc += tanh_first[h] * amplitude[h, j]
                Hout[r, j, j] += acc
    return values, gradients, Hout


@njit(cache=True)
def jets_fk_kernel(q, hidden_all, fk_jac, q_width, W, out_w, out_bias,
                   trig_amp, amplitude, fk_norms, fk_hess_lever, out_abs,
                   cov_factor, cov_diag, remainder):
    """Compiled FK-augmented MarginEnvelope.jets matching the numpy reference exactly.

    hidden_all: (n, H) precomputed preactivations (BLAS gemm).
    cov_factor: (cov_n, H, r) low-rank PSD factor with cov = F @ F.T (r=0 when no cov).
    cov_diag: (cov_n, H) diagonal of cov (>= 0).
    """
    n = q.shape[0]
    H = W.shape[0]
    fk_dim = fk_jac.shape[1]
    has_cov = cov_factor.ndim == 3 and cov_factor.shape[2] > 0
    cov_n = cov_factor.shape[0] if has_cov else 1
    rank = cov_factor.shape[2] if has_cov else 0
    sine = np.sin(q)
    cosine = np.cos(q)
    values = np.empty(n)
    gradients = np.zeros((n, 6))
    Hout = np.zeros((n, 6, 6))
    inv_sqrt3 = 0.5773502691896258
    tiny = 2.220446049250313e-16
    for r in range(n):
        c_idx = r % cov_n
        hidden = hidden_all[r]
        ind_hidden = np.empty(H)
        ind_deriv = np.empty(H)
        marg = np.empty(H)
        ind_val = out_bias
        for h in range(H):
            m = remainder[r, h]
            if has_cov:
                m = np.sqrt(max(0.0, cov_diag[c_idx, h])) + remainder[r, h]
            marg[h] = m
            sgn = 1.0 if out_w[h] > 0.0 else (-1.0 if out_w[h] < 0.0 else 0.0)
            z = hidden[h] - sgn * m
            ind_hidden[h] = z
            t = np.tanh(z)
            ind_val += t * out_w[h]
            ind_deriv[h] = out_w[h] * (1.0 - t * t)
        aff_val = -1e30
        aff_linear = np.zeros(H)
        if has_cov:
            constant = out_bias
            uncorr = 0.0
            for h in range(H):
                rad = 0.0
                for j in range(6):
                    rad += q_width[r, j] * amplitude[h, j]
                affine_radius = rad + marg[h]
                lower_z = hidden[h] - affine_radius
                upper_z = hidden[h] + affine_radius
                span = upper_z - lower_z
                tanh_nom = np.tanh(hidden[h])
                if span > 0.0:
                    slope = (np.tanh(upper_z) - np.tanh(lower_z)) / max(span, tiny)
                else:
                    slope = 1.0 - tanh_nom * tanh_nom
                slope = min(1.0, max(tiny, slope))
                critical = np.arccosh(1.0 / np.sqrt(slope))
                low_b = 1e30
                high_b = -1e30
                c3 = min(max(critical, lower_z), upper_z)
                c4 = min(max(-critical, lower_z), upper_z)
                for cand in (lower_z, upper_z, c3, c4):
                    err = np.tanh(cand) - slope * cand
                    if err < low_b:
                        low_b = err
                    if err > high_b:
                        high_b = err
                intercept = low_b if out_w[h] >= 0.0 else high_b
                lin = out_w[h] * slope
                aff_linear[h] = lin
                constant += lin * hidden[h] + out_w[h] * intercept
                uncorr += abs(lin) * remainder[r, h]
            quad = 0.0
            for d in range(rank):
                acc = 0.0
                for h in range(H):
                    acc += cov_factor[c_idx, h, d] * aff_linear[h]
                quad += acc * acc
            aff_val = constant - np.sqrt(max(0.0, quad)) - uncorr
        use_affine = False
        aff_H = np.zeros((6, 6))
        ind_H = np.zeros((6, 6))
        have_ind_H = False
        fk_coeff_aff = np.empty(fk_dim)
        if has_cov:
            for f in range(fk_dim):
                acc = 0.0
                for h in range(H):
                    acc += aff_linear[h] * W[h, 12 + f]
                fk_coeff_aff[f] = acc
            for j in range(6):
                accs = 0.0
                accc = 0.0
                for h in range(H):
                    accs += aff_linear[h] * W[h, j]
                    accc += aff_linear[h] * W[h, 6 + j]
                aff_H[j, j] = np.hypot(accs, accc)
            for m in range(7):
                nx = fk_coeff_aff[3 * m]
                ny = fk_coeff_aff[3 * m + 1]
                nz = fk_coeff_aff[3 * m + 2]
                mnorm = np.sqrt(nx * nx + ny * ny + nz * nz)
                for i in range(6):
                    for j in range(6):
                        aff_H[i, j] += mnorm * fk_hess_lever[m, i, j]
            aff_quad = 0.0
            for i in range(6):
                for j in range(6):
                    aff_quad += 0.5 * q_width[r, i] * aff_H[i, j] * q_width[r, j]
            if aff_val - aff_quad >= ind_val:
                use_affine = True
            else:
                have_ind_H = True
                tanh_first = np.empty(H)
                tanh_second = np.empty(H)
                for h in range(H):
                    rad = 0.0
                    for j in range(6):
                        rad += q_width[r, j] * amplitude[h, j]
                    z_min = ind_hidden[h] - rad
                    z_max = ind_hidden[h] + rad
                    closest = max(z_min, -z_max, 0.0)
                    farthest = max(abs(z_min), abs(z_max))
                    tl = np.tanh(closest)
                    th = np.tanh(farthest)
                    extremum = min(max(inv_sqrt3, tl), th)
                    tanh_first[h] = (1.0 - tl * tl) * out_abs[h]
                    tanh_second[h] = 2.0 * extremum * (1.0 - extremum * extremum) * out_abs[h]
                for i in range(6):
                    for j in range(6):
                        acc = 0.0
                        for h in range(H):
                            acc += tanh_second[h] * amplitude[h, i] * amplitude[h, j]
                        ind_H[i, j] = acc
                for j in range(6):
                    acc = 0.0
                    for h in range(H):
                        acc += tanh_first[h] * trig_amp[h, j]
                    ind_H[j, j] += acc
                for m in range(7):
                    macc = 0.0
                    for h in range(H):
                        macc += tanh_first[h] * fk_norms[h, m]
                    for i in range(6):
                        for j in range(6):
                            ind_H[i, j] += macc * fk_hess_lever[m, i, j]
                ind_quad = 0.0
                for i in range(6):
                    for j in range(6):
                        ind_quad += 0.5 * q_width[r, i] * ind_H[i, j] * q_width[r, j]
                use_affine = (aff_val - aff_quad) >= (ind_val - ind_quad)
        values[r] = aff_val if use_affine else ind_val
        # Gradients: trig + FK chain rule.
        fk_coeff = np.empty(fk_dim)
        if use_affine:
            for f in range(fk_dim):
                fk_coeff[f] = fk_coeff_aff[f]
        else:
            for f in range(fk_dim):
                acc = 0.0
                for h in range(H):
                    acc += ind_deriv[h] * W[h, 12 + f]
                fk_coeff[f] = acc
        for j in range(6):
            accs = 0.0
            accc = 0.0
            for h in range(H):
                coeff = aff_linear[h] if use_affine else ind_deriv[h]
                accs += coeff * W[h, j]
                accc += coeff * W[h, 6 + j]
            grad_j = cosine[r, j] * accs - sine[r, j] * accc
            for f in range(fk_dim):
                grad_j += fk_coeff[f] * fk_jac[r, f, j]
            gradients[r, j] = grad_j
        if use_affine:
            for i in range(6):
                for j in range(6):
                    Hout[r, i, j] = aff_H[i, j]
        elif have_ind_H:
            for i in range(6):
                for j in range(6):
                    Hout[r, i, j] = ind_H[i, j]
        else:
            tanh_first = np.empty(H)
            tanh_second = np.empty(H)
            for h in range(H):
                rad = 0.0
                for j in range(6):
                    rad += q_width[r, j] * amplitude[h, j]
                z_min = ind_hidden[h] - rad
                z_max = ind_hidden[h] + rad
                closest = max(z_min, -z_max, 0.0)
                farthest = max(abs(z_min), abs(z_max))
                tl = np.tanh(closest)
                th = np.tanh(farthest)
                extremum = min(max(inv_sqrt3, tl), th)
                tanh_first[h] = (1.0 - tl * tl) * out_abs[h]
                tanh_second[h] = 2.0 * extremum * (1.0 - extremum * extremum) * out_abs[h]
            for i in range(6):
                for j in range(6):
                    acc = 0.0
                    for h in range(H):
                        acc += tanh_second[h] * amplitude[h, i] * amplitude[h, j]
                    Hout[r, i, j] = acc
            for j in range(6):
                acc = 0.0
                for h in range(H):
                    acc += tanh_first[h] * trig_amp[h, j]
                Hout[r, j, j] += acc
            for m in range(7):
                macc = 0.0
                for h in range(H):
                    macc += tanh_first[h] * fk_norms[h, m]
                for i in range(6):
                    for j in range(6):
                        Hout[r, i, j] += macc * fk_hess_lever[m, i, j]
    return values, gradients, Hout
