"""Learned instantaneous margins with a certified second derivative in joint coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_ALPHA, UR12E_DH_D, UR12eDQKinematics

FK_TIP_OFFSET_M = 0.21
FK_FEATURE_DIM = 21  # 7 3D vectors: p_elbow, p_wrist1, p_flange, p_tip, x_tool, y_tool, z_tool


def _build_fk_levers() -> tuple[np.ndarray, np.ndarray]:
    """Exact certified global 1st- and 2nd-derivative lever bounds for UR12e FK features."""
    a_abs = np.abs(UR12E_DH_A)
    d_abs = np.abs(UR12E_DH_D)
    lever = np.zeros((7, 6), dtype=np.float64)
    for m, (k_m, tip_len) in enumerate(((2, 0.0), (4, 0.0), (6, 0.0), (6, FK_TIP_OFFSET_M))):
        for j in range(k_m):
            val = float(a_abs[j:k_m].sum() + d_abs[j + 1 : k_m].sum() + tip_len)
            if m == 3 and j == 5:
                val = 0.0  # p_tip lies on the joint-5 rotation axis u_5.
            lever[m, j] = val
    lever[4, :6] = 1.0  # x_tool
    lever[5, :6] = 1.0  # y_tool
    lever[6, :5] = 1.0  # z_tool (parallel to joint-5 axis u_5)
    hess = np.zeros((7, 6, 6), dtype=np.float64)
    for m in range(7):
        for i in range(6):
            for j in range(6):
                hess[m, i, j] = lever[m, max(i, j)]
    return lever, hess


FK_LEVER, FK_HESSIAN_LEVER = _build_fk_levers()
_OFFICIAL_BASE_POS: np.ndarray | None = None


def _official_base_pos() -> np.ndarray:
    global _OFFICIAL_BASE_POS
    if _OFFICIAL_BASE_POS is None:
        _OFFICIAL_BASE_POS = np.asarray(UR12eDQKinematics.official_cell().base_pos, dtype=np.float64)
    return _OFFICIAL_BASE_POS


def ur12e_fk_features_and_jacobian(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytical UR12e FK features (N, 21) and exact joint Jacobian (N, 21, 6)."""
    q = np.asarray(q, dtype=np.float64)
    n = len(q)
    c, s = np.cos(q), np.sin(q)
    T = np.zeros((n, 4, 4), dtype=np.float64)
    T[:, 0, 0] = -1.0
    T[:, 1, 1] = -1.0
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = 1.0
    T[:, :3, 3] = _official_base_pos()
    origins = np.empty((n, 6, 3), dtype=np.float64)
    axes = np.empty((n, 6, 3), dtype=np.float64)
    pts_after = np.empty((n, 6, 3), dtype=np.float64)
    eye = np.eye(4, dtype=np.float64)
    for j, (d, a, alpha) in enumerate(zip(UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA, strict=True)):
        ca, sa = np.cos(alpha), np.sin(alpha)
        origins[:, j] = T[:, :3, 3]
        axes[:, j] = T[:, :3, 2]
        local = np.repeat(eye[None], n, axis=0)
        ct, st = c[:, j], s[:, j]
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
        T = T @ local
        pts_after[:, j] = T[:, :3, 3]
    p_elbow = pts_after[:, 1]
    p_wrist1 = pts_after[:, 3]
    p_flange = pts_after[:, 5]
    x_tool = T[:, :3, 0]
    y_tool = T[:, :3, 1]
    z_tool = T[:, :3, 2]
    p_tip = p_flange + FK_TIP_OFFSET_M * z_tool
    feat = np.concatenate((p_elbow, p_wrist1, p_flange, p_tip, x_tool, y_tool, z_tool), axis=-1)
    jac = np.zeros((n, FK_FEATURE_DIM, 6), dtype=np.float64)
    for idx, (pt, k_m) in enumerate(((p_elbow, 2), (p_wrist1, 4), (p_flange, 6), (p_tip, 6))):
        for j in range(k_m):
            jac[:, 3 * idx : 3 * idx + 3, j] = np.cross(axes[:, j], pt - origins[:, j])
    for idx, (vec, k_m) in enumerate(((x_tool, 6), (y_tool, 6), (z_tool, 5)), start=4):
        for j in range(k_m):
            jac[:, 3 * idx : 3 * idx + 3, j] = np.cross(axes[:, j], vec)
    return feat, jac


def ur12e_fk_features_torch(q: torch.Tensor) -> torch.Tensor:
    """Batched PyTorch twin of ur12e_fk_features_and_jacobian for training and calibration."""
    orig = q.shape[:-1]
    qf = q.reshape(-1, 6)
    n = qf.shape[0]
    dtype, device = qf.dtype, qf.device
    c, s = qf.cos(), qf.sin()
    T = torch.zeros((n, 4, 4), dtype=dtype, device=device)
    T[:, 0, 0] = -1.0
    T[:, 1, 1] = -1.0
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = 1.0
    T[:, :3, 3] = torch.as_tensor(_official_base_pos(), dtype=dtype, device=device)
    p_elbow = p_wrist1 = None
    for j, (d, a, alpha) in enumerate(zip(UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA, strict=True)):
        ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
        ct, st = c[:, j], s[:, j]
        L = torch.zeros((n, 4, 4), dtype=dtype, device=device)
        L[:, 0, 0] = ct
        L[:, 0, 1] = -st * ca
        L[:, 0, 2] = st * sa
        L[:, 0, 3] = float(a) * ct
        L[:, 1, 0] = st
        L[:, 1, 1] = ct * ca
        L[:, 1, 2] = -ct * sa
        L[:, 1, 3] = float(a) * st
        L[:, 2, 1] = sa
        L[:, 2, 2] = ca
        L[:, 2, 3] = float(d)
        L[:, 3, 3] = 1.0
        T = T @ L
        if j == 1:
            p_elbow = T[:, :3, 3]
        elif j == 3:
            p_wrist1 = T[:, :3, 3]
    p_flange = T[:, :3, 3]
    x_tool = T[:, :3, 0]
    y_tool = T[:, :3, 1]
    z_tool = T[:, :3, 2]
    p_tip = p_flange + FK_TIP_OFFSET_M * z_tool
    feat = torch.cat((p_elbow, p_wrist1, p_flange, p_tip, x_tool, y_tool, z_tool), dim=-1)
    return feat.reshape(*orig, FK_FEATURE_DIM)


def interval_margin(features: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Signed distance to the closest face of a fitted feature box, scaled by width."""
    low, high = lower.to(features), upper.to(features)
    span = high - low
    return (torch.minimum(features - low, high - features) / torch.where(span > 0, span, 1)).amin(dim=-1)


def joint_score_band(environment: float, self_collision: float, width: float) -> str | None:
    """Classify the guarded union margin on either side of its boundary."""
    margin = min(environment, self_collision)
    if 0 < margin <= width:
        return "positive"
    if -width < margin <= 0:
        return "nonpositive"
    return None


class MarginNet(nn.Module):
    """A tanh classifier over periodic joint features (optionally with FK) and fixed scene features."""

    def __init__(self, context_dim: int, hidden: int, *, fk_features: bool = False) -> None:
        super().__init__()
        self.fk_features = bool(fk_features)
        self.q_dim = 12 + (FK_FEATURE_DIM if self.fk_features else 0)
        self.first = nn.Linear(self.q_dim + context_dim, hidden)
        self.last = nn.Linear(hidden, 1)

    def forward(self, q: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if self.fk_features:
            features = torch.cat((q.sin(), q.cos(), ur12e_fk_features_torch(q), context), dim=-1)
        else:
            features = torch.cat((q.sin(), q.cos(), context), dim=-1)
        return self.last(self.first(features).tanh()).squeeze(-1)


@dataclass(frozen=True)
class MarginJets:
    values: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray  # absolute elementwise bounds on the local joint box


class MarginEnvelope:
    """Frozen weights, exact gradient and a bound on the Taylor remainder."""

    def __init__(
        self,
        net: MarginNet,
        threshold: float,
        *,
        dt: float | None = None,
        acceleration: np.ndarray | None = None,
    ) -> None:
        self.net = net.to(device="cpu", dtype=torch.float64).eval()
        self.fk_features = bool(getattr(net, "fk_features", False))
        self.q_dim = 12 + (FK_FEATURE_DIM if self.fk_features else 0)
        self.threshold = threshold
        self.dt = dt
        self.acceleration = acceleration
        W = net.first.weight.detach().numpy()
        self.trig_amplitude = np.hypot(W[:, :6], W[:, 6:12])
        if self.fk_features:
            fk_w = W[:, 12 : 12 + FK_FEATURE_DIM].reshape(W.shape[0], 7, 3)
            self.fk_norms = np.linalg.norm(fk_w, axis=2)
            self.amplitude = self.trig_amplitude + self.fk_norms @ FK_LEVER
        else:
            self.fk_norms = None
            self.amplitude = self.trig_amplitude
        self.out_abs = np.abs(net.last.weight.detach().numpy()[0])
        self._W = np.ascontiguousarray(W)
        self._bias = np.ascontiguousarray(net.first.bias.detach().numpy())
        self._out_w = np.ascontiguousarray(net.last.weight.detach().numpy().ravel())
        self._out_bias = float(net.last.bias.item())

    def _compiled_jets(self, q, context, q_width, context_radius, context_uncertainty, precomputed_fk=None):
        """Numba fast path mirroring jets exactly; None outside its envelope."""
        try:
            from brain.control.fastpath import jets_fk_kernel, jets_kernel
        except ImportError:
            return None
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 6:
            return None
        n = q.shape[0]
        context = np.asarray(context, dtype=np.float64)
        if context.ndim != 2 or context.shape[0] != n:
            return None
        q_width = np.asarray(q_width, dtype=np.float64)
        if q_width.ndim != 2 or q_width.shape != (n, 6):
            return None
        H = self._W.shape[0]
        covariance = np.zeros((n, 0, 0))
        remainder = None
        if context_uncertainty is not None:
            covariance, remainder = context_uncertainty
            covariance = np.asarray(covariance, dtype=np.float64)
            if covariance.ndim == 2:
                covariance = np.broadcast_to(covariance, (n,) + covariance.shape)
            remainder = np.asarray(remainder, dtype=np.float64)
        elif context_radius is not None:
            remainder = np.asarray(context_radius, dtype=np.float64)
        if remainder is None or (covariance.shape[0] not in (0, n) and not (self.fk_features and covariance.shape[0] > 0 and n % covariance.shape[0] == 0)):
            return None
        if remainder.ndim == 1:
            remainder = np.broadcast_to(remainder, (n, remainder.shape[0]))
        if remainder.shape[0] != n or remainder.shape[-1] != H:
            return None
        first, last = self.net.first, self.net.last
        # torch extraction dominates the glue cost; weights are frozen in
        # production but tests mutate them, so key the cache on tensor versions.
        version = (
            first.weight._version, first.bias._version,
            last.weight._version, last.bias._version,
        )
        cached = getattr(self, "_kernel_weights", None)
        if cached is None or cached[0] != version:
            W = np.ascontiguousarray(first.weight.detach().numpy())
            bias = np.ascontiguousarray(first.bias.detach().numpy())
            out_w = np.ascontiguousarray(last.weight.detach().numpy().ravel())
            trig_amp = np.ascontiguousarray(np.hypot(W[:, :6], W[:, 6:12]))
            if self.fk_features:
                fk_norms = np.ascontiguousarray(
                    np.linalg.norm(W[:, 12 : 12 + FK_FEATURE_DIM].reshape(H, 7, 3), axis=2)
                )
                amplitude = np.ascontiguousarray(trig_amp + fk_norms @ FK_LEVER)
            else:
                fk_norms = np.empty((0, 0), dtype=np.float64)
                amplitude = trig_amp
            out_abs = np.ascontiguousarray(np.abs(last.weight.detach().numpy()[0]))
            cached = (version, W, bias, out_w, float(last.bias.item()), trig_amp, amplitude, fk_norms, out_abs)
            self._kernel_weights = cached
        _, W, bias, out_w, out_bias, trig_amp, amplitude, fk_norms, out_abs = cached
        if self.fk_features:
            if precomputed_fk is not None:
                fk_feat, fk_jac = precomputed_fk
            else:
                unique_q, inv_q = np.unique(q, axis=0, return_inverse=True)
                fk_u, fk_jac_u = ur12e_fk_features_and_jacobian(unique_q)
                fk_feat = np.ascontiguousarray(fk_u[inv_q])
                fk_jac = np.ascontiguousarray(fk_jac_u[inv_q])
            if covariance.ndim == 3 and covariance.shape[1] > 0:
                cov_cache = getattr(self, "_cov_factor_cache", None)
                if cov_cache is None or cov_cache[0] is not covariance:
                    # Deduplicate identical object covariances across arm link groups.
                    cov_n = covariance.shape[0]
                    cov_diag = np.ascontiguousarray(np.diagonal(covariance, axis1=1, axis2=2))
                    factors = []
                    max_r = 0
                    for idx in range(cov_n):
                        c_mat = covariance[idx]
                        vals, vecs = np.linalg.eigh(0.5 * (c_mat + c_mat.T))
                        tol = 1e-15 * max(1.0, float(vals[-1]))
                        keep = vals > tol
                        f_mat = vecs[:, keep] * np.sqrt(vals[keep])[None, :]
                        factors.append(f_mat)
                        if f_mat.shape[1] > max_r:
                            max_r = f_mat.shape[1]
                    cov_factor = np.zeros((cov_n, H, max_r), dtype=np.float64)
                    for idx, f_mat in enumerate(factors):
                        cov_factor[idx, :, : f_mat.shape[1]] = f_mat
                    cov_cache = (covariance, np.ascontiguousarray(cov_factor), cov_diag)
                    self._cov_factor_cache = cov_cache
                _, cov_factor, cov_diag = cov_cache
            else:
                cov_factor = np.zeros((1, H, 0), dtype=np.float64)
                cov_diag = np.zeros((1, H), dtype=np.float64)
            hidden_all = np.ascontiguousarray(
                np.column_stack((np.sin(q), np.cos(q), fk_feat, context)) @ W.T + bias
            )
            values, gradients, hessians = jets_fk_kernel(
                np.ascontiguousarray(q), hidden_all, fk_jac,
                np.ascontiguousarray(q_width), W, out_w, out_bias,
                trig_amp, amplitude, fk_norms, np.ascontiguousarray(FK_HESSIAN_LEVER), out_abs,
                cov_factor, cov_diag, np.ascontiguousarray(remainder),
            )
        else:
            values, gradients, hessians = jets_kernel(
                np.ascontiguousarray(q), np.ascontiguousarray(context),
                np.ascontiguousarray(q_width), W, bias, out_w,
                out_bias, amplitude, out_abs,
                np.ascontiguousarray(covariance), np.ascontiguousarray(remainder),
            )
        return MarginJets(values - self.threshold, gradients, hessians)

    def jets(
        self,
        q: np.ndarray,
        context: np.ndarray,
        q_width: np.ndarray,
        context_radius: np.ndarray | None = None,
        context_uncertainty: tuple[np.ndarray, np.ndarray] | None = None,
        precomputed_fk: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> MarginJets:
        compiled = self._compiled_jets(
            q, context, q_width, context_radius, context_uncertainty, precomputed_fk=precomputed_fk,
        )
        if compiled is not None:
            return compiled
        first, last = self.net.first, self.net.last
        weights = first.weight.detach().numpy()
        sine, cosine = np.sin(q), np.cos(q)
        trig_amp = np.hypot(weights[:, :6], weights[:, 6:12])
        if self.fk_features:
            unique_q, inv_q = np.unique(q, axis=0, return_inverse=True)
            fk_u, fk_jac_u = ur12e_fk_features_and_jacobian(unique_q)
            fk_feat = fk_u[inv_q]
            fk_jac = fk_jac_u[inv_q]
            fk_w = weights[:, 12 : 12 + FK_FEATURE_DIM]
            fk_norms = np.linalg.norm(fk_w.reshape(weights.shape[0], 7, 3), axis=2)
            amplitude = trig_amp + fk_norms @ FK_LEVER
            hidden = np.column_stack((sine, cosine, fk_feat, context)) @ weights.T + first.bias.detach().numpy()
        else:
            fk_jac = fk_w = fk_norms = None
            amplitude = trig_amp
            hidden = np.column_stack((sine, cosine, context)) @ weights.T + first.bias.detach().numpy()
        output = last.weight.detach().numpy().ravel()
        out_abs = np.abs(output)
        bias = last.bias.item()
        radius = q_width @ amplitude.T

        def trig_gradient(derivative):
            grad = cosine * (derivative @ weights[:, :6]) - sine * (derivative @ weights[:, 6:12])
            if self.fk_features:
                grad = grad + np.einsum("nf,nfj->nj", derivative @ fk_w, fk_jac)
            return grad

        def trig_hessian(base_hidden):
            z_min, z_max = base_hidden - radius, base_hidden + radius
            closest = np.maximum.reduce((z_min, -z_max, np.zeros_like(base_hidden)))
            farthest = np.maximum(np.abs(z_min), np.abs(z_max))
            tangent_low, tangent_high = np.tanh(closest), np.tanh(farthest)
            extremum = np.clip(1 / np.sqrt(3), tangent_low, tangent_high)
            tanh_first = 1 - tangent_low**2
            tanh_second = 2 * extremum * (1 - extremum**2)
            weighted = (tanh_second * out_abs)[:, None, :] * amplitude.T[None, :, :]
            h = weighted @ amplitude
            h[:, np.arange(6), np.arange(6)] += (tanh_first * out_abs) @ trig_amp
            if self.fk_features:
                h += np.einsum("nm,mij->nij", (tanh_first * out_abs) @ fk_norms, FK_HESSIAN_LEVER)
            return h

        posterior_marginal = None
        covariance = None
        remainder = None
        if context_uncertainty is not None:
            covariance, remainder = context_uncertainty
            posterior_marginal = np.sqrt(np.maximum(0, np.diagonal(covariance, axis1=1, axis2=2))) + remainder
        elif context_radius is not None:
            remainder = np.asarray(context_radius, dtype=float)
            posterior_marginal = remainder

        if posterior_marginal is None:
            activated = np.tanh(hidden)
            derivative = output * (1 - activated**2)
            values = activated @ output + bias
            gradients = trig_gradient(derivative)
            H = trig_hessian(hidden)
            return MarginJets(values - self.threshold, gradients, H)

        # Independent-strip certificate. The adverse endpoint of each hidden
        # coordinate is fixed by the output sign, so this shifted network is
        # the exact independent lower envelope. Its q derivatives are therefore
        # the derivatives of that shifted network, not of the nominal network.
        independent_hidden = hidden - np.sign(output) * posterior_marginal
        independent_activated = np.tanh(independent_hidden)
        independent_derivative = output * (1 - independent_activated**2)
        independent_values = independent_activated @ output + bias
        independent_gradients = trig_gradient(independent_derivative)
        independent_H = trig_hessian(independent_hidden)

        values, gradients, H = independent_values, independent_gradients, independent_H
        if covariance is not None:
            # Joint affine certificate. Each tanh input must cover both the
            # posture chart and the posterior domain before choosing its affine
            # envelope. The resulting lower bound is affine in preactivations
            # and trigonometric in q, so its gradient below belongs to the same
            # certified lower bound. Using the nominal network gradient here is
            # unsound: posterior uncertainty can flip that gradient's sign.
            affine_radius = radius + posterior_marginal
            lower_z, upper_z = hidden - affine_radius, hidden + affine_radius
            span = upper_z - lower_z
            activated_nominal = np.tanh(hidden)
            slope = np.where(
                span > 0,
                (np.tanh(upper_z) - np.tanh(lower_z)) / np.maximum(span, np.finfo(float).tiny),
                1 - activated_nominal**2,
            )
            slope = np.clip(slope, np.finfo(float).tiny, 1.0)
            critical = np.arccosh(1 / np.sqrt(slope))
            points = np.stack((lower_z, upper_z, np.clip(critical, lower_z, upper_z),
                               np.clip(-critical, lower_z, upper_z)), axis=2)
            error = np.tanh(points) - slope[:, :, None] * points
            low_b, high_b = error.min(axis=2), error.max(axis=2)
            intercept = np.where(output >= 0, low_b, high_b)
            linear = output * slope
            constant = (linear * hidden + output * intercept).sum(axis=1) + bias
            lc = (covariance @ linear[:, :, None]).squeeze(-1)
            correlated = np.sqrt(np.maximum(0, np.einsum("nh,nh->n", linear, lc)))
            independent = (np.abs(linear) * remainder).sum(axis=1)
            affine_values = constant - correlated - independent
            affine_gradients = trig_gradient(linear)
            # The affine-in-preactivation bound has no mixed joint Hessian.
            # In each coordinate its second derivative is a one-frequency
            # sinusoid, so its global amplitude is a sound elementwise bound.
            sine_coeff = linear @ weights[:, :6]
            cosine_coeff = linear @ weights[:, 6:12]
            affine_H = np.zeros_like(H)
            diagonal = np.hypot(sine_coeff, cosine_coeff)
            affine_H[:, np.arange(6), np.arange(6)] = diagonal
            if self.fk_features:
                fk_lin = (linear @ fk_w).reshape(len(q), 7, 3)
                fk_lin_norms = np.linalg.norm(fk_lin, axis=2)
                affine_H += np.einsum("nm,mij->nij", fk_lin_norms, FK_HESSIAN_LEVER)
            aff_quad = 0.5 * np.einsum("ni,nij,nj->n", q_width, affine_H, q_width)
            ind_quad = 0.5 * np.einsum("ni,nij,nj->n", q_width, independent_H, q_width)
            use_affine = (affine_values - aff_quad) >= (independent_values - ind_quad)
            values = np.where(use_affine, affine_values, independent_values)
            gradients = np.where(use_affine[:, None], affine_gradients, independent_gradients)
            H = np.where(use_affine[:, None, None], affine_H, independent_H)
        return MarginJets(values - self.threshold, gradients, H)


def load_envelope(path: str) -> MarginEnvelope:
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if weights.get("brake_policy", "slew") != "slew":
        raise ValueError("this envelope requires the hold-reference plant controller")
    first = weights["state"]["first.weight"]
    fk = bool(weights.get("fk_features", False))
    q_dim = 12 + (FK_FEATURE_DIM if fk else 0)
    net = MarginNet(first.shape[1] - q_dim, first.shape[0], fk_features=fk)
    net.load_state_dict(weights["state"])
    return MarginEnvelope(
        net,
        float(weights["threshold"]),
        dt=float(weights["dt"]),
        acceleration=np.asarray(weights["acceleration"]),
    )
