"""Learned instantaneous margins with a certified second derivative in joint coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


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
    """A tanh classifier over periodic joint features and fixed scene features."""

    def __init__(self, context_dim: int, hidden: int) -> None:
        super().__init__()
        self.first = nn.Linear(12 + context_dim, hidden)
        self.last = nn.Linear(hidden, 1)

    def forward(self, q: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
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
        self.threshold = threshold
        self.dt = dt
        self.acceleration = acceleration
        W = net.first.weight.detach().numpy()
        self.amplitude = np.hypot(W[:, :6], W[:, 6:12])
        self.out_abs = np.abs(net.last.weight.detach().numpy()[0])
        self._W = np.ascontiguousarray(W)
        self._bias = np.ascontiguousarray(net.first.bias.detach().numpy())
        self._out_w = np.ascontiguousarray(net.last.weight.detach().numpy().ravel())
        self._out_bias = float(net.last.bias.item())

    def _compiled_jets(self, q, context, q_width, context_radius, context_uncertainty):
        """Numba fast path mirroring jets exactly; None outside its envelope."""
        try:
            from brain.control.fastpath import jets_kernel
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
        if remainder is None or covariance.shape[0] not in (0, n):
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
            amplitude = np.ascontiguousarray(np.hypot(W[:, :6], W[:, 6:12]))
            out_abs = np.ascontiguousarray(np.abs(last.weight.detach().numpy()[0]))
            cached = (version, W, bias, out_w, float(last.bias.item()), amplitude, out_abs)
            self._kernel_weights = cached
        _, W, bias, out_w, out_bias, amplitude, out_abs = cached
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
    ) -> MarginJets:
        compiled = self._compiled_jets(q, context, q_width, context_radius, context_uncertainty)
        if compiled is not None:
            return compiled
        first, last = self.net.first, self.net.last
        weights = first.weight.detach().numpy()
        sine, cosine = np.sin(q), np.cos(q)
        hidden = np.column_stack((sine, cosine, context)) @ weights.T + first.bias.detach().numpy()
        output = last.weight.detach().numpy().ravel()
        bias = last.bias.item()
        radius = q_width @ self.amplitude.T

        def trig_gradient(derivative):
            return cosine * (derivative @ weights[:, :6]) - sine * (derivative @ weights[:, 6:12])

        def trig_hessian(base_hidden):
            z_min, z_max = base_hidden - radius, base_hidden + radius
            closest = np.maximum.reduce((z_min, -z_max, np.zeros_like(base_hidden)))
            farthest = np.maximum(np.abs(z_min), np.abs(z_max))
            tangent_low, tangent_high = np.tanh(closest), np.tanh(farthest)
            extremum = np.clip(1 / np.sqrt(3), tangent_low, tangent_high)
            tanh_first = 1 - tangent_low**2
            tanh_second = 2 * extremum * (1 - extremum**2)
            weighted = (tanh_second * self.out_abs)[:, None, :] * self.amplitude.T[None, :, :]
            h = weighted @ self.amplitude
            h[:, np.arange(6), np.arange(6)] += (tanh_first * self.out_abs) @ self.amplitude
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
            use_affine = affine_values > independent_values
            values = np.where(use_affine, affine_values, independent_values)
            gradients = np.where(use_affine[:, None], affine_gradients, independent_gradients)
            H = np.where(use_affine[:, None, None], affine_H, independent_H)
        return MarginJets(values - self.threshold, gradients, H)


def load_envelope(path: str) -> MarginEnvelope:
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if weights.get("brake_policy", "slew") != "slew":
        raise ValueError("this envelope requires the hold-reference plant controller")
    first = weights["state"]["first.weight"]
    net = MarginNet(first.shape[1] - 12, first.shape[0])
    net.load_state_dict(weights["state"])
    return MarginEnvelope(
        net,
        float(weights["threshold"]),
        dt=float(weights["dt"]),
        acceleration=np.asarray(weights["acceleration"]),
    )
