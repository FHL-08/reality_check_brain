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

    def jets(
        self,
        q: np.ndarray,
        context: np.ndarray,
        q_width: np.ndarray,
        context_radius: np.ndarray | None = None,
        context_uncertainty: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> MarginJets:
        first, last = self.net.first, self.net.last
        weights = first.weight.detach().numpy()
        sine, cosine = np.sin(q), np.cos(q)
        hidden = np.column_stack((sine, cosine, context)) @ weights.T + first.bias.detach().numpy()
        output = last.weight.detach().numpy().ravel()
        deduction = np.zeros(len(hidden))
        if context_uncertainty is not None:
            covariance, remainder = context_uncertainty
            activated_nominal = np.tanh(hidden)
            marginal = np.sqrt(np.maximum(0, np.diagonal(covariance, axis1=1, axis2=2))) + remainder
            lower_z, upper_z = hidden - marginal, hidden + marginal
            span = upper_z - lower_z
            slope = np.where(
                span > 0,
                (np.tanh(upper_z) - np.tanh(lower_z)) / np.maximum(span, np.finfo(float).tiny),
                1 - activated_nominal**2,
            )
            # For any fixed slope, all extrema of tanh(x)-slope*x occur at
            # interval endpoints or where sech^2(x)=slope. Evaluating those
            # points gives exact linear lower/upper envelopes on the interval.
            slope = np.clip(slope, np.finfo(float).tiny, 1.0)
            critical = np.arccosh(1 / np.sqrt(slope))
            points = np.stack((lower_z, upper_z, np.clip(critical, lower_z, upper_z),
                               np.clip(-critical, lower_z, upper_z)), axis=2)
            error = np.tanh(points) - slope[:, :, None] * points
            low_b, high_b = error.min(axis=2), error.max(axis=2)
            use_lower = output >= 0
            intercept = np.where(use_lower, low_b, high_b)
            linear = output * slope
            constant = (output * (slope * hidden + intercept)).sum(axis=1) + last.bias.item()
            correlated = np.sqrt(np.maximum(0, np.einsum("nh,nhk,nk->n", linear, covariance, linear)))
            independent = (np.abs(linear) * remainder).sum(axis=1)
            deduction = activated_nominal @ output + last.bias.item() - constant + correlated + independent
        elif context_radius is not None:
            # The pose support bounds every hidden preactivation independently.
            # Tanh is monotone, so this is a lower envelope of all supported scores.
            hidden -= np.sign(output) * context_radius
        activated = np.tanh(hidden)
        values = activated @ output + last.bias.item() - deduction
        if context_uncertainty is not None:
            marginal_radius = np.sqrt(np.maximum(0, np.diagonal(covariance, axis1=1, axis2=2))) + remainder
            independent_hidden = hidden - np.sign(output) * marginal_radius
            independent_values = np.tanh(independent_hidden) @ output + last.bias.item()
            values = np.maximum(values, independent_values)
        derivative = output * (1 - activated**2)
        gradients = cosine * (derivative @ weights[:, :6]) - sine * (derivative @ weights[:, 6:12])
        radius = q_width @ self.amplitude.T
        z_min, z_max = hidden - radius, hidden + radius
        closest = np.maximum.reduce((z_min, -z_max, np.zeros_like(hidden)))
        farthest = np.maximum(np.abs(z_min), np.abs(z_max))
        tangent_low, tangent_high = np.tanh(closest), np.tanh(farthest)
        # |tanh''| is maximized at |tanh|=1/sqrt(3), or at an interval endpoint.
        extremum = np.clip(1 / np.sqrt(3), tangent_low, tangent_high)
        tanh_first = 1 - tangent_low**2
        tanh_second = 2 * extremum * (1 - extremum**2)
        H = np.einsum("nh,hi,hj->nij", tanh_second * self.out_abs, self.amplitude, self.amplitude)
        H[:, np.arange(6), np.arange(6)] += (tanh_first * self.out_abs) @ self.amplitude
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
