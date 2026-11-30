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

    @torch.enable_grad()
    def jets(
        self,
        q: np.ndarray,
        context: np.ndarray,
        q_width: np.ndarray,
        context_radius: np.ndarray | None = None,
    ) -> MarginJets:
        qt = torch.tensor(q, dtype=torch.float64, requires_grad=True)
        ct = torch.as_tensor(context, dtype=torch.float64)
        hidden = self.net.first(torch.cat((qt.sin(), qt.cos(), ct), dim=-1))
        if context_radius is not None:
            # The pose support bounds every hidden preactivation independently.
            # Tanh is monotone, so this is a lower envelope of all supported scores.
            sign = self.net.last.weight.detach().sign()[0]
            hidden = hidden - sign * torch.as_tensor(context_radius, dtype=qt.dtype)
        values = self.net.last(hidden.tanh()).squeeze(-1)
        (gradients,) = torch.autograd.grad(values.sum(), qt)
        center = hidden.detach().numpy()
        radius = q_width @ self.amplitude.T
        z_min, z_max = center - radius, center + radius
        closest = np.maximum.reduce((z_min, -z_max, np.zeros_like(center)))
        farthest = np.maximum(np.abs(z_min), np.abs(z_max))
        tangent_low, tangent_high = np.tanh(closest), np.tanh(farthest)
        # |tanh''| is maximized at |tanh|=1/sqrt(3), or at an interval endpoint.
        extremum = np.clip(1 / np.sqrt(3), tangent_low, tangent_high)
        tanh_first = 1 - tangent_low**2
        tanh_second = 2 * extremum * (1 - extremum**2)
        H = np.einsum("nh,hi,hj->nij", tanh_second * self.out_abs, self.amplitude, self.amplitude)
        H[:, np.arange(6), np.arange(6)] += (tanh_first * self.out_abs) @ self.amplitude
        return MarginJets(values.detach().numpy() - self.threshold, gradients.detach().numpy(), H)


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
