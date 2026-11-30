"""Differentiable environment viability contract for the scene estimator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np
import torch

# Endpoint identifiers are shared by the planner and the scene model.
ContactPair = frozenset[str]


@dataclass(frozen=True)
class ViabilityLinearization:
    """Signed viability margin and its derivatives with respect to q and qdot."""

    margin: float
    grad_q: np.ndarray
    grad_qdot: np.ndarray


class EnvViability:
    """Evaluate Gamma_env(q, qdot, scene), positive on the predicted viable side.

    The model returns one scalar tensor per unordered contact pair. Input scene
    data comes from calibration or perception. Pair exemptions are supplied by
    the task planner for the current action.
    """

    def __init__(
        self,
        gamma: Callable[[torch.Tensor, torch.Tensor, object], Mapping[ContactPair, torch.Tensor]],
        *,
        device: str = "cpu",
    ) -> None:
        self.gamma = gamma
        self.device = device

    def linearize(
        self,
        q: np.ndarray,
        qdot: np.ndarray,
        scene: object,
        allowed_contact_pairs: AbstractSet[ContactPair],
    ) -> dict[ContactPair, ViabilityLinearization]:
        with torch.enable_grad():
            joints = torch.tensor(q, dtype=torch.float32, device=self.device, requires_grad=True)
            velocities = torch.tensor(qdot, dtype=torch.float32, device=self.device, requires_grad=True)
            margins = self.gamma(joints, velocities, scene)
            active = {pair: value for pair, value in margins.items() if pair not in allowed_contact_pairs}
            rows = {}
            for i, (pair, margin) in enumerate(active.items()):
                if len(pair) != 2 or margin.ndim != 0:
                    raise ValueError("Gamma_env must return a scalar per distinct pair of endpoint IDs")
                # A score may depend on positions or velocities alone, or be constant.
                connected_margin = margin + 0.0 * (joints.sum() + velocities.sum())
                grad_q, grad_qdot = torch.autograd.grad(
                    connected_margin, (joints, velocities), retain_graph=i + 1 < len(active)
                )
                rows[pair] = ViabilityLinearization(
                    float(margin.item()), grad_q.cpu().numpy(), grad_qdot.cpu().numpy()
                )
        return rows
