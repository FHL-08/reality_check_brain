"""Differentiable environment viability contract for the scene estimator."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from brain.control.braking import torch_braking_positions
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.learned_envelope import MarginJets, load_envelope
from brain.types import PoseSE3

# Endpoint identifiers are shared by the planner and the scene model.
ContactPair = frozenset[str]


# IDs for contact exemptions are defined by the planner, e.g. ("gripper", "fixture").
ARM_CONTACT_GROUPS = ("shoulder", "upper_arm", "forearm", "wrist", "gripper")
SCENE_TYPES = ("table", "fixture", "bolt", "nut", "washer")


@dataclass(frozen=True)
class SceneObject:
    id: str
    type_id: str
    pose: PoseSE3
    pose_covariance: np.ndarray


@dataclass(frozen=True)
class TablePlane:
    normal: np.ndarray
    offset: float
    covariance: np.ndarray  # tangent coordinates (nx, ny, nz, offset)


@dataclass(frozen=True)
class ViabilityScene:
    objects: tuple[SceneObject, ...]
    table: TablePlane


def _covariance_features(covariance: np.ndarray, size: int) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (size, size) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
        raise ValueError(f"expected finite symmetric {size}x{size} pose covariance")
    if np.linalg.eigvalsh(cov).min() < -np.finfo(float).eps * np.linalg.norm(cov):
        raise ValueError("pose covariance must be positive semidefinite")
    upper = cov[np.triu_indices(size)]
    return np.sign(upper) * np.sqrt(np.abs(upper))


def scene_contexts(
    scene: ViabilityScene,
    allowed_contact_pairs: AbstractSet[ContactPair],
) -> tuple[list[ContactPair], np.ndarray]:
    """Feature tensor for nonexempt link/scene pairs, in scene list order."""
    if np.shape(scene.table.normal) != (3,) or not np.isclose(np.linalg.norm(scene.table.normal), 1.0):
        raise ValueError("table plane requires a unit normal")
    table_pose = np.r_[scene.table.normal, scene.table.offset, np.zeros(5)]
    table_uncertainty = np.r_[_covariance_features(scene.table.covariance, 4), np.zeros(11)]
    objects = [("table", "table", table_pose, table_uncertainty)]
    for obj in scene.objects:
        transform = np.r_[obj.pose.pos, obj.pose.rot_matrix()[:, :2].T.ravel()]
        objects.append((obj.id, obj.type_id, transform, _covariance_features(obj.pose_covariance, 6)))
    if len({o[0] for o in objects}) != len(objects):
        raise ValueError("scene object IDs must be unique")
    pairs, rows = [], []
    for obj_id, type_id, transform, covariance in objects:
        one_hot = np.eye(len(SCENE_TYPES))[SCENE_TYPES.index(type_id)]
        for link_id, group in enumerate(ARM_CONTACT_GROUPS):
            pair = frozenset((group, obj_id))
            if len(pair) != 2:
                raise ValueError("scene object ID conflicts with a robot contact group")
            if pair not in allowed_contact_pairs:
                pairs.append(pair)
                rows.append(np.r_[np.eye(len(ARM_CONTACT_GROUPS))[link_id], one_hot, transform, covariance])
    return pairs, np.asarray(rows, dtype=float).reshape(-1, len(ARM_CONTACT_GROUPS) + len(SCENE_TYPES) + 30)


class EnvViability:
    """Learned pair margins evaluated along the controller's discrete braking path."""

    def __init__(self, model_path: str | Path) -> None:
        self.envelope = load_envelope(str(model_path))
        if self.envelope.net.first.in_features != 12 + len(ARM_CONTACT_GROUPS) + len(SCENE_TYPES) + 30:
            raise ValueError("environment model does not match the scene feature schema")

        self.limits = engine_limits()
        self.slew = self.limits.dt * UR12E_Q_DDOT_MAX
        self.ticks = int(np.ceil(self.limits.joint_step_cap / self.limits.dt / self.slew.min()))
        self.substeps = round(self.limits.dt / self.limits.physics_dt)

    def forward(
        self,
        q: torch.Tensor,
        qdot: torch.Tensor,
        scene: ViabilityScene,
        allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
    ) -> dict[ContactPair, torch.Tensor]:
        pairs, features = scene_contexts(scene, allowed_contact_pairs)
        contexts = torch.as_tensor(features, dtype=q.dtype, device=q.device)
        slew = torch.as_tensor(self.slew, dtype=q.dtype, device=q.device)
        knots = torch_braking_positions(q, qdot, slew, self.limits.dt, self.ticks, self.substeps)
        # The fixed model runs in float64; casting q preserves input autograd.
        q_arg = knots[:, None, :].expand(-1, len(pairs), -1).to(dtype=self.envelope.net.first.weight.dtype)
        ctx_arg = contexts[None, :, :].expand(len(knots), -1, -1).to(dtype=q_arg.dtype)
        scores = self.envelope.net(q_arg, ctx_arg).amin(dim=0) - self.envelope.threshold
        return dict(zip(pairs, scores, strict=True))

    def __call__(
        self,
        q: torch.Tensor,
        qdot: torch.Tensor,
        scene: ViabilityScene,
        allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
    ) -> torch.Tensor:
        scores = self.forward(q, qdot, scene, allowed_contact_pairs)
        if not scores:
            return (q.sum() + qdot.sum()) * 0 + float("inf")
        return torch.stack(tuple(scores.values())).amin()

    def jets(
        self,
        q: np.ndarray,
        q_width: np.ndarray,
        scene: ViabilityScene,
        allowed_contact_pairs: AbstractSet[ContactPair],
    ) -> MarginJets:
        pairs, context = scene_contexts(scene, allowed_contact_pairs)
        n = len(pairs)
        q = np.repeat(q, n, axis=0)
        width = np.repeat(q_width, n, axis=0)
        return self.envelope.jets(q, np.tile(context, (len(q_width), 1)), width)
