"""Differentiable environment viability contract for the scene estimator."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

from brain.control.braking import torch_braking_positions
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.learned_envelope import MarginEnvelope, MarginJets, load_envelope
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
    translation_drift_m: float = 0.0
    catalogue_id: str | None = None


@dataclass(frozen=True)
class TablePlane:
    """Survey plane n dot x + offset = 0."""

    normal: np.ndarray
    offset: float
    covariance: np.ndarray  # tangent coordinates (nx, ny, nz, offset)


@dataclass(frozen=True)
class ViabilityScene:
    objects: tuple[SceneObject, ...]
    table: TablePlane
    world_frame: str = "survey_world_z_up_nominal_table"
    held_parts: tuple = ()
    gripper_aperture_m: float | None = None


def _table_input_covariance(table: TablePlane) -> np.ndarray:
    # The fitted feature is signed plane height, opposite the survey offset.
    direction = np.array([1.0, 1.0, 1.0, -1.0])
    return np.asarray(table.covariance) * np.outer(direction, direction)


def _covariance_features(covariance: np.ndarray, size: int) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (size, size) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
        raise ValueError(f"expected finite symmetric {size}x{size} pose covariance")
    if np.linalg.eigvalsh(cov).min() < -np.finfo(float).eps * np.linalg.norm(cov):
        raise ValueError("pose covariance must be positive semidefinite")
    upper = cov[np.triu_indices(size)]
    return np.sign(upper) * np.sqrt(np.abs(upper))


def _check_free_tool_scene(scene: ViabilityScene) -> None:
    if scene.world_frame != "survey_world_z_up_nominal_table":
        raise SceneSupportError("environment viability requires the survey world frame")
    # Calibration covers the open tool plus listed object marginals. A
    # positive held-object hypothesis changes robot geometry.
    if any(held.probability > 0 for held in getattr(scene, "held_parts", ())):
        raise SceneSupportError("environment model lacks a calibrated held-part domain")
    if np.shape(scene.table.normal) != (3,) or not np.isclose(np.linalg.norm(scene.table.normal), 1.0):
        raise ValueError("table plane requires a unit normal")


def scene_contexts(
    scene: ViabilityScene,
    allowed_contact_pairs: AbstractSet[ContactPair],
) -> tuple[list[ContactPair], np.ndarray]:
    """Feature tensor for nonexempt link/scene pairs, in scene list order."""
    _check_free_tool_scene(scene)
    table_pose = np.r_[scene.table.normal, -scene.table.offset, np.zeros(5)]
    table_uncertainty = np.r_[_covariance_features(_table_input_covariance(scene.table), 4), np.zeros(11)]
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


# Episode-wide posterior support budget. One episode can contain a table
# comparison, seven loose-object comparisons (fixture plus two copies of three
# part families), and one rigid-grasp comparison. Each slot receives an equal
# share, so independent posterior support failures union-bound an episode at
# POSTERIOR_EPISODE_TAIL rather than accumulating one unallocated 1e-4 tail per
# object.
POSTERIOR_EPISODE_TAIL = 1e-4
POSTERIOR_COMPARISON_SLOTS = 9
POSTERIOR_TRANSITION_TAIL = POSTERIOR_EPISODE_TAIL / POSTERIOR_COMPARISON_SLOTS


def posterior_radius(dimension: int) -> float:
    return float(np.sqrt(chi2.isf(POSTERIOR_TRANSITION_TAIL / 2, dimension)))


def _symmetric_psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root with roundoff-only negative-eigenvalue clipping."""
    matrix = (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T) / 2
    values, vectors = np.linalg.eigh(matrix)
    tolerance = np.finfo(float).eps * len(matrix) * max(1.0, float(np.max(np.abs(values))))
    if np.any(values < -tolerance):
        raise ValueError("angular pose covariance is not positive semidefinite")
    roots = np.sqrt(np.maximum(0.0, values))
    return (vectors * roots) @ vectors.T


def _expminus_quadratic(theta: float) -> float:
    """exp(theta)-1-theta-theta^2/2 without catastrophic cancellation."""
    if theta < 1e-3:
        # Four series terms have relative error below machine roundoff in this range.
        return theta**3 * (1 / 6 + theta / 24 + theta**2 / 120 + theta**3 / 720)
    return float(np.expm1(theta) - theta - theta**2 / 2)


def pose_feature_covariance(
    weights, rotation, covariance, *, draw_scale=2.0, posterior_dimension=6,
    lever_vector=None, symmetry_axis=None,
):
    """Propagate the correlated SE(3) posterior into first-layer preactivations.

    The linearized rotation map preserves cross-hidden covariance. The
    matrix-exponential remainder is returned separately as an independent
    interval radius because it is a deterministic nonlinear bound, not a
    Gaussian covariance term.
    """
    covariance = np.asarray(covariance, dtype=float).copy()
    rotation = np.asarray(rotation, dtype=float)
    if symmetry_axis is not None:
        # For a left-multiplied error exp([omega])R, the component of omega
        # parallel to the world symmetry axis a=Rz is exactly a local axial
        # spin: exp([theta a])R = R exp([theta z]). Axisymmetric collision
        # geometry is invariant to that quotient direction.
        axis = rotation @ np.asarray(symmetry_axis, dtype=float)
        norm = np.linalg.norm(axis)
        if norm <= 0:
            raise ValueError("symmetry axis must be nonzero")
        axis = axis / norm
        projector = np.eye(3) - np.outer(axis, axis)
        covariance[3:, :] = projector @ covariance[3:, :]
        covariance[:, 3:] = covariance[:, 3:] @ projector
    rotation_weights = weights[:, 3:9].reshape(-1, 2, 3)
    vectors = rotation[:, :2].T
    vector_weights = rotation_weights.copy()
    if lever_vector is not None:
        # The grasp sampler left-multiplies by exp([omega]). Its rotation
        # therefore moves the translation p as exp([omega])p as well as the
        # encoded orientation columns. Treat p as one more weighted vector.
        lever_vector = np.asarray(lever_vector, dtype=float)
        if lever_vector.shape != (3,):
            raise ValueError("left-rotation lever arm must be a 3-vector")
        vectors = np.vstack((vectors, lever_vector[None]))
        vector_weights = np.concatenate((rotation_weights, weights[:, None, :3]), axis=1)
    # w · (omega × r) = (r × w) · omega, for each encoded rotation column.
    rotation_grad = np.cross(vectors, vector_weights).sum(axis=1)
    grad = np.column_stack((weights[:, :3], rotation_grad))
    k = posterior_radius(posterior_dimension)
    linear_covariance = draw_scale * k**2 * grad @ covariance @ grad.T
    angular_covariance = covariance[3:, 3:]
    angular_variance = max(0, np.linalg.eigvalsh(angular_covariance)[-1])
    # Crude uniform matrix-exponential remainder. It is always sound, but it
    # ignores cancellation between the two encoded rotation columns.
    weight_norms = np.linalg.norm(vector_weights, axis=2)
    crude = (draw_scale / 2) * k**2 * angular_variance * weight_norms.sum(axis=1)

    # Tighter correlated quadratic remainder. For one encoded column pair
    # (r1, r2), exp([w])r-r-[w]r is 1/2 [w]^2 r plus cubic-and-higher terms.
    # Since [w]^2 = w w^T - |w|^2 I, the quadratic part of each hidden unit is
    # an exact homogeneous quadratic form w^T Q w. Generalized eigenvalues of
    # Q in the angular posterior metric therefore give its exact ellipsoid
    # maximum. Only orders three and above remain in the uniform series bound.
    quadratic = np.zeros(len(rotation_weights))
    eye = np.eye(3)
    root = _symmetric_psd_sqrt(angular_covariance)
    for index, pair_weights in enumerate(rotation_weights):
        q = np.zeros((3, 3))
        for column in range(vector_weights.shape[1]):
            w_col = vector_weights[index, column]
            r_col = vectors[column]
            q += 0.25 * (np.outer(w_col, r_col) + np.outer(r_col, w_col))
            q -= 0.5 * float(w_col @ r_col) * eye
        metric = root.T @ q @ root
        quadratic[index] = draw_scale * k**2 * float(np.max(np.abs(np.linalg.eigvalsh(metric))))
    theta = np.sqrt(draw_scale) * k * np.sqrt(angular_variance)
    higher = _expminus_quadratic(theta) * weight_norms.sum(axis=1)
    remainder = np.minimum(crude, quadratic + higher)
    return linear_covariance, remainder


def pose_feature_radius(weights, rotation, covariance):
    """Enclose projected SE(3) feature changes between two supported draws."""
    covariance_hidden, remainder = pose_feature_covariance(weights, rotation, covariance)
    return np.sqrt(np.maximum(0, np.diag(covariance_hidden))) + remainder


def _pose_uncertainty(weights: np.ndarray, scene: ViabilityScene, *, draw_scale=2.0, posterior_dimension=6):
    """Return marginal radii, hidden covariance and independent remainders."""
    radii, covariances, remainders = [], [], []
    for obj in scene.objects:
        drift = getattr(obj, "translation_drift_m", 0.0)
        if not np.isfinite(drift) or drift < 0:
            raise ValueError("object translation drift must be finite and nonnegative")
        from brain.perception.part_catalog import part_symmetry

        symmetry = part_symmetry(getattr(obj, "catalogue_id", None) or obj.type_id)
        covariance, remainder = pose_feature_covariance(
            weights, obj.pose.rot_matrix(), np.asarray(obj.pose_covariance),
            draw_scale=draw_scale, posterior_dimension=posterior_dimension,
            symmetry_axis=symmetry.axis if symmetry.kind == "SO2" else None,
        )
        remainder = remainder + drift * np.linalg.norm(weights[:, :3], axis=1)
        radii.append(np.sqrt(np.maximum(0, np.diag(covariance))) + remainder)
        covariances.append(covariance)
        remainders.append(remainder)
    cov = _table_input_covariance(scene.table)
    table_covariance = draw_scale * posterior_radius(4) ** 2 * weights[:, :4] @ cov @ weights[:, :4].T
    table_remainder = np.zeros(len(weights))
    radii.insert(0, np.sqrt(np.maximum(0, np.diag(table_covariance))))
    covariances.insert(0, table_covariance)
    remainders.insert(0, table_remainder)
    return np.asarray(radii), np.asarray(covariances), np.asarray(remainders)


def _pose_radius(weights: np.ndarray, scene: ViabilityScene) -> np.ndarray:
    """Enclose feature changes between two supported draws of an SE(3) estimate."""
    return _pose_uncertainty(weights, scene)[0]


class SceneSupportError(ValueError):
    """An estimate has left the admitted scene support."""


@dataclass(frozen=True)
class _SceneSupport:
    keys: tuple[ContactPair, ...]
    context: np.ndarray
    radii: np.ndarray
    drifts: dict[str, float]
    object_types: dict[str, str]
    covariance: tuple[np.ndarray, ...]
    pose_weights: np.ndarray

    @classmethod
    def from_estimate(cls, model: MarginEnvelope, scene: ViabilityScene):
        pairs, features = scene_contexts(scene, frozenset())
        context_weights = model.net.first.weight.detach().numpy()[:, 12:]
        pose_start = len(ARM_CONTACT_GROUPS) + len(SCENE_TYPES)
        pose_weights = context_weights[:, pose_start : pose_start + 9]
        radii = _pose_radius(pose_weights, scene)
        drifts = {obj.id: getattr(obj, "translation_drift_m", 0.0) for obj in scene.objects}
        object_types = {obj.id: obj.type_id for obj in scene.objects}
        covariance = (
            np.array(scene.table.covariance, copy=True),
            *(np.array(obj.pose_covariance, copy=True) for obj in scene.objects),
        )
        return cls(
            tuple(pairs), features, np.repeat(radii, len(ARM_CONTACT_GROUPS), axis=0),
            drifts, object_types, covariance, pose_weights,
        )

    def selection(self, exemptions: AbstractSet[ContactPair]):
        chosen = np.array([pair not in exemptions for pair in self.keys])
        active = chosen.reshape(-1, len(ARM_CONTACT_GROUPS)).any(axis=1)
        return chosen, active

    def check(self, scene: ViabilityScene, active: np.ndarray) -> None:
        _check_free_tool_scene(scene)
        objects = {obj.id: obj for obj in scene.objects}
        if len(objects) != len(scene.objects) or objects.keys() != self.object_types.keys():
            raise SceneSupportError("scene identifiers changed outside the admitted scene support")
        if any(getattr(obj, "translation_drift_m", 0.0) != self.drifts[obj.id] for obj in scene.objects):
            raise SceneSupportError("object drift bounds changed outside the admitted scene support")
        pose_start = len(ARM_CONTACT_GROUPS) + len(SCENE_TYPES)
        groups = len(ARM_CONTACT_GROUPS)
        current = np.empty((len(self.covariance), 9))
        if active[0]:
            if not np.array_equal(scene.table.covariance, self.covariance[0]):
                raise SceneSupportError("table covariance changed outside the admitted scene support")
            current[0] = np.r_[scene.table.normal, -scene.table.offset, np.zeros(5)]
        for i, (name, kind) in enumerate(self.object_types.items(), 1):
            if active[i]:
                obj = objects[name]
                # Equality to the validated covariance preserves its PSD check.
                if kind != obj.type_id or not np.array_equal(obj.pose_covariance, self.covariance[i]):
                    raise SceneSupportError("object type or covariance changed outside the admitted scene support")
                current[i] = np.r_[obj.pose.pos, obj.pose.rot_matrix()[:, :2].T.ravel()]
        baseline = self.context[::groups, pose_start : pose_start + 9]
        difference = np.abs((current[active] - baseline[active]) @ self.pose_weights.T)
        if not np.isfinite(difference).all() or np.any(
            difference > self.radii[::groups][active] + 32 * np.finfo(float).eps
        ):
            raise SceneSupportError("pose estimate left the admitted posterior feature support")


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
        self.reset()

    def reset(self) -> None:
        self._support: _SceneSupport | None = None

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
        context, radius = self.checked_context(scene, allowed_contact_pairs)
        n = len(context)
        q = np.repeat(q, n, axis=0)
        width = np.repeat(q_width, n, axis=0)
        return self.envelope.jets(
            q, np.tile(context, (len(q_width), 1)), width, np.tile(radius, (len(q_width), 1))
        )

    def checked_context(self, scene: ViabilityScene, allowed_contact_pairs: AbstractSet[ContactPair]):
        """Check posterior support without evaluating learned derivatives."""
        support = self._scene_support(scene)
        selected, active = support.selection(allowed_contact_pairs)
        support.check(scene, active)
        return support.context[selected], support.radii[selected]

    def bind_support(self, scene: ViabilityScene, allowed_contact_pairs: AbstractSet[ContactPair]):
        """Compile selection once for a chart with fixed planner contact pairs."""
        support = self._scene_support(scene)
        selected, active = support.selection(allowed_contact_pairs)

        def check(estimate: ViabilityScene) -> None:
            support.check(estimate, active)

        check(scene)
        return check, support.context[selected], support.radii[selected]

    def _scene_support(self, scene: ViabilityScene) -> _SceneSupport:
        # Keep a single uncertainty set for the admitted episode. Recentring
        # a fresh k-sigma set at each measurement loses recursive feasibility.
        if self._support is None:
            self._support = _SceneSupport.from_estimate(self.envelope, scene)
        return self._support
