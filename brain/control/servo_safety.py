"""Frozen servoJ self-collision (SCA) model and exact perceived-scene geometry contract.

Self-collision (fixed robot geometry) uses the certified learned MarginEnvelope
(sca.pt + cuts.json). Environment collision uses exact CAD signed distances
(brain.control.scene_geometry.BoundSceneGeometry) at the perceived scene poses
and covariances — zero learned environment model in the runtime path.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Set as AbstractSet
from dataclasses import dataclass
from functools import cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from brain.control.engine_limits import engine_limits
from brain.control.env_viability import (
    ARM_CONTACT_GROUPS,
    ContactPair,
    SceneSupportError,
    ViabilityScene,
)
from brain.control.learned_envelope import FK_FEATURE_DIM, MarginEnvelope, MarginJets, MarginNet
from brain.control.scene_geometry import BoundSceneGeometry, bind_perceived_scene_geometry
from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

MODEL_DIR = Path(__file__).with_name("models")
_GRIPPER_STROKE_M = 0.14


@cache
def catalogue():
    engine_limits()
    from rc_engine.tasks.tabletop import KIT, PART_DENSITY

    geometry = {}
    for name, part in KIT.items():
        mass, _, _ = part.mass_properties(PART_DENSITY)
        geometry[name] = np.array(
            [mass, part.footprint, part.across_flats, part.outer_diameter, part.length, part.thickness,
             part.head_height, part.diameter, part.hole], dtype=np.float32,
        )
    scale = np.stack(list(geometry.values())).max(axis=0)
    scale[scale == 0] = 1
    return {name: part.shape for name, part in KIT.items()}, {name: value / scale for name, value in geometry.items()}


def catalogue_id(obj):
    name = getattr(obj, "catalogue_id", None) or obj.type_id
    if name not in catalogue()[0]:
        raise SceneSupportError(f"{obj.id} requires an identified catalogue part")
    return name


def payload_hypothesis(scene):
    hypotheses = tuple(item for item in getattr(scene, "held_parts", ()) if item.probability > 0)
    if len(hypotheses) > 1:
        raise SceneSupportError("servoJ held model requires one identified rigid grasp")
    if not hypotheses:
        return None
    hypothesis, = hypotheses
    part = next((obj for obj in scene.objects if obj.id == hypothesis.object_id), None)
    if part is None:
        raise SceneSupportError("held hypothesis has no catalogue object")
    return catalogue_id(part), hypothesis


def _active_scene_objects(scene: ViabilityScene, held) -> tuple:
    if scene.world_frame != "survey_world_z_up_nominal_table":
        raise SceneSupportError("servoJ requires the cell survey frame")
    table = scene.table
    if np.shape(table.normal) != (3,) or not np.isclose(np.linalg.norm(table.normal), 1.0):
        raise SceneSupportError("table needs a unit plane normal")
    active = []
    seen = {"table"}
    for obj in scene.objects:
        if held and obj.id == held[1].object_id:
            continue
        if getattr(obj, "existence_probability", 1.0) == 0.0:
            continue
        if obj.id in seen:
            raise SceneSupportError("servoJ scene IDs must be unique")
        seen.add(obj.id)
        if obj.type_id != "fixture":
            catalogue_id(obj)
        active.append(obj)
    return tuple(active)


@dataclass(frozen=True)
class ServoSceneBound:
    """Admitted scene domain combining certified SCA context and exact perceived geometry."""

    names: tuple[str, ...]
    covariances: tuple[np.ndarray, ...]
    held: tuple | None
    aperture: tuple[float, float]
    aperture_center_radius: tuple[float, float]
    sca_context: tuple
    geometry: BoundSceneGeometry

    def check(self, scene: ViabilityScene, state) -> None:
        if scene.world_frame != "survey_world_z_up_nominal_table":
            raise SceneSupportError("servoJ requires the cell survey frame")
        held = payload_hypothesis(scene)
        if (held is None) != (self.held is None):
            raise SceneSupportError("rigid grasp changed outside the admitted support")
        if held is not None:
            name, h = held
            old_name, old_id, pose, covariance = self.held
            if (
                name != old_name
                or h.object_id != old_id
                or not np.array_equal(h.T_hand_object, pose)
                or not np.array_equal(h.pose_covariance, covariance)
            ):
                raise SceneSupportError("rigid grasp changed outside the admitted support")
        aperture = state.gripper_aperture_m if held else 1.0 - state.gripper_norm
        center, radius = self.aperture_center_radius
        if aperture is None:
            aperture = getattr(scene, "gripper_aperture_m", None)
        if aperture is None or not self.aperture[0] <= np.float32(aperture) <= self.aperture[1]:
            raise SceneSupportError(
                "measured aperture outside the frozen model support: "
                f"value={aperture} interval=({self.aperture[0]}, {self.aperture[1]})"
            )
        if abs(aperture - center) > radius + 32 * np.finfo(float).eps:
            raise SceneSupportError(
                "gripper aperture left the admitted support: "
                f"measured={aperture:.6f} center={center:.6f} radius={radius:.6f} "
                f"excess={abs(aperture - center) - radius:.6f}"
            )
        objects = tuple(
            obj for obj in scene.objects
            if (not held or obj.id != held[1].object_id) and getattr(obj, "existence_probability", 1.0) != 0.0
        )
        if tuple(obj.id for obj in objects) != self.names[1:]:
            raise SceneSupportError("scene IDs changed outside the admitted support")
        if not np.array_equal(scene.table.covariance, self.covariances[0]):
            raise SceneSupportError("table covariance changed outside the admitted support")
        for obj, cov in zip(objects, self.covariances[1:], strict=True):
            if not np.array_equal(obj.pose_covariance, cov):
                raise SceneSupportError("pose covariance changed outside the admitted support")
        self.geometry.check_scene_poses(scene, objects)


class ServoSafety:
    """Certified learned SCA (self-collision) + exact perceived-scene geometry (env)."""

    def __init__(self, sca_path: Path):
        path = Path(sca_path)
        frozen = json.loads(path.with_name("cuts.json").read_text())
        self.sca_cut = float(frozen["cuts"]["sca"])
        self.held = bool(frozen["held_part"])
        self.groups = (*ARM_CONTACT_GROUPS, "payload") if self.held else ARM_CONTACT_GROUPS
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != frozen["model_sha256"]["sca"]:
                raise ValueError("sca weights differ from the calibration")
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        if artifact.get("brake_policy") != SERVOJ_BRAKE_POLICY or artifact["held_part"] != self.held:
            raise ValueError("servoJ sca weights and cuts use different plant or payload domains")
        fk = bool(artifact.get("fk_features", False))
        q_dim = 12 + (FK_FEATURE_DIM if fk else 0)
        weights = artifact["state"]
        hidden, width = weights["first.weight"].shape
        model = MarginNet(width - q_dim, hidden, fk_features=fk)
        model.load_state_dict(weights)
        self.sca_model = MarginEnvelope(model, 0)
        self.sca_support = artifact["training_support"]
        # Expose .models["sca"] for warm-up and compatibility with existing diagnostics.
        self.models = {"sca": self.sca_model}

    def bind(
        self,
        scene: ViabilityScene,
        allowed_contact_pairs: AbstractSet[ContactPair],
        held,
        measured_aperture=None,
        aperture_radius: float = 0.0,
        *,
        pair_force_limits: Mapping[ContactPair, float] | None = None,
    ) -> ServoSceneBound:
        if bool(held) != self.held:
            raise SceneSupportError("the frozen model does not cover this payload configuration")
        active_objects = _active_scene_objects(scene, held)
        sca_lo, sca_hi = (float(v.item()) for v in self.sca_support["aperture"])
        sca_w = self.sca_model.net.first.weight.detach().numpy()[:, -1]
        measured_center = None if measured_aperture is None else float(measured_aperture)
        center = (sca_lo + sca_hi) / 2.0 if measured_center is None else measured_center
        if not sca_lo <= center <= sca_hi:
            raise SceneSupportError("measured aperture outside the frozen model support")
        uncertainty = (sca_hi - sca_lo) / 2.0 if measured_aperture is None else float(aperture_radius)
        if uncertainty < 0.0:
            raise SceneSupportError("aperture uncertainty must be nonnegative")
        supported_low = max(sca_lo, center - uncertainty)
        supported_high = min(sca_hi, center + uncertainty)
        if supported_low > supported_high:
            raise SceneSupportError("aperture uncertainty leaves the frozen model support")
        center = (supported_low + supported_high) / 2.0
        uncertainty = (supported_high - supported_low) / 2.0
        sca_context = (np.full((1, 1), center), np.abs(sca_w) * uncertainty, self.sca_cut)

        # Convert admitted aperture center & uncertainty to normalized opening [0, 1] and meters.
        if self.held:
            opening = float(np.clip(center / _GRIPPER_STROKE_M, 0.0, 1.0))
            aperture_radius_m = float(uncertainty)
        else:
            opening = float(np.clip(center, 0.0, 1.0))
            aperture_radius_m = float(uncertainty) * _GRIPPER_STROKE_M

        geometry = bind_perceived_scene_geometry(
            scene,
            active_objects,
            held,
            opening,
            aperture_radius_m,
            allowed_contact_pairs=allowed_contact_pairs,
            pair_force_limits=pair_force_limits,
        )
        covariances = (np.array(scene.table.covariance), *(np.array(obj.pose_covariance) for obj in active_objects))
        return ServoSceneBound(
            geometry.names,
            covariances,
            geometry.held_fingerprint,
            (sca_lo, sca_hi),
            (center, uncertainty),
            sca_context,
            geometry,
        )

    def sca_jets(self, sca_context: tuple, q: np.ndarray, width: np.ndarray) -> MarginJets:
        context, radius, cut = sca_context
        if np.ndim(width) == 2:
            pair = np.column_stack((q, width))
            unique, inverse = np.unique(pair, axis=0, return_inverse=True)
            q_eval, width_eval = unique[:, : q.shape[1]], unique[:, q.shape[1] :]
        else:
            unique, inverse = np.unique(q, axis=0, return_inverse=True)
            q_eval, width_eval = unique, width
        tiled_ctx = np.tile(context, (len(q_eval), 1))
        tiled_rad = np.tile(radius, (len(q_eval), 1))
        jets = self.sca_model.jets(q_eval, tiled_ctx, width_eval, context_radius=tiled_rad)
        values = jets.values - cut
        return MarginJets(values[inverse], jets.gradients[inverse], jets.hessians[inverse])
