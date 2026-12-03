"""Frozen servoJ collision models and their admitted perception domain."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from brain.control.engine_limits import engine_limits
from brain.control.env_viability import (
    ARM_CONTACT_GROUPS,
    SCENE_TYPES,
    SceneObject,
    SceneSupportError,
    _covariance_features,
    _pose_uncertainty,
    _table_input_covariance,
    pose_feature_covariance,
)
from brain.control.learned_envelope import FK_FEATURE_DIM, MarginEnvelope, MarginJets, MarginNet
from brain.control.part_symmetry import canonical_rotation
from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

MODEL_DIR = Path(__file__).with_name("models")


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


def _object_rows(scene, held, canonical_symmetry=False):
    if scene.world_frame != "survey_world_z_up_nominal_table":
        raise SceneSupportError("servoJ requires the cell survey frame")
    table = scene.table
    if np.shape(table.normal) != (3,) or not np.isclose(np.linalg.norm(table.normal), 1):
        raise SceneSupportError("table needs a unit plane normal")
    table_pose = np.r_[table.normal, -table.offset, np.zeros(5)]
    table_cov = np.r_[_covariance_features(_table_input_covariance(table), 4), np.zeros(11)]
    names, types = ["table"], [0]
    region = [np.r_[table_pose, table_cov, np.zeros(9)]]
    drifts = [0.]
    active_objects = []
    kinds, geometry = catalogue()
    for obj in scene.objects:
        if held and obj.id == held[1].object_id:
            continue
        if getattr(obj, "existence_probability", 1.) == 0:
            continue
        if obj.type_id == "fixture":
            kind, dims = "fixture", np.zeros(9)
        else:
            name = catalogue_id(obj)
            kind, dims = kinds[name], geometry[name]
        rotation = obj.pose.rot_matrix()
        if canonical_symmetry:
            rotation = canonical_rotation(rotation, kind)
        pose = np.r_[obj.pose.pos, rotation[:, :2].T.ravel()]
        region.append(np.r_[pose, _covariance_features(obj.pose_covariance, 6), dims])
        names.append(obj.id)
        types.append(SCENE_TYPES.index(kind))
        drifts.append(getattr(obj, "translation_drift_m", 0.))
        active_objects.append(obj)
    if len(set(names)) != len(names):
        raise SceneSupportError("servoJ scene IDs must be unique")
    return names, types, np.stack(region), tuple(drifts), tuple(active_objects)


@dataclass(frozen=True)
class ServoSceneBound:
    """Projected input domain held fixed across chart handoffs."""

    names: tuple
    types: tuple
    features: np.ndarray
    drifts: tuple
    pose_weights: np.ndarray
    pose_radius: np.ndarray
    part_keys: tuple
    covariances: tuple
    held: tuple | None
    aperture: tuple[float, float]
    aperture_center_radius: tuple[float, float]
    context: tuple
    canonical_symmetry: bool = False

    def check(self, scene, state):
        if scene.world_frame != "survey_world_z_up_nominal_table":
            raise SceneSupportError("servoJ requires the cell survey frame")
        held = payload_hypothesis(scene)
        if (held is None) != (self.held is None):
            raise SceneSupportError("rigid grasp changed outside the admitted support")
        if held is not None:
            name, h = held
            old_name, old_id, pose, covariance = self.held
            if (name != old_name or h.object_id != old_id or not np.array_equal(h.T_hand_object, pose)
                    or not np.array_equal(h.pose_covariance, covariance)):
                raise SceneSupportError("rigid grasp changed outside the admitted support")
        aperture = state.gripper_aperture_m if held else 1 - state.gripper_norm
        center, radius = self.aperture_center_radius
        if abs(aperture - center) > radius + 32 * np.finfo(float).eps:
            raise SceneSupportError(
                "gripper aperture left the admitted support: "
                f"measured={aperture:.6f} center={center:.6f} radius={radius:.6f} "
                f"excess={abs(aperture - center) - radius:.6f}"
            )
        if aperture is None:
            aperture = getattr(scene, "gripper_aperture_m", None)
        if aperture is None or not self.aperture[0] <= np.float32(aperture) <= self.aperture[1]:
            raise SceneSupportError(
                "measured aperture outside the frozen model support: "
                f"value={aperture} interval=({self.aperture[0]}, {self.aperture[1]})"
            )
        objects = tuple(obj for obj in scene.objects if (not held or obj.id != held[1].object_id)
                        and getattr(obj, "existence_probability", 1.) != 0)
        if tuple(obj.id for obj in objects) != self.names[1:]:
            raise SceneSupportError("scene IDs changed outside the admitted support")
        if not np.array_equal(scene.table.covariance, self.covariances[0]):
            raise SceneSupportError("table covariance changed outside the admitted support")
        poses = np.zeros_like(self.features[:, :9])
        poses[0, :3] = scene.table.normal
        poses[0, 3] = -scene.table.offset
        if not np.isclose(poses[0, :3] @ poses[0, :3], 1):
            raise SceneSupportError("table needs a unit plane normal")
        for index, obj in enumerate(objects, 1):
            key = "fixture" if obj.type_id == "fixture" else catalogue_id(obj)
            drift = getattr(obj, "translation_drift_m", 0.)
            if (key != self.part_keys[index - 1] or drift != self.drifts[index]
                    or not np.array_equal(obj.pose_covariance, self.covariances[index])):
                raise SceneSupportError("catalogue identity or covariance changed outside the admitted support")
            poses[index, :3] = obj.pose.pos
            rotation = obj.pose.rot_matrix()
            if self.canonical_symmetry:
                xy = self.features[index, 3:9].reshape(2, 3)
                frozen = np.column_stack((xy[0], xy[1], np.cross(xy[0], xy[1])))
                rotation = canonical_rotation(rotation, obj.type_id, reference=frozen)
            poses[index, 3:] = rotation[:, :2].T.ravel()
        displacement = np.abs((poses - self.features[:, :9]) @ self.pose_weights.T)
        if not np.isfinite(displacement).all():
            raise SceneSupportError("nonfinite scene pose")
        excess = displacement - self.pose_radius
        if np.any(excess > 32 * np.finfo(float).eps):
            object_index, hidden = np.unravel_index(int(np.argmax(excess)), excess.shape)
            object_name = "table" if object_index == 0 else self.names[object_index]
            raw_delta = np.abs(poses[object_index] - self.features[object_index, :9])
            raw_feature = int(np.argmax(raw_delta))
            raise SceneSupportError(
                "pose estimate left the admitted posterior feature support: "
                f"object={object_name} hidden={int(hidden)} excess={excess[object_index, hidden]:.6g} "
                f"displacement={displacement[object_index, hidden]:.6g} radius={self.pose_radius[object_index, hidden]:.6g} "
                f"raw_feature={raw_feature} raw_delta={raw_delta[raw_feature]:.6g}"
            )


class ServoSafety:
    def __init__(self, env_path: Path, sca_path: Path):
        paths = (Path(env_path), Path(sca_path))
        frozen = json.loads(paths[0].with_name("cuts.json").read_text())
        self.cuts = frozen["cuts"]
        self.held = frozen["held_part"]
        self.groups = (*ARM_CONTACT_GROUPS, "payload") if self.held else ARM_CONTACT_GROUPS
        self.models = {}
        self.support = {}
        self.per_role_env = False
        self.role_models = None
        for kind, path in zip(("env", "sca"), paths, strict=True):
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != frozen["model_sha256"][kind]:
                    raise ValueError(f"{kind} weights differ from the calibration")
            artifact = torch.load(path, weights_only=True, map_location="cpu")
            if artifact.get("brake_policy") != SERVOJ_BRAKE_POLICY or artifact["held_part"] != self.held:
                raise ValueError("servoJ weights and cuts use different plant or payload domains")
            fk = bool(artifact.get("fk_features", False))
            q_dim = 12 + (FK_FEATURE_DIM if fk else 0)
            if kind == "env" and artifact.get("per_role", False):
                self.per_role_env = True
                role_states = artifact["role_states"]
                self.role_models = []
                for r_state in role_states:
                    hidden, width = r_state["first.weight"].shape
                    m = MarginNet(width - q_dim, hidden, fk_features=fk)
                    m.load_state_dict(r_state)
                    self.role_models.append(MarginEnvelope(m, 0))
                self.models[kind] = self.role_models[0]
            else:
                weights = artifact["state"]
                hidden, width = weights["first.weight"].shape
                model = MarginNet(width - q_dim, hidden, fk_features=fk)
                model.load_state_dict(weights)
                self.models[kind] = MarginEnvelope(model, 0)
            self.support[kind] = artifact["training_support"]
            if kind == "env":
                self.canonical_symmetry = bool(artifact.get("canonical_symmetry", False))

    def bind(self, scene, pairs, held, measured_aperture=None, aperture_radius=0.):
        if bool(held) != self.held:
            raise SceneSupportError("the frozen model does not cover this payload configuration")
        names, types, features, drifts, objects = _object_rows(scene, held, self.canonical_symmetry)
        groups, kinds = len(self.groups), len(SCENE_TYPES)
        env_first = self.models["env"].net.first.weight.detach().numpy()
        pose_start = self.models["env"].q_dim + groups + kinds
        pose_weights = env_first[:, pose_start:pose_start + 9]
        from types import SimpleNamespace

        propagation_objects = objects
        if self.canonical_symmetry:
            from brain.types import PoseSE3

            propagation_objects = tuple(
                SceneObject(
                    obj.id, obj.type_id,
                    PoseSE3.from_pos_rot(obj.pose.pos, canonical_rotation(obj.pose.rot_matrix(), obj.type_id)),
                    obj.pose_covariance, obj.translation_drift_m, obj.catalogue_id,
                )
                for obj in objects
            )

        # Support admission compares two noisy estimates, while the safety
        # deduction compares the frozen estimate with the one true scene.
        posterior_dimension = 12 if held else 6
        if self.per_role_env:
            return self._bind_per_role(
                scene, pairs, held, measured_aperture, aperture_radius,
                names, types, features, drifts, objects, propagation_objects, posterior_dimension,
            )
        support_radii = _pose_uncertainty(
            pose_weights, SimpleNamespace(objects=propagation_objects, table=scene.table),
            posterior_dimension=posterior_dimension,
        )[0]
        radii, covariances, remainders = _pose_uncertainty(
            pose_weights, SimpleNamespace(objects=propagation_objects, table=scene.table), draw_scale=1.0,
            posterior_dimension=posterior_dimension,
        )
        fingerprint = None
        payload_radius = 0.
        payload_covariance = 0.
        payload_remainder = 0.
        if held:
            part, h = held
            raw_pose = np.asarray(h.T_hand_object)
            pose = raw_pose.copy()
            covariance = np.asarray(h.pose_covariance)
            _covariance_features(covariance, 6)
            if self.canonical_symmetry:
                pose[:3, :3] = canonical_rotation(pose[:3, :3], catalogue()[0][part])
            supplied = np.r_[pose[:3, 3], pose[:3, :2].T.ravel(), catalogue()[1][part]]
            features = np.column_stack((features, np.broadcast_to(supplied, (len(names), len(supplied)))))
            start = pose_start + 39
            payload_covariance, payload_remainder = pose_feature_covariance(
                env_first[:, start:start + 9], pose[:3, :3], covariance, draw_scale=1.0,
                posterior_dimension=posterior_dimension, lever_vector=pose[:3, 3],
            )
            payload_radius = np.sqrt(np.maximum(0, np.diag(payload_covariance))) + payload_remainder
            fingerprint = part, h.object_id, raw_pose.copy(), covariance.copy()

        low, high = (part.numpy()[types] for part in self.support["env"]["scene"])
        encoded = features.astype(np.float32)
        quantization = 32 * np.finfo(np.float32).eps * np.maximum(1.0, np.maximum(np.abs(low), np.abs(high)))
        if np.any(encoded < low - quantization) or np.any(encoded > high + quantization):
            below = low - encoded
            above = encoded - high
            violation = np.maximum(below, above)
            type_index, feature = np.unravel_index(np.argmax(violation), violation.shape)
            raise SceneSupportError(
                "scene features outside the frozen training support: "
                f"type={type_index} feature={feature} excess={violation[type_index, feature]:.6g} "
                f"value={encoded[type_index, feature]:.6g} interval=({low[type_index, feature]:.6g},"
                f"{high[type_index, feature]:.6g})"
            )
        encoded = np.minimum(np.maximum(encoded, low), high)
        links = np.tile(np.eye(groups), (len(names), 1))
        kinds_one_hot = np.repeat(np.eye(kinds)[types], groups, axis=0)
        env_features = np.column_stack((links, kinds_one_hot, np.repeat(features, groups, axis=0)))
        selected = np.array([
            frozenset((group, name)) not in pairs for name in names for group in self.groups
        ])
        roles = np.repeat(types, groups) * groups + np.tile(np.arange(groups), len(types))
        row_covariances = np.repeat(covariances, groups, axis=0) + payload_covariance
        row_remainders = np.repeat(remainders, groups, axis=0) + payload_remainder
        scalars = (
            ("sca", np.empty((1, 0)), 0., None, self.cuts["sca"]),
            ("env", env_features[selected], np.repeat(radii + payload_radius, groups, axis=0)[selected],
             (row_covariances[selected], row_remainders[selected]),
             np.asarray(self.cuts["role"])[roles[selected]]),
        )
        compiled = []
        aperture = []
        measured_center = None if measured_aperture is None else float(measured_aperture)
        for kind, context, radius, posterior_uncertainty, cut in scalars:
            lo, hi = (float(v.item()) for v in self.support[kind]["aperture"])
            aperture.append((lo, hi))
            w = self.models[kind].net.first.weight.detach().numpy()[:, -1]
            center = (lo + hi) / 2 if measured_center is None else measured_center
            if not lo <= center <= hi:
                raise SceneSupportError("measured aperture outside the frozen model support")
            uncertainty = (hi - lo) / 2 if measured_aperture is None else float(aperture_radius)
            if uncertainty < 0:
                raise SceneSupportError("aperture uncertainty must be nonnegative")
            # Aperture is physically bounded. Intersect the requested
            # measurement interval with the frozen support and re-centre the
            # resulting possibly asymmetric interval. This keeps every
            # physically possible aperture inside the model domain instead of
            # rejecting exactly at an open/closed boundary.
            supported_low = max(lo, center - uncertainty)
            supported_high = min(hi, center + uncertainty)
            if supported_low > supported_high:
                raise SceneSupportError("aperture uncertainty leaves the frozen model support")
            center = (supported_low + supported_high) / 2
            uncertainty = (supported_high - supported_low) / 2
            context = np.column_stack((context, np.full(len(context), center)))
            if posterior_uncertainty is not None:
                covariance, remainder = posterior_uncertainty
                remainder = remainder + np.abs(w) * uncertainty
                posterior_uncertainty = covariance, remainder
            compiled.append((kind, context, radius + np.abs(w) * uncertainty, posterior_uncertainty, cut))
        raw_features = features[:, :39]
        keys = tuple("fixture" if obj.type_id == "fixture" else catalogue_id(obj) for obj in objects)
        covariances = (np.array(scene.table.covariance), *(np.array(obj.pose_covariance) for obj in objects))
        if measured_aperture is None:
            aperture_center = (lo + hi) / 2
            aperture_width = (hi - lo) / 2
        else:
            aperture_low = max(max(lo for lo, _ in aperture), float(measured_aperture) - float(aperture_radius))
            aperture_high = min(min(hi for _, hi in aperture), float(measured_aperture) + float(aperture_radius))
            aperture_center = (aperture_low + aperture_high) / 2
            aperture_width = (aperture_high - aperture_low) / 2
        return ServoSceneBound(tuple(names), tuple(types), raw_features, drifts, pose_weights, support_radii, keys, covariances, fingerprint,
                               (max(lo for lo, _ in aperture), min(hi for _, hi in aperture)),
                               (aperture_center, aperture_width), tuple(compiled), self.canonical_symmetry)

    def _bind_per_role(
        self, scene, pairs, held, measured_aperture, aperture_radius,
        names, types, features, drifts, objects, propagation_objects, posterior_dimension,
    ):
        from types import SimpleNamespace

        groups, kinds = len(self.groups), len(SCENE_TYPES)
        fingerprint = None
        if held:
            part, h = held
            raw_pose = np.asarray(h.T_hand_object)
            pose = raw_pose.copy()
            h_cov = np.asarray(h.pose_covariance)
            _covariance_features(h_cov, 6)
            if self.canonical_symmetry:
                pose[:3, :3] = canonical_rotation(pose[:3, :3], catalogue()[0][part])
            supplied = np.r_[pose[:3, 3], pose[:3, :2].T.ravel(), catalogue()[1][part]]
            features = np.column_stack((features, np.broadcast_to(supplied, (len(names), len(supplied)))))
            fingerprint = part, h.object_id, raw_pose.copy(), h_cov.copy()

        low, high = (part.numpy()[types] for part in self.support["env"]["scene"])
        encoded = features.astype(np.float32)
        quantization = 32 * np.finfo(np.float32).eps * np.maximum(1.0, np.maximum(np.abs(low), np.abs(high)))
        if np.any(encoded < low - quantization) or np.any(encoded > high + quantization):
            below = low - encoded
            above = encoded - high
            violation = np.maximum(below, above)
            type_index, feature = np.unravel_index(np.argmax(violation), violation.shape)
            raise SceneSupportError(
                "scene features outside the frozen training support: "
                f"type={type_index} feature={feature} excess={violation[type_index, feature]:.6g} "
                f"value={encoded[type_index, feature]:.6g} interval=({low[type_index, feature]:.6g},"
                f"{high[type_index, feature]:.6g})"
            )
        encoded = np.minimum(np.maximum(encoded, low), high)

        selected = np.array([
            frozenset((group, name)) not in pairs for name in names for group in self.groups
        ])
        obj_indices = np.repeat(np.arange(len(names)), groups)[selected]
        roles = (np.repeat(types, groups) * groups + np.tile(np.arange(groups), len(types)))[selected]
        selected_count = int(selected.sum())

        measured_center = None if measured_aperture is None else float(measured_aperture)
        # SCA entry (unchanged single model)
        sca_lo, sca_hi = (float(v.item()) for v in self.support["sca"]["aperture"])
        sca_w = self.models["sca"].net.first.weight.detach().numpy()[:, -1]
        sca_center = (sca_lo + sca_hi) / 2 if measured_center is None else measured_center
        if not sca_lo <= sca_center <= sca_hi:
            raise SceneSupportError("measured aperture outside the frozen model support")
        sca_unc = (sca_hi - sca_lo) / 2 if measured_aperture is None else float(aperture_radius)
        if sca_unc < 0:
            raise SceneSupportError("aperture uncertainty must be nonnegative")
        sca_s_lo, sca_s_hi = max(sca_lo, sca_center - sca_unc), min(sca_hi, sca_center + sca_unc)
        if sca_s_lo > sca_s_hi:
            raise SceneSupportError("aperture uncertainty leaves the frozen model support")
        sca_center, sca_unc = (sca_s_lo + sca_s_hi) / 2, (sca_s_hi - sca_s_lo) / 2
        sca_entry = ("sca", np.full((1, 1), sca_center), np.abs(sca_w) * sca_unc, None, self.cuts["sca"])

        # Env aperture interval
        env_lo, env_hi = (float(v.item()) for v in self.support["env"]["aperture"])
        env_center = (env_lo + env_hi) / 2 if measured_center is None else measured_center
        if not env_lo <= env_center <= env_hi:
            raise SceneSupportError("measured aperture outside the frozen model support")
        env_unc = (env_hi - env_lo) / 2 if measured_aperture is None else float(aperture_radius)
        if env_unc < 0:
            raise SceneSupportError("aperture uncertainty must be nonnegative")
        env_s_lo, env_s_hi = max(env_lo, env_center - env_unc), min(env_hi, env_center + env_unc)
        if env_s_lo > env_s_hi:
            raise SceneSupportError("aperture uncertainty leaves the frozen model support")
        env_center, env_unc = (env_s_lo + env_s_hi) / 2, (env_s_hi - env_s_lo) / 2

        prop_scene = SimpleNamespace(objects=propagation_objects, table=scene.table)
        role_cuts = np.asarray(self.cuts["role"], dtype=float)
        unique_roles = sorted(set(int(r) for r in roles))
        role_groups = []
        all_pose_weights = []
        all_support_radii = []
        for r in unique_roles:
            pos_idx = np.flatnonzero(roles == r)
            r_objs = obj_indices[pos_idx]
            rmodel = self.role_models[r]
            w_first = rmodel.net.first.weight.detach().numpy()
            q_dim = rmodel.q_dim
            pw = w_first[:, q_dim : q_dim + 9]
            all_pose_weights.append(pw)
            sup_rad = _pose_uncertainty(pw, prop_scene, posterior_dimension=posterior_dimension)[0]
            unused_objs = np.ones(len(names), dtype=bool)
            unused_objs[r_objs] = False
            sup_rad[unused_objs] = np.inf
            all_support_radii.append(sup_rad)
            rad_all, cov_all, rem_all = _pose_uncertainty(
                pw, prop_scene, draw_scale=1.0, posterior_dimension=posterior_dimension,
            )
            p_rad = 0.0
            p_cov = 0.0
            p_rem = 0.0
            if held:
                p_cov, p_rem = pose_feature_covariance(
                    w_first[:, q_dim + 39 : q_dim + 48], pose[:3, :3], h_cov,
                    draw_scale=1.0, posterior_dimension=posterior_dimension, lever_vector=pose[:3, 3],
                )
                p_rad = np.sqrt(np.maximum(0, np.diag(p_cov))) + p_rem
            ap_w = np.abs(w_first[:, -1]) * env_unc
            r_ctx = np.column_stack((features[r_objs], np.full(len(pos_idx), env_center)))
            r_cov = np.ascontiguousarray(cov_all[r_objs] + p_cov)
            r_rem = np.ascontiguousarray(rem_all[r_objs] + p_rem + ap_w)
            r_rad = np.ascontiguousarray(rad_all[r_objs] + p_rad + ap_w)
            r_cut = np.full(len(pos_idx), role_cuts[r], dtype=float)
            role_groups.append((r, pos_idx, r_ctx, r_rad, (r_cov, r_rem), r_cut))

        if all_pose_weights:
            pose_weights = np.vstack(all_pose_weights)
            support_radii = np.hstack(all_support_radii)
        else:
            w0 = self.role_models[0].net.first.weight.detach().numpy()
            q_dim = self.role_models[0].q_dim
            pose_weights = w0[:, q_dim : q_dim + 9]
            support_radii = _pose_uncertainty(pose_weights, prop_scene, posterior_dimension=posterior_dimension)[0]

        env_entry = ("env", (selected_count, tuple(role_groups)), None, None, None)
        raw_features = features[:, :39]
        keys = tuple("fixture" if obj.type_id == "fixture" else catalogue_id(obj) for obj in objects)
        covariances = (np.array(scene.table.covariance), *(np.array(obj.pose_covariance) for obj in objects))
        ap_lo_all, ap_hi_all = max(sca_lo, env_lo), min(sca_hi, env_hi)
        if measured_aperture is None:
            ap_c, ap_w_all = (ap_lo_all + ap_hi_all) / 2, (ap_hi_all - ap_lo_all) / 2
        else:
            al = max(ap_lo_all, float(measured_aperture) - float(aperture_radius))
            ah = min(ap_hi_all, float(measured_aperture) + float(aperture_radius))
            ap_c, ap_w_all = (al + ah) / 2, (ah - al) / 2
        return ServoSceneBound(
            tuple(names), tuple(types), raw_features, drifts, pose_weights, support_radii,
            keys, covariances, fingerprint, (ap_lo_all, ap_hi_all), (ap_c, ap_w_all),
            (sca_entry, env_entry), self.canonical_symmetry,
        )

    def jets(self, compiled, q, width):
        result = []
        cache = getattr(self, "_batch_cache", None)
        if cache is None:
            cache = self._batch_cache = {}
        for kind, context, radius, uncertainty, cut in compiled:
            if kind == "env" and self.per_role_env:
                count, role_groups = context
                if np.ndim(width) == 2:
                    pair = np.column_stack((q, width))
                    unique, inverse = np.unique(pair, axis=0, return_inverse=True)
                    q_eval, width_eval = unique[:, : q.shape[1]], unique[:, q.shape[1] :]
                else:
                    unique, inverse = np.unique(q, axis=0, return_inverse=True)
                    q_eval, width_eval = unique, width
                if len(q_eval) < len(q):
                    expand = (inverse[:, None] * count + np.arange(count)).ravel()
                else:
                    q_eval, width_eval = q, width
                    expand = None
                n_eval = len(q_eval)
                out_vals = np.empty(n_eval * count, dtype=np.float64)
                out_grads = np.empty((n_eval * count, 6), dtype=np.float64)
                out_hess = np.empty((n_eval * count, 6, 6), dtype=np.float64)
                seg_offsets = np.arange(n_eval)[:, None] * count
                for r, pos_idx, r_ctx, r_rad, (r_cov, r_rem), r_cut in role_groups:
                    m_cnt = len(pos_idx)
                    tiled_ctx = np.tile(r_ctx, (n_eval, 1))
                    tiled_rad = np.tile(r_rad, (n_eval, 1))
                    tiled_rem = np.tile(r_rem, (n_eval, 1))
                    tiled_cut = np.tile(r_cut, n_eval)
                    cov_arg = r_cov if self.role_models[r].fk_features else np.tile(r_cov, (n_eval, 1, 1))
                    rep_q = np.repeat(q_eval, m_cnt, 0)
                    rep_w = np.repeat(width_eval, m_cnt, 0) if np.ndim(width_eval) >= 1 else width_eval
                    rj = self.role_models[r].jets(
                        rep_q, tiled_ctx, rep_w, tiled_rad, context_uncertainty=(cov_arg, tiled_rem),
                    )
                    dst = (seg_offsets + pos_idx[None, :]).ravel()
                    out_vals[dst] = rj.values - tiled_cut
                    out_grads[dst] = rj.gradients
                    out_hess[dst] = rj.hessians
                if expand is not None:
                    result.append(MarginJets(out_vals[expand], out_grads[expand], out_hess[expand]))
                else:
                    result.append(MarginJets(out_vals, out_grads, out_hess))
                continue
            count = len(context)
            # Braking tails repeat identical stopped configurations bitwise.
            # Evaluating each unique (pose, width) pair once is exact.
            if np.ndim(width) == 2:
                pair = np.column_stack((q, width))
                unique, inverse = np.unique(pair, axis=0, return_inverse=True)
                q_eval, width_eval = unique[:, : q.shape[1]], unique[:, q.shape[1] :]
            else:
                unique, inverse = np.unique(q, axis=0, return_inverse=True)
                q_eval, width_eval = unique, width
            if len(q_eval) < len(q):
                expand = (inverse[:, None] * count + np.arange(count)).ravel()
            else:
                # np.unique sorts rows lexicographically; when all rows are
                # unique, keep the original chart ordering instead of permuting.
                q_eval, width_eval = q, width
                expand = None
            # id() alone is unsafe as a cache key: compiled tuples are rebuilt
            # every step and a recycled id would alias tiles whose context
            # count belongs to a different scene. Holding a strong reference
            # to the compiled tuple inside the entry keeps its id unique for
            # the lifetime of the cached tiles.
            key = (id(compiled), len(q_eval), kind)
            entry = cache.get(key)
            expanded = entry[1] if entry is not None and entry[0] is compiled else None
            if expanded is None:
                # Tiles must match the deduplicated evaluation rows: the models
                # are evaluated on repeats of q_eval, never of q, and expand
                # maps the results back onto the full chart afterwards.
                tiled_context = np.tile(context, (len(q_eval), 1))
                if np.ndim(radius) >= 2 and np.shape(radius)[0] == count:
                    tiled_radius = np.tile(radius, (len(q_eval),) + (1,) * (np.ndim(radius) - 1))
                else:
                    tiled_radius = radius
                tiled_uncertainty = None
                if uncertainty is not None:
                    covariance, remainder = uncertainty
                    if (
                        not self.models[kind].fk_features
                        and np.ndim(covariance) == 3
                        and np.shape(covariance)[0] == count
                    ):
                        covariance = np.tile(covariance, (len(q_eval), 1, 1))
                    if np.ndim(remainder) >= 2 and np.shape(remainder)[0] == count:
                        remainder = np.tile(remainder, (len(q_eval),) + (1,) * (np.ndim(remainder) - 1))
                    tiled_uncertainty = (covariance, remainder)
                tiled_cut = np.tile(cut, len(q_eval)) if np.ndim(cut) and len(cut) == count else cut
                expanded = tiled_context, tiled_radius, tiled_uncertainty, tiled_cut
                if len(cache) > 32:
                    cache.clear()
                cache[key] = (compiled, expanded)
            tiled_context, tiled_radius, tiled_uncertainty, tiled_cut = expanded
            repeated_q = np.repeat(q_eval, count, 0)
            repeated_width = np.repeat(width_eval, count, 0)
            jets = self.models[kind].jets(repeated_q, tiled_context, repeated_width, tiled_radius,
                                         context_uncertainty=tiled_uncertainty)
            # The cut is constant across braking rows for a given context, so
            # subtracting it on the deduplicated evaluation rows is identical
            # to subtracting after expansion — and it is the only ordering
            # whose shapes line up: evaluation rows are len(q_eval)*count,
            # expanded rows len(q)*count.
            adjusted = jets.values - tiled_cut
            if expand is not None:
                adjusted = adjusted[expand]
                jets = MarginJets(adjusted, jets.gradients[expand], jets.hessians[expand])
                result.append(jets)
            else:
                result.append(MarginJets(adjusted, jets.gradients, jets.hessians))
        return tuple(result)
