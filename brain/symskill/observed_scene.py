"""Observation-fed scene provider for the hybrid runtime.

The provider consumes only the policy observation boundary (RGB, joint encoders and gripper
opening). It uses Track A's joint multi-view CAD fit and returns the small Symskill scene contract.
The asynchronous update is deliberate: control may use the newest completed posterior while the
camera measurement for a newer exposure is still being computed.
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import cv2

from brain.symskill.invention import class_model
from brain.symskill.scene import Scene, SceneObject, TablePlane
from brain.types import PoseSE3

VIEWS = ("left", "right", "wrist")


def default_weights_root() -> Path:
    return (Path.home() / ".cache/huggingface/hub/models--azarath-faisal--reality-check-brain-weights"
            / "snapshots/8561eea0c3a344dfbe0c4e2542c827af8ff00b45")


def _psd(covariance: np.ndarray) -> np.ndarray:
    c = 0.5 * (np.asarray(covariance, dtype=np.float64) + np.asarray(covariance, dtype=np.float64).T)
    w, v = np.linalg.eigh(c)
    return (v * np.maximum(w, 1e-12)) @ v.T


def _apply_tangent(pose: np.ndarray, delta: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    out = np.asarray(pose, dtype=np.float64).copy()
    out[:3, 3] += delta[:3]
    out[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ out[:3, :3]
    return out


def _part_kind(type_id: str) -> str:
    if type_id.startswith("bolt"):
        return "bolt"
    if type_id.startswith("washer"):
        return "washer"
    return "nut"


class ObservationSceneProvider:
    """Newest completed camera-derived scene posterior, discovered without task inventory."""

    def __init__(self, weights: Path | None = None, assets: Path | None = None):
        from brain.symskill import cell  # noqa: PLC0415
        cell.import_engine()
        from brain.perception.camera_localization import SideCameraLocalizer  # noqa: PLC0415
        from brain.perception.joint_multicam_fusion import MultiCamPerception  # noqa: PLC0415

        import torch  # noqa: PLC0415
        torch.set_num_threads(4)
        self.perception = MultiCamPerception(weights or default_weights_root(), assets or Path("assets/official"))
        # Discovery is catalogue-wide. The detector/joint fit decides class, existence and instance
        # count; no task manifest restricts or labels those instances.
        self.perception.held_classes = None
        self.perception.objects.allowed_classes = None
        # Occlusion masks and inverse-rendered camera localisation use GL and therefore run strictly
        # on the control thread. The worker receives those arrays/poses and never touches GL itself.
        from brain.perception.arm_reference import ArmReference  # noqa: PLC0415
        self.occlusion_ref = ArmReference()
        if self.perception._held_kp is None:
            raise FileNotFoundError("SideCameraLocalizer requires the trained DINOv3 keypoint/surface weights")
        self.localizer = SideCameraLocalizer(
            self.perception._held_kp,
            reference=self.occlusion_ref,
            scene_points=self.perception.local,
        )
        # Side-camera poses and the table plane come solely from online localisation, never stored
        # nominal extrinsics. `calibration` stays None until motion-stereo localisation initialises.
        self.calibration = None
        self._lock = threading.Lock()
        self._latest_scene = None
        self._latest_raw = None
        self._worker = None
        self._closed = False
        self.update_count = 0
        self.failure_count = 0
        self.last_update_wall_s = 0.0
        self.recent_update_wall_s = []
        self._static_posteriors = {}
        self._instance_tracks = {}
        self._next_instance_id = 1

    def clear_held_class_prior(self):
        self.perception.clear_held_class_prior()

    def set_held_class_prior(self, class_distribution):
        """Pass the bound instance's perceived class posterior to the held-part tracker."""
        self.perception.set_held_class_prior(class_distribution)

    def set_active_observation_prior(self, part_class: str, pos_base: np.ndarray,
                                     orientation_seeds=None):
        """Enable live multi-view contour estimation around a perceived prior during active observation."""
        from brain.symskill.cell import base_z  # noqa: PLC0415

        p_w = np.asarray(pos_base, dtype=np.float64).reshape(3).copy()
        p_w[2] += base_z()
        seeds_w = None
        if orientation_seeds is not None:
            seeds_w = []
            for lbl, T_b in orientation_seeds:
                T_w = np.asarray(T_b, dtype=np.float64).copy()
                T_w[2, 3] += base_z()
                seeds_w.append((lbl, T_w))
        self.perception.set_active_observation_prior(part_class, p_w, orientation_seeds=seeds_w)
        # Clear any stale single-view static posterior near the actively observed target so the
        # fresh multi-view contour posterior is not diluted by an earlier occluded estimate.
        p_b = np.asarray(pos_base, dtype=np.float64).reshape(3)
        for oid in list(self._static_posteriors):
            mean_pos = np.asarray(self._static_posteriors[oid]["mean"], dtype=np.float64)[:3, 3]
            if float(np.linalg.norm(mean_pos[:2] - p_b[:2])) <= 0.16:
                del self._static_posteriors[oid]

    def clear_active_observation_prior(self):
        self.perception.clear_active_observation_prior()

    def invalidate_table_cache(self):
        """Force the next exposure to re-run table-object estimation instead of reusing the static cache."""
        self.perception._table_object_cache = None

    def _new_instance_id(self) -> str:
        object_id = f"perceived_{self._next_instance_id:03d}"
        self._next_instance_id += 1
        return object_id

    def _merge_support_duplicates(self, candidates: list[dict]) -> list[dict]:
        """Merge table/hand detections of one physical instance using only perceived evidence."""
        remaining = list(candidates)
        merged = []
        while remaining:
            base = remaining.pop(0)
            group = [base]
            kept = []
            for other in remaining:
                xy = float(np.linalg.norm(base["pose"][:3, 3][:2] - other["pose"][:3, 3][:2]))
                keys = set(base["class_distribution"]) | set(other["class_distribution"])
                overlap = sum(min(float(base["class_distribution"].get(k, 0.0)),
                                  float(other["class_distribution"].get(k, 0.0))) for k in keys)
                same_class = base["map_class"] == other["map_class"]
                hand_pair = (base["held_probability"] > 0.2 or other["held_probability"] > 0.2
                             or any(m.get("support") == "hand" for m in base["modes"] + other["modes"]))
                if hand_pair and xy <= 0.08 and (same_class or overlap >= 0.2):
                    group.append(other)
                else:
                    kept.append(other)
            remaining = kept
            if len(group) == 1:
                merged.append(base)
                continue
            table = next((c for c in group if any(m.get("support") == "table" for m in c["modes"])), group[0])
            existence = max(float(c["existence"]) for c in group)
            total = max(sum(float(c["existence"]) for c in group), 1e-12)
            distribution = {}
            for cls in set().union(*(c["class_distribution"] for c in group)):
                distribution[cls] = sum(float(c["existence"]) * float(c["class_distribution"].get(cls, 0.0))
                                        for c in group) / total
            out = dict(table)
            out["class_distribution"] = distribution
            out["map_class"] = max(distribution, key=lambda k: float(distribution[k]))
            out["existence"] = existence
            out["held_probability"] = max(float(c["held_probability"]) for c in group)
            out["source_id"] = "+".join(str(c["source_id"]) for c in group)
            modes = [m for c in group for m in c["modes"]]

            def _mode_sort_key(m):
                cov_m = np.asarray(m.get("covariance", np.eye(6)), dtype=np.float64)
                rot_tr = float(np.trace(cov_m[3:6, 3:6])) if cov_m.shape == (6, 6) else 1e6
                return (-round(float(m.get("weight", 0.0)), 6), rot_tr)

            modes.sort(key=_mode_sort_key)
            out["modes"] = modes
            if modes and not any(m.get("support") == "table" for m in modes):
                out["pose"] = np.asarray(modes[0]["pose"], dtype=np.float64).copy()
                if "covariance" in modes[0]:
                    out["pose_covariance"] = np.asarray(modes[0]["covariance"], dtype=np.float64).copy()
            merged.append(out)
        return merged

    def _track_instances(self, candidates: list[dict]) -> list[str]:
        """Temporally associate catalogue detections into opaque perceived-instance ids.

        Association uses only perceived class posteriors, pose and support. IDs carry no task or
        truth identity. Static objects use a tight spatial gate; hand-supported objects use a wider
        gate because the arm can move the part substantially between asynchronous exposures.
        """
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        tracks = getattr(self, "_instance_tracks", None)
        if tracks is None:
            tracks = {}
            self._instance_tracks = tracks
            self._next_instance_id = 1
        for track in tracks.values():
            track["missed"] = int(track.get("missed", 0)) + 1
        assigned: dict[int, str] = {}
        active = [(tid, tr) for tid, tr in tracks.items() if int(tr.get("missed", 0)) <= 20]
        if active and candidates:
            cost = np.full((len(candidates), len(active)), 100.0)
            for i, candidate in enumerate(candidates):
                for j, (_tid, track) in enumerate(active):
                    dp = candidate["pose"][:3, 3] - np.asarray(track["pose"], dtype=np.float64)[:3, 3]
                    held = candidate["held_probability"] > 0.2 or any(
                        m.get("support") == "hand" and float(m.get("weight", 0.0)) > 0.2
                        for m in candidate["modes"])
                    # A clutter-dominated detection (existence << 0.5) must not steal and overwrite
                    # an established table-supported track during temporary arm occlusion.
                    prior_existence = float(track.get("existence_posterior",
                                                      track.get("candidate", {}).get("existence", 0.0)))
                    if (not held and bool(track.get("ever_table", False))
                            and prior_existence >= 0.5 and float(candidate["existence"]) < 0.1):
                        continue
                    # A hand-supported continuation is expected to move vertically during a lift.
                    # Penalising that z displacement like table drift lets a false static detection
                    # at the empty pre-grasp pose steal the instance ID from the real lifted part.
                    distance = float(np.linalg.norm(dp[:2]) + 0.1 * abs(dp[2])) if held else float(np.linalg.norm(dp))
                    gate = 0.50 if held else 0.09
                    if distance > gate:
                        continue
                    old = dict(track.get("class_distribution", {}))
                    new = dict(candidate["class_distribution"])
                    keys = set(old) | set(new)
                    overlap = sum(min(float(old.get(k, 0.0)), float(new.get(k, 0.0))) for k in keys)
                    value = distance + 0.04 * (1.0 - overlap)
                    if held:
                        hand_weight = max([float(candidate["held_probability"])] + [
                            float(m.get("weight", 0.0)) for m in candidate["modes"]
                            if m.get("support") == "hand"] + [0.0])
                        value -= 0.08 * min(1.0, hand_weight)
                    if candidate["source_id"] == track.get("source_id"):
                        value -= 0.01
                    cost[i, j] = value
            rows, cols = linear_sum_assignment(cost)
            used_tracks = set()
            for row, col in zip(rows, cols, strict=True):
                if cost[row, col] < 50.0:
                    assigned[row] = active[col][0]
                    used_tracks.add(active[col][0])
        ids = []
        for index, candidate in enumerate(candidates):
            object_id = assigned.get(index)
            is_new = object_id is None
            if object_id is None:
                object_id = self._new_instance_id()
                tracks[object_id] = {}
            track = tracks[object_id]
            observed = dict(candidate["class_distribution"])
            if is_new or "class_evidence" not in track:
                evidence = {k: max(float(v), 0.0) for k, v in observed.items()}
            else:
                # Tempered Bayesian log-pooling: integrates multi-pose evidence while preventing
                # one occluded or contact-corrupted frame from renaming a tracked physical instance.
                prev = dict(track.get("class_evidence", {}))
                keys = set(prev) | set(observed)
                log_p = {
                    k: (0.65 * math.log(max(float(prev.get(k, 0.0)), 1e-6))
                        + 0.35 * math.log(max(float(observed.get(k, 0.0)), 1e-6)))
                    for k in keys
                }
                m_log = max(log_p.values())
                evidence = {k: math.exp(v - m_log) for k, v in log_p.items()}
            total = sum(evidence.values())
            if total > 0.0:
                evidence = {k: v / total for k, v in evidence.items()}
                candidate["class_distribution"] = dict(evidence)
                candidate["map_class"] = max(evidence, key=lambda k: float(evidence[k]))
            track["class_evidence"] = dict(candidate["class_distribution"])
            obs_existence = float(np.clip(candidate["existence"], 1e-6, 1.0 - 1e-6))
            if is_new or "existence_posterior" not in track:
                posterior_existence = float(candidate["existence"])
            else:
                # Temporal existence posterior in log-odds space: damp correlated static frames
                # so one occluded flicker cannot erase an established instance.
                prev_p = float(np.clip(track["existence_posterior"], 1e-6, 1.0 - 1e-6))
                prev_logit = float(np.log(prev_p / (1.0 - prev_p)))
                obs_logit = float(np.log(obs_existence / (1.0 - obs_existence)))
                fused_logit = 0.65 * prev_logit + 0.35 * obs_logit
                posterior_existence = float(1.0 / (1.0 + np.exp(-np.clip(fused_logit, -30.0, 30.0))))
            candidate["existence"] = posterior_existence
            track["existence_posterior"] = posterior_existence
            if any(m.get("support") == "table" for m in candidate["modes"]):
                track["ever_table"] = True
            track.update({
                "pose": candidate["pose"].copy(),
                "class_distribution": dict(candidate["class_distribution"]),
                "source_id": candidate["source_id"],
                "missed": 0,
                "candidate": {
                    "pose": candidate["pose"].copy(),
                    "pose_covariance": np.asarray(candidate["pose_covariance"]).copy(),
                    "class_distribution": dict(candidate["class_distribution"]),
                    "map_class": candidate["map_class"],
                    "existence": float(candidate["existence"]),
                    "held_probability": float(candidate["held_probability"]),
                    "modes": [dict(m) for m in candidate["modes"]],
                    "source_id": candidate["source_id"],
                },
            })
            ids.append(object_id)
        stale = [tid for tid, tr in tracks.items() if int(tr.get("missed", 0)) > 20]
        for tid in stale:
            del tracks[tid]
        return ids

    def _convert(self, viability) -> Scene:
        """Convert detector instances to the symskill contract without task-instance renaming."""
        from brain.symskill.cell import base_z, table_top_z_base  # noqa: PLC0415

        fixture_obj = None
        candidates = []
        held_probability = {h.object_id: float(h.probability) for h in viability.held_parts}
        for obj in viability.objects:
            if obj.id == "fixture":
                fixture_obj = obj
                continue
            distribution = dict(getattr(obj, "class_distribution", {}) or {})
            if not distribution:
                distribution = {str(obj.id).split(":", 1)[0]: 1.0}
            map_class = max(distribution, key=lambda k: float(distribution[k]))
            modes = []
            for mode in getattr(obj, "pose_modes", ()):
                m = dict(mode)
                P = np.asarray(m["pose"], dtype=np.float64).copy()
                P[2, 3] -= base_z()
                m["pose"] = P
                m["source_id"] = obj.id
                m["source_existence"] = float(obj.existence_probability)
                m["source_held_probability"] = held_probability.get(obj.id, 0.0)
                modes.append(m)
            modes.sort(key=lambda m: -float(m.get("weight", 0.0)))
            T = obj.pose.to_matrix().copy()
            T[2, 3] -= base_z()
            table_modes = [m for m in modes if m.get("support") == "table"]
            if table_modes:
                # Before verified lift evidence the table component is the control mean; hand modes
                # remain in the full posterior and are selected only by contact-critical tracking.
                mean_mode = max(table_modes, key=lambda m: float(m.get("weight", 0.0)))
                T = np.asarray(mean_mode["pose"], dtype=np.float64).copy()
            candidates.append({
                "source_id": obj.id,
                "pose": T,
                "pose_covariance": np.asarray(obj.pose_covariance),
                "class_distribution": distribution,
                "map_class": map_class,
                "existence": float(obj.existence_probability),
                "held_probability": held_probability.get(obj.id, 0.0),
                "modes": modes,
            })
        candidates = self._merge_support_duplicates(candidates)
        instance_ids = self._track_instances(candidates)
        tracked = list(zip(instance_ids, candidates, strict=True))
        seen = set(instance_ids)
        tracks = getattr(self, "_instance_tracks", {})
        for object_id, track in tracks.items():
            missed = int(track.get("missed", 0))
            if object_id in seen or missed == 0 or missed > 5 or "candidate" not in track:
                continue
            # Persistence exists to carry table-discovered instances through occlusion. A hand-only
            # detection that never had table support is not enough evidence for a durable new object;
            # otherwise an empty-hand wrist hallucination survives reopening as a false discovery.
            if not bool(track.get("ever_table", False)):
                continue
            retained = dict(track["candidate"])
            retained["pose"] = np.asarray(retained["pose"], dtype=np.float64).copy()
            retained["pose_covariance"] = np.asarray(retained["pose_covariance"], dtype=np.float64) * (1.0 + missed)
            retained["existence"] = float(retained["existence"]) * (0.85 ** missed)
            retained["held_probability"] = 0.0
            retained_modes = []
            for raw in retained.get("modes", ()):
                mode = dict(raw)
                mode["tracked_prediction"] = True
                mode["source_existence"] = float(mode.get("source_existence", retained["existence"])) * (0.85 ** missed)
                if "covariance" in mode:
                    mode["covariance"] = np.asarray(mode["covariance"], dtype=np.float64) * (1.0 + missed)
                retained_modes.append(mode)
            retained["modes"] = retained_modes
            tracked.append((object_id, retained))
        out = []
        source_names = {"fixture": "fixture"}
        for object_id, candidate in tracked:
            source_names[candidate["source_id"]] = object_id
            cm = class_model(candidate["map_class"])
            out.append(SceneObject(object_id, candidate["map_class"], PoseSE3.from_matrix(candidate["pose"]),
                                   np.asarray(candidate["pose_covariance"]), dict(candidate["class_distribution"]),
                                   {"family": cm.family, "axis": cm.axis.tolist(), "order": cm.order,
                                    "flip": cm.flip}, tuple(candidate["modes"]),
                                   float(candidate["existence"])))
        if fixture_obj is None:
            raise ValueError("camera-derived scene lacks the fixture object")
        Tf = fixture_obj.pose.to_matrix().copy()
        Tf[2, 3] -= base_z()
        out.append(SceneObject("fixture", "fixture", PoseSE3.from_matrix(Tf),
                               np.asarray(fixture_obj.pose_covariance), {"fixture": 1.0}, {"family": "C1"}))
        cross = {}
        for (first, second), covariance in getattr(viability, "cross_covariance", {}).items():
            if first in source_names and second in source_names:
                cross[(source_names[first], source_names[second])] = np.asarray(covariance, dtype=np.float64)
        vtable = getattr(viability, "table", None)
        if vtable is not None:
            n_table = np.asarray(vtable.normal, dtype=np.float64)
            offset_base = float(vtable.offset) + float(n_table[2]) * base_z()
            table = TablePlane(n_table, offset_base, np.asarray(vtable.covariance, dtype=np.float64))
        else:
            table = TablePlane(np.array([0.0, 0.0, 1.0]), -table_top_z_base(), np.zeros((4, 4)))
        return Scene(tuple(out), table, dict(viability.timestamps), cross)

    def localize_cameras(self, obs, episode: int, timestamp: float) -> dict:
        """Update online side-camera and table-plane localisation from one synchronous exposure.

        Runs strictly on the control thread so inverse rendering never crosses GL contexts.
        Publishes no substitute pose before motion-stereo initialisation succeeds.
        """
        from brain.perception.camera_localization import CameraFrame  # noqa: PLC0415
        from brain.perception.online_calibration import RGBFit  # noqa: PLC0415

        q = np.asarray(obs.joint_pos, dtype=float)
        opening = float(obs.gripper)
        frames = []
        for view in ("wrist", "left", "right"):
            K, _ = self.occlusion_ref.camera(view)
            frames.append(CameraFrame(view, np.array(obs.images[view], copy=True), K, q.copy(), opening, float(timestamp)))
        poses = self.localizer.update_bundle(frames)
        initialized = bool(self.localizer.initialized and poses.get("left") is not None and poses.get("right") is not None)
        converged = False
        if initialized:
            side = {view: poses[view].pose.copy() for view in ("left", "right")}
            plane, _plane_cov = self.localizer.plane()
            cov = self.localizer.fusion_covariance()
            fixtures = {}
            fpose = self.localizer.fixture_pose()
            if fpose is not None:
                fixtures[int(episode)] = fpose.copy()
            self.calibration = RGBFit(side, plane.copy(), fixtures, cov.copy(), np.ones(15), [], {})
            converged = bool(poses["left"].converged and poses["right"].converged)
        return {"initialized": initialized, "converged": converged, "frames_seen": int(self.localizer.frames_seen)}

    def _fuse_static_table_objects(self, scene: Scene, opening: float,
                                   pinch_base: np.ndarray | None = None) -> Scene:
        """Fuse repeated independent table-object measurements while the jaws are open.

        CAD-fit covariance is deliberately conservative: it contains independent per-exposure noise
        plus rig/calibration covariance shared by every exposure. Static objects therefore use a
        random-effects Kalman update on the independent component only. The shared component remains
        in the published covariance and in fixture/object cross-covariance, so it is not averaged
        away falsely. A closed gripper may contact nearby objects, so the conservative world model
        drops static tracks within contact reach of the closed pinch point (or all tracks when no
        encoder pinch position is supplied).
        """
        if float(opening) < 0.8:
            if pinch_base is None:
                self._static_posteriors.clear()
            else:
                pinch = np.asarray(pinch_base, dtype=np.float64)
                hand_ids = {
                    obj.id for obj in scene.objects
                    if any(m.get("support") == "hand" and float(m.get("weight", 0.0)) > 0.2
                           for m in (obj.pose_modes or ()))
                }
                for oid in list(self._static_posteriors):
                    mean_pos = np.asarray(self._static_posteriors[oid]["mean"], dtype=np.float64)[:3, 3]
                    if oid in hand_ids or float(np.linalg.norm(mean_pos - pinch)) < 0.15:
                        del self._static_posteriors[oid]
                # Once an instance is picked up by the hand, do not resurrect its stale pre-pick
                # table location as a tracked prediction ghost while occluded in a pocket.
                for oid, tr in list(getattr(self, "_instance_tracks", {}).items()):
                    tr_pose = tr.get("pose")
                    tr_near = (tr_pose is not None
                               and float(np.linalg.norm(np.asarray(tr_pose, dtype=np.float64)[:3, 3] - pinch)) < 0.12)
                    if oid in hand_ids or tr_near:
                        tr["ever_table"] = False
            return scene
        from brain.perception.pose_distribution import quotient_error  # noqa: PLC0415

        out = []
        changed = False
        for obj in scene.objects:
            if obj.id == "fixture" or not obj.pose_modes:
                out.append(obj)
                continue
            table_modes = [m for m in obj.pose_modes if m.get("support") == "table"]
            if not table_modes:
                out.append(obj)
                continue
            if any(m.get("tracked_prediction") for m in table_modes):
                prior = self._static_posteriors.get(obj.id)
                if prior is not None:
                    posterior_mean = np.asarray(prior["mean"], dtype=np.float64).copy()
                    posterior_local = _psd(np.asarray(prior["local_covariance"], dtype=np.float64))
                    shared = _psd(np.asarray(prior["shared_covariance"], dtype=np.float64))
                    total = _psd(posterior_local + shared)
                    modes = []
                    for raw in obj.pose_modes:
                        m = dict(raw)
                        if m.get("support") == "table":
                            m["pose"] = posterior_mean.copy()
                            m["covariance"] = total.copy()
                            m["fusion_samples"] = int(prior.get("samples", 1))
                        modes.append(m)
                    out.append(SceneObject(obj.id, obj.type_id, PoseSE3.from_matrix(posterior_mean), total,
                                           dict(obj.class_distribution), dict(obj.symmetry_modes), tuple(modes),
                                           float(getattr(obj, "existence_probability", 1.0))))
                    changed = True
                else:
                    out.append(obj)
                continue
            mode = max(table_modes, key=lambda m: float(m.get("weight", 0.0)))
            z = np.asarray(mode["pose"], dtype=np.float64)
            total_mode = _psd(np.asarray(mode.get("covariance", obj.pose_covariance), dtype=np.float64))
            shared = _psd(np.asarray(mode.get("shared_covariance", np.zeros((6, 6))), dtype=np.float64))
            if "local_covariance" in mode:
                measurement = _psd(np.asarray(mode["local_covariance"], dtype=np.float64))
            else:
                measurement = _psd(total_mode - shared)
            kind = _part_kind(obj.type_id)
            prior = self._static_posteriors.get(obj.id)
            if prior is None:
                posterior_mean = z.copy()
                posterior_local = measurement.copy()
                samples = 1
            else:
                posterior_mean = np.asarray(prior["mean"], dtype=np.float64).copy()
                posterior_local = _psd(np.asarray(prior["local_covariance"], dtype=np.float64))
                innovation = quotient_error(z, posterior_mean, kind)
                information_sum = posterior_local + measurement
                try:
                    innovation_cov_solve = np.linalg.solve(information_sum, innovation)
                    mahalanobis2 = float(innovation @ innovation_cov_solve)
                except np.linalg.LinAlgError:
                    mahalanobis2 = float("inf")
                if not np.isfinite(mahalanobis2) or mahalanobis2 > 30.0:
                    # A jump is evidence of motion, mode switching or wrong association, not a
                    # static measurement. Restarting is conservative and avoids mean drag.
                    posterior_mean = z.copy()
                    posterior_local = measurement.copy()
                    samples = 1
                else:
                    gain = posterior_local @ np.linalg.inv(information_sum)
                    correction = gain @ innovation
                    posterior_mean = _apply_tangent(posterior_mean, correction)
                    posterior_local = _psd((np.eye(6) - gain) @ posterior_local)
                    samples = int(prior.get("samples", 1)) + 1
            self._static_posteriors[obj.id] = {
                "mean": posterior_mean,
                "local_covariance": posterior_local,
                "shared_covariance": shared,
                "samples": samples,
            }
            total = _psd(posterior_local + shared)
            modes = []
            replaced = False
            for raw in obj.pose_modes:
                m = dict(raw)
                if not replaced and m.get("support") == "table" and np.asarray(m["pose"]).shape == (4, 4):
                    if np.allclose(np.asarray(m["pose"]), z, atol=1e-12, rtol=0.0):
                        m["pose"] = posterior_mean.copy()
                        m["covariance"] = total.copy()
                        m["fusion_samples"] = samples
                        replaced = True
                modes.append(m)
            out.append(SceneObject(obj.id, obj.type_id, PoseSE3.from_matrix(posterior_mean), total,
                                   dict(obj.class_distribution), dict(obj.symmetry_modes), tuple(modes),
                                   float(getattr(obj, "existence_probability", 1.0))))
            changed = True
        if not changed:
            return scene
        return Scene(tuple(out), scene.table, dict(scene.timestamps), scene.cross_covariance)

    def _measure(self, packed):
        from brain.perception.scene_contract import Exposure  # noqa: PLC0415
        from brain.symskill import ur_ik  # noqa: PLC0415
        from brain.symskill.hybrid import PINCH_BEYOND_TCP  # noqa: PLC0415

        calibration = packed["calibration"]
        if calibration is None:
            raise RuntimeError("side-camera localisation must initialise before measuring a scene")
        bundle = []
        for view in VIEWS:
            K, _ = self.perception.ref.camera(view)
            rgb, q, opening, timestamp = packed[view]
            bundle.append(Exposure(view, rgb, K, q, opening, timestamp))
        t0 = time.time()
        record, arrays = self.perception.raw_scene(bundle, calibration, int(packed["episode"]),
                                                   occluders=packed["occluders"])
        scene = self._convert(self.perception.publish(record, arrays))
        Ttcp = ur_ik.fk_tcp(np.asarray(packed["wrist"][1], dtype=np.float64))
        pinch_base = Ttcp[:3, 3] + Ttcp[:3, 2] * PINCH_BEYOND_TCP
        scene = self._fuse_static_table_objects(scene, float(packed["wrist"][2]), pinch_base=pinch_base)
        return scene, time.time() - t0

    def _capture_occluders(self, obs):
        if self.calibration is None:
            raise RuntimeError("side-camera localisation must initialise before rendering occluders")
        out = {}
        q = np.asarray(obs.joint_pos, dtype=float)
        for view in VIEWS:
            self.occlusion_ref.set_joints(q, float(obs.gripper))
            z, _ = self.occlusion_ref.render(view, self.calibration.side)
            K, _ = self.occlusion_ref.camera(view)
            out[view] = cv2.warpPerspective(z, K @ np.linalg.inv(K), (640, 360), flags=cv2.INTER_NEAREST)
        return out

    def _pack(self, obs, episode: int, timestamp: float):
        packed = {view: (np.array(obs.images[view], copy=True), np.array(obs.joint_pos, copy=True),
                         float(obs.gripper), float(timestamp)) for view in VIEWS}
        packed["episode"] = int(episode)
        packed["calibration"] = getattr(self, "calibration", None)
        packed["occluders"] = self._capture_occluders(obs)
        return packed

    def update(self, obs, episode: int, timestamp: float, *, block: bool = False) -> None:
        """Submit one observation. The first measurement blocks; later measurements are asynchronous."""
        if self._closed:
            return
        with self._lock:
            if self._latest_scene is None:
                block = True
            running = self._worker is not None and self._worker.is_alive()
        if not block and running:
            return
        packed = self._pack(obs, episode, timestamp)
        if block:
            scene, elapsed = self._measure(packed)
            with self._lock:
                self._latest_scene = scene
                self._latest_raw = packed
                self.update_count += 1
                self.last_update_wall_s = elapsed
                self.recent_update_wall_s.append(float(elapsed))
                del self.recent_update_wall_s[:-10]
            return
        if running:
            return

        def work():
            try:
                scene, elapsed = self._measure(packed)
                with self._lock:
                    self._latest_scene = scene
                    self._latest_raw = packed
                    self.update_count += 1
                    self.last_update_wall_s = elapsed
                    self.recent_update_wall_s.append(float(elapsed))
                    del self.recent_update_wall_s[:-10]
            except Exception:
                # Perception may miss or fail a frame. Keeping the previous posterior is the honest
                # asynchronous-sensor behaviour; the next exposure can recover.
                with self._lock:
                    self.failure_count += 1

        self._worker = threading.Thread(target=work, name="observed-scene", daemon=True)
        self._worker.start()

    def scene(self) -> Scene:
        with self._lock:
            if self._latest_scene is None:
                raise RuntimeError("no completed camera-derived scene yet")
            return self._latest_scene

    def observation_state(self) -> tuple[Scene, np.ndarray]:
        """Newest posterior and the encoder positions captured with it, as one atomic pair."""
        with self._lock:
            if self._latest_scene is None or self._latest_raw is None:
                raise RuntimeError("no completed camera-derived scene yet")
            return self._latest_scene, np.array(self._latest_raw["left"][1], copy=True)

    def observation_joint_positions(self) -> np.ndarray:
        """Encoder positions captured with the newest completed exposure bundle."""
        return self.observation_state()[1]

    def close(self) -> None:
        self._closed = True
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        self.perception.close()
        self.occlusion_ref.close()
