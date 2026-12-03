"""Observation-fed scene provider for the hybrid runtime.

The provider consumes only the policy observation boundary (RGB, joint encoders and gripper
opening). It uses Track A's joint multi-view CAD fit and returns the small Symskill scene contract.
The asynchronous update is deliberate: control may use the newest completed posterior while the
camera measurement for a newer exposure is still being computed.
"""
from __future__ import annotations

import json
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
    """Newest completed camera-derived scene posterior for one task's expected parts."""

    def __init__(self, task_parts, weights: Path | None = None, assets: Path | None = None):
        from brain.symskill import cell  # noqa: PLC0415
        cell.import_engine()
        from brain.perception.joint_multicam_fusion import MultiCamPerception  # noqa: PLC0415
        from brain.perception.online_calibration import RGBFit  # noqa: PLC0415

        self.part_types = {p.name: p.part.part_id for p in task_parts}
        import torch  # noqa: PLC0415
        torch.set_num_threads(4)
        self.perception = MultiCamPerception(weights or default_weights_root(), assets or Path("assets/official"))
        self.perception.held_classes = set(self.part_types.values())
        self.perception.objects.allowed_classes = set(self.part_types.values())
        # Occlusion masks use GL and therefore must be captured on the control thread. The worker
        # gets these arrays and never touches GL itself, so camera rendering and CNN/CAD fitting overlap safely.
        from brain.perception.arm_reference import ArmReference  # noqa: PLC0415
        self.occlusion_ref = ArmReference()
        cov = np.array(json.loads(Path("brain/perception/calibration_systematic.json").read_text())["covariance"])
        # The fixed camera rig and table plane are calibration/survey data. Fixture and part poses are
        # still estimated from RGB; no engine object state enters this fit.
        self.calibration = RGBFit(dict(self.perception.ref.nominal), np.zeros(3), {}, cov,
                                  np.ones(15), [], {})
        self._lock = threading.Lock()
        self._latest_scene = None
        self._latest_raw = None
        self._worker = None
        self._closed = False
        self._calibration_attempted = False
        self.update_count = 0
        self.failure_count = 0
        self.last_update_wall_s = 0.0
        self.recent_update_wall_s = []
        self._static_posteriors = {}

    def _convert(self, viability) -> Scene:
        from brain.symskill.cell import base_z, table_top_z_base  # noqa: PLC0415

        by_type: dict[str, list] = {}
        fixture_obj = None
        for obj in viability.objects:
            if obj.id == "fixture":
                fixture_obj = obj
            else:
                by_type.setdefault(obj.id.split(":", 1)[0], []).append(obj)
        out = []
        source_names = {"fixture": "fixture"}
        held_probability = {h.object_id: float(h.probability) for h in viability.held_parts}
        for name, type_id in self.part_types.items():
            candidates = by_type.get(type_id, [])
            if not candidates:
                continue

            def table_mass(obj):
                return sum(float(m.get("weight", 0.0)) for m in getattr(obj, "pose_modes", ())
                           if m.get("support") == "table")

            # A wrist-held duplicate can be a false positive before the grasp. The table-supported
            # interpretation remains the mean until the executor observes lift co-motion; the full
            # mixture below carries the hand alternative forward for that temporal association.
            best = max(candidates, key=lambda o: (table_mass(o), float(o.existence_probability)))
            source_names[best.id] = name
            T = best.pose.to_matrix().copy()
            T[2, 3] -= base_z()
            modes = []
            for candidate in candidates:
                for mode in getattr(candidate, "pose_modes", ()):
                    m = dict(mode)
                    P = np.asarray(m["pose"], dtype=np.float64).copy()
                    P[2, 3] -= base_z()
                    m["pose"] = P
                    m["source_id"] = candidate.id
                    m["source_existence"] = float(candidate.existence_probability)
                    m["source_held_probability"] = held_probability.get(candidate.id, 0.0)
                    modes.append(m)
            modes.sort(key=lambda m: -float(m.get("weight", 0.0)))
            cm = class_model(type_id)
            out.append(SceneObject(name, type_id, PoseSE3.from_matrix(T), np.asarray(best.pose_covariance),
                                   {type_id: 1.0},
                                   {"family": cm.family, "axis": cm.axis.tolist(), "order": cm.order,
                                    "flip": cm.flip}, tuple(modes)))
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
        table = TablePlane(np.array([0.0, 0.0, 1.0]), -table_top_z_base(), np.zeros((4, 4)))
        return Scene(tuple(out), table, dict(viability.timestamps), cross)

    def _calibrate_once(self, bundle, episode: int) -> None:
        if self._calibration_attempted or self.calibration.fixtures:
            return
        self._calibration_attempted = True
        try:
            observations = [self.perception.observe(episode, frame)[0] for frame in bundle]
            self.calibration = self.perception.calibrate(observations, self.perception.ref.nominal,
                                                         np.zeros(3))
        except (FileNotFoundError, KeyError, ValueError):
            # Nominal cameras remain the honest fallback when the arm calibration weights or
            # observations are unavailable. Runtime control still never reads engine object truth.
            return

    def _fuse_static_table_objects(self, scene: Scene, opening: float) -> Scene:
        """Fuse repeated independent table-object measurements while the jaws are open.

        CAD-fit covariance is deliberately conservative: it contains independent per-exposure noise
        plus rig/calibration covariance shared by every exposure. Static objects therefore use a
        random-effects Kalman update on the independent component only. The shared component remains
        in the published covariance and in fixture/object cross-covariance, so it is not averaged
        away falsely. A closed gripper may contact any nearby object, so the conservative world
        model drops these static tracks until the next open exposure.
        """
        if float(opening) < 0.8:
            self._static_posteriors.clear()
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
                                   dict(obj.class_distribution), dict(obj.symmetry_modes), tuple(modes)))
            changed = True
        if not changed:
            return scene
        return Scene(tuple(out), scene.table, dict(scene.timestamps), scene.cross_covariance)

    def _measure(self, packed):
        from brain.perception.scene_contract import Exposure  # noqa: PLC0415

        bundle = []
        for view in VIEWS:
            K, _ = self.perception.ref.camera(view)
            rgb, q, opening, timestamp = packed[view]
            bundle.append(Exposure(view, rgb, K, q, opening, timestamp))
        self._calibrate_once(bundle, int(packed["episode"]))
        t0 = time.time()
        record, arrays = self.perception.raw_scene(bundle, self.calibration, int(packed["episode"]),
                                                   occluders=packed["occluders"])
        scene = self._convert(self.perception.publish(record, arrays))
        scene = self._fuse_static_table_objects(scene, float(packed["wrist"][2]))
        return scene, time.time() - t0

    def _capture_occluders(self, obs):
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
