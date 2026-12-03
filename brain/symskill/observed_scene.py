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
