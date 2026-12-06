"""Observation-fed scene provider for the hybrid runtime.

The provider consumes only the policy observation boundary (RGB, joint encoders and gripper
opening). It runs Track A's unified multi-view CAD fit across all cameras and updates one
two-component Bayesian tracker (static on support vs rigidly carried by the gripper flange).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from brain.perception.tracker import UnifiedObjectTracker
from brain.symskill.invention import class_model
from brain.symskill.scene import Scene, SceneObject, TablePlane
from brain.types import PoseSE3

VIEWS = ("left", "right", "wrist")


def default_weights_root() -> Path:
    return (
        Path.home()
        / ".cache/huggingface/hub/models--azarath-faisal--reality-check-brain-weights"
        / "snapshots/8561eea0c3a344dfbe0c4e2542c827af8ff00b45"
    )


class ObservationSceneProvider:
    """Newest completed camera-derived scene posterior, discovered without task inventory."""

    def __init__(self, weights: Path | None = None, assets: Path | None = None):
        from brain.symskill import cell

        cell.import_engine()
        import torch

        from brain.perception.arm_reference import ArmReference
        from brain.perception.camera_localization import SideCameraLocalizer
        from brain.perception.joint_multicam_fusion import MultiCamPerception

        torch.set_num_threads(4)
        self.perception = MultiCamPerception(
            weights or default_weights_root(), assets or Path("assets/official")
        )
        # Discovery is catalogue-wide. The detector/joint fit decides class, existence and instance
        # count; no task manifest restricts or labels those instances.
        self.perception.held_classes = None
        self.perception.objects.allowed_classes = None
        # Occlusion masks and inverse-rendered camera localisation use GL and therefore run strictly
        # on the control thread. The worker receives those arrays/poses and never touches GL itself.
        self.occlusion_ref = ArmReference()
        if self.perception._held_kp is None:
            raise FileNotFoundError(
                "SideCameraLocalizer requires the trained DINOv3 keypoint/surface weights"
            )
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
        self._tracker = UnifiedObjectTracker()

    def clear_held_class_prior(self):
        self.perception.clear_held_class_prior()

    def set_held_class_prior(self, class_distribution):
        """Pass the bound instance's perceived class posterior to the held-part tracker."""
        self.perception.set_held_class_prior(class_distribution)

    def _get_tracker(self) -> UnifiedObjectTracker:
        tracker = getattr(self, "_tracker", None)
        if tracker is None:
            tracker = UnifiedObjectTracker()
            self._tracker = tracker
        return tracker

    def _convert(
        self,
        viability,
        *,
        hand_state: dict | None = None,
        modes: dict | None = None,
        held_maps=None,
        wrist_frame=None,
        cad_by_class: dict | None = None,
        held_measurer=None,
        workspace_bounds: dict | None = None,
    ) -> Scene:
        """Associate all camera detections under the unified two-component motion model and export Scene."""
        from brain.symskill.cell import base_z

        bz = float(base_z())
        fixture_obj = None
        detections = []
        for obj in viability.objects:
            if obj.id == "fixture":
                fixture_obj = obj
                continue
            distribution = dict(getattr(obj, "class_distribution", {}) or {})
            if not distribution:
                distribution = {str(obj.id).split(":", 1)[0]: 1.0}
            map_class = max(distribution, key=lambda k: float(distribution[k]))
            obj_modes = []
            for mode in getattr(obj, "pose_modes", ()):
                m = dict(mode)
                m["pose"] = np.asarray(m["pose"], dtype=np.float64).copy()
                m["source_id"] = obj.id
                m["source_existence"] = float(obj.existence_probability)
                obj_modes.append(m)
            obj_modes.sort(key=lambda m: -float(m.get("weight", 0.0)))
            T_world = obj.pose.to_matrix().copy()
            # Carry camera view count on each detection so single-view stationary depth bias is
            # modelled honestly in static fusion.
            det_views = tuple(getattr(obj, "views", ()) or ())
            detections.append(
                {
                    "source_id": obj.id,
                    "pose": T_world,
                    "pose_covariance": np.asarray(obj.pose_covariance, dtype=np.float64),
                    "class_distribution": distribution,
                    "map_class": map_class,
                    "existence": float(obj.existence_probability),
                    "modes": obj_modes,
                    "views": det_views,
                }
            )

        if workspace_bounds is not None and fixture_obj is not None:
            workspace_bounds = dict(workspace_bounds)
            workspace_bounds["fixture_pose"] = fixture_obj.pose.to_matrix().copy()

        tracker = self._get_tracker()
        published = tracker.update(
            detections,
            hand_state=hand_state,
            modes=modes,
            held_maps=held_maps,
            wrist_frame=wrist_frame,
            cad_by_class=cad_by_class,
            held_measurer=held_measurer,
            workspace_bounds=workspace_bounds,
        )

        out = []
        source_names = {"fixture": "fixture"}
        for item in published:
            object_id = item["id"]
            source_names[item["source_id"]] = object_id
            T_base = np.asarray(item["pose"], dtype=np.float64).copy()
            T_base[2, 3] -= bz
            modes_base = []
            for raw_m in item["modes"]:
                m = dict(raw_m)
                P = np.asarray(m["pose"], dtype=np.float64).copy()
                P[2, 3] -= bz
                m["pose"] = P
                modes_base.append(m)
            cm = class_model(item["map_class"])
            out.append(
                SceneObject(
                    object_id,
                    item["map_class"],
                    PoseSE3.from_matrix(T_base),
                    np.asarray(item["pose_covariance"], dtype=np.float64),
                    dict(item["class_distribution"]),
                    {"family": cm.family, "axis": cm.axis.tolist(), "order": cm.order, "flip": cm.flip},
                    tuple(modes_base),
                    float(item["existence"]),
                )
            )

        if fixture_obj is None:
            raise ValueError("camera-derived scene lacks the fixture object")
        Tf = fixture_obj.pose.to_matrix().copy()
        Tf[2, 3] -= bz
        out.append(
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tf),
                np.asarray(fixture_obj.pose_covariance, dtype=np.float64),
                {"fixture": 1.0},
                {"family": "C1"},
            )
        )
        cross = {}
        for (first, second), covariance in getattr(viability, "cross_covariance", {}).items():
            if first in source_names and second in source_names:
                cross[(source_names[first], source_names[second])] = np.asarray(covariance, dtype=np.float64)
        vtable = getattr(viability, "table", None)
        if vtable is None:
            raise ValueError("camera-derived scene lacks the table plane")
        n_table = np.asarray(vtable.normal, dtype=np.float64)
        if n_table.shape != (3,) or float(np.linalg.norm(n_table)) <= 1e-9 or abs(float(n_table[2])) <= 1e-6:
            raise ValueError(f"camera-derived scene has degenerate table normal: {n_table}")
        cov_table = np.asarray(vtable.covariance, dtype=np.float64)
        if cov_table.shape != (4, 4) or not np.all(np.isfinite(cov_table)):
            raise ValueError(f"camera-derived scene has invalid table covariance: shape={cov_table.shape}")
        offset_base = float(vtable.offset) + float(n_table[2]) * bz
        table = TablePlane(n_table, offset_base, cov_table)
        return Scene(tuple(out), table, dict(viability.timestamps), cross)

    def localize_cameras(self, obs, episode: int, timestamp: float) -> dict:
        """Update online side-camera and table-plane localisation from one synchronous exposure.

        Runs strictly on the control thread so inverse rendering never crosses GL contexts.
        Publishes no substitute pose before motion-stereo initialisation succeeds.
        """
        from brain.perception.camera_localization import CameraFrame
        from brain.perception.online_calibration import RGBFit

        q = np.asarray(obs.joint_pos, dtype=float)
        opening = float(obs.gripper)
        frames = []
        for view in ("wrist", "left", "right"):
            K, _ = self.occlusion_ref.camera(view)
            frames.append(
                CameraFrame(
                    view, np.array(obs.images[view], copy=True), K, q.copy(), opening, float(timestamp)
                )
            )
        poses = self.localizer.update_bundle(frames)
        initialized = bool(
            self.localizer.initialized and poses.get("left") is not None and poses.get("right") is not None
        )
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
        return {
            "initialized": initialized,
            "converged": converged,
            "frames_seen": int(self.localizer.frames_seen),
        }

    def _measure(self, packed):
        from brain.perception.scene_contract import Exposure

        calibration = packed["calibration"]
        if calibration is None:
            raise RuntimeError("side-camera localisation must initialise before measuring a scene")
        bundle = []
        for view in VIEWS:
            K, _ = self.perception.ref.camera(view)
            rgb, q, opening, timestamp = packed[view]
            bundle.append(Exposure(view, rgb, K, q, opening, timestamp))
        t0 = time.time()
        record, arrays = self.perception.raw_scene(
            bundle, calibration, int(packed["episode"]), occluders=packed["occluders"]
        )
        viability = self.perception.publish(record, arrays)
        ref_v = getattr(self.perception, "_last_reference", None)
        hands = getattr(self.perception, "_last_hands", {}) or {}
        hand_state = dict(hands[ref_v]) if (ref_v is not None and ref_v in hands) else None
        if hand_state is not None:
            hand_state["measured_opening"] = float(packed["wrist"][2])
            if packed.get("commanded_opening") is not None:
                hand_state["commanded_opening"] = float(packed["commanded_opening"])
        vtable = getattr(viability, "table", None)
        workspace_bounds = {
            "table_xy": self.perception.objects.table_xy,
            "table_size": self.perception.objects.table_size,
            "table_yaw": self.perception.objects.table_yaw,
            "plane_normal": (np.asarray(vtable.normal, dtype=np.float64) if vtable is not None else None),
            "plane_offset": (float(vtable.offset) if vtable is not None else None),
        }
        scene = self._convert(
            viability,
            hand_state=hand_state,
            modes=getattr(self.perception, "_last_modes", None),
            held_maps=getattr(self.perception, "_last_held_maps", None),
            wrist_frame=getattr(self.perception, "_last_wrist_frame", None),
            cad_by_class=self.perception.objects.cad,
            held_measurer=self.perception.measure_held_pose,
            workspace_bounds=workspace_bounds,
        )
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

    def _pack(self, obs, episode: int, timestamp: float, commanded_opening: float | None = None):
        packed = {
            view: (
                np.array(obs.images[view], copy=True),
                np.array(obs.joint_pos, copy=True),
                float(obs.gripper),
                float(timestamp),
            )
            for view in VIEWS
        }
        packed["episode"] = int(episode)
        packed["calibration"] = getattr(self, "calibration", None)
        packed["occluders"] = self._capture_occluders(obs)
        packed["commanded_opening"] = None if commanded_opening is None else float(commanded_opening)
        return packed

    def update(
        self,
        obs,
        episode: int,
        timestamp: float,
        *,
        block: bool = False,
        commanded_opening: float | None = None,
    ) -> None:
        """Submit one observation. The first measurement blocks; later measurements are asynchronous."""
        if self._closed:
            return
        with self._lock:
            if self._latest_scene is None:
                block = True
            running = self._worker is not None and self._worker.is_alive()
        if not block and running:
            return
        packed = self._pack(obs, episode, timestamp, commanded_opening=commanded_opening)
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
