"""Geometry-first hybrid manipulation primitives.

Hand-owned schemas own the symbolic contract and contact geometry. Continuous execution is a
stable pose-error field inside waypoints whose clearance is checked explicitly against the fixture
and table model. Learning may adapt continuous offsets and reliability later; it does not invent
object names, seat names, or contact-critical geometry here.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.collision import (
    _G2F_CMD as _G2F_CMD,
)
from brain.symskill.collision import (
    _G2F_GAP as _G2F_GAP,
)
from brain.symskill.collision import (
    _PAD_CAL as _PAD_CAL,
)
from brain.symskill.collision import (
    BASE_Z as BASE_Z,
)
from brain.symskill.collision import (
    BORES_LOCAL as BORES_LOCAL,
)
from brain.symskill.collision import (
    CAMERA_CENTER_LOCAL as CAMERA_CENTER_LOCAL,
)
from brain.symskill.collision import (
    CAMERA_RADIUS_M as CAMERA_RADIUS_M,
)
from brain.symskill.collision import (
    CHANCE_COLLISION_EPS as CHANCE_COLLISION_EPS,
)
from brain.symskill.collision import (
    CLEARANCE_RISK_FREE_M as CLEARANCE_RISK_FREE_M,
)
from brain.symskill.collision import (
    CLEARANCE_RISK_SECONDS as CLEARANCE_RISK_SECONDS,
)
from brain.symskill.collision import (
    COMMANDED_PROGRESS_RESOLUTION_M as COMMANDED_PROGRESS_RESOLUTION_M,
)
from brain.symskill.collision import (
    COMMANDED_PROGRESS_RESOLUTION_RAD as COMMANDED_PROGRESS_RESOLUTION_RAD,
)
from brain.symskill.collision import (
    FIXTURE_BLOCK_MAX as FIXTURE_BLOCK_MAX,
)
from brain.symskill.collision import (
    FIXTURE_BLOCK_MIN as FIXTURE_BLOCK_MIN,
)
from brain.symskill.collision import (
    FIXTURE_SEATS_LOCAL as FIXTURE_SEATS_LOCAL,
)
from brain.symskill.collision import (
    FIXTURE_TOP_Z as FIXTURE_TOP_Z,
)
from brain.symskill.collision import (
    GRASP_CONTACT_COMPRESSION_M as GRASP_CONTACT_COMPRESSION_M,
)
from brain.symskill.collision import (
    GRIPPER_CENTER_LOCAL as GRIPPER_CENTER_LOCAL,
)
from brain.symskill.collision import (
    GRIPPER_RADIUS_M as GRIPPER_RADIUS_M,
)
from brain.symskill.collision import (
    JAW_HALF_SPAN_M as JAW_HALF_SPAN_M,
)
from brain.symskill.collision import (
    MIN_HORIZONTAL_CLEARANCE_M as MIN_HORIZONTAL_CLEARANCE_M,
)
from brain.symskill.collision import (
    PAD_HALF_WIDTH_Y as PAD_HALF_WIDTH_Y,
)
from brain.symskill.collision import (
    PAD_PINCH_Z as PAD_PINCH_Z,
)
from brain.symskill.collision import (
    PAD_RADIUS_M as PAD_RADIUS_M,
)
from brain.symskill.collision import (
    PARTS as PARTS,
)
from brain.symskill.collision import (
    PINCH_BEYOND_TCP as PINCH_BEYOND_TCP,
)
from brain.symskill.collision import (
    PINCH_POSE_ALLOWANCE_M as PINCH_POSE_ALLOWANCE_M,
)
from brain.symskill.collision import (
    POSE_MARGIN_M as POSE_MARGIN_M,
)
from brain.symskill.collision import (
    ROTATION_RATE_RAD_S as ROTATION_RATE_RAD_S,
)
from brain.symskill.collision import (
    SWEEP_STEP_M as SWEEP_STEP_M,
)
from brain.symskill.collision import (
    TABLE_CONTACT_SLOP_M as TABLE_CONTACT_SLOP_M,
)
from brain.symskill.collision import (
    TCP_Z as TCP_Z,
)
from brain.symskill.collision import (
    TRAY_SOLID_BOXES_LOCAL as TRAY_SOLID_BOXES_LOCAL,
)
from brain.symskill.collision import (
    UPRIGHT_TILT_RAD as UPRIGHT_TILT_RAD,
)
from brain.symskill.collision import (
    WRIST_SIDE_M as WRIST_SIDE_M,
)
from brain.symskill.collision import (
    MoveResult as MoveResult,
)
from brain.symskill.collision import (
    R_down_with_yaw as R_down_with_yaw,
)
from brain.symskill.collision import (
    SweptFixtureClearanceCall as SweptFixtureClearanceCall,
)
from brain.symskill.collision import (
    _chance_worker as _chance_worker,
)
from brain.symskill.collision import (
    _collider_broadphase as _collider_broadphase,
)
from brain.symskill.collision import (
    _gripper_joint_state as _gripper_joint_state,
)
from brain.symskill.collision import (
    _halton_normal_samples as _halton_normal_samples,
)
from brain.symskill.collision import (
    _parallel_chance_evaluations as _parallel_chance_evaluations,
)
from brain.symskill.collision import (
    _perceived_scene_query_model as _perceived_scene_query_model,
)
from brain.symskill.collision import (
    _persistent_chance_pool as _persistent_chance_pool,
)
from brain.symskill.collision import (
    _require_table_plane as _require_table_plane,
)
from brain.symskill.collision import (
    _segments_intersect as _segments_intersect,
)
from brain.symskill.collision import (
    _table_plane_mocap_pose as _table_plane_mocap_pose,
)
from brain.symskill.collision import (
    box_vertices as box_vertices,
)
from brain.symskill.collision import (
    chance_swept_fixture_clearance as chance_swept_fixture_clearance,
)
from brain.symskill.collision import (
    chance_tool_clearance as chance_tool_clearance,
)
from brain.symskill.collision import (
    choose_clear_yaw as choose_clear_yaw,
)
from brain.symskill.collision import (
    clearance_chance as clearance_chance,
)
from brain.symskill.collision import (
    clearance_pose_covariance as clearance_pose_covariance,
)
from brain.symskill.collision import (
    collision_margin_against_fixture as collision_margin_against_fixture,
)
from brain.symskill.collision import (
    combined_covariance as combined_covariance,
)
from brain.symskill.collision import (
    convex_collision_data as convex_collision_data,
)
from brain.symskill.collision import (
    convex_polygons_overlap as convex_polygons_overlap,
)
from brain.symskill.collision import (
    expected_tool_clearance as expected_tool_clearance,
)
from brain.symskill.collision import (
    fixture_colliders_local as fixture_colliders_local,
)
from brain.symskill.collision import (
    fixture_colliders_world as fixture_colliders_world,
)
from brain.symskill.collision import (
    fixture_pose_world as fixture_pose_world,
)
from brain.symskill.collision import (
    fixture_sdf as fixture_sdf,
)
from brain.symskill.collision import (
    fixture_sdf_batch as fixture_sdf_batch,
)
from brain.symskill.collision import (
    fixture_yaw as fixture_yaw,
)
from brain.symskill.collision import (
    g2f_cmd_for_gap as g2f_cmd_for_gap,
)
from brain.symskill.collision import (
    gap_for_g2f_cmd as gap_for_g2f_cmd,
)
from brain.symskill.collision import (
    hex_xy_sd as hex_xy_sd,
)
from brain.symskill.collision import (
    hex_xy_sd_batch as hex_xy_sd_batch,
)
from brain.symskill.collision import (
    importance_collision_probability as importance_collision_probability,
)
from brain.symskill.collision import (
    linearized_collision_probability as linearized_collision_probability,
)
from brain.symskill.collision import (
    mujoco_fixture_robot_penetration as mujoco_fixture_robot_penetration,
)
from brain.symskill.collision import (
    nearest_hex_yaw as nearest_hex_yaw,
)
from brain.symskill.collision import (
    normal_upper_tail as normal_upper_tail,
)
from brain.symskill.collision import (
    obb_xy_distance as obb_xy_distance,
)
from brain.symskill.collision import (
    pad_box_collision_data as pad_box_collision_data,
)
from brain.symskill.collision import (
    pad_centre_local as pad_centre_local,
)
from brain.symskill.collision import (
    pad_collision_boxes as pad_collision_boxes,
)
from brain.symskill.collision import (
    pad_contact_part_width as pad_contact_part_width,
)
from brain.symskill.collision import (
    part_hull_collision_data as part_hull_collision_data,
)
from brain.symskill.collision import (
    part_hull_points as part_hull_points,
)
from brain.symskill.collision import (
    pose_uncertainty_margin as pose_uncertainty_margin,
)
from brain.symskill.collision import (
    quotient_part_error as quotient_part_error,
)
from brain.symskill.collision import (
    quotient_rotation_distance as quotient_rotation_distance,
)
from brain.symskill.collision import (
    regular_hex_vertices as regular_hex_vertices,
)
from brain.symskill.collision import (
    rotation_angle_between as rotation_angle_between,
)
from brain.symskill.collision import (
    rz as rz,
)
from brain.symskill.collision import (
    sat_convex_clearance as sat_convex_clearance,
)
from brain.symskill.collision import (
    sd_box3 as sd_box3,
)
from brain.symskill.collision import (
    sd_box3_batch as sd_box3_batch,
)
from brain.symskill.collision import (
    sd_extruded_xy_shape as sd_extruded_xy_shape,
)
from brain.symskill.collision import (
    sd_extruded_xy_shape_batch as sd_extruded_xy_shape_batch,
)
from brain.symskill.collision import (
    seat_tool_yaw_for_measured_nut as seat_tool_yaw_for_measured_nut,
)
from brain.symskill.collision import (
    seat_world_pos as seat_world_pos,
)
from brain.symskill.collision import (
    signed_hex_yaw_delta as signed_hex_yaw_delta,
)
from brain.symskill.collision import (
    swept_fixture_clearance as swept_fixture_clearance,
)
from brain.symskill.collision import (
    symmetry_medoid_rotation as symmetry_medoid_rotation,
)
from brain.symskill.collision import (
    tool_clearance as tool_clearance,
)
from brain.symskill.collision import (
    tool_collision_spheres as tool_collision_spheres,
)
from brain.symskill.collision import (
    transform_convex_data as transform_convex_data,
)
from brain.symskill.collision import (
    warm_chance_workers as warm_chance_workers,
)
from brain.symskill.scene import object_poses, scene_cross_covariance


@dataclass(frozen=True)
class PrimitiveSchema:
    """Auditable hand-owned primitive contract."""

    name: str
    params: tuple[str, ...]
    pre: frozenset
    add: frozenset
    delete: frozenset
    contact_critical: bool
    symmetry_rad: float


SCHEMAS = {
    "pick_flat_nut": PrimitiveSchema(
        "pick_flat_nut",
        ("part",),
        frozenset({("GripperOpen",), ("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Holding", "part", "flat_nut")}),
        frozenset({("GripperOpen",), ("AtTable", "part")}),
        True,
        math.pi / 3.0,
    ),
    "grasp_reorient_edge_nut_direct": PrimitiveSchema(
        "grasp_reorient_edge_nut_direct",
        ("part", "seat"),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge"), ("FitsSeat", "part", "seat")}),
        frozenset({("Holding", "part", "flat_nut")}),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge"), ("AtTable", "part")}),
        True,
        math.pi / 3.0,
    ),
    "reorient_edge_nut_flat": PrimitiveSchema(
        "reorient_edge_nut_flat",
        ("part",),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge")}),
        frozenset({("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Posture", "part", "on_edge")}),
        True,
        math.pi,
    ),
    "seat_nut_pocket": PrimitiveSchema(
        "seat_nut_pocket",
        ("part", "seat"),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat"), ("FitsSeat", "part", "seat")}),
        frozenset({("GripperOpen",), ("InSeat", "part", "seat")}),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat")}),
        True,
        math.pi / 3.0,
    ),
}


def validate_schemas() -> None:
    for s in SCHEMAS.values():
        assert s.contact_critical, f"{s.name}: contact-critical primitive lacks explicit geometry flag"
        assert s.params and "part" in s.params, (
            f"{s.name}: schemas bind measured object ids, not invented atoms"
        )


from brain.symskill.bolt_skills import BoltSkillsMixin
from brain.symskill.nut_skills import NutSkillsMixin
from brain.symskill.washer_skills import WasherSkillsMixin


class HybridExecutor(NutSkillsMixin, BoltSkillsMixin, WasherSkillsMixin):
    """Execute hand-owned nut primitives through the existing rate-free servo adapter."""

    def __init__(self, sim, budget_s: float | None = None, goal_frames: dict | None = None):
        self.sim = sim
        self.budget_s = budget_s or sim.budget_s
        self.t0 = sim.time()
        self.events: list[dict] = []
        self.goal_frames: dict | None = dict(goal_frames) if goal_frames else None
        self._goal_perception_cache: dict | None = None
        self.use_dq_cbf_qp: bool = os.environ.get("RC_DQ_CBF_QP", "1") == "1"
        self.record_dq_demos: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None
        self.dq_diffeo_transit_field = None
        self.dq_diffeo_descent_field = None
        if os.environ.get("RC_DQ_DIFFEO_DS", "1") == "1":
            from pathlib import Path

            dt_sim = float(getattr(self.sim, "PERIOD", 0.05))
            diffeo_dir = Path(os.environ.get("RC_DQ_DIFFEO_DIR", "out/dq_diffeo_ds"))
            transit_path = Path(
                os.environ.get("RC_DQ_DIFFEO_TRANSIT_PATH", str(diffeo_dir / "transit_diffeo.pt"))
            )
            if not transit_path.is_file():
                transit_path = Path(
                    os.environ.get("RC_DQ_DIFFEO_PATH", str(diffeo_dir / "approach_transit_diffeo.pt"))
                )
            descent_path = Path(
                os.environ.get("RC_DQ_DIFFEO_DESCENT_PATH", str(diffeo_dir / "descent_diffeo.pt"))
            )
            if transit_path.is_file() or descent_path.is_file():
                from brain.control.dq_diffeo_ds import DiffeoSE3DS

                if transit_path.is_file():
                    self.dq_diffeo_transit_field = DiffeoSE3DS.load(
                        transit_path, map_location="cpu"
                    ).make_world_velocity_field(dt_step=dt_sim)
                if descent_path.is_file():
                    self.dq_diffeo_descent_field = DiffeoSE3DS.load(
                        descent_path, map_location="cpu"
                    ).make_world_velocity_field(dt_step=dt_sim)
                self.use_dq_cbf_qp = True
        self.grasp_yaw: float | None = None
        self.motion_observer = None
        self.grasp_tracking: dict[str, dict] = {}
        self.grasp_evidence: dict[str, dict] = {}
        self.verified_seats: dict[tuple[str, str], dict] = {}
        self.grasp_candidate_log: list[dict] | None = None
        self._last_wrist_servo: dict[str, dict] = {}

    @staticmethod
    def _candidate_geom_record(pinch_world: np.ndarray, R_tool: np.ndarray) -> dict:
        from scipy.spatial.transform import Rotation

        p = np.asarray(pinch_world, dtype=np.float64)
        R = np.asarray(R_tool, dtype=np.float64)
        cam_c = p + R @ CAMERA_CENTER_LOCAL
        tcp_p = p - R[:, 2] * PINCH_BEYOND_TCP
        return {
            "pinch_pos": [float(p[0]), float(p[1]), float(p[2])],
            "quat_xyzw": [float(v) for v in Rotation.from_matrix(R).as_quat()],
            "cam_center_z_m": float(cam_c[2]),
            "tcp_z_m": float(tcp_p[2]),
            "cam_minus_tcp_z_m": float(cam_c[2] - tcp_p[2]),
            "camera_table_side": bool(float(R[2, 1]) < -1e-4),
        }

    def out_of_time(self) -> bool:
        return self.sim.time() - self.t0 >= self.budget_s or self.sim.done()

    def _world_pos(self, T: np.ndarray) -> np.ndarray:
        p = T[:3, 3].copy()
        p[2] += BASE_Z
        return p

    def tcp_target_for_pinch(self, p_world: np.ndarray, R_tool: np.ndarray) -> np.ndarray:
        """gripperframe target for a desired 2F-140 pinch pose in tabletop world coordinates."""
        p_base = np.asarray(p_world, dtype=np.float64).copy()
        p_base[2] -= BASE_Z
        zax = R_tool[:, 2]
        T = np.eye(4)
        T[:3, :3] = R_tool @ rz(-math.pi / 2.0)
        T[:3, 3] = p_base - zax * PINCH_BEYOND_TCP
        return T

    def _scaled_pose_error(
        self, Tcur: np.ndarray, Ttgt: np.ndarray, max_lin: float, max_ang: float
    ) -> np.ndarray:
        e = ur_ik._pose_err(Tcur, Ttgt)
        dt = self.sim.PERIOD
        lp = float(np.linalg.norm(e[:3]))
        la = float(np.linalg.norm(e[3:]))
        s = min(1.0, max_lin * dt / max(lp, 1e-12), max_ang * dt / max(la, 1e-12))
        return e * s

    def part_pose_world(self, T: np.ndarray) -> np.ndarray:
        out = np.asarray(T, dtype=np.float64).copy()
        out[2, 3] += BASE_Z
        return out

    def tool_pose_world(self) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.current_tool_rotation()
        out[:3, 3] = self.pinch_pos_world()
        return out

    def tool_pose_for_q(self, q: np.ndarray) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.tool_rotation_for_q(q)
        out[:3, 3] = self.pinch_pos_for_q(q)
        return out

    def observed_scene_and_tool_pose(self) -> tuple[object, np.ndarray]:
        """Newest posterior and tool pose at that posterior's exposure, as one pair."""
        sim = getattr(self, "sim", None)
        state = getattr(sim, "observation_state", None)
        if state is not None:
            scene, q = state()
        else:
            scene, q = sim.scene(), sim.q()
        return scene, self.tool_pose_for_q(q)

    def observed_tool_pose_world(self) -> np.ndarray:
        """Tool pose at the exposure time of the newest camera posterior."""
        return self.observed_scene_and_tool_pose()[1]

    @staticmethod
    def _scene_stamp(scene) -> tuple:
        return tuple(sorted((str(k), float(v)) for k, v in scene.timestamps.items()))

    def _sim_time(self) -> float:
        sim = getattr(self, "sim", None)
        return float(sim.time()) if sim is not None and hasattr(sim, "time") else 0.0

    def _wait_for_observation_after(self, exposure_time: float) -> bool:
        sim = getattr(self, "sim", None)
        wait = getattr(sim, "wait_for_observation_after", None)
        return True if wait is None else bool(wait(exposure_time))

    @staticmethod
    def _scene_object(scene, part: str):
        return next((o for o in scene.objects if o.id == part), None)

    def _posterior_part_measurement(
        self, scene, part: str, mid: str, prediction: np.ndarray | None = None, prefer_hand: bool = False
    ):
        """Pose measurement selected from the object's full table/hand posterior.

        The scene mean is deliberately table-dominated before contact because a wrist-network held
        hypothesis can appear while the gripper is merely closed near a part. Once a verification
        lift starts, support "hand" modes become admissible; among them the rigid part-in-tool
        prediction is the temporal association measurement.
        """
        scene_parts = object_poses(scene)
        if part not in scene_parts:
            return None
        _mid, Tbase, cov = scene_parts[part]
        fallback = (self.part_pose_world(Tbase), cov, {"support": "mean", "weight": 1.0})
        if not prefer_hand:
            return fallback
        obj = self._scene_object(scene, part)
        modes = list(getattr(obj, "pose_modes", ()) or ()) if obj is not None else []
        candidates = [
            m for m in modes if m.get("support") == "hand" and not bool(m.get("tracked_prediction", False))
        ]
        if not candidates:
            # Oracle scenes have no table/hand decomposition; their object mean is the authoritative
            # dynamic measurement. Camera scenes do. There, accepting the table mean during a verified
            # lift would drag the rigid attachment back to the stale pre-grasp table pose. Occlusion is
            # absence of evidence, so keep the encoder-propagated attachment unchanged.
            return fallback if not modes else None

        def cost(mode) -> float:
            Tmode = self.part_pose_world(np.asarray(mode["pose"], dtype=np.float64))
            weight = max(float(mode.get("weight", 1e-12)), 1e-12)
            if prediction is None:
                return -2.0 * math.log(weight)
            _terr, rotvec, _rerr = quotient_part_error(Tmode, prediction, mid)
            err = np.r_[Tmode[:3, 3] - prediction[:3, 3], rotvec]
            C = np.asarray(mode.get("covariance", cov), dtype=np.float64)
            if C.shape != (6, 6) or not np.all(np.isfinite(C)):
                C = np.asarray(cov, dtype=np.float64)
            C = (C + C.T) / 2.0 + 1e-12 * np.eye(6)
            return float(err @ np.linalg.pinv(C) @ err - 2.0 * math.log(weight))

        mode = min(candidates, key=cost)
        Tmode = self.part_pose_world(np.asarray(mode["pose"], dtype=np.float64))
        mcov = np.asarray(mode.get("covariance", cov), dtype=np.float64)
        if mcov.shape != (6, 6) or not np.all(np.isfinite(mcov)):
            mcov = cov
        return Tmode, mcov, mode

    def capture_visible_table_reference(self, part: str):
        """Best table-supported part measurement while the gripper does not occlude it.

        The final pre-closure camera view is often already occluded by the open jaws. In that view
        the table fit can collapse to a zero-existence ghost while the wrist network reports a
        hand-following false positive. Grasp attachment therefore anchors to the newest confident
        table mode captured before the approach, then uses encoder FK at the descended pose.
        """
        try:
            scene = self.sim.scene()
            scene_parts = object_poses(scene)
        except (AttributeError, TypeError):
            scene = None
            scene_parts = self.scene_parts()
        if part not in scene_parts:
            return None
        mid, Tbase, cov = scene_parts[part]
        obj = self._scene_object(scene, part) if scene is not None else None
        modes = (
            [m for m in (getattr(obj, "pose_modes", ()) or ()) if m.get("support") == "table"]
            if obj is not None
            else []
        )
        if modes:
            mode = max(
                modes, key=lambda m: float(m.get("source_existence", 1.0)) * float(m.get("weight", 0.0))
            )
            Tmeasure = np.asarray(mode.get("pose", Tbase), dtype=np.float64)
            mcov = np.asarray(mode.get("covariance", cov), dtype=np.float64)
            if mcov.shape != (6, 6) or not np.all(np.isfinite(mcov)):
                mcov = cov
        else:
            mode = {"support": "mean", "weight": 1.0}
            Tmeasure = Tbase
            mcov = cov
        try:
            exposure_time = (
                float(self.sim.observation_time())
                if hasattr(self.sim, "observation_time")
                else self._sim_time()
            )
        except AttributeError:
            exposure_time = 0.0
        return {
            "mid": mid,
            "pose": self.part_pose_world(Tmeasure),
            "covariance": mcov,
            "mode": dict(mode),
            "exposure_time": exposure_time,
        }

    def start_grasp_tracking(self, part: str, reference: dict | None = None) -> bool:
        """Capture the measured part-in-tool transform before a verification lift."""
        scene, Ttool = self.observed_scene_and_tool_pose()
        scene_parts = object_poses(scene)
        stamp = self._scene_stamp(scene)
        start_time = (
            float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else self._sim_time()
        )
        if reference is not None:
            Tpart = np.asarray(reference["pose"], dtype=np.float64)
        elif part in scene_parts:
            Tpart = self.part_pose_world(scene_parts[part][1])
        else:
            self.grasp_tracking[part] = {
                "samples": [],
                "active": False,
                "stamp": stamp,
                "start_time": start_time,
            }
            return False
        Ttool_live = self.tool_pose_world() if hasattr(getattr(self, "sim", None), "q") else Ttool
        entry = {
            "rel": np.linalg.inv(Ttool) @ Tpart,
            "samples": [],
            "active": True,
            "stamp": stamp,
            "start_time": start_time,
            "attachment_rebased": False,
            "reference": reference,
        }
        ref_cov = reference.get("covariance") if isinstance(reference, dict) else None
        if ref_cov is not None and np.asarray(ref_cov).shape == (6, 6) and np.any(ref_cov):
            mid_ref = (
                scene_parts[part][0] if part in scene_parts else getattr(self, "_bound_classes", {}).get(part)
            )
            cov_1s = (
                self._detail_part_covariance_1sigma(np.asarray(ref_cov, dtype=np.float64), mid_ref)
                if getattr(getattr(self, "sim", None), "provider", None) is not None
                else np.asarray(ref_cov, dtype=np.float64)
            )
            att_cov = self._covariance_world_to_tool(cov_1s, Ttool_live) + np.diag(
                [0.002**2] * 3 + [math.radians(2.0) ** 2] * 3
            )
            att_cov = 0.5 * (att_cov + att_cov.T)
            vals_a, vecs_a = np.linalg.eigh(att_cov)
            entry["attachment_covariance"] = ((vecs_a * np.maximum(vals_a, 0.0)) @ vecs_a.T).tolist()
        self.grasp_tracking[part] = entry
        return True

    def update_grasp_tracking(self, part: str) -> None:
        tr = self.grasp_tracking.get(part)
        if tr is None or not tr.get("active"):
            return
        scene, Ttool = self.observed_scene_and_tool_pose()
        stamp = self._scene_stamp(scene)
        if stamp == tr.get("stamp"):
            return
        valid_after = max(float(tr.get("start_time", 0.0)), float(tr.get("motion_start_time", 0.0)))
        if float(self.sim.observation_time()) < valid_after - 1e-9:
            tr["stamp"] = stamp
            return
        scene_parts = object_poses(scene)
        if part not in scene_parts:
            tr["stamp"] = stamp
            return
        mid = scene_parts[part][0]
        pred = Ttool @ tr["rel"]
        prefer_hand = float(tr.get("motion_start_time", 0.0)) > 0.0
        measured = self._posterior_part_measurement(
            scene, part, mid, prediction=pred, prefer_hand=prefer_hand
        )
        if measured is None:
            tr["stamp"] = stamp
            return
        Tpart, measurement_cov, mode = measured
        Tpart = np.asarray(Tpart, dtype=np.float64).copy()
        if "pre_closure_rel" not in tr and isinstance(tr.get("rel"), np.ndarray):
            tr["pre_closure_rel"] = tr["rel"].copy()
        if (
            PARTS.get(mid, {}).get("kind") == "bolt"
            and mode.get("support") == "hand"
            and isinstance(tr.get("pre_closure_rel"), np.ndarray)
        ):
            # When the gripper pads occlude the hex head in the wrist view, the held-bolt network
            # resolves the 3D shaft line accurately (<2 deg) but can flip the discrete head/tip
            # sign by 180 deg. A bolt held inside closed parallel jaws cannot invert end-for-end,
            # so enforce physical continuity of +X against the multi-view pre-closure reference.
            pre_axis = (Ttool @ tr["pre_closure_rel"])[:3, 0]
            if float(np.dot(Tpart[:3, 0], pre_axis)) < 0.0:
                Tpart[:3, :3] = Tpart[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        ood_held_nut_ori = False
        part_kind_now = PARTS.get(mid, {}).get("kind")
        if (
            part_kind_now in ("nut", "bolt")
            and mode.get("support") == "hand"
            and isinstance(tr.get("pre_closure_rel"), np.ndarray)
        ):
            # Precision-weighted SO(3) fusion in tool frame between pad-constrained prior (free around
            # jaw-opening axis X, tight across pads Y/Z) and live HeldNet covariance; never modifies
            # measured world translation so a left-behind part cannot appear to co-move.
            from brain.perception.tracker import (
                _adjoint_rotate_cov,
                _apply_tangent,
                _fuse_se3_quotient,
                quotient_error,
            )

            pre_rel = tr["pre_closure_rel"]
            rel_meas = np.linalg.inv(Ttool) @ Tpart
            mcov_arr = (
                np.asarray(measurement_cov, dtype=np.float64) if measurement_cov is not None else np.zeros(0)
            )
            zero_rot_cov = (
                mcov_arr.shape == (6, 6) and np.all(np.isfinite(mcov_arr)) and not np.any(mcov_arr[3:, 3:])
            )
            if mcov_arr.shape == (6, 6) and np.all(np.isfinite(mcov_arr)):
                R_meas_tool = _adjoint_rotate_cov(Ttool[:3, :3].T, mcov_arr)
            else:
                R_meas_tool = np.diag([1.0] * 3 + [math.radians(15.0) ** 2] * 3)
            R_rot = np.zeros((6, 6), dtype=np.float64)
            R_rot[:3, :3] = np.eye(3, dtype=np.float64)
            R_rot[3:, 3:] = R_meas_tool[3:, 3:]
            P_pre = np.zeros((6, 6), dtype=np.float64)
            P_pre[:3, :3] = np.eye(3, dtype=np.float64)
            # Physical pad-contact prior in tool frame: tight ([4, 4, 6] deg) while the jaws hold
            # steady without slip, and widening smoothly with measured proprioceptive jaw-opening
            # slip so genuine in-hand rotation during reorientation is tracked cleanly.
            if (
                "pre_closure_gripper" not in tr
                and getattr(self, "sim", None) is not None
                and hasattr(self.sim, "gripper")
            ):
                tr["pre_closure_gripper"] = float(self.sim.gripper())
            da_slip = (
                abs(float(self.sim.gripper()) - float(tr["pre_closure_gripper"]))
                if (
                    "pre_closure_gripper" in tr
                    and getattr(self, "sim", None) is not None
                    and hasattr(self.sim, "gripper")
                )
                else 0.0
            )
            slip_rot_extra = min(math.radians(25.0), math.radians(20.0) * (da_slip / 0.03))
            P_pre[3:, 3:] = np.diag(
                [
                    math.hypot(math.radians(4.0), slip_rot_extra) ** 2,
                    math.hypot(math.radians(4.0), slip_rot_extra) ** 2,
                    math.hypot(math.radians(6.0), slip_rot_extra) ** 2,
                ]
            )
            T_pre_rot = rel_meas.copy()
            T_pre_rot[:3, :3] = pre_rel[:3, :3]
            post_rel, _, fused_ori = _fuse_se3_quotient(
                T_pre_rot, P_pre, rel_meas, R_rot, part_kind_now, max_mahalanobis2=16.0
            )
            if fused_ori:
                if zero_rot_cov:
                    Tpart[:3, :3] = Ttool[:3, :3] @ rel_meas[:3, :3]
                else:
                    e_meas = quotient_error(post_rel, rel_meas, part_kind_now)
                    Tpart[:3, :3] = Ttool[:3, :3] @ _apply_tangent(rel_meas, e_meas)[:3, :3]
                ood_held_nut_ori = bool(float(np.max(np.diag(R_meas_tool[3:, 3:]))) > math.radians(25.0) ** 2)
            else:
                Tpart[:3, :3] = Ttool[:3, :3] @ pre_rel[:3, :3]
                ood_held_nut_ori = True
        lifted_above_table = (
            hasattr(self, "table_z_at") and float(Tpart[2, 3]) > self.table_z_at(Tpart[:2, 3]) + 0.04
        )
        if (
            float(tr.get("motion_start_time", 0.0)) > 0.0
            and not bool(tr.get("attachment_rebased", False))
            and not ood_held_nut_ori
            and (mode.get("support") in {"hand", "mean"} or lifted_above_table)
        ):
            # Closure can rotate or seat the part within the pads. The pre-closure table pose is a
            # useful acquisition reference, but it is not the post-contact rigid attachment. The
            # first closed-grasp exposure once lift motion begins therefore rebases that attachment;
            # subsequent exposures remain independent co-motion evidence.
            tr["rel"] = np.linalg.inv(Ttool) @ Tpart
            tr["attachment_rebased"] = True
            tr["attachment_baseline_exposure_time"] = float(self.sim.observation_time())
            pred = Ttool @ tr["rel"]
        terr, rotvec, rerr = quotient_part_error(Tpart, pred, mid)
        center_err = Tpart[:3, 3] - pred[:3, 3]
        if PARTS.get(mid, {}).get("kind") == "bolt":
            # A bolt can be gripped at its hex head (+0.5*length along body +X) or along its shaft.
            # Evaluate center, head-point, and gripped pinch-point displacement so neither pendulum
            # pivot about the stationary gripped region nor orientation jitter masks co-motion.
            head_local = np.array([0.5 * float(PARTS[mid]["length"]), 0.0, 0.0], dtype=np.float64)
            head_err = (Tpart[:3, :3] @ head_local + Tpart[:3, 3]) - (pred[:3, :3] @ head_local + pred[:3, 3])
            cands_err = [center_err, head_err]
            if isinstance(tr.get("rel"), np.ndarray) and tr["rel"].shape == (4, 4):
                pinch_local = np.linalg.inv(tr["rel"])[:3, 3]
                pinch_err = (Tpart[:3, :3] @ pinch_local + Tpart[:3, 3]) - (
                    pred[:3, :3] @ pinch_local + pred[:3, 3]
                )
                cands_err.append(pinch_err)
            translation_vec = min(cands_err, key=lambda v: float(np.linalg.norm(v)))
            terr = float(np.linalg.norm(translation_vec))
        else:
            translation_vec = center_err
        tr["samples"].append(
            {
                "translation": translation_vec,
                "rotvec": rotvec,
                "terr": terr,
                "rerr": rerr,
                "attachment_baseline": bool(len(tr["samples"]) == 0 and tr.get("attachment_rebased", False)),
                "part_pose": Tpart.copy(),
                "tool_pose": Ttool.copy(),
                "measurement_covariance": np.asarray(measurement_cov).copy(),
                "mode_support": mode.get("support"),
                "mode_label": mode.get("label"),
                "mode_source": mode.get("source_id"),
                "ood_held_nut_ori": bool(ood_held_nut_ori),
                "exposure_time": float(self.sim.observation_time()),
            }
        )
        tr["stamp"] = stamp

    def collect_grasp_observations(
        self, part: str, minimum_samples: int = 1, after_time: float | None = None, max_exposures: int = 3
    ) -> bool:
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return False
        sim = getattr(self, "sim", None)

        def fresh_count() -> int:
            if after_time is None:
                return len(tr.get("samples", []))
            return sum(
                x.get("exposure_time", float("inf")) >= float(after_time)
                for x in tr.get("samples", [])
                if isinstance(x, dict)
            )

        if sim is None or not hasattr(sim, "wait_for_observation_after"):
            return fresh_count() >= minimum_samples
        exposures = 0
        while fresh_count() < minimum_samples and not self.out_of_time():
            self.update_grasp_tracking(part)
            if fresh_count() >= minimum_samples:
                return True
            if exposures >= max_exposures:
                return False
            newest = float(sim.observation_time())
            if not self._wait_for_observation_after(newest + 1e-9):
                return False
            exposures += 1
        self.update_grasp_tracking(part)
        return fresh_count() >= minimum_samples

    def table_plane_world(self) -> tuple[np.ndarray, float]:
        """Measured tabletop plane (normal, offset) in tabletop world coordinates (n.p + d = 0)."""
        sim = getattr(self, "sim", None)
        if sim is None or not hasattr(sim, "scene"):
            raise RuntimeError("table_plane_world requires sim.scene() with an estimated table plane")
        table = getattr(sim.scene(), "table", None)
        if table is None:
            raise RuntimeError("table_plane_world: scene has no estimated table plane")
        n = np.asarray(table.normal, dtype=np.float64)
        norm = float(np.linalg.norm(n))
        if norm <= 1e-9 or abs(float(n[2])) <= 1e-6:
            raise ValueError(f"degenerate scene table plane normal: {n}")
        n = n / norm
        d_base = float(table.offset) / norm
        if n[2] < 0.0:
            n = -n
            d_base = -d_base
        return n, float(d_base - n[2] * BASE_Z)

    def table_z_at(self, xy) -> float:
        """Measured tabletop world Z at horizontal point xy."""
        n, d = self.table_plane_world()
        xy = np.asarray(xy, dtype=np.float64)
        return float(-(n[0] * xy[0] + n[1] * xy[1] + d) / n[2])

    def support_separation_m(self, part: str) -> float:
        """Observed clearance of the lowest hull point above the highest possible fixture support."""
        poses = self.scene_parts()
        Tw = self.tracked_part_pose_world(part)
        mid = None
        if part in poses:
            mid, T, _cov = poses[part]
            if Tw is None:
                Tw = self.part_pose_world(T)
        else:
            mid = getattr(self, "_bound_classes", {}).get(part)
        if Tw is None or mid is None or mid not in PARTS:
            return float("nan")
        pts = part_hull_points(mid) @ Tw[:3, :3].T + Tw[:3, 3]
        fixture_z = float(fixture_pose_world(poses)[2, 3]) if "fixture" in poses else 0.0
        return float(np.min(pts[:, 2])) - (fixture_z + FIXTURE_TOP_Z)

    def measure_part_in_wrist(
        self,
        part_class: str,
        T_prior_world: np.ndarray,
        *,
        support_plane: tuple[np.ndarray, float] | None = None,
    ) -> dict:
        """Fit CAD directly on the wrist image anchored to the support plane (cancels side-cam error)."""
        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        wmode = (getattr(perc, "_last_modes", None) or {}).get("wrist") if perc is not None else None
        if perc is None or wmode is None or part_class not in getattr(perc.objects, "cad", {}):
            return {"visible": False, "reason": "no wrist mode"}
        import cv2
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        from brain.perception.contours import peaks, support_points
        from brain.perception.held_keypoint_observations import SURFACES
        from brain.perception.online_calibration import project_points

        verts, pspec = perc.objects.cad[part_class]
        T_prior = np.asarray(T_prior_world, dtype=np.float64).copy()
        n_hat, d_plane = support_plane if support_plane is not None else self.table_plane_world()
        n_hat = np.asarray(n_hat, dtype=np.float64)
        n_hat /= max(float(np.linalg.norm(n_hat)), 1e-9)
        h_plane = -float(d_plane)
        uv0, front0 = project_points(T_prior[None, :3, 3], wmode.T, wmode.K)
        H_m, W_m = wmode.grad.shape[1:]
        if not front0[0] or not (16.0 <= uv0[0, 0] < W_m - 16.0 and 16.0 <= uv0[0, 1] < H_m - 16.0):
            return {"visible": False, "reason": "outside wrist fov"}
        assign_idx = None
        if len(wmode.uv):
            ds = np.linalg.norm(wmode.uv - uv0[0], axis=1)
            j_min = int(np.argmin(ds))
            if float(ds[j_min]) <= 75.0:
                assign_idx = j_min

        # Strictly mask edge peaks to the wrist part-surface ROI so tabletop wood-grain/shadows never drag yaw.
        hmaps = getattr(perc, "_last_held_maps", None)
        part_roi_full, part_mean_in = None, 0.0
        if hmaps is not None and getattr(hmaps, "surface", None) is not None:
            psurf = hmaps.surface[SURFACES.index("part")].astype(np.float32)
            uv_h, fr_h = project_points(verts @ T_prior[:3, :3].T + T_prior[:3, 3], wmode.T, wmode.K)
            if np.any(fr_h):
                m_full = np.zeros((H_m, W_m), dtype=np.uint8)
                cv2.fillConvexPoly(
                    m_full, cv2.convexHull(np.rint(np.clip(uv_h[fr_h], -1e5, 1e5)).astype(np.int32)), 1
                )
                m_low = (
                    cv2.resize(m_full, (psurf.shape[1], psurf.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                )
                m_dil = cv2.dilate(m_low.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                if np.any(m_dil):
                    part_mean_in = float(np.max(psurf[m_dil]))
            roi_low = cv2.dilate((psurf > 0.18).astype(np.uint8), np.ones((5, 5), np.uint8))
            part_roi_full = cv2.resize(roi_low, (W_m, H_m), interpolation=cv2.INTER_NEAREST) > 0
        if assign_idx is None and part_mean_in < 0.25:
            return {"visible": False, "reason": "part not visible in wrist"}

        ref_v = np.array([1.0, 0.0, 0.0]) if abs(float(n_hat[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = ref_v - float(np.dot(ref_v, n_hat)) * n_hat
        t1 /= max(float(np.linalg.norm(t1)), 1e-9)
        t2 = np.cross(n_hat, t1)
        radius = int(perc.objects.sensor["radius"])
        T = T_prior.copy()
        if pspec.get("kind") == "nut" and abs(float(np.dot(T[:3, 2], n_hat))) >= 0.5:
            # Flat-posture tabletop nuts rest with ±Z normal to the support plane; project off any
            # occluded side-camera tilt noise before solving support height.
            s_z = 1.0 if float(np.dot(T[:3, 2], n_hat)) >= 0.0 else -1.0
            R_align, _ = Rotation.align_vectors([n_hat], [s_z * T[:3, 2]])
            T[:3, :3] = R_align.as_matrix() @ T[:3, :3]
        elif pspec.get("kind") == "bolt":
            # A resting bolt whose CoM height is below standing height physically lies on the
            # tabletop; project off stale vertical orientation before computing support height.
            z_ab_b = float(np.dot(n_hat, T[:3, 3])) - h_plane
            L_b = float(pspec.get("length", 0.0))
            hh_b = float(pspec.get("head_height", 0.0))
            ax_b = T[:3, 0] / max(float(np.linalg.norm(T[:3, 0])), 1e-9)
            s_nb = float(np.dot(ax_b, n_hat))
            if z_ab_b < 0.65 * 0.5 * (L_b + hh_b) and abs(s_nb) > 0.7:
                ax_f = ax_b - s_nb * n_hat
                if float(np.linalg.norm(ax_f)) > 1e-3:
                    ax_f = ax_f / float(np.linalg.norm(ax_f))
                    R_align_b, _ = Rotation.align_vectors([ax_f], [ax_b])
                    T[:3, :3] = R_align_b.as_matrix() @ T[:3, :3]
        T[:3, 3] += (
            h_plane - float(np.dot(n_hat, T[:3, 3])) - float(np.min((verts @ T[:3, :3].T) @ n_hat))
        ) * n_hat
        n_edges = 0
        cov3 = np.diag([0.008**2, 0.008**2, math.radians(10.0) ** 2])
        for _ in range(5):
            sup = support_points(verts, np.linalg.solve(wmode.T, T), wmode.K)
            if sup is None:
                break
            local, uv, n_uv = sup
            pad_px = float(radius + 1)
            w_vis = np.where(
                (uv[:, 0] >= pad_px)
                & (uv[:, 0] < W_m - pad_px)
                & (uv[:, 1] >= pad_px)
                & (uv[:, 1] < H_m - pad_px),
                1.0,
                0.0,
            )
            ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, W_m - 1)
            iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, H_m - 1)
            if wmode.occluder is not None and len(uv):
                z_s = (((local @ T[:3, :3].T + T[:3, 3]) - wmode.T[:3, 3]) @ wmode.T[:3, :3])[:, 2]
                d_occ = wmode.occluder[iy, ix]
                w_vis *= np.where((d_occ <= 0.0) | (z_s <= d_occ + 0.008), 1.0, 0.0)
            if part_roi_full is not None and len(uv):
                w_vis *= np.where(part_roi_full[iy, ix], 1.0, 0.0)
            obs_c, score = peaks(wmode.grad, uv, n_uv, radius)
            score = score * w_vis
            keep = score > 0.05
            local_k, n_k, obs_k, sc_k = local[keep], n_uv[keep], obs_c[keep], score[keep]
            n_edges = len(local_k)

            def pose_of(u, _T=T):
                P = _T.copy()
                P[:3, :3] = Rotation.from_rotvec(float(u[2]) * n_hat).as_matrix() @ _T[:3, :3]
                P[:3, 3] = _T[:3, 3] + float(u[0]) * t1 + float(u[1]) * t2
                P[:3, 3] += (
                    h_plane - float(np.dot(n_hat, P[:3, 3])) - float(np.min((verts @ P[:3, :3].T) @ n_hat))
                ) * n_hat
                return P

            def res(u, _n_edges=n_edges, _local_k=local_k, _obs_k=obs_k, _n_k=n_k, _sc_k=sc_k):
                P = pose_of(u)
                outs = [u / np.array([0.04, 0.04, 0.15])]
                if assign_idx is not None:
                    uv_c, fr_c = project_points(P[None, :3, 3], wmode.T, wmode.K)
                    outs.append(
                        np.where(
                            fr_c[0], (uv_c[0] - wmode.uv[assign_idx]) / 3.0, np.zeros(2, dtype=np.float64)
                        )
                    )
                    if pspec["kind"] == "bolt":
                        dist = np.array(
                            [pspec["length"] / 2.0, -(pspec["length"] + pspec["head_height"]) / 2.0]
                        )
                        uv_e, fr_e = project_points(
                            (dist[:, None] * np.eye(3)[0]) @ P[:3, :3].T + P[:3, 3], wmode.T, wmode.K
                        )
                        outs.append(
                            np.where(
                                fr_e[:, None],
                                (uv_e - wmode.endpoints[assign_idx]) / 4.0,
                                np.zeros((2, 2), dtype=np.float64),
                            ).ravel()
                        )
                if _n_edges >= 6:
                    uv_p, fr_p = project_points(_local_k @ P[:3, :3].T + P[:3, 3], wmode.T, wmode.K)
                    outs.append(np.where(fr_p, ((uv_p - _obs_k) * _n_k).sum(1) * np.sqrt(_sc_k) / 1.5, 0.0))
                return np.concatenate(outs)

            sol = least_squares(res, np.zeros(3), loss="soft_l1", f_scale=2.0, max_nfev=15)
            T = pose_of(sol.x)
            try:
                cov3 = np.linalg.pinv(sol.jac.T @ sol.jac)
            except np.linalg.LinAlgError:
                pass
            if float(np.linalg.norm(sol.x[:2])) < 4e-4 and abs(float(sol.x[2])) < 4e-3:
                break

        if float(np.linalg.norm(T[:2, 3] - T_prior[:2, 3])) > 0.045:
            return {"visible": False, "reason": "wrist fit diverged"}
        _scene, T_tool_exp = self.observed_scene_and_tool_pose()
        return {
            "visible": True,
            "T_world": T,
            "T_rel": np.linalg.inv(T_tool_exp) @ T,
            "sigma_xy": math.sqrt(max(float(cov3[0, 0] + cov3[1, 1]), 1e-8)),
            "sigma_yaw": math.sqrt(max(float(cov3[2, 2]), 1e-8)),
            "n_edges": n_edges,
            "exposure_time": float(self.sim.observation_time())
            if hasattr(self.sim, "observation_time")
            else self._sim_time(),
        }

    def servo_descent_to_grasp(
        self,
        part: str,
        mid: str,
        T_init_world: np.ndarray,
        target_fn,
        preopen_cmd: float,
        *,
        rel_cov=None,
        pos_tol: float = 0.002,
        ori_tol: float = 0.05,
        pad_table_compliance_m: float = 0.0,
        bias_xy: np.ndarray | None = None,
    ) -> tuple[MoveResult, dict]:
        """Closed-loop wrist visual servoing descent to closure with uncertainty-modulated speed."""
        T_est = np.asarray(T_init_world, dtype=np.float64).copy()
        bias = (
            np.zeros(2, dtype=np.float64)
            if bias_xy is None
            else np.asarray(bias_xy, dtype=np.float64).reshape(2)
        )
        T_biased = T_est.copy()
        T_biased[:2, 3] += bias
        p_tgt, R_tgt = target_fn(T_biased)
        if getattr(getattr(self, "sim", None), "provider", None) is None:
            r = self.move_pinch_checked(
                p_tgt,
                R_tgt,
                preopen_cmd,
                pos_tol,
                ori_tol,
                0.12,
                uncertainty_cov=rel_cov,
                fresh_observation=True,
                pad_table_compliance_m=pad_table_compliance_m,
            )
            return r, {"servoed": False, "T_final_world": T_est, "updates": 0, "paused_ticks": 0}

        poses0 = self.scene_parts()
        fx, fyaw = self.fixture_state(poses0)
        fpose = fixture_pose_world(poses0) if "fixture" in poses0 else None
        tplane = self.table_plane_world()
        gap = gap_for_g2f_cmd(float(preopen_cmd))
        ch0 = chance_swept_fixture_clearance(
            self.pinch_pos_world(),
            self.current_tool_rotation(),
            p_tgt,
            R_tgt,
            fx,
            fyaw,
            gap,
            covariance=rel_cov,
            fixture_pose=fpose,
            table_plane=tplane,
            pad_table_compliance_m=pad_table_compliance_m,
        )
        if not ch0["feasible"]:
            self.events.append(
                {
                    "primitive": "swept_clearance",
                    "failure": "swept-path collision chance exceeds tolerance",
                    "collision_probability": ch0["probability"],
                    "target": np.asarray(p_tgt).tolist(),
                }
            )
            return MoveResult(False, float("inf"), float("inf"), "swept collision chance violation"), {
                "servoed": True,
                "T_final_world": T_est,
                "updates": 0,
                "paused_ticks": 0,
            }

        self._ensure_descent_branch(
            self.pinch_pos_world(),
            p_tgt,
            R_tgt,
            preopen_cmd,
            fpose,
            tplane,
            pad_table_compliance_m=pad_table_compliance_m,
        )

        last_chance_p = np.asarray(p_tgt, dtype=np.float64).copy()
        last_obs_t, sigma_xy, sigma_yaw = -1.0, 0.004, 0.05
        updates = paused_ticks = consec_unseen = stall_steps = 0
        T_final_rel, prev_err, start_t = None, float("inf"), self._sim_time()
        last_res = MoveResult(False, 1e9, 1e9, "progress stall")
        while not self.out_of_time() and self._sim_time() - start_t <= 16.0:
            obs_t = (
                float(self.sim.observation_time())
                if hasattr(self.sim, "observation_time")
                else self._sim_time()
            )
            if obs_t > last_obs_t + 1e-9:
                last_obs_t = obs_t
                wres = self.measure_part_in_wrist(mid, T_est, support_plane=tplane)
                if wres.get("visible") and float(wres.get("sigma_xy", 1.0)) <= 0.025:
                    consec_unseen = 0
                    T_cand = wres["T_world"]
                    T_cb = T_cand.copy()
                    T_cb[:2, 3] += bias
                    p_cand, R_cand = target_fn(T_cb)
                    cur_p_now, cur_R_now = self.pinch_pos_world(), self.current_tool_rotation()
                    cl_u, _ = swept_fixture_clearance(
                        cur_p_now,
                        cur_R_now,
                        p_cand,
                        R_cand,
                        fx,
                        fyaw,
                        gap,
                        fixture_pose=fpose,
                        table_plane=tplane,
                        pad_table_compliance_m=pad_table_compliance_m,
                    )
                    feasible_u = cl_u >= -0.0002
                    if feasible_u and float(np.linalg.norm(p_cand - last_chance_p)) > 0.004:
                        ch_u = chance_swept_fixture_clearance(
                            cur_p_now,
                            cur_R_now,
                            p_cand,
                            R_cand,
                            fx,
                            fyaw,
                            gap,
                            covariance=rel_cov,
                            fixture_pose=fpose,
                            table_plane=tplane,
                            pad_table_compliance_m=pad_table_compliance_m,
                        )
                        feasible_u = bool(ch_u["feasible"])
                        if feasible_u:
                            last_chance_p = np.asarray(p_cand, dtype=np.float64).copy()
                    if feasible_u:
                        T_est, p_tgt, R_tgt, T_final_rel = T_cand, p_cand, R_cand, wres["T_rel"]
                        sigma_xy, sigma_yaw = float(wres["sigma_xy"]), float(wres["sigma_yaw"])
                        prev_err, stall_steps = float("inf"), 0
                        updates += 1
                else:
                    consec_unseen += 1
                    if consec_unseen <= 2 and updates > 0:
                        paused_ticks += 1
                        self.hold_gripper(preopen_cmd, self.sim.PERIOD)
                        continue
            qcur = self.sim.q()
            Tcur, Ttgt = ur_ik.fk_tcp(qcur), self.tcp_target_for_pinch(p_tgt, R_tgt)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            last_res = MoveResult(False, pe, oe, "progress stall")
            if pe <= pos_tol and oe <= ori_tol:
                last_res = MoveResult(True, pe, oe)
                break
            err_comb = pe + 0.05 * oe
            stall_steps = (stall_steps + 1) if err_comb >= prev_err - 1e-4 else 0
            if stall_steps >= 25:
                if pe <= pos_tol + 0.002 and oe <= ori_tol + 0.03:
                    last_res = MoveResult(True, pe, oe)
                break
            if stall_steps == 0:
                prev_err = err_comb
            max_lin = float(np.clip(0.13 / (1.0 + (sigma_xy / 0.005) ** 2), 0.03, 0.13))
            max_ang = float(np.clip(1.6 / (1.0 + (sigma_yaw / 0.10) ** 2), 0.4, 1.6))
            J = ur_ik.jacobian_tcp(qcur)
            dq = J.T @ np.linalg.solve(
                J @ J.T + 0.01**2 * np.eye(6), self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang)
            )
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                last_res = MoveResult(False, pe, oe, "robot limits veto")
                break
            qnext = qcur + step
            cl, witness = swept_fixture_clearance(
                self.pinch_pos_for_q(qcur),
                self.tool_rotation_for_q(qcur),
                self.pinch_pos_for_q(qnext),
                self.tool_rotation_for_q(qnext),
                fx,
                fyaw,
                gap_for_g2f_cmd(float(self.sim.gripper())),
                gap1_m=gap,
                fixture_pose=fpose,
                table_plane=tplane,
                pad_table_compliance_m=pad_table_compliance_m,
            )
            if cl < -0.0002:
                self.events.append(
                    {
                        "primitive": "swept_clearance",
                        "failure": "candidate joint path intersects fixture or table",
                        "clearance": cl,
                        "witness": witness,
                    }
                )
                last_res = MoveResult(False, pe, oe, "candidate path collision")
                break
            self.sim._send(qnext - self.sim.target(), preopen_cmd)
            if self.motion_observer is not None:
                self.motion_observer()

        w_final = self.measure_part_in_wrist(mid, T_est, support_plane=tplane)
        if w_final.get("visible"):
            T_est, T_final_rel = w_final["T_world"], w_final["T_rel"]
            sigma_xy, sigma_yaw = float(w_final["sigma_xy"]), float(w_final["sigma_yaw"])
        p_ideal, _ = target_fn(T_est)
        info = {
            "servoed": True,
            "T_final_world": T_est,
            "T_final_rel": T_final_rel,
            "p_target": np.asarray(p_tgt, dtype=np.float64),
            "R_target": np.asarray(R_tgt, dtype=np.float64),
            "sigma_xy": sigma_xy,
            "sigma_yaw": sigma_yaw,
            "updates": updates,
            "paused_ticks": paused_ticks,
            "closure_offset_xy": (
                np.asarray(p_ideal, dtype=np.float64)[:2] - self.pinch_pos_world()[:2]
            ).tolist(),
        }
        self._last_wrist_servo[part] = info
        return last_res, info

    def verify_grasp_checkpoint(
        self, part: str, mid: str, cad_width_m: float, close_cmd: float, rel_est: np.ndarray
    ) -> dict:
        """Checkpoint 1: stall-gap likelihood (measured - commanded vs CAD width) + wrist visual presence."""
        from scipy.special import expit

        from brain.perception.tracker_model import (
            load_tracker_model,
            opening_to_aperture_m,
            stall_gap_llr,
            wrist_presence_features,
            wrist_visual_presence_llr,
        )

        model = load_tracker_model()
        spec = PARTS.get(mid, {})
        dims = [float(spec[k]) for k in ("across_flats", "thickness", "diameter") if k in spec]
        meas_open = float(self.sim.gripper()) if hasattr(self.sim, "gripper") else float(close_cmd)
        llr_stall, stall_m = stall_gap_llr(
            meas_open, close_cmd, float(cad_width_m), min(dims) if dims else float(cad_width_m), model
        )
        llr_wrist, p_wrist = 0.0, 0.5
        perc = getattr(getattr(getattr(self, "sim", None), "provider", None), "perception", None)
        if perc is not None and mid in getattr(perc.objects, "cad", {}):
            wmode = (getattr(perc, "_last_modes", None) or {}).get("wrist")
            hmaps = getattr(perc, "_last_held_maps", None)
            ref_v = getattr(perc, "_last_reference", None)
            hs = (getattr(perc, "_last_hands", None) or {}).get(ref_v) if ref_v is not None else None
            if wmode is not None and hmaps is not None and hs is not None:
                H_t = np.asarray(hs["H"], dtype=np.float64)
                pad_c_h = np.linalg.solve(H_t, np.r_[np.asarray(hs["pad_centre"], dtype=np.float64), 1.0])[:3]
                T_h = np.linalg.solve(H_t, self.tool_pose_world() @ np.asarray(rel_est, dtype=np.float64))
                feats = wrist_presence_features(
                    perc.objects.cad[mid][0],
                    T_h,
                    H_t,
                    wmode,
                    hmaps,
                    pad_c_h,
                    np.asarray(hs["pad_size"], dtype=np.float64),
                    opening_to_aperture_m(meas_open, model),
                )
                p_wrist, llr_wrist = wrist_visual_presence_llr(feats, model)
        p_held = float(expit(np.clip(float(llr_stall + llr_wrist), -20.0, 20.0)))
        return {
            "ok": bool((llr_stall > -2.0 or (p_wrist >= 0.99 and stall_m > 0.0004)) and p_held >= 0.5),
            "p_held": p_held,
            "llr_stall": float(llr_stall),
            "llr_wrist": float(llr_wrist),
            "p_wrist": float(p_wrist),
            "stall_gap_mm": round(stall_m * 1e3, 2),
            "measured_opening": meas_open,
            "commanded_opening": float(close_cmd),
            "cad_width_m": float(cad_width_m),
        }

    def best_tray_release_pose(
        self,
        part: str,
        mid: str,
        close_cmd: float,
        fx: np.ndarray,
        fyaw: float,
        fpose: np.ndarray | None,
        tplane: tuple[np.ndarray, float],
        *,
        part_height_m: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Select a gentle, zero-bounce, maximum-clearance `(p_hi, p_lo, R_place, release_cmd)` inside the tray.

        Evaluates candidate `(x_local_offset, yaw, pitch_away_from_wall)` poses directly against
        `swept_fixture_clearance` (same clearance-optimization paradigm as grasp selection),
        placing the part ~8 mm above the tray floor without colliding with the tall back wall.
        """
        from scipy.spatial.transform import Rotation

        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        tray = FIXTURE_SEATS_LOCAL["tray"]
        tray_top = seat_world_pos(fx, fyaw, "tray", fixture_pose=fpose)
        tray_floor = tray_top - n_hat * (float(tray["top_z"]) - float(tray["floor_z"]))
        R_cur = self.current_tool_rotation()
        cur_yaw = math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0]))
        g_plan = (
            max(float(close_cmd), float(self.sim.gripper()))
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "gripper")
            else float(close_cmd)
        )
        gap = gap_for_g2f_cmd(g_plan)

        # Fixture local -X points away from the tall back wall toward the low outer tray lip;
        # tilting the tool +Z slightly toward +X_local leans the gripper body over the open lip.
        fR = fpose[:3, :3] if fpose is not None else Rotation.from_euler("z", fyaw).as_matrix()
        f_origin = (
            fpose[:3, 3]
            if fpose is not None
            else tray_floor - fR @ np.array([float(tray["xy"][0]), float(tray["xy"][1]), float(tray["floor_z"])])
        )
        wall_away_axis = fR @ np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        tilt_axis = fR @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

        # Tray interior cavity bounds from TRAY_SOLID_BOXES_LOCAL with a 10 mm outer-lip margin
        # so released washers/bolts stay squarely inside the cavity and never bounce over the low rim.
        rim_margin = 0.005
        cav_x_min = -0.121 + 0.010
        cav_x_max = -0.026 - rim_margin
        cav_y_min = -0.111 + rim_margin
        cav_y_max = 0.111 - rim_margin

        measured = getattr(self, "grasp_tracking", {}).get(part, {}).get("rel")
        if measured is None:
            measured = getattr(self, "grasp_evidence", {}).get(part, {}).get("rel")
        part_rel = (
            (np.asarray(measured, dtype=np.float64)[:3, :3], np.asarray(measured, dtype=np.float64)[:3, 3])
            if measured is not None
            else None
        )

        # Subsample the part CAD hull (plus its 6 axis extrema) for exact tray-cavity containment,
        # and compute its longest principal axis so any elongated part gets exact long-axis yaws.
        raw_hull = part_hull_points(mid) if mid in PARTS else None
        hull_pts: np.ndarray | None = None
        long_axis_local: np.ndarray | None = None
        long_half_len = 0.0
        yaws: list[float] = [fyaw + k * (0.25 * math.pi) for k in range(8)]
        if raw_hull is not None and len(raw_hull) > 0:
            step = max(1, len(raw_hull) // 64)
            ext_idx = [
                int(np.argmin(raw_hull[:, 0])),
                int(np.argmax(raw_hull[:, 0])),
                int(np.argmin(raw_hull[:, 1])),
                int(np.argmax(raw_hull[:, 1])),
                int(np.argmin(raw_hull[:, 2])),
                int(np.argmax(raw_hull[:, 2])),
            ]
            hull_pts = np.vstack([raw_hull[::step], raw_hull[ext_idx]])
            centered = hull_pts - hull_pts.mean(axis=0, keepdims=True)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vh[0]
            long_half_len = 0.5 * float(proj.max() - proj.min())
            if long_half_len > 0.025:
                long_axis_local = vh[0].astype(np.float64)
            if part_rel is not None:
                v_hand = part_rel[0] @ vh[0]
                if math.hypot(float(v_hand[0]), float(v_hand[1])) > 0.25:
                    alpha = math.atan2(float(v_hand[1]), float(v_hand[0]))
                    yaws = [fyaw + 0.5 * math.pi + alpha, fyaw - 0.5 * math.pi + alpha, *yaws]

        # Build all candidates and sort by exact upper-bound score (branch-and-bound):
        # guarantees the exact same global optimum while evaluating only a handful of
        # clearance checks instead of all candidates.
        # Release only wide enough to clear the held part (+25 mm, min 45 mm) inside the
        # 95 mm tray cavity; full open (1.0) happens after retracting clear to p_transit.
        open_gap = min(gap_for_g2f_cmd(1.0), max(gap + 0.025, 0.045))
        release_cmd = float(np.clip(g2f_cmd_for_gap(open_gap), 0.0, 1.0))
        poses_cov = self.scene_parts()
        fixture_cov = poses_cov.get("fixture", (None, None, None))[2]
        hold_cov = (
            self.relative_fixture_covariance(part, poses_cov)
            if part in poses_cov
            else fixture_cov
        )
        # Detect other believed parts already resting inside the tray cavity (with their half-length)
        # so multi-part tray placements separate by actual CAD extent along the 222 mm tray Y-axis.
        occupied_tray: list[tuple[float, float]] = []
        for other_name, (other_mid, other_T, _other_cov) in poses_cov.items():
            if other_name in (part, "fixture") or other_T is None:
                continue
            other_Tw = self.part_pose_world(other_T)
            loc = fR.T @ (other_Tw[:3, 3] - f_origin)
            if -0.130 <= float(loc[0]) <= -0.020 and -0.115 <= float(loc[1]) <= 0.115 and float(loc[2]) <= 0.080:
                o_spec = PARTS.get(other_mid, {})
                o_half = 0.5 * float(o_spec.get("length", o_spec.get("outer_diameter", o_spec.get("across_flats", 0.04))))
                occupied_tray.append((float(loc[1]), o_half))
        y_shifts = (-0.068, 0.0, 0.068) if occupied_tray else (0.0,)
        tray_y0 = float(tray["xy"][1])

        candidates: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]] = []
        tilt_specs: list[tuple[float, np.ndarray]] = [
            (0.0, tilt_axis),
            (-15.0, tilt_axis),
            (-25.0, tilt_axis),
        ]
        if long_axis_local is not None:
            # Tilting around wall_away_axis (fixture -X) leans an upright elongated part along the
            # long 222 mm tray Y-axis so it topples deterministically inside the cavity, never over the X lip.
            tilt_specs.extend([(25.0, wall_away_axis), (-25.0, wall_away_axis)])
        for pitch_deg, rot_axis in tilt_specs:
            # -pitch around fixture +Y rotates +Z_local (gripper body) toward -X_local (over the
            # open outer tray lip), leaning the gripper body away from the 125 mm tall back wall.
            R_tilt = Rotation.from_rotvec(math.radians(pitch_deg) * rot_axis).as_matrix()
            for yv in yaws:
                R_cand = R_tilt @ R_down_with_yaw(yv)
                part_off = self.grasp_part_offset_world(part, R_cand)
                dyaw = abs((yv - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                R_part = (R_cand @ part_rel[0]) if part_rel is not None else None
                # Exact lowest vertex of the held CAD hull along n_hat (accounts for hex corners
                # and any in-hand tilt so descent never stalls prematurely on the tray floor).
                if hull_pts is not None and R_part is not None:
                    bottom_offset = max(
                        0.5 * float(part_height_m),
                        -float(np.min((hull_pts @ R_part.T) @ n_hat)),
                    )
                else:
                    bottom_offset = 0.5 * float(part_height_m)
                for y_shift in y_shifts:
                    occ_pen = 0.0
                    if occupied_tray:
                        my_half = max(0.020, long_half_len)
                        occ_pen = max(
                            4.0 * max(0.0, (my_half + o_half + 0.010) - abs((tray_y0 + y_shift) - oy))
                            for oy, o_half in occupied_tray
                        )
                    for x_shift in (-0.020, -0.012, 0.0, 0.010, 0.018):
                        centre_xy = tray_floor + wall_away_axis * x_shift + tilt_axis * y_shift
                        overhang = 0.0
                        if hull_pts is not None and part_rel is not None and R_part is not None:
                            p_part_xy = centre_xy + n_hat * bottom_offset - part_off + R_cand @ part_rel[1]
                            pts_loc = (p_part_xy + hull_pts @ R_part.T - f_origin) @ fR
                            over_x = max(
                                0.0,
                                cav_x_min - float(pts_loc[:, 0].min()),
                                float(pts_loc[:, 0].max()) - cav_x_max,
                            )
                            over_y = max(
                                0.0,
                                cav_y_min - float(pts_loc[:, 1].min()),
                                float(pts_loc[:, 1].max()) - cav_y_max,
                            )
                            overhang = max(over_x, over_y)
                            # Exact rigid-body post-release topple footprint for elongated parts:
                            # a released part pivots around its lowest contact vertex p_low along
                            # its principal axis projection; endpoints land at p_low + [s_min, s_max]*u_horiz.
                            # Nearly vertical parts (h_norm <= 0.10) can topple in any azimuth.
                            if long_axis_local is not None:
                                v_loc = fR.T @ (R_part @ long_axis_local)
                                p_low = pts_loc[int(np.argmin(pts_loc[:, 2]))]
                                s_proj = (pts_loc - p_low) @ v_loc
                                s_min, s_max = float(s_proj.min()), float(s_proj.max())
                                h_norm = math.hypot(float(v_loc[0]), float(v_loc[1]))
                                if h_norm > 0.10:
                                    ux = float(v_loc[0]) / h_norm
                                    uy = float(v_loc[1]) / h_norm
                                    px0 = float(p_low[0]) + s_min * ux
                                    px1 = float(p_low[0]) + s_max * ux
                                    py0 = float(p_low[1]) + s_min * uy
                                    py1 = float(p_low[1]) + s_max * uy
                                    x_min_f, x_max_f = min(px0, px1), max(px0, px1)
                                    y_min_f, y_max_f = min(py0, py1), max(py0, py1)
                                else:
                                    r_topple = max(abs(s_min), abs(s_max))
                                    x_min_f, x_max_f = float(p_low[0]) - r_topple, float(p_low[0]) + r_topple
                                    y_min_f, y_max_f = float(p_low[1]) - r_topple, float(p_low[1]) + r_topple
                                overhang = max(
                                    overhang,
                                    cav_x_min - x_min_f,
                                    x_max_f - cav_x_max,
                                    cav_y_min - y_min_f,
                                    y_max_f - cav_y_max,
                                )
                        inside_bonus = 2.0 if overhang <= 0.0 else -20.0 * overhang
                        for z_clear in (0.012, 0.020, 0.028, 0.040, 0.052):
                            p_lo = centre_xy + n_hat * (bottom_offset + z_clear) - part_off
                            p_hi = p_lo + n_hat * 0.15
                            # Prefer opening the 85 mm jaws along the 222 mm tray length (fixture Y)
                            # rather than spanning the narrow 95 mm tray width (fixture X).
                            jaw_along_tray = abs(math.sin(yv - fyaw))
                            base_score = (
                                inside_bonus
                                + 0.08 * jaw_along_tray
                                - occ_pen
                                - 0.35 * z_clear
                                - 0.025 * abs(pitch_deg)
                                - 0.002 * dyaw
                                - 0.05 * abs(x_shift)
                                - 0.02 * abs(y_shift)
                            )
                            # Exact upper bound assuming both hold and open are chance-feasible with cl >= 0.015.
                            upper_bound = base_score + 1.265
                            candidates.append((upper_bound, base_score, p_hi, p_lo, R_cand, overhang))

        candidates.sort(key=lambda item: item[0], reverse=True)
        best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
        for upper_bound, base_score, p_hi, p_lo, R_cand, _overhang in candidates:
            if best is not None and upper_bound <= best[0]:
                break
            cl_hold, _ = swept_fixture_clearance(
                p_hi,
                R_cand,
                p_lo,
                R_cand,
                fx,
                fyaw,
                gap,
                mid if part_rel is not None else None,
                part_rel=part_rel,
                fixture_pose=fpose,
                table_plane=tplane,
            )
            hold_ok = False
            open_ok = False
            # Require >= 10 mm nominal hold clearance so tracking tolerance and occluded-part
            # covariance growth never erode clearance below the chance-constraint envelope.
            if float(cl_hold) >= 0.010:
                ch_hold = chance_swept_fixture_clearance(
                    p_hi,
                    R_cand,
                    p_lo,
                    R_cand,
                    fx,
                    fyaw,
                    gap,
                    mid if part_rel is not None else None,
                    part_rel=part_rel,
                    covariance=hold_cov,
                    fixture_pose=fpose,
                    table_plane=tplane,
                )
                hold_ok = bool(ch_hold["feasible"])
            if hold_ok:
                cl_open, _ = swept_fixture_clearance(
                    p_lo,
                    R_cand,
                    p_hi,
                    R_cand,
                    fx,
                    fyaw,
                    open_gap,
                    None,
                    fixture_pose=fpose,
                    table_plane=tplane,
                )
                if float(cl_open) >= 0.002:
                    ch_open = chance_swept_fixture_clearance(
                        p_lo,
                        R_cand,
                        p_hi,
                        R_cand,
                        fx,
                        fyaw,
                        open_gap,
                        None,
                        covariance=fixture_cov,
                        fixture_pose=fpose,
                        table_plane=tplane,
                    )
                    open_ok = bool(ch_open["feasible"])
            feasible_bonus = (1.0 if hold_ok else 0.0) + (0.25 if open_ok else 0.0)
            cl_term = min(float(cl_hold), 0.015)
            score = base_score + feasible_bonus + cl_term
            if best is None or score > best[0]:
                best = (score, p_hi, p_lo, R_cand)
        assert best is not None
        return best[1], best[2], best[3], release_cmd

    def release_held_part_in_tray(
        self,
        part: str,
        mid: str | None,
        close_cmd: float,
        fx: np.ndarray,
        fyaw: float,
        fpose: np.ndarray | None,
        tplane: tuple[np.ndarray, float],
        *,
        part_height_m: float | None = None,
        release_hold_s: float = 0.7,
        retract_hold_s: float = 0.4,
        descent_max_lin: float = 0.12,
    ) -> MoveResult:
        """Unified zero-drop tray placement for any held part (bolt, nut, or washer).

        Computes the clearance- and cavity-optimal release pose via `best_tray_release_pose`,
        transits safely above the tray, descends gently in Cartesian space (with compliant
        touchdown acceptance if a heavy part contacts the tray floor early), opens the jaws,
        clears held-part state, and retracts cleanly.
        """
        if part_height_m is None:
            spec = PARTS.get(mid or "", {})
            part_height_m = float(spec.get("thickness", spec.get("across_flats", 0.025)))
        p_hi, p_lo, R_place, release_cmd = self.best_tray_release_pose(
            part,
            mid or "",
            close_cmd,
            fx,
            fyaw,
            fpose,
            tplane,
            part_height_m=float(part_height_m),
        )
        p_transit = np.array(
            [float(p_hi[0]), float(p_hi[1]), max(float(p_hi[2]), 0.26)], dtype=np.float64
        )
        m_tr = self._move_pinch_or_ik(
            p_transit, R_place, close_cmd, fpose, tplane, part_class=mid, part_name=part
        )
        m_hi = (
            self._move_pinch_or_ik(
                p_hi,
                R_place,
                close_cmd,
                fpose,
                tplane,
                pos_tol=0.004,
                ori_tol=0.04,
                part_class=mid,
                part_name=part,
            )
            if m_tr.ok
            else m_tr
        )
        # Check grasp retention directly over the tray cavity (at p_hi, before m_lo touchdown):
        # either the jaws remain stalled above unloaded settle (thick parts) OR the perception
        # tracker still observes the held part co-located with the pinch center (thin discs whose
        # compliant squeeze is below the actuator deadband).
        g_hi = float(self.sim.gripper())
        stalled_hi = g_hi > max(0.015, float(close_cmd) - 0.0022)
        poses_cov_lo, exist_lo = self.scene_parts_with_existence()
        vis_held_hi = False
        if m_hi.ok and part in poses_cov_lo and float(exist_lo.get(part, 1.0)) >= 0.5:
            p_pinch_hi = self.pinch_pos_world()
            p_bel_hi = self.part_pose_world(poses_cov_lo[part][1])[:3, 3]
            vis_held_hi = float(np.linalg.norm(p_bel_hi - p_pinch_hi)) <= 0.06
        held_at_hi = bool(m_hi.ok and (stalled_hi or vis_held_hi))
        fixture_cov_lo = poses_cov_lo.get("fixture", (None, None, None))[2]
        m_lo = (
            self.move_pinch_checked(
                p_lo,
                R_place,
                close_cmd,
                pos_tol=0.015,
                ori_tol=0.12,
                max_lin=descent_max_lin,
                part_class=mid,
                part_name=part,
                uncertainty_cov=fixture_cov_lo,
            )
            if m_hi.ok
            else m_hi
        )
        placed_ok = m_hi.ok and (m_lo.ok or (m_lo.reason == "progress stall" and m_lo.pos_err <= 0.05))
        held_before_release = held_at_hi or (
            float(self.sim.gripper()) > max(0.015, float(close_cmd) - 0.0022)
        )
        self.hold_gripper(release_cmd, release_hold_s)
        if hasattr(self, "grasp_tracking"):
            self.grasp_tracking.pop(part, None)
        if hasattr(self, "grasp_evidence"):
            self.grasp_evidence.pop(part, None)
        self._clear_held_class_prior()
        self._move_pinch_or_ik(p_transit, R_place, release_cmd, fpose, tplane)
        self.hold_gripper(1.0, retract_hold_s)
        in_tray = False
        if fpose is not None:
            self._wait_for_observation_after(self._sim_time())
            poses_after, exist_after = self.scene_parts_with_existence()
            inv_f = np.linalg.inv(fpose)
            want_kind = PARTS.get(mid or "", {}).get("kind")
            for pid, (m_c, T_c, _cov_c) in poses_after.items():
                if pid == "fixture" or float(exist_after.get(pid, 1.0)) < 0.5:
                    continue
                if want_kind is not None and PARTS.get(m_c, {}).get("kind") != want_kind and pid != part:
                    continue
                Tw_c = self.part_pose_world(T_c)
                pl = (inv_f @ np.append(Tw_c[:3, 3], 1.0))[:3]
                if (
                    -0.125 <= float(pl[0]) <= -0.023
                    and -0.115 <= float(pl[1]) <= 0.115
                    and float(pl[2]) <= 0.055
                ):
                    in_tray = True
                    break
        else:
            in_tray = held_before_release
        verified_tray = bool(in_tray or held_before_release)
        ok = bool(placed_ok and verified_tray and self.sim.stop is None)
        reason = "" if ok else (m_lo.reason or ("part dropped before tray" if not verified_tray else "tray placement failed"))
        return MoveResult(ok, float(m_lo.pos_err), float(m_lo.ori_err), reason)

    def _verification_view_evidences(
        self,
        fpose_v: np.ndarray,
        provider,
        perc,
        wframe,
        hmaps,
        *,
        other_part_meshes: list | None = None,
        exclude_pids: set[str] | None = None,
    ) -> tuple[dict, dict]:
        """Build wrist + side-camera ViewEvidence objects and full-res arm masks for CAD verification.

        When `other_part_meshes` or `exclude_pids` is supplied, all other perceived parts' CAD
        meshes are merged into the camera occluder depth buffers alongside the arm and fixture.
        """
        import cv2

        from brain.perception.grasp_manifold import make_evidence
        from brain.symskill.unocclusion import collect_other_part_meshes, rasterize_part_occluders

        occ_ref = getattr(provider, "occlusion_ref", None)
        q_w, open_w = np.asarray(wframe.q, dtype=np.float64), float(wframe.opening)
        ref_use = occ_ref if occ_ref is not None else perc.ref
        calib = getattr(provider, "calibration", None)
        side_T = dict(getattr(calib, "side", None) or {})
        if other_part_meshes is not None:
            part_meshes = list(other_part_meshes)
        elif exclude_pids is not None and getattr(perc, "objects", None) is not None:
            part_meshes = collect_other_part_meshes(
                self.scene_parts(), perc.objects.cad, self.part_pose_world, exclude_pids=exclude_pids
            )
        else:
            part_meshes = []
        arm_masks_full: dict[str, np.ndarray] = {}
        if occ_ref is not None:
            ref_use.set_joints(q_w, open_w)
            occ_depth_w, arm_mask_w = ref_use.render_occluders("wrist", side_T, fpose_v)
            arm_masks_full["wrist"] = arm_mask_w
        else:
            ref_use.set_joints(q_w, open_w)
            occ_depth_w = None
        K_w, T_w = ref_use.camera("wrist")
        if part_meshes:
            other_d_w = rasterize_part_occluders(None, K_w, T_w, part_meshes)
            other_vis_w = other_d_w > 0.0
            if occ_depth_w is not None:
                other_vis_w &= (occ_depth_w <= 0.0) | (other_d_w < occ_depth_w + 0.004)
            arm_masks_full["wrist"] = (
                arm_masks_full["wrist"] | other_vis_w if "wrist" in arm_masks_full else other_vis_w
            )
            occ_depth_w = rasterize_part_occluders(occ_depth_w, K_w, T_w, part_meshes)
        evs = {
            "wrist": make_evidence(wframe.rgb, K_w, T_w, q_w, open_w, "wrist", hmaps, robot_depth=occ_depth_w)
        }
        last_frames = getattr(perc, "_last_frames", None) or {}
        last_modes = getattr(perc, "_last_modes", None) or {}
        held_kp = getattr(perc, "_held_kp", None)
        if held_kp is not None and side_T:
            for v_s in ("left", "right"):
                if v_s in last_frames and v_s in last_modes and v_s in side_T:
                    m_s = last_modes[v_s]
                    fr_s = last_frames[v_s]
                    occ_d_s = None
                    if occ_ref is not None:
                        ref_use.set_joints(np.asarray(fr_s.q, dtype=np.float64), float(fr_s.opening))
                        occ_raw_s, arm_raw_s = ref_use.render_occluders(v_s, side_T, fpose_v)
                        refK_s = ref_use.camera(v_s)[0]
                        H_warp = m_s.K @ np.linalg.inv(refK_s)
                        occ_d_s = cv2.warpPerspective(occ_raw_s, H_warp, (640, 360), flags=cv2.INTER_NEAREST)
                        arm_masks_full[v_s] = (
                            cv2.warpPerspective(
                                arm_raw_s.astype(np.uint8), H_warp, (640, 360), flags=cv2.INTER_NEAREST
                            )
                            > 0
                        )
                    if part_meshes:
                        other_d_s = rasterize_part_occluders(None, m_s.K, m_s.T, part_meshes)
                        other_vis_s = other_d_s > 0.0
                        if occ_d_s is not None:
                            other_vis_s &= (occ_d_s <= 0.0) | (other_d_s < occ_d_s + 0.004)
                        arm_masks_full[v_s] = (
                            arm_masks_full[v_s] | other_vis_s if v_s in arm_masks_full else other_vis_s
                        )
                        occ_d_s = rasterize_part_occluders(occ_d_s, m_s.K, m_s.T, part_meshes)
                    evs[v_s] = make_evidence(
                        fr_s.rgb,
                        m_s.K,
                        m_s.T,
                        q_w,
                        open_w,
                        v_s,
                        held_kp.maps(fr_s.rgb),
                        robot_depth=occ_d_s,
                    )
        if occ_ref is not None:
            ref_use.set_fixture(np.eye(4))
        return evs, arm_masks_full

    def goal_perception(self, fpose: np.ndarray) -> dict | None:
        """Run our multi-view keypoint + 6D CAD perception pipeline once on static goal views."""
        if not self.goal_frames:
            return None
        if self._goal_perception_cache is not None:
            return self._goal_perception_cache
        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        calib = getattr(provider, "calibration", None) if provider is not None else None
        if perc is None or calib is None:
            return None
        from brain.vlm.qwen_grounder import perceive_goal_views

        try:
            self._goal_perception_cache = perceive_goal_views(perc, self.goal_frames, calib, fpose)
        except Exception:
            self._goal_perception_cache = None
        return self._goal_perception_cache

    def unocclude_and_inspect(
        self,
        part: str,
        part_class: str,
        T_goal: np.ndarray,
        *,
        exclude_pids: set[str] | None = None,
        goal_desc: str = "",
        min_static_vis: float = 0.55,
    ) -> dict:
        """Two-stage general NBV unocclusion + live-vs-goal feature/VLM verification.

        Stage A: Check if current or a collision-free retreat arm configuration gives static
        cameras (`left`, `right`) clear unoccluded sightlines to `T_goal`.
        Stage B: If static cameras are occluded by the fixture or another perceived part (e.g.
        a washer seated beneath a standing bolt's hex head), select and move to the best
        reachable discriminative wrist NBV pose under full-scene `{arm, fixture, other parts}`.
        """
        from brain.symskill.sim_interface import robot_limits_ok
        from brain.symskill.unocclusion import (
            collect_other_part_meshes,
            evaluate_static_camera_visibility,
            select_best_wrist_nbv_pose,
            transform_vertices,
        )
        from brain.vlm.qwen_grounder import compare_live_vs_goal_features, verify_completion_with_vlm

        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        if provider is None or perc is None or part_class not in perc.objects.cad:
            return {"ok": False, "stage": "none", "other_part_meshes": []}

        poses = self.scene_parts()
        if "fixture" not in poses:
            return {"ok": False, "stage": "none", "other_part_meshes": []}
        fpose = fixture_pose_world(poses)
        fpose_inv = np.linalg.inv(fpose)
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)

        target_verts_local = np.asarray(perc.objects.cad[part_class][0], dtype=np.float64)
        target_verts_world = transform_vertices(target_verts_local, T_goal)
        skip = set(exclude_pids or {part})
        other_meshes = collect_other_part_meshes(
            poses, perc.objects.cad, self.part_pose_world, exclude_pids=skip
        )

        occ_ref = getattr(provider, "occlusion_ref", None)
        calib = getattr(provider, "calibration", None)
        side_T = dict(getattr(calib, "side", None) or {})
        last_modes = getattr(perc, "_last_modes", None) or {}
        q_cur = self.sim.q()

        # Stage A: evaluate current & retreat arm configs for static-camera visibility.
        best_static_vis, static_per_view = evaluate_static_camera_visibility(
            target_verts_world, q_cur, 1.0, fpose, side_T, occ_ref, last_modes, other_meshes
        )
        stage_used = "static_current"
        if best_static_vis < min_static_vis:
            # Test a small set of lifted/retracted joint configs to clear arm self-occlusion.
            q_retreat_cands = [
                q_cur + np.array([0.0, -0.25, 0.25, 0.0, 0.0, 0.0]),
                q_cur + np.array([0.35, -0.20, 0.20, 0.0, 0.0, 0.0]),
                q_cur + np.array([-0.35, -0.20, 0.20, 0.0, 0.0, 0.0]),
            ]
            best_q_park = None
            best_park_vis = best_static_vis
            for q_c in q_retreat_cands:
                if not robot_limits_ok(q_c):
                    continue
                vis_c, pv_c = evaluate_static_camera_visibility(
                    target_verts_world, q_c, 1.0, fpose, side_T, occ_ref, last_modes, other_meshes
                )
                if vis_c > best_park_vis + 0.08:
                    best_park_vis, best_q_park, static_per_view = vis_c, q_c, pv_c
            if best_q_park is not None:
                m_park = self.move_to_q_checked(best_q_park, 1.0, q_tol=0.03, n_segments=6)
                if m_park.ok:
                    best_static_vis = best_park_vis
                    stage_used = "static_retreat"
                    self._wait_for_observation_after(self._sim_time())

        # Stage B: discriminative wrist NBV when static views remain occluded by fixture/other parts.
        nbv_vis = 0.0
        nbv_elev_deg = None
        if best_static_vis < min_static_vis:
            T_cam_tcp = self._wrist_cam_to_tcp_cad()
            last_scene = getattr(provider, "last_scene", None)
            cams_meta = getattr(last_scene, "cameras", None) or {}
            wrist_meta = cams_meta.get("wrist")
            K_w = (
                np.asarray(wrist_meta["K"], dtype=np.float64)
                if wrist_meta is not None and "K" in wrist_meta
                else np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]])
            )
            fixture_boxes = getattr(perc, "fixture_boxes", None) or ()
            if T_cam_tcp is not None:
                cands = select_best_wrist_nbv_pose(
                    T_goal[:3, 3],
                    target_verts_world,
                    normal_world=n_hat,
                    K_wrist=K_w,
                    other_part_meshes_world=other_meshes,
                    fixture_boxes_local=fixture_boxes,
                    fpose_inv=fpose_inv,
                    standoff_m=0.19,
                )
                q_now = self.sim.q()
                for cand in cands[:24]:
                    if cand["visibility"] < 0.20:
                        break
                    T_tcp_w = cand["T_cam"] @ T_cam_tcp
                    T_tcp_b = T_tcp_w.copy()
                    T_tcp_b[2, 3] -= BASE_Z
                    sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp_b), q_now)
                    q_ok = None
                    for q_c in sols:
                        if not robot_limits_ok(q_c):
                            continue
                        pen_c, _ = mujoco_fixture_robot_penetration(
                            q_c, fpose, 1.0, table_plane=tplane, check_self=True
                        )
                        if pen_c < 0.0:
                            continue
                        q_ok = q_c
                        break
                    if q_ok is None:
                        continue
                    m_nbv = self.move_to_q_checked(q_ok, 1.0, q_tol=0.025, n_segments=6)
                    if m_nbv.ok:
                        nbv_vis = float(cand["visibility"])
                        nbv_elev_deg = round(float(cand["elev_deg"]), 1)
                        stage_used = "wrist_nbv"
                        self._wait_for_observation_after(self._sim_time())
                        break

        # Compare unoccluded live views + detector heatmaps against goal views when available.
        goal_match = None
        vlm_check = None
        if self.goal_frames:
            last_frames = getattr(perc, "_last_frames", None) or {}
            live_rgb = {
                v: np.asarray(last_frames[v].rgb, dtype=np.uint8)
                for v in ("left", "right")
                if v in last_frames
            }
            cam_models = {v: (last_modes[v].K, last_modes[v].T) for v in ("left", "right") if v in last_modes}
            goal_perc = self.goal_perception(fpose)
            live_probs = None
            goal_probs = None
            if goal_perc and goal_perc.get("maps"):
                g_maps = goal_perc["maps"]
                goal_probs = {
                    v: np.max(np.asarray(g_maps[v]["cls_prob"], dtype=np.float32), axis=0)
                    for v in ("left", "right")
                    if v in g_maps and isinstance(g_maps[v], dict) and "cls_prob" in g_maps[v]
                }
                if goal_probs and live_rgb:
                    batched = perc.kp.maps_batch([live_rgb[v] for v in goal_probs if v in live_rgb])
                    live_probs = {
                        v: np.max(np.asarray(mp["cls_prob"], dtype=np.float32), axis=0)
                        for v, mp in zip([v for v in goal_probs if v in live_rgb], batched, strict=True)
                        if isinstance(mp, dict) and "cls_prob" in mp
                    }
            goal_match = compare_live_vs_goal_features(
                target_verts_world,
                live_rgb,
                self.goal_frames,
                cam_models,
                live_part_probs=live_probs,
                goal_part_probs=goal_probs,
            )
            if goal_desc and os.environ.get("RC_VLM_VERIFY", "0") == "1":
                wframe = getattr(perc, "_last_wrist_frame", None)
                w_rgb = np.asarray(wframe.rgb, dtype=np.uint8) if wframe is not None else None
                vlm_check = verify_completion_with_vlm(
                    goal_desc,
                    live_rgb,
                    self.goal_frames,
                    wrist_frame=w_rgb,
                    target_verts_world=target_verts_world,
                    cam_models=cam_models,
                )

        return {
            "ok": True,
            "stage": stage_used,
            "static_vis": round(float(best_static_vis), 3),
            "static_per_view": {k: round(float(v), 3) for k, v in static_per_view.items()},
            "nbv_vis": round(float(nbv_vis), 3),
            "nbv_elev_deg": nbv_elev_deg,
            "goal_match": goal_match,
            "vlm_check": vlm_check,
            "other_part_meshes": other_meshes,
        }

    @staticmethod
    def _build_verification_rois(
        verts: np.ndarray,
        evs: dict,
        arm_masks_full: dict,
        roi_poses: list[np.ndarray],
        *,
        bore_radius: float = 0.0,
    ) -> tuple[dict, dict, object]:
        """Build fixed per-view ROIs, pixel rays, and vectorized convex-hull ray z-buffer occlusion fn."""
        import cv2
        from scipy.spatial import ConvexHull

        from brain.perception.grasp_manifold import projected_mask

        faces = ConvexHull(verts).simplices
        rois: dict[str, np.ndarray] = {}
        rays_roi: dict[str, np.ndarray] = {}
        for v, ev_v in evs.items():
            h_low, w_low = ev_v.part_probability.shape
            u_m = np.zeros((h_low, w_low), dtype=bool)
            for T_r in roi_poses:
                m_r, _ = projected_mask(verts, T_r, ev_v)
                u_m |= m_r
            roi_v = cv2.dilate(u_m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            roi_v &= ev_v.usability > 0.05
            if v in arm_masks_full:
                arm_low = (
                    cv2.resize(
                        arm_masks_full[v].astype(np.uint8), (w_low, h_low), interpolation=cv2.INTER_NEAREST
                    )
                    > 0
                )
                roi_v &= ~arm_low
            rois[v] = roi_v
            if roi_v.any():
                gy_idx, gx_idx = np.nonzero(roi_v)
                u_px = (640.0 / float(w_low)) * (gx_idx + 0.5) - 0.5
                v_px = (360.0 / float(h_low)) * (gy_idx + 0.5) - 0.5
                Kinv_v = np.linalg.inv(ev_v.K)
                rays_roi[v] = (Kinv_v @ np.vstack([u_px, v_px, np.ones_like(u_px)])).T

        def _visible_hull_on_roi(
            T_obj: np.ndarray, ev_v, roi_mask: np.ndarray, rays_c: np.ndarray
        ) -> np.ndarray:
            V_c = ((verts @ T_obj[:3, :3].T + T_obj[:3, 3]) - ev_v.T[:3, 3]) @ ev_v.T[:3, :3]
            A = V_c[faces[:, 0]]
            E1 = V_c[faces[:, 1]] - A
            E2 = V_c[faces[:, 2]] - A
            D = rays_c[:, None, :]
            P_vec = np.cross(D, E2[None, :, :])
            det = np.sum(E1[None, :, :] * P_vec, axis=-1)
            T_vec = -A
            u_bary = np.sum(T_vec[None, :, :] * P_vec, axis=-1)
            Q_vec = np.cross(T_vec, E1)
            v_bary = np.sum(D * Q_vec[None, :, :], axis=-1)
            num_t = np.sum(E2 * Q_vec, axis=-1)
            nz_det = np.abs(det) > 1e-12
            inv_det = np.where(nz_det, 1.0 / np.where(nz_det, det, 1.0), 0.0)
            u_b = u_bary * inv_det
            v_b = v_bary * inv_det
            z_hit = num_t[None, :] * inv_det
            hit = nz_det & (u_b >= -1e-5) & (v_b >= -1e-5) & (u_b + v_b <= 1.0 + 1e-5) & (z_hit > 1e-3)
            t_in = np.min(np.where(hit, z_hit, np.inf), axis=1)
            if bore_radius > 0.0:
                t_out = np.max(np.where(hit, z_hit, -np.inf), axis=1)
                valid = np.isfinite(t_in) & (t_out >= t_in)
                R_oc = T_obj[:3, :3].T @ ev_v.T[:3, :3]
                o_n = T_obj[:3, :3].T @ (ev_v.T[:3, 3] - T_obj[:3, 3])
                d_n = rays_c @ R_oc.T
                t_in_s = np.where(valid, t_in, 0.0)
                t_out_s = np.where(valid, t_out, 0.0)
                p_in = o_n[None, :] + t_in_s[:, None] * d_n
                p_out = o_n[None, :] + t_out_s[:, None] * d_n
                rb2 = float(bore_radius) ** 2
                r2_in = p_in[:, 0] ** 2 + p_in[:, 1] ** 2
                r2_out = p_out[:, 0] ** 2 + p_out[:, 1] ** 2
                in_bore_top = valid & (r2_in < rb2)
                through_hole = in_bore_top & (r2_out < rb2)
                hit_bore_wall = in_bore_top & (r2_out >= rb2)
                a_q = np.maximum(d_n[:, 0] ** 2 + d_n[:, 1] ** 2, 1e-12)
                b_q = o_n[0] * d_n[:, 0] + o_n[1] * d_n[:, 1]
                c_q = o_n[0] ** 2 + o_n[1] ** 2 - rb2
                disc = np.maximum(b_q**2 - a_q * c_q, 0.0)
                t_wall = (-b_q + np.sqrt(disc)) / a_q
                z_part = np.where(
                    through_hole,
                    np.inf,
                    np.where(hit_bore_wall, np.clip(t_wall, t_in_s, t_out_s), t_in),
                )
            else:
                z_part = t_in
            vis_roi = np.isfinite(z_part)
            if ev_v.robot_depth is not None:
                d_occ = ev_v.robot_depth[roi_mask]
                vis_roi &= (d_occ <= 0.0) | (z_part < d_occ + 0.002)
            return vis_roi

        return rois, rays_roi, _visible_hull_on_roi

    @staticmethod
    def _score_multiview_cad(
        verts: np.ndarray,
        T_c: np.ndarray | None,
        evs: dict,
        rois: dict,
        rays_roi: dict,
        visible_fn,
        *,
        side_weight: float | dict[str, float] = 1.0,
        edge_weight: float = 0.35,
    ) -> float:
        """Sum multi-view ROI Bernoulli log-likelihood + edge alignment for one 3D pose."""
        from brain.perception.grasp_manifold import edge_score

        tot = 0.0
        for v, ev_v in evs.items():
            roi_v = rois[v]
            if not roi_v.any():
                continue
            w_v = (
                float(side_weight.get(v, 1.0))
                if isinstance(side_weight, dict)
                else (1.0 if v == "wrist" else float(side_weight))
            )
            p_roi = np.clip(ev_v.part_probability[roi_v], 1e-4, 1.0 - 1e-4)
            n_roi = float(len(p_roi))
            if T_c is None:
                ll = float(np.log1p(-p_roi).mean())
                ed = -2.0
            else:
                vis_c_roi = visible_fn(T_c, ev_v, roi_v, rays_roi[v])
                ll = (
                    (float(np.log(p_roi[vis_c_roi]).sum()) if np.any(vis_c_roi) else 0.0)
                    + (float(np.log1p(-p_roi[~vis_c_roi]).sum()) if np.any(~vis_c_roi) else 0.0)
                ) / n_roi
                ed = float(edge_score(verts, T_c, ev_v))
            tot += w_v * (ll + float(edge_weight) * ed)
        return float(tot)

    def verify_nut_seated_with_wrist(self, part: str, mid: str, seat: str) -> tuple[bool, dict]:
        """Checkpoint 2: look into the pocket with the wrist camera, fit CAD fresh, and decide directly."""
        poses = self.scene_parts()
        if "fixture" not in poses:
            return False, {"failure": "fixture unobserved"}
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        seat_p = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is None:
            if part not in poses:
                return False, {"observed_directly": False, "failure": "part unobserved after release"}
            Tloc = np.linalg.inv(fpose) @ self.part_pose_world(poses[part][1])
            return bool(nut_seat_geometry_ok(mid, Tloc, seat)), {
                "observed_directly": True,
                "fresh_cad_fit": False,
                **nut_seat_geometry_diagnostics(mid, Tloc, seat),
            }

        view_ev = self.observe_bolt_axis_with_wrist(
            f"verify_{seat}",
            seat_p + np.array([0.0, 0.0, 0.015], dtype=np.float64),
            mid,
            elev_range=(math.radians(35.0), math.radians(55.0)),
            az_range=(0.0, 2.0 * math.pi),
        )
        if not view_ev.get("ok"):
            view_ev = self.observe_bolt_axis_with_wrist(f"verify_{seat}", seat_p, mid)
            if not view_ev.get("ok"):
                self._wait_for_observation_after(self._sim_time() + 1e-9)

        perc = getattr(provider, "perception", None)
        wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
        hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
        if perc is None or wframe is None or hmaps is None or mid not in perc.objects.cad:
            return False, {"observed_directly": False, "failure": "no wrist verification exposure"}
        from scipy.spatial.transform import Rotation

        poses_v = self.scene_parts()
        fpose_v = fixture_pose_world(poses_v) if "fixture" in poses_v else fpose
        evs, arm_masks_full = self._verification_view_evidences(
            fpose_v, provider, perc, wframe, hmaps, exclude_pids={part}
        )

        verts, _cad_meta = perc.objects.cad[mid]
        # Deep threaded nut bores sit over shadowed pocket floors that surface segmentation labels
        # as metallic part; scoring the solid outer hex hull avoids penalizing flat seated poses
        # relative to tilted poses whose bore walls close the through-hole line of sight.
        bore_r = 0.0
        seat_spec = FIXTURE_SEATS_LOCAL[seat]
        top_z, floor_z = float(seat_spec["top_z"]), float(seat_spec["floor_z"])
        z_mouth = top_z - 0.004
        z_rest = floor_z + 0.5 * float(PARTS[mid]["thickness"])
        rim_dz = max(0.008, top_z - floor_z)
        f_in = 0.5 * float(seat_spec["flats_m"])
        f_mouth = f_in + 0.004
        c_wall = max(0.0018, 0.5 * (float(seat_spec["flats_m"]) - float(PARTS[mid]["across_flats"])))
        N_HEX = np.array(
            [[0.0, 1.0], [math.sqrt(3.0) / 2.0, 0.5], [-math.sqrt(3.0) / 2.0, 0.5]], dtype=np.float64
        )
        Rz90 = Rotation.from_euler("z", math.pi / 2.0).as_matrix()
        T_seated = fpose_v.copy()
        T_seated[:3, 3] = (
            fpose_v[:3, :3] @ np.array([seat_spec["xy"][0], seat_spec["xy"][1], z_rest]) + fpose_v[:3, 3]
        )
        T_seated[:3, :3] = fpose_v[:3, :3] @ Rz90

        # Physically non-penetrating static equilibria: empty, seated, rim-hung, and chamfer/wall-jammed tilts.
        cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
        for dyaw_deg in (-6.0, 0.0, 6.0):
            R_dy = Rotation.from_euler("z", math.radians(dyaw_deg)).as_matrix()
            for dx in (-0.003, -0.0015, 0.0, 0.0015, 0.003):
                for dy in (-0.003, -0.0015, 0.0, 0.0015, 0.003):
                    if math.hypot(dx, dy) > 0.0034:
                        continue
                    T_c = T_seated.copy()
                    T_c[:3, :3] = T_seated[:3, :3] @ R_dy
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, 0.0])
                    cands.append(("seated", T_c))
        for dz in (rim_dz, rim_dz + 0.004):
            for dx in (-0.012, -0.006, 0.0, 0.006, 0.012):
                for dy in (-0.012, -0.006, 0.0, 0.006, 0.012):
                    if math.hypot(dx, dy) < 0.004:
                        continue
                    T_c = T_seated.copy()
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, dz])
                    cands.append((f"high_{dz * 1000:.1f}", T_c))
        for dyaw_rim in (15.0, 30.0, 45.0):
            T_c = T_seated.copy()
            T_c[:3, :3] = T_seated[:3, :3] @ Rotation.from_euler("z", math.radians(dyaw_rim)).as_matrix()
            T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([0.0, 0.0, rim_dz])
            cands.append((f"rim_yaw_{dyaw_rim:.0f}", T_c))
        xy_shifts_jam = [(0.0, 0.0)] + [
            (s * c_wall * float(nx), s * c_wall * float(ny)) for nx, ny in N_HEX for s in (-1.0, 1.0)
        ]
        for tilt_deg in (22.0, 35.0, 65.0):
            for az_i in range(8):
                az = az_i * math.pi / 4.0
                R_t = (
                    Rotation.from_euler("Z", az).as_matrix()
                    @ Rotation.from_euler("X", math.radians(tilt_deg)).as_matrix()
                    @ Rotation.from_euler("Z", -az).as_matrix()
                )
                pts_base = verts @ (Rz90 @ R_t).T
                for sx, sy in xy_shifts_jam if tilt_deg <= 28.0 else [(0.0, 0.0)]:
                    pts_loc = pts_base + np.array([sx, sy, 0.0], dtype=np.float64)
                    d_hex = np.max(np.abs(pts_loc[:, :2] @ N_HEX.T), axis=1)
                    req_z = floor_z - float(pts_loc[:, 2].min())
                    out_in = d_hex > f_in
                    if np.any(out_in):
                        frac = np.clip((d_hex[out_in] - f_in) / max(f_mouth - f_in, 1e-6), 0.0, 1.0)
                        wall_z = z_mouth + (top_z - z_mouth) * frac
                        req_z = max(req_z, float(np.max(wall_z - pts_loc[out_in, 2])))
                    dz_t = max(0.45 * rim_dz, req_z - z_rest)
                    T_c = T_seated.copy()
                    T_c[:3, :3] = T_seated[:3, :3] @ R_t
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([sx, sy, dz_t])
                    cands.append((f"tilt_{tilt_deg:.0f}", T_c))

        roi_poses = []
        for dz_r in (0.0, 0.0075, rim_dz):
            T_r = T_seated.copy()
            T_r[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([0.0, 0.0, dz_r])
            roi_poses.append(T_r)
        rois, rays_roi, visible_fn = self._build_verification_rois(
            verts,
            evs,
            arm_masks_full,
            roi_poses,
            bore_radius=bore_r,
        )

        ev_w = evs["wrist"]
        if rois["wrist"].any():
            vis_s_roi = visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"])
            p_in_seat = (
                float(ev_w.part_probability[rois["wrist"]][vis_s_roi].mean()) if np.any(vis_s_roi) else 0.0
            )
        else:
            p_in_seat = 0.0

        d_w = max(float(np.linalg.norm(ev_w.T[:3, 3] - T_seated[:3, 3])), 0.1)
        scale_w = float(ev_w.K[0, 0]) / d_w
        view_weights: dict[str, float] = {"wrist": 1.0}
        for v_s in ("left", "right"):
            if v_s in evs:
                d_s = max(float(np.linalg.norm(evs[v_s].T[:3, 3] - T_seated[:3, 3])), 0.1)
                view_weights[v_s] = min(1.0, (float(evs[v_s].K[0, 0]) / d_s) / scale_w)

        def _score_all() -> tuple[float, str, np.ndarray | None, float, float]:
            b_sc, b_tag, b_T = float("-inf"), "empty", None
            b_seated, b_other = float("-inf"), float("-inf")
            for tag, T_c in cands:
                tot = self._score_multiview_cad(
                    verts,
                    T_c,
                    evs,
                    rois,
                    rays_roi,
                    visible_fn,
                    side_weight=view_weights,
                    edge_weight=0.15,
                )
                if tag == "seated":
                    b_seated = max(b_seated, tot)
                elif tot > b_other:
                    b_other = tot
                if tot > b_sc:
                    b_sc, b_tag, b_T = tot, tag, T_c
            return b_sc, b_tag, b_T, b_seated, b_other

        best_sc, best_tag, best_T, best_seated_sc, best_other_sc = _score_all()

        # Complementary oblique wrist view on non-empty disagreement (e.g. gripper shadow across the pocket).
        if (
            best_tag not in ("seated", "empty")
            and view_ev.get("ok")
            and "az_deg" in view_ev
            and not self.sim.done()
        ):
            az1 = math.radians(float(view_ev["az_deg"]))
            view_ev2 = self.observe_bolt_axis_with_wrist(
                f"verify_{seat}_alt",
                seat_p + np.array([0.0, 0.0, 0.015], dtype=np.float64),
                mid,
                elev_range=(math.radians(35.0), math.radians(55.0)),
                az_range=(az1 + 0.5 * math.pi, az1 + 1.5 * math.pi),
            )
            wframe2 = getattr(perc, "_last_wrist_frame", None)
            hmaps2 = getattr(perc, "_last_held_maps", None)
            if view_ev2.get("ok") and wframe2 is not None and hmaps2 is not None:
                evs2, arm_masks2 = self._verification_view_evidences(
                    fpose_v, provider, perc, wframe2, hmaps2, exclude_pids={part}
                )
                if "wrist" in evs2:
                    evs["wrist2"] = evs2["wrist"]
                    if "wrist" in arm_masks2:
                        arm_masks_full["wrist2"] = arm_masks2["wrist"]
                    d_w2 = max(float(np.linalg.norm(evs["wrist2"].T[:3, 3] - T_seated[:3, 3])), 0.1)
                    view_weights["wrist2"] = min(1.0, (float(evs["wrist2"].K[0, 0]) / d_w2) / scale_w)
                    rois, rays_roi, visible_fn = self._build_verification_rois(
                        verts,
                        evs,
                        arm_masks_full,
                        roi_poses,
                        bore_radius=bore_r,
                    )
                    best_sc, best_tag, best_T, best_seated_sc, best_other_sc = _score_all()

        if best_T is None:
            return False, {
                "observed_directly": True,
                "fresh_cad_fit": True,
                "p_in_seat": round(p_in_seat, 3),
                "sc_seat": round(best_seated_sc, 3),
                "best_sc": round(best_sc, 3),
                "best_tag": best_tag,
                "seat_margin": round(best_seated_sc - best_other_sc, 3),
                "views_used": list(evs),
                "view_ok": bool(view_ev.get("ok")),
                "failure": "pocket_empty",
            }
        Tloc = np.linalg.inv(fpose_v) @ best_T
        diag = nut_seat_geometry_diagnostics(mid, Tloc, seat)
        seat_margin = float(best_seated_sc - best_other_sc)
        ok_seat = bool(best_tag == "seated" and nut_seat_geometry_ok(mid, Tloc, seat))
        return ok_seat, {
            "observed_directly": True,
            "fresh_cad_fit": True,
            "p_in_seat": round(p_in_seat, 3),
            "sc_seat": round(best_seated_sc, 3),
            "best_sc": round(best_sc, 3),
            "best_tag": best_tag,
            "seat_margin": round(seat_margin, 3),
            "views_used": list(evs),
            "view_ok": bool(view_ev.get("ok")),
            "best_T": best_T.copy(),
            **diag,
        }

    def tracked_part_pose_world(self, part: str) -> np.ndarray | None:
        """Propagate the verified fused part-in-tool attachment to the present tool pose."""
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return None
        rel = tr.get("rel")
        if isinstance(rel, np.ndarray) and rel.shape == (4, 4):
            return self.tool_pose_world() @ rel
        samples = [
            x for x in tr.get("samples", []) if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
        ]
        if not samples:
            return None
        newest = max(samples, key=lambda x: float(x.get("exposure_time", float("-inf"))))
        return self.tool_pose_world() @ np.linalg.inv(newest["tool_pose"]) @ newest["part_pose"]

    @staticmethod
    def _pose_rotation_block(R: np.ndarray) -> np.ndarray:
        out = np.zeros((6, 6))
        out[:3, :3] = R
        out[3:, 3:] = R
        return out

    @classmethod
    def _covariance_world_to_tool(cls, covariance: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        """Small-error object-pose covariance expressed in the rigid tool/attachment frame."""
        A = cls._pose_rotation_block(np.asarray(tool_pose, dtype=np.float64)[:3, :3])
        return A.T @ np.asarray(covariance, dtype=np.float64) @ A

    @classmethod
    def _covariance_tool_to_world(cls, covariance: np.ndarray, tool_rotation: np.ndarray) -> np.ndarray:
        A = cls._pose_rotation_block(np.asarray(tool_rotation, dtype=np.float64))
        return A @ np.asarray(covariance, dtype=np.float64) @ A.T

    def update_grasp_covariance(self, part: str) -> np.ndarray | None:
        """Fuse repeated rigid-attachment exposures in the attachment frame.

        World-frame covariances from different wrist orientations must not be averaged directly:
        rotating one hand-frame uncertainty into many world directions creates artificial spread.
        The rigid quantity is the part-in-tool error, so both measurement covariance and empirical
        transform dispersion are fused in that frame. Symmetry aliases are quotient errors, not motion.
        """
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return None
        samples = [
            x
            for x in tr.get("samples", [])
            if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x and "measurement_covariance" in x
        ]
        if not samples:
            return None
        measurement_covs = []
        rel_samples = []
        for x in samples:
            cov = np.asarray(x["measurement_covariance"], dtype=np.float64)
            tool = np.asarray(x["tool_pose"], dtype=np.float64)
            if cov.shape != (6, 6) or tool.shape != (4, 4):
                continue
            measurement_covs.append(self._covariance_world_to_tool(cov, tool))
            rel_samples.append(np.linalg.inv(tool) @ np.asarray(x["part_pose"], dtype=np.float64))
        if not measurement_covs:
            return None
        cov = sum(measurement_covs) / len(measurement_covs)
        n = max(1, len(measurement_covs))
        fused_cov = cov / n
        all_ood_ori = all(bool(x.get("ood_held_nut_ori")) for x in samples)
        if all_ood_ori:
            # Orientation was held at the single pre-closure tabletop-manifold estimate rather
            # than independently refined across exposures: do not shrink its variance by 1/n,
            # and propagate the resting-manifold projection residual as angular uncertainty.
            fused_cov[3:6, 3:6] = cov[3:6, 3:6]
            fused_cov[:3, 3:6] = cov[:3, 3:6] / math.sqrt(float(n))
            fused_cov[3:6, :3] = cov[3:6, :3] / math.sqrt(float(n))
            ori_res = float(tr.get("pre_closure_ori_residual_rad", 0.0))
            if ori_res > 0.0:
                fused_cov[3:6, 3:6] = fused_cov[3:6, 3:6] + (ori_res**2) * np.eye(3)
        if len(rel_samples) > 1:
            parts = getattr(self, "scene_parts", dict)()
            mid = parts.get(part, ("nut", None, None))[0] if isinstance(parts, dict) else "nut"
            reference = np.eye(4)
            reference[:3, 3] = np.median([x[:3, 3] for x in rel_samples], axis=0)
            medoid = symmetry_medoid_rotation([x[:3, :3] for x in rel_samples], mid)
            reference[:3, :3] = medoid if medoid is not None else rel_samples[-1][:3, :3]
            errors = [quotient_part_error(x, reference, mid) for x in rel_samples]
            deviations = np.column_stack(
                [
                    np.array([x[:3, 3] - reference[:3, 3] for x in rel_samples], dtype=np.float64),
                    np.array([e[1] for e in errors], dtype=np.float64),
                ]
            )
            empirical = np.cov(deviations.T)
            # Dispersion across repeated measurements estimates noise in each measurement. The
            # fused attachment uses their robust centre, so its standard error scales down with
            # the number of independent exposures rather than retaining one sample's full spread.
            fused_cov = fused_cov + 0.5 * (empirical + empirical.T) / len(rel_samples)
        fused_cov = fused_cov + 1e-12 * np.eye(6)
        vals, vecs = np.linalg.eigh(0.5 * (fused_cov + fused_cov.T))
        fused_cov = (vecs * np.maximum(vals, 0.0)) @ vecs.T
        tr["attachment_covariance"] = fused_cov.tolist()
        tr["world_covariance_sample_count"] = len(measurement_covs)
        return fused_cov

    def verify_grasp_co_motion(self, part: str) -> bool:
        """Verify support separation plus rigid part/tool co-motion over the checked lift."""
        tr = self.grasp_tracking.get(part)
        samples = list(tr["samples"]) if tr is not None else []
        if tr is None or not samples:
            self.grasp_evidence[part] = {"verified": False, "sample_count": len(samples)}
            return False
        parts = self.scene_parts()
        if part not in parts:
            self.grasp_evidence[part] = {
                "verified": False,
                "sample_count": len(samples),
                "failure": "part unobserved",
            }
            return False
        _mid, _T, scene_cov = parts[part]
        measurement_covs = [
            np.asarray(x["measurement_covariance"], dtype=np.float64)
            for x in samples
            if isinstance(x, dict)
            and "measurement_covariance" in x
            and np.asarray(x["measurement_covariance"]).shape == (6, 6)
        ]
        cov = (sum(measurement_covs) / len(measurement_covs)) if measurement_covs else scene_cov
        pos_tol = max(0.010, grasp_pose_slack_m(cov))
        # Orientation covariance in the current perception stand-in is large; translation co-motion
        # over a 150 mm lift is therefore the decisive measurement, with rotation as a loose check.
        rot_cov = (
            float(max(np.diag(np.asarray(cov, dtype=np.float64))[3:], default=0.0))
            if np.asarray(cov).shape == (6, 6)
            else 0.0
        )
        rot_tol = max(0.50, 3.0 * math.sqrt(max(rot_cov, 0.0)) / math.sqrt(max(len(samples), 1)))
        if isinstance(samples[0], dict):
            fused_translation = np.median([x["translation"] for x in samples], axis=0)
            fused_rotvec = np.median([x["rotvec"] for x in samples], axis=0)
            mean_rerr = float(np.linalg.norm(fused_rotvec))
            mean_terr = float(np.linalg.norm(fused_translation))
            translation_errors = [float(x["terr"]) for x in samples]
            rotation_errors = [float(x["rerr"]) for x in samples]
            # The pre-closure transform is only the initial attachment measurement. During-lift
            # co-motion exposures provide independent part-in-tool transforms; their median corrects
            # millimetre-scale static-pose bias before precision insertion. Rotation is fused by a
            # symmetry-aware medoid without treating hex/flip aliases as motion. Verification still
            # compares those exposures with the pre-closure attachment: a constant transform offset
            # can be a false held hypothesis, so transform self-consistency alone is not evidence.
            rel_samples = [
                np.linalg.inv(x["tool_pose"]) @ x["part_pose"]
                for x in samples
                if "tool_pose" in x and "part_pose" in x and not x.get("ood_held_nut_ori")
            ]
            if rel_samples and "rel" in tr:
                tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rel_samples], axis=0)
                rel_rotations = [x[:3, :3] for x in rel_samples]
                fused_rotation = symmetry_medoid_rotation(rel_rotations, _mid)
                if fused_rotation is not None:
                    tr["rel"][:3, :3] = fused_rotation
                    distances = [quotient_rotation_distance(fused_rotation, R, _mid) for R in rel_rotations]
                    tr["rel_rotation_spread"] = float(max(distances, default=0.0))
                rel_translation_array = np.array([x[:3, 3] for x in rel_samples])
                tr["rel_translation_spread"] = np.cov(rel_translation_array.T).tolist()
                tr["rel_translation_sample_count"] = len(rel_samples)
            self.update_grasp_covariance(part)
        else:
            mean_terr = float(np.median([x[0] for x in samples]))
            mean_rerr = float(np.median([x[1] for x in samples]))
            translation_errors = [float(x[0]) for x in samples]
            rotation_errors = [float(x[1]) for x in samples]
        if cov is None or not np.asarray(cov).size:
            measurement_margin = POSE_MARGIN_M
        else:
            c = np.asarray(cov, dtype=np.float64)
            measurement_margin = 3.0 * math.sqrt(max(float(c[0, 0]), float(c[1, 1]), 0.0))
        pos_tol = max(0.010, PINCH_POSE_ALLOWANCE_M + 1.25 * measurement_margin / math.sqrt(len(samples)))
        final_good = mean_terr <= pos_tol and mean_rerr <= rot_tol
        # Unified off-centre contact-pivot co-motion check: when the gripped CAD contact region
        # is offset from the part's body origin (e.g. a leaning bolt pivoting around its gripped
        # hex head on lift), verify that the gripped contact centroid stays rigidly inside the
        # compiled pad envelope and consistent across suspended samples.
        if not final_good and isinstance(samples[0], dict) and "rel" in tr and _mid in PARTS:
            rel_samples_c = [
                np.linalg.inv(x["tool_pose"]) @ x["part_pose"]
                for x in samples
                if "tool_pose" in x and "part_pose" in x
            ]
            if rel_samples_c:
                pts_loc = part_hull_points(_mid)
                pad_half_z = float(np.max(np.abs(pad_box_collision_data()["vertices"][:, 2])))
                rel_ref = np.asarray(tr["rel"], dtype=np.float64)
                pts_ref = pts_loc @ rel_ref[:3, :3].T + rel_ref[:3, 3]
                # Continuous pad-proximity weighting finds the gripped CAD region even for wide
                # hex heads (e.g. M30 bolt) whose corner vertices lie past +/-PAD_HALF_WIDTH_Y,
                # while keeping symmetric centred parts (nuts/washers) at contact_local ~ 0.
                d2_pinch = np.sum(pts_ref**2, axis=1)
                w_pad = np.exp(-0.5 * d2_pinch / max(pad_half_z**2, 1e-6))
                w_sum = float(np.sum(w_pad))
                contact_local = (
                    np.sum(pts_loc * w_pad[:, None], axis=0) / w_sum
                    if w_sum > 1e-12
                    else np.zeros(3, dtype=np.float64)
                )
                if float(np.linalg.norm(contact_local)) > PAD_HALF_WIDTH_Y:
                    contact_pts_tool = np.array(
                        [r_s[:3, :3] @ contact_local + r_s[:3, 3] for r_s in rel_samples_c]
                    )
                    contact_med = np.median(contact_pts_tool, axis=0)
                    contact_spread = float(np.max(np.linalg.norm(contact_pts_tool - contact_med, axis=1)))
                    if float(np.linalg.norm(contact_med)) <= pad_half_z and contact_spread <= pos_tol:
                        final_good = True
        separated = self.support_separation_m(part) > grasp_pose_slack_m(cov)
        # Aperture is independent proprioceptive evidence. A wrist false positive can co-move with
        # an empty hand, but a fully closed empty gripper cannot contain the measured part width.
        aperture_consistent = True
        measured_gap = None
        aperture_width = None
        aperture_slack = None
        sim = getattr(self, "sim", None)
        if sim is not None and hasattr(sim, "gripper") and isinstance(tr.get("rel"), np.ndarray):
            aperture_width = pad_contact_part_width(_mid, tr["rel"])
            measured_gap = gap_for_g2f_cmd(float(sim.gripper()))
            attachment_cov = tr.get("attachment_covariance")
            aperture_cov = (
                np.asarray(attachment_cov, dtype=np.float64)
                if attachment_cov is not None and np.asarray(attachment_cov).shape == (6, 6)
                else cov
            )
            aperture_slack = aperture_slack_m(aperture_cov)
            if tr.get("close_cmd") is not None:
                from brain.perception.tracker_model import stall_gap_llr

                llr_sg, _ = stall_gap_llr(
                    float(sim.gripper()), float(tr["close_cmd"]), aperture_width, aperture_width
                )
                aperture_consistent = bool(llr_sg > -2.0 and measured_gap <= aperture_width + aperture_slack)
            else:
                aperture_consistent = (
                    aperture_width - GRASP_CONTACT_COMPRESSION_M - aperture_slack
                    <= measured_gap
                    <= aperture_width + aperture_slack
                )
        ok = separated and final_good and aperture_consistent
        self.grasp_evidence[part] = {
            "verified": bool(ok),
            "rel": tr["rel"].copy(),
            "support_separation": self.support_separation_m(part),
            "co_motion_fraction": (1.0 if final_good else 0.0),
            "aperture_consistent": aperture_consistent,
            "measured_aperture_gap": measured_gap,
            "aperture_part_width": aperture_width,
            "aperture_slack": aperture_slack,
            "sample_count": len(samples),
            "max_translation_error": max(translation_errors, default=float("inf")),
            "max_rotation_error": max(rotation_errors, default=float("inf")),
            "fused_translation_error": mean_terr,
            "fused_rotation_error": mean_rerr,
            "rel_translation_spread": tr.get("rel_translation_spread"),
            "rel_translation_sample_count": tr.get("rel_translation_sample_count", 0),
            "last_translation_error": translation_errors[-1] if translation_errors else float("inf"),
            "last_rotation_error": rotation_errors[-1] if rotation_errors else float("inf"),
            "position_tolerance": pos_tol,
            "rotation_tolerance": rot_tol,
        }
        tr["active"] = False
        return bool(ok)

    def validate_grasp_attachment(self, part: str) -> bool:
        """Re-test the measured part-in-tool transform; clear belief when attachment is lost."""
        ev = self.grasp_evidence.get(part)
        poses = self.scene_parts()
        if part not in poses:
            self.grasp_evidence.pop(part, None)
            return False
        if not ev or not ev.get("verified"):
            return False
        if getattr(self, "sim", None) is None:
            Tpart = self.part_pose_world(poses[part][1])
            pred = self.tool_pose_world() @ ev["rel"]
            mid, _T, cov = poses[part]
        else:
            scene, Ttool = self.observed_scene_and_tool_pose()
            scene_parts = object_poses(scene)
            if part not in scene_parts:
                ev["verified"] = False
                return False
            mid, _Tpart_scene, cov = scene_parts[part]
            pred = Ttool @ ev["rel"]
            measured = self._posterior_part_measurement(scene, part, mid, prediction=pred, prefer_hand=True)
            if measured is None:
                ev["verified"] = False
                return False
            Tpart, cov, _mode = measured
        terr, _rotvec, rerr = quotient_part_error(Tpart, pred, mid)
        ok = terr <= max(0.012, grasp_pose_slack_m(cov)) and rerr <= 0.55
        if not ok:
            ev["verified"] = False
        return bool(ok)

    def move_pinch(
        self,
        p_world,
        R_tool,
        gripper: float,
        pos_tol: float = 0.0015,
        ori_tol: float = 0.04,
        max_lin: float = 0.22,
        max_ang: float = 2.0,
        collision_context: dict | None = None,
        velocity_field_fn=None,
    ) -> MoveResult:
        """Servo the pinch point with a contractive pose-error field, rate-limited per control period."""
        Ttgt = self.tcp_target_for_pinch(p_world, R_tool)
        # Progress-based completion: compare measured error reduction with the contraction the
        # field commanded over a sliding window. There is no extrapolated wall/simulated-clock
        # deadline.
        # The window is the time the field needs to command one resolvable progress increment.
        # Two consecutive bad windows are required (hysteresis), so a single noisy or transitioning
        # measurement does not fail a still-progressing motion. The window is anchored to its start,
        # not to whichever control tick happens to cross one second.
        noise_norm = COMMANDED_PROGRESS_RESOLUTION_M / max(
            max_lin, 1e-9
        ) + COMMANDED_PROGRESS_RESOLUTION_RAD / max(max_ang, 1e-9)
        # In the normalized error coordinates one dimension can contract at most at unit rate
        # (error/rate-limit). The window is therefore the time needed to command one measurement-
        # resolvable normalised increment in the slowest single-dimensional case.
        progress_window_s = max(2.0 * self.sim.PERIOD, noise_norm)
        window_start = None
        window_err0 = 0.0
        window_expected = 0.0
        stall_votes = 0
        joint_fallback = False
        q_goal = None
        try:
            from brain.symskill.sim_interface import robot_limits_ok

            q_now = self.sim.q()
            branches = [q for q in ur_ik.ik_tcp_all(Ttgt) if robot_limits_ok(q)]
            if branches and collision_context is not None:
                if collision_context.get("fixture_pose") is not None:
                    free_branches = [
                        q
                        for q in branches
                        if mujoco_fixture_robot_penetration(
                            q,
                            collision_context["fixture_pose"],
                            collision_context["gripper_opening"],
                            table_plane=collision_context["table_plane"],
                            pad_table_compliance_m=float(
                                collision_context.get("pad_table_compliance_m", 0.0)
                            ),
                        )[0]
                        == 0.0
                    ]
                    if free_branches:
                        branches = free_branches
                q_goal = ur_ik.nearest_branch(branches, q_now)[0]
        except Exception:
            q_goal = None
        last = MoveResult(False, 1e9, 1e9, "progress stall")
        rec_demos = getattr(self, "record_dq_demos", None)
        seg_times: list[float] | None = [] if rec_demos is not None else None
        seg_poses: list[np.ndarray] | None = [] if rec_demos is not None else None
        Ttgt_inv = np.linalg.inv(Ttgt) if rec_demos is not None else None
        pe0: float | None = None
        oe0: float | None = None
        seg_phase: str | None = None
        while not self.out_of_time():
            qcur = self.sim.q()
            Tcur = ur_ik.fk_tcp(qcur)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            if pe0 is None:
                pe0, oe0 = pe, oe
                dxy0 = float(np.linalg.norm(raw[:2]))
                dz0 = abs(float(raw[2]))
                is_descent = (max_lin <= 0.08) or (dz0 > 2.0 * dxy0 and oe0 < 0.15 and float(raw[2]) < 0.0)
                seg_phase = "descent" if is_descent else "transit"
            err_scalar = pe / max(max_lin, 1e-9) + oe / max(max_ang, 1e-9)
            now = self.sim.time()
            if seg_times is not None and seg_poses is not None and Ttgt_inv is not None:
                seg_times.append(float(now))
                seg_poses.append(Ttgt_inv @ Tcur)
            if window_start is None:
                window_start, window_err0, window_expected = now, err_scalar, 0.0
            last = MoveResult(False, pe, oe, "progress stall")
            if pe <= pos_tol and oe <= ori_tol:
                if (
                    rec_demos is not None
                    and seg_times is not None
                    and seg_poses is not None
                    and seg_phase is not None
                    and len(seg_times) >= 4
                    and ((pe0 or 0.0) >= 0.015 or (oe0 or 0.0) >= 0.15)
                ):
                    t_arr = np.asarray(seg_times, dtype=np.float64)
                    rec_demos.setdefault(seg_phase, []).append(
                        (t_arr - t_arr[0], np.asarray(seg_poses, dtype=np.float64))
                    )
                return MoveResult(True, pe, oe)
            e = self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang)
            commanded = float(np.linalg.norm(e[:3])) / max(max_lin, 1e-9) + float(
                np.linalg.norm(e[3:])
            ) / max(max_ang, 1e-9)
            window_expected += commanded
            if now - window_start >= progress_window_s - 1e-9:
                actual = window_err0 - err_scalar
                near_tolerance = (
                    pe <= pos_tol + COMMANDED_PROGRESS_RESOLUTION_M
                    and oe <= ori_tol + COMMANDED_PROGRESS_RESOLUTION_RAD
                )
                stall = window_expected > noise_norm and actual < noise_norm
                stall_votes = stall_votes + 1 if stall else 0
                req_votes = 4 if near_tolerance else 2
                if stall_votes >= req_votes:
                    if q_goal is not None and not joint_fallback:
                        joint_fallback = True
                        stall_votes = 0
                    else:
                        return MoveResult(False, pe, oe, "progress stall")
                window_start, window_err0, window_expected = now, err_scalar, 0.0
            J = ur_ik.jacobian_tcp(qcur)
            phase_vf = (
                getattr(self, "dq_diffeo_descent_field", None)
                if seg_phase == "descent"
                else getattr(self, "dq_diffeo_transit_field", None)
            )
            active_vf = (
                velocity_field_fn
                if velocity_field_fn is not None
                else (phase_vf if (phase_vf is not None and (pe > 0.003 or oe > 0.03)) else None)
            )
            if getattr(self, "use_dq_cbf_qp", False) or active_vf is not None:
                from brain.control.dq_cbf_qp import (
                    build_fixture_and_table_cbfs,
                    build_ur_singularity_cbfs,
                    dq_from_T,
                    rate_limited_dq_twist,
                    solve_dq_cbf_qp,
                )

                v_des = rate_limited_dq_twist(
                    dq_from_T(Tcur),
                    dq_from_T(Ttgt),
                    max_lin,
                    max_ang,
                    self.sim.PERIOD,
                    velocity_field_fn=active_vf,
                )
                sing_cbfs = build_ur_singularity_cbfs(qcur)
                qp_res = solve_dq_cbf_qp(J, v_des, qcur, self.sim.PERIOD, self.sim.CLAMP, sing_cbfs or None)
                dq = qp_res.dq
                if collision_context is not None:
                    step_free = self.sim._admissible_step(dq)
                    q_free_next = qcur + step_free
                    cur_gap_cbf = gap_for_g2f_cmd(float(self.sim.gripper()))
                    cand_gap_cbf = gap_for_g2f_cmd(float(gripper))
                    margin_cbf = float(collision_context.get("margin", -0.0002))

                    def _clearance_at_q(
                        q_eval: np.ndarray,
                        _cur_gap: float = cur_gap_cbf,
                        _cand_gap: float = cand_gap_cbf,
                    ) -> float:
                        p_ev = self.pinch_pos_for_q(q_eval)
                        R_ev = self.tool_rotation_for_q(q_eval)
                        cl_ev, _w = swept_fixture_clearance(
                            p_ev,
                            R_ev,
                            p_ev,
                            R_ev,
                            collision_context["fixture_xy"],
                            collision_context["fixture_yaw"],
                            _cur_gap,
                            collision_context.get("part_class"),
                            part_rel=collision_context.get("part_rel"),
                            gap1_m=_cand_gap,
                            fixture_pose=collision_context.get("fixture_pose"),
                            table_plane=collision_context["table_plane"],
                            pad_table_compliance_m=float(
                                collision_context.get("pad_table_compliance_m", 0.0)
                            ),
                        )
                        return float(cl_ev)

                    # Only engage the discrete-time VFI/CBF QP when the unconstrained DQ-log step
                    # would actually cross the obstacle margin (prevents Zeno braking at contact targets).
                    if _clearance_at_q(q_free_next) < margin_cbf:
                        cbfs = [
                            *sing_cbfs,
                            *build_fixture_and_table_cbfs(
                                qcur,
                                _clearance_at_q,
                                activation_dist_m=0.050,
                                safety_margin_m=margin_cbf,
                                gamma=1.0 / max(self.sim.PERIOD, 1e-6),
                            ),
                        ]
                        if cbfs:
                            qp_res = solve_dq_cbf_qp(J, v_des, qcur, self.sim.PERIOD, self.sim.CLAMP, cbfs)
                            dq = qp_res.dq
            else:
                dq = J.T @ np.linalg.solve(J @ J.T + 0.01**2 * np.eye(6), e)
            if joint_fallback and q_goal is not None:
                qerr = np.asarray(q_goal, dtype=np.float64) - qcur
                qmax = float(np.abs(qerr).max()) if len(qerr) else 0.0
                if qmax > 1e-12:
                    task_step = float(np.abs(dq).max())
                    step_scale = min(qmax, max(task_step, 0.25 * self.sim.CLAMP))
                    dq = qerr * (step_scale / qmax)
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            qnext = qcur + step
            if collision_context is not None:
                # Gate the candidate joint motion before sending it. The gripper aperture is the
                # commanded aperture for this candidate; opening can only lag smaller, never larger.
                # Restart every segment at measured joints/aperture. The previous command is not
                # state: joint servo lag and gripper contact can leave it millimetres from truth.
                cur_p = self.pinch_pos_for_q(qcur)
                cur_R = self.tool_rotation_for_q(qcur)
                cur_gap = gap_for_g2f_cmd(float(self.sim.gripper()))
                cand_p = self.pinch_pos_for_q(qnext)
                cand_R = self.tool_rotation_for_q(qnext)
                cand_gap = gap_for_g2f_cmd(float(gripper))
                clearance, witness = swept_fixture_clearance(
                    cur_p,
                    cur_R,
                    cand_p,
                    cand_R,
                    collision_context["fixture_xy"],
                    collision_context["fixture_yaw"],
                    cur_gap,
                    collision_context.get("part_class"),
                    part_rel=collision_context.get("part_rel"),
                    gap1_m=cand_gap,
                    fixture_pose=collision_context.get("fixture_pose"),
                    table_plane=collision_context["table_plane"],
                    pad_table_compliance_m=float(collision_context.get("pad_table_compliance_m", 0.0)),
                )
                if clearance < collision_context.get("margin", -0.0002):
                    self.events.append(
                        {
                            "primitive": "swept_clearance",
                            "failure": "candidate joint path intersects fixture or table",
                            "clearance": clearance,
                            "witness": witness,
                        }
                    )
                    return MoveResult(False, pe, oe, "candidate path collision")
            self.sim._send(qnext - self.sim.target(), gripper)
            if collision_context is not None and collision_context.get("part_name") is not None:
                self.update_grasp_tracking(collision_context["part_name"])
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def current_tool_rotation(self) -> np.ndarray:
        """Current tool-mount rotation inferred from the TCP rotation convention used by tcp_target_for_pinch."""
        return ur_ik.fk_tcp(self.sim.q())[:3, :3] @ rz(math.pi / 2.0)

    def move_pinch_checked(
        self,
        p_world,
        R_tool,
        gripper: float,
        pos_tol: float = 0.0015,
        ori_tol: float = 0.04,
        max_lin: float = 0.22,
        max_ang: float = 2.0,
        part_class: str | None = None,
        sweep_margin: float = -0.0002,
        part_name: str | None = None,
        uncertainty_cov: np.ndarray | None = None,
        fresh_observation: bool = False,
        pad_table_compliance_m: float = 0.0,
    ) -> MoveResult:
        """move_pinch gated by the chance-constrained swept collision predicate."""
        if fresh_observation:
            # Contact-critical execution uses the same predicate on a newly exposed posterior,
            # not on whichever asynchronous measurement happened to be newest.
            self._wait_for_observation_after(self._sim_time())
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        p0 = self.pinch_pos_world()
        R0 = self.current_tool_rotation()
        gap = gap_for_g2f_cmd(float(gripper))
        part_rel = None
        if part_name is not None:
            # During transport the object is defined by the measured part-in-tool grasp transform.
            # The camera object hypothesis can disappear under occlusion even when that measurement
            # remains valid, so do not reconstruct carriage from object presence in the scene.
            measured = getattr(self, "grasp_tracking", {}).get(part_name, {}).get("rel")
            if measured is None:
                measured = getattr(self, "grasp_evidence", {}).get(part_name, {}).get("rel")
            if measured is not None:
                measured = np.asarray(measured, dtype=np.float64)
                part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
            elif part_name in poses:
                Tpart = poses[part_name][1]
                Rpart = Tpart[:3, :3]
                part_centre = self._world_pos(Tpart)
                part_rel = (R0.T @ Rpart, R0.T @ (part_centre - p0))
        if part_class is not None and part_rel is None:
            self.events.append(
                {
                    "primitive": "swept_clearance",
                    "failure": "carried part transform unobserved",
                    "part": part_name,
                }
            )
            return MoveResult(False, float("inf"), float("inf"), "carried part transform unobserved")
        if uncertainty_cov is None:
            uncertainty_cov = (
                self.relative_fixture_covariance(part_name, poses)
                if part_name is not None and part_name in poses
                else poses.get("fixture", (None, None, None))[2]
            )
        chance = chance_swept_fixture_clearance(
            p0,
            R0,
            np.asarray(p_world, dtype=np.float64),
            R_tool,
            fx,
            fyaw,
            gap,
            part_class,
            part_rel=part_rel,
            covariance=uncertainty_cov,
            fixture_pose=fpose,
            table_plane=tplane,
            pad_table_compliance_m=pad_table_compliance_m,
        )
        if not chance["feasible"]:
            clearance, witness = swept_fixture_clearance(
                p0,
                R0,
                np.asarray(p_world, dtype=np.float64),
                R_tool,
                fx,
                fyaw,
                gap,
                part_class,
                part_rel=part_rel,
                fixture_pose=fpose,
                table_plane=tplane,
                pad_table_compliance_m=pad_table_compliance_m,
            )
            self.events.append(
                {
                    "primitive": "swept_clearance",
                    "failure": "swept-path collision chance exceeds tolerance",
                    "collision_probability": chance["probability"],
                    "chance_eps": chance["eps"],
                    "clearance": clearance,
                    "witness": witness,
                    "target": np.asarray(p_world).tolist(),
                }
            )
            return MoveResult(False, float("inf"), float("inf"), "swept collision chance violation")
        collision_context = {
            "fixture_xy": fx,
            "fixture_yaw": fyaw,
            "part_class": part_class,
            "part_rel": part_rel,
            "margin": sweep_margin,
            "part_name": part_name,
            "fixture_pose": fpose,
            "table_plane": tplane,
            "gripper_opening": float(gripper),
            "pad_table_compliance_m": float(pad_table_compliance_m),
        }
        return self.move_pinch(
            p_world, R_tool, gripper, pos_tol, ori_tol, max_lin, max_ang, collision_context=collision_context
        )

    def _joint_path_chance_clearance(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        gripper: float,
        fx: np.ndarray,
        fyaw: float,
        part_class: str | None = None,
        part_rel: tuple[np.ndarray, np.ndarray] | None = None,
        covariance: np.ndarray | None = None,
        fixture_pose: np.ndarray | None = None,
        *,
        table_plane: tuple[np.ndarray, float],
        n_segments: int = 8,
        pad_table_compliance_m: float = 0.0,
    ) -> dict:
        """Check robot limits and chance-constrained swept clearance along a straight joint segment."""
        from brain.symskill.sim_interface import robot_limits_ok

        tplane_valid = _require_table_plane(table_plane)
        q0 = np.asarray(q0, dtype=np.float64)
        q1 = np.asarray(q1, dtype=np.float64)
        n_seg = max(1, int(n_segments))
        gap = gap_for_g2f_cmd(float(gripper))
        waypoints = [q0 + (i / n_seg) * (q1 - q0) for i in range(n_seg + 1)]
        for q_wp in waypoints[1:]:
            if not robot_limits_ok(q_wp):
                return {
                    "feasible": False,
                    "reason": "robot_limits",
                    "clearance": float("-inf"),
                    "probability": 1.0,
                    "eps": CHANCE_COLLISION_EPS,
                }
        if fixture_pose is not None:
            pen, _ = mujoco_fixture_robot_penetration(
                q1,
                fixture_pose,
                float(gripper),
                table_plane=tplane_valid,
                pad_table_compliance_m=pad_table_compliance_m,
            )
            if pen < 0.0:
                return {
                    "feasible": False,
                    "reason": "endpoint_penetration",
                    "clearance": float(pen),
                    "probability": 1.0,
                    "eps": CHANCE_COLLISION_EPS,
                }
        min_clearance = float("inf")
        max_prob = 0.0
        for i in range(n_seg):
            p_a = self.pinch_pos_for_q(waypoints[i])
            R_a = self.tool_rotation_for_q(waypoints[i])
            p_b = self.pinch_pos_for_q(waypoints[i + 1])
            R_b = self.tool_rotation_for_q(waypoints[i + 1])
            ch = chance_swept_fixture_clearance(
                p_a,
                R_a,
                p_b,
                R_b,
                fx,
                fyaw,
                gap,
                part_class,
                part_rel=part_rel,
                covariance=covariance,
                fixture_pose=fixture_pose,
                table_plane=tplane_valid,
                pad_table_compliance_m=pad_table_compliance_m,
            )
            min_clearance = min(min_clearance, float(ch["clearance"]))
            max_prob = max(max_prob, float(ch["probability"]))
            if not ch["feasible"]:
                return {
                    "feasible": False,
                    "reason": "swept_chance",
                    "clearance": min_clearance,
                    "probability": max_prob,
                    "eps": float(ch["eps"]),
                }
        return {
            "feasible": True,
            "reason": "ok",
            "clearance": min_clearance,
            "probability": max_prob,
            "eps": CHANCE_COLLISION_EPS,
        }

    def move_to_q_checked(
        self,
        q_goal,
        gripper: float,
        q_tol: float = 0.012,
        part_class: str | None = None,
        sweep_margin: float = -0.0002,
        part_name: str | None = None,
        uncertainty_cov: np.ndarray | None = None,
        n_segments: int = 8,
        pos_tol: float | None = None,
        ori_tol: float | None = None,
    ) -> MoveResult:
        """Execute a chance-checked joint-space motion without Cartesian wrist singularities."""
        q_goal = np.asarray(q_goal, dtype=np.float64)
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        p0 = self.pinch_pos_world()
        R0 = self.current_tool_rotation()
        part_rel = None
        if part_name is not None:
            measured = getattr(self, "grasp_tracking", {}).get(part_name, {}).get("rel")
            if measured is None:
                measured = getattr(self, "grasp_evidence", {}).get(part_name, {}).get("rel")
            if measured is not None:
                measured = np.asarray(measured, dtype=np.float64)
                part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
            elif part_name in poses:
                Tpart = poses[part_name][1]
                Rpart = Tpart[:3, :3]
                part_centre = self._world_pos(Tpart)
                part_rel = (R0.T @ Rpart, R0.T @ (part_centre - p0))
        if part_class is not None and part_rel is None:
            self.events.append(
                {
                    "primitive": "swept_clearance",
                    "failure": "carried part transform unobserved",
                    "part": part_name,
                }
            )
            return MoveResult(False, float("inf"), float("inf"), "carried part transform unobserved")
        if uncertainty_cov is None:
            uncertainty_cov = (
                self.relative_fixture_covariance(part_name, poses)
                if part_name is not None and part_name in poses
                else poses.get("fixture", (None, None, None))[2]
            )
        q_start = self.sim.q()
        path_check = self._joint_path_chance_clearance(
            q_start,
            q_goal,
            gripper,
            fx,
            fyaw,
            part_class=part_class,
            part_rel=part_rel,
            covariance=uncertainty_cov,
            fixture_pose=fpose,
            table_plane=tplane,
            n_segments=n_segments,
        )
        if not path_check["feasible"]:
            self.events.append(
                {
                    "primitive": "swept_clearance",
                    "failure": f"joint path check failed: {path_check['reason']}",
                    "collision_probability": path_check["probability"],
                    "chance_eps": path_check["eps"],
                    "clearance": path_check["clearance"],
                }
            )
            return MoveResult(False, float("inf"), float("inf"), f"joint path {path_check['reason']}")
        if fpose is not None:
            for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0):
                q_wp = q_start + s_wp * (q_goal - q_start)
                pen_wp, cts_wp = mujoco_fixture_robot_penetration(
                    q_wp, fpose, gripper, table_plane=tplane, check_self=True
                )
                if pen_wp < 0.0:
                    self.events.append(
                        {
                            "primitive": "swept_clearance",
                            "failure": "joint path robot/self penetration",
                            "clearance": float(pen_wp),
                            "contacts": cts_wp[:2],
                        }
                    )
                    return MoveResult(False, float("inf"), float("inf"), "joint path robot/self penetration")
        Ttgt = ur_ik.fk_tcp(q_goal)
        progress_window_s = max(4.0 * self.sim.PERIOD, 0.20)
        window_start = None
        window_qerr0 = 0.0
        stall_votes = 0
        from brain.symskill.sim_interface import robot_limits_ok

        q_trim = np.zeros_like(q_goal)
        last = MoveResult(False, 1e9, 1e9, "progress stall")
        while not self.out_of_time():
            qcur = self.sim.q()
            Tcur = ur_ik.fk_tcp(qcur)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            qerr = q_goal - qcur
            qnorm = float(np.linalg.norm(qerr))
            qmax = float(np.abs(qerr).max())
            last = MoveResult(False, pe, oe, "progress stall")
            if qmax <= q_tol or (
                pos_tol is not None and ori_tol is not None and pe <= pos_tol and oe <= ori_tol
            ):
                return MoveResult(True, pe, oe)
            now = self.sim.time()
            if window_start is None:
                window_start, window_qerr0 = now, qnorm
            elif now - window_start >= progress_window_s - 1e-9:
                if (window_qerr0 - qnorm) < 0.002 and qmax > q_tol + 0.005:
                    stall_votes += 1
                    if stall_votes >= 4:
                        return MoveResult(False, pe, oe, "progress stall")
                else:
                    stall_votes = 0
                window_start, window_qerr0 = now, qnorm
            if qmax <= 0.25:
                q_trim_cand = np.clip(q_trim + 0.30 * qerr, -0.08, 0.08)
                if robot_limits_ok(q_goal + q_trim_cand):
                    q_trim = q_trim_cand
            q_eff_err = (q_goal + q_trim) - qcur
            q_eff_max = float(np.abs(q_eff_err).max())
            max_jstep = min(0.055, 0.8 * float(self.sim.CLAMP))
            dq_cmd = q_eff_err * (max_jstep / q_eff_max) if q_eff_max > max_jstep else q_eff_err
            step = self.sim._admissible_step(dq_cmd)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            qnext = qcur + step
            cur_p = self.pinch_pos_for_q(qcur)
            cur_R = self.tool_rotation_for_q(qcur)
            cur_gap = gap_for_g2f_cmd(float(self.sim.gripper()))
            cand_p = self.pinch_pos_for_q(qnext)
            cand_R = self.tool_rotation_for_q(qnext)
            cand_gap = gap_for_g2f_cmd(float(gripper))
            clearance, witness = swept_fixture_clearance(
                cur_p,
                cur_R,
                cand_p,
                cand_R,
                fx,
                fyaw,
                cur_gap,
                part_class,
                part_rel=part_rel,
                gap1_m=cand_gap,
                fixture_pose=fpose,
                table_plane=tplane,
            )
            if clearance < sweep_margin:
                self.events.append(
                    {
                        "primitive": "swept_clearance",
                        "failure": "candidate joint path intersects fixture or table",
                        "clearance": clearance,
                        "witness": witness,
                    }
                )
                return MoveResult(False, pe, oe, "candidate path collision")
            self.sim._send(qnext - self.sim.target(), gripper)
            if part_name is not None:
                self.update_grasp_tracking(part_name)
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def hold_gripper(self, g: float, seconds: float, until=None) -> None:
        if until is None:
            self.sim.hold(g, seconds)
        else:
            self.sim.hold(g, seconds, until=until)

    def open_gripper_for_regrasp(self, *, retreat_clear: bool = True) -> bool:
        """Open jaws wide, wait one gravity free-fall settle interval, retreat clear of table occlusion, then observe."""
        self.hold_gripper(1.0, 1.2, until=lambda: float(self.sim.gripper()) >= 0.8)
        opened = float(self.sim.gripper()) >= 0.8
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if opened:
            # Physics free-fall + bounce settle duration from current pinch height above estimated table.
            drop_h = 0.20
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "q"):
                p_now = self.pinch_pos_world()
                drop_h = max(0.0, float(p_now[2]) - float(self.table_z_at(p_now[:2])))
            t_settle = max(0.45, 2.5 * math.sqrt(2.0 * drop_h / 9.81))
            self.hold_gripper(1.0, t_settle)
            if retreat_clear and provider is not None and hasattr(self.sim, "q") and drop_h < 0.14:
                p_now = self.pinch_pos_world()
                p_ret = np.array(
                    [float(p_now[0]), float(p_now[1]), float(self.table_z_at(p_now[:2])) + 0.16],
                    dtype=np.float64,
                )
                self.move_pinch_checked(p_ret, self.current_tool_rotation(), 1.0, 0.012, 0.12, 0.22)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        settled_at = self._sim_time()
        fresh = self._wait_for_observation_after(settled_at + 1e-9)
        return bool(opened and fresh)

    def scene_parts(self) -> dict:
        return object_poses(self.sim.scene())

    def scene_parts_with_existence(self) -> tuple[dict, dict]:
        scene = self.sim.scene()
        existence = {o.id: float(getattr(o, "existence_probability", 1.0)) for o in scene.objects}
        return object_poses(scene), existence

    def fixture_state(self, poses: dict) -> tuple[np.ndarray, float]:
        Tf = poses["fixture"][1]
        xy = self._world_pos(Tf)[:2]
        return xy, fixture_yaw(Tf)

    def nut_posture(self, T: np.ndarray) -> str:
        return "flat" if abs(float(T[2, 2])) > 0.65 else "on_edge"

    def rotation_error_to(self, R_tool: np.ndarray, p_world: np.ndarray) -> float:
        """Orientation error (rad) from the current TCP to a candidate tool pose."""
        Tcur = ur_ik.fk_tcp(self.sim.q())
        e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(p_world, R_tool))
        return float(np.linalg.norm(e[3:]))

    def yaw_total_cost(
        self,
        center: np.ndarray,
        yaw: float,
        fixture_xy: np.ndarray,
        fyaw: float,
        clearance_value: float | None = None,
    ) -> tuple[float, float, float]:
        """Expected cost: rotation time plus clearance risk; lexicographically risk first, then time.

        Clearance risk decays to zero at 50 mm. Inside the feasible set a 1-2 mm clearance difference
        is therefore not allowed to beat a multi-radian reorientation.
        """
        R = R_down_with_yaw(yaw)
        clearance = (
            tool_clearance(center[:2], yaw, fixture_xy, fyaw)
            if clearance_value is None
            else float(clearance_value)
        )
        rotation_time = self.rotation_error_to(R, center + np.array([0.0, 0.0, 0.15])) / ROTATION_RATE_RAD_S
        # Chance feasibility is a hard constraint imposed by the caller. Inside that feasible set
        # expected cost is motion time; clearance is reported for diagnostics/tie inspection only.
        return rotation_time, rotation_time, clearance

    @staticmethod
    def _detail_part_covariance_1sigma(
        cov: np.ndarray | None,
        part_class: str | None,
        *,
        n_views: int = 2,
        held: bool = False,
        shared: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Convert a tail-calibrated part covariance to true 1-sigma Gaussian covariance."""
        if cov is None:
            return None
        C = np.asarray(cov, dtype=np.float64)
        if C.shape != (6, 6) or not np.any(C):
            return C
        kind = PARTS.get(part_class or "", {}).get("kind", "all")
        try:
            from brain.perception import pose_distribution

            return pose_distribution.gaussian_covariance(C, kind, n_views=n_views, held=held, shared=shared)
        except Exception:
            return C

    def relative_fixture_covariance(
        self,
        part: str,
        poses: dict,
        *,
        de_tail: bool = False,
        part_class: str | None = None,
        fixture_cov_override: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Joint object-minus-fixture covariance, including camera-published cross-covariance.

        When `de_tail=False` (default, for collision chance constraints), retains the full
        collision-tail-calibrated part covariance. When `de_tail=True` (for calibrated event
        probability integrals like `P(InSeat)`), removes the fitted conformal collision-tail
        multiplier from the part covariance block via `measurement.json`.
        """
        entry = poses.get(part, (None, None, None))
        obs_mid = entry[0]
        cov = entry[2]
        evidence = getattr(self, "grasp_evidence", {}).get(part, {})
        tr = getattr(self, "grasp_tracking", {}).get(part, {})
        is_oracle_zero = cov is not None and np.asarray(cov).size > 0 and not np.any(cov)
        held_used = False
        if evidence.get("verified") and tr.get("attachment_covariance") is not None and not is_oracle_zero:
            cov = self._covariance_tool_to_world(
                np.asarray(tr["attachment_covariance"], dtype=np.float64), self.current_tool_rotation()
            )
            held_used = True
        if de_tail and cov is not None and not is_oracle_zero:
            cls_for_tail = part_class if (part_class in PARTS) else obs_mid
            cov = self._detail_part_covariance_1sigma(cov, cls_for_tail, held=held_used)
        fixture_cov = (
            fixture_cov_override
            if fixture_cov_override is not None
            else poses.get("fixture", (None, None, None))[2]
        )
        if de_tail:
            # Full 6-DoF relative pose covariance (x, y, z, roll, pitch, yaw) for 6-DoF CAD
            # seat-probability integration; do NOT zero out z/roll/pitch as 2D clearance does.
            a = (
                np.zeros((6, 6), dtype=np.float64)
                if cov is None or not np.asarray(cov).size
                else np.asarray(cov, dtype=np.float64)
            )
            b = (
                np.zeros((6, 6), dtype=np.float64)
                if fixture_cov is None or not np.asarray(fixture_cov).size
                else np.asarray(fixture_cov, dtype=np.float64)
            )
            out = 0.5 * ((a + b) + (a + b).T)
            vals, vecs = np.linalg.eigh(out)
            return (vecs * np.maximum(vals, 0.0)) @ vecs.T
        cross = None
        if fixture_cov_override is None:
            try:
                cross = scene_cross_covariance(self.sim.scene(), part, "fixture")
            except Exception:
                cross = None
        return clearance_pose_covariance(cov, fixture_cov, cross)

    def _clear_held_class_prior(self) -> None:
        sim = getattr(self, "sim", None)
        clear = getattr(sim, "clear_held_class_prior", None)
        if clear is not None:
            clear()

    def _set_held_class_prior_for_part(self, part: str) -> None:
        """Give the held tracker the bound instance's perceived class posterior.

        The posterior is runtime camera evidence carried by that instance. It is not a task-part
        name and it does not reveal which truth object was assigned in the scene.
        """
        sim = getattr(self, "sim", None)
        setter = getattr(sim, "set_held_class_prior", None) if sim is not None else None
        if setter is None:
            return
        try:
            scene = self.sim.scene()
        except (AttributeError, TypeError):
            return
        obj = self._scene_object(scene, part)
        if obj is not None:
            setter(dict(getattr(obj, "class_distribution", {}) or {}))

    def _move_pinch_or_ik(
        self,
        p: np.ndarray,
        R: np.ndarray,
        grip: float,
        fpose,
        tplane,
        *,
        pos_tol: float = 0.008,
        ori_tol: float = 0.08,
        max_lin: float = 0.24,
        max_ang: float = 1.6,
        part_class: str | None = None,
        part_name: str | None = None,
        uncertainty_cov=None,
        max_elbow: float | None = None,
    ) -> MoveResult:
        res = self.move_pinch_checked(
            p,
            R,
            grip,
            pos_tol,
            ori_tol,
            max_lin,
            max_ang,
            part_class=part_class,
            part_name=part_name,
            uncertainty_cov=uncertainty_cov,
        )
        if res.ok or not hasattr(getattr(self, "sim", None), "q"):
            return res
        from brain.symskill.sim_interface import robot_limits_ok

        q_now = self.sim.q()
        for q_s in ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p, R)), q_now):
            if not robot_limits_ok(q_s) or (max_elbow is not None and abs(float(q_s[2])) > max_elbow):
                continue
            if (
                fpose is not None
                and mujoco_fixture_robot_penetration(q_s, fpose, grip, table_plane=tplane, check_self=True)[0]
                != 0.0
            ):
                continue
            res_q = self.move_to_q_checked(
                q_s, grip, part_class=part_class, part_name=part_name, uncertainty_cov=uncertainty_cov
            )
            if res_q.ok:
                return res_q
            res = res_q
        return res

    def _ensure_descent_branch(
        self,
        high_pt: np.ndarray,
        target_pt: np.ndarray,
        R: np.ndarray,
        grip: float,
        fpose,
        tplane,
        *,
        pad_table_compliance_m: float = 0.0,
    ) -> bool:
        """Ensure current joint state at `high_pt` shares a limit-safe IK branch with `target_pt`.

        Prevents Jacobian-DLS visual-servo descents from starting on an elbow-limit dead-end
        branch (e.g. q[2] ≈ -155°) that slams into ±160° mid-descent.
        """
        if not hasattr(getattr(self, "sim", None), "q"):
            return True
        from brain.symskill.sim_interface import robot_limits_ok

        q_now = self.sim.q()
        target_sols: list[np.ndarray] = []
        for q_t in ur_ik.ik_tcp_all(self.tcp_target_for_pinch(target_pt, R)):
            if not robot_limits_ok(q_t):
                continue
            if (
                fpose is not None
                and mujoco_fixture_robot_penetration(
                    q_t,
                    fpose,
                    grip,
                    table_plane=tplane,
                    pad_table_compliance_m=pad_table_compliance_m,
                )[0]
                < 0.0
            ):
                continue
            target_sols.append(q_t)
        if not target_sols:
            return False
        if min(float(np.max(np.abs(q_t - q_now))) for q_t in target_sols) <= 0.85:
            return True

        ranked: list[tuple[float, float, np.ndarray]] = []
        for q_h in ur_ik.ik_tcp_all(self.tcp_target_for_pinch(high_pt, R)):
            if not robot_limits_ok(q_h):
                continue
            if (
                fpose is not None
                and mujoco_fixture_robot_penetration(q_h, fpose, grip, table_plane=tplane, check_self=True)[0]
                != 0.0
            ):
                continue
            best_desc = min(float(np.max(np.abs(q_t - q_h))) for q_t in target_sols)
            if best_desc <= 0.85:
                ranked.append((best_desc, float(np.linalg.norm(q_h - q_now)), q_h))
        ranked.sort(key=lambda item: (item[0], item[1]))
        for _, _, q_h in ranked:
            if self.move_to_q_checked(q_h, grip).ok:
                return True
        return False

    def _finish_checkpoint_lift(
        self, part: str, mid: str, width: float, close_cmd: float, rel_close: np.ndarray, lift_end: float
    ) -> tuple[bool, dict, np.ndarray]:
        self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end, max_exposures=1)
        ckpt = self.verify_grasp_checkpoint(part, mid, width, close_cmd, rel_close)
        tr_p = self.grasp_tracking.get(part) or {}
        rel_fin = np.asarray(tr_p.get("rel", rel_close), dtype=np.float64)
        if ckpt["ok"]:
            self.update_grasp_covariance(part)
            self.grasp_evidence[part] = {
                "verified": True,
                "rel": rel_fin.copy(),
                "close_cmd": float(close_cmd),
                "aperture_part_width": width,
                "aperture_slack": 0.014,
                "measured_aperture_gap": gap_for_g2f_cmd(float(self.sim.gripper())),
                "aperture_consistent": True,
                "grasp_checkpoint": ckpt,
            }
        return bool(ckpt["ok"]), ckpt, rel_fin

    def pinch_pos_for_q(self, q: np.ndarray) -> np.ndarray:
        """Pinch position in tabletop coordinates for an arbitrary joint configuration."""
        T = ur_ik.fk_tcp(q)
        p = T[:3, 3] + T[:3, 2] * PINCH_BEYOND_TCP
        return p + np.array([0.0, 0.0, BASE_Z])

    def tool_rotation_for_q(self, q: np.ndarray) -> np.ndarray:
        return ur_ik.fk_tcp(q)[:3, :3] @ rz(math.pi / 2.0)

    def pinch_pos_world(self) -> np.ndarray:
        """Measured pinch position in tabletop coordinates for the current TCP pose."""
        return self.pinch_pos_for_q(self.sim.q())

    def pinch_z_world(self) -> float:
        return float(self.pinch_pos_world()[2])

    def run_nut_to_seat(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        _fx, fyaw = self.fixture_state(poses)
        preferred = fyaw + math.pi / 2.0
        T = self.scene_parts()[part][1]
        if self.nut_posture(T) != "flat":
            if not self.grasp_reorient_edge_nut(part, seat=seat):
                return False
            if self.grasp_evidence.get(part, {}).get("verified") and float(self.sim.gripper()) < 0.8:
                return self.seat_nut_pocket(part, seat)
        if self.nut_posture(self.scene_parts()[part][1]) != "flat":
            return False
        return self.pick_flat_nut(part, preferred) and self.seat_nut_pocket(part, seat)


# Engine/CAD success tolerances for hex pockets (rc_engine/tasks/tabletop.py): nut centre within
# radial pocket clearance + 1 mm slack, face height within 2 mm, tilt within 10 deg, and flat yaw
# within the geometric hex-fit angle + 1 deg. These are data of the seat test, not planner tuning.
FACE_HEIGHT_TOL_M = 0.002
NUT_CENTRE_SLACK_M = 0.001
NUT_YAW_SLACK_RAD = math.radians(1.0)
STANDING_SETTLE_HOLD_S = 2.2
APERTURE_INTERPRETATION_ALLOWANCE_M = 0.001
APERTURE_CALIBRATION_ALLOWANCE_M = 0.001


def aperture_slack_m(cov: np.ndarray | None = None) -> float:
    """Aperture slack: calibration/interpolation noise plus measured object-pose covariance.

    The 1 mm calibration terms come from the MuJoCo gap-table repeatability measurements. Object
    aperture interpretation additionally inherits the perceived pose covariance; ignoring it would
    reject feasible contact solely because perception uncertainty was large.
    """
    return (
        APERTURE_INTERPRETATION_ALLOWANCE_M + APERTURE_CALIBRATION_ALLOWANCE_M + pose_uncertainty_margin(cov)
    )


def grasp_pose_slack_m(cov: np.ndarray | None = None) -> float:
    """Pad-relative pose slack from pinch calibration and measured object-pose uncertainty."""
    return PINCH_POSE_ALLOWANCE_M + pose_uncertainty_margin(cov)


def hex_fit_yaw(part_across_flats: float, pocket_across_flats: float) -> float:
    """Largest centred yaw error clearing a hex pocket, identical to the engine CAD formula."""
    corner = part_across_flats / math.sqrt(3.0)
    apothem = 0.5 * pocket_across_flats
    return max(0.0, math.radians(30.0) - math.acos(min(1.0, apothem / corner)))


def nut_seat_geometry_diagnostics(part_class: str, T_world: np.ndarray, seat_id: str) -> dict:
    """Measured components of the exact hex-pocket seat test."""
    part = PARTS[part_class]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    pos = np.asarray(T_world, dtype=np.float64)[:3, 3]
    R = np.asarray(T_world, dtype=np.float64)[:3, :3]
    tilt = math.acos(min(1.0, max(-1.0, abs(float(R[2, 2])))))
    centre = np.asarray(seat["xy"], dtype=np.float64)
    clearance = 0.5 * (float(seat["flats_m"]) - float(part["across_flats"]))
    centre_error = float(np.linalg.norm(pos[:2] - centre))
    z_rest = float(seat["floor_z"]) + 0.5 * float(part["thickness"])
    z_error = float(pos[2] - z_rest)
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    yaw_err = (yaw - (math.pi / 2.0)) % (math.pi / 3.0)  # pocket flat normal is fixture-local +y
    yaw_err = float(min(yaw_err, math.pi / 3.0 - yaw_err))
    yaw_limit = float(hex_fit_yaw(float(part["across_flats"]), float(seat["flats_m"])) + NUT_YAW_SLACK_RAD)
    return {
        "centre_error": centre_error,
        "centre_limit": float(clearance + NUT_CENTRE_SLACK_M),
        "z": float(pos[2]),
        "z_rest": float(z_rest),
        "z_error": z_error,
        "z_limit": float(FACE_HEIGHT_TOL_M),
        "tilt": float(tilt),
        "tilt_limit": float(UPRIGHT_TILT_RAD),
        "yaw_error": yaw_err,
        "yaw_limit": yaw_limit,
        "valid_target": bool(
            part["kind"] == "nut" and seat["kind"] == "hex_pocket" and fitting_seat(part_class, seat_id)
        ),
    }


def nut_seat_geometry_ok(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """Exact geometric hex-pocket seat test using CAD dimensions and the engine's tolerances."""
    d = nut_seat_geometry_diagnostics(part_class, T_world, seat_id)
    return bool(
        d["valid_target"]
        and d["tilt"] <= d["tilt_limit"]
        and d["centre_error"] <= d["centre_limit"]
        and abs(d["z_error"]) <= d["z_limit"]
        and d["yaw_error"] <= d["yaw_limit"]
    )


_POCKET_VOID_CACHE: dict[str, dict] = {}


def pocket_void_collision_data(seat_id: str) -> dict:
    """Convex CAD pocket void: vertical hex prism plus its linear mouth frustum."""
    if seat_id in _POCKET_VOID_CACHE:
        return _POCKET_VOID_CACHE[seat_id]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    flats = float(seat["flats_m"])
    chamfer = 0.004
    z_mouth = float(seat["top_z"]) - chamfer
    verts = []
    for z, fl in (
        (float(seat["floor_z"]), flats),
        (z_mouth, flats),
        (float(seat["top_z"]), flats + 2.0 * chamfer),
    ):
        for x, y in regular_hex_vertices(fl):
            verts.append([x + float(seat["xy"][0]), y + float(seat["xy"][1]), z])
    _POCKET_VOID_CACHE[seat_id] = convex_collision_data(np.asarray(verts, dtype=np.float64))
    return _POCKET_VOID_CACHE[seat_id]


def part_occupies_seat_geometry(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """True when the oriented part collision hull overlaps the chamfered CAD pocket void."""
    T = np.asarray(T_world, dtype=np.float64)
    shape = transform_convex_data(part_hull_collision_data(part_class), T[:3, :3], T[:3, 3])
    void = pocket_void_collision_data(seat_id)
    return bool(sat_convex_clearance(shape, void) < -1e-9)


# ---------------------------------------------------------------------------
# Hand-owned symbolic interface over the existing FF/A* planner
# ---------------------------------------------------------------------------


def make_operators():
    """Hand-owned operator schemas in the planner's Operator shape (no invented vocabulary)."""
    from brain.symskill.planner import Operator

    nut_classes = frozenset(k for k, v in PARTS.items() if v["kind"] == "nut")
    seat_classes = frozenset(k for k, v in FIXTURE_SEATS_LOCAL.items() if v["kind"] == "hex_pocket")
    return [
        Operator(
            "pick_flat_nut",
            "pick",
            ("?o",),
            {"?o": nut_classes},
            frozenset({("GripperOpen", ()), ("GraspableFlat", ("?o",)), ("Posture", ("?o", "flat"))}),
            frozenset({("Holding", ("?o", "flat_nut"))}),
            frozenset({("GripperOpen", ()), ("GraspableFlat", ("?o",)), ("AtTable", ("?o",))}),
            0,
            {"hand": 1},
        ),
        Operator(
            "grasp_reorient_edge_nut_direct",
            "pick",
            ("?o", "?s"),
            {"?o": nut_classes, "?s": seat_classes},
            frozenset(
                {
                    ("GripperOpen", ()),
                    ("Posture", ("?o", "on_edge")),
                    ("FitsSeat", ("?o", "?s")),
                    ("SeatAvailableFor", ("?o", "?s")),
                    ("DirectEdgeGraspPreferred", ("?o", "?s")),
                }
            ),
            frozenset({("Holding", ("?o", "flat_nut"))}),
            frozenset({("GripperOpen", ()), ("Posture", ("?o", "on_edge")), ("AtTable", ("?o",))}),
            0,
            {"hand": 1},
        ),
        Operator(
            "reorient_edge_nut_flat",
            "reorient",
            ("?o",),
            {"?o": nut_classes},
            frozenset({("GripperOpen", ()), ("Posture", ("?o", "on_edge"))}),
            frozenset({("Posture", ("?o", "flat")), ("GraspableFlat", ("?o",))}),
            frozenset({("Posture", ("?o", "on_edge"))}),
            0,
            {"hand": 1},
        ),
        Operator(
            "seat_nut_pocket",
            "place",
            ("?o", "?s"),
            {"?o": nut_classes, "?s": seat_classes},
            frozenset(
                {
                    ("Holding", ("?o", "flat_nut")),
                    ("SeatAvailableFor", ("?o", "?s")),
                    ("FitsSeat", ("?o", "?s")),
                }
            ),
            frozenset({("GripperOpen", ()), ("InSeat", ("?o", "?s"))}),
            frozenset({("Holding", ("?o", "flat_nut")), ("SeatAvailableFor", ("?o", "?s"))}),
            0,
            {"hand": 1},
        ),
    ]


def fitting_seat(part_class: str, seat_id: str) -> bool:
    return part_class.startswith("nut_") and seat_id == "hex_" + part_class.removeprefix("nut_")


class HybridSymbolicExecutor:
    """Closed-loop schema executor: perceive hand-owned atoms, plan with the shared FF/A* planner,
    execute geometry-checked primitives, then perceive again. Continuous parameters remain in
    HybridExecutor; symbolic schemas remain owned and auditable."""

    def __init__(
        self,
        sim,
        goals: dict[str, str] | None = None,
        budget_s: float | None = None,
        ordered: bool = False,
        goal_specifications=None,
        goal_frames: dict | None = None,
    ):
        self.driver = HybridExecutor(sim, budget_s, goal_frames=goal_frames)
        self.sim = sim
        self.goal_seats = dict(goals or {})
        self.goal_specifications = tuple(goal_specifications) if goal_specifications is not None else None
        self.bindings = []
        self.binding_history: list[dict] = []
        self._bound_classes: dict[str, str] = {}
        self._binding_locked = False
        self.ordered = bool(ordered)
        self.operators = make_operators()
        self.actions: list[dict] = []
        self.events: list[dict] = []

    def _binding_expected_cost(self, scene, obj, seat: str) -> float:
        """Continuous surrogate for planner cost: travel distance, posture recovery and uncertainty."""
        try:
            poses = object_poses(scene)
            fx, fyaw = self.driver.fixture_state(poses)
            seat_xy = seat_world_pos(fx, fyaw, seat)
            xy = float(np.linalg.norm(obj.pose.to_matrix()[:3, 3][:2] - seat_xy[:2]))
        except Exception:
            xy = 0.0
        posture_penalty = 0.0
        try:
            if self.driver.nut_posture(obj.pose.to_matrix()) == "edge":
                posture_penalty = 0.10
        except Exception:
            pass
        cov = np.asarray(getattr(obj, "pose_covariance", np.zeros((6, 6))), dtype=np.float64)
        uncertainty = math.sqrt(max(float(np.trace(cov[:3, :3])), 0.0)) if cov.shape == (6, 6) else 0.0
        return xy + posture_penalty + uncertainty

    def _refresh_goal_binding(self, only_parts: set[str] | None = None) -> None:
        """Re-bind all unseated, unheld goals probabilistically over the current perceived scene."""
        if self.goal_specifications is None:
            return
        from brain.symskill.goal_binding import (
            _normalized_distribution,
            bind_goal_instances,
            expand_quantified_goals,
        )

        scene = self.sim.scene()

        def _log_binding(b, rebound_from=None):
            obj = next((o for o in scene.objects if o.id == b.object_id), None) if b.object_id else None
            rec = {
                "goal_index": b.goal_index,
                "target_class": b.target_class,
                "seat": b.seat,
                "object_id": b.object_id,
                "posterior": b.posterior,
                "class_probability": b.class_probability,
                "existence": b.existence,
                "assignment_confidence": b.assignment_confidence,
                "expected_cost": b.expected_cost,
                "alternatives": [dict(a.__dict__) for a in b.alternatives],
                "object_pose": (obj.pose.to_matrix().tolist() if obj is not None else None),
            }
            if rebound_from is not None:
                rec["rebound_from"] = rebound_from
            self.binding_history.append(rec)

        def _expand_specs_with_flags() -> tuple[list, list[bool]]:
            expanded_all: list = []
            from_all: list[bool] = []
            for raw_spec in self.goal_specifications:
                is_all = getattr(raw_spec, "quantifier", "one") == "all"
                for item in expand_quantified_goals([raw_spec], scene):
                    expanded_all.append(replace(item, order=len(expanded_all)))
                    from_all.append(is_all)
            return expanded_all, from_all

        established = getattr(self, "_established_goal_classes", None)
        if established is None:
            established = {}
            self._established_goal_classes = established

        if not self.bindings:
            self._expanded_goal_specs, self._expanded_from_all = _expand_specs_with_flags()
            new_bindings = list(
                bind_goal_instances(
                    self.goal_specifications,
                    scene,
                    cost_of=lambda obj, seat: self._binding_expected_cost(scene, obj, seat),
                )
            )
            for b in new_bindings:
                is_quant_all = (
                    self._expanded_from_all[b.goal_index]
                    if b.goal_index < len(self._expanded_from_all)
                    else False
                )
                obj_b = next((o for o in scene.objects if o.id == b.object_id), None) if b.object_id else None
                is_on_edge_nut = (
                    obj_b is not None
                    and PARTS.get(b.target_class, {}).get("kind") == "nut"
                    and hasattr(self.driver, "nut_posture")
                    and self.driver.nut_posture(obj_b.pose.to_matrix()) != "flat"
                )
                if (
                    not is_quant_all
                    and not is_on_edge_nut
                    and b.object_id is not None
                    and b.assignment_confidence >= 0.5
                    and b.class_probability >= 0.5
                ):
                    established[b.goal_index] = (b.target_class, b.seat)
                _log_binding(b)
        else:
            expanded_specs = getattr(self, "_expanded_goal_specs", None)
            expanded_from_all = getattr(self, "_expanded_from_all", None)
            if not expanded_specs or expanded_from_all is None:
                expanded_specs, expanded_from_all = _expand_specs_with_flags()
                self._expanded_goal_specs = expanded_specs
                self._expanded_from_all = expanded_from_all
            pinned_ids, pinned_seats, specs_to_rebind, indices_to_rebind = set(), set(), [], []
            for idx, b in enumerate(self.bindings):
                spec_b = (
                    expanded_specs[b.goal_index]
                    if b.goal_index < len(expanded_specs)
                    else self.goal_specifications[b.goal_index]
                )
                is_pinned = b.object_id is not None and (
                    self._seat_state(b.object_id, b.seat)
                    or self._holding_state(b.object_id)
                    or (only_parts is not None and b.object_id not in only_parts)
                )
                if is_pinned:
                    pinned_ids.add(b.object_id)
                    if b.seat and b.seat != "tray" and not spec_b.on_kind:
                        pinned_seats.add(b.seat)
                else:
                    is_qa = (
                        expanded_from_all[b.goal_index] if b.goal_index < len(expanded_from_all) else False
                    )
                    est_b = established.get(b.goal_index)
                    if (
                        not is_qa
                        and est_b is not None
                        and getattr(spec_b, "target_class", None) is None
                        and est_b[0] in PARTS
                        and est_b[1] in FIXTURE_SEATS_LOCAL
                        and len(self.bindings) > 1
                    ):
                        spec_b = replace(spec_b, target_class=est_b[0], seat=est_b[1])
                    specs_to_rebind.append(spec_b)
                    indices_to_rebind.append(idx)
            if not specs_to_rebind:
                return
            filtered_scene = replace(scene, objects=tuple(o for o in scene.objects if o.id not in pinned_ids))
            rebound = bind_goal_instances(
                specs_to_rebind,
                filtered_scene,
                cost_of=lambda obj, seat: self._binding_expected_cost(filtered_scene, obj, seat),
                occupied_seats=pinned_seats,
            )
            new_bindings = list(self.bindings)
            rebind_set = set(indices_to_rebind)
            claimed_classes = {
                nb.target_class
                for i_nb, nb in enumerate(new_bindings)
                if i_nb not in rebind_set and nb.object_id is not None
            } | {rb_o.target_class for rb_o in rebound if rb_o.object_id is not None}
            unclaimed_old = [
                (new_bindings[i_nb].target_class, new_bindings[i_nb].seat)
                for i_nb in indices_to_rebind
                if new_bindings[i_nb].target_class in PARTS
                and new_bindings[i_nb].target_class not in claimed_classes
            ]
            for idx, rb in zip(indices_to_rebind, rebound, strict=True):
                old = new_bindings[idx]
                updated = replace(rb, goal_index=old.goal_index)
                is_quant_all = (
                    expanded_from_all[old.goal_index]
                    if old.goal_index < len(expanded_from_all)
                    else (
                        getattr(self.goal_specifications[old.goal_index], "quantifier", "one") == "all"
                        if old.goal_index < len(self.goal_specifications)
                        else False
                    )
                )
                est = established.get(old.goal_index)
                spec_upd = (
                    expanded_specs[old.goal_index]
                    if old.goal_index < len(expanded_specs)
                    else (
                        self.goal_specifications[old.goal_index]
                        if old.goal_index < len(self.goal_specifications)
                        else None
                    )
                )
                if not is_quant_all:
                    if (
                        est is not None
                        and updated.object_id is not None
                        and (updated.target_class != est[0] or updated.seat != est[1])
                    ):
                        p_est = 0.0
                        if updated.object_id == old.object_id:
                            obj_same = next((o for o in scene.objects if o.id == updated.object_id), None)
                            if obj_same is not None:
                                p_est = float(_normalized_distribution(obj_same).get(est[0], 0.0))
                        if updated.object_id == old.object_id and p_est >= 0.15:
                            updated = replace(
                                updated, target_class=est[0], seat=est[1], class_probability=p_est
                            )
                        elif (
                            updated.object_id == old.object_id
                            and updated.class_probability >= 0.70
                            and (spec_upd is None or getattr(spec_upd, "target_class", None) is None)
                        ):
                            # Same physical track refined its class posterior under a wildcard/size-matching
                            # goal spec; adopt the refined class/seat instead of hallucinating the stale one.
                            established[old.goal_index] = (updated.target_class, updated.seat)
                        else:
                            # Do not silently switch an established comparative/spatial goal to a different-class
                            # decoy when the true target is temporarily occluded; leave unbound for active look.
                            updated = replace(updated, object_id=None, target_class=est[0], seat=est[1])
                    elif (
                        est is None
                        and updated.object_id is not None
                        and updated.assignment_confidence >= 0.5
                        and updated.class_probability >= 0.5
                        and not (
                            PARTS.get(updated.target_class, {}).get("kind") == "nut"
                            and hasattr(self.driver, "nut_posture")
                            and (
                                (
                                    obj_u := next(
                                        (o for o in scene.objects if o.id == updated.object_id), None
                                    )
                                )
                                is not None
                                and self.driver.nut_posture(obj_u.pose.to_matrix()) != "flat"
                            )
                        )
                    ):
                        established[old.goal_index] = (updated.target_class, updated.seat)
                elif updated.object_id is None:
                    if old.target_class in PARTS and old.target_class not in claimed_classes:
                        updated = replace(updated, target_class=old.target_class, seat=old.seat)
                        claimed_classes.add(old.target_class)
                        if (old.target_class, old.seat) in unclaimed_old:
                            unclaimed_old.remove((old.target_class, old.seat))
                    elif unclaimed_old:
                        u_cls, u_seat = unclaimed_old.pop(0)
                        updated = replace(updated, target_class=u_cls, seat=u_seat)
                        claimed_classes.add(u_cls)
                new_bindings[idx] = updated
                if updated.object_id != old.object_id or updated.target_class != old.target_class:
                    _log_binding(updated, rebound_from=old.object_id)

        self.bindings = new_bindings
        self.goal_seats = {b.object_id: b.seat for b in new_bindings if b.object_id is not None}
        self._bound_classes = {b.object_id: b.target_class for b in new_bindings if b.object_id is not None}
        self.driver._bound_classes = dict(self._bound_classes)

    def _active_look_for_unbound(self, *, target_pos: np.ndarray | None = None) -> bool:
        """Look again via the existing EIG active wrist view when a goal binding is unresolved."""
        if getattr(getattr(self, "sim", None), "provider", None) is None:
            newest = float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else 0.0
            if hasattr(self.sim, "wait_for_observation_after"):
                return bool(self.driver._wait_for_observation_after(newest + 1e-9))
            return False
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        bindings_list = list(getattr(self, "bindings", ()) or ())
        slot_cls = next(
            (b.target_class for b in bindings_list if b.object_id is None and b.target_class in PARTS),
            None,
        )
        if slot_cls is None:
            slot_cls = next((b.target_class for b in bindings_list if b.target_class in PARTS), "nut_m30")
        if target_pos is None:
            cands_look: list[np.ndarray] = []
            if "fixture" in poses:
                fx, fyaw = self.driver.fixture_state(poses)
                fpose = fixture_pose_world(poses)
                for b in bindings_list:
                    if b.seat in FIXTURE_SEATS_LOCAL and (
                        b.object_id is None
                        or (b.object_id, b.seat) not in getattr(self.driver, "verified_seats", {})
                    ):
                        cands_look.append(seat_world_pos(fx, fyaw, b.seat, fixture_pose=fpose))
            non_fix = [
                self.driver.part_pose_world(T)[:3, 3]
                for pid, (_m, T, _c) in poses.items()
                if pid != "fixture"
            ]
            if non_fix:
                cands_look.append(np.mean(non_fix, axis=0))
            if "fixture" in poses:
                fpose = fixture_pose_world(poses)
                for loc in ([-0.18, 0.0, 0.02], [0.0, -0.22, 0.02], [0.0, 0.22, 0.02]):
                    cands_look.append(fpose[:3, :3] @ np.array(loc, dtype=np.float64) + fpose[:3, 3])
            txy = np.array([0.48, 0.0], dtype=np.float64)
            cands_look.append(
                np.array([txy[0], txy[1], self.driver.table_z_at(txy) + 0.02], dtype=np.float64)
            )
            idx = int(getattr(self, "_active_look_cursor", 0))
            self._active_look_cursor = idx + 1
            target_pos = cands_look[idx % len(cands_look)]
        res = self.driver.observe_bolt_axis_with_wrist("active_rebind", target_pos, slot_cls)
        return bool(res.get("ok"))

    def _rebind_standing_bolt(self) -> str | None:
        self._refresh_goal_binding()
        return self.bindings[0].object_id if self.bindings else None

    def run_standing_bolt(self) -> dict:
        """Execute a standing-bolt goal with dynamic re-binding and failure-informed retries."""
        alpha, beta = 2.0, 1.0
        last_failure = None
        while not self.driver.out_of_time():
            bound_part = self._rebind_standing_bolt()
            if bound_part is None:
                self._active_look_for_unbound()
                bound_part = self._rebind_standing_bolt()
                if bound_part is None:
                    beta += 1.0
                    if alpha / (alpha + beta) < 0.25:
                        break
                    continue
            standing = self.driver.stand_bolt_in_tray(bound_part, rebind_fn=self._rebind_standing_bolt)
            if standing.get("ok"):
                return {
                    "success": True,
                    "atoms": set(),
                    "failure": None,
                    "events": self.driver.events,
                    "bindings": list(self.binding_history),
                }
            last_failure = standing.get("failure")
            beta += 1.0
            if alpha / (alpha + beta) < 0.25:
                break
        return {
            "success": False,
            "atoms": set(),
            "failure": last_failure or "stand_bolt_in_tray failed",
            "events": self.driver.events,
            "bindings": list(self.binding_history),
        }

    def _rebind_missing_goals(self, missing_ids: list[str]) -> bool:
        """Re-bind missing goals via probabilistic `_refresh_goal_binding`."""
        before = dict(self.goal_seats)
        self._refresh_goal_binding(only_parts=set(missing_ids))
        return self.goal_seats != before

    def _part_fixture_frame(
        self, T: np.ndarray, fixture_xy: np.ndarray, fyaw: float, fixture_pose: np.ndarray | None = None
    ) -> np.ndarray:
        """Part pose in fixture-local/tabletop coordinates, the frame of the CAD seat dimensions."""
        p = self.driver._world_pos(T)
        if fixture_pose is not None:
            Tworld = np.eye(4)
            Tworld[:3, :3] = T[:3, :3]
            Tworld[:3, 3] = p
            return np.linalg.inv(np.asarray(fixture_pose, dtype=np.float64)) @ Tworld
        c, sn = math.cos(fyaw), math.sin(fyaw)
        Rfix = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        out = np.eye(4)
        out[:3, :3] = Rfix.T @ T[:3, :3]
        d = p - np.array([fixture_xy[0], fixture_xy[1], 0.0])
        out[:3, 3] = Rfix.T @ d
        return out

    def _seat_state(self, part: str, seat: str) -> bool:
        if (part, seat) in getattr(self.driver, "verified_seats", {}):
            return True
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            # In camera-fed mode, task seating requires Checkpoint 2 direct wrist CAD verification
            # (or a freshly matched, non-predicted static camera observation).
            scene = self.sim.scene()
            obj = next((o for o in scene.objects if o.id == part), None)
            modes = getattr(obj, "pose_modes", ()) or () if obj is not None else ()
            if modes and bool(modes[0].get("tracked_prediction", False)):
                return False
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        if part not in poses or "fixture" not in poses:
            return False
        mid, T, _cov = poses[part]
        mid = getattr(self, "_bound_classes", {}).get(part, mid)
        if not fitting_seat(mid, seat):
            return False
        fx, fyaw = self.driver.fixture_state(poses)
        world_pos = getattr(self.driver, "_world_pos", None)
        fpose = None
        if world_pos is not None:
            Tf = np.asarray(poses["fixture"][1], dtype=np.float64).copy()
            Tf[:3, 3] = world_pos(Tf)
            fpose = Tf
        return nut_seat_geometry_ok(mid, self._part_fixture_frame(T, fx, fyaw, fpose), seat)

    def _holding_state(self, part: str) -> bool:
        """Observable grasp belief: calibrated aperture, no-load tracking, pad-relative pose and
        verified support/co-motion lift evidence.

        No private simulator contact state is used. Grasp evidence combines measured aperture
        against part width, perceived part pose relative to the pads, and the verified attachment
        lift. Compliant pads make raw finger stall ambiguous, so stall is not treated as decisive.
        """
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        tracked_fn = getattr(self.driver, "tracked_part_pose_world", None)
        tracked = tracked_fn(part) if tracked_fn is not None else None
        evidence = getattr(self.driver, "grasp_evidence", {}).get(part, {})
        use_tracked = bool(evidence.get("verified")) and tracked is not None
        bound_classes = getattr(self, "_bound_classes", {})
        if part in poses:
            mid, T, cov = poses[part]
            mid = bound_classes.get(part, mid)
        elif use_tracked:
            mid = bound_classes.get(part)
            T = tracked
            cov = getattr(self.driver, "grasp_tracking", {}).get(part, {}).get("covariance")
        else:
            return False
        # Width along the actual finger-opening axis, from the oriented collision hull and CAD
        # manifest geometry. Hex width varies between across-flats and corner-corner diameter.
        if (
            use_tracked
            and evidence.get("aperture_part_width") is not None
            and evidence.get("aperture_slack") is not None
        ):
            width = float(evidence["aperture_part_width"])
            slack = float(evidence["aperture_slack"])
        else:
            if mid is None or mid not in PARTS:
                return False
            Rpart = tracked[:3, :3] if use_tracked else T[:3, :3]
            axis = self.driver.current_tool_rotation()[:, 0]
            proj = (part_hull_points(mid) @ Rpart.T) @ axis
            width = float(np.max(proj) - np.min(proj))
            slack = aperture_slack_m(cov)
        measured_cmd = float(self.sim.gripper())
        gap = gap_for_g2f_cmd(measured_cmd)
        if not (width - GRASP_CONTACT_COMPRESSION_M - slack <= gap <= width + slack):
            return False
        centre = tracked[:3, 3] if use_tracked else self.driver._world_pos(T)
        pinch = self.driver.pinch_pos_world()
        pose_slack = grasp_pose_slack_m(cov)
        rel = evidence.get("rel") if use_tracked else None
        if isinstance(rel, np.ndarray) and rel.shape == (4, 4):
            # The pinch point is not the part centre. Compare the centre with the verified
            # part-in-tool attachment instead of requiring a millimetre-scale offset to vanish.
            expected = pinch + self.driver.current_tool_rotation() @ rel[:3, 3]
            pose_close = float(np.linalg.norm(centre - expected)) <= max(0.012, pose_slack)
        else:
            xy_close = float(np.linalg.norm(centre[:2] - pinch[:2])) <= pose_slack
            thickness = PARTS[mid].get("thickness")
            z_close = (
                thickness is None or abs(float(centre[2] - pinch[2])) <= 0.5 * float(thickness) + pose_slack
            )
            pose_close = xy_close and z_close
        if not pose_close:
            return False
        # A grasp is believed only after a lift has produced both support separation and rigid
        # part/tool co-motion. Absolute height is not evidence: a nut seated in a deep pocket is high
        # but still supported. Do not re-test that verified attachment against an asynchronous
        # camera scene: during transport its exposure predates the current encoder pose, so even a
        # correct grasp can look inconsistent. Aperture plus the propagated attachment pose above
        # remain the current evidence; verified support separation plus co-motion is the decisive
        # attachment test.
        return bool(evidence.get("verified"))

    def _order_ready(self, part: str) -> bool:
        if not self.ordered:
            return True
        order = list(self.goal_seats)
        idx = order.index(part)
        return all(self._seat_state(prior, self.goal_seats[prior]) for prior in order[:idx])

    def perceive(self) -> frozenset:
        with_existence = getattr(self.driver, "scene_parts_with_existence", None)
        if with_existence is None:
            poses = self.driver.scene_parts()
            existence = dict.fromkeys(poses, 1.0)
        else:
            poses, existence = with_existence()
        atoms = set()
        parts = set(self.goal_seats)
        seats = set(self.goal_seats.values())
        seated = {p: self._seat_state(p, s) for p, s in self.goal_seats.items()}
        grip_open = float(getattr(self.sim, "g_cmd", self.sim.gripper())) > 0.8
        if grip_open:
            atoms.add(("GripperOpen", ()))
        fpose = None
        world_pos = getattr(self.driver, "_world_pos", None)
        if "fixture" in poses and world_pos is not None:
            Tf = np.asarray(poses["fixture"][1], dtype=np.float64).copy()
            Tf[:3, 3] = world_pos(Tf)
            fpose = Tf
        table_z_fn = getattr(self.driver, "table_z_at", lambda _xy: 0.0)
        for p in parts:
            seat = self.goal_seats[p]
            if p not in poses:
                if seated[p]:
                    atoms.add(("InSeat", (p, seat)))
                elif self._holding_state(p):
                    atoms.add(("FitsSeat", (p, seat)))
                    atoms.add(("Holding", (p, "flat_nut")))
                continue
            mid, T, _cov = poses[p]
            mid = getattr(self, "_bound_classes", {}).get(p, mid)
            atoms.add(("FitsSeat", (p, seat)))
            pw = self.driver._world_pos(T)
            z_above_table = float(pw[2]) - float(table_z_fn(pw[:2]))
            holding = self._holding_state(p)
            fx, fyaw = self.driver.fixture_state(poses)
            Tfix = self._part_fixture_frame(T, fx, fyaw, fpose)
            mouth_resting = (
                not seated[p] and fitting_seat(mid, seat) and part_occupies_seat_geometry(mid, Tfix, seat)
            )
            if holding:
                atoms.add(("Holding", (p, "flat_nut")))
            else:
                posture = self.driver.nut_posture(T)
                atoms.add(("Posture", (p, posture)))
                if z_above_table < 0.055 and not seated[p]:
                    atoms.add(("AtTable", (p,)))
                if mouth_resting:
                    atoms.add(("OnSeatMouth", (p, seat)))
                # Lip resting is an explicit supported-flat state. The same pick schema can re-grasp
                # it; there is no recovery-only action or hidden retry branch.
                if posture == "flat" and not seated[p] and (z_above_table < 0.055 or mouth_resting):
                    atoms.add(("GraspableFlat", (p,)))
                if posture == "on_edge" and not seated[p] and hasattr(self.driver, "plan_edge_nut_grasp"):
                    excl_edge = getattr(self, "_excluded_edge_keys", {}).get(p)
                    edge_plan = self.driver.plan_edge_nut_grasp(
                        p, seat=seat, part_class=mid, excluded_keys=excl_edge
                    )
                    if edge_plan is not None and edge_plan.get("strategy") == "direct_seat":
                        atoms.add(("DirectEdgeGraspPreferred", (p, seat)))
            if seated[p]:
                atoms.add(("InSeat", (p, seat)))
        fx, fyaw = self.driver.fixture_state(poses)
        overlapping: dict[str, dict[str, float]] = {seat: {} for seat in seats}
        for seat in seats:
            for pname, (pmid, pT, _pcov) in poses.items():
                if pname == "fixture" or pmid not in PARTS:
                    continue
                if part_occupies_seat_geometry(pmid, self._part_fixture_frame(pT, fx, fyaw, fpose), seat):
                    overlapping[seat][pname] = float(existence.get(pname, 1.0))
        for pname, seat in getattr(self.driver, "verified_seats", {}):
            if seat in overlapping:
                overlapping[seat][pname] = 1.0

        def independent_union(probabilities) -> float:
            return float(1.0 - np.prod([1.0 - np.clip(p, 0.0, 1.0) for p in probabilities]))

        occupancy_probability = {
            seat: independent_union(parts.values()) for seat, parts in overlapping.items()
        }
        for seat in seats:
            if occupancy_probability[seat] < 0.5:
                atoms.add(("SeatEmpty", (seat,)))
        # SeatEmpty is the geometric void test. SeatAvailableFor is the planning fact: the same goal
        # part may be the sole lip occupant and can be re-grasped without treating its own presence as
        # another part blocking the seat.
        for p, seat in self.goal_seats.items():
            others = [probability for name, probability in overlapping.get(seat, {}).items() if name != p]
            if independent_union(others) < 0.5:
                atoms.add(("SeatAvailableFor", (p, seat)))
        if self.ordered:
            for pname in self.goal_seats:
                if self._order_ready(pname):
                    atoms.add(("OrderReady", (pname,)))
        return frozenset(atoms)

    def unobserved_unseated_goal_parts(self, poses: dict) -> list[str]:
        """Goal parts whose absence from the camera scene blocks progress.

        A verified seated part may remain occluded inside its pocket for the rest of the episode,
        and a verified held part is encoder-propagated through wrist occlusion. Only unseated,
        unheld goal parts need a table observation before planning can continue.
        """
        live_existence: dict[str, float] = {}
        sim = getattr(self, "sim", None)
        if sim is not None and hasattr(sim, "scene"):
            for obj in getattr(sim.scene(), "objects", ()) or ():
                live_existence[obj.id] = float(getattr(obj, "existence", 1.0))
        return [
            p
            for p, seat in self.goal_seats.items()
            if (p not in poses or live_existence.get(p, 1.0) < 0.5)
            and not self._seat_state(p, seat)
            and not self._holding_state(p)
        ]

    def goal_atoms(self) -> frozenset:
        return frozenset({("GripperOpen", ())} | {("InSeat", (p, s)) for p, s in self.goal_seats.items()})

    def action_order_allowed(self, act) -> bool:
        part = act.args.get("?o")
        return part is None or self._order_ready(part)

    def ordered_actions(self, actions):
        """Encode task goal order as planner facts: a part is manipulable only when all earlier
        goals are seated; seating one goal publishes readiness for the next goal."""
        if not self.ordered:
            return actions
        order = list(self.goal_seats)
        out = []
        for act in actions:
            part = act.args.get("?o")
            if part not in self.goal_seats:
                out.append(act)
                continue
            idx = order.index(part)
            pre = set(act.pre) | {("OrderReady", (part,))}
            add = set(act.add)
            if act.op.name == "seat_nut_pocket" and idx + 1 < len(order):
                add.add(("OrderReady", (order[idx + 1],)))
            out.append(replace(act, pre=frozenset(pre), add=frozenset(add)))
        return out

    def latest_pick_verification_event(self, part: str) -> dict | None:
        """Newest pick verification verdict, skipping later recovery/cleanup events."""
        for event in reversed(self.driver.events):
            if (
                event.get("primitive") == "pick_flat_nut"
                and event.get("part") == part
                and "co_motion_verified" in event
            ):
                return event
        return None

    def _latest_primitive_event(self, primitive: str, part: str | None) -> dict | None:
        for event in reversed(self.driver.events):
            if event.get("primitive") == primitive and (part is None or event.get("part") == part):
                return event
        return None

    def execute_action(self, act) -> bool:
        if not self.action_order_allowed(act):
            self.events.append({"failure": "ordered goal precondition violated", "action": str(act)})
            return False
        args = act.args
        part = args.get("?o")
        bound_class = getattr(self, "_bound_classes", {}).get(part) if part is not None else None
        if act.op.name in ("grasp_reorient_edge_nut_direct", "reorient_edge_nut_flat"):
            seat_arg = args.get("?s") or self.goal_seats.get(part)
            excl_edge = getattr(self, "_excluded_edge_keys", {}).get(part)
            return self.driver.grasp_reorient_edge_nut(
                part, seat=seat_arg, part_class=bound_class, excluded_keys=excl_edge
            )
        if act.op.name == "pick_flat_nut":
            poses = self.driver.scene_parts()
            _fx, fyaw = self.driver.fixture_state(poses)
            excl_yaws = getattr(self, "_excluded_pick_yaws", {}).get(part)
            return self.driver.pick_flat_nut(
                part, fyaw + math.pi / 2.0, part_class=bound_class, excluded_yaws=excl_yaws
            )
        if act.op.name == "seat_nut_pocket":
            excl_seat = getattr(self, "_excluded_seat_candidates", {}).get(part)
            return self.driver.seat_nut_pocket(
                part, args["?s"], part_class=bound_class, excluded_candidates=excl_seat
            )
        raise ValueError(f"unknown hybrid primitive {act.op.name}")

    def _is_pure_hex_nut_goals(self) -> bool:
        if not self.goal_specifications:
            return True
        for spec in self.goal_specifications:
            if spec.on_kind or spec.pose == "standing":
                return False
            if spec.seat == "tray" or spec.seat.startswith("bore") or "bore" in spec.seat:
                return False
            if spec.effective_kind() not in ("nut", "any"):
                return False
        return True

    def _is_single_standing_bolt_goal(self) -> bool:
        return bool(
            self.goal_specifications
            and len(self.goal_specifications) == 1
            and self.goal_specifications[0].seat == "tray"
            and self.goal_specifications[0].pose == "standing"
        )

    def _find_standing_bolt_id(self, washer_cls: str) -> str | None:
        """Find the best perceived standing bolt track to thread a washer onto."""
        poses = self.driver.scene_parts()
        tplane = self.driver.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        w_hole = float(PARTS.get(washer_cls, {}).get("hole", 0.034))
        cands = []
        for pid, (mid, T, _cov) in poses.items():
            if pid == "fixture" or PARTS.get(mid, {}).get("kind") != "bolt":
                continue
            Tw = self.driver.part_pose_world(T)
            ax = Tw[:3, 0] / max(float(np.linalg.norm(Tw[:3, 0])), 1e-9)
            upright_score = abs(float(np.dot(ax, n_hat)))
            if upright_score < 0.80:
                continue
            b_diam = float(PARTS[mid]["diameter"])
            fits = 1 if b_diam < w_hole + 0.002 else 0
            cands.append((fits, upright_score, float(Tw[2, 3]), pid))
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][3]

    def _place_nut_in_tray(self, part: str, part_class: str | None) -> bool:
        poses = self.driver.scene_parts()
        if part not in poses:
            return False
        fx, fyaw = self.driver.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.driver.table_plane_world()
        if not self.driver.grasp_evidence.get(part, {}).get("verified") and not self.driver.pick_flat_nut(
            part, fyaw + math.pi / 2.0, part_class=part_class, allow_on_edge=True
        ):
            return False
        close_cmd = float(
            self.driver.grasp_evidence.get(part, {}).get("close_cmd", self.sim.gripper())
        )
        mid = part_class or str(poses[part][0])
        res = self.driver.release_held_part_in_tray(
            part,
            mid,
            close_cmd,
            fx,
            fyaw,
            fpose,
            tplane,
        )
        if res.ok:
            self.driver.verified_seats[(part, "tray")] = True
            return True
        return False

    def _ensure_comparative_discovery(self) -> None:
        """Before binding a comparative/quantified goal ('nearest', 'larger', 'all'), actively survey
        unconfirmed tracks or camera-occluded obstacle shadows if fewer than 2 candidates of the
        goal's kind are confirmed yet."""
        if not self.goal_specifications or getattr(getattr(self, "sim", None), "provider", None) is None:
            return
        from brain.symskill.goal_binding import _kind_probability, _normalized_distribution

        comp_kinds: list[str] = []
        for sp in self.goal_specifications:
            if sp.size_selector is not None or sp.spatial_selector is not None or sp.quantifier == "all":
                k = sp.effective_kind()
                if k and k not in comp_kinds:
                    comp_kinds.append(k)
        if not comp_kinds:
            return

        def _confirmed_count(scene_cur, kind: str) -> int:
            n = 0
            for o in scene_cur.objects:
                if o.id == "fixture":
                    continue
                if float(getattr(o, "existence_probability", 1.0)) >= 0.70:
                    if _kind_probability(_normalized_distribution(o), kind, ()) >= 0.3:
                        n += 1
            return n

        def _inspect_overhead(pt_world: np.ndarray) -> None:
            p_view = np.array(
                [float(pt_world[0]), float(pt_world[1]), max(float(pt_world[2]) + 0.30, 0.34)],
                dtype=np.float64,
            )
            self.driver.move_pinch_checked(
                p_view, self.driver.current_tool_rotation(), 1.0, 0.012, 0.12, 0.22, 1.5
            )
            for _ in range(2):
                self.driver._wait_for_observation_after(self.driver._sim_time() + 1e-9)

        scene = self.sim.scene()
        missing_kinds = [k for k in comp_kinds if _confirmed_count(scene, k) < 2]
        if not missing_kinds:
            return

        # 1. Inspect any low-existence unconfirmed tracks that could match a missing kind.
        unconfirmed = [
            o
            for o in scene.objects
            if o.id != "fixture" and 0.02 <= float(getattr(o, "existence_probability", 0.0)) < 0.70
        ]
        unconfirmed.sort(key=lambda o: float(getattr(o, "existence_probability", 0.0)), reverse=True)
        for o in unconfirmed[:2]:
            pos = o.pose.to_matrix()[:3, 3] if hasattr(o.pose, "to_matrix") else np.asarray(o.pose)[:3, 3]
            _inspect_overhead(pos)
            scene = self.sim.scene()
            missing_kinds = [k for k in comp_kinds if _confirmed_count(scene, k) < 2]
            if not missing_kinds:
                return

        # 2. If still < 2 confirmed, survey the geometric shadow behind the fixture from each side camera.
        perc = getattr(getattr(self.sim, "provider", None), "perception", None)
        modes = getattr(perc, "_last_modes", None) or {}
        fix_obj = next((o for o in scene.objects if o.id == "fixture"), None)
        if fix_obj is not None:
            f_pos = (
                fix_obj.pose.to_matrix()[:3, 3]
                if hasattr(fix_obj.pose, "to_matrix")
                else np.asarray(fix_obj.pose)[:3, 3]
            )
            tz = float(self.driver.table_z_at(f_pos[:2]))
            for cam_name in ("left", "right"):
                m = modes.get(cam_name)
                if m is None:
                    continue
                d_xy = np.asarray(f_pos[:2], dtype=np.float64) - np.asarray(m.T[:2, 3], dtype=np.float64)
                dn = float(np.linalg.norm(d_xy))
                if dn < 1e-6:
                    continue
                shadow_xy = np.asarray(f_pos[:2], dtype=np.float64) + 0.28 * (d_xy / dn)
                shadow_pt = np.array([float(shadow_xy[0]), float(shadow_xy[1]), tz + 0.03], dtype=np.float64)
                _inspect_overhead(shadow_pt)
                scene = self.sim.scene()
                missing_kinds = [k for k in comp_kinds if _confirmed_count(scene, k) < 2]
                if not missing_kinds:
                    return

    def _run_general_goals(self) -> dict:
        """Generalized multi-goal executor for bolts-in-bores, washers, standing bolts, tray, and mixed tasks."""
        self._ensure_comparative_discovery()
        self._refresh_goal_binding()
        expanded_specs = list(getattr(self, "_expanded_goal_specs", None) or self.goal_specifications or ())
        if not expanded_specs:
            return {
                "success": True,
                "atoms": set(),
                "actions": self.actions,
                "events": self.driver.events,
                "failure": None,
                "bindings": list(self.binding_history),
            }

        # Build execution order: preserve instruction order when ordered, and always seat a washer
        # over a bore BEFORE inserting a bolt through that washer into the same bore.
        indices = list(range(len(expanded_specs)))
        if not self.ordered:
            # Topological priority: washers over bores first, then everything else (bolts with on_kind='washer' last)
            def _goal_priority(idx: int) -> tuple[int, int]:
                sp = expanded_specs[idx]
                kind = sp.effective_kind()
                if kind == "washer" and sp.seat != "tray" and not sp.on_kind:
                    return (0, idx)
                if sp.on_kind == "washer":
                    return (2, idx)
                return (1, idx)

            indices.sort(key=_goal_priority)

        seated_washer_thickness_by_bore: dict[str, float] = {}
        completed_goals: set[int] = set()

        for g_idx in indices:
            spec = expanded_specs[g_idx]
            alpha, beta = 2.0, 1.0
            goal_done = False
            last_failure = None

            while not self.driver.out_of_time():
                self._refresh_goal_binding()
                binding = next((b for b in self.bindings if b.goal_index == g_idx), None)
                if binding is None or binding.object_id is None:
                    self._active_look_for_unbound()
                    self._refresh_goal_binding()
                    binding = next((b for b in self.bindings if b.goal_index == g_idx), None)
                    if binding is None or binding.object_id is None:
                        beta += 1.0
                        if alpha / (alpha + beta) < 0.25:
                            last_failure = f"goal {g_idx} unbound ({spec.effective_kind()}, {spec.seat})"
                            break
                        continue

                part_id = binding.object_id
                part_cls = binding.target_class
                seat = binding.seat or spec.seat
                kind = PARTS.get(part_cls, {}).get("kind") or spec.effective_kind()

                def _rebind_this(idx=g_idx) -> str | None:
                    self._refresh_goal_binding()
                    b_now = next((b for b in self.bindings if b.goal_index == idx), None)
                    return b_now.object_id if b_now is not None else None

                rec = {
                    "t": round(self.sim.time() - self.driver.t0, 2),
                    "action": f"goal[{g_idx}]({kind}:{part_cls}->{seat or spec.on_kind})",
                    "plan_len": len(indices) - len(completed_goals),
                }
                self.actions.append(rec)

                ok = False
                if kind == "nut" and seat.startswith("hex_"):
                    sub = HybridSymbolicExecutor(
                        self.sim,
                        goals={part_id: seat},
                        budget_s=self.driver.budget_s,
                        ordered=False,
                    )
                    sub.driver = self.driver
                    sub._bound_classes = {part_id: part_cls}
                    sub_res = sub._run_control()
                    self.actions.extend(sub.actions)
                    ok = bool(sub_res.get("success"))
                    last_failure = sub_res.get("failure")
                elif kind == "nut" and seat == "tray":
                    ok = self._place_nut_in_tray(part_id, part_cls)
                    if not ok:
                        last_failure = "place_nut_in_tray failed"
                elif kind == "bolt" and seat == "tray" and spec.pose == "standing":
                    res = self.driver.stand_bolt_in_tray(part_id, rebind_fn=_rebind_this)
                    ok = bool(res.get("ok"))
                    last_failure = res.get("failure")
                elif kind == "bolt" and seat == "tray":
                    res = self.driver.place_bolt_in_tray(part_id, rebind_fn=_rebind_this)
                    ok = bool(res.get("ok"))
                    last_failure = res.get("failure")
                elif kind == "bolt" and seat.startswith("bore_"):
                    on_w = spec.on_kind == "washer"
                    w_thick = seated_washer_thickness_by_bore.get(seat, 0.005 if on_w else 0.0)
                    res = self.driver.insert_bolt_into_hole(
                        part_id, seat, on_washer=on_w, washer_thickness=w_thick, rebind_fn=_rebind_this
                    )
                    ok = bool(res.get("ok"))
                    last_failure = res.get("failure")
                elif kind == "washer" and seat.startswith("bore_"):
                    res = self.driver.place_washer_over_bore(part_id, seat, part_class=part_cls)
                    ok = bool(res.get("ok"))
                    last_failure = res.get("failure")
                    if ok:
                        seated_washer_thickness_by_bore[seat] = float(
                            PARTS.get(part_cls, {}).get("thickness", 0.005)
                        )
                elif kind == "washer" and seat == "tray":
                    res = self.driver.place_washer_in_tray(part_id, part_class=part_cls)
                    ok = bool(res.get("ok"))
                    last_failure = res.get("failure")
                elif kind == "washer" and spec.on_kind == "bolt":
                    base_bolt = self._find_standing_bolt_id(part_cls)
                    if base_bolt is None:
                        self._active_look_for_unbound()
                        base_bolt = self._find_standing_bolt_id(part_cls)
                    if base_bolt is None:
                        ok = False
                        last_failure = "standing base bolt unobserved"
                    else:
                        res = self.driver.place_washer_on_standing_bolt(
                            part_id, base_bolt, part_class=part_cls
                        )
                        ok = bool(res.get("ok"))
                        last_failure = res.get("failure")
                else:
                    last_failure = (
                        f"unsupported goal ({kind}, seat={seat!r}, on={spec.on_kind!r}, pose={spec.pose!r})"
                    )
                    rec["result"] = "failed"
                    break

                rec["result"] = "done" if ok else "failed"
                if ok:
                    completed_goals.add(g_idx)
                    goal_done = True
                    break
                beta += 1.0
                if alpha / (alpha + beta) < 0.25 or self.sim.stop is not None:
                    break

            if not goal_done:
                return {
                    "success": False,
                    "atoms": set(),
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": last_failure or f"goal {g_idx} failed",
                    "bindings": list(self.binding_history),
                }

        self.driver.hold_gripper(1.0, 1.0)
        return {
            "success": True,
            "atoms": set(),
            "actions": self.actions,
            "events": self.driver.events,
            "failure": None,
            "bindings": list(self.binding_history),
        }

    def run(self) -> dict:
        if self._is_single_standing_bolt_goal():
            return self.run_standing_bolt()
        if not self._is_pure_hex_nut_goals():
            return self._run_general_goals()
        out = self._run_control()
        out["bindings"] = list(self.binding_history)
        return out

    def _run_control(self) -> dict:
        from brain.symskill.planner import ground, plan

        self._excluded_seat_candidates: dict[str, set[tuple[float, int]]] = {}
        self._excluded_pick_yaws: dict[str, set[int]] = {}
        self._excluded_edge_keys: dict[str, set[tuple]] = {}
        self._observe_attempts: dict[tuple[str, str], int] = {}
        # Failure-informed Bayesian retry beliefs keyed by goal seat (never a hard retry counter):
        # tracks last observed (pos, posture), conjugate Gaussian grasp offset (mu, var), and Beta(a, b) success rate.
        retry_belief: dict[str, dict] = {}
        self.driver._retry_bias_xy = {}
        regrasp_releases: dict[str, int] = {}
        unbound_looks = 0
        while not self.driver.out_of_time():
            self._refresh_goal_binding()
            holding_bound = any(
                b.object_id is not None and self._holding_state(b.object_id) for b in self.bindings
            ) or any(self._holding_state(pid) for pid in getattr(self.driver, "grasp_tracking", {}))
            unbound = [b for b in self.bindings if b.object_id is None]
            if self.goal_specifications is not None and unbound and not holding_bound:
                if unbound_looks < 3:
                    unbound_looks += 1
                    self._active_look_for_unbound()
                    continue
                atoms = self.perceive()
                return {
                    "success": False,
                    "atoms": atoms,
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": f"target classes unobserved: {[b.target_class for b in unbound]}",
                }
            if not unbound:
                unbound_looks = 0
            atoms = self.perceive()
            goal = self.goal_atoms()
            if goal <= atoms:
                self.driver.hold_gripper(1.0, 1.0)
                atoms = self.perceive()
                return {
                    "success": bool(goal <= atoms),
                    "atoms": atoms,
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": None if goal <= atoms else "goal regressed",
                }
            objects = {}
            poses = self.driver.scene_parts()
            object_classes = getattr(self, "_object_classes", None)
            if object_classes is None:
                object_classes = {}
                self._object_classes = object_classes
            object_classes.update({pname: mid for pname, (mid, _T, _cov) in poses.items()})
            holding_any = any(a[0] == "Holding" for a in atoms)
            missing = self.unobserved_unseated_goal_parts(poses)
            if missing and not holding_any:
                if self._active_look_for_unbound():
                    continue
                return {
                    "success": False,
                    "atoms": atoms,
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": f"goal parts unobserved: {missing}",
                }
            bound_classes = {b.object_id: b.target_class for b in self.bindings if b.object_id is not None}
            for p in self.goal_seats:
                objects[p] = bound_classes.get(p, object_classes[p])
            for seat in set(self.goal_seats.values()):
                objects[seat] = seat
            acts = self.ordered_actions(ground(self.operators, objects))
            p = plan(atoms, goal, acts)
            if not p and holding_any:
                held_parts = [a[1][0] for a in atoms if a[0] == "Holding" and a[1][0] in self.goal_seats]
                for hp in held_parts:
                    p = plan(atoms, {("InSeat", (hp, self.goal_seats[hp])), ("GripperOpen", ())}, acts)
                    if p:
                        break
            if not p:
                if self._active_look_for_unbound():
                    continue
                return {
                    "success": False,
                    "atoms": atoms,
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": "no hybrid plan",
                }
            act = p[0]
            target_part = act.args.get("?o")
            target_seat = self.goal_seats.get(target_part, "") if target_part is not None else ""
            rb = retry_belief.setdefault(
                target_seat,
                {
                    "alpha": 2.0,
                    "beta": 1.0,
                    "mu_xy": np.zeros(2, dtype=np.float64),
                    "var_xy": 0.008**2,
                    "last_pos": None,
                    "last_posture": None,
                },
            )
            # Bound retries by remaining episode budget and expected success of the next attempt.
            p_succ_est = float(rb["alpha"] / (rb["alpha"] + rb["beta"]))
            if p_succ_est < 0.25:
                return {
                    "success": False,
                    "atoms": atoms,
                    "actions": self.actions,
                    "events": self.driver.events,
                    "failure": f"expected success too low ({p_succ_est:.2f})",
                }
            pre_pos = self.driver._world_pos(poses[target_part][1]).copy() if target_part in poses else None
            pre_posture = (
                self.driver.nut_posture(poses[target_part][1])
                if target_part in poses and hasattr(self.driver, "nut_posture")
                else None
            )
            if target_part is not None:
                self.driver._retry_bias_xy[target_part] = np.asarray(rb["mu_xy"], dtype=np.float64).copy()

            rec = {"t": round(self.sim.time() - self.driver.t0, 2), "action": str(act), "plan_len": len(p)}
            self.actions.append(rec)
            ok = self.execute_action(act)
            rec["result"] = "done" if ok else "failed"
            if ok:
                rb["alpha"] = min(rb["alpha"] + 1.0, 6.0)
                if target_part is not None:
                    self._excluded_seat_candidates.pop(target_part, None)
                    self._excluded_pick_yaws.pop(target_part, None)
                    self._excluded_edge_keys.pop(target_part, None)
                    self._observe_attempts.pop((target_part, "held"), None)
                continue

            # Failure is evidence: observe the NEW part state and update Bayesian target belief.
            if hasattr(self.sim, "observation_time") and hasattr(self.sim, "wait_for_observation_after"):
                self.driver._wait_for_observation_after(float(self.sim.observation_time()) + 1e-9)
            poses_post = self.driver.scene_parts()
            post_pos = (
                self.driver._world_pos(poses_post[target_part][1]).copy()
                if target_part in poses_post
                else None
            )
            post_posture = (
                self.driver.nut_posture(poses_post[target_part][1])
                if target_part in poses_post and hasattr(self.driver, "nut_posture")
                else None
            )
            moved = (
                pre_pos is not None
                and post_pos is not None
                and float(np.linalg.norm(post_pos[:2] - pre_pos[:2])) > 0.010
            )
            posture_changed = (
                pre_posture is not None and post_posture is not None and post_posture != pre_posture
            )
            if moved or posture_changed:
                rb.update(alpha=2.0, beta=1.0, mu_xy=np.zeros(2, dtype=np.float64), var_xy=0.008**2)
                if target_part is not None:
                    self._excluded_pick_yaws.pop(target_part, None)
                    self._excluded_edge_keys.pop(target_part, None)
            else:
                rb["beta"] += 1.0
                ws = getattr(self.driver, "_last_wrist_servo", {}).get(target_part)
                if ws is not None and "closure_offset_xy" in ws:
                    obs_off = np.asarray(ws["closure_offset_xy"], dtype=np.float64)
                    obs_var = max(float(ws.get("sigma_xy", 0.005)) ** 2, 0.004**2)
                    k_gain = float(rb["var_xy"]) / (float(rb["var_xy"]) + obs_var)
                    rb["mu_xy"] = np.clip(rb["mu_xy"] + k_gain * (obs_off - rb["mu_xy"]), -0.015, 0.015)
                    rb["var_xy"] = max((1.0 - k_gain) * float(rb["var_xy"]), 0.001**2)
            rb["last_pos"], rb["last_posture"] = post_pos, post_posture

            plan_len_cur = len(p)

            def _try_observe(
                kind_k: str, fn_name: str, label: str, *args, _tp=target_part, _plen=plan_len_cur, **kwargs
            ):
                n_obs = self._observe_attempts.get((_tp, kind_k), 0)
                if n_obs < (2 if kind_k == "held" else 1) and hasattr(self.driver, fn_name):
                    self._observe_attempts[(_tp, kind_k)] = n_obs + 1
                    orec = {
                        "t": round(self.sim.time() - self.driver.t0, 2),
                        "action": label,
                        "plan_len": _plen,
                    }
                    self.actions.append(orec)
                    oev = getattr(self.driver, fn_name)(*args, **kwargs)
                    orec["result"] = "done" if oev.get("ok") else "failed"
                    return oev
                return None

            bound_class = (
                getattr(self, "_bound_classes", {}).get(target_part) if target_part is not None else None
            )
            if act.op.name == "seat_nut_pocket" and target_part is not None:
                last_seat = self._latest_primitive_event("seat_nut_pocket", target_part) or {}
                failed_rel_key = last_seat.get("failed_release_key")
                if failed_rel_key is not None and len(failed_rel_key) == 2:
                    self._excluded_seat_candidates.setdefault(target_part, set()).add(
                        (float(failed_rel_key[0]), int(failed_rel_key[1]))
                    )
                elif last_seat.get("failure") == "no chance-feasible seat release motion":
                    obs_n = self._observe_attempts.get((target_part, "held"), 0)
                    if (
                        _try_observe(
                            "held",
                            "observe_held_part",
                            f"observe_held_part(?o={target_part})",
                            target_part,
                            part_class=bound_class,
                            view_index=obs_n,
                        )
                        is None
                        and regrasp_releases.get(target_part, 0) < 1
                        and hasattr(self.driver, "release_held_for_regrasp")
                    ):
                        regrasp_releases[target_part] = regrasp_releases.get(target_part, 0) + 1
                        rrec = {
                            "t": round(self.sim.time() - self.driver.t0, 2),
                            "action": f"release_held_for_regrasp(?o={target_part})",
                            "plan_len": len(p),
                        }
                        self.actions.append(rrec)
                        rrec["result"] = (
                            "done"
                            if self.driver.release_held_for_regrasp(target_part, part_class=bound_class).get(
                                "ok"
                            )
                            else "failed"
                        )
                        self._excluded_seat_candidates.pop(target_part, None)
                        self._observe_attempts.pop((target_part, "held"), None)
            elif (
                act.op.name in ("grasp_reorient_edge_nut_direct", "reorient_edge_nut_flat")
                and target_part is not None
            ):
                last_edge = self._latest_primitive_event("grasp_reorient_edge_nut", target_part) or {}
                failed_key = last_edge.get("plan_key")
                if last_edge.get("failure") == "no clearance-feasible edge grasp":
                    oev = _try_observe(
                        "table", "observe_table_part", f"observe_table_part(?o={target_part})", target_part
                    )
                    if oev is not None and oev.get("ok"):
                        self._excluded_edge_keys.pop(target_part, None)
                elif failed_key is not None and len(failed_key) == 4:
                    self._excluded_edge_keys.setdefault(target_part, set()).add(
                        (str(failed_key[0]), int(failed_key[1]), int(failed_key[2]), int(failed_key[3]))
                    )
            elif act.op.name == "pick_flat_nut" and target_part is not None:
                last_pick = self._latest_primitive_event("pick_flat_nut", target_part) or {}
                if last_pick.get("failure") == "no clearance-feasible grasp yaw":
                    oev = _try_observe(
                        "table", "observe_table_part", f"observe_table_part(?o={target_part})", target_part
                    )
                    if oev is not None and oev.get("ok"):
                        self._excluded_pick_yaws.pop(target_part, None)
                elif "yaw" in last_pick and "co_motion_verified" not in last_pick:
                    self._excluded_pick_yaws.setdefault(target_part, set()).add(
                        round(math.degrees(float(last_pick["yaw"])))
                    )
        return {
            "success": False,
            "atoms": self.perceive(),
            "actions": self.actions,
            "events": self.driver.events,
            "failure": "budget or protective stop",
        }
