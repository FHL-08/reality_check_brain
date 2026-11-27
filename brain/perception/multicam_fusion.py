"""Real multi-camera 3D bounding-box, 6D pose fusion, and temporal alpha-beta/Kalman tracking.

ZERO ground-truth peeking: operates strictly on rendered or live `RGBDFrame` captures from:
1. Overhead Boom Camera (calibrated static eye-to-hand `T_world_cam_overhead`, tag-free).
2. Robotiq Wrist Camera (calibrated eye-in-hand `T_tool0_wrist_cam` + live UR12e FK, tag-free).

Pipeline:
- Overhead RGB-D -> calibrated mat-plane removal (`Z > table_plane_z + thresh`) + robot arm
  self-exclusion -> connected-component (or optional open-vocab) instance segmentation ->
  3D point-cloud OBB extraction (`cv2.minAreaRect` + Z bounds) + physical-size & HSV material
  classification (`bolt`, `nut`, `washer`, `fixture`, `card`, `deck`, `chip`).
- Wrist RGB-D -> close-range high-resolution point cloud + `FoundationPoseAdapter` render-and-compare
  / trimmed ICP 6D pose refinement against actual CAD `.obj` meshes with symmetry awareness
  (`C1`, `C2`, `C6`, `SO2`).
- Multi-view SE(3) precision-weighted fusion + Hungarian track association + temporal alpha-beta
  (constant-velocity Kalman) position/velocity filter & symmetry-canonicalized SO(3) SLERP ->
  smooth `SceneBelief` (`DetectedObject` list + `Obstacle3D` ellipsoids with linear velocities).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from brain.perception.calibration import MultiCameraRig, fit_plane_ransac
from brain.perception.camera_sim import RGBDFrame
from brain.perception.daniel_adapter import DanielDepthEstimator
from brain.perception.foundation_pose_adapter import (
    CADMeshLibrary,
    FoundationPoseAdapter,
    canonicalize_pose_with_symmetry,
)
from brain.types import (
    DetectedObject,
    Obstacle3D,
    PoseSE3,
    SceneBelief,
    SymmetryType,
    exp_so3,
    log_so3,
)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def fuse_poses_se3(
    pose_a: PoseSE3,
    pose_b: PoseSE3,
    weight_b: float,
    symmetry: SymmetryType = "C1",
) -> PoseSE3:
    """Precision-weighted SE(3) geodesic fusion between two camera views (respecting symmetry)."""
    w = float(np.clip(weight_b, 0.0, 1.0))
    pose_b_canon = canonicalize_pose_with_symmetry(pose_b, pose_a, symmetry=symmetry)
    pos = (1.0 - w) * pose_a.pos + w * pose_b_canon.pos
    R_a = pose_a.rot_matrix()
    R_b = pose_b_canon.rot_matrix()
    omega = log_so3(R_a.T @ R_b)
    R_fused = R_a @ exp_so3(w * omega)
    return PoseSE3.from_pos_rot(pos, R_fused)


@dataclass
class _RawDetection:
    obj_type: str
    material: str
    color: str
    mesh_name: str
    symmetry: SymmetryType
    pose: PoseSE3
    bbox_extents: np.ndarray
    confidence: float
    bbox_2d_px: tuple[int, int, int, int]
    mask: np.ndarray  # (H, W) bool in overhead image
    source_cams: list[str]
    area_px: int
    solid_tall_px: int = 0  # count of pixels with height >= 6.5 mm (distinguishes solid fixture from card+deck!)


@dataclass
class _ObjectTrack:
    track_id: str
    name: str
    obj_type: str
    material: str
    color: str
    mesh_name: str
    symmetry: SymmetryType
    pos: np.ndarray
    vel: np.ndarray
    quat_xyzw: np.ndarray
    bbox_extents: np.ndarray
    confidence: float
    source_cams: list[str]
    bbox_2d_px: tuple[int, int, int, int] | None
    last_timestamp: float
    hits: int = 1
    misses: int = 0
    type_votes: dict[str, int] = field(default_factory=dict)

    @property
    def pose(self) -> PoseSE3:
        return PoseSE3(pos=self.pos, quat_xyzw=self.quat_xyzw)


def _infer_material_and_color(
    rgb_pixels: np.ndarray,
    hsv_pixels: np.ndarray,
    obj_type: str,
) -> tuple[str, str]:
    """Infer descriptive `(material, color)` label supporting both metallic & 3D-printed PLA parts.

    Purely descriptive — NEVER used to override geometric `obj_type` or `M6/M8/M10` size class!
    """
    if len(rgb_pixels) == 0:
        return ("steel_zinc", "silver")

    med_rgb = np.median(rgb_pixels, axis=0)
    med_hsv = np.median(hsv_pixels, axis=0)
    h_med, s_med, v_med = float(med_hsv[0]), float(med_hsv[1]), float(med_hsv[2])
    r_med, g_med, b_med = float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])

    if obj_type == "chip":
        if (h_med <= 14 or h_med >= 165) and s_med >= 65:
            return ("clay_composite", "red")
        if 95 <= h_med <= 135 and s_med >= 55:
            return ("clay_composite", "blue")
        if v_med >= 170 and s_med <= 60:
            return ("clay_composite", "white")
        if r_med > b_med + 35 and r_med > g_med + 35:
            return ("clay_composite", "red")
        if b_med > r_med + 35:
            return ("clay_composite", "blue")
        return ("clay_composite", "white")

    # Saturated chromatic colors -> 3D-printed PLA/PETG or metallic brass
    if s_med >= 65.0 and v_med >= 60.0:
        # Vivid orange PLA (H in [5, 17], high saturation)
        if 4.0 <= h_med <= 17.0 and s_med >= 115.0:
            return ("pla_orange", "orange")
        # Vivid red PLA
        if h_med < 4.0 or h_med >= 166.0:
            return ("pla_red", "red")
        # Metallic brass (warm gold H ~ 18-24, S ~ 150-200) vs vivid yellow PLA (H >= 25, S >= 200)
        if 17.0 < h_med <= 36.0:
            if h_med >= 25.0 and s_med >= 200.0:
                return ("pla_yellow", "yellow")
            return ("brass", "gold")
        # Green PLA
        if 36.0 < h_med <= 83.0:
            return ("pla_green", "green")
        # Teal PLA
        if 83.0 < h_med <= 96.0:
            return ("pla_teal", "teal")
        # Blue PLA
        if 96.0 < h_med <= 138.0:
            return ("pla_blue", "blue")
        return ("pla_colored", "colored")

    # Low-saturation neutral tones: separate neutral matte white PLA from cool metallic aluminum/zinc!
    # Metallic aluminum/zinc renders with a cool blue-silver cast (b_med - r_med >= 4 or s_med >= 5),
    # whereas matte white PLA is neutral/warm white (s_med <= 4, b_med - r_med <= 3, v_med >= 235).
    if v_med < 100.0:
        return ("steel_dark", "dark_grey")
    if v_med >= 235.0 and s_med <= 4.0 and (b_med - r_med) <= 3.0:
        return ("pla_white", "white")
    if 100.0 <= v_med <= 195.0 and s_med <= 30.0:
        return ("pla_grey", "grey")
    if obj_type == "fixture":
        return ("aluminum", "silver")
    return ("steel_zinc", "silver")


def classify_object_geometry_first(
    lx: float,
    ly: float,
    lz: float,
    rgb_pixels: np.ndarray,
    hsv_pixels: np.ndarray,
    center_xy: tuple[float, float],
    mat_half_extents: tuple[float, float],
    arm_occluded: bool = False,
    tall_frac: float = 1.0,
) -> tuple[str, str, str, str, SymmetryType]:
    """Classify `(obj_type, material, color, mesh_name, symmetry)` strictly from 3D physical geometry.

    Material/lighting/PLA-color invariant: `obj_type` and `M6/M8/M10` mesh classes are determined
    exclusively by metric 3D extents `(lx, ly, lz)` and aspect ratio — NEVER broken when metallic
    parts are replaced by white/orange/blue/yellow 3D-printed PLA!

    Convention: `lx >= ly` (major and minor footprint extents in meters), `lz` = height above table plane.
    """
    if lx < ly:
        lx, ly = ly, lx
    aspect = lx / max(ly, 1e-4)

    # Check corner ArUco geometry (72x72x1.2mm square at mat corners)
    dark_frac = float(np.mean(hsv_pixels[:, 2] < 80)) if len(hsv_pixels) > 0 else 0.0
    bright_frac = float(np.mean((hsv_pixels[:, 2] > 185) & (hsv_pixels[:, 1] < 55))) if len(hsv_pixels) > 0 else 0.0
    s_med = float(np.median(hsv_pixels[:, 1])) if len(hsv_pixels) > 0 else 0.0
    near_corner = (abs(center_xy[0]) > mat_half_extents[0] - 0.105) and (abs(center_xy[1]) > mat_half_extents[1] - 0.115)

    # 1. Competition fixture plate (180x110x18mm or legacy 150x100x14mm) — pure 3D geometry!
    #    A real solid fixture (8 mm tray floor, 18 mm deck) has `tall_frac >= 0.68` of pixels >= 6.5 mm,
    #    whereas a `card_deck + adjacent 1.2 mm playing cards` cluster has `tall_frac < 0.55`!
    is_full_fixture = (
        0.140 <= lx <= 0.205 and 0.085 <= ly <= 0.128 and 0.0135 <= lz <= 0.046 and tall_frac >= 0.68
    )
    is_occluded_fixture = (
        arm_occluded
        and 0.135 <= lx <= 0.208
        and 0.048 <= ly <= 0.128
        and 0.0085 <= lz <= 0.046
        and tall_frac >= 0.68
    )
    if is_full_fixture or is_occluded_fixture:
        mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "fixture")
        return ("fixture", mat, col, "fixture_plate", "C1")

    # 2. ArUco corner marker card (~72 x 72 x 1.2 mm)
    if 0.056 <= lx <= 0.088 and 0.056 <= ly <= 0.088 and aspect < 1.22 and lz <= 0.0055:
        if near_corner or (dark_frac > 0.25 and bright_frac > 0.15 and s_med < 45):
            return ("aruco", "paper", "black_white", "aruco_card", "C1")

    # 3. Full card deck (~88.9 x 63.5 x 18 mm) vs single playing card (~88.9 x 63.5 x 1.2 mm)
    if 0.074 <= lx <= 0.106 and 0.050 <= ly <= 0.078 and 1.15 <= aspect <= 1.65:
        if lz >= 0.0080:
            return ("deck", "paper", "red", "card_deck", "C2")
        return ("card", "paper", "white", "playing_card", "C2")

    # 4. Poker chips / stacks (~39 mm diameter circular cylinder)
    if 0.031 <= lx <= 0.049 and 0.029 <= ly <= 0.047 and aspect <= 1.32:
        mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "chip")
        return ("chip", mat, col, "poker_chip", "SO2")

    # 5. Hex bolts (pure 3D geometry: M6=29x10x11.5mm, M8=35.3x13x15mm, M10=41.4x17x19.6mm)
    #    Require lz >= 0.0045, ly >= 0.0055, lx <= 0.052 so 1.2mm card edges & 1-px deck side-walls
    #    (ly=2.9mm) NEVER classify as bolts! Size by major length `lx` (elevated-bolt invariant).
    if 0.021 <= lx <= 0.052 and 0.0055 <= ly <= 0.025 and aspect >= 1.55 and lz >= 0.0045:
        if lx >= 0.0382:
            mesh = "bolt_m10"
        elif lx >= 0.0320:
            mesh = "bolt_m8"
        else:
            mesh = "bolt_m6"
        mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "bolt")
        return ("bolt", mat, col, mesh, "C2")

    # 6. Hex nuts (tall compact: M6=11.5x5.2mm, M8=15x6.8mm, M10=19.6x8.4mm)
    #    vs Flat washers (thin compact: M6=12.5x2mm, M8=16x2mm, M10=20x2.2mm; <= 3.8mm even atop a 1.2mm card!)
    #    Require compact aspect & ly >= 5.5-6.0mm so 1-px card-deck side-wall strips (ly=2.9mm) never become nuts!
    if lx <= 0.030:
        if 0.0044 <= lz <= 0.0118:
            if ly >= 0.0042 and aspect <= 2.30:
                if lx >= 0.0168 or (lz >= 0.0074 and lx >= 0.0145):
                    mesh = "nut_m10"
                elif lx >= 0.0128 or (lz >= 0.0058 and lx >= 0.0118):
                    mesh = "nut_m8"
                else:
                    mesh = "nut_m6"
                mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "nut")
                return ("nut", mat, col, mesh, "C6")
        elif lz < 0.0044 and ly >= 0.0045 and aspect <= 1.85:
            if lx >= 0.0178:
                mesh = "washer_m10"
            elif lx >= 0.0140:
                mesh = "washer_m8"
            else:
                mesh = "washer_m6"
            mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "washer")
            return ("washer", mat, col, mesh, "SO2")

    # Generic small tabletop clutter fallback
    mat, col = _infer_material_and_color(rgb_pixels, hsv_pixels, "clutter")
    return ("clutter", mat, col, "fixture_plate", "C1")


# Backwards-compatible alias
classify_object_from_obb_and_hsv = classify_object_geometry_first


def localize_fixture_slots(
    fixture_pose: PoseSE3,
    fixture_slots: dict[str, Any] | Sequence[Any] | None = None,
) -> dict[str, PoseSE3]:
    """Transform CAD `FIXTURE_SLOTS` from fixture center frame into world-frame `PoseSE3` poses."""
    if fixture_slots is None:
        try:
            from brain.types import FIXTURE_SLOTS

            fixture_slots = FIXTURE_SLOTS
        except Exception:
            fixture_slots = {}

    slots_iter = fixture_slots.values() if isinstance(fixture_slots, dict) else fixture_slots
    out: dict[str, PoseSE3] = {}
    for slot in slots_iter:
        if hasattr(slot, "world_pose"):
            out[str(slot.name)] = slot.world_pose(fixture_pose)
        else:
            local_p = np.asarray(slot.local_pos, dtype=np.float64)
            local_yaw = float(getattr(slot, "local_yaw", 0.0))
            out[str(slot.name)] = fixture_pose @ PoseSE3.from_pos_rot(local_p, _rot_z(local_yaw))
    return out


class MultiCamPerception:
    """Real-time multi-camera 3D OBB + 6D pose fusion + alpha-beta tracker.

    Produces smooth `SceneBelief` (with `DetectedObject` poses, 2D overhead SoM bounding boxes,
    and `Obstacle3D` ellipsoids with linear velocities for VPP safety) strictly from RGB-D images
    and calibrated rig / UR12e FK.
    """

    def __init__(
        self,
        rig: MultiCameraRig,
        pose_adapter: FoundationPoseAdapter | None = None,
        daniel_adapter: DanielDepthEstimator | None = None,
        use_overhead_icp: bool = False,
        use_fixture_icp: bool = True,
        use_wrist_icp: bool = True,
        use_ransac_table_plane: bool = True,
        auto_refine_camera_plane: bool = True,
        max_wrist_refine_per_frame: int = 4,
        alpha_pos: float = 0.60,
        beta_vel: float = 0.25,
        alpha_rot: float = 0.55,
        max_track_misses: int = 5,
        height_thresh_m: float = 0.00065,
        max_object_height_m: float = 0.062,
    ) -> None:
        self.rig = rig
        self.mesh_library = pose_adapter.mesh_library if pose_adapter is not None else CADMeshLibrary()
        self.pose_adapter = pose_adapter if pose_adapter is not None else FoundationPoseAdapter(self.mesh_library)
        self.daniel_adapter = daniel_adapter if daniel_adapter is not None else DanielDepthEstimator()
        self.use_overhead_icp = bool(use_overhead_icp)
        self.use_fixture_icp = bool(use_fixture_icp)
        self.use_wrist_icp = bool(use_wrist_icp)
        self.use_ransac_table_plane = bool(use_ransac_table_plane)
        self.auto_refine_camera_plane = bool(auto_refine_camera_plane)
        self.max_wrist_refine_per_frame = int(max_wrist_refine_per_frame)
        self.alpha_pos = float(alpha_pos)
        self.beta_vel = float(beta_vel)
        self.alpha_rot = float(alpha_rot)
        self.max_track_misses = int(max_track_misses)
        self.height_thresh_m = float(height_thresh_m)
        self.max_object_height_m = float(max_object_height_m)

        self._tracks: dict[str, _ObjectTrack] = {}
        self._type_counters: dict[str, int] = {}
        self.last_overhead_rgb: np.ndarray | None = None
        self.last_wrist_rgb: np.ndarray | None = None
        self.last_metrics: dict[str, Any] = {}
        self.fixture_slots_world: dict[str, PoseSE3] = {}
        self._last_plane_normal: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._last_plane_d: float = -float(rig.table_plane_z)
        self._plane_frame_count: int = 0
        self._cached_cam_key: tuple[float, ...] | None = None
        self._cached_T_wc: PoseSE3 | None = None

    def reset(self) -> None:
        self._tracks.clear()
        self._type_counters.clear()
        self.fixture_slots_world.clear()
        self._plane_frame_count = 0
        self._cached_cam_key = None
        self._cached_T_wc = None
        if hasattr(self, "_ghost_blacklist"):
            self._ghost_blacklist.clear()

    def purge_ghost_track(
        self,
        track_id: str | None = None,
        xy: Sequence[float] | None = None,
        radius_m: float = 0.028,
        ttl_s: float = 12.0,
        now: float | None = None,
    ) -> None:
        """Delete a phantom track and temporarily blacklist its XY spot so empty-air picks never repeat."""
        import time as _time

        t_now = float(_time.time() if now is None else now)
        if not hasattr(self, "_ghost_blacklist"):
            self._ghost_blacklist = []
        pos_xy: np.ndarray | None = None
        if track_id is not None and track_id in self._tracks:
            pos_xy = self._tracks[track_id].pos[:2].copy()
            del self._tracks[track_id]
        if xy is not None:
            pos_xy = np.asarray(xy, dtype=np.float64).reshape(2)
        if pos_xy is not None:
            self._ghost_blacklist.append((pos_xy, float(radius_m), t_now + float(ttl_s)))

    def _is_blacklisted_xy(self, pos_xy: np.ndarray, now: float) -> bool:
        bl = getattr(self, "_ghost_blacklist", None)
        if not bl:
            return False
        alive = [(xy, r, exp) for (xy, r, exp) in bl if exp > now]
        self._ghost_blacklist = alive
        for xy, r, _ in alive:
            if float(np.linalg.norm(pos_xy[:2] - xy)) <= r:
                return True
        return False

    def verify_point_in_frame_depth(
        self,
        world_xyz: np.ndarray,
        frame: RGBDFrame,
        patch_r_px: int = 4,
        min_height_m: float = 0.0018,
    ) -> str:
        """Check whether `world_xyz` has elevated 3D depth support in `frame` ('present' | 'empty' | 'occluded')."""
        if frame.depth_m is None:
            return "occluded"
        h, w = frame.depth_m.shape[:2]
        intr = frame.intrinsics
        T_wc = frame.extrinsics
        pt_cam = T_wc.inverse().transform_point(np.asarray(world_xyz, dtype=np.float64).reshape(3))
        if pt_cam[2] <= 0.05:
            return "occluded"
        uv, valid = intr.project(pt_cam[None, :])
        if not bool(valid[0]):
            return "occluded"
        u = int(round(float(uv[0, 0])))
        v = int(round(float(uv[0, 1])))
        u0, u1 = max(0, u - patch_r_px), min(w, u + patch_r_px + 1)
        v0, v1 = max(0, v - patch_r_px), min(h, v + patch_r_px + 1)
        if u1 <= u0 or v1 <= v0:
            return "occluded"

        d_patch = frame.depth_m[v0:v1, u0:u1].astype(np.float64)
        ys, xs = np.mgrid[v0:v1, u0:u1]
        ok = np.isfinite(d_patch) & (d_patch > 0.05) & (d_patch < 2.8)
        if not np.any(ok):
            return "occluded"
        xc = (xs[ok] - intr.cx) * d_patch[ok] / intr.fx
        yc = (ys[ok] - intr.cy) * d_patch[ok] / intr.fy
        zc = d_patch[ok]
        R = T_wc.rot_matrix()
        t = T_wc.pos
        zw = R[2, 0] * xc + R[2, 1] * yc + R[2, 2] * zc + t[2]
        h_above = zw - self.rig.table_plane_z
        # If robot arm / fingers block the line of sight (h > 4.5 cm), camera cannot rule out presence
        if float(np.mean(h_above > 0.045)) > 0.30:
            return "occluded"
        valid_low = h_above[h_above <= 0.045]
        if len(valid_low) == 0:
            return "occluded"
        max_h = float(np.percentile(valid_low, 95))
        return "present" if max_h >= min_height_m else "empty"

    def _verify_and_fuse_side_cameras(
        self,
        detections: list[_RawDetection],
        side_frames: Sequence[RGBDFrame],
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
    ) -> tuple[list[_RawDetection], int]:
        """Cross-check candidate fasteners against Left & Right side cameras to eliminate single-view ghosts
        and recover arm-occluded fasteners visible from the opposing side vantage points."""
        if not side_frames:
            return detections, 0

        verified: list[_RawDetection] = []
        side_confirmed = 0
        for det in detections:
            if det.obj_type not in ("bolt", "nut", "washer"):
                verified.append(det)
                continue
            empty_votes = 0
            present_cams: list[str] = []
            for sf in side_frames:
                status = self.verify_point_in_frame_depth(
                    det.pose.pos, sf, patch_r_px=4, min_height_m=0.0016
                )
                if status == "present":
                    present_cams.append(sf.camera_name)
                elif status == "empty":
                    empty_votes += 1
            # If every unobstructed side view sees flat empty mat where a tiny fastener was claimed
            # (and wrist hasn't confirmed it), reject the single-view phantom immediately!
            if empty_votes >= 1 and not present_cams and "wrist" not in det.source_cams:
                if empty_votes >= len(side_frames) or (empty_votes >= 1 and det.area_px <= 12):
                    continue
            if present_cams:
                for cn in present_cams:
                    if cn not in det.source_cams:
                        det.source_cams.append(cn)
                det.confidence = min(0.98, det.confidence + 0.06 * len(present_cams))
                side_confirmed += 1
            verified.append(det)

        # Also recover tabletop fasteners from Left & Right side views that are occluded in the
        # primary view (e.g. sitting under the UR12e forearm shadow), while rejecting oblique
        # duplicates near the moving gripper TCP or inside the fixture footprint.
        for sf in side_frames:
            side_dets = self._segment_side_camera(
                sf,
                robot_link_positions=robot_link_positions,
                ee_pose=ee_pose,
            )
            for sd in side_dets:
                if sd.obj_type not in ("bolt", "nut", "washer"):
                    continue
                # Never spawn oblique side-view duplicates near the active gripper jaws (held part!)
                if ee_pose is not None:
                    if float(np.linalg.norm(sd.pose.pos[:2] - ee_pose.pos[:2])) < 0.11:
                        continue
                # Check if already matched to an existing detection within 4.5 cm XY
                dup = False
                for ed in verified:
                    if float(np.linalg.norm(ed.pose.pos[:2] - sd.pose.pos[:2])) < 0.045:
                        if sf.camera_name not in ed.source_cams:
                            ed.source_cams.append(sf.camera_name)
                        dup = True
                        break
                if dup:
                    continue
                # Require BOTH side cameras to confirm an added detection (zero single-view oblique ghosts!)
                if len(side_frames) >= 2:
                    all_ok = all(
                        self.verify_point_in_frame_depth(sd.pose.pos, other_sf, patch_r_px=4, min_height_m=0.0018)
                        == "present"
                        for other_sf in side_frames
                        if other_sf.camera_name != sf.camera_name
                    )
                    if not all_ok:
                        continue
                verified.append(sd)
                side_confirmed += 1

        return verified, side_confirmed

    def _segment_side_camera(
        self,
        frame: RGBDFrame,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
    ) -> list[_RawDetection]:
        """Extract elevated 3D tabletop fasteners from an oblique Left or Right side RGB-D camera."""
        if frame.depth_m is None:
            return []
        rgb = frame.rgb
        depth_m = frame.depth_m
        h, w = depth_m.shape[:2]
        intr = frame.intrinsics
        T_wc = frame.extrinsics

        ys, xs = np.mgrid[0:h, 0:w]
        z_cam = depth_m.astype(np.float64)
        valid = np.isfinite(z_cam) & (z_cam > 0.12) & (z_cam < 2.2)
        x_cam = (xs.astype(np.float64) - intr.cx) * z_cam / intr.fx
        y_cam = (ys.astype(np.float64) - intr.cy) * z_cam / intr.fy

        R = T_wc.rot_matrix()
        t = T_wc.pos
        xw = R[0, 0] * x_cam + R[0, 1] * y_cam + R[0, 2] * z_cam + t[0]
        yw = R[1, 0] * x_cam + R[1, 1] * y_cam + R[1, 2] * z_cam + t[1]
        zw = R[2, 0] * x_cam + R[2, 1] * y_cam + R[2, 2] * z_cam + t[2]

        hx, hy = self.rig.mat_half_extents_xy
        in_mat = valid & (np.abs(xw) <= hx + 0.003) & (np.abs(yw) <= hy + 0.003)
        z_min_fg = self.rig.table_plane_z + 0.0018
        z_max_fg = self.rig.table_plane_z + 0.028
        robot_self = self._build_robot_exclusion_mask(
            xw, yw, zw, robot_link_positions=robot_link_positions, ee_pose=ee_pose
        )
        fg = in_mat & (zw >= z_min_fg) & (zw <= z_max_fg) & (~robot_self)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        dets: list[_RawDetection] = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 5 or area > 450:
                continue
            inst_mask = labels == lbl
            ys_i, xs_i = np.nonzero(inst_mask)
            pts_w = np.column_stack([xw[ys_i, xs_i], yw[ys_i, xs_i], zw[ys_i, xs_i]])
            z_hi = float(np.percentile(pts_w[:, 2], 95))
            lz = max(z_hi - self.rig.table_plane_z, 0.0015)
            pts_mm = (pts_w[:, :2] * 1000.0).astype(np.float32)
            (cx_mm, cy_mm), (w_mm, h_mm), angle_deg = cv2.minAreaRect(pts_mm)
            cx_m, cy_m = float(cx_mm) * 0.001, float(cy_mm) * 0.001
            w_m, h_m = float(w_mm) * 0.001, float(h_mm) * 0.001
            yaw = math.radians(float(angle_deg))
            if w_m < h_m:
                lx, ly = h_m, w_m
                yaw += math.pi * 0.5
            else:
                lx, ly = w_m, h_m
            yaw = ((yaw + math.pi * 0.5) % math.pi) - math.pi * 0.5
            obj_type, material, color, mesh_name, symmetry = classify_object_geometry_first(
                lx=lx,
                ly=ly,
                lz=lz,
                rgb_pixels=rgb[ys_i, xs_i],
                hsv_pixels=hsv[ys_i, xs_i],
                center_xy=(cx_m, cy_m),
                mat_half_extents=self.rig.mat_half_extents_xy,
            )
            if obj_type not in ("bolt", "nut", "washer"):
                continue
            cz_m = self.rig.table_plane_z + 0.5 * lz
            pose = PoseSE3.from_pos_rot(np.array([cx_m, cy_m, cz_m], dtype=np.float64), _rot_z(yaw))
            dets.append(
                _RawDetection(
                    obj_type=obj_type,
                    material=material,
                    color=color,
                    mesh_name=mesh_name,
                    symmetry=symmetry,
                    pose=pose,
                    bbox_extents=np.array([lx, ly, lz], dtype=np.float64),
                    confidence=0.76,
                    bbox_2d_px=(int(xs_i.min()), int(ys_i.min()), int(xs_i.max()) + 1, int(ys_i.max()) + 1),
                    mask=inst_mask,
                    source_cams=[frame.camera_name],
                    area_px=area,
                )
            )
        return dets

    def get_slot_pose(self, slot_name: str) -> PoseSE3 | None:
        """Return latest world-frame `PoseSE3` of a localized fixture slot (`tray`, `hole_m8`, `hex_m8`, etc.)."""
        return self.fixture_slots_world.get(slot_name)

    def _next_track_id(self, obj_type: str, mesh_name: str) -> tuple[str, str]:
        if obj_type == "fixture" and "fixture_plate" not in self._tracks:
            return "fixture_plate", "fixture_plate"
        if obj_type == "deck" and "card_deck" not in self._tracks:
            return "card_deck", "card_deck"
        prefix = mesh_name if obj_type in ("bolt", "nut", "washer") else obj_type
        idx = self._type_counters.get(prefix, 0)
        self._type_counters[prefix] = idx + 1
        tid = f"{prefix}_{idx}"
        return tid, tid

    def _build_robot_exclusion_mask(
        self,
        xw: np.ndarray,
        yw: np.ndarray,
        zw: np.ndarray,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
    ) -> np.ndarray:
        """Compute pixel mask of points belonging to the UR12e arm or 2F-140 gripper linkages.

        Uses a wider 6.0 cm envelope above `table_plane_z + 0.020 m` (clears all 2F-140 knuckles,
        outer/inner fingers, and wrist housing) and a tight 1.8 cm pad mask below `0.020 m` so
        target fasteners resting between the open jaws remain cleanly visible during grasping.
        """
        robot_mask = np.zeros(xw.shape, dtype=bool)
        z_midair = self.rig.table_plane_z + 0.020

        if robot_link_positions:
            for lpos in robot_link_positions:
                lp = np.asarray(lpos, dtype=np.float64)
                if lp[2] > 0.28:
                    continue
                d2 = (xw - lp[0]) ** 2 + (yw - lp[1]) ** 2 + (zw - lp[2]) ** 2
                # Above 2cm off mat: generous 6.0cm sphere clears knuckles/linkages completely
                robot_mask |= (zw > z_midair) & (d2 <= (0.060 ** 2))
                # Near mat surface: tight 1.8cm sphere around low pads preserves fastener between jaws
                if lp[2] < 0.055:
                    robot_mask |= (zw <= z_midair) & (d2 <= (0.018 ** 2))

        if ee_pose is not None:
            # Always exclude the gripper upper body/knuckles cylinder sitting above the TCP
            ep = ee_pose.pos
            dxy2 = (xw - ep[0]) ** 2 + (yw - ep[1]) ** 2
            robot_mask |= (zw > max(z_midair, ep[2] + 0.015)) & (zw < ep[2] + 0.28) & (dxy2 <= (0.095 ** 2))

        return robot_mask

    def _segment_overhead(
        self,
        frame: RGBDFrame,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
        external_masks: list[dict[str, Any]] | None = None,
    ) -> tuple[list[_RawDetection], np.ndarray]:
        """Segment tabletop objects above calibrated felt plane from Overhead RGB-D.

        Returns `(detections, robot_occluded_mask)` where `robot_occluded_mask` (H, W) bool marks
        overhead pixels occluded by the hovering robot arm (`Z > table_plane_z + max_object_height`).
        """
        rgb = frame.rgb
        depth_m = frame.depth_m
        if depth_m is None:
            depth_m, _ = self.daniel_adapter.recover_metric_depth(
                rgb, frame.intrinsics, frame.extrinsics, table_plane_z=self.rig.table_plane_z
            )

        h, w = depth_m.shape[:2]
        intr = frame.intrinsics
        T_wc = frame.extrinsics

        # Cache RANSAC camera-plane refinement across static-camera frames (refresh every 15 ticks or on cam move)
        cam_key = (
            round(float(T_wc.pos[0]), 4),
            round(float(T_wc.pos[1]), 4),
            round(float(T_wc.pos[2]), 4),
            round(float(T_wc.quat_xyzw[0]), 4),
            round(float(T_wc.quat_xyzw[1]), 4),
            round(float(T_wc.quat_xyzw[2]), 4),
            round(float(T_wc.quat_xyzw[3]), 4),
            w,
            h,
        )
        need_plane_refresh = (
            self._cached_cam_key != cam_key
            or self._plane_frame_count % 15 == 0
        )
        self._plane_frame_count += 1

        # Online RANSAC table-plane extrinsic correction when camera pose is perturbed/tilted
        plane_refine_info: dict[str, Any] = {"refined": False}
        if self.auto_refine_camera_plane and self.use_ransac_table_plane:
            if need_plane_refresh or self._cached_T_wc is None:
                T_wc_ref, plane_refine_info = self.rig.refine_overhead_extrinsics_from_table_plane(
                    depth_m, nominal_extrinsics=T_wc, intrinsics=intr, stride=4 if w <= 400 else 6
                )
                if plane_refine_info.get("refined") and (
                    abs(plane_refine_info.get("tilt_corr_deg", 0.0)) > 0.25
                    or abs(plane_refine_info.get("dz_corr_mm", 0.0)) > 1.5
                ):
                    T_wc = T_wc_ref
                self._cached_T_wc = T_wc
                self._cached_cam_key = cam_key
            else:
                T_wc = self._cached_T_wc

        # Vectorized full-image backprojection into world frame
        ys, xs = np.mgrid[0:h, 0:w]
        z_cam = depth_m.astype(np.float64)
        valid = np.isfinite(z_cam) & (z_cam > 0.05) & (z_cam < 2.5)
        x_cam = (xs.astype(np.float64) - intr.cx) * z_cam / intr.fx
        y_cam = (ys.astype(np.float64) - intr.cy) * z_cam / intr.fy

        R = T_wc.rot_matrix()
        t = T_wc.pos
        xw = R[0, 0] * x_cam + R[0, 1] * y_cam + R[0, 2] * z_cam + t[0]
        yw = R[1, 0] * x_cam + R[1, 1] * y_cam + R[1, 2] * z_cam + t[1]
        zw = R[2, 0] * x_cam + R[2, 1] * y_cam + R[2, 2] * z_cam + t[2]

        # Restrict to calibrated tabletop mat workspace
        hx, hy = self.rig.mat_half_extents_xy
        in_mat = valid & (np.abs(xw) <= hx + 0.004) & (np.abs(yw) <= hy + 0.004)

        # Color- & lighting-invariant RANSAC tabletop plane fitting directly from depth!
        if self.use_ransac_table_plane:
            if need_plane_refresh:
                step = 4 if w <= 400 else 6
                sub_mask = in_mat[::step, ::step] & (zw[::step, ::step] < self.rig.table_plane_z + 0.08)
                if int(np.sum(sub_mask)) >= 30:
                    sub_pts = np.column_stack(
                        [xw[::step, ::step][sub_mask], yw[::step, ::step][sub_mask], zw[::step, ::step][sub_mask]]
                    )
                    n_pl, d_pl, _ = fit_plane_ransac(sub_pts, dist_thresh_m=0.0015, n_iters=40)
                    if n_pl[2] < 0.0:
                        n_pl, d_pl = -n_pl, -d_pl
                    # Sanity guard: fitted tabletop plane must be within 12 deg of world +Z
                    if n_pl[2] > 0.97:
                        self._last_plane_normal = n_pl
                        self._last_plane_d = d_pl
                    else:
                        self._last_plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        self._last_plane_d = -float(self.rig.table_plane_z)
                else:
                    self._last_plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    self._last_plane_d = -float(self.rig.table_plane_z)
        else:
            self._last_plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self._last_plane_d = -float(self.rig.table_plane_z)

        n_pl = self._last_plane_normal
        d_pl = self._last_plane_d
        # Signed perpendicular height above fitted tabletop plane (completely color/lighting invariant!)
        h_above_plane = n_pl[0] * xw + n_pl[1] * yw + n_pl[2] * zw + d_pl

        # Tabletop plane removal + height ceiling (rejects hovering robot arm)
        robot_self = self._build_robot_exclusion_mask(
            xw, yw, zw, robot_link_positions=robot_link_positions, ee_pose=ee_pose
        )
        robot_occ_raw = (valid & (h_above_plane > self.max_object_height_m)) | robot_self
        fg = in_mat & (h_above_plane >= self.height_thresh_m) & (h_above_plane <= self.max_object_height_m) & (~robot_self)

        # Dilate robot occlusion silhouette slightly so tracks at arm edges are protected from decay
        dil_k = 5 if w <= 400 else 9
        robot_occluded_mask = cv2.dilate(
            robot_occ_raw.astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)
        ).astype(bool)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Scale min pixel area cleanly with image resolution so small M6 nuts/washers survive at 320x240!
        res_scale = float(w * h) / float(640 * 480)
        min_area_px = max(3, int(round(10.0 * res_scale)))

        # Optional open-vocab / external masks hook (e.g. Grounded-SAM / VLM)
        instance_masks: list[tuple[np.ndarray, dict[str, Any]]] = []
        if external_masks:
            for m_entry in external_masks:
                m = np.asarray(m_entry["mask"], dtype=bool) & in_mat
                if int(np.sum(m)) >= min_area_px:
                    instance_masks.append((m, m_entry))
        else:
            # Skip asymmetric 2x2 morphological opening (whose top-left anchor shifts centroids by 0.5 px!);
            # `area < min_area_px` already rejects isolated depth-noise speckles with zero centroid bias.
            fg_clean = fg.astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area_px:
                    continue
                x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
                y0 = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                inst_mask = labels == lbl
                # 2-level height-layer splitting: if a merged blob mixes flat 1.2mm playing-card
                # pixels (h < 3.2 mm) with taller fasteners/chips/deck (h >= 4.5 mm), peel off the
                # tall protruding objects at h >= 3.6 mm so bolts/nuts touching cards are NEVER swallowed!
                h_blob = h_above_plane[inst_mask]
                flat_frac = float(np.mean(h_blob < 0.0032))
                tall_max = float(np.percentile(h_blob, 97))
                if flat_frac >= 0.18 and tall_max >= 0.0045 and area >= max(min_area_px * 3, 18):
                    tall_mask = inst_mask & (h_above_plane >= 0.0036)
                    n_sub, sub_lbls, sub_stats, _ = cv2.connectedComponentsWithStats(
                        tall_mask.astype(np.uint8), connectivity=8
                    )
                    added_sub = False
                    for sl in range(1, n_sub):
                        s_area = int(sub_stats[sl, cv2.CC_STAT_AREA])
                        if s_area < min_area_px:
                            continue
                        sx0 = int(sub_stats[sl, cv2.CC_STAT_LEFT])
                        sy0 = int(sub_stats[sl, cv2.CC_STAT_TOP])
                        sbw = int(sub_stats[sl, cv2.CC_STAT_WIDTH])
                        sbh = int(sub_stats[sl, cv2.CC_STAT_HEIGHT])
                        instance_masks.append(
                            (sub_lbls == sl, {"bbox_2d": (sx0, sy0, sx0 + sbw, sy0 + sbh), "area": s_area})
                        )
                        added_sub = True
                    # Also keep the remaining flat card pixels if they form a clean card
                    if added_sub:
                        rem_mask = inst_mask & (~tall_mask)
                        if int(np.sum(rem_mask)) >= max(min_area_px * 4, 24):
                            ry, rx = np.nonzero(rem_mask)
                            instance_masks.append(
                                (
                                    rem_mask,
                                    {
                                        "bbox_2d": (int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1),
                                        "area": len(ry),
                                    },
                                )
                            )
                        continue
                instance_masks.append((inst_mask, {"bbox_2d": (x0, y0, x0 + bw, y0 + bh), "area": area}))

        detections: list[_RawDetection] = []
        queue: list[tuple[np.ndarray, dict[str, Any], bool]] = [(m, meta, False) for m, meta in instance_masks]
        while queue:
            inst_mask, meta, already_split = queue.pop(0)
            ys_i, xs_i = np.nonzero(inst_mask)
            is_deck_occ_fastener = bool(meta.get("deck_occluded_fastener", False))
            eff_min_area = 2 if is_deck_occ_fastener else min_area_px
            if len(ys_i) < eff_min_area:
                continue
            pts_w = np.column_stack([xw[ys_i, xs_i], yw[ys_i, xs_i], zw[ys_i, xs_i]])

            # Trim extreme height outliers relative to RANSAC-fitted tabletop plane
            h_vals = h_above_plane[ys_i, xs_i]
            z_hi = float(np.percentile(pts_w[:, 2], 97))
            z_lo = float(np.percentile(pts_w[:, 2], 5))
            lz = max(float(np.percentile(h_vals, 97)), 0.0012)
            # Keep upper surface points for clean XY footprint estimation
            xy_keep = h_vals >= max(0.0005, 0.25 * lz)
            xy_pts = pts_w[xy_keep, :2] if int(np.sum(xy_keep)) >= 3 else pts_w[:, :2]

            # Oriented 2D minimum-area bounding box in world XY (cv2.minAreaRect in mm for precision)
            pts_mm = (xy_pts * 1000.0).astype(np.float32)
            (cx_mm, cy_mm), (w_mm, h_mm), angle_deg = cv2.minAreaRect(pts_mm)
            cx_m, cy_m = float(cx_mm) * 0.001, float(cy_mm) * 0.001
            # Add 1 pixel-footprint padding when small component has few pixel centers (prevents underestimating M6 size at 320x240)
            px_footprint_m = float(np.median(z_cam[ys_i, xs_i])) / float(intr.fx)
            pad_m = 0.75 * px_footprint_m if len(ys_i) < 25 else 0.0
            w_m = float(w_mm) * 0.001 + pad_m
            h_m = float(h_mm) * 0.001 + pad_m
            yaw = math.radians(float(angle_deg))
            # Standardize so local +X is the major axis (lx >= ly)
            if w_m < h_m:
                lx, ly = h_m, w_m
                yaw += math.pi * 0.5
            else:
                lx, ly = w_m, h_m
            if is_deck_occ_fastener:
                # One side of this fastener is shadowed by an adjacent 18 mm card_deck perspective overhang
                ly = max(ly, 1.20 * px_footprint_m)
                lx = max(lx, ly)
            # Wrap yaw to [-pi/2, pi/2)
            yaw = ((yaw + math.pi * 0.5) % math.pi) - math.pi * 0.5

            # Check if this blob borders the hovering robot arm silhouette (partial arm occlusion!)
            bx0 = max(0, int(xs_i.min()) - 3)
            by0 = max(0, int(ys_i.min()) - 3)
            bx1 = min(w, int(xs_i.max()) + 4)
            by1 = min(h, int(ys_i.max()) + 4)
            occ_crop = robot_occluded_mask[by0:by1, bx0:bx1]
            raw_occ_crop = robot_occ_raw[by0:by1, bx0:bx1]
            touches_arm = False
            strictly_clipped_by_arm = False
            if np.any(occ_crop):
                inst_crop = inst_mask[by0:by1, bx0:bx1].astype(np.uint8)
                inst_dil = cv2.dilate(inst_crop, np.ones((5, 5), np.uint8)).astype(bool)
                touches_arm = bool(np.any(inst_dil & occ_crop))
                if np.any(raw_occ_crop):
                    inst_adj = cv2.dilate(inst_crop, np.ones((3, 3), np.uint8)).astype(bool)
                    strictly_clipped_by_arm = bool(np.any(inst_adj & raw_occ_crop))

            # For clutter-split sub-fragments resting on top of another surface (e.g. a 2 mm card strip
            # perched on the deck), use self-thickness so flat elevated strips never become fake bolts!
            lz_cls = (
                max(z_hi - z_lo, 0.0012)
                if (already_split and z_lo > (self.rig.table_plane_z + 0.008))
                else lz
            )
            solid_tall_px = int(np.sum(h_vals >= 0.0065))
            tall_frac = float(solid_tall_px) / float(max(len(h_vals), 1))
            rgb_pix = rgb[ys_i, xs_i]
            hsv_pix = hsv[ys_i, xs_i]
            obj_type, material, color, mesh_name, symmetry = classify_object_from_obb_and_hsv(
                lx=lx,
                ly=ly,
                lz=lz_cls,
                rgb_pixels=rgb_pix,
                hsv_pixels=hsv_pix,
                center_xy=(cx_m, cy_m),
                mat_half_extents=self.rig.mat_half_extents_xy,
                arm_occluded=touches_arm,
                tall_frac=tall_frac,
            )

            # Peel off flat-top fasteners tucked directly beside a tall 18 mm `card_deck`
            # (oblique overhead perspective overhang can leave 2+ flat-top nut pixels at 4.4-9.8 mm
            # with distinct chromaticity `(a, b)` from the deck — luminance-invariant so shaded deck
            # side-walls NEVER trigger!).
            if obj_type == "deck" and not already_split and lz >= 0.014:
                deck_top_sel = h_vals >= (lz - 0.0035)
                if int(np.sum(deck_top_sel)) >= 12:
                    deck_ab = np.median(lab[ys_i[deck_top_sel], xs_i[deck_top_sel], 1:3], axis=0)
                    dab_deck = np.linalg.norm(lab[ys_i, xs_i, 1:3] - deck_ab[None, :], axis=1)
                    step_sel = (h_vals >= 0.0044) & (h_vals <= 0.0098) & (dab_deck >= 28.0)
                    if int(np.sum(step_sel)) >= 2:
                        step_mask = np.zeros((h, w), dtype=np.uint8)
                        step_mask[ys_i[step_sel], xs_i[step_sel]] = 1
                        n_st, st_lbls, st_stats, _ = cv2.connectedComponentsWithStats(step_mask, connectivity=8)
                        for sl in range(1, n_st):
                            s_area = int(st_stats[sl, cv2.CC_STAT_AREA])
                            if not (2 <= s_area <= 18):
                                continue
                            s_mask = st_lbls == sl
                            s_h = h_above_plane[s_mask]
                            if float(np.max(s_h) - np.min(s_h)) > 0.0015:
                                continue
                            sx0 = int(st_stats[sl, cv2.CC_STAT_LEFT])
                            sy0 = int(st_stats[sl, cv2.CC_STAT_TOP])
                            sbw = int(st_stats[sl, cv2.CC_STAT_WIDTH])
                            sbh = int(st_stats[sl, cv2.CC_STAT_HEIGHT])
                            queue.append(
                                (
                                    s_mask,
                                    {
                                        "bbox_2d": (sx0, sy0, sx0 + sbw, sy0 + sbh),
                                        "area": s_area,
                                        "deck_occluded_fastener": True,
                                    },
                                    True,
                                )
                            )

            # Zero-erosion (Lab, height) region-growing sub-segmentation for merged clutter piles
            # (e.g. thin 2-px-wide M6 bolts touching cards/deck/chips!): preserves EVERY pixel
            # instead of deleting seam pixels, splitting touching objects cleanly even at 320x240!
            if (
                obj_type == "clutter"
                and not already_split
                and lz >= 0.0045
                and len(ys_i) >= max(min_area_px * 4, 24)
            ):
                sx0, sy0 = int(xs_i.min()), int(ys_i.min())
                sx1, sy1 = int(xs_i.max()) + 1, int(ys_i.max()) + 1
                sub_mask = inst_mask[sy0:sy1, sx0:sx1]
                lab_crop = lab[sy0:sy1, sx0:sx1]
                h_crop = h_above_plane[sy0:sy1, sx0:sx1]
                sh, sw = sub_mask.shape

                # Precompute horizontal & vertical similarity edges (zero pixels eroded!)
                sim_r = np.zeros((sh, sw), dtype=bool)
                sim_d = np.zeros((sh, sw), dtype=bool)
                if sw > 1:
                    dlab_x = np.linalg.norm(lab_crop[:, 1:, :] - lab_crop[:, :-1, :], axis=2)
                    dh_x = np.abs(h_crop[:, 1:] - h_crop[:, :-1])
                    sim_r[:, :-1] = sub_mask[:, :-1] & sub_mask[:, 1:] & (dlab_x < 28.0) & (dh_x < 0.0042)
                if sh > 1:
                    dlab_y = np.linalg.norm(lab_crop[1:, :, :] - lab_crop[:-1, :, :], axis=2)
                    dh_y = np.abs(h_crop[1:, :] - h_crop[:-1, :])
                    sim_d[:-1, :] = sub_mask[:-1, :] & sub_mask[1:, :] & (dlab_y < 28.0) & (dh_y < 0.0042)

                # Fast BFS connected components over similarity edges
                visited = np.zeros((sh, sw), dtype=bool)
                sub_comps: list[tuple[list[int], list[int], bool]] = []
                parent_top_sel = h_vals >= (lz - 0.0035)
                parent_top_ab = (
                    np.median(lab[ys_i[parent_top_sel], xs_i[parent_top_sel], 1:3], axis=0)
                    if (lz >= 0.014 and int(np.sum(parent_top_sel)) >= 10)
                    else None
                )
                fg_ys, fg_xs = np.nonzero(sub_mask)
                for sy_s, sx_s in zip(fg_ys.tolist(), fg_xs.tolist()):
                    if visited[sy_s, sx_s]:
                        continue
                    visited[sy_s, sx_s] = True
                    stack = [(sy_s, sx_s)]
                    c_ys: list[int] = []
                    c_xs: list[int] = []
                    while stack:
                        cy, cx = stack.pop()
                        c_ys.append(cy)
                        c_xs.append(cx)
                        if cx + 1 < sw and sim_r[cy, cx] and not visited[cy, cx + 1]:
                            visited[cy, cx + 1] = True
                            stack.append((cy, cx + 1))
                        if cx > 0 and sim_r[cy, cx - 1] and not visited[cy, cx - 1]:
                            visited[cy, cx - 1] = True
                            stack.append((cy, cx - 1))
                        if cy + 1 < sh and sim_d[cy, cx] and not visited[cy + 1, cx]:
                            visited[cy + 1, cx] = True
                            stack.append((cy + 1, cx))
                        if cy > 0 and sim_d[cy - 1, cx] and not visited[cy - 1, cx]:
                            visited[cy - 1, cx] = True
                            stack.append((cy - 1, cx))
                    if len(c_ys) >= min_area_px:
                        sub_comps.append((c_ys, c_xs, False))
                    elif len(c_ys) == 2 and parent_top_ab is not None:
                        # Recover 2-px flat-top hex nuts partially shadowed by an adjacent 18 mm deck overhang
                        ch = h_crop[c_ys, c_xs]
                        cab = np.median(lab_crop[c_ys, c_xs, 1:3], axis=0)
                        if (
                            float(np.min(ch)) >= 0.0044
                            and float(np.max(ch)) <= 0.0098
                            and float(np.max(ch) - np.min(ch)) <= 0.0015
                            and float(np.linalg.norm(cab - parent_top_ab)) >= 28.0
                        ):
                            sub_comps.append((c_ys, c_xs, True))

                if len(sub_comps) >= 2:
                    for c_ys, c_xs, is_deck_occ in sub_comps:
                        full_sub = np.zeros((h, w), dtype=bool)
                        gy = np.asarray(c_ys, dtype=np.int32) + sy0
                        gx = np.asarray(c_xs, dtype=np.int32) + sx0
                        full_sub[gy, gx] = True
                        queue.append(
                            (
                                full_sub,
                                {
                                    "bbox_2d": (int(gx.min()), int(gy.min()), int(gx.max()) + 1, int(gy.max()) + 1),
                                    "area": len(c_ys),
                                    "deck_occluded_fastener": is_deck_occ,
                                },
                                True,
                            )
                        )
                    continue

            # Discard stray deck-occluded sub-fragments unless they cleanly classify as a hex nut
            if is_deck_occ_fastener and obj_type != "nut":
                continue

            # Enforce competition rule: ignore ArUco markers when apriltags_allowed=False!
            if obj_type == "aruco" and not self.rig.apriltags_allowed:
                continue

            # Reject tiny fasteners directly cut off by the hovering robot arm (1-px adjacent to
            # un-dilated `robot_occ_raw`, e.g. a curved bolt shaft or bolt head peeking out from under
            # the arm). Preserve genuine flat-top hex nuts whose horizontal top face is intact
            # (h_med >= 0.88 * lz, >= 4 flat top pixels, and nut-valid height lz <= 9.2 mm).
            if strictly_clipped_by_arm and obj_type in ("nut", "washer", "bolt") and lx < 0.032:
                top_flat_px = int(np.sum(h_vals >= 0.85 * lz))
                is_intact_flat_nut = (
                    obj_type == "nut"
                    and lz <= 0.0092
                    and float(np.median(h_vals)) >= 0.88 * lz
                    and top_flat_px >= 4
                )
                if not is_intact_flat_nut:
                    continue

            # For cards & deck, OBJ mesh has local X = 63.5mm (short) and local Y = 88.9mm (long)
            if obj_type in ("card", "deck"):
                ext_ordered = np.array([ly, lx, lz], dtype=np.float64)
                yaw_mesh = yaw + math.pi * 0.5
            else:
                ext_ordered = np.array([lx, ly, lz], dtype=np.float64)
                yaw_mesh = yaw

            cz_m = self.rig.table_plane_z + 0.5 * lz
            # If object is clearly resting above another surface (e.g. stacked), use observed Z center
            if z_lo > self.rig.table_plane_z + 0.008:
                cz_m = 0.5 * (z_lo + z_hi)
                ext_ordered[2] = max(z_hi - z_lo, 0.002)

            # Reject thin elevated card slivers (< 4.5 mm self-thickness) mislabeled as bolts
            if obj_type == "bolt" and ext_ordered[2] < 0.0045:
                continue

            # Reject floating mid-air artifacts (e.g. unmasked gripper linkage edges hovering above table)
            if z_lo > self.rig.table_plane_z + 0.036 or cz_m > self.rig.table_plane_z + 0.052:
                continue

            # For thick planar-topped fixtures, extract top-deck/rim points (`h >= lz - 3 mm`)
            # for OBB XY center & major-axis yaw to eliminate off-nadir vertical side-wall perspective bias!
            fixture_clipped_by_arm = False
            if obj_type == "fixture":
                fix_model = self.mesh_library.get("fixture_plate")
                ref_lx = float(fix_model.extents[0]) if fix_model is not None else 0.180
                ref_ly = float(fix_model.extents[1]) if fix_model is not None else 0.110
                ref_lz = float(fix_model.extents[2]) if fix_model is not None else 0.018

                if lz >= 0.012:
                    top_keep = h_vals >= (lz - 0.0032)
                    if int(np.sum(top_keep)) >= 20:
                        top_xy_mm = (pts_w[top_keep, :2] * 1000.0).astype(np.float32)
                        (tcx_mm, tcy_mm), (tw_mm, th_mm), tang_deg = cv2.minAreaRect(top_xy_mm)
                        tw_m, th_m = float(tw_mm) * 0.001, float(th_mm) * 0.001
                        tyaw = math.radians(float(tang_deg))
                        if tw_m < th_m:
                            tlx, tly = th_m, tw_m
                            tyaw += math.pi * 0.5
                        else:
                            tlx, tly = tw_m, th_m
                        tyaw = ((tyaw + math.pi * 0.5) % math.pi) - math.pi * 0.5
                        min_tly = 0.048 if touches_arm else 0.085
                        if tlx >= 0.135 and tly >= min_tly:
                            cx_m, cy_m = float(tcx_mm) * 0.001, float(tcy_mm) * 0.001
                            lx, ly = tlx, tly
                            yaw = tyaw
                            yaw_mesh = tyaw
                            ext_ordered = np.array([lx, ly, lz], dtype=np.float64)

                # If arm clipped the fixture's Y extent (`ly < 0.095`), de-bias center toward the
                # arm-occluded side by `0.5 * (ref_ly - ly)` before running full CAD ICP!
                if touches_arm and ly < (ref_ly - 0.014):
                    fixture_clipped_by_arm = True
                    oy, ox = np.nonzero(occ_crop)
                    if len(oy) >= 4:
                        # Project occluded arm boundary pixels onto tabletop plane along camera rays
                        occ_u = (ox + bx0).astype(np.float64)
                        occ_v = (oy + by0).astype(np.float64)
                        rx_o = (occ_u - intr.cx) / intr.fx
                        ry_o = (occ_v - intr.cy) / intr.fy
                        dir_z_o = R[2, 0] * rx_o + R[2, 1] * ry_o + R[2, 2]
                        t_ray = (self.rig.table_plane_z + 0.5 * ref_lz - t[2]) / np.where(
                            np.abs(dir_z_o) > 1e-4, dir_z_o, -1.0
                        )
                        occ_xw = t[0] + t_ray * (R[0, 0] * rx_o + R[0, 1] * ry_o + R[0, 2])
                        occ_yw = t[1] + t_ray * (R[1, 0] * rx_o + R[1, 1] * ry_o + R[1, 2])
                        c_y0, s_y0 = math.cos(-yaw_mesh), math.sin(-yaw_mesh)
                        occ_yl = s_y0 * (occ_xw - cx_m) + c_y0 * (occ_yw - cy_m)
                        sign_y = 1.0 if float(np.median(occ_yl)) >= 0.0 else -1.0
                        shift_y = sign_y * 0.5 * max(0.0, ref_ly - ly)
                        cx_m += -math.sin(yaw_mesh) * shift_y
                        cy_m += math.cos(yaw_mesh) * shift_y
                    cz_m = self.rig.table_plane_z + 0.5 * ref_lz
                    ext_ordered = np.array([max(lx, ref_lx - 0.005), ref_ly, max(lz, ref_lz)], dtype=np.float64)

                # Resolve C1 0-deg vs 180-deg orientation directly from 3D depth asymmetry:
                # the competition fixture has its recessed tray (-10 mm) on local -X and raised deck on +X!
                c_y, s_y = math.cos(-yaw_mesh), math.sin(-yaw_mesh)
                dx_w = pts_w[:, 0] - cx_m
                dy_w = pts_w[:, 1] - cy_m
                x_loc = c_y * dx_w - s_y * dy_w
                neg_x = x_loc < -0.012
                pos_x = x_loc > 0.012
                if int(np.sum(neg_x)) >= 12 and int(np.sum(pos_x)) >= 12:
                    h_neg = float(np.mean(h_vals[neg_x]))
                    h_pos = float(np.mean(h_vals[pos_x]))
                    # Recessed tray must sit on local -X (lower mean height); flip 180 deg if on +X!
                    if h_pos + 0.0010 < h_neg:
                        yaw_mesh += math.pi

            pose = PoseSE3.from_pos_rot(np.array([cx_m, cy_m, cz_m], dtype=np.float64), _rot_z(yaw_mesh))
            bbox_2d = meta.get("bbox_2d")
            if bbox_2d is None:
                bbox_2d = (int(xs_i.min()), int(ys_i.min()), int(xs_i.max()) + 1, int(ys_i.max()) + 1)

            # Overhead CAD ICP refinement: always run on fixture_plate (verifies C1 6D pose!)
            # and optionally on fasteners when `use_overhead_icp=True`.
            conf = float(np.clip(0.65 + 0.30 * min(len(ys_i) / max(120.0 * res_scale, 10.0), 1.0), 0.55, 0.92))
            run_icp = (self.use_fixture_icp and obj_type == "fixture") or (
                self.use_overhead_icp and obj_type in ("bolt", "nut", "fixture", "deck")
            )
            if run_icp:
                # If fixture is already tracked stably within 1.5 cm, keep fast tracking without re-running full ICP!
                prev_fix = self._tracks.get("fixture_plate") if obj_type == "fixture" else None
                if (
                    prev_fix is not None
                    and prev_fix.hits >= 2
                    and not fixture_clipped_by_arm
                    and float(np.linalg.norm(prev_fix.pos[:2] - pose.pos[:2])) < 0.015
                ):
                    pose = canonicalize_pose_with_symmetry(pose, prev_fix.pose, symmetry="C2")
                    pose = PoseSE3.from_pos_rot(
                        0.5 * prev_fix.pos + 0.5 * pose.pos,
                        pose.rot_matrix(),
                    )
                else:
                    fp_res = self.pose_adapter.register(
                        rgb=rgb,
                        depth_m=depth_m,
                        intrinsics=intr,
                        T_world_cam=T_wc,
                        mask=inst_mask,
                        mesh_name=mesh_name,
                        symmetry=symmetry,
                        init_pose_world=pose,
                        table_plane_z=self.rig.table_plane_z,
                        upright_on_table=True,
                        iterations=10 if (obj_type == "fixture" and fixture_clipped_by_arm) else (8 if obj_type == "fixture" else 6),
                    )
                    pos_gate = 0.055 if fixture_clipped_by_arm else 0.030
                    if fp_res.confidence > 0.35 and np.linalg.norm(fp_res.T_world_obj.pos[:2] - pose.pos[:2]) < pos_gate:
                        if obj_type == "fixture":
                            icp_rot = fp_res.T_world_obj.rot_matrix()
                            pose_aligned = canonicalize_pose_with_symmetry(
                                pose, PoseSE3.from_pos_rot(pose.pos, icp_rot), symmetry="C2"
                            )
                            if fixture_clipped_by_arm:
                                # Keep the arm-debiased XY center (computed from unoccluded outer edge +
                                # exact 110 mm CAD width) while adopting CAD ICP's verified C1 orientation!
                                fused_rot = fuse_poses_se3(
                                    pose_aligned, fp_res.T_world_obj, weight_b=0.35, symmetry="C1"
                                ).rot_matrix()
                                pose = PoseSE3.from_pos_rot(pose_aligned.pos, fused_rot)
                            else:
                                fused_rot = fuse_poses_se3(
                                    pose_aligned, fp_res.T_world_obj, weight_b=0.20, symmetry="C1"
                                ).rot_matrix()
                                pose = PoseSE3.from_pos_rot(pose.pos, fused_rot)
                        else:
                            pose = fuse_poses_se3(pose, fp_res.T_world_obj, weight_b=0.65, symmetry=symmetry)
                        conf = max(conf, fp_res.confidence)

            detections.append(
                _RawDetection(
                    obj_type=obj_type,
                    material=material,
                    color=color,
                    mesh_name=mesh_name,
                    symmetry=symmetry,
                    pose=pose,
                    bbox_extents=ext_ordered,
                    confidence=conf,
                    bbox_2d_px=bbox_2d,
                    mask=inst_mask,
                    source_cams=["overhead"],
                    area_px=len(ys_i),
                    solid_tall_px=solid_tall_px,
                )
            )

        # Guarantee at most one `fixture` detection per frame: pick largest solid-height (`h >= 6.5 mm`) area!
        # (Real 180x110x18 mm fixture has ~3.5x more tall solid pixels than any card_deck+cards cluster.)
        fix_indices = [i for i, d in enumerate(detections) if d.obj_type == "fixture"]
        if len(fix_indices) > 1:
            best_fi = max(fix_indices, key=lambda i: detections[i].solid_tall_px)
            for i in fix_indices:
                if i != best_fi:
                    detections[i].obj_type = "clutter"
                    detections[i].mesh_name = "fixture_plate"

        return detections, robot_occluded_mask

    def _segment_wrist_direct(
        self,
        wrist_frame: RGBDFrame,
        overhead_frame: RGBDFrame,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
    ) -> list[_RawDetection]:
        """Directly detect tabletop objects from Wrist RGB-D (recovers arm-occluded objects!)."""
        rgb = wrist_frame.rgb
        depth_m = wrist_frame.depth_m
        if depth_m is None:
            depth_m, _ = self.daniel_adapter.recover_metric_depth(
                rgb, wrist_frame.intrinsics, wrist_frame.extrinsics, table_plane_z=self.rig.table_plane_z
            )

        h, w = depth_m.shape[:2]
        intr = wrist_frame.intrinsics
        T_wc = wrist_frame.extrinsics

        ys, xs = np.mgrid[0:h, 0:w]
        z_cam = depth_m.astype(np.float64)
        # Reject self-occluding gripper base very close to lens (< 0.09m) or far background
        valid = np.isfinite(z_cam) & (z_cam > 0.09) & (z_cam < 1.2)
        x_cam = (xs.astype(np.float64) - intr.cx) * z_cam / intr.fx
        y_cam = (ys.astype(np.float64) - intr.cy) * z_cam / intr.fy

        R = T_wc.rot_matrix()
        t = T_wc.pos
        xw = R[0, 0] * x_cam + R[0, 1] * y_cam + R[0, 2] * z_cam + t[0]
        yw = R[1, 0] * x_cam + R[1, 1] * y_cam + R[1, 2] * z_cam + t[1]
        zw = R[2, 0] * x_cam + R[2, 1] * y_cam + R[2, 2] * z_cam + t[2]

        hx, hy = self.rig.mat_half_extents_xy
        in_mat = valid & (np.abs(xw) <= hx + 0.004) & (np.abs(yw) <= hy + 0.004)
        z_min_fg = self.rig.table_plane_z + max(self.height_thresh_m, 0.0008)
        z_max_fg = self.rig.table_plane_z + self.max_object_height_m
        robot_self = self._build_robot_exclusion_mask(
            xw, yw, zw, robot_link_positions=robot_link_positions, ee_pose=ee_pose
        )
        fg = in_mat & (zw >= z_min_fg) & (zw <= z_max_fg) & (~robot_self)

        # Skip asymmetric 2x2 morphological opening so small M6 nuts (6-14 px in wrist view) survive!
        fg_clean = fg.astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Transform for projecting wrist detections into overhead image bbox_2d_px for SoM
        T_oh_world = overhead_frame.extrinsics.inverse()
        oh_intr = overhead_frame.intrinsics

        wrist_dets: list[_RawDetection] = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 6:
                continue
            bx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            by0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bbw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bbh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # Ignore fragments clipped by the wrist camera image border (partial views shift centroids)
            if bx0 <= 2 or by0 <= 2 or (bx0 + bbw) >= (w - 2) or (by0 + bbh) >= (h - 2):
                continue
            inst_mask = labels == lbl
            ys_i, xs_i = np.nonzero(inst_mask)
            pts_w = np.column_stack([xw[ys_i, xs_i], yw[ys_i, xs_i], zw[ys_i, xs_i]])

            z_hi = float(np.percentile(pts_w[:, 2], 97))
            z_lo = float(np.percentile(pts_w[:, 2], 5))
            lz = max(z_hi - self.rig.table_plane_z, 0.0012)
            xy_keep = pts_w[:, 2] >= (self.rig.table_plane_z + max(0.0005, 0.25 * lz))
            xy_pts = pts_w[xy_keep, :2] if int(np.sum(xy_keep)) >= 3 else pts_w[:, :2]

            pts_mm = (xy_pts * 1000.0).astype(np.float32)
            (cx_mm, cy_mm), (w_mm, h_mm), angle_deg = cv2.minAreaRect(pts_mm)
            cx_m, cy_m = float(cx_mm) * 0.001, float(cy_mm) * 0.001
            px_fp_w = float(np.median(z_cam[ys_i, xs_i])) / float(intr.fx)
            pad_w = 0.75 * px_fp_w if len(ys_i) < 25 else 0.0
            w_m = float(w_mm) * 0.001 + pad_w
            h_m = float(h_mm) * 0.001 + pad_w
            yaw = math.radians(float(angle_deg))
            if w_m < h_m:
                lx, ly = h_m, w_m
                yaw += math.pi * 0.5
            else:
                lx, ly = w_m, h_m
            yaw = ((yaw + math.pi * 0.5) % math.pi) - math.pi * 0.5

            obj_type, material, color, mesh_name, symmetry = classify_object_from_obb_and_hsv(
                lx=lx,
                ly=ly,
                lz=lz,
                rgb_pixels=rgb[ys_i, xs_i],
                hsv_pixels=hsv[ys_i, xs_i],
                center_xy=(cx_m, cy_m),
                mat_half_extents=self.rig.mat_half_extents_xy,
            )
            if obj_type == "aruco" and not self.rig.apriltags_allowed:
                continue

            if obj_type in ("card", "deck"):
                ext_ordered = np.array([ly, lx, lz], dtype=np.float64)
                yaw_mesh = yaw + math.pi * 0.5
            else:
                ext_ordered = np.array([lx, ly, lz], dtype=np.float64)
                yaw_mesh = yaw

            cz_m = self.rig.table_plane_z + 0.5 * lz
            if z_lo > self.rig.table_plane_z + 0.008:
                cz_m = 0.5 * (z_lo + z_hi)
                ext_ordered[2] = max(z_hi - z_lo, 0.002)

            # Reject floating mid-air gripper fragments or close-range lens-proximate finger links
            med_z_cam = float(np.median(z_cam[ys_i, xs_i]))
            if z_lo > self.rig.table_plane_z + 0.036 or cz_m > self.rig.table_plane_z + 0.052:
                continue
            if med_z_cam < 0.14 and z_lo > self.rig.table_plane_z + 0.020:
                continue

            pose = PoseSE3.from_pos_rot(np.array([cx_m, cy_m, cz_m], dtype=np.float64), _rot_z(yaw_mesh))

            # Project 3D point cloud into overhead image coordinates so VLM SoM gets valid bbox_2d_px
            pts_oh_cam = T_oh_world.transform_point(pts_w)
            uv_oh, valid_oh = oh_intr.project(pts_oh_cam)
            if int(np.sum(valid_oh)) >= 2:
                u0 = max(0, int(np.floor(uv_oh[valid_oh, 0].min())))
                v0 = max(0, int(np.floor(uv_oh[valid_oh, 1].min())))
                u1 = min(oh_intr.width, int(np.ceil(uv_oh[valid_oh, 0].max())) + 1)
                v1 = min(oh_intr.height, int(np.ceil(uv_oh[valid_oh, 1].max())) + 1)
                bbox_2d = (u0, v0, max(u0 + 2, u1), max(v0 + 2, v1))
            else:
                bbox_2d = (0, 0, 2, 2)

            wrist_dets.append(
                _RawDetection(
                    obj_type=obj_type,
                    material=material,
                    color=color,
                    mesh_name=mesh_name,
                    symmetry=symmetry,
                    pose=pose,
                    bbox_extents=ext_ordered,
                    confidence=float(np.clip(0.70 + 0.25 * min(area / 250.0, 1.0), 0.60, 0.94)),
                    bbox_2d_px=bbox_2d,
                    mask=inst_mask,
                    source_cams=["wrist"],
                    area_px=area,
                )
            )
        return wrist_dets

    def _refine_with_wrist(
        self,
        detections: list[_RawDetection],
        wrist_frame: RGBDFrame,
        overhead_frame: RGBDFrame,
        ee_pose: PoseSE3 | None = None,
        robot_link_positions: Sequence[np.ndarray] | None = None,
    ) -> int:
        """Close-range wrist RGB-D direct segmentation + FoundationPose/ICP 6D pose fusion.

        Handles BOTH:
        1. Wrist-visible objects already seen overhead -> multi-view SE(3) fusion + ICP refinement.
        2. Objects occluded from overhead by the robot arm -> direct wrist-only detection + ICP!
        """
        rgb = wrist_frame.rgb
        depth_m = wrist_frame.depth_m
        if depth_m is None:
            depth_m, _ = self.daniel_adapter.recover_metric_depth(
                rgb, wrist_frame.intrinsics, wrist_frame.extrinsics, table_plane_z=self.rig.table_plane_z
            )

        # Step A: Direct segmentation from wrist RGB-D (recovers arm-occluded objects!)
        wrist_direct = self._segment_wrist_direct(
            wrist_frame,
            overhead_frame=overhead_frame,
            robot_link_positions=robot_link_positions,
            ee_pose=ee_pose,
        )
        direct_fused_indices: set[int] = set()
        refined_count = 0

        for wd in wrist_direct:
            # Never fuse a partial/clutter wrist fragment into a full overhead `fixture_plate`
            # (a 50 mm clipped corner view of the fixture must not drag the 180 mm fixture center!).
            inside_oh_fixture = False
            for od in detections:
                if od.obj_type != "fixture":
                    continue
                rel_xy = od.pose.rot_matrix()[:2, :2].T @ (wd.pose.pos[:2] - od.pose.pos[:2])
                if (
                    abs(float(rel_xy[0])) <= 0.5 * float(od.bbox_extents[0]) + 0.015
                    and abs(float(rel_xy[1])) <= 0.5 * float(od.bbox_extents[1]) + 0.015
                ):
                    inside_oh_fixture = True
                    break
            if inside_oh_fixture and wd.obj_type in ("clutter", "card", "deck"):
                continue

            # Find nearest overhead detection (larger gate for large objects like fixture/card)
            best_idx = -1
            best_dist = float("inf")
            for idx, od in enumerate(detections):
                if od.obj_type == "fixture" and wd.obj_type != "fixture":
                    continue
                if wd.obj_type == "fixture" and od.obj_type != "fixture":
                    continue
                d_xy = float(np.linalg.norm(od.pose.pos[:2] - wd.pose.pos[:2]))
                gate = max(0.035, 0.65 * float(max(od.bbox_extents[0], od.bbox_extents[1], wd.bbox_extents[0], wd.bbox_extents[1])))
                if d_xy < gate and d_xy < best_dist:
                    best_dist = d_xy
                    best_idx = idx

            # Optionally run CAD ICP on this wrist detection (within per-frame budget)
            if self.use_wrist_icp and refined_count < self.max_wrist_refine_per_frame:
                target_mesh = detections[best_idx].mesh_name if best_idx >= 0 else wd.mesh_name
                target_sym = detections[best_idx].symmetry if best_idx >= 0 else wd.symmetry
                init_p = detections[best_idx].pose if best_idx >= 0 else wd.pose
                fp_res = self.pose_adapter.register(
                    rgb=rgb,
                    depth_m=depth_m,
                    intrinsics=wrist_frame.intrinsics,
                    T_world_cam=wrist_frame.extrinsics,
                    mask=wd.mask,
                    mesh_name=target_mesh,
                    symmetry=target_sym,
                    init_pose_world=init_p,
                    table_plane_z=self.rig.table_plane_z,
                    upright_on_table=True,
                    iterations=10,
                )
                if fp_res.confidence >= 0.40 and float(np.linalg.norm(fp_res.T_world_obj.pos - wd.pose.pos)) <= 0.035:
                    wd.pose = fuse_poses_se3(wd.pose, fp_res.T_world_obj, weight_b=0.75, symmetry=target_sym)
                    wd.confidence = min(0.99, max(wd.confidence, fp_res.confidence) + 0.04)

            if best_idx >= 0:
                od = detections[best_idx]
                w_wrist = float(np.clip(0.55 + 0.35 * wd.confidence, 0.55, 0.88))
                od.pose = fuse_poses_se3(od.pose, wd.pose, weight_b=w_wrist, symmetry=od.symmetry)
                od.confidence = min(0.99, max(od.confidence, wd.confidence) + 0.05)
                if "wrist" not in od.source_cams:
                    od.source_cams.append("wrist")
                direct_fused_indices.add(best_idx)
                refined_count += 1
            else:
                # Newly recovered object occluded from overhead by the robot arm!
                detections.append(wd)
                direct_fused_indices.add(len(detections) - 1)
                refined_count += 1

        # Step B: For any remaining overhead-only detections inside wrist FOV not caught above, run track_one
        if self.use_wrist_icp and refined_count < self.max_wrist_refine_per_frame and detections:
            intr = wrist_frame.intrinsics
            T_wc = wrist_frame.extrinsics
            T_cw = T_wc.inverse()
            ref_pt = ee_pose.pos if ee_pose is not None else T_wc.pos
            candidates: list[tuple[float, int]] = []
            for idx, det in enumerate(detections):
                if idx in direct_fused_indices:
                    continue
                pt_cam = T_cw.transform_point(det.pose.pos)
                if pt_cam[2] < 0.05 or pt_cam[2] > 0.85:
                    continue
                uv, valid = intr.project(pt_cam[None, :])
                if not bool(valid[0]):
                    continue
                u, v = float(uv[0, 0]), float(uv[0, 1])
                if u < 12 or u > intr.width - 12 or v < 12 or v > intr.height - 12:
                    continue
                candidates.append((float(np.linalg.norm(det.pose.pos - ref_pt)), idx))

            candidates.sort(key=lambda c: c[0])
            budget = self.max_wrist_refine_per_frame - refined_count
            for _, idx in candidates[:budget]:
                det = detections[idx]
                fp_res = self.pose_adapter.track_one(
                    rgb=rgb,
                    depth_m=depth_m,
                    intrinsics=intr,
                    T_world_cam=T_wc,
                    mesh_name=det.mesh_name,
                    prev_pose_world=det.pose,
                    symmetry=det.symmetry,
                    table_plane_z=self.rig.table_plane_z,
                    upright_on_table=True,
                    iterations=10,
                )
                pos_jump = float(np.linalg.norm(fp_res.T_world_obj.pos - det.pose.pos))
                if fp_res.confidence >= 0.40 and pos_jump <= 0.030:
                    w_wrist = float(np.clip(0.55 + 0.35 * fp_res.confidence, 0.55, 0.88))
                    det.pose = fuse_poses_se3(det.pose, fp_res.T_world_obj, weight_b=w_wrist, symmetry=det.symmetry)
                    det.confidence = min(0.99, max(det.confidence, fp_res.confidence) + 0.05)
                    if "wrist" not in det.source_cams:
                        det.source_cams.append("wrist")
                    refined_count += 1

        return refined_count

    def _recover_fixture_from_multicam_cloud(
        self,
        overhead_frame: RGBDFrame,
        wrist_frame: RGBDFrame,
        existing_detections: list[_RawDetection],
        robot_occluded_mask: np.ndarray,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        ee_pose: PoseSE3 | None = None,
    ) -> _RawDetection | None:
        """Recover heavily forearm-occluded `fixture_plate` by fusing Wrist + Overhead 3D point clouds.

        Combines:
        1. Unmasked tall tabletop points (`h in [6.5 mm, 24 mm]`) from wrist RGB-D (including
           border-touching regions, since the 180 mm fixture often spans the wrist FOV edge)
           and overhead arm-border slivers.
        2. Free-space consistency against BOTH overhead & wrist observed empty-tabletop depth maps
           (eliminating ambiguous edge-extension directions under partial occlusion!).
        3. CAD `fixture_plate.obj` Z-profile + Chamfer scoring across 4 OBB-aligned cardinal yaws
           to resolve exact `C1` orientation (recessed tray `-X` vs hole/hex deck `+X`).
        """
        if wrist_frame.depth_m is None or overhead_frame.depth_m is None:
            return None

        fix_model = self.mesh_library.get("fixture_plate")
        ref_lx = float(fix_model.extents[0]) if fix_model is not None else 0.180
        ref_ly = float(fix_model.extents[1]) if fix_model is not None else 0.110
        ref_lz = float(fix_model.extents[2]) if fix_model is not None else 0.018

        hx, hy = self.rig.mat_half_extents_xy
        n_pl = self._last_plane_normal
        d_pl = self._last_plane_d

        # Helper to backproject a frame & extract (pts_tall, pts_empty_table)
        def _extract_cloud(
            frame: RGBDFrame,
            T_wc: PoseSE3,
            only_near_occ: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            depth = frame.depth_m
            assert depth is not None
            fh, fw = depth.shape[:2]
            intr = frame.intrinsics
            ys, xs = np.mgrid[0:fh, 0:fw]
            zc = depth.astype(np.float64)
            valid = np.isfinite(zc) & (zc > 0.08) & (zc < 2.4)
            xc = (xs.astype(np.float64) - intr.cx) * zc / intr.fx
            yc = (ys.astype(np.float64) - intr.cy) * zc / intr.fy
            Rf = T_wc.rot_matrix()
            tf = T_wc.pos
            xw = Rf[0, 0] * xc + Rf[0, 1] * yc + Rf[0, 2] * zc + tf[0]
            yw = Rf[1, 0] * xc + Rf[1, 1] * yc + Rf[1, 2] * zc + tf[1]
            zw = Rf[2, 0] * xc + Rf[2, 1] * yc + Rf[2, 2] * zc + tf[2]
            h_pl = n_pl[0] * xw + n_pl[1] * yw + n_pl[2] * zw + d_pl
            in_mat = valid & (np.abs(xw) <= hx + 0.004) & (np.abs(yw) <= hy + 0.004)
            robot_self = self._build_robot_exclusion_mask(
                xw, yw, zw, robot_link_positions=robot_link_positions, ee_pose=ee_pose
            )
            tall = in_mat & (h_pl >= 0.0065) & (h_pl <= 0.026) & (~robot_self)
            if only_near_occ is not None:
                occ_near = cv2.dilate(only_near_occ.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
                tall &= occ_near
            empty = in_mat & (h_pl >= -0.004) & (h_pl <= 0.0035) & (~robot_self)
            pts_t = np.column_stack([xw[tall], yw[tall], h_pl[tall]])
            rgb_t = frame.rgb[tall]
            pts_e = np.column_stack([xw[empty], yw[empty]])
            return pts_t, rgb_t, pts_e, h_pl

        T_oh = self._cached_T_wc if self._cached_T_wc is not None else overhead_frame.extrinsics
        pts_w_tall, rgb_w_tall, pts_w_empty, _ = _extract_cloud(wrist_frame, wrist_frame.extrinsics)
        pts_o_tall, rgb_o_tall, pts_o_empty, _ = _extract_cloud(
            overhead_frame, T_oh, only_near_occ=robot_occluded_mask
        )

        # Combine wrist + overhead arm-border tall points
        if len(pts_w_tall) == 0 and len(pts_o_tall) == 0:
            return None
        pts_all = np.vstack([p for p in (pts_w_tall, pts_o_tall) if len(p) > 0])
        rgb_all = np.vstack([r for r in (rgb_w_tall, rgb_o_tall) if len(r) > 0])
        if len(pts_all) < 80:
            return None

        # Exclude points belonging to large non-fixture tall clutter (`card_deck`, stacked `poker_chip`)
        # without punching holes in the fixture itself from small adjacent/tray-floor fastener blobs!
        keep_mask = np.ones(len(pts_all), dtype=bool)
        for d in existing_detections:
            if d.obj_type in ("deck", "chip"):
                r_ex = 0.5 * float(max(d.bbox_extents[0], d.bbox_extents[1])) + 0.008
                d2 = (pts_all[:, 0] - d.pose.pos[0]) ** 2 + (pts_all[:, 1] - d.pose.pos[1]) ** 2
                keep_mask &= d2 > (r_ex * r_ex)
        pts_all = pts_all[keep_mask]
        rgb_all = rgb_all[keep_mask]
        if len(pts_all) < 80:
            return None

        # Rasterize fused world-XY tall points onto a 4 mm grid to isolate the largest solid fixture cluster
        cell = 0.004
        gx = np.clip(((pts_all[:, 0] + hx) / cell).astype(np.int32), 0, int(2 * hx / cell))
        gy = np.clip(((pts_all[:, 1] + hy) / cell).astype(np.int32), 0, int(2 * hy / cell))
        grid_h = int(2 * hy / cell) + 1
        grid_w = int(2 * hx / cell) + 1
        occ_grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        occ_grid[gy, gx] = 1
        # Bridge tiny 1-cell gaps between overhead & wrist views
        occ_closed = cv2.morphologyEx(occ_grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_lbl, lbl_grid, stats, _ = cv2.connectedComponentsWithStats(occ_closed, connectivity=8)
        if n_lbl <= 1:
            return None

        # Pick largest tall cluster whose max height matches the 18 mm fixture (`>= 14 mm`)
        best_lbl = -1
        best_cells = 0
        for lbl in range(1, n_lbl):
            cells = int(stats[lbl, cv2.CC_STAT_AREA])
            if cells < 160:  # >= 25.6 cm^2 (filters out small bolts/nuts/chips)
                continue
            in_c = lbl_grid[gy, gx] == lbl
            if int(np.sum(in_c)) < 60:
                continue
            h_max_c = float(np.percentile(pts_all[in_c, 2], 95))
            if 0.014 <= h_max_c <= 0.025 and cells > best_cells:
                best_cells = cells
                best_lbl = lbl

        if best_lbl < 0:
            return None

        in_fix = lbl_grid[gy, gx] == best_lbl
        pts_fix = pts_all[in_fix]  # (N, 3) with [xw, yw, h_above_plane]
        rgb_fix = rgb_all[in_fix]

        # Build fast 4 mm empty-tabletop occupancy grid from BOTH overhead & wrist views (free-space test!)
        empty_grid = np.zeros((grid_h, grid_w), dtype=bool)
        for pe in (pts_w_empty, pts_o_empty):
            if len(pe) > 0:
                ex = np.clip(((pe[:, 0] + hx) / cell).astype(np.int32), 0, grid_w - 1)
                ey = np.clip(((pe[:, 1] + hy) / cell).astype(np.int32), 0, grid_h - 1)
                empty_grid[ey, ex] = True
        # Erode empty grid by 1 cell so fixture border pixels don't falsely count as empty tabletop
        empty_grid = cv2.erode(empty_grid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

        # Compute OBB of top-deck points (h >= 14.5 mm) to get accurate principal orientation modulo 90 deg
        h_hi = float(np.percentile(pts_fix[:, 2], 97))
        top_sel = pts_fix[:, 2] >= (h_hi - 0.0035)
        pts_top_xy = pts_fix[top_sel, :2] if int(np.sum(top_sel)) >= 30 else pts_fix[:, :2]
        (cx_mm, cy_mm), (w_mm, h_mm), ang_deg = cv2.minAreaRect((pts_top_xy * 1000.0).astype(np.float32))
        base_yaw = math.radians(float(ang_deg))
        if w_mm < h_mm:
            base_yaw += math.pi * 0.5
        base_yaw = ((base_yaw + math.pi * 0.5) % math.pi) - math.pi * 0.5

        # Downsample observed fixture points for fast hypothesis scoring
        if len(pts_fix) > 320:
            idx_s = np.linspace(0, len(pts_fix) - 1, 320, dtype=np.int32)
            pts_sub = pts_fix[idx_s]
        else:
            pts_sub = pts_fix

        # Precompute CAD fixture top-surface grid points (local XY + expected surface height h_cad)
        # Fixture local frame: x in [-0.09, +0.09], y in [-0.055, +0.055], tray at x in [-0.084,-0.012], y in [-0.043,0.043] (h=0.008)
        gx_c, gy_c = np.meshgrid(
            np.linspace(-ref_lx * 0.46, ref_lx * 0.46, 13),
            np.linspace(-ref_ly * 0.44, ref_ly * 0.44, 9),
        )
        cad_xy = np.column_stack([gx_c.ravel(), gy_c.ravel()])  # (117, 2)

        def _expected_fixture_h(xl: np.ndarray, yl: np.ndarray) -> np.ndarray:
            in_tray = (xl >= -0.083) & (xl <= -0.013) & (np.abs(yl) <= 0.042)
            return np.where(in_tray, 0.008, ref_lz)

        # Evaluate 4 cardinal OBB orientations × 4 edge-aligned anchors (exact fit to unclipped edges!)
        best_score = -1e9
        best_cx, best_cy, best_yaw = float(cx_mm) * 0.001, float(cy_mm) * 0.001, base_yaw
        best_inlier_frac = 0.0

        for k_rot in range(4):
            yaw_cand = base_yaw + k_rot * (math.pi * 0.5)
            c_y, s_y = math.cos(-yaw_cand), math.sin(-yaw_cand)
            # Project top points into candidate local frame
            xl_all = c_y * pts_sub[:, 0] - s_y * pts_sub[:, 1]
            yl_all = s_y * pts_sub[:, 0] + c_y * pts_sub[:, 1]
            x_min, x_max = float(np.percentile(xl_all, 1)), float(np.percentile(xl_all, 99))
            y_min, y_max = float(np.percentile(yl_all, 1)), float(np.percentile(yl_all, 99))
            span_x = x_max - x_min
            span_y = y_max - y_min
            # Reject orientations where observed span exceeds true CAD fixture dimensions by > 16 mm
            if span_x > ref_lx + 0.016 or span_y > ref_ly + 0.016:
                continue

            # Candidate local centers anchored on left/right X edge & bottom/top Y edge (or midpoint if full span!)
            cx_cands = [0.5 * (x_min + x_max)] if span_x >= ref_lx - 0.012 else [x_min + 0.5 * ref_lx, x_max - 0.5 * ref_lx]
            cy_cands = [0.5 * (y_min + y_max)] if span_y >= ref_ly - 0.012 else [y_min + 0.5 * ref_ly, y_max - 0.5 * ref_ly]

            c_f, s_f = math.cos(yaw_cand), math.sin(yaw_cand)
            for cx_l in cx_cands:
                for cy_l in cy_cands:
                    # World center of this candidate
                    wx = c_f * cx_l - s_f * cy_l
                    wy = s_f * cx_l + c_f * cy_l
                    if abs(wx) > hx - 0.04 or abs(wy) > hy - 0.04:
                        continue

                    # 1. Observed point inclusion + 3D height-profile consistency (resolves C1 tray vs deck!)
                    dx_l = xl_all - cx_l
                    dy_l = yl_all - cy_l
                    inside = (np.abs(dx_l) <= 0.5 * ref_lx + 0.005) & (np.abs(dy_l) <= 0.5 * ref_ly + 0.005)
                    inlier_frac = float(np.mean(inside))
                    if inlier_frac < 0.80:
                        continue
                    h_exp = _expected_fixture_h(dx_l[inside], dy_l[inside])
                    h_err = float(np.mean(np.abs(pts_sub[inside, 2] - h_exp)))

                    # 2. Free-space consistency: fixture footprint MUST NOT overlap observed empty tabletop!
                    cad_wx = wx + c_f * cad_xy[:, 0] - s_f * cad_xy[:, 1]
                    cad_wy = wy + s_f * cad_xy[:, 0] + c_f * cad_xy[:, 1]
                    cgx = np.clip(((cad_wx + hx) / cell).astype(np.int32), 0, grid_w - 1)
                    cgy = np.clip(((cad_wy + hy) / cell).astype(np.int32), 0, grid_h - 1)
                    empty_viol_frac = float(np.mean(empty_grid[cgy, cgx]))

                    # Combined physical score: strongly penalize empty-tabletop violations & height mismatch!
                    score = 2.0 * inlier_frac - 6.0 * empty_viol_frac - 18.0 * h_err
                    if score > best_score:
                        best_score = score
                        best_cx, best_cy, best_yaw = wx, wy, yaw_cand
                        best_inlier_frac = inlier_frac

        if best_inlier_frac < 0.80 or best_score < 0.2:
            return None

        hsv_fix = cv2.cvtColor(rgb_fix.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        mat, col = _infer_material_and_color(rgb_fix, hsv_fix, "fixture")
        cz_m = self.rig.table_plane_z + 0.5 * ref_lz
        pose = PoseSE3.from_pos_rot(np.array([best_cx, best_cy, cz_m], dtype=np.float64), _rot_z(best_yaw))

        # Project recovered 3D fixture corners into overhead image for valid VLM SoM bbox_2d_px
        corners_local = np.array(
            [
                [-0.5 * ref_lx, -0.5 * ref_ly, 0.5 * ref_lz],
                [0.5 * ref_lx, -0.5 * ref_ly, 0.5 * ref_lz],
                [0.5 * ref_lx, 0.5 * ref_ly, 0.5 * ref_lz],
                [-0.5 * ref_lx, 0.5 * ref_ly, 0.5 * ref_lz],
            ],
            dtype=np.float64,
        )
        corners_w = pose.transform_point(corners_local)
        uv_oh, valid_oh = overhead_frame.intrinsics.project(T_oh.inverse().transform_point(corners_w))
        if int(np.sum(valid_oh)) >= 2:
            u0 = max(0, int(np.floor(uv_oh[valid_oh, 0].min())))
            v0 = max(0, int(np.floor(uv_oh[valid_oh, 1].min())))
            u1 = min(overhead_frame.intrinsics.width, int(np.ceil(uv_oh[valid_oh, 0].max())) + 1)
            v1 = min(overhead_frame.intrinsics.height, int(np.ceil(uv_oh[valid_oh, 1].max())) + 1)
            bbox_2d = (u0, v0, max(u0 + 2, u1), max(v0 + 2, v1))
        else:
            bbox_2d = (0, 0, 2, 2)

        cams = ["wrist"] if len(pts_o_tall) < 20 else ["overhead", "wrist"]
        return _RawDetection(
            obj_type="fixture",
            material=mat,
            color=col,
            mesh_name="fixture_plate",
            symmetry="C1",
            pose=pose,
            bbox_extents=np.array([ref_lx, ref_ly, ref_lz], dtype=np.float64),
            confidence=float(np.clip(0.75 + 0.20 * best_inlier_frac, 0.65, 0.94)),
            bbox_2d_px=bbox_2d,
            mask=np.zeros(overhead_frame.depth_m.shape[:2], dtype=bool),
            source_cams=cams,
            area_px=len(pts_fix),
            solid_tall_px=len(pts_fix),
        )

    def _update_tracks(
        self,
        detections: list[_RawDetection],
        timestamp: float,
        overhead_frame: RGBDFrame | None = None,
        robot_occluded_mask: np.ndarray | None = None,
    ) -> None:
        """Hungarian 3D association + alpha-beta constant-velocity filter with arm-occlusion persistence."""
        track_ids = list(self._tracks.keys())
        matched_tracks: set[str] = set()
        matched_dets: set[int] = set()

        if track_ids and detections:
            cost = np.full((len(track_ids), len(detections)), 1e3, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                tr = self._tracks[tid]
                dt = max(1e-3, min(timestamp - tr.last_timestamp, 0.5))
                pred_pos = tr.pos + tr.vel * dt
                for j, det in enumerate(detections):
                    dist = float(np.linalg.norm(det.pose.pos - pred_pos))
                    type_pen = 0.0 if det.obj_type == tr.obj_type else 0.035
                    if dist <= 0.075:
                        cost[i, j] = dist + type_pen

            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] < 0.085:
                    tid = track_ids[i]
                    det = detections[j]
                    tr = self._tracks[tid]
                    dt = max(1e-3, min(timestamp - tr.last_timestamp, 0.5))

                    # Constant-velocity alpha-beta filter (smooth pos + accurate obstacle velocity!)
                    pred_pos = tr.pos + tr.vel * dt
                    residual = det.pose.pos - pred_pos
                    tr.pos = pred_pos + self.alpha_pos * residual
                    # Clamp tracked Z to physical tabletop height envelope (prevents vertical overshoot)
                    tr.pos[2] = float(
                        np.clip(tr.pos[2], self.rig.table_plane_z + 0.0005, self.rig.table_plane_z + 0.055)
                    )
                    new_vel = tr.vel + (self.beta_vel / dt) * residual
                    # Zero-clamp tiny sensor noise when stationary (< 3 mm/s) & damp spurious vertical spikes
                    if float(np.linalg.norm(new_vel)) < 0.003:
                        new_vel *= 0.2
                    new_vel[2] = float(np.clip(new_vel[2] * 0.35, -0.25, 0.25))
                    tr.vel = np.clip(new_vel, -1.5, 1.5)

                    # Symmetry-canonicalized geodesic orientation smoothing
                    fused_pose = fuse_poses_se3(
                        PoseSE3(pos=tr.pos, quat_xyzw=tr.quat_xyzw),
                        det.pose,
                        weight_b=self.alpha_rot,
                        symmetry=tr.symmetry,
                    )
                    tr.quat_xyzw = fused_pose.quat_xyzw
                    tr.bbox_extents = 0.7 * tr.bbox_extents + 0.3 * det.bbox_extents
                    tr.confidence = 0.5 * tr.confidence + 0.5 * det.confidence
                    tr.source_cams = list(det.source_cams)
                    tr.bbox_2d_px = det.bbox_2d_px
                    tr.last_timestamp = timestamp
                    tr.hits += 1
                    tr.misses = 0
                    tr.type_votes[det.obj_type] = tr.type_votes.get(det.obj_type, 0) + 1
                    matched_tracks.add(tid)
                    matched_dets.add(j)

        # Age unmatched tracks & prune stale tracks — PAUSE decay when occluded by robot arm!
        T_oh_world = overhead_frame.extrinsics.inverse() if overhead_frame is not None else None
        for tid in list(self._tracks.keys()):
            if tid not in matched_tracks:
                tr = self._tracks[tid]
                occluded_by_arm = False
                if (
                    overhead_frame is not None
                    and robot_occluded_mask is not None
                    and T_oh_world is not None
                ):
                    pt_oh = T_oh_world.transform_point(tr.pos)
                    uv, valid = overhead_frame.intrinsics.project(pt_oh[None, :])
                    if bool(valid[0]):
                        u = int(np.clip(round(float(uv[0, 0])), 0, overhead_frame.intrinsics.width - 1))
                        v = int(np.clip(round(float(uv[0, 1])), 0, overhead_frame.intrinsics.height - 1))
                        r_chk = 3
                        patch = robot_occluded_mask[
                            max(0, v - r_chk) : min(overhead_frame.intrinsics.height, v + r_chk + 1),
                            max(0, u - r_chk) : min(overhead_frame.intrinsics.width, u + r_chk + 1),
                        ]
                        occluded_by_arm = bool(np.any(patch))

                if occluded_by_arm:
                    # Pause track decay while robot arm blocks overhead line-of-sight!
                    tr.vel *= 0.85
                    tr.confidence = max(0.35, tr.confidence * 0.98)
                    tr.last_timestamp = timestamp
                else:
                    tr.misses += 1
                    tr.vel *= 0.5
                    if tr.misses > self.max_track_misses:
                        del self._tracks[tid]

        # Spawn new tracks for unmatched detections
        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            tid, name = self._next_track_id(det.obj_type, det.mesh_name)
            self._tracks[tid] = _ObjectTrack(
                track_id=tid,
                name=name,
                obj_type=det.obj_type,
                material=det.material,
                color=det.color,
                mesh_name=det.mesh_name,
                symmetry=det.symmetry,
                pos=det.pose.pos.copy(),
                vel=np.zeros(3, dtype=np.float64),
                quat_xyzw=det.pose.quat_xyzw.copy(),
                bbox_extents=det.bbox_extents.copy(),
                confidence=det.confidence,
                source_cams=list(det.source_cams),
                bbox_2d_px=det.bbox_2d_px,
                last_timestamp=timestamp,
                hits=1,
                misses=0,
                type_votes={det.obj_type: 1},
            )

    def process_frames(
        self,
        overhead_frame: RGBDFrame,
        wrist_frame: RGBDFrame | None = None,
        ee_pose: PoseSE3 | None = None,
        gripper_norm: float = 0.0,
        robot_link_positions: Sequence[np.ndarray] | None = None,
        external_masks: list[dict[str, Any]] | None = None,
        excluded_object_ids: Sequence[str] | None = None,
        left_frame: RGBDFrame | None = None,
        right_frame: RGBDFrame | None = None,
    ) -> SceneBelief:
        """Fuse Left/Right side + Overhead + Wrist RGB-D frames into a smooth, tag-free `SceneBelief`."""
        self.last_overhead_rgb = overhead_frame.rgb
        if wrist_frame is not None:
            self.last_wrist_rgb = wrist_frame.rgb
        if left_frame is not None:
            self.last_left_rgb = left_frame.rgb
        if right_frame is not None:
            self.last_right_rgb = right_frame.rgb

        # 1. Primary segmentation & 3D OBB extraction (+ exact arm occlusion mask)
        detections, robot_occluded_mask = self._segment_overhead(
            overhead_frame,
            robot_link_positions=robot_link_positions,
            ee_pose=ee_pose,
            external_masks=external_masks,
        )

        # 2. Wrist close-range direct detection + FoundationPose/ICP 6D refinement & SE(3) fusion
        wrist_refined = 0
        if wrist_frame is not None:
            wrist_refined = self._refine_with_wrist(
                detections,
                wrist_frame,
                overhead_frame=overhead_frame,
                ee_pose=ee_pose,
                robot_link_positions=robot_link_positions,
            )

        # 2a. Left & Right side-camera cross-view consensus (eliminates single-view phantoms
        #     and recovers arm-occluded fasteners from opposing side angles!)
        side_frames = [f for f in (left_frame, right_frame) if f is not None]
        side_confirmed = 0
        if side_frames:
            detections, side_confirmed = self._verify_and_fuse_side_cameras(
                detections,
                side_frames,
                robot_link_positions=robot_link_positions,
                ee_pose=ee_pose,
            )

        # Filter out any ghost-blacklisted XY locations unless verified close-up by wrist camera
        now_ts = float(overhead_frame.timestamp)
        detections = [
            d
            for d in detections
            if ("wrist" in d.source_cams)
            or (d.obj_type not in ("bolt", "nut", "washer"))
            or (not self._is_blacklisted_xy(d.pose.pos[:2], now_ts))
        ]

        # 2b. Multi-camera arm-shadow fixture recovery: if overhead missed `fixture_plate` due to heavy
        #     forearm occlusion (e.g. fixture directly beneath UR12e forearm at ready_joints!), fuse
        #     unoccluded wrist RGB-D + overhead arm-border slivers with CAD free-space + Z-profile scoring!
        if (
            wrist_frame is not None
            and not any(d.obj_type == "fixture" for d in detections)
        ):
            rec_fix = self._recover_fixture_from_multicam_cloud(
                overhead_frame=overhead_frame,
                wrist_frame=wrist_frame,
                existing_detections=detections,
                robot_occluded_mask=robot_occluded_mask,
                robot_link_positions=robot_link_positions,
                ee_pose=ee_pose,
            )
            if rec_fix is not None:
                # Replace any partial clutter sliver overlapping the recovered fixture footprint
                c_y, s_y = math.cos(-math.atan2(rec_fix.pose.rot_matrix()[1, 0], rec_fix.pose.rot_matrix()[0, 0])), math.sin(-math.atan2(rec_fix.pose.rot_matrix()[1, 0], rec_fix.pose.rot_matrix()[0, 0]))
                filtered_dets: list[_RawDetection] = []
                for d in detections:
                    if d.obj_type == "clutter":
                        dx = d.pose.pos[0] - rec_fix.pose.pos[0]
                        dy = d.pose.pos[1] - rec_fix.pose.pos[1]
                        lx_d = c_y * dx - s_y * dy
                        ly_d = s_y * dx + c_y * dy
                        if abs(lx_d) < 0.105 and abs(ly_d) < 0.070:
                            continue
                    filtered_dets.append(d)
                detections = filtered_dets
                detections.append(rec_fix)
                wrist_refined += 1

        # 3. Temporal association & alpha-beta Kalman filter update (pausing decay under arm)
        self._update_tracks(
            detections,
            timestamp=overhead_frame.timestamp,
            overhead_frame=overhead_frame,
            robot_occluded_mask=robot_occluded_mask,
        )

        # 4. Build DetectedObject & Obstacle3D lists + localize competition FIXTURE_SLOTS in world frame
        excluded_set = set(excluded_object_ids or ())
        objects: list[DetectedObject] = []
        obstacles: list[Obstacle3D] = []
        fixture_obj: DetectedObject | None = None

        for tr in sorted(self._tracks.values(), key=lambda t: t.track_id):
            pose = tr.pose
            det_obj = DetectedObject(
                id=tr.track_id,
                name=tr.name,
                obj_type=tr.obj_type,
                material=tr.material,
                color=tr.color,
                pose=pose,
                bbox_extents=tr.bbox_extents,
                symmetry=tr.symmetry,
                confidence=tr.confidence,
                source_cams=tr.source_cams,
                linear_vel=tr.vel,
                bbox_2d_px=tr.bbox_2d_px,
                mesh_name=tr.mesh_name,
            )
            objects.append(det_obj)
            if det_obj.obj_type == "fixture" and (fixture_obj is None or det_obj.confidence > fixture_obj.confidence):
                fixture_obj = det_obj

            # Ellipsoid radii slightly padded for safe VPP-TC external collision avoidance
            radii = 0.5 * tr.bbox_extents + 0.004
            obstacles.append(
                Obstacle3D(
                    name=tr.track_id,
                    center=tr.pos,
                    radii=radii,
                    quat_xyzw=tr.quat_xyzw,
                    velocity=tr.vel,
                    excluded=(tr.track_id in excluded_set),
                )
            )

        if fixture_obj is not None:
            self.fixture_slots_world = localize_fixture_slots(fixture_obj.pose)
        else:
            self.fixture_slots_world = {}

        self.last_metrics = {
            "raw_detections": len(detections),
            "tracked_objects": len(objects),
            "wrist_refined": wrist_refined,
            "side_confirmed": side_confirmed,
            "cameras_active": [c for c, f in (("left", left_frame), ("right", right_frame), ("wrist", wrist_frame)) if f is not None]
            or ["overhead"],
            "fixture_slots_localized": len(self.fixture_slots_world),
            "apriltags_allowed": self.rig.apriltags_allowed,
            "pose_backend": self.pose_adapter.backend_name,
            "depth_backend": self.daniel_adapter.backend_name,
        }

        return SceneBelief(
            timestamp=overhead_frame.timestamp,
            objects=objects,
            obstacles=obstacles,
            ee_pose=ee_pose if ee_pose is not None else PoseSE3.identity(),
            gripper_norm=gripper_norm,
            source_mode="multicam",
            apriltags_used=bool(self.rig.apriltags_allowed),
            slot_poses=dict(self.fixture_slots_world),
        )


__all__ = [
    "fuse_poses_se3",
    "classify_object_geometry_first",
    "classify_object_from_obb_and_hsv",
    "localize_fixture_slots",
    "MultiCamPerception",
]
