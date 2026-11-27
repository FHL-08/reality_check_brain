"""Visual Finished-Scene Goal Analyzer for dual-input (text + goal image) competition grounding.

Analyzes a finished-scene RGB picture (`goal_image_rgb`) together with the live `SceneBelief`
(including the perceived 6D pose of `fixture_plate` and its `FIXTURE_SLOTS`) and optional
current overhead RGB frame (`current_rgb`) to:
1. Render a Set-of-Mark (SoM) annotated finished-scene image highlighting `tray`, `hole_m6/m8/m10`,
   and `hex_m6/m8/m10` ROIs for dual-image open-source VLM inference (`[Current SoM, Goal SoM]`).
2. Perform domain-randomization-invariant computer vision (illumination-normalized CIE Lab ΔE,
   fixture-slot occupancy detection, loose-part mat disappearance detection, and type/size/color
   bipartite matching) to infer exact slot-grounded atoms:
   - `SeatedInHole(obj_id, hole_m6 | hole_m8 | hole_m10)`
   - `SeatedInHexPocket(obj_id, hex_m6 | hex_m8 | hex_m10)`
   - `InTray(obj_id, tray)`

Zero ground-truth labels are ever read — works strictly from RGB pixels + perceived `SceneBelief`
across arbitrary 3D-printed PLA/metal colors, lighting shifts, rotated fixtures, and camera poses.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from brain.types import (
    FIXTURE_EXTENTS,
    FIXTURE_SLOTS,
    DetectedObject,
    FixtureSlot,
    PoseSE3,
    SceneBelief,
)
from brain.vlm.vlm_backend import ImageInput, ensure_pil_image
from sim.config import DEFAULT_SCENE_CFG, CameraSpec

_SLOT_SHORT_LABELS: dict[str, str] = {
    "tray": "TRAY",
    "hole_m6": "H6",
    "hole_m8": "H8",
    "hole_m10": "H10",
    "hex_m6": "X6",
    "hex_m8": "X8",
    "hex_m10": "X10",
}

# Approximate physical fastener dimensions for size-class inference from bbox_extents if id/name lacks m6/m8/m10
_SIZE_CLASSES: tuple[str, ...] = ("m6", "m8", "m10")


@dataclass
class SlotOccupancyObservation:
    """Visual occupancy observation for one CAD fixture slot in `goal_image_rgb`."""

    slot_name: str
    slot_kind: str  # "tray" | "hole" | "hex_pocket"
    size_class: str  # "m6" | "m8" | "m10" | "any"
    occupied: bool
    confidence: float
    change_score: float
    fg_lab: np.ndarray | None = None
    fg_area_px: int = 0
    center_px: tuple[int, int] | None = None
    bbox_px: tuple[int, int, int, int] | None = None
    tray_blobs: list[tuple[np.ndarray, int, tuple[int, int]]] = field(default_factory=list)


@dataclass
class MovedObjectObservation:
    """Visual disappearance observation for one loose tabletop object between current and goal frames."""

    obj_id: str
    obj_type: str
    size_class: str | None
    moved: bool
    delta_score: float
    obs_lab: np.ndarray | None = None


@dataclass
class VisualGoalAnalysis:
    """Complete visual analysis of `goal_image_rgb` ready for VLM prompting or direct grounding."""

    slot_observations: dict[str, SlotOccupancyObservation]
    moved_objects: list[MovedObjectObservation]
    inferred_atoms: list[tuple[str, ...]]
    annotated_goal_rgb: np.ndarray
    summary_text: str
    used_current_diff: bool
    confidence: float


def compute_default_overhead_matrices(
    width: int,
    height: int,
    camera_spec: CameraSpec | None = None,
    fov_y_deg: float = 48.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pinhole intrinsics `K (3,3)` and `T_cam_world (4,4)` matching `MultiCameraRig.default_ur12e_rig`."""
    spec = camera_spec or DEFAULT_SCENE_CFG.overhead_cam
    fy = (float(height) * 0.5) / math.tan(math.radians(float(fov_y_deg)) * 0.5)
    fx = fy
    cx = (float(width) - 1.0) * 0.5
    cy = (float(height) - 1.0) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    eye = np.asarray(spec.pos, dtype=np.float64)
    target = np.asarray(spec.target, dtype=np.float64)
    z_axis = target - eye
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-9)

    # Match MultiCameraRig.default_ur12e_rig: up=(-1, 0, 0) in OpenCV convention (+X right, +Y down, +Z forward)
    up = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)

    R_cam_world = np.vstack([x_axis, y_axis, z_axis])
    t_cam_world = -(R_cam_world @ eye)
    T_cam_world = np.eye(4, dtype=np.float64)
    T_cam_world[:3, :3] = R_cam_world
    T_cam_world[:3, 3] = t_cam_world
    return K, T_cam_world


def _project_points_world(
    pts_world: np.ndarray,
    K: np.ndarray,
    T_cam_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into pixel coordinates (N, 2) and positive-depth mask."""
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    pts_cam = pts @ T_cam_world[:3, :3].T + T_cam_world[:3, 3][None, :]
    z = pts_cam[:, 2]
    valid = z > 1e-3
    inv_z = np.where(valid, 1.0 / np.maximum(z, 1e-6), 0.0)
    u = K[0, 0] * (pts_cam[:, 0] * inv_z) + K[0, 2]
    v = K[1, 1] * (pts_cam[:, 1] * inv_z) + K[1, 2]
    return np.column_stack([u, v]), valid


def infer_fastener_size_class(obj: DetectedObject) -> str | None:
    """Infer fastener thread size ('m6' | 'm8' | 'm10') from name/id/mesh or 3D bounding extents."""
    combined = f"{obj.id} {obj.name} {obj.mesh_name or ''}".lower()
    m = re.search(r"\b(m6|m8|m10)\b|_(m6|m8|m10)(?:_|$)", combined)
    if m:
        return m.group(1) or m.group(2)

    # Geometry fallback from 3D extents when perception assigns generic track IDs (e.g. 'nut_1')
    ext = np.sort(np.asarray(obj.bbox_extents, dtype=np.float64))
    max_d = float(ext[2])
    mid_d = float(ext[1])
    if obj.obj_type == "bolt":
        if max_d < 0.035:
            return "m6"
        if max_d < 0.044:
            return "m8"
        return "m10"
    if obj.obj_type == "nut":
        if mid_d < 0.014:
            return "m6"
        if mid_d < 0.0185:
            return "m8"
        return "m10"
    if obj.obj_type == "washer":
        if mid_d < 0.015:
            return "m6"
        if mid_d < 0.0195:
            return "m8"
        return "m10"
    return None


def _get_fixture_pose(scene_belief: SceneBelief) -> PoseSE3 | None:
    fix = scene_belief.get_object("fixture_plate")
    if fix is not None:
        return fix.pose
    for obj in scene_belief.objects:
        if obj.obj_type == "fixture":
            return obj.pose
    return None


def _build_slot_polygon_px(
    fixture_pose: PoseSE3,
    slot: FixtureSlot,
    K: np.ndarray,
    T_cam_world: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray | None, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Project a fixture slot's top-deck footprint into a pixel polygon, center, and bbox."""
    top_z = FIXTURE_EXTENTS[2] * 0.5
    lx, ly = slot.local_pos[0], slot.local_pos[1]
    if slot.kind == "tray" and slot.extents_xy is not None:
        # Inset slightly (3.5 mm) so raised tray walls don't contaminate floor pixels
        hx = max(0.01, slot.extents_xy[0] * 0.5 - 0.0035)
        hy = max(0.01, slot.extents_xy[1] * 0.5 - 0.0035)
        local_ring = np.array(
            [
                [lx - hx, ly - hy, slot.local_pos[2] + 0.002],
                [lx + hx, ly - hy, slot.local_pos[2] + 0.002],
                [lx + hx, ly + hy, slot.local_pos[2] + 0.002],
                [lx - hx, ly + hy, slot.local_pos[2] + 0.002],
            ],
            dtype=np.float64,
        )
    else:
        # Tight around hole/hex rim so tiny M6/M8 parts cover a clean fraction of slot pixels even at 320x240
        eff_r = max(slot.radius_m * 1.25, 0.0075 if slot.size_class == "m6" else 0.0090)
        angles = np.linspace(0.0, 2.0 * math.pi, num=16, endpoint=False)
        local_ring = np.column_stack(
            [
                lx + eff_r * np.cos(angles),
                ly + eff_r * np.sin(angles),
                np.full_like(angles, top_z),
            ]
        )

    center_w = fixture_pose.transform_point(np.array([lx, ly, top_z], dtype=np.float64))
    ring_w = fixture_pose.transform_point(local_ring)
    c_uv, c_ok = _project_points_world(center_w, K, T_cam_world)
    r_uv, r_ok = _project_points_world(ring_w, K, T_cam_world)
    if not bool(c_ok[0]) or not np.all(r_ok):
        return None, None, None

    cx_i = int(np.clip(round(float(c_uv[0, 0])), 0, img_w - 1))
    cy_i = int(np.clip(round(float(c_uv[0, 1])), 0, img_h - 1))
    poly = np.round(r_uv).astype(np.int32)
    poly[:, 0] = np.clip(poly[:, 0], 0, img_w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, img_h - 1)
    x1 = int(np.min(poly[:, 0]))
    y1 = int(np.min(poly[:, 1]))
    x2 = int(np.max(poly[:, 0]))
    y2 = int(np.max(poly[:, 1]))
    if x2 <= x1 or y2 <= y1:
        return None, None, None
    return poly, (cx_i, cy_i), (x1, y1, x2, y2)


def _normalize_luminance_to_ref(
    src_lab: np.ndarray,
    ref_lab: np.ndarray,
    ref_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shift L-channel median of `src_lab` to match `ref_lab` for illumination invariance."""
    out = src_lab.copy()
    if ref_mask is not None and int(np.sum(ref_mask)) >= 25:
        med_src = float(np.median(src_lab[ref_mask, 0]))
        med_ref = float(np.median(ref_lab[ref_mask, 0]))
    else:
        med_src = float(np.median(src_lab[:, :, 0]))
        med_ref = float(np.median(ref_lab[:, :, 0]))
    out[:, :, 0] = np.clip(out[:, :, 0] + (med_ref - med_src), 0.0, 255.0)
    return out


def _estimate_object_bbox_in_image(
    obj: DetectedObject,
    K: np.ndarray,
    T_cam_world: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Project `obj`'s 3D OBB corners into image pixel bounds `(x1, y1, x2, y2)`."""
    hx, hy, hz = np.maximum(obj.bbox_extents * 0.5, 0.006)
    corners_local = np.array(
        [
            [-hx, -hy, -hz],
            [-hx, -hy, hz],
            [-hx, hy, -hz],
            [-hx, hy, hz],
            [hx, -hy, -hz],
            [hx, -hy, hz],
            [hx, hy, -hz],
            [hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_world = obj.pose.transform_point(corners_local)
    uv, valid = _project_points_world(corners_world, K, T_cam_world)
    if not np.any(valid):
        return None
    uv_v = uv[valid]
    pad = 1
    x1 = int(np.floor(np.min(uv_v[:, 0]))) - pad
    y1 = int(np.floor(np.min(uv_v[:, 1]))) - pad
    x2 = int(np.ceil(np.max(uv_v[:, 0]))) + pad
    y2 = int(np.ceil(np.max(uv_v[:, 1]))) + pad
    if x2 < 0 or y2 < 0 or x1 >= img_w or y1 >= img_h:
        return None
    x1 = max(0, min(img_w - 2, x1))
    y1 = max(0, min(img_h - 2, y1))
    x2 = max(x1 + 2, min(img_w - 1, x2))
    y2 = max(y1 + 2, min(img_h - 1, y2))
    return (x1, y1, x2, y2)


def _is_inside_fixture_xy(obj: DetectedObject, fixture_pose: PoseSE3) -> bool:
    rel = fixture_pose.inverse().transform_point(obj.pose.pos)
    return abs(float(rel[0])) <= FIXTURE_EXTENTS[0] * 0.52 and abs(float(rel[1])) <= FIXTURE_EXTENTS[1] * 0.52


def _color_name_to_approx_lab(color_str: str, material_str: str) -> np.ndarray | None:
    """Approximate CIE Lab vector from object color/material tags (used only when current_rgb is absent)."""
    key = f"{color_str} {material_str}".lower()
    rgb_map: list[tuple[str, tuple[int, int, int]]] = [
        ("orange", (232, 105, 31)),
        ("yellow", (235, 199, 36)),
        ("brass", (217, 171, 56)),
        ("gold", (217, 171, 56)),
        ("teal", (36, 166, 163)),
        ("blue", (41, 107, 209)),
        ("red", (209, 46, 46)),
        ("white", (237, 237, 232)),
        ("silver", (194, 201, 212)),
        ("zinc", (194, 201, 212)),
        ("grey", (128, 133, 140)),
        ("gray", (128, 133, 140)),
        ("dark", (51, 56, 66)),
        ("black", (41, 43, 48)),
    ]
    for tok, rgb in rgb_map:
        if tok in key:
            patch = np.array([[list(rgb)]], dtype=np.uint8)
            return cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    return None


def _match_objects_to_occupied_slots(
    scene_belief: SceneBelief,
    slot_obs: dict[str, SlotOccupancyObservation],
    moved_obs: list[MovedObjectObservation],
    user_prompt: str = "",
) -> list[tuple[str, ...]]:
    """Assign candidate fasteners from `scene_belief` to visually occupied fixture slots."""
    obj_by_id = scene_belief.object_map()
    fasteners = [o for o in scene_belief.objects if o.obj_type in ("bolt", "nut", "washer")]
    if not fasteners:
        return []

    moved_by_id = {m.obj_id: m for m in moved_obs}
    moved_fasteners = [o for o in fasteners if moved_by_id.get(o.id) is not None and moved_by_id[o.id].moved]
    has_moved_signal = len(moved_fasteners) > 0

    # Parse any optional text hints for specific hole types (e.g. "washer in the M8 hole")
    low_prompt = user_prompt.lower()
    hole_type_hint: dict[str, str] = {}
    for sz in _SIZE_CLASSES:
        if re.search(rf"\b{sz}\s+washer\b.*\b{sz}\s+hole\b|\bwasher\b.*\bhole[_\s]{sz}\b", low_prompt):
            hole_type_hint[f"hole_{sz}"] = "washer"
        elif re.search(rf"\b{sz}\s+bolt\b.*\b{sz}\s+hole\b|\bbolt\b.*\bhole[_\s]{sz}\b", low_prompt):
            hole_type_hint[f"hole_{sz}"] = "bolt"

    used_ids: set[str] = set()
    atoms: list[tuple[str, ...]] = []

    def _candidate_lab(obj: DetectedObject) -> np.ndarray | None:
        mo = moved_by_id.get(obj.id)
        if mo is not None and mo.obs_lab is not None:
            return mo.obs_lab
        return _color_name_to_approx_lab(obj.color, obj.material)

    # 1. Precision slots first: hex pockets (nuts only) and cylindrical holes (bolts or washers)
    precision_slots = [
        obs
        for obs in slot_obs.values()
        if obs.occupied and obs.slot_kind in ("hex_pocket", "hole")
    ]
    # Order hex pockets first (most constrained: nut only), then holes
    precision_slots.sort(key=lambda s: (0 if s.slot_kind == "hex_pocket" else 1, s.slot_name))

    if precision_slots:
        pool = moved_fasteners if has_moved_signal else fasteners
        # Build cost matrix (num_slots x num_pool_objs)
        big_cost = 1e5
        cost = np.full((len(precision_slots), len(pool)), big_cost, dtype=np.float64)
        for si, s_obs in enumerate(precision_slots):
            allowed_types = ("nut",) if s_obs.slot_kind == "hex_pocket" else ("bolt", "washer")
            hint_type = hole_type_hint.get(s_obs.slot_name)
            for oi, obj in enumerate(pool):
                if obj.obj_type not in allowed_types:
                    continue
                sz = infer_fastener_size_class(obj)
                size_pen = 0.0 if (sz == s_obs.size_class) else (30.0 if sz is None else 250.0)
                if size_pen >= 200.0:
                    continue  # Never seat an M10 nut in an M6 pocket!

                color_cost = 0.0
                c_lab = _candidate_lab(obj)
                if s_obs.fg_lab is not None and c_lab is not None:
                    # Emphasize chroma (a, b) slightly over raw L for lighting invariance
                    diff = c_lab - s_obs.fg_lab
                    color_cost = float(math.sqrt(0.45 * diff[0] ** 2 + 1.2 * diff[1] ** 2 + 1.2 * diff[2] ** 2))

                moved_bonus = 0.0
                mo = moved_by_id.get(obj.id)
                if mo is not None and mo.moved:
                    moved_bonus = -min(20.0, mo.delta_score * 0.25)

                hint_bonus = -18.0 if (hint_type is not None and obj.obj_type == hint_type) else 0.0
                # Tiny tie-break preferring deterministic _0 before _1 when visually identical
                tie_break = 0.05 if obj.id.endswith("_1") else 0.0
                cost[si, oi] = size_pen + color_cost + moved_bonus + hint_bonus + tie_break

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= big_cost * 0.5:
                continue
            s_obs = precision_slots[r]
            obj = pool[c]
            used_ids.add(obj.id)
            pred = "SeatedInHexPocket" if s_obs.slot_kind == "hex_pocket" else "SeatedInHole"
            atoms.append((pred, obj.id, s_obs.slot_name))

        # Fallback for any precision slot unmatched in moved_fasteners (e.g. partial occlusion on mat)
        assigned_slot_names = {a[2] for a in atoms}
        for s_obs in precision_slots:
            if s_obs.slot_name in assigned_slot_names:
                continue
            allowed_types = ("nut",) if s_obs.slot_kind == "hex_pocket" else ("bolt", "washer")
            hint_type = hole_type_hint.get(s_obs.slot_name)
            cands = [
                o
                for o in fasteners
                if o.id not in used_ids
                and o.obj_type in allowed_types
                and infer_fastener_size_class(o) == s_obs.size_class
            ]
            if not cands:
                continue

            def _fb_key(
                o: DetectedObject,
                _fg_lab: np.ndarray | None = s_obs.fg_lab,
                _hint: str | None = hint_type,
            ) -> tuple[float, str]:
                c_lab = _candidate_lab(o)
                dc = 0.0
                if _fg_lab is not None and c_lab is not None:
                    diff = c_lab - _fg_lab
                    dc = float(math.sqrt(0.45 * diff[0] ** 2 + 1.2 * diff[1] ** 2 + 1.2 * diff[2] ** 2))
                if _hint is not None and o.obj_type == _hint:
                    dc -= 20.0
                return (dc, o.id)

            best = min(cands, key=_fb_key)
            used_ids.add(best.id)
            pred = "SeatedInHexPocket" if s_obs.slot_kind == "hex_pocket" else "SeatedInHole"
            atoms.append((pred, best.id, s_obs.slot_name))

    # 2. Sorting tray: receives remaining moved fasteners (or color-matched blobs if no current_rgb)
    tray_obs = slot_obs.get("tray")
    if tray_obs is not None and tray_obs.occupied:
        remaining_moved = [o for o in moved_fasteners if o.id not in used_ids]
        if remaining_moved:
            # Sort by strongest disappearance delta first, capped gracefully if noise leaked an extra item
            n_blobs = max(len(tray_obs.tray_blobs), 1)
            remaining_moved.sort(key=lambda o: (-moved_by_id[o.id].delta_score, o.id))
            # Keep all strongly-moved items; if blobs exist and a marginal item barely crossed threshold, filter
            for obj in remaining_moved:
                if len(tray_obs.tray_blobs) > 0 and moved_by_id[obj.id].delta_score < 16.0 and len(atoms) >= len(precision_slots) + n_blobs:
                    continue
                used_ids.add(obj.id)
                atoms.append(("InTray", obj.id, "tray"))
        elif tray_obs.tray_blobs:
            # Goal-image-only mode: match each detected tray blob to the closest remaining fastener by Lab color
            rem_pool = [o for o in fasteners if o.id not in used_ids]
            for blob_lab, _area, _center in tray_obs.tray_blobs:
                if not rem_pool:
                    break
                best_obj = min(
                    rem_pool,
                    key=lambda o: (
                        float(np.linalg.norm((_candidate_lab(o) if _candidate_lab(o) is not None else blob_lab) - blob_lab)),
                        o.id,
                    ),
                )
                used_ids.add(best_obj.id)
                rem_pool = [o for o in rem_pool if o.id != best_obj.id]
                atoms.append(("InTray", best_obj.id, "tray"))

    # Deduplicate while preserving deterministic order
    seen: set[tuple[str, ...]] = set()
    unique_atoms: list[tuple[str, ...]] = []
    for a in atoms:
        if a not in seen and a[1] in obj_by_id:
            seen.add(a)
            unique_atoms.append(a)
    return unique_atoms


def analyze_goal_image(
    goal_image_rgb: ImageInput,
    scene_belief: SceneBelief,
    *,
    current_rgb: ImageInput | None = None,
    user_prompt: str = "",
    camera_K: np.ndarray | None = None,
    camera_T_cam_world: np.ndarray | None = None,
    camera_spec: CameraSpec | None = None,
    slots: dict[str, FixtureSlot] | None = None,
) -> VisualGoalAnalysis:
    """Analyze `goal_image_rgb` to detect occupied fixture slots, moved parts, and grounded slot atoms.

    Also returns `annotated_goal_rgb` (Set-of-Mark slot overlay on the finished-scene picture) and
    a compact `summary_text` suitable for dual-image open-source VLM prompting.
    """
    goal_pil = ensure_pil_image(goal_image_rgb, max_side=1024)
    goal_rgb = np.array(goal_pil, dtype=np.uint8, copy=True)
    h, w = goal_rgb.shape[:2]
    goal_lab = cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    cur_rgb: np.ndarray | None = None
    cur_lab: np.ndarray | None = None
    if current_rgb is not None:
        cur_pil = ensure_pil_image(current_rgb, max_side=1024)
        cur_arr = np.array(cur_pil, dtype=np.uint8, copy=True)
        if cur_arr.shape[:2] != (h, w):
            cur_arr = cv2.resize(cur_arr, (w, h), interpolation=cv2.INTER_AREA)
        cur_rgb = cur_arr
        cur_lab = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    if camera_K is None or camera_T_cam_world is None:
        K, T_cam_world = compute_default_overhead_matrices(w, h, camera_spec=camera_spec)
    else:
        K = np.asarray(camera_K, dtype=np.float64)
        T_cam_world = np.asarray(camera_T_cam_world, dtype=np.float64)

    active_slots = slots if slots is not None else FIXTURE_SLOTS
    fixture_pose = _get_fixture_pose(scene_belief)
    annotated = goal_rgb.copy()

    if fixture_pose is None:
        return VisualGoalAnalysis(
            slot_observations={},
            moved_objects=[],
            inferred_atoms=[],
            annotated_goal_rgb=annotated,
            summary_text="No fixture_plate detected in SceneBelief; cannot project CAD fixture slots.",
            used_current_diff=cur_rgb is not None,
            confidence=0.0,
        )

    # Project full fixture top deck to build an empty-deck reference mask (excluding slots)
    fx_h, fy_h, fz_h = FIXTURE_EXTENTS[0] * 0.5, FIXTURE_EXTENTS[1] * 0.5, FIXTURE_EXTENTS[2] * 0.5
    fix_corners_local = np.array(
        [[-fx_h, -fy_h, fz_h], [fx_h, -fy_h, fz_h], [fx_h, fy_h, fz_h], [-fx_h, fy_h, fz_h]],
        dtype=np.float64,
    )
    fix_uv, fix_ok = _project_points_world(fixture_pose.transform_point(fix_corners_local), K, T_cam_world)
    fixture_mask = np.zeros((h, w), dtype=bool)
    if np.all(fix_ok):
        fix_poly = np.round(fix_uv).astype(np.int32)
        fix_poly[:, 0] = np.clip(fix_poly[:, 0], 0, w - 1)
        fix_poly[:, 1] = np.clip(fix_poly[:, 1], 0, h - 1)
        tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(tmp, fix_poly, 255)
        fixture_mask = tmp > 0

    slot_polys: dict[str, tuple[np.ndarray, tuple[int, int], tuple[int, int, int, int]]] = {}
    slot_masks: dict[str, np.ndarray] = {}
    union_slots_mask = np.zeros((h, w), dtype=bool)

    for sname, slot in active_slots.items():
        poly, center_px, bbox_px = _build_slot_polygon_px(fixture_pose, slot, K, T_cam_world, w, h)
        if poly is None or center_px is None or bbox_px is None:
            continue
        smask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(smask_u8, poly, 255)
        smask = smask_u8 > 0
        if int(np.sum(smask)) < 4:
            continue
        slot_polys[sname] = (poly, center_px, bbox_px)
        slot_masks[sname] = smask
        union_slots_mask |= smask

    deck_ref_mask = fixture_mask & (~union_slots_mask)

    # Normalize goal luminance to current frame (if available) to remove global exposure/lighting shift
    goal_lab_norm = (
        _normalize_luminance_to_ref(goal_lab, cur_lab, deck_ref_mask) if cur_lab is not None else goal_lab
    )
    delta_map = (
        np.linalg.norm(goal_lab_norm - cur_lab, axis=-1) if cur_lab is not None else None
    )

    # Detect arm-visibility / camera-shift / severe lighting mismatch between current_rgb and goal_image_rgb.
    # For example, live overhead frames have hide_robot=False (UR12e arm visible) while goal pictures have
    # hide_robot=True. In that case reject pixel differencing and run clean goal-image-only slot analysis.
    diff_rejected_reason: str | None = None
    if delta_map is not None:
        global_changed_frac = float(np.mean(delta_map > 18.0))
        deck_p95 = (
            float(np.percentile(delta_map[deck_ref_mask], 95))
            if int(np.sum(deck_ref_mask)) >= 20
            else 0.0
        )
        deck_changed_frac = (
            float(np.mean(delta_map[deck_ref_mask] > 18.0))
            if int(np.sum(deck_ref_mask)) >= 20
            else 0.0
        )
        # Check for any single huge contiguous changed region (> 1.2% of frame -> robot arm silhouette, never a fastener)
        big_u8 = (delta_map > 18.0).astype(np.uint8) * 255
        num_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(big_u8, connectivity=8)
        max_blob_area = (
            int(np.max(cc_stats[1:, cv2.CC_STAT_AREA])) if num_cc > 1 else 0
        )
        if (
            global_changed_frac > 0.06
            or deck_p95 > 18.0
            or deck_changed_frac > 0.12
            or max_blob_area > round(0.012 * w * h)
        ):
            diff_rejected_reason = (
                f"current-vs-goal pixel diff rejected (arm/lighting/pose mismatch: "
                f"global_changed={global_changed_frac:.1%}, deck_p95={deck_p95:.1f}, "
                f"max_blob={max_blob_area}px); using clean goal-image-only analysis"
            )
            delta_map = None

    # Measure background Lab noise on empty fixture deck so thresholds adapt cleanly to camera noise/lighting
    bg_noise = 0.0
    if delta_map is not None and int(np.sum(deck_ref_mask)) >= 20:
        bg_noise = float(np.percentile(delta_map[deck_ref_mask], 95))
    slot_delta_thresh = max(1.1, min(24.0, bg_noise * 2.5 + 1.0))
    obj_delta_thresh = max(3.5, min(24.0, bg_noise * 2.5 + 3.0))

    # 1. Detect slot occupancy across all FIXTURE_SLOTS
    slot_observations: dict[str, SlotOccupancyObservation] = {}
    deck_lab_median = (
        np.median(goal_lab[deck_ref_mask], axis=0)
        if int(np.sum(deck_ref_mask)) >= 20
        else np.array([150.0, 128.0, 128.0], dtype=np.float32)
    )
    gray_goal = cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2GRAY)

    for sname, slot in active_slots.items():
        if sname not in slot_masks:
            continue
        poly, center_px, bbox_px = slot_polys[sname]
        smask = slot_masks[sname]
        n_pix = int(np.sum(smask))

        if delta_map is not None:
            vals = delta_map[smask]
            p95 = float(np.percentile(vals, 95))
            fg_mask = smask & (delta_map >= slot_delta_thresh)
            fg_area = int(np.sum(fg_mask))
            fg_frac = fg_area / float(max(n_pix, 1))

            if slot.kind == "tray":
                # Connected-component blobs inside recessed tray (a white/silver part on aluminum tray can yield ~4-8 shadow/rim px)
                tray_p99 = float(np.percentile(vals, 99))
                tray_thresh = max(1.4, slot_delta_thresh)
                tray_fg = smask & (delta_map >= tray_thresh)
                tray_area = int(np.sum(tray_fg))
                tray_blobs: list[tuple[np.ndarray, int, tuple[int, int]]] = []
                fg_u8 = tray_fg.astype(np.uint8) * 255
                num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
                min_blob_px = max(2, round(2 * (w * h) / (320.0 * 240.0)))
                for lid in range(1, num_lbl):
                    area = int(stats[lid, cv2.CC_STAT_AREA])
                    if area >= min_blob_px:
                        blab = np.median(goal_lab[labels == lid], axis=0).astype(np.float32)
                        bc = (round(float(centroids[lid, 0])), round(float(centroids[lid, 1])))
                        tray_blobs.append((blab, area, bc))
                occupied = len(tray_blobs) > 0 or (tray_p99 >= tray_thresh * 1.15 and tray_area >= min_blob_px)
                fg_lab = np.median(goal_lab[tray_fg], axis=0).astype(np.float32) if tray_area >= 2 else None
                conf = float(np.clip(tray_p99 / 24.0, 0.40, 0.98)) if occupied else float(np.clip(1.0 - tray_p99 / 24.0, 0.5, 0.98))
                slot_observations[sname] = SlotOccupancyObservation(
                    slot_name=sname,
                    slot_kind=slot.kind,
                    size_class=slot.size_class,
                    occupied=occupied,
                    confidence=conf,
                    change_score=tray_p99,
                    fg_lab=fg_lab,
                    fg_area_px=tray_area,
                    center_px=center_px,
                    bbox_px=bbox_px,
                    tray_blobs=tray_blobs,
                )
            else:
                # Cylindrical hole or hex pocket (handles same-color PLA nut in PLA fixture via chamfer seam delta!)
                min_slot_fg = max(2, round(0.04 * n_pix))
                occupied = p95 >= slot_delta_thresh and fg_area >= min_slot_fg and fg_frac >= 0.03
                fg_lab = np.median(goal_lab[fg_mask], axis=0).astype(np.float32) if fg_area >= 2 else None
                conf = float(np.clip(p95 / 20.0, 0.45, 0.98)) if occupied else float(np.clip(1.0 - p95 / 20.0, 0.5, 0.98))
                slot_observations[sname] = SlotOccupancyObservation(
                    slot_name=sname,
                    slot_kind=slot.kind,
                    size_class=slot.size_class,
                    occupied=occupied,
                    confidence=conf,
                    change_score=p95,
                    fg_lab=fg_lab,
                    fg_area_px=fg_area,
                    center_px=center_px,
                    bbox_px=bbox_px,
                )
        else:
            # Goal-image-only mode (no current_rgb): detect foreground deviation from tray floor or dark empty bore
            pix_lab = goal_lab[smask]
            if slot.kind == "tray":
                floor_lab = np.median(pix_lab, axis=0)
                dist_floor = np.linalg.norm(goal_lab - floor_lab[None, None, :], axis=-1)
                fg_mask = smask & (dist_floor >= 16.0)
                fg_u8 = fg_mask.astype(np.uint8) * 255
                num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
                min_blob_px = max(6, round(10 * (w * h) / (320.0 * 240.0)))
                tray_blobs = []
                for lid in range(1, num_lbl):
                    area = int(stats[lid, cv2.CC_STAT_AREA])
                    if area >= min_blob_px:
                        blab = np.median(goal_lab[labels == lid], axis=0).astype(np.float32)
                        bc = (round(float(centroids[lid, 0])), round(float(centroids[lid, 1])))
                        tray_blobs.append((blab, area, bc))
                occupied = len(tray_blobs) > 0
                fg_area = int(np.sum(fg_mask))
                p90 = float(np.percentile(dist_floor[smask], 90))
                slot_observations[sname] = SlotOccupancyObservation(
                    slot_name=sname,
                    slot_kind=slot.kind,
                    size_class=slot.size_class,
                    occupied=occupied,
                    confidence=0.80 if occupied else 0.75,
                    change_score=p90,
                    fg_lab=np.median(goal_lab[fg_mask], axis=0).astype(np.float32) if fg_area >= 4 else None,
                    fg_area_px=fg_area,
                    center_px=center_px,
                    bbox_px=bbox_px,
                    tray_blobs=tray_blobs,
                )
            else:
                # Empty holes/hex pockets are shadowed recesses with low chroma vs deck; seated fasteners show chroma/contrast
                chroma_dev = np.hypot(pix_lab[:, 1] - deck_lab_median[1], pix_lab[:, 2] - deck_lab_median[2])
                p85_chroma = float(np.percentile(chroma_dev, 85))
                x1, y1, x2, y2 = bbox_px
                lap_var = float(cv2.Laplacian(gray_goal[y1 : y2 + 1, x1 : x2 + 1], cv2.CV_64F).var())
                score = p85_chroma + 0.04 * math.sqrt(max(lap_var, 0.0))
                occupied = p85_chroma >= 11.0 or score >= 14.5
                fg_pix = pix_lab[chroma_dev >= max(8.0, float(np.percentile(chroma_dev, 65)))]
                fg_lab = np.median(fg_pix, axis=0).astype(np.float32) if len(fg_pix) >= 3 else np.median(pix_lab, axis=0).astype(np.float32)
                slot_observations[sname] = SlotOccupancyObservation(
                    slot_name=sname,
                    slot_kind=slot.kind,
                    size_class=slot.size_class,
                    occupied=occupied,
                    confidence=0.72 if occupied else 0.70,
                    change_score=score,
                    fg_lab=fg_lab,
                    fg_area_px=len(fg_pix),
                    center_px=center_px,
                    bbox_px=bbox_px,
                )

    # 2. Detect loose tabletop fasteners that disappeared from the mat between current_rgb and goal_image_rgb
    moved_objects: list[MovedObjectObservation] = []
    if delta_map is not None and cur_lab is not None:
        for obj in scene_belief.objects:
            if obj.obj_type not in ("bolt", "nut", "washer"):
                continue
            if _is_inside_fixture_xy(obj, fixture_pose):
                continue
            box = _estimate_object_bbox_in_image(obj, K, T_cam_world, w, h)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            patch_delta = delta_map[y1 : y2 + 1, x1 : x2 + 1]
            if patch_delta.size == 0:
                continue
            p90 = float(np.percentile(patch_delta, 90))
            fg_obj = patch_delta >= obj_delta_thresh
            fg_cnt = int(np.sum(fg_obj))
            moved = p90 >= obj_delta_thresh and fg_cnt >= 2
            obs_lab: np.ndarray | None = None
            patch_cur_lab = cur_lab[y1 : y2 + 1, x1 : x2 + 1]
            if fg_cnt >= 2:
                obs_lab = np.median(patch_cur_lab[fg_obj], axis=0).astype(np.float32)
            else:
                obs_lab = np.median(patch_cur_lab.reshape(-1, 3), axis=0).astype(np.float32)
            moved_objects.append(
                MovedObjectObservation(
                    obj_id=obj.id,
                    obj_type=obj.obj_type,
                    size_class=infer_fastener_size_class(obj),
                    moved=moved,
                    delta_score=p90,
                    obs_lab=obs_lab,
                )
            )

    # 3. Match moved/candidate fasteners to occupied slots
    inferred_atoms = _match_objects_to_occupied_slots(
        scene_belief,
        slot_observations,
        moved_objects,
        user_prompt=user_prompt,
    )

    # 4. Render clean Set-of-Mark slot overlay on the finished-scene picture for dual-image VLM prompting & UI HUD
    for sname, obs in slot_observations.items():
        poly, center_px, bbox_px = slot_polys[sname]
        color = (40, 255, 130) if obs.occupied else (170, 185, 200)
        thickness = 2 if obs.occupied else 1
        cv2.polylines(annotated, [poly], isClosed=True, color=(12, 14, 18), thickness=thickness + 2, lineType=cv2.LINE_AA)
        cv2.polylines(annotated, [poly], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        tag = _SLOT_SHORT_LABELS.get(sname, sname.upper())
        if obs.occupied:
            tag = f"{tag}*"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(tag, font, 0.38, 1)
        lx = max(2, min(w - tw - 6, bbox_px[0]))
        ly = max(th + 4, bbox_px[1] - 2)
        cv2.rectangle(annotated, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 2), (14, 18, 24), -1)
        cv2.putText(annotated, tag, (lx, ly - 1), font, 0.38, color, 1, lineType=cv2.LINE_AA)

    # Top banner distinguishing finished-scene goal image from current scene image
    cv2.rectangle(annotated, (0, 0), (min(w, 220), 22), (14, 22, 18), -1)
    cv2.putText(
        annotated,
        "FINISHED GOAL SCENE",
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (80, 255, 150),
        1,
        lineType=cv2.LINE_AA,
    )

    # 5. Build structured visual summary for open-source VLM dual-image reasoning
    occ_lines: list[str] = []
    for sname, obs in slot_observations.items():
        status = "OCCUPIED" if obs.occupied else "empty"
        extra = f" (blobs={len(obs.tray_blobs)})" if (obs.slot_kind == "tray" and obs.occupied) else ""
        occ_lines.append(
            f"- {sname} ({obs.slot_kind}, size={obs.size_class}): {status} "
            f"[delta={obs.change_score:.1f}]{extra}"
        )
    moved_ids = [m.obj_id for m in moved_objects if m.moved]
    atom_strs = [f"{a[0]}({', '.join(a[1:])})" for a in inferred_atoms]
    diff_note = [f"Note: {diff_rejected_reason}."] if diff_rejected_reason else []
    summary_lines = [
        "FINISHED-SCENE VISUAL SLOT ANALYSIS (Image 2 = FINISHED GOAL SCENE):",
        *diff_note,
        *occ_lines,
        f"Loose objects visually moved from mat (Image 1 -> Image 2): {moved_ids or 'none_detected'}",
        f"Visually matched slot assignments: {atom_strs or 'none'}",
    ]
    summary_text = "\n".join(summary_lines)

    occ_confs = [o.confidence for o in slot_observations.values() if o.occupied]
    mean_conf = float(np.mean(occ_confs)) if occ_confs else (0.75 if inferred_atoms else 0.0)

    return VisualGoalAnalysis(
        slot_observations=slot_observations,
        moved_objects=moved_objects,
        inferred_atoms=inferred_atoms,
        annotated_goal_rgb=annotated,
        summary_text=summary_text,
        used_current_diff=delta_map is not None,
        confidence=mean_conf,
    )


def format_slot_inventory_text(
    scene_belief: SceneBelief,
    slots: dict[str, FixtureSlot] | None = None,
) -> str:
    """Format world-frame CAD slot coordinates for VLM prompts."""
    active_slots = slots if slots is not None else FIXTURE_SLOTS
    lines: list[str] = []
    for sname, slot in active_slots.items():
        wp = scene_belief.get_slot_pose(sname)
        if wp is not None:
            pos = wp.pos
            lines.append(
                f"- slot_id={sname} kind={slot.kind} size={slot.size_class} "
                f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})m"
            )
        else:
            lines.append(f"- slot_id={sname} kind={slot.kind} size={slot.size_class}")
    return "\n".join(lines)


def hash_goal_image(image: ImageInput | None) -> str:
    """Fast perceptual 16x16 thumbnail hash for cache keying when `goal_image_rgb` changes."""
    if image is None:
        return "none"
    pil = ensure_pil_image(image, max_side=256).resize((16, 16), Image.Resampling.BILINEAR)
    arr = (np.array(pil, dtype=np.uint8) // 8).tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


__all__ = [
    "MovedObjectObservation",
    "SlotOccupancyObservation",
    "VisualGoalAnalysis",
    "analyze_goal_image",
    "compute_default_overhead_matrices",
    "format_slot_inventory_text",
    "hash_goal_image",
    "infer_fastener_size_class",
]
