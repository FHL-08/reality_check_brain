"""Full-scene part occluder rasterization and two-stage Next-Best-View (NBV) unocclusion.

Stage A — Static-camera unocclusion:
    Select a collision-free arm retreat/park configuration maximizing visible surface
    fraction of the target object across calibrated static cameras (`left`, `right`).

Stage B — Discriminative wrist NBV:
    When static cameras remain occluded by the fixture or another perceived part (e.g., a
    washer seated beneath a standing bolt's hex head), search reachable wrist camera poses
    maximizing visible unoccluded surface of the target object under `{arm, fixture,
    other perceived parts}`.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from brain.perception.online_calibration import project_points

IMAGE_W = 640
IMAGE_H = 360
MIN_DEPTH_M = 1e-3
OCC_TOL_M = 0.004
MIN_STATIC_VISIBILITY = 0.55
DEFAULT_ELEV_RANGE = (math.radians(18.0), math.radians(65.0))
DEFAULT_AZ_SAMPLES = 12
DEFAULT_ELEV_SAMPLES = 5


def transform_vertices(verts_local: np.ndarray, T_world: np.ndarray) -> np.ndarray:
    """Transform `(N, 3)` local CAD vertices into world coordinates using 4x4 `T_world`."""
    verts = np.asarray(verts_local, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T_world, dtype=np.float64)
    return verts @ T[:3, :3].T + T[:3, 3]


def rasterize_part_occluders(
    base_depth: np.ndarray | None,
    K: np.ndarray,
    T_cam: np.ndarray,
    part_meshes_world: list[tuple[np.ndarray, np.ndarray | None]],
    *,
    image_shape: tuple[int, int] = (IMAGE_H, IMAGE_W),
) -> np.ndarray:
    """Merge perceived part CAD meshes into a camera occluder depth map (metres, 0 = background).

    Each item in `part_meshes_world` is `(verts_world, faces_or_None)`. When faces are
    provided, each front-facing triangle is filled with its conservative near-vertex depth
    so solid parts (e.g. a standing bolt's hex head and shank) properly shadow pixels behind
    them. When faces are None, the 2D convex hull of projected vertices is filled.
    """
    h, w = image_shape
    if base_depth is not None:
        depth = np.asarray(base_depth, dtype=np.float32).copy()
    else:
        depth = np.zeros((h, w), dtype=np.float32)

    if not part_meshes_world:
        return depth

    cam_pos = np.asarray(T_cam[:3, 3], dtype=np.float64)
    cam_R = np.asarray(T_cam[:3, :3], dtype=np.float64)

    for verts_w, faces in part_meshes_world:
        if verts_w is None or len(verts_w) == 0:
            continue
        pts_w = np.asarray(verts_w, dtype=np.float64).reshape(-1, 3)
        pts_c = (pts_w - cam_pos) @ cam_R
        z = pts_c[:, 2]
        if not np.any(z > MIN_DEPTH_M):
            continue
        uv, front = project_points(pts_w, T_cam, K)

        if faces is not None and len(faces) > 0:
            tri_idx = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
            tri_front = front[tri_idx].all(axis=1)
            if not np.any(tri_front):
                continue
            tri_idx = tri_idx[tri_front]
            tri_z = z[tri_idx].min(axis=1)
            # Sort far-to-near so nearer triangles overwrite farther ones in painter's order.
            order = np.argsort(-tri_z)
            part_depth = np.zeros((h, w), dtype=np.float32)
            for idx in order:
                t_verts = tri_idx[idx]
                poly = np.rint(uv[t_verts]).astype(np.int32)
                if (
                    poly[:, 0].max() < 0
                    or poly[:, 0].min() >= w
                    or poly[:, 1].max() < 0
                    or poly[:, 1].min() >= h
                ):
                    continue
                cv2.fillConvexPoly(part_depth, poly, float(tri_z[idx]))
        else:
            valid = front & np.isfinite(uv).all(axis=1)
            if np.count_nonzero(valid) < 3:
                continue
            pts_2d = np.rint(uv[valid]).astype(np.int32)
            hull = cv2.convexHull(pts_2d)
            part_depth = np.zeros((h, w), dtype=np.float32)
            z_near = float(np.percentile(z[valid], 15.0))
            cv2.fillConvexPoly(part_depth, hull, max(z_near, MIN_DEPTH_M))

        has_part = part_depth > 0.0
        closer = has_part & ((depth <= 0.0) | (part_depth < depth))
        depth[closer] = part_depth[closer]

    return depth


def visible_fraction_for_camera(
    target_verts_world: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    occ_depth: np.ndarray | None,
    *,
    occ_tol: float = OCC_TOL_M,
    image_shape: tuple[int, int] = (IMAGE_H, IMAGE_W),
) -> float:
    """Fraction of `target_verts_world` inside image bounds and unoccluded by `occ_depth`."""
    pts_w = np.asarray(target_verts_world, dtype=np.float64).reshape(-1, 3)
    if len(pts_w) == 0:
        return 0.0
    h, w = image_shape
    pts_c = (pts_w - T_cam[:3, 3]) @ T_cam[:3, :3]
    z = pts_c[:, 2]
    uv, front = project_points(pts_w, T_cam, K)
    ij = np.rint(uv).astype(np.int32)
    inside = front & (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    if not np.any(inside):
        return 0.0
    if occ_depth is None:
        return float(np.mean(inside))
    occ_vals = occ_depth[ij[inside, 1], ij[inside, 0]]
    unoccluded = (occ_vals <= 0.0) | (z[inside] <= occ_vals + occ_tol)
    return float(np.count_nonzero(unoccluded)) / float(len(pts_w))


def collect_other_part_meshes(
    poses: dict[str, tuple[str, np.ndarray, Any]],
    cad_dict: dict[str, tuple[np.ndarray, Any]],
    part_pose_world_fn,
    *,
    exclude_pids: set[str] | None = None,
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Build world-space `(verts, faces_or_None)` list for all perceived non-fixture parts except `exclude_pids`."""
    skip = set(exclude_pids or ())
    meshes: list[tuple[np.ndarray, np.ndarray | None]] = []
    for pid, (cls_name, T_part, _cov) in poses.items():
        if pid == "fixture" or pid in skip:
            continue
        if cls_name not in cad_dict:
            continue
        verts_l, second = cad_dict[cls_name]
        faces_arr: np.ndarray | None = None
        if isinstance(second, np.ndarray) and second.ndim == 2 and second.shape[1] == 3:
            faces_arr = np.asarray(second, dtype=np.int32)
        Tw = part_pose_world_fn(T_part)
        meshes.append((transform_vertices(verts_l, Tw), faces_arr))
    return meshes


def _ray_hits_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> bool:
    """Slab test for segment `p0 -> p1` intersecting axis-aligned box `[lo, hi]`."""
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for axis in range(3):
        if abs(float(d[axis])) <= 1e-12:
            if p0[axis] < lo[axis] or p0[axis] > hi[axis]:
                return False
        else:
            t1 = (lo[axis] - p0[axis]) / d[axis]
            t2 = (hi[axis] - p0[axis]) / d[axis]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return tmax >= 0.0 and tmin <= 1.0


def _part_aabbs(
    part_meshes_world: list[tuple[np.ndarray, np.ndarray | None]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for verts_w, _ in part_meshes_world:
        if verts_w is None or len(verts_w) == 0:
            continue
        pts = np.asarray(verts_w, dtype=np.float64).reshape(-1, 3)
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
    return boxes


def score_discriminative_viewpoint(
    cam_pos: np.ndarray,
    target_verts_world: np.ndarray,
    *,
    fixture_boxes_local: tuple = (),
    fpose_inv: np.ndarray | None = None,
    other_part_meshes_world: list[tuple[np.ndarray, np.ndarray | None]] = (),
    K: np.ndarray | None = None,
    T_cam: np.ndarray | None = None,
    base_occ_depth: np.ndarray | None = None,
) -> float:
    """Compute unoccluded visible fraction of `target_verts_world` from a candidate camera pose.

    Uses exact CAD depth rasterization when `K` and `T_cam` are provided, falling back to
    fast ray-AABB occlusion checks against fixture + other perceived parts otherwise.
    """
    pts = np.asarray(target_verts_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return 0.0

    if K is not None and T_cam is not None:
        occ_depth = rasterize_part_occluders(base_occ_depth, K, T_cam, list(other_part_meshes_world))
        return visible_fraction_for_camera(pts, K, T_cam, occ_depth)

    # Subsample up to 48 target surface vertices for fast ray-box screening.
    if len(pts) > 48:
        idx = np.linspace(0, len(pts) - 1, 48, dtype=int)
        pts = pts[idx]

    part_boxes = _part_aabbs(list(other_part_meshes_world))
    cam_l = (fpose_inv[:3, :3] @ cam_pos + fpose_inv[:3, 3]) if fpose_inv is not None else None
    clear = 0
    for pt in pts:
        blocked = False
        if cam_l is not None and fixture_boxes_local:
            pt_l = fpose_inv[:3, :3] @ pt + fpose_inv[:3, 3]
            for lo, hi in fixture_boxes_local:
                if _ray_hits_aabb(
                    cam_l, pt_l, np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
                ):
                    blocked = True
                    break
        if not blocked:
            for lo, hi in part_boxes:
                # Shrink end slightly away from target vertex so adjacent contact doesn't false-block.
                p_end = cam_pos + 0.96 * (pt - cam_pos)
                if _ray_hits_aabb(cam_pos, p_end, lo, hi):
                    blocked = True
                    break
        if not blocked:
            clear += 1
    return float(clear) / float(len(pts))


def select_best_wrist_nbv_pose(
    target_center: np.ndarray,
    target_verts_world: np.ndarray,
    *,
    normal_world: np.ndarray,
    K_wrist: np.ndarray,
    other_part_meshes_world: list[tuple[np.ndarray, np.ndarray | None]] = (),
    fixture_boxes_local: tuple = (),
    fpose_inv: np.ndarray | None = None,
    standoff_m: float = 0.19,
    elev_range: tuple[float, float] = DEFAULT_ELEV_RANGE,
    n_elev: int = DEFAULT_ELEV_SAMPLES,
    n_az: int = DEFAULT_AZ_SAMPLES,
    prefer_dir: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Generate and rank candidate wrist camera poses `T_cam_world` maximizing unoccluded visibility.

    Returns candidates sorted best-first, each with `T_cam`, `cam_pos`, `elev_deg`, `az_deg`,
    and `visibility` in `[0, 1]`. Callers check IK / robot limits in order and move to the
    first feasible high-visibility viewpoint.
    """
    n_hat = np.asarray(normal_world, dtype=np.float64).reshape(3)
    n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(n_hat[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(n_hat, ref)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-9)
    v_ax = np.cross(n_hat, u_ax)

    center = np.asarray(target_center, dtype=np.float64).reshape(3)
    elevs = np.linspace(float(elev_range[0]), float(elev_range[1]), max(int(n_elev), 2))
    azs = np.linspace(0.0, 2.0 * math.pi, max(int(n_az), 4), endpoint=False)

    candidates: list[dict[str, Any]] = []
    for elev in elevs:
        ce, se = math.cos(float(elev)), math.sin(float(elev))
        for az in azs:
            radial = math.cos(float(az)) * u_ax + math.sin(float(az)) * v_ax
            view_dir = ce * radial + se * n_hat
            cam_pos = center + float(standoff_m) * view_dir
            z_cam = center - cam_pos
            z_cam /= max(float(np.linalg.norm(z_cam)), 1e-9)
            x_cam = np.cross(z_cam, n_hat)
            if float(np.linalg.norm(x_cam)) < 1e-6:
                x_cam = u_ax.copy()
            else:
                x_cam /= float(np.linalg.norm(x_cam))
            y_cam = np.cross(z_cam, x_cam)
            T_cam = np.eye(4, dtype=np.float64)
            T_cam[:3, 0] = x_cam
            T_cam[:3, 1] = y_cam
            T_cam[:3, 2] = z_cam
            T_cam[:3, 3] = cam_pos

            vis = score_discriminative_viewpoint(
                cam_pos,
                target_verts_world,
                fixture_boxes_local=fixture_boxes_local,
                fpose_inv=fpose_inv,
                other_part_meshes_world=other_part_meshes_world,
                K=K_wrist,
                T_cam=T_cam,
            )
            tie_break = 0.0
            if prefer_dir is not None:
                p_d = np.asarray(prefer_dir, dtype=np.float64).reshape(3)
                p_d /= max(float(np.linalg.norm(p_d)), 1e-9)
                tie_break = 0.02 * float(np.dot(view_dir, p_d))
            candidates.append(
                {
                    "T_cam": T_cam,
                    "cam_pos": cam_pos,
                    "elev_deg": math.degrees(float(elev)),
                    "az_deg": math.degrees(float(az)),
                    "visibility": float(vis),
                    "score": float(vis) + tie_break,
                }
            )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates


def evaluate_static_camera_visibility(
    target_verts_world: np.ndarray,
    q_cand: np.ndarray,
    opening: float,
    fpose: np.ndarray,
    side_T: dict[str, np.ndarray],
    occ_ref: Any,
    last_modes: dict[str, Any],
    other_part_meshes_world: list[tuple[np.ndarray, np.ndarray | None]],
) -> tuple[float, dict[str, float]]:
    """Mean and per-view unoccluded visibility of `target_verts_world` in static cameras at `q_cand`."""
    if occ_ref is None or not side_T:
        return 0.0, {}
    occ_ref.set_joints(np.asarray(q_cand, dtype=np.float64), float(opening))
    per_view: dict[str, float] = {}
    for vname in ("left", "right"):
        if vname not in side_T or vname not in last_modes:
            continue
        m_s = last_modes[vname]
        occ_raw, _arm_mask = occ_ref.render_occluders(vname, side_T, fpose)
        ref_K = occ_ref.camera(vname)[0]
        H_warp = m_s.K @ np.linalg.inv(ref_K)
        occ_warped = cv2.warpPerspective(occ_raw, H_warp, (IMAGE_W, IMAGE_H), flags=cv2.INTER_NEAREST)
        full_occ = rasterize_part_occluders(occ_warped, m_s.K, m_s.T, other_part_meshes_world)
        per_view[vname] = visible_fraction_for_camera(target_verts_world, m_s.K, m_s.T, full_occ)
    if not per_view:
        return 0.0, {}
    return float(max(per_view.values())), per_view
