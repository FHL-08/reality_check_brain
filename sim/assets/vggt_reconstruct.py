"""VGGT (facebook/VGGT-1B) 3D scene reconstruction from `environment_images/` with human & wire removal.

Pipeline:
1. Select the clean wide/room views from `environment_images/`.
2. Mask out humans (torchvision DeepLabV3 COCO person class, dilated) and dark thin cables on the table.
3. Run `facebook/VGGT-1B` on GPU to predict dense per-pixel 3D world points + confidence maps.
4. Fit a RANSAC plane to the green Texas Hold'em mat points to compute exact metric alignment
   (Z=0 tabletop, mat centre at origin, long axis along +Y, metric scale from 0.90 x 0.56 m mat).
5. Carve out the clean rectangular workbench-top interaction volume (where crisp physics tabletop,
   mat, UR12e, fasteners, and poker clutter live) so there is zero photogrammetry noise on the mat.
6. Reconstruct a clean, vertex-colored 3D room mesh (`vggt_room.ply` + `vggt_room.obj`) via Open3D
   Screened Poisson surface reconstruction with low-density vertex trimming.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _segment_humans_mask(rgb_list: list[np.ndarray], device: str) -> list[np.ndarray]:
    """Return boolean masks (True = keep, False = human/occluder) using DeepLabV3-ResNet50."""
    import torch
    import torchvision.models.segmentation as seg_models
    import torchvision.transforms.functional as TF

    weights = seg_models.DeepLabV3_ResNet50_Weights.DEFAULT
    model = seg_models.deeplabv3_resnet50(weights=weights).to(device).eval()
    # COCO/VOC class 15 = person
    person_cls = 15
    keep_masks: list[np.ndarray] = []

    with torch.no_grad():
        for rgb in rgb_list:
            h, w = rgb.shape[:2]
            t = TF.to_tensor(rgb).to(device)
            t = TF.normalize(t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0)
            out = model(t)["out"][0].argmax(0).cpu().numpy()
            person = (out == person_cls).astype(np.uint8)
            # Dilate person mask generously so hair/clothing edges don't bleed into the 3D point cloud
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            person = cv2.dilate(person, kernel)
            keep_masks.append(person == 0)

    del model
    torch.cuda.empty_cache()
    return keep_masks


def _mask_wires_and_table_clutter(rgb: np.ndarray) -> np.ndarray:
    """Suppress dark thin wires/cables (high black-hat response) so floating wire artifacts aren't meshed."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    # Very dark thin strokes (cables against bright ceiling/table)
    wire = (blackhat > 45) & (gray < 75)
    wire = cv2.dilate(wire.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return wire == 0


def _fit_plane_ransac(pts: np.ndarray, iters: int = 400, thresh: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    """Fit plane n.p + d = 0 to 3D points; returns (unit_normal, centroid_on_plane)."""
    rng = np.random.default_rng(0)
    best_inliers = -1
    best_n = np.array([0.0, 0.0, 1.0])
    best_p0 = pts.mean(axis=0)
    n_pts = len(pts)
    if n_pts < 10:
        return best_n, best_p0

    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        dist = np.abs((pts - p0) @ normal)
        inliers = int((dist < thresh).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best_n = normal
            best_p0 = p0

    # Refine on inliers via SVD
    mask = np.abs((pts - best_p0) @ best_n) < thresh
    inlier_pts = pts[mask]
    if len(inlier_pts) >= 10:
        c = inlier_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - c, full_matrices=False)
        best_n = vh[-1]
        best_p0 = c
    return best_n / (np.linalg.norm(best_n) + 1e-12), best_p0


def _align_to_metric_table(
    pts: np.ndarray,
    cols: np.ndarray,
    is_green_mat: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Align VGGT 3D points so the green mat sits at Z=0, centred at (0,0,0), scaled to 0.90 x 0.56 m."""
    green_pts = pts[is_green_mat]
    if len(green_pts) < 100:
        # Fallback: align global bounding box
        c = np.median(pts, axis=0)
        return pts - c, {"aligned_by": "fallback", "scale": 1.0}

    # 1. Fit plane to green mat points
    normal, plane_c = _fit_plane_ransac(green_pts, thresh=0.02)
    # Orient normal upward: in VGGT camera coordinates, most room points (ceiling/walls) lie above the table
    above_frac = float(((pts - plane_c) @ normal > 0).mean())
    if above_frac < 0.5:
        normal = -normal

    # 2. Project green mat points onto the table plane and find principal axes (long axis -> +Y, short -> +X)
    centered_g = green_pts - plane_c
    proj_g = centered_g - np.outer(centered_g @ normal, normal)
    _, _, vh = np.linalg.svd(proj_g, full_matrices=False)
    y_axis = vh[0]  # longest extent of green mat (0.90 m)
    y_axis /= np.linalg.norm(y_axis) + 1e-12
    x_axis = np.cross(y_axis, normal)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    # Re-orthogonalize
    y_axis = np.cross(normal, x_axis)

    R = np.vstack([x_axis, y_axis, normal])  # world_pts = (pts - plane_c) @ R.T
    g_local = (green_pts - plane_c) @ R.T

    # Robust 5th..95th percentile span along Y (mat length = 0.90 m)
    span_y = float(np.percentile(g_local[:, 1], 95) - np.percentile(g_local[:, 1], 5))
    scale = 0.90 / max(span_y, 1e-4)
    # Clamp scale to a sane range
    scale = float(np.clip(scale, 0.1, 20.0))

    aligned = ((pts - plane_c) @ R.T) * scale
    g_aligned = aligned[is_green_mat]
    # Recenter mat XY at (0, 0) and Z at 0.0
    offset = np.array([
        float(np.median(g_aligned[:, 0])),
        float(np.median(g_aligned[:, 1])),
        float(np.percentile(g_aligned[:, 2], 50)),
    ])
    aligned -= offset
    return aligned, {"aligned_by": "green_mat_ransac", "scale": round(scale, 4), "green_pts": int(len(green_pts))}


def run_vggt_reconstruction(env_dir: Path, out_dir: Path, max_views: int = 12) -> dict:
    """Run VGGT on `environment_images/` and export a clean, human/wire-free 3D room mesh."""
    import open3d as o3d
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    # Pick wide landscape room/table shots (skip close-ups of a single card or camera bracket)
    preferred = [
        "WhatsApp Image 2026-11-27 at 07.25.14 (1).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (2).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (3).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (4).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (5).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (6).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (7).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.14 (8).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.15.jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.15 (1).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.15 (2).jpeg",
        "WhatsApp Image 2026-11-27 at 07.25.15 (3).jpeg",
    ]
    image_paths = [str(env_dir / f) for f in preferred if (env_dir / f).exists()][:max_views]
    if not image_paths:
        image_paths = [str(p) for p in sorted(env_dir.glob("*.jpeg"))[:max_views]]

    print(f"[VGGT] Running on {len(image_paths)} views...", flush=True)
    images = load_and_preprocess_images(image_paths).to(device)  # (S, 3, H, W) in [0, 1]
    S, _, H, W = images.shape

    # Convert preprocessed views to uint8 RGB for human & wire masking at the exact VGGT pixel grid
    rgb_views = [(images[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(S)]
    human_keep = _segment_humans_mask(rgb_views, device)
    wire_keep = [_mask_wires_and_table_clutter(rgb) for rgb in rgb_views]

    # Run VGGT-1B feed-forward 3D inference
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            preds = model(images)

    # world_points: (1, S, H, W, 3), world_points_conf: (1, S, H, W)
    world_pts = preds["world_points"][0].float().cpu().numpy()
    world_conf = preds["world_points_conf"][0].float().cpu().numpy()
    del model, preds
    torch.cuda.empty_cache()

    # Keep top 55% highest-confidence points that are neither human nor wire
    conf_thresh = float(np.percentile(world_conf, 45))
    all_pts, all_cols, all_green = [], [], []
    for i in range(S):
        rgb = rgb_views[i]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        green = (hsv[:, :, 0] >= 62) & (hsv[:, :, 0] <= 94) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 35)
        keep = (world_conf[i] >= conf_thresh) & human_keep[i] & wire_keep[i]
        all_pts.append(world_pts[i][keep])
        all_cols.append(rgb[keep].astype(np.float32) / 255.0)
        all_green.append(green[keep])

    pts = np.concatenate(all_pts, axis=0)
    cols = np.concatenate(all_cols, axis=0)
    is_green = np.concatenate(all_green, axis=0)
    print(f"[VGGT] Fused {len(pts):,} clean (human/wire-free) 3D points ({int(is_green.sum()):,} green mat pts)", flush=True)

    # Metric-align to the green mat at Z=0
    pts_m, align_info = _align_to_metric_table(pts, cols, is_green)

    # Keep surrounding 3D makerspace within 5.5 m radius, but carve out the clean active workbench top
    # (X in [-0.78, +0.52], Y in [-0.95, +0.95], Z in [-0.06, +0.70]) so our crisp physics workbench,
    # green mat, UR12e pedestal, and fasteners sit cleanly with zero photogrammetry clutter/wires!
    dist_xy = np.hypot(pts_m[:, 0], pts_m[:, 1])
    in_room = (dist_xy < 5.5) & (pts_m[:, 2] > -0.95) & (pts_m[:, 2] < 3.2)
    in_active_workspace = (
        (pts_m[:, 0] > -0.78) & (pts_m[:, 0] < 0.52)
        & (pts_m[:, 1] > -0.95) & (pts_m[:, 1] < 0.95)
        & (pts_m[:, 2] > -0.06) & (pts_m[:, 2] < 0.75)
    )
    keep_room = in_room & (~in_active_workspace)
    room_pts = pts_m[keep_room]
    room_cols = cols[keep_room]
    print(f"[VGGT] Room shell points after carving active workspace: {len(room_pts):,}", flush=True)

    # Open3D voxel downsample + statistical outlier removal + Screened Poisson mesh reconstruction
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(room_pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(room_cols.astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=0.015)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.12, max_nn=30))
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.6]))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    densities = np.asarray(densities)
    # Trim low-density extrapolated blobs (keep dense real surfaces)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.12))
    # Crop mesh to room bounds and simplify to ~80k triangles for fast RTX rendering
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=[-5.0, -5.0, -0.95], max_bound=[5.0, 5.0, 3.0])
    mesh = mesh.crop(bbox)
    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=80000)
    mesh.compute_vertex_normals()

    ply_path = out_dir / "vggt_room.ply"
    o3d.io.write_triangle_mesh(str(ply_path), mesh)

    meta = {
        "views": len(image_paths),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
        "ply_path": str(ply_path),
        **align_info,
    }
    (out_dir / "vggt_meta.json").write_text(json.dumps(meta, indent=2))
    print("[VGGT] Reconstructed 3D room mesh:", json.dumps(meta), flush=True)
    return meta
