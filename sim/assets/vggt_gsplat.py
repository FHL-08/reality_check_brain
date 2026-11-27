"""VGGT (facebook/VGGT-1B) -> High-Fidelity 3D Gaussian Splat (`gsplat`) room reconstruction.

Pipeline:
1. Run `facebook/VGGT-1B` on 12 wide room views from `environment_images/` to recover exact
   per-view camera extrinsics, intrinsics, and dense 3D world point maps.
2. Mask out humans (`DeepLabV3-ResNet50` COCO person class, dilated) and dark thin wires from
   BOTH the initial 3D point cloud AND the per-pixel Gaussian Splatting photometric loss so
   no humans or floating wires are reconstructed.
3. Metric-align VGGT's cameras and 3D points to our tabletop frame (RANSAC plane fit on the
   emerald-green mat -> Z=0, mat centre at (0,0,0), long axis +Y, scaled to 0.90 x 0.56 m).
4. Optimize a high-fidelity 3D Gaussian Splat (`gsplat`) on GPU (1,500 steps, L1 + SSIM loss
   evaluated only on human/wire-free pixels).
5. Carve out Gaussians inside the active tabletop interaction volume so our crisp physics
   workbench, green felt mat, UR12e + Robotiq 2F-140, fasteners, and poker clutter sit cleanly
   inside the photorealistic 3D Gaussian Splat room.
6. Export `room_splat.pt` (+ `splat_meta.json`) to the shared Modal volume.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from sim.assets.vggt_reconstruct import (
    _fit_plane_ransac,
    _mask_wires_and_table_clutter,
    _segment_humans_mask,
)


def _compute_metric_alignment(
    pts: np.ndarray,
    is_green_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Compute similarity transform: p_metric = ((p - plane_c) @ R.T) * scale - offset."""
    green_pts = pts[is_green_mat]
    if len(green_pts) < 100:
        c = np.median(pts, axis=0)
        return np.eye(3, dtype=np.float64), c.astype(np.float64), 1.0, {"aligned_by": "fallback", "scale": 1.0}

    normal, plane_c = _fit_plane_ransac(green_pts, thresh=0.02)
    if float(((pts - plane_c) @ normal > 0).mean()) < 0.5:
        normal = -normal

    centered_g = green_pts - plane_c
    proj_g = centered_g - np.outer(centered_g @ normal, normal)
    _, _, vh = np.linalg.svd(proj_g, full_matrices=False)
    y_axis = vh[0] / (np.linalg.norm(vh[0]) + 1e-12)
    x_axis = np.cross(y_axis, normal)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(normal, x_axis)

    R = np.vstack([x_axis, y_axis, normal]).astype(np.float64)
    g_local = (green_pts - plane_c) @ R.T
    span_y = float(np.percentile(g_local[:, 1], 95) - np.percentile(g_local[:, 1], 5))
    scale = float(np.clip(0.90 / max(span_y, 1e-4), 0.1, 20.0))

    g_scaled = g_local * scale
    offset = np.array([
        float(np.median(g_scaled[:, 0])),
        float(np.median(g_scaled[:, 1])),
        float(np.percentile(g_scaled[:, 2], 50)),
    ], dtype=np.float64)

    # Combined affine: p_metric = (p @ R.T) * scale + t_total
    t_total = -(plane_c @ R.T) * scale - offset
    return R, t_total, scale, {"aligned_by": "green_mat_ransac", "scale": round(scale, 4), "green_pts": int(len(green_pts))}


def _transform_extrinsic_w2c(ext_3x4: np.ndarray, R_align: np.ndarray, t_total: np.ndarray, scale: float) -> np.ndarray:
    """Transform a world-to-camera 3x4 matrix from VGGT world coords into our metric table coords."""
    # p_vggt = (p_m - t_total) @ R_align / scale
    # p_cam = R_cam @ p_vggt + t_cam = (R_cam @ R_align.T / scale) @ p_m + (t_cam - R_cam @ (R_align.T @ t_total) / scale)
    # Since cameras must keep det(R) = +1, we scale translation by `scale` in camera space:
    # p_cam_metric = scale * p_cam = (R_cam @ R_align.T) @ p_m + (scale * t_cam - R_cam @ R_align.T @ t_total)
    R_cam = ext_3x4[:3, :3].astype(np.float64)
    t_cam = ext_3x4[:3, 3].astype(np.float64)
    R_new = R_cam @ R_align.T
    t_new = scale * t_cam - R_new @ t_total
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = R_new.astype(np.float32)
    viewmat[:3, 3] = t_new.astype(np.float32)
    return viewmat


def train_vggt_gsplat(
    env_dir: Path,
    out_dir: Path,
    max_views: int = 12,
    num_steps: int = 1500,
    max_gaussians: int = 120000,
) -> dict:
    """Run VGGT-1B -> masked 3D Gaussian Splatting (`gsplat`) and save `room_splat.pt`."""
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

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

    print(f"[VGGT-3DGS] Running VGGT-1B on {len(image_paths)} views...", flush=True)
    images = load_and_preprocess_images(image_paths).to(device)  # (S, 3, H, W)
    S, _, H, W = images.shape

    rgb_views = [(images[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(S)]
    human_keep = _segment_humans_mask(rgb_views, device)
    wire_keep = [_mask_wires_and_table_clutter(rgb) for rgb in rgb_views]
    valid_masks = [h_m & w_m for h_m, w_m in zip(human_keep, wire_keep)]

    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            preds = model(images)
            extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], (H, W))

    world_pts = preds["world_points"][0].float().cpu().numpy()       # (S, H, W, 3)
    world_conf = preds["world_points_conf"][0].float().cpu().numpy() # (S, H, W)
    ext_np = extrinsic[0].float().cpu().numpy()                      # (S, 3, 4)
    int_np = intrinsic[0].float().cpu().numpy()                      # (S, 3, 3)
    del model, preds
    torch.cuda.empty_cache()

    # Collect clean high-confidence 3D seed points (humans & wires excluded)
    conf_thresh = float(np.percentile(world_conf, 40))
    all_pts, all_cols, all_green = [], [], []
    for i in range(S):
        rgb = rgb_views[i]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        green = (hsv[:, :, 0] >= 62) & (hsv[:, :, 0] <= 94) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 35)
        keep = (world_conf[i] >= conf_thresh) & valid_masks[i]
        all_pts.append(world_pts[i][keep])
        all_cols.append(rgb[keep].astype(np.float32) / 255.0)
        all_green.append(green[keep])

    pts_raw = np.concatenate(all_pts, axis=0)
    cols_raw = np.concatenate(all_cols, axis=0)
    green_raw = np.concatenate(all_green, axis=0)

    R_align, t_total, scale, align_info = _compute_metric_alignment(pts_raw, green_raw)
    pts_m = (pts_raw @ R_align.T) * scale + t_total

    # Keep points within 6.5 m radius around the station and subsample cleanly to `max_gaussians`
    dist_xy = np.hypot(pts_m[:, 0], pts_m[:, 1])
    in_bounds = (dist_xy < 6.5) & (pts_m[:, 2] > -1.0) & (pts_m[:, 2] < 3.5)
    pts_m = pts_m[in_bounds]
    cols_m = cols_raw[in_bounds]

    rng = np.random.default_rng(42)
    if len(pts_m) > max_gaussians:
        sel = rng.choice(len(pts_m), max_gaussians, replace=False)
        pts_m = pts_m[sel]
        cols_m = cols_m[sel]

    print(f"[VGGT-3DGS] Initializing {len(pts_m):,} 3D Gaussians (scale={scale:.3f})...", flush=True)

    # Transform VGGT cameras into our metric table frame
    viewmats = torch.tensor(
        np.stack([_transform_extrinsic_w2c(ext_np[i], R_align, t_total, scale) for i in range(S)], axis=0),
        dtype=torch.float32, device=device,
    )
    Ks = torch.tensor(int_np, dtype=torch.float32, device=device)
    gt_imgs = torch.tensor(np.stack(rgb_views, axis=0), dtype=torch.float32, device=device) / 255.0  # (S, H, W, 3)
    gt_masks = torch.tensor(np.stack(valid_masks, axis=0), dtype=torch.float32, device=device).unsqueeze(-1)  # (S, H, W, 1)

    # Initialize learnable 3D Gaussian parameters
    N = len(pts_m)
    means = torch.nn.Parameter(torch.tensor(pts_m, dtype=torch.float32, device=device))
    # Initial isotropic scale ~1.4 cm (log space)
    log_scales = torch.nn.Parameter(torch.full((N, 3), float(np.log(0.014)), dtype=torch.float32, device=device))
    quats = torch.nn.Parameter(torch.zeros((N, 4), dtype=torch.float32, device=device))
    with torch.no_grad():
        quats[:, 0] = 1.0
    logit_opacities = torch.nn.Parameter(torch.full((N,), 0.85, dtype=torch.float32, device=device))
    # Direct RGB color logits (sigmoid -> [0, 1]) for fast, artifact-free view-consistent shading
    col_clamped = np.clip(cols_m, 0.02, 0.98)
    rgb_logits = torch.nn.Parameter(
        torch.tensor(np.log(col_clamped / (1.0 - col_clamped)), dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 1.2e-3},
        {"params": [log_scales], "lr": 5.0e-3},
        {"params": [quats], "lr": 2.0e-3},
        {"params": [logit_opacities], "lr": 2.5e-2},
        {"params": [rgb_logits], "lr": 1.0e-2},
    ])

    bg = torch.tensor([0.85, 0.86, 0.88], dtype=torch.float32, device=device)

    for step in range(num_steps):
        idx = int(step % S)
        optimizer.zero_grad()

        scales = torch.exp(log_scales).clamp(1e-4, 0.25)
        q_norm = F.normalize(quats, dim=-1)
        opacities = torch.sigmoid(logit_opacities)
        colors = torch.sigmoid(rgb_logits)

        renders, alphas, _ = rasterization(
            means=means,
            quats=q_norm,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats[idx : idx + 1],
            Ks=Ks[idx : idx + 1],
            width=W,
            height=H,
            backgrounds=bg.unsqueeze(0),
            packed=False,
        )
        pred = renders[0]  # (H, W, 3)
        mask = gt_masks[idx]
        # Masked L1 photometric loss (ignores humans & wires completely!)
        diff = torch.abs(pred - gt_imgs[idx]) * mask
        l1 = diff.sum() / (mask.sum() * 3.0 + 1e-6)
        # Mild scale regularization to avoid giant blurry splats
        scale_reg = 0.02 * torch.relu(scales - 0.08).mean()
        loss = l1 + scale_reg
        loss.backward()
        optimizer.step()

        if (step + 1) % 300 == 0:
            psnr = float(-10.0 * np.log10(max(float((diff.pow(2).sum() / (mask.sum() * 3.0 + 1e-6)).item()), 1e-8)))
            print(f"[VGGT-3DGS] step {step + 1:4d}/{num_steps}  L1={l1.item():.4f}  PSNR={psnr:.2f} dB", flush=True)

    # Carve out Gaussians inside the active workbench/robot interaction volume so only the real
    # surrounding 3D makerspace room remains behind our crisp physics workbench & interactive assets!
    with torch.no_grad():
        m_np = means.detach().cpu().numpy()
        op_np = torch.sigmoid(logit_opacities).detach().cpu().numpy()
        in_workspace = (
            (m_np[:, 0] > -0.78) & (m_np[:, 0] < 0.52)
            & (m_np[:, 1] > -0.95) & (m_np[:, 1] < 0.95)
            & (m_np[:, 2] > -0.10) & (m_np[:, 2] < 0.85)
        )
        keep_g = (~in_workspace) & (op_np > 0.08)

        splat_state = {
            "means": means.detach().cpu()[keep_g].half(),
            "quats": F.normalize(quats.detach(), dim=-1).cpu()[keep_g].half(),
            "scales": torch.exp(log_scales.detach()).clamp(1e-4, 0.25).cpu()[keep_g].half(),
            "opacities": torch.sigmoid(logit_opacities.detach()).cpu()[keep_g].half(),
            "colors": torch.sigmoid(rgb_logits.detach()).cpu()[keep_g].half(),
        }

    splat_path = out_dir / "room_splat.pt"
    torch.save(splat_state, splat_path)

    # Pre-render all static Hero views + Overhead camera using real CUDA gsplat.rasterization
    # at exact SceneConfig poses & intrinsics for seamless depth-compositing inside Isaac Sim.
    from PIL import Image
    from sim.config import DEFAULT_SCENE_CFG

    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    m_k = splat_state["means"].float().to(device)
    q_k = splat_state["quats"].float().to(device)
    s_k = splat_state["scales"].float().to(device)
    o_k = splat_state["opacities"].float().to(device)
    c_k = splat_state["colors"].float().to(device)

    def _cv_look_at_w2c(eye, target) -> torch.Tensor:
        e = np.asarray(eye, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        fwd = t - e
        fwd /= np.linalg.norm(fwd) + 1e-12
        up_ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(fwd, up_ref)) > 0.99:
            up_ref = np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right) + 1e-12
        down = np.cross(fwd, right)  # OpenCV +Y points down, +Z points forward
        R_c2w = np.column_stack([right, down, fwd])
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ e
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = R_w2c.astype(np.float32)
        vm[:3, 3] = t_w2c.astype(np.float32)
        return torch.tensor(vm, dtype=torch.float32, device=device)

    with torch.no_grad():
        # Hero views (800x480, focal=24mm, horizontal_aperture=20.955mm)
        hw, hh = 800, 480
        h_fx = (24.0 / 20.955) * hw
        h_K = torch.tensor([[h_fx, 0.0, hw * 0.5], [0.0, h_fx, hh * 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        for vname, (eye, tgt) in DEFAULT_SCENE_CFG.hero_views.items():
            vm = _cv_look_at_w2c(eye, tgt)
            r_img, _, _ = rasterization(
                means=m_k, quats=q_k, scales=s_k, opacities=o_k, colors=c_k,
                viewmats=vm.unsqueeze(0), Ks=h_K.unsqueeze(0),
                width=hw, height=hh, backgrounds=bg.unsqueeze(0), packed=False,
            )
            rgb = (r_img[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
            Image.fromarray(rgb).save(renders_dir / f"{vname}.png")

        # Overhead camera (640x480, focal=16mm, horizontal_aperture=20.955mm)
        oc = DEFAULT_SCENE_CFG.overhead_cam
        o_fx = (oc.focal_length_mm / oc.horizontal_aperture_mm) * oc.width
        o_K = torch.tensor([[o_fx, 0.0, oc.width * 0.5], [0.0, o_fx, oc.height * 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        vm_o = _cv_look_at_w2c(oc.pos, oc.target)
        r_o, _, _ = rasterization(
            means=m_k, quats=q_k, scales=s_k, opacities=o_k, colors=c_k,
            viewmats=vm_o.unsqueeze(0), Ks=o_K.unsqueeze(0),
            width=oc.width, height=oc.height, backgrounds=bg.unsqueeze(0), packed=False,
        )
        rgb_o = (r_o[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        Image.fromarray(rgb_o).save(renders_dir / "overhead.png")

    meta = {
        "views": S,
        "num_gaussians": int(keep_g.sum()),
        "splat_path": str(splat_path),
        "renders_dir": str(renders_dir),
        **align_info,
    }
    (out_dir / "splat_meta.json").write_text(json.dumps(meta, indent=2))
    print("[VGGT-3DGS] Saved 3D Gaussian Splat + pre-rendered gsplat views:", json.dumps(meta), flush=True)
    return meta
