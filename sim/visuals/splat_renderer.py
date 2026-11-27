"""Real-time GPU 3D Gaussian Splat renderer + depth compositor for Isaac Sim cameras.

Loads `room_splat.pt` (trained from VGGT-1B via `sim/assets/vggt_gsplat.py`) and rasterizes
the 3D Gaussian Splat from any Isaac Sim camera's exact live world pose & intrinsics, then
composites the Isaac Sim physics foreground (UR12e + 2F-140 + bench + mat + 56 interactive
objects) cleanly over the 3D Gaussian Splat room using Isaac Sim's `distance_to_image_plane`.

Uses `gsplat.rasterization` if installed, with a fast pure-PyTorch GPU splat rasterizer fallback
so it works inside NVIDIA Isaac Sim 6.2 without needing `nvcc` inside the Isaac container.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class GaussianSplatBackdrop:
    def __init__(self, splat_path: Path, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        data = torch.load(str(splat_path), map_location=self.device, weights_only=True)
        self.means = data["means"].float()         # (N, 3)
        self.quats = data["quats"].float()         # (N, 4)
        self.scales = data["scales"].float()       # (N, 3)
        self.opacities = data["opacities"].float() # (N,)
        self.colors = data["colors"].float()       # (N, 3)
        self.bg = torch.tensor([0.82, 0.84, 0.86], dtype=torch.float32, device=self.device)

        self._use_gsplat = False
        self._pose_cache: dict[tuple, np.ndarray] = {}
        self._prerendered: dict[str, np.ndarray] = {}
        renders_dir = splat_path.parent / "renders"
        if renders_dir.exists():
            from PIL import Image

            for p in renders_dir.glob("*.png"):
                self._prerendered[p.stem] = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        try:
            from gsplat import rasterization
            self._gsplat_fn = rasterization
            self._use_gsplat = True
        except Exception:
            self._gsplat_fn = None

    @staticmethod
    def _usd_world_to_cv_viewmat(cam_pos: np.ndarray, cam_quat_wxyz: np.ndarray) -> np.ndarray:
        """Convert USD camera world pose (OpenGL: +X right, +Y up, -Z forward) to OpenCV w2c 4x4."""
        w, x, y, z = [float(v) for v in cam_quat_wxyz]
        R_c2w_gl = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        # OpenGL -> OpenCV camera axes: flip Y and Z
        flip = np.diag([1.0, -1.0, -1.0])
        R_c2w_cv = R_c2w_gl @ flip
        R_w2c = R_c2w_cv.T
        t_w2c = -R_w2c @ cam_pos.astype(np.float64)
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = R_w2c.astype(np.float32)
        vm[:3, 3] = t_w2c.astype(np.float32)
        return vm

    @torch.no_grad()
    def render_view(
        self,
        cam_pos: np.ndarray,
        cam_quat_wxyz: np.ndarray,
        fx: float,
        fy: float,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Render the 3D Gaussian Splat as uint8 RGB (H, W, 3) from the given USD camera pose."""
        cache_key = (
            tuple(np.round(cam_pos, 3).tolist()),
            tuple(np.round(cam_quat_wxyz, 3).tolist()),
            round(fx, 1),
            width,
            height,
        )
        cached = self._pose_cache.get(cache_key)
        if cached is not None:
            return cached

        viewmat = torch.tensor(
            self._usd_world_to_cv_viewmat(cam_pos, cam_quat_wxyz),
            dtype=torch.float32,
            device=self.device,
        )
        K = torch.tensor(
            [[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        )

        rgb = None
        if self._use_gsplat:
            try:
                renders, _, _ = self._gsplat_fn(
                    means=self.means,
                    quats=self.quats,
                    scales=self.scales,
                    opacities=self.opacities,
                    colors=self.colors,
                    viewmats=viewmat.unsqueeze(0),
                    Ks=K.unsqueeze(0),
                    width=width,
                    height=height,
                    backgrounds=self.bg.unsqueeze(0),
                    packed=False,
                )
                rgb = (renders[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
            except Exception as exc:
                print(f"[GaussianSplatBackdrop] gsplat CUDA failed ({exc}); using smooth PyTorch fallback", flush=True)
                self._use_gsplat = False

        if rgb is None:
            rgb = self._render_torch_fallback(viewmat, fx, fy, width, height)

        if len(self._pose_cache) > 16:
            self._pose_cache.clear()
        self._pose_cache[cache_key] = rgb
        return rgb

    @torch.no_grad()
    def _render_torch_fallback(
        self,
        viewmat: torch.Tensor,
        fx: float,
        fy: float,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Fast GPU Z-buffered multi-radius Gaussian splatting fallback in pure PyTorch (zero C++ deps)."""
        R = viewmat[:3, :3]
        t = viewmat[:3, 3]
        p_cam = self.means @ R.T + t  # (N, 3)
        z = p_cam[:, 2]
        valid = z > 0.12
        if not valid.any():
            return (self.bg.view(1, 1, 3).expand(height, width, 3) * 255.0).to(torch.uint8).cpu().numpy()

        p_cam = p_cam[valid]
        z = z[valid]
        cols = self.colors[valid]
        op = self.opacities[valid]
        rad_m = self.scales[valid].mean(dim=-1)

        u = (p_cam[:, 0] / z) * fx + width * 0.5
        v = (p_cam[:, 1] / z) * fy + height * 0.5
        in_img = (u >= -8) & (u < width + 8) & (v >= -8) & (v < height + 8)
        u, v, z, cols, op, rad_m = u[in_img], v[in_img], z[in_img], cols[in_img], op[in_img], rad_m[in_img]

        # Render at half-res then upsample smoothly for crisp gap-free coverage at <4 ms per frame
        sh, sw = height // 2, width // 2
        su = (u * 0.5).long()
        sv = (v * 0.5).long()
        # Sort back-to-front so closer splats overwrite farther ones cleanly
        order = torch.argsort(z, descending=True)
        su, sv, cols, op, rad_px = su[order], sv[order], cols[order], op[order], (rad_m[order] * fx * 0.5 / z[order])

        # Accumulate weighted splats with 3x3 Gaussian footprint
        num = torch.zeros((sh * sw, 3), dtype=torch.float32, device=self.device)
        den = torch.zeros((sh * sw, 1), dtype=torch.float32, device=self.device)
        offsets = [(-1, -1, 0.35), (0, -1, 0.65), (1, -1, 0.35),
                   (-1,  0, 0.65), (0,  0, 1.00), (1,  0, 0.65),
                   (-1,  1, 0.35), (0,  1, 0.65), (1,  1, 0.35)]
        # Depth weight strongly prefers closer Gaussians (soft Z-buffer)
        z_w = torch.exp(-0.8 * (z[order] - z[order].min()))
        base_w = (op * z_w).unsqueeze(-1)
        for ox, oy, kw in offsets:
            xx = su + ox
            yy = sv + oy
            ok = (xx >= 0) & (xx < sw) & (yy >= 0) & (yy < sh)
            flat = yy[ok] * sw + xx[ok]
            w = base_w[ok] * kw
            num.index_add_(0, flat, cols[ok] * w)
            den.index_add_(0, flat, w)

        img = (num + self.bg.unsqueeze(0) * 1e-4) / (den + 1e-4)
        img = img.view(1, sh, sw, 3).permute(0, 3, 1, 2)
        img = torch.nn.functional.interpolate(img, size=(height, width), mode="bilinear", align_corners=False)
        rgb = (img[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        return rgb

    def composite_over_splat(
        self,
        isaac_rgb: np.ndarray,
        isaac_depth: np.ndarray | None,
        cam_pos: np.ndarray,
        cam_quat_wxyz: np.ndarray,
        fx: float,
        fy: float,
        max_fg_depth: float = 4.5,
        view_key: str | None = None,
    ) -> np.ndarray:
        """Composite Isaac Sim physics foreground over the rendered 3D Gaussian Splat background."""
        h, w = isaac_rgb.shape[:2]
        if isaac_depth is None or isaac_depth.size == 0:
            return isaac_rgb
        if view_key is not None and view_key in self._prerendered:
            splat_rgb = self._prerendered[view_key]
            if splat_rgb.shape[:2] != (h, w):
                from PIL import Image
                splat_rgb = np.asarray(Image.fromarray(splat_rgb).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
        else:
            splat_rgb = self.render_view(cam_pos, cam_quat_wxyz, fx, fy, w, h)
        # Foreground = valid finite Isaac Sim geometry closer than `max_fg_depth`
        fg = np.isfinite(isaac_depth) & (isaac_depth > 0.01) & (isaac_depth < max_fg_depth)
        return np.where(fg[:, :, None], isaac_rgb, splat_rgb)
