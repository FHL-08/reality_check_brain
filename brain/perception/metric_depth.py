"""Monocular optical-axis depth from ByteDance DA3METRIC-LARGE (Apache-2.0)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = "depth-anything/DA3METRIC-LARGE"
REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"


class MetricDepth:
    """Use the official net and pixel preprocessing without importing the 3D exporters."""

    def __init__(self, weights: Path, device: str = "cuda"):
        import torch
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.processor = InputProcessor()
        self.model = create_object(load_config(MODEL_REGISTRY["da3metric-large"]))
        state = load_file(str(weights))
        self.model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        self.model.eval().to(self.device)

    def predict(self, rgb: np.ndarray, K: np.ndarray) -> np.ndarray:
        import torch

        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected rectified uint8 RGB")
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsics")
        images, _, intr = self.processor([rgb], intrinsics=K[None], process_res_method="upper_bound_resize")
        # The upstream README's focal / 300 uses the network's pixel grid.
        focal_px = float((intr[0, 0, 0] + intr[0, 1, 1]) / 2)
        with torch.inference_mode():
            output = self.model(images[None].to(self.device)).depth[0, 0]
            z = output.float().cpu().numpy() * (focal_px / 300)
        if z.ndim != 2 or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError("DA3 returned invalid depth")
        return cv2.resize(z, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def plane_depth(K, T, plane, table_size, table_xy, table_yaw, shape=(360, 640)):
    """Optical-axis depth of the calibrated support plane where pixel rays meet it inside the
    surveyed table footprint; NaN elsewhere. Plane: z = a x + b y + h in world coordinates."""
    v, u = np.indices(shape, dtype=float)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T  # camera frame, z = 1
    world = rays @ T[:3, :3].T
    a, b, h = plane
    normal = np.array([-a, -b, 1.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (h - T[:3, 3] @ normal) / (world @ normal)
    hit = T[:3, 3] + s[..., None] * world
    axes = np.array([[np.cos(table_yaw), np.sin(table_yaw)], [-np.sin(table_yaw), np.cos(table_yaw)]])
    local = (hit[..., :2] - table_xy) @ axes.T
    inside = (s > 0) & np.all(np.abs(local) <= np.asarray(table_size) / 2, axis=-1)
    return np.where(inside, s, np.nan)  # rays have unit z, so s is the optical-axis depth


def align_depth(predicted, known, mask):
    """Per-frame affine scale and shift of predicted depth onto known depth, robust to the parts and
    clutter that stand on the anchors. Cauchy loss at the residual scale estimated from the data
    (normalised median absolute deviation of a least-squares start); no fixed tolerance.

    Returns the aligned depth and its relative noise (MAD of relative anchor residuals), or None when
    the best affine map reverses depth order: then the frame carries no depth evidence at all."""
    from scipy.optimize import least_squares

    x, y = predicted[mask].astype(float), known[mask].astype(float)
    if len(x) < 3:
        raise ValueError("too few depth anchors to align the frame")
    start = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    scale = 1.4826 * np.median(np.abs(y - np.c_[x, np.ones_like(x)] @ start))
    fit = least_squares(lambda p: p[0] * x + p[1] - y, start, loss="cauchy", f_scale=max(scale, 1e-9))
    a, b = fit.x
    if a <= 0:
        return None, float("inf"), dict(scale=float(a), shift=float(b), anchors=int(len(x)))
    aligned = a * predicted + b
    relative = (aligned[mask] - y) / y
    noise = 1.4826 * np.median(np.abs(relative - np.median(relative)))
    return aligned, float(noise), dict(scale=float(a), shift=float(b), anchors=int(len(x)))
