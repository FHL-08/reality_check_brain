"""Adapter for `itaim18/DANIEL` attention-free monocular depth + tabletop metric recovery.

Reference:
- Mizlish & Ben-Moshe, "Seeing to Drive on a Single Board: Attention-Free Depth for Onboard
  Robot Navigation" (arXiv:2611.32718, `https://github.com/itaim18/DANIEL`).
- Model: 24.5M-param attention-free ResNet-34 U-Net distilled from Depth Anything V2-Large
  (`itaimizlish/daniel-student-depth`, `student_v5_288x512.onnx` / Hailo-8L `.hef`).

Role in our UR12e multi-camera pipeline:
- The physical Robotiq Wrist Camera is monocular RGB-only (no hardware depth sensor).
- DANIEL outputs dense relative inverse-depth disparity (`disp`, near = high) at 288x512 using
  the exact centered aspect-preserving crop from `onboard/edge_depth.py`.
- Just as DANIEL's `avoid.py` recovers metric ground-obstacle range from known camera height,
  `DanielDepthEstimator.recover_metric_depth` fits the affine inverse-depth scale/shift
  `1 / z ≈ a * disp + b` on the calibrated green felt tabletop plane (`Z = table_plane_z`)
  computed via calibrated camera extrinsics / UR12e FK, turning DANIEL's relative disparity
  into metric depth (meters) for FoundationPose / ICP refinement!
- When hardware/simulated depth is already present, passes through cleanly with explicit
  telemetry (`backend_used`). Never silently fakes ONNX inference.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from brain.perception.calibration import CameraIntrinsics
from brain.types import PoseSE3


def daniel_crop_box(h: int, w: int, out_h: int = 288, out_w: int = 512) -> tuple[int, int, int, int]:
    """Largest centered box of DANIEL's input aspect inside an (h, w) frame -> (x, y, cw, ch).

    Matches `itaim18/DANIEL/onboard/edge_depth.py:crop_box` exactly (never squashes aspect ratio).
    """
    aspect = float(out_w) / float(out_h)
    if (float(w) / float(h)) < aspect:
        cw, ch = w, int(round(w / aspect))
    else:
        cw, ch = int(round(h * aspect)), h
    cw = max(1, min(w, cw))
    ch = max(1, min(h, ch))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def compute_table_plane_depth(
    intrinsics: CameraIntrinsics,
    T_world_cam: PoseSE3,
    table_plane_z: float = 0.0025,
) -> np.ndarray:
    """Compute exact ray-plane intersection optical-axis depth `z_plane(v, u)` to `Z = table_plane_z`."""
    h, w = intrinsics.height, intrinsics.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rx = (xs - intrinsics.cx) / intrinsics.fx
    ry = (ys - intrinsics.cy) / intrinsics.fy
    rz = np.ones_like(rx)

    R_wc = T_world_cam.rot_matrix()
    cam_z = float(T_world_cam.pos[2])
    # World Z component of ray direction: (R_wc @ [rx, ry, 1])_z
    dir_z = R_wc[2, 0] * rx + R_wc[2, 1] * ry + R_wc[2, 2] * rz
    # Solve cam_z + t * dir_z = table_plane_z  ->  t = (table_plane_z - cam_z) / dir_z (t == z_cam!)
    valid = np.abs(dir_z) > 1e-4
    t = np.where(valid, (table_plane_z - cam_z) / np.where(valid, dir_z, 1.0), np.nan)
    t = np.where((t > 0.02) & (t < 4.0), t, np.nan)
    return t.astype(np.float32)


def detect_green_felt_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment emerald green Texas Hold'em felt pixels for metric scale-shift grounding."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Emerald green felt: OpenCV H in [52, 92], S >= 55, V in [30, 210]
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (h >= 50) & (h <= 94) & (s >= 55) & (v >= 28) & (v <= 215)
    # Erode slightly to avoid object boundary bleed
    kernel = np.ones((5, 5), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def detect_tabletop_background_mask(rgb: np.ndarray) -> np.ndarray:
    """Color- & lighting-invariant dominant tabletop surface mask using Lab median distance.

    Works on ANY tabletop/mat color (green felt, plywood, white lab bench, dark grey, blue mat)
    by finding the dominant Lab chromaticity across the workspace and eroding away object edges.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    # Sample interior tabletop region to find dominant background color (median is robust to <45% clutter)
    roi = lab[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8].reshape(-1, 3)
    med_lab = np.median(roi, axis=0)
    dist = np.linalg.norm(lab - med_lab[None, None, :], axis=2)
    thresh = max(14.0, float(np.percentile(dist, 55)) * 1.35)
    mask = dist <= thresh
    kernel = np.ones((5, 5), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


@dataclass
class DanielConfig:
    onnx_path: str | None = None
    input_hw: tuple[int, int] = (288, 512)
    min_depth_m: float = 0.04
    max_depth_m: float = 2.50


class DanielDepthEstimator:
    """Production adapter for `itaim18/DANIEL` ONNX/PyTorch monocular relative depth + metric grounding."""

    def __init__(self, cfg: DanielConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DanielConfig()
        self.onnx_path = self.cfg.onnx_path or os.environ.get("DANIEL_ONNX_PATH")
        self._session: Any = None
        self._input_name: str | None = None
        self.backend_name: str = "monocular_table_prior"
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if not self.onnx_path or not Path(self.onnx_path).exists():
            return
        try:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            avail = set(ort.get_available_providers())
            use_prov = [pr for pr in providers if pr in avail] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.onnx_path), providers=use_prov)
            self._input_name = self._session.get_inputs()[0].name
            self.backend_name = "daniel_onnx"
        except Exception:
            self._session = None
            self.backend_name = "monocular_table_prior"

    @property
    def is_neural_loaded(self) -> bool:
        return self._session is not None

    def predict_relative_disparity(self, rgb: np.ndarray) -> tuple[np.ndarray, str]:
        """Run DANIEL ResNet-34 U-Net (288x512) -> dense relative disparity (H, W) float32.

        Returns `(disparity, backend_used)` where higher values indicate closer surfaces.
        """
        h, w = rgb.shape[:2]
        out_h, out_w = self.cfg.input_hw
        if self._session is not None and self._input_name is not None:
            x0, y0, cw, ch = daniel_crop_box(h, w, out_h, out_w)
            crop = rgb[y0 : y0 + ch, x0 : x0 + cw]
            inp = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            # ImageNet / Depth Anything normalization (NCHW)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]
            pred = np.asarray(self._session.run(None, {self._input_name: inp})[0], dtype=np.float32)
            pred = np.squeeze(pred)
            disp_crop = cv2.resize(pred, (cw, ch), interpolation=cv2.INTER_LINEAR)
            full_disp = np.full((h, w), float(np.nanmedian(disp_crop)), dtype=np.float32)
            full_disp[y0 : y0 + ch, x0 : x0 + cw] = disp_crop
            return full_disp, "daniel_onnx"

        # Deterministic non-neural fallback (explicitly reported in telemetry!)
        return np.ones((h, w), dtype=np.float32), "monocular_table_prior"

    def recover_metric_depth(
        self,
        rgb: np.ndarray,
        intrinsics: CameraIntrinsics,
        T_world_cam: PoseSE3,
        table_plane_z: float = 0.0025,
        sensor_depth_m: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Produce metric depth map (meters) using hardware/sim depth if present, else DANIEL + table plane."""
        if sensor_depth_m is not None:
            return np.asarray(sensor_depth_m, dtype=np.float32), {
                "backend_used": "sensor_depth",
                "scale_a": 1.0,
                "shift_b": 0.0,
            }

        z_plane = compute_table_plane_depth(intrinsics, T_world_cam, table_plane_z=table_plane_z)
        disp, backend = self.predict_relative_disparity(rgb)

        if backend == "daniel_onnx":
            bg_mask = detect_tabletop_background_mask(rgb)
            felt = bg_mask & np.isfinite(z_plane) & np.isfinite(disp)
            if int(np.sum(felt)) >= 64:
                # Robust affine fit: 1 / z_plane ≈ a * disp + b
                d_vals = disp[felt].astype(np.float64)
                inv_z = 1.0 / z_plane[felt].astype(np.float64)
                A = np.column_stack([d_vals, np.ones_like(d_vals)])
                sol, _, _, _ = np.linalg.lstsq(A, inv_z, rcond=None)
                a, b = float(sol[0]), float(sol[1])
                if a > 1e-6:
                    inv_z_pred = np.clip(a * disp.astype(np.float64) + b, 1.0 / self.cfg.max_depth_m, 1.0 / self.cfg.min_depth_m)
                    z_metric = (1.0 / inv_z_pred).astype(np.float32)
                    return z_metric, {
                        "backend_used": "daniel_onnx_metric",
                        "scale_a": a,
                        "shift_b": b,
                        "felt_anchor_pixels": int(np.sum(felt)),
                    }

        # Fallback: calibrated table-plane metric depth prior (transparently labeled!)
        z_clean = np.where(np.isfinite(z_plane), z_plane, self.cfg.max_depth_m).astype(np.float32)
        return z_clean, {
            "backend_used": "monocular_table_prior",
            "scale_a": 1.0,
            "shift_b": 0.0,
            "felt_anchor_pixels": int(np.sum(detect_tabletop_background_mask(rgb))),
        }


__all__ = [
    "DanielConfig",
    "DanielDepthEstimator",
    "daniel_crop_box",
    "compute_table_plane_depth",
    "detect_green_felt_mask",
    "detect_tabletop_background_mask",
]
