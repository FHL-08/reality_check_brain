"""Physical camera ISP post-processing (inspired by dlsj/sim/twin/sensors/pipeline.py).

Turns clean Isaac Sim RTX renders into realistic camera frames for:
- `overhead`: boom-mounted RGB-D camera (subtle sharpening, mild contrast/saturation, light noise)
- `wrist`: Robotiq Wrist Camera (slight wide-angle vignetting, warmer close-range exposure, mild noise)
- `hero`: clean showcase camera (light tone polish only)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_VIG_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


@dataclass(frozen=True)
class CameraISPProfile:
    exposure_gain: float = 1.0
    vignette_strength: float = 0.08
    black_level: float = 0.03
    gamma: float = 0.95
    saturation: float = 1.10
    noise_sigma_dn: float = 2.2
    sharpen_amount: float = 0.35
    sharpen_sigma: float = 1.0


PROFILES: dict[str, CameraISPProfile] = {
    "overhead": CameraISPProfile(
        exposure_gain=1.02, vignette_strength=0.07, black_level=0.04,
        gamma=0.94, saturation=1.12, noise_sigma_dn=2.4, sharpen_amount=0.45,
    ),
    "wrist": CameraISPProfile(
        exposure_gain=1.06, vignette_strength=0.14, black_level=0.03,
        gamma=0.96, saturation=1.08, noise_sigma_dn=3.0, sharpen_amount=0.30,
    ),
    "hero": CameraISPProfile(
        exposure_gain=1.0, vignette_strength=0.04, black_level=0.02,
        gamma=0.97, saturation=1.06, noise_sigma_dn=0.8, sharpen_amount=0.20,
    ),
}


def apply_isp(img_uint8: np.ndarray, camera_name: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply physical camera ISP stages to an RGB uint8 (H, W, 3) frame."""
    prof = PROFILES.get(camera_name, PROFILES["hero"])
    x = img_uint8.astype(np.float32) / 255.0

    # 1. Exposure gain + cached radial vignetting
    h, w = x.shape[:2]
    if prof.vignette_strength > 0.0:
        key = (h, w, prof.vignette_strength)
        vig = _VIG_CACHE.get(key)
        if vig is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            ny = (yy - h * 0.5) / (h * 0.5)
            nx = (xx - w * 0.5) / (w * 0.5)
            r2 = (nx * nx + ny * ny) * 0.5
            vig = np.clip(1.0 - prof.vignette_strength * r2, 0.5, 1.0)[:, :, None]
            _VIG_CACHE[key] = vig
        x = x * (prof.exposure_gain * vig)
    else:
        x = x * prof.exposure_gain

    # 2. Black level & contrast gamma
    x = np.clip((x - prof.black_level) / max(1.0 - prof.black_level, 1e-4), 0.0, 1.0)
    x = np.power(x, prof.gamma)

    # 3. Saturation about Rec.709 luma
    if abs(prof.saturation - 1.0) > 1e-3:
        luma = (0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2])[:, :, None]
        x = np.clip(luma + prof.saturation * (x - luma), 0.0, 1.0)

    # 4. Fast OpenCV SIMD unsharp mask (~10x faster than scipy.ndimage.gaussian_filter)
    if prof.sharpen_amount > 0.0:
        blurred = cv2.GaussianBlur(x, (0, 0), sigmaX=prof.sharpen_sigma, sigmaY=prof.sharpen_sigma)
        x = np.clip(x + prof.sharpen_amount * (x - blurred), 0.0, 1.0)

    # 5. Signal-dependent sensor noise
    if prof.noise_sigma_dn > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        sigma = (prof.noise_sigma_dn / 255.0) * np.sqrt(0.35 + 0.65 * x)
        x = np.clip(x + gen.normal(0.0, 1.0, x.shape).astype(np.float32) * sigma, 0.0, 1.0)

    return (x * 255.0 + 0.5).astype(np.uint8)
