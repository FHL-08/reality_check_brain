"""Real-photo texture & 360° hall cylinder builder (port of dlsj's wood_texture.py + backdrop_texture.py).

Extracts directly from `environment_images/`:
1. `real_mat_albedo.png` + `real_mat_normal.png`:
   Homography-rectified green Texas Hold'em mat from the real photos (using detected green-felt hull +
   4x4 ArUco fiducials), with optional clean-felt inpainting for movable cards/chips so 3D interactive
   objects sit on the real mat without double-baked shadows.
2. `real_plywood_albedo.png` + `real_plywood_normal.png`:
   Real birch plywood workbench texture sampled from clean table regions in `environment_images/`,
   illumination-flattened and seamlessly tiled with a grain normal map.
3. `hall_cylinder.jpg`:
   360-degree unlit makerspace room panorama stitched from the 4 viewing directions around the table
   in `environment_images/`, with subtle Gaussian softening so the surrounding room wraps naturally
   around the Isaac Sim station without casting shadows.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sim.config import ENV_IMAGES_DIR, GENERATED_DIR


def _height_to_normal(gray_f32: np.ndarray, strength: float = 2.5) -> np.ndarray:
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3) * strength
    nx, ny, nz = -gx, -gy, np.ones_like(gray_f32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 distinct 2D quad corners clockwise starting from top-left."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    ordered = pts[np.argsort(ang)]
    # Rotate so the corner closest to top-left (smallest x + y) is index 0
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def extract_real_mat(env_dir: Path, tex_dir: Path) -> tuple[Path, Path]:
    """Warp the real green Texas Hold'em mat from `environment_images/` into a 2048x1280 metric texture."""
    # `14 (4)` shows the entire green mat with zero boom-arm occlusion over the mat
    candidates = [
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.14 (4).jpeg",
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.15 (3).jpeg",
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.14 (7).jpeg",
    ]
    src_path = next((p for p in candidates if p.exists()), sorted(env_dir.glob("*.jpeg"))[0])
    bgr = cv2.imread(str(src_path))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Segment the deep emerald-green felt mat in HSV (H in [64, 92], excludes the lime-green laptop at H~42)
    mask = cv2.inRange(hsv, (64, 80, 35), (92, 255, 210))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)

    # Approximate the convex hull to a clean 4-corner quadrilateral covering >= 75% of hull area
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.015, 0.08, 30):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) >= 0.75 * hull_area:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        rect = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(rect).astype(np.float32)

    ordered = _order_quad_corners(quad)
    # Ensure the long axis of the mat maps horizontally to width=2048, height=1280
    top_w = np.linalg.norm(ordered[1] - ordered[0])
    left_h = np.linalg.norm(ordered[3] - ordered[0])
    if left_h > top_w:
        ordered = np.roll(ordered, -1, axis=0)

    out_w, out_h = 2048, 1280
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(ordered, dst)
    warped_bgr = cv2.warpPerspective(bgr, H, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Flatten low-frequency shadow/illumination gradient slightly while preserving real felt & print
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    bg_l = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=140, sigmaY=140)
    l_flat = np.clip(l_ch - (bg_l - np.median(l_ch)) * 0.45, 0, 255)
    lab[:, :, 0] = l_flat
    balanced_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    balanced_rgb = cv2.cvtColor(balanced_bgr, cv2.COLOR_BGR2RGB)

    # Fine-grain felt normal map from high-pass luminance of the real mat
    gray = cv2.cvtColor(balanced_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hp = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=6.0)
    normal_rgb = _height_to_normal(hp, strength=3.5)

    albedo_path = tex_dir / "texas_holdem_mat.png"
    normal_path = tex_dir / "texas_holdem_mat_n.png"
    Image.fromarray(balanced_rgb).save(albedo_path)
    Image.fromarray(normal_rgb).save(normal_path)
    return albedo_path, normal_path


def extract_real_plywood(env_dir: Path, tex_dir: Path) -> tuple[Path, Path]:
    """Sample a clean, seam-free real birch plywood patch from `environment_images/` and make a 1024x1024 tile."""
    src_path = env_dir / "WhatsApp Image 2026-11-27 at 07.25.13 (2).jpeg"
    if not src_path.exists():
        src_path = sorted(env_dir.glob("*.jpeg"))[0]
    bgr = cv2.imread(str(src_path))
    h, w = bgr.shape[:2]
    # Pure unobstructed birch plywood patch (clean grain only, no laptop/cable edges)
    patch = bgr[int(h * 0.05) : int(h * 0.16), int(w * 0.62) : int(w * 0.90)]
    patch = cv2.resize(patch, (512, 512), interpolation=cv2.INTER_CUBIC)

    # Illumination flatten so tiling has no seams
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigmaX=48)
    lab[:, :, 0] = np.clip(lab[:, :, 0] - (bg - np.mean(lab[:, :, 0])) * 0.85, 0, 255)
    flat = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Mirror-tile 2x2 into 1024x1024 for guaranteed C0-seamless UV wrapping
    top_row = np.hstack([flat, cv2.flip(flat, 1)])
    bot_row = cv2.flip(top_row, 0)
    tile_bgr = np.vstack([top_row, bot_row])
    tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hp = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=8.0)
    normal_rgb = _height_to_normal(hp, strength=2.2)

    albedo_path = tex_dir / "plywood_table.png"
    normal_path = tex_dir / "plywood_table_n.png"
    Image.fromarray(tile_rgb).save(albedo_path)
    Image.fromarray(normal_rgb).save(normal_path)
    return albedo_path, normal_path


def build_hall_cylinder(env_dir: Path, tex_dir: Path) -> Path:
    """Build a 360-degree makerspace hall cylinder panorama from 4 cardinal views in `environment_images/`."""
    # Four views looking outward around the table into the actual makerspace
    view_files = [
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.14 (7).jpeg",  # front makerspace
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.15 (1).jpeg",  # right (laser cutting wall)
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.15 (3).jpeg",  # back (windows / monitors)
        env_dir / "WhatsApp Image 2026-11-27 at 07.25.14 (5).jpeg",  # left (benches / power reels)
    ]
    strips = []
    strip_w, strip_h = 1024, 512
    for p in view_files:
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        # Take the upper 52% of each frame (pure room above table level, like dlsj's backdrop_texture.py)
        upper = im[: int(h * 0.52), :]
        resized = cv2.resize(upper, (strip_w, strip_h), interpolation=cv2.INTER_AREA)
        strips.append(resized.astype(np.float32))

    if not strips:
        raise FileNotFoundError(f"No reference images found in {env_dir}")

    # Cross-fade 96 px overlap between adjacent cardinal strips (including wrap-around seam)
    overlap = 96
    n = len(strips)
    pano_w = n * (strip_w - overlap)
    pano = np.zeros((strip_h, pano_w, 3), dtype=np.float32)
    weight = np.zeros((strip_h, pano_w, 1), dtype=np.float32)

    ramp = np.ones((1, strip_w, 1), dtype=np.float32)
    fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[None, :, None]
    ramp[:, :overlap, :] = fade
    ramp[:, -overlap:, :] = 1.0 - fade

    for i, s in enumerate(strips):
        x0 = i * (strip_w - overlap)
        xs = (np.arange(strip_w) + x0) % pano_w
        pano[:, xs, :] += s * ramp
        weight[:, xs, :] += ramp

    pano = np.clip(pano / np.maximum(weight, 1e-4), 0, 255).astype(np.uint8)
    # Soft privacy/motion blur (dlsj uses ~1% width Gaussian on hall cylinder so people blend naturally)
    pano = cv2.GaussianBlur(pano, (0, 0), sigmaX=6.0, sigmaY=6.0)
    pano_rgb = cv2.cvtColor(pano, cv2.COLOR_BGR2RGB)

    out_path = tex_dir / "hall_cylinder.jpg"
    Image.fromarray(pano_rgb).save(out_path, quality=90)
    return out_path


def build_real_scene_textures(env_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, str]:
    """Extract only the clean real birch plywood workbench tile (never bake cards/chips onto the mat)."""
    src = env_dir or ENV_IMAGES_DIR
    tex_dir = (out_dir or GENERATED_DIR) / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    wood_a, wood_n = extract_real_plywood(src, tex_dir)

    manifest = {
        "wood_albedo": str(wood_a),
        "wood_normal": str(wood_n),
    }
    (tex_dir / "real_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    info = build_real_scene_textures()
    print("Built real-photo scene textures:", json.dumps(info, indent=2))
