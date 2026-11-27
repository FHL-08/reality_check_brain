"""Photorealistic 3D interactive poker-table assets & clean felt mat grounded in `environment_images/`.

Every movable object on the table is a true 3D rigid-body asset (no baked-in photos of cards/chips):
- Clean green Texas Hold'em felt mat (2048x1280): emerald casino wool-felt weave + normal map +
  ONLY the white screen-printed PLAYER 1..5 boxes, community card slots, and TEXAS HOLD'EM text.
- 4 real 3D laminated ArUco marker cards (`DICT_4X4_50`, IDs 0..3) spawned on the mat corners.
- Photorealistic 3D playing cards (63.5 x 88.9 x 1.2 mm) with authentic multi-pip suit layouts,
  rank typography, and a detailed red lattice card-deck back.
- Photorealistic 3D casino poker chips (39.0 mm x 3.3 mm) with radial white/colored edge spots.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import trimesh

from sim.config import GENERATED_DIR


def _height_to_normal(height: np.ndarray, strength: float = 2.2) -> Image.Image:
    gx = np.gradient(height, axis=1) * strength
    gy = np.gradient(height, axis=0) * strength
    nx, ny, nz = -gx, -gy, np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def generate_clean_texas_holdem_mat(tex_dir: Path, seed: int = 42) -> tuple[Path, Path]:
    """Generate a clean 2048x1280 emerald-green wool-felt mat (ZERO baked-in cards, chips, or ArUco)."""
    rng = np.random.default_rng(seed)
    w, h = 2048, 1280

    # Emerald casino felt color matched directly to the clean felt in environment_images/
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 16.0
    base[:, :, 1] = 112.0
    base[:, :, 2] = 56.0

    # Multi-scale wool-felt fiber grain + subtle natural sheen variation
    fine = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    med = np.asarray(
        Image.fromarray(((rng.normal(0.5, 0.16, (h // 6, w // 6))).clip(0, 1) * 255).astype(np.uint8))
        .resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0 - 0.5
    coarse = np.asarray(
        Image.fromarray(((rng.normal(0.5, 0.12, (h // 32, w // 32))).clip(0, 1) * 255).astype(np.uint8))
        .resize((w, h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0 - 0.5

    albedo = base + fine[:, :, None] * 5.5 + med[:, :, None] * 11.0 + coarse[:, :, None] * 7.0
    img = Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    ink = (224, 232, 222)
    lw = 9

    # 5 community card slots in the centre (clean screen-printed felt outlines)
    slot_w, slot_h = 158, 220
    start_x = (w - 5 * slot_w) // 2
    comm_y = int(h * 0.44)
    for i in range(5):
        x0 = start_x + i * slot_w
        draw.rounded_rectangle([x0, comm_y, x0 + slot_w, comm_y + slot_h], radius=12, outline=ink, width=lw)

    # Player boxes along upper arc (PLAYER 1..5)
    font_sm = _load_font(26)
    font_lg = _load_font(44)
    player_boxes = [
        (260, 145, "PLAYER 5"),
        (590, 105, "PLAYER 4"),
        (920, 95, "PLAYER 3"),
        (1250, 105, "PLAYER 2"),
        (1580, 145, "PLAYER 1"),
    ]
    for px, py, label in player_boxes:
        draw.rounded_rectangle([px, py, px + 235, py + 170], radius=18, outline=ink, width=lw)
        draw.text((px + 54, py + 182), label, fill=ink, font=font_sm)

    # TEXAS HOLD'EM lettering below community slots
    draw.text((w // 2 - 195, comm_y + slot_h + 46), "TEXAS HOLD'EM", fill=ink, font=font_lg)

    # Slight Gaussian softening so screen-printed ink sits naturally inside the felt fibers
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    albedo_path = tex_dir / "texas_holdem_mat.png"
    normal_path = tex_dir / "texas_holdem_mat_n.png"
    img.save(albedo_path)

    height = np.clip(0.5 + fine * 0.20 + med * 0.25, 0.0, 1.0)
    _height_to_normal(height, strength=3.2).save(normal_path)
    return albedo_path, normal_path


def generate_aruco_textures(tex_dir: Path) -> list[Path]:
    """Generate 4 crisp real OpenCV DICT_4X4_50 ArUco marker card textures (white paper border)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    paths = []
    for marker_id in range(4):
        tag = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 384)
        canvas = np.full((512, 512, 3), 242, dtype=np.uint8)
        pad = (512 - 384) // 2
        canvas[pad : pad + 384, pad : pad + 384] = cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB)
        out = tex_dir / f"aruco_{marker_id}.png"
        Image.fromarray(canvas).save(out)
        paths.append(out)
    return paths


def _draw_suit_pip(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, suit: str, color: tuple[int, int, int]):
    """Draw a sharp vector playing-card suit pip (H, D, S, C)."""
    if suit == "D":
        pts = [(cx, cy - r * 1.15), (cx + r * 0.85, cy), (cx, cy + r * 1.15), (cx - r * 0.85, cy)]
        draw.polygon(pts, fill=color)
    elif suit == "H":
        rr = r * 0.56
        draw.ellipse([cx - rr * 1.85, cy - rr * 1.25, cx + rr * 0.05, cy + rr * 0.65], fill=color)
        draw.ellipse([cx - rr * 0.05, cy - rr * 1.25, cx + rr * 1.85, cy + rr * 0.65], fill=color)
        draw.polygon([(cx - rr * 1.78, cy - rr * 0.05), (cx + rr * 1.78, cy - rr * 0.05), (cx, cy + r * 1.18)], fill=color)
    elif suit == "S":
        rr = r * 0.54
        draw.polygon([(cx, cy - r * 1.18), (cx + rr * 1.75, cy + rr * 0.15), (cx - rr * 1.75, cy + rr * 0.15)], fill=color)
        draw.ellipse([cx - rr * 1.82, cy - rr * 0.55, cx + rr * 0.05, cy + rr * 1.25], fill=color)
        draw.ellipse([cx - rr * 0.05, cy - rr * 0.55, cx + rr * 1.82, cy + rr * 1.25], fill=color)
        draw.polygon([(cx, cy + rr * 0.2), (cx + rr * 0.75, cy + r * 1.15), (cx - rr * 0.75, cy + r * 1.15)], fill=color)
    elif suit == "C":
        rr = r * 0.50
        draw.ellipse([cx - rr, cy - rr * 2.1, cx + rr, cy - rr * 0.1], fill=color)
        draw.ellipse([cx - rr * 1.95, cy - rr * 0.75, cx + rr * 0.05, cy + rr * 1.25], fill=color)
        draw.ellipse([cx - rr * 0.05, cy - rr * 0.75, cx + rr * 1.95, cy + rr * 1.25], fill=color)
        draw.polygon([(cx, cy + rr * 0.1), (cx + rr * 0.7, cy + r * 1.15), (cx - rr * 0.7, cy + r * 1.15)], fill=color)


def generate_card_texture(tex_dir: Path, rank: str, suit: str, color: tuple[int, int, int]) -> Path:
    """Generate a photorealistic 512x716 playing card face texture with authentic pip layouts."""
    w, h = 512, 716
    img = Image.new("RGB", (w, h), (247, 246, 242))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([6, 6, w - 7, h - 7], radius=26, outline=(205, 204, 198), width=4)

    font_rank = _load_font(56)
    font_court = _load_font(128)

    # Top-left & bottom-right corner indices + small corner suit pips
    draw.text((28, 22), rank, fill=color, font=font_rank)
    _draw_suit_pip(draw, 50, 108, 22, suit, color)
    draw.text((w - 86, h - 88), rank, fill=color, font=font_rank)
    _draw_suit_pip(draw, w - 50, h - 108, 22, suit, color)

    cx, cy = w * 0.5, h * 0.5
    if rank in ("J", "Q", "K"):
        # Ornate court card frame
        draw.rounded_rectangle([108, 108, w - 108, h - 108], radius=14, fill=(242, 228, 184), outline=(185, 146, 46), width=8)
        draw.rectangle([126, 126, w - 126, h - 126], outline=color, width=4)
        draw.text((cx - 46, cy - 78), rank, fill=color, font=font_court)
        _draw_suit_pip(draw, cx, cy - 170, 38, suit, color)
        _draw_suit_pip(draw, cx, cy + 170, 38, suit, color)
    elif rank == "A":
        _draw_suit_pip(draw, cx, cy, 92, suit, color)
    elif rank == "2":
        for yy in (190, h - 190):
            _draw_suit_pip(draw, cx, yy, 46, suit, color)
    elif rank == "3":
        for yy in (175, cy, h - 175):
            _draw_suit_pip(draw, cx, yy, 44, suit, color)
    elif rank == "10":
        for xx in (170, w - 170):
            for yy in (165, 295, h - 295, h - 165):
                _draw_suit_pip(draw, xx, yy, 38, suit, color)
        _draw_suit_pip(draw, cx, 230, 38, suit, color)
        _draw_suit_pip(draw, cx, h - 230, 38, suit, color)
    else:
        for xx in (175, w - 175):
            for yy in (185, h - 185):
                _draw_suit_pip(draw, xx, yy, 42, suit, color)
        _draw_suit_pip(draw, cx, cy, 42, suit, color)

    out = tex_dir / f"card_{rank}_{suit}.png"
    img.save(out)
    return out


def generate_deck_back_texture(tex_dir: Path) -> Path:
    """Generate a classic red diamond-lattice playing card back texture."""
    w, h = 512, 716
    img = Image.new("RGB", (w, h), (246, 245, 242))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([24, 24, w - 24, h - 24], radius=16, fill=(182, 22, 28), outline=(145, 16, 20), width=6)
    draw.rectangle([42, 42, w - 42, h - 42], outline=(242, 234, 228), width=4)
    # Fine diamond cross-hatch lattice
    step = 24
    for d in range(-h, w + h, step):
        draw.line([(d, 46), (d + h, h - 46)], fill=(230, 195, 195), width=2)
        draw.line([(d, h - 46), (d + h, 46)], fill=(230, 195, 195), width=2)
    # Re-mask border cleanly
    draw.rectangle([0, 0, w, 40], fill=(246, 245, 242))
    draw.rectangle([0, h - 40, w, h], fill=(246, 245, 242))
    draw.rectangle([0, 0, 40, h], fill=(246, 245, 242))
    draw.rectangle([w - 40, 0, w, h], fill=(246, 245, 242))
    draw.rounded_rectangle([24, 24, w - 24, h - 24], radius=16, outline=(182, 22, 28), width=12)
    out = tex_dir / "card_deck_back.png"
    img.save(out)
    return out


def generate_chip_texture(tex_dir: Path, name: str, base_rgb: tuple[int, int, int], spot_rgb: tuple[int, int, int]) -> Path:
    """Generate a 512x512 casino poker chip top-face texture with radial edge spots and recessed ring."""
    n = 512
    img = Image.new("RGB", (n, n), base_rgb)
    draw = ImageDraw.Draw(img)
    cx, cy = n // 2, n // 2
    # 6 classic casino edge stripes around the perimeter
    for k in range(6):
        ang = k * math.pi / 3.0
        x0 = cx + math.cos(ang) * 185
        y0 = cy + math.sin(ang) * 185
        x1 = cx + math.cos(ang) * 255
        y1 = cy + math.sin(ang) * 255
        draw.line([(x0, y0), (x1, y1)], fill=spot_rgb, width=32)
    # Recessed inner ring + subtle dice/suit dots
    draw.ellipse([78, 78, n - 78, n - 78], fill=base_rgb, outline=spot_rgb, width=6)
    draw.ellipse([118, 118, n - 118, n - 118], outline=spot_rgb, width=3)
    for k in range(12):
        ang = k * math.pi / 6.0
        dx = cx + math.cos(ang) * 145
        dy = cy + math.sin(ang) * 145
        draw.ellipse([dx - 7, dy - 7, dx + 7, dy + 7], fill=spot_rgb)
    out = tex_dir / f"{name}.png"
    img.save(out)
    return out


def build_all_poker_props(out_dir: Path | None = None) -> dict:
    """Generate clean felt mat, 3D ArUco marker cards, photorealistic cards, deck, and casino chips."""
    base_dir = out_dir or GENERATED_DIR
    prop_dir = base_dir / "poker"
    tex_dir = base_dir / "textures"
    prop_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    mat_albedo, mat_normal = generate_clean_texas_holdem_mat(tex_dir)
    aruco_textures = [str(p) for p in generate_aruco_textures(tex_dir)]
    deck_tex = generate_deck_back_texture(tex_dir)

    chip_textures = {
        "chip_red": str(generate_chip_texture(tex_dir, "chip_red", (168, 28, 34), (242, 240, 236))),
        "chip_blue": str(generate_chip_texture(tex_dir, "chip_blue", (28, 52, 138), (242, 240, 236))),
        "chip_white": str(generate_chip_texture(tex_dir, "chip_white", (236, 235, 230), (32, 62, 148))),
    }

    # Poker chip mesh: 39.0 mm diameter x 3.3 mm thick
    chip_mesh = trimesh.creation.cylinder(radius=0.0195, height=0.0033, sections=36)
    chip_mesh.apply_translation([0.0, 0.0, 0.00165])
    chip_path = prop_dir / "poker_chip.obj"
    chip_mesh.export(chip_path)

    # Playing card mesh: 63.5 x 88.9 x 1.2 mm
    card_mesh = trimesh.creation.box(extents=[0.0635, 0.0889, 0.0012])
    card_mesh.apply_translation([0.0, 0.0, 0.0006])
    card_path = prop_dir / "playing_card.obj"
    card_mesh.export(card_path)

    # 3D laminated ArUco marker paper square: 72 x 72 x 1.2 mm
    aruco_mesh = trimesh.creation.box(extents=[0.072, 0.072, 0.0012])
    aruco_mesh.apply_translation([0.0, 0.0, 0.0006])
    aruco_path = prop_dir / "aruco_card.obj"
    aruco_mesh.export(aruco_path)

    # Full deck mesh: 63.5 x 88.9 x 18.0 mm
    deck_mesh = trimesh.creation.box(extents=[0.0635, 0.0889, 0.0180])
    deck_mesh.apply_translation([0.0, 0.0, 0.0090])
    deck_path = prop_dir / "card_deck.obj"
    deck_mesh.export(deck_path)

    # Authentic card face set matching environment_images/
    card_defs = [
        ("10", "H", (192, 26, 32)),
        ("2", "S", (22, 22, 26)),
        ("3", "D", (192, 26, 32)),
        ("Q", "C", (22, 22, 26)),
        ("K", "H", (192, 26, 32)),
        ("J", "D", (192, 26, 32)),
        ("A", "S", (22, 22, 26)),
        ("5", "C", (22, 22, 26)),
    ]
    card_textures = [str(generate_card_texture(tex_dir, r, s, c)) for r, s, c in card_defs]

    manifest = {
        "mat_albedo": str(mat_albedo),
        "mat_normal": str(mat_normal),
        "chip_mesh": str(chip_path),
        "card_mesh": str(card_path),
        "aruco_mesh": str(aruco_path),
        "deck_mesh": str(deck_path),
        "deck_texture": str(deck_tex),
        "chip_textures": chip_textures,
        "aruco_textures": aruco_textures,
        "card_textures": card_textures,
    }
    (prop_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    info = build_all_poker_props()
    print(f"Generated clean mat, {len(info['aruco_textures'])} 3D ArUco cards, {len(info['card_textures'])} playing cards, and 3 casino chips")
