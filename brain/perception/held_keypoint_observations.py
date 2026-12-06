"""Part, fixture and surface evidence from one frozen DINOv3 backbone with light trainable heads.

One network replaces the ConvNeXt keypoint detector. From a 640x360 RGB exposure it returns, on the
stride-4 grid:

  heat     29 sigmoid maps: 13 catalogue part centres (class and existence) and 16 fixture keypoints
  reg       8 maps: sub-cell offset (2), bolt head/tip relative to the cell in grid units / 16 (4),
            nut flat angle (cos, sin) of 6 * (yaw - camera yaw) (2)
  surface   6 softmax maps over SURFACES, temperature-calibrated on validation scenes

Pixel convention: OpenCV pixel centres at integer coordinates, the Exposure convention. Labels are
projected with that K and output cell k is centred at pixel 4k + 1.5, so a decoded location is
4 * (k + offset) + 1.5 with no further conversion. The backbone sees the image upsampled by
`scale` and padded at the bottom to a multiple of the patch size; the stride-4 stem sees the
original pixels. Neither padding row nor upsampling moves a cell centre.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

PARTS = (
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m12",
    "nut_m16",
    "nut_m20",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m12",
    "washer_m16",
    "washer_m20",
    "washer_m33",
)
FIXTURE = slice(len(PARTS), len(PARTS) + 16)  # heat channels of the fixture_points() keypoints
N_HEAT = FIXTURE.stop
OFFSET, ENDPOINTS, YAW6 = slice(0, 2), slice(2, 6), slice(6, 8)
N_REG = 8
SURFACES = ("table", "part", "fixture", "robot", "hand", "other")  # hand: human hands and arms, gloved or not
STRIDE = 4
HEIGHT, WIDTH = 360, 640
PADDED = 368  # rows: a multiple of 16 (backbone patches) and of 4 (output cells)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fixture_points(spec):
    block, tray = spec["block"], spec["tray"]
    x, y = block["x"], block["y"]
    z = block["top_z"]
    w, h = np.array(spec["footprint"]) / 2
    return (
        np.array(
            [
                (x[0], y[0], z),
                (x[1], y[0], z),
                (x[1], y[1], z),
                (x[0], y[1], z),
                (-w, -h, 0),
                (w, -h, 0),
                (w, h, 0),
                (-w, h, 0),
                (-w, -h, tray["wall_top_z"]),
                (-w, h, tray["wall_top_z"]),
                *((*p["xy"], z) for p in spec["bores"] + spec["hex_pockets"]),
            ]
        )
        / 1000
    )


def heatmap_pixels(x, y, offsets):
    """Stride-4 cell index plus regressed offset, in OpenCV pixels: cell k is centred at 4k + 1.5."""
    return STRIDE * (np.stack([x, y], axis=-1) + offsets) + (STRIDE - 1) / 2


def pixel_cells(uv):
    """Inverse of heatmap_pixels: continuous cell coordinates of OpenCV pixels."""
    return (np.asarray(uv, dtype=float) - (STRIDE - 1) / 2) / STRIDE


def conv(a, b, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)
    )


class Heads(nn.Module):
    """Light trainable decoder: projected multi-layer patch tokens fused with a stride-4 pixel stem."""

    def __init__(self, embed_dim, n_layers=4, width=128):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(embed_dim, width, 1) for _ in range(n_layers))
        self.fuse = nn.Sequential(conv(n_layers * width, 192, 1), conv(192, 192))
        # pixel_unshuffle(4) puts every original pixel of a cell in its channels: cell k is centred
        # at pixel 4k + 1.5 exactly, matching the label convention.
        self.stem = nn.Sequential(conv(3 * STRIDE * STRIDE, 64, 1), conv(64, 64), conv(64, 64))
        self.neck = nn.Sequential(conv(192 + 64, width), conv(width, width))
        self.heat = nn.Sequential(conv(width, 64), nn.Conv2d(64, N_HEAT, 1))
        self.reg = nn.Sequential(conv(width, 64), nn.Conv2d(64, N_REG, 1))
        self.surface = nn.Sequential(conv(width, 64), nn.Conv2d(64, len(SURFACES), 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)  # rare positives: start near p = 0.01

    def forward(self, tokens, image):
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, tokens, strict=True)], dim=1))
        s = self.stem(F.pixel_unshuffle(image, STRIDE))
        f = F.interpolate(f, size=s.shape[2:], mode="bilinear", align_corners=False)
        n = self.neck(torch.cat([f, s], dim=1))
        return self.heat(n), self.reg(n), self.surface(n)


def layer_indices(n_blocks):
    """Outputs of every quarter of the blocks, e.g. 3, 6, 9, 12 for a 12-block ViT."""
    return [n_blocks * k // 4 for k in range(1, 5)]


def exposure_usability(rgb):
    """Continuous pixel usability from measured clipping, in [0, 1].

    Exact black and exact white carry no scene information; near-clipped pixels carry progressively
    more. This is a measurement-quality weight, not a brightness gate: ordinary dark skin remains
    usable, while a zero-valued exposure contributes none.
    """
    y = np.asarray(rgb, dtype=np.float32).mean(-1)
    dark = -np.expm1(-y / 4.0)
    bright = -np.expm1(-(255.0 - y) / 4.0)
    return dark * bright


def normalise(rgb):
    """uint8 (B, H, W, 3) tensor to the normalised, bottom-padded (B, 3, 368, 640) input."""
    x = rgb.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return F.pad((x - mean) / std, (0, 0, 0, PADDED - x.shape[2]))


def backbone_tokens(backbone, image, scale):
    """Normed patch tokens of the four quarter layers as (B, C, h, w) maps of the upsampled image.

    Padding is applied before upsampling, so the scaled image is exactly scale x 368 rows."""
    x = (
        F.interpolate(image, scale_factor=scale, mode="bilinear", align_corners=False)
        if scale != 1
        else image
    )
    out = backbone(pixel_values=x, output_hidden_states=True)
    cfg = backbone.config
    skip = 1 + cfg.num_register_tokens
    h, w = x.shape[2] // cfg.patch_size, x.shape[3] // cfg.patch_size
    return [
        backbone.norm(out.hidden_states[i])[:, skip:].transpose(1, 2).reshape(len(x), -1, h, w)
        for i in layer_indices(cfg.num_hidden_layers)
    ]


@dataclass
class HeadMaps:
    heat: np.ndarray  # (29, 90, 160) probabilities
    reg: np.ndarray  # (8, 90, 160)
    surface: np.ndarray  # (6, 90, 160) calibrated class probabilities


class Keypoints:
    """Runtime network. `root` holds heads.json, heads.safetensors and the backbone snapshot."""

    def __init__(self, root: Path, device: str | None = None):
        from transformers import AutoModel

        root = Path(root)
        self.cfg = json.loads((root / "heads.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = AutoModel.from_pretrained(root / self.cfg["backbone_dir"]).to(self.device).eval()
        self.heads = Heads(self.backbone.config.hidden_size, width=self.cfg["width"]).to(self.device).eval()
        self.heads.load_state_dict(load_file(str(root / "heads.safetensors")), strict=True)
        self.temperature = float(self.cfg["surface_temperature"])

    @torch.inference_mode()
    def maps(self, rgb) -> HeadMaps:
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected 640x360 RGB")
        x = normalise(torch.as_tensor(rgb.copy(), device=self.device)[None])
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            heat, reg, surface = self.heads(backbone_tokens(self.backbone, x, self.cfg["scale"]), x)
        rows = HEIGHT // STRIDE
        return HeadMaps(
            heat[0, :, :rows].float().sigmoid().cpu().numpy(),
            reg[0, :, :rows].float().cpu().numpy(),
            (surface[0, :, :rows].float() / self.temperature).softmax(0).cpu().numpy(),
        )

    @staticmethod
    def decode(maps: HeadMaps):
        """Location and height of each heat channel's global maximum, in OpenCV pixels."""
        scores = maps.heat
        y, x = np.unravel_index(scores.reshape(len(scores), -1).argmax(axis=1), scores.shape[1:])
        uv = heatmap_pixels(x, y, maps.reg[OFFSET, y, x].T)
        return uv, scores[np.arange(len(scores)), y, x]
