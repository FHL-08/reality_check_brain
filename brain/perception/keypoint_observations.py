"""Original ConvNeXt keypoint checkpoint architecture and rectified-pixel decoder.

Channel order, 640x384 bottom-padding and stride four are checkpoint conventions.
No domain classifier, mode switch, or alternative detector is involved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import timm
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
    """Stride-4 cell index plus regressed offset, in OpenCV pixels (centres at integer coordinates).

    The checkpoint was trained on labels projected with the principal point at (W/2, H/2), i.e.
    pixel-edge coordinates, with cell k centred at 4*(k+0.5). Subtracting half a pixel converts
    every output to the Exposure convention. A retrained network should instead label u = cx + f*x/z
    with OpenCV cx = (W-1)/2 and decode cell k at 4*k + 1.5; this conversion then disappears.
    """
    return 4 * (np.stack([x, y], axis=-1) + offsets + 0.5) - 0.5


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Keypoints(nn.Module):
    def __init__(self, root: Path):
        super().__init__()
        cfg = json.loads((root / "astro_keypoint_detector.json").read_text())
        self.enc = timm.create_model(
            cfg["backbone"], features_only=True, out_indices=(0, 1, 2, 3), pretrained=False
        )
        if self.enc.feature_info.reduction() != [4, 8, 16, 32]:
            raise ValueError("checkpoint requires stride 4/8/16/32 features")
        w = cfg["width"]
        self.lat = nn.ModuleList(nn.Conv2d(c, w, 1) for c in self.enc.feature_info.channels())
        self.smooth = nn.ModuleList(block(w, w) for _ in self.lat)
        self.fuse = nn.Sequential(block(4 * w + 2, w), block(w, w))
        self.hm = nn.Sequential(block(w, 64), nn.Conv2d(64, 31, 1))
        self.reg = nn.Sequential(block(w, 64), nn.Conv2d(64, 15, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.load_state_dict(load_file(str(root / "astro_keypoint_detector.safetensors")), strict=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.eval()

    @torch.inference_mode()
    def maps_batch(self, rgbs):
        rgbs = list(rgbs)
        if not rgbs or any(rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8 for rgb in rgbs):
            raise ValueError("checkpoint expects 640x360 RGB")
        x = torch.as_tensor(np.stack(rgbs), device=self.mean.device).permute(0, 3, 1, 2).float() / 255
        feats = self.enc((F.pad(x, (0, 0, 0, 24)) - self.mean) / self.std)
        lat = [layer(f) for layer, f in zip(self.lat, feats, strict=True)]
        for i in range(2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[2:], mode="nearest")
        H, W = lat[0].shape[2:]
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij",
        )
        p = [
            F.interpolate(layer(t), size=(H, W), mode="bilinear", align_corners=False)
            for layer, t in zip(self.smooth, lat, strict=True)
        ]
        batch = x.shape[0]
        xy = torch.cat((xs[None, None], ys[None, None]), dim=1).expand(batch, -1, -1, -1)
        fused = self.fuse(torch.cat(p + [xy], dim=1))
        scores = self.hm(fused)[:, :, :90].sigmoid().cpu().numpy()
        offsets = self.reg(fused)[:, :, :90].cpu().numpy()
        return [(scores[i], offsets[i]) for i in range(batch)]

    @torch.inference_mode()
    def maps(self, rgb):
        return self.maps_batch([rgb])[0]

    @staticmethod
    def decode(scores, offsets):
        y, x = np.unravel_index(scores.reshape(len(scores), -1).argmax(axis=1), scores.shape[1:])
        uv = heatmap_pixels(x, y, offsets[:2, y, x].T)
        prob = scores[np.arange(len(scores)), y, x]
        return uv, prob

    def forward(self, rgb):
        uv, prob = self.decode(*self.maps(rgb))
        winner = int(prob[: len(PARTS)].argmax())
        return uv[15:], prob[15:], (PARTS[winner], uv[winner], float(prob[winner]))
