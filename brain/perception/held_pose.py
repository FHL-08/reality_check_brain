"""Frozen-DINOv3 held-part pose prior.

The network observes the fixed wrist crop, the measured jaw opening and the known part family.
It predicts a canonical object orientation plus discrete bolt-direction / nut-flip bits. Canonicalisation
keeps regression unimodal; symmetry-aware losses keep physically equivalent hex spins equivalent.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation
from torch import nn

from brain.perception.held_keypoint_observations import MEAN, STD

CROP_XYWH = (192, 40, 256, 320)  # x, y, width, height in the 640x360 wrist image
TRANS_MEAN = np.array([0.0, 0.0, 0.134], dtype=np.float32)
TRANS_SCALE = np.array([0.020, 0.010, 0.012], dtype=np.float32)
OUT_DIM = 6 + 3 + 2 + 2 + 6
BACKBONE_SCALE = 1.5  # legacy default; trained checkpoints record their own scale


def conv(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)
    )


def rot6d_to_matrix(x):
    """first-two-column 6D rotation representation, (..., 6) -> (..., 3, 3)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rot6d(R):
    return torch.cat((R[..., :, 0], R[..., :, 1]), dim=-1)


def rotvec_torch(R):
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((tr - 1) * 0.5).clamp(-1 + 1e-7, 1 - 1e-7)
    angle = torch.acos(cos)
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), dim=-1
    )
    small = angle < 1e-5
    scale = torch.where(small, torch.full_like(angle, 0.5), angle / (2 * torch.sin(angle)).clamp_min(1e-7))
    return v * scale[..., None]


def symmetry_mats(shape: str, device, dtype):
    axis = np.array([1.0, 0.0, 0.0]) if shape == "bolt" else np.array([0.0, 0.0, 1.0])
    mats = [Rotation.from_rotvec(axis * k * np.pi / 3).as_matrix() for k in range(6)]
    return torch.as_tensor(np.stack(mats), device=device, dtype=dtype)


def symmetry_errors(pred, truth, shape: str):
    """Minimum local-C6 rotation angle and matrix residual for batches of rotation matrices."""
    S = symmetry_mats(shape, pred.device, pred.dtype)  # (6,3,3)
    variants = torch.einsum("bij,sjk->bsik", truth, S)
    diff = pred[:, None] - variants
    frob2 = diff.square().sum((-1, -2))
    idx = frob2.argmin(1)
    best = variants[torch.arange(len(pred), device=pred.device), idx]
    rel = pred.transpose(-1, -2) @ best
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    angle = torch.acos(((tr - 1) * 0.5).clamp(-1 + 1e-7, 1 - 1e-7))
    return angle, frob2.gather(1, idx[:, None]).squeeze(1), rel, best


def decode_wrist_jpegs(z, index=None):
    """Decode one or all stored full wrist frames without pickle/object arrays."""
    count = len(z["wrist_jpeg_len"])
    indices = range(count) if index is None else [index]
    out = []
    for i in indices:
        raw = z["wrist_jpeg"][i, : int(z["wrist_jpeg_len"][i])]
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("corrupt stored wrist JPEG")
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out if index is None else out[0]


def crop_image(rgb):
    x, y, w, h = CROP_XYWH
    if rgb.shape[:2] == (h, w):
        return rgb
    if rgb.shape[:2] != (360, 640):
        raise ValueError(f"expected wrist 640x360 or crop {w}x{h}, got {rgb.shape}")
    return rgb[y : y + h, x : x + w].copy()


def normalise_crop(rgb):
    x = torch.as_tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255
    mean = torch.tensor(MEAN, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(STD, dtype=x.dtype).view(3, 1, 1)
    return ((x - mean) / std)[None]


def backbone_patch_tokens(backbone, image, scale=BACKBONE_SCALE):
    x = F.interpolate(image, scale_factor=float(scale), mode="bilinear", align_corners=False)
    out = backbone(pixel_values=x, output_hidden_states=True)
    cfg = backbone.config
    skip = 1 + getattr(cfg, "num_register_tokens", 0)
    h, w = x.shape[2] // cfg.patch_size, x.shape[3] // cfg.patch_size
    idx = [cfg.num_hidden_layers * k // 4 for k in range(1, 5)]
    return [
        backbone.norm(out.hidden_states[i])[:, skip:].transpose(1, 2).reshape(len(image), -1, h, w)
        for i in idx
    ]


class HeldHead(nn.Module):
    def __init__(self, embed_dim, width=96):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(embed_dim, width, 1) for _ in range(4))
        self.fuse = nn.Sequential(
            nn.Conv2d(4 * width, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)
        )
        self.pixels = nn.Sequential(conv(3, 32, 2), conv(32, 48, 2), conv(48, 64, 2))
        self.neck = nn.Sequential(conv(width + 64 + 2, width), conv(width, width), conv(width, width, 2))
        self.mlp = nn.Sequential(
            nn.Linear(2 * width + 2, 256), nn.ReLU(inplace=True), nn.Linear(256, 256), nn.ReLU(inplace=True)
        )
        self.out = nn.Linear(256, OUT_DIM)
        nn.init.zeros_(self.out.weight)
        bias = torch.zeros(OUT_DIM)
        bias[:6] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        bias[13:] = torch.log(torch.tensor([0.06, 0.06, 0.06, 0.006, 0.004, 0.004]))
        nn.init.constant_(self.out.bias, 0.0)
        with torch.no_grad():
            self.out.bias.copy_(bias)

    def forward(self, tokens, image, opening, family):
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, tokens, strict=True)], dim=1))
        s = self.pixels(image)
        if f.shape[-2:] != s.shape[-2:]:
            f = F.interpolate(f, size=s.shape[-2:], mode="bilinear", align_corners=False)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, s.shape[-2], device=image.device, dtype=image.dtype),
            torch.linspace(-1, 1, s.shape[-1], device=image.device, dtype=image.dtype),
            indexing="ij",
        )
        coords = torch.stack((xx, yy))[None].expand(len(image), -1, -1, -1)
        n = self.neck(torch.cat((f, s, coords), dim=1))
        pooled = torch.cat((n.mean((2, 3)), n.amax((2, 3)), opening[:, None], family[:, None].float()), dim=1)
        z = self.mlp(pooled)
        raw = self.out(z)
        R = rot6d_to_matrix(raw[:, :6])
        mean = torch.as_tensor(TRANS_MEAN, device=image.device, dtype=image.dtype)
        scale = torch.as_tensor(TRANS_SCALE, device=image.device, dtype=image.dtype)
        trans = mean + raw[:, 6:9] * scale
        return {
            "R": R,
            "trans": trans,
            "dir_logits": raw[:, 9:11],
            "flip_logits": raw[:, 11:13],
            "log_sigma": raw[:, 13:19],
        }


class HeldPosePrior:
    """Runtime inference wrapper. Input is wrist RGB plus encoder opening; no truth is used."""

    def __init__(self, root: Path, device: str | None = None):
        from transformers import AutoModel

        root = Path(root)
        self.cfg = json.loads((root / "heads.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = AutoModel.from_pretrained(root / self.cfg["backbone_dir"]).to(self.device).eval()
        self.head = HeldHead(self.backbone.config.hidden_size, width=self.cfg["width"]).to(self.device).eval()
        self.head.load_state_dict(load_file(str(root / "held_head.safetensors")), strict=True)
        cal = (
            json.loads((root / "calibration.json").read_text())
            if (root / "calibration.json").exists()
            else {}
        )
        self.sigma_scale = float(cal.get("sigma_scale", 1.0))
        self.backbone_scale = float(self.cfg.get("backbone_scale", BACKBONE_SCALE))

    @torch.inference_mode()
    def infer(self, rgb, opening: float, family: str):
        if family not in ("bolt", "nut"):
            raise ValueError("family must be bolt or nut")
        x = normalise_crop(crop_image(np.asarray(rgb))).to(self.device)
        opening_t = torch.tensor([float(opening)], device=self.device)
        family_t = torch.tensor([0 if family == "bolt" else 1], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.head(
                backbone_patch_tokens(self.backbone, x, self.backbone_scale), x, opening_t, family_t
            )
        Rcanon = out["R"][0].float().cpu().numpy()
        trans = out["trans"][0].float().cpu().numpy()
        direction_p = out["dir_logits"][0].float().softmax(0).cpu().numpy()
        flip_p = out["flip_logits"][0].float().softmax(0).cpu().numpy()
        sigma = np.exp(out["log_sigma"][0].float().cpu().numpy()) * self.sigma_scale
        direction = int(direction_p.argmax())
        flip = int(flip_p.argmax())
        R = Rcanon.copy()
        if family == "bolt" and direction == 0:
            R = R @ Rotation.from_euler("y", np.pi).as_matrix()
        if family == "nut" and flip == 0:
            R = R @ Rotation.from_euler("x", np.pi).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = trans
        return {
            "T_hand_object": T,
            "rotation": R,
            "translation": trans,
            "sigma": sigma,
            "direction": direction,
            "direction_prob": float(direction_p[direction]),
            "flip": flip,
            "flip_prob": float(flip_p[flip]),
            "canonical_rotation": Rcanon,
        }


def canonicalise_label(T, shape):
    """Rotate a truth matrix into the regression canonical frame and return discrete bits."""
    R = np.asarray(T[:3, :3], dtype=np.float32).copy()
    direction = 1
    flip = 1
    if shape == "bolt":
        direction = int(R[0, 0] >= 0)
        if not direction:
            R = R @ Rotation.from_euler("y", np.pi).as_matrix()
    else:
        flip = int(R[2, 2] >= 0)
        if not flip:
            R = R @ Rotation.from_euler("x", np.pi).as_matrix()
    return R.astype(np.float32), direction, flip
