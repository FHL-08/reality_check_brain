"""Offline Sim+Real KeypointNet 3D Perception & Camera Self-Calibration (pure safetensors).

Architecture:
- Backbone: `convnext_tiny` (or `resnet34`) + 4-level FPN fused to stride 4 with normalized `(x, y)` CoordConv.
- Heatmap outputs (31 channels):
    * 0..12  : 13 exact competition part classes (`bolt_m16x50..m30x100`, `nut_m12..m36`, `washer_m12..m33`)
    * 13..14 : bolt head & bolt tip keypoints
    * 15..30 : 16 unique cyan fixture keypoints (top corners, foot corners, tray rim, 3 bores, 3 hex pockets)
- Regression outputs (15 channels):
    * 0..1   : sub-pixel offset inside stride-4 cell
    * 2      : world Z height (decimetres)
    * 3..6   : bolt centre -> head/tip (dx, dy) in output pixels / 16
    * 7..8   : C6 nut flat-normal `(cos 6*phi, sin 6*phi)` relative to camera yaw
    * 9..10  : 2-fold axis `(cos 2*psi, sin 2*psi)` relative to camera yaw
    * 11..14 : 4-state posture logits (bolt: lying/standing/leaning/head_up; nut: flat/on_edge/tilted)
- Astro real-cell detector (`astro_realcell_detector.safetensors`, MobileNetV3-small):
    * Detects real UR12e cell frames (`P(real) > 0.99` across >= 2 cameras) and switches to real-arm mode:
      solves side cameras against the fixture's 16 keypoints, fuses side-view rays with ghost filtering, and
      avoids biased wrist-bracket FK on real hardware.
- Offline weights: `astro_keypoint_detector.safetensors` and `astro_keypoint_detector.json`
  in `/weights/keypoint_net/`.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file
from scipy.optimize import least_squares, linear_sum_assignment

from policy.kinematics_safety import HOME_Q, cam_pose_and_fovy

# ---------------------------------------------------------------------------
# Static Kit & Fixture Geometry (identical to competition cell & fixture_v3)
# ---------------------------------------------------------------------------

IMG_W, IMG_H = 640, 360
STRIDE = 4
IN_W, IN_H = 640, 384
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE
Z_SCALE = 10.0
HT_SCALE = 16.0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

PARTS: dict[str, dict[str, Any]] = {
    "bolt_m16x50": dict(kind="bolt", size=16, across_flats=0.024, diameter=0.016, length=0.050, head_height=0.010),
    "bolt_m24x70": dict(kind="bolt", size=24, across_flats=0.036, diameter=0.024, length=0.070, head_height=0.015),
    "bolt_m30x100": dict(kind="bolt", size=30, across_flats=0.046, diameter=0.030, length=0.100, head_height=0.0187),
    "nut_m12": dict(kind="nut", size=12, across_flats=0.018, thickness=0.0108, hole=0.012),
    "nut_m16": dict(kind="nut", size=16, across_flats=0.024, thickness=0.0148, hole=0.016),
    "nut_m20": dict(kind="nut", size=20, across_flats=0.030, thickness=0.0180, hole=0.020),
    "nut_m24": dict(kind="nut", size=24, across_flats=0.036, thickness=0.0215, hole=0.024),
    "nut_m30": dict(kind="nut", size=30, across_flats=0.046, thickness=0.0256, hole=0.030),
    "nut_m36": dict(kind="nut", size=36, across_flats=0.055, thickness=0.0310, hole=0.036),
    "washer_m12": dict(kind="washer", size=12, thickness=0.0025, hole=0.013, outer_diameter=0.024),
    "washer_m16": dict(kind="washer", size=16, thickness=0.0030, hole=0.017, outer_diameter=0.030),
    "washer_m20": dict(kind="washer", size=20, thickness=0.0030, hole=0.021, outer_diameter=0.037),
    "washer_m33": dict(kind="washer", size=33, thickness=0.0050, hole=0.034, outer_diameter=0.060),
}
PART_IDS: tuple[str, ...] = tuple(PARTS.keys())
PART_INDEX: dict[str, int] = {p: i for i, p in enumerate(PART_IDS)}
N_PART = len(PART_IDS)
HM_HEAD = N_PART
HM_TIP = N_PART + 1
HM_FIX0 = N_PART + 2

BOLT_STATES = ("lying", "standing", "leaning", "head_up")
NUT_STATES = ("flat", "on_edge", "tilted")

FIXTURE_KEYPOINTS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("block_top_00", (-0.026, -0.115, 0.115)),
    ("block_top_10", (0.125, -0.115, 0.115)),
    ("block_top_11", (0.125, 0.115, 0.115)),
    ("block_top_01", (-0.026, 0.115, 0.115)),
    ("foot_00", (-0.125, -0.115, 0.0)),
    ("foot_10", (0.125, -0.115, 0.0)),
    ("foot_11", (0.125, 0.115, 0.0)),
    ("foot_01", (-0.125, 0.115, 0.0)),
    ("tray_rim_0", (-0.125, -0.115, 0.022)),
    ("tray_rim_1", (-0.125, 0.115, 0.022)),
    ("bore_m24", (0.0072, 0.086, 0.115)),
    ("bore_m16", (0.0072, 0.0035, 0.115)),
    ("bore_m30", (0.0072, -0.0825, 0.115)),
    ("hex_m30", (0.07735, 0.0775, 0.115)),
    ("hex_m36", (0.07735, -0.005, 0.115)),
    ("hex_m24", (0.07735, -0.0825, 0.115)),
)
FIXTURE_KP_LOCAL = np.array([p for _, p in FIXTURE_KEYPOINTS], dtype=np.float64)
N_FIX_KP = len(FIXTURE_KEYPOINTS)
N_HM = N_PART + 2 + N_FIX_KP
R_OFF, R_Z, R_HT, R_YAW6, R_AX2, R_STATE = 0, 2, 3, 7, 9, 11
N_REG = 15
FIXTURE_NOMINAL = (0.594, 0.009, math.radians(-90.0))


def bolt_head_x(part_id: str) -> float:
    return 0.5 * float(PARTS[part_id]["length"])


def bolt_tip_x(part_id: str) -> float:
    d = PARTS[part_id]
    return -0.5 * (float(d["length"]) + float(d["head_height"]))


def part_metric_size_m(part_id: str) -> float:
    d = PARTS[part_id]
    if d["kind"] == "bolt":
        return float(d["length"]) + float(d["head_height"])
    if d["kind"] == "nut":
        return float(d["across_flats"])
    return float(d["outer_diameter"])


def part_state_id(part_id: str, rot: np.ndarray) -> int:
    kind = PARTS[part_id]["kind"]
    if kind == "bolt":
        az = float(rot[2, 0])
        if abs(az) < math.sin(math.radians(20.0)):
            return 0
        if az < -math.cos(math.radians(12.0)):
            return 1
        if az > math.cos(math.radians(12.0)):
            return 3
        return 2
    if kind == "nut":
        zz = abs(float(rot[2, 2]))
        if zz > math.cos(math.radians(15.0)):
            return 0
        if zz < math.sin(math.radians(15.0)):
            return 1
        return 2
    return 0


def fixture_keypoints_world(pose: tuple[float, float, float]) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = FIXTURE_KP_LOCAL.copy()
    out[:, 0] = x + c * FIXTURE_KP_LOCAL[:, 0] - s * FIXTURE_KP_LOCAL[:, 1]
    out[:, 1] = y + s * FIXTURE_KP_LOCAL[:, 0] + c * FIXTURE_KP_LOCAL[:, 1]
    return out


def _focal(fovy_deg: float, h: int = IMG_H) -> float:
    return 0.5 * h / math.tan(math.radians(fovy_deg) * 0.5)


def project_kp(points: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float, w: int = IMG_W, h: int = IMG_H) -> tuple[np.ndarray, np.ndarray]:
    f = _focal(fovy_deg, h)
    pc = (np.asarray(points, dtype=np.float64) - cam_pos) @ cam_R
    depth = -pc[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    u = 0.5 * w + f * pc[:, 0] / safe
    v = 0.5 * h - f * pc[:, 1] / safe
    return np.stack([u, v], axis=1), depth


def pixel_ray(uv: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float, w: int = IMG_W, h: int = IMG_H) -> np.ndarray:
    f = _focal(fovy_deg, h)
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    d_cam = np.stack([(uv[:, 0] - 0.5 * w) / f, -(uv[:, 1] - 0.5 * h) / f, -np.ones(len(uv))], axis=1)
    d = d_cam @ cam_R.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def ray_plane_z(uv: np.ndarray, z: float | np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, fovy_deg: float) -> np.ndarray:
    d = pixel_ray(uv, cam_pos, cam_R, fovy_deg)
    z_arr = np.broadcast_to(np.asarray(z, dtype=np.float64), (len(d),))
    t = (z_arr - cam_pos[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    return cam_pos + t[:, None] * d


def _cam_yaw(cam_R: np.ndarray) -> float:
    return math.atan2(float(cam_R[1, 0]), float(cam_R[0, 0]))


def _wrap(a: float, period: float = 2.0 * math.pi) -> float:
    return (a + 0.5 * period) % period - 0.5 * period


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rot_from_axis(axis: np.ndarray, yaw_hint: float = 0.0) -> np.ndarray:
    x = np.asarray(axis, dtype=np.float64)
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(x @ up)) > 0.95:
        up = np.array([math.cos(yaw_hint), math.sin(yaw_hint), 0.0])
    z = up - float(up @ x) * x
    z /= max(float(np.linalg.norm(z)), 1e-12)
    return np.column_stack([x, np.cross(z, x), z])


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _circ_mean(angles: list[float], weights: list[float], period: float) -> tuple[float, float]:
    k = 2.0 * math.pi / period
    c = sum(w * math.cos(k * a) for a, w in zip(angles, weights))
    s = sum(w * math.sin(k * a) for a, w in zip(angles, weights))
    tot = max(sum(weights), 1e-9)
    return _wrap(math.atan2(s, c) / k, period), math.hypot(c, s) / tot


def _rigid2d(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    w = w / max(float(w.sum()), 1e-12)
    ms = (w[:, None] * src).sum(axis=0)
    md = (w[:, None] * dst).sum(axis=0)
    P, Q = src - ms, dst - md
    a = float((w * (P[:, 0] * Q[:, 0] + P[:, 1] * Q[:, 1])).sum())
    b = float((w * (P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0])).sum())
    yaw = math.atan2(b, a)
    c, s = math.cos(yaw), math.sin(yaw)
    tx = float(md[0] - (c * ms[0] - s * ms[1]))
    ty = float(md[1] - (s * ms[0] + c * ms[1]))
    return tx, ty, yaw


def _peaks(hm2d: np.ndarray, thr: float, max_n: int = 24) -> list[tuple[int, int]]:
    h, w = hm2d.shape
    pad = np.pad(hm2d, 1, mode="constant", constant_values=-1.0)
    is_max = (
        (hm2d >= thr)
        & (hm2d >= pad[:-2, :-2]) & (hm2d >= pad[:-2, 1:-1]) & (hm2d >= pad[:-2, 2:])
        & (hm2d >= pad[1:-1, :-2]) & (hm2d >= pad[1:-1, 2:])
        & (hm2d >= pad[2:, :-2]) & (hm2d >= pad[2:, 1:-1]) & (hm2d >= pad[2:, 2:])
    )
    ys, xs = np.nonzero(is_max)
    if len(ys) == 0:
        return []
    order = np.argsort(-hm2d[ys, xs])[:max_n]
    return [(int(ys[i]), int(xs[i])) for i in order]


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    n2 = float(ab @ ab)
    if n2 < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / n2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


# ---------------------------------------------------------------------------
# Neural Network (identical state_dict keys for direct fine-tuning!)
# ---------------------------------------------------------------------------

def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class KeypointNet(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = False, width: int = 128) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone
        probe = timm.create_model(backbone, features_only=True, pretrained=False)
        red = probe.feature_info.reduction()
        idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))[-4:]
        del probe
        self.enc = timm.create_model(backbone, features_only=True, out_indices=idx, pretrained=pretrained)
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chs])
        self.smooth = nn.ModuleList([_conv_block(width, width) for _ in chs])
        self.fuse = nn.Sequential(_conv_block(width * 4 + 2, width), _conv_block(width, width))
        self.hm = nn.Sequential(_conv_block(width, 64), nn.Conv2d(64, N_HM, 1))
        self.reg = nn.Sequential(_conv_block(width, 64), nn.Conv2d(64, N_REG, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x - self.mean) / self.std
        feats = self.enc(x)
        lat = [l(f) for l, f in zip(self.lat, feats)]
        for i in range(len(lat) - 2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="nearest")
        outs = [s(l) for s, l in zip(self.smooth, lat)]
        size = outs[0].shape[-2:]
        ups = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        b, _, h, w = outs[0].shape
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=outs[0].dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=outs[0].dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        f = self.fuse(torch.cat(ups + [xs, ys], dim=1))
        return self.hm(f), self.reg(f)


# ---------------------------------------------------------------------------
# Multi-View 3D Scene Estimator (Sim + Real-Arm Mode)
# ---------------------------------------------------------------------------

@dataclass
class KPCamera:
    name: str
    pos: np.ndarray
    R: np.ndarray
    fovy: float
    exact: bool


@dataclass
class KPDetection:
    cam: str
    uv: np.ndarray
    score: float
    cls: np.ndarray
    z: float
    state_p: np.ndarray
    yaw6: float | None
    yaw6_conf: float
    ax2: float | None
    ax2_conf: float
    head_uv: np.ndarray | None = None
    head_z: float = 0.0
    tip_uv: np.ndarray | None = None
    tip_z: float = 0.0
    X: np.ndarray | None = None


@dataclass
class KPPartEstimate:
    part_id: str
    kind: str
    size: int
    pos: np.ndarray
    rot: np.ndarray
    state: str
    confidence: float
    views: list[str]
    yaw: float | None = None
    head: np.ndarray | None = None
    tip: np.ndarray | None = None
    ht_ok: bool = True
    detections: list[KPDetection] = field(default_factory=list, repr=False)


@dataclass
class KPScene:
    fixture: tuple[float, float, float]
    fixture_conf: float
    parts: list[KPPartEstimate]
    cameras: dict[str, KPCamera]
    real_mode: bool = False
    timing: dict[str, float] = field(default_factory=dict)


def _kind_vec(cls: np.ndarray) -> np.ndarray:
    v = np.zeros(3, dtype=np.float64)
    for i, pid in enumerate(PART_IDS):
        k = PARTS[pid]["kind"]
        idx = 0 if k == "bolt" else (1 if k == "nut" else 2)
        v[idx] = max(v[idx], float(cls[i]))
    return v


def _cluster_point(cl: list[KPDetection]) -> np.ndarray:
    w = np.array([d.score * (2.0 if d.cam == "wrist" else 1.0) for d in cl], dtype=np.float64)
    return sum(wi * d.X for wi, d in zip(w, cl)) / max(float(w.sum()), 1e-9)


class KeypointSceneEstimator:
    """Sub-millimeter multi-view 3D keypoint estimator supporting both simulation & real-arm mode."""

    PART_THR = 0.30
    MIN_CONF = 0.35
    FIX_THR = 0.15
    END_THR = 0.15
    REAL_THR = 0.99

    def __init__(self, net: KeypointNet, device: torch.device, domain_net: nn.Module | None = None, domain_size: tuple[int, int] = (224, 128)) -> None:
        self.net = net
        self.device = device
        self.half = device.type == "cuda"
        self.domain = domain_net
        self.domain_size = domain_size
        self.real_mode = False
        self._mode_episode: Any = None
        self._mode_decided = False
        self.last_real_probs: dict[str, float] = {}
        self.last_cameras: dict[str, KPCamera] = {}

    @classmethod
    def load(cls, weights_dir: str | Path, device: str | None = None) -> "KeypointSceneEstimator":
        root = Path(weights_dir)
        if (root / "keypoint_net").is_dir():
            root = root / "keypoint_net"
        sf_path = root / "astro_keypoint_detector.safetensors"
        cfg_path = root / "astro_keypoint_detector.json"
        domain_weights = root / "astro_realcell_detector.safetensors"
        domain_config = root / "astro_realcell_detector.json"
        missing = [path.name for path in (sf_path, cfg_path, domain_weights, domain_config) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Astro perception weights missing from {root}: {', '.join(missing)}")

        import timm

        t0 = time.perf_counter()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        net = KeypointNet(str(cfg.get("backbone", "convnext_tiny")), pretrained=False, width=int(cfg.get("width", 128)))
        sd = safetensors_load_file(str(sf_path), device="cpu")
        net.load_state_dict(sd, strict=True)
        net.eval().to(dev)
        if dev.type == "cuda":
            net = net.to(memory_format=torch.channels_last)

        dcfg = json.loads(domain_config.read_text(encoding="utf-8"))
        domain = timm.create_model(str(dcfg["arch"]), pretrained=False, num_classes=1)
        domain.load_state_dict(safetensors_load_file(str(domain_weights), device="cpu"), strict=True)
        domain.eval().to(dev)
        domain_size = (int(dcfg["w"]), int(dcfg["h"]))

        est = cls(net, dev, domain_net=domain, domain_size=domain_size)
        est._warmup()
        print(
            f"[keypoint_net] loaded {cfg.get('backbone')} safetensors from {root} "
            f"(realcell_detector=on) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return est

    def _warmup(self) -> None:
        z = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        self._infer([z, z, z])

    def _infer(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(images), IN_H, IN_W, 3), dtype=np.uint8)
        for i, im in enumerate(images):
            h = min(im.shape[0], IN_H)
            w = min(im.shape[1], IN_W)
            x[i, :h, :w] = im[:h, :w]
        t = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        if self.device.type == "cuda":
            t = t.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            if self.half:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hm, reg = self.net(t)
            else:
                hm, reg = self.net(t)
            hm_np = torch.sigmoid(hm.float()).cpu().numpy()
            reg_np = reg.float().cpu().numpy()
        return hm_np, reg_np

    @staticmethod
    def _uv(x: int, y: int, reg: np.ndarray) -> np.ndarray:
        return np.array([(x + float(reg[R_OFF, y, x]) + 0.5) * STRIDE, (y + float(reg[R_OFF + 1, y, x]) + 0.5) * STRIDE], dtype=np.float64)

    def _cameras(self, q: np.ndarray) -> dict[str, KPCamera]:
        cams: dict[str, KPCamera] = {}
        for name in ("wrist", "left", "right"):
            p, R, fovy = cam_pose_and_fovy(name, q=q)
            cams[name] = KPCamera(name=name, pos=p.copy(), R=R.copy(), fovy=float(fovy), exact=(name == "wrist"))
        return cams

    def _decode(self, hm: np.ndarray, reg: np.ndarray, cam: KPCamera) -> tuple[list[tuple[int, np.ndarray, float]], list[KPDetection]]:
        H = IMG_H // STRIDE
        hm, reg = hm[:, :H], reg[:, :H]
        cyaw = _cam_yaw(cam.R)
        fix: list[tuple[int, np.ndarray, float]] = []
        for k in range(N_FIX_KP):
            ch = hm[HM_FIX0 + k]
            idx = int(np.argmax(ch))
            y, x = divmod(idx, ch.shape[1])
            s = float(ch[y, x])
            if s >= self.FIX_THR:
                fix.append((k, self._uv(x, y, reg), s))

        P = hm[:N_PART].max(axis=0)
        peaks = _peaks(P, self.PART_THR)
        ends: dict[int, list[tuple[np.ndarray, float, float]]] = {}
        for chn in (HM_HEAD, HM_TIP):
            ends[chn] = [
                (self._uv(x, y, reg), float(reg[R_Z, y, x]) / Z_SCALE, float(hm[chn, y, x]))
                for (y, x) in _peaks(hm[chn], self.END_THR)
            ]

        dets: list[KPDetection] = []
        for (y, x) in peaks:
            uv = self._uv(x, y, reg)
            cls = hm[:N_PART, y, x].astype(np.float64).copy()
            st = reg[R_STATE : R_STATE + 4, y, x].astype(np.float64)
            st = np.exp(st - st.max())
            st /= max(float(st.sum()), 1e-12)
            c6, s6 = float(reg[R_YAW6, y, x]), float(reg[R_YAW6 + 1, y, x])
            c2, s2 = float(reg[R_AX2, y, x]), float(reg[R_AX2 + 1, y, x])
            d = KPDetection(
                cam=cam.name,
                uv=uv,
                score=float(P[y, x]),
                cls=cls,
                z=float(reg[R_Z, y, x]) / Z_SCALE,
                state_p=st,
                yaw6=_wrap(math.atan2(s6, c6) / 6.0 + cyaw, math.pi / 3.0),
                yaw6_conf=math.hypot(c6, s6),
                ax2=_wrap(math.atan2(s2, c2) / 2.0 + cyaw, math.pi),
                ax2_conf=math.hypot(c2, s2),
            )
            pid = PART_IDS[int(np.argmax(cls))]
            if PARTS[pid]["kind"] == "bolt":
                for chn, key in ((HM_HEAD, "head"), (HM_TIP, "tip")):
                    off = reg[R_HT + (0 if key == "head" else 2) : R_HT + (2 if key == "head" else 4), y, x] * HT_SCALE
                    guess = np.array([(x + float(off[0]) + 0.5) * STRIDE, (y + float(off[1]) + 0.5) * STRIDE], dtype=np.float64)
                    best, bd = None, 3.0 * STRIDE + 0.25 * float(np.linalg.norm(off)) * STRIDE
                    for e_uv, e_z, _ in ends[chn]:
                        dist = float(np.linalg.norm(e_uv - guess))
                        if dist < bd:
                            best, bd = (e_uv, e_z), dist
                    if best is None:
                        gx = int(np.clip(round(guess[0] / STRIDE - 0.5), 0, reg.shape[2] - 1))
                        gy = int(np.clip(round(guess[1] / STRIDE - 0.5), 0, H - 1))
                        best = (guess, float(reg[R_Z, gy, gx]) / Z_SCALE)
                    setattr(d, f"{key}_uv", best[0])
                    setattr(d, f"{key}_z", best[1])
            d.X = ray_plane_z(uv[None], d.z, cam.pos, cam.R, cam.fovy)[0]
            dets.append(d)
        return fix, dets

    def _fit_fixture(
        self,
        obs: list[tuple[KPCamera, int, np.ndarray, float]],
        prior: tuple[float, float, float] | None = None,
        solve_cams: bool = True,
    ) -> tuple[tuple[float, float, float], dict[str, KPCamera], float]:
        if not obs:
            return (prior or FIXTURE_NOMINAL), {}, float("nan")
        src, dst, w = [], [], []
        for cam, k, uv, s in obs:
            X = ray_plane_z(uv[None], float(FIXTURE_KP_LOCAL[k, 2]), cam.pos, cam.R, cam.fovy)[0]
            ray = pixel_ray(uv[None], cam.pos, cam.R, cam.fovy)[0]
            if not np.isfinite(X).all() or float((X - cam.pos) @ ray) <= 0.0:
                continue
            if math.hypot(float(X[0] - FIXTURE_NOMINAL[0]), float(X[1] - FIXTURE_NOMINAL[1])) > 0.55:
                continue
            src.append(FIXTURE_KP_LOCAL[k, :2])
            dst.append(X[:2])
            w.append(s * (4.0 if cam.exact else 1.0))
        pose0 = _rigid2d(np.array(src), np.array(dst), np.array(w)) if len(src) >= 2 else (prior or FIXTURE_NOMINAL)
        cams = sorted({o[0].name: o[0] for o in obs}.values(), key=lambda c: c.name)
        free = [c for c in cams if not c.exact] if solve_cams else []
        n_exact = sum(1 for o in obs if o[0].exact)
        sig_px = 1.5

        def unpack(p: np.ndarray) -> tuple[tuple[float, float, float], dict[str, KPCamera]]:
            pose = (float(p[0]), float(p[1]), float(p[2]))
            cm: dict[str, KPCamera] = {}
            for i, c in enumerate(free):
                d = p[3 + 6 * i : 9 + 6 * i]
                cm[c.name] = KPCamera(c.name, c.pos + d[:3], c.R @ _rodrigues(d[3:]), c.fovy, False)
            return pose, cm

        def resid(p: np.ndarray) -> np.ndarray:
            pose, cm = unpack(p)
            kp = fixture_keypoints_world(pose)
            r: list[float] = []
            for cam, k, uv, s in obs:
                c = cm.get(cam.name, cam)
                uvp, depth = project_kp(kp[k : k + 1], c.pos, c.R, c.fovy)
                wt = math.sqrt(s) * (1.8 if c.exact else 1.0) / sig_px
                if depth[0] <= 0.05:
                    r.extend([30.0 * wt, 30.0 * wt])
                else:
                    r.extend([float(uvp[0, 0] - uv[0]) * wt, float(uvp[0, 1] - uv[1]) * wt])
            # Regularize side camera jitter prior (~4 cm pos, ~4 deg rot; slightly tighter if no wrist keypoints)
            pos_sig = 0.045 if n_exact >= 3 else 0.025
            rot_sig = math.radians(5.0 if n_exact >= 3 else 3.0)
            for i in range(len(free)):
                d = p[3 + 6 * i : 9 + 6 * i]
                r.extend((d[:3] / pos_sig).tolist())
                r.extend((d[3:] / rot_sig).tolist())
            if prior is not None:
                sp = 0.05 if n_exact >= 3 else 0.02
                r.extend([(float(p[0]) - float(prior[0])) / sp, (float(p[1]) - float(prior[1])) / sp, _wrap(float(p[2]) - float(prior[2])) / (4.0 * sp)])
            return np.array(r, dtype=np.float64)

        def _solve(obs_use: list[tuple[KPCamera, int, np.ndarray, float]], starts: list[tuple[float, float, float]]):
            nonlocal obs
            saved, obs = obs, obs_use
            best = None
            try:
                for st in starts:
                    p0 = np.zeros(3 + 6 * len(free), dtype=np.float64)
                    p0[:3] = st
                    sol = least_squares(resid, p0, loss="soft_l1", f_scale=2.0, max_nfev=120)
                    if best is None or sol.cost < best.cost:
                        best = sol
            finally:
                obs = saved
            return best

        starts = [tuple(pose0)] + ([tuple(prior)] if prior is not None and len(src) >= 2 else [])
        res = _solve(obs, starts)
        pose, cm = unpack(res.x)
        # Drop gross keypoint outliers (>= 8 px reprojection error) and re-solve cleanly!
        kp = fixture_keypoints_world(pose)
        all_errs = np.array(
            [
                float(np.linalg.norm(project_kp(kp[k : k + 1], cm.get(c.name, c).pos, cm.get(c.name, c).R, c.fovy)[0][0] - uv))
                for c, k, uv, _ in obs
            ],
            dtype=np.float64,
        )
        keep = [o for o, e in zip(obs, all_errs) if e < 8.0]
        if len(keep) < len(obs) and len(keep) >= 3:
            res = _solve(keep, [tuple(res.x[:3])])
            pose, cm = unpack(res.x)
            obs = keep
        pose = (float(pose[0]), float(pose[1]), float(_wrap(pose[2])))
        kp = fixture_keypoints_world(pose)
        errs = []
        for cam, k, uv, _ in obs:
            if cam.exact:
                uvp, _ = project_kp(kp[k : k + 1], cam.pos, cam.R, cam.fovy)
                errs.append(float(np.linalg.norm(uvp[0] - uv)))
        self._last_fix_inliers = sum(1 for e in errs if e < 4.0)
        return pose, cm, (float(np.mean(errs)) if errs else float("nan"))

    def _solve_cams_fixed(self, obs: list[tuple[KPCamera, int, np.ndarray, float]], pose: tuple[float, float, float]) -> dict[str, KPCamera]:
        kp = fixture_keypoints_world(pose)
        out: dict[str, KPCamera] = {}
        for name in sorted({o[0].name for o in obs}):
            o_c = [o for o in obs if o[0].name == name]
            c = o_c[0][0]
            if len(o_c) < 3:
                out[name] = c
                continue

            def resid(d: np.ndarray, c: KPCamera = c, o_c=o_c) -> np.ndarray:
                pos = c.pos + d[:3]
                R = c.R @ _rodrigues(d[3:])
                r: list[float] = []
                for _, k, uv, s in o_c:
                    uvp, depth = project_kp(kp[k : k + 1], pos, R, c.fovy)
                    wt = math.sqrt(s) / 1.5
                    if depth[0] <= 0.05:
                        r.extend([30.0 * wt, 30.0 * wt])
                    else:
                        r.extend([float(uvp[0, 0] - uv[0]) * wt, float(uvp[0, 1] - uv[1]) * wt])
                r.extend((d[:3] / 0.08).tolist())
                r.extend((d[3:] / math.radians(10.0)).tolist())
                return np.array(r, dtype=np.float64)

            res = least_squares(resid, np.zeros(6, dtype=np.float64), loss="soft_l1", f_scale=2.0, max_nfev=60)
            d = res.x
            out[name] = KPCamera(name, c.pos + d[:3], c.R @ _rodrigues(d[3:]), c.fovy, False)
        return out

    @staticmethod
    def _fuse_point(obs: list[tuple[KPCamera, np.ndarray, float, float]]) -> np.ndarray:
        if len(obs) == 1:
            c, uv, z, _ = obs[0]
            return ray_plane_z(uv[None], z, c.pos, c.R, c.fovy)[0]
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        z_sum, w_sum = 0.0, 0.0
        for c, uv, z, w in obs:
            d = pixel_ray(uv[None], c.pos, c.R, c.fovy)[0]
            P = np.eye(3) - np.outer(d, d)
            A += w * P
            b += w * (P @ c.pos)
            z_sum += w * z
            w_sum += w
        # Weak vertical prior from regressed height stabilizes shallow ray intersections
        wz = 0.15 * w_sum
        A[2, 2] += wz
        b[2] += wz * (z_sum / max(w_sum, 1e-9))
        return np.linalg.solve(A + 1e-6 * np.eye(3), b)

    @staticmethod
    def _associate(dets_by_cam: dict[str, list[KPDetection]], order: list[str], cams: dict[str, KPCamera]) -> list[list[KPDetection]]:
        clusters: list[list[KPDetection]] = []
        for cname in order:
            dets = dets_by_cam.get(cname, [])
            if not dets:
                continue
            if not clusters:
                clusters = [[d] for d in dets]
                continue
            C = np.full((len(dets), len(clusters)), 1e3, dtype=np.float64)
            cam = cams.get(cname)
            for i, d in enumerate(dets):
                kd = int(np.argmax(_kind_vec(d.cls)))
                ray = pixel_ray(d.uv[None], cam.pos, cam.R, cam.fovy)[0] if cam is not None else None
                for j, cl in enumerate(clusters):
                    if kd != int(np.argmax(sum(_kind_vec(e.cls) for e in cl))):
                        continue
                    Xc = _cluster_point(cl)
                    dxy = float(np.linalg.norm(d.X[:2] - Xc[:2]))
                    if ray is not None:
                        v = Xc - cam.pos
                        perp = float(np.linalg.norm(v - float(v @ ray) * ray))
                        if perp < 0.025 and dxy < 0.15:
                            C[i, j] = perp
                    elif dxy < (0.035 if cname == "wrist" else 0.060):
                        C[i, j] = dxy
            ri, ci = linear_sum_assignment(C)
            used: set[int] = set()
            for i, j in zip(ri, ci):
                if C[i, j] < 1e3:
                    clusters[j].append(dets[i])
                    used.add(i)
            clusters.extend([[d] for i, d in enumerate(dets) if i not in used])
        return clusters

    @staticmethod
    def _merge_duplicates(parts: list[KPPartEstimate]) -> list[KPPartEstimate]:
        parts = sorted(parts, key=lambda p: -p.confidence)
        keep: list[KPPartEstimate] = []
        for p in parts:
            if any(q.kind == p.kind and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.025 for q in keep):
                continue
            if p.kind == "bolt" and any(
                q.kind == "bolt" and q.head is not None and q.tip is not None and _seg_dist(p.pos[:2], q.head[:2], q.tip[:2]) < 0.025
                for q in keep
            ):
                continue
            keep.append(p)
        return keep

    def _part_from_cluster(self, cl: list[KPDetection], cams: dict[str, KPCamera]) -> KPPartEstimate:
        wv = {"wrist": 2.0, "right": 1.0, "left": 0.8}
        cls = sum(wv.get(d.cam, 1.0) * d.cls for d in cl)
        pid = PART_IDS[int(np.argmax(cls))]
        kind = str(PARTS[pid]["kind"])
        pos = self._fuse_point([(cams[d.cam], d.uv, d.z, wv.get(d.cam, 1.0) * d.score) for d in cl])
        st = sum(wv.get(d.cam, 1.0) * d.score * d.state_p for d in cl)
        conf = float(1.0 - np.prod([1.0 - min(d.score, 0.99) for d in cl]))
        est = KPPartEstimate(
            part_id=pid,
            kind=kind,
            size=int(PARTS[pid]["size"]),
            pos=pos,
            rot=np.eye(3, dtype=np.float64),
            state="flat",
            confidence=conf,
            views=sorted({d.cam for d in cl}),
            detections=cl,
        )
        if kind == "bolt":
            heads = [(cams[d.cam], d.head_uv, d.head_z, wv.get(d.cam, 1.0) * d.score) for d in cl if d.head_uv is not None]
            tips = [(cams[d.cam], d.tip_uv, d.tip_z, wv.get(d.cam, 1.0) * d.score) for d in cl if d.tip_uv is not None]
            state = BOLT_STATES[int(np.argmax(st[:4]))]
            if heads and tips:
                h, t = self._fuse_point(heads), self._fuse_point(tips)
                ax = h - t
                L = bolt_head_x(pid) - bolt_tip_x(pid)
                n = float(np.linalg.norm(ax))
                est.ht_ok = abs(n - L) < max(0.008, 0.20 * L)
                if n > 0.30 * L:
                    ax = ax / n
                    if est.ht_ok:
                        o_h = h - ax * bolt_head_x(pid)
                        o_t = t - ax * bolt_tip_x(pid)
                        c3 = [pos, o_h, o_t]
                        pairs = [(0, 1), (0, 2), (1, 2)]
                        dists = [float(np.linalg.norm(c3[a] - c3[b])) for a, b in pairs]
                        if max(dists) > 0.006:
                            a, b = pairs[int(np.argmin(dists))]
                            est.pos = 0.5 * (c3[a] + c3[b])
                        else:
                            est.pos = (pos + o_h + o_t) / 3.0
                    est.rot = _rot_from_axis(ax)
                    est.head = est.pos + ax * bolt_head_x(pid)
                    est.tip = est.pos + ax * bolt_tip_x(pid)
                    est.yaw = math.atan2(float(ax[1]), float(ax[0]))
                else:
                    est.ht_ok = False
            else:
                est.ht_ok = False
            est.state = state
        elif kind == "nut":
            si = int(np.argmax(st[:3]))
            est.state = NUT_STATES[si]
            if si == 1:
                a = [d.ax2 for d in cl if d.ax2 is not None]
                w = [wv.get(d.cam, 1.0) * d.ax2_conf for d in cl if d.ax2 is not None]
                psi, _ = _circ_mean(a, w, math.pi) if a else (0.0, 0.0)
                axis = np.array([math.cos(psi), math.sin(psi), 0.0], dtype=np.float64)
                x = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                est.rot = np.column_stack([x, np.cross(axis, x), axis])
                est.yaw = psi
            else:
                a = [d.yaw6 for d in cl if d.yaw6 is not None]
                w = [(wv.get(d.cam, 1.0) ** 2) * d.yaw6_conf for d in cl if d.yaw6 is not None]
                yaw, _ = _circ_mean(a, w, math.pi / 3.0) if a else (0.0, 0.0)
                est.rot = _rot_z(yaw)
                est.yaw = yaw
        else:
            est.state = "flat"
        return est

    def real_probs(self, images: dict[str, np.ndarray]) -> dict[str, float]:
        if self.domain is None:
            return {}
        names = [n for n in ("wrist", "left", "right") if n in images]
        if not names:
            return {}
        w, h = self.domain_size
        x = np.stack([np.asarray(Image.fromarray(np.asarray(images[n])).resize((w, h), Image.BILINEAR)) for n in names])
        t = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        with torch.inference_mode():
            p = torch.sigmoid(self.domain((t - mean) / std).float()).squeeze(1).cpu().numpy()
        return {n: float(v) for n, v in zip(names, p)}

    def _detect_real(self, images: dict[str, np.ndarray], q: np.ndarray) -> bool:
        force = os.environ.get("RC_PERCEPTION_REAL", "auto").strip().lower()
        if force in ("0", "false", "off"):
            return False
        if force in ("1", "true", "on"):
            return True
        probs = self.real_probs(images)
        self.last_real_probs = probs
        if float(np.abs(q[:6] - HOME_Q[:6]).max()) > 0.05:
            probs = {k: v for k, v in probs.items() if k != "wrist"}
        return sum(1 for v in probs.values() if v > self.REAL_THR) >= 2

    def estimate(self, images: dict[str, np.ndarray], q: np.ndarray, episode_id: Any = None, solve_cams: bool = True) -> KPScene:
        if episode_id is not None:
            if episode_id != self._mode_episode:
                self._mode_episode = episode_id
                self._mode_decided = False
                self.real_mode = False
                self.last_real_probs = {}
            if solve_cams and not self._mode_decided:
                self.real_mode = self._detect_real(images, q)
                self._mode_decided = "left" in images and "right" in images
                if self.real_mode or max(self.last_real_probs.values(), default=0.0) > 0.5:
                    print(
                        f"[keypoint_net] ep={episode_id} real_mode={self.real_mode} "
                        f"p_real={ {k: round(v, 3) for k, v in self.last_real_probs.items()} }",
                        flush=True,
                    )
        elif self._mode_episode is None and solve_cams and len(images) >= 2:
            self.real_mode = self._detect_real(images, q)

        t0 = time.perf_counter()
        if self.real_mode:
            names = [n for n in ("left", "right") if n in images]
            cams = self._cameras(q)
            hm, reg = self._infer([images[n] for n in names])
            t1 = time.perf_counter()
            fix_obs: list[tuple[KPCamera, int, np.ndarray, float]] = []
            dets: dict[str, list[KPDetection]] = {}
            for i, n in enumerate(names):
                f, d = self._decode(hm[i], reg[i], cams[n])
                fix_obs.extend([(cams[n], k, uv, s) for k, uv, s in f])
                dets[n] = d
            pose = FIXTURE_NOMINAL
            cams.update(self._solve_cams_fixed(fix_obs, pose))
            for n in names:
                for d in dets.get(n, []):
                    c = cams[n]
                    d.X = ray_plane_z(d.uv[None], d.z, c.pos, c.R, c.fovy)[0]
            clusters = self._associate(dets, ["right", "left"], cams)
            parts = [self._part_from_cluster(cl, cams) for cl in clusters]
            parts = [p for p in parts if float(p.pos[2]) > -0.05 and p.confidence >= self.MIN_CONF]
            parts = self._merge_duplicates(parts)
            # Real-arm ghost filter: drop weak single-camera phantoms or phantoms within 8 cm of a 2-view same-kind part
            multi = [p for p in parts if len(p.views) >= 2]
            parts = [
                p for p in parts
                if len(p.views) >= 2
                or (
                    p.confidence >= 0.50
                    and not any(q_p.kind == p.kind and float(np.linalg.norm(q_p.pos[:2] - p.pos[:2])) < 0.08 for q_p in multi)
                )
            ]
            parts.sort(key=lambda p: -p.confidence)
            self.last_cameras = cams
            return KPScene(
                fixture=pose,
                fixture_conf=0.5,
                parts=parts,
                cameras=cams,
                real_mode=True,
                timing={"net": t1 - t0, "geom": time.perf_counter() - t1},
            )

        names = [n for n in ("wrist", "left", "right") if n in images]
        hm, reg = self._infer([images[n] for n in names])
        t1 = time.perf_counter()
        cams = self._cameras(q)
        # When `solve_cams=False` (goal image, wrist scan, or mid-episode verify), reuse already-calibrated side
        # camera extrinsics from `self.last_cameras` instead of reverting to unshifted nominal extrinsics!
        if (not solve_cams) and self.last_cameras:
            for side in ("left", "right"):
                if side in self.last_cameras:
                    cams[side] = self.last_cameras[side]
        fix_obs = []
        dets = {}
        for i, n in enumerate(names):
            f, d = self._decode(hm[i], reg[i], cams[n])
            fix_obs.extend([(cams[n], k, uv, s) for k, uv, s in f])
            dets[n] = d
        pose, cam_fit, _ = self._fit_fixture(fix_obs, solve_cams=solve_cams)
        cams.update(cam_fit)
        for n in cam_fit:
            for d in dets.get(n, []):
                c = cams[n]
                d.X = ray_plane_z(d.uv[None], d.z, c.pos, c.R, c.fovy)[0]
        clusters = self._associate(dets, ["wrist", "right", "left"], cams)
        parts = [self._part_from_cluster(cl, cams) for cl in clusters]
        parts = [p for p in parts if float(p.pos[2]) > -0.05 and p.confidence >= self.MIN_CONF]
        parts = self._merge_duplicates(parts)
        parts.sort(key=lambda p: -p.confidence)
        if solve_cams or not self.last_cameras:
            self.last_cameras = cams
        return KPScene(
            fixture=pose,
            fixture_conf=min(1.0, len(fix_obs) / 16.0),
            parts=parts,
            cameras=cams,
            real_mode=False,
            timing={"net": t1 - t0, "geom": time.perf_counter() - t1},
        )

    def refine_part_wrist(
        self,
        wrist_rgb: np.ndarray,
        q: np.ndarray,
        near_xy: np.ndarray,
        expected_kind: str | None = None,
        radius_m: float = 0.085,
        allow_cross_kind: bool = False,
    ) -> KPPartEstimate | None:
        """Single-view high-resolution wrist refinement (< 0.3 mm in sim; skipped in real_mode!).

        Runs KeypointNet inference ONCE per frame and reuses the decoded detections for both
        kind-matched and optional cross-kind selection.
        """
        if self.real_mode:
            return None
        p_cam, R_cam, fovy = cam_pose_and_fovy("wrist", q=q)
        cam = KPCamera("wrist", p_cam.copy(), R_cam.copy(), float(fovy), True)
        hm, reg = self._infer([wrist_rgb])
        _, dets = self._decode(hm[0], reg[0], cam)
        if not dets:
            return None
        cams = {"wrist": cam}
        same_kind: list[tuple[float, KPPartEstimate]] = []
        any_kind: list[tuple[float, KPPartEstimate]] = []
        for d in dets:
            est = self._part_from_cluster([d], cams)
            if est.kind in ("nut", "washer") and est.state == "flat":
                # One view cuts the pixel ray at the regressed height. The wrist camera looks ~18 deg off vertical
                # along tool Y, the axis the jaws do not centre, so 1 mm of height error is carried 0.34 mm into the seat.
                z_geo = 0.5 * float(PARTS[est.part_id]["thickness"])
                xy_geo = ray_plane_z(d.uv[None], z_geo, cam.pos, cam.R, cam.fovy)[0]
                on_table = abs(float(d.z) - z_geo) < 0.003  # a tray floor is 4 mm up: keep the regressed height there
                if os.environ.get("BRAIN_FIX_PREC_DIAG") == "1":
                    sh = (xy_geo[:2] - est.pos[:2]) * 1000.0
                    print(f"[prec] wrist look {est.part_id} z_reg={d.z * 1000.0:.2f} z_geo={z_geo * 1000.0:.2f}mm known-z shift=({sh[0]:+.2f},{sh[1]:+.2f})mm on_table={int(on_table)}", flush=True)
                if on_table and os.environ.get("BRAIN_FIX_KNOWN_Z", "1") == "1":  # default on (Zeus 29 Nov)
                    est.pos = xy_geo
            dist = float(np.linalg.norm(est.pos[:2] - near_xy[:2]))
            if dist > radius_m or est.confidence < 0.25:
                continue
            any_kind.append((dist, est))
            if (not expected_kind) or est.kind == expected_kind:
                same_kind.append((dist, est))
        pool = same_kind if same_kind else (any_kind if (allow_cross_kind and expected_kind) else [])
        if not pool:
            return None
        pool.sort(key=lambda x: x[0])
        return pool[0][1]

    def refine_fixture_wrist(
        self,
        wrist_rgb: np.ndarray,
        q: np.ndarray,
        prior: tuple[float, float, float],
        min_kp: int = 3,
        max_err_px: float = 3.0,
        max_shift: float = 0.005,
        max_turn: float = math.radians(2.0),
    ) -> tuple[float, float, float] | None:
        """Exact wrist-camera fixture pose refinement (< 0.2 mm accuracy; skipped in real_mode)."""
        if self.real_mode:
            return None
        p_cam, R_cam, fovy = cam_pose_and_fovy("wrist", q=q)
        cam = KPCamera("wrist", p_cam.copy(), R_cam.copy(), float(fovy), True)
        hm, reg = self._infer([wrist_rgb])
        fix, _ = self._decode(hm[0], reg[0], cam)
        if len(fix) < min_kp:
            return None
        self._last_fix_inliers = 0
        pose, _, err = self._fit_fixture([(cam, k, uv, s) for k, uv, s in fix], prior=prior, solve_cams=False)
        if getattr(self, "_last_fix_inliers", 0) < min_kp or not (err <= max_err_px):
            return None
        if math.hypot(pose[0] - prior[0], pose[1] - prior[1]) > max_shift or abs(_wrap(pose[2] - prior[2])) > max_turn:
            return None
        return pose
