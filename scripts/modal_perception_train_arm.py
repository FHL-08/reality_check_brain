"""Train a small detector locally from labelled RTX frames and randomized FK arm renders."""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from brain.perception.arm_landmarks import ArmLandmarks, BODIES, fk_points
from brain.perception.arm_reference import ArmReference
from brain.perception.online_calibration import VIEWS, retract
from scripts.modal_perception_rgb_fit import ROOT, fit_noise


def project(ref, view, K, T):
    xyz = (fk_points(ref) - T[:3, 3]) @ T[:3, :3]
    uv = (xyz @ K.T)[:, :2] / xyz[:, 2:]
    visible = (xyz[:, 2] > 0) & ((uv >= 0) & (uv < [640, 360])).all(axis=1)
    ren = ref.renderer
    ren.enable_segmentation_rendering()
    ren.update_scene(ref.data, camera=view)
    seg = ren.render()[:, :, 0]
    ren.disable_segmentation_rendering()
    u, v = np.clip(np.rint(uv).astype(int), 0, [639, 359]).T
    ids = seg[v, u]
    body = ref.model.geom_bodyid[np.maximum(0, ids)]
    ren.enable_depth_rendering()
    ren.update_scene(ref.data, camera=view)
    depth = ren.render().copy()
    ren.disable_depth_rendering()
    # A link ID alone cannot distinguish its front and back surfaces.
    footprint = np.linalg.norm(xyz, axis=1) / min(K[0, 0], K[1, 1])
    visible &= ((ids >= 0) & (body == np.repeat([ref.model.body(name).id for name in BODIES], 2))
                & (xyz[:, 2] <= depth[v, u] + footprint))
    return uv, visible


def data(ref, seed, n):
    rng = np.random.default_rng(seed)
    items = []
    # Episode 60 supplies textures and a joint trajectory, never pixel labels.
    steps = json.loads((ROOT / "out/real_dataset/bolt_to_tray/ep_20261128_075301.json").read_text())["steps"]
    q_real = np.asarray([s["proprio"]["joint_pos"] for s in steps])
    backgrounds = {v: [] for v in VIEWS}
    for s in steps[::max(1, len(steps)//12)]:
        for v in VIEWS:
            image = cv2.imdecode(np.frombuffer(base64.b64decode(s["images"][v]), np.uint8), 1)
            backgrounds[v].append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # Only training seed 1. No paired seed-0 assets in training or precision fitting.
    for file in sorted((ROOT / "out/perception_isaac").glob("*.npz")):
        with np.load(file) as f:
            if int(f["seed"]) != 1:
                continue
            view, T, K = str(f["view"]), f["T_wc"], f["K"]
            ref.set_joints(f["q"], 1.)
            ref.render(view, {view:T})
            items.append((f["rgb"], *project(ref, view, K, T)))
    rendered = []
    for i in range(n):
        q = q_real[rng.integers(len(q_real))] + rng.uniform(-0.60, 0.60, 6)
        ref.set_joints(q, rng.uniform())
        side = {v: retract(T, rng.normal(0, [0.075]*3 + [0.10]*3)) for v,T in ref.nominal.items()}
        for view in VIEWS:
            z, _ = ref.render(view, side)
            K, T = ref.camera(view)
            uv, vis = project(ref, view, K, T)
            ref.renderer.update_scene(ref.data, camera=view)
            rgb = ref.renderer.render()
            # The background is independent of arm pose. Relight/recolour foreground per render.
            arm = np.clip(rgb.astype(float) * rng.uniform(0.5, 1.5, 3) + rng.uniform(-30, 30, 3), 0, 255)
            background = backgrounds[view][rng.integers(len(backgrounds[view]))][:, ::-1]
            rendered.append((np.where(z[..., None] > 0, arm, background).astype(np.uint8), uv, vis))
    return items, rendered


def augment(item, rng):
    rgb, uv, valid = item
    img = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    centres = (uv + 0.5) / 2 - 0.5
    A = cv2.getRotationMatrix2D((159.5, 89.5), rng.uniform(-8, 8), rng.uniform(0.8, 1.15))
    A[:, 2] += rng.uniform(-24, 24, 2)
    img = cv2.warpAffine(img, A, (320, 180), borderMode=cv2.BORDER_REFLECT_101)
    centres = centres @ A[:, :2].T + A[:, 2]
    valid = valid & ((centres >= 0) & (centres < [320, 180])).all(axis=1)
    img = np.clip(img * rng.uniform(0.55, 1.55, 3) + rng.uniform(-30, 30, 3), 0, 255).astype(np.uint8)
    # Synthetic hand: palm and five fingers. Every covered target gets the no-hit label.
    occl = np.zeros((180, 320), np.uint8)
    x, y = rng.integers([-45, -25], [365, 205])
    radius = int(rng.integers(5, 25))
    cv2.ellipse(occl, (x, y), (radius, 2*radius), 15, 0, 360, 1, -1)
    for j in range(5):
        k = int(x + (j - 2)*radius/2.6)
        cv2.line(occl, (k, y-radius), (k+j-3, y-int(radius*(2.1+np.sin(j/2)))), 1, max(2,radius//3))
    img[occl != 0] = rng.uniform([65, 35, 20], [240, 185, 155], 3)
    u, v = np.clip(np.rint(centres).astype(int), 0, [319, 179]).T
    ix = np.clip(np.floor((centres + 0.5)/2).astype(int), 0, [159, 89])
    targets = np.where(valid & (occl[v, u] == 0), ix[:, 1]*160 + ix[:, 0], 90*160)
    return img.transpose(2, 0, 1), targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "out/perception_models/arm_surface")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(261)
    rng = np.random.default_rng(261)
    ref = ArmReference()
    try:
        rtx, sim = data(ref, 261, 100)
    finally:
        ref.close()
    train, validation = sim[:-36], sim[-36:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ArmLandmarks().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(500):
        items = [rtx[rng.integers(len(rtx))] if j % 3 == 0 else train[rng.integers(len(train))]
                 for j in range(9)]
        x, y = map(np.stack, zip(*(augment(item, rng) for item in items), strict=True))
        hm, miss = net(torch.tensor(x, device=device).float()/255)
        logits = torch.cat([hm.flatten(2), miss[..., None]], dim=2)
        loss = F.cross_entropy(logits.flatten(0, 1), torch.tensor(y.ravel(), device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(step, loss.item(), flush=True)
    samples = []
    for img, uv, vis in validation:
        pred, prob = net.detect(img)
        samples.append((prob, ((pred-uv)**2).sum(1), vis))
    model = fit_noise(*map(np.concatenate, zip(*samples, strict=True)), 640*360)
    save_file(net.cpu().state_dict(), str(args.out / "arm.safetensors"))
    (args.out / "noise.json").write_text(json.dumps(asdict(model), indent=2) + "\n")


if __name__ == "__main__":
    main()
