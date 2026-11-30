"""Fit and calibrate a differentiable braking envelope from independent MuJoCo labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_control_sca_calibration import event_summary

from brain.control.braking import torch_braking_positions
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
from brain.control.learned_envelope import MarginNet


def load_data(path, device):
    with np.load(path) as data:
        q = torch.as_tensor(data["q"], device=device, dtype=torch.float32)
        v = torch.as_tensor(data["qdot"], device=device, dtype=torch.float32)
        scene = torch.as_tensor(data["scene"], device=device) if "scene" in data else None
        contact = torch.as_tensor(data["collision"], device=device)
    return q, v, scene, contact


def contexts(scene):
    if scene is None:
        return None
    o, l = len(SCENE_TYPES), len(ARM_CONTACT_GROUPS)
    ident = torch.cat(
        (
            torch.eye(l, device=scene.device)[None, :, :].expand(o, l, l),
            torch.eye(o, device=scene.device)[:, None, :].expand(o, l, o),
        ),
        dim=-1,
    )
    return torch.cat(
        (ident[None].expand(len(scene), o, l, o + l), scene[:, :, None, :].expand(-1, -1, l, -1)), dim=-1
    ).flatten(1, 2)


def positions(q, v, dt, substeps):
    a = torch.as_tensor(UR12E_Q_DDOT_MAX, dtype=q.dtype, device=q.device)
    ticks = 1 + int(np.ceil(engine_limits().joint_step_cap / dt**2 / UR12E_Q_DDOT_MAX.min()))
    return torch_braking_positions(q, v, dt * a, dt, ticks, substeps)


def path_scores(model, q, v, scene, dt, substeps):
    q_path = positions(q, v, dt, substeps)
    features = torch.cat((q_path.sin(), q_path.cos()), dim=-1)
    pos = F.linear(features, model.first.weight[:, :12], model.first.bias)
    if scene is None:
        return model.last(pos.tanh()).squeeze(-1).amin(dim=1)
    ctx = F.linear(contexts(scene), model.first.weight[:, 12:])
    return model.last((pos[:, :, None, :] + ctx[:, None, :, :]).tanh()).squeeze(-1).amin(dim=1)


def take(data, idx):
    q, v, scene, contact = data
    return q[idx], v[idx], None if scene is None else scene[idx], contact[idx]


def train(model, data, dt, epochs, batch_size, seed):
    q, _, scene, contact = data
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator(device=q.device).manual_seed(seed)
    fraction = contact.float().mean()
    # Class-balanced loss keeps rare contact pairs represented.
    safe_weight = (fraction / (1 - fraction)).clamp_max(1)
    for epoch in range(epochs):
        indices = torch.randperm(len(q), generator=gen, device=q.device)
        errors = []
        for idx in indices.split(batch_size):
            qs, v, ctx, hit = take(data, idx)
            score = path_scores(model, qs, v, ctx, dt, 1)
            target = ~hit if scene is None else ~hit.flatten(1, 2)
            weights = torch.where(target, safe_weight, 1)
            loss = F.binary_cross_entropy_with_logits(score, target.float(), weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            errors.append(loss.detach())
        print(
            f"epoch {epoch + 1}/{epochs}, loss={torch.stack(errors).mean().item():.6f}",
            file=sys.stderr,
            flush=True,
        )


def measure(model, data, dt, substeps, batch_size):
    with torch.inference_mode():
        out = []
        for idx in torch.arange(len(data[0]), device=data[0].device).split(batch_size):
            q, v, scene, _ = take(data, idx)
            out.append(path_scores(model, q, v, scene, dt, substeps).cpu())
    scores = torch.cat(out).numpy()
    hit = data[-1].cpu().numpy()
    if scores.ndim == 1:
        return scores, hit
    return scores.min(axis=1), hit.any(axis=(1, 2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--augment", type=Path)
    cli.add_argument("--existing-model", type=Path)
    cli.add_argument("--evaluate", type=Path, required=True)
    cli.add_argument("--calibrate", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--calibration", type=int, default=100_000)
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--hidden", type=int, default=80)
    cli.add_argument("--batch", type=int, default=512)
    cli.add_argument("--seed", type=int, default=6302)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    train_data = load_data(args.train, args.device)
    if args.augment:
        active = load_data(args.augment, args.device)
        train_data = tuple(
            None if old is None else torch.cat((old, add))
            for old, add in zip(train_data, active, strict=True)
        )
    val = load_data(args.evaluate, args.device)
    model = MarginNet(0 if train_data[2] is None else 40, args.hidden).to(args.device)
    limits = engine_limits()
    from rc_engine.embodiment import PHYSICS_DT

    if args.existing_model:
        weights = torch.load(args.existing_model, weights_only=True, map_location=args.device)
        model.load_state_dict(weights["state"])
    else:
        train(model, train_data, limits.dt, args.epochs, args.batch, args.seed)
    scores, collision = measure(model, val, limits.dt, round(limits.dt / PHYSICS_DT), args.batch)
    split = args.calibration
    if args.calibrate:
        a, b = measure(
            model,
            load_data(args.calibrate, args.device),
            limits.dt,
            round(limits.dt / PHYSICS_DT),
            args.batch,
        )
        calibration_events = a[b]
        calibration_count = len(a)
        split = 0
    else:
        calibration_events = scores[:split][collision[:split]]
        calibration_count = split
    if not len(calibration_events) or len(scores) <= split:
        cli.error("the calibration and holdout must be nonempty, with unsafe calibration events")
    threshold = float(calibration_events.max())
    summary = event_summary(scores[split:], collision[split:], threshold, 0.95)
    report = {
        "train_count": len(train_data[0]),
        "calibration_count": calibration_count,
        "calibration_collisions": len(calibration_events),
        "threshold": threshold,
        "holdout": summary,
    }
    torch.save(
        {
            "state": model.cpu().state_dict(),
            "threshold": threshold,
            "report": report,
            "dt": limits.dt,
            "acceleration": UR12E_Q_DDOT_MAX.tolist(),
        },
        args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
