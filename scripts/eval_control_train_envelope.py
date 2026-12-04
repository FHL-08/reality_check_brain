"""Fit and calibrate a differentiable braking envelope from independent MuJoCo labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_control_sca_calibration import event_summary
from eval_control_env_labels import environment_arrays
from scipy.special import logit

from brain.control.braking import torch_braking_positions
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
from brain.control.learned_envelope import MarginNet


class Rollouts(NamedTuple):
    q: torch.Tensor
    rate: torch.Tensor
    scene: torch.Tensor | None
    contact: torch.Tensor
    plant_path: torch.Tensor | None
    opening: torch.Tensor | None


def load_data(path, device, *, self_collision=False, canonical_symmetry=False):
    with np.load(path) as data:
        q = torch.as_tensor(data["q"], device=device, dtype=torch.float32)
        v = torch.as_tensor(data["qdot"], device=device, dtype=torch.float32)
        if "scene" in data and not self_collision:
            values, hits = environment_arrays(data, canonical_symmetry=canonical_symmetry)
            scene = torch.as_tensor(values, device=device)
        else:
            scene, hits = None, data["self_collision" if self_collision else "collision"]
        contact = torch.as_tensor(hits, device=device)
        plant = torch.as_tensor(data["path"], device=device) if "path" in data else None
        aperture_key = "aperture_m" if "aperture_m" in data else "opening"
        opening = torch.as_tensor(data[aperture_key], device=device) if plant is not None else None
    return Rollouts(q, v, scene, contact, plant, opening)


def contexts(scene, groups=len(ARM_CONTACT_GROUPS)):
    if scene is None:
        return None
    o = scene.shape[1]
    l = groups
    kinds = len(SCENE_TYPES)
    types = [0, 1] + list(range(2, kinds)) * ((o - 2) // (kinds - 2))
    if len(types) != o:
        raise ValueError("each sampled scene must contain a table, a fixture and whole sets of parts")
    ident = torch.cat(
        (
            torch.eye(l, device=scene.device)[None, :, :].expand(o, l, l),
            torch.eye(kinds, device=scene.device)[types, None, :].expand(o, l, kinds),
        ),
        dim=-1,
    )
    return torch.cat(
        (ident[None].expand(len(scene), o, l, kinds + l), scene[:, :, None, :].expand(-1, -1, l, -1)), dim=-1
    ).flatten(1, 2)


def positions(q, v, dt, substeps):
    a = torch.as_tensor(UR12E_Q_DDOT_MAX, dtype=q.dtype, device=q.device)
    ticks = 1 + int(np.ceil(engine_limits().joint_step_cap / dt**2 / UR12E_Q_DDOT_MAX.min()))
    return torch_braking_positions(q, v, dt * a, dt, ticks, substeps)


def trajectory_scores(model, q_path, ctx, opening=None):
    features = torch.cat((q_path.sin(), q_path.cos()), dim=-1)
    pos = F.linear(features, model.first.weight[:, :12], model.first.bias)
    if opening is not None:
        pos = pos + opening[:, :, None] * model.first.weight[:, -1]
    if ctx is None:
        return model.last(pos.tanh()).squeeze(-1).amin(dim=1)
    hidden_context = F.linear(ctx, model.first.weight[:, 12 : 12 + ctx.shape[-1]])
    return model.last((pos[:, :, None, :] + hidden_context[:, None, :, :]).tanh()).squeeze(-1).amin(dim=1)


def path_scores(model, q, v, scene, dt, substeps, *, plant_path=None, opening=None, groups=len(ARM_CONTACT_GROUPS)):
    q_path = positions(q, v, dt, substeps) if plant_path is None else plant_path
    return trajectory_scores(model, q_path, contexts(scene, groups), opening)


def train(model, data, dt, substeps, epochs, batch_size, seed, *, role_balanced=False):
    q, v, scene, contact, plant, opening = data
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator(device=q.device).manual_seed(seed)
    flattened = contact if scene is None else contact.flatten(1, 2)
    if role_balanced:
        # Jeffreys smoothing keeps the positive weight finite for a role
        # with no observed contact. Rare contact roles get equal class mass.
        fraction = (flattened.sum(dim=0) + 0.5) / (len(flattened) + 1)
        safe_weight = 0.5 / (1 - fraction)
        contact_weight = 0.5 / fraction
    else:
        fraction = contact.float().mean()
        safe_weight = (fraction / (1 - fraction)).clamp_max(1)
        contact_weight = 1
    for epoch in range(epochs):
        indices = torch.randperm(len(q), generator=gen, device=q.device)
        errors = []
        for idx in indices.split(batch_size):
            ctx = None if scene is None else scene[idx]
            path = None if plant is None else plant[idx, ::substeps]
            aperture = None if opening is None else opening[idx, ::substeps]
            score = path_scores(model, q[idx], v[idx], ctx, dt, 1, plant_path=path, opening=aperture,
                                groups=contact.shape[-1])
            hit = contact[idx]
            target = ~hit if scene is None else ~hit.flatten(1, 2)
            weights = torch.where(target, safe_weight, contact_weight)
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
    q, v, scene, contact, plant, opening = data
    with torch.inference_mode():
        out = []
        for idx in torch.arange(len(q), device=q.device).split(batch_size):
            ctx = None if scene is None else scene[idx]
            path = None if plant is None else plant[idx]
            aperture = None if opening is None else opening[idx]
            out.append(path_scores(model, q[idx], v[idx], ctx, dt, substeps, plant_path=path, opening=aperture,
                                   groups=contact.shape[-1]).cpu())
    scores = torch.cat(out).numpy()
    hit = contact.cpu().numpy()
    if scores.ndim == 1:
        return scores, hit
    return scores.min(axis=1), hit.any(axis=(1, 2))


def measure_closed_loop(model, path, device, batch, threshold, self_collision, dynamic, brake_policy):
    with np.load(path) as data, torch.inference_mode():
        if str(data.get("brake_policy", "slew")) != brake_policy:
            raise ValueError("closed-loop traces use a different brake policy")
        q = torch.as_tensor(data["path"], device=device)
        opening = torch.as_tensor(data["opening"], device=device) if dynamic else None
        if self_collision:
            context = None
            contact = data["self_contact"]
        else:
            context = torch.as_tensor(data["context"], device=device)
            contact = data["environment_any_contact"]
            valid_pairs = torch.arange(context.shape[1], device=device) < torch.as_tensor(
                data["pair_count"], device=device
            )[:, None]
        scores = []
        for idx in torch.arange(len(q), device=device).split(batch):
            result = trajectory_scores(
                model, q[idx], None if context is None else context[idx],
                None if opening is None else opening[idx],
            )
            if context is not None:
                result = result.masked_fill(~valid_pairs[idx], torch.inf).amin(dim=1)
            scores.append(result.cpu().numpy())
        scores = np.concatenate(scores)
        accepted = scores > threshold
        near = accepted & (scores <= threshold + logit(0.55))
        return {
            "episodes": len(np.unique(data["episode"])),
            "snapshots": len(scores),
            "accepted": int(accepted.sum()),
            "false_viable": int((accepted & contact).sum()),
            "near_accepted": int(near.sum()),
            "near_false_viable": int((near & contact).sum()),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--augment", type=Path, action="append", default=[])
    cli.add_argument("--existing-model", type=Path)
    cli.add_argument("--closed-loop", type=Path, help="Independent brake paths produced by eval_control_cell")
    cli.add_argument("--self-collision", action="store_true", help="Use the self-collision field of dynamic records")
    cli.add_argument("--evaluate", type=Path, required=True, action="append")
    cli.add_argument("--calibrate", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--calibration", type=int, default=100_000)
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--hidden", type=int, default=80)
    cli.add_argument("--role-balanced", action="store_true")
    cli.add_argument("--batch", type=int, default=512)
    cli.add_argument("--seed", type=int, default=6302)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--canonical-symmetry", action="store_true")
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    inputs = [args.train, *args.augment, *args.evaluate]
    if args.calibrate:
        inputs.append(args.calibrate)
    protocols = set()
    for source in inputs:
        with np.load(source) as records:
            policy = str(records["brake_policy"]) if "brake_policy" in records else "slew"
            aperture_units = "metres" if "aperture_m" in records else "normalized"
            protocols.add((policy, aperture_units, bool(records.get("posterior_orientations", False)),
                           "payload_collision" in records, "scene_geometry" in records))
    if len(protocols) != 1:
        cli.error("training, calibration and evaluation must share brake, aperture and orientation protocols")
    brake_policy, aperture_units, posterior_orientations, held_part, scene_geometry = protocols.pop()
    train_data = load_data(args.train, args.device, self_collision=args.self_collision, canonical_symmetry=args.canonical_symmetry)
    dynamic = train_data.plant_path is not None
    for path in args.augment:
        active = load_data(path, args.device, self_collision=args.self_collision, canonical_symmetry=args.canonical_symmetry)
        if dynamic != (active.plant_path is not None):
            cli.error("training and augmentation must use the same trajectory label source")
        train_data = Rollouts(*(
            None if old is None else torch.cat((old, add))
            for old, add in zip(train_data, active, strict=True)
        ))
    val = [load_data(p, args.device, self_collision=args.self_collision, canonical_symmetry=args.canonical_symmetry) for p in args.evaluate]
    if any(dynamic != (population.plant_path is not None) for population in val):
        cli.error("training and evaluation must use the same trajectory label source")
    scene_dim = 0 if train_data.scene is None else contexts(train_data.scene[:1], train_data.contact.shape[-1]).shape[-1]
    model = MarginNet(scene_dim + int(dynamic), args.hidden).to(args.device)
    limits = engine_limits()
    from rc_engine.embodiment import PHYSICS_DT

    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY, UR_SERVO_DT

    dt = UR_SERVO_DT if brake_policy == SERVOJ_BRAKE_POLICY else limits.dt
    substeps = 1 if brake_policy == SERVOJ_BRAKE_POLICY else round(limits.dt / PHYSICS_DT)
    if args.existing_model:
        weights = torch.load(args.existing_model, weights_only=True, map_location=args.device)
        if weights.get("posterior_orientations", False) != posterior_orientations:
            cli.error("existing weights use a different orientation-estimate protocol")
        model.load_state_dict(weights["state"])
    train(
        model, train_data, dt, substeps, args.epochs, args.batch, args.seed,
        role_balanced=args.role_balanced,
    )
    evaluated = [measure(model, population, dt, substeps, args.batch) for population in val]
    scores, collision = evaluated[0]
    split = args.calibration
    if args.calibrate:
        calibration = load_data(args.calibrate, args.device, self_collision=args.self_collision, canonical_symmetry=args.canonical_symmetry)
        if dynamic != (calibration.plant_path is not None):
            cli.error("training and calibration must use the same trajectory label source")
        a, b = measure(model, calibration, dt, substeps, args.batch)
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
        "label_source": "dynamic" if dynamic else "kinematic",
        "brake_policy": brake_policy,
        "aperture_units": aperture_units,
    }
    for path, (values, labels) in zip(args.evaluate[1:], evaluated[1:], strict=True):
        report.setdefault("additional_holdouts", {})[path.name] = event_summary(values, labels, threshold, 0.95)
    if args.closed_loop:
        report["closed_loop"] = measure_closed_loop(
            model, args.closed_loop, args.device, args.batch, threshold, train_data.scene is None, dynamic, brake_policy
        )
    support = {}
    if dynamic:
        opening = train_data.opening
        support["aperture"] = torch.stack((opening.amin(), opening.amax())).reshape(2, 1).cpu()
        if train_data.scene is not None:
            scene = train_data.scene
            kinds = len(SCENE_TYPES)
            type_index = [0, 1] + list(range(2, kinds)) * ((scene.shape[1] - 2) // (kinds - 2))
            lower, upper = [], []
            for kind in range(kinds):
                values = scene[:, np.asarray(type_index) == kind]
                lower.append(values.amin(dim=(0, 1)))
                upper.append(values.amax(dim=(0, 1)))
            support["scene"] = torch.stack((torch.stack(lower), torch.stack(upper))).cpu()
    torch.save(
        {
            "state": model.cpu().state_dict(),
            "threshold": threshold,
            "report": report,
            "dt": dt,
            "acceleration": None if brake_policy == SERVOJ_BRAKE_POLICY else UR12E_Q_DDOT_MAX.tolist(),
            "training_support": support or None,
            "brake_policy": brake_policy,
            "aperture_units": aperture_units,
            "posterior_orientations": posterior_orientations,
            "held_part": held_part,
            "scene_geometry": scene_geometry,
            "canonical_symmetry": bool(args.canonical_symmetry),
        },
        args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
