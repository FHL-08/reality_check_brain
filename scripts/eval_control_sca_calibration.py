"""Calibrate the shipped SCA score against official MuJoCo discrete braking labels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.control.braking import brake
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits


def sample_sca_model(q, rate, device):
    import torch

    from brain.control.viability_models import SelfCollisionViabilityModel

    model = SelfCollisionViabilityModel(device=device)
    with torch.inference_mode():
        return np.concatenate(
            [
                model.net(
                    torch.as_tensor(q[start : start + 2048], dtype=torch.float32, device=device),
                    torch.as_tensor(rate[start : start + 2048], dtype=torch.float32, device=device),
                )
                .cpu()
                .numpy()
                for start in range(0, len(q), 2048)
            ]
        ), model.gamma_thr


def label_block(spec):
    index, count, seed = spec
    from rc_engine.embodiment import HOME_Q, PHYSICS_DT, robot_spec

    limits = engine_limits()
    model = robot_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME_Q
    data.ctrl[:6] = HOME_Q
    for _ in range(40):
        mujoco.mj_step(model, data)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    q = rng.uniform(limits.joint_min, limits.joint_max, (count, 6))
    near = (np.arange(count) % 2) == 0
    q[near] = np.clip(
        np.asarray(HOME_Q) + rng.normal(0, 0.75, (np.count_nonzero(near), 6)),
        limits.joint_min,
        limits.joint_max,
    )
    rates = rng.uniform(-1.0, 1.0, q.shape) * limits.joint_step_cap / limits.dt
    collision = np.zeros(count, dtype=bool)
    slew = limits.dt * UR12E_Q_DDOT_MAX
    substeps = round(limits.dt / PHYSICS_DT)

    def hits(angles):
        data.qpos[:6] = angles
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        return any(contact.dist < 0 for contact in data.contact)

    for i, (angles, current_rate) in enumerate(zip(q, rates, strict=True)):
        hit = hits(angles)
        while not hit:
            current_rate = brake(current_rate, slew)
            if not np.any(current_rate):
                break
            for _ in range(substeps):
                angles = angles + PHYSICS_DT * current_rate
                if hits(angles):
                    hit = True
                    break
        collision[i] = hit
    return q, rates, collision


def event_summary(scores, collision, threshold, confidence):
    viable = scores > threshold
    n = len(scores)
    accepted = int(np.count_nonzero(viable))
    false_viable = int(np.count_nonzero(viable & collision))
    return {
        "samples": n,
        "physical_collisions": int(np.count_nonzero(collision)),
        "accepted": accepted,
        "false_viable": false_viable,
        "false_viable_joint_rate_upper": binomial_upper(false_viable, n, confidence),
        "false_viable_given_acceptance_upper": binomial_upper(false_viable, accepted, confidence),
    }


def binomial_upper(events, trials, confidence):
    if trials == 0:
        return None
    return 1.0 if events == trials else float(beta.ppf(confidence, events + 1, trials - events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=int, default=50_000)
    parser.add_argument("--holdout", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=8203)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--records", type=Path)
    parser.add_argument("--labels-only", action="store_true")
    args = parser.parse_args()
    os.environ["RC_PACK_DIR"] = str(args.pack_dir.resolve())
    limits = engine_limits()

    block_size = 384
    counts = [
        min(block_size, args.calibration + args.holdout - i)
        for i in range(0, args.calibration + args.holdout, block_size)
    ]
    parts = []
    # The independent holdout never sets the threshold.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(label_block, ((i, n, args.seed) for i, n in enumerate(counts))):
            parts.append(result)
            if len(parts) % 32 == 0:
                print(f"{len(parts)}/{len(counts)} label blocks", file=sys.stderr, flush=True)
    q, v, collision = (np.concatenate(t) for t in zip(*parts, strict=True))
    if args.labels_only:
        if not args.records:
            parser.error("--labels-only requires --records")
        np.savez_compressed(args.records, q=q, qdot=v, collision=collision, calibration=args.calibration)
        return
    scores, original_threshold = sample_sca_model(q, v, args.device)
    split = args.calibration
    known_unsafe = scores[:split][collision[:split]]
    if not known_unsafe.size:
        raise RuntimeError("calibration contained no collision events")
    threshold = float(known_unsafe.max())
    held_scores, held_collision = scores[split:], collision[split:]
    result = {
        "pack": (args.pack_dir / "PUBLISHED_FROM").read_text().strip(),
        "seed": args.seed,
        "population": "equal joint-uniform and Gaussian HOME proposals, open tool",
        "dt": limits.dt,
        "acceleration": UR12E_Q_DDOT_MAX.tolist(),
        "confidence": 0.95,
        "calibration_samples": split,
        "calibration_collisions": len(known_unsafe),
        "old_threshold": original_threshold,
        "old_holdout": event_summary(held_scores, held_collision, original_threshold, 0.95),
        "calibrated_threshold": threshold,
        "calibrated_holdout": event_summary(held_scores, held_collision, threshold, 0.95),
    }
    if args.records:
        np.savez_compressed(args.records, q=q, qdot=v, collision=collision, score=scores, calibration=split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
