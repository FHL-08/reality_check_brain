"""Calibrate each nonexempt environment role independently on saved braking labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_control_sca_calibration import binomial_upper
from eval_control_train_envelope import load_data, path_scores

from brain.control.engine_limits import engine_limits
from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
from brain.control.learned_envelope import MarginNet
from brain.control.vpp_controller import DEFAULT_ENV_ENVELOPE_PATH


def scores(net, file, device) -> tuple[np.ndarray, np.ndarray]:
    q, v, scene, collision, plant, opening = load_data(file, device)
    lim = engine_limits()
    steps = round(lim.dt / lim.physics_dt)
    with torch.inference_mode():
        result = [
            path_scores(
                net, q[idx], v[idx], scene[idx], lim.dt, steps,
                plant_path=None if plant is None else plant[idx],
                opening=None if opening is None else opening[idx],
            ).cpu().numpy()
            for idx in torch.arange(len(q), device=q.device).split(64 if plant is not None else 512)
        ]
    return np.concatenate(result), collision.cpu().numpy().reshape(len(q), -1)


def pair_summaries(thresholds, calibration_contacts, held, held_contact, confidence):
    accepted = held > thresholds
    false = accepted & held_contact
    n = len(held)
    metrics = {}
    for i, (typ, group) in enumerate((typ, group) for typ in SCENE_TYPES for group in ARM_CONTACT_GROUPS):
        count = int(accepted[:, i].sum())
        events = int(false[:, i].sum())
        metrics[f"{typ}/{group}"] = {
            "threshold": float(thresholds[i]),
            "calibration_contacts": int(calibration_contacts[:, i].sum()),
            "heldout_contacts": int(held_contact[:, i].sum()),
            "accepted": count,
            "false_viable": events,
            "per_trial_upper_95pct": binomial_upper(events, n, 0.95),
            "given_acceptance_upper_95pct": binomial_upper(events, count, 0.95),
            "given_acceptance_joint_95pct": binomial_upper(events, count, confidence),
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_ENV_ENVELOPE_PATH, type=Path)
    parser.add_argument("--calibrate", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.calibrate.resolve() in {path.resolve() for path in args.holdout}:
        parser.error("calibration and holdout must be distinct")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    role_weight = checkpoint["state"]["first.weight"]
    net = MarginNet(role_weight.shape[1] - 12, role_weight.shape[0]).to(args.device).eval()
    net.load_state_dict(checkpoint["state"])
    fitted, fitted_contact = scores(net, args.calibrate, args.device)
    _, n_pairs = fitted.shape
    # Where calibration contains no unsafe examples the existing global
    # threshold remains the predeclared decision boundary.
    candidate = np.max(np.where(fitted_contact, fitted, -np.inf), axis=0)
    thresholds = np.maximum(checkpoint["threshold"], candidate)
    populations = {}
    confidence = 1 - 0.05 / (n_pairs * len(args.holdout))
    for path in args.holdout:
        held, contacts = scores(net, path, args.device)
        populations[path.name] = {
            "holdout_scene_count": len(held),
            "roles": pair_summaries(thresholds, fitted_contact, held, contacts, confidence),
        }
    checkpoint["pair_thresholds"] = thresholds.reshape(len(SCENE_TYPES), len(ARM_CONTACT_GROUPS)).tolist()
    checkpoint["pair_calibration"] = {
        "calibration_scene_count": len(fitted),
        **populations.pop(args.holdout[0].name),
    }
    if populations:
        checkpoint["pair_calibration"]["additional_holdouts"] = populations
    torch.save(checkpoint, args.output)
    print(json.dumps(checkpoint["pair_calibration"], indent=2))


if __name__ == "__main__":
    main()
