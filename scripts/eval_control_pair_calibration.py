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
    q, v, scene, collision = load_data(file, device)
    lim = engine_limits()
    steps = round(lim.dt / lim.physics_dt)
    with torch.inference_mode():
        result = [
            path_scores(net, a, b, c, lim.dt, steps).cpu().numpy()
            for a, b, c in zip(q.split(512), v.split(512), scene.split(512), strict=True)
        ]
    return np.concatenate(result), collision.cpu().numpy().reshape(len(q), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_ENV_ENVELOPE_PATH, type=Path)
    parser.add_argument("--calibrate", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.calibrate.resolve() == args.holdout.resolve():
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
    thresholds = np.where(np.isfinite(candidate), candidate, checkpoint["threshold"])
    held, held_contact = scores(net, args.holdout, args.device)
    accepted = held > thresholds
    false = accepted & held_contact
    n = len(held)
    metrics = {}
    for i, distinct in enumerate((typ, group) for typ in SCENE_TYPES for group in ARM_CONTACT_GROUPS):
        count = int(accepted[:, i].sum())
        events = int(false[:, i].sum())
        metrics["/".join(distinct)] = {
            "threshold": float(thresholds[i]),
            "calibration_contacts": int(fitted_contact[:, i].sum()),
            "heldout_contacts": int(held_contact[:, i].sum()),
            "accepted": count,
            "false_viable": events,
            "per_trial_upper_95pct": binomial_upper(events, n, .95),
            "given_acceptance_upper_95pct": binomial_upper(events, count, .95),
            "given_acceptance_joint_95pct": binomial_upper(events, count, 1 - .05 / n_pairs),
        }
    checkpoint["pair_thresholds"] = thresholds.reshape(len(SCENE_TYPES), len(ARM_CONTACT_GROUPS)).tolist()
    checkpoint["pair_calibration"] = {
        "calibration_scene_count": len(fitted), "holdout_scene_count": n, "roles": metrics,
    }
    torch.save(checkpoint, args.output)
    print(json.dumps(checkpoint["pair_calibration"], indent=2))


if __name__ == "__main__":
    main()
