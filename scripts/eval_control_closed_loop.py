"""Score recorded plant brake paths at independent, frozen calibration cuts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from eval_control_dynamic import NEAR_THRESHOLD_LOGIT
from eval_control_train_envelope import trajectory_scores

from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
from brain.control.learned_envelope import MarginNet, interval_margin


def score_paths(report, models, traces):
    protocol = report["brake_policy"]
    groups, types = len(ARM_CONTACT_GROUPS), len(SCENE_TYPES)
    cuts = report["thresholds"]
    role_cuts = torch.tensor(cuts["role"], dtype=torch.double).reshape(types, groups)
    results = {kind: Counter() for kind in models}
    episodes = set()
    for kind, path in models.items():
        with path.open("rb") as artifact:
            if file_digest(artifact, "sha256").hexdigest() != report["model_sha256"][kind]:
                raise ValueError(f"{path} does not match the calibrated model")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights["brake_policy"] != protocol:
            raise ValueError(f"{path} uses a different brake protocol")
        hidden, inputs = weights["state"]["first.weight"].shape
        model = MarginNet(inputs - 12, hidden).double().eval()
        model.load_state_dict(weights["state"])
        support = weights["training_support"]

        for trace in traces:
            with np.load(trace) as data, torch.inference_mode():
                if str(data["pack"]) != report["pack"] or str(data["brake_policy"]) != protocol:
                    raise ValueError(f"{trace} does not match the calibration protocol")
                episodes.update(data["episode"])
                q = torch.tensor(data["path"], dtype=torch.double)
                aperture = torch.tensor(data["opening"], dtype=torch.double)
                aperture_ok = (interval_margin(aperture[..., None], *support["aperture"]) >= 0).all(dim=1)
                context = None
                if kind == "env":
                    context = torch.tensor(data["context"], dtype=torch.double)
                    link = context[..., :groups].argmax(dim=-1)
                    scene_type = context[..., groups : groups + types].argmax(dim=-1)
                    features = context[..., groups + types :]
                    lower, upper = support["scene"]
                    scene_ok = interval_margin(features, lower[scene_type], upper[scene_type]) >= 0
                    valid = torch.arange(context.shape[1]) < torch.tensor(data["pair_count"])[:, None]
                    in_support = aperture_ok & (scene_ok | ~valid).all(dim=1)
                    collided = torch.tensor(data["environment_any_contact"])
                else:
                    in_support = aperture_ok
                    collided = torch.tensor(data["self_contact"])
                scores = torch.cat([
                    trajectory_scores(model, q[idx], None if context is None else context[idx], aperture[idx])
                    for idx in torch.arange(len(q)).split(12)
                ])
                if context is None:
                    margin = scores - cuts["sca"]
                else:
                    margin = (scores - role_cuts[scene_type, link]).masked_fill(~valid, torch.inf).amin(dim=1)
                accepted = (margin > 0) & in_support
                near = accepted & (margin <= NEAR_THRESHOLD_LOGIT)
                results[kind].update(
                    snapshots=len(q), in_support=int(in_support.sum()), accepted=int(accepted.sum()),
                    false_viable=int((accepted & collided).sum()), near_accepted=int(near.sum()),
                    near_false_viable=int((near & collided).sum()),
                )
    return {"episodes": len(episodes), "band_logit": NEAR_THRESHOLD_LOGIT, "scores": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--env", required=True, type=Path)
    parser.add_argument("--sca", required=True, type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    results = score_paths(json.loads(args.calibration.read_text()), {"env": args.env, "sca": args.sca}, args.traces)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
