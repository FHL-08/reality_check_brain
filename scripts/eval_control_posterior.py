"""Verify coverage of the admitted pose feature support on independent Gaussian draws."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.control.env_viability import (
    POSTERIOR_COMPARISON_SLOTS,
    POSTERIOR_EPISODE_TAIL,
    POSTERIOR_TRANSITION_TAIL,
    posterior_radius,
)
from brain.control.learned_envelope import load_envelope
from scripts.eval_control_legacy import DEFAULT_ENV_ENVELOPE_PATH


def measure(samples: int, seed: int, correlated: bool) -> dict:
    envelope = load_envelope(str(DEFAULT_ENV_ENVELOPE_PATH))
    # 12 joint features and 10 categorical context features precede the pose.
    weights = envelope.net.first.weight.detach().numpy()[:, 22:31]
    translation, rotation = weights[:, :3], weights[:, 3:].reshape(-1, 2, 3)
    k = posterior_radius(6)
    rng = np.random.default_rng(seed)
    misses = 0
    sizes = range(0, samples, 4096)
    for i in sizes:
        n = min(4096, samples - i)
        sigma = np.hstack(
            (
                np.repeat(rng.uniform(0.002, 0.006, (n, 1)), 3, axis=1),
                np.repeat(np.deg2rad(rng.uniform(1, 3, (n, 1))), 3, axis=1),
            )
        )
        if correlated:
            raw = rng.normal(size=(n, 6, 6))
            raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
            factor = raw * sigma[..., None]
        else:
            factor = np.eye(6)[None] * sigma[..., None]
        covariance = factor @ factor.transpose(0, 2, 1)
        noise = rng.normal(size=(n, 2, 6)) @ factor.transpose(0, 2, 1)
        R = Rotation.from_rotvec(noise[..., 3:].reshape(-1, 3)).as_matrix().reshape(n, 2, 3, 3)
        features = R[..., :2].swapaxes(-2, -1).reshape(n, 2, 6)
        actual = np.concatenate((noise[:, 1, :3] - noise[:, 0, :3], features[:, 1] - features[:, 0]), axis=1)
        actual = actual @ weights.T
        angular = np.cross(R[:, 0, None, :, :2].swapaxes(-2, -1), rotation[None]).sum(axis=2)
        J = np.concatenate((np.broadcast_to(translation, angular.shape), angular), axis=-1)
        sigma_linear = np.sqrt(np.maximum(0, np.einsum("nhi,nij,nhj->nh", J, covariance, J)))
        angular_variance = np.linalg.eigvalsh(covariance[:, 3:, 3:])[:, -1]
        bounds = np.sqrt(2) * k * (
            sigma_linear + k * angular_variance[:, None] * np.linalg.norm(rotation, axis=2).sum(axis=1)
        )
        misses += int(np.count_nonzero(np.any(np.abs(actual) > bounds, axis=1)))
    upper = float(beta.ppf(0.95, misses + 1, samples - misses)) if misses < samples else 1.0
    return {"samples": samples, "outside_support": misses, "95pct_upper": upper}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=830196)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("need at least one draw")
    print(
        json.dumps(
            {
                "posterior_k": posterior_radius(6),
                "analytic_episode_upper": POSTERIOR_EPISODE_TAIL,
                "comparison_slots": POSTERIOR_COMPARISON_SLOTS,
                "analytic_per_comparison_upper": POSTERIOR_TRANSITION_TAIL,
                "diagonal": measure(args.samples, args.seed, False),
                "full_covariance": measure(args.samples, args.seed + 1, True),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
