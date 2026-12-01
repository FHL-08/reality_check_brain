"""Fit observation precision and missed-detection odds from labelled renders, never live images."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from brain.perception.keypoint_observations import Keypoints, fixture_points
from brain.perception.landmark_likelihood import LandmarkNoise

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "brain/perception/fixture_noise.json"


def fit_noise(scores, square, support, area, dimension=2):
    """Fit conditional inlier odds, isotropic pixel scale and tail weight by marginal MLE."""
    def nll(x):
        model = LandmarkNoise(*x[:2], *np.exp(x[2:]), dimension=dimension)
        odds, peak, tail = model.terms(scores, square, area)
        return np.sum(np.logaddexp(0, odds) - np.logaddexp(0, np.where(support, peak + tail, -np.inf)))

    opt = minimize(nll, [0, 1, np.log(2), 0], method="L-BFGS-B",
                   bounds=[(None, None), (0, None), (-6, 8), (-6, 8)])
    if not opt.success:
        raise RuntimeError(opt.message)
    return LandmarkNoise(*opt.x[:2], *np.exp(opt.x[2:]), dimension=dimension)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    detector = Keypoints(ROOT / "out/perception_models/keypoint_net")
    points = fixture_points(json.loads((ROOT / "assets/official/fixture/fixture_v3.json").read_text()))
    samples, files = [], []
    for path in sorted((ROOT / "out/perception_isaac").glob("*.npz")):
        with np.load(path) as f:
            if int(f["seed"]) != 1:
                continue
            T = np.linalg.solve(f["T_wc"], f["T_world_fixture"])
            xyz = points @ T[:3, :3].T + T[:3, 3]
            uv = (xyz @ f["K"].T)[:, :2] / xyz[:, 2:]
            detected, scores, _ = detector(f["rgb"])
            visible = (xyz[:, 2] > 0) & ((uv >= 0) & (uv < [640, 360])).all(axis=1)
            samples.append((scores, ((detected - uv)**2).sum(axis=1), visible))
            files.append(path.name)
    model = fit_noise(*map(np.concatenate, zip(*samples, strict=True)), 640 * 360)
    args.output.write_text(json.dumps({"renderer": "Isaac RTX", "files": files, "model": asdict(model)},
                                      indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
