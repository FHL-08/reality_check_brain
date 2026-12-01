"""Offline metrics for paired renders. No fitted model ever reads live simulator state."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from brain.perception.foundation_pose_adapter import PoseNoise
from brain.perception.metric_depth import MODEL, REVISION, MetricDepth

ROOT = Path(__file__).resolve().parents[1]


def fit_noise(rows):
    """MLE under an independent zero-mean isotropic Gaussian for translation and rotation.

    Magnitudes suffice, including for the historical (unsigned) GT-depth spike. Rotation
    is raw SO(3) geodesic error, so covariance includes symmetry-related ambiguity.
    """
    views = sorted({r["view"] for r in rows})
    sources = sorted({r["depth_source"] for r in rows})
    model = PoseNoise(views, sources, [])
    X = np.stack([model.features(r["mask_px"], r["view"], r["depth_source"]) for r in rows])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("unidentifiable view/source effects")
    norms = np.array([[r["refine_t_mm"] / 1000, np.deg2rad(r["refine_rot_deg"])] for r in rows])
    coeff = []
    for d in norms.T:
        # Centre both log area and intercept to condition the convex objective.
        Z = X.copy()
        Z[:, 1] -= X[:, 1].mean()
        offset = np.log(np.mean(d * d) / 3)

        def nll(beta, Z=Z, offset=offset, d=d):
            log_v = Z @ beta + offset
            q = d * d * np.exp(-log_v)
            return np.mean(3 * log_v + q) / 2, Z.T @ (3 - q) / (2 * len(Z))

        opt = minimize(nll, np.zeros(Z.shape[1]), jac=True, method="BFGS")
        if not opt.success:
            raise RuntimeError(opt.message)
        beta = opt.x
        beta[0] += offset - beta[1] * X[:, 1].mean()
        coeff.append(beta)
    return PoseNoise(views, sources, np.asarray(coeff).T.tolist())


def coverage(rows, model):
    d2 = []
    for r in rows:
        if r["view"] not in model.views or r["depth_source"] not in model.sources:
            raise ValueError("held-out stratum absent from training")
        cov = model.covariance(r["mask_px"], r["view"], r["depth_source"])
        d2.append(
            (r["refine_t_mm"] / 1000) ** 2 / cov[0, 0] + np.deg2rad(r["refine_rot_deg"]) ** 2 / cov[3, 3]
        )
    return {"n": len(rows), "within_95": float(np.mean(np.array(d2) <= chi2.ppf(0.95, 6)))}


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["part_type"], r["depth_source"]].append(r)
    return {
        f"{g[0]}/{g[1]}": {
            "n": len(items),
            **{
                k: np.percentile([r[k] for r in items], [50, 90]).tolist()
                for k in ("refine_adds_mm", "refine_t_mm", "refine_rot_deg")
            },
        }
        for g, items in sorted(groups.items())
    }


def pixel_stats(errors):
    out = {}
    for key, arrays in errors.items():
        d = np.concatenate(arrays) * 1000
        out[key] = {
            "n": len(d),
            "bias_mm": float(d.mean()),
            "mae_mm": float(np.abs(d).mean()),
            "median_abs_mm": float(np.median(np.abs(d))),
            "p90_abs_mm": float(np.percentile(np.abs(d), 90)),
        }
    return out


def depth_eval(directory, metric):
    errors = defaultdict(list)
    for file in sorted(directory.glob("*_0_*.npz")):
        with np.load(file) as f:
            if f["pose_index"] != 0:
                continue
            z = metric.predict(f["rgb"], f["K"])
            for key, mask in (("table", f["table"]), ("part", f["labels"] > 0)):
                errors[f"{f['view']}/{key}"].append(z[mask] - f["z"][mask])
    if not errors:
        raise ValueError(f"no captures at {directory}")
    return pixel_stats(errors)


def fit_report(rows):
    model = fit_noise(rows)
    out = {"model": asdict(model), "in_sample": coverage(rows, model), "held_out": []}
    for seed in sorted({r["seed"] for r in rows}):
        train = [r for r in rows if r["seed"] != seed]
        test = [r for r in rows if r["seed"] == seed]
        out["held_out"].append(dict(seed=seed, **coverage(test, fit_noise(train))))
    return out


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.input.is_dir():
        metric = MetricDepth(hf_hub_download(MODEL, "model.safetensors", revision=REVISION), "cpu")
        result = depth_eval(args.input, metric)
    else:
        rows = json.loads(args.input.read_text())["rows"]
        if args.input.name == "gt_depth.json":
            rows = [dict(r, depth_source="gt") for r in rows]
        result = fit_report(rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
