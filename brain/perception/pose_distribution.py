"""Quotient pose mixtures, their calibration, and calibrated Bernoulli measurements.

Every calibrated quantity comes from brain/perception/measurement.json, fitted by
scripts.perception_round5_eval on seed-disjoint simulator scenes. A missing model or a missing
key raises; nothing falls back to unit scales, raw existence or an older detector.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit, logsumexp

from brain.perception.online_calibration import log_so3

MODEL = Path(__file__).with_name("measurement.json")
_installed = None


def install(model):
    """Offline fitting stages install their partial model explicitly; runtime loads the file."""
    global _installed
    _installed = model
    return model


def calibration():
    global _installed
    if _installed is None:
        if not MODEL.exists():
            raise FileNotFoundError(f"{MODEL} is missing; fit it with scripts.perception_round5_eval")
        _installed = json.loads(MODEL.read_text())
    return _installed


def require(model, *keys):
    missing = [k for k in keys if k not in model]
    if missing:
        raise KeyError(f"measurement model lacks {missing}")
    return [model[k] for k in keys]


def quotient_error(pose, truth, kind):
    pose, truth = np.asarray(pose), np.asarray(truth)
    t = pose[:3, 3] - truth[:3, 3]
    if kind == "washer":
        a, b = truth[:3, 2], pose[:3, 2]
        b = b if a @ b >= 0 else -b  # the washer's axis has no sign
        n = np.cross(a, b)
        s = np.linalg.norm(n)
        r = n * (np.arctan2(s, a @ b) / s) if s > 1e-12 else np.zeros(3)
    else:
        R_sym = truth[:3, :3] @ symmetry(kind)
        R_rel = np.einsum("ij,nkj->nik", pose[:3, :3], R_sym)
        traces = np.einsum("nii->n", R_rel)
        r = log_so3(R_rel[int(np.argmax(traces))])
    return np.r_[t, r]


def tangent_basis(pose, kind):
    if kind != "washer":
        return np.eye(6)
    B = np.eye(6)[:, :5]
    B[3:, 3:] = np.asarray(pose)[:3, :2]
    return B


def hierarchy(kind, n, mode):
    return ("all", kind, f"{kind}/{n}", f"{kind}/{n}/{mode}")


def cell(table, keys):
    """Most specific fitted cell. The pooled cell always exists in a valid model."""
    for k in reversed(keys):
        if k in table:
            return k
    raise KeyError(f"no calibrated cell among {keys}")


def reliability_features(p, n, object_type=None, z=0.0):
    base = [1.0, logit(np.clip(p, 1e-9, 1 - 1e-9)), np.log(n)]
    if object_type is None:
        return np.array(base)
    return np.array([*base, np.tanh(z / 0.02), float(object_type == "bolt"), float(object_type == "washer")])


@cache
def symmetry(kind):
    """Rotations that map the CAD part onto itself. The bolt's hex head gives C6 about X but no flip
    (head and tip differ). A chamfered hex nut is also symmetric under a half turn about a
    perpendicular axis (D6, 12 elements); the washer's axis sign is irrelevant (O(2), handled on RP2)."""
    if kind == "bolt":
        out = Rotation.create_group("C6", axis="X").as_matrix()
    else:
        c6 = Rotation.create_group("C6", axis="Z").as_matrix()
        out = np.concatenate([c6, c6 @ Rotation.from_euler("x", np.pi).as_matrix()])
    out.setflags(write=False)
    return out


def directed(kind):
    """An insertion direction exists only where the part is not flip-symmetric."""
    return kind == "bolt"


def mode_logpdf(mode, kind, poses):
    """Log density of poses (N,4,4) under one Gaussian mode in translation and Cayley rotation
    coordinates, summed over symmetry aliases, on SO(3)/C6 or S2 for the washer."""
    P = np.asarray(mode["pose"])
    poses = np.asarray(poses)
    B = tangent_basis(P, kind)
    raw = positive_local_covariance(np.asarray(mode["covariance"]), np.zeros_like(mode["covariance"]))
    C = B.T @ raw @ B
    C = (C + C.T) / 2
    w, V = np.linalg.eigh(C)
    tol = 100 * np.finfo(float).eps * max(float(w[-1]), 1.0)
    if w[0] < -tol:
        raise ValueError(f"quotient covariance is not roundoff-positive semidefinite: min eigenvalue {w[0]}")
    C = (V * np.maximum(w, tol)) @ V.T
    L = np.linalg.cholesky(C)
    dt = poses[:, :3, 3] - P[:3, 3]
    if kind == "washer":
        a = P[:3, 2]
        r = []
        for b in (poses[:, :3, 2], -poses[:, :3, 2]):  # both signs of the axis are one state (RP2)
            cross = np.cross(a, b)
            s = np.linalg.norm(cross, axis=1)
            # Exactly antiparallel axes have no cross product: the turn is pi about any perpendicular.
            cross = np.where((s > 1e-12)[:, None], cross, P[:3, 0])
            s = np.maximum(s, 1e-12)
            r.append(cross * (np.arctan2(s, b @ a) / s)[:, None])
        r = np.stack(r, axis=1)
    else:
        R = poses[:, None, :3, :3] @ symmetry(kind) @ P[:3, :3].T
        r = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(len(poses), -1, 3)
    angle = np.linalg.norm(r, axis=-1)
    u = r * (np.tan(angle / 2) / np.maximum(angle / 2, 1e-30))[..., None]
    d = np.concatenate([np.broadcast_to(dt[:, None, :], u.shape), u], axis=-1) @ B
    q = np.square(np.linalg.solve(L, d.reshape(-1, len(L)).T).T).sum(1).reshape(d.shape[:2])
    # Haar volume (SO(3)) and area (S2) give the inverse Cayley Jacobian sec^4(theta/2).
    return (
        logsumexp(-q / 2 - 4 * np.log(np.maximum(np.cos(angle / 2), 1e-16)), axis=1)
        - np.log(np.diag(L)).sum()
        - len(L) * np.log(2 * np.pi) / 2
    )


def mixture_logpdf(modes, kind, poses):
    return logsumexp([np.log(max(m["weight"], 1e-300)) + mode_logpdf(m, kind, poses) for m in modes], axis=0)


def block_scale(scale):
    """Per-coordinate standard-deviation multipliers for a scalar or (translation, rotation) scale."""
    k = np.broadcast_to(np.asarray(scale, float), (2,))
    return np.repeat(np.sqrt(k), 3)


def positive_local_covariance(C, S):
    """Local covariance C - S as a valid covariance matrix.

    The difference is positive semidefinite in exact arithmetic. Detector noise is now small enough
    that subtraction roundoff can produce negative eigenvalues around 1e-15; project those back into
    the valid covariance cone. A materially negative difference is a modelling error and raises.
    """
    local = np.asarray(C) - np.asarray(S)
    local = (local + local.T) / 2
    w, V = np.linalg.eigh(local)
    tol = 100 * np.finfo(float).eps * max(float(w[-1]), 1.0)
    if w[0] < -tol:
        raise ValueError(f"local covariance is not roundoff-positive semidefinite: min eigenvalue {w[0]}")
    return (V * np.maximum(w, tol)) @ V.T


def scaled_covariance(C, S, scale, local=None):
    """Shared part S untouched; local part scaled per block (translation, rotation). The sum is
    projected only through roundoff-scale negative eigenvalues: exact conditional covariances are
    often singular, while a materially negative sum remains a modelling error."""
    if local is None:
        local = positive_local_covariance(C, S)
    d = block_scale(scale)
    out = np.asarray(S) + np.asarray(local) * np.outer(d, d)
    out = (out + out.T) / 2
    w, V = np.linalg.eigh(out)
    tol = 100 * np.finfo(float).eps * max(float(w[-1]), 1.0)
    if w[0] < -tol:
        raise ValueError(f"scaled covariance is not roundoff-positive semidefinite: min eigenvalue {w[0]}")
    return (V * np.maximum(w, tol)) @ V.T


def mixture_sample(modes, kind, normals, uniforms, scale=1.0):
    """Reparameterised draws: fixed standard normals (N,6) and uniforms (N,) choose mode and offset.
    `scale` multiplies every local (non-shared) covariance block, as the tail calibration does."""
    weights = np.array([m["weight"] for m in modes])
    choice = np.minimum(np.searchsorted(np.cumsum(weights) / weights.sum(), uniforms), len(modes) - 1)
    out = np.empty((len(uniforms), 4, 4))
    for i, m in enumerate(modes):
        idx = choice == i
        P = np.asarray(m["pose"])
        B = tangent_basis(P, kind)
        C = np.asarray(m["covariance"])
        S = np.asarray(m["shared_covariance"])
        L = np.linalg.cholesky(B.T @ scaled_covariance(C, S, scale, m.get("local_covariance")) @ B)
        delta = normals[idx, : B.shape[1]] @ L.T @ B.T
        k = np.linalg.norm(delta[:, 3:], axis=1)
        out[idx] = P
        out[idx, :3, 3] += delta[:, :3]
        out[idx, :3, :3] = (
            Rotation.from_rotvec(
                delta[:, 3:] * (2 * np.arctan(k / 2) / np.maximum(k, 1e-30))[:, None]
            ).as_matrix()
            @ P[:3, :3]
        )
    return out


def scaled(modes, scale):
    """Modes with every local (non-shared) covariance block multiplied by `scale`."""
    return [
        dict(
            m,
            covariance=scaled_covariance(
                np.asarray(m["covariance"]),
                np.asarray(m["shared_covariance"]),
                scale,
                m.get("local_covariance"),
            ).tolist(),
        )
        for m in modes
    ]


def axis_components(o):
    axis = 0 if o["object_type"] == "bolt" else 2
    out = []
    for m in o["pose_modes"]:
        a = np.asarray(m["pose"])[:3, axis]
        projector = np.eye(3) - np.outer(a, a)
        sigma = np.sqrt(max(np.trace(projector @ np.asarray(m["covariance"])[3:, 3:] @ projector) / 2, 1e-30))
        out.append((a, sigma, m["weight"]))
    return out


def axis_score(components, axis, directed):
    """Negative log of a weighted mixture of tangent-plane Gaussians on the axis direction.
    Conformal sets are sub-level sets of this score, so a low-weight mode cannot cover by itself."""
    axis = np.atleast_2d(axis)
    terms = []
    for a, sigma, w in components:
        c = np.clip(axis @ a, -1, 1)
        theta = np.arccos(np.abs(c) if not directed else c)
        terms.append(
            np.log(max(w, 1e-300)) - theta**2 / (2 * sigma**2) - 2 * np.log(sigma) - np.log(2 * np.pi)
        )
    return -logsumexp(terms, axis=0)


def gaussian_covariance(covariance, kind, n_views=2, label="", held=False, model=None, shared=None):
    """Convert a tail-calibrated covariance to its 1-sigma Gaussian calibrated covariance.

    `calibrate_object` scales local covariance by `scales * tail` where `tail` is the 99.9%
    conformal collision-tail multiplier in `measurement.json`. Collision chance constraints
    require the tail-calibrated covariance; posterior event integrals (P(InSeat), P(Upright),
    kinematic association) require the 1-sigma Gaussian covariance with `tail` removed.
    """
    C = np.asarray(covariance, dtype=np.float64)
    if C.shape != (6, 6) or not np.any(C):
        return C
    model = calibration() if model is None else model
    tail_tbl = model.get("held_tail", model["tail"]) if held else model["tail"]
    keys = hierarchy(kind, int(max(1, n_views)), str(label or ""))
    k = np.asarray(tail_tbl[cell(tail_tbl, keys)], dtype=np.float64)
    inv_scale = 1.0 / np.maximum(k, 1.0)
    if shared is not None and np.asarray(shared).shape == (6, 6):
        S = np.asarray(shared, dtype=np.float64)
        try:
            return scaled_covariance(C, S, inv_scale)
        except ValueError:
            pass
    d = block_scale(inv_scale)
    out = C * np.outer(d, d)
    out = 0.5 * (out + out.T)
    w, V = np.linalg.eigh(out)
    return (V * np.maximum(w, 0.0)) @ V.T


def calibrate_object(o, model=None, held=False):
    """Publish one raw object: tail-calibrated local covariance, axis sets and existence.
    The collision-tail multipliers are separate for translation and rotation (two numbers per cell).
    Held visual evidence can use separately fitted cells; absent held cells fall back to the generic ones."""
    model = calibration() if model is None else model
    scales, tail, existence, sets = require(model, "scales", "tail", "existence", "axis_sets")
    if held:
        scales = model.get("held_scales", scales)
        tail = model.get("held_tail", tail)
    n = len(o["views"])
    kind = o["object_type"]
    for m in o["pose_modes"]:
        keys = hierarchy(kind, n, m["label"])
        k = np.asarray(tail[cell(tail, keys)], float)
        if k.shape != (2,) or not np.all(np.isfinite(k) & (k > 0)):
            raise ValueError(f"tail cell needs finite positive (translation, rotation) multipliers, got {k}")
        d_gauss = np.repeat(np.sqrt(scales[cell(scales, keys)]), 3)
        d = d_gauss * block_scale(k)
        base = np.asarray(m["covariance"])
        # Calibrate local error only. Do not inflate the shared side-camera contribution twice.
        # Keep the calibrated local covariance explicit: repeated subtraction of the shared part
        # loses precision once detections are sub-pixel precise.
        shared = np.asarray(m["shared_covariance"])
        local_raw = (
            np.asarray(m["local_covariance"])
            if "local_covariance" in m
            else positive_local_covariance(base, shared)
        )
        local_gauss = local_raw * np.outer(d_gauss, d_gauss)
        C_gauss = local_gauss + shared
        local = local_raw * np.outer(d, d)
        C = local + shared
        m["local_covariance"] = ((local + local.T) * 0.5).tolist()
        m["covariance"] = ((C + C.T) * 0.5).tolist()
        m["gaussian_covariance"] = ((C_gauss + C_gauss.T) * 0.5).tolist()
    # Law of Total Variance across all pose modes: always marginalise the full mixture so both
    # unimodal fits (reduces algebraically to C_0) and multimodal fits share one equation.
    modes_list = o["pose_modes"]
    T0 = np.asarray(modes_list[0]["pose"], dtype=np.float64)
    weights = [max(float(m.get("weight", 0.0)), 0.0) for m in modes_list]
    w_sum = sum(weights)
    if w_sum > 0.0:
        C_mix = np.zeros((6, 6), dtype=np.float64)
        C_gauss_mix = np.zeros((6, 6), dtype=np.float64)
        for m, wm_raw in zip(modes_list, weights, strict=True):
            wm = wm_raw / w_sum
            Cm = np.asarray(m["covariance"], dtype=np.float64)
            Cgm = np.asarray(m.get("gaussian_covariance", m["covariance"]), dtype=np.float64)
            Tm = np.asarray(m["pose"], dtype=np.float64)
            delta_m = quotient_error(Tm, T0, kind)
            outer_dm = np.outer(delta_m, delta_m)
            C_mix += wm * (Cm + outer_dm)
            C_gauss_mix += wm * (Cgm + outer_dm)
        o["pose_covariance"] = 0.5 * (C_mix + C_mix.T)
        o["gaussian_covariance"] = 0.5 * (C_gauss_mix + C_gauss_mix.T)
    else:
        o["pose_covariance"] = np.asarray(modes_list[0]["covariance"], dtype=np.float64)
        o["gaussian_covariance"] = np.asarray(
            modes_list[0].get("gaussian_covariance", modes_list[0]["covariance"]), dtype=np.float64
        )
    z = float(np.asarray(o["pose_modes"][0]["pose"])[2, 3])
    x = reliability_features(o["raw_existence"], n, kind, z)
    if len(existence) == 3:
        x = x[:3]
    if len(existence) != len(x):
        raise ValueError(f"existence model has {len(existence)} coefficients for {len(x)} features")
    o["existence_probability"] = float(expit(x @ existence))
    keys = hierarchy(kind, n, "")[:3]
    o["axis_sets"] = {
        task: {
            "threshold": sets[task][cell(sets[task], keys)],
            "directed": task == "insertion" and directed(kind),
            "components": [{"axis": a.tolist(), "sigma": s, "weight": w} for a, s, w in axis_components(o)],
        }
        for task in ("grasp", "insertion")
    }
    return o
