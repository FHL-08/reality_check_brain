"""Quotient pose mixtures, their calibration, and calibrated Bernoulli measurements.

Every calibrated quantity comes from brain/perception/measurement.json, fitted by
scripts.perception_round5_eval on seed-disjoint simulator scenes. A missing model or a missing
key raises; nothing falls back to unit scales, raw existence or an older detector.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit, logsumexp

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
        b = b if a@b >= 0 else -b  # the washer's axis has no sign
        n = np.cross(a, b)
        s = np.linalg.norm(n)
        r = n * (np.arctan2(s, a@b) / s) if s > 1e-12 else np.zeros(3)
    else:
        rot = Rotation.from_matrix(pose[:3, :3]) * Rotation.from_matrix(truth[:3, :3] @ symmetry(kind)).inv()
        r = rot.as_rotvec()[np.argmin(rot.magnitude())]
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


def reliability_features(p, n):
    return np.array([1., logit(np.clip(p, 1e-9, 1-1e-9)), np.log(n)])


def symmetry(kind):
    """Rotations that map the CAD part onto itself. The bolt's hex head gives C6 about X but no flip
    (head and tip differ). A chamfered hex nut is also symmetric under a half turn about a
    perpendicular axis (D6, 12 elements); the washer's axis sign is irrelevant (O(2), handled on RP2)."""
    if kind == "bolt":
        return Rotation.create_group("C6", axis="X").as_matrix()
    c6 = Rotation.create_group("C6", axis="Z").as_matrix()
    return np.concatenate([c6, c6 @ Rotation.from_euler("x", np.pi).as_matrix()])


def directed(kind):
    """An insertion direction exists only where the part is not flip-symmetric."""
    return kind == "bolt"


def mode_logpdf(mode, kind, poses):
    """Log density of poses (N,4,4) under one Gaussian mode in translation and Cayley rotation
    coordinates, summed over symmetry aliases, on SO(3)/C6 or S2 for the washer."""
    P = np.asarray(mode["pose"]); poses = np.asarray(poses)
    B = tangent_basis(P, kind)
    C = B.T @ np.asarray(mode["covariance"]) @ B
    L = np.linalg.cholesky(C)
    dt = poses[:, :3, 3] - P[:3, 3]
    if kind == "washer":
        a = P[:3, 2]
        r = []
        for b in (poses[:, :3, 2], -poses[:, :3, 2]):  # both signs of the axis are one state (RP2)
            cross = np.cross(a, b); s = np.linalg.norm(cross, axis=1)
            # Exactly antiparallel axes have no cross product: the turn is pi about any perpendicular.
            cross = np.where((s > 1e-12)[:, None], cross, P[:3, 0]); s = np.maximum(s, 1e-12)
            r.append(cross * (np.arctan2(s, b @ a) / s)[:, None])
        r = np.stack(r, axis=1)
    else:
        R = poses[:, None, :3, :3] @ symmetry(kind) @ P[:3, :3].T
        r = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(len(poses), -1, 3)
    angle = np.linalg.norm(r, axis=-1)
    u = r * (np.tan(angle/2) / np.maximum(angle/2, 1e-30))[..., None]
    d = np.concatenate([np.broadcast_to(dt[:, None, :], u.shape), u], axis=-1) @ B
    q = np.square(np.linalg.solve(L, d.reshape(-1, len(L)).T).T).sum(1).reshape(d.shape[:2])
    # Haar volume (SO(3)) and area (S2) give the inverse Cayley Jacobian sec^4(theta/2).
    return (logsumexp(-q/2 - 4*np.log(np.maximum(np.cos(angle/2), 1e-16)), axis=1)
            - np.log(np.diag(L)).sum() - len(L)*np.log(2*np.pi)/2)


def mixture_logpdf(modes, kind, poses):
    return logsumexp([np.log(max(m["weight"], 1e-300)) + mode_logpdf(m, kind, poses) for m in modes], axis=0)


def block_scale(scale):
    """Per-coordinate standard-deviation multipliers for a scalar or (translation, rotation) scale."""
    k = np.broadcast_to(np.asarray(scale, float), (2,))
    return np.repeat(np.sqrt(k), 3)


def scaled_covariance(C, S, scale):
    """Shared part S untouched; local part C - S scaled per block (translation, rotation)."""
    d = block_scale(scale)
    return S + (C - S)*np.outer(d, d)


def mixture_sample(modes, kind, normals, uniforms, scale=1.):
    """Reparameterised draws: fixed standard normals (N,6) and uniforms (N,) choose mode and offset.
    `scale` multiplies every local (non-shared) covariance block, as the tail calibration does."""
    weights = np.array([m["weight"] for m in modes])
    choice = np.minimum(np.searchsorted(np.cumsum(weights) / weights.sum(), uniforms), len(modes) - 1)
    out = np.empty((len(uniforms), 4, 4))
    for i, m in enumerate(modes):
        idx = choice == i
        P = np.asarray(m["pose"]); B = tangent_basis(P, kind)
        C = np.asarray(m["covariance"]); S = np.asarray(m["shared_covariance"])
        L = np.linalg.cholesky(B.T @ scaled_covariance(C, S, scale) @ B)
        delta = normals[idx, :B.shape[1]] @ L.T @ B.T
        k = np.linalg.norm(delta[:, 3:], axis=1)
        out[idx] = P
        out[idx, :3, 3] += delta[:, :3]
        out[idx, :3, :3] = Rotation.from_rotvec(delta[:, 3:] * (2*np.arctan(k/2) / np.maximum(k, 1e-30))[:, None]
                                                ).as_matrix() @ P[:3, :3]
    return out


def scaled(modes, scale):
    """Modes with every local (non-shared) covariance block multiplied by `scale`."""
    return [dict(m, covariance=scaled_covariance(np.asarray(m["covariance"]), np.asarray(m["shared_covariance"]),
                                                 scale).tolist()) for m in modes]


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
        terms.append(np.log(max(w, 1e-300)) - theta**2/(2*sigma**2) - 2*np.log(sigma) - np.log(2*np.pi))
    return -logsumexp(terms, axis=0)


def calibrate_object(o, model=None):
    """Publish one raw object: tail-calibrated local covariance, axis sets and existence.
    The collision-tail multipliers are separate for translation and rotation (two numbers per cell)."""
    model = calibration() if model is None else model
    scales, tail, existence, sets = require(model, "scales", "tail", "existence", "axis_sets")
    n = len(o["views"])
    kind = o["object_type"]
    for m in o["pose_modes"]:
        keys = hierarchy(kind, n, m["label"])
        k = np.asarray(tail[cell(tail, keys[:3])], float)
        if k.shape != (2,) or not np.all(np.isfinite(k) & (k > 0)):
            raise ValueError(f"tail cell needs finite positive (translation, rotation) multipliers, got {k}")
        d = np.repeat(np.sqrt(scales[cell(scales, keys)]), 3)*block_scale(k)
        base = np.asarray(m["covariance"])
        # Calibrate local error only. Do not inflate the shared side-camera contribution twice.
        shared = np.asarray(m["shared_covariance"])
        C = (base-shared)*np.outer(d, d) + shared
        m["covariance"] = ((C+C.T)*.5).tolist()
    o["pose_covariance"] = np.asarray(o["pose_modes"][0]["covariance"])
    o["existence_probability"] = float(expit(reliability_features(o["raw_existence"], n) @ existence))
    keys = hierarchy(kind, n, "")[:3]
    o["axis_sets"] = {task: dict(threshold=sets[task][cell(sets[task], keys)], directed=task == "insertion" and directed(kind),
                                 components=[dict(axis=a.tolist(), sigma=s, weight=w) for a, s, w in axis_components(o)])
                      for task in ("grasp", "insertion")}
    return o
