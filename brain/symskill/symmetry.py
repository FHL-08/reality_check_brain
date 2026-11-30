"""Mesh rotational symmetry analysis — geometry only, no labels.

Input meshes are the CONTACT geometry (brain.symskill.cell.contact_mesh_path): what the engine
actually collides with. Measured caveat, documented honestly: bolts analyse as SO2 with no flip
— the hex head barely breaks continuous symmetry under the chamfer metric because the
cyindrical shank dominates the surface sample (m16x50: incommensurate chamfer 0.683 mm vs
tolerance 0.703 mm; m30x100: 1.27 vs 1.38 mm). That thin margin is a property of the metric,
not evidence of true continuous symmetry.

Algorithm: area-weighted surface sample (fixed seed), candidate axes = principal inertia axes
through the volume centroid. For each axis, test rotations 2*pi/n for n = 2..12 plus two
incommensurate angles (pi*sqrt(2)/7·2pi style — angles whose ratio to 2pi is irrational) to
detect continuous symmetry. A transform counts as a symmetry when the symmetric mean chamfer
distance between the rotated and original sample is <= tol, where tol = 1% of the bounding-box
diagonal (a documented numerical constant of this method, not a tuning knob: it scales with the
mesh and is reported next to every measured chamfer value so the margin is visible).

order = the largest n whose generator passes; continuous (order None, SO2) when the
incommensurate tests pass. flip: a pi-rotation about an axis perpendicular to `axis` through
center is a symmetry. The axis with the highest order wins; ties prefer continuous.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

N_SAMPLES = 4000  # fixed sample count; mesh-independent density control is the area weighting
TOL_FRAC = 0.01  # documented numerical constant: chamfer tolerance as a fraction of bbox diagonal
MAX_ORDER = 12
# incommensurate test angles (irrational multiples of pi -> pass only for continuous symmetry)
INCOMMENSURATE = (math.pi * math.sqrt(2.0) / 3.0, math.pi / math.sqrt(5.0))
RNG_SEED = 0


@dataclass(frozen=True)
class Symmetry:
    center: np.ndarray  # (3,) point on the symmetry axis, object body frame (volume centroid)
    axis: np.ndarray  # (3,) unit, body frame
    order: int | None  # rotational order about axis: 1 = none, n, or None = continuous (SO2)
    flip: bool  # has a 2-fold rotation about an axis perpendicular to `axis` through center
    detail: dict | None = None  # measured chamfer margins per axis/angle (evidence)


def _sample(mesh: trimesh.Trimesh, n: int = N_SAMPLES) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=RNG_SEED)
    return np.asarray(pts, dtype=np.float64)


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )


def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean chamfer distance between point sets (scipy cKDTree)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    ta, tb = cKDTree(a), cKDTree(b)
    return float(0.5 * (ta.query(b)[0].mean() + tb.query(a)[0].mean()))


def _test_rotation(pts: np.ndarray, center: np.ndarray, axis: np.ndarray, angle: float) -> float:
    R = _rot(axis, angle)
    rot = (pts - center) @ R.T + center
    return _chamfer(pts, rot)


def analyze_mesh(path: str | Path, n_samples: int = N_SAMPLES) -> Symmetry:
    """Measure the rotational symmetry of one mesh. Cached per path."""
    return _analyze_cached(str(Path(path).resolve()), n_samples)


@lru_cache(maxsize=None)
def _analyze_cached(path_str: str, n_samples: int) -> Symmetry:
    mesh = trimesh.load(path_str, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh()
    pts = _sample(mesh, n_samples)
    center = np.asarray(mesh.center_mass if mesh.is_volume else mesh.centroid, dtype=np.float64)
    # principal inertia axes through the volume centroid
    inertia = np.asarray(mesh.moment_inertia, dtype=np.float64)
    eigval, eigvec = np.linalg.eigh(inertia)
    # scale invariance of tolerance: bounding-box diagonal
    diag = float(np.linalg.norm(mesh.bounding_box.extents))
    tol = TOL_FRAC * diag

    axes = [eigvec[:, i] / np.linalg.norm(eigvec[:, i]) for i in range(3)]
    detail: dict = {"tol": tol, "bbox_diag": diag, "axes": []}

    best: tuple[float, np.ndarray, int | None, list] | None = None  # (rank, axis, order, margins)
    for ai, axis in enumerate(axes):
        margins = []
        continuous = True
        for ang in INCOMMENSURATE:
            c = _test_rotation(pts, center, axis, ang)
            margins.append({"angle": ang, "kind": "incommensurate", "chamfer": c, "pass": c <= tol})
            if c > tol:
                continuous = False
        order = 1
        if continuous:
            order = None  # SO2
        else:
            for n in range(2, MAX_ORDER + 1):
                c = _test_rotation(pts, center, axis, 2 * math.pi / n)
                margins.append({"angle": 2 * math.pi / n, "kind": f"C{n}", "chamfer": c, "pass": c <= tol})
            passed = [m for m in margins if m["kind"].startswith("C") and m["pass"]]
            if passed:
                order = max(int(m["kind"][1:]) for m in passed)
        rank = (1e9 if order is None else float(order))
        detail["axes"].append({"axis": axis.tolist(), "order": order, "margins": margins})
        if best is None or rank > best[0]:
            best = (rank, axis, order, margins)
    assert best is not None
    _, axis, order, _ = best

    # flip: pi-rotation about a perpendicular axis through center
    flip = False
    flip_margins = []
    # test a few perpendicular directions (a rotation by pi about ANY perpendicular axis is enough)
    ref = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0])
    perp0 = np.cross(axis, ref)
    perp0 /= np.linalg.norm(perp0)
    for k in range(4):
        perp = _rot(axis, k * math.pi / 4) @ perp0
        c = _test_rotation(pts, center, perp, math.pi)
        flip_margins.append({"perp": perp.tolist(), "chamfer": c, "pass": c <= tol})
        if c <= tol:
            flip = True
    detail["flip_margins"] = flip_margins
    detail["order"] = order
    detail["axis"] = axis.tolist()

    return Symmetry(center=center, axis=axis, order=order, flip=flip, detail=detail)
