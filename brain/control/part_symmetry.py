"""Canonical rotation representatives for the fastener catalogue symmetry groups."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


def rot_axis(axis, angle: float) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, dtype=float) * float(angle)).as_matrix()


def _symmetry(shape: str):
    """Measured collider symmetry: (body axis, discrete order, perpendicular flip)."""
    if shape == "bolt":
        # The shank is continuous, but the exact hex-head collider reduces the
        # intersection of all collider symmetries to C6 about the shaft.
        return np.array([1.0, 0.0, 0.0]), 6, False
    if shape == "nut":
        return np.array([0.0, 0.0, 1.0]), 6, True
    if shape == "washer":
        # The contact proxy is a 16-box ring. Continuous rotation is only a
        # mesh-level approximation; C16 is exact for the collider.
        return np.array([0.0, 0.0, 1.0]), 16, True
    return np.array([0.0, 0.0, 1.0]), 1, False


def canonical_rotation(rotation, shape: str, reference=None) -> np.ndarray:
    """Return the symmetry-equivalent rotation closest to a fixed reference.

    The candidate set is unchanged when the input is replaced by any exactly
    equivalent orientation, so every equivalent input has the same canonical
    representative. Continuous symmetry uses the exact minimizer over the axis
    angle; discrete C6 uses exhaustive enumeration. Ties keep enumeration order.
    """
    R = np.asarray(rotation, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("canonical rotation requires a 3x3 matrix")
    axis, order, flip = _symmetry(shape)
    if order == 1:
        return R.copy()
    R0 = np.eye(3) if reference is None else np.asarray(reference, dtype=float)
    candidates = [R]
    if flip:
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(axis, ref)
        perp /= np.linalg.norm(perp)
        candidates.append(R @ rot_axis(perp, math.pi))
    best, best_angle = R.copy(), np.inf
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    for candidate in candidates:
        if order is None:
            M = R0.T @ candidate
            A = np.trace(M) - axis @ M @ axis
            B = np.trace(M @ skew)
            angles = [math.atan2(B, A)]
        else:
            angles = [2 * math.pi * k / order for k in range(order)]
        for angle in angles:
            canon = candidate @ rot_axis(axis, angle)
            distance = float(Rotation.from_matrix(R0.T @ canon).magnitude())
            if distance < best_angle - 1e-12:
                best, best_angle = canon.copy(), distance
    return best


def canonicalize_encoded_scene(scene: np.ndarray) -> np.ndarray:
    """Canonicalize object orientation columns in a stored label scene array.

    Label rows are table, fixture, then repeated bolt/nut/washer sets. The
    transform is exact for the collision geometry because these are measured
    symmetry groups of the compiled colliders.
    """
    out = np.array(scene, copy=True)
    shapes = ("bolt", "nut", "washer")
    for row in range(2, out.shape[1]):
        shape = shapes[(row - 2) % len(shapes)]
        for sample in range(len(out)):
            xy = out[sample, row, 3:9].reshape(2, 3)
            rotation = np.column_stack((xy[0], xy[1], np.cross(xy[0], xy[1])))
            canon = canonical_rotation(rotation, shape)
            out[sample, row, 3:9] = canon[:, :2].T.ravel()
    return out
