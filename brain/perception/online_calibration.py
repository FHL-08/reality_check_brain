"""Joint side-camera, fixture and contact-plane estimation from calibrated RGB and FK.

World is fixed to the robot; T maps OpenCV optical coordinates to world coordinates.
The caller supplies a fresh wrist transform for every exposure. Side transforms are shared.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative

from brain.perception.landmark_likelihood import LandmarkNoise

VIEWS = ("left", "right", "wrist")


def rodrigues(rotvec: np.ndarray) -> np.ndarray:
    """Closed-form SO(3) exponential map (matches scipy Rotation.from_rotvec)."""
    v = np.asarray(rotvec, dtype=np.float64)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    theta2 = vx * vx + vy * vy + vz * vz
    K = np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)
    if theta2 < 1e-8:
        a = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
        b = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0
        return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)
    theta = math.sqrt(theta2)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Closed-form SO(3) logarithm (matches scipy Rotation.from_matrix().as_rotvec())."""
    R = np.asarray(R, dtype=np.float64)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    c = max(-1.0, min(1.0, 0.5 * (float(R[0, 0] + R[1, 1] + R[2, 2]) - 1.0)))
    s = 0.5 * math.sqrt(float(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]))
    theta = math.atan2(s, c)
    if theta < 1e-5:
        return (0.5 + theta * theta / 12.0) * w
    if theta < math.pi - 1e-4:
        return (theta / (2.0 * s)) * w
    M = 0.5 * (R + R.T) - c * np.eye(3, dtype=np.float64)
    diag = np.array([float(M[0, 0]), float(M[1, 1]), float(M[2, 2])], dtype=np.float64)
    k = int(np.argmax(diag))
    u = M[:, k].copy()
    un = float(np.linalg.norm(u))
    u = u / un if un > 0.0 else np.eye(3, dtype=np.float64)[k]
    if float(np.dot(u, w)) < -1e-12:
        u = -u
    return theta * u


def retract(T, x):
    """Tangent in world axes at the camera origin: translation metres, rotation radians."""
    out = T.copy()
    out[:3, 3] += x[:3]
    out[:3, :3] = rodrigues(x[3:]) @ T[:3, :3]
    return out


@cache
def fixture_noise():
    weights = json.loads(Path(__file__).with_name("fixture_noise.json").read_text())
    return LandmarkNoise(**weights["model"])


def project_points(world, T, K):
    p = (world - T[:3, 3]) @ T[:3, :3]
    # Points behind the lens have zero hit density. Their clutter density remains finite.
    front = p[:, 2] > 0
    prediction = (p @ K.T)[:, :2] / np.where(front, p[:, 2], 1)[:, None]
    return prediction, front


def landmark_factor(world, T, K, uv, score, noise, shape):
    prediction, front = project_points(world, T, K)
    return noise.residual(prediction - uv, score, front, np.prod(shape))


def fixture_factor(world, T, K, detected, score, shape, noise=None):
    prediction, front = project_points(world, T, K)
    return (noise or fixture_noise()).residual(prediction - detected, score, front, np.prod(shape))


def contact_pose(plane, xy_yaw):
    """Fixture origin is the centre of its CAD contact face, not the top of the block."""
    a, b, h = plane
    x, y, yaw = xy_yaw
    normal = np.array([-a, -b, 1]) / np.sqrt(1 + a * a + b * b)
    axis = np.array([np.cos(yaw), np.sin(yaw), a * np.cos(yaw) + b * np.sin(yaw)])
    axis /= np.linalg.norm(axis)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((axis, np.cross(normal, axis), normal))
    T[:3, 3] = [x, y, a * x + b * y + h]
    return T


@dataclass
class RGBObservation:
    episode: int
    view: str
    K: np.ndarray
    wrist: np.ndarray
    fixture_uv: np.ndarray
    fixture_score: np.ndarray
    arm_world: np.ndarray
    arm_uv: np.ndarray
    arm_score: np.ndarray
    shape: tuple[int, int]
    frame: object = None
    contour: tuple | None = None
    fixture_noise: LandmarkNoise | None = None
    arm_noise: LandmarkNoise | None = None


@dataclass
class RGBFit:
    side: dict
    plane: np.ndarray
    fixtures: dict
    covariance: np.ndarray
    singular_values: np.ndarray
    responsibilities: list
    fixture_covariances: dict


def inverse_information(J):
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    if np.linalg.matrix_rank(J) != J.shape[1]:
        raise ValueError("unobservable calibration")
    return (vt.T / s**2) @ vt, s


def solve_rgb(observations, nominal, plane, fixture_local, fixture0, arm_noise):
    """Joint RGB bundle adjustment. FK fixes the gauge; CAD contact fixes table height and tilt."""
    if set(nominal) != set(VIEWS[:2]) or {o.view for o in observations} != set(VIEWS):
        raise ValueError("RGB calibration requires all three views")
    episodes = sorted({o.episode for o in observations})
    repeats = Counter((o.episode, o.view) for o in observations if o.view != "wrist")
    x0 = np.r_[np.zeros(12), plane, np.tile(fixture0, len(episodes))]

    def unpack(x):
        sides = {v: retract(nominal[v], x[6 * i : 6 * i + 6]) for i, v in enumerate(VIEWS[:2])}
        fixtures = {ep: contact_pose(x[12:15], x[15 + 3 * i : 18 + 3 * i]) for i, ep in enumerate(episodes)}
        return sides, fixtures

    def factors(x):
        sides, fixtures = unpack(x)
        for o in observations:
            T = o.wrist if o.view == "wrist" else sides[o.view]
            F = fixtures[o.episode]
            r, p = fixture_factor(
                fixture_local @ F[:3, :3].T + F[:3, 3],
                T,
                o.K,
                o.fixture_uv,
                o.fixture_score,
                o.shape,
                o.fixture_noise,
            )
            # Composite likelihood: one static side image worth of information per placement.
            yield r / np.sqrt(repeats.get((o.episode, o.view), 1)), p
            yield landmark_factor(
                o.arm_world, T, o.K, o.arm_uv, o.arm_score, o.arm_noise or arm_noise, o.shape
            )
        for o in observations:
            if o.contour is not None:
                pts, observed, normals, scores, model, radius, rho = o.contour
                T = o.wrist if o.view == "wrist" else sides[o.view]
                uv, front = project_points(pts, T, o.K)
                r, p = model.residual(
                    ((uv - observed) * normals).sum(1)[:, None], scores, front, 2 * radius + 1
                )
                yield r / np.sqrt(1 + max(0, len(r) - 1) * rho), p

    def residual(x):
        return np.concatenate([r.ravel() for r, _ in factors(x)])

    fit = least_squares(residual, x0, x_scale="jac", max_nfev=300)
    if not fit.success:
        raise ValueError(f"RGB calibration: {fit.message}")
    side, fixtures = unpack(fit.x)
    # Recompute curvature in a tangent about the fitted cameras, not the survey rotvec chart.
    nominal = side
    x_final = fit.x.copy()
    x_final[:12] = 0
    J = approx_derivative(residual, x_final)
    covariance, s = inverse_information(J)
    fixture_covariances = {}
    for i, ep in enumerate(episodes):
        T0 = fixtures[ep]

        def pose_tangent(z, _T0=T0):
            pose = contact_pose(z[:3], z[3:])
            return np.r_[pose[:3, 3] - _T0[:3, 3], log_so3(pose[:3, :3] @ _T0[:3, :3].T)]

        cols = np.r_[12:15, 15 + 3 * i : 18 + 3 * i]
        D = approx_derivative(pose_tangent, x_final[cols])
        fixture_covariances[ep] = D @ covariance[np.ix_(cols, cols)] @ D.T
    return RGBFit(
        side,
        fit.x[12:15],
        fixtures,
        covariance[:15, :15],
        s,
        [p for _, p in factors(x_final)],
        fixture_covariances,
    )
