import json

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from brain.perception.joint_pose import (
    _landmark_residual,
    _projection_correction_jacobians,
)
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.online_calibration import project_points, retract


def test_camera_correction_projection_jacobian_matches_finite_difference():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.31, -0.22, 0.17]).as_matrix()
    T[:3, 3] = [0.61, -0.42, 0.36]
    K = np.array([[501.0, 0.0, 320.0], [0.0, 489.0, 180.0], [0.0, 0.0, 1.0]])
    camera_points = np.array([[-0.08, 0.04, 1.8], [0.11, -0.06, 2.1]])
    world = camera_points @ T[:3, :3].T + T[:3, 3]
    x = np.array([0.006, -0.004, 0.003, 0.08, -0.05, 0.11])

    def fun(z):
        cam = retract(T, z)
        uv, _front = project_points(world, cam, K)
        return uv.ravel()

    numeric = approx_derivative(fun, x, method="2-point")
    analytic = _projection_correction_jacobians(world, T, K, x).reshape(-1, 6)
    assert np.max(np.abs(analytic - numeric)) < 2e-5
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) < 1e-6


def test_robust_landmark_residual_and_scale_derivative_match_finite_difference():
    with open("brain/perception/part_noise.json") as fh:
        cfg = json.load(fh)["part"]
    noise = LandmarkNoise(**cfg)
    delta = np.array([[3.2, -1.4]])
    score = np.array([0.83])
    front = np.array([True])
    residual, hit, scale, dscale = _landmark_residual(noise, delta, score, front, 640 * 360)
    reference, reference_hit = noise.residual(delta, score, front, 640 * 360)
    assert np.allclose(residual, reference, atol=0.0)
    assert np.allclose(hit, reference_hit, atol=0.0)

    def fun(d):
        return noise.residual(np.asarray(d)[None, :], score, front, 640 * 360)[0][0]

    numeric = approx_derivative(fun, delta[0], method="2-point")
    analytic = scale[0] * np.eye(2) + 2.0 * dscale[0] * np.outer(delta[0], delta[0])
    assert np.max(np.abs(analytic - numeric)) < 1e-5
