import numpy as np
from scipy.spatial.transform import Rotation

from brain.control.env_viability import posterior_radius
from scripts.eval_control_env_labels import draw_grasp_posterior, draw_grasp_training_posterior


def _noise(true, estimate):
    error = estimate @ np.linalg.inv(true)
    translation = error[:3, 3]
    rotation = Rotation.from_matrix(error[:3, :3]).as_rotvec()
    return np.r_[translation, rotation]


def test_training_grasp_posterior_visits_certified_boundary_axes():
    rng = np.random.default_rng(771)
    true = np.eye(4)
    true[:3, 3] = [0.01, -0.02, 0.07]
    ratio = posterior_radius(6)
    axis_hits = set()
    for _ in range(400):
        estimate, covariance = draw_grasp_training_posterior(rng, true)
        noise = _noise(true, estimate)
        sigma = np.sqrt(np.diag(covariance))
        scaled = noise / sigma
        axis = np.argmax(np.abs(scaled))
        if np.isclose(np.abs(scaled[axis]), ratio, rtol=1e-9, atol=1e-9):
            assert np.max(np.abs(np.delete(scaled, axis))) < 1e-8
            axis_hits.add((axis, np.sign(scaled[axis])))
        else:
            assert np.linalg.norm(scaled) < ratio
    assert len(axis_hits) == 12


def test_audit_grasp_posterior_reports_matching_covariance_family():
    rng = np.random.default_rng(772)
    true = np.eye(4)
    estimate, covariance = draw_grasp_posterior(rng, true)
    sigma = np.sqrt(np.diag(covariance))
    assert np.all(sigma[:3] >= 0.002)
    assert np.all(sigma[:3] <= 0.006)
    assert np.all(sigma[3:] >= np.deg2rad(1.0))
    assert np.all(sigma[3:] <= np.deg2rad(3.0))
    noise = _noise(true, estimate)
    assert np.all(np.isfinite(noise))


def test_posterior_tail_is_episode_wide_budget():
    from brain.control.env_viability import (
        POSTERIOR_COMPARISON_SLOTS,
        POSTERIOR_EPISODE_TAIL,
        POSTERIOR_TRANSITION_TAIL,
    )

    assert POSTERIOR_EPISODE_TAIL == 1e-4
    assert POSTERIOR_COMPARISON_SLOTS == 9
    assert POSTERIOR_TRANSITION_TAIL * POSTERIOR_COMPARISON_SLOTS == POSTERIOR_EPISODE_TAIL
