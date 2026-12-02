import numpy as np
import torch

from brain.control.learned_envelope import MarginEnvelope, MarginNet


def _envelope(weights, output):
    net = MarginNet(weights.shape[1] - 12, weights.shape[0]).double()
    with torch.no_grad():
        net.first.weight.copy_(torch.tensor(weights, dtype=torch.float64))
        net.first.bias.zero_()
        net.last.weight.copy_(torch.tensor(output, dtype=torch.float64).reshape(1, -1))
        net.last.bias.zero_()
    return MarginEnvelope(net, 0.0)


def test_correlated_hidden_cancellation_shrinks_posterior_deduction():
    direction = np.r_[0.0, 1.0]
    weights = np.zeros((2, 14))
    weights[0, 12:] = direction
    weights[1, 12:] = -direction
    envelope = _envelope(weights, np.ones(2))
    q = np.zeros((1, 6))
    context = np.zeros((1, 2))
    width = np.zeros((1, 6))
    covariance = np.zeros((1, 2, 2))
    covariance[0] = np.outer(np.array([1.0, -1.0]), np.array([1.0, -1.0])) * 0.01
    remainder = np.zeros((1, 2))
    radius = np.full((1, 2), 0.1)
    independent = envelope.jets(q, context, width, radius).values[0]
    correlated = envelope.jets(q, context, width, radius, context_uncertainty=(covariance, remainder)).values[0]
    assert correlated > independent
    assert abs(correlated) < 0.01


def test_correlated_posterior_bound_contains_random_ellipsoid_samples():
    rng = np.random.default_rng(7)
    hidden, context_dim = 8, 5
    weights = rng.normal(scale=0.2, size=(hidden, 12 + context_dim))
    output = rng.normal(size=hidden)
    envelope = _envelope(weights, output)
    q = np.zeros((1, 6))
    context = np.zeros((1, context_dim))
    width = np.zeros((1, 6))
    gram = rng.normal(size=(context_dim, context_dim))
    feature_covariance = gram @ gram.T * 0.002
    feature_weights = weights[:, 12:]
    covariance = feature_weights @ feature_covariance @ feature_weights.T
    remainder = np.full(hidden, 1e-5)
    bound = envelope.jets(
        q, context, width, None,
        context_uncertainty=(covariance[None], remainder[None]),
    ).values[0]
    nominal_hidden = np.cos(q[0]) @ weights[:, 6:12].T + context[0] @ feature_weights.T
    chol = np.linalg.cholesky(feature_covariance + 1e-12 * np.eye(context_dim))
    for _ in range(200):
        direction = rng.normal(size=context_dim)
        direction /= np.linalg.norm(direction)
        # Samples inside and on the covariance ellipsoid, plus small remainder strips.
        scale = rng.uniform(0.0, 1.0)
        delta_feature = chol @ (direction * scale)
        delta_hidden = feature_weights @ delta_feature + rng.uniform(-remainder, remainder)
        actual = output @ np.tanh(nominal_hidden + delta_hidden)
        assert actual >= bound - 1e-10


def test_joint_posterior_posture_bound_prevents_sign_flip_certification():
    weights = np.zeros((1, 13))
    weights[0, [0, 12]] = 1.0
    envelope = _envelope(weights, np.ones(1))
    q_width = np.zeros((1, 6))
    q_width[0, 0] = 0.1
    jets = envelope.jets(
        np.zeros((1, 6)), np.ones((1, 1)), q_width,
        context_uncertainty=(np.zeros((1, 1, 1)), np.ones((1, 1))),
    )
    delta = -q_width[0]
    chart = jets.values[0] + jets.gradients[0] @ delta - 0.5 * delta @ jets.hessians[0] @ delta
    supported = np.tanh(1.0 + np.sin(-0.1) - 1.0)
    assert chart <= supported
    # This bias made the old centre-deduction certificate positive even though
    # the supported margin at the chart edge is negative.
    assert chart + 0.075 < 0
    assert supported + 0.075 < 0


def test_joint_affine_bound_contains_random_posture_posterior_samples():
    rng = np.random.default_rng(19)
    hidden, context_dim = 5, 3
    weights = rng.normal(scale=0.25, size=(hidden, 12 + context_dim))
    output = rng.normal(size=hidden)
    envelope = _envelope(weights, output)
    q0 = rng.normal(scale=0.2, size=6)
    width = np.full(6, 0.04)
    context = rng.normal(scale=0.1, size=context_dim)
    gram = rng.normal(size=(context_dim, context_dim))
    feature_covariance = gram @ gram.T * 2e-4
    feature_weights = weights[:, 12:]
    covariance = feature_weights @ feature_covariance @ feature_weights.T
    remainder = np.full(hidden, 2e-4)
    jets = envelope.jets(
        q0[None], context[None], width[None], None,
        context_uncertainty=(covariance[None], remainder[None]),
    )
    feature_chol = np.linalg.cholesky(feature_covariance + 1e-12 * np.eye(context_dim))
    for _ in range(200):
        q = q0 + rng.uniform(-width, width)
        direction = rng.normal(size=context_dim)
        direction /= np.linalg.norm(direction)
        delta_feature = feature_chol @ direction
        delta_hidden = feature_weights @ delta_feature + rng.uniform(-remainder, remainder)
        nominal_hidden = (
            np.sin(q) @ weights[:, :6].T + np.cos(q) @ weights[:, 6:12].T
            + context @ feature_weights.T
        )
        actual = output @ np.tanh(nominal_hidden + delta_hidden)
        displacement = q - q0
        affine = (
            jets.values[0] + jets.gradients[0] @ displacement
            - 0.5 * np.einsum("i,ij,j", np.abs(displacement), jets.hessians[0], np.abs(displacement))
        )
        assert actual >= affine - 2e-9


def test_truth_estimate_deduction_is_half_estimate_to_estimate_support():
    from brain.control.env_viability import pose_feature_covariance, posterior_radius

    rng = np.random.default_rng(3)
    rotation = np.eye(3)
    weights = rng.normal(size=(4, 9))
    covariance = np.diag(np.r_[np.full(3, 1e-6), np.full(3, 1e-4)])
    one_covariance, one_remainder = pose_feature_covariance(weights, rotation, covariance, draw_scale=1.0)
    two_covariance, two_remainder = pose_feature_covariance(weights, rotation, covariance, draw_scale=2.0)
    np.testing.assert_allclose(two_covariance, 2 * one_covariance)
    assert np.all(one_remainder >= 0)
    assert np.all(two_remainder >= 0)
    assert posterior_radius(6) > 1


def test_rotation_matrix_exponential_remainder_contains_ellipsoid_samples():
    from scipy.spatial.transform import Rotation

    from brain.control.env_viability import pose_feature_covariance, posterior_radius

    rng = np.random.default_rng(12)
    hidden = 5
    weights = rng.normal(scale=2.0, size=(hidden, 9))
    rotation = Rotation.random(random_state=rng).as_matrix()
    angular = np.diag(np.full(3, 2e-4))
    covariance = np.diag(np.r_[np.full(3, 1e-6), np.diag(angular)])
    _, remainder = pose_feature_covariance(weights, rotation, covariance, draw_scale=1.0)
    chol = np.linalg.cholesky(angular)
    radius = posterior_radius(6)
    for _ in range(100):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        omega = chol @ (direction * radius * np.sqrt(rng.uniform()))
        error = Rotation.from_rotvec(omega).as_matrix() - np.eye(3)
        for unit in range(hidden):
            linear = sum(
                np.cross(rotation[:, column], weights[unit, 3 + 3 * column:6 + 3 * column])
                for column in range(2)
            ) @ omega
            exact = sum(
                weights[unit, 3 + 3 * column:6 + 3 * column] @ (error @ rotation[:, column])
                for column in range(2)
            )
            assert abs(exact - linear) <= remainder[unit] + 1e-12


def test_envelope_max_preserves_exact_independent_when_it_is_tighter():
    weights = np.array([
        [0.83598009, 0.24379615, 0.51482852, 0.29893891, 0.5089573,
         -0.31311966, 0.38500986, 0.12092541, 0.31769334, -0.88591497,
         0.41782139, 0.53055175, 0.09317051, -0.14264294, 0.10250948],
        [0.21579035, 0.09999454, 0.72700935, 0.57569885, 0.06293945,
         -0.70766834, 0.5916627, -0.47745082, -0.18870057, -0.77599754,
         -0.25632202, -0.33990827, -0.12148597, -0.53922898, -0.42160886],
        [-0.19194225, -0.46728978, 0.47442513, 0.42713728, -0.43320428,
         -0.08433889, 0.23619241, -0.84455679, 0.14539771, -0.25693528,
         0.71657366, -0.19791087, -0.24783881, -0.17213141, -0.51381574],
        [-0.21890275, -0.24327749, -0.06927998, -0.38202769, 0.10678792,
         0.08981832, 0.24892172, -0.28554433, 0.17556612, 0.0042767,
         -0.62023105, -0.16452779, -0.29015589, -1.41258154, 0.12578291],
    ])
    output = np.array([1.42768, -0.67802557, 0.64533049, 3.85539089])
    covariance = np.array([
        [0.00431302, 0.00860385, -0.0007473, 0.02808523],
        [0.00860385, 0.03815875, 0.01485869, 0.08940976],
        [-0.0007473, 0.01485869, 0.01286113, 0.02112996],
        [0.02808523, 0.08940976, 0.02112996, 0.23598528],
    ])
    envelope = _envelope(weights, output)
    with torch.no_grad():
        envelope.net.last.bias.fill_(1.9)
    jets = envelope.jets(
        np.zeros((1, 6)), np.zeros((1, 3)), np.zeros((1, 6)),
        context_uncertainty=(covariance[None], np.full((1, 4), 0.01)),
    )
    # The affine zonotope is negative here (-0.145272); the exact independent
    # envelope is positive. Dropping their max loses this admission margin.
    np.testing.assert_allclose(jets.values[0], 0.090950277, rtol=0, atol=3e-9)
    assert jets.values[0] > 0


def test_rank_one_angular_covariance_uses_psd_square_root():
    from brain.control.env_viability import pose_feature_covariance

    weights = np.zeros((1, 9))
    weights[0, 4] = 1.0
    covariance = np.diag(np.full(6, 1e-12))
    covariance[3:, 3:] = np.ones((3, 3)) * 0.04**2
    hidden_covariance, remainder = pose_feature_covariance(weights, np.eye(3), covariance, draw_scale=1.0)
    assert np.isfinite(hidden_covariance).all()
    assert np.isfinite(remainder).all()
    assert remainder[0] > 0


def test_cubic_rotation_residue_is_not_dropped():
    from brain.control.env_viability import pose_feature_covariance, posterior_radius

    weights = np.zeros((1, 9))
    weights[0, 4] = 1.0
    covariance = np.diag(np.r_[np.full(5, 1e-8), 0.04**2])
    _, remainder = pose_feature_covariance(weights, np.eye(3), covariance, draw_scale=1.0)
    angle = 0.04 * posterior_radius(6)
    exact_cubic = abs(np.sin(angle) - angle)
    assert exact_cubic == np.float64(0.0021490213338311304)
    assert remainder[0] >= exact_cubic
    assert remainder[0] < 1.1 * exact_cubic


def test_left_multiplied_grasp_rotation_includes_translation_lever_linearly():
    from brain.control.env_viability import pose_feature_covariance, posterior_radius

    weights = np.array([[0.3, -0.2, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    covariance = np.diag(np.r_[np.zeros(3), np.full(3, 1e-4)])
    lever = np.array([0.04, -0.02, 0.08])
    base, _ = pose_feature_covariance(weights, np.eye(3), covariance, draw_scale=1.0)
    with_lever, remainder = pose_feature_covariance(
        weights, np.eye(3), covariance, draw_scale=1.0, lever_vector=lever,
    )
    expected = posterior_radius(6) ** 2 * 1e-4 * np.linalg.norm(np.cross(lever, weights[0, :3])) ** 2
    np.testing.assert_allclose((with_lever - base)[0, 0], expected, rtol=1e-12)
    assert remainder[0] > 0


def test_joint_scene_grasp_posterior_uses_twelve_dimensional_radius():
    from brain.control.env_viability import pose_feature_covariance, posterior_radius

    rng = np.random.default_rng(991)
    weights = rng.normal(size=(3, 9)) * 0.1
    covariance = np.diag(rng.uniform(1e-5, 4e-4, 6))
    six, _ = pose_feature_covariance(weights, np.eye(3), covariance, draw_scale=1.0)
    twelve, _ = pose_feature_covariance(
        weights, np.eye(3), covariance, draw_scale=1.0, posterior_dimension=12,
    )
    ratio = posterior_radius(12) ** 2 / posterior_radius(6) ** 2
    np.testing.assert_allclose(twelve, six * ratio, rtol=1e-12)


def test_held_rotation_bound_degrades_monotonically_without_exception():
    from brain.control.env_viability import pose_feature_covariance

    weights = np.array([[0.2, -0.1, 0.4, 0.1, 0.0, -0.2, 0.3, 0.1, 0.0]])
    lever = np.array([0.0, 0.0005, 0.07])
    widths = []
    for degrees in (1.0, 5.0, 20.0, 40.0, 60.0):
        covariance = np.diag(np.r_[np.full(3, 0.004**2), np.full(3, np.deg2rad(degrees) ** 2)])
        hidden, remainder = pose_feature_covariance(
            weights, np.eye(3), covariance, draw_scale=1.0,
            posterior_dimension=12, lever_vector=lever,
        )
        widths.append(float(np.sqrt(max(0.0, hidden[0, 0])) + remainder[0]))
    assert np.all(np.diff(widths) > 0)
    assert np.isfinite(widths).all()


def test_axisymmetric_part_quotient_removes_only_axial_spin():
    from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene, _pose_uncertainty
    from brain.types import PoseSE3

    rng = np.random.default_rng(812)
    weights = rng.normal(size=(8, 9)) * 0.2
    covariance = np.zeros((6, 6))
    covariance[5, 5] = 0.04
    table = TablePlane(np.array([0., 0., 1.]), 0., np.zeros((4, 4)))

    def radius(kind):
        obj = SceneObject("part", kind, PoseSE3(np.zeros(3), np.array([0., 0., 0., 1.])), covariance)
        return _pose_uncertainty(weights, ViabilityScene((obj,), table), draw_scale=1.0)

    washer_covariance, washer_remainder = radius("washer")[1][1], radius("washer")[2][1]
    nut_covariance, nut_remainder = radius("nut")[1][1], radius("nut")[2][1]
    np.testing.assert_allclose(washer_covariance, 0.0, atol=1e-14)
    np.testing.assert_allclose(washer_remainder, 0.0, atol=1e-14)
    assert np.max(np.diag(nut_covariance)) > 0
    assert np.max(nut_remainder) > 0
