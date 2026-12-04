import numpy as np
from scipy.spatial.transform import Rotation

from brain.control.part_symmetry import canonical_rotation, canonicalize_encoded_scene


def test_canonical_rotation_is_invariant_on_measured_symmetry_groups():
    rng = np.random.default_rng(9021)
    rotation = Rotation.random(random_state=rng).as_matrix()
    cases = (
        ("bolt", Rotation.from_rotvec([np.pi / 3, 0.0, 0.0]).as_matrix()),
        ("nut", Rotation.from_rotvec([0.0, 0.0, np.pi / 3]).as_matrix()),
        ("washer", Rotation.from_rotvec([0.0, 0.0, 2 * np.pi / 16]).as_matrix()),
    )
    for shape, symmetry in cases:
        assert np.allclose(canonical_rotation(rotation, shape), canonical_rotation(rotation @ symmetry, shape), atol=1e-12)


def test_canonical_rotation_is_invariant_on_nut_and_washer_flips():
    rng = np.random.default_rng(9022)
    rotation = Rotation.random(random_state=rng).as_matrix()
    flip = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
    for shape in ("nut", "washer"):
        assert np.allclose(canonical_rotation(rotation, shape), canonical_rotation(rotation @ flip, shape), atol=1e-12)


def test_on_edge_nut_quotient_spans_horizontal_axis_features():
    rng = np.random.default_rng(9023)
    features = []
    for yaw in rng.uniform(-np.pi, np.pi, 512):
        rotation = (Rotation.from_euler("z", yaw - np.pi / 2)
                    * Rotation.from_euler("x", -np.pi / 2)
                    * Rotation.from_euler("z", np.pi / 6)).as_matrix()
        features.append(canonical_rotation(rotation, "nut")[:, :2].T.ravel())
    features = np.asarray(features)
    assert features[:, 5].min() < -0.86
    assert features[:, 5].max() > 0.86
    assert features[:, 2].min() < -0.99
    assert features[:, 2].max() > 0.99


def test_encoded_scene_canonicalization_matches_object_rotation():
    scene = np.zeros((2, 8, 30))
    rng = np.random.default_rng(9024)
    rotation = Rotation.random(random_state=rng).as_matrix()
    for row in range(2, scene.shape[1]):
        scene[:, row, 3:9] = rotation[:, :2].T.ravel()
    out = canonicalize_encoded_scene(scene)
    expected = canonical_rotation(rotation, "bolt")[:, :2].T.ravel()
    assert np.allclose(out[:, 2, 3:9], expected, atol=1e-12)
    assert np.allclose(out[:, 0], scene[:, 0])
    assert np.allclose(out[:, 1], scene[:, 1])


def test_reference_canonicalization_is_continuous_across_quotient_boundary():
    before = canonical_rotation(Rotation.from_euler("z", np.pi / 6 - 1e-4).as_matrix(), "nut")
    after_rotation = Rotation.from_euler("z", np.pi / 6 + 1e-4).as_matrix()
    after = canonical_rotation(after_rotation, "nut", reference=before)
    unreferenced = canonical_rotation(after_rotation, "nut")
    assert np.linalg.norm(after - before) < 1e-3
    assert np.linalg.norm(unreferenced - before) > 1.0
