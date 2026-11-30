"""Symmetry-canonical features and predicate invention on synthetic relations."""
import math

import numpy as np

from brain.symskill.invention import ClassModel, mixture_clusters, rel_feature, rot_axis


def _cm(order, flip):
    return ClassModel("synthetic", "x", np.zeros(3), np.array([0.0, 0.0, 1.0]), order, flip, 0.03)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def test_features_invariant_under_body_symmetry():
    rng = np.random.default_rng(0)
    R = rot_axis(rng.normal(size=3), 0.7)
    T_obj = _T(R, [0.1, 0.2, 0.05])
    for cm, sym in ((_cm(None, False), rot_axis([0, 0, 1], 1.234)),
                    (_cm(6, True), rot_axis([0, 0, 1], math.pi / 3) @ rot_axis([1, 0, 0], math.pi))):
        f0 = rel_feature(cm, np.eye(4), T_obj, np.eye(3))
        f1 = rel_feature(cm, np.eye(4), T_obj @ _T(sym, [0, 0, 0]), np.eye(3))
        np.testing.assert_allclose(f0, f1, atol=1e-9)


def test_canonicalisation_uses_the_measured_axis():
    """Injected defect: the wrong symmetry axis must break invariance (the test above is not vacuous)."""
    cm = ClassModel("synthetic", "x", np.zeros(3), np.array([1.0, 0.0, 0.0]), None, False, 0.03)
    T_obj = _T(rot_axis([0.3, 0.2, 0.9], 0.7), [0.1, 0.2, 0.05])
    f0 = rel_feature(cm, np.eye(4), T_obj, np.eye(3))
    f1 = rel_feature(cm, np.eye(4), T_obj @ _T(rot_axis([0, 0, 1], 1.234), [0, 0, 0]), np.eye(3))
    assert np.abs(f0 - f1).max() > 1e-3


def test_mixture_separates_seats():
    rng = np.random.default_rng(1)
    a = rng.normal([0.0, 0.0, 0.1], 0.001, size=(40, 3))
    b = rng.normal([0.08, 0.0, 0.1], 0.001, size=(40, 3))
    lab = mixture_clusters(np.vstack([a, b]))
    assert len(set(lab[:40])) == 1 and len(set(lab[40:])) == 1 and lab[0] != lab[40]
