from __future__ import annotations

import numpy as np
import pytest

from brain.control.env_viability import SceneObject, SceneSupportError, TablePlane, ViabilityScene
from brain.control.servo_safety import MODEL_DIR, ServoSafety
from brain.types import PoseSE3


def _scene():
    covariance = np.diag(np.r_[np.full(3, .0021**2), np.full(3, .018**2)])
    from scipy.spatial.transform import Rotation

    x, y = np.array([[0.14487569, -0.98944986, 0.0], [0.98944986, 0.14487569, 0.0]])
    rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
    return ViabilityScene(
        (SceneObject(
            "fixture", "fixture", PoseSE3(np.array([0.57853043, 0.05508175, 0.00681867]), rotation.as_quat()),
            covariance,
        ),),
        TablePlane(np.array([0., 0., 1.]), 0., np.diag([0., 0., 0., .00051**2])),
    )


def test_measured_aperture_uncertainty_is_intersected_at_physical_support_boundary():
    law = ServoSafety(MODEL_DIR / "unladen" / "env.pt", MODEL_DIR / "unladen" / "sca.pt")
    bound = law.bind(_scene(), frozenset(), None, 1.0, 0.01)
    center, radius = bound.aperture_center_radius
    assert center == pytest.approx(0.995)
    assert radius == pytest.approx(0.005)
    assert center + radius <= 1.0
    assert center - radius >= 0.0


def test_measured_aperture_outside_physical_support_still_rejects():
    law = ServoSafety(MODEL_DIR / "unladen" / "env.pt", MODEL_DIR / "unladen" / "sca.pt")
    with pytest.raises(SceneSupportError, match="aperture"):
        law.bind(_scene(), frozenset(), None, 1.02, 0.01)
