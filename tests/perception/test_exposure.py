import numpy as np
import pytest

from brain.perception.exposure import interpolate_state


def test_left_and_wrist_positions_interpolate_at_camera_stamps():
    times = np.array([1.0, 2.0])
    states = np.array(
        [
            [0.10, 0.20, 0.30],
            [0.30, 0.40, 0.50],
        ]
    )

    left = interpolate_state(times, states, 1.25)
    wrist = interpolate_state(times, states, 1.75)

    np.testing.assert_allclose(left, [0.15, 0.25, 0.35])
    np.testing.assert_allclose(wrist, [0.25, 0.35, 0.45])
    assert not np.allclose(left, wrist)


def test_extrapolation_raises():
    times = np.array([1.0, 2.0])
    states = np.array([[0.0, 1.0], [1.0, 2.0]])

    with pytest.raises(ValueError, match="outside measured state coverage"):
        interpolate_state(times, states, 0.75)
    with pytest.raises(ValueError, match="outside measured state coverage"):
        interpolate_state(times, states, 2.25)


def test_duplicate_times_raise():
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_state([1.0, 1.0], [[0.0, 1.0], [1.0, 2.0]], 1.0)
