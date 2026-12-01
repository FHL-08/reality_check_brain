import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from brain.perception.metric_depth import align_depth, plane_depth


def test_plane_depth_is_optical_axis_depth_inside_the_table_only():
    K = np.array([[300., 0, 319.5], [0, 300., 179.5], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix(); T[:3, 3] = [0, 0, .8]
    z = plane_depth(K, T, [0., 0., 0.], np.array([.4, .4]), np.zeros(2), 0.)
    assert z[180, 320] == pytest.approx(.8, abs=1e-3)       # looking straight down at 0.8 m
    assert np.isnan(z[0, 0])                                # the ray meets the plane outside the table
    assert np.nanmax(z) == pytest.approx(.8, abs=1e-9)      # optical-axis depth, not ray length


def test_alignment_recovers_scale_and_shift_despite_parts_on_the_anchors():
    rng = np.random.default_rng(0)
    known = rng.uniform(.4, 1.2, (60, 80))
    predicted = (known - .05)/1.7 * (1 + rng.normal(0, .01, known.shape))
    lifted = predicted.copy(); lifted[:6] *= .8               # parts standing on 10% of the table anchors
    aligned, noise, fit = align_depth(lifted, known, np.ones(known.shape, bool))
    assert fit["scale"] == pytest.approx(1.7, rel=.02) and fit["shift"] == pytest.approx(.05, abs=.01)
    assert noise == pytest.approx(.01, rel=.3)
    reversed_, none_noise, _ = align_depth(2. - predicted, known, np.ones(known.shape, bool))
    assert reversed_ is None and np.isinf(none_noise)        # no usable depth: no evidence, never "clear"
