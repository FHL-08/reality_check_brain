"""BORE_SIDE: bolt inserts into a bore at world y in (0.045, 0.095] swing the side approach off -pi/2."""
import math

import numpy as np

from policy.symskill_runtime import _fix, side_insert_yaw

BORE_M24_LOCAL = (0.0072, 0.086)


def _bore_world(fix_x, fix_y, fix_yaw_deg):
    c, s = math.cos(math.radians(fix_yaw_deg)), math.sin(math.radians(fix_yaw_deg))
    lx, ly = BORE_M24_LOCAL
    return np.array([fix_x + c * lx - s * ly, fix_y + s * lx + c * ly, 0.115])


def test_bore_side_is_on_by_default(monkeypatch):
    monkeypatch.delenv("BRAIN_FIX_BORE_SIDE", raising=False)
    assert _fix("BORE_SIDE")


def test_seeds_that_timed_out_without_bore_side_get_a_swung_approach():
    # step-0 fixture fits from the Modal logs: gp_09 seed 1796255014 and c2 seed 935738155 (both 1200-step timeouts
    # before BORE_SIDE was on: the bolt stopped 14-22 mm off the M24 bore at the left SafetyBox plane).
    for fix in ((0.5646, 0.0419, -77.4), (0.6440, 0.0351, -67.1)):
        p = _bore_world(*fix)
        assert 0.045 < p[1] <= 0.095
        yaw = side_insert_yaw(p, bore_side=True)
        swing = abs(yaw + math.pi * 0.5)
        assert math.radians(15.0) < swing < math.radians(35.0)
        # the wrist (0.380 m out along the approach) stays inside the y <= 0.415 plane
        assert p[1] - 0.380 * math.sin(yaw) <= 0.4151
        assert side_insert_yaw(p, bore_side=False) == -math.pi * 0.5


def test_seeds_that_already_pass_keep_the_old_approach():
    for fix in ((0.6092, -0.0228, -81.4), (0.5592, 0.0152, -97.3), (0.6361, -0.0169, -110.0)):
        p = _bore_world(*fix)
        assert side_insert_yaw(p, bore_side=True) == -math.pi * 0.5
    assert side_insert_yaw((0.65, 0.12), bore_side=True) == math.pi * 0.5
