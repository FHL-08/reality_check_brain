"""Seat-precision switches (BRAIN_FIX_*): the in-hand bias compensation must land the PART, not the pinch point, on the seat."""
import math

import numpy as np

from policy.symskill_runtime import INHAND_BIAS_TOOL_XY, _fix, inhand_bias_world, seated_nut_top_rel


def test_inhand_bias_follows_the_tool_frame(monkeypatch):
    bx, by = INHAND_BIAS_TOOL_XY
    # R_down_with_yaw: tool +X at the yaw, tool +Y = (sin, -cos).
    assert np.allclose(inhand_bias_world(0.0), [bx, -by, 0.0])
    # SeatNutPocket grasps at fyaw + 90 deg: tool X is fixture +y and tool Y is fixture +x, at any fixture yaw.
    for fyaw in (-math.pi / 2, math.radians(-55.0), math.radians(-125.0)):
        w = inhand_bias_world(fyaw + math.pi / 2)
        c, s = math.cos(fyaw), math.sin(fyaw)
        assert np.allclose([c * w[0] + s * w[1], -s * w[0] + c * w[1]], [by, bx])
    monkeypatch.delenv("BRAIN_FIX_INHAND_BIAS", raising=False)
    assert not _fix("INHAND_BIAS")  # every switch defaults off
    monkeypatch.setenv("BRAIN_FIX_INHAND_BIAS", "1")
    assert _fix("INHAND_BIAS")


def test_soft_tamp_stops_above_a_seated_nut():
    # nut thickness minus pocket depth: every seated nut stands proud of the block top, well above the old +6 mm tamp.
    tops = {sid: seated_nut_top_rel(sid) for sid in ("hex_m24", "hex_m30", "hex_m36")}
    assert np.allclose([tops["hex_m24"], tops["hex_m30"], tops["hex_m36"]], [0.0115, 0.0126, 0.0160], atol=1e-4)
