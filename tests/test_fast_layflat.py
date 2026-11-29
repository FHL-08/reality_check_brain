"""BRAIN_FAST_LAY_SPOT: the lay spot moves toward the next seat only when every safety check passes."""
from types import SimpleNamespace as NS

import numpy as np

from policy import fast_layflat as fl
from policy.kinematics_safety import FIXTURE_NOMINAL_XY, FIXTURE_NOMINAL_YAW, seat_world_pos

FIX = (*FIXTURE_NOMINAL_XY, FIXTURE_NOMINAL_YAW)


def _op(ref_var, target_var, **binding):
    return NS(schema=NS(ref_var=ref_var, target_var=target_var), binding_dict=binding)


def _rt(fixture_pose=FIX, extra_part=None, with_seat_op=True):
    lay = _op("open_table", "?n", **{"?n": "nut1"})
    plan = [lay, _op("?n", "?n", **{"?n": "nut1"})] + ([_op("?s", "?n", **{"?n": "nut1", "?s": "hex_m30"})] if with_seat_op else [])
    parts = {"nut1": NS(pos=np.array([0.55, -0.30, 0.0])), "bolt1": NS(pos=np.array([0.50, -0.36, 0.0]))}
    if extra_part is not None:
        parts["clutter"] = NS(pos=np.array([*extra_part, 0.0]))
    seats = {"hex_m30": NS(pos=seat_world_pos(*fixture_pose, "hex_m30"))}
    return NS(open_table_spot=np.array([0.80, -0.38, 0.015]), plan=plan, op_idx=0, seats=seats, parts=parts, fixture_pose=fixture_pose), lay


def test_default_off(monkeypatch):
    monkeypatch.delenv("BRAIN_FAST_LAY_SPOT", raising=False)
    assert fl.lay_spot_on() is False


def test_moves_8cm_toward_the_seat_with_the_same_forearm_clearance():
    rt, lay = _rt()
    new = fl.closer_lay_spot(rt, lay)
    assert np.allclose(new, [0.80, -0.30, 0.015])
    assert fl._sweep_gap((0.80, -0.30), FIX) >= fl._sweep_gap((0.80, -0.38), FIX) - 1e-9
    assert fl._fixture_gap((0.80, -0.30), FIX) >= 0.20


def test_keeps_todays_spot_when_a_check_fails():
    for rt, lay in (
        _rt(extra_part=(0.80, -0.26)),  # a part within 12 cm of every closer spot
        _rt(with_seat_op=False),  # nowhere known to go next
        _rt(fixture_pose=(FIX[0] + 0.12, FIX[1], FIX[2])),  # the forearm sweep already passes over the fixture: no closer
        _rt(fixture_pose=(FIX[0] + 0.02, FIX[1], FIX[2])),  # less than a wrist radius beside the fixture
    ):
        assert fl.closer_lay_spot(rt, lay) is rt.open_table_spot
    rt, lay = _rt()
    rt.open_table_spot = np.array([0.8127, -0.376, 0.015])  # a spot the camera search verified empty
    assert fl.closer_lay_spot(rt, lay) is rt.open_table_spot


def test_a_nearby_part_shortens_the_move():
    rt, lay = _rt(extra_part=(0.80, -0.20))  # 12 cm from -0.32, nearer than that to -0.30
    assert np.allclose(fl.closer_lay_spot(rt, lay), [0.80, -0.32, 0.015])
