"""Architectural invariants of the geometry-first hybrid primitives."""
import math

import numpy as np
import pytest

from brain.symskill.hybrid import (
    MIN_HORIZONTAL_CLEARANCE_M,
    choose_clear_yaw,
    fitting_seat,
    make_operators,
    validate_schemas,
    R_down_with_yaw,
    fixture_sdf,
    swept_fixture_clearance,
    tool_clearance,
)
from brain.symskill.planner import ground, plan


def test_hand_owned_schemas_validate():
    validate_schemas()
    names = {op.name for op in make_operators()}
    assert {"pick_flat_nut", "topple_edge_nut", "seat_nut_pocket"} <= names


def test_explicit_fixture_clearance_rejects_inside_block():
    # Centre inside the fixture block in xy: no finger-opening symmetry equivalent is feasible.
    assert choose_clear_yaw(np.array([0.05, 0.0]), np.array([0.0, 0.0]), 0.0, 0.0, math.pi / 3.0) is None


def test_uncertainty_margin_can_make_grasp_infeasible():
    center = np.array([0.18, 0.0])  # 32 mm clear of the fixture block face for the best yaw
    fx = np.array([0.0, 0.0])
    assert choose_clear_yaw(center, fx, 0.0, 0.0, math.pi / 3.0, MIN_HORIZONTAL_CLEARANCE_M + 0.004) is not None
    assert choose_clear_yaw(center, fx, 0.0, 0.0, math.pi / 3.0, MIN_HORIZONTAL_CLEARANCE_M + 0.030) is None


def test_no_mean_only_grasp_attractor_in_contact_critical_hybrid():
    """The contact-critical pick must contain an explicit high corridor and clearance gate, not only
    a mean LPV-DS attractor. This is an architecture test of the owning module's source contract."""
    import inspect

    import brain.symskill.hybrid as hybrid

    src = inspect.getsource(hybrid.HybridExecutor.pick_flat_nut)
    assert "0.15" in src  # horizontally align high before descent
    assert "tool_clearance" in src
    assert "SE3LPVDS" not in inspect.getsource(hybrid)


def test_fitting_seat_is_explicit_part_geometry():
    assert fitting_seat("nut_m24", "hex_m24")
    assert fitting_seat("nut_m36", "hex_m36")
    assert not fitting_seat("nut_m24", "hex_m36")
    assert not fitting_seat("bolt_m16x50", "hex_m24")


def test_hand_schema_planner_sequences_topple_pick_seat():
    ops = make_operators()
    objects = {"big_nut": "nut_m36", "small_nut": "nut_m24", "hex_m36": "hex_m36", "hex_m24": "hex_m24"}
    acts = ground(ops, objects)
    atoms = frozenset({
        ("GripperOpen", ()), ("AtTable", ("big_nut",)), ("AtTable", ("small_nut",)),
        ("Posture", ("big_nut", "flat")), ("Posture", ("small_nut", "on_edge")),
        ("FitsSeat", ("big_nut", "hex_m36")), ("FitsSeat", ("small_nut", "hex_m24")),
        ("SeatEmpty", ("hex_m36",)), ("SeatEmpty", ("hex_m24",)),
    })
    goal = frozenset({("GripperOpen", ()), ("InSeat", ("big_nut", "hex_m36")), ("InSeat", ("small_nut", "hex_m24"))})
    p = plan(atoms, goal, acts)
    assert [str(a) for a in p] == [
        "pick_flat_nut(?o=big_nut)",
        "seat_nut_pocket(?o=big_nut, ?s=hex_m36)",
        "topple_edge_nut(?o=small_nut)",
        "pick_flat_nut(?o=small_nut)",
        "seat_nut_pocket(?o=small_nut, ?s=hex_m24)",
    ]


def test_tool_clearance_uses_true_camera_side_not_mirror():
    # Regression for the frame flip: tool +Y is (sin yaw, -cos yaw). At yaw=-1 the true camera
    # point penetrates the rotated fixture by 26 mm; the mirrored side looked 33 mm clear.
    center = np.array([0.18, 0.0])
    fixture = np.array([0.0, 0.0])
    assert tool_clearance(center, -1.0, fixture, 0.4) == pytest.approx(-0.026208312665416414)


def test_swept_clearance_catches_collision_between_endpoints():
    R = R_down_with_yaw(0.0)
    fixture = np.array([0.0, 0.0])
    hit, witness = swept_fixture_clearance(np.array([-0.08, 0.0, 0.05]), R,
                                           np.array([0.16, 0.0, 0.05]), R,
                                           fixture, 0.0, 0.05)
    assert hit < 0.0
    assert witness["kind"] in {"finger_pad", "gripper_body", "wrist_camera"}
    high, _ = swept_fixture_clearance(np.array([-0.08, 0.0, 0.20]), R,
                                      np.array([0.16, 0.0, 0.20]), R,
                                      fixture, 0.0, 0.05)
    assert high > 0.0


def test_cad_fixture_sdf_has_real_hex_pocket_void():
    # Centre of the M36 pocket is empty above its floor; the wall beside it is solid.
    fixture = np.array([0.0, 0.0])
    seat_xy = np.array([0.07735, -0.0050])
    # CSG subtraction makes the void positive at its centre, even though the point is inside the block OBB.
    assert fixture_sdf(np.array([seat_xy[0], seat_xy[1], 0.110]), fixture, 0.0) > 0.0
    wall = np.array([seat_xy[0] + 0.040, seat_xy[1], 0.110])
    assert fixture_sdf(wall, fixture, 0.0) < 0.0
