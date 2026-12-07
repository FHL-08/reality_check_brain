"""Unit tests for generalized bolt-in-bore, washer, and multi-goal execution."""

from __future__ import annotations

import numpy as np

from brain.symskill.collision import (
    BORES_LOCAL,
    FIXTURE_SEATS_LOCAL,
    PARTS,
    bolt_head_sink_m,
    fixture_sdf,
    fixture_sdf_batch,
)
from brain.symskill.goal_binding import GoalSpecification
from brain.symskill.hybrid import HybridExecutor, HybridSymbolicExecutor
from brain.symskill.washer_skills import WasherSkillsMixin


def test_bore_seats_and_washer_holes_in_cad_catalog():
    for bore_id in ("bore_m16", "bore_m24", "bore_m30"):
        assert bore_id in FIXTURE_SEATS_LOCAL
        seat = FIXTURE_SEATS_LOCAL[bore_id]
        assert seat["kind"] == "hole_vertical"
        assert seat["chamfer"] == 0.008
        assert seat["xy"] == BORES_LOCAL[bore_id]["xy"]
    for w_id, expected_hole in (
        ("washer_m12", 0.013),
        ("washer_m16", 0.017),
        ("washer_m20", 0.021),
        ("washer_m33", 0.034),
    ):
        assert PARTS[w_id]["kind"] == "washer"
        assert PARTS[w_id]["hole"] == expected_hole


def test_bolt_head_sink_matches_chamfer_geometry():
    # M16 head corner = 24 / sqrt(3) = 13.856 mm < bore_m16 (10 + 8 = 18 mm) -> sinks 4.144 mm
    sink_m16 = bolt_head_sink_m("bolt_m16x50", "bore_m16")
    assert 0.004 < sink_m16 < 0.0045
    # M30 head corner = 46 / sqrt(3) = 26.558 mm > bore_m30 (17.5 + 8 = 25.5 mm) -> 0.0 mm sink
    assert bolt_head_sink_m("bolt_m30x100", "bore_m30") == 0.0


def test_bore_chamfer_sdf_matches_batch_and_scalar():
    fx = np.array([0.55, 0.0], dtype=np.float64)
    fyaw = 0.25
    c, s = np.cos(fyaw), np.sin(fyaw)
    # Point inside bore_m24 chamfer mouth (r = 16 mm > 14 mm straight bore, at z = 0.113 m where chamfer r = 20 mm)
    bx, by = FIXTURE_SEATS_LOCAL["bore_m24"]["xy"]
    loc = np.array([bx + 0.016, by, 0.113], dtype=np.float64)
    world = np.array([fx[0] + c * loc[0] - s * loc[1], fx[1] + s * loc[0] + c * loc[1], loc[2]])
    sd_scalar = fixture_sdf(world, fx, fyaw)
    sd_batch = float(fixture_sdf_batch(world[None, :], fx, fyaw)[0])
    assert abs(sd_scalar - sd_batch) < 1e-9
    assert sd_scalar > 0.0  # inside chamfer void, outside solid fixture


def test_hybrid_executor_inherits_washer_and_bolt_hole_skills():
    assert issubclass(HybridExecutor, WasherSkillsMixin)
    assert hasattr(HybridExecutor, "insert_bolt_into_hole")
    assert hasattr(HybridExecutor, "verify_bolt_in_hole_with_wrist")
    assert hasattr(HybridExecutor, "pick_flat_washer")
    assert hasattr(HybridExecutor, "place_washer_over_bore")
    assert hasattr(HybridExecutor, "place_washer_in_tray")
    assert hasattr(HybridExecutor, "place_washer_on_standing_bolt")


def test_goal_routing_preserves_pure_hex_and_standing_paths():
    class _DummySim:
        budget_s = 60.0

        def time(self):
            return 0.0

    ex_nut = HybridSymbolicExecutor(
        _DummySim(),
        goal_specifications=[GoalSpecification(part_kind="nut", seat="hex_m30")],
    )
    assert ex_nut._is_pure_hex_nut_goals()
    assert not ex_nut._is_single_standing_bolt_goal()

    ex_stand = HybridSymbolicExecutor(
        _DummySim(),
        goal_specifications=[GoalSpecification(part_kind="bolt", seat="tray", pose="standing")],
    )
    assert not ex_stand._is_pure_hex_nut_goals()
    assert ex_stand._is_single_standing_bolt_goal()

    ex_mixed = HybridSymbolicExecutor(
        _DummySim(),
        goal_specifications=[
            GoalSpecification(part_kind="washer", seat="bore_m30"),
            GoalSpecification(part_kind="bolt", seat="bore_m30", on_kind="washer"),
        ],
    )
    assert not ex_mixed._is_pure_hex_nut_goals()
    assert not ex_mixed._is_single_standing_bolt_goal()
