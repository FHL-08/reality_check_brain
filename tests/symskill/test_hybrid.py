"""Architectural invariants of the geometry-first hybrid primitives."""

import math

import numpy as np
import pytest

from brain.perception.joint_multicam_fusion import MultiCamPerception
from brain.symskill import hybrid
from brain.symskill.hybrid import (
    GRASP_CONTACT_COMPRESSION_M,
    MIN_HORIZONTAL_CLEARANCE_M,
    HybridExecutor,
    HybridSymbolicExecutor,
    MoveResult,
    R_down_with_yaw,
    chance_tool_clearance,
    choose_clear_yaw,
    clearance_chance,
    clearance_pose_covariance,
    convex_polygons_overlap,
    expected_tool_clearance,
    fitting_seat,
    fixture_sdf,
    g2f_cmd_for_gap,
    gap_for_g2f_cmd,
    make_operators,
    nearest_hex_yaw,
    nut_seat_geometry_ok,
    pad_centre_local,
    part_hull_points,
    part_occupies_seat_geometry,
    quotient_part_error,
    rz,
    seat_tool_yaw_for_measured_nut,
    swept_fixture_clearance,
    tool_clearance,
    validate_schemas,
)
from brain.symskill.planner import ground, plan


def test_hand_owned_schemas_validate():
    validate_schemas()
    names = {op.name for op in make_operators()}
    assert {
        "pick_flat_nut",
        "grasp_reorient_edge_nut_direct",
        "reorient_edge_nut_flat",
        "seat_nut_pocket",
    } <= names
    assert "topple_edge_nut" not in names


def test_explicit_fixture_clearance_rejects_inside_block():
    # Centre inside the fixture block in xy: no finger-opening symmetry equivalent is feasible.
    assert choose_clear_yaw(np.array([0.05, 0.0]), np.array([0.0, 0.0]), 0.0, 0.0, math.pi / 3.0) is None


def test_uncertainty_margin_can_make_grasp_infeasible():
    center = np.array([0.18, 0.0])  # 32 mm clear of the fixture block face for the best yaw
    fx = np.array([0.0, 0.0])
    assert (
        choose_clear_yaw(center, fx, 0.0, 0.0, math.pi / 3.0, MIN_HORIZONTAL_CLEARANCE_M + 0.004) is not None
    )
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


def test_hand_schema_planner_sequences_edge_reorient_direct_and_place_flat():
    ops = make_operators()
    objects = {"big_nut": "nut_m36", "small_nut": "nut_m24", "hex_m36": "hex_m36", "hex_m24": "hex_m24"}
    acts = ground(ops, objects)
    base_atoms = frozenset(
        {
            ("GripperOpen", ()),
            ("AtTable", ("big_nut",)),
            ("AtTable", ("small_nut",)),
            ("GraspableFlat", ("big_nut",)),
            ("GraspableFlat", ("small_nut",)),
            ("Posture", ("big_nut", "flat")),
            ("Posture", ("small_nut", "on_edge")),
            ("FitsSeat", ("big_nut", "hex_m36")),
            ("FitsSeat", ("small_nut", "hex_m24")),
            ("SeatEmpty", ("hex_m36",)),
            ("SeatEmpty", ("hex_m24",)),
            ("SeatAvailableFor", ("big_nut", "hex_m36")),
            ("SeatAvailableFor", ("small_nut", "hex_m24")),
        }
    )
    goal = frozenset(
        {("GripperOpen", ()), ("InSeat", ("big_nut", "hex_m36")), ("InSeat", ("small_nut", "hex_m24"))}
    )

    # When the unified edge-grasp planner selects place_flat (no DirectEdgeGraspPreferred),
    # the symbolic planner sequences reorient_edge_nut_flat -> pick_flat_nut -> seat_nut_pocket.
    p_flat = plan(base_atoms, goal, acts)
    assert [str(a) for a in p_flat] == [
        "pick_flat_nut(?o=big_nut)",
        "seat_nut_pocket(?o=big_nut, ?s=hex_m36)",
        "reorient_edge_nut_flat(?o=small_nut)",
        "pick_flat_nut(?o=small_nut)",
        "seat_nut_pocket(?o=small_nut, ?s=hex_m24)",
    ]

    # When DirectEdgeGraspPreferred is emitted by the unified planner, it skips place_flat + pick_flat_nut.
    p_direct = plan(base_atoms | {("DirectEdgeGraspPreferred", ("small_nut", "hex_m24"))}, goal, acts)
    assert [str(a) for a in p_direct] == [
        "pick_flat_nut(?o=big_nut)",
        "seat_nut_pocket(?o=big_nut, ?s=hex_m36)",
        "grasp_reorient_edge_nut_direct(?o=small_nut, ?s=hex_m24)",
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
    tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
    hit, witness = swept_fixture_clearance(
        np.array([-0.08, 0.0, 0.05]),
        R,
        np.array([0.16, 0.0, 0.05]),
        R,
        fixture,
        0.0,
        0.05,
        table_plane=tplane,
    )
    assert hit < 0.0
    assert witness["kind"] in {"finger_pad", "gripper_body", "wrist_camera"}
    high, _ = swept_fixture_clearance(
        np.array([-0.08, 0.0, 0.20]),
        R,
        np.array([0.16, 0.0, 0.20]),
        R,
        fixture,
        0.0,
        0.05,
        table_plane=tplane,
    )
    assert high > 0.0


def test_cad_fixture_sdf_has_real_hex_pocket_void():
    # Centre of the M36 pocket is empty above its floor; the wall beside it is solid.
    fixture = np.array([0.0, 0.0])
    seat_xy = np.array([0.07735, -0.0050])
    # CSG subtraction makes the void positive at its centre, even though the point is inside the block OBB.
    assert fixture_sdf(np.array([seat_xy[0], seat_xy[1], 0.110]), fixture, 0.0) > 0.0
    wall = np.array([seat_xy[0] + 0.040, seat_xy[1], 0.110])
    assert fixture_sdf(wall, fixture, 0.0) < 0.0


def _local_seated_T(xy_offset=0.0, z_offset=0.0, yaw_offset=0.0, tilt_y=0.0):
    T = np.eye(4)
    Ry = np.array(
        [
            [math.cos(tilt_y), 0.0, math.sin(tilt_y)],
            [0.0, 1.0, 0.0],
            [-math.sin(tilt_y), 0.0, math.cos(tilt_y)],
        ]
    )
    T[:3, :3] = rz(math.pi / 2.0 + yaw_offset) @ Ry
    T[:3, 3] = [0.07735 + xy_offset, -0.0050, 0.100 + 0.5 * 0.0310 + z_offset]
    return T


def test_inseat_uses_cad_engine_tolerances_not_loose_band():
    assert nut_seat_geometry_ok("nut_m36", _local_seated_T(), "hex_m36")
    # Lip cases: the old 9 mm xy / 22 mm height band accepted these; the engine does not.
    assert not nut_seat_geometry_ok("nut_m36", _local_seated_T(xy_offset=0.009), "hex_m36")
    assert not nut_seat_geometry_ok("nut_m36", _local_seated_T(z_offset=0.010), "hex_m36")


def test_inseat_includes_tilt_and_hex_alignment():
    assert not nut_seat_geometry_ok("nut_m36", _local_seated_T(tilt_y=math.radians(12.0)), "hex_m36")
    # M36-in-60mm-pocket yaw tolerance is hex_fit_yaw 10.87 deg plus the engine's 1 deg slack.
    assert not nut_seat_geometry_ok("nut_m36", _local_seated_T(yaw_offset=math.radians(15.0)), "hex_m36")
    assert nut_seat_geometry_ok("nut_m36", _local_seated_T(yaw_offset=math.radians(8.0)), "hex_m36")


def test_seat_occupancy_includes_wrong_size_or_decoy_parts():
    # Occupancy is intentionally looser than success and independent of the intended part class:
    # a wrong-size nut/decoy physically inside the pocket makes SeatEmpty false.
    T = _local_seated_T(z_offset=-0.00475)  # M24 centre resting on the M36 pocket floor
    assert part_occupies_seat_geometry("nut_m24", T, "hex_m36")
    T36 = _local_seated_T()  # correctly seated M36 stands proud but still occupies the pocket
    assert part_occupies_seat_geometry("nut_m36", T36, "hex_m36")
    T_far = _local_seated_T(xy_offset=0.100)
    assert not part_occupies_seat_geometry("nut_m36", T_far, "hex_m36")


def test_ordered_action_gate_blocks_later_goal_until_prior_is_seated():
    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_seats = {"big_nut": "hex_m36", "small_nut": "hex_m24"}
    ex.ordered = True
    ex._seat_state = lambda part, seat: False

    class A:
        args = {"?o": "small_nut"}

    assert not ex.action_order_allowed(A())
    ex._seat_state = lambda part, seat: part == "big_nut"
    assert ex.action_order_allowed(A())


def test_bolt_high_approach_failure_never_descends(monkeypatch):
    h = object.__new__(HybridExecutor)
    h.events = []
    h.motion_observer = None
    T = np.eye(4)
    T[:3, 3] = [0.6, 0.0, 0.025]
    Tf = np.eye(4)
    Tf[:3, 3] = [-10.0, 0.0, 0.0]
    h.scene_parts = lambda: {"short_bolt": ("bolt_m16x50", T, None), "fixture": ("fixture", Tf, None)}
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.yaw_total_cost = lambda center, yaw, fx, fyaw, clearance_value=None: (0.0, 0.0, 1.0)
    calls = []

    def fake_move(p_world, *args, **kwargs):
        calls.append(float(np.asarray(p_world)[2]))
        return MoveResult(False, 0.231, 0.0, "timeout")

    h.move_pinch_checked = fake_move
    r = h.pick_flat_bolt_head("short_bolt")
    assert r["ok"] is False
    assert len(calls) == 1  # high waypoint failed: the low approach was never started


def test_edge_reorient_high_approach_failure_never_descends_or_closes():
    h = object.__new__(HybridExecutor)
    h.events = []
    h.grasp_tracking = {}
    h.grasp_evidence = {}
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # nut axis horizontal
    T[:3, 3] = [0.65, -0.30, 0.027]
    Tf = np.eye(4)
    Tf[:3, 3] = [-10.0, 0.0, 0.0]
    h.scene_parts = lambda: {
        "nut": ("nut_m36", T, np.zeros((6, 6))),
        "fixture": ("fixture", Tf, np.zeros((6, 6))),
    }
    h._set_held_class_prior_for_part = lambda _part: None
    h._clear_held_class_prior = lambda: None
    h.capture_visible_table_reference = lambda _part: None
    h.fixture_state = lambda _poses: (np.array([-10.0, 0.0]), 0.0)
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.relative_fixture_covariance = lambda _part, _poses: np.zeros((6, 6))
    h._world_pos = lambda X: X[:3, 3]
    h.plan_edge_nut_grasp = lambda *_a, **_kw: {
        "mode": "hex_flats",
        "strategy": "direct_seat",
        "R_pick": R_down_with_yaw(0.0),
        "p_pick": np.array([0.65, -0.30, 0.032]),
        "p_pre": np.array([0.65, -0.30, 0.092]),
        "p_high": np.array([0.65, -0.30, 0.180]),
        "pre_cmd": 0.9,
        "close_cmd": 0.4,
        "expected_cost": 14.0,
        "key": ("hex_flats", 0, 1, 20, 1),
    }
    calls = []

    def fake_move(p_world, *args, **kwargs):
        calls.append(float(np.asarray(p_world)[2]))
        return MoveResult(False, 0.231, 0.0, "timeout")

    h.move_pinch_checked = fake_move
    h.hold_gripper = lambda *args, **kwargs: None
    h.sim = type("FakeSim", (), {"hold": lambda self, g, seconds: None, "gripper": lambda self: 1.0})()
    assert h.grasp_reorient_edge_nut("nut", seat="hex_m36") is False
    assert len(calls) == 1  # no descent or closure after high approach failed


def test_seat_yaw_uses_measured_held_nut_alignment():
    desired = 0.4 + math.pi / 2.0
    base = desired
    error = 0.23
    T = np.eye(4)
    T[:3, :3] = rz(desired + error)
    yaw = seat_tool_yaw_for_measured_nut(T, 0.4, base)
    assert abs((yaw - (base - error) + math.pi) % (2 * math.pi) - math.pi) < 1e-9
    opposite = np.eye(4)
    opposite[:3, :3] = rz(desired + error + math.pi / 3.0)
    assert (
        abs((seat_tool_yaw_for_measured_nut(opposite, 0.4, base) - yaw + math.pi) % (2 * math.pi) - math.pi)
        < 1e-9
    )


def test_swept_held_part_uses_world_up_grasp_yaw_offset():
    # Pocket desired flat-normal yaw is pi/2 at zero fixture yaw. A held nut measured +0.4 rad
    # around world-up relative to the tool must remain aligned when the tool is rotated -0.4 rad.
    desired = math.pi / 2.0
    offset = 0.4
    yaw = desired - offset
    R = R_down_with_yaw(yaw)
    p = np.array([0.07735, -0.0050, 0.133])
    Rpart = rz(desired + offset)
    part_rel = (R.T @ Rpart, np.array([0.0, 0.0, 0.005]))
    clearance, witness = swept_fixture_clearance(
        p,
        R,
        p,
        R,
        np.array([0.0, 0.0]),
        0.0,
        0.048,
        part_class="nut_m36",
        part_rel=part_rel,
        table_plane=(np.array([0.0, 0.0, 1.0]), 0.0),
    )
    assert clearance > 0.0, (clearance, witness)


def test_bolt_head_target_uses_measured_3d_axis_not_flat_projection():
    h = object.__new__(HybridExecutor)
    T = np.eye(4)
    axis = np.array([0.2, -0.4, -math.sqrt(1.0 - 0.2**2 - 0.4**2)])
    T[:3, 0] = axis
    # Build a right-handed frame; only body +X matters for the target.
    T[:3, 1] = np.cross([0.0, 0.0, 1.0], axis)
    T[:3, 1] /= np.linalg.norm(T[:3, 1])
    T[:3, 2] = np.cross(T[:3, 0], T[:3, 1])
    T[:3, 3] = [0.5, -0.2, 0.03]
    h.scene_parts = lambda: {"bolt": ("bolt_m16x50", T, None)}
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    head, _yaw, _width = h.flat_bolt_head_target("bolt")
    true_head = T[:3, 3] + axis * 0.025
    assert abs(head[0] - true_head[0]) < 1e-9
    assert abs(head[1] - true_head[1]) < 1e-9
    projected_wrong = T[:3, 3] + np.array([axis[0], axis[1], 0.0]) / np.linalg.norm(axis[:2]) * 0.025
    assert np.linalg.norm(head[:2] - projected_wrong[:2]) > 0.005


def test_seat_occupancy_uses_oriented_hull_for_edge_on_nut():
    T = np.eye(4)
    T[:3, :3] = rz(math.pi / 2) @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T[:3, 3] = [0.07735, -0.005, 0.138]
    assert part_occupies_seat_geometry("nut_m36", T, "hex_m36")


def test_pure_rotation_sweep_samples_intermediate_collision():
    p = np.array([0.172, 0.0, 0.05])
    sparse_catch, _witness = swept_fixture_clearance(
        p,
        R_down_with_yaw(0.025),
        p,
        R_down_with_yaw(1.825),
        np.zeros(2),
        0.0,
        0.08,
        table_plane=(np.array([0.0, 0.0, 1.0]), 0.0),
    )
    assert sparse_catch < 0.0


def test_tray_wall_is_fixture_collision_geometry():
    p = np.array([-0.1225, 0.0, 0.015])
    R = R_down_with_yaw(math.pi / 2)
    clearance, _witness = swept_fixture_clearance(
        p, R, p, R, np.zeros(2), 0.0, 0.08, table_plane=(np.array([0.0, 0.0, 1.0]), 0.0)
    )
    assert clearance < 0.0


def test_holding_requires_verified_attachment_not_private_contact():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    T = np.eye(4)
    T[:3, 3] = [0.6, 0.0, 0.0155]
    ex.driver = SimpleNamespace(
        scene_parts=lambda: {"nut": ("nut_m36", T, None)},
        _world_pos=lambda x: x[:3, 3],
        pinch_pos_world=lambda: np.array([0.6, 0.0, 0.035]),
        current_tool_rotation=lambda: np.eye(3),
        validate_grasp_attachment=lambda _part: False,
    )
    from brain.symskill.hybrid import g2f_cmd_for_gap

    close = g2f_cmd_for_gap(0.048)
    ex.sim = SimpleNamespace(
        gripper=lambda: close, g_cmd=close, env=SimpleNamespace(_contact_parts=lambda: {"nut"})
    )
    assert not ex._holding_state("nut")


def test_ordered_planner_large_nut_first_and_order_fact_required():
    from brain.symskill.planner import ground, plan

    ex = object.__new__(HybridSymbolicExecutor)
    ex.ordered = True
    ex.goal_seats = {"large_nut": "hex_m36", "small_nut": "hex_m24"}
    ex.operators = make_operators()
    atoms = frozenset(
        {
            ("GripperOpen", ()),
            ("AtTable", ("large_nut",)),
            ("AtTable", ("small_nut",)),
            ("GraspableFlat", ("large_nut",)),
            ("GraspableFlat", ("small_nut",)),
            ("Posture", ("large_nut", "on_edge")),
            ("Posture", ("small_nut", "flat")),
            ("SeatEmpty", ("hex_m36",)),
            ("SeatEmpty", ("hex_m24",)),
            ("SeatAvailableFor", ("large_nut", "hex_m36")),
            ("SeatAvailableFor", ("small_nut", "hex_m24")),
            ("FitsSeat", ("large_nut", "hex_m36")),
            ("FitsSeat", ("small_nut", "hex_m24")),
            ("OrderReady", ("large_nut",)),
        }
    )
    objects = {"large_nut": "nut_m36", "small_nut": "nut_m24", "hex_m36": "hex_m36", "hex_m24": "hex_m24"}
    actions = ex.ordered_actions(ground(ex.operators, objects))
    goal = frozenset(
        {("GripperOpen", ()), ("InSeat", ("large_nut", "hex_m36")), ("InSeat", ("small_nut", "hex_m24"))}
    )
    p = plan(atoms, goal, actions)
    assert p is not None
    assert "?o=large_nut" in str(p[0])
    without_order = atoms - {("OrderReady", ("large_nut",))}
    assert plan(without_order, goal, actions) is None


def test_evaluator_restores_safety_env_even_when_close_fails(monkeypatch):
    import os
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, "scripts")
    import symskill_hybrid_eval

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks import tabletop

    class Env:
        def __init__(self, task):
            pass

        def reset(self, *args):
            raise RuntimeError("reset")

        def close(self):
            raise RuntimeError("close")

    monkeypatch.setenv("RC_SAFETY_STOP", "report")
    monkeypatch.setattr(tabletop, "TabletopEnv", Env)
    monkeypatch.setattr(cell, "load_task_spec", lambda _path: SimpleNamespace(task_id="fake"))
    with pytest.raises(RuntimeError, match="close"):
        symskill_hybrid_eval.run_hybrid("unused", 1)
    assert os.environ["RC_SAFETY_STOP"] == "report"


def test_bolt_pick_not_successful_when_lift_fails():
    h = object.__new__(HybridExecutor)
    h.flat_bolt_head_target = lambda _part: (np.array([0.5, 0.0, 0.03]), 0.0, 0.024)
    Tb = np.eye(4)
    Tb[:3, 3] = [0.5, 0.0, 0.03]
    h.scene_parts = lambda: {"fixture": ("fixture", np.eye(4), None), "bolt": ("bolt_m16x50", Tb, None)}
    h._world_pos = lambda T: T[:3, 3]
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.fixture_state = lambda _poses: (np.zeros(2), 0.0)
    h.rotation_error_to = lambda *_args: 0.0
    h.motion_observer = None
    h.events = []
    h.hold_gripper = lambda *_args: None
    calls = []

    def fake_move(p_world, *_args, **_kwargs):
        calls.append(float(np.asarray(p_world)[2]))
        if len(calls) < 3:
            return MoveResult(True, 0.001, 0.01)
        return MoveResult(False, 0.05, 0.01, "progress stall")

    h.move_pinch_checked = fake_move
    out = h.pick_flat_bolt_head("bolt")
    assert len(calls) == 3
    assert not out["ok"]
    assert not out["lift_ok"]


def test_motion_fails_on_measured_progress_stall_not_clock_deadline():
    class Sim:
        PERIOD = 0.05

        def __init__(self):
            self.t = 0.0

        def q(self):
            return np.zeros(6)

        def target(self):
            return np.zeros(6)

        def time(self):
            return self.t

        def done(self):
            return False

        def gripper(self):
            return 1.0

        def _admissible_step(self, dq):
            return dq

        def _send(self, _delta, _g):
            self.t += self.PERIOD

    h = object.__new__(HybridExecutor)
    h.sim = Sim()
    h.budget_s = 10.0
    h.t0 = 0.0
    h.events = []
    h.motion_observer = None
    out = h.move_pinch(np.array([0.5, 0.0, 0.2]), R_down_with_yaw(0.0), 1.0)
    assert not out.ok
    assert out.reason == "progress stall"
    assert h.sim.time() < 2.0


def test_convex_polygon_overlap_catches_crossing_without_vertex_inside():
    pocket = np.array([[1.0, 0.0], [0.5, 0.866], [-0.5, 0.866], [-1.0, 0.0], [-0.5, -0.866], [0.5, -0.866]])
    thin_crosser = np.array([[-2.0, 0.25], [2.0, 0.25], [2.0, 0.35], [-2.0, 0.35]])
    assert convex_polygons_overlap(thin_crosser, pocket)
    disjoint = thin_crosser + np.array([0.0, 2.0])
    assert not convex_polygons_overlap(disjoint, pocket)


def test_rotation_sweep_samples_exactly_180_degree_turn():
    p = np.array([0.172, 0.0, 0.05])
    R0 = R_down_with_yaw(0.0)
    R180 = np.diag([-1.0, 1.0, -1.0])
    clearance, _witness = swept_fixture_clearance(
        p, R0, p, R180, np.zeros(2), 0.0, 0.08, table_plane=(np.array([0.0, 0.0, 1.0]), 0.0)
    )
    assert clearance < 0.0


def test_carried_hull_catches_tray_wall_between_vertices():
    # Reviewer counterexample: the tray wall crosses the carried hull interior at
    # (-.123,.025,.020), between hull vertices. Vertex-only clearance reported positive.
    part_pos = np.array([-0.130, 0.0, 0.030])
    tool_pos = np.array([-0.123, 0.0, 0.4])
    R = np.eye(3)
    clearance, _witness = swept_fixture_clearance(
        tool_pos,
        R,
        tool_pos,
        R,
        np.zeros(2),
        0.0,
        0.05,
        part_class="nut_m36",
        part_rel=(R, part_pos - tool_pos),
        table_plane=(np.array([0.0, 0.0, 1.0]), 0.0),
    )
    assert clearance < 0.0


def test_seat_occupancy_uses_chamfered_pocket_volume():
    T = np.eye(4)
    T[:3, :3] = rz(math.pi / 2) @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T[:3, 3] = [0.07735, -0.005, 0.1415]
    world = part_occupies_seat_geometry("nut_m36", T, "hex_m36")
    assert world  # edge-on hull bottom is 1 mm into the mouth chamfer, not merely inside the xy hex


def test_lip_resting_state_is_expressible_and_replannable():
    ops = make_operators()
    objects = {"large_nut": "nut_m36", "hex_m36": "hex_m36"}
    acts = ground(ops, objects)
    atoms = frozenset(
        {
            ("GripperOpen", ()),
            ("Posture", ("large_nut", "flat")),
            ("GraspableFlat", ("large_nut",)),
            ("OnSeatMouth", ("large_nut", "hex_m36")),
            ("FitsSeat", ("large_nut", "hex_m36")),
            ("SeatAvailableFor", ("large_nut", "hex_m36")),
        }
    )
    goal = frozenset({("GripperOpen", ()), ("InSeat", ("large_nut", "hex_m36"))})
    p = plan(atoms, goal, acts)
    assert [str(a) for a in p] == [
        "pick_flat_nut(?o=large_nut)",
        "seat_nut_pocket(?o=large_nut, ?s=hex_m36)",
    ]


def test_seated_supported_nut_under_closed_jaws_is_not_holding():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    T = np.eye(4)
    T[:3, :3] = rz(math.pi / 2)
    T[:3, 3] = [0.07735, -0.005, 0.1155]
    pinch = np.array([0.07735, -0.005, 0.1365])
    ex.driver = SimpleNamespace(
        scene_parts=lambda: {"nut": ("nut_m36", T, None)},
        _world_pos=lambda x: x[:3, 3],
        pinch_pos_world=lambda: pinch,
        current_tool_rotation=lambda: np.eye(3),
        validate_grasp_attachment=lambda _part: False,
    )
    closed = 0.0
    ex.sim = SimpleNamespace(gripper=lambda: closed, g_cmd=closed)
    assert not ex._holding_state("nut")


def test_post_release_seat_verification_rejects_lip_rest():
    from types import SimpleNamespace

    for z_offset, expected in ((0.0, True), (0.00936, False)):
        h = object.__new__(HybridExecutor)
        T = _local_seated_T(z_offset=z_offset)
        T[2, 3] -= 0.187  # scene poses are robot-base relative; _world_pos adds BASE_Z
        Tf = np.eye(4)
        Tf[2, 3] = -0.187
        h.scene_parts = lambda T=T, Tf=Tf: {"nut": ("nut_m36", T, None), "fixture": ("fixture", Tf, None)}
        h.fixture_state = lambda _poses: (np.zeros(2), 0.0)
        h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
        h._world_pos = lambda x: x[:3, 3] + np.array([0.0, 0.0, 0.187])
        h.grasp_yaw = math.pi / 2
        h.events = []
        h.sim = SimpleNamespace(gripper=lambda: 0.5, done=lambda: False)
        h.hold_gripper = lambda *_args: None
        h.move_pinch_checked = lambda *args, **kwargs: MoveResult(True, 0.001, 0.01)
        h.current_tool_rotation = lambda: R_down_with_yaw(math.pi / 2)
        h.pinch_pos_world = lambda: np.array([0.4, 0.0, 0.25])
        Rsel = R_down_with_yaw(math.pi / 2)
        high = np.array([0.07735, -0.005, 0.265])
        descent = np.array([0.07735, -0.005, 0.133])
        h.seat_release_motion = lambda *args, _R=Rsel, _h=high, _d=descent, **kwargs: {
            "yaw": math.pi / 2,
            "R": _R,
            "high": _h,
            "descent": _d,
            "z_above": 0.018,
            "chance": {"probability": 0.0},
        }
        assert h.seat_nut_pocket("nut", "hex_m36") is expected


def test_polygon_edge_crossing_test_is_mutation_sensitive(monkeypatch):
    pocket = np.array([[1.0, 0.0], [0.5, 0.866], [-0.5, 0.866], [-1.0, 0.0], [-0.5, -0.866], [0.5, -0.866]])
    crosser = np.array([[-2.0, 0.25], [2.0, 0.25], [2.0, 0.35], [-2.0, 0.35]])
    assert convex_polygons_overlap(crosser, pocket)
    import brain.symskill.collision as collision

    monkeypatch.setattr(collision, "_segments_intersect", lambda *args: False)
    assert not convex_polygons_overlap(crosser, pocket)


def test_progress_stall_trips_with_30ms_ticks():
    class Sim:
        PERIOD = 0.03

        def __init__(self):
            self.t = 0.0

        def q(self):
            return np.zeros(6)

        def target(self):
            return np.zeros(6)

        def time(self):
            return self.t

        def done(self):
            return False

        def gripper(self):
            return 1.0

        def _admissible_step(self, dq):
            return dq

        def _send(self, _delta, _g):
            self.t += self.PERIOD

    h = object.__new__(HybridExecutor)
    h.sim = Sim()
    h.budget_s = 10.0
    h.t0 = 0.0
    h.events = []
    h.motion_observer = None
    out = h.move_pinch(np.array([0.5, 0.0, 0.2]), R_down_with_yaw(0.0), 1.0)
    assert not out.ok
    assert out.reason == "progress stall"
    assert h.sim.time() < 0.5


def test_candidate_collision_is_rejected_before_send(monkeypatch):
    class Sim:
        PERIOD = 0.05

        def __init__(self):
            self.t = 0.0
            self.sends = 0

        def q(self):
            return np.zeros(6)

        def target(self):
            return np.zeros(6)

        def time(self):
            return self.t

        def done(self):
            return False

        def gripper(self):
            return 1.0

        def _admissible_step(self, dq):
            return dq

        def _send(self, _delta, _g):
            self.sends += 1
            self.t += self.PERIOD

    h = object.__new__(HybridExecutor)
    h.sim = Sim()
    h.budget_s = 10.0
    h.t0 = 0.0
    h.events = []
    h.motion_observer = None
    h.pinch_pos_world = lambda: np.zeros(3)
    h.current_tool_rotation = lambda: np.eye(3)
    h.pinch_pos_for_q = lambda _q: np.zeros(3)
    h.tool_rotation_for_q = lambda _q: np.eye(3)
    import brain.symskill.hybrid as hybrid

    monkeypatch.setattr(hybrid, "swept_fixture_clearance", lambda *args, **kwargs: (-0.002, {"kind": "test"}))
    ctx = {
        "fixture_xy": np.zeros(2),
        "fixture_yaw": 0.0,
        "part_class": None,
        "part_rel": None,
        "margin": -0.0002,
        "table_plane": (np.array([0.0, 0.0, 1.0]), 0.0),
    }
    out = h.move_pinch(np.array([0.5, 0.0, 0.2]), R_down_with_yaw(0.0), 1.0, collision_context=ctx)
    assert not out.ok
    assert out.reason == "candidate path collision"
    assert h.sim.sends == 0


def test_grasp_attachment_validation_clears_when_tracking_lost():
    h = object.__new__(HybridExecutor)
    rel = np.eye(4)
    h.grasp_evidence = {"nut": {"verified": True, "rel": rel}}
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.0, 0.0]
    cov = np.zeros((6, 6))
    h.scene_parts = lambda: {"nut": ("nut_m36", T, cov)}
    h.part_pose_world = lambda x: x
    h.tool_pose_world = lambda: np.eye(4)
    assert not h.validate_grasp_attachment("nut")
    assert not h.grasp_evidence["nut"]["verified"]

    T0 = np.eye(4)
    h.scene_parts = lambda: {"nut": ("nut_m36", T0, cov)}
    h.grasp_evidence["nut"]["verified"] = True
    assert h.validate_grasp_attachment("nut")


def test_bolt_pick_requires_observed_displacement_even_when_lift_motion_converges():
    h = object.__new__(HybridExecutor)
    h.flat_bolt_head_target = lambda _part: (np.array([0.5, 0.0, 0.03]), 0.0, 0.024)
    Tb = np.eye(4)
    Tb[:3, 3] = [0.5, 0.0, 0.03]
    h.scene_parts = lambda: {"fixture": ("fixture", np.eye(4), None), "bolt": ("bolt_m16x50", Tb, None)}
    h._world_pos = lambda T: T[:3, 3]
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.fixture_state = lambda _poses: (np.zeros(2), 0.0)
    h.rotation_error_to = lambda *_args: 0.0
    h.motion_observer = None
    h.events = []
    h.hold_gripper = lambda *_args: None
    h.start_grasp_tracking = lambda *_args, **_kwargs: None
    h.verify_grasp_co_motion = lambda *_args: False
    h.support_separation_m = lambda *_args: 0.0
    h.move_pinch_checked = lambda *args, **kwargs: MoveResult(True, 0.001, 0.01)
    out = h.pick_flat_bolt_head("bolt")
    assert not out["ok"]
    assert not out["lift_ok"]
    assert out["bolt_displacement"] < 0.025


def test_holding_accepts_aperture_obstruction_with_verified_attachment():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    T = np.eye(4)
    T[:3, 3] = [0.6, 0.0, 0.035]
    ex.driver = SimpleNamespace(
        scene_parts=lambda: {"nut": ("nut_m36", T, None)},
        _world_pos=lambda x: x[:3, 3],
        pinch_pos_world=lambda: np.array([0.6, 0.0, 0.035]),
        current_tool_rotation=lambda: np.eye(3),
        tracked_part_pose_world=lambda _part: None,
        grasp_evidence={"nut": {"verified": True}},
    )
    from brain.symskill.hybrid import PARTS, g2f_cmd_for_gap

    width = float(PARTS["nut_m36"]["across_flats"])
    close_cmd = g2f_cmd_for_gap(width - 0.0075)
    measured_cmd = g2f_cmd_for_gap(width)
    ex.sim = SimpleNamespace(gripper=lambda: measured_cmd, g_cmd=close_cmd)
    assert ex._holding_state("nut")


def test_holding_uses_verification_aperture_uncertainty_consistently():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    width = 0.06666404942775142
    gap = 0.047703999008439385
    slack = 0.022
    measured_cmd = g2f_cmd_for_gap(gap)
    pinch = np.array([0.6, -0.4, 0.2])
    offset = np.array([-0.0035, 0.0062, -0.0093])
    rel = np.eye(4)
    rel[:3, :3] = rz(math.pi / 6.0)
    rel[:3, 3] = offset
    tracked = np.eye(4)
    tracked[:3, :3] = rel[:3, :3]
    tracked[:3, 3] = pinch + offset
    scene_T = tracked.copy()

    def driver_with_evidence(evidence):
        return SimpleNamespace(
            scene_parts=lambda: {"nut": ("nut_m36", scene_T, np.zeros((6, 6)))},
            _world_pos=lambda x: x[:3, 3],
            pinch_pos_world=lambda: pinch,
            current_tool_rotation=lambda: np.eye(3),
            tracked_part_pose_world=lambda _part: tracked,
            grasp_evidence={"nut": evidence},
        )

    ex.sim = SimpleNamespace(gripper=lambda: measured_cmd, g_cmd=measured_cmd)
    evidence = {"verified": True, "rel": rel, "aperture_part_width": width, "aperture_slack": slack}
    ex.driver = driver_with_evidence(evidence)
    assert ex._holding_state("nut")
    ex.driver = driver_with_evidence({"verified": True, "rel": rel})
    assert not ex._holding_state("nut")


def test_engine_pad_envelope_catches_fixture_overlap_pose():
    p = np.array([0.1595, 0.0, 0.040])
    R = R_down_with_yaw(0.0)
    clearance, witness = swept_fixture_clearance(
        p, R, p, R, np.zeros(2), 0.0, 0.08, table_plane=(np.array([0.0, 0.0, 1.0]), 0.0)
    )
    assert clearance < 0.0
    assert witness["kind"] == "finger_pad"


def test_expected_clearance_matches_independent_monte_carlo_with_correlation():
    center = np.array([0.17, 0.12])
    inds = [0, 1, 5]
    c3 = np.array([[2.25e-6, 1.5e-6, 0.9e-8], [1.5e-6, 4.0e-6, 1.2e-8], [0.9e-8, 1.2e-8, 4.0e-4]])
    cov = np.zeros((6, 6))
    cov[np.ix_(inds, inds)] = c3
    expected = expected_tool_clearance(center, 0.0, np.zeros(2), 0.0, cov, nodes=9, rotation_cov=cov)

    rng = np.random.default_rng(12)
    samples = rng.multivariate_normal(np.zeros(3), c3, 50_000)
    mc = float(np.mean([tool_clearance(center + x[:2], 0.0, np.zeros(2), x[2]) for x in samples]))
    assert abs(expected - mc) < 6e-5


def test_chance_constraint_uses_collision_tail_and_epsilon():
    cov = np.zeros((6, 6))
    cov[0, 0] = 0.003**2
    narrow = clearance_chance(lambda d: 0.012 - d[0], cov)
    wide_cov = cov.copy()
    wide_cov[0, 0] = 0.004**2
    wide = clearance_chance(lambda d: 0.008 - d[0], wide_cov)
    assert narrow["linear_probability"] == pytest.approx(3.168673532131255e-05, rel=1e-3)
    assert narrow["probability"] >= narrow["linear_probability"]
    assert narrow["feasible"]
    assert wide["linear_probability"] == pytest.approx(0.02275013194817921, rel=1e-3)
    assert wide["probability"] >= wide["linear_probability"]
    assert not wide["feasible"]


def test_asymmetric_fixture_makes_correct_bolt_flip_win():
    # Shaft axis sign is ambiguous under the bolt's flip symmetry. With the fixture only on the
    # +x side, the correct -x head interpretation is clear while the reversed flip puts the jaws
    # inside the fixture block. A probability-tail or camera-side sign reversal flips the winner.
    bolt_centre = np.array([-0.040, 0.0])
    fixture = np.zeros(2)
    cov = np.diag([1e-6, 1e-6, 1e-9, 0.0, 0.0, 1e-4])
    outcomes = {}
    for axis_sign in (-1.0, 1.0):
        head = bolt_centre + np.array([axis_sign * 0.025, 0.0])
        shaft_yaw = math.atan2(0.0, axis_sign)
        opening_yaw = shaft_yaw + math.pi / 2.0
        outcomes[axis_sign] = chance_tool_clearance(head, opening_yaw, fixture, 0.0, cov)
    assert outcomes[-1.0]["feasible"]
    assert outcomes[-1.0]["clearance"] > 0.0
    assert not outcomes[1.0]["feasible"]
    assert outcomes[1.0]["clearance"] < 0.0


def test_cross_covariance_cancels_shared_relative_translation_error():
    shared = np.zeros((6, 6))
    shared[:2, :2] = np.array([[4e-6, 1e-6], [1e-6, 4e-6]])
    shared[5, 5] = 1e-4
    out = clearance_pose_covariance(shared, shared, shared)
    assert out[:2, :2] == pytest.approx(np.zeros((2, 2)), abs=1e-12)
    assert out[5, 5] == pytest.approx(0.0, abs=1e-12)

    object_only = np.zeros((6, 6))
    object_only[5, 5] = 2e-4
    fixture_only = np.zeros((6, 6))
    fixture_only[5, 5] = 1e-4
    independent = clearance_pose_covariance(object_only, fixture_only, None)
    assert independent[5, 5] == pytest.approx(3e-4)


def test_sat_positive_clearance_uses_largest_axis_separation():
    from brain.symskill.hybrid import convex_collision_data, sat_convex_clearance

    a = convex_collision_data(
        np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0], [0.0, 0.0, 1.1], [0.1, 0.1, 1.1]])
    )
    # y separation is only 1 mm but z separation is 90 mm. Treating the first separating axis as
    # the clearance makes a high corridor look razor-thin; the correct conservative gap is 90 mm.
    b = convex_collision_data(
        np.array(
            [[0.0, 0.101, 0.0], [0.1, 0.101, 0.0], [0.0, 0.201, 0.0], [0.0, 0.101, 0.9], [0.1, 0.201, 0.9]]
        )
    )
    assert sat_convex_clearance(a, b) == pytest.approx(0.1)


def test_compiled_pad_centre_depth_depends_on_aperture():
    closed = pad_centre_local(1.0, 0.0107)
    open_ = pad_centre_local(1.0, 0.1272)
    assert closed == pytest.approx(np.array([0.009220, 0.0, -0.027206]), abs=2e-6)
    assert open_ == pytest.approx(np.array([0.067465, 0.0, -0.050705]), abs=2e-6)
    assert open_[2] < closed[2] - 0.020


def test_noisy_pose_adapter_uses_mode_aware_fixed_posterior_errors():
    from brain.symskill.scene import Scene, SceneObject, TablePlane, perception_covariance
    from brain.symskill.sim_interface import (
        HELD_POSTERIOR_COVARIANCE,
        STATIC_POSTERIOR_COVARIANCE,
        NoisyPoseEngineAdapter,
    )
    from brain.types import PoseSE3

    adapter = object.__new__(NoisyPoseEngineAdapter)
    adapter.noise_rng = np.random.default_rng(7)
    adapter._pose_errors = {}
    adapter._held_errors = {}
    adapter._initial_z = {}
    cov = perception_covariance()
    obj = SceneObject("part", "nut_m36", PoseSE3.identity(), cov, {"nut_m36": 1.0}, {})
    scene = Scene((obj,), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))), {})
    with pytest.MonkeyPatch.context() as mp:
        import brain.symskill.sim_interface as si

        mp.setattr(si.EngineAdapter, "scene", lambda _self: scene)
        first = NoisyPoseEngineAdapter.scene(adapter)
        second = NoisyPoseEngineAdapter.scene(adapter)
    T1 = first.objects[0].pose.to_matrix()
    T2 = second.objects[0].pose.to_matrix()
    assert np.allclose(T1, T2)
    assert not np.allclose(T1, np.eye(4))
    assert first.objects[0].pose_covariance is STATIC_POSTERIOR_COVARIANCE

    lifted_T = np.eye(4)
    lifted_T[2, 3] = 0.04
    lifted = SceneObject("part", "nut_m36", PoseSE3.from_matrix(lifted_T), cov, {"nut_m36": 1.0}, {})
    held_scene = Scene((lifted,), scene.table, {})
    with pytest.MonkeyPatch.context() as mp:
        import brain.symskill.sim_interface as si

        mp.setattr(si.EngineAdapter, "scene", lambda _self: held_scene)
        held_first = NoisyPoseEngineAdapter.scene(adapter)
        held_second = NoisyPoseEngineAdapter.scene(adapter)
    assert held_first.objects[0].pose_covariance is HELD_POSTERIOR_COVARIANCE
    assert np.allclose(held_first.objects[0].pose.to_matrix(), held_second.objects[0].pose.to_matrix())
    assert not np.allclose(held_first.objects[0].pose.to_matrix()[:3, :3], T1[:3, :3])


def test_observed_adapter_scene_never_uses_engine_truth():
    import inspect

    from brain.symskill.sim_interface import ObservedEngineAdapter

    src = inspect.getsource(ObservedEngineAdapter.scene)
    assert ".truth" not in src
    assert "super().scene" not in src
    assert "provider.scene" in src

    import brain.symskill.hybrid as hybrid

    assert ".truth(" not in inspect.getsource(hybrid)


def test_camera_runtime_never_reads_task_inventory_or_engine_object_state():
    """AST boundary guard across EVERY runtime module under brain/ (perception, symskill, and
    transitive imports).

    Joint encoders, RGB, gripper aperture, online calibration, static CAD assets and the public
    instruction/goal spec are legal runtime inputs. Truth instance inventory, live `env.data`,
    live `env.model`, and surveyed nominal fixture poses are forbidden in runtime modules.
    """
    import ast
    import inspect
    import textwrap
    from pathlib import Path

    from brain.symskill.sim_interface import ObservedEngineAdapter

    repo_root = Path(__file__).resolve().parents[2]
    brain_root = repo_root / "brain"

    def dotted(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = dotted(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return ""

    FORBIDDEN_DYNAMIC_ATTRS = frozenset(
        {
            "data",
            "model",
            "part_pose",
            "fixture_pose",
            "truth",
            "parts",
            "goals",
            "description",
            "decoys",
            "ordered",
            "seats",
            "cam_xpos",
            "cam_xmat",
        }
    )
    FORBIDDEN_TASK_ATTRS = frozenset({"parts", "goals", "description", "decoys", "ordered", "seats"})
    FORBIDDEN_SEAT_LITERALS = frozenset({"hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"})

    def violations(
        src: str,
        *,
        allow_own_cad_camera: bool = False,
        forbid_seat_literals: bool = False,
        forbid_surveyed_table: bool = False,
    ) -> list[str]:
        tree = ast.parse(textwrap.dedent(src))
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                name = dotted(node)
                if (
                    any(name == f"task.{a}" or name.endswith(f".task.{a}") for a in FORBIDDEN_TASK_ATTRS)
                    or name.endswith(
                        ("env.data", "env.model", "env.seats", "env.part_pose", "env.fixture_pose")
                    )
                    or name in {"g.part", "goal.part"}
                ):
                    out.append(name)
                elif name.endswith((".cam_xpos", ".cam_xmat")):
                    if not (allow_own_cad_camera and name.startswith("self.data.")):
                        out.append(name)
                elif forbid_surveyed_table and node.attr in {"table_top_z_base", "table_z_in_base"}:
                    out.append(name)
            if (
                isinstance(node, ast.Name)
                and forbid_surveyed_table
                and node.id in {"table_top_z_base", "table_z_in_base"}
            ):
                out.append(node.id)
            if isinstance(node, ast.ImportFrom) and forbid_surveyed_table:
                for alias in node.names:
                    if alias.name in {"table_top_z_base", "table_z_in_base"}:
                        out.append(f"import:{alias.name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if forbid_seat_literals and node.value in FORBIDDEN_SEAT_LITERALS:
                    out.append(f"seat_literal:{node.value!r}")
                if forbid_surveyed_table and node.value in {"table_top_z_base", "table_z_in_base"}:
                    out.append(f"table_literal:{node.value!r}")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "truth":
                    out.append(dotted(node.func))
                # Dynamic attribute access: getattr(obj, "data"|"goals"|"description"|"decoys"|...) or attrgetter(...)
                fn_name = dotted(node.func)
                if fn_name == "getattr" and len(node.args) >= 2:
                    tgt = dotted(node.args[0])
                    attr_node = node.args[1]
                    if isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str):
                        attr_s = attr_node.value
                        if attr_s in FORBIDDEN_DYNAMIC_ATTRS:
                            out.append(f"getattr({tgt},{attr_s!r})")
                        elif attr_s == "part" and tgt in {"g", "goal"}:
                            out.append(f"getattr({tgt},'part')")
                    elif tgt in {"env", "self.env", "task"} or tgt.endswith((".env", ".task")):
                        out.append(f"getattr({tgt},<dynamic>)")
                elif fn_name.endswith("attrgetter"):
                    for arg in node.args:
                        if (
                            isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and any(tok in FORBIDDEN_DYNAMIC_ATTRS for tok in arg.value.split("."))
                        ):
                            out.append(f"attrgetter({arg.value!r})")
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "__dict__"
                and isinstance(node.slice, ast.Constant)
                and node.slice.value in FORBIDDEN_DYNAMIC_ATTRS
            ):
                out.append(f"{dotted(node.value)}[{node.slice.value!r}]")
        return out

    def scan_sim_interface_source(src: str) -> list[str]:
        """Scan all inherited EngineAdapter methods (excluding oracle-only truth/scene) and all of ObservedEngineAdapter."""
        tree = ast.parse(textwrap.dedent(src))
        out = []
        oracle_only_methods = {"truth", "scene"}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "ObservedEngineAdapter":
                out.extend(violations(ast.unparse(node)))
            elif isinstance(node, ast.ClassDef) and node.name == "EngineAdapter":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name in oracle_only_methods:
                        continue
                    out.extend(violations(ast.unparse(item)))
        return out

    # Explicit oracle / scorer / offline-teacher modules excluded from runtime scan.
    non_runtime_symskill = {
        "perception_scoring.py",
        "scene.py",
        "evaluation.py",
        "teacher.py",
        "executor.py",
        "sim_interface.py",  # scanned below excluding oracle-only truth()/scene()/NoisyPoseEngineAdapter
        "isaac_cell.py",
    }

    runtime_files: set[Path] = set()
    # 1. Every perception module under brain/perception/.
    for path in sorted((brain_root / "perception").rglob("*.py")):
        runtime_files.add(path)
    # 2. Every runtime symskill module under brain/symskill/.
    for path in sorted((brain_root / "symskill").rglob("*.py")):
        if path.name not in non_runtime_symskill:
            runtime_files.add(path)
    # 3. Transitive closure of every `brain.*` import from runtime modules.
    queue = list(runtime_files) + [brain_root / "symskill" / "sim_interface.py"]
    seen_queue = set(queue)
    while queue:
        current = queue.pop()
        tree = ast.parse(current.read_text())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names if alias.name.startswith("brain.")]
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("brain"):
                mods = [node.module]
            for mod in mods:
                candidate = repo_root / Path(*mod.split(".")).with_suffix(".py")
                if (
                    candidate.exists()
                    and candidate.name not in non_runtime_symskill
                    and candidate not in runtime_files
                ):
                    runtime_files.add(candidate)
                    if candidate not in seen_queue:
                        seen_queue.add(candidate)
                        queue.append(candidate)

    assert (brain_root / "perception" / "joint_pose.py") in runtime_files
    assert (brain_root / "perception" / "joint_multicam_fusion.py") in runtime_files
    assert (brain_root / "perception" / "camera_localization.py") in runtime_files
    assert (brain_root / "symskill" / "hybrid.py") in runtime_files

    surveyed_table_forbidden_files = {
        "observed_scene.py",
        "goal_binding.py",
        "hybrid.py",
    }
    for path in sorted(runtime_files):
        rel = path.relative_to(repo_root)
        forbid_table = (
            path.name in surveyed_table_forbidden_files or (brain_root / "perception") in path.parents
        )
        found = violations(
            path.read_text(),
            allow_own_cad_camera=(path.name == "arm_reference.py"),
            forbid_surveyed_table=forbid_table,
        )
        assert found == [], f"Leak guard violation in {rel}: {found}"

    # Scan ALL inherited EngineAdapter methods (excluding oracle-only truth()/scene()) and all of ObservedEngineAdapter.
    sim_if_src = (brain_root / "symskill" / "sim_interface.py").read_text()
    assert scan_sim_interface_source(sim_if_src) == []

    # Self-poisoning proof 1: static truth reads in ObservedEngineAdapter and brain/perception/joint_pose.py.
    adapter_src = inspect.getsource(ObservedEngineAdapter)
    poisoned_adapter = (
        adapter_src + "\nobserved_parts = [p for p in env.task.parts if p.name in goal_parts]\n"
    )
    assert any(name.endswith("env.task.parts") for name in violations(poisoned_adapter))

    joint_pose_src = (brain_root / "perception" / "joint_pose.py").read_text()
    poisoned_joint_pose = (
        joint_pose_src + "\ndef _leaked(env):\n    return env.data.qpos, env.part_pose('nut')\n"
    )
    jp_violations = violations(poisoned_joint_pose)
    assert any(name.endswith("env.data") for name in jp_violations)
    assert any(name.endswith(".part_pose") for name in jp_violations)

    # Self-poisoning proof 2: dynamic getattr injection (must be rejected!).
    dyn_poison = "def _dyn(env):\n    return getattr(env, 'data').qpos, getattr(env, 'part_pose')('nut')\n"
    dyn_violations = violations(dyn_poison)
    assert any("getattr(env,'data')" in v for v in dyn_violations)
    assert any("getattr(env,'part_pose')" in v for v in dyn_violations)

    # Self-poisoning proof 3: inherited EngineAdapter method truth-read injection (must be rejected!).
    poisoned_sim_if = sim_if_src.replace(
        "def target(self) -> np.ndarray:\n        return np.array(self.env.target, dtype=np.float64)",
        "def target(self) -> np.ndarray:\n        _ = self.env.data.qpos, self.env.part_pose('p')\n        return np.array(self.env.target, dtype=np.float64)",
    )
    assert poisoned_sim_if != sim_if_src
    inh_violations = scan_sim_interface_source(poisoned_sim_if)
    assert any(v.endswith("env.data") for v in inh_violations)
    assert any(v.endswith("env.part_pose") for v in inh_violations)

    # Forbid nominal side-camera poses, solve_rgb, and surveyed nominal fixture/table poses in runtime perception.
    obs_src = (brain_root / "symskill" / "observed_scene.py").read_text()
    assert ".nominal" not in obs_src
    assert "solve_rgb" not in obs_src
    assert "table_top_z_base" not in obs_src
    jmf_src = (brain_root / "perception" / "joint_multicam_fusion.py").read_text()
    assert '["fixture"]["nominal"]' not in jmf_src
    gb_src = (brain_root / "symskill" / "goal_binding.py").read_text()
    assert "_hex_nut_class" not in gb_src
    assert "InstructionGoalRelation" not in gb_src

    # Scan scripts/symskill_hybrid_eval.py (entire run_hybrid path up to and including planner call)
    # with ZERO exemption for task.goals / task.description / task.decoys / seat literals.
    eval_src = (repo_root / "scripts" / "symskill_hybrid_eval.py").read_text()
    assert violations(eval_src, forbid_seat_literals=True, forbid_surveyed_table=True) == []

    # Self-poisoning proof 4: injecting task.goals / task.description / task.decoys / env.seats /
    # seat literals into run_hybrid and surveyed table reads into observed_scene must fail the guard!
    for snippet, expected_tok in (
        ("\n_leak = task.goals\n", "task.goals"),
        ("\n_leak = task.description\n", "task.description"),
        ("\n_leak = task.decoys\n", "task.decoys"),
        ("\n_leak = getattr(task, 'goals', ())\n", "getattr(task,'goals')"),
        ("\n_leak = env.seats\n", "env.seats"),
        ("\n_leak = 'hex_m30'\n", "seat_literal:'hex_m30'"),
    ):
        found_leak = violations(eval_src + snippet, forbid_seat_literals=True, forbid_surveyed_table=True)
        assert any(expected_tok in v for v in found_leak), f"guard missed {expected_tok}: {found_leak}"

    poisoned_obs = obs_src + "\nfrom brain.symskill.cell import table_top_z_base\n_z = table_top_z_base()\n"
    obs_leak = violations(poisoned_obs, forbid_surveyed_table=True)
    assert any("table_top_z_base" in v for v in obs_leak), f"guard missed table_top_z_base: {obs_leak}"


def test_observation_provider_output_changes_with_camera_pixels(monkeypatch):
    import threading
    from types import SimpleNamespace

    from brain.symskill.observed_scene import ObservationSceneProvider
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    provider = object.__new__(ObservationSceneProvider)
    provider._lock = threading.Lock()
    provider._latest_scene = None
    provider._latest_raw = None
    provider._worker = None
    provider._closed = False
    provider.update_count = 0
    provider.last_update_wall_s = 0.0
    provider.recent_update_wall_s = []

    def measured(self, packed):
        value = float(packed["left"][0][0, 0, 0])
        T = np.eye(4)
        T[0, 3] = value / 255.0
        obj = SceneObject("part", "nut_m36", PoseSE3.from_matrix(T), np.eye(6), {"nut_m36": 1.0}, {})
        table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4)))
        return Scene((obj,), table, {}), 0.0

    monkeypatch.setattr(ObservationSceneProvider, "_measure", measured)
    monkeypatch.setattr(
        ObservationSceneProvider,
        "_capture_occluders",
        lambda self, obs: {v: np.zeros((2, 2)) for v in ("left", "right", "wrist")},
    )
    obs = SimpleNamespace(
        joint_pos=np.zeros(6),
        gripper=1.0,
        images={v: np.zeros((2, 2, 3), dtype=np.uint8) for v in ("left", "right", "wrist")},
    )
    provider.update(obs, 0, 0.0, block=True)
    black_x = provider.scene().objects[0].pose.to_matrix()[0, 3]
    for image in obs.images.values():
        image[:] = 255
    provider.update(obs, 0, 0.1, block=True)
    white_x = provider.scene().objects[0].pose.to_matrix()[0, 3]
    assert black_x == pytest.approx(0.0)
    assert white_x == pytest.approx(1.0)


def test_nut_seating_rotations_from_rel_handles_tilted_hex_flats_grasp():
    # Simulate an on-edge nut grasped across opposite hex flats with tool pitched 25 deg from vertical.
    a = math.radians(25.0)
    ca, sa = math.cos(a), math.sin(a)
    rel_R = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, sa, -ca],
            [0.0, ca, sa],
        ],
        dtype=np.float64,
    )
    rots = HybridExecutor._nut_seating_rotations_from_rel(
        rel_R, fyaw=0.25, table_plane=(np.array([0.0, 0.0, 1.0]), 0.0)
    )
    assert len(rots) >= 6
    n_hat = np.array([0.0, 0.0, 1.0])
    for _yaw_t, R_tool in rots:
        R_nut = R_tool @ rel_R
        # Nut hole axis (+Z) must be aligned vertically with table normal.
        assert abs(float(np.dot(R_nut[:, 2], n_hat))) == pytest.approx(1.0, abs=1e-6)
        # Tool must approach from above/oblique and never trap a pad underneath the nut.
        assert float(np.dot(R_tool[:, 2], -n_hat)) >= 0.05
        assert abs(float(np.dot(R_tool[:, 0], n_hat))) <= 0.35


def test_grasp_tracking_counts_only_distinct_post_reference_observations():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    def scene_at(t):
        obj = SceneObject("nut", "nut_m36", PoseSE3.identity(), np.zeros((6, 6)), {"nut_m36": 1.0}, {})
        table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
        return Scene((obj,), table, {"left": t, "right": t, "wrist": t})

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {}
    h.part_pose_world = lambda T: T
    h.tool_pose_world = lambda: np.eye(4)
    sim = SimpleNamespace(t=5.0, current=scene_at(5.0))
    sim.time = lambda: sim.t
    sim.scene = lambda: sim.current
    sim.observation_time = lambda: sim.current.timestamps["left"]
    sim.q = lambda: np.zeros(6)
    h.sim = sim

    h.start_grasp_tracking("nut")
    h.update_grasp_tracking("nut")
    assert h.grasp_tracking["nut"]["samples"] == []

    sim.current = scene_at(4.8)  # stale pre-reference exposure, even though it is newly completed
    h.update_grasp_tracking("nut")
    assert h.grasp_tracking["nut"]["samples"] == []

    sim.current = scene_at(5.2)
    h.update_grasp_tracking("nut")
    assert len(h.grasp_tracking["nut"]["samples"]) == 1
    h.update_grasp_tracking("nut")
    assert len(h.grasp_tracking["nut"]["samples"]) == 1


def test_grasp_tracking_compares_part_and_tool_at_the_same_exposure():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    def scene_at(t):
        obj = SceneObject("nut", "nut_m36", PoseSE3.identity(), np.zeros((6, 6)), {"nut_m36": 1.0}, {})
        table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
        return Scene((obj,), table, {"left": t, "right": t, "wrist": t})

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {}
    h.part_pose_world = lambda T: T
    exposure_q = np.zeros(6)
    current_q = np.array([0.7, -0.4, 0.3, 0.2, -0.5, 0.1])
    sim = SimpleNamespace(t=5.0, current=scene_at(5.0))
    sim.time = lambda: sim.t
    sim.scene = lambda: sim.current
    sim.observation_time = lambda: sim.current.timestamps["left"]
    sim.q = lambda: current_q
    sim.observation_state = lambda: (sim.current, exposure_q)
    h.sim = sim

    h.start_grasp_tracking("nut")
    assert h.grasp_tracking["nut"]["rel"] == pytest.approx(np.linalg.inv(h.tool_pose_for_q(exposure_q)))
    sim.current = scene_at(5.2)
    h.update_grasp_tracking("nut")
    sample = h.grasp_tracking["nut"]["samples"][-1]
    predicted = h.tool_pose_for_q(exposure_q) @ h.grasp_tracking["nut"]["rel"]
    assert sample["translation"] == pytest.approx(-predicted[:3, 3])


def test_grasp_co_motion_uses_post_reference_endpoint_not_sample_repetition():
    h = object.__new__(HybridExecutor)
    rel = np.eye(4)
    h.grasp_tracking = {"nut": {"rel": rel, "samples": [(0.001, 0.01)], "active": True}}
    h.grasp_evidence = {}
    T = np.eye(4)
    T[2, 3] = 0.20
    cov = np.zeros((6, 6))
    h.scene_parts = lambda: {"nut": ("nut_m36", T, cov)}
    h.support_separation_m = lambda _part: 0.05
    assert h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["sample_count"] == 1

    h.grasp_tracking = {"nut": {"rel": rel, "samples": [(0.02, 0.01)], "active": True}}
    assert not h.verify_grasp_co_motion("nut")


def test_grasp_co_motion_fuses_multiple_fresh_endpoint_samples():
    h = object.__new__(HybridExecutor)
    h.grasp_evidence = {}
    T = np.eye(4)
    T[2, 3] = 0.20
    cov = np.diag([0.005**2] * 6)
    h.scene_parts = lambda: {"nut": ("nut_m36", T, cov)}
    h.support_separation_m = lambda _part: 0.05
    h.grasp_tracking = {
        "nut": {"rel": np.eye(4), "samples": [(0.012, 0.01), (0.001, 0.01), (0.001, 0.01)], "active": True}
    }
    assert h.verify_grasp_co_motion("nut")
    one = h.grasp_evidence["nut"]["position_tolerance"]
    h.grasp_tracking = {"nut": {"rel": np.eye(4), "samples": [(0.001, 0.01)], "active": True}}
    assert h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["position_tolerance"] > one


def test_collect_grasp_observations_requests_a_new_exposure_until_one_arrives():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    def scene_at(t):
        obj = SceneObject("nut", "nut_m36", PoseSE3.identity(), np.zeros((6, 6)), {"nut_m36": 1.0}, {})
        table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
        return Scene((obj,), table, {"left": t, "right": t, "wrist": t})

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {}
    h.part_pose_world = lambda T: T
    h.tool_pose_world = lambda: np.eye(4)
    sim = SimpleNamespace(t=5.0, current=scene_at(5.0), waits=[], g_cmd=1.0)
    sim.time = lambda: sim.t
    sim.scene = lambda: sim.current
    sim.observation_time = lambda: sim.current.timestamps["left"]
    sim.q = lambda: np.zeros(6)
    sim.done = lambda: False

    def wait(after):
        sim.waits.append(after)
        sim.t += 1.0
        sim.current = scene_at(sim.t)
        return True

    sim.wait_for_observation_after = wait
    h.sim = sim
    h.t0 = 0.0
    h.budget_s = 10.0
    h.start_grasp_tracking("nut")
    assert h.grasp_tracking["nut"]["samples"] == []
    assert h.collect_grasp_observations("nut", minimum_samples=1)
    assert len(h.grasp_tracking["nut"]["samples"]) == 1
    assert sim.waits == [pytest.approx(5.0 + 1e-9)]


def test_grasp_co_motion_accepts_dict_samples_without_key_errors():
    h = object.__new__(HybridExecutor)
    h.grasp_evidence = {}
    T = np.eye(4)
    T[2, 3] = 0.20
    cov = np.zeros((6, 6))
    h.scene_parts = lambda: {"nut": ("nut_m36", T, cov)}
    h.support_separation_m = lambda _part: 0.05
    sample = {
        "translation": np.array([0.001, 0.0, 0.0]),
        "rotvec": np.array([0.01, 0.0, 0.0]),
        "terr": 0.001,
        "rerr": 0.01,
        "exposure_time": 1.0,
    }
    h.grasp_tracking = {"nut": {"rel": np.eye(4), "samples": [sample], "active": True}}
    assert h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["max_translation_error"] == pytest.approx(0.001)


def test_nearest_hex_yaw_selects_measured_flat_normal():
    assert math.degrees(nearest_hex_yaw(math.radians(10.0), 0.0)) == pytest.approx(0.0)
    assert math.degrees(nearest_hex_yaw(math.radians(40.0), 0.0)) == pytest.approx(60.0)


def test_grasp_rotation_error_uses_nut_c6_symmetry():
    from scipy.spatial.transform import Rotation

    measured = np.eye(4)
    predicted = np.eye(4)
    predicted[:3, :3] = Rotation.from_euler("z", math.pi / 3.0).as_matrix()
    terr, _rotvec, rerr = quotient_part_error(measured, predicted, "nut_m36")
    assert terr == pytest.approx(0.0)
    assert rerr == pytest.approx(0.0, abs=1e-9)


def test_grasp_tracking_missing_camera_object_is_unobserved_not_key_error():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, TablePlane

    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
    empty = Scene((), table, {"left": 5.0, "right": 5.0, "wrist": 5.0})
    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {}
    h.part_pose_world = lambda T: T
    h.tool_pose_world = lambda: np.eye(4)
    sim = SimpleNamespace(t=5.0, current=empty)
    sim.time = lambda: sim.t
    sim.scene = lambda: sim.current
    sim.observation_time = lambda: sim.current.timestamps["left"]
    sim.q = lambda: np.zeros(6)
    h.sim = sim

    assert not h.start_grasp_tracking("nut")
    h.update_grasp_tracking("nut")
    assert h.grasp_tracking["nut"]["samples"] == []
    h.scene_parts = dict
    h.grasp_tracking["nut"]["samples"] = [(0.0, 0.0)]
    h.grasp_evidence = {}
    assert not h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["failure"] == "part unobserved"


def test_perceive_missing_camera_object_is_unobserved_not_key_error():
    from types import SimpleNamespace

    h = object.__new__(HybridSymbolicExecutor)
    h.goal_seats = {"nut": "hex_m36"}
    h.ordered = False
    h.driver = SimpleNamespace(
        scene_parts=lambda: {"fixture": ("fixture", np.eye(4), None)},
        fixture_state=lambda _poses: (np.zeros(2), 0.0),
    )
    h.sim = SimpleNamespace(gripper=lambda: 1.0, g_cmd=1.0)
    atoms = h.perceive()
    assert ("Posture", ("nut", "flat")) not in atoms
    assert ("SeatEmpty", ("hex_m36",)) in atoms


def test_seat_occupancy_uses_map_existence_posterior():
    from types import SimpleNamespace

    occupant_T = _local_seated_T(z_offset=-0.00475)
    state = {"existence": 0.4}

    def parts_with_existence():
        return {
            "fixture": ("fixture", np.eye(4), None),
            "ghost": ("nut_m24", occupant_T, np.zeros((6, 6))),
        }, {"fixture": 1.0, "ghost": state["existence"]}

    h = object.__new__(HybridSymbolicExecutor)
    h.goal_seats = {"nut": "hex_m36"}
    h.ordered = False
    h.driver = SimpleNamespace(
        scene_parts_with_existence=parts_with_existence,
        scene_parts=lambda: parts_with_existence()[0],
        fixture_state=lambda _poses: (np.zeros(2), 0.0),
        _world_pos=lambda T: T[:3, 3],
        inferred_seats={},
    )
    h.sim = SimpleNamespace(gripper=lambda: 1.0, g_cmd=1.0)
    assert ("SeatEmpty", ("hex_m36",)) in h.perceive()
    assert ("SeatAvailableFor", ("nut", "hex_m36")) in h.perceive()
    state["existence"] = 0.8
    assert ("SeatEmpty", ("hex_m36",)) not in h.perceive()
    assert ("SeatAvailableFor", ("nut", "hex_m36")) not in h.perceive()


def test_continuous_upright_observation_requires_two_seconds_and_resets_on_missing():

    def upright_T():
        T = np.eye(4)
        T[:3, 0] = [0.0, 0.0, -1.0]
        T[:3, 1] = [0.0, 1.0, 0.0]
        T[:3, 2] = [1.0, 0.0, 0.0]
        T[:3, 3] = [0.5, 0.0, 0.04]
        return T

    class Sim:
        PERIOD = 0.05
        stop = None

        def __init__(self):
            self.t = 0.0

        def time(self):
            return self.t

        def observation_time(self):
            return self.t

        def hold(self, _g, dt):
            self.t += float(dt)

    sim = Sim()
    h = object.__new__(HybridExecutor)
    h.sim = sim
    h.part_pose_world = lambda T: T
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.out_of_time = lambda: sim.t > 6.0
    h.scene_parts = lambda: {"bolt": ("bolt_m16x50", upright_T(), np.zeros((6, 6)))}
    out = h.observe_continuous_upright("bolt", seconds=2.0)
    assert out["ok"]
    assert out["observed_seconds"] >= 2.0
    assert out["sample_count"] >= 2

    sim = Sim()
    h.sim = sim
    h.out_of_time = lambda: sim.t > 6.0
    h.scene_parts = lambda: (
        {} if 0.8 < sim.t < 1.0 else {"bolt": ("bolt_m16x50", upright_T(), np.zeros((6, 6)))}
    )
    out = h.observe_continuous_upright("bolt", seconds=2.0)
    assert out["ok"]
    assert out["reset_count"] > 0
    assert sim.t > 3.0


def test_standing_runtime_does_not_use_engine_goal_or_latched_success():
    import inspect

    src = inspect.getsource(HybridExecutor.stand_bolt_in_tray)
    assert "_goal_ok" not in src
    assert "engine_success" not in src
    assert "range(3)" not in src
    assert "0.35" not in src
    assert "(0.0, 0.002, 0.004" not in src


def test_symmetry_medoid_rotation_treats_nut_flip_as_alias_not_motion():
    from scipy.spatial.transform import Rotation

    from brain.symskill.hybrid import quotient_rotation_distance, symmetry_medoid_rotation

    base = Rotation.from_euler("z", 0.2).as_matrix()
    flip_alias = base @ Rotation.from_euler("x", math.pi).as_matrix()
    shifted = base @ Rotation.from_euler("x", 0.45).as_matrix()
    assert quotient_rotation_distance(base, flip_alias, "nut_m36") == pytest.approx(0.0, abs=1e-9)
    fused = symmetry_medoid_rotation([base, flip_alias, shifted], "nut_m36")
    assert quotient_rotation_distance(fused, base, "nut_m36") == pytest.approx(0.0, abs=1e-9)


def test_posterior_measurement_prefers_hand_mode_only_after_lift_start():
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    table_pose = np.eye(4)
    table_pose[:3, 3] = [0.6, -0.4, 0.01]
    hand_pose = np.eye(4)
    hand_pose[:3, 3] = [0.61, -0.39, 0.17]
    hand_mode = {"support": "hand", "weight": 1.0, "pose": hand_pose, "covariance": np.eye(6)}
    obj = SceneObject(
        "nut", "nut_m36", PoseSE3.from_matrix(table_pose), np.eye(6), {"nut_m36": 1.0}, {}, (hand_mode,)
    )
    scene = Scene((obj,), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))), {})
    h = object.__new__(HybridExecutor)
    mean = h._posterior_part_measurement(scene, "nut", "nut_m36", prefer_hand=False)
    hand = h._posterior_part_measurement(scene, "nut", "nut_m36", prefer_hand=True)
    assert mean[0][2, 3] == pytest.approx(hand[0][2, 3] - 0.16)
    assert hand[2]["support"] == "hand"


def test_observed_scene_conversion_tracks_lifted_part_without_table_pinning():
    from types import SimpleNamespace

    from brain.symskill.cell import base_z
    from brain.symskill.observed_scene import ObservationSceneProvider
    from brain.types import PoseSE3

    bz = base_z()
    cad_verts = np.array(
        [[sx * 0.023, sy * 0.023, sz * 0.0128] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    cad_by_class = {"nut_m30": (cad_verts, {"kind": "nut"})}

    def obj(object_id, pos_w, existence):
        T = np.eye(4)
        T[:3, 3] = pos_w
        cov = np.diag([1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4])
        mode = {
            "support": "table",
            "weight": 1.0,
            "pose": T.copy(),
            "covariance": cov,
            "local_covariance": cov,
            "shared_covariance": np.zeros((6, 6)),
            "n_views": 2,
        }
        return SimpleNamespace(
            id=object_id,
            pose=PoseSE3.from_matrix(T),
            pose_covariance=cov,
            existence_probability=existence,
            class_distribution={"nut_m30": 1.0},
            pose_modes=(mode,),
        )

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, bz]
    fixture = SimpleNamespace(
        id="fixture",
        pose=PoseSE3.from_matrix(fixture_T),
        pose_covariance=np.eye(6),
        existence_probability=1.0,
        pose_modes=(),
    )
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    provider = object.__new__(ObservationSceneProvider)

    # Tick 0: nut on table, gripper open above it.
    H0 = np.eye(4)
    H0[:3, 3] = [0.6, -0.4, bz + 0.01 - 0.10]
    hand0 = {
        "H": H0,
        "pad_centre": np.array([0.6, -0.4, bz + 0.01]),
        "pad_size": np.array([0.0135, 0.0325, 0.00375]),
        "aperture": 0.12,
    }
    s0 = provider._convert(
        SimpleNamespace(
            objects=(obj("nut_m30:1", [0.6, -0.4, bz + 0.01], 0.99), fixture),
            table=vtable,
            held_parts=(),
            cross_covariance={},
            timestamps={},
        ),
        hand_state=hand0,
        cad_by_class=cad_by_class,
    )
    nut0 = next(o for o in s0.objects if o.id != "fixture")
    assert nut0.pose.to_matrix()[2, 3] == pytest.approx(0.01, abs=1e-3)

    # Tick 1: jaws close to CAD width (46 mm) and lift +16 cm; camera sees lifted nut, no table ghost!
    H1 = np.eye(4)
    H1[:3, 3] = [0.6, -0.4, bz + 0.17 - 0.10]
    hand1 = {
        "H": H1,
        "pad_centre": np.array([0.6, -0.4, bz + 0.17]),
        "pad_size": np.array([0.0135, 0.0325, 0.00375]),
        "aperture": 0.044,
    }
    s1 = provider._convert(
        SimpleNamespace(
            objects=(obj("nut_m30:1", [0.6, -0.4, bz + 0.17], 0.99), fixture),
            table=vtable,
            held_parts=(),
            cross_covariance={},
            timestamps={},
        ),
        hand_state=hand1,
        cad_by_class=cad_by_class,
    )
    nuts = [o for o in s1.objects if o.id != "fixture"]
    assert len(nuts) == 1
    nut = nuts[0]
    assert nut.id == nut0.id
    assert nut.pose.to_matrix()[2, 3] == pytest.approx(0.17, abs=1e-2)
    assert any(m["support"] == "hand" and m["weight"] > 0.5 for m in nut.pose_modes)


def test_grasp_co_motion_fuses_small_rotation_correction_under_strict_verification():
    from scipy.spatial.transform import Rotation

    from brain.symskill.hybrid import quotient_rotation_distance

    h = object.__new__(HybridExecutor)
    h.grasp_evidence = {}
    cov = np.zeros((6, 6))
    h.scene_parts = lambda: {"nut": ("nut_m36", np.eye(4), cov)}
    h.support_separation_m = lambda _part: 0.05
    rel_true = np.eye(4)
    rel_true[:3, :3] = Rotation.from_euler("x", 0.08).as_matrix()
    rel_true[:3, 3] = [0.001, -0.002, 0.003]
    samples = []
    for i in range(3):
        Ttool = np.eye(4)
        Ttool[:3, :3] = Rotation.from_euler("z", 0.15 * i).as_matrix()
        Ttool[:3, 3] = [0.01 * i, 0.0, 0.05 * i]
        Tpart = Ttool @ rel_true
        samples.append(
            {
                "translation": np.full(3, 0.001),
                "rotvec": np.array([0.08, 0.0, 0.0]),
                "terr": 0.002,
                "rerr": 0.08,
                "part_pose": Tpart,
                "tool_pose": Ttool,
                "exposure_time": float(i + 1),
            }
        )
    h.grasp_tracking = {"nut": {"rel": np.eye(4), "samples": samples, "active": True}}
    assert h.verify_grasp_co_motion("nut")
    evidence = h.grasp_evidence["nut"]
    assert evidence["fused_rotation_error"] == pytest.approx(0.08)
    assert quotient_rotation_distance(evidence["rel"][:3, :3], rel_true[:3, :3], "nut_m36") == pytest.approx(
        0.0, abs=1e-8
    )
    assert evidence["rel"][:3, 3] == pytest.approx(rel_true[:3, 3])


def test_grasp_co_motion_rejects_empty_aperture_false_positive():
    from types import SimpleNamespace

    h = object.__new__(HybridExecutor)
    h.grasp_evidence = {}
    T = np.eye(4)
    T[2, 3] = 0.20
    cov = np.zeros((6, 6))
    h.scene_parts = lambda: {"nut": ("nut_m36", T, cov)}
    h.support_separation_m = lambda _part: 0.05
    h.current_tool_rotation = lambda: np.eye(3)
    h.grasp_tracking = {"nut": {"rel": np.eye(4), "samples": [(0.001, 0.01)], "active": True}}
    h.sim = SimpleNamespace(gripper=lambda: 0.0)

    assert not h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["aperture_consistent"] is False

    pts = part_hull_points("nut_m36")
    width = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    close_cmd = g2f_cmd_for_gap(width - 0.5 * GRASP_CONTACT_COMPRESSION_M)
    h.sim = SimpleNamespace(gripper=lambda: close_cmd)
    h.grasp_tracking = {"nut": {"rel": np.eye(4), "samples": [(0.001, 0.01)], "active": True}}
    assert h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["aperture_consistent"] is True


def test_grasp_aperture_uses_fused_attachment_uncertainty():
    from types import SimpleNamespace

    h = object.__new__(HybridExecutor)
    h.grasp_evidence = {}
    T = np.eye(4)
    T[2, 3] = 0.20
    h.scene_parts = lambda: {"nut": ("nut_m36", T, np.zeros((6, 6)))}
    h.support_separation_m = lambda _part: 0.05
    h.current_tool_rotation = lambda: np.eye(3)

    bad_rotation = np.array(
        [
            [0.79383416, -0.20014289, -0.57425617],
            [0.45962789, -0.42086546, 0.78205785],
            [-0.39820791, -0.88476838, -0.24210612],
        ]
    )
    rel = np.eye(4)
    rel[:3, :3] = bad_rotation
    cov = np.diag([2.0e-5, 2.0e-5, 1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8])
    samples = []
    for i in range(3):
        tool = np.eye(4)
        tool[:3, 3] = [0.0, 0.0, 0.05 * i]
        samples.append(
            {
                "translation": np.zeros(3),
                "rotvec": np.zeros(3),
                "terr": 0.0,
                "rerr": 0.0,
                "part_pose": tool @ rel,
                "tool_pose": tool,
                "measurement_covariance": cov,
                "exposure_time": float(i + 1),
            }
        )
    h.grasp_tracking = {"nut": {"rel": rel.copy(), "samples": samples, "active": True}}
    h.sim = SimpleNamespace(gripper=lambda: g2f_cmd_for_gap(0.047))

    assert not h.verify_grasp_co_motion("nut")
    assert h.grasp_evidence["nut"]["aperture_consistent"] is False


def test_visible_table_reference_prefers_confident_table_mode_over_occluded_ghost():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    accurate = np.eye(4)
    accurate[:3, 3] = [0.6, -0.4, 0.012]
    ghost = np.eye(4)
    ghost[:3, 3] = [0.68, -0.39, 0.035]
    modes = (
        {
            "support": "table",
            "weight": 0.5,
            "pose": accurate,
            "covariance": np.eye(6),
            "source_existence": 1.0,
            "label": "direct",
        },
        {
            "support": "table",
            "weight": 1.0,
            "pose": ghost,
            "covariance": np.eye(6),
            "source_existence": 0.0,
            "label": "direct",
        },
    )
    obj = SceneObject("nut", "nut_m30", PoseSE3.from_matrix(ghost), np.eye(6), {"nut_m30": 1.0}, {}, modes)
    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
    scene = Scene((obj,), table, {"left": 5.0, "right": 5.0, "wrist": 5.0})
    h = object.__new__(HybridExecutor)
    h.part_pose_world = np.asarray
    h.sim = SimpleNamespace(scene=lambda: scene, observation_time=lambda: 5.0)

    reference = h.capture_visible_table_reference("nut")
    assert reference["pose"][:3, 3] == pytest.approx(accurate[:3, 3])
    assert reference["mode"]["source_existence"] == pytest.approx(1.0)

    h.grasp_tracking = {}
    h.observed_scene_and_tool_pose = lambda: (scene, np.eye(4))
    h._scene_stamp = lambda _scene: 5.0
    h._sim_time = lambda: 5.0
    assert h.start_grasp_tracking("nut", reference=reference)
    assert h.grasp_tracking["nut"]["rel"][:3, 3] == pytest.approx(accurate[:3, 3])


def test_holding_uses_verified_part_in_tool_offset_not_raw_pinch_centre():
    from types import SimpleNamespace

    from brain.symskill.hybrid import PARTS, g2f_cmd_for_gap

    ex = object.__new__(HybridSymbolicExecutor)
    width = float(PARTS["nut_m36"]["across_flats"])
    close_cmd = g2f_cmd_for_gap(width - 0.0075)
    measured_cmd = g2f_cmd_for_gap(width)
    pinch = np.array([0.6, -0.4, 0.2])
    offset = np.array([0.0005, 0.004, -0.002])
    rel = np.eye(4)
    rel[:3, 3] = offset
    tracked = np.eye(4)
    tracked[:3, 3] = pinch + offset
    scene_T = np.eye(4)
    scene_T[:3, 3] = tracked[:3, 3]

    def make_driver(centre):
        Ttracked = tracked.copy()
        Ttracked[:3, 3] = centre
        return SimpleNamespace(
            scene_parts=lambda: {"nut": ("nut_m36", scene_T, None)},
            _world_pos=lambda x: x[:3, 3],
            pinch_pos_world=lambda: pinch,
            current_tool_rotation=lambda: np.eye(3),
            tracked_part_pose_world=lambda _part: Ttracked,
            grasp_evidence={"nut": {"verified": True, "rel": rel}},
            validate_grasp_attachment=lambda _part: True,
        )

    ex.driver = make_driver(pinch + offset)
    ex.sim = SimpleNamespace(gripper=lambda: measured_cmd, g_cmd=close_cmd)
    assert ex._holding_state("nut")

    ex.driver = make_driver(pinch + offset + np.array([0.02, 0.0, 0.0]))
    assert not ex._holding_state("nut")


def test_oracle_adapter_scene_has_exact_covariance():
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.symskill.sim_interface import EngineAdapter
    from brain.types import PoseSE3

    cov = np.eye(6)
    scene = Scene(
        (
            SceneObject(
                "fixture", "fixture", PoseSE3.from_matrix(np.eye(4)), cov, {"fixture": 1.0}, {"family": "C1"}
            ),
        ),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))),
        {},
    )
    adapter = object.__new__(EngineAdapter)
    adapter.truth = lambda: scene
    out = adapter.scene()
    assert np.asarray(out.objects[0].pose_covariance) == pytest.approx(np.zeros((6, 6)))


def _grasp_covariance_executor(samples):
    ex = object.__new__(HybridExecutor)
    ex.grasp_tracking = {"nut": {"samples": samples}}
    ex.scene_parts = lambda: {"nut": ("nut_m24", np.eye(4), np.zeros((6, 6)))}
    return ex


def _grasp_cov_sample(tool_yaw, rel_rotation, measurement_cov_local):
    R_tool = rz(tool_yaw)
    tool = np.eye(4)
    tool[:3, :3] = R_tool
    tool[:3, 3] = [0.4, 0.1, 0.2]
    rel = np.eye(4)
    rel[:3, :3] = rel_rotation
    rel[:3, 3] = [0.01, -0.005, 0.03]
    part = tool @ rel
    A = np.zeros((6, 6))
    A[:3, :3] = R_tool
    A[3:, 3:] = R_tool
    return {"tool_pose": tool, "part_pose": part, "measurement_covariance": A @ measurement_cov_local @ A.T}


def test_held_covariance_fuses_in_attachment_frame_not_world_direction_mixture():
    local = np.diag([1e-6, 4e-6, 1e-6, 1e-4, 4e-4, 9e-4])
    samples = [_grasp_cov_sample(0.0, np.eye(3), local), _grasp_cov_sample(math.pi / 2.0, np.eye(3), local)]
    cov = _grasp_covariance_executor(samples).update_grasp_covariance("nut")
    # Two independent exposures halve the measurement covariance. World-frame averaging would
    # instead rotate x/y noise into both directions and inflate the minimum eigen-direction.
    assert cov[:3, :3] == pytest.approx(local[:3, :3] / 2.0, rel=1e-5, abs=1e-10)
    assert cov[3:, 3:] == pytest.approx(local[3:, 3:] / 2.0, rel=1e-5, abs=1e-10)


def test_held_covariance_quotients_c6_symmetry_aliases():
    local = np.diag([1e-6] * 3 + [1e-4] * 3)
    alias = rz(math.pi / 3.0)
    exact = _grasp_covariance_executor(
        [_grasp_cov_sample(0.0, np.eye(3), local), _grasp_cov_sample(0.4, alias, local)]
    ).update_grasp_covariance("nut")
    assert exact[5, 5] == pytest.approx(local[5, 5] / 2.0, rel=1e-5, abs=1e-10)
    real = _grasp_covariance_executor(
        [_grasp_cov_sample(0.0, np.eye(3), local), _grasp_cov_sample(0.4, rz(math.pi / 6.0), local)]
    ).update_grasp_covariance("nut")
    assert float(np.sqrt(real[5, 5])) > float(np.sqrt(exact[5, 5]))


def test_exact_oracle_covariance_not_inflated_by_attachment_posterior():
    ex = object.__new__(HybridExecutor)
    ex.grasp_evidence = {"part": {"verified": True}}
    ex.grasp_tracking = {"part": {"attachment_covariance": np.eye(6).tolist()}}
    ex.current_tool_rotation = lambda: np.eye(3)
    ex.sim = type("Sim", (), {"scene": lambda self: None})()
    zero = np.zeros((6, 6))
    cov = ex.relative_fixture_covariance(
        "part", {"part": ("nut_m24", np.eye(4), zero), "fixture": ("fixture", np.eye(4), zero)}
    )
    assert cov == pytest.approx(zero, abs=1e-15)


def test_lifted_tracker_rejects_stale_table_fallback():
    ex = object.__new__(HybridExecutor)
    T = np.eye(4)
    scene = type("Scene", (), {"objects": (), "timestamps": {}})()
    obj = type(
        "Obj",
        (),
        {
            "id": "nut",
            "type_id": "nut_m36",
            "pose": T,
            "pose_covariance": np.eye(6),
            "pose_modes": ({"support": "table", "pose": T, "covariance": np.eye(6), "weight": 1.0},),
        },
    )()
    scene.objects = (obj,)
    ex._scene_object = lambda _scene, _part: obj
    ex.scene_parts = lambda: {"nut": ("nut_m36", T, np.eye(6))}
    ex.part_pose_world = lambda x: x
    prediction = np.eye(4)
    prediction[:3, 3] = [0.0, 0.0, 0.2]
    assert (
        ex._posterior_part_measurement(scene, "nut", "nut_m36", prediction=prediction, prefer_hand=True)
        is None
    )
    assert (
        ex._posterior_part_measurement(scene, "nut", "nut_m36", prediction=prediction, prefer_hand=False)
        is not None
    )
    obj.pose_modes = ()
    assert (
        ex._posterior_part_measurement(scene, "nut", "nut_m36", prediction=prediction, prefer_hand=True)
        is not None
    )


def test_lifted_tracker_rejects_tracked_prediction_as_measurement():
    ex = object.__new__(HybridExecutor)
    T = np.eye(4)
    hand = np.eye(4)
    hand[:3, 3] = [0.6, -0.4, 0.18]
    stale_mode = {
        "support": "hand",
        "pose": hand,
        "covariance": np.eye(6),
        "weight": 1.0,
        "tracked_prediction": True,
    }
    fresh_mode = dict(stale_mode, tracked_prediction=False)
    obj = type(
        "Obj",
        (),
        {
            "id": "nut",
            "type_id": "nut_m36",
            "pose": T,
            "pose_covariance": np.eye(6),
            "pose_modes": (stale_mode,),
        },
    )()
    scene = type("Scene", (), {"objects": (obj,), "timestamps": {}})()
    ex._scene_object = lambda _scene, _part: obj
    ex.scene_parts = lambda: {"nut": ("nut_m36", T, np.eye(6))}
    ex.part_pose_world = lambda x: x
    prediction = np.eye(4)
    prediction[:3, 3] = [0.6, -0.4, 0.18]
    assert (
        ex._posterior_part_measurement(scene, "nut", "nut_m36", prediction=prediction, prefer_hand=True)
        is None
    )
    obj.pose_modes = (fresh_mode,)
    assert (
        ex._posterior_part_measurement(scene, "nut", "nut_m36", prediction=prediction, prefer_hand=True)
        is not None
    )


def test_pick_retry_uses_verification_event_before_cleanup_event():
    ex = object.__new__(HybridSymbolicExecutor)
    ex.driver = type(
        "Driver",
        (),
        {
            "events": [
                {"primitive": "pick_flat_nut", "part": "nut", "co_motion_verified": False, "ok": False},
                {"primitive": "pick_flat_nut", "part": "nut", "regrasp_observation_ready": True},
            ]
        },
    )()
    event = ex.latest_pick_verification_event("nut")
    assert event is not None
    assert event["co_motion_verified"] is False


def test_fixture_sdf_batch_matches_scalar_geometry():
    rng = np.random.default_rng(12)
    pts = rng.normal(scale=0.10, size=(200, 3))
    pts[:, 2] = rng.uniform(-0.02, 0.16, size=len(pts))
    fixture_xy = np.array([0.01, -0.02])
    yaw = 0.37
    scalar = np.array([hybrid.fixture_sdf(p, fixture_xy, yaw) for p in pts])
    batch = hybrid.fixture_sdf_batch(pts, fixture_xy, yaw)
    np.testing.assert_allclose(batch, scalar, atol=2e-15, rtol=0.0)


def test_persistent_chance_workers_match_serial_swept_clearance():
    R = R_down_with_yaw(0.0)
    p0 = np.array([0.4, 0.2, 0.08])
    p1 = np.array([0.4, 0.2, 0.04])
    fn = hybrid.SweptFixtureClearanceCall(
        p0, R, p1, R, np.zeros(2), 0.0, 0.08, table_plane=(np.array([0.0, 0.0, 1.0]), 0.0)
    )
    deltas = np.array([[0.0, 0.0, 0.0], [0.001, -0.001, 0.002], [-0.001, 0.001, -0.002]])
    serial = np.array([fn(d) for d in deltas])
    parallel = hybrid._parallel_chance_evaluations(fn, deltas, parallel=True)
    np.testing.assert_allclose(parallel, serial, atol=0.0, rtol=0.0)


def test_seated_goal_occlusion_is_not_missing_part():
    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_seats = {"big_nut": "hex_m36", "small_nut": "hex_m24"}
    empty_scene = {"fixture": ("fixture", np.eye(4), np.zeros((6, 6)))}
    ex.driver = type(
        "Driver",
        (),
        {"verified_seats": {("big_nut", "hex_m36"): {}}, "scene_parts": lambda self: empty_scene},
    )()
    assert ex.unobserved_unseated_goal_parts(empty_scene) == ["small_nut"]
    ex.driver.verified_seats = {}
    assert ex.unobserved_unseated_goal_parts(empty_scene) == ["big_nut", "small_nut"]


def test_failed_pick_lift_reopens_gripper_for_replanning():
    ex = object.__new__(HybridExecutor)
    ex.events = []
    T = np.eye(4)
    T[:3, 3] = [0.4, 0.2, 0.02]
    ex.scene_parts = lambda: {
        "nut": ("nut_m36", T, np.zeros((6, 6))),
        "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
    }
    ex.capture_visible_table_reference = lambda _part: None
    ex.fixture_state = lambda poses: (np.array([3.0, 3.0]), 0.0)
    ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    ex.relative_fixture_covariance = lambda part, poses: np.zeros((6, 6))
    ex._world_pos = lambda x: x[:3, 3]
    ex.grasp_tracking = {"nut": {"active": True}}
    ex.start_grasp_tracking = lambda *_args, **_kwargs: True
    ex.collect_grasp_observations = lambda *_args, **_kwargs: True
    ex._wait_for_observation_after = lambda _time: True
    ex._sim_time = lambda: 1.0
    ex.hold_gripper = lambda *_args, **_kwargs: None
    moves = iter(
        [
            MoveResult(True, 0.0, 0.0),
            MoveResult(True, 0.0, 0.0),
            MoveResult(False, 0.01, 0.01, "progress stall"),
        ]
    )
    ex.move_pinch_checked = lambda *args, **kwargs: next(moves)
    opened = []
    ex.open_gripper_for_regrasp = lambda: opened.append(True) or True
    ex.sim = type("Sim", (), {"q": lambda self: np.zeros(6)})()
    assert not ex.pick_flat_nut("nut", 0.0)
    assert opened == [True]
    assert ex.events[-1]["failure"] == "lift motion failed"
    assert ex.events[-1]["regrasp_observation_ready"] is True


def test_failed_edge_reorient_reopens_gripper_for_replanning():
    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex.grasp_tracking = {}
    ex.grasp_evidence = {}
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T[:3, 3] = [0.4, 0.2, 0.02]
    ex.scene_parts = lambda: {
        "nut": ("nut_m24", T, np.zeros((6, 6))),
        "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
    }
    ex._set_held_class_prior_for_part = lambda _part: None
    ex._clear_held_class_prior = lambda: None
    ex.capture_visible_table_reference = lambda _part: None
    ex.fixture_state = lambda poses: (np.array([3.0, 3.0]), 0.0)
    ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    ex.relative_fixture_covariance = lambda part, poses: np.zeros((6, 6))
    ex._world_pos = lambda x: x[:3, 3]
    ex.plan_edge_nut_grasp = lambda *_a, **_kw: {
        "mode": "hex_flats",
        "strategy": "direct_seat",
        "R_pick": R_down_with_yaw(0.0),
        "p_pick": np.array([0.4, 0.2, 0.025]),
        "p_pre": np.array([0.4, 0.2, 0.085]),
        "p_high": np.array([0.4, 0.2, 0.18]),
        "pre_cmd": 0.9,
        "close_cmd": 0.4,
        "expected_cost": 14.0,
        "key": ("hex_flats", 0, 1, 20, 1),
    }
    moves = iter(
        [
            MoveResult(True, 0.0, 0.0),
            MoveResult(True, 0.0, 0.0),
            MoveResult(False, 0.01, 0.01, "progress stall"),
        ]
    )
    ex.move_pinch_checked = lambda *args, **kwargs: next(moves)
    holds = []
    ex.hold_gripper = lambda g, seconds, until=None: holds.append((g, seconds))
    ex.sim = type("FakeSim", (), {"hold": lambda self, g, seconds: None, "gripper": lambda self: 0.4})()
    assert not ex.grasp_reorient_edge_nut("nut", seat="hex_m24")
    assert holds == [(1.0, 0.8)]
    assert ex.events[-1]["failure"] == "edge descent failed"


def test_held_tracker_class_prior_uses_bound_instance_posterior_over_heat():
    from brain.perception.joint_multicam_fusion import MultiCamPerception, held_class_index
    from brain.perception.keypoint_observations import PARTS

    perception = object.__new__(MultiCamPerception)
    perception._held_tracker = object()
    perception._held_tracker_class = "washer_m12"
    perception.set_held_class_prior({"nut_m36": 0.80, "washer_m12": 0.20})
    assert "nut_m36" in perception.held_classes
    assert "washer_m12" in perception.held_classes
    assert perception._held_tracker is not None  # weak posterior evidence stays in the mixture

    perception.set_held_class_prior({"nut_m36": 0.996, "washer_m12": 0.004})
    assert perception.held_classes == frozenset({"nut_m36"})
    assert perception._held_tracker is None
    assert perception._held_tracker_class is None

    heat = np.zeros((len(PARTS), 90, 160))
    heat[PARTS.index("washer_m12")] = 0.9
    heat[PARTS.index("nut_m36")] = 0.1
    allowed = np.array([PARTS.index("washer_m12"), PARTS.index("nut_m36")])
    assert PARTS[held_class_index(heat, allowed)] == "washer_m12"
    assert PARTS[held_class_index(heat, allowed, perception.held_class_prior)] == "nut_m36"


def test_pick_grasp_context_passes_per_instance_class_distribution_not_task_inventory():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    distribution = {"nut_m36": 0.91, "nut_m30": 0.09}
    obj = SceneObject("perceived_001", "nut_m36", PoseSE3.identity(), np.zeros((6, 6)), distribution, {})
    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
    scene = Scene((obj,), table, {"left": 0.0}, {})
    calls = []
    sim = SimpleNamespace(scene=lambda: scene, set_held_class_prior=lambda d: calls.append(dict(d)))
    h = object.__new__(HybridExecutor)
    h.sim = sim
    h._set_held_class_prior_for_part("perceived_001")
    assert calls == [distribution]


def test_held_network_disabled_until_grasp_class_prior():
    perception = object.__new__(MultiCamPerception)
    perception._held_net = object()
    perception._held_kp = object()
    perception.held_class_prior = None
    assert perception.network_held_candidate(object(), object(), object(), 0.4) is None


def test_clear_held_class_prior_resets_tracker_and_disables_network():
    perception = object.__new__(MultiCamPerception)
    perception._held_net = object()
    perception._held_kp = object()
    perception.held_class_prior = {"nut_m30": 1.0}
    perception.held_classes = {"nut_m30"}
    perception._held_tracker = object()
    perception._held_tracker_class = "nut_m30"
    perception.clear_held_class_prior()
    assert perception.held_class_prior is None
    assert perception.held_classes is None
    assert perception._held_tracker is None
    assert perception.network_held_candidate(object(), object(), object(), 0.4) is None


def test_closed_grasp_exposure_rebases_preclosure_attachment_before_co_motion():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    def scene_at(t, part_pose):
        obj = SceneObject(
            "nut",
            "nut_m36",
            PoseSE3.from_matrix(part_pose),
            np.zeros((6, 6)),
            {"nut_m36": 1.0},
            {},
            pose_modes=(
                {"support": "hand", "weight": 1.0, "pose": part_pose.copy(), "covariance": np.zeros((6, 6))},
            ),
        )
        table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
        return Scene((obj,), table, {"left": t, "right": t, "wrist": t})

    correct_rel = np.eye(4)
    correct_rel[:3, 3] = [0.01, -0.02, 0.05]
    wrong_preclosure_rel = np.eye(4)
    wrong_preclosure_rel[:3, :3] = rz(0.8)
    wrong_preclosure_rel[:3, 3] = [0.04, 0.0, 0.02]

    tool0 = np.eye(4)
    tool0[:3, 3] = [0.4, -0.2, 0.2]
    part0 = tool0 @ correct_rel
    state = {"tool": tool0, "scene": scene_at(5.1, part0)}

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {
        "nut": {
            "rel": wrong_preclosure_rel.copy(),
            "samples": [],
            "active": True,
            "stamp": (),
            "start_time": 4.5,
            "motion_start_time": 5.0,
            "attachment_rebased": False,
        }
    }
    h.part_pose_world = lambda T: T
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.observed_scene_and_tool_pose = lambda: (state["scene"], state["tool"])
    h.sim = SimpleNamespace(observation_time=lambda: state["scene"].timestamps["left"])

    h.update_grasp_tracking("nut")
    tr = h.grasp_tracking["nut"]
    assert tr["attachment_rebased"] is True
    assert tr["rel"] == pytest.approx(correct_rel)
    assert tr["samples"][-1]["terr"] == pytest.approx(0.0)
    assert tr["samples"][-1]["rerr"] == pytest.approx(0.0)

    tool1 = np.eye(4)
    tool1[:3, 3] = [0.4, -0.2, 0.36]
    state["tool"] = tool1
    state["scene"] = scene_at(6.0, tool1 @ correct_rel)
    h.update_grasp_tracking("nut")
    assert tr["samples"][-1]["terr"] == pytest.approx(0.0)
    assert tr["samples"][-1]["rerr"] == pytest.approx(0.0)
    assert len(tr["samples"]) == 2


def test_held_covariance_scales_empirical_spread_as_fused_standard_error():
    local = np.diag([1e-8] * 3 + [1e-8] * 3)
    pair = [_grasp_cov_sample(0.0, rz(0.10), local), _grasp_cov_sample(0.0, rz(-0.10), local)]
    two = _grasp_covariance_executor(pair).update_grasp_covariance("nut")
    four = _grasp_covariance_executor(pair + pair).update_grasp_covariance("nut")
    assert float(four[5, 5]) < 0.65 * float(two[5, 5])


def test_grasp_rotation_tolerance_uses_measurement_covariance():
    def executor(rot_var):
        ex = object.__new__(HybridExecutor)
        rel = np.eye(4)
        cov = np.diag([1e-6, 1e-6, 1e-6, rot_var, rot_var, rot_var])
        sample = {
            "translation": np.zeros(3),
            "rotvec": np.array([0.0, 0.0, 0.7]),
            "terr": 0.001,
            "rerr": 0.7,
            "part_pose": np.eye(4),
            "tool_pose": np.eye(4),
            "measurement_covariance": cov,
            "exposure_time": 1.0,
        }
        ex.grasp_tracking = {"nut": {"rel": rel, "samples": [dict(sample), dict(sample)], "active": True}}
        ex.grasp_evidence = {}
        T = np.eye(4)
        T[2, 3] = 0.2
        ex.scene_parts = lambda: {"nut": ("nut_m36", T, np.zeros((6, 6)))}
        ex.support_separation_m = lambda _part: 0.05
        ex.sim = None
        return ex

    assert executor(1.0).verify_grasp_co_motion("nut")
    assert not executor(0.0).verify_grasp_co_motion("nut")


def test_edge_reorient_schemas_admit_edge_recovery_off_table_plane():
    ops = {op.name: op for op in make_operators()}
    for name in ("grasp_reorient_edge_nut_direct", "reorient_edge_nut_flat"):
        op = ops[name]
        assert ("AtTable", ("?o",)) not in op.pre
        assert ("Posture", ("?o", "on_edge")) in op.pre


def test_occluded_verified_held_nut_remains_holding_and_not_missing():
    from types import SimpleNamespace

    from brain.symskill.hybrid import PARTS, g2f_cmd_for_gap

    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_seats = {"perceived_001": "hex_m30"}
    ex._bound_classes = {"perceived_001": "nut_m30"}
    ex.ordered = False
    width = float(PARTS["nut_m30"]["across_flats"])
    close_cmd = g2f_cmd_for_gap(width - 0.0075)
    measured_cmd = g2f_cmd_for_gap(width)
    pinch = np.array([0.6, -0.3, 0.2])
    rel = np.eye(4)
    tracked = np.eye(4)
    tracked[:3, 3] = pinch
    empty_scene = {"fixture": ("fixture", np.eye(4), np.zeros((6, 6)))}
    ex.driver = SimpleNamespace(
        scene_parts=lambda: empty_scene,
        _world_pos=lambda x: x[:3, 3],
        pinch_pos_world=lambda: pinch,
        current_tool_rotation=lambda: np.eye(3),
        tracked_part_pose_world=lambda p: tracked if p == "perceived_001" else None,
        grasp_evidence={
            "perceived_001": {
                "verified": True,
                "rel": rel,
                "aperture_part_width": width,
                "aperture_slack": 0.005,
            }
        },
        grasp_tracking={"perceived_001": {"covariance": np.zeros((6, 6))}},
        fixture_state=lambda _poses: (np.zeros(2), 0.0),
        inferred_seats={},
    )
    ex.sim = SimpleNamespace(gripper=lambda: measured_cmd, g_cmd=close_cmd)
    assert ex._holding_state("perceived_001")
    assert ex.unobserved_unseated_goal_parts(empty_scene) == []
    atoms = ex.perceive()
    assert ("Holding", ("perceived_001", "flat_nut")) in atoms
    assert ("FitsSeat", ("perceived_001", "hex_m30")) in atoms


def test_rebind_missing_goals_reassociates_vanished_track_without_disturbing_seated():
    from types import SimpleNamespace

    from brain.symskill.goal_binding import GoalBinding, GoalSpecification
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_specifications = (
        GoalSpecification("nut_m36", "hex_m36", "seated", 0),
        GoalSpecification("nut_m24", "hex_m24", "seated", 1),
    )
    ex.bindings = [
        GoalBinding(0, "nut_m36", "hex_m36", "perceived_001", 0.99, 0.99, 0.99, 0.99, 0.1, ()),
        GoalBinding(1, "nut_m24", "hex_m24", "perceived_002", 0.99, 0.99, 0.99, 0.99, 0.1, ()),
    ]
    ex.goal_seats = {"perceived_001": "hex_m36", "perceived_002": "hex_m24"}
    ex._bound_classes = {"perceived_001": "nut_m36", "perceived_002": "nut_m24"}
    ex.binding_history = []
    Tfix = np.eye(4)
    Tnew = np.eye(4)
    Tnew[:3, 3] = [0.64, -0.22, -0.17]
    scene = Scene(
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "perceived_005",
                "nut_m24",
                PoseSE3.from_matrix(Tnew),
                np.eye(6) * 1e-5,
                {"nut_m24": 0.97, "nut_m30": 0.03},
                {"family": "D6"},
                (),
                0.98,
            ),
        ),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))),
        {},
        {},
    )
    ex.sim = SimpleNamespace(scene=lambda: scene)
    ex.driver = SimpleNamespace(
        fixture_state=lambda _poses: (np.zeros(2), 0.0),
        nut_posture=lambda _T: "flat",
    )
    assert ex._rebind_missing_goals(["perceived_002"])
    assert ex.goal_seats == {"perceived_001": "hex_m36", "perceived_005": "hex_m24"}
    assert ex._bound_classes == {"perceived_001": "nut_m36", "perceived_005": "nut_m24"}
    assert ex.binding_history[-1]["rebound_from"] == "perceived_002"


def test_pad_contact_part_width_excludes_bolt_shaft_outside_pad_slab():
    from brain.symskill.hybrid import PARTS, pad_contact_part_width

    # Bolt held by its hex head at the pinch point, with its 100 mm shaft extending along +Y_tool.
    # Full part X-span includes the head, while rotating the shaft slightly in XY must NOT let
    # vertices 80 mm away along the shaft inflate the width between the parallel pads.
    spec = PARTS["bolt_m30x100"]
    rel = np.eye(4)
    # Local +X (bolt axis toward head) aligned with +Y_tool, head centred at pinch origin.
    rel[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    # Slight 15 deg tilt in XY so far shaft tip shifts > 20 mm in X_tool, well outside the pad slab.
    c, s = math.cos(math.radians(15.0)), math.sin(math.radians(15.0))
    tilt = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rel[:3, :3] = tilt @ rel[:3, :3]
    rel[:3, 3] = rel[:3, :3] @ np.array([-0.5 * float(spec["length"]), 0.0, 0.0])
    width = pad_contact_part_width("bolt_m30x100", rel)
    assert width is not None
    # Head across-flats is 46 mm (corners ~53 mm); far-shaft X projection (~68 mm) must be excluded.
    assert width < 0.056


def test_expected_axis_information_gain_prefers_broadside_camera_view_over_end_on():
    from types import SimpleNamespace

    ex = object.__new__(HybridExecutor)
    # Place a single online-localised left camera viewing the bolt along +Y (broadside to a vertical
    # bolt) vs directly along +Z (end-on to a vertical bolt). Broadside gives strictly higher Fisher
    # information on shaft tilt than an end-on view along the shaft axis.
    p_cand = np.array([0.6, 0.0, 0.3])
    R_cand = np.eye(3)
    rel = np.eye(4)
    # Bolt shaft (+X_bolt) aligned with world -Z.
    rel[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    prior_cov = np.eye(3) * (0.20**2)

    def make_cam(pos, target):
        fwd = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([right, down, fwd])
        T[:3, 3] = pos
        return T

    T_broadside = make_cam([0.6, -0.5, 0.3], p_cand)
    T_end_on = make_cam([0.6, 0.0, 0.8], p_cand)
    ex.sim = SimpleNamespace(
        provider=SimpleNamespace(calibration=SimpleNamespace(side={"left": T_broadside}))
    )
    ig_broadside = ex.expected_axis_information_gain(p_cand, R_cand, rel, prior_cov, "bolt_m24x70")
    ex.sim = SimpleNamespace(provider=SimpleNamespace(calibration=SimpleNamespace(side={"left": T_end_on})))
    ig_end_on = ex.expected_axis_information_gain(p_cand, R_cand, rel, prior_cov, "bolt_m24x70")
    assert ig_broadside > ig_end_on + 0.5


def test_seat_release_motion_excludes_previously_failed_candidate():
    from brain.symskill.hybrid import PARTS, g2f_cmd_for_gap, seat_world_pos

    ex = object.__new__(HybridExecutor)
    ex.grasp_tracking = {"nut": {"rel": np.eye(4)}}
    ex.grasp_evidence = {}
    ex.rotation_error_to = lambda _R, _p: 0.0
    fx = np.array([0.60, 0.0])
    fyaw = 0.0
    seat_p = seat_world_pos(fx, fyaw, "hex_m30")
    close = g2f_cmd_for_gap(float(PARTS["nut_m30"]["across_flats"]) - 0.006)
    tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
    first = ex.seat_release_motion("nut", "nut_m30", seat_p, 0.0, fx, fyaw, close, None, table_plane=tplane)
    assert first is not None
    key1 = (round(float(first["z_above"]), 4), round(math.degrees(float(first["yaw"]))))
    second = ex.seat_release_motion(
        "nut", "nut_m30", seat_p, 0.0, fx, fyaw, close, None, table_plane=tplane, excluded_candidates={key1}
    )
    assert second is not None
    key2 = (round(float(second["z_above"]), 4), round(math.degrees(float(second["yaw"]))))
    assert key2 != key1


def test_pick_flat_nut_reopens_gripper_on_failed_approach():
    from types import SimpleNamespace

    from brain.symskill.hybrid import MoveResult

    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex.grasp_tracking = {}
    ex.grasp_evidence = {}
    ex._held_prior_cleared = False
    ex._clear_held_class_prior = lambda: setattr(ex, "_held_prior_cleared", True)
    ex._set_held_class_prior_for_part = lambda _p: None
    ex.capture_visible_table_reference = lambda _p: None
    T_nut = np.eye(4)
    T_nut[:3, 3] = [0.60, -0.30, -0.17]
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.60, 0.0, -0.187]
    ex.scene_parts = lambda: {
        "fixture": ("fixture", T_fix, np.zeros((6, 6))),
        "nut": ("nut_m30", T_nut, np.zeros((6, 6))),
    }
    ex.fixture_state = lambda _poses: (np.array([0.60, 0.0]), 0.0)
    ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    ex.relative_fixture_covariance = lambda _p, _poses: np.zeros((6, 6))
    grip = {"val": 0.45}

    def hold(g, _s, until=None):
        grip["val"] = float(g)
        if until is not None:
            until()

    ex.sim = SimpleNamespace(q=lambda: np.zeros(6), gripper=lambda: grip["val"], hold=hold)
    ex.move_pinch_checked = lambda *a, **kw: MoveResult(False, float("inf"), float("inf"), "swept collision")
    ok = ex.pick_flat_nut("nut", 0.0, part_class="nut_m30")
    assert ok is False
    assert grip["val"] >= 0.8
    assert ex._held_prior_cleared is True


def test_replan_invokes_observe_held_part_on_uncertainty_failure_instead_of_dead_ending():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    ex.operators = make_operators()
    ex.goal_seats = {"p1": "hex_m36"}
    ex._bound_classes = {"p1": "nut_m36"}
    ex.ordered = False
    ex.goal_specifications = None
    ex.bindings = []
    ex.binding_history = []
    ex.actions = []
    ex.events = []
    ex._refresh_goal_binding = lambda: None
    ex.goal_atoms = lambda: frozenset({("InSeat", ("p1", "hex_m36"))})
    ex.unobserved_unseated_goal_parts = lambda _poses: []
    state = {"observed": False, "seated": False}
    T = np.eye(4)
    T[:3, 3] = [0.60, -0.20, 0.0]

    def perceive():
        if state["seated"]:
            return frozenset({("InSeat", ("p1", "hex_m36")), ("GripperOpen", ())})
        return frozenset(
            {
                ("Holding", ("p1", "flat_nut")),
                ("FitsSeat", ("p1", "hex_m36")),
                ("SeatEmpty", ("hex_m36",)),
                ("SeatAvailableFor", ("p1", "hex_m36")),
            }
        )

    def seat_nut_pocket(part, seat, part_class=None, excluded_candidates=None):
        if not state["observed"]:
            ex.driver.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "no chance-feasible seat release motion",
                }
            )
            return False
        state["seated"] = True
        return True

    def observe_held_part(part, part_class=None, view_index=0):
        state["observed"] = True
        ev = {"part": part, "primitive": "observe_held_part", "ok": True}
        ex.driver.events.append(ev)
        return ev

    ex.perceive = perceive
    ex.sim = SimpleNamespace(time=lambda: 1.0)
    ex.driver = SimpleNamespace(
        t0=0.0,
        events=[],
        out_of_time=lambda: False,
        hold_gripper=lambda _g, _s: None,
        scene_parts=lambda: {
            "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
            "p1": ("nut_m36", T, np.zeros((6, 6))),
        },
        _world_pos=lambda x: x[:3, 3],
        seat_nut_pocket=seat_nut_pocket,
        observe_held_part=observe_held_part,
    )
    out = ex.run()
    assert out["success"] is True
    assert any("observe_held_part" in a["action"] for a in out["actions"])


def test_stepped_cad_raster_occluder_leaves_open_tray_cavity_unoccluded():
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from brain.perception.joint_multicam_fusion import _fixture_cad_boxes, raster_occluder

    spec = json.loads(Path("assets/official/fixture/fixture_v3.json").read_text())
    boxes = _fixture_cad_boxes(spec)
    assert len(boxes) == 5
    # Oblique camera looking into the tray cavity from (-X, +Z) above the rim
    T_cam = np.eye(4)
    cam_pos = np.array([0.35, 0.08, 0.35])
    target = np.array([0.64, 0.08, 0.04])
    z_c = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x_c = np.cross(z_c, np.array([0.0, 0.0, 1.0]))
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    T_cam[:3, :3] = np.column_stack([x_c, y_c, z_c])
    T_cam[:3, 3] = cam_pos
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
    F = np.eye(4)
    F[:3, 3] = [0.64, 0.08, 0.0]
    m_step = SimpleNamespace(
        T=T_cam,
        K=K,
        grad=np.zeros((2, 360, 640), dtype=np.float32),
        occluder=np.zeros((360, 640), dtype=np.float32),
    )
    raster_occluder(m_step, np.zeros((1, 3)), F, boxes=boxes)
    # Standing bolt centre at z=0.05 inside the open tray cavity is strictly closer than the tray floor behind it.
    p_bolt = F[:3, 3] + np.array([-0.07, 0.0, 0.05])
    p_c = (p_bolt - cam_pos) @ T_cam[:3, :3]
    u = round(K[0, 0] * p_c[0] / p_c[2] + K[0, 2])
    v = round(K[1, 1] * p_c[1] / p_c[2] + K[1, 2])
    d_occ = float(m_step.occluder[v, u])
    assert d_occ == 0.0 or p_c[2] < d_occ + 0.005


def test_multimodal_pose_distribution_widens_covariance_under_competing_modes():
    from scipy.spatial.transform import Rotation

    from brain.perception.pose_distribution import calibrate_object

    T0 = np.eye(4)
    T0[:3, 3] = [0.6, 0.0, 0.04]
    T1 = T0.copy()
    T1[:3, :3] = Rotation.from_euler("y", math.pi).as_matrix()
    base_cov = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
    obj = {
        "object_type": "bolt",
        "views": ["left", "right"],
        "raw_existence": 0.8,
        "pose_modes": [
            {
                "label": "upright_down",
                "pose": T0.tolist(),
                "covariance": base_cov.tolist(),
                "local_covariance": base_cov.tolist(),
                "shared_covariance": np.zeros((6, 6)).tolist(),
                "weight": 0.55,
            },
            {
                "label": "upright_up",
                "pose": T1.tolist(),
                "covariance": base_cov.tolist(),
                "local_covariance": base_cov.tolist(),
                "shared_covariance": np.zeros((6, 6)).tolist(),
                "weight": 0.45,
            },
        ],
    }
    cal = calibrate_object(obj)
    sig_rot = np.sqrt(np.diag(cal["pose_covariance"])[3:6])
    assert float(np.max(sig_rot)) > math.radians(45.0)


def test_pad_contact_part_width_excludes_leaning_m30_bolt_shaft():
    from scipy.spatial.transform import Rotation

    from brain.symskill.hybrid import PARTS, pad_contact_part_width

    # M30 bolt grasped at hex head (local +X = +0.05) and leaning 60 deg in tool XZ plane.
    rel = np.eye(4)
    rel[:3, :3] = Rotation.from_euler("y", math.radians(60.0)).as_matrix()
    rel[:3, 3] = -rel[:3, :3] @ np.array([0.5 * PARTS["bolt_m30x100"]["length"], 0.0, 0.0])
    w = pad_contact_part_width("bolt_m30x100", rel)
    # Must reflect the gripped 46-53 mm hex head, not the ~89 mm diagonal leaning shaft.
    assert w <= 0.058


def test_observe_table_part_clears_excluded_pick_yaws():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    ex.operators = make_operators()
    ex.goal_seats = {"p1": "hex_m36"}
    ex._bound_classes = {"p1": "nut_m36"}
    ex.ordered = False
    ex.goal_specifications = None
    ex.bindings = []
    ex.binding_history = []
    ex.actions = []
    ex.events = []
    ex._refresh_goal_binding = lambda: None
    ex.goal_atoms = lambda: frozenset({("InSeat", ("p1", "hex_m36"))})
    ex.unobserved_unseated_goal_parts = lambda _poses: []
    state = {"observed": False, "seated": False, "seen_excl": []}
    T = np.eye(4)
    T[:3, 3] = [0.60, -0.20, 0.0]

    def perceive():
        if state["seated"]:
            return frozenset({("InSeat", ("p1", "hex_m36")), ("GripperOpen", ())})
        return frozenset(
            {
                ("GripperOpen", ()),
                ("AtTable", ("p1",)),
                ("Posture", ("p1", "flat")),
                ("GraspableFlat", ("p1",)),
                ("FitsSeat", ("p1", "hex_m36")),
                ("SeatEmpty", ("hex_m36",)),
                ("SeatAvailableFor", ("p1", "hex_m36")),
            }
        )

    def pick_flat_nut(part, preferred_yaw, part_class=None, excluded_yaws=None):
        state["seen_excl"].append(set(excluded_yaws or ()))
        if not state["observed"]:
            ex.driver.events.append(
                {"part": part, "primitive": "pick_flat_nut", "failure": "no clearance-feasible grasp yaw"}
            )
            return False
        state["seated"] = True
        return True

    def observe_table_part(part):
        state["observed"] = True
        ev = {"part": part, "primitive": "observe_table_part", "ok": True}
        ex.driver.events.append(ev)
        return ev

    ex.perceive = perceive
    ex.sim = SimpleNamespace(time=lambda: 1.0)
    ex.driver = SimpleNamespace(
        t0=0.0,
        events=[],
        out_of_time=lambda: False,
        hold_gripper=lambda _g, _s: None,
        scene_parts=lambda: {
            "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
            "p1": ("nut_m36", T, np.zeros((6, 6))),
        },
        fixture_state=lambda _poses: (np.array([0.6, 0.0]), 0.0),
        _world_pos=lambda x: x[:3, 3],
        pick_flat_nut=pick_flat_nut,
        observe_table_part=observe_table_part,
    )
    # Seed a previously excluded yaw before observe_table_part runs and verify it is cleared after observation.
    orig_pick = ex.driver.pick_flat_nut

    def wrapped_pick(part, preferred_yaw, part_class=None, excluded_yaws=None):
        if not state["observed"]:
            ex._excluded_pick_yaws.setdefault(part, set()).add(30)
        return orig_pick(part, preferred_yaw, part_class=part_class, excluded_yaws=excluded_yaws)

    ex.driver.pick_flat_nut = wrapped_pick
    out = ex.run()
    assert out["success"] is True
    assert state["seen_excl"][-1] == set()


def test_control_seats_held_part_when_other_goal_part_temporarily_occluded():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    ex.operators = make_operators()
    ex.goal_seats = {"p1": "hex_m36", "p2": "hex_m30"}
    ex._bound_classes = {"p1": "nut_m36", "p2": "nut_m30"}
    ex.ordered = False
    ex.goal_specifications = None
    ex.bindings = []
    ex.binding_history = []
    ex.actions = []
    ex.events = []
    ex._refresh_goal_binding = lambda: None
    ex.goal_atoms = lambda: frozenset({("InSeat", ("p1", "hex_m36")), ("InSeat", ("p2", "hex_m30"))})
    ex.unobserved_unseated_goal_parts = lambda _poses: []
    state = {"p1_seated": False, "p2_seated": False}
    T1 = np.eye(4)
    T1[:3, 3] = [0.60, -0.20, 0.15]
    T2 = np.eye(4)
    T2[:3, 3] = [0.60, -0.35, 0.0]

    def perceive():
        if state["p1_seated"] and state["p2_seated"]:
            return frozenset(
                {("InSeat", ("p1", "hex_m36")), ("InSeat", ("p2", "hex_m30")), ("GripperOpen", ())}
            )
        if not state["p1_seated"]:
            # p1 is held and ready to seat; p2 is temporarily occluded (no AtTable/GraspableFlat).
            return frozenset(
                {
                    ("Holding", ("p1", "flat_nut")),
                    ("FitsSeat", ("p1", "hex_m36")),
                    ("SeatEmpty", ("hex_m36",)),
                    ("SeatAvailableFor", ("p1", "hex_m36")),
                    ("FitsSeat", ("p2", "hex_m30")),
                    ("SeatEmpty", ("hex_m30",)),
                    ("SeatAvailableFor", ("p2", "hex_m30")),
                }
            )
        return frozenset(
            {
                ("InSeat", ("p1", "hex_m36")),
                ("GripperOpen", ()),
                ("AtTable", ("p2",)),
                ("Posture", ("p2", "flat")),
                ("GraspableFlat", ("p2",)),
                ("FitsSeat", ("p2", "hex_m30")),
                ("SeatEmpty", ("hex_m30",)),
                ("SeatAvailableFor", ("p2", "hex_m30")),
            }
        )

    def seat_nut_pocket(part, seat, part_class=None, excluded_candidates=None):
        if part == "p1":
            state["p1_seated"] = True
            return True
        return False

    def pick_flat_nut(part, preferred_yaw, part_class=None, excluded_yaws=None):
        if part == "p2":
            state["p2_seated"] = True
            return True
        return False

    ex.perceive = perceive
    ex.sim = SimpleNamespace(time=lambda: 1.0)
    ex.driver = SimpleNamespace(
        t0=0.0,
        events=[],
        out_of_time=lambda: False,
        hold_gripper=lambda _g, _s: None,
        scene_parts=lambda: {
            "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
            "p1": ("nut_m36", T1, np.zeros((6, 6))),
            "p2": ("nut_m30", T2, np.zeros((6, 6))),
        },
        fixture_state=lambda _poses: (np.array([0.6, 0.0]), 0.0),
        _world_pos=lambda x: x[:3, 3],
        seat_nut_pocket=seat_nut_pocket,
        pick_flat_nut=pick_flat_nut,
    )
    out = ex.run()
    assert out["success"] is True
    assert out["actions"][0]["action"].startswith("seat_nut_pocket")


def test_ood_held_nut_ori_preserves_preclosure_orientation_for_edge_grasp():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    # Pre-closure multi-view orientation has the nut on edge in the gripper (|rel[2,2]| < 0.2).
    pre_rel = np.eye(4)
    pre_rel[:3, :3] = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    pre_rel[:3, 3] = [0.0, 0.0, 0.0]

    # Flat-trained held_net predicts flat-in-hand (|rel[2,2]| ~ 1.0) -> 90 deg OOD rotation.
    tool_pose = np.eye(4)
    tool_pose[:3, 3] = [0.5, -0.2, 0.25]
    flat_pred = tool_pose.copy()
    obj = SceneObject(
        "nut",
        "nut_m30",
        PoseSE3.from_matrix(flat_pred),
        np.eye(6) * 1e-4,
        {"nut_m30": 1.0},
        {},
        pose_modes=(
            {
                "support": "hand",
                "weight": 1.0,
                "pose": flat_pred.copy(),
                "covariance": np.eye(6) * 1e-4,
                "label": "held_net",
            },
        ),
    )
    scene = Scene(
        (obj,),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))),
        {"left": 2.0, "right": 2.0, "wrist": 2.0},
    )

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {
        "nut": {
            "rel": pre_rel.copy(),
            "pre_closure_rel": pre_rel.copy(),
            "samples": [],
            "active": True,
            "stamp": (),
            "start_time": 1.0,
            "motion_start_time": 1.5,
            "attachment_rebased": False,
            "part_class": "nut_m30",
        }
    }
    h.part_pose_world = lambda T: T
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.observed_scene_and_tool_pose = lambda: (scene, tool_pose)
    h.sim = SimpleNamespace(observation_time=lambda: 2.0)

    h.update_grasp_tracking("nut")
    tr = h.grasp_tracking["nut"]
    assert tr["attachment_rebased"] is False
    assert tr["rel"][:3, :3] == pytest.approx(pre_rel[:3, :3])
    assert tr["samples"][-1]["ood_held_nut_ori"] is True


def test_mujoco_penetration_check_self_catches_elbow_fold_without_changing_default():
    from brain.symskill.hybrid import mujoco_fixture_robot_penetration

    # Folded elbow/wrist drives upper_arm into wrist_1, clear of the far fixture.
    q_fold = np.array([0.0, -1.5, -2.85, 3.0, 1.5, 0.0], dtype=np.float64)
    T_fix = np.eye(4)
    T_fix[:3, 3] = [2.0, 2.0, 0.0]
    tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
    pen_env_only, contacts_env = mujoco_fixture_robot_penetration(
        q_fold, T_fix, 0.5, table_plane=tplane, check_self=False
    )
    pen_with_self, contacts_self = mujoco_fixture_robot_penetration(
        q_fold, T_fix, 0.5, table_plane=tplane, check_self=True
    )
    assert pen_env_only == 0.0
    assert contacts_env == []
    assert pen_with_self < -0.005
    assert len(contacts_self) > 0


def test_plan_edge_nut_grasp_prefers_direct_seat_and_falls_back_to_place_flat_when_seat_blocked():
    from types import SimpleNamespace

    h = object.__new__(HybridExecutor)
    h.events = []
    h.grasp_tracking = {}
    h.grasp_evidence = {}
    h._edge_plan_cache = {}
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.64, 0.14, 0.0]
    T_nut = np.eye(4)
    # On-edge M30 nut resting on flat normal +X (local +X vertical, hole axis +Z along +Y).
    T_nut[:3, :3] = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    T_nut[:3, 3] = [0.58, -0.26, 0.023]
    poses = {
        "fixture": ("fixture", T_fix, np.zeros((6, 6))),
        "nut": ("nut_m30", T_nut, np.zeros((6, 6))),
    }
    h.scene_parts = lambda: poses
    h.fixture_state = lambda _p: (np.array([0.64, 0.14]), 0.0)
    h._world_pos = lambda T: T[:3, 3]
    h.table_z_at = lambda _xy: 0.0
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.relative_fixture_covariance = lambda _p, _poses: np.zeros((6, 6))
    h.sim = SimpleNamespace(
        q=lambda: np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0]),
        observation_time=lambda: 1.0,
    )

    plan_direct = h.plan_edge_nut_grasp("nut", seat="hex_m30", part_class="nut_m30")
    assert plan_direct is not None
    assert plan_direct["mode"] == "hex_flats"
    assert plan_direct["strategy"] == "direct_seat"
    assert plan_direct["expected_cost"] < plan_direct["topple_reference_cost"]

    # Without a pocket target (seat=None), the same unified planner selects place_flat.
    plan_flat = h.plan_edge_nut_grasp("nut", seat=None, part_class="nut_m30")
    assert plan_flat is not None
    assert plan_flat["strategy"] == "place_flat"
    assert plan_flat["mode"] in ("hex_flats", "end_faces")
    assert plan_flat["expected_cost"] < plan_flat["topple_reference_cost"]

    # When the perceived on-edge pose has a 25 deg out-of-plane visual pitch residual relative to
    # the estimated tabletop plane, direct_seat's expected cost rises above place_flat so the
    # unified planner selects place_flat (gravity's 59 deg self-righting cone) automatically.
    a = math.radians(25.0)
    R_pitch = np.array(
        [
            [math.cos(a), 0.0, math.sin(a)],
            [0.0, 1.0, 0.0],
            [-math.sin(a), 0.0, math.cos(a)],
        ],
        dtype=np.float64,
    )
    T_nut_noisy = T_nut.copy()
    T_nut_noisy[:3, :3] = R_pitch @ T_nut[:3, :3]
    poses["nut"] = ("nut_m30", T_nut_noisy, np.zeros((6, 6)))
    plan_noisy = h.plan_edge_nut_grasp("nut", seat="hex_m30", part_class="nut_m30")
    assert plan_noisy is not None
    assert plan_noisy["strategy"] == "place_flat"
    assert plan_noisy["ori_residual_deg"] == pytest.approx(25.0, abs=1.0)


def test_hv09_bolt_class_posterior_survives_class_flicker_without_keyerror():
    from types import SimpleNamespace

    from brain.symskill.hybrid import PARTS
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    T = np.eye(4)
    T[:3, 3] = [0.55, -0.20, 0.025]
    # Live frame flickers MAP class to washer_m33 while carrying 15% bolt_m30x100 likelihood.
    obj_flicker = SceneObject(
        "perceived_005",
        "washer_m33",
        PoseSE3.from_matrix(T),
        np.eye(6) * 1e-4,
        {"washer_m33": 0.85, "bolt_m30x100": 0.15},
        {},
    )
    scene = Scene((obj_flicker,), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))), {})
    h = object.__new__(HybridExecutor)
    h.events = []
    h._bound_classes = {"perceived_005": "bolt_m30x100"}
    h.sim = SimpleNamespace(scene=lambda: scene)
    h.scene_parts = lambda: {"perceived_005": ("washer_m33", T, np.eye(6) * 1e-4)}
    h._world_pos = lambda X: X[:3, 3]
    h.table_z_at = lambda _xy: 0.0
    head, _yaw, width = h.flat_bolt_head_target("perceived_005")
    assert width == pytest.approx(float(PARTS["bolt_m30x100"]["across_flats"]))
    assert float(head[0]) == pytest.approx(0.55 + 0.5 * float(PARTS["bolt_m30x100"]["length"]))

    # Without a bolt prior and with 0% bolt mass, flat_bolt_head_target raises ValueError cleanly (never KeyError).
    h._bound_classes = {}
    obj_nonbolt = SceneObject(
        "perceived_005",
        "washer_m33",
        PoseSE3.from_matrix(T),
        np.eye(6) * 1e-4,
        {"washer_m33": 1.0},
        {},
    )
    scene_nb = Scene((obj_nonbolt,), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))), {})
    h.sim = SimpleNamespace(scene=lambda: scene_nb)
    with pytest.raises(ValueError, match="unresolved bolt class posterior"):
        h.flat_bolt_head_target("perceived_005")


def test_pose_distribution_marginalizes_full_mixture_below_five_percent():
    from scipy.spatial.transform import Rotation

    from brain.perception.pose_distribution import calibrate_object

    T0 = np.eye(4)
    T0[:3, 3] = [0.6, 0.0, 0.04]
    T1 = T0.copy()
    T1[:3, :3] = Rotation.from_euler("y", math.pi).as_matrix()
    base_cov = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
    obj = {
        "object_type": "bolt",
        "views": ["left", "right"],
        "raw_existence": 0.9,
        "pose_modes": [
            {
                "label": "direct",
                "weight": 0.98,
                "pose": T0.tolist(),
                "covariance": base_cov.tolist(),
                "shared_covariance": np.zeros((6, 6)).tolist(),
            },
            {
                "label": "flip",
                "weight": 0.02,
                "pose": T1.tolist(),
                "covariance": base_cov.tolist(),
                "shared_covariance": np.zeros((6, 6)).tolist(),
            },
        ],
    }
    cal = calibrate_object(obj)
    # Even a 2% antipodal mode must contribute 0.02 * pi^2 > 0.15 rad^2 to pose_covariance (no 5% switch).
    rot_diag = np.diag(np.asarray(cal["pose_covariance"])[3:6, 3:6])
    assert float(np.max(rot_diag)) > 0.10


def test_bolt_axis_event_probabilities_never_defaults_to_certainty_when_covariance_missing():
    from types import SimpleNamespace

    T = np.eye(4)
    T[:3, 0] = [0.0, 0.0, -1.0]
    T[:3, 1] = [0.0, 1.0, 0.0]
    T[:3, 2] = [1.0, 0.0, 0.0]
    h = object.__new__(HybridExecutor)
    h.sim = SimpleNamespace(provider=object())
    h.scene_parts = lambda: {"bolt": ("bolt_m24x70", T, None)}
    h.part_pose_world = lambda X: X
    ev = h._bolt_axis_event_probabilities("bolt", np.array([0.0, 0.0, -1.0]))
    assert ev["p_upright"] == pytest.approx(0.5)
    assert ev["p_head_forward"] == pytest.approx(0.5)


def test_pose_distribution_gaussian_covariance_removes_tail_keeps_shared():
    from brain.perception.pose_distribution import calibrate_object, gaussian_covariance

    T0 = np.eye(4)
    T0[:3, 3] = [0.6, 0.0, 0.02]
    local_raw = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
    shared = np.diag([2e-7, 2e-7, 2e-7, 1e-5, 1e-5, 1e-5])
    obj = {
        "object_type": "nut",
        "views": ["left", "right"],
        "raw_existence": 0.95,
        "pose_modes": [
            {
                "label": "direct",
                "weight": 1.0,
                "pose": T0.tolist(),
                "covariance": (local_raw + shared).tolist(),
                "shared_covariance": shared.tolist(),
            },
        ],
    }
    cal = calibrate_object(obj)
    m = cal["pose_modes"][0]
    C_tail = np.asarray(m["covariance"], dtype=np.float64)
    C_gauss = np.asarray(m["gaussian_covariance"], dtype=np.float64)
    # Tail-calibrated covariance must be strictly larger than 1-sigma Gaussian covariance.
    assert float(C_tail[0, 0]) > 10.0 * float(C_gauss[0, 0])
    # Exact de-tailing with `shared` recovers `C_gauss` identically.
    C_recovered = gaussian_covariance(C_tail, "nut", n_views=2, label="direct", shared=shared)
    assert np.allclose(C_recovered, C_gauss, rtol=1e-6, atol=1e-12)


def test_relative_fixture_covariance_keeps_held_attachment_when_occluded_and_details():
    h = object.__new__(HybridExecutor)
    h.current_tool_rotation = lambda: np.eye(3)
    attach_cov = np.diag([1.0e-4, 1.0e-4, 1.0e-4, 2.0e-2, 2.0e-2, 2.0e-2])
    fix_cov = np.diag([1.0e-6, 1.0e-6, 0.0, 0.0, 0.0, 1.0e-4])
    h.grasp_evidence = {"perceived_003": {"verified": True}}
    h.grasp_tracking = {"perceived_003": {"attachment_covariance": attach_cov.tolist()}}
    # Part occluded above fixture -> absent from poses dict.
    poses_occluded = {"fixture": ("fixture", np.eye(4), fix_cov)}
    rel_tail = h.relative_fixture_covariance("perceived_003", poses_occluded, part_class="nut_m30")
    rel_1s = h.relative_fixture_covariance(
        "perceived_003", poses_occluded, de_tail=True, part_class="nut_m30"
    )
    assert rel_tail is not None and rel_1s is not None
    # XY/yaw uncertainty from verified held attachment must NOT vanish when occluded.
    assert float(rel_tail[0, 0]) >= 1.0e-4 - 1e-12
    # Full 6-DoF de-tailed covariance retains Z/roll/pitch uncertainty and removes nut's tail (~18.5x).
    assert float(rel_1s[2, 2]) > 0.0
    assert float(rel_1s[3, 3]) > 0.0
    assert float(rel_1s[0, 0]) < 0.15 * float(rel_tail[0, 0])
    assert float(rel_1s[5, 5]) < 0.15 * float(rel_tail[5, 5])


def test_jm07_bolt_grasp_candidates_survives_class_flicker_without_keyerror():
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    T = np.eye(4)
    T[:3, 3] = [0.55, -0.25, 0.015]
    Tf = np.eye(4)
    Tf[:3, 3] = [0.60, 0.25, 0.0]
    # Live frame flickers MAP class to nut_m24 (which has no 'length' field) while carrying bolt posterior.
    obj_flicker = SceneObject(
        "perceived_002",
        "nut_m24",
        PoseSE3.from_matrix(T),
        np.eye(6) * 1e-5,
        {"nut_m24": 0.80, "bolt_m16x50": 0.20},
        {},
    )
    scene = Scene((obj_flicker,), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))), {})
    h = object.__new__(HybridExecutor)
    h.events = []
    h.motion_observer = None
    h._bound_classes = {"perceived_002": "bolt_m16x50"}
    h.sim = SimpleNamespace(scene=lambda: scene)
    h.scene_parts = lambda: {
        "perceived_002": ("nut_m24", T, np.eye(6) * 1e-5),
        "fixture": ("fixture", Tf, np.eye(6) * 1e-6),
    }
    h._world_pos = lambda X: X[:3, 3]
    h.part_pose_world = lambda X: np.asarray(X, dtype=np.float64)
    h.table_z_at = lambda _xy: 0.0
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.fixture_state = lambda _poses: (np.array([0.60, 0.25]), 0.0)
    h.yaw_total_cost = lambda center, yaw, fx, fyaw, clearance_value=None: (0.0, 0.0, 1.0)
    h.move_pinch_checked = lambda *_a, **_kw: MoveResult(False, 0.1, 0.0, "stop")
    # Must not raise KeyError: 'length' inside predict_upright_tray_feasible.
    out = h.pick_flat_bolt_head("perceived_002")
    assert out["ok"] is False


def test_update_grasp_covariance_preserves_ood_held_nut_orientation_uncertainty():
    h = object.__new__(HybridExecutor)
    h.scene_parts = lambda: {"nut": ("nut_m36", np.eye(4), np.zeros((6, 6)))}
    cov0 = np.diag([1e-5, 1e-5, 1e-5, 0.02, 0.02, 0.02])
    samples = [
        {
            "part_pose": np.eye(4),
            "tool_pose": np.eye(4),
            "measurement_covariance": cov0,
            "ood_held_nut_ori": True,
            "exposure_time": float(i + 1),
        }
        for i in range(6)
    ]
    h.grasp_tracking = {"nut": {"samples": samples, "pre_closure_ori_residual_rad": 0.30}}
    fused = h.update_grasp_covariance("nut")
    assert fused is not None
    # Translation shrinks with 1/n, while unrefined OOD orientation preserves cov0 + ori_residual^2.
    assert float(fused[0, 0]) == pytest.approx(1e-5 / 6.0, rel=1e-3)
    assert float(fused[3, 3]) >= 0.02 + 0.30**2 - 1e-6


def test_table_plane_required_everywhere_and_pad_contact_compliance():
    import ast
    from pathlib import Path

    from brain.symskill.hybrid import (
        GRASP_CONTACT_COMPRESSION_M,
        chance_swept_fixture_clearance,
        mujoco_fixture_robot_penetration,
    )

    R = R_down_with_yaw(0.0)
    p = np.array([0.4, -0.2, 0.12])
    fx = np.array([0.6, 0.2])
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.6, 0.2, 0.0]
    q_home = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

    # 1. Omitting table_plane or passing table_plane=None MUST raise TypeError everywhere.
    with pytest.raises(TypeError):
        swept_fixture_clearance(p, R, p, R, fx, 0.0, 0.06)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        swept_fixture_clearance(p, R, p, R, fx, 0.0, 0.06, table_plane=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        chance_swept_fixture_clearance(p, R, p, R, fx, 0.0, 0.06)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        chance_swept_fixture_clearance(p, R, p, R, fx, 0.0, 0.06, table_plane=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hybrid.SweptFixtureClearanceCall(p, R, p, R, fx, 0.0, 0.06)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        hybrid.SweptFixtureClearanceCall(p, R, p, R, fx, 0.0, 0.06, table_plane=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mujoco_fixture_robot_penetration(q_home, T_fix, 0.5)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        mujoco_fixture_robot_penetration(q_home, T_fix, 0.5, table_plane=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HybridExecutor._nut_seating_rotations_from_rel(np.eye(3), 0.0, None)  # type: ignore[arg-type]

    # 2. AST audit of brain/symskill/hybrid.py: every call site passes table_plane (never None),
    #    and `check_table` does not exist anywhere in hybrid.py.
    src_path = Path(hybrid.__file__)
    src = src_path.read_text()
    assert "check_table" not in src
    tree = ast.parse(src)
    required_fns = {
        "swept_fixture_clearance",
        "chance_swept_fixture_clearance",
        "SweptFixtureClearanceCall",
        "mujoco_fixture_robot_penetration",
        "_joint_path_chance_clearance",
        "seat_release_motion",
    }
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
        if name not in required_fns:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        if "table_plane" not in kw:
            violations.append(f"line {node.lineno}: {name}() omits table_plane")
        elif isinstance(kw["table_plane"], ast.Constant) and kw["table_plane"].value is None:
            violations.append(f"line {node.lineno}: {name}() passes table_plane=None")
    assert violations == [], violations

    # 3. Unified pair clearance: pad_table_compliance_m applies ONLY to pads/fingertips <-> support table,
    #    NEVER to non-pad geoms (wrist_camera/gripper_body <-> table) and NEVER to pads <-> fixture.
    tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
    # (a) Pad grazing table by 3 mm (within GRASP_CONTACT_COMPRESSION_M = 7.5 mm):
    p_pad_graze = np.array([0.50, -0.35, -0.003])
    clr_strict, wit_strict = swept_fixture_clearance(
        p_pad_graze,
        R,
        p_pad_graze,
        R,
        np.array([-5.0, 0.0]),
        0.0,
        0.06,
        table_plane=tplane,
        pad_table_compliance_m=0.0,
    )
    clr_comply, _ = swept_fixture_clearance(
        p_pad_graze,
        R,
        p_pad_graze,
        R,
        np.array([-5.0, 0.0]),
        0.0,
        0.06,
        table_plane=tplane,
        pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
    )
    assert clr_strict < 0.0 and wit_strict["kind"] == "finger_pad"
    assert clr_comply > 0.0

    # (b) Pads penetrating fixture stays strictly negative even with pad_table_compliance_m > 0:
    p_fix_hit = np.array([0.1595, 0.0, 0.040])
    clr_fix_strict, _ = swept_fixture_clearance(
        p_fix_hit, R, p_fix_hit, R, np.zeros(2), 0.0, 0.08, table_plane=tplane, pad_table_compliance_m=0.0
    )
    clr_fix_comply, _ = swept_fixture_clearance(
        p_fix_hit,
        R,
        p_fix_hit,
        R,
        np.zeros(2),
        0.0,
        0.08,
        table_plane=tplane,
        pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
    )
    assert clr_fix_strict < 0.0
    assert clr_fix_comply == pytest.approx(clr_fix_strict, abs=1e-12)

    # (c) Wrist camera penetrating table stays strictly negative even with pad_table_compliance_m > 0:
    # Tilt gripper +110 deg around tool +X so wrist camera (+Y, -Z_tool) dips below the table while pads stay clear.
    a = math.radians(110.0)
    R_cam_low = R @ np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(a), -math.sin(a)],
            [0.0, math.sin(a), math.cos(a)],
        ],
        dtype=np.float64,
    )
    p_cam_low = np.array([0.50, -0.35, 0.045])
    clr_cam_strict, wit_cam = swept_fixture_clearance(
        p_cam_low,
        R_cam_low,
        p_cam_low,
        R_cam_low,
        np.array([-5.0, 0.0]),
        0.0,
        0.06,
        table_plane=tplane,
        pad_table_compliance_m=0.0,
    )
    clr_cam_comply, _ = swept_fixture_clearance(
        p_cam_low,
        R_cam_low,
        p_cam_low,
        R_cam_low,
        np.array([-5.0, 0.0]),
        0.0,
        0.06,
        table_plane=tplane,
        pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
    )
    assert clr_cam_strict < 0.0 and wit_cam["kind"] == "wrist_camera"
    assert clr_cam_comply == pytest.approx(clr_cam_strict, abs=1e-12)


def test_checkpoint1_empty_jaws_stall_gap_fails_grasp():
    """Checkpoint 1: empty jaws settling at commanded opening (zero stall gap) must fail the grasp."""
    from types import SimpleNamespace

    from brain.perception.tracker_model import close_cmd_for_contact_width
    from brain.symskill.hybrid import PARTS

    h = object.__new__(HybridExecutor)
    cad_w = float(PARTS["nut_m30"]["across_flats"])
    cmd = close_cmd_for_contact_width(cad_w)
    # Empty jaws settle right at commanded opening -> zero stall gap -> rejected.
    h.sim = SimpleNamespace(gripper=lambda: cmd, provider=None)
    ev_empty = h.verify_grasp_checkpoint("p1", "nut_m30", cad_w, cmd, np.eye(4))
    assert not ev_empty["ok"]
    assert ev_empty["llr_stall"] < -2.0
    # Held nut stalls fingers well above commanded closure -> accepted.
    h.sim = SimpleNamespace(gripper=lambda: cmd + 0.075, provider=None)
    ev_held = h.verify_grasp_checkpoint("p1", "nut_m30", cad_w, cmd, np.eye(4))
    assert ev_held["ok"]
    assert ev_held["stall_gap_mm"] > 5.0


def test_checkpoint2_released_unseen_not_seated_and_no_prior_accept():
    """Checkpoint 2: a part released but not directly seen seated must NOT be accepted as success."""
    from types import SimpleNamespace

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    h = object.__new__(HybridExecutor)
    Tfix = np.eye(4)
    h.scene_parts = lambda: {"fixture": ("fixture", Tfix, np.zeros((6, 6)))}
    h.fixture_state = lambda _p: (np.zeros(2), 0.0)
    h.sim = SimpleNamespace(provider=None)
    ok, diag = h.verify_nut_seated_with_wrist("p1", "nut_m24", "hex_m24")
    assert not ok
    assert not diag["observed_directly"]

    # Tracked prediction (unmatched after release) must never count as seated in camera-fed mode.
    ex = object.__new__(HybridSymbolicExecutor)
    ex.driver = SimpleNamespace(
        verified_seats={}, scene_parts=lambda: {"fixture": ("fixture", Tfix, np.zeros((6, 6)))}
    )
    scene = Scene(
        (
            SceneObject(
                "p1",
                "nut_m24",
                PoseSE3.from_matrix(Tfix),
                np.eye(6) * 1e-4,
                {"nut_m24": 1.0},
                {"family": "D6"},
                ({"tracked_prediction": True},),
                0.9,
            ),
        ),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))),
        {},
        {},
    )
    ex.sim = SimpleNamespace(provider=object(), scene=lambda: scene)
    assert not ex._seat_state("p1", "hex_m24")


def test_dynamic_rebind_switches_after_track_id_change():
    """Dynamic goal binding re-binds cleanly when an unseated track changes ID."""
    from types import SimpleNamespace

    from brain.symskill.goal_binding import GoalSpecification
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    Tfix, Tnut = np.eye(4), np.eye(4)
    Tnut[:3, 3] = [0.60, -0.20, -0.17]
    state = {"id": "perceived_001"}

    def make_scene():
        return Scene(
            (
                SceneObject(
                    "fixture",
                    "fixture",
                    PoseSE3.from_matrix(Tfix),
                    np.zeros((6, 6)),
                    {"fixture": 1.0},
                    {"family": "C1"},
                ),
                SceneObject(
                    state["id"],
                    "nut_m24",
                    PoseSE3.from_matrix(Tnut),
                    np.eye(6) * 1e-5,
                    {"nut_m24": 0.99},
                    {"family": "D6"},
                    (),
                    0.99,
                ),
            ),
            TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))),
            {},
            {},
        )

    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_specifications = (GoalSpecification("nut_m24", "hex_m24", "seated", 0),)
    ex.bindings, ex.binding_history, ex.goal_seats, ex._bound_classes = [], [], {}, {}
    ex.sim = SimpleNamespace(scene=make_scene)
    ex.driver = SimpleNamespace(
        fixture_state=lambda _p: (np.zeros(2), 0.0), nut_posture=lambda _T: "flat", verified_seats={}
    )
    ex._refresh_goal_binding()
    assert ex.goal_seats == {"perceived_001": "hex_m24"}
    state["id"] = "perceived_042"
    ex._refresh_goal_binding()
    assert ex.goal_seats == {"perceived_042": "hex_m24"}
    assert ex.binding_history[-1]["rebound_from"] == "perceived_001"


def test_verification_roi_carves_central_bore_and_hits_inner_wall():
    """Hollow-bore ray carving rejects straight-through bore rays while keeping ring and oblique inner-wall hits."""
    from types import SimpleNamespace

    # Regular hex prism vertices matching nut_m30 outer flats (46 mm) and thickness (25.6 mm).
    r_circ = 0.023 / math.cos(math.pi / 6.0)
    ang = np.arange(6) * math.pi / 3.0
    xy = np.column_stack([r_circ * np.cos(ang), r_circ * np.sin(ang)])
    verts = np.vstack(
        [
            np.column_stack([xy, np.full(6, -0.0128)]),
            np.column_stack([xy, np.full(6, 0.0128)]),
        ]
    )
    T_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.25],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
    ev_w = SimpleNamespace(
        K=K,
        T=T_cam,
        part_probability=np.full((90, 160), 0.9, dtype=np.float32),
        usability=np.ones((90, 160), dtype=np.float32),
        robot_depth=None,
    )
    T_nut = np.eye(4)
    bore_r = 0.425 * 0.030  # 12.75 mm minor bore radius
    rois, _rays_roi, vis_fn = HybridExecutor._build_verification_rois(
        verts,
        {"wrist": ev_w},
        {},
        [T_nut],
        bore_radius=bore_r,
    )
    assert rois["wrist"].any()
    # Center straight-through ray (along -Z at x=0, y=0) vs solid hex ring (x=0.018) vs oblique bore-wall hit.
    test_rays = np.array(
        [
            [0.0, 0.0, 1.0],  # straight through center of bore -> False
            [0.018 / 0.25, 0.0, 1.0],  # solid top hex ring -> True
            [
                0.012 / 0.25,
                0.0,
                1.0,
            ],  # enters top at x=11.4 mm (< bore_r), hits inner bore wall at x=12.75 mm before z=-12.8 mm!
        ],
        dtype=np.float64,
    )
    # Use an off-center camera for the 3rd ray (oblique ~25 deg) to verify inner bore wall hit:
    vis_overhead = vis_fn(T_nut, ev_w, rois["wrist"], test_rays[:2])
    assert not bool(vis_overhead[0]), "straight-through bore ray must not claim visible nut metal"
    assert bool(vis_overhead[1]), "solid hex ring ray must be visible"

    # Oblique camera at x=-0.10, z=0.25 pointing roughly down toward origin: ray at x_top=0.011 exits bottom at > 0.013 -> hits inner wall.
    T_obl = T_cam.copy()
    T_obl[0, 3] = -0.10
    ev_obl = SimpleNamespace(
        K=K,
        T=T_obl,
        part_probability=np.full((90, 160), 0.9, dtype=np.float32),
        usability=np.ones((90, 160), dtype=np.float32),
        robot_depth=None,
    )
    ray_dir_w = np.array(
        [0.010 - (-0.10), 0.0, 0.0128 - 0.25]
    )  # crosses top face (z=+0.0128) at x=0.010 (<0.01275), bottom (z=-0.0128) at x=0.022 (>0.01275)
    ray_dir_c = T_obl[:3, :3].T @ ray_dir_w
    ray_dir_c /= ray_dir_c[2]
    vis_obl = vis_fn(T_nut, ev_obl, rois["wrist"], ray_dir_c[None, :])
    assert bool(vis_obl[0]), "oblique ray entering bore and striking inner wall must remain visible"


def test_edge_nut_jaw_manifold_preserves_seating_rotations_under_servo_yaw():
    """Pad-occluded wrist-servo yaw during grasp descent must not corrupt closed-jaw `rel` or break seating yaws."""
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    h = object.__new__(HybridExecutor)
    h.grasp_tracking = {}
    h.grasp_evidence = {}
    h.events = []
    h._bound_classes = {}
    h._retry_bias_xy = {}
    h._held_class_prior = None
    T_tool = np.array(
        [
            [0.0, 1.0, 0.0, 0.64],
            [1.0, 0.0, 0.0, -0.26],
            [0.0, 0.0, -1.0, 0.02],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    # Nut stands on-edge with hole axis along tool_y ([1, 0, 0] in world) -> orthogonal to tool_x ([0, 1, 0]).
    R_nut_stable = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    T_part_table = np.eye(4)
    T_part_table[:3, :3] = R_nut_stable
    T_part_table[:3, 3] = [0.64, -0.26, 0.015]
    # Simulated wrist-servo yaw drift of 35 deg around world +Z.
    T_servo_noisy = T_part_table.copy()
    T_servo_noisy[:3, :3] = Rotation.from_euler("z", math.radians(35.0)).as_matrix() @ R_nut_stable

    class DummySim:
        PERIOD = 0.05
        provider = None

        @staticmethod
        def q():
            return np.zeros(6)

        @staticmethod
        def gripper():
            return 0.30

        @staticmethod
        def observation_time():
            return 1.0

        @staticmethod
        def time():
            return 1.0

        @staticmethod
        def hold(*_a, **_kw):
            return None

    h.sim = DummySim()
    tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
    h.scene_parts = lambda: {
        "fixture": ("fixture", np.eye(4), np.zeros((6, 6))),
        "p1": ("nut_m30", T_part_table, np.zeros((6, 6))),
    }
    h.fixture_state = lambda _p: (np.array([0.58, 0.0]), 0.0)
    h.table_plane_world = lambda: tplane
    h.relative_fixture_covariance = lambda *_a, **_kw: np.zeros((6, 6))
    h.tool_pose_world = lambda: T_tool
    h.observed_scene_and_tool_pose = lambda: (SimpleNamespace(objects=()), T_tool)
    h._scene_stamp = lambda _s: 1
    h.capture_visible_table_reference = lambda _p: None
    h.hold_gripper = lambda *_a, **_kw: None
    h.open_gripper_for_regrasp = lambda: True
    h._move_pinch_or_ik = lambda *_a, **_kw: MoveResult(True, 0.0, 0.0, "")
    h.move_pinch_checked = lambda *_a, **_kw: (
        MoveResult(False, 0.0, 0.0, "stop_at_lift")
        if len(h.grasp_tracking)
        else MoveResult(True, 0.0, 0.0, "")
    )
    h.servo_descent_to_grasp = lambda *_a, **_kw: (
        MoveResult(True, 0.0, 0.0, ""),
        {"T_final_world": T_servo_noisy, "p_target": np.array([0.64, -0.26, 0.02])},
    )
    h.plan_edge_nut_grasp = lambda *_a, **_kw: {
        "mode": "hex_flats",
        "strategy": "direct_seat",
        "key": ("hex_flats", 1, 1, 10),
        "R_pick": T_tool[:3, :3],
        "p_pick": T_tool[:3, 3],
        "p_pre": T_tool[:3, 3] + np.array([0.0, 0.0, 0.05]),
        "p_high": T_tool[:3, 3] + np.array([0.0, 0.0, 0.12]),
        "pre_cmd": 0.55,
        "ori_residual_deg": 2.0,
        "R_nut_stable": R_nut_stable,
        "rel_pred": np.linalg.inv(T_tool) @ T_part_table,
    }
    assert not h.grasp_reorient_edge_nut("p1", seat="hex_m30", part_class="nut_m30")
    rel = np.asarray(h.grasp_tracking["p1"]["rel"], dtype=np.float64)
    assert abs(float(rel[0, 2])) < 1e-6
    rot_cands = h._nut_seating_rotations_from_rel(rel[:3, :3], 0.0, tplane)
    assert len(rot_cands) >= 4


def test_refresh_goal_binding_continuity_and_quantified_all_slots():
    """Same-track size-posterior wobble keeps binding while decoy swap stays blocked and `all` slots don't duplicate."""
    from types import SimpleNamespace

    from brain.symskill.goal_binding import GoalSpecification
    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    Tfix = np.eye(4)
    Tnear = np.eye(4)
    Tnear[:3, 3] = [0.64, -0.26, -0.17]
    Tfar = np.eye(4)
    Tfar[:3, 3] = [0.85, -0.50, -0.17]

    # Case A: comparative `smallest` goal with `quantifier="one"` keeps same track during size flicker, blocks decoy switch.
    objs_a = [
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "p_small",
                "nut_m24",
                PoseSE3.from_matrix(Tnear),
                np.eye(6) * 1e-5,
                {"nut_m24": 0.72, "nut_m30": 0.28},
                {"family": "D6"},
                (),
                0.99,
            ),
            SceneObject(
                "p_large",
                "nut_m36",
                PoseSE3.from_matrix(Tfar),
                np.eye(6) * 1e-5,
                {"nut_m36": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
        )
    ]
    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_specifications = (
        GoalSpecification(seat="matching_hex", part_kind="nut", size_selector="smallest", order=0),
    )
    ex.bindings, ex.binding_history, ex.goal_seats, ex._bound_classes = [], [], {}, {}
    state = {"idx": 0}
    ex.sim = SimpleNamespace(
        scene=lambda: Scene(
            objs_a[state["idx"]], TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))), {}, {}
        )
    )
    ex.driver = SimpleNamespace(
        fixture_state=lambda _p: (np.zeros(2), 0.0), nut_posture=lambda _T: "flat", verified_seats={}
    )
    ex._refresh_goal_binding()
    assert ex.goal_seats == {"p_small": "hex_m24"}

    # Wobble: MAP shifts to nut_m30 on same physical object p_small, P(nut_m24) = 0.30 >= 0.15 -> stays bound to p_small / nut_m24.
    objs_a.append(
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "p_small",
                "nut_m30",
                PoseSE3.from_matrix(Tnear),
                np.eye(6) * 1e-5,
                {"nut_m30": 0.65, "nut_m24": 0.30},
                {"family": "D6"},
                (),
                0.99,
            ),
            SceneObject(
                "p_large",
                "nut_m36",
                PoseSE3.from_matrix(Tfar),
                np.eye(6) * 1e-5,
                {"nut_m36": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
        )
    )
    state["idx"] = 1
    ex._refresh_goal_binding()
    assert ex.goal_seats == {"p_small": "hex_m24"}
    assert ex.bindings[0].target_class == "nut_m24"

    # Disappearance of p_small must NOT silently switch goal to decoy p_large (nut_m36).
    objs_a.append(
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "p_large",
                "nut_m36",
                PoseSE3.from_matrix(Tfar),
                np.eye(6) * 1e-5,
                {"nut_m36": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
        )
    )
    state["idx"] = 2
    ex._refresh_goal_binding()
    assert ex.goal_seats == {}
    assert ex.bindings[0].object_id is None and ex.bindings[0].target_class == "nut_m24"

    # Case B: `quantifier="all"` preserves missing class without duplicating already-bound class.
    ex_b = object.__new__(HybridSymbolicExecutor)
    ex_b.goal_specifications = (
        GoalSpecification(part_kind="nut", seat="matching_hex", quantifier="all", order=0),
    )
    ex_b.bindings, ex_b.binding_history, ex_b.goal_seats, ex_b._bound_classes = [], [], {}, {}
    state_b = {"idx": 0}
    objs_b = [
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "p1",
                "nut_m36",
                PoseSE3.from_matrix(Tfar),
                np.eye(6) * 1e-5,
                {"nut_m36": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
            SceneObject(
                "p2",
                "nut_m24",
                PoseSE3.from_matrix(Tnear),
                np.eye(6) * 1e-5,
                {"nut_m24": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
        ),
        (
            SceneObject(
                "fixture",
                "fixture",
                PoseSE3.from_matrix(Tfix),
                np.zeros((6, 6)),
                {"fixture": 1.0},
                {"family": "C1"},
            ),
            SceneObject(
                "p2",
                "nut_m24",
                PoseSE3.from_matrix(Tnear),
                np.eye(6) * 1e-5,
                {"nut_m24": 0.99},
                {"family": "D6"},
                (),
                0.99,
            ),
        ),
    ]
    ex_b.sim = SimpleNamespace(
        scene=lambda: Scene(
            objs_b[state_b["idx"]], TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))), {}, {}
        )
    )
    ex_b.driver = SimpleNamespace(
        fixture_state=lambda _p: (np.zeros(2), 0.0), nut_posture=lambda _T: "flat", verified_seats={}
    )
    ex_b._refresh_goal_binding()
    assert {b.target_class for b in ex_b.bindings} == {"nut_m36", "nut_m24"}
    state_b["idx"] = 1
    ex_b._refresh_goal_binding()
    assert {b.target_class for b in ex_b.bindings} == {"nut_m36", "nut_m24"}
    assert ex_b.goal_seats == {"p2": "hex_m24"}


def test_score_multiview_cad_edge_weight_and_side_weighting():
    """_score_multiview_cad preserves default weights and scales side views and edge alignment cleanly."""
    from types import SimpleNamespace

    from brain.perception.contours import gradients
    from brain.perception.grasp_manifold import edge_score

    r_circ = 0.023 / math.cos(math.pi / 6.0)
    ang = np.arange(6) * math.pi / 3.0
    xy = np.column_stack([r_circ * np.cos(ang), r_circ * np.sin(ang)])
    verts = np.vstack([np.column_stack([xy, np.full(6, -0.0128)]), np.column_stack([xy, np.full(6, 0.0128)])])
    T_nut = np.eye(4)
    T_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.25],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    rgb[140:220, 280:360] = 200
    grad = gradients(rgb)
    evs = {
        v: SimpleNamespace(
            K=K,
            T=T_cam,
            part_probability=np.full((90, 160), 0.85 if v == "wrist" else 0.70, dtype=np.float32),
            usability=np.ones((90, 160), dtype=np.float32),
            usability_full=np.ones((360, 640), dtype=np.float32),
            robot_depth=None,
            robot_depth_full=None,
            gradient=grad,
        )
        for v in ("wrist", "left")
    }
    rois, rays_roi, vis_fn = HybridExecutor._build_verification_rois(
        verts, evs, {}, [T_nut], bore_radius=0.01275
    )

    sc_default = HybridExecutor._score_multiview_cad(verts, T_nut, evs, rois, rays_roi, vis_fn)
    sc_explicit = HybridExecutor._score_multiview_cad(
        verts,
        T_nut,
        evs,
        rois,
        rays_roi,
        vis_fn,
        side_weight=1.0,
        edge_weight=0.35,
    )
    assert abs(sc_default - sc_explicit) < 1e-12

    ed = float(edge_score(verts, T_nut, evs["wrist"]))
    sc_zero_edge = HybridExecutor._score_multiview_cad(
        verts,
        T_nut,
        evs,
        rois,
        rays_roi,
        vis_fn,
        side_weight=0.40,
        edge_weight=0.0,
    )
    sc_with_edge = HybridExecutor._score_multiview_cad(
        verts,
        T_nut,
        evs,
        rois,
        rays_roi,
        vis_fn,
        side_weight=0.40,
        edge_weight=0.15,
    )
    assert abs((sc_with_edge - sc_zero_edge) - (1.0 + 0.40) * 0.15 * ed) < 1e-9

    sc_wrist_only = HybridExecutor._score_multiview_cad(
        verts,
        T_nut,
        evs,
        rois,
        rays_roi,
        vis_fn,
        side_weight=0.0,
        edge_weight=0.15,
    )
    sc_side_full = HybridExecutor._score_multiview_cad(
        verts,
        T_nut,
        evs,
        rois,
        rays_roi,
        vis_fn,
        side_weight=1.0,
        edge_weight=0.15,
    )
    assert abs((sc_with_edge - sc_wrist_only) - 0.40 * (sc_side_full - sc_wrist_only)) < 1e-9


def test_pick_flat_nut_rejects_on_edge_posture_and_regrasp_retreats():
    """pick_flat_nut rejects on-edge nuts at entry and pregrasp, and open_gripper_for_regrasp retreats clear first."""
    from types import SimpleNamespace

    from brain.symskill.hybrid import MoveResult

    def _make_ex(provider):
        ex = object.__new__(HybridExecutor)
        ex.events = []
        ex.grasp_tracking = {}
        ex.grasp_evidence = {}
        ex._clear_held_class_prior = lambda: None
        ex._set_held_class_prior_for_part = lambda _p: None
        ex.capture_visible_table_reference = lambda _p: None
        ex.fixture_state = lambda _poses: (np.array([0.60, 0.0]), 0.0)
        ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
        ex.relative_fixture_covariance = lambda _p, _poses: np.zeros((6, 6))
        ex.hold_gripper = lambda *_a, **_kw: None
        ex._sim_time = lambda: 1.0
        ex._wait_for_observation_after = lambda _t: True
        ex.pinch_pos_world = lambda: np.array([0.60, -0.30, 0.03], dtype=np.float64)
        ex.current_tool_rotation = lambda: np.diag([1.0, -1.0, -1.0])
        ex.sim = SimpleNamespace(
            q=lambda: np.zeros(6),
            gripper=lambda: 0.99,
            hold=lambda *_a, **_kw: None,
            provider=provider,
        )
        return ex

    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.60, 0.0, -0.187]
    T_edge = np.eye(4)
    T_edge[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T_edge[:3, 3] = [0.60, -0.30, -0.17]

    # Case 1: Entry posture guard rejects standing nut immediately.
    ex_entry = _make_ex(None)
    ex_entry.scene_parts = lambda: {
        "fixture": ("fixture", T_fix, np.zeros((6, 6))),
        "nut": ("nut_m24", T_edge, np.zeros((6, 6))),
    }
    assert ex_entry.pick_flat_nut("nut", 0.0, part_class="nut_m24") is False
    assert ex_entry.events[-1]["failure"] == "nut_not_flat"

    # Case 2: Flickered flat at table height, then revealed on_edge once arm moves to high_pt.
    call_log = []

    class DummyProvider:
        def invalidate_table_cache(self):
            call_log.append("invalidate")

    T_flat = np.eye(4)
    T_flat[:3, 3] = [0.60, -0.30, -0.17]
    scene_seq = iter(
        [
            {"fixture": ("fixture", T_fix, np.zeros((6, 6))), "nut": ("nut_m24", T_flat, np.zeros((6, 6)))},
            {"fixture": ("fixture", T_fix, np.zeros((6, 6))), "nut": ("nut_m24", T_edge, np.zeros((6, 6)))},
        ]
    )
    ex_hi = _make_ex(DummyProvider())
    ex_hi.scene_parts = lambda: next(scene_seq)
    ex_hi.move_pinch_checked = lambda *_a, **_kw: MoveResult(True, 0.0, 0.0, "")
    assert ex_hi.pick_flat_nut("nut", 0.0, part_class="nut_m24") is False
    assert ex_hi.events[-1]["failure"] == "nut_on_edge_at_pregrasp"

    # Case 3: open_gripper_for_regrasp retreats above table_z + 0.16 before invalidating table cache.
    ex_ret = _make_ex(DummyProvider())
    ex_ret.move_pinch_checked = lambda p, *_a, **_kw: (
        call_log.append(("retreat_z", float(p[2]))) or MoveResult(True, 0.0, 0.0, "")
    )
    assert ex_ret.open_gripper_for_regrasp() is True
    assert call_log[0][0] == "retreat_z" and call_log[0][1] > 0.15
    assert call_log[1] == "invalidate"
    call_log.clear()
    assert ex_ret.open_gripper_for_regrasp(retreat_clear=False) is True
    assert call_log == ["invalidate"]


def test_hybrid_aperture_curve_matches_pad_cal():
    """Hybrid aperture helpers match _PAD_CAL[:, 0] (MuJoCo inner-pad gap) and invert cleanly."""
    from brain.symskill.hybrid import _G2F_CMD, _G2F_GAP, _PAD_CAL, g2f_cmd_for_gap

    assert np.allclose(_G2F_GAP, _PAD_CAL[:, 0], atol=1e-9)
    for cmd, gap in zip(_G2F_CMD, _G2F_GAP, strict=False):
        assert gap_for_g2f_cmd(float(cmd)) == pytest.approx(float(gap), abs=1e-9)
    for gap_m in (0.015, 0.024, 0.046, 0.054, 0.08):
        cmd = g2f_cmd_for_gap(gap_m)
        assert gap_for_g2f_cmd(cmd) == pytest.approx(gap_m, abs=1e-6)


def test_observe_held_part_fuses_orientation_and_preserves_world_translation():
    """observe_held_part fuses in-tool orientation via _fuse_se3_quotient without distorting world translation."""
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from brain.symskill.scene import Scene, SceneObject, TablePlane
    from brain.types import PoseSE3

    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex.grasp_tracking = {
        "n1": {
            "active": True,
            "samples": [],
            "stamp": (1.0, 0),
            "start_time": 0.0,
            "motion_start_time": 1.0,
            "attachment_rebased": False,
            "rel": np.eye(4),
        }
    }
    T_tool = np.eye(4)
    T_tool[:3, :3] = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    T_tool[:3, 3] = [0.55, 0.0, 0.25]

    # Simulated part still on table far from T_tool (0.23m below gripper).
    T_table_part = np.eye(4)
    T_table_part[:3, :3] = T_tool[:3, :3] @ Rotation.from_euler("y", 40.0, degrees=True).as_matrix()
    T_table_part[:3, 3] = [0.55, 0.0, 0.02]

    scene = Scene(
        (
            SceneObject(
                "n1", "nut_m30", PoseSE3.from_matrix(T_table_part), np.eye(6), {"nut_m30": 1.0}, {}, ()
            ),
        ),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))),
        {"left": 2.0, "right": 2.0, "wrist": 2.0},
    )
    ex.observed_scene_and_tool_pose = lambda: (scene, T_tool)
    ex._scene_stamp = lambda _s: (2.0, 1)
    ex._posterior_part_measurement = lambda _s, _p, _m, **_kw: (
        T_table_part.copy(),
        np.diag([0.002**2] * 3 + [math.radians(4.0) ** 2] * 3),
        {"support": "hand", "label": "held_net"},
    )
    ex.table_z_at = lambda _xy: 0.0
    ex.sim = SimpleNamespace(observation_time=lambda: 2.0)

    ex.update_grasp_tracking("n1")
    samp = ex.grasp_tracking["n1"]["samples"][-1]
    # Measured translation at table height must never be dragged up toward pre_closure_rel.
    np.testing.assert_allclose(samp["part_pose"][:3, 3], T_table_part[:3, 3], atol=1e-9)
    assert samp["ood_held_nut_ori"] is True


def test_unresolved_bolt_class_fails_cleanly_without_m24_fallback():
    """Unresolved bolt posteriors fail cleanly without falling back to bolt_m24x70."""
    from types import SimpleNamespace

    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex._bound_classes = {}
    ex._set_held_class_prior_for_part = lambda _p: None
    ex._clear_held_class_prior = lambda: None
    ex.capture_visible_table_reference = lambda _p: {"mid": "washer_m20", "pose": np.eye(4)}
    T_fix = np.eye(4)
    ex.scene_parts = lambda: {
        "fixture": ("fixture", T_fix, np.zeros((6, 6))),
        "obj1": ("washer_m20", np.eye(4), np.zeros((6, 6))),
    }
    ex.sim = SimpleNamespace(provider=None, scene=lambda: SimpleNamespace(objects=[]), gripper=lambda: 0.5)

    res = ex.pick_flat_bolt_head("obj1")
    assert res["ok"] is False
    assert "unresolved bolt class posterior" in res["failure"]


def test_hex_pocket_6_flat_chamfer_height_exact():
    """Exact 6-flat + 4mm chamfer check avoids diagonal corner false penetration on nut_m30/hex_m30."""
    from scipy.spatial.transform import Rotation

    from brain.symskill.hybrid import FIXTURE_SEATS_LOCAL, PARTS

    seat = FIXTURE_SEATS_LOCAL["hex_m30"]
    mid = "nut_m30"
    f_in = 0.5 * float(seat["flats_m"])
    f_mouth = f_in + 0.004
    N_HEX = np.array([[0.0, 1.0], [math.sqrt(3.0) / 2.0, 0.5], [-math.sqrt(3.0) / 2.0, 0.5]])
    Rz90 = Rotation.from_euler("z", math.pi / 2.0).as_matrix()

    # Exact nut_m30 hex prism at tilted=22 deg must produce positive req_z above floor_z + 0.5*thickness.
    r_circ = 0.5 * PARTS[mid]["across_flats"] / math.cos(math.pi / 6.0)
    ang = np.arange(6) * math.pi / 3.0
    hz = 0.5 * PARTS[mid]["thickness"]
    verts = np.vstack(
        [
            np.column_stack([r_circ * np.cos(ang), r_circ * np.sin(ang), np.full(6, -hz)]),
            np.column_stack([r_circ * np.cos(ang), r_circ * np.sin(ang), np.full(6, +hz)]),
        ]
    )
    R_t = Rotation.from_euler("X", math.radians(22.0)).as_matrix()
    pts_loc = verts @ (Rz90 @ R_t).T
    d_hex = np.max(np.abs(pts_loc[:, :2] @ N_HEX.T), axis=1)
    assert np.any(d_hex > f_in)
    frac = np.clip((d_hex[d_hex > f_in] - f_in) / (f_mouth - f_in), 0.0, 1.0)
    wall_z = (seat["top_z"] - 0.004) + 0.004 * frac
    req_z = float(np.max(wall_z - pts_loc[d_hex > f_in, 2]))
    assert req_z - (seat["floor_z"] + hz) > 0.004


def test_move_pinch_near_tolerance_stall_exits_promptly(monkeypatch):
    """A gripper stalled in (pos_tol, pos_tol + COMMANDED_PROGRESS_RESOLUTION_M] still exits promptly."""
    from brain.symskill import ur_ik

    class Sim:
        PERIOD = 0.05
        CLAMP = 0.08

        def __init__(self):
            self.t = 0.0

        def q(self):
            return np.zeros(6)

        def target(self):
            return np.zeros(6)

        def time(self):
            return self.t

        def done(self):
            return False

        def gripper(self):
            return 0.36

        def _admissible_step(self, dq):
            return dq

        def _send(self, _delta, _g):
            self.t += self.PERIOD

    T_cur = ur_ik.fk_tcp(np.zeros(6))
    h = object.__new__(HybridExecutor)
    h.sim = Sim()
    h.budget_s = 30.0
    h.t0 = 0.0
    h.events = []
    h.motion_observer = None
    h.tcp_target_for_pinch = lambda p_w, R_t: np.vstack(
        [
            np.column_stack([R_t @ rz(-math.pi / 2.0), p_w]),
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    R_cur = T_cur[:3, :3] @ rz(math.pi / 2.0)
    p_tgt = T_cur[:3, 3] + np.array([0.0029, 0.0, 0.0])  # inside dead-zone: > 0.0018, <= 0.0038
    monkeypatch.setattr(ur_ik, "ik_tcp_all", lambda _T: [])

    out = h.move_pinch(p_tgt, R_cur, 0.36, pos_tol=0.0018, ori_tol=0.05, max_lin=0.10, max_ang=2.0)
    assert not out.ok
    assert out.reason == "progress stall"
    assert h.sim.time() < 1.5


def test_seat_nut_pocket_press_in_lifts_open_before_closing_and_reopens_on_fail():
    """Press-in retry must retreat vertically/above pocket with open jaws before closing and always reopen."""
    from types import SimpleNamespace

    h = object.__new__(HybridExecutor)
    h.events = []
    h.grasp_yaw = 0.0
    h.grasp_tracking = {"n1": {"active": True, "rel": np.eye(4)}}
    h.grasp_evidence = {"n1": {"verified": True, "rel": np.eye(4)}}
    h.verified_seats = {}
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.40, 0.0, 0.0]
    h.scene_parts = lambda: {
        "fixture": ("fixture", T_fix.copy(), np.zeros((6, 6))),
        "n1": ("nut_m24", np.eye(4), np.zeros((6, 6))),
    }
    h.fixture_state = lambda _p: (np.array([0.40, 0.0]), 0.0)
    h.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    h.relative_fixture_covariance = lambda *_a, **_kw: np.zeros((6, 6))
    h.tracked_part_pose_world = lambda _p: np.eye(4)
    h.part_pose_world = lambda T: T
    h.current_tool_rotation = lambda: R_down_with_yaw(0.0)
    h.pinch_pos_world = lambda: np.array([0.45, -0.06, 0.12])
    h.grasp_part_offset_world = lambda *_a, **_kw: np.zeros(3)
    h.seat_pinch_target = lambda _p, sp, dz, _R, full_3d=False: np.asarray(sp) + np.array([0.0, 0.0, dz])
    h.seat_release_motion = lambda *_a, **_kw: {
        "yaw": 0.0,
        "R": R_down_with_yaw(0.0),
        "z_above": 0.012,
        "high": np.array([0.47735, -0.0825, 0.265]),
        "descent": np.array([0.47735, -0.0825, 0.127]),
        "chance": {"probability": 0.0},
    }
    h.sim = SimpleNamespace(gripper=lambda: 0.30, time=lambda: 1.0, done=lambda: False)
    h._sim_time = lambda: 1.0
    h._wait_for_observation_after = lambda _t: True
    h._clear_held_class_prior = lambda: None

    grip_trace = []
    h.hold_gripper = lambda g, _s=0.1, **_kw: grip_trace.append(("hold", float(g)))

    def fake_move_or_ik(p, R, grip, *_a, **_kw):
        grip_trace.append(("or_ik", float(grip), float(p[2])))
        return MoveResult(True, 0.0, 0.0)

    def fake_move_checked(p, R, grip, *_a, **_kw):
        grip_trace.append(("checked", float(grip), float(p[2])))
        # Fail press-in descent (p_press_lo after verify) to verify finally reopens jaws cleanly
        if verify_calls[0] >= 1 and float(grip) < 0.5:
            post_verify_closed = [
                x for x in grip_trace[post_verify_idx[0] :] if x[0] == "checked" and x[1] < 0.5
            ]
            if len(post_verify_closed) == 2:
                return MoveResult(False, 0.02, 0.0, "progress stall")
        return MoveResult(True, 0.0, 0.0)

    h._move_pinch_or_ik = fake_move_or_ik
    h.move_pinch_checked = fake_move_checked
    verify_calls = [0]
    post_verify_idx = [0]

    def fake_verify(_part, _mid, _seat):
        verify_calls[0] += 1
        post_verify_idx[0] = len(grip_trace)
        return False, {
            "observed_directly": True,
            "best_T": np.eye(4),
            "best_tag": "tilt_22",
            "centre_error": 0.002,
        }

    h.verify_nut_seated_with_wrist = fake_verify
    assert h.seat_nut_pocket("n1", "hex_m24", part_class="nut_m24") is False
    assert verify_calls[0] == 1  # p_press_lo failed so re-verify skipped
    # Verify open-jaw clear lift & above-seat move occurred BEFORE closed hold_gripper(close_press)
    or_ik_moves = [x for x in grip_trace if x[0] == "or_ik"]
    assert len(or_ik_moves) == 2
    assert all(x[1] == 1.0 and x[2] >= 0.275 for x in or_ik_moves)
    assert grip_trace[-1] == ("hold", 1.0)


def test_stand_bolt_in_tray_stage_regrasp_respects_other_part_clearance(monkeypatch):
    """stage_regrasp avoids tabletop locations within 0.14m of other perceived parts."""
    from types import SimpleNamespace

    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex.grasp_evidence = {"b1": {"verified": True, "rel": np.eye(4)}}
    ex.grasp_tracking = {"b1": {"active": True, "rel": np.eye(4), "samples": []}}
    ex._bound_classes = {"b1": "bolt_m16x50"}
    ex._set_held_class_prior_for_part = lambda _p: None
    ex._clear_held_class_prior = lambda: None
    ex._sim_time = lambda: 1.0
    ex.out_of_time = lambda: False

    # Place fixture at [0.56, 0.00], b1 near [0.58, -0.35], and an obstacle bolt right at [0.58, -0.28]
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.56, 0.0, 0.0]
    T_other = np.eye(4)
    T_other[:3, 3] = [0.58, -0.28, 0.015]
    T_b1 = np.eye(4)
    T_b1[:3, 3] = [0.58, -0.36, 0.22]
    poses = {
        "fixture": ("fixture", T_fix, np.zeros((6, 6))),
        "b1": ("bolt_m16x50", T_b1, np.zeros((6, 6))),
        "b2": ("bolt_m24x70", T_other, np.zeros((6, 6))),
    }
    ex.scene_parts = lambda: poses
    ex._resolve_bolt_class_posterior = lambda _p, _ps: ("bolt_m16x50", 0.99)
    ex.fixture_state = lambda _p: (np.array([0.56, 0.0]), 0.0)
    ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    ex.table_z_at = lambda _xy: 0.0
    ex.relative_fixture_covariance = lambda *_a, **_kw: np.zeros((6, 6))
    ex.bolt_pose_world_and_covariance = lambda _p: (T_b1, np.zeros((6, 6)))
    ex.bolt_axis_world = lambda _p: np.array([1.0, 0.0, 0.0])
    ex._standing_bolt_target = lambda _p, _d, _xy=None: (
        np.array([0.4865, 0.0, 0.05]),
        R_down_with_yaw(0.0),
        np.array([0.4865, 0.0, 0.04]),
        np.eye(4),
    )
    ex._upright_pad_yaw_delta = lambda _R, _fy: 0.0
    ex.current_tool_rotation = lambda: R_down_with_yaw(
        0.0
    )  # horizontal tool +Z after aligning x -> -z => dot=0 < 0.25
    ex.pinch_pos_world = lambda: np.array([0.58, -0.36, 0.22])
    ex.tcp_target_for_pinch = lambda p, R: np.vstack([np.column_stack([R, p]), [0, 0, 0, 1]])
    ex.open_gripper_for_regrasp = lambda **_kw: True
    ex._wait_for_observation_after = lambda _t: True
    ex._associate_bolt_track = lambda *_a, **_kw: "b1"
    ex.sim = SimpleNamespace(q=lambda: np.zeros(6), gripper=lambda: 0.16, done=lambda: False)

    pick_calls = [0]

    def fake_pick(part, **_kw):
        pick_calls[0] += 1
        if pick_calls[0] == 1:
            return {"part": "b1", "ok": True, "close_cmd": 0.16}
        # Stop cleanly on second pick after recording out["stage_regrasp"]
        return {"part": "b1", "ok": False, "failure": "stop_after_stage"}

    ex.pick_flat_bolt_head = fake_pick
    ex.move_pinch_checked = lambda *_a, **_kw: MoveResult(True, 0.0, 0.0)

    from brain.symskill import bolt_skills, ur_ik

    monkeypatch.setattr(ur_ik, "ik_tcp_all", lambda T: [np.r_[np.asarray(T)[:3, 3], 0.0, 0.0, 0.0]])
    monkeypatch.setattr(ur_ik, "nearest_branch", lambda sols, _q: sols)
    monkeypatch.setattr(
        bolt_skills,
        "chance_tool_clearance",
        lambda *_a, **_kw: {"feasible": True, "probability": 0.0, "clearance": 0.2},
    )
    monkeypatch.setattr(
        bolt_skills,
        "chance_swept_fixture_clearance",
        lambda *_a, **_kw: {"feasible": True, "probability": 0.0, "clearance": 0.2},
    )
    monkeypatch.setattr("brain.symskill.sim_interface.robot_limits_ok", lambda _q: True)
    monkeypatch.setattr(
        bolt_skills,
        "mujoco_fixture_robot_penetration",
        lambda q, fpose, g, **_kw: (
            (-0.02, []) if float(q[0]) < 0.50 and abs(float(q[1])) < 0.08 else (0.0, [])
        ),
    )

    out = ex.stand_bolt_in_tray("b1")
    assert "stage_regrasp" in out
    stage_xy = np.asarray(out["stage_regrasp"]["xy"], dtype=np.float64)
    assert float(np.linalg.norm(stage_xy - T_other[:2, 3])) >= 0.14


def test_nearest_branch_stays_within_2pi_joint_limits():
    """nearest_branch must wrap 2pi-equivalents back inside +-2pi so joints never rail at -2pi."""
    from brain.symskill import ur_ik

    q_ref = np.array([-3.0, -1.5, -2.0, -6.20, 1.5, 0.5], dtype=np.float64)
    q_raw = np.array(
        [-3.0, -1.5, -2.0, -0.30, 1.5, 0.5], dtype=np.float64
    )  # unwrap near -6.20 would be -6.58 < -2pi
    sols = ur_ik.nearest_branch([q_raw], q_ref)
    assert len(sols) == 1
    assert np.all(np.abs(sols[0]) <= 2.0 * math.pi - 0.14)
    np.testing.assert_allclose(ur_ik.fk_tcp(sols[0]), ur_ik.fk_tcp(q_raw), atol=1e-9)


def test_move_to_q_checked_accepts_tcp_tolerance_under_pd_droop(monkeypatch):
    """move_to_q_checked succeeds when TCP is within (pos_tol, ori_tol) despite wrist PD droop."""
    from types import SimpleNamespace

    ex = object.__new__(HybridExecutor)
    ex.events = []
    ex.motion_observer = None
    ex.grasp_tracking = {}
    ex.grasp_evidence = {}
    q_goal = np.array([-2.9, -1.3, -2.0, -1.4, 1.5, 0.6], dtype=np.float64)
    # Wrist_3 droop of 0.03 rad (> q_tol=0.012) leaves TCP pos_err=0 and ori_err=0.03 < 0.08.
    q_droop = q_goal.copy()
    q_droop[5] -= 0.03
    T_fix = np.eye(4)
    T_fix[:3, 3] = [0.56, 0.0, 0.0]
    ex.scene_parts = lambda: {"fixture": ("fixture", T_fix, np.zeros((6, 6)))}
    ex.fixture_state = lambda _p: (np.array([0.56, 0.0]), 0.0)
    ex.table_plane_world = lambda: (np.array([0.0, 0.0, 1.0]), 0.0)
    ex.pinch_pos_world = lambda: np.array([0.5, -0.2, 0.25])
    ex.current_tool_rotation = lambda: R_down_with_yaw(0.0)
    ex.out_of_time = lambda: False
    ex._joint_path_chance_clearance = lambda *_a, **_kw: {
        "feasible": True,
        "reason": "ok",
        "clearance": 0.1,
        "probability": 0.0,
        "eps": 0.001,
    }
    monkeypatch.setattr(hybrid, "mujoco_fixture_robot_penetration", lambda *_a, **_kw: (0.0, []))
    ex.sim = SimpleNamespace(q=q_droop.copy, PERIOD=0.05, CLAMP=0.05, time=lambda: 0.0)

    res = ex.move_to_q_checked(q_goal, 0.4, q_tol=0.012, pos_tol=0.008, ori_tol=0.08)
    assert res.ok


def test_refresh_goal_binding_pins_occluded_held_part():
    """An active held binding must stay pinned even when the held part is occluded from scene.objects."""
    from types import SimpleNamespace

    from brain.symskill.goal_binding import GoalBinding, GoalSpecification
    from brain.symskill.scene import Scene, TablePlane

    hse = object.__new__(HybridSymbolicExecutor)
    hse.goal_specifications = (GoalSpecification(target_class="nut_m30", seat="hex_m30", pose="seated"),)
    hse._expanded_goal_specs = list(hse.goal_specifications)
    hse._expanded_from_all = [False]
    hse._established_goal_targets = {0: ("nut_m30", "hex_m30")}
    hse.binding_history = []
    hse.bindings = [
        GoalBinding(
            goal_index=0,
            target_class="nut_m30",
            seat="hex_m30",
            object_id="p_held",
            posterior=0.99,
            class_probability=0.99,
            existence=0.99,
            expected_cost=10.0,
            assignment_confidence=0.99,
            alternatives=(),
        )
    ]
    hse.goal_seats = {"p_held": "hex_m30"}
    hse._bound_classes = {"p_held": "nut_m30"}
    hse._seat_state = lambda _oid, _s: False
    hse._holding_state = lambda oid: oid == "p_held"
    hse.driver = SimpleNamespace(_bound_classes={"p_held": "nut_m30"})
    empty_scene = Scene(
        objects=(),
        table=TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))),
        timestamps={},
        cross_covariance={},
    )
    hse.sim = SimpleNamespace(scene=lambda: empty_scene, time=lambda: 10.0)

    hse._refresh_goal_binding()
    assert hse.bindings[0].object_id == "p_held"
    assert hse.goal_seats == {"p_held": "hex_m30"}
