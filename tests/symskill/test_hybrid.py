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
    nut_seat_geometry_ok,
    part_occupies_seat_geometry,
    convex_polygons_overlap,
    gap_for_g2f_cmd,
    rz,
    seat_tool_yaw_for_measured_nut,
    HybridExecutor,
    HybridSymbolicExecutor,
    MoveResult,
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


def _local_seated_T(xy_offset=0.0, z_offset=0.0, yaw_offset=0.0, tilt_y=0.0):
    T = np.eye(4)
    Ry = np.array([[math.cos(tilt_y), 0.0, math.sin(tilt_y)], [0.0, 1.0, 0.0],
                   [-math.sin(tilt_y), 0.0, math.cos(tilt_y)]])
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
    T_far = _local_seated_T(xy_offset=0.070)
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
    h.yaw_total_cost = lambda center, yaw, fx, fyaw: (0.0, 0.0, 1.0)
    calls = []

    def fake_move(p_world, *args, **kwargs):
        calls.append(float(np.asarray(p_world)[2]))
        return MoveResult(False, 0.231, 0.0, "timeout")

    h.move_pinch_checked = fake_move
    r = h.pick_flat_bolt_head("short_bolt")
    assert r["ok"] is False
    assert len(calls) == 1  # high waypoint failed: the low approach was never started


def test_topple_high_approach_failure_never_descends_or_pushes():
    h = object.__new__(HybridExecutor)
    h.events = []
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # nut axis horizontal
    T[:3, 3] = [0.65, -0.30, 0.027]
    Tf = np.eye(4)
    Tf[:3, 3] = [-10.0, 0.0, 0.0]
    h.scene_parts = lambda: {"nut": ("nut_m36", T, None), "fixture": ("fixture", Tf, None)}
    h.yaw_total_cost = lambda center, yaw, fx, fyaw: (0.0, 0.0, 1.0)
    calls = []

    def fake_move(p_world, *args, **kwargs):
        calls.append(float(np.asarray(p_world)[2]))
        return MoveResult(False, 0.231, 0.0, "timeout")

    h.move_pinch_checked = fake_move
    assert h.topple_edge_nut("nut") is False
    assert len(calls) == 1  # no descent, push or retreat continuation after the high approach failed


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
    assert abs((seat_tool_yaw_for_measured_nut(opposite, 0.4, base) - yaw + math.pi) % (2 * math.pi) - math.pi) < 1e-9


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
        p, R, p, R, np.array([0.0, 0.0]), 0.0, 0.048,
        part_class="nut_m36", part_rel=part_rel)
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
        p, R_down_with_yaw(0.025), p, R_down_with_yaw(1.825), np.zeros(2), 0.0, 0.08)
    assert sparse_catch < 0.0


def test_tray_wall_is_fixture_collision_geometry():
    p = np.array([-0.1225, 0.0, 0.015])
    R = R_down_with_yaw(math.pi / 2)
    clearance, _witness = swept_fixture_clearance(p, R, p, R, np.zeros(2), 0.0, 0.08)
    assert clearance < 0.0


def test_holding_requires_observable_stall_not_private_contact():
    from types import SimpleNamespace

    ex = object.__new__(HybridSymbolicExecutor)
    T = np.eye(4)
    T[:3, 3] = [0.6, 0.0, 0.0155]
    ex.driver = SimpleNamespace(scene_parts=lambda: {"nut": ("nut_m36", T, None)},
                                _world_pos=lambda x: x[:3, 3],
                                pinch_pos_world=lambda: np.array([0.6, 0.0, 0.035]),
                                current_tool_rotation=lambda: np.eye(3))
    from brain.symskill.hybrid import g2f_cmd_for_gap
    close = g2f_cmd_for_gap(0.048)
    ex.sim = SimpleNamespace(gripper=lambda: close, g_cmd=close,
                             env=SimpleNamespace(_contact_parts=lambda: {"nut"}))
    assert not ex._holding_state("nut")


def test_ordered_planner_large_nut_first_and_order_fact_required():
    from brain.symskill.planner import ground, plan

    ex = object.__new__(HybridSymbolicExecutor)
    ex.ordered = True
    ex.goal_seats = {"large_nut": "hex_m36", "small_nut": "hex_m24"}
    ex.operators = make_operators()
    atoms = frozenset({
        ("GripperOpen", ()),
        ("AtTable", ("large_nut",)), ("AtTable", ("small_nut",)),
        ("Posture", ("large_nut", "on_edge")), ("Posture", ("small_nut", "flat")),
        ("SeatEmpty", ("hex_m36",)), ("SeatEmpty", ("hex_m24",)),
        ("FitsSeat", ("large_nut", "hex_m36")), ("FitsSeat", ("small_nut", "hex_m24")),
        ("OrderReady", ("large_nut",)),
    })
    objects = {"large_nut": "nut_m36", "small_nut": "nut_m24", "hex_m36": "hex_m36", "hex_m24": "hex_m24"}
    actions = ex.ordered_actions(ground(ex.operators, objects))
    goal = frozenset({("GripperOpen", ()), ("InSeat", ("large_nut", "hex_m36")),
                      ("InSeat", ("small_nut", "hex_m24"))})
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
    from brain.symskill import cell
    import symskill_hybrid_eval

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
    h.scene_parts = lambda: {"fixture": ("fixture", np.eye(4), None)}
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
    thin_crosser = np.array([[-2.0, -0.05], [2.0, -0.05], [2.0, 0.05], [-2.0, 0.05]])
    assert convex_polygons_overlap(thin_crosser, pocket)
    disjoint = thin_crosser + np.array([0.0, 2.0])
    assert not convex_polygons_overlap(disjoint, pocket)
