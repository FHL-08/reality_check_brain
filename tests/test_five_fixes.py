from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from policy import kinematics_safety as ks
from policy import local_vlm, perception, symskill_runtime as sr
from tests.test_vlm_authority import _analysis, _fake_generate, _reply, _step


def test_verifier_rejects_reversed_bore_order_and_keeps_valid_plan(monkeypatch: Any) -> None:
    analysis = _analysis(["bolt_m16x50", "bolt_m30x100"], ["bore_m16", "bore_m30"])
    reasoner = local_vlm.LocalVLMReasoner()
    good = _reply(
        [
            _step(mark=2, kind="bolt", target="bore", seat="B30", size="large", clause=1),
            _step(mark=1, kind="bolt", target="bore", seat="B16", size="small", clause=2),
        ],
        ["Insert the largest bolt into B30.", "Insert the smallest bolt into B16."],
    )
    reversed_bad = _reply(
        [
            _step(mark=1, kind="bolt", target="bore", seat="B16", size="small", clause=1),
            _step(mark=2, kind="bolt", target="bore", seat="B30", size="large", clause=2),
        ],
        ["Insert the smallest bolt into B16.", "Insert the largest bolt into B30."],
    )
    _fake_generate(monkeypatch, reasoner, [good, reversed_bad], verify="1", repair_rounds="0")

    steps = reasoner._query_neural_vlm(
        {"right": None},
        {"right": None},
        analysis,
        "First insert the largest bolt into the largest bore, then insert the smallest bolt into the smallest bore.",
    )
    assert steps is not None
    assert [s["goal_seat"] for s in steps] == ["B30", "B16"]


def test_verifier_rejects_dropping_standing_pose_and_keeps_valid_plan(monkeypatch: Any) -> None:
    analysis = _analysis(["bolt_m24x70"], ["tray"])
    reasoner = local_vlm.LocalVLMReasoner()
    good = _reply(
        [_step(mark=1, kind="bolt", target="tray", seat="T", size="any", pose="standing")],
        ["Stand the bolt upright on its head in the tray."],
    )
    bad_default = _reply(
        [_step(mark=1, kind="bolt", target="tray", seat="T", size="any", pose="default")],
        ["Place the bolt in the tray."],
    )
    _fake_generate(monkeypatch, reasoner, [good, bad_default], verify="1", repair_rounds="0")

    steps = reasoner._query_neural_vlm(
        {"right": None},
        {"right": None},
        analysis,
        "Stand the bolt upright on its head in the tray.",
    )
    assert steps is not None
    assert steps[0]["goal_pose"] == "standing"


def test_problems_suggest_missing_evidence_distinguishes_order_vs_missing_part() -> None:
    assert local_vlm._problems_suggest_missing_evidence(
        ["Step 1: mark [9] does not exist (valid marks: 1, 2)."]
    ) is True
    assert local_vlm._problems_suggest_missing_evidence(
        ["Sub-instruction 2 has no step."]
    ) is True
    assert local_vlm._problems_suggest_missing_evidence(
        ["Missing step: goal images clearly show nut_m30 in H30."]
    ) is False
    assert local_vlm._problems_suggest_missing_evidence(
        ["Step 1: instruction asks to stand the bolt upright on its head in the tray; set goal_pose='standing'."]
    ) is False
    assert local_vlm._problems_suggest_missing_evidence(
        ["Order mismatch: instruction asks for [B30, B16] in that order, but your clauses plan [B16, B30]."]
    ) is False


def test_ordered_astar_stops_at_blocked_stage1_instead_of_emitting_stage2() -> None:
    op_a = sr.GroundedOp(
        schema=SimpleNamespace(name="DoStage1"),
        binding=(("?x", "p1"),),
        pre=frozenset({("Ready", "p1")}),
        add=frozenset({("Done", "p1")}),
        delete=frozenset(),
    )
    op_b = sr.GroundedOp(
        schema=SimpleNamespace(name="DoStage2"),
        binding=(("?x", "p2"),),
        pre=frozenset({("Ready", "p2")}),
        add=frozenset({("Done", "p2")}),
        delete=frozenset(),
    )
    # Stage 1 is blocked (Ready(p1) absent), stage 2 is executable (Ready(p2) present) -> MUST emit []!
    init_blocked = frozenset({("Ready", "p2")})
    stages = [frozenset({("Done", "p1")}), frozenset({("Done", "p2")})]
    assert sr.plan_ordered_stages(init_blocked, stages, [op_a, op_b]) == []

    # Stage 1 already satisfied -> MUST advance and emit stage 2 cleanly!
    init_sat1 = frozenset({("Done", "p1"), ("Ready", "p2")})
    plan_sat1 = sr.plan_ordered_stages(init_sat1, stages, [op_a, op_b])
    assert [op.schema.name for op in plan_sat1] == ["DoStage2"]


def test_post_plan_audit_zero_op_recovery_does_not_raise_index_error(monkeypatch: Any) -> None:
    exe = object.__new__(sr.SymSkillEpisodeExecutor)
    exe.fixture_pose = (*ks.FIXTURE_NOMINAL_XY, ks.FIXTURE_NOMINAL_YAW)
    exe.parts = {
        "part_1": sr.PartBelief(
            obj_id="part_1",
            mark_id=1,
            kind="bolt",
            pos=np.array([0.65, -0.25, 0.015]),
            posture="flat",
            est_size_mm=60.0,
            rejected=True,
        )
    }
    exe.seats = {
        "bore_m16": sr.SeatBelief(
            obj_id="bore_m16",
            seat_id="bore_m16",
            kind="bore",
            pos=ks.seat_world_pos(*exe.fixture_pose, "bore_m16"),
            expected_size_mm=60.0,
            occupied_by="part_1",
        )
    }
    exe.goal_stages = [frozenset({("FlushInSeat", "part_1", "bore_m16")})]
    exe.goal_stage_idx = 1
    exe.plan = []
    exe.op_idx = 0
    exe.idle_settle_ticks = 7
    exe.kp_est = None
    exe.holding = None
    exe.thin_hold_grip = 0.0
    exe.resample_offset = np.zeros(3)
    exe.q_target = ks.HOME_Q.copy()

    monkeypatch.setattr(sr, "decode_rgb", lambda img: img)
    monkeypatch.setattr(sr, "verify_seat_occupied_visual", lambda *a, **kw: False)
    monkeypatch.setattr(
        exe,
        "_relocalize_part_from_cameras",
        lambda *a, **kw: SimpleNamespace(pos_world=np.array([0.66, -0.24, 0.015])),
    )
    monkeypatch.setattr(exe, "_replan_from_current_stage", lambda: setattr(exe, "plan", []))

    blank = np.zeros((ks.CAM_H, ks.CAM_W, 3), dtype=np.uint8)
    obs = {
        "proprio": {"joint_pos": ks.HOME_Q.tolist(), "gripper": 1.0},
        "images": {"right": blank},
        "goal": {"right": blank},
    }
    act = exe.step(obs, safety=None)
    assert act["type"] == "joint_delta"
    assert act["values"] == [0.0] * 6
    assert exe.seats["bore_m16"].occupied_by == "part_1"


def test_batch_pixels_to_plane_z_matches_scalar_and_is_fast() -> None:
    q = ks.HOME_Q.copy()
    p_cam, R_cam, fovy = ks.cam_pose_and_fovy("wrist", q=q)
    rng = np.random.default_rng(42)
    us = rng.uniform(20.0, ks.CAM_W - 20.0, size=600)
    vs = rng.uniform(20.0, 280.0, size=600)
    z_plane = 0.015

    scalar = []
    for u, v in zip(us, vs):
        o, r = ks.cam_ray_world("wrist", float(u), float(v), q=q)
        pt = ks.intersect_plane_z(o, r, z_plane)
        if pt is not None:
            scalar.append(pt)
    scalar_arr = np.asarray(scalar, dtype=np.float64)

    t0 = time.perf_counter()
    batch_arr = ks.batch_pixels_to_plane_z(us, vs, p_cam, R_cam, fovy, z_plane)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert batch_arr.shape == scalar_arr.shape
    assert np.allclose(batch_arr, scalar_arr, atol=1e-13, rtol=1e-13)
    assert dt_ms < 5.0


def test_nearest_press_yaw_avoids_180_degree_flip() -> None:
    for head_pos, side_yaw, exp_yaw in (
        (True, -math.pi / 2.0, 0.0),
        (True, math.pi / 2.0, math.pi),
        (False, -math.pi / 2.0, math.pi),
        (False, math.pi / 2.0, 0.0),
    ):
        R_ins = ks.R_side_bolt_insert(head_was_pos_y=head_pos, approach_yaw=side_yaw)
        y = sr._nearest_press_yaw(R_ins)
        assert abs(y - exp_yaw) < 1e-9
        ang = math.degrees(float(np.linalg.norm(ks.log_so3(R_ins.T @ ks.R_down_with_yaw(y)))))
        assert abs(ang - 90.0) < 1e-3
