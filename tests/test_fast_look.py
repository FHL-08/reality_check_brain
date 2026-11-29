"""BRAIN_FAST_LOOK_ON_ARRIVAL: the pick's wrist look moves onto the arrival tick only when the wrist really arrived."""

from types import SimpleNamespace

import numpy as np
import pytest

from policy import symskill_runtime as sr

R_DOWN = np.diag([1.0, -1.0, -1.0])
REF = np.array([0.60, -0.20, 0.015])
PRE = np.array([0.60, -0.20, 0.21])  # pre-approach target of a part with no keypoint id


@pytest.mark.parametrize(
    "switch, cmd_err, meas_err, sub_steps, looks",
    [
        ("1", 0.010, 0.010, 10, [("SERVO", 1)]),  # arrived, commanded and measured: look now
        ("0", 0.010, 0.010, 10, []),  # switch off: legacy
        ("1", 0.080, 0.080, 56, []),  # PRE_APPROACH timeout, wrist 80 mm off: legacy
        ("1", 0.010, 0.040, 10, []),  # command arrived, measured wrist still lagging: legacy
    ],
)
def test_look_on_arrival_needs_switch_and_a_measured_arrival(monkeypatch, switch, cmd_err, meas_err, sub_steps, looks):
    exe = object.__new__(sr.SymSkillEpisodeExecutor)
    op = SimpleNamespace(schema=SimpleNamespace(name="PickFlatNutC6", skill_key="k", ref_var="p"), binding_dict={})
    skill = SimpleNamespace(tcp_z=0.264, gripper_approach=1.0, pos_attractor=np.zeros(3), allow_fixture=False, allow_table=False)
    exe.plan, exe.op_idx, exe.library = [op], 0, SimpleNamespace(skills={"k": skill})
    exe.idle_settle_ticks, exe.thin_hold_grip, exe.holding, exe.open_table_spot = 0, 0.0, None, None
    exe.goal_stages, exe.goal_stage_idx, exe.parts = [], 0, {}
    exe.q_target = np.zeros(6)  # commanded joints; the observation below carries the measured ones
    exe.subphase, exe.sub_steps = "PRE_APPROACH", sub_steps
    exe._compute_ref_frame_and_goal_R = lambda op: (REF, R_DOWN, R_DOWN, np.zeros(3), 0.0)
    seen = []
    exe.step = lambda obs, safety: seen.append((exe.subphase, exe.sub_steps)) or "looked"
    monkeypatch.setattr(sr, "set_speed_caps", lambda fast: None)
    monkeypatch.setattr(
        sr, "ur12e_fk_world", lambda q, tcp_z: (PRE + np.array([cmd_err if q[0] == 0.0 else meas_err, 0.0, 0.0]), R_DOWN, None)
    )
    monkeypatch.setenv("BRAIN_FAST_LOOK_ON_ARRIVAL", switch)
    try:
        sr.SymSkillEpisodeExecutor.step(exe, {"proprio": {"joint_pos": np.ones(6)}, "images": {}}, None)
    except Exception:  # the legacy path runs on into control code this stub does not carry
        pass
    assert seen == looks
    assert exe.subphase == "SERVO"
    assert exe.sub_steps == (1 if looks else 0)
