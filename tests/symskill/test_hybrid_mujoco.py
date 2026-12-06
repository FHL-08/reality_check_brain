"""Focused MuJoCo regression proof for the hybrid vertical slice."""

import os

import pytest

os.environ["RC_SAFETY_STOP"] = "enforce"


@pytest.mark.slow
def test_b3_two_nuts_to_pockets_seed_1000_hybrid_passes_without_stop():
    import sys

    sys.path.insert(0, "scripts")
    from symskill_hybrid_eval import run_hybrid

    r = run_hybrid("out/symskill_evals/evals/tasks/packs/tier_b/b3_two_nuts_to_pockets.json", 1000)
    assert r["success"] is True
    assert r["symbolic_success"] is True
    assert r["protective_stop"] is None
    assert [a["result"] for a in r["actions"]] == ["done"] * 4


@pytest.mark.slow
def test_jm07_pick10_style_bolt_approach_never_descends_into_table():
    import sys

    sys.path.insert(0, "scripts")
    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.hybrid import HybridExecutor
    from brain.symskill.sim_interface import EngineAdapter

    spec = "out/symskill_evals/evals/tasks/packs/tier_d2/jm_07_short_bolt_stand_tray.json"
    env = TabletopEnv(cell.load_task_spec(spec))
    env.render = False
    env.reset(1001, {"profile": "public"})
    sim = EngineAdapter(env)
    try:
        r = HybridExecutor(sim).pick_flat_bolt_head("short_bolt")
        assert r["ok"] is True
        assert r["bolt_displacement"] > 0.025
        assert r["min_pinch_z"] > 0.010  # low enough to grasp the 24 mm head, still above the tabletop
        assert r["low_xy_travel"] < 0.012  # high corridor first: no long lateral drag near the table
        assert sim.stop is None
    finally:
        env.close()


@pytest.mark.slow
def test_w50_both_settled_lip_jam_poses_regrasp_and_seat_without_stop():
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.hybrid import FIXTURE_SEATS_LOCAL, PARTS, HybridSymbolicExecutor, rz
    from brain.symskill.sim_interface import EngineAdapter

    spec = "out/symskill_evals/evals/tasks/packs/tier_w11/w_50_near_robot_nut_pocket.json"
    part, seat = "large_nut", "hex_m36"
    for sign in (1, -1):
        env = TabletopEnv(cell.load_task_spec(spec))
        env.render = False
        env.reset(1002, {"profile": "public"})
        sim = EngineAdapter(env)
        try:
            ex = HybridSymbolicExecutor(sim, {part: seat}, ordered=env.task.ordered)
            poses = ex.driver.scene_parts()
            fx, yaw = ex.driver.fixture_state(poses)
            pocket = FIXTURE_SEATS_LOCAL[seat]
            rest = pocket["floor_z"] + PARTS["nut_m36"]["thickness"] / 2.0
            local = np.r_[np.asarray(pocket["xy"]) + [0.000179, 0.0], rest + 0.009362]
            pos = rz(yaw) @ local + np.r_[fx, 0.0]
            R = Rotation.from_euler("zy", [90 + sign * 11.9869, 0.8865], degrees=True)
            quat = Rotation.from_matrix(rz(yaw) @ R.as_matrix()).as_quat(scalar_first=True)
            env._set_part(env.data, part, pos, quat)
            mujoco.mj_forward(env.model, env.data)
            ex.driver.hold_gripper(1.0, 0.50)
            out = ex.run()
            if out["success"] and not sim.done():
                ex.driver.hold_gripper(1.0, 1.0)
            assert out["success"] is True
            assert sim.success is True
            assert sim.stop is None
        finally:
            env.close()


@pytest.mark.slow
def test_jm07_standing_bolt_slice_lifts_reorients_releases_and_stands():
    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.hybrid import HybridExecutor
    from brain.symskill.sim_interface import EngineAdapter

    spec = "out/symskill_evals/evals/tasks/packs/tier_d2/jm_07_short_bolt_stand_tray.json"
    env = TabletopEnv(cell.load_task_spec(spec))
    env.render = False
    env.reset(1000, {"profile": "public"})
    sim = EngineAdapter(env)
    try:
        out = HybridExecutor(sim).stand_bolt_in_tray("short_bolt")
        assert out["ok"] is True
        assert out["co_motion_verified"] is True
        assert out["reorientation"]["measured_vertical"] is True
        assert sim.success is True
        assert out["settle_hold_s"] >= 2.0
        assert out["settled_tilt_deg"] <= 10.0
        assert sim.stop is None
    finally:
        env.close()


@pytest.mark.slow
def test_fixture_robot_penetration_detects_gripper_link_witness():
    import numpy as np

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.schema import JointDelta
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.hybrid import mujoco_fixture_robot_penetration

    spec = "out/symskill_evals/evals/tasks/packs/tier_v2/hv_09_bolt_m30_stand_tray.json"
    env = TabletopEnv(cell.load_task_spec(spec))
    env.render = False
    env.reset(1000, {"profile": "public"})
    try:
        for _ in range(100):
            env.step(JointDelta(np.zeros(6), 0.0))
        # Measured hv09 descent branch: fixture_box_81 penetrated the left gripper follower/coupler
        # while the analytic pad-only sweep still reported positive clearance.
        q = np.deg2rad(np.array([-160.9, -121.3, -117.1, -63.1, 101.8, 41.2]))
        fixture_pose = np.eye(4)
        fixture_pose[:3, 3] = env.data.mocap_pos[0].copy()
        fixture_pose[:3, :3] = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        # q was measured against the true fixture yaw (-92.8 deg), approximated above only for
        # constructing the input. Read the exact input from the current state once, then prove the
        # query follows that explicit input rather than hidden live state by shifting it.
        from scipy.spatial.transform import Rotation

        quat = env.data.mocap_quat[0]
        fixture_pose[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        tplane = (np.array([0.0, 0.0, 1.0]), 0.0)
        penetration, contacts = mujoco_fixture_robot_penetration(q, fixture_pose, 0.0, table_plane=tplane)
        assert penetration < -0.001
        assert contacts
        assert any("fixture" in pair[0] or "fixture" in pair[1] for pair in (c["pair"] for c in contacts))
        shifted = fixture_pose.copy()
        shifted[:3, 3] += np.array([-0.08, 0.0, 0.0])
        shifted_penetration, shifted_contacts = mujoco_fixture_robot_penetration(
            q, shifted, 0.0, table_plane=tplane
        )
        assert shifted_penetration == 0.0
        assert shifted_contacts == []
    finally:
        env.close()


@pytest.mark.slow
def test_endpoint_query_depends_on_estimated_plane_not_true_table():
    import mujoco
    import numpy as np

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.hybrid import (
        HybridExecutor,
        R_down_with_yaw,
        mujoco_fixture_robot_penetration,
        ur_ik,
    )
    from brain.symskill.sim_interface import EngineAdapter, robot_limits_ok

    spec = "out/symskill_evals/evals/tasks/packs/tier_v1/hv_05_nut_m36_pocket.json"
    env = TabletopEnv(cell.load_task_spec(spec))
    env.render = False
    env.reset(1000, {"profile": "public"})
    try:
        sim = EngineAdapter(env)
        ex = HybridExecutor(sim)
        # Choose a low pinch configuration whose pad bottom clears nominal z=0 by ~5-10 mm.
        Ttgt = ex.tcp_target_for_pinch(np.array([0.65, -0.35, 0.020]), R_down_with_yaw(0.0))
        sols = [q for q in ur_ik.nearest_branch(ur_ik.ik_tcp_all(Ttgt), sim.q()) if robot_limits_ok(q)]
        assert sols
        q = sols[0]
        far_fixture = np.eye(4)
        far_fixture[:3, 3] = [2.0, 2.0, 0.0]
        est_plane_nominal = (np.array([0.0, 0.0, 1.0]), 0.0)
        base_pen, base_contacts = mujoco_fixture_robot_penetration(
            q, far_fixture, 0.0, table_plane=est_plane_nominal
        )
        assert base_pen == 0.0
        assert base_contacts == []

        # Shift the TRUE simulator table up by +20 mm while keeping the estimated plane fixed:
        # the runtime query MUST remain identical.
        for idx in range(env.model.ngeom):
            if env.model.geom(idx).name == "table":
                env.model.geom_pos[idx][2] += 0.020
        mujoco.mj_forward(env.model, env.data)
        after_true_shift_pen, after_true_shift_contacts = mujoco_fixture_robot_penetration(
            q, far_fixture, 0.0, table_plane=est_plane_nominal
        )
        assert after_true_shift_pen == base_pen
        assert after_true_shift_contacts == base_contacts

        # Now shift the ESTIMATED table plane up by +20 mm (n.p - 0.020 = 0 => z = +0.020):
        # the query MUST detect robot-vs-perceived-table contact.
        est_plane_raised = (np.array([0.0, 0.0, 1.0]), -0.020)
        raised_pen, raised_contacts = mujoco_fixture_robot_penetration(
            q, far_fixture, 0.0, table_plane=est_plane_raised
        )
        assert raised_pen < -0.001
        assert raised_contacts
        assert any(
            "perceived_table" in pair[0] or "perceived_table" in pair[1]
            for pair in (c["pair"] for c in raised_contacts)
        )
    finally:
        env.close()
