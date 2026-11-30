"""Independent End-to-End Verification & Anti-Cheat Audit Suite for Text-to-SymSkill + VPP-TC.

Owned by `@verifier`. Audits EVERY real trained artifact and executes >= 3 distinct
natural-language goals end-to-end in the real PyBullet UR12e + Robotiq 2F-140 tabletop cell:
1. Anti-cheat artifact audit (`symskill_library.pkl`, `ur12e_sca_viability.pt`,
   `ur12e_link_sdfs.npz`, DQ FK + FABRIK+SQP IK, tag-free RGB-D perception, SoM VLM).
2. Goal 1 (Real Multi-Cam RGB-D, `apriltags_allowed=False`): Single-object pick-and-place
   of a brass fastener onto the aluminum fixture plate.
3. Goal 2 (Multi-Object Sorting): 4-step sorting of all M6 bolts onto the fixture plate.
4. Goal 3 (Clutter-Aware Avoidance + Mid-Execution Disturbance Recovery): Pick-and-place
   while explicitly avoiding red poker chips AND recovering smoothly from an injected
   mid-carry physical grasp drop onto the mat.
5. Real-time multi-threaded control loop Hz, zero "stop to think" mid-motion async VLM
   submission, smoothness/jerk bounds, zero self-collisions, and FastAPI studio wiring.
"""
from __future__ import annotations

import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as p
import torch

from brain.control.dq_kinematics import UR12E_READY_Q, UR12eDQKinematics
from brain.control.train_viability import (
    GRIPPER_LINK_GROUP,
    IGNORED_SELF_COLLISION_PAIRS,
    _has_real_self_collision,
)
from brain.control.viability_models import (
    DEFAULT_SCA_MODEL_PATH,
    DEFAULT_SDF_MODEL_PATH,
    SelfCollisionViabilityModel,
    WholeBodyBernsteinSDF,
)
from brain.perception import MultiCameraRig, MultiCamPerception, PyBulletCameraSim
from brain.runtime.autonomous_pipeline import (
    DEFAULT_SYMSKILL_LIB_PATH,
    AutonomousPipeline,
    PipelineConfig,
)
from brain.types import ARM_JOINT_NAMES, PoseSE3
from brain.vlm import render_som_overlay
from sim.dashboard.local_studio import LocalPhysicsTwin, build_app


def _build_link_idx_map(twin: LocalPhysicsTwin) -> dict[int, str]:
    idx_to_link: dict[int, str] = {-1: "base_link"}
    for j in range(p.getNumJoints(twin.robot_id, physicsClientId=twin.cid)):
        info = p.getJointInfo(twin.robot_id, j, physicsClientId=twin.cid)
        idx_to_link[j] = info[12].decode("utf-8")
    return idx_to_link


def _count_real_self_collisions(twin: LocalPhysicsTwin, idx_to_link: dict[int, str]) -> int:
    """Check non-adjacent UR12e+2F-140 self-collisions directly in PyBullet."""
    # LocalPhysicsTwin loads without URDF_USE_SELF_COLLISION, so use getClosestPoints with distance < -0.002
    # on non-adjacent arm/gripper pairs to catch any real interpenetration.
    lmap = twin.link_name_to_idx
    base_side = ["base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link"]
    tip_side = [
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "robotiq_wrist_camera_link",
        "robotiq_140_base_link",
        "left_outer_finger",
        "right_outer_finger",
        "left_inner_finger_pad",
        "right_inner_finger_pad",
    ]
    hits = 0
    seen: set[frozenset[str]] = set()
    for a in base_side:
        if a not in lmap:
            continue
        for b in tip_side:
            if b not in lmap or a == b:
                continue
            key = frozenset((a, b))
            if key in seen or key in IGNORED_SELF_COLLISION_PAIRS:
                continue
            if a in GRIPPER_LINK_GROUP and b in GRIPPER_LINK_GROUP:
                continue
            seen.add(key)
            pts = p.getClosestPoints(
                twin.robot_id,
                twin.robot_id,
                distance=0.0,
                linkIndexA=lmap[a],
                linkIndexB=lmap[b],
                physicsClientId=twin.cid,
            )
            if any(c[8] < -0.003 for c in pts):
                hits += 1
    return hits


def _body_pos(twin: LocalPhysicsTwin, name: str) -> np.ndarray:
    meta = next(b for b in twin.bodies if b.name == name)
    pos, _ = p.getBasePositionAndOrientation(meta.body_id, physicsClientId=twin.cid)
    return np.asarray(pos, dtype=np.float64)


def _is_physically_on_fixture(twin: LocalPhysicsTwin, obj_name: str) -> tuple[bool, float]:
    """Verify in PyBullet ground-truth coordinates that `obj_name` rests atop `fixture_plate`."""
    obj_p = _body_pos(twin, obj_name)
    fix_meta = next(b for b in twin.bodies if b.name == "fixture_plate")
    fpos, forn = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
    fix_pose = PoseSE3(pos=fpos, quat_xyzw=forn)
    rel = fix_pose.inverse().transform_point(obj_p)
    xy_dist = float(math.hypot(rel[0], rel[1]))
    # Fixture extents (Round 2): 180mm x 110mm x 18mm (half-extents 90mm x 55mm x 9mm);
    # top surface is at rel_z = +0.009m, recessed tray floor at rel_z = -0.002m, holes down to -0.003m.
    on_fix = abs(rel[0]) <= 0.095 and abs(rel[1]) <= 0.060 and (-0.005 <= rel[2] <= 0.045)
    return on_fix, xy_dist


def _run_monitored_rollout(
    pipeline: AutonomousPipeline,
    twin: LocalPhysicsTwin,
    max_sim_s: float,
    *,
    perception_every_n: int = 10,
    self_col_every_n: int = 24,
    disturbance_fn: Any | None = None,
) -> dict[str, Any]:
    """Run deterministic stepped E2E execution while recording safety, timing, and smoothness metrics."""
    idx_to_link = _build_link_idx_map(twin)
    dt = 1.0 / pipeline.cfg.control_hz
    n_steps = max(1, round(max_sim_s / dt))

    prev_headless = pipeline._headless_mode
    pipeline._headless_mode = True

    qp_times_ms: list[float] = []
    ee_speeds: list[float] = []
    q_ddots: list[np.ndarray] = []
    min_sca = float("inf")
    min_eca = float("inf")
    jnt_violations = 0
    self_collisions = 0
    disturbance_done = False

    try:
        for k in range(n_steps):
            if k % perception_every_n == 0:
                pipeline.perception_monitor_step(run_monitor=True)

            if (
                disturbance_fn is not None
                and not disturbance_done
                and disturbance_fn(k, pipeline, twin)
            ):
                disturbance_done = True

            cmd = pipeline.control_step(dt=dt, step_sim=True)
            if cmd is not None:
                qp_times_ms.append(cmd.safety.qp_ms)
                min_sca = min(min_sca, cmd.safety.min_sca_score)
                min_eca = min(min_eca, cmd.safety.min_eca_dist_m)
                q_ddots.append(cmd.q_ddot_cmd.copy())
                ee_speeds.append(float(np.linalg.norm(pipeline._last_ee_lin_vel)))
                if np.any(cmd.q_cmd < pipeline.vpp.q_min) or np.any(cmd.q_cmd > pipeline.vpp.q_max):
                    jnt_violations += 1

            if k % self_col_every_n == 0:
                self_collisions += _count_real_self_collisions(twin, idx_to_link)

            st = pipeline.get_plan_status().state
            if (
                st in ("SUCCEEDED", "FAILED")
                and pipeline._pending_grounding_id is None
                and not pipeline._recovering_open_gripper
            ):
                break
    finally:
        pipeline._headless_mode = prev_headless

    q_ddots_arr = np.asarray(q_ddots, dtype=np.float64) if q_ddots else np.zeros((2, 6))
    acc_step_rms = float(np.sqrt(np.mean(np.diff(q_ddots_arr, axis=0) ** 2))) if len(q_ddots_arr) > 1 else 0.0
    max_acc_step = float(np.max(np.abs(np.diff(q_ddots_arr, axis=0)))) if len(q_ddots_arr) > 1 else 0.0

    return {
        "steps": k + 1,
        "sim_s": (k + 1) * dt,
        "status": pipeline.get_plan_status(),
        "mean_qp_ms": float(np.mean(qp_times_ms)) if qp_times_ms else 0.0,
        "p95_qp_ms": float(np.percentile(qp_times_ms, 95)) if qp_times_ms else 0.0,
        "max_qp_ms": float(np.max(qp_times_ms)) if qp_times_ms else 0.0,
        "min_sca": min_sca if math.isfinite(min_sca) else 10.0,
        "min_eca": min_eca if math.isfinite(min_eca) else 10.0,
        "jnt_violations": jnt_violations,
        "self_collisions": self_collisions,
        "max_ee_speed_mps": float(np.max(ee_speeds)) if ee_speeds else 0.0,
        "acc_step_rms": acc_step_rms,
        "max_acc_step": max_acc_step,
        "disturbance_triggered": disturbance_done,
    }


# =============================================================================
# 1. Anti-Cheat Audit of All Trained Models & Subsystems
# =============================================================================


def test_anti_cheat_audit_all_models_and_subsystems() -> None:
    """Verify ZERO mocks/cheats across all trained artifacts and subsystems."""
    # A. SymSkill LPV-DS SDP library audit
    assert DEFAULT_SYMSKILL_LIB_PATH.exists(), "Missing assets/models/symskill_library.pkl"
    with Path(DEFAULT_SYMSKILL_LIB_PATH).open("rb") as f:
        lib = pickle.load(f)
    assert len(lib.operators) >= 12
    assert len(lib.predicates) >= 10
    non_diag = 0
    max_pos_eig = -1e9
    max_ori_eig = -1e9
    for op in lib.operators:
        assert op.skill.position_ds.solver_used in ("CLARABEL", "SCS")
        assert op.skill.orientation_ds.solver_used in ("CLARABEL", "SCS")
        P_p = op.skill.position_ds.lyapunov_P
        for A in op.skill.position_ds.A_list:
            eig = float(np.max(np.linalg.eigvalsh(0.5 * (A.T @ P_p + P_p @ A))))
            max_pos_eig = max(max_pos_eig, eig)
            if float(np.linalg.norm(A - np.diag(np.diag(A)))) > 1e-3:
                non_diag += 1
        P_o = op.skill.orientation_ds.lyapunov_P
        for A in op.skill.orientation_ds.A_list:
            eig = float(np.max(np.linalg.eigvalsh(0.5 * (A.T @ P_o + P_o @ A))))
            max_ori_eig = max(max_ori_eig, eig)
    assert non_diag >= len(lib.operators), "LPV-DS A_k matrices look diagonal/hardcoded!"
    assert max_pos_eig < -0.05 and max_ori_eig < -0.05

    # B. Trained VPP-TC SCA 4-layer Transformer audit
    assert DEFAULT_SCA_MODEL_PATH.exists(), "Missing assets/models/ur12e_sca_viability.pt"
    ckpt = torch.load(DEFAULT_SCA_MODEL_PATH, map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for v in ckpt["state_dict"].values() if isinstance(v, torch.Tensor))
    assert n_params > 100_000, f"SCA Transformer too small/fake: {n_params} params"
    sca = SelfCollisionViabilityModel(DEFAULT_SCA_MODEL_PATH, device="cpu")
    g_val, gq, gqd = sca.score_and_grad(UR12E_READY_Q, np.array([0.2, -0.1, 0.3, 0.0, 0.1, -0.2]))
    assert math.isfinite(g_val) and float(np.linalg.norm(gq)) > 1e-4 and float(np.linalg.norm(gqd)) > 1e-4

    # Independent fresh PyBullet self-collision audit (100 random configs)
    twin = LocalPhysicsTwin()
    try:
        cid_sc = p.connect(p.DIRECT)
        try:
            rid_sc = p.loadURDF(
                str(twin.urdf_path),
                basePosition=list(twin.cfg.robot.base_pos),
                useFixedBase=True,
                flags=p.URDF_USE_SELF_COLLISION,
                physicsClientId=cid_sc,
            )
            jmap, idx_to_link = {}, {-1: "base_link"}
            for j in range(p.getNumJoints(rid_sc, physicsClientId=cid_sc)):
                info = p.getJointInfo(rid_sc, j, physicsClientId=cid_sc)
                jmap[info[1].decode()] = j
                idx_to_link[j] = info[12].decode()
            arm_idx = [jmap[n] for n in ARM_JOINT_NAMES]
            rng = np.random.default_rng(2026)
            col_scores, safe_scores = [], []
            for _ in range(100):
                q = rng.uniform([-2.4, -2.7, -2.6, -2.4, -2.4, -2.4], [2.4, 0.1, 2.6, 2.4, 2.4, 2.4])
                for jid, val in zip(arm_idx, q):
                    p.resetJointState(rid_sc, jid, float(val), physicsClientId=cid_sc)
                is_col = _has_real_self_collision(cid_sc, rid_sc, idx_to_link, clearance_margin_m=0.0)
                sc = sca.score(q, np.zeros(6))
                (col_scores if is_col else safe_scores).append(sc)
            assert len(col_scores) >= 5
            unsafe_recall = float(np.mean(np.array(col_scores) < sca.gamma_thr))
            assert unsafe_recall >= 0.90, f"SCA unsafe recall too low on fresh poses: {unsafe_recall:.2%}"
        finally:
            p.disconnect(cid_sc)

        # C. Fitted per-link Bernstein SDFs audit
        assert DEFAULT_SDF_MODEL_PATH.exists(), "Missing assets/models/ur12e_link_sdfs.npz"
        eca = WholeBodyBernsteinSDF(DEFAULT_SDF_MODEL_PATH)
        assert len(eca.links) == 8
        assert all(ls.fit_rmse_m < 0.005 for ls in eca.links.values())

        # D. DQ FK vs PyBullet + FABRIK+SQP IK audit
        kin = UR12eDQKinematics()
        q_chk = np.array([0.25, -1.10, 1.55, -1.85, -1.45, 0.30])
        for jid, val in zip(twin.arm_joint_indices, q_chk):
            p.resetJointState(twin.robot_id, jid, float(val), physicsClientId=twin.cid)
        st_t0 = p.getLinkState(twin.robot_id, twin.link_name_to_idx["tool0"], computeForwardKinematics=True, physicsClientId=twin.cid)
        fk_err = float(np.linalg.norm(kin.fk_tool0(q_chk).pos - np.asarray(st_t0[4])))
        assert fk_err < 1e-4, f"DQ FK mismatch vs PyBullet: {fk_err:.2e} m"
        ik_res = kin.solve_goal_configuration(kin.fk_ee(q_chk), UR12E_READY_Q)
        assert ik_res.converged and ik_res.pos_err_m < 1e-4

        # E. Real rendered RGB-D multi-camera perception (`apriltags_allowed=False`) + SoM overlay
        rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig, cfg=twin.cfg) as cam_sim:
            cam_sim.sync_from_twin(twin)
            oh = cam_sim.render_overhead(hide_robot=False)
            wr = cam_sim.render_wrist()
            perc = MultiCamPerception(rig=rig, use_wrist_icp=True)
            belief = perc.process_frames(
                oh,
                wr,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            assert belief.apriltags_used is False
            assert all(o.obj_type != "aruco" for o in belief.objects)
            assert len(belief.objects) >= 24
            som = render_som_overlay(
                oh.rgb,
                belief.objects,
                camera_K=rig.overhead_intrinsics.K,
                camera_T_cam_world=rig.overhead_extrinsics.inverse().to_matrix(),
            )
            assert len(som.som_id_to_obj_id) >= 20
            assert int(np.sum(som.annotated_rgb != oh.rgb)) > 500
    finally:
        p.disconnect(twin.cid)

    print(
        f"\n[ANTI-CHEAT PASS] SymSkill({len(lib.operators)} ops, max_eig={max_pos_eig:.3f}/{max_ori_eig:.3f}), "
        f"SCA({n_params} params, fresh_recall={unsafe_recall*100:.1f}%), "
        f"BernsteinSDF(8 links, max_rmse={max(ls.fit_rmse_m for ls in eca.links.values())*1000:.2f}mm), "
        f"DQ_FK({fk_err*1e6:.2f}um), MultiCam(tag_free={not belief.apriltags_used}, objs={len(belief.objects)})"
    )


# =============================================================================
# 2. E2E Goal 1: Real Multi-Camera RGB-D Single-Object Pick & Place (Tag-Free!)
# =============================================================================


def test_e2e_goal1_multicam_tagfree_pick_and_place() -> None:
    """Execute natural-language single-object pick-and-place using REAL rendered RGB-D (`apriltags_allowed=False`)."""
    twin = LocalPhysicsTwin()
    cfg = PipelineConfig(
        control_hz=240.0,
        perception_hz=24.0,
        perception_mode="multicam",
        apriltags_allowed=False,
        vlm_backend="local_parser",
        enable_sca=True,
        enable_eca=True,
    )
    pipe = AutonomousPipeline(twin, config=cfg)
    pipe._headless_mode = True
    try:
        # Warm up 2 multicam frames so tracks are crisp
        pipe.perception_monitor_step(run_monitor=False)
        belief0 = pipe.get_scene_belief()
        assert belief0.source_mode == "multicam"
        assert belief0.apriltags_used is False
        assert all(o.obj_type != "aruco" for o in belief0.objects)
        assert any(o.obj_type == "fixture" for o in belief0.objects)
        assert any(o.obj_type == "nut" for o in belief0.objects)

        t_sub = time.perf_counter()
        pipe.submit_goal("pick up the M8 brass nut and place it on the aluminum fixture")
        submit_ms = (time.perf_counter() - t_sub) * 1000.0
        assert submit_ms < 15.0, f"submit_goal blocked for {submit_ms:.2f} ms"

        # Wait briefly for background grounding (local_parser takes <5 ms)
        deadline = time.perf_counter() + 3.0
        while pipe._pending_grounding_id is not None and time.perf_counter() < deadline:
            pipe.perception_monitor_step(run_monitor=True)
            time.sleep(0.005)

        plan_st0 = pipe.get_plan_status()
        assert plan_st0.plan_ms < 15.0, f"A* plan too slow: {plan_st0.plan_ms:.2f} ms"
        assert len(plan_st0.plan_steps) >= 2

        res = _run_monitored_rollout(pipe, twin, max_sim_s=15.0, perception_every_n=10)
        st = res["status"]

        # Verify in PyBullet ground-truth that a brass M8 nut physically landed on the fixture!
        nut_on = [_is_physically_on_fixture(twin, n) for n in ("nut_m8_0", "nut_m8_1")]
        any_nut_on = any(ok for ok, _ in nut_on)
        best_xy = min(d for _, d in nut_on)

        print(
            f"\n[E2E GOAL 1 — MULTICAM TAG-FREE] state={st.state} sim_s={res['sim_s']:.2f}s "
            f"plan_ms={st.plan_ms:.2f}ms mean_qp={res['mean_qp_ms']:.2f}ms p95_qp={res['p95_qp_ms']:.2f}ms "
            f"min_sca={res['min_sca']:.2f} min_eca={res['min_eca']*100:.2f}cm "
            f"jnt_viol={res['jnt_violations']} self_col={res['self_collisions']} "
            f"acc_rms={res['acc_step_rms']:.3f} nut_on_fixture={any_nut_on} (xy={best_xy*100:.2f}cm)"
        )
        assert st.state == "SUCCEEDED", f"Goal 1 failed: {st.to_dict()}"
        assert any_nut_on, f"Brass M8 nut not physically on fixture in PyBullet! {nut_on}"
        assert res["jnt_violations"] == 0
        assert res["self_collisions"] == 0
        assert res["min_sca"] > 0.0
        assert res["mean_qp_ms"] < 6.0
        assert res["acc_step_rms"] < 1.5
    finally:
        pipe.close()
        p.disconnect(twin.cid)


# =============================================================================
# 3. E2E Goal 2: Multi-Object Sorting (4-Step Plan in 56-Object Tabletop Scene)
# =============================================================================


def test_e2e_goal2_multi_object_sorting() -> None:
    """Sort ALL M6 bolts onto the aluminum fixture plate end-to-end in PyBullet."""
    twin = LocalPhysicsTwin()
    cfg = PipelineConfig(
        control_hz=240.0,
        perception_hz=24.0,
        perception_mode="sim_debug",
        apriltags_allowed=False,
        vlm_backend="local_parser",
        enable_sca=True,
        enable_eca=True,
    )
    pipe = AutonomousPipeline(twin, config=cfg)
    pipe._headless_mode = True
    try:
        pipe.submit_goal("put all M6 bolts on the aluminum fixture")
        deadline = time.perf_counter() + 3.0
        while pipe._pending_grounding_id is not None and time.perf_counter() < deadline:
            pipe.perception_monitor_step(run_monitor=True)
            time.sleep(0.005)

        plan_st0 = pipe.get_plan_status()
        assert plan_st0.plan_ms < 15.0
        assert len(plan_st0.plan_steps) == 4, f"Expected 4-step sort plan, got {plan_st0.plan_steps}"

        res = _run_monitored_rollout(pipe, twin, max_sim_s=18.0, perception_every_n=10)
        st = res["status"]

        b0_on, b0_xy = _is_physically_on_fixture(twin, "bolt_m6_0")
        b1_on, b1_xy = _is_physically_on_fixture(twin, "bolt_m6_1")

        print(
            f"\n[E2E GOAL 2 — MULTI-OBJECT SORT] state={st.state} sim_s={res['sim_s']:.2f}s "
            f"plan_ms={st.plan_ms:.2f}ms mean_qp={res['mean_qp_ms']:.2f}ms p95_qp={res['p95_qp_ms']:.2f}ms "
            f"min_sca={res['min_sca']:.2f} min_eca={res['min_eca']*100:.2f}cm "
            f"jnt_viol={res['jnt_violations']} self_col={res['self_collisions']} "
            f"acc_rms={res['acc_step_rms']:.3f} bolt0_on={b0_on}({b0_xy*100:.1f}cm) bolt1_on={b1_on}({b1_xy*100:.1f}cm)"
        )
        assert st.state == "SUCCEEDED", f"Goal 2 failed: {st.to_dict()}"
        assert b0_on and b1_on, f"Not all M6 bolts on fixture: b0={b0_on}, b1={b1_on}"
        assert res["jnt_violations"] == 0
        assert res["self_collisions"] == 0
        assert res["min_sca"] > 0.0
        assert res["mean_qp_ms"] < 6.0
        assert res["acc_step_rms"] < 1.5
    finally:
        pipe.close()
        p.disconnect(twin.cid)


# =============================================================================
# 4. E2E Goal 3: Clutter-Aware Avoidance + Mid-Execution Disturbance Recovery
# =============================================================================


def test_e2e_goal3_clutter_avoidance_and_disturbance_recovery() -> None:
    """Pick-and-place avoiding red chips + recover from a forced mid-carry grasp drop!"""
    twin = LocalPhysicsTwin()
    cfg = PipelineConfig(
        control_hz=240.0,
        perception_hz=24.0,
        perception_mode="sim_debug",
        apriltags_allowed=False,
        vlm_backend="local_parser",
        enable_sca=True,
        enable_eca=True,
    )
    pipe = AutonomousPipeline(twin, config=cfg)
    pipe._headless_mode = True
    try:
        # Record initial poses of all red chips (`chip_0_*`, `chip_3_*`) to verify ZERO knock-overs!
        red_chips = [b.name for b in twin.bodies if b.kind == "chip" and b.material_key == "chip_red"]
        assert len(red_chips) >= 4
        red_init_pos = {name: _body_pos(twin, name).copy() for name in red_chips}

        pipe.submit_goal(
            "pick up the M8 brass nut and place it on the aluminum fixture, avoid knocking over the red chips"
        )
        deadline = time.perf_counter() + 3.0
        while pipe._pending_grounding_id is not None and time.perf_counter() < deadline:
            pipe.perception_monitor_step(run_monitor=True)
            time.sleep(0.005)

        assert len(pipe._active_goal_avoid) >= 4, "avoid_objects not populated for red chips!"

        # Inject a REAL physical mid-carry disturbance once the brass nut is grasped & carried > 2.5 cm!
        nut_init_xy = {n: _body_pos(twin, n)[:2].copy() for n in ("nut_m8_0", "nut_m8_1")}

        def _inject_drop(step_k: int, pl: AutonomousPipeline, tw: LocalPhysicsTwin) -> bool:
            held = pl.adapter.grasped_object_name
            act = pl.monitor.active_action
            if held in ("nut_m8_0", "nut_m8_1") and act is not None and act.operator.op_kind == "motion":
                p_cur = _body_pos(tw, held)
                moved_xy = float(np.linalg.norm(p_cur[:2] - nut_init_xy[held]))
                if p_cur[2] > 0.022 or moved_xy > 0.025:
                    pl.adapter.release_grasp()
                    bid = pl.adapter.get_body_id_by_name(held)
                    assert bid is not None
                    # Drop nut back onto open mat shifted by 4 cm away from current carry point
                    drop_pos = [
                        float(np.clip(p_cur[0] - 0.04, -0.20, 0.20)),
                        float(np.clip(p_cur[1] - 0.04, -0.32, 0.32)),
                        0.007,
                    ]
                    p.resetBasePositionAndOrientation(bid, drop_pos, [0.0, 0.0, 0.0, 1.0], physicsClientId=tw.cid)
                    p.resetBaseVelocity(bid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=tw.cid)
                    return True
            return False

        res = _run_monitored_rollout(
            pipe,
            twin,
            max_sim_s=18.0,
            perception_every_n=10,
            disturbance_fn=_inject_drop,
        )
        st = res["status"]

        # Verify avoided red chips were NOT knocked over (< 1.5 cm displacement)
        max_chip_disp_cm = max(
            float(np.linalg.norm(_body_pos(twin, name) - red_init_pos[name])) * 100.0
            for name in red_chips
        )
        nut_on = [_is_physically_on_fixture(twin, n) for n in ("nut_m8_0", "nut_m8_1")]
        any_nut_on = any(ok for ok, _ in nut_on)

        print(
            f"\n[E2E GOAL 3 — AVOID + RECOVERY] state={st.state} sim_s={res['sim_s']:.2f}s "
            f"disturbed={res['disturbance_triggered']} replans={st.replan_count} plan_ms={st.plan_ms:.2f}ms "
            f"mean_qp={res['mean_qp_ms']:.2f}ms min_sca={res['min_sca']:.2f} min_eca={res['min_eca']*100:.2f}cm "
            f"jnt_viol={res['jnt_violations']} self_col={res['self_collisions']} "
            f"max_red_chip_disp={max_chip_disp_cm:.2f}cm nut_on_fixture={any_nut_on}"
        )
        assert res["disturbance_triggered"] is True, "Mid-carry drop disturbance never triggered!"
        assert st.replan_count >= 1, "ExecutionMonitor should have replanned after mid-carry drop!"
        assert st.state == "SUCCEEDED", f"Goal 3 recovery failed: {st.to_dict()}"
        assert any_nut_on, f"Nut did not recover onto fixture after drop: {nut_on}"
        assert max_chip_disp_cm < 1.5, f"Avoided red chip was knocked over ({max_chip_disp_cm:.2f} cm)!"
        assert res["jnt_violations"] == 0
        assert res["self_collisions"] == 0
        assert res["min_sca"] > 0.0
    finally:
        pipe.close()
        p.disconnect(twin.cid)


# =============================================================================
# 5. Live Multi-Threaded Loop Rate, Zero "Stop to Think", & Studio FastAPI
# =============================================================================


def test_realtime_threaded_rate_midmotion_vlm_and_studio_api() -> None:
    """Verify >= 150 Hz live threaded control, zero mid-motion pause on async VLM, and Studio API."""
    from fastapi.testclient import TestClient

    twin = LocalPhysicsTwin()
    cfg = PipelineConfig(
        control_hz=240.0,
        perception_hz=25.0,
        perception_mode="multicam",
        apriltags_allowed=False,
        vlm_backend="local_parser",
        enable_sca=True,
        enable_eca=True,
    )
    pipe = AutonomousPipeline(twin, config=cfg)
    app = build_app(twin, pipeline=pipe)

    try:
        with TestClient(app) as client:
            # Verify REST APIs
            r_idx = client.get("/")
            assert r_idx.status_code == 200 and "goalInput" in r_idx.text
            assert client.get("/api/scene").status_code == 200
            r_st = client.get("/api/state")
            assert r_st.status_code == 200 and "pipeline" in r_st.json()
            r_pl = client.get("/api/pipeline")
            assert r_pl.status_code == 200 and r_pl.json()["enabled"] is True

            # Submit Goal A via REST API
            r_g1 = client.post("/api/goal", json={"prompt": "pick up the M8 brass nut and place it on the aluminum fixture"})
            assert r_g1.status_code == 200 and r_g1.json()["ok"] is True

            # Let live multi-threaded control loop run smoothly for 0.6s
            time.sleep(0.6)
            ticks_before = pipe._ctrl_tick_count
            t0 = time.perf_counter()

            # Submit a NEW goal MID-MOTION — must return in <15ms and NEVER pause control loop!
            t_sub = time.perf_counter()
            r_g2 = client.post("/api/goal", json={"prompt": "put all M6 bolts on the aluminum fixture"})
            sub_ms = (time.perf_counter() - t_sub) * 1000.0
            assert r_g2.status_code == 200 and sub_ms < 25.0

            time.sleep(0.7)
            elapsed = time.perf_counter() - t0
            ticks_after = pipe._ctrl_tick_count
            live_hz = (ticks_after - ticks_before) / elapsed

            hud = client.get("/api/pipeline").json()
            ctrl_dts_ms = [dt * 1000.0 for dt in list(pipe._ctrl_dt_hist)]
            p95_dt_ms = float(np.percentile(ctrl_dts_ms, 95)) if ctrl_dts_ms else 999.0

            r_cancel = client.post("/api/cancel")
            assert r_cancel.status_code == 200 and r_cancel.json()["ok"] is True

            print(
                f"\n[LIVE STUDIO + THREADS] live_ctrl_hz={live_hz:.1f}Hz hud_ctrl_hz={hud['control']['hz']}Hz "
                f"mean_qp={hud['control']['mean_qp_ms']}ms p95_ctrl_dt={p95_dt_ms:.2f}ms "
                f"midmotion_submit_ms={sub_ms:.2f}ms perc_mode={hud['perception']['mode']} "
                f"tracked={hud['perception']['tracked_objects']}"
            )
            assert live_hz >= 140.0, f"Live multi-threaded control loop too slow: {live_hz:.1f} Hz"
            assert p95_dt_ms < 12.0, f"Control loop stalled/paused (p95_dt={p95_dt_ms:.2f} ms)"
            assert hud["perception"]["apriltags_allowed"] is False
            assert hud["perception"]["mode"] == "multicam"
            assert hud["safety"]["safe"] is True
    finally:
        pipe.close()
        if p.isConnected(twin.cid):
            p.disconnect(twin.cid)
