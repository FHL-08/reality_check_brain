"""Official UR12e + Robotiq 2F-140 Competition Qualification Benchmark Suite.

Owned by `@verifier`. Evaluates the full autonomous Text-to-SymSkill + Multi-Camera Perception
+ Dual-Input VLM + VPP-TC/VC pipeline under the EXACT official challenge rules:

1. Task: Sort and seat fasteners (bolts, nuts, washers) into the fixture's **tray**,
   **cylindrical holes**, and **6-sided hex pockets**, given ONLY:
     - a plain-language instruction, AND
     - a rendered RGB picture of the finished scene (`render_goal_scene`).
2. Full Domain Randomization EVERY run:
     - Part positions, 3D-printed PLA & metallic materials, lighting, room palette,
       shifted/rotated fixture 6D pose, and perturbed overhead camera pose (±8 cm, ±6 deg).
     - Strictly tag-free (`perception_mode="multicam"`, `apriltags_allowed=False`).
3. Exact Official Scoring Formula (60 s cap per repetition):
     - Finished (`t <= 60s`): `70 + precision * (5 + 10 * log2(60 / t))`
       (`60s -> 75`, `30s -> 85`, `15s -> 95`, `7.5s -> 105`)
     - Not finished:          `< 15` (`14.9 * partial_progress`)
     - Total Score:           `(sum(4 public_tasks) + 1.5 * sum(4 hidden_tasks)) / 8`
   Physical seating `precision ∈ [0, 1]` is measured independently in PyBullet ground-truth
   (radial XY error, seating depth, upright bolt / flat washer / exact C6 hex-flat alignment).
"""
from __future__ import annotations

import base64
import io
import math
import time
from dataclasses import dataclass

import numpy as np
import pybullet as p
from fastapi.testclient import TestClient
from PIL import Image

from brain.control.train_viability import (
    GRIPPER_LINK_GROUP,
    IGNORED_SELF_COLLISION_PAIRS,
)
from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig
from brain.runtime.domain_randomizer import (
    HIDDEN_COMPETITION_TASKS,
    PUBLIC_COMPETITION_TASKS,
    CompetitionTaskSpec,
    render_goal_scene,
)
from brain.symskill.predicates import (
    quat_to_rotmat,
    relative_pose,
    symmetry_orientation_distance,
)
from brain.types import (
    FIXTURE_SLOTS,
    PoseSE3,
    compute_competition_score,
)
from sim.dashboard.local_studio import LocalPhysicsTwin, build_app

# =============================================================================
# Independent PyBullet Ground-Truth Physical Seating Precision Evaluator
# =============================================================================


def _count_real_self_collisions(twin: LocalPhysicsTwin) -> int:
    """Check non-adjacent UR12e+2F-140 self-collisions directly in PyBullet."""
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


def _body_kind_and_size(body_name: str, body_kind: str) -> tuple[str, str]:
    low = body_name.lower()
    size = "any"
    for sz in ("m10", "m8", "m6"):
        if sz in low:
            size = sz
            break
    return body_kind.lower(), size


def _score_single_physical_seating(
    obj_kind: str,
    obj_size: str,
    obj_pose: PoseSE3,
    slot_name: str,
    fixture_pose: PoseSE3,
) -> tuple[bool, float]:
    """Independently score a single physical PyBullet body seated inside `FIXTURE_SLOTS[slot_name]`.

    Returns `(is_seated, continuous_precision_in_0_1)`.
    """
    slot = FIXTURE_SLOTS[slot_name]
    if slot.size_class != "any" and obj_size != slot.size_class:
        return False, 0.0

    spose = slot.world_pose(fixture_pose)
    rel_p, rel_q = relative_pose(spose.pos, spose.quat_xyzw, obj_pose.pos, obj_pose.quat_xyzw)
    R_rel = quat_to_rotmat(rel_q)
    r_xy = math.hypot(float(rel_p[0]), float(rel_p[1]))

    if slot.kind == "tray":
        if obj_kind not in ("bolt", "nut", "washer") or slot.extents_xy is None:
            return False, 0.0
        hx = 0.5 * slot.extents_xy[0] + 0.002
        hy = 0.5 * slot.extents_xy[1] + 0.002
        in_xy = abs(float(rel_p[0])) <= hx and abs(float(rel_p[1])) <= hy
        in_z = -0.004 <= float(rel_p[2]) <= (slot.depth_m + 0.016)
        if not (in_xy and in_z):
            return False, 0.0
        # High precision when comfortably inside tray walls and resting on tray floor
        margin_x = max(0.0, 1.0 - max(0.0, abs(float(rel_p[0])) - (hx - 0.008)) / 0.012)
        margin_y = max(0.0, 1.0 - max(0.0, abs(float(rel_p[1])) - (hy - 0.008)) / 0.012)
        z_err = max(0.0, abs(float(rel_p[2]) - 0.005) - 0.006)
        z_sc = max(0.0, 1.0 - z_err / 0.012)
        return True, float(np.clip(0.5 * min(margin_x, margin_y) + 0.5 * z_sc, 0.0, 1.0))

    if slot.kind == "hex_pocket":
        if obj_kind != "nut":
            return False, 0.0
        rad_tol = max(slot.radius_m * 0.85, 0.0070)
        z_ok = -0.003 <= float(rel_p[2]) <= (slot.depth_m + 0.0065)
        c6_rad = symmetry_orientation_distance(rel_q, np.array([0.0, 0.0, 0.0, 1.0]), symmetry="C6")
        c6_deg = math.degrees(c6_rad)
        seated = (r_xy <= rad_tol) and z_ok and (c6_deg <= 15.0)
        if not seated:
            return False, 0.0
        p_xy = max(0.0, 1.0 - r_xy / max(rad_tol * 1.4, 0.009))
        p_z = max(0.0, 1.0 - max(0.0, abs(float(rel_p[2]) - 0.0035) - 0.003) / 0.008)
        p_c6 = max(0.0, 1.0 - c6_deg / 20.0)
        return True, float(np.clip(0.45 * p_xy + 0.25 * p_z + 0.30 * p_c6, 0.0, 1.0))

    # slot.kind == "hole"
    if obj_kind not in ("bolt", "washer"):
        return False, 0.0
    rad_tol = max(slot.radius_m + 0.0060, 0.0110)
    if r_xy > rad_tol:
        return False, 0.0
    if obj_kind == "washer":
        z_ok = (slot.depth_m - 0.0045) <= float(rel_p[2]) <= (slot.depth_m + 0.0095)
        ori_align = abs(float(R_rel[2, 2]))
        if not (z_ok and ori_align >= 0.85):
            return False, 0.0
        p_xy = max(0.0, 1.0 - r_xy / max(rad_tol * 1.35, 0.014))
        p_z = max(0.0, 1.0 - abs(float(rel_p[2]) - (slot.depth_m + 0.0012)) / 0.010)
        p_ori = float(np.clip((ori_align - 0.80) / 0.20, 0.0, 1.0))
        return True, float(np.clip(0.50 * p_xy + 0.25 * p_z + 0.25 * p_ori, 0.0, 1.0))

    # Bolt: upright shank seated into bore (local +X or +Z aligned vertically)
    z_ok = -0.0045 <= float(rel_p[2]) <= (slot.depth_m + 0.0140)
    ori_align = max(abs(float(R_rel[2, 0])), abs(float(R_rel[2, 2])))
    if not (z_ok and ori_align >= 0.72):
        return False, 0.0
    p_xy = max(0.0, 1.0 - r_xy / max(rad_tol * 1.35, 0.014))
    p_z = max(0.0, 1.0 - max(0.0, abs(float(rel_p[2]) - (slot.depth_m + 0.003)) - 0.005) / 0.014)
    p_ori = float(np.clip((ori_align - 0.70) / 0.30, 0.0, 1.0))
    return True, float(np.clip(0.50 * p_xy + 0.25 * p_z + 0.25 * p_ori, 0.0, 1.0))


def evaluate_physical_task_seating(
    twin: LocalPhysicsTwin,
    task_spec: CompetitionTaskSpec,
) -> tuple[bool, float, float]:
    """Evaluate exact physical PyBullet seating for `task_spec`.

    Matches unique physical bodies of the required `(kind, size_class)` 1-to-1 against every
    `(expected_body_name, slot_name)` in `task_spec.slot_assignments` (invariant to whether
    tag-free perception tracked `_0` or `_1` of an identical fastener pair).

    Returns `(all_seated, mean_precision, partial_progress)`.
    """
    fix_meta = next((b for b in twin.bodies if b.kind == "fixture"), None)
    if fix_meta is None:
        return False, 0.0, 0.0
    fpos, forn = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
    fixture_pose = PoseSE3(pos=fpos, quat_xyzw=forn)

    # Read all physical fastener poses from PyBullet
    phys_fasteners: list[tuple[str, str, str, PoseSE3]] = []
    for b in twin.bodies:
        if b.kind not in ("bolt", "nut", "washer"):
            continue
        pos, orn = p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)
        kind, sz = _body_kind_and_size(b.name, b.kind)
        phys_fasteners.append((b.name, kind, sz, PoseSE3(pos=pos, quat_xyzw=orn)))

    used_bodies: set[str] = set()
    slot_precisions: list[float] = []
    seated_count = 0

    # Evaluate precision slots (hex/hole) before tray so each body is matched optimally 1-to-1
    ordered_assignments = sorted(
        task_spec.slot_assignments,
        key=lambda item: (0 if FIXTURE_SLOTS[item[1]].kind != "tray" else 1, item[1]),
    )
    for req_body_name, slot_name in ordered_assignments:
        req_kind = req_body_name.split("_", 1)[0].lower()
        _, req_size = _body_kind_and_size(req_body_name, req_kind)
        best_name: str | None = None
        best_prec = -1.0
        best_seated = False
        for bname, bkind, bsize, bpose in phys_fasteners:
            if bname in used_bodies or bkind != req_kind or bsize != req_size:
                continue
            ok, prec = _score_single_physical_seating(bkind, bsize, bpose, slot_name, fixture_pose)
            if ok and prec > best_prec:
                best_prec = prec
                best_name = bname
                best_seated = True
        if best_seated and best_name is not None:
            used_bodies.add(best_name)
            seated_count += 1
            slot_precisions.append(best_prec)
        else:
            slot_precisions.append(0.0)

    n_total = max(1, len(task_spec.slot_assignments))
    all_seated = seated_count == len(task_spec.slot_assignments)
    mean_prec = float(np.mean(slot_precisions)) if slot_precisions else 0.0
    partial_prog = seated_count / float(n_total)
    return all_seated, mean_prec, partial_prog


@dataclass
class TaskBenchmarkRecord:
    task_id: str
    is_hidden: bool
    seed: int
    finished: bool
    plan_state: str
    phys_precision: float
    partial_progress: float
    elapsed_s: float
    points: float
    plan_ms: float
    mean_qp_ms: float
    min_sca: float
    jnt_violations: int
    self_collisions: int
    mat_name: str
    fix_mat: str
    fix_yaw_deg: float
    cam_shift_cm: float


def _run_competition_task(
    pipe: AutonomousPipeline,
    twin: LocalPhysicsTwin,
    task_spec: CompetitionTaskSpec,
    *,
    seed: int,
    max_sim_s: float = 55.0,
    instruction_override: str | None = None,
) -> TaskBenchmarkRecord:
    """Run one fully domain-randomized tag-free competition repetition and compute exact score."""
    pipe._headless_mode = True

    rc = pipe.randomize_run(
        seed=seed,
        allow_pla=True,
        perturb_camera=True,
        perturb_fixture=True,
        perturb_lighting=True,
    )
    # Warm up 1 more multicam frame so tracks settle cleanly under randomized lighting/camera
    pipe.perception_monitor_step(run_monitor=False)
    belief0 = pipe.get_scene_belief()
    assert belief0.source_mode == "multicam"
    assert belief0.apriltags_used is False
    assert all(o.obj_type != "aruco" for o in belief0.objects)

    goal_img = render_goal_scene(
        twin,
        task_spec,
        rand_cfg=rc,
        rig=pipe.rig,
        overhead_res=pipe.cfg.overhead_res,
    )
    assert goal_img.ndim == 3 and goal_img.shape[2] == 3 and goal_img.dtype == np.uint8

    prompt = instruction_override if instruction_override is not None else task_spec.instruction
    t_sub = time.perf_counter()
    pipe.submit_goal(prompt, goal_image_rgb=goal_img)
    submit_ms = (time.perf_counter() - t_sub) * 1000.0
    assert submit_ms < 25.0, f"Dual-input submit_goal blocked for {submit_ms:.2f} ms"

    # Wait for async grounding to finish (non-blocking)
    deadline = time.perf_counter() + 5.0
    while pipe._pending_grounding_id is not None and time.perf_counter() < deadline:
        pipe.perception_monitor_step(run_monitor=True)
        time.sleep(0.005)

    dt = 1.0 / pipe.cfg.control_hz
    n_steps = max(1, round(max_sim_s / dt))
    perc_every = max(1, round(pipe.cfg.control_hz / max(pipe.cfg.perception_hz, 1.0)))

    qp_times: list[float] = []
    min_sca = float("inf")
    jnt_violations = 0
    self_collisions = 0
    k = 0

    for k in range(n_steps):
        if k % perc_every == 0:
            pipe.perception_monitor_step(run_monitor=True)
        cmd = pipe.control_step(dt=dt, step_sim=True)
        if cmd is not None:
            qp_times.append(cmd.safety.qp_ms)
            min_sca = min(min_sca, cmd.safety.min_sca_score)
            if np.any(cmd.q_cmd < pipe.vpp.q_min) or np.any(cmd.q_cmd > pipe.vpp.q_max):
                jnt_violations += 1
        if k % 24 == 0:
            self_collisions += _count_real_self_collisions(twin)

        st = pipe.get_plan_status().state
        if (
            st in ("SUCCEEDED", "FAILED")
            and pipe._pending_grounding_id is None
            and not pipe._recovering_open_gripper
        ):
            # Allow 20 physics ticks (~83 ms) for released fasteners to settle flush inside holes/pockets
            for _ in range(20):
                p.stepSimulation(physicsClientId=twin.cid)
            break

    elapsed_s = (k + 1) * dt
    st_final = pipe.get_plan_status()
    all_seated, phys_prec, partial_prog = evaluate_physical_task_seating(twin, task_spec)
    finished = bool(all_seated and elapsed_s <= 60.0)
    points = compute_competition_score(
        finished=finished,
        precision=phys_prec,
        elapsed_s=elapsed_s,
        partial_progress=partial_prog,
    )
    cam_shift_cm = float(np.linalg.norm(np.asarray(rc.overhead_cam_pos_delta, dtype=np.float64))) * 100.0
    return TaskBenchmarkRecord(
        task_id=task_spec.task_id,
        is_hidden=task_spec.is_hidden,
        seed=seed,
        finished=finished,
        plan_state=st_final.state,
        phys_precision=phys_prec,
        partial_progress=partial_prog,
        elapsed_s=elapsed_s,
        points=points,
        plan_ms=st_final.plan_ms,
        mean_qp_ms=float(np.mean(qp_times)) if qp_times else 0.0,
        min_sca=min_sca if math.isfinite(min_sca) else 10.0,
        jnt_violations=jnt_violations,
        self_collisions=self_collisions,
        mat_name=rc.mat_name,
        fix_mat=rc.fixture_material,
        fix_yaw_deg=math.degrees(rc.fixture_yaw),
        cam_shift_cm=cam_shift_cm,
    )


# =============================================================================
# Tests
# =============================================================================


def test_official_scoring_formula_calibration() -> None:
    """Verify exact official competition formula calibration points and unfinished cap."""
    assert math.isclose(compute_competition_score(True, 1.0, 60.0), 75.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 30.0), 85.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 15.0), 95.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 7.5), 105.0, abs_tol=1e-6)
    assert compute_competition_score(False, 0.9, 60.0, partial_progress=0.5) < 15.0
    assert compute_competition_score(False, 1.0, 60.0, partial_progress=1.0) < 15.0
    assert compute_competition_score(True, 1.0, 61.0, partial_progress=0.8) < 15.0


def test_competition_studio_endpoints_randomize_and_goal_image() -> None:
    """Verify FastAPI Round 2 endpoints: `/api/randomize`, `/api/competition_task`, dual-input `/api/goal`."""
    twin = LocalPhysicsTwin()
    app = build_app(
        twin,
        enable_pipeline=True,
        perception_mode="multicam",
        vlm_backend="local_parser",
    )
    try:
        with TestClient(app) as client:
            r_rand = client.post(
                "/api/randomize",
                json={
                    "seed": 77,
                    "allow_pla": True,
                    "perturb_camera": True,
                    "perturb_fixture": True,
                    "perturb_lighting": True,
                },
            )
            assert r_rand.status_code == 200
            rand_data = r_rand.json()
            assert rand_data["ok"] is True
            assert "randomization" in rand_data
            assert len(rand_data["randomization"]["part_materials"]) >= 12

            r_task = client.post(
                "/api/competition_task",
                json={"task_id": "pub_2_hex_pocket", "randomize": False},
            )
            assert r_task.status_code == 200
            assert r_task.json()["ok"] is True

            # Verify HUD telemetry exposes competition_score, precision, goal_image_b64, randomization
            time.sleep(0.15)
            r_pipe = client.get("/api/pipeline")
            assert r_pipe.status_code == 200
            hud = r_pipe.json()
            assert hud["perception"]["apriltags_allowed"] is False
            assert hud["perception"]["mode"] == "multicam"
            assert hud["competition"].get("goal_image_b64") is not None
            assert hud["competition"].get("randomization") is not None
            assert len(hud["competition"].get("slot_poses", {})) == 7
            assert "competition_score" in hud["plan"]
            assert "precision" in hud["plan"]

            # Verify direct dual-input POST /api/goal with base64 finished-scene picture
            img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            b64_img = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            r_goal = client.post(
                "/api/goal",
                json={"prompt": "put the M8 nut in the M8 hex pocket", "goal_image_b64": b64_img},
            )
            assert r_goal.status_code == 200
            assert r_goal.json()["ok"] is True
            assert client.post("/api/cancel").status_code == 200
    finally:
        if app.state.pipeline is not None:
            app.state.pipeline.close()
        p.disconnect(twin.cid)


def test_full_competition_qualification_benchmark_4_public_4_hidden() -> None:
    """Execute ALL 4 Public + 4 Unseen Hidden Competition Tasks under FULL domain randomization.

    Every single repetition runs strictly tag-free (`multicam`, `apriltags_allowed=False`) with:
      - Randomized part positions, 3D-printed PLA & metal materials, lighting, room palette,
        rotated/shifted fixture 6D pose, and perturbed overhead camera pose (±8 cm, ±6 deg).
      - Dual input ONLY: plain-language instruction + rendered finished-scene RGB picture.
      - Independent physical PyBullet seating precision + official competition scoring:
        `total = (sum(4 public) + 1.5 * sum(4 hidden)) / 8`.
    """
    assert len(PUBLIC_COMPETITION_TASKS) == 4
    assert len(HIDDEN_COMPETITION_TASKS) == 4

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

    records: list[TaskBenchmarkRecord] = []
    try:
        public_seeds = [101, 102, 103, 104]
        hidden_seeds = [201, 202, 203, 204]

        for spec, seed in zip(PUBLIC_COMPETITION_TASKS, public_seeds, strict=True):
            rec = _run_competition_task(pipe, twin, spec, seed=seed, max_sim_s=35.0)
            records.append(rec)
            print(
                f"  [PUBLIC] {rec.task_id:<24} fin={rec.finished} state={rec.plan_state:<9} "
                f"prec={rec.phys_precision:.3f} t={rec.elapsed_s:5.2f}s pts={rec.points:6.2f} "
                f"mat={rec.mat_name} fix={rec.fix_mat} yaw={rec.fix_yaw_deg:+.1f}°",
                flush=True,
            )

        for spec, seed in zip(HIDDEN_COMPETITION_TASKS, hidden_seeds, strict=True):
            # Test unseen hidden tasks under full domain randomization
            rec = _run_competition_task(pipe, twin, spec, seed=seed, max_sim_s=35.0)
            records.append(rec)
            print(
                f"  [HIDDEN] {rec.task_id:<24} fin={rec.finished} state={rec.plan_state:<9} "
                f"prec={rec.phys_precision:.3f} t={rec.elapsed_s:5.2f}s pts={rec.points:6.2f} "
                f"mat={rec.mat_name} fix={rec.fix_mat} yaw={rec.fix_yaw_deg:+.1f}°",
                flush=True,
            )

        pub_recs = [r for r in records if not r.is_hidden]
        hid_recs = [r for r in records if r.is_hidden]
        pub_sum = sum(r.points for r in pub_recs)
        hid_sum = sum(r.points for r in hid_recs)
        total_score = (pub_sum + 1.5 * hid_sum) / 8.0

        print("\n" + "=" * 112)
        print("OFFICIAL COMPETITION QUALIFICATION SCORECARD (TAG-FREE MULTICAM + FULL DOMAIN RANDOMIZATION)")
        print("=" * 112)
        print(
            f"{'Task ID':<26} {'Split':<6} {'Fin':<4} {'Prec':>6} {'Time':>6} {'Pts':>7} "
            f"{'Plan':>6} {'QP':>6} {'JntV':>4} {'SCol':>4} {'Mat':<13} {'FixMat':<10} {'Yaw':>6} {'Cam':>5}"
        )
        print("-" * 112)
        for r in records:
            split = "HIDDEN" if r.is_hidden else "PUBLIC"
            fin = "YES" if r.finished else "NO"
            print(
                f"{r.task_id:<26} {split:<6} {fin:<4} {r.phys_precision:6.3f} {r.elapsed_s:5.2f}s {r.points:7.2f} "
                f"{r.plan_ms:5.2f}m {r.mean_qp_ms:5.2f}m {r.jnt_violations:4d} {r.self_collisions:4d} "
                f"{r.mat_name:<13} {r.fix_mat:<10} {r.fix_yaw_deg:+5.1f}° {r.cam_shift_cm:4.1f}c"
            )
        print("-" * 112)
        print(
            f"Public Mean: {pub_sum / 4.0:.2f} pts | Hidden Mean: {hid_sum / 4.0:.2f} pts (1.5x weight) | "
            f"TOTAL COMPETITION SCORE: {total_score:.2f} pts"
        )
        print("=" * 112)

        # Safety invariants MUST hold on every single randomized task
        assert all(r.jnt_violations == 0 for r in records), f"Joint violations: {records}"
        assert all(r.self_collisions == 0 for r in records), f"Self-collisions: {records}"
        assert all(r.min_sca > 0.0 for r in records), f"SCA violation: {records}"
        assert all(r.mean_qp_ms < 6.0 for r in records), f"QP too slow: {records}"

        # Verify strong end-to-end completion, precision, and qualification score!
        finished_count = sum(1 for r in records if r.finished)
        assert finished_count == 8, (
            f"Only {finished_count}/8 competition tasks finished physically seated: "
            + ", ".join(f"{r.task_id}({r.plan_state},prec={r.phys_precision:.2f},t={r.elapsed_s:.1f}s)" for r in records)
        )
        assert total_score >= 95.0, f"Competition total score below qualification target: {total_score:.2f}"
    finally:
        pipe.close()
        p.disconnect(twin.cid)
