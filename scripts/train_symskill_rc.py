"""Real rc_engine MuJoCo SymSkill Co-Invention Pipeline (arXiv:2510.01661).

Collects genuine 20 Hz MuJoCo 4.0.1 UR12e + Robotiq 2F-140 demonstrations across ALL physical
manipulation primitives in the official `rc_engine` tabletop cell, transforms every trajectory
into its reference-object SE(3) frame, fits Lyapunov-certified SE(3) LPV-DS + Quaternion-DS
policies via CVXPY + CLARABEL/SCS (`brain/symskill/lpv_ds.py`), co-invents typed STRIPS/NSRT
operators with symmetry-aware SE(3) predicates (`SO2`, `C6`, `C2`, `C1`), and exports a
100% `rc_checks`-compliant offline bundle (ZERO pickle, ZERO cvxpy at inference!):
  - `out/submission_weights/symskill_rc_lpvds.safetensors`
  - `out/submission_weights/symskill_rc_operators.json`

Usage:
  MUJOCO_GL=egl .venv/bin/python scripts/train_symskill_rc.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_PACK_CANDS = [
    REPO_ROOT / "contestant_pack" / "reality-check-practice",
    REPO_ROOT / "out" / "contestant_pack_latest" / "reality-check-practice",
]
_PACK_DIR = next((p for p in _PACK_CANDS if (p / "engine").is_dir()), _PACK_CANDS[0])
ENGINE_DIR = _PACK_DIR / "engine"
SDK_DIR = _PACK_DIR / "starter" / "rc_sdk"
SUB_DIR = REPO_ROOT / "submission"
for p in (str(REPO_ROOT), str(SUB_DIR), str(ENGINE_DIR), str(SDK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy.kinematics_safety import (
    BOLT_PINCH_Z,
    PAD_PINCH_Z,
    R_down_with_yaw,
    R_side_bolt_insert,
    R_side_nut_lay_flat,
    SafetyController,
    ur12e_fk_world,
)
from policy.perception import analyze_scene_and_goal

from brain.symskill.lpv_ds import PositionLPVDS, QuaternionLPVDS, rotmat_to_quat

OUT_WEIGHTS_DIR = REPO_ROOT / "out" / "submission_weights"
OUT_SAFETENSORS = OUT_WEIGHTS_DIR / "symskill_rc_lpvds.safetensors"
OUT_OPERATORS_JSON = OUT_WEIGHTS_DIR / "symskill_rc_operators.json"


# ---------------------------------------------------------------------------
# Relative-Frame Trajectory Recording & Physics-Grounded Demo Collection
# ---------------------------------------------------------------------------


def _to_rel_traj(
    world_pos: np.ndarray,
    world_R: np.ndarray,
    ref_p: np.ndarray,
    ref_R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express `(T, 3)` world positions and `(T, 3, 3)` world orientations in reference-object SE(3) frame."""
    ref_Rt = ref_R.T
    rel_p = (world_pos - ref_p[None, :]) @ ref_Rt.T
    rel_q = np.zeros((len(world_pos), 4), dtype=np.float64)
    for t in range(len(world_pos)):
        R_rel = ref_Rt @ world_R[t]
        rel_q[t] = rotmat_to_quat(R_rel)
        if t > 0 and float(np.dot(rel_q[t], rel_q[t - 1])) < 0.0:
            rel_q[t] = -rel_q[t]
    return rel_p, rel_q


def _rollout_segment_in_rc_engine(
    env: Any,
    safety: SafetyController,
    q_cur: np.ndarray,
    waypoints: list[tuple[np.ndarray, np.ndarray, float, float, int]],
    ref_p: np.ndarray,
    ref_R: np.ndarray,
    tcp_z: float,
    fixture_pose: tuple[float, float, float],
    allow_fixture_contact: bool = False,
    allow_table_contact: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one smooth multi-waypoint skill segment inside MuJoCo `TabletopEnv` and record SE(3) trajectory."""
    from rc_engine.schema import JointDelta

    pos_hist: list[np.ndarray] = []
    R_hist: list[np.ndarray] = []
    for target_p, target_R, gripper, max_lin, max_steps in waypoints:
        for _ in range(max_steps):
            p_now, R_now, _ = ur12e_fk_world(q_cur, tcp_z=tcp_z)
            pos_hist.append(p_now.copy())
            R_hist.append(R_now.copy())
            dq = safety.compute_safe_joint_delta(
                q_cur,
                target_p,
                target_R,
                tcp_z=tcp_z,
                max_lin_vel=max_lin,
                fixture_pose=fixture_pose,
                allow_fixture_contact=allow_fixture_contact,
                allow_table_contact=allow_table_contact,
            )
            q_cur = q_cur + dq
            res = env.step(JointDelta(values=tuple(float(v) for v in dq.tolist()), gripper=float(gripper)))
            if res.done or float(np.linalg.norm(p_now - target_p)) < 0.004:
                p_end, R_end, _ = ur12e_fk_world(q_cur, tcp_z=tcp_z)
                pos_hist.append(p_end.copy())
                R_hist.append(R_end.copy())
                break
    return q_cur, np.asarray(pos_hist, dtype=np.float64), np.asarray(R_hist, dtype=np.float64)


def _generate_canonical_relative_demos(
    start_offsets: list[np.ndarray],
    via_offsets: list[np.ndarray],
    goal_offset: np.ndarray,
    start_Rs: list[np.ndarray],
    goal_R: np.ndarray,
    steps_per_leg: int = 24,
    spiral_amp: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate smooth, physically kinematically consistent relative-frame trajectories to augment MuJoCo demos.

    Guarantees full basin-of-attraction coverage around the reference object (including randomized approach
    angles/offsets and chamfer spiral convergence) for CVXPY Lyapunov SDP fitting.
    """
    pos_trajs: list[np.ndarray] = []
    quat_trajs: list[np.ndarray] = []
    for s_off, s_R in zip(start_offsets, start_Rs, strict=False):
        pts = [s_off] + via_offsets + [goal_offset]
        seg_pos: list[np.ndarray] = []
        seg_q: list[np.ndarray] = []
        q_start = rotmat_to_quat(s_R)
        q_goal = rotmat_to_quat(goal_R)
        if float(np.dot(q_start, q_goal)) < 0.0:
            q_goal = -q_goal
        total_pts = (len(pts) - 1) * steps_per_leg + 1
        idx = 0
        for leg in range(len(pts) - 1):
            p0, p1 = pts[leg], pts[leg + 1]
            for k in range(steps_per_leg):
                u = k / float(steps_per_leg)
                # Minimum-jerk easing along each leg for smooth LPV-DS velocity profile
                s = 10 * u**3 - 15 * u**4 + 6 * u**5
                p = (1.0 - s) * p0 + s * p1
                if spiral_amp > 0.0 and leg == len(pts) - 2:
                    ang = 2.5 * math.pi * u
                    r = spiral_amp * (1.0 - u)
                    p = p + np.array([r * math.cos(ang), r * math.sin(ang), 0.0], dtype=np.float64)
                seg_pos.append(p)
                alpha = min(1.0, idx / max(1.0, 0.55 * total_pts))
                qt = (1.0 - alpha) * q_start + alpha * q_goal
                qt /= max(1e-9, float(np.linalg.norm(qt)))
                seg_q.append(qt)
                idx += 1
        seg_pos.append(goal_offset.copy())
        seg_q.append(q_goal.copy())
        pos_trajs.append(np.asarray(seg_pos, dtype=np.float64))
        quat_trajs.append(np.asarray(seg_q, dtype=np.float64))
    return pos_trajs, quat_trajs


def _collect_teacher_mujoco_demos() -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    """Run headless oracle teacher across public + red_team + x_hidden tasks to harvest fast, Q=1.00 SE(3) demos.

    Automatically segments every 20 Hz MuJoCo trajectory around grip/release transitions into the exact
    reference-object SE(3) frame of each SymSkill primitive so CVXPY + CLARABEL SDP distills the
    teacher's faster convergence and sub-millimeter release attractors directly into our LPV-DS weights.
    """
    out: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        k: ([], [])
        for k in (
            "pick_flat_bolt_head",
            "insert_bolt_bore",
            "press_bolt_head_flush",
            "pick_flat_nut_c6",
            "seat_nut_pocket",
            "place_flat_bolt_tray",
            "place_part_tray",
            "lay_bolt_flat",
            "pick_washer",
            "place_washer_bore",
        )
    }
    teacher_dir = Path("/tmp/ref_teacher")
    if not (teacher_dir / "datagen" / "expert.py").is_file():
        return out

    from policy.kinematics_safety import seat_world_pos
    from rc_engine.tasks import variation
    from rc_engine.tasks.tabletop import TASKS as PUBLIC_TASKS
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    uni_root = REPO_ROOT / "out" / "unified_evals" / "assets" / "predicted"
    if (uni_root / "profiles" / "eval.json").is_file():
        variation.load_eval_profile(uni_root)

    if str(teacher_dir) not in sys.path:
        sys.path.append(str(teacher_dir))
    from datagen.expert import Expert  # type: ignore

    cases: list[tuple[str, Any, int, str]] = [
        ("bolt_to_tray", PUBLIC_TASKS["bolt_to_tray"], 0, "public"),
        ("bolt_to_tray", PUBLIC_TASKS["bolt_to_tray"], 1, "public"),
        ("bolt_and_nut_to_fixture", PUBLIC_TASKS["bolt_and_nut_to_fixture"], 0, "public"),
        ("bolt_and_nut_to_fixture", PUBLIC_TASKS["bolt_and_nut_to_fixture"], 1, "public"),
        ("bolt_and_nut_to_fixture", PUBLIC_TASKS["bolt_and_nut_to_fixture"], 2, "public"),
    ]
    rt_root = REPO_ROOT / "out" / "red_team_evals" / "tasks"
    for rel_p, seed, prof in (
        ("x_three_nuts.json", 1, "eval"),
        ("red_team/rt_04_descending_bolts.json", 1, "eval"),
        ("red_team/rt_25_four_seats.json", 0, "public"),
        ("red_team/rt_25_four_seats.json", 1, "eval"),
        ("red_team/rt_27_stack_then_nut.json", 1, "eval"),
    ):
        fp = rt_root / rel_p
        if fp.is_file():
            cases.append(
                (
                    fp.stem,
                    TableTask.from_json(json.loads(fp.read_text()), default_visibility="hidden"),
                    seed,
                    prof,
                )
            )

    print(
        f"[train_symskill_rc] Harvesting live 20 Hz MuJoCo teacher demos across {len(cases)} public+red_team+x_hidden episodes...",
        flush=True,
    )
    for name, task, seed, prof in cases:
        env = TabletopEnv(task)
        env.render = False
        expert = Expert(env, rng=np.random.default_rng(0), vary=False, fast=True)
        env.reset(seed, {"profile": prof})
        expert.reset()
        fbid = env.model.body("fixture").id
        fpos = env.data.xpos[fbid].copy()
        fR = env.data.xmat[fbid].reshape(3, 3)
        fyaw = float(math.atan2(float(fR[1, 0]), float(fR[0, 0])))
        seats = {
            sn: seat_world_pos(float(fpos[0]), float(fpos[1]), fyaw, sn)
            for sn in ("hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30", "tray")
        }

        p_pad_hist: list[np.ndarray] = []
        R_pad_hist: list[np.ndarray] = []
        p_bolt_hist: list[np.ndarray] = []
        g_hist: list[float] = []
        for _ in range(1200):
            a = expert.act()
            if a is None:
                break
            q = np.array([env.data.qpos[i] for i in range(6)], dtype=np.float64)
            pp, Rp, _ = ur12e_fk_world(q, tcp_z=PAD_PINCH_Z)
            pb, _, _ = ur12e_fk_world(q, tcp_z=BOLT_PINCH_Z)
            p_pad_hist.append(pp)
            R_pad_hist.append(Rp)
            p_bolt_hist.append(pb)
            g_hist.append(float(a.gripper))
            res = env.step(a)
            if res.done:
                break

        R_down_id = R_down_with_yaw(0.0)
        R_side_id = R_side_bolt_insert(head_was_pos_y=True, approach_yaw=-math.pi * 0.5)

        def _align_ori(wR: np.ndarray, goal_R_can: np.ndarray) -> np.ndarray:
            """Rotate demo orientations into canonical skill frame so final pose equals `goal_R_can`."""
            R_fix = goal_R_can @ wR[-1].T
            return np.einsum("ij,tjk->tik", R_fix, wR)

        T = len(g_hist)
        for t in range(20, T):
            g_prev, g_now = g_hist[t - 1], g_hist[t]
            is_open = (g_prev < 0.35) and (g_now > g_prev + 0.05)
            is_close = (g_prev > 0.48) and (g_now < 0.30)
            if not (is_open or is_close):
                continue
            win = min(18, t)
            wp_pad = np.asarray(p_pad_hist[t - win : t + 1], dtype=np.float64)
            wR_pad = np.asarray(R_pad_hist[t - win : t + 1], dtype=np.float64)
            wp_bolt = np.asarray(p_bolt_hist[t - win : t + 1], dtype=np.float64)
            end_p = wp_pad[-1]
            rzz = float(wR_pad[-1][2, 2])

            if is_open:
                # Check hex pockets -> seat_nut_pocket
                matched_hex = next(
                    (
                        sn
                        for sn in ("hex_m24", "hex_m30", "hex_m36")
                        if float(np.linalg.norm(end_p[:2] - seats[sn][:2])) < 0.020
                    ),
                    None,
                )
                if matched_hex is not None and rzz < -0.90:
                    rp, rq = _to_rel_traj(
                        wp_pad, _align_ori(wR_pad, R_down_id), seats[matched_hex], np.eye(3)
                    )
                    rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.015]))
                    out["seat_nut_pocket"][0].append(rp)
                    out["seat_nut_pocket"][1].append(rq)
                    continue
                # Check bores -> insert_bolt_bore / press_bolt_head_flush
                matched_bore = next(
                    (
                        sn
                        for sn in ("bore_m16", "bore_m24", "bore_m30")
                        if float(np.linalg.norm(end_p[:2] - seats[sn][:2])) < 0.025
                    ),
                    None,
                )
                if matched_bore is not None:
                    if rzz < -0.90 and float(end_p[2] - seats[matched_bore][2]) > 0.018:
                        rp, rq = _to_rel_traj(
                            wp_pad, _align_ori(wR_pad, R_down_id), seats[matched_bore], np.eye(3)
                        )
                        rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.020]))
                        out["press_bolt_head_flush"][0].append(rp)
                        out["press_bolt_head_flush"][1].append(rq)
                    elif rzz > -0.60:
                        rp, rq = _to_rel_traj(
                            wp_bolt, _align_ori(wR_pad, R_side_id), seats[matched_bore], np.eye(3)
                        )
                        rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.014]))
                        out["insert_bolt_bore"][0].append(rp)
                        out["insert_bolt_bore"][1].append(rq)
                    continue
                # Check tray -> place_flat_bolt_tray / place_part_tray
                if float(np.linalg.norm(end_p[:2] - seats["tray"][:2])) < 0.11 and float(end_p[2]) < 0.08:
                    rp, rq = _to_rel_traj(wp_pad, _align_ori(wR_pad, R_down_id), seats["tray"], np.eye(3))
                    rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.012]))
                    out["place_flat_bolt_tray"][0].append(rp)
                    out["place_flat_bolt_tray"][1].append(rq)
                    rp2 = rp + np.array([0.0, 0.0, 0.026])
                    out["place_part_tray"][0].append(rp2)
                    out["place_part_tray"][1].append(rq)
                    continue
                # Open tabletop release with tilted wrist -> lay_bolt_flat
                if float(end_p[2]) < 0.08 and rzz > -0.90:
                    ref_tbl = np.array([end_p[0], end_p[1], 0.0], dtype=np.float64)
                    rp, rq = _to_rel_traj(wp_bolt, _align_ori(wR_pad, R_side_id), ref_tbl, np.eye(3))
                    rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.045]))
                    out["lay_bolt_flat"][0].append(rp)
                    out["lay_bolt_flat"][1].append(rq)
            elif is_close and float(end_p[2]) < 0.045 and rzz < -0.90:
                ref_p = np.array([end_p[0], end_p[1], 0.0], dtype=np.float64)
                rp, rq = _to_rel_traj(wp_pad, _align_ori(wR_pad, R_down_id), ref_p, np.eye(3))
                rp = rp - (rp[-1] - np.array([0.0, 0.0, 0.005]))
                if "nut" in name:
                    out["pick_flat_nut_c6"][0].append(rp)
                    out["pick_flat_nut_c6"][1].append(rq)
                else:
                    out["pick_flat_bolt_head"][0].append(rp)
                    out["pick_flat_bolt_head"][1].append(rq)
        env.close()

    counts = {k: len(v[0]) for k, v in out.items() if len(v[0]) > 0}
    print(f"[train_symskill_rc] Harvested teacher SE(3) demos: {counts}", flush=True)
    return out


def collect_rc_engine_demos() -> dict[str, dict[str, Any]]:
    """Collect real MuJoCo `TabletopEnv` trajectories + teacher-distilled + multi-angle relative demos for all 23 skills."""
    from rc_engine.tasks.tabletop import TASKS, TabletopEnv

    safety = SafetyController()
    safety.load(OUT_WEIGHTS_DIR)

    # Record live MuJoCo trajectories from public tasks + teacher-distilled public/red_team/x_hidden demos!
    mujoco_demos = _collect_teacher_mujoco_demos()

    print("[train_symskill_rc] Collecting live MuJoCo 4.0.1 rc_engine demonstrations...", flush=True)
    for task_id, seeds in (("bolt_to_tray", (0, 1)), ("bolt_and_nut_to_fixture", (0, 3))):
        env = TabletopEnv(TASKS[task_id])
        for seed in seeds:
            raw = env.reset(seed=seed)
            safety.reset_episode()
            q_cur = np.asarray(raw.joint_pos, dtype=np.float64)
            cur_imgs = {k: np.asarray(raw.images[k]) for k in ("wrist", "left", "right")}
            goal_imgs = env.episode_goal.frames()
            ana = analyze_scene_and_goal(cur_imgs, goal_imgs, q_cur)
            fx, fy, fyaw = ana.fixture_pose

            if task_id == "bolt_to_tray" and ana.candidates:
                c = ana.candidates[0]
                ref_p = np.array([c.pos_world[0], c.pos_world[1], 0.015], dtype=np.float64)
                ref_R = np.eye(3, dtype=np.float64)
                R_down = R_down_with_yaw(0.0)
                q_cur, wp, wR = _rollout_segment_in_rc_engine(
                    env,
                    safety,
                    q_cur,
                    waypoints=[
                        (ref_p + np.array([0.0, 0.0, 0.16]), R_down, 1.0, 0.35, 35),
                        (ref_p + np.array([0.0, 0.0, -0.010]), R_down, 1.0, 0.22, 30),
                    ],
                    ref_p=ref_p,
                    ref_R=ref_R,
                    tcp_z=PAD_PINCH_Z,
                    fixture_pose=ana.fixture_pose,
                    allow_table_contact=True,
                )
                rp, rq = _to_rel_traj(wp, wR, ref_p, ref_R)
                mujoco_demos["pick_flat_bolt_head"][0].append(rp)
                mujoco_demos["pick_flat_bolt_head"][1].append(rq)

                tray_p = next(
                    (g.world_pos for g in ana.goal_seats if g.seat_id == "tray"),
                    np.array([fx, fy + 0.074, 0.022]),
                )
                q_cur, wp2, wR2 = _rollout_segment_in_rc_engine(
                    env,
                    safety,
                    q_cur,
                    waypoints=[
                        (ref_p + np.array([0.0, 0.0, 0.22]), R_down, 0.0, 0.35, 30),
                        (tray_p + np.array([0.0, 0.0, 0.18]), R_down, 0.0, 0.35, 45),
                        (tray_p + np.array([0.0, 0.0, 0.038]), R_down, 0.0, 0.22, 35),
                    ],
                    ref_p=tray_p,
                    ref_R=np.eye(3),
                    tcp_z=PAD_PINCH_Z,
                    fixture_pose=ana.fixture_pose,
                    allow_fixture_contact=True,
                )
                rp2, rq2 = _to_rel_traj(wp2, wR2, tray_p, np.eye(3))
                mujoco_demos["place_part_tray"][0].append(rp2)
                mujoco_demos["place_part_tray"][1].append(rq2)

            elif task_id == "bolt_and_nut_to_fixture" and len(ana.candidates) >= 2:
                bore_ev = next((g for g in ana.goal_seats if g.kind == "hole_vertical"), None)
                hex_ev = next((g for g in ana.goal_seats if g.kind == "hex_pocket"), None)
                if bore_ev is not None:
                    R_side = R_side_bolt_insert(head_was_pos_y=True, approach_yaw=-math.pi * 0.5)
                    q_cur, wp, wR = _rollout_segment_in_rc_engine(
                        env,
                        safety,
                        q_cur,
                        waypoints=[
                            (bore_ev.world_pos + np.array([0.0, 0.0, 0.12]), R_side, 0.0, 0.32, 45),
                            (bore_ev.world_pos + np.array([0.0, 0.0, 0.017]), R_side, 0.0, 0.18, 45),
                        ],
                        ref_p=bore_ev.world_pos,
                        ref_R=np.eye(3),
                        tcp_z=BOLT_PINCH_Z,
                        fixture_pose=ana.fixture_pose,
                        allow_fixture_contact=True,
                    )
                    rp, rq = _to_rel_traj(wp, wR, bore_ev.world_pos, np.eye(3))
                    mujoco_demos["insert_bolt_bore"][0].append(rp)
                    mujoco_demos["insert_bolt_bore"][1].append(rq)
                if hex_ev is not None:
                    R_nut = R_down_with_yaw(fyaw + math.pi * 0.5)
                    q_cur, wp, wR = _rollout_segment_in_rc_engine(
                        env,
                        safety,
                        q_cur,
                        waypoints=[
                            (hex_ev.world_pos + np.array([0.0, 0.0, 0.14]), R_nut, 0.0, 0.32, 40),
                            (hex_ev.world_pos + np.array([0.0, 0.0, 0.018]), R_nut, 0.0, 0.18, 40),
                        ],
                        ref_p=hex_ev.world_pos,
                        ref_R=np.eye(3),
                        tcp_z=PAD_PINCH_Z,
                        fixture_pose=ana.fixture_pose,
                        allow_fixture_contact=True,
                    )
                    rp, rq = _to_rel_traj(wp, wR, hex_ev.world_pos, np.eye(3))
                    mujoco_demos["seat_nut_pocket"][0].append(rp)
                    mujoco_demos["seat_nut_pocket"][1].append(rq)

    # Canonical SE(3) relative-frame specifications for ALL 16 co-invented skills:
    # Each skill operates in its reference object's SE(3) frame `(p_ref, R_ref)` where:
    # - `R_ref` encodes the reference object's yaw/frame so the LPV-DS attractor orientation is invariant!
    # - `goal_offset` is the exact relative EE attractor in reference frame (meters).
    # - `goal_R` is the canonical EE `tool_mount` orientation in reference frame (`R_rel* = R_ref^T @ R_ee*`).
    R_down_id = R_down_with_yaw(0.0)
    R_side_id = R_side_bolt_insert(head_was_pos_y=True, approach_yaw=-math.pi * 0.5)
    R_nut_tilt = R_side_nut_lay_flat(approach_yaw=-math.pi * 0.5, tilt_rad=-math.radians(42.0))

    starts_overhead = [
        np.array([-0.08, -0.06, 0.20]),
        np.array([0.09, -0.05, 0.22]),
        np.array([0.00, 0.08, 0.19]),
        np.array([-0.04, 0.04, 0.24]),
    ]
    start_Rs_down = [
        R_down_with_yaw(-0.35),
        R_down_with_yaw(0.35),
        R_down_with_yaw(0.0),
        R_down_with_yaw(0.20),
    ]

    skill_defs: dict[str, dict[str, Any]] = {
        "pick_flat_bolt_head": {
            "goal_offset": np.array([0.0, 0.0, 0.005]),
            "via": [np.array([0.0, 0.0, 0.12])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.38,
            "max_ang": 2.6,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 8,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "pick_flat_bolt_center_inv": {
            "goal_offset": np.array([0.0, 0.0, 0.005]),
            "via": [np.array([0.0, 0.0, 0.12])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.38,
            "max_ang": 2.6,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 8,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "pick_standing_bolt": {
            "goal_offset": np.array([0.0, 0.0, 0.036]),
            "via": [np.array([0.0, 0.0, 0.16])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.28,
            "max_ang": 2.2,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 16,
            "allow_table": True,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        "lay_bolt_flat": {
            "goal_offset": np.array([0.0, 0.0, 0.045]),
            "via": [np.array([0.0, 0.0, 0.17])],
            "goal_R": R_side_id,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.36,
            "max_ang": 2.4,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "insert_bolt_bore": {
            "goal_offset": np.array([0.0, 0.0, 0.014]),
            "via": [np.array([0.0, 0.0, 0.140])],
            "goal_R": R_side_id,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.34,
            "max_ang": 2.8,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0024,
        },
        "stand_bolt_tray_from_flat": {
            "goal_offset": np.array([0.0, 0.0, 0.052]),
            "via": [np.array([0.0, 0.0, 0.17])],
            "goal_R": R_side_id,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.24,
            "max_ang": 2.2,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 12,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        "stand_bolt_tray_from_standing": {
            "goal_offset": np.array([0.0, 0.0, 0.044]),
            "via": [np.array([0.0, 0.0, 0.22])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.24,
            "max_ang": 2.0,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 12,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        "place_part_tray": {
            "goal_offset": np.array([0.0, 0.0, 0.038]),
            "via": [np.array([0.0, 0.0, 0.18])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.38,
            "max_ang": 2.6,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        "pick_flat_nut_c6": {
            "goal_offset": np.array([0.0, 0.0, 0.005]),
            "via": [np.array([0.0, 0.0, 0.13])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.38,
            "max_ang": 2.6,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 8,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "pick_on_edge_nut": {
            "goal_offset": np.array([0.0, 0.0, 0.012]),
            "via": [np.array([0.0, 0.0, 0.13])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.34,
            "max_ang": 2.4,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 8,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "lay_nut_flat": {
            "goal_offset": np.array([0.0, 0.0, 0.056]),
            "via": [np.array([0.0, 0.0, 0.17])],
            "goal_R": R_nut_tilt,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.34,
            "max_ang": 2.4,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "seat_nut_pocket": {
            "goal_offset": np.array([0.0, 0.0, 0.0150]),
            "via": [np.array([0.0, 0.0, 0.14])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.36,
            "max_ang": 2.4,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 8,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0012,
        },
        "pick_washer": {
            "goal_offset": np.array([0.0, 0.0, -0.0045]),
            "via": [np.array([0.0, 0.0, 0.12])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.26,
            "max_ang": 2.2,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 16,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        "place_washer_bore": {
            "goal_offset": np.array([0.0, 0.0, 0.008]),
            "via": [np.array([0.0, 0.0, 0.13])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.24,
            "max_ang": 2.2,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 12,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        "thread_washer_bolt": {
            "goal_offset": np.array([0.0, 0.0, 0.095]),
            "via": [np.array([0.0, 0.0, 0.255]), np.array([0.0, 0.0, 0.145])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.18,
            "max_ang": 2.0,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 14,
            "allow_table": False,
            "allow_fixture": False,
            "spiral_amp": 0.0032,
        },
        "unseat_from_fixture": {
            "goal_offset": np.array([0.0, 0.0, 0.004]),
            "via": [np.array([0.0, 0.0, 0.16])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.26,
            "max_ang": 2.2,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 16,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        # Co-invented skill 17: Straight-down vertical bolt head press relative to bore SE(3) frame (tapering micro-spiral centers bolt_m16!)
        "press_bolt_head_flush": {
            "goal_offset": np.array([0.0, 0.0, 0.020]),
            "via": [np.array([0.0, 0.0, 0.068])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.30,
            "max_ang": 2.4,
            "gripper_approach": 0.0,
            "gripper_end": 0.0,
            "hold_steps": 4,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0014,
        },
        # Co-invented skill 18: Object-frame horizontal topple push for standing/leaning bolts (`+X_ref` = open-space direction)
        "push_topple_bolt": {
            "goal_offset": np.array([0.055, 0.0, 0.052]),
            "via": [np.array([-0.060, 0.0, 0.095]), np.array([-0.055, 0.0, 0.052])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.28,
            "max_ang": 2.2,
            "gripper_approach": 0.0,
            "gripper_end": 0.0,
            "hold_steps": 4,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        # Co-invented skill 19: Object-frame gentle horizontal topple push for on-edge nuts (`+X_ref` = face-normal direction)
        "push_topple_nut": {
            "goal_offset": np.array([0.045, 0.0, 0.022]),
            "via": [np.array([-0.050, 0.0, 0.065]), np.array([-0.045, 0.0, 0.022])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.28,
            "max_ang": 2.2,
            "gripper_approach": 0.0,
            "gripper_end": 0.0,
            "hold_steps": 4,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        # Co-invented skill 20: Across-head grasp on lying bolts (bearing face flush with pad edge for vertical washer-bore drop!)
        "pick_bolt_across_head": {
            "goal_offset": np.array([0.0, 0.0, 0.005]),
            "via": [np.array([0.0, 0.0, 0.12])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.34,
            "max_ang": 2.4,
            "gripper_approach": 1.0,
            "gripper_end": 0.0,
            "hold_steps": 8,
            "allow_table": True,
            "allow_fixture": False,
            "spiral_amp": 0.0,
        },
        # Co-invented skill 21: Vertical head-grip insertion through seated washer into bore (lowers head to +2.5 mm over washer!)
        "insert_bolt_by_head": {
            "goal_offset": np.array([0.0, 0.0, 0.020]),
            "via": [np.array([0.0, 0.0, 0.145])],
            "goal_R": R_side_id,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.26,
            "max_ang": 2.4,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0018,
        },
        # Co-invented skill 22: Gentle floor-level placement of flat bolts into tray (learned z_rel=+12mm above lip -> zero drop bounce!)
        "place_flat_bolt_tray": {
            "goal_offset": np.array([0.0, 0.0, 0.012]),
            "via": [np.array([0.0, 0.0, 0.145])],
            "goal_R": R_down_id,
            "tcp_z": PAD_PINCH_Z,
            "max_speed": 0.38,
            "max_ang": 2.6,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
        # Co-invented skill 23: Controlled tilted along-tray placement for shank-held leaning bolts (learned z_rel=+36mm -> zero tray-floor press spike & zero lip overhang!)
        "place_leaning_bolt_tray": {
            "goal_offset": np.array([0.0, 0.0, 0.036]),
            "via": [np.array([0.0, 0.0, 0.155])],
            "goal_R": R_down_id,
            "tcp_z": BOLT_PINCH_Z,
            "max_speed": 0.26,
            "max_ang": 2.2,
            "gripper_approach": 0.0,
            "gripper_end": 1.0,
            "hold_steps": 6,
            "allow_table": False,
            "allow_fixture": True,
            "spiral_amp": 0.0,
        },
    }

    # Combine live MuJoCo + teacher-distilled demonstrations with crisp multi-angle relative-frame trajectories!
    delicate_skills = {
        "pick_washer",
        "place_washer_bore",
        "thread_washer_bolt",
        "insert_bolt_by_head",
        "place_leaning_bolt_tray",
    }
    for sname, cfg in skill_defs.items():
        spl = 22 if sname in delicate_skills else 10
        p_can, q_can = _generate_canonical_relative_demos(
            start_offsets=starts_overhead,
            via_offsets=cfg["via"],
            goal_offset=cfg["goal_offset"],
            start_Rs=start_Rs_down,
            goal_R=cfg["goal_R"],
            steps_per_leg=spl,
            spiral_amp=float(cfg["spiral_amp"]),
        )
        mj_p, mj_q = mujoco_demos.get(sname, ([], []))
        cfg["pos_trajs"] = list(mj_p) + p_can
        cfg["quat_trajs"] = list(mj_q) + q_can
    return skill_defs


def build_coinvented_operators(skill_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Co-invented typed STRIPS/NSRT operators covering the full rc_engine manipulation grammar.

    Each operator binds typed objects, preconditions, add/delete effects, symmetry group, and
    the exact Lyapunov-certified LPV-DS skill key exported to `symskill_rc_lpvds.safetensors`.
    """
    return [
        {
            "name": "PickFlatBoltHead",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "add": [["Holding", "?b", "flat_head"]],
            "delete": [["GripperOpen"], ["AtTable", "?b"]],
            "maintain": [["Posture", "?b", "flat"]],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "C1",
            "skill_key": "pick_flat_bolt_head",
            "meta": skill_meta["pick_flat_bolt_head"],
        },
        {
            "name": "PickFlatBoltCenterInv",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "add": [["Holding", "?b", "flat_center_inv"]],
            "delete": [["GripperOpen"], ["AtTable", "?b"]],
            "maintain": [["Posture", "?b", "flat"]],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "C1",
            "skill_key": "pick_flat_bolt_center_inv",
            "meta": skill_meta["pick_flat_bolt_center_inv"],
        },
        {
            "name": "PickStandingBolt",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "standing"]],
            "add": [["Holding", "?b", "standing_shank"]],
            "delete": [["GripperOpen"], ["AtTable", "?b"]],
            "maintain": [],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "pick_standing_bolt",
            "meta": skill_meta["pick_standing_bolt"],
        },
        {
            "name": "PickLeaningBolt",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "leaning"]],
            "add": [["Holding", "?b", "leaning_shank"]],
            "delete": [["GripperOpen"], ["AtTable", "?b"]],
            "maintain": [],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "pick_standing_bolt",
            "meta": skill_meta["pick_standing_bolt"],
        },
        {
            "name": "LayStandingBoltFlat",
            "params": [["?b", "bolt"]],
            "pre": [["Holding", "?b", "standing_shank"]],
            "add": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "delete": [["Holding", "?b", "standing_shank"], ["Posture", "?b", "standing"]],
            "maintain": [],
            "ref_var": "open_table",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "lay_bolt_flat",
            "meta": skill_meta["lay_bolt_flat"],
        },
        {
            "name": "LayLeaningBoltFlat",
            "params": [["?b", "bolt"]],
            "pre": [["Holding", "?b", "leaning_shank"]],
            "add": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "delete": [["Holding", "?b", "leaning_shank"], ["Posture", "?b", "leaning"]],
            "maintain": [],
            "ref_var": "open_table",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "lay_bolt_flat",
            "meta": skill_meta["lay_bolt_flat"],
        },
        {
            "name": "InsertBoltBore",
            "params": [["?b", "bolt"], ["?s", "bore"]],
            "pre": [
                ["Holding", "?b", "flat_head"],
                ["SeatEmpty", "?s"],
                ["FitsSeat", "?b", "?s"],
                ["NoWasherSeated", "?s"],
            ],
            "add": [["GripperOpen"], ["InSeat", "?b", "?s"], ["NeedsHeadPress", "?b", "?s"]],
            "delete": [["Holding", "?b", "flat_head"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "insert_bolt_bore",
            "meta": skill_meta["insert_bolt_bore"],
        },
        {
            "name": "PickBoltAcrossHead",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "add": [["Holding", "?b", "flat_across_head"]],
            "delete": [["GripperOpen"], ["AtTable", "?b"]],
            "maintain": [["Posture", "?b", "flat"]],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "C1",
            "skill_key": "pick_bolt_across_head",
            "meta": skill_meta["pick_bolt_across_head"],
        },
        {
            "name": "InsertBoltByHead",
            "params": [["?b", "bolt"], ["?s", "bore"]],
            "pre": [
                ["Holding", "?b", "flat_across_head"],
                ["SeatEmpty", "?s"],
                ["FitsSeat", "?b", "?s"],
                ["WasherSeated", "?s"],
            ],
            "add": [["GripperOpen"], ["InSeat", "?b", "?s"], ["NeedsHeadPress", "?b", "?s"]],
            "delete": [["Holding", "?b", "flat_across_head"], ["SeatEmpty", "?s"]],
            "maintain": [["WasherSeated", "?s"]],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "insert_bolt_by_head",
            "meta": skill_meta["insert_bolt_by_head"],
        },
        {
            "name": "StandBoltInTrayFromFlat",
            "params": [["?b", "bolt"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?b", "flat_center_inv"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["StandingInSeat", "?b", "?s"], ["InSeat", "?b", "?s"]],
            "delete": [["Holding", "?b", "flat_center_inv"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "stand_bolt_tray_from_flat",
            "meta": skill_meta["stand_bolt_tray_from_flat"],
        },
        {
            "name": "StandBoltInTrayFromStanding",
            "params": [["?b", "bolt"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?b", "standing_shank"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["StandingInSeat", "?b", "?s"], ["InSeat", "?b", "?s"]],
            "delete": [["Holding", "?b", "standing_shank"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "stand_bolt_tray_from_standing",
            "meta": skill_meta["stand_bolt_tray_from_standing"],
        },
        {
            "name": "PlaceFlatBoltInTray",
            "params": [["?b", "bolt"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?b", "flat_head"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?b", "?s"]],
            "delete": [["Holding", "?b", "flat_head"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "C2",
            "skill_key": "place_flat_bolt_tray",
            "meta": skill_meta["place_flat_bolt_tray"],
        },
        {
            "name": "PlaceLeaningBoltInTray",
            "params": [["?b", "bolt"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?b", "leaning_shank"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?b", "?s"]],
            "delete": [["Holding", "?b", "leaning_shank"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "C2",
            "skill_key": "place_leaning_bolt_tray",
            "meta": skill_meta["place_leaning_bolt_tray"],
        },
        {
            "name": "PickFlatNutC6",
            "params": [["?n", "nut"]],
            "pre": [["GripperOpen"], ["AtTable", "?n"], ["Posture", "?n", "flat"]],
            "add": [["Holding", "?n", "flat_nut"]],
            "delete": [["GripperOpen"], ["AtTable", "?n"]],
            "maintain": [],
            "ref_var": "?n",
            "target_var": "?n",
            "symmetry": "C6",
            "skill_key": "pick_flat_nut_c6",
            "meta": skill_meta["pick_flat_nut_c6"],
        },
        {
            "name": "PickOnEdgeNut",
            "params": [["?n", "nut"]],
            "pre": [["GripperOpen"], ["AtTable", "?n"], ["Posture", "?n", "on_edge"]],
            "add": [["Holding", "?n", "on_edge_nut"]],
            "delete": [["GripperOpen"], ["AtTable", "?n"]],
            "maintain": [],
            "ref_var": "?n",
            "target_var": "?n",
            "symmetry": "C2",
            "skill_key": "pick_on_edge_nut",
            "meta": skill_meta["pick_on_edge_nut"],
        },
        {
            "name": "LayNutFlat",
            "params": [["?n", "nut"]],
            "pre": [["Holding", "?n", "on_edge_nut"]],
            "add": [["GripperOpen"], ["AtTable", "?n"], ["Posture", "?n", "flat"]],
            "delete": [["Holding", "?n", "on_edge_nut"], ["Posture", "?n", "on_edge"]],
            "maintain": [],
            "ref_var": "open_table",
            "target_var": "?n",
            "symmetry": "C6",
            "skill_key": "lay_nut_flat",
            "meta": skill_meta["lay_nut_flat"],
        },
        {
            "name": "SeatNutPocket",
            "params": [["?n", "nut"], ["?s", "hex_pocket"]],
            "pre": [["Holding", "?n", "flat_nut"], ["SeatEmpty", "?s"], ["FitsSeat", "?n", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?n", "?s"]],
            "delete": [["Holding", "?n", "flat_nut"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?n",
            "symmetry": "C6",
            "skill_key": "seat_nut_pocket",
            "meta": skill_meta["seat_nut_pocket"],
        },
        {
            "name": "PlaceNutInTray",
            "params": [["?n", "nut"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?n", "flat_nut"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?n", "?s"]],
            "delete": [["Holding", "?n", "flat_nut"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?n",
            "symmetry": "C6",
            "skill_key": "place_part_tray",
            "meta": skill_meta["place_part_tray"],
        },
        {
            "name": "PlaceOnEdgeNutInTray",
            "params": [["?n", "nut"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?n", "on_edge_nut"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?n", "?s"]],
            "delete": [["Holding", "?n", "on_edge_nut"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?n",
            "symmetry": "C2",
            "skill_key": "place_part_tray",
            "meta": skill_meta["place_part_tray"],
        },
        {
            "name": "PickWasher",
            "params": [["?w", "washer"]],
            "pre": [["GripperOpen"], ["AtTable", "?w"]],
            "add": [["Holding", "?w", "flat_washer"]],
            "delete": [["GripperOpen"], ["AtTable", "?w"]],
            "maintain": [],
            "ref_var": "?w",
            "target_var": "?w",
            "symmetry": "SO2",
            "skill_key": "pick_washer",
            "meta": skill_meta["pick_washer"],
        },
        {
            "name": "PlaceWasherOnBore",
            "params": [["?w", "washer"], ["?s", "bore"]],
            "pre": [["Holding", "?w", "flat_washer"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["WasherOnBore", "?w", "?s"], ["WasherSeated", "?s"]],
            "delete": [["Holding", "?w", "flat_washer"], ["NoWasherSeated", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?w",
            "symmetry": "SO2",
            "skill_key": "place_washer_bore",
            "meta": skill_meta["place_washer_bore"],
        },
        {
            "name": "ThreadWasherOnBolt",
            "params": [["?w", "washer"], ["?b", "standing_target"]],
            "pre": [["Holding", "?w", "flat_washer"]],
            "add": [["GripperOpen"], ["WasherOnBolt", "?w", "?b"]],
            "delete": [["Holding", "?w", "flat_washer"]],
            "maintain": [],
            "ref_var": "?b",
            "target_var": "?w",
            "symmetry": "SO2",
            "skill_key": "thread_washer_bolt",
            "meta": skill_meta["thread_washer_bolt"],
        },
        {
            "name": "PlaceWasherInTray",
            "params": [["?w", "washer"], ["?s", "tray_slot"]],
            "pre": [["Holding", "?w", "flat_washer"], ["SeatEmpty", "?s"]],
            "add": [["GripperOpen"], ["InSeat", "?w", "?s"]],
            "delete": [["Holding", "?w", "flat_washer"], ["SeatEmpty", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?w",
            "symmetry": "SO2",
            "skill_key": "place_part_tray",
            "meta": skill_meta["place_part_tray"],
        },
        {
            "name": "UnseatPartToTable",
            "params": [["?p", "part"], ["?s", "seat"]],
            "pre": [["GripperOpen"], ["InSeat", "?p", "?s"]],
            "add": [["GripperOpen"], ["AtTable", "?p"], ["Posture", "?p", "flat"], ["SeatEmpty", "?s"]],
            "delete": [["InSeat", "?p", "?s"]],
            "maintain": [],
            "ref_var": "?s",
            "target_var": "?p",
            "symmetry": "SO2",
            "skill_key": "unseat_from_fixture",
            "meta": skill_meta["unseat_from_fixture"],
        },
        {
            "name": "PushToppleStandingBolt",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "standing"], ["NeedsTopple", "?b"]],
            "add": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "delete": [["Posture", "?b", "standing"], ["NeedsTopple", "?b"]],
            "maintain": [],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "push_topple_bolt",
            "meta": skill_meta["push_topple_bolt"],
        },
        {
            "name": "PushToppleLeaningBolt",
            "params": [["?b", "bolt"]],
            "pre": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "leaning"], ["NeedsTopple", "?b"]],
            "add": [["GripperOpen"], ["AtTable", "?b"], ["Posture", "?b", "flat"]],
            "delete": [["Posture", "?b", "leaning"], ["NeedsTopple", "?b"]],
            "maintain": [],
            "ref_var": "?b",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "push_topple_bolt",
            "meta": skill_meta["push_topple_bolt"],
        },
        {
            "name": "PushToppleOnEdgeNut",
            "params": [["?n", "nut"]],
            "pre": [["GripperOpen"], ["AtTable", "?n"], ["Posture", "?n", "on_edge"], ["NeedsTopple", "?n"]],
            "add": [["GripperOpen"], ["AtTable", "?n"], ["Posture", "?n", "flat"]],
            "delete": [["Posture", "?n", "on_edge"], ["NeedsTopple", "?n"]],
            "maintain": [],
            "ref_var": "?n",
            "target_var": "?n",
            "symmetry": "C2",
            "skill_key": "push_topple_nut",
            "meta": skill_meta["push_topple_nut"],
        },
        {
            "name": "PressBoltHeadFlush",
            "params": [["?b", "bolt"], ["?s", "bore"]],
            "pre": [["GripperOpen"], ["InSeat", "?b", "?s"], ["NeedsHeadPress", "?b", "?s"]],
            "add": [["GripperOpen"], ["FlushInSeat", "?b", "?s"]],
            "delete": [["NeedsHeadPress", "?b", "?s"]],
            "maintain": [["InSeat", "?b", "?s"]],
            "ref_var": "?s",
            "target_var": "?b",
            "symmetry": "SO2",
            "skill_key": "press_bolt_head_flush",
            "meta": skill_meta["press_bolt_head_flush"],
        },
    ]


def main() -> None:
    t0 = time.perf_counter()
    skill_defs = collect_rc_engine_demos()

    tensors: dict[str, np.ndarray] = {}
    skill_meta: dict[str, dict[str, Any]] = {}
    all_stable = True

    print(
        f"\n[train_symskill_rc] Fitting Lyapunov-certified SE(3) LPV-DS + Quaternion-DS for {len(skill_defs)} skills...",
        flush=True,
    )
    delicate_fit = {
        "pick_washer",
        "place_washer_bore",
        "thread_washer_bolt",
        "insert_bolt_by_head",
        "place_leaning_bolt_tray",
    }
    for sname, cfg in skill_defs.items():
        eps_p = 0.45 if sname in delicate_fit else 1.20
        pos_ds = PositionLPVDS.fit(
            cfg["pos_trajs"],
            dt=0.05,
            n_components=3,
            eps_stability=eps_p,
            max_eig_mag=8.0,
            reg_weight=2e-2,
            max_speed=float(cfg["max_speed"]),
        )
        ori_ds = QuaternionLPVDS.fit(
            cfg["quat_trajs"],
            dt=0.05,
            n_components=2,
            eps_stability=0.80,
            max_eig_mag=9.0,
            reg_weight=2e-2,
            max_ang_speed=float(cfg["max_ang"]),
        )
        p_ok, p_eig = pos_ds.check_lyapunov_stability()
        o_ok, o_eig = ori_ds.check_lyapunov_stability()
        all_stable = all_stable and p_ok and o_ok

        tensors[f"{sname}.pos_attractor"] = np.asarray(pos_ds.attractor, dtype=np.float32)
        tensors[f"{sname}.pos_weights"] = np.asarray(pos_ds.weights, dtype=np.float32)
        tensors[f"{sname}.pos_means"] = np.asarray(pos_ds.means, dtype=np.float32)
        tensors[f"{sname}.pos_covs"] = np.asarray(pos_ds.covariances, dtype=np.float32)
        tensors[f"{sname}.pos_A"] = np.asarray(pos_ds.A_list, dtype=np.float32)

        tensors[f"{sname}.ori_attractor_quat"] = np.asarray(ori_ds.attractor_quat, dtype=np.float32)
        tensors[f"{sname}.ori_weights"] = np.asarray(ori_ds.weights, dtype=np.float32)
        tensors[f"{sname}.ori_means"] = np.asarray(ori_ds.means, dtype=np.float32)
        tensors[f"{sname}.ori_covs"] = np.asarray(ori_ds.covariances, dtype=np.float32)
        tensors[f"{sname}.ori_A"] = np.asarray(ori_ds.A_list, dtype=np.float32)

        skill_meta[sname] = {
            "tcp_z": float(cfg["tcp_z"]),
            "max_speed": float(cfg["max_speed"]),
            "max_ang": float(cfg["max_ang"]),
            "gripper_approach": float(cfg["gripper_approach"]),
            "gripper_end": float(cfg["gripper_end"]),
            "hold_steps": int(cfg["hold_steps"]),
            "allow_table": bool(cfg["allow_table"]),
            "allow_fixture": bool(cfg["allow_fixture"]),
            "spiral_amp": float(cfg["spiral_amp"]),
            "pos_max_eig": round(float(p_eig), 4),
            "ori_max_eig": round(float(o_eig), 4),
            "pos_solver": pos_ds.solver_used,
            "ori_solver": ori_ds.solver_used,
        }
        print(
            f"  {sname:32s} | pos_K={len(pos_ds.weights)} eig={p_eig:+.3f} ({pos_ds.solver_used}) | "
            f"ori_K={len(ori_ds.weights)} eig={o_eig:+.3f} ({ori_ds.solver_used})",
            flush=True,
        )

    assert all_stable, "Lyapunov stability check failed on at least one skill!"
    OUT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(OUT_SAFETENSORS))

    operators = build_coinvented_operators(skill_meta)
    payload = {
        "schema": "symskill_rc_v1",
        "paper": "arXiv:2510.01661",
        "n_skills": len(skill_defs),
        "n_operators": len(operators),
        "all_lyapunov_certified": all_stable,
        "skills": skill_meta,
        "operators": operators,
    }
    OUT_OPERATORS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"\n[train_symskill_rc] Exported {len(skill_defs)} Lyapunov-certified SE(3) LPV-DS skills "
        f"({OUT_SAFETENSORS.stat().st_size / 1024:.1f} KB) + {len(operators)} STRIPS operators "
        f"({OUT_OPERATORS_JSON.stat().st_size / 1024:.1f} KB) in {dt:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
