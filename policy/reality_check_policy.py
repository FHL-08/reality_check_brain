"""Official Reality Check Competition Policy (Schema v3, 100% Offline, Unified Closed-Loop Pipeline).

Composes all four architectural pillars locally inside the judged container (zero shortcuts, zero network):
1. Multi-View 3D CV Perception (`policy/perception.py`):
   - Wrist-camera 3D fixture CAD silhouette IoU localization (±0.8 mm, ±0.2 deg) + side-camera 4-DOF pose fit.
   - 3-view (`wrist` + `right` + `left`) goal-diff seat occupancy + moving part + blocker + leaning-bolt detection.
   - Closed-loop wrist-camera part refinement with exact hex-head vs shank localization and 3D arm/fixture occlusion masks.
2. Offline Local VLM Scene Reasoner (`policy/local_vlm.py`):
   - Loads `Qwen/Qwen3-VL-8B-Instruct` offline from `/weights/qwen3_vl/` (SDPA, BF16), sending 4 full-res images
     (`cur.right` SoM `[1]..[K]` + `goal.right`, `goal.left`, `goal.wrist` with cyan-verified seat labels)
     to ground ANY unknown hidden task instruction & ordering against 3D geometric goal occupancy.
3. Unified Closed-Loop SymSkill Runtime (`policy/symskill_runtime.py`):
   - Typed STRIPS/A* TAMP planner + Lyapunov-certified SE(3) LPV-DS & Quaternion-DS skills, Bayesian belief-space
     monitoring, measured-state impedance contact search, and persistent 2-view goal-image feedback.
4. Offline VPP-VC SCA Safety Filter (`policy/kinematics_safety.py`):
   - 4-layer VPP-TC Self-Collision Avoidance Transformer (`ur12e_sca_viability.safetensors`, strict=True) +
     Whole-Body Bernstein SDF (`ur12e_link_sdfs.safetensors`) enforcing all UR12e limits with zero protective stops.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np
from rc_sdk.policy import Policy

from policy.kinematics_safety import (
    CAM_H,
    CAM_W,
    HOME_Q,
    PAD_PINCH_Z,
    R_down_with_yaw,
    SafetyController,
    cam_pose_and_fovy,
    project_world_to_cam,
    resolve_weights_dir,
    seat_world_pos,
    set_speed_caps,
    ur12e_fk_world,
)
from policy.foundation_vision import OfflineDINOv2Diff, OfflineSAM2Segmenter
from policy.keypoint_perception import PARTS as KP_PARTS, KeypointSceneEstimator, part_metric_size_m
from policy.local_vlm import (
    LocalVLMReasoner,
    _detect_instruction_seat_order,
    _kp_fixture_seat_map,
    _wants_standing_bolt_goal,
)
from policy.perception import (
    DetectedCandidate,
    OfflineDepthEstimator,
    SceneAnalysis,
    analyze_scene_and_goal,
    decode_rgb,
    fit_fixture_from_wrist,
    is_inside_fixture_aabb,
)
from policy.symskill_runtime import SymSkillEpisodeExecutor, SymSkillLibraryRuntime

# Re-export helpers used by diagnostics / scripts
_fit_fixture_from_wrist = fit_fixture_from_wrist

_ORDER_WORDS = re.compile(r"\b(then|first|after|before|finally)\b")


def _washer_before_bolt(plan: list[Any]) -> list[Any]:
    """Physical invariant: a washer bound for a bore MUST be placed before a bolt bound for that SAME bore."""
    out = list(plan)
    for w in [p for p in out if p.seat_kind == "washer_on_hole"]:
        wi = next(i for i, p in enumerate(out) if p is w)
        bi = next((i for i, p in enumerate(out) if p.seat_kind == "hole_vertical" and p.seat_id == w.seat_id), None)
        if bi is not None and bi < wi:
            out.insert(bi, out.pop(wi))
    return out


def _order_plan(plan: list[Any], instruction: str) -> list[Any]:
    """Order VLM/geometric plan steps (Zeus INSTRUCTION_ORDER + BOLT_FIRST + washer_before_bolt).

    - Blocker clears ALWAYS come first.
    - If an explicit order word (`first/then/after/before/finally`) is present, follow exact chronological
      `(seat_id, seat_kind)` order from `_detect_instruction_seat_order(instruction)` (falling back to `seat_kind`).
    - Otherwise (unordered tasks), keep `washer_on_hole` before `hole_vertical`, and `hole_vertical` before `hex_pocket`!
    - Always enforce `_washer_before_bolt` on any shared bore (a washer can never go under an already-seated bolt).
    """
    if len(plan) <= 1:
        return plan
    if _ORDER_WORDS.search(instruction.lower()):
        said_pairs = _detect_instruction_seat_order(instruction)
        said_kinds = [k for _, k in said_pairs]

        def _ord_key(p: Any) -> int:
            if p.is_blocker_clear:
                return -1
            pair = (p.seat_id, p.seat_kind)
            if pair in said_pairs:
                return said_pairs.index(pair)
            if p.seat_kind in said_kinds:
                return said_kinds.index(p.seat_kind)
            return len(said_pairs)

        return _washer_before_bolt(sorted(plan, key=_ord_key))
    prio = {"washer_on_hole": 0, "washer_on_bolt": 0, "hole_vertical": 1, "hex_pocket": 2, "tray": 3}
    return _washer_before_bolt(sorted(plan, key=lambda p: -1 if p.is_blocker_clear else prio.get(p.seat_kind, 4)))


def _order_plan_for_source(plan: list[Any], instruction: str, source: str) -> list[Any]:
    if source == "composer":
        return _order_plan(plan, instruction)
    blocker_clears = [p for p in plan if p.is_blocker_clear]
    placements = [p for p in plan if not p.is_blocker_clear]
    return _washer_before_bolt(blocker_clears + placements)


def _apply_standing_pose_policy(
    plan: list[Any],
    instruction: str,
    source: str,
    goal_seats: list[Any],
) -> list[Any]:
    if source == "vlm":
        return plan
    tray_ev = next((e for e in goal_seats if e.seat_id == "tray"), None)
    goal_tray_standing = bool(tray_ev is not None and tray_ev.goal_pose == "standing")
    allow_standing = _wants_standing_bolt_goal(instruction) or goal_tray_standing
    for placement in plan:
        if (not allow_standing) or placement.seat_kind != "tray":
            placement.goal_pose = "default"
    return plan


class ActDeadline:
    """Response-time guard: runs `/act` in a worker thread with a soft deadline, holding current gripper if slow."""

    def __init__(self, seconds: float = 12.0) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.seconds = seconds
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy: Any = None
        self.grip: float = 1.0

    def call(self, fn: Any, obs: dict[str, Any]) -> dict[str, Any]:
        from concurrent.futures import TimeoutError as Late

        hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": self.grip}
        if self.busy is not None and not self.busy.done():
            return hold
        fut = self.pool.submit(fn, obs)
        try:
            out = fut.result(timeout=self.seconds)
        except Late:
            self.busy = fut
            print(f"[policy] /act passed {self.seconds:g} s at step {obs.get('step')}; holding grip={self.grip:.2f}", flush=True)
            return hold
        acts = out.get("actions") or [out]
        if acts and "gripper" in acts[-1]:
            self.grip = float(acts[-1]["gripper"])
        return out


def _needs_blind_zone_scan(analysis: SceneAnalysis, instruction: str) -> bool:
    """Detect when a required part is likely hidden in the static side cameras' geometric blind spot (x~0.93, y~-0.34).

    Triggers ONLY when:
    1) KeypointNet detects a high-confidence part seated in a fixture bore/pocket in the GOAL image (empty at t=0)
       whose kind matches the instruction and whose `part_id` is NOT yet found anywhere in `analysis.kp_parts`, OR
    2) The positive (non-negated) clauses of the instruction require a part kind/count missing from `analysis.candidates`
       (including comparative/multi-part counts or when only tiny clutter-size nuts are visible).
    """
    kp_cur = getattr(analysis, "kp_parts", None) or []
    kp_goal = getattr(analysis, "kp_goal_parts", None) or []
    cur_pids = {str(getattr(p, "part_id", "")) for p in kp_cur}
    cur_kinds = {c.est_kind for c in analysis.candidates}

    inst_l = instruction.lower()
    # Strip negated phrases ONLY within each sentence (never discard a later sentence after "without moving it."!)
    pos_sents: list[str] = []
    for sent in re.split(r"[.!?;]+", inst_l):
        s_clean = re.split(r"\b(?:leave|without|do not|don't|ignore|keep .* empty)\b", sent)[0].strip()
        if s_clean:
            pos_sents.append(s_clean)
    pos_inst = " . ".join(pos_sents)

    asks_bolt = bool(re.search(r"\b(?:bolt|screw)s?\b", pos_inst))
    asks_nut = bool(re.search(r"\b(?:nut)s?\b", pos_inst))
    asks_washer = bool(re.search(r"\b(?:washer|ring)s?\b", pos_inst))

    if kp_goal:
        cur_occ = {s for _, _, s in _kp_fixture_seat_map(kp_cur, analysis.fixture_pose, min_conf=0.65)}
        cur_washers = sum(1 for c in analysis.candidates if c.est_kind == "washer")
        goal_washers = 0
        for g_pid, _g_st, g_seat in _kp_fixture_seat_map(kp_goal, analysis.fixture_pose, min_conf=0.72):
            if g_seat in cur_occ:
                continue
            # A washer seated on a bore can look like a small bolt head in goal_kp; never treat it as a missing bolt
            # when the instruction asks for washer(s) and never mentions bolts!
            if g_pid.startswith("washer_") or (g_pid.startswith("bolt_") and g_seat.startswith("B") and asks_washer and not asks_bolt):
                goal_washers += 1
            elif g_pid not in cur_pids:
                return True
        if goal_washers > cur_washers:
            return True

    if asks_washer and "washer" not in cur_kinds:
        return True
    if asks_nut and "nut" not in cur_kinds:
        return True
    if asks_bolt and "bolt" not in cur_kinds:
        # Ignore static standing bolt when instruction asks for washer on bolt
        if not any(getattr(p, "kind", "") == "bolt" for p in kp_cur):
            return True

    # Multi-part / comparative count checks (e.g. "short bolt ... longer bolt" with only 1 bolt visible in static cams)
    n_bolts = sum(1 for c in analysis.candidates if c.est_kind == "bolt")
    n_nuts = sum(1 for c in analysis.candidates if c.est_kind == "nut")
    n_washers = sum(1 for c in analysis.candidates if c.est_kind == "washer")
    if asks_bolt and n_bolts < 2:
        # Never treat "over the standing bolt so it rests on the bolt head" (washer-on-bolt) as asking for 2 bolts!
        inst_no_head = re.sub(r"\bbolt\s+heads?\b", "head", pos_inst)
        bolt_mentions = len(re.findall(r"\b(?:bolt|screw)s?\b", inst_no_head))
        if (
            bolt_mentions >= 2
            or bool(re.search(r"\b(?:both|two|three|all|each)\b[^.]{0,24}\b(?:bolt|screw)s?\b", inst_no_head))
            or bool(re.search(r"\b(?:bolts|screws)\b", inst_no_head))
        ):
            return True
    if asks_nut and n_nuts < 2:
        nut_mentions = len(re.findall(r"\b(?:nut)s?\b", pos_inst))
        if (
            nut_mentions >= 2
            or bool(re.search(r"\b(?:both|two|three|all|each)\b[^.]{0,24}\b(?:nut)s?\b", pos_inst))
            or bool(re.search(r"\b(?:nuts)\b", pos_inst))
        ):
            return True
    if asks_washer and n_washers < 2:
        if bool(re.search(r"\b(?:both|two|three|all|each)\b[^.]{0,24}\b(?:washer|ring)s?\b", pos_inst)) or bool(re.search(r"\b(?:washers|rings)\b", pos_inst)):
            return True
    # Clutter-only nut guard: if instruction asks for a nut (especially for a hex pocket, or when only a single
    # tiny nut_m12/m16/m20 is visible alongside other clutter) and no M24/M30/M36 nut is visible yet, scan!
    if asks_nut and n_nuts >= 1:
        nut_pids = [getattr(c, "kp_part_id", None) for c in analysis.candidates if c.est_kind == "nut"]
        asks_pocket = bool(re.search(r"\b(?:pocket|recess|hex)\b", pos_inst))
        if nut_pids and all(pid in ("nut_m12", "nut_m16", "nut_m20") for pid in nut_pids):
            if asks_pocket or (n_nuts == 1 and len(analysis.candidates) >= 3 and "nut_m12" in nut_pids):
                return True
    return False


def _merge_blind_zone_parts(analysis: SceneAnalysis, scan_parts: list[Any]) -> tuple[SceneAnalysis, int]:
    """Merge newly discovered blind-zone KeypointNet detections into `SceneAnalysis` cleanly."""
    fx, fy, fyaw = analysis.fixture_pose
    tray_xy = seat_world_pos(fx, fy, fyaw, "tray")[:2]
    p_r, R_r, fovy_r = cam_pose_and_fovy("right")
    cands = list(analysis.candidates)
    kp_parts = list(getattr(analysis, "kp_parts", None) or [])
    added = 0
    for p in scan_parts:
        if float(getattr(p, "confidence", 0.0)) < 0.40:
            continue
        if is_inside_fixture_aabb(p.pos[:2], analysis.fixture_pose, margin=0.015):
            continue
        if any(math.hypot(float(p.pos[0] - c.pos_world[0]), float(p.pos[1] - c.pos_world[1])) < 0.045 for c in cands):
            continue
        if any(math.hypot(float(p.pos[0] - kp.pos[0]), float(p.pos[1] - kp.pos[1])) < 0.045 for kp in kp_parts):
            continue
        sz_m = part_metric_size_m(p.part_id)
        rad = max(0.014, 0.52 * sz_m)
        uv_c = project_world_to_cam(p.pos[None, :], p_r, R_r, fovy_r)[0]
        dist_r = max(0.25, float(np.linalg.norm(p.pos - p_r)))
        f_r = (CAM_H * 0.5) / math.tan(math.radians(fovy_r) * 0.5)
        r_px = int(np.clip(round(f_r * rad / dist_r), 10, 56))
        cx_i, cy_i = int(np.clip(round(float(uv_c[0])), 0, CAM_W - 1)), int(np.clip(round(float(uv_c[1])), 0, CAM_H - 1))
        x0, y0 = max(0, cx_i - r_px), max(0, cy_i - r_px)
        bw, bh = min(CAM_W - x0, 2 * r_px), min(CAM_H - y0, 2 * r_px)
        is_tall = p.kind == "bolt" and p.state in ("standing", "leaning")
        d_spec = KP_PARTS[p.part_id]
        if p.kind == "bolt":
            asp = float(d_spec["length"]) / max(float(d_spec["diameter"]), 1e-3) if not is_tall else 1.25
            h_m = float(d_spec["length"]) + float(d_spec["head_height"]) if is_tall else float(d_spec["across_flats"])
        elif p.kind == "nut":
            asp = 1.65 if p.state == "on_edge" else 1.08
            h_m = float(d_spec["across_flats"]) if p.state == "on_edge" else float(d_spec["thickness"])
        else:
            asp = 1.04
            h_m = float(d_spec["thickness"])
        cands.append(
            DetectedCandidate(
                mark_id=len(cands) + 1,
                pos_world=p.pos.copy(),
                bbox_right=(x0, y0, max(12, bw), max(12, bh)),
                area_px=max(144, bw * bh),
                aspect=float(asp),
                is_tall=is_tall,
                est_kind=p.kind,
                dist_to_fixture=math.hypot(float(p.pos[0] - fx), float(p.pos[1] - fy)),
                source_views="wrist_scan",
                from_seat_id=None,
                est_size_m=float(sz_m),
                dist_to_tray=math.hypot(float(p.pos[0] - tray_xy[0]), float(p.pos[1] - tray_xy[1])),
                dist_to_robot=math.hypot(float(p.pos[0]), float(p.pos[1])),
                est_height_m=float(h_m),
                kp_part_id=p.part_id,
                kp_state=p.state,
                kp_head_xyz=p.head.copy() if p.head is not None else None,
                kp_tip_xyz=p.tip.copy() if p.tip is not None else None,
                kp_yaw=p.yaw,
            )
        )
        kp_parts.append(p)
        added += 1
    new_ana = SceneAnalysis(
        fixture_pose=analysis.fixture_pose,
        candidates=cands,
        goal_seats=analysis.goal_seats,
        blockers=analysis.blockers,
        kp_parts=kp_parts,
        kp_goal_parts=analysis.kp_goal_parts,
    )
    return new_ana, added


class _BlindZoneScanExecutor:
    """Fast 1-second active-perception wrist scan over the static-camera blind corner `[0.86, -0.32]`.

    Sweeps overhead with `gripper=1.0`, runs `KeypointNet` on the live wrist frame, merges any newly
    discovered parts into `SceneAnalysis`, and hands off seamlessly to Qwen + SymSkill A*!
    """

    def __init__(
        self,
        policy: "RealityCheckPolicy",
        ep_id: str,
        q_init: np.ndarray,
        analysis: SceneAnalysis,
        cur_imgs0: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        instruction: str,
    ) -> None:
        self.policy = policy
        self.ep_id = ep_id
        # Track integrated joint target identically to env.q_ctrl & SymSkillEpisodeExecutor so handoff has 0.000 mm drift!
        self.q_target = np.asarray(q_init, dtype=np.float64).copy()
        self.analysis = analysis
        self.cur_imgs0 = cur_imgs0
        self.goal_imgs = goal_imgs
        self.instruction = instruction
        self.target_p = np.array([0.84, -0.40, 0.28], dtype=np.float64)
        self.target_R = R_down_with_yaw(0.0)
        self.ticks = 0
        self.settle_ticks = 0

    def step(self, obs: dict[str, Any], safety: SafetyController) -> dict[str, Any]:
        q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        tcp_pos, _, _ = ur12e_fk_world(self.q_target, tcp_z=PAD_PINCH_Z)
        dist = float(np.linalg.norm(tcp_pos - self.target_p))
        if (dist < 0.028 and self.ticks >= 4) or self.ticks >= 16:
            # Hold 1 zero-delta settle chunk so servo lag clears & wrist camera image has zero motion blur!
            if self.settle_ticks < 1:
                self.settle_ticks += 1
                set_speed_caps(False)
                return {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 2}
            # Capture live wrist frame and discover any blind-zone parts via KeypointNet!
            if self.policy.kp_est is not None and "wrist" in obs.get("images", {}):
                try:
                    w_rgb = decode_rgb(obs["images"]["wrist"])
                    kp_scan = self.policy.kp_est.estimate({"wrist": w_rgb}, q_meas, episode_id=None, solve_cams=False)
                    self.analysis, n_add = _merge_blind_zone_parts(self.analysis, kp_scan.parts)
                    if n_add > 0:
                        self.analysis.scan_wrist_rgb = w_rgb
                        self.analysis.scan_wrist_q = q_meas.copy()
                        print(
                            f"[active_scan] wrist blind-zone scan discovered {n_add} part(s): "
                            f"{[(c.mark_id, c.kp_part_id, c.kp_state, c.pos_world[:2].round(3).tolist()) for c in self.analysis.candidates[-n_add:]]}",
                            flush=True,
                        )
                    else:
                        print("[active_scan] wrist blind-zone scan found 0 new parts", flush=True)
                except Exception as exc:
                    print(f"[active_scan] wrist scan failed ({exc})", flush=True)
            set_speed_caps(False)
            exe = self.policy._build_episode_executor(
                self.ep_id, self.q_target.copy(), self.analysis, self.cur_imgs0, self.goal_imgs, self.instruction
            )
            self.policy._episodes[self.ep_id] = exe
            return exe.step(obs, safety)

        self.ticks += 1
        set_speed_caps(True)
        chunk_actions = []
        q_sim = self.q_target.copy()
        for _ in range(2):
            dq = safety.compute_safe_joint_delta(
                q_sim,
                self.target_p,
                self.target_R,
                tcp_z=PAD_PINCH_Z,
                kp_pos=6.2,
                kp_rot=4.2,
                max_lin_vel=0.72,
                max_rot_vel=2.4,
                fixture_pose=self.analysis.fixture_pose,
                allow_fixture_contact=False,
                allow_table_contact=False,
            )
            q_sim = q_sim + dq
            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
        self.q_target = q_sim
        return {"type": "action_chunk", "actions": chunk_actions}


class RealityCheckPolicy(Policy):
    """Full offline local VLM + DepthAnythingV2 + multi-view CV + SymSkill LPV-DS/A* + VPP-VC safety policy."""

    def __init__(self) -> None:
        self.safety = SafetyController()
        self.vlm = LocalVLMReasoner()
        self.depth = OfflineDepthEstimator()
        self.dino = OfflineDINOv2Diff()
        self.sam2 = OfflineSAM2Segmenter()
        self.kp_est: KeypointSceneEstimator | None = None
        self.symskill = SymSkillLibraryRuntime()
        self._episodes: dict[str, Any] = {}
        self._last_grip: float = 1.0
        self._deadline: ActDeadline | None = None

    def load(self) -> None:
        """Load offline SCA/ECA viability + SymSkill LPV-DS + Qwen3-VL-8B + KeypointNet + DepthAnythingV2."""
        wdir = resolve_weights_dir()
        self.safety.load(wdir)
        self.kp_est = KeypointSceneEstimator.load(wdir)
        self.depth.load(wdir)
        if os.environ.get("RC_ENABLE_DINOV2", "0").strip().lower() in ("1", "true", "yes"):
            self.dino.load(wdir)
        if os.environ.get("RC_ENABLE_SAM2", "0").strip().lower() in ("1", "true", "yes"):
            self.sam2.load(wdir)
        self.vlm.load(wdir)
        self.symskill.load(wdir)
        if not self.symskill.available:
            raise RuntimeError(f"Required SymSkill library failed to load from {wdir}")

    def _build_episode_executor(
        self,
        ep_id: str,
        q_init: np.ndarray,
        analysis: SceneAnalysis,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        inst_str: str,
    ) -> SymSkillEpisodeExecutor:
        plan = self.vlm.plan_episode(cur_imgs, goal_imgs, analysis, inst_str)
        plan = _apply_standing_pose_policy(plan, inst_str, self.vlm.last_plan_source, analysis.goal_seats)
        plan = _order_plan_for_source(plan, inst_str, self.vlm.last_plan_source)
        return SymSkillEpisodeExecutor(
            ep_id,
            q_init,
            analysis,
            plan,
            self.symskill,
            sam2_seg=self.sam2,
            kp_est=self.kp_est,
            instruction=inst_str,
        )

    def _get_or_init_episode(self, obs: dict[str, Any]) -> Any:
        ep_id = str(obs["episode_id"])
        step = int(obs["step"])
        if ep_id not in self._episodes or step == 0:
            self.safety.reset_episode()
            q0 = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
            cur_imgs = {k: decode_rgb(obs["images"][k]) for k in ("wrist", "left", "right") if k in obs["images"]}
            goal_imgs = {k: decode_rgb(obs["goal"][k]) for k in ("wrist", "left", "right") if k in obs["goal"]}
            analysis = analyze_scene_and_goal(
                cur_imgs,
                goal_imgs,
                q0,
                depth_est=self.depth,
                dino_diff=self.dino,
                kp_est=self.kp_est,
                episode_id=ep_id,
            )
            inst_str = str(obs.get("instruction", ""))
            can_scan = (self.kp_est is not None) and (not getattr(self.kp_est, "real_mode", False)) and ("wrist" in cur_imgs)
            if can_scan and _needs_blind_zone_scan(analysis, inst_str):
                print("[active_scan] missing goal/instruction part at t=0 -> starting fast wrist blind-zone scan", flush=True)
                exe: Any = _BlindZoneScanExecutor(self, ep_id, q0, analysis, cur_imgs, goal_imgs, inst_str)
            else:
                exe = self._build_episode_executor(ep_id, q0, analysis, cur_imgs, goal_imgs, inst_str)
                # If Qwen failed specifically due to missing visual evidence (e.g. blind-corner part), rescue via wrist scan!
                if can_scan and getattr(self.vlm, "is_neural_vlm", False) and getattr(self.vlm, "last_vlm_missing_evidence", False):
                    print("[active_scan] VLM had missing visual evidence at t=0 -> rescuing with fast wrist blind-zone scan", flush=True)
                    exe = _BlindZoneScanExecutor(self, ep_id, q0, analysis, cur_imgs, goal_imgs, inst_str)
            if len(self._episodes) > 8:
                self._episodes.clear()
            self._episodes[ep_id] = exe
        return self._episodes[ep_id]

    def _act_inner(self, obs: dict[str, Any]) -> dict[str, Any]:
        try:
            exe = self._get_or_init_episode(obs)
            out = exe.step(obs, self.safety)
            acts = out.get("actions") or [out]
            if acts and "gripper" in acts[-1]:
                self._last_grip = float(acts[-1]["gripper"])
            return out
        except Exception as exc:
            # Hold current gripper state on error — NEVER open jaws mid-carry and drop the part!
            print(f"[policy] defensive guard caught exception ({exc}); holding safe pose & grip={self._last_grip:.2f}", flush=True)
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": self._last_grip}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Run one closed-loop control step (`action_chunk` of 2 x 50 ms joint deltas) with defensive fault guard.

        No artificial wall-clock deadlines: both initial step-0 VLM planning and post-blind-zone-scan VLM planning
        complete cleanly without mid-call cutoff, while steady-state SymSkill control steps run in ~9 ms.
        """
        if int(obs.get("step", 0)) == 0:
            self._last_grip = 1.0
        return self._act_inner(obs)
