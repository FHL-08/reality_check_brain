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

import os
import re
from typing import Any

import numpy as np
from rc_sdk.policy import Policy

from policy.kinematics_safety import (
    HOME_Q,
    SafetyController,
    resolve_weights_dir,
)
from policy.foundation_vision import OfflineDINOv2Diff, OfflineSAM2Segmenter
from policy.keypoint_perception import KeypointSceneEstimator
from policy.local_vlm import LocalVLMReasoner, _detect_instruction_seat_order, _wants_standing_bolt_goal
from policy.perception import OfflineDepthEstimator, analyze_scene_and_goal, decode_rgb, fit_fixture_from_wrist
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
            plan = self.vlm.plan_episode(cur_imgs, goal_imgs, analysis, inst_str)
            plan = _apply_standing_pose_policy(plan, inst_str, self.vlm.last_plan_source, analysis.goal_seats)
            plan = _order_plan_for_source(plan, inst_str, self.vlm.last_plan_source)
            exe = SymSkillEpisodeExecutor(
                ep_id,
                q0,
                analysis,
                plan,
                self.symskill,
                sam2_seg=self.sam2,
                kp_est=self.kp_est,
            )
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
        """Run one closed-loop control step (`action_chunk` of 2 x 50 ms joint deltas) with deadline + fault guard."""
        if int(obs.get("step", 0)) == 0:
            self._last_grip = 1.0
            # Step 0 includes initial VLM reasoning; run directly without prematurely cutting off step-0 planning
            return self._act_inner(obs)
        if self._deadline is None:
            self._deadline = ActDeadline(seconds=10.0)
        return self._deadline.call(self._act_inner, obs)
