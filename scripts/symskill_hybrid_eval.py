"""Run the geometry-first hybrid SymSkill vertical slice on MuJoCo task specs.

Unlike scripts/symskill_eval.py (pure co-invention evidence path), the runtime receives only one
natural-language instruction string per episode (selected deterministically by the environment
from the task's `instructions` pool) and binds goals probabilistically over perceived objects.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run_hybrid(
    spec: str,
    seed: int,
    safety: str = "enforce",
    noisy_pose: bool = False,
    perception_fed: bool = False,
    episode_seconds: float | None = None,
    perturb_cameras: bool = False,
) -> dict:
    t0 = time.time()
    old_safety = os.environ.get("RC_SAFETY_STOP")
    os.environ["RC_SAFETY_STOP"] = safety
    env = None
    try:
        from brain.symskill import cell

        cell.import_engine()
        from rc_engine.tasks.tabletop import TabletopEnv

        from brain.symskill.goal_binding import (
            InstructionSpec,
            expand_quantified_goals,
            parse_goal_specification,
            parse_instruction_specification,
        )
        from brain.symskill.hybrid import HybridSymbolicExecutor
        from brain.symskill.perception_scoring import (
            perturb_cameras_and_table,
            score_binding_correctness,
            score_camera_localization,
            score_initial_discovery,
        )
        from brain.symskill.sim_interface import EngineAdapter, NoisyPoseEngineAdapter

        task = cell.load_task_spec(Path(spec))
        out = {
            "spec": spec,
            "task_id": task.task_id,
            "seed": seed,
            "architecture": "hybrid_geometry_first",
            "safety_stop_mode": safety,
            "episode_cap_s": episode_seconds,
            "perturbed_cameras": bool(perturb_cameras),
            "pose_mean_mode": (
                "camera_posterior"
                if perception_fed
                else "sampled_mode_aware_posterior_oracle"
                if noisy_pose
                else "oracle_truth_mean"
            ),
        }
        try:
            env = TabletopEnv(task)
            env.render = bool(perception_fed)
            if episode_seconds is not None:
                env.max_steps = round(float(episode_seconds) * 20.0)
            initial_obs = env.reset(seed, {"profile": "public"})
            perturbation = None
            if perturb_cameras:
                perturbation = perturb_cameras_and_table(env, seed)
                if perception_fed:
                    initial_obs = env._obs()
            instruction_text = str(env.spec.instruction)
            out["instruction"] = instruction_text
            instruction_spec = InstructionSpec(instruction=instruction_text)
            parsed_instruction = parse_instruction_specification(instruction_spec.instruction)
            ordered_goals = bool(parsed_instruction["ordered"])
            goal_specifications = parse_goal_specification(instruction_spec)
            standing_goal_specs = [
                g for g in goal_specifications if g.seat == "tray" and g.pose == "standing"
            ]
            if standing_goal_specs and len(standing_goal_specs) != len(goal_specifications):
                raise ValueError(
                    "hybrid vertical slice supports uniform hex-pocket nut goals or tray-standing bolt goals only"
                )
            discovery_metrics = None
            initial_truth_scene = None
            if perception_fed:
                from brain.symskill.sim_interface import ObservedEngineAdapter

                sim = ObservedEngineAdapter(env, initial_obs=initial_obs, seed=seed)
                out["camera_localization"] = score_camera_localization(
                    sim, env, None if perturbation is None else perturbation["true_plane"]
                )
                if perturbation is not None:
                    out["camera_localization"]["perturbation"] = {
                        "cameras": perturbation["camera_deltas"],
                        "table": perturbation["table_delta"],
                    }
                discovery_metrics, initial_truth_scene = score_initial_discovery(sim)
                out["discovery"] = discovery_metrics
            else:
                sim = (
                    NoisyPoseEngineAdapter(env, noise_seed=seed * 100003 + 17)
                    if noisy_pose
                    else EngineAdapter(env)
                )
            goal_specifications = expand_quantified_goals(goal_specifications, sim.scene())
            standing_goal_specs = [
                g for g in goal_specifications if g.seat == "tray" and g.pose == "standing"
            ]
            if standing_goal_specs:
                if len(standing_goal_specs) != 1:
                    raise ValueError("standing vertical slice currently supports one bolt goal")
                ex = HybridSymbolicExecutor(
                    sim, ordered=ordered_goals, goal_specifications=goal_specifications
                )
                result = ex.run_standing_bolt()
                if result.get("success") and not sim.done():
                    ex.driver.hold_gripper(1.0, 1.0)
            else:
                ex = HybridSymbolicExecutor(
                    sim, ordered=ordered_goals, goal_specifications=goal_specifications
                )
                result = ex.run()
                if result["success"] and not sim.done():
                    # let the engine's own geometric success verdict settle; never use it as a control input
                    ex.driver.hold_gripper(1.0, 1.0)
            if perception_fed and initial_truth_scene is not None:
                out["discovery"] = discovery_metrics
                out["binding_score"] = score_binding_correctness(
                    result.get("bindings", []), initial_truth_scene, task
                )
                out["camera_localization_final"] = score_camera_localization(
                    sim, env, None if perturbation is None else perturbation["true_plane"]
                )
            if perception_fed:
                recent = [float(x) for x in getattr(sim.provider, "recent_update_wall_s", [])]
                out["perception_timing"] = {
                    "updates": int(sim.provider.update_count),
                    "failures": int(sim.provider.failure_count),
                    "last_update_wall_s": float(sim.provider.last_update_wall_s),
                    "max_recent_update_wall_s": max(recent, default=0.0),
                    "mean_recent_update_wall_s": (sum(recent) / len(recent)) if recent else 0.0,
                }
            out.update(
                success=bool(sim.success),
                symbolic_success=bool(result["success"]),
                seconds=round(sim.time() - ex.driver.t0, 2),
                protective_stop=sim.stop,
                safety_peaks=sim.peaks,
                failure=result["failure"],
                actions=ex.actions,
                events=result["events"],
                bindings=result.get("bindings", getattr(ex, "binding_history", [])),
                final_atoms=sorted(map(str, result["atoms"])),
            )
        except Exception as exc:
            out.update(
                success=False,
                failure=f"crash: {type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(limit=8),
            )
            if "ex" in locals():
                out["actions"] = getattr(ex, "actions", [])
                out["events"] = getattr(getattr(ex, "driver", None), "events", [])
                out["bindings"] = getattr(ex, "binding_history", [])
                if perception_fed and initial_truth_scene is not None:
                    out["binding_score"] = score_binding_correctness(
                        out["bindings"], initial_truth_scene, task
                    )
    finally:
        try:
            if env is not None:
                env.close()
                if "sim" in locals() and hasattr(sim, "close"):
                    sim.close()
        finally:
            if old_safety is None:
                os.environ.pop("RC_SAFETY_STOP", None)
            else:
                os.environ["RC_SAFETY_STOP"] = old_safety
    out["wall_s"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--noisy-pose", action="store_true")
    ap.add_argument("--perception-fed", action="store_true")
    ap.add_argument("--perturb-cameras", action="store_true")
    ap.add_argument("--episode-seconds", type=float, default=None)
    a = ap.parse_args()
    print(
        json.dumps(
            run_hybrid(
                a.spec,
                a.seed,
                noisy_pose=a.noisy_pose,
                perception_fed=a.perception_fed,
                episode_seconds=a.episode_seconds,
                perturb_cameras=a.perturb_cameras,
            ),
            indent=1,
            default=str,
        )
    )
