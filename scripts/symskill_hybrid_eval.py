"""Run the geometry-first hybrid SymSkill vertical slice on MuJoCo task specs.

Unlike scripts/symskill_eval.py (pure co-invention evidence path), goals come from the task's
explicit part/seat contract and symbols are the hand-owned schemas in brain/symskill/hybrid.py.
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


def run_hybrid(spec: str, seed: int, safety: str = "enforce", noisy_pose: bool = False,
               perception_fed: bool = False, episode_seconds: float | None = None) -> dict:
    t0 = time.time()
    old_safety = os.environ.get("RC_SAFETY_STOP")
    os.environ["RC_SAFETY_STOP"] = safety
    env = None
    try:
        from brain.symskill import cell  # noqa: PLC0415

        cell.import_engine()
        from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

        from brain.symskill.hybrid import HybridSymbolicExecutor  # noqa: PLC0415
        from brain.symskill.sim_interface import EngineAdapter, NoisyPoseEngineAdapter  # noqa: PLC0415

        task = cell.load_task_spec(Path(spec))
        out = {"spec": spec, "task_id": task.task_id, "seed": seed, "architecture": "hybrid_geometry_first",
               "safety_stop_mode": safety,
               "episode_cap_s": episode_seconds,
               "pose_mean_mode": ("camera_posterior" if perception_fed else
                                  "sampled_mode_aware_posterior_oracle" if noisy_pose else "oracle_truth_mean")}
        try:
            env = TabletopEnv(task)
            env.render = bool(perception_fed)
            if episode_seconds is not None:
                env.max_steps = int(round(float(episode_seconds) * 20.0))
            initial_obs = env.reset(seed, {"profile": "public"})
            goals = {g.part: g.seat for g in env.task.goals if g.seat.startswith("hex_")}
            standing_goals = [g for g in env.task.goals if g.seat == "tray" and getattr(g, "pose", None) == "standing"]
            if len(goals) != len(env.task.goals) and len(standing_goals) != len(env.task.goals):
                raise ValueError("hybrid vertical slice supports explicit hex-pocket nut goals and tray-standing bolt goals only")
            if perception_fed:
                from brain.symskill.sim_interface import ObservedEngineAdapter  # noqa: PLC0415
                sim = ObservedEngineAdapter(env, initial_obs=initial_obs, seed=seed)
            else:
                sim = NoisyPoseEngineAdapter(env, noise_seed=seed * 100003 + 17) if noisy_pose else EngineAdapter(env)
            if standing_goals:
                ex = HybridSymbolicExecutor(sim, {}, ordered=env.task.ordered)
                if len(standing_goals) != 1:
                    raise ValueError("standing vertical slice currently supports one bolt goal")
                standing = ex.driver.stand_bolt_in_tray(standing_goals[0].part)
                if standing.get("ok") and not sim.done():
                    ex.driver.hold_gripper(1.0, 1.0)
                result = {"success": bool(standing.get("ok")), "atoms": set(), "failure": standing.get("failure"),
                          "events": ex.driver.events}
            else:
                ex = HybridSymbolicExecutor(sim, goals, ordered=env.task.ordered)
                result = ex.run()
                if result["success"] and not sim.done():
                    # let the engine's own geometric success verdict settle; never use it as a control input
                    ex.driver.hold_gripper(1.0, 1.0)
            out.update(success=bool(sim.success), symbolic_success=bool(result["success"]),
                       seconds=round(sim.time() - ex.driver.t0, 2), protective_stop=sim.stop,
                       safety_peaks=sim.peaks, failure=result["failure"], actions=ex.actions,
                       events=result["events"], final_atoms=sorted(map(str, result["atoms"])))
        except Exception as exc:
            out.update(success=False, failure=f"crash: {type(exc).__name__}: {exc}",
                           traceback=traceback.format_exc(limit=8))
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
    ap.add_argument("--episode-seconds", type=float, default=None)
    a = ap.parse_args()
    print(json.dumps(run_hybrid(a.spec, a.seed, noisy_pose=a.noisy_pose, perception_fed=a.perception_fed,
               episode_seconds=a.episode_seconds), indent=1, default=str))
