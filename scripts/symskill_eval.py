"""Run the planner + learned skills on task specs in MuJoCo (a4979fc engine, protective stops
enforced). Object poses come from the sim stand-in for perception (brain/symskill/scene.py).

    PYTHONPATH=. uv run python scripts/symskill_eval.py --spec <path> --seed 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["RC_SAFETY_STOP"] = "enforce"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run_one(spec: str, seed: int, lib_path: str, env_hook=None, safety: str = "enforce") -> dict:
    """env_hook(env), if given, is applied after reset (counterfactual physics experiments).
    safety: the engine's protective-stop mode, "enforce" (a stop ends the episode: held-out
    evaluation) or "measure" (stops are measured, never end the episode: the stop rule matched to
    the Isaac twin, which has none). Records true-state snapshots for the geometric criterion."""
    from brain.symskill import cell  # noqa: PLC0415

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

    from brain.symskill.evaluation import record_snapshots, snapshot  # noqa: PLC0415
    from brain.symskill.executor import Executor, goal_atoms  # noqa: PLC0415
    from brain.symskill.sim_interface import EngineAdapter  # noqa: PLC0415
    from brain.symskill.invention import Library  # noqa: PLC0415

    t0 = time.time()
    lib = Library.load(lib_path)
    task = cell.load_task_spec(Path(spec))
    out = {"spec": spec, "task_id": task.task_id, "seed": seed, "safety_stop_mode": safety}
    os.environ["RC_SAFETY_STOP"] = safety  # read by the engine when the env is built
    try:
        env = TabletopEnv(task)
        env.render = False
        env.reset(seed, {"profile": "public"})
        if env_hook is not None:
            env_hook(env)
        goal, missing = goal_atoms(env.task_def.scenes[env.variant], seed, lib)
        out["goal"] = sorted(map(str, goal))
        out["goal_unmapped_parts"] = missing
        sim = EngineAdapter(env)
        ex = Executor(sim, lib)
        snaps = record_snapshots(sim, ex)
        log = ex.run(frozenset(goal))
        snaps.append(snapshot(sim, ex))
        out.update(success=log.success, goal_reached=log.goal_reached, seconds=round(log.seconds, 2),
                   protective_stop=log.protective_stop, safety_peaks=sim.peaks, snapshots=snaps,
                   failure=None if log.success else (log.failure or ("protective stop" if log.protective_stop
                                                                     else "budget")),
                   actions=log.actions, events=log.events[-3:])
        env.close()
    except Exception as exc:  # recorded, never hidden
        out.update(success=False, failure=f"crash: {type(exc).__name__}: {exc}")
    out["wall_s"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--lib", default=str(REPO / "out/symskill_library/library.pkl"))
    a = ap.parse_args()
    print(json.dumps(run_one(a.spec, a.seed, a.lib), indent=1, default=str))
