#!/usr/bin/env python3
"""Prove each variant-suite task is completable without a policy.

For every task, seed and profile: reset the engine in-process, seat the goal parts with the engine's own
goal-picture code (`TabletopEnv.seated_pose`, bases before `on` parts; one goal at a time, in order, for
ordered tasks), then step with the arm held at HOME and the gripper open and read the engine's success
(every goal met for HOLD_STEPS steps). A task whose own goal pose does not succeed is broken or
mis-specified, unless it is listed in KNOWN_ENGINE_LIMITS (strict xfail: an unexpected pass fails too).

CPU only, one process:
    MUJOCO_GL=egl uv run --no-project --python 3.11 --with mujoco==4.0.1 --with numpy==2.4.6 \
        --with pillow==13.0.0 python evals/tools/check_completable.py [--tasks gp_,hv_01] [--seeds 0,1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "evals" / "tasks" / "packs" / "tier_v1"  # one pack folder; run_evals.py --verify-only runs every pack
DEFAULT_PACK = Path(os.environ.get("RC_PACK", str(REPO_ROOT / "contestant_pack" / "reality-check-practice"))).expanduser()

# task_id -> why the engine's own goal pose cannot succeed. Strict: such a task must fail.
KNOWN_ENGINE_LIMITS: dict[str, str] = {}

SETTLE_STEPS = 10   # steps after seating each goal of an ordered task, so its first-met step latches first
MAX_STEPS = 120     # success needs HOLD_STEPS consecutive met steps; parts get this long to settle
STABLE_STEPS = 60   # after success, keep stepping: a goal pose that later falls apart is reported (not failed)


def classify(task_id: str, ok_runs: int, runs: int, known: dict[str, str] = KNOWN_ENGINE_LIMITS) -> str:
    """PASS / FAIL for ordinary tasks; XFAIL / XPASS for known engine limits (strict)."""
    passed = ok_runs == runs
    if task_id in known:
        return "XPASS" if passed else "XFAIL"
    return "PASS" if passed else "FAIL"


def _why(ev) -> str:
    """The first reason the last evaluation is not a success."""
    reasons = []
    for i, g in enumerate(ev.goals):
        if not g.pose_ok:
            reasons.append(f"goal{i + 1} {g.goal.part}->{g.goal.seat or 'on:' + str(g.goal.on)} pose not ok"
                           f" (dist {g.distance * 1000:.1f} mm)")
        elif g.wrong_seat:
            reasons.append(f"goal{i + 1} {g.goal.part} in wrong seat {g.wrong_seat}")
        elif not g.released:
            reasons.append(f"goal{i + 1} {g.goal.part} touched")
        elif not g.at_rest:
            reasons.append(f"goal{i + 1} {g.goal.part} moving")
    reasons += list(ev.violations)
    return "; ".join(reasons) or "not held"


def run_one(env, seed: int, profile: str) -> dict:
    import mujoco
    from rc_engine.schema import JointDelta

    env.reset(seed, options={"profile": profile})
    m, d = env.model, env.data
    slots = env._tray_slots()
    goals = list(env.task.goals)
    if not env.task.ordered:
        goals = sorted(goals, key=lambda g: bool(g.on))  # what _seat_goals does: bases first
    hold = JointDelta(tuple([0.0] * 6), 1.0)
    steps, result = 0, None
    for i, goal in enumerate(goals):
        mujoco.mj_kinematics(m, d)
        pos, quat = env.seated_pose(goal, *slots.get(goal.part, (0, 1)), data=d)
        env._set_part(d, goal.part, pos, quat)
        mujoco.mj_forward(m, d)
        if env.task.ordered and i < len(goals) - 1:
            for _ in range(SETTLE_STEPS):
                result = env.step(hold)
                steps += 1
    while steps < MAX_STEPS:
        result = env.step(hold)
        steps += 1
        if result.success or result.done:
            break
    ev = env.last_eval
    stable = bool(result.success)
    for _ in range(STABLE_STEPS if result.success else 0):
        env.step(hold)
        stable = stable and env.last_eval.success_now
    return {"seed": seed, "profile": profile, "variant": env.variant, "success": bool(result.success),
            "steps": steps, "stable": stable, "score": round(float(result.score), 2), "quality": round(float(result.quality), 3),
            "quality_limit": result.quality_limit, "clutter": len(env.active_clutter),
            "why": "" if result.success else _why(ev)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", default=str(PACK_DIR))
    ap.add_argument("--tasks", default="", help="comma-separated task_id prefixes (default: all)")
    ap.add_argument("--seeds", default="0,1", help="seeds; variant tasks also get one seed per variant")
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--json", default="", help="write per-run rows here")
    args = ap.parse_args()

    sys.path.insert(0, str(DEFAULT_PACK / "engine"))
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog

    catalog = Catalog()
    ids = load_packs(args.pack, catalog)
    prefixes = [p for p in args.tasks.split(",") if p]
    ids = [t for t in ids if not prefixes or any(t.startswith(p) for p in prefixes)]
    seeds = [int(s) for s in args.seeds.split(",")]
    rows, statuses = [], {}
    for tid in ids:
        env = catalog.make(tid)
        env.render = False  # scoring never needs pixels
        n_var = len(env.task_def.scenes)
        task_seeds = sorted(set(seeds) | set(range(n_var))) if n_var > 1 else seeds
        runs = [dict(task_id=tid, **run_one(env, s, p)) for p in args.profiles.split(",") for s in task_seeds]
        rows += runs
        ok = sum(r["success"] for r in runs)
        statuses[tid] = classify(tid, ok, len(runs))
        why = sorted({f"{r['profile']}/s{r['seed']}: {r['why']}" for r in runs if not r["success"]})
        why += sorted({f"{r['profile']}/s{r['seed']}: success, then not met within {STABLE_STEPS} more steps"
                       for r in runs if r["success"] and not r["stable"]})
        note = f"  [{KNOWN_ENGINE_LIMITS[tid]}]" if tid in KNOWN_ENGINE_LIMITS else ""
        print(f"{statuses[tid]:5s} {tid:34s} {ok}/{len(runs)} min_quality="
              f"{min(r['quality'] for r in runs):.2f}{note}", flush=True)
        for w in why:
            print(f"      {w}", flush=True)
        del env
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    bad = sorted(t for t, s in statuses.items() if s in ("FAIL", "XPASS"))
    counts = {s: sum(v == s for v in statuses.values()) for s in ("PASS", "FAIL", "XFAIL", "XPASS")}
    print(f"SUMMARY {counts} bad={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
