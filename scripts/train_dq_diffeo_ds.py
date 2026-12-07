"""Train the Chen et al. Diffeomorphic Stable SE(3) DQ motion policy from HybridExecutor rollouts.

    PYTHONPATH=. uv run --extra policy python scripts/train_dq_diffeo_ds.py \
        --out out/dq_diffeo_ds/approach_transit_diffeo.pt

Pipeline:
  1. Collect verified (`success=True`) target-relative SE(3) approach/reorient/transit segments.
  2. Project to dual-quaternion Lie algebra z = vec6(log(x_cur^* x_goal)) (Eq. 50).
  3. Augment with Lie-algebra RBF-GP trajectories (Section III-E, Eqs. 63-64).
  4. Train spectral-normalized invertible ResNet DiffeoSE3DS with variance-balanced loss (Eqs. 53-55).
  5. Verify rollout convergence rate and save checkpoint + JSON report.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_SPECS = [
    ("out/symskill_evals/evals/tasks/packs/tier_b/b3_two_nuts_to_pockets.json", 7000),
    ("out/symskill_evals/evals/tasks/packs/tier_a/a4_bolt_standing_in_tray.json", 7001),
    ("out/symskill_evals/evals/tasks/packs/tier_w6/w_26_ord_two_nuts_pockets.json", 7001),
]


def collect_demos(
    spec_seeds: list[tuple[str, int]],
    *,
    episode_seconds: float = 180.0,
) -> tuple[list, list[dict]]:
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
    from brain.symskill.sim_interface import EngineAdapter

    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_DQ_DIFFEO_DS"] = "0"

    all_demos: list = []
    ep_reports: list[dict] = []
    for spec, seed in spec_seeds:
        task = cell.load_task_spec(Path(spec))
        env = TabletopEnv(task)
        env.render = False
        env.max_steps = round(float(episode_seconds) * 20.0)
        try:
            env.reset(seed, {"profile": "public"})
            instruction_spec = InstructionSpec(instruction=str(env.spec.instruction))
            ordered = bool(parse_instruction_specification(instruction_spec.instruction)["ordered"])
            goals = expand_quantified_goals(
                parse_goal_specification(instruction_spec), EngineAdapter(env).scene()
            )
            sim = EngineAdapter(env)
            ex = HybridSymbolicExecutor(sim, ordered=ordered, goal_specifications=goals)
            ep_demos: list = []
            ex.driver.record_dq_demos = ep_demos
            res = ex.run()
            if res.get("success") and not sim.done():
                ex.driver.hold_gripper(1.0, 1.0)
            ok = bool(sim.success and res.get("success"))
            if ok:
                all_demos.extend(ep_demos)
            ep_reports.append(
                {
                    "task_id": task.task_id,
                    "seed": seed,
                    "success": ok,
                    "n_segments": len(ep_demos) if ok else 0,
                    "seconds": round(sim.time() - ex.driver.t0, 2),
                }
            )
            print(
                f"  collected {task.task_id}:{seed} ok={ok} segments={len(ep_demos)} sim={ep_reports[-1]['seconds']}s",
                flush=True,
            )
        finally:
            env.close()
    return all_demos, ep_reports


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/dq_diffeo_ds/approach_transit_diffeo.pt")
    ap.add_argument("--n-aug", type=int, default=100)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=60)
    args = ap.parse_args()

    from brain.control.dq_diffeo_ds import (
        augment_lie_trajectories,
        demos_rel_to_lie_algebra,
        train_diffeo_ds,
    )

    t0 = time.time()
    demos, reports = collect_demos(DEFAULT_SPECS)
    if not demos:
        raise SystemExit("No successful demonstration segments collected")

    lie_demos = demos_rel_to_lie_algebra(demos)
    aug_demos = augment_lie_trajectories(lie_demos, n_aug=args.n_aug, seed=0)
    print(
        f"Training DiffeoSE3DS on {len(lie_demos)} raw + {args.n_aug} GP-augmented = {len(aug_demos)} trajectories...",
        flush=True,
    )
    model, train_rep = train_diffeo_ds(
        aug_demos,
        n_blocks=args.n_blocks,
        hidden_dim=args.hidden_dim,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )

    out_path = Path(args.out)
    summary = {
        "out": str(out_path),
        "n_raw_demos": len(lie_demos),
        "n_aug_demos": len(aug_demos),
        "n_blocks": args.n_blocks,
        "hidden_dim": args.hidden_dim,
        "train_report": dataclasses.asdict(train_rep),
        "episodes": reports,
        "wall_s": round(time.time() - t0, 1),
    }
    model.save(out_path, meta=summary)
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
