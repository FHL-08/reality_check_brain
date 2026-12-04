"""Held-out task evaluation of the planner + learned skills in MuJoCo, fanned out on Modal CPUs.

    uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000-1002
    uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000 --scenarios

--resume appends to the output and runs only the (spec, seed) pairs not yet recorded there (after a
preemption or a dropped client).
--scenarios writes Isaac cross-validation scenarios (the engine's reset of each spec + seed: fixture
pose, task part poses, goal atoms) to out/symskill_stats/isaac_scenarios.json instead of running.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK = (REPO / "out" / "contestant_pack_latest" / "reality-check-practice").resolve()
TASKS = REPO / "out" / "symskill_evals" / "evals" / "tasks"
ISAAC_POOL = {"bolt_m30x100", "bolt_m24x70", "bolt_m16x50", "nut_m30", "nut_m24", "nut_m36", "washer_m33",
              "washer_m16", "nut_m16"}  # kit bodies the Isaac twin spawns (sim/env/official_cell_env.py)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "scipy==1.15.3", "trimesh==5.2.2", "scikit-learn",
                 "cvxpy", "pandas", "pyarrow", "pillow")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "RC_PACK_DIR": "/work/pack",
          "RC_TASK_PACKS_DIR": "/work/tasks/packs", "PYTHONPATH": "/work/repo", "RC_SAFETY_STOP": "enforce"})
    .add_local_dir(PACK / "engine", remote_path="/work/pack/engine", ignore=["**/__pycache__"])
    .add_local_file(PACK / "PUBLISHED_FROM", remote_path="/work/pack/PUBLISHED_FROM")
    .add_local_dir(TASKS, remote_path="/work/tasks")
    .add_local_dir(REPO / "brain", remote_path="/work/repo/brain", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", remote_path="/work/repo/scripts", ignore=["**/__pycache__"])
    .add_local_file(REPO / "out" / "symskill_library" / "library.pkl", remote_path="/work/library.pkl")
)
app = modal.App("symskill-eval", image=image)


def _remote_spec(local: str) -> str:
    p = Path(local).resolve()
    if PACK in p.parents:
        return "/work/pack/" + str(p.relative_to(PACK))
    return "/work/tasks/" + str(p.relative_to(TASKS.resolve()))


@app.function(cpu=1.0, memory=4096, timeout=3600)
def evaluate(spec: str, seed: int) -> dict:
    sys.path.insert(0, "/work/repo")
    from scripts.symskill_eval import run_one

    return run_one(spec, seed, "/work/library.pkl")


@app.function(cpu=1.0, memory=4096, timeout=1800)
def scenario(spec: str, seed: int) -> dict | None:
    import numpy as np

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.cell import BASE_Z
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.symskill.executor import goal_atoms
    from brain.symskill.invention import Library

    lib = Library.load("/work/library.pkl")
    task = cell.load_task_spec(Path(spec))
    env = TabletopEnv(task)
    env.render = False
    env.reset(seed, {"profile": "public"})
    parts = {}
    for tp in env.task.parts:
        mid = tp.part.part_id
        if mid not in ISAAC_POOL or mid in {m for m, _, _ in parts.values()}:
            return {"spec": spec, "seed": seed, "skip": f"part {mid} not representable in the Isaac twin"}
        b = env.part_body[tp.name]
        parts[tp.name] = (mid, (np.array(env.data.xpos[b]) - [0, 0, BASE_Z]).tolist(), np.array(env.data.xquat[b]).tolist())
    goal, missing = goal_atoms(env.task_def.scenes[env.variant], seed, lib)
    fp = env.fixture_pose
    from rc_engine.tasks.tabletop import CONTROL_DT

    return {"spec": spec, "seed": seed, "task_id": env.task.task_id,
            "budget_s": float(env.spec.episode_length) * float(CONTROL_DT),
            "fixture_xy_yaw": [fp.x, fp.y, fp.yaw], "parts": parts,
            "goal": [[a[0], list(a[1])] for a in goal], "goal_unmapped_parts": missing}


def _seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@app.local_entrypoint()
def main(split: str = "heldout", seeds: str = "1000", scenarios: bool = False, out: str = "",
         specs: str = "", resume: bool = False):
    sys.path.insert(0, str(REPO))
    from brain.symskill.task_split import heldout_specs, train_specs

    chosen = heldout_specs() if split == "heldout" else train_specs()
    chosen = [s for s in chosen if not specs or any(k in str(s) for k in specs.split(","))]
    jobs = [(_remote_spec(str(s)), sd) for s in chosen for sd in _seeds(seeds)]
    t0 = time.time()
    if scenarios:
        res = [r for r in scenario.starmap(jobs, order_outputs=False) if r]
        ok = [r for r in res if "skip" not in r]
        dst = REPO / (out or "out/symskill_stats/isaac_scenarios.json")
        dst.write_text(json.dumps(ok, indent=0))
        print(f"{len(ok)} scenarios ({len(res) - len(ok)} skipped) -> {dst}")
        return
    dst = REPO / (out or f"out/symskill_stats/eval_{split}.jsonl")
    n_ok = 0
    if resume and dst.exists():  # keep finished (spec, seed) results; run only the rest
        done_rows = [json.loads(line) for line in dst.read_text().splitlines() if line.strip()]
        done = {(r["spec"], r["seed"]) for r in done_rows}
        n_ok = sum(bool(r.get("success")) for r in done_rows)
        print(f"resume: {len(done)} of {len(jobs)} already recorded ({n_ok} success)", flush=True)
        jobs = [j for j in jobs if j not in done]
    with open(dst, "a" if resume else "w") as f:
        for i, r in enumerate(evaluate.starmap(jobs, order_outputs=False)):
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            n_ok += bool(r.get("success"))
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)} done, {n_ok} success, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n_ok}/{len(jobs)} success in {time.time() - t0:.0f}s -> {dst}", flush=True)
