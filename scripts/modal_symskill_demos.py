"""Fan the motion-planned teacher out over Modal CPU containers.

One container call = one (spec, seed) job: generate, verify under RC_SAFETY_STOP=enforce, write
the episode (+ perception-contract tracks) to the `symskill-data` volume under
sim/{verified,failed}/. The local entrypoint writes the per-job meta log to
out/symskill_stats/sim_demos.jsonl; pull the episodes with
    uv run modal volume get symskill-data sim out/symskill_episodes/ --force

Usage:
    uv run modal run scripts/modal_symskill_demos.py --seeds 0-39
    uv run modal run scripts/modal_symskill_demos.py --seeds 0-3 --specs tier_s1   # subset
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

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libglib2.0-0", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "scipy==1.15.3", "trimesh==5.2.2", "scikit-learn",
                 "cvxpy", "pandas", "pyarrow", "pillow")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "RC_PACK_DIR": "/work/pack",
          "RC_TASK_PACKS_DIR": "/work/tasks/packs", "PYTHONPATH": "/work/repo"})
    .add_local_dir(PACK / "engine", remote_path="/work/pack/engine", ignore=["**/__pycache__"])
    .add_local_file(PACK / "PUBLISHED_FROM", remote_path="/work/pack/PUBLISHED_FROM")
    .add_local_dir(TASKS, remote_path="/work/tasks")
    .add_local_dir(REPO / "brain", remote_path="/work/repo/brain", ignore=["**/__pycache__", "**/*.pt"])
)
vol = modal.Volume.from_name("symskill-data", create_if_missing=True)
app = modal.App("symskill-demos", image=image)


def _remote_spec(local: str) -> str:
    p = Path(local).resolve()
    if PACK in p.parents:
        return "/work/pack/" + str(p.relative_to(PACK))
    return "/work/tasks/" + str(p.relative_to(TASKS.resolve()))


@app.function(volumes={"/vol": vol}, cpu=1.0, memory=3072, timeout=1800, retries=0)
def generate(spec: str, seed: int) -> dict:
    import brain.symskill.teacher as T

    t0 = time.time()
    try:
        meta = T.save_generated(spec, seed, "/vol/sim")
    except Exception as exc:  # recorded, never hidden
        meta = {"spec_path": spec, "seed": seed, "frames": 0,
                "outcome": {"verified": False, "failure_reason": f"crash: {type(exc).__name__}: {exc}"}}
    meta["wall_s"] = round(time.time() - t0, 1)
    vol.commit()
    return meta


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


@app.local_entrypoint()
def main(seeds: str = "0-39", specs: str = "", log: str = "out/symskill_stats/sim_demos.jsonl"):
    sys.path.insert(0, str(REPO))
    from brain.symskill.task_split import train_specs

    chosen = [s for s in train_specs() if not specs or any(k in str(s) for k in specs.split(","))]
    jobs = [(_remote_spec(str(s)), sd) for s in chosen for sd in _seeds(seeds)]
    print(f"{len(jobs)} jobs over {len(chosen)} train specs", flush=True)
    out = REPO / log
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    t0 = time.time()
    with open(out, "a") as f:
        for i, meta in enumerate(generate.starmap(jobs, order_outputs=False)):
            f.write(json.dumps(meta, default=str) + "\n")
            f.flush()
            n_ok += bool(meta["outcome"]["verified"])
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} done, {n_ok} verified, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n_ok}/{len(jobs)} verified in {time.time() - t0:.0f}s", flush=True)
