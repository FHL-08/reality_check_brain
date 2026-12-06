"""Multiprocess demo generation over TRAIN (spec, seed) jobs.

Targets >= 6 verified demos per TRAIN spec, >= 3 verified per start posture or 40 attempts
per spec. Writes episodes under out/symskill_episodes/sim/{verified,failed}/, an attempt log
out/symskill_stats/sim_demos.jsonl and a summary out/symskill_stats/sim_demos.json.
Resumable: specs with enough verified episodes already on disk are skipped.
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.symskill.task_split import train_specs

OUT = Path(__file__).resolve().parents[1] / "out"
VERI = OUT / "symskill_episodes/sim/verified"
STATS = OUT / "symskill_stats"
TARGET_VERIFIED = 6
MAX_ATTEMPTS = 40
WORKERS = 12


def _job(args):
    spec, seed = args
    import brain.symskill.teacher as T

    try:
        meta = T.save_generated(spec, seed, OUT / "symskill_episodes/sim")
    except Exception as exc:
        meta = {
            "spec_path": str(spec),
            "seed": seed,
            "outcome": {"verified": False, "failure_reason": f"crash: {type(exc).__name__}: {exc}"},
            "frames": 0,
        }
    return meta


def main():
    VERI.mkdir(parents=True, exist_ok=True)
    STATS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in train_specs():
        have = len(list(VERI.glob(f"sim_{spec.stem}_s*.npz")))
        for seed in range(MAX_ATTEMPTS):
            if have >= TARGET_VERIFIED:
                break
            if (VERI / f"sim_{spec.stem}_s{seed}.npz").exists() or (
                OUT / f"symskill_episodes/sim/failed/sim_{spec.stem}_s{seed}.npz"
            ).exists():
                continue
            jobs.append((str(spec), seed))
    print(f"{len(jobs)} jobs across {len(train_specs())} train specs", flush=True)
    t0 = time.time()
    done = 0
    with open(STATS / "sim_demos.jsonl", "a") as log, Pool(WORKERS) as pool:
        for meta in pool.imap_unordered(_job, jobs, chunksize=1):
            meta_out = {k: v for k, v in meta.items() if k != "_tracks"}
            log.write(json.dumps(meta_out) + "\n")
            log.flush()
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    print(f"done {done} jobs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
