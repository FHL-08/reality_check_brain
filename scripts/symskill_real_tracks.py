"""Write proprioceptive perception-contract tracks for the real episodes (see real_tracks.py).

    PYTHONPATH=. uv run python scripts/symskill_real_tracks.py

Per-class holding openings come from the sim demonstrations (events and classes from the learning
extraction cache, openings from the episode files).
"""
from __future__ import annotations

import json
import pickle
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from brain.symskill import real_tracks  # noqa: E402
from brain.symskill.episode import load_episode, save_episode  # noqa: E402
from brain.symskill.invention import Library  # noqa: E402

EPI = REPO / "out" / "symskill_episodes"


def _openings(args):
    path, events, classes, settle = args
    ep = load_episode(path)
    out = []
    for ev in events:
        seg = ep.gripper_open[ev.t_g + settle: max(ev.t_r, ev.t_g + settle + 1)]
        if len(seg):
            out.append((classes[ev.o_int], float(np.median(seg))))
    return out


def main():
    lib = Library.load(REPO / "out/symskill_library/library.pkl")
    gm = lib.gripper_model
    with open(REPO / "out/symskill_library/extract.pkl", "rb") as f:
        _gm, xs = pickle.load(f)
    jobs = [(EPI / "sim" / "verified" / f"{x['episode_id']}.npz", x["events"], x["classes"], gm.settle_frames)
            for x in xs if x["source"] == "sim"]
    with Pool(2) as pool:
        pairs = [p for r in pool.map(_openings, jobs, chunksize=16) for p in r]
    stats = {}
    for c in sorted({c for c, _ in pairs}):
        v = np.array([o for cc, o in pairs if cc == c])
        stats[c] = (float(v.mean()), float(v.std() + 1e-6))
    print("sim holding openings per class:", json.dumps({k: [round(a, 4), round(b, 4)] for k, (a, b) in stats.items()}))
    summary = {}
    for p in sorted((EPI / "real").glob("real_*.npz")):
        if p.name.endswith(".tracks.npz"):
            continue
        ep = load_episode(p)
        objs, meta = real_tracks.estimate(ep, gm, lib, stats)
        ep2 = replace(ep, objects=objs, meta={**ep.meta, "perception": meta})
        save_episode(ep2, EPI / "real")
        summary[ep.episode_id] = {k: (v if k != "class_distribution" else
                                      {c: round(w, 3) for c, w in sorted(v.items(), key=lambda x: -x[1])[:3]})
                                  for k, v in meta.items()}
    (REPO / "out/symskill_stats/real_tracks.json").write_text(json.dumps({"opening_stats": stats, "episodes": summary},
                                                                            indent=1))
    cls = [max(v["class_distribution"], key=v["class_distribution"].get) for v in summary.values()
           if "class_distribution" in v]
    print({c: cls.count(c) for c in set(cls)})


if __name__ == "__main__":
    main()
