"""Summarise teacher generation (C1): per primitive x part x posture success, failure reasons,
safety peaks and fixture-pose coverage, from out/symskill_stats/sim_demos.jsonl.

    python scripts/symskill_demo_stats.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    with open(REPO / "out/symskill_stats/sim_demos.jsonl") as fh:
        rs = [json.loads(line) for line in fh]
    per_prim = defaultdict(lambda: [0, 0])
    per_part = defaultdict(lambda: [0, 0])
    fails = Counter()
    peaks = defaultdict(float)
    fixture = []
    for r in rs:
        out = r["outcome"]
        for k, v in (out.get("safety_peaks") or {}).items():
            peaks[k] = max(peaks[k], float(v))
        if "fixture_pose" in r:
            fixture.append(r["fixture_pose"])
        for p in r.get("primitives", []):
            per_prim[p["primitive"]][1] += 1
            per_prim[p["primitive"]][0] += bool(p["ok"])
            key = f"{p['primitive'].split(':')[0]}:{p.get('part_id')}"
            per_part[key][1] += 1
            per_part[key][0] += bool(p["ok"])
            if not p["ok"]:
                f = (p["attempts"][-1].get("failure") if p["attempts"] else None) or "released but not seated"
                fails[(p["primitive"], f.split(" (")[0][:80])] += 1
        if not r.get("primitives"):
            fails[("episode", (out.get("failure_reason") or "")[:80])] += 1
    xs = [f["x"] for f in fixture]
    ys = [f["y"] for f in fixture]
    yaws = [f["yaw"] for f in fixture]
    summary = {
        "jobs": len(rs),
        "verified": sum(bool(r["outcome"]["verified"]) for r in rs),
        "protective_stops": sum(bool(r["outcome"].get("protective_stop")) for r in rs),
        "specs": len({r["spec_path"] for r in rs}),
        "per_primitive": {
            k: {"ok": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(per_prim.items())
        },
        "per_part": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(per_part.items())},
        "failure_reasons": [{"primitive": k[0], "reason": k[1], "n": n} for k, n in fails.most_common()],
        "max_safety_peaks_all_jobs": dict(peaks),
        "fixture_pose_range": {
            "x": [min(xs), max(xs)],
            "y": [min(ys), max(ys)],
            "yaw": [min(yaws), max(yaws)],
        }
        if xs
        else None,
    }
    (REPO / "out/symskill_stats/sim_demos_summary.json").write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {k: summary[k] for k in ("jobs", "verified", "protective_stops", "specs", "fixture_pose_range")},
            indent=1,
        )
    )
    for k, v in summary["per_primitive"].items():
        print(f"{v['ok']:5d}/{v['n']:<5d} {k}")


if __name__ == "__main__":
    main()
