"""Summarise C3 evaluation logs: task success, failure modes, per-operator effect success, and
MuJoCo vs Isaac per operator.

    python3 scripts/symskill_eval_summary.py out/symskill_stats/eval_heldout.jsonl \
        [--isaac out/symskill_stats/isaac_eval.jsonl] [--out out/symskill_stats/eval_summary.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def per_operator(rows) -> dict:
    ops = defaultdict(lambda: [0, 0])
    for r in rows:
        for a in r.get("actions") or []:
            if "effects_ok" in a:
                ops[a["op"]][1] += 1
                ops[a["op"]][0] += bool(a["effects_ok"])
    return {k: {"ok": v[0], "n": v[1]} for k, v in sorted(ops.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mujoco")
    ap.add_argument("--isaac", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.mujoco)]
    tier = defaultdict(lambda: [0, 0])
    for r in rows:
        t = Path(r["spec"]).parent.name
        tier[t][1] += 1
        tier[t][0] += bool(r.get("success"))
    acts = Counter((x["kind"], x.get("result")) for r in rows for x in r.get("actions") or [])
    out = {
        "runs": len(rows), "success": sum(bool(r.get("success")) for r in rows),
        "goal_unmapped": sum(bool(r.get("goal_unmapped_parts")) for r in rows),
        "protective_stops": sum(bool(r.get("protective_stop")) for r in rows),
        "failures": Counter((r.get("failure") or "ok")[:70] for r in rows).most_common(),
        "per_tier": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(tier.items())},
        "skill_results": [[k[0], k[1], n] for k, n in acts.most_common()],
        "per_operator_mujoco": per_operator(rows),
    }
    if a.isaac:
        irows = [json.loads(line) for line in open(a.isaac) if line.strip()]
        out["isaac"] = {"runs": len(irows), "goal_reached": sum(bool(r.get("goal_reached")) for r in irows),
                        "failures": Counter((r.get("failure") or "ok")[:70] for r in irows).most_common()}
        mj = {(Path(r["spec"]).name, r["seed"]): r for r in rows}
        both = [(mj[(Path(r["spec"]).name, r["seed"])], r) for r in irows if (Path(r["spec"]).name, r["seed"]) in mj]
        out["paired"] = {"n": len(both), "mujoco_success": sum(bool(m.get("success")) for m, _ in both),
                         "mujoco_goal_reached": sum(bool(m.get("goal_reached")) for m, _ in both),
                         "isaac_goal_reached": sum(bool(i.get("goal_reached")) for _, i in both)}
        po_m, po_i = per_operator([m for m, _ in both]), per_operator([i for _, i in both])
        out["per_operator_paired"] = {k: {"mujoco": po_m.get(k), "isaac": po_i.get(k)} for k in sorted(set(po_m) | set(po_i))}
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("per_operator")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
