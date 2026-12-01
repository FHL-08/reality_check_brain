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
    """Per operator: attempts, skill converged (result 'done'), add effects observed afterwards
    (out of the attempts whose effects were checked, i.e. followed by another perception)."""
    ops = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        for a in r.get("actions") or []:
            o = ops[a["op"]]
            o[0] += 1
            o[1] += a.get("result") == "done"
            if a.get("effects_ok") is not None:
                o[3] += 1
                o[2] += bool(a["effects_ok"])
    return {k: {"n": v[0], "converged": v[1], "ok": v[2], "checked": v[3]} for k, v in sorted(ops.items())}


def first_action_pairs(both) -> dict:
    """Paired runs whose first action is the same grounded operator in both simulators (same
    start state, same skill, same target): skill converged / effects observed in each."""
    out = defaultdict(lambda: {"n": 0, "mujoco_converged": 0, "isaac_converged": 0, "mujoco_ok": 0, "isaac_ok": 0})
    for m, i in both:
        am, ai = (m.get("actions") or [None])[0], (i.get("actions") or [None])[0]
        if not am or not ai or am["action"] != ai["action"]:
            continue
        o = out[am["op"]]
        o["n"] += 1
        o["mujoco_converged"] += am.get("result") == "done"
        o["isaac_converged"] += ai.get("result") == "done"
        o["mujoco_ok"] += bool(am.get("effects_ok"))
        o["isaac_ok"] += bool(ai.get("effects_ok"))
    return dict(sorted(out.items()))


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
        start = lambda r: bool(r.get("goal_reached")) and not r.get("actions")  # noqa: E731  goal atoms true before any action
        out["paired"] = {"n": len(both), "mujoco_success": sum(bool(m.get("success")) for m, _ in both),
                         "mujoco_goal_reached": sum(bool(m.get("goal_reached")) for m, _ in both),
                         "isaac_goal_reached": sum(bool(i.get("goal_reached")) for _, i in both),
                         "goal_true_at_start": {"mujoco": sum(start(m) for m, _ in both), "isaac": sum(start(i) for _, i in both)},
                         "first_action_same": sum(1 for m, i in both if m.get("actions") and i.get("actions")
                                                  and m["actions"][0]["action"] == i["actions"][0]["action"])}
        out["per_task_paired"] = {Path(m["spec"]).stem: {"mujoco_success": bool(m.get("success")),
                                                         "mujoco_goal_reached": bool(m.get("goal_reached")),
                                                         "isaac_goal_reached": bool(i.get("goal_reached")),
                                                         "mujoco_failure": m.get("failure"), "isaac_failure": i.get("failure")}
                                  for m, i in sorted(both, key=lambda x: x[0]["spec"])}
        po_m, po_i = per_operator([m for m, _ in both]), per_operator([i for _, i in both])
        out["per_operator_paired"] = {k: {"mujoco": po_m.get(k), "isaac": po_i.get(k)} for k in sorted(set(po_m) | set(po_i))}
        out["first_action_paired"] = first_action_pairs(both)
        sk = lambda rows: Counter((x["kind"], x.get("result")) for r in rows for x in r.get("actions") or [])  # noqa: E731
        out["skill_results_paired"] = {"mujoco": [[k[0], k[1], n] for k, n in sk([m for m, _ in both]).most_common()],
                                       "isaac": [[k[0], k[1], n] for k, n in sk([i for _, i in both]).most_common()]}
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(("per_", "first_"))}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
