"""Stage funnel from results.jsonl rows that carry `stages` (evals/tools/rc_engine_probe.py).

    uv run --no-project evals/tools/stage_funnel.py evals/results/*/*/results.jsonl [--json funnel.json]

Also reads a Modal proxy-eval report (`<name>.json`, rows under `episodes`; family is empty there).

Per system and task family (the row's category, else its tier): the share of goal parts that reached each
stage, where parts stopped, and the top loss stage: the stage most parts failed to reach after reaching the
one before it. `--json` writes flat rows {system, family, stage, reached, total, stopped_here} for a dashboard.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc_engine_probe import STAGES  # noqa: E402

ALL = ("none", *STAGES)


def family_of(r: dict[str, Any], by: str) -> str:
    """The row's group: its category (else tier), its task, or its start case: the task, the goal parts the
    seed's variant asks for, and the profile."""
    if by == "task":
        return str(r.get("task", ""))
    if by == "case":
        return f"{r.get('task', '')} [{'+'.join(sorted(r['stages']))}] {r.get('profile', '')}".strip()
    return str(r.get("category") or r.get("tier") or "")


def contradictions(records: list[dict[str, Any]]) -> list[str]:
    """Rows whose stages disagree with the engine's outcome: each one is a probe bug (or a mismatched row)."""
    out = []
    for r in records:
        if not isinstance(r.get("stages"), dict):
            continue
        where = f"{r.get('system', '')} {r.get('task', '')} seed {r.get('seed')}"
        parts = r["stages"]
        short = [p for p, v in parts.items() if "held" not in v["steps"]]
        if r.get("success") and short:
            out.append(f"{where}: success but {', '.join(short)} never held")
        gone = [p for p, v in parts.items() if v.get("end_met") is False]
        knocked = [e["part"] for e in r.get("events") or [] if e["type"] == "knocked_out"]
        if r.get("success") and (gone or knocked):
            out.append(f"{where}: success but {', '.join(dict.fromkeys(gone + knocked))} not met at the end or knocked out")
        steps = r.get("steps")
        late = [p for p, v in parts.items() if isinstance(steps, int) and any(n > steps for n in v["steps"].values())]
        if late:
            out.append(f"{where}: {', '.join(late)} has a stage after the episode's last step {steps}")
        for p, v in parts.items():
            got = v["steps"]
            if "released" in got and "at_pose" not in got or "lifted" in got and "grasped" not in got \
                    or "grasped" in got and "contacted" not in got:
                out.append(f"{where}: {p} skips a stage it cannot skip ({', '.join(got)})")
        if not r.get("success") and parts and not short and r.get("end_reason") != "protective_stop" \
                and not any(e["type"] in ("decoy_or_clutter_in_goal_seat", "order_violation") for e in r.get("events") or []):
            out.append(f"{where}: every part held, no decoy/order/stop event, yet not a success")
    return out


def funnel(records: list[dict[str, Any]], by: str = "family") -> list[dict[str, Any]]:
    """One group per (system, family): reached[stage], stopped[stage], total goal parts, event counts."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        if not isinstance(r.get("stages"), dict):
            continue
        if by == "part":  # one funnel per goal part of each task
            for name, part in r["stages"].items():
                rows = funnel([{**r, "stages": {name: part}, "events": [e for e in r.get("events") or [] if e.get("part") == name],
                                "category": f"{r.get('task', '')} / {name}"}])
                for sub in rows:
                    g = groups.setdefault((sub["system"], sub["family"]), sub)
                    if g is not sub:
                        for k in ("episodes", "successes", "total"):
                            g[k] += sub[k]
                        for k in ("reached", "stopped", "events"):
                            g[k].update(sub[k])
            continue
        key = (str(r.get("system", "")), family_of(r, by))
        g = groups.setdefault(key, {"system": key[0], "family": key[1], "episodes": 0, "successes": 0, "total": 0,
                                    "reached": Counter(), "stopped": Counter(), "events": Counter()})
        g["episodes"] += 1
        g["successes"] += bool(r.get("success"))
        for part in r["stages"].values():
            g["total"] += 1
            g["stopped"][ALL[part["index"]]] += 1
            g["reached"].update(list(part["steps"]))  # each stage on its own: a pushed part skips grasped and lifted
        g["events"].update(e["type"] for e in r.get("events") or [])
    for g in groups.values():
        lost = {STAGES[i]: g["stopped"][ALL[i]] for i in range(len(STAGES))}
        g["top_loss"] = max(lost, key=lambda s: lost[s]) if any(lost.values()) else None
        g["top_loss_parts"] = lost.get(g["top_loss"], 0)
    return [groups[k] for k in sorted(groups)]


def flat_rows(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"system": g["system"], "family": g["family"], "stage": s, "reached": g["reached"][s],
             "total": g["total"], "stopped_here": g["stopped"][s]} for g in groups for s in STAGES]


def report(groups: list[dict[str, Any]]) -> str:
    lines = ["| system | family | reps ok | parts | " + " | ".join(STAGES) + " | top loss |", "|" + "---|" * (len(STAGES) + 5)]
    for g in groups:
        shares = [f"{100 * g['reached'][s] / g['total']:.0f}%" if g["total"] else "-" for s in STAGES]
        loss = f"{g['top_loss']} ({g['top_loss_parts']}/{g['total']} stop before it)" if g["top_loss"] else "-"
        lines.append(f"| {g['system']} | {g['family']} | {g['successes']}/{g['episodes']} | {g['total']} | "
                     + " | ".join(shares) + f" | {loss} |")
    for g in groups:
        if g["events"]:
            events = ", ".join(f"{k} {v}" for k, v in g["events"].most_common())
            lines.append(f"\n{g['system']} / {g['family']} events over {g['episodes']} episodes: {events}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="write the flat dashboard rows here")
    parser.add_argument("--by", choices=("family", "task", "case", "part"), default="family",
                        help="group by category, by task, by start case (task, goal parts, profile), or by goal part of each task")
    parser.add_argument("--system", help="name for rows that carry none (a report whose policy is a URL)")
    args = parser.parse_args(argv)
    records = load(args)
    groups = funnel(records, args.by)
    missing = sum(1 for r in records if not isinstance(r.get("stages"), dict))
    print(report(groups))
    problems = contradictions(records)
    print(f"\n{len(problems)} contradictions between stages and outcomes" + "".join(f"\n- {p}" for p in problems))
    if missing:
        print(f"\n{missing} of {len(records)} rows have no `stages` (run without the stage probe)", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(flat_rows(groups), indent=1) + "\n", encoding="utf-8")
    return 0


def load(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in args.results:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":  # a Modal proxy-eval report: rows under `episodes`, the system under `policy`
            doc = json.loads(text)
            if "stage_probe" in doc:  # one condition of one episode (eval-re/profile-scores/runs/*/*/*/result.json)
                for ep in doc.get("episodes", [])[:1]:
                    records.append({"system": args.system or "profile-scores", "task": ep.get("task_id"), "profile": doc.get("condition"),
                                    **{k: ep.get(k) for k in ("seed", "success", "score", "steps")}, **doc["stage_probe"]})
                continue
            records += [{"system": args.system or doc.get("policy", path.stem), **row} for row in doc.get("episodes", [])]
        else:
            records += [{"system": args.system or path.stem, **json.loads(line)} for line in text.splitlines() if line.strip()]
    return records


if __name__ == "__main__":
    sys.exit(main())
