#!/usr/bin/env python3
"""Print a part x skill matrix (mean score, successes/reps) per system from scored episodes.

    python3 evals/tools/skill_matrix.py results.jsonl [run.json ...] [--map evals/tasks/skills_map.json]

Inputs: a .jsonl of episode rows, or a run json (score_variant_suite.py's report: {"policy", "episodes"}; or a
bare list of rows). A row needs `task` (or `task_id`), `score` and `success`; its system is `system`, else
`policy`, else the report's `policy`, else the file name. Rows of tasks outside the skills map are ignored.
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

DEFAULT_MAP = Path(__file__).resolve().parents[2] / "evals" / "tasks" / "skills_map.json"


def load_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows, default = [json.loads(line) for line in text.splitlines() if line.strip()], None
    else:
        doc = json.loads(text)
        rows, default = (doc, None) if isinstance(doc, list) else (doc.get("episodes", []), doc.get("policy"))
    for r in rows:
        r.setdefault("system", r.get("policy") or default or path.stem)
    return rows


def matrix(rows: list[dict], skills_map: dict) -> dict[str, dict[tuple[str, str], list[tuple[float, bool]]]]:
    """system -> (part, skill) -> [(score, success), ...]."""
    out: dict = defaultdict(lambda: defaultdict(list))
    tasks = skills_map["tasks"]
    for r in rows:
        meta = tasks.get(r.get("task") or r.get("task_id"))
        if meta is None:
            continue
        out[r["system"]][(meta["part"], meta["skill"])].append((float(r.get("score") or 0.0), bool(r.get("success"))))
    return out


def render(system: str, cells: dict, skills: dict[str, str]) -> str:
    cols = list(skills)
    parts = sorted({p for p, _s in cells})
    width = max([len("part")] + [len(p) for p in parts])
    head = f"{'part':<{width}}  " + "  ".join(f"{c + ' ' + skills[c]:>16}" for c in cols)
    lines = [f"== {system}", head]
    for p in parts:
        row = []
        for c in cols:
            eps = cells.get((p, c))
            if not eps:
                row.append(f"{'-':>16}")
                continue
            mean = sum(s for s, _ok in eps) / len(eps)
            row.append(f"{f'{mean:.1f} ({sum(ok for _s, ok in eps)}/{len(eps)})':>16}")
        lines.append(f"{p:<{width}}  " + "  ".join(row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--map", type=Path, default=DEFAULT_MAP)
    args = ap.parse_args(argv)
    skills_map = json.loads(args.map.read_text(encoding="utf-8"))
    rows = [r for p in args.inputs for r in load_rows(p)]
    by_system = matrix(rows, skills_map)
    if not by_system:
        print("no rows for skill tasks")
        return 1
    print("\n\n".join(render(s, by_system[s], skills_map["skills"]) for s in sorted(by_system)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
