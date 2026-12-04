"""Score rollout records (MuJoCo or Isaac) with the one geometric success criterion
(brain/symskill/evaluation.geometric_success) and write it into each record as "geometric".

    PYTHONPATH=. uv run python scripts/symskill_geometric.py out/symskill_stats/<records>.jsonl [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from symskill_eval_scenarios import local_spec  # noqa: E402

from brain.symskill.evaluation import geometric_success  # noqa: E402

for path in sys.argv[1:]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for r in rows:
        if r.get("snapshots"):
            r["geometric"] = geometric_success(local_spec(r["spec"]), r["seed"], r["snapshots"])
    Path(path).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    ok = sum(bool((r.get("geometric") or {}).get("success")) for r in rows)
    print(f"{path}: {ok}/{len(rows)} geometric success", flush=True)
