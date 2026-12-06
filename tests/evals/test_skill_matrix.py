"""skill_matrix.py groups episode rows into a part x skill matrix per system."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "evals" / "tools"))
import skill_matrix as sm


def test_matrix_from_jsonl_and_run_json(tmp_path, capsys) -> None:
    jsonl = tmp_path / "results.jsonl"
    jsonl.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"system": "a", "task": "sk_a_bolt_m16_lying", "score": 80, "success": True},
                {"system": "a", "task": "sk_a_bolt_m16_standing", "score": 0, "success": False},
                {"system": "a", "task": "sk_b_bolt_m16_hole", "score": 50, "success": True},
                {
                    "system": "a",
                    "task": "hv_01_bolt_m16_tray",
                    "score": 99,
                    "success": True,
                },  # not a skill task
            ]
        )
        + "\n"
    )
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps(
            {"policy": "b", "episodes": [{"task": "sk_e_bolt_then_nut", "score": 30, "success": False}]}
        )
    )

    rows = sm.load_rows(jsonl) + sm.load_rows(run)
    m = sm.matrix(rows, json.loads(sm.DEFAULT_MAP.read_text()))
    assert m["a"][("bolt_m16x50", "A")] == [(80.0, True), (0.0, False)]  # two start states pool per part
    assert m["a"][("bolt_m16x50", "B")] == [(50.0, True)]
    assert m["b"][("bolt_m24x70>nut_m30", "E")] == [(30.0, False)]
    assert len(m["a"]) == 2

    assert sm.main([str(jsonl), str(run)]) == 0
    out = capsys.readouterr().out
    assert "== a" in out and "== b" in out
    assert "40.0 (1/2)" in out and "50.0 (1/1)" in out and "30.0 (0/1)" in out
