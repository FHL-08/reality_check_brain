"""Unseen Compositional Generalization Stress Suite (testing SymSkill A* + Qwen3-VL beyond the 8-task suite).

Tests 6 genuinely unseen novel task compositions directly on official MuJoCo 4.0.1 `TabletopEnv`:
  1. `u1_standing_bolt_to_bore`     (Primitive #7: standing bolt -> 180-deg lay-flat regrasp -> bore_m24)
  2. `u2_washer_only_over_bore`     (Primitive #9: washer-only goal over bore_m30, centered <= 5 mm)
  3. `u3_reverse_order_two_bolts`   (Primitive #3: "Insert the larger bolt AFTER the smaller bolt is in")
  4. `u4_negation_decoy_bolt`       (Primitive #4: "Seat only the smaller bolt in its hole and leave the large bolt out")
  5. `u5_two_parts_tray_packing`    (Primitive #11: pack BOTH bolt and nut cleanly into the 95x222 mm tray)
  6. `u6_nearest_tray_referent`     (Primitive #2: two same-size M16 bolts -> put the bolt nearest to the tray in bore_m16)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LEARN_SCRIPTS = REPO_ROOT / "evals"
sys.path.insert(0, str(LEARN_SCRIPTS))
import generalization_suite as e

sys.path.insert(0, str(REPO_ROOT / "submission"))
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

UNSEEN_STRESS_SPECS: list[dict[str, Any]] = [
    {
        "task_id": "u1_standing_bolt_to_bore",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "1",
        "instructions": [
            "Insert the standing bolt into its matching round hole.",
            "Pick up the upright bolt and seat it vertically into the medium bore.",
        ],
        "parts": [
            {
                "id": "bolt",
                "part": "bolt_m24x70",
                "spawn": {
                    "xy": [0.70, -0.26],
                    "jitter": [0.04, 0.04],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 180,
                    "pose": {"standing": 1},
                },
            },
        ],
        "goals": [{"part": "bolt", "seat": "bore_m24"}],
        "ordered": False,
    },
    {
        "task_id": "u2_washer_only_over_bore",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "2",
        "instructions": [
            "Place the washer flat over the largest round hole.",
            "Center the washer on top of the M30 hole.",
        ],
        "parts": [
            {
                "id": "washer",
                "part": "washer_m33",
                "spawn": {"xy": [0.64, -0.22], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 30},
            },
            {
                "id": "decoy_nut",
                "part": "nut_m30",
                "spawn": {"xy": [0.80, -0.34], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 60},
            },
        ],
        "goals": [{"part": "washer", "seat": "bore_m30"}],
        "ordered": False,
    },
    {
        "task_id": "u3_reverse_order_two_bolts",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "3",
        "instructions": [
            "Insert the larger bolt into its hole after the smaller bolt is seated in its hole.",
            "Before inserting the larger bolt into its hole, seat the smaller bolt in its hole.",
        ],
        "parts": [
            {
                "id": "small_bolt",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.64, -0.22], "jitter": [0.025, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
            {
                "id": "med_bolt",
                "part": "bolt_m24x70",
                "spawn": {"xy": [0.74, -0.34], "jitter": [0.025, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
        ],
        "goals": [
            {"part": "small_bolt", "seat": "bore_m16"},
            {"part": "med_bolt", "seat": "bore_m24"},
        ],
        "ordered": True,
    },
    {
        "task_id": "u4_negation_decoy_bolt",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "4",
        "instructions": [
            "Seat only the smaller bolt in its round hole and leave the M30 bolt out.",
            "Put the M16 bolt in its hole; keep the M30 hole empty.",
        ],
        "parts": [
            {
                "id": "small_bolt",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.64, -0.24], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
            {
                "id": "decoy_bolt",
                "part": "bolt_m30x100",
                "spawn": {"xy": [0.76, -0.38], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
        ],
        "goals": [{"part": "small_bolt", "seat": "bore_m16"}],
        "ordered": False,
    },
    {
        "task_id": "u5_two_parts_tray_packing",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "1",
        "instructions": [
            "Place both the bolt and the nut into the tray.",
            "Put the bolt and the nut inside the tray.",
        ],
        "parts": [
            {
                "id": "bolt",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.64, -0.26], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
            {
                "id": "nut",
                "part": "nut_m30",
                "spawn": {"xy": [0.80, -0.24], "jitter": [0.03, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 60},
            },
        ],
        "goals": [
            {"part": "bolt", "seat": "tray"},
            {"part": "nut", "seat": "tray"},
        ],
        "ordered": False,
    },
    {
        "task_id": "u6_nearest_tray_referent",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "2",
        "instructions": [
            "Put the bolt nearest to the tray into its matching round hole.",
            "Seat the bolt closest to the tray in the M16 hole.",
        ],
        "parts": [
            {
                "id": "bolt_a",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.54, -0.22], "jitter": [0.02, 0.02], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
            {
                "id": "bolt_b",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.80, -0.36], "jitter": [0.02, 0.02], "yaw_deg": 0, "yaw_jitter_deg": 180},
            },
        ],
        "goals": [{"part": "bolt_a", "seat": "bore_m16"}],
        "ordered": False,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policy.reality_check_policy:RealityCheckPolicy")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--out-json", default="out/unseen_stress.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    policy = e.load_policy_class(args.policy)
    per_task: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for spec in UNSEEN_STRESS_SPECS:
        tid = spec["task_id"]
        try:
            task = TableTask.from_json(spec, default_visibility="hidden")
        except Exception as exc:
            print(f"[stress] skipped {tid} ({exc})", flush=True)
            continue
        env = TabletopEnv(task)
        per_task[tid] = []
        for s in seeds:
            row = e.run_single_episode(env, policy, tid, s, max_steps=1200)
            rows.append(row)
            per_task[tid].append(row)
            print("[stress]", json.dumps(row), flush=True)

    summary = {
        "policy": args.policy,
        "seeds": seeds,
        "overall_success_rate": round(float(np.mean([1.0 if r["success"] else 0.0 for r in rows])), 3)
        if rows
        else 0.0,
        "mean_score": round(float(np.mean([r["score"] for r in rows])), 2) if rows else 0.0,
        "per_task": {
            tid: {
                "success_rate": round(float(np.mean([1.0 if r["success"] else 0.0 for r in rs])), 3),
                "mean_score": round(float(np.mean([r["score"] for r in rs])), 2),
            }
            for tid, rs in per_task.items()
        },
        "episodes": rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UNSEEN STRESS SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
