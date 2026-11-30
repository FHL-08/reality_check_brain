"""8-Task Public + Unseen Hidden Generalization Benchmark Suite for Reality Check (`engine-v2` exact scorer).

Evaluates any Reality Check Schema v3 `Policy` class directly against the official `TabletopEnv`
(MuJoCo 4.0.1, `public` scene variation: 4 rooms, lighting, ±1.5 cm/±1.5° camera jitter, ±4 cm/±15°
fixture pose, clutter, decoys) across:
  - 2 Official Public Tasks: `bolt_to_tray`, `bolt_and_nut_to_fixture`
  - 6 Unseen Synthetic Hidden Tasks covering EVERY official `TableTask` / `Goal` mechanism:
      1. `h1_standing_bolt_in_tray`    (pose: standing upright on head in tray)
      2. `h2_washer_then_bolt_in_bore` (ordered stack: washer over bore_m30 -> bolt through washer)
      3. `h3_washer_on_standing_bolt`  (table stack: washer around shank of standing bolt)
      4. `h4_two_nuts_hex_sort`        (rotation + sorting: M24 on-edge/flat & M36 nuts into hex pockets + decoy)
      5. `h5_m24_bolt_and_m36_nut`     (unseen sizes: M24 bolt lying/leaning -> bore_m24 + M36 nut -> hex_m36)
      6. `h6_ordered_two_bolts`        (ordered insertion: M16 -> bore_m16, then M24 -> bore_m24)

Computes the exact official contest formula:
    total = (p1 + p2 + 1.5 * mean_4(hidden) * 4) / 8   (or exact weighted average over tasks run)

Usage:
    MUJOCO_GL=egl PYTHONPATH=.:out/contestant_pack/reality-check-practice/engine:out/contestant_pack/reality-check-practice/starter/rc_sdk \\
      uv run --with mujoco==4.0.1 --with scipy --with opencv-python-headless --with pillow --with numpy \\
      python evals/generalization_suite.py --policy policy.spatial_goal_policy:SpatialGoalPolicy --seeds 0,1,2,3
"""
from __future__ import annotations

import argparse
import base64
import importlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
RC_ENGINE_DIR = REPO_ROOT / "out" / "contestant_pack" / "reality-check-practice" / "engine"
RC_SDK_DIR = REPO_ROOT / "out" / "contestant_pack" / "reality-check-practice" / "starter" / "rc_sdk"
for _p in (str(REPO_ROOT), str(RC_ENGINE_DIR), str(RC_SDK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


SYNTHETIC_HIDDEN_TASK_SPECS: list[dict[str, Any]] = [
    {
        "task_id": "h1_standing_bolt_in_tray",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "1",
        "instructions": [
            "Pick up the bolt and stand it upright on its head in the tray.",
            "Stand the bolt on its head inside the tray.",
        ],
        "clutter": [{"part": "nut_m12"}, {"part": "washer_m16"}],
        "parts": [
            {
                "id": "bolt",
                "part": "bolt_m24x70",
                "spawn": {
                    "xy": [0.72, -0.22],
                    "jitter": [0.05, 0.05],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 180,
                    "pose": {"standing": 2, "lying": 2},
                },
            }
        ],
        "goals": [{"part": "bolt", "seat": "tray", "pose": "standing"}],
        "ordered": False,
    },
    {
        "task_id": "h2_washer_then_bolt_in_bore",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "2",
        "instructions": [
            "First place the washer flat over the largest round hole, then insert the bolt through the washer into that hole.",
            "Put the washer over the big hole and insert the bolt through it.",
        ],
        "clutter": [{"part": "nut_m12"}, {"part": "nut_m16"}],
        "parts": [
            {
                "id": "washer",
                "part": "washer_m33",
                "spawn": {"xy": [0.64, -0.16], "jitter": [0.025, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 30},
            },
            {
                "id": "bolt",
                "part": "bolt_m30x100",
                "spawn": {
                    "xy": [0.83, -0.32],
                    "jitter": [0.025, 0.025],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 45,
                    "pose": {"lying": 3, "standing": 1},
                },
            },
        ],
        "goals": [
            {"part": "washer", "seat": "bore_m30"},
            {"part": "bolt", "seat": "bore_m30", "on": "washer"},
        ],
        "ordered": True,
    },
    {
        "task_id": "h3_washer_on_standing_bolt",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "3",
        "instructions": [
            "Place the washer onto the standing bolt so it rests around the shank on the bolt head.",
            "Stack the washer around the shank of the upright bolt.",
        ],
        "clutter": [{"part": "nut_m12"}],
        "parts": [
            {
                "id": "base_bolt",
                "part": "bolt_m30x100",
                "spawn": {
                    "xy": [0.65, -0.18],
                    "jitter": [0.025, 0.025],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 60,
                    "pose": {"standing": 1},
                },
            },
            {
                "id": "washer",
                "part": "washer_m33",
                "spawn": {"xy": [0.87, -0.26], "jitter": [0.025, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 30},
            },
        ],
        "goals": [{"part": "washer", "on": "base_bolt"}],
        "ordered": False,
    },
    {
        "task_id": "h4_two_nuts_hex_sort",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "4",
        "instructions": [
            "Seat the smallest nut and the largest nut in their matching hex pockets.",
            "Sort the smallest and largest hex nuts into their matching hexagonal pockets.",
        ],
        "clutter": [{"part": "washer_m12"}, {"part": "washer_m16"}],
        "parts": [
            {
                "id": "small_nut",
                "part": "nut_m24",
                "spawn": {
                    "xy": [0.66, -0.16],
                    "jitter": [0.03, 0.025],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 60,
                    "pose": {"lying": 3, "on_edge": 1},
                },
            },
            {
                "id": "big_nut",
                "part": "nut_m36",
                "spawn": {
                    "xy": [0.76, -0.32],
                    "jitter": [0.03, 0.025],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 60,
                    "pose": {"lying": 1},
                },
            },
            {
                "id": "decoy_nut",
                "part": "nut_m30",
                "spawn": {"xy": [0.87, -0.10], "jitter": [0.025, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 60},
            },
        ],
        "goals": [
            {"part": "small_nut", "seat": "hex_m24"},
            {"part": "big_nut", "seat": "hex_m36"},
        ],
        "decoys": [{"part": "decoy_nut", "not_in": ["hex_m24", "hex_m30", "hex_m36"]}],
        "ordered": False,
        "spawn_swap": True,
    },
    {
        "task_id": "h5_m24_bolt_and_m36_nut",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "1",
        "instructions": [
            "Insert the larger bolt into its matching round hole and seat the nut in its matching hex pocket.",
            "Seat the medium bolt in the middle hole and the large nut in the largest hex pocket.",
        ],
        "clutter": [{"part": "washer_m12"}, {"part": "washer_m20"}],
        "parts": [
            {
                "id": "med_bolt",
                "part": "bolt_m24x70",
                "spawn": {
                    "xy": [0.70, -0.16],
                    "jitter": [0.035, 0.025],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 30,
                    "pose": {"lying": 7, "leaning": 3},
                },
            },
            {
                "id": "decoy_bolt",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.70, -0.34], "jitter": [0.035, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 30},
            },
            {
                "id": "big_nut",
                "part": "nut_m36",
                "spawn": {"xy": [0.87, -0.10], "jitter": [0.025, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 45},
            },
        ],
        "goals": [
            {"part": "med_bolt", "seat": "bore_m24"},
            {"part": "big_nut", "seat": "hex_m36"},
        ],
        "decoys": [{"part": "decoy_bolt", "not_in": ["bore_m16", "bore_m24", "bore_m30"]}],
        "ordered": False,
        "spawn_swap": True,
    },
    {
        "task_id": "h6_ordered_two_bolts",
        "kind": "tabletop",
        "visibility": "hidden",
        "wire_id": "2",
        "instructions": [
            "First insert the smaller bolt into its matching hole, then insert the larger bolt into its matching hole.",
            "Put the shorter bolt in its hole first, then the longer bolt in its hole.",
        ],
        "clutter": [{"part": "washer_m16"}],
        "parts": [
            {
                "id": "small_bolt",
                "part": "bolt_m16x50",
                "spawn": {"xy": [0.68, -0.16], "jitter": [0.035, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 35},
            },
            {
                "id": "med_bolt",
                "part": "bolt_m24x70",
                "spawn": {"xy": [0.72, -0.33], "jitter": [0.035, 0.025], "yaw_deg": 0, "yaw_jitter_deg": 35},
            },
        ],
        "goals": [
            {"part": "small_bolt", "seat": "bore_m16"},
            {"part": "med_bolt", "seat": "bore_m24"},
        ],
        "ordered": True,
    },
]


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _raw_obs_to_v3(raw_obs: Any, goal_jpegs: dict[str, str], episode_id: str, step: int, task_id: str, instruction: str) -> dict[str, Any]:
    imgs = {k: _encode_jpeg_b64(v) for k, v in raw_obs.images.items()}
    return {
        "schema_version": 3,
        "episode_id": episode_id,
        "step": step,
        "task_id": task_id,
        "instruction": instruction,
        "images": imgs,
        "goal": goal_jpegs,
        "proprio": {
            "joint_pos": [float(x) for x in raw_obs.joint_pos],
            "joint_vel": [float(x) for x in raw_obs.joint_vel],
            "gripper": float(raw_obs.gripper),
            "ee_pos": [float(x) for x in raw_obs.ee_pos],
            "ee_quat": [float(x) for x in raw_obs.ee_quat],
        },
    }


def load_policy_class(entry_point: str) -> Any:
    mod_name, attr_name = entry_point.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, attr_name)
    pol = cls()
    pol.load()
    return pol


def run_single_episode(env: Any, policy: Any, task_id: str, seed: int, *, max_steps: int = 1200, act_budget_s: float = 90.0) -> dict[str, Any]:
    from rc_engine.schema import JointDelta

    raw_obs = env.reset(seed=seed)
    ep_id = f"{task_id}_s{seed}"
    instruction = str(env.episode.instruction if env.episode is not None else env.spec.instruction)
    goal_imgs = env.episode_goal.frames()
    goal_jpegs = {k: _encode_jpeg_b64(v) for k, v in goal_imgs.items()}

    step = 0
    policy_s = 0.0
    act_calls = 0
    done = False
    last_res: Any = None
    end_reason = "step_limit"

    while not done and step < max_steps:
        if policy_s >= act_budget_s:
            end_reason = "act_budget_exceeded"
            break
        v3_obs = _raw_obs_to_v3(raw_obs, goal_jpegs, ep_id, step, task_id, instruction)
        t0 = time.perf_counter()
        act = policy.act(v3_obs)
        dt_act = time.perf_counter() - t0
        policy_s += dt_act
        act_calls += 1

        from rc_engine.schema import parse_action
        parsed_actions = parse_action(act)

        for jd in parsed_actions:
            if done or step >= max_steps:
                break
            res = env.step(jd)
            raw_obs = res.obs
            done = bool(res.done)
            last_res = res
            step += 1
            if done:
                end_reason = "done"
                break

    ev = env.evaluate()
    score = float(last_res.score) if last_res is not None else 0.0
    quality = float(last_res.quality) if (last_res is not None and last_res.quality is not None) else 0.0
    quality_limit = (last_res.quality_limit if last_res is not None else None) or ev.quality_limit
    success = bool(last_res.success) if last_res is not None else False
    pstop = (last_res.limits or {}).get("protective_stop") if (last_res is not None and getattr(last_res, "limits", None)) else None
    if pstop is not None:
        end_reason = "protective_stop"
    return {
        "task": task_id,
        "seed": seed,
        "success": success,
        "score": round(score, 2),
        "doneness": round(float(ev.doneness), 3),
        "quality": round(quality, 3),
        "quality_limit": quality_limit,
        "steps": step,
        "sim_seconds": round(step / 20.0, 2),
        "act_calls": act_calls,
        "policy_seconds": round(policy_s, 3),
        "mean_act_ms": round(1000.0 * policy_s / max(act_calls, 1), 2),
        "end_reason": end_reason,
        "protective_stop": pstop,
        "violations": list(ev.violations),
    }


def build_task_registry() -> dict[str, Any]:
    from rc_engine.tasks.tabletop import TASKS, TableTask

    reg = dict(TASKS)
    for spec in SYNTHETIC_HIDDEN_TASK_SPECS:
        t = TableTask.from_json(spec, default_visibility="hidden")
        reg[t.task_id] = t
    return reg


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark any Schema v3 Policy on 2 public + 6 unseen synthetic hidden tasks.")
    ap.add_argument("--policy", required=True, help="Entry point `module:ClassName`")
    ap.add_argument("--tasks", default="all", help="Comma-separated task IDs, 'public', 'hidden', or 'all'")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--out-json", default="out/eval_generalization/summary.json")
    args = ap.parse_args()

    from rc_engine.tasks.tabletop import TabletopEnv

    reg = build_task_registry()
    pub_ids = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    hid_ids = [s["task_id"] for s in SYNTHETIC_HIDDEN_TASK_SPECS]
    if args.tasks == "all":
        wanted = pub_ids + hid_ids
    elif args.tasks == "public":
        wanted = pub_ids
    elif args.tasks == "hidden":
        wanted = hid_ids
    else:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    policy = load_policy_class(args.policy)

    rows: list[dict[str, Any]] = []
    per_task: dict[str, list[dict[str, Any]]] = {}
    for tid in wanted:
        env = TabletopEnv(reg[tid])
        per_task[tid] = []
        for s in seeds:
            row = run_single_episode(env, policy, tid, s, max_steps=args.max_steps)
            rows.append(row)
            per_task[tid].append(row)
            print("[eval_gen]", json.dumps(row), flush=True)

    task_means = {
        tid: {
            "mean_score": round(float(np.mean([r["score"] for r in rs])), 2),
            "success_rate": round(float(np.mean([1.0 if r["success"] else 0.0 for r in rs])), 3),
            "mean_steps": round(float(np.mean([r["steps"] for r in rs])), 1),
            "mean_act_ms": round(float(np.mean([r["mean_act_ms"] for r in rs])), 2),
        }
        for tid, rs in per_task.items()
    }
    pub_scores = [task_means[t]["mean_score"] for t in pub_ids if t in task_means]
    hid_scores = [task_means[t]["mean_score"] for t in hid_ids if t in task_means]
    pub_mean = float(np.mean(pub_scores)) if pub_scores else 0.0
    hid_mean = float(np.mean(hid_scores)) if hid_scores else 0.0
    # Official weighted formula: (2*pub_mean + 4*1.5*hid_mean) / 8 = 0.25*pub_mean + 0.75*hid_mean
    weighted_total = (0.25 * pub_mean + 0.75 * hid_mean) if (pub_scores and hid_scores) else (pub_mean or hid_mean)

    summary = {
        "policy": args.policy,
        "seeds": seeds,
        "public_mean_score": round(pub_mean, 2),
        "hidden_mean_score": round(hid_mean, 2),
        "weighted_contest_score": round(weighted_total, 2),
        "overall_success_rate": round(float(np.mean([1.0 if r["success"] else 0.0 for r in rows])), 3),
        "per_task": task_means,
        "episodes": rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GENERALIZATION SUITE SUMMARY ===\n" + json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
