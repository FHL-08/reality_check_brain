#!/usr/bin/env python3
"""Reproducible local `rc_engine` benchmark & A/B evaluator (NO_VLM vs live Qwen3-VL-4B).

Runs the exact official `rc_engine.episode.EpisodeManager` loop (including the updated
always-on `SafetyBox`, `0.6 m/s` flange speed protective stop, `J1/J3` stops, speed/joint
clamp counters, and `SafetyMeter` TCP force/momentum/power peaks).

Examples:
    # Fast 12-seed geometric + V_sca + V_eca + SafetyBox check (~35 s):
    .venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5

    # Full 24-seed public + held-out generalization suite (~70 s):
    .venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5,6,7,8,9,10,11

    # Full A/B benchmark (NO_VLM vs live Qwen3-VL-4B):
    .venv/bin/python scripts/eval_rc_engine.py --mode ab --seeds 0,1,2,3,4,5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_pack_dir(cli_pack: str | None) -> Path:
    candidates: list[Path] = []
    if cli_pack:
        candidates.append(Path(cli_pack).expanduser())
    if os.environ.get("RC_PACK_DIR"):
        candidates.append(Path(os.environ["RC_PACK_DIR"]).expanduser())
    candidates.extend(
        [
            REPO_ROOT / "out" / "contestant_pack_latest" / "reality-check-practice",
        ]
    )
    for cand in candidates:
        if (cand / "engine" / "rc_engine").is_dir():
            return cand
    raise SystemExit(
        "Could not locate `reality-check-practice` contestant pack.\n"
        "Run `./scripts/setup_teammate.sh --pack-zip /path/to/reality-check-contestant-pack.zip`\n"
        "or pass `--pack-dir /path/to/reality-check-practice` (or set RC_PACK_DIR)."
    )


def _setup_env_and_paths(pack_dir: Path, weights_dir: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["RC_WEIGHTS_DIR"] = str(weights_dir)

    extra_paths = [
        REPO_ROOT / "submission",
        pack_dir / "engine",
        pack_dir / "starter" / "rc_sdk",
        pack_dir / "checks" / "rc_checks",
    ]
    for p in reversed(extra_paths):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _run_suite(
    mgr: Any,
    disable_vlm: bool,
    tasks: list[str],
    seeds: list[int],
    max_steps: int,
) -> dict[str, Any]:
    import torch
    from policy.reality_check_policy import RealityCheckPolicy

    os.environ["RC_DISABLE_VLM"] = "1" if disable_vlm else "0"
    tag = "NO_VLM" if disable_vlm else "QWEN3_VL"

    pol = RealityCheckPolicy()
    t_ld = time.perf_counter()
    pol.load()
    load_s = round(time.perf_counter() - t_ld, 2)

    rows: list[dict[str, Any]] = []
    for tid in tasks:
        for seed in seeds:
            rp = mgr.reset({"task_id": tid, "seed": seed})
            ep_id = rp["episode_id"]
            obs = rp["observation"]
            goal_imgs = mgr.env.spec.episode_goal.jpeg(90)
            inst = mgr.env.spec.instruction

            act_t = 0.0
            step = 0
            done = False
            last = rp
            clamps = 0
            while not done and step < max_steps:
                obs_in = {
                    "episode_id": ep_id,
                    "step": step,
                    "instruction": inst,
                    "images": obs["images"],
                    "proprio": obs["proprio"],
                    "goal": goal_imgs,
                }
                t0 = time.perf_counter()
                act = pol.act(obs_in)
                act_t += time.perf_counter() - t0
                last = mgr.step({"episode_id": ep_id, "step": step, "action": act})
                obs = last["observation"]
                step = int(last["step"])
                done = bool(last["done"])
                clamps += sum(int(v) for v in last.get("info", {}).get("speed_scaled", {}).values())

            info = last.get("info", {})
            peaks = info.get("safety_peaks", {})
            pstop = info.get("protective_stop")
            row = {
                "task": tid,
                "seed": seed,
                "success": bool(last.get("success", False)),
                "score": round(float(last.get("score", 0.0)), 2),
                "doneness": round(float(last.get("doneness", 0.0)), 3),
                "quality": round(float(last.get("quality", 0.0)), 3),
                "steps": step,
                "act_s": round(act_t, 2),
                "fmax_n": round(float(peaks.get("tcp_force_n", 0.0)), 1),
                "clamps": clamps,
                "pstop": pstop,
            }
            rows.append(row)
            status = "PASS" if row["success"] else "FAIL"
            print(
                f"[{tag:8s}] {tid:24s} s={seed:2d} {status} score={row['score']:6.2f} "
                f"done={row['doneness']:.2f} Q={row['quality']:.2f} steps={step:4d} "
                f"act={row['act_s']:5.2f}s Fmax={row['fmax_n']:5.1f}N clamps={clamps} pstop={pstop}",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del pol
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"load_s": load_s, "rows": rows}


def _print_summary(label: str, suite: dict[str, Any]) -> None:
    rows = suite["rows"]
    if not rows:
        return
    n_pass = sum(1 for r in rows if r["success"])
    mean_score = sum(r["score"] for r in rows) / len(rows)
    max_f = max(r["fmax_n"] for r in rows)
    tot_clamps = sum(r["clamps"] for r in rows)
    tot_pstops = sum(1 for r in rows if r["pstop"] is not None)
    print(
        f"SUMMARY [{label}]: {n_pass}/{len(rows)} PASS ({100.0 * n_pass / len(rows):.1f}%) | "
        f"mean_score={mean_score:.2f} | max_F={max_f:.1f} N | clamps={tot_clamps} | pstops={tot_pstops} | "
        f"load={suite['load_s']:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Local rc_engine benchmark & A/B evaluator for Reality Check Brain"
    )
    ap.add_argument("--mode", choices=("no-vlm", "vlm", "ab"), default="no-vlm")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--pack-dir", default=None, help="Path to reality-check-practice directory")
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "out" / "submission_weights"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "out" / "eval_rc_engine_results.json"))
    ap.add_argument("--check", action="store_true", help="Also run rc_checks on submission/ and weights-dir")
    args = ap.parse_args()

    pack_dir = _resolve_pack_dir(args.pack_dir)
    weights_dir = Path(args.weights_dir).expanduser().resolve()
    if not weights_dir.is_dir():
        raise SystemExit(
            f"Weights directory not found: {weights_dir}. Run `./scripts/setup_teammate.sh` first."
        )
    _setup_env_and_paths(pack_dir, weights_dir)

    if args.check:
        from rc_checks.repo import check_repo
        from rc_checks.snapshot import check_snapshot

        r_repo = check_repo(REPO_ROOT / "submission")
        r_snap = check_snapshot(weights_dir)
        print("rc_checks.check_repo:", r_repo.ok, r_repo.findings, flush=True)
        print("rc_checks.check_snapshot:", r_snap.ok, r_snap.findings, flush=True)

    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks import builtin_catalog

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cat = builtin_catalog()
    envs = {tid: cat.make(tid) for tid in tasks}
    mgr = EpisodeManager(envs, jpeg_quality=90)

    out: dict[str, Any] = {"pack_dir": str(pack_dir), "weights_dir": str(weights_dir)}
    if args.mode in ("no-vlm", "ab"):
        print(
            "=== SUITE A: WITHOUT Qwen3-VL-4B (Geometric + DepthAnythingV2 + V_sca + V_eca + V_box) ===",
            flush=True,
        )
        out["no_vlm"] = _run_suite(mgr, disable_vlm=True, tasks=tasks, seeds=seeds, max_steps=args.max_steps)
        _print_summary("NO_VLM", out["no_vlm"])
    if args.mode in ("vlm", "ab"):
        print(
            "=== SUITE B: WITH LIVE Qwen3-VL-4B (+ DepthAnythingV2 + V_sca + V_eca + V_box) ===", flush=True
        )
        out["with_vlm"] = _run_suite(
            mgr, disable_vlm=False, tasks=tasks, seeds=seeds, max_steps=args.max_steps
        )
        _print_summary("QWEN3_VL", out["with_vlm"])

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
