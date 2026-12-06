#!/usr/bin/env python3
"""17-task × N-seed Track C evaluation table runner with automatic episode recording & health reports.

Follows the exact `/tmp/full17_*/run.py` evaluation pattern, and enforces AGENTS.md:
- `--record <dir>` (enabled by default -> `<out>/episodes`): automatically re-records every failed
  or false-accept episode through `scripts/record_episode.py`, computes `health.json`, renders
  dashboard key-frame PNGs (`keyframes/*.png`), and writes `<record_dir>/index.md`.
- `--record-all`: records every perception-fed episode inline via `scripts/record_episode.py`
  instead of re-recording failures afterwards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DEFAULT_CASES: list[tuple[str, str]] = [
    ("hv_05_nut_m36_pocket", "out/symskill_evals/evals/tasks/packs/tier_v1/hv_05_nut_m36_pocket.json"),
    ("on_02_far_nut_to_pocket", "out/symskill_evals/evals/tasks/packs/tier_o1/on_02_far_nut_to_pocket.json"),
    (
        "gp_04_mid_nut_pocket_2decoys",
        "out/symskill_evals/evals/tasks/packs/tier_g1/gp_04_mid_nut_pocket_2decoys.json",
    ),
    ("a4_bolt_standing_in_tray", "out/symskill_evals/evals/tasks/packs/tier_a/a4_bolt_standing_in_tray.json"),
    (
        "w_26_ord_two_nuts_pockets",
        "out/symskill_evals/evals/tasks/packs/tier_w6/w_26_ord_two_nuts_pockets.json",
    ),
    (
        "nc_f3_two_nuts_on_edge_pockets",
        "out/symskill_evals/evals/tasks/packs/tier_n7/nc_f3_two_nuts_on_edge_pockets.json",
    ),
    (
        "nc_a2_large_nut_then_small_nut",
        "out/symskill_evals/evals/tasks/packs/tier_n1/nc_a2_large_nut_then_small_nut.json",
    ),
    (
        "jm_07_short_bolt_stand_tray",
        "out/symskill_evals/evals/tasks/packs/tier_d2/jm_07_short_bolt_stand_tray.json",
    ),
    (
        "nc_f1_nut_m24_on_edge_pocket",
        "out/symskill_evals/evals/tasks/packs/tier_n6/nc_f1_nut_m24_on_edge_pocket.json",
    ),
    (
        "w_46_near_tray_nut_pocket",
        "out/symskill_evals/evals/tasks/packs/tier_w10/w_46_near_tray_nut_pocket.json",
    ),
    (
        "hv_09_bolt_m30_stand_tray",
        "out/symskill_evals/evals/tasks/packs/tier_v2/hv_09_bolt_m30_stand_tray.json",
    ),
    (
        "w_50_near_robot_nut_pocket",
        "out/symskill_evals/evals/tasks/packs/tier_w11/w_50_near_robot_nut_pocket.json",
    ),
    (
        "hv_17_nut_m30_pocket_decoy",
        "out/symskill_evals/evals/tasks/packs/tier_v3/hv_17_nut_m30_pocket_decoy.json",
    ),
    (
        "hv_18_nut_m24_pocket_2decoys",
        "out/symskill_evals/evals/tasks/packs/tier_v3/hv_18_nut_m24_pocket_2decoys.json",
    ),
    ("w_07_n36_on_edge_pocket", "out/symskill_evals/evals/tasks/packs/tier_w2/w_07_n36_on_edge_pocket.json"),
    ("b3_two_nuts_to_pockets", "out/symskill_evals/evals/tasks/packs/tier_b/b3_two_nuts_to_pockets.json"),
    (
        "nc_f2_nut_m30_on_edge_pocket",
        "out/symskill_evals/evals/tasks/packs/tier_n6/nc_f2_nut_m30_on_edge_pocket.json",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Track C eval table with automatic failure recording & health reports."
    )
    ap.add_argument("--out", required=True, help="Output run directory (e.g. /tmp/full17_run)")
    ap.add_argument("--record", default=None, help="Episodes output dir (default: <out>/episodes)")
    ap.add_argument("--record-all", action="store_true", help="Record every camera_perturbed episode inline")
    ap.add_argument("--no-keyframes", action="store_true", help="Skip Playwright key-frame PNG rendering")
    ap.add_argument(
        "--modes", nargs="+", default=["oracle", "camera_perturbed"], choices=["oracle", "camera_perturbed"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[1000, 1001, 1002])
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case names")
    ap.add_argument("--episode-seconds", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--record-workers", type=int, default=1)
    args = ap.parse_args()

    outdir = Path(args.out).resolve()
    record_dir = Path(args.record).resolve() if args.record else (outdir / "episodes")
    outdir.mkdir(parents=True, exist_ok=True)

    selected_cases = DEFAULT_CASES
    if args.cases:
        wanted = set(args.cases)
        selected_cases = [(n, s) for n, s in DEFAULT_CASES if n in wanted]

    env = os.environ.copy()
    env.update(
        MUJOCO_GL="egl",
        PYTHONPATH=".",
        RC_SAFETY_STOP="enforce",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        JOINT_POSE_FIT_WORKERS="3",
        CHANCE_SAMPLE_WORKERS="3",
    )

    jobs = []
    for mode in args.modes:
        (outdir / mode).mkdir(parents=True, exist_ok=True)
        for name, spec in selected_cases:
            for seed in args.seeds:
                jp = outdir / mode / f"{name}_{seed}.json"
                if jp.exists() and jp.stat().st_size:
                    continue
                jobs.append((mode, name, spec, seed, jp))

    print(
        f"Table jobs: {len(jobs)} modes={args.modes} record_dir={record_dir} record_all={args.record_all}",
        flush=True,
    )

    def run_one(job):
        mode, name, spec, seed, jp = job
        ep = jp.with_suffix(".err")
        t = time.time()
        if mode == "camera_perturbed" and args.record_all:
            ep_id = f"{name}_seed{seed}"
            cmd = [
                "uv",
                "run",
                "python",
                "scripts/record_episode.py",
                "--spec",
                spec,
                "--seed",
                str(seed),
                "--perturb-cameras",
                "--episode-seconds",
                str(args.episode_seconds),
                "--out",
                str(record_dir),
                "--episode-id",
                ep_id,
            ]
            try:
                with ep.open("w") as je:
                    rc = subprocess.run(
                        cmd, cwd=REPO, env=env, stdout=je, stderr=subprocess.STDOUT, timeout=1200, check=False
                    ).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            res_path = record_dir / ep_id / "result.json"
            if res_path.exists():
                data = json.loads(res_path.read_text())
            else:
                data = {"success": False, "failure": f"record_all rc {rc}"}
        else:
            cmd = [
                "uv",
                "run",
                "python",
                "scripts/symskill_hybrid_eval.py",
                "--spec",
                spec,
                "--seed",
                str(seed),
                "--episode-seconds",
                str(args.episode_seconds),
            ]
            if mode == "camera_perturbed":
                cmd.extend(["--perception-fed", "--perturb-cameras"])
            try:
                with jp.open("w") as jo, ep.open("w") as je:
                    rc = subprocess.run(
                        cmd, cwd=REPO, env=env, stdout=jo, stderr=je, timeout=1200, check=False
                    ).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            try:
                data = json.loads(jp.read_text())
            except Exception:
                data = {"success": False, "failure": f"runner rc {rc} / invalid json"}
        data["runner_wall_s"] = round(time.time() - t, 1)
        data["mode"] = mode
        data["case"] = name
        data["seed"] = seed
        jp.write_text(json.dumps(data, indent=1, default=str))
        return mode, name, seed, data

    started = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        for mode, name, seed, data in pool.map(run_one, jobs):
            done += 1
            print(
                f"{done:3d}/{len(jobs)} {mode:16s} {name:32s} {seed} ok={data.get('success')!s:5s} "
                f"sym={data.get('symbolic_success')!s:5s} sec={data.get('seconds')!s:6s} "
                f"wall={data.get('runner_wall_s')!s:5s} fail={data.get('failure')}",
                flush=True,
            )
    print(f"Table finished in {round(time.time() - started, 1)}s", flush=True)

    # Automatic failure / false-accept recording (unless already recorded inline)
    if "camera_perturbed" in args.modes and not args.record_all:
        rec_cmd = [
            "uv",
            "run",
            "python",
            "scripts/record_episode.py",
            "--from-run",
            str(outdir),
            "--out",
            str(record_dir),
            "--workers",
            str(args.record_workers),
        ]
        subprocess.run(rec_cmd, cwd=REPO, env=env, check=False)

    # Auto health reports + Playwright key-frame PNGs + index.md
    if record_dir.exists():
        h_cmd = ["uv", "run", "--with", "playwright", "python", "scripts/episode_health.py", str(record_dir)]
        if not args.no_keyframes:
            h_cmd.append("--keyframes")
        subprocess.run(h_cmd, cwd=REPO, env=env, check=False)


if __name__ == "__main__":
    main()
