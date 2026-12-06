#!/usr/bin/env python3
"""Auto health report & Playwright key-frame PNG generator for recorded Track C episodes.

Computes per-episode `health.json` strictly offline from `frames.json`, `truth.json`, `events.json`,
and `meta.json` (nothing in `brain/` imports this module), generates 1600x900 dashboard key-frame
PNGs (`keyframes/<t>_<event>.png`), and writes run-level `summary.txt` and `index.md`.

Usage:
    uv run python scripts/episode_health.py <episodes_dir> [--episode <id>] [--keyframes] [--overwrite-keyframes]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _table_signed_height(pos: np.ndarray, table_true: dict | None) -> float:
    p = np.asarray(pos, dtype=np.float64)
    if table_true and "normal" in table_true:
        n = np.asarray(table_true["normal"], dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        d = float(table_true.get("offset_world", 0.0))
        return float(np.dot(n, p) + d)
    return float(p[2])


def _sigma_pos_m(b: dict) -> float:
    cov = b.get("cov_6x6")
    if cov and len(cov) >= 3:
        var_mean = (
            max(0.0, float(cov[0][0])) + max(0.0, float(cov[1][1])) + max(0.0, float(cov[2][2]))
        ) / 3.0
        return math.sqrt(var_mean)
    sd_mm = b.get("sd_mm")
    if sd_mm and len(sd_mm) >= 3:
        return math.sqrt((sd_mm[0] ** 2 + sd_mm[1] ** 2 + sd_mm[2] ** 2) / 3.0) / 1000.0
    return 0.0


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text)).strip("_").lower()
    return s[:36] or "event"


def compute_episode_health(ep_dir: Path) -> dict[str, Any]:
    """Compute perception & tracking health metrics for one recorded episode and write health.json."""
    meta = json.loads((ep_dir / "meta.json").read_text())
    frames = json.loads((ep_dir / "frames.json").read_text())
    truth_frames = json.loads((ep_dir / "truth.json").read_text()) if (ep_dir / "truth.json").exists() else []

    n_frames = min(len(frames), len(truth_frames))
    # Initial truth positions (pick spots / original resting locations of parts)
    initial_part_positions: dict[str, tuple[str, np.ndarray]] = {}
    if n_frames > 0:
        for o in truth_frames[0].get("objects", []):
            if o["id"] != "fixture":
                initial_part_positions[o["id"]] = (o["type_id"], np.asarray(o["pos_world"], dtype=np.float64))

    held_total = 0
    held_tracked = 0
    ghost_frames = 0
    ghost_examples: list[dict] = []
    airborne_dup_frames = 0
    airborne_dup_examples: list[dict] = []
    confidently_wrong_obj_frames = 0
    confidently_wrong_frames_set: set[int] = set()
    first_divergence: dict | None = None

    for i in range(n_frames):
        fr = frames[i]
        tf = truth_frames[i]
        t = float(fr["t"])
        k = int(fr["k"])
        grip_meas = float(fr.get("gripper_meas", 1.0))
        table_true = tf.get("table_true")
        t_parts = [o for o in tf.get("objects", []) if o["id"] != "fixture"]
        b_parts = [b for b in fr.get("belief", []) if b["id"] != "fixture"]

        # 1. Held-part tracking: truth part > 3 cm above table & jaws closed (< 0.8)
        if grip_meas < 0.8:
            for tp in t_parts:
                tp_pos = np.asarray(tp["pos_world"], dtype=np.float64)
                h_above = _table_signed_height(tp_pos, table_true)
                if h_above > 0.03:
                    held_total += 1
                    tracked = False
                    best_d = float("inf")
                    for bp in b_parts:
                        if float(bp.get("existence", 0.0)) < 0.3:
                            continue
                        d = float(np.linalg.norm(np.asarray(bp["pos_world"], dtype=np.float64) - tp_pos))
                        best_d = min(best_d, d)
                        if d <= 0.03:
                            tracked = True
                    if tracked:
                        held_tracked += 1
                    elif first_divergence is None:
                        first_divergence = {
                            "frame_idx": i,
                            "k": k,
                            "t": round(t, 3),
                            "object_id": tp["id"],
                            "truth_id": tp["id"],
                            "type_id": tp["type_id"],
                            "reason": "held_part_untracked",
                            "pos_err_mm": (None if not math.isfinite(best_d) else round(best_d * 1000.0, 1)),
                            "existence": None,
                            "sd_pos_mm": None,
                        }

        # Per-belief-object checks
        frame_has_ghost = False
        frame_has_air_dup = False
        for bp in b_parts:
            ex = float(bp.get("existence", 0.0))
            if ex < 0.3:
                continue
            bp_pos = np.asarray(bp["pos_world"], dtype=np.float64)
            # Nearest truth part
            nearest_t = None
            nearest_d = float("inf")
            for tp in t_parts:
                d = float(np.linalg.norm(bp_pos - np.asarray(tp["pos_world"], dtype=np.float64)))
                if d < nearest_d:
                    nearest_d = d
                    nearest_t = tp

            sigma_m = _sigma_pos_m(bp)
            err_mm = nearest_d * 1000.0 if math.isfinite(nearest_d) else float("inf")
            sd_mm = sigma_m * 1000.0

            # 2. Ghost left behind at pick spot: exist >= 0.3, > 5 cm from any current truth part,
            #    within 5 cm of an initial truth part position (where a part used to be)
            if nearest_d > 0.05:
                for orig_id, (_orig_cls, orig_pos) in initial_part_positions.items():
                    if float(np.linalg.norm(bp_pos - orig_pos)) <= 0.05:
                        frame_has_ghost = True
                        if len(ghost_examples) < 5:
                            ghost_examples.append(
                                {
                                    "frame_idx": i,
                                    "k": k,
                                    "t": round(t, 3),
                                    "belief_id": bp["id"],
                                    "type_id": bp["type_id"],
                                    "existence": round(ex, 3),
                                    "orig_truth_id": orig_id,
                                    "nearest_truth_dist_mm": round(err_mm, 1),
                                }
                            )
                        if first_divergence is None:
                            first_divergence = {
                                "frame_idx": i,
                                "k": k,
                                "t": round(t, 3),
                                "object_id": bp["id"],
                                "truth_id": orig_id,
                                "type_id": bp["type_id"],
                                "reason": "ghost_left_at_pick_spot",
                                "pos_err_mm": round(err_mm, 1),
                                "existence": round(ex, 3),
                                "sd_pos_mm": round(sd_mm, 1),
                            }
                        break

                # 3. Airborne duplicate: exist >= 0.3, > 4 cm above table, > 5 cm from any truth part
                h_bp = _table_signed_height(bp_pos, table_true)
                if h_bp > 0.04:
                    frame_has_air_dup = True
                    if len(airborne_dup_examples) < 5:
                        airborne_dup_examples.append(
                            {
                                "frame_idx": i,
                                "k": k,
                                "t": round(t, 3),
                                "belief_id": bp["id"],
                                "type_id": bp["type_id"],
                                "existence": round(ex, 3),
                                "height_above_table_mm": round(h_bp * 1000.0, 1),
                                "nearest_truth_dist_mm": round(err_mm, 1),
                            }
                        )
                    if first_divergence is None:
                        first_divergence = {
                            "frame_idx": i,
                            "k": k,
                            "t": round(t, 3),
                            "object_id": bp["id"],
                            "truth_id": (nearest_t["id"] if nearest_t else None),
                            "type_id": bp["type_id"],
                            "reason": "airborne_duplicate",
                            "pos_err_mm": round(err_mm, 1),
                            "existence": round(ex, 3),
                            "sd_pos_mm": round(sd_mm, 1),
                        }

            # 4. Confidently wrong: exist >= 0.7 and pos_err > max(15 mm, 3 * sigma_pos)
            thresh_m = max(0.015, 3.0 * sigma_m)
            if ex >= 0.7 and nearest_d > thresh_m:
                confidently_wrong_obj_frames += 1
                confidently_wrong_frames_set.add(i)
                if first_divergence is None:
                    first_divergence = {
                        "frame_idx": i,
                        "k": k,
                        "t": round(t, 3),
                        "object_id": bp["id"],
                        "truth_id": (nearest_t["id"] if nearest_t else None),
                        "type_id": bp["type_id"],
                        "reason": "confidently_wrong",
                        "pos_err_mm": round(err_mm, 1),
                        "existence": round(ex, 3),
                        "sd_pos_mm": round(sd_mm, 1),
                    }

        if frame_has_ghost:
            ghost_frames += 1
        if frame_has_air_dup:
            airborne_dup_frames += 1

    # Also check if a truth part vanished completely from belief at any frame (if no earlier divergence)
    if first_divergence is None:
        for i in range(n_frames):
            fr = frames[i]
            tf = truth_frames[i]
            t_parts = [o for o in tf.get("objects", []) if o["id"] != "fixture"]
            b_parts = [
                b
                for b in fr.get("belief", [])
                if b["id"] != "fixture" and float(b.get("existence", 0.0)) >= 0.3
            ]
            for tp in t_parts:
                tp_pos = np.asarray(tp["pos_world"], dtype=np.float64)
                if not any(
                    float(np.linalg.norm(np.asarray(bp["pos_world"]) - tp_pos)) <= 0.05 for bp in b_parts
                ):
                    first_divergence = {
                        "frame_idx": i,
                        "k": int(fr["k"]),
                        "t": round(float(fr["t"]), 3),
                        "object_id": None,
                        "truth_id": tp["id"],
                        "type_id": tp["type_id"],
                        "reason": "truth_part_missing_from_belief",
                        "pos_err_mm": None,
                        "existence": 0.0,
                        "sd_pos_mm": None,
                    }
                    break
            if first_divergence is not None:
                break

    held_frac = (held_tracked / held_total) if held_total > 0 else None
    health = {
        "episode_id": meta.get("episode_id", ep_dir.name),
        "task_id": meta.get("task_id", ep_dir.name),
        "seed": meta.get("seed"),
        "success": bool(meta.get("success")),
        "symbolic_success": bool(meta.get("symbolic_success")),
        "false_accept": bool(meta.get("false_accept")),
        "failure": meta.get("failure"),
        "n_frames": n_frames,
        "held_part_tracked_frames": held_tracked,
        "held_part_total_frames": held_total,
        "held_part_tracked_fraction": (None if held_frac is None else round(held_frac, 4)),
        "ghost_frames": ghost_frames,
        "ghost_examples": ghost_examples,
        "airborne_duplicate_frames": airborne_dup_frames,
        "airborne_duplicate_examples": airborne_dup_examples,
        "confidently_wrong_object_frames": confidently_wrong_obj_frames,
        "confidently_wrong_frames": len(confidently_wrong_frames_set),
        "first_divergence": first_divergence,
    }
    health["summary_line"] = format_health_line(health)
    (ep_dir / "health.json").write_text(json.dumps(health, indent=2))
    return health


def format_health_line(h: dict) -> str:
    held = (
        f"{h['held_part_tracked_frames']}/{h['held_part_total_frames']}"
        if h["held_part_total_frames"] > 0
        else "n/a"
    )
    div = h.get("first_divergence")
    div_s = (
        f"t={div['t']:.2f}s f={div['frame_idx']} {div['reason']} ({div.get('object_id') or div.get('truth_id')})"
        if div
        else "none"
    )
    status = "FALSE_ACCEPT" if h["false_accept"] else ("PASS" if h["success"] else "FAIL")
    return (
        f"{h['episode_id']:40s} | {status:12s} | held={held:6s} | ghost={h['ghost_frames']:3d} | "
        f"air_dup={h['airborne_duplicate_frames']:3d} | conf_wrong={h['confidently_wrong_object_frames']:3d} | "
        f"first_div={div_s} | fail={h.get('failure')}"
    )


def select_keyframe_specs(ep_dir: Path, health: dict) -> list[dict]:
    """Choose key frames: first divergence, each grasp, each release, failure, and final frame."""
    frames = json.loads((ep_dir / "frames.json").read_text())
    events = json.loads((ep_dir / "events.json").read_text()) if (ep_dir / "events.json").exists() else []
    if not frames:
        return []

    def nearest_idx(t_val: float) -> int:
        return min(range(len(frames)), key=lambda i: abs(float(frames[i]["t"]) - float(t_val)))

    chosen: list[dict] = []
    seen_keys: set[tuple[int, str]] = set()

    def add(idx: int, label: str, cam_mode: str = "reproj", tab: str = "errors") -> None:
        idx = max(0, min(len(frames) - 1, int(idx)))
        key = (idx, label)
        if key in seen_keys:
            return
        seen_keys.add(key)
        t_val = float(frames[idx]["t"])
        chosen.append(
            {
                "frame_idx": idx,
                "t": round(t_val, 2),
                "label": label,
                "filename": f"{t_val:06.2f}s_{_slug(label)}.png",
                "cam_mode": cam_mode,
                "tab": tab,
            }
        )

    # 1. First divergence
    div = health.get("first_divergence")
    if div is not None:
        add(int(div["frame_idx"]), f"first_divergence_{div['reason']}", cam_mode="reproj", tab="errors")

    # 1b. Representative ghost / held-untracked frame (if distinct from first divergence)
    ghost_ex = health.get("ghost_examples") or []
    if ghost_ex:
        g_idx = int(ghost_ex[0]["frame_idx"])
        if div is None or g_idx != int(div["frame_idx"]):
            add(g_idx, "ghost_left_behind", cam_mode="reproj", tab="errors")

    # 2. Grasp, release, failure events (deduplicated within 1s per kind)
    last_t_by_kind: dict[str, float] = {}
    for ev in events:
        kind = str(ev.get("kind", ""))
        if kind not in ("grasp", "release", "failure"):
            continue
        t_ev = float(ev.get("t", 0.0))
        if kind in last_t_by_kind and abs(t_ev - last_t_by_kind[kind]) < 0.75:
            continue
        last_t_by_kind[kind] = t_ev
        idx = nearest_idx(t_ev)
        if kind == "grasp":
            add(idx, f"grasp_{ev.get('primitive', '')}", cam_mode="rgb", tab="candidates")
        elif kind == "release":
            add(idx, f"release_{ev.get('primitive', '')}", cam_mode="reproj", tab="errors")
        elif kind == "failure":
            add(idx, f"failure_{ev.get('primitive', '')}", cam_mode="reproj", tab="errors")

    # 3. Always include initial frame (0) if <2 keyframes, and always include final frame
    if len(chosen) < 2:
        add(0, "initial", cam_mode="rgb", tab="candidates")
    add(len(frames) - 1, "final", cam_mode="reproj", tab="errors")

    chosen.sort(key=lambda x: (x["frame_idx"], x["label"]))
    return chosen


def render_keyframes_playwright(
    episodes_dir: Path, ep_ids: list[str], *, overwrite: bool = False, port: int = 18779
) -> dict[str, list[str]]:
    """Render 1600x900 full-dashboard key-frame PNGs for the requested episodes via Playwright."""
    from playwright.sync_api import sync_playwright

    # Ensure health.json exists and collect work list
    work: list[tuple[str, list[dict]]] = []
    out_map: dict[str, list[str]] = {}
    for ep_id in ep_ids:
        ep_dir = episodes_dir / ep_id
        if not (ep_dir / "meta.json").exists() or not (ep_dir / "frames.json").exists():
            continue
        health = compute_episode_health(ep_dir)
        specs = select_keyframe_specs(ep_dir, health)
        kf_dir = ep_dir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        pending = [s for s in specs if overwrite or not (kf_dir / s["filename"]).exists()]
        out_map[ep_id] = [str(kf_dir / s["filename"]) for s in specs]
        if pending:
            work.append((ep_id, pending))

    if not work:
        return out_map

    env = os.environ.copy()
    env["TMPDIR"] = "/tmp"
    srv = subprocess.Popen(
        [
            sys.executable,
            str(REPO / "tools" / "dashboard" / "serve.py"),
            str(episodes_dir),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    time.sleep(1.2)
    try:
        os.environ["TMPDIR"] = "/tmp"
        chrome_path = "/usr/bin/google-chrome" if Path("/usr/bin/google-chrome").exists() else None
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": ["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        }
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path

        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            for ep_id, specs in work:
                kf_dir = episodes_dir / ep_id / "keyframes"
                page.goto(
                    f"http://127.0.0.1:{port}/?episode={ep_id}", wait_until="networkidle", timeout=30000
                )
                page.wait_for_function(
                    "window.__dashboard && window.__dashboard.state.frames.length > 0", timeout=20000
                )
                page.wait_for_timeout(700)
                for spec in specs:
                    idx = spec["frame_idx"]
                    mode = spec["cam_mode"]
                    tab = spec["tab"]
                    page.evaluate(
                        """([idx, tab]) => {
                            const sl = document.getElementById('frameSlider');
                            sl.value = String(idx);
                            sl.dispatchEvent(new Event('input'));
                            window.__dashboard.switchTab(tab);
                        }""",
                        [idx, tab],
                    )
                    page.click(f".sync-btn[data-mode='{mode}']")
                    page.wait_for_timeout(550)
                    page.screenshot(path=str(kf_dir / spec["filename"]), full_page=False)
                print(f"[keyframes] {ep_id}: rendered {len(specs)} PNGs", flush=True)
            browser.close()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
    return out_map


def write_run_index(episodes_dir: Path) -> tuple[Path, Path]:
    """Compute/refresh health.json for every episode in `episodes_dir` and write summary.txt + index.md."""
    healths = []
    for sub in sorted(episodes_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_") or not (sub / "meta.json").exists():
            continue
        healths.append(compute_episode_health(sub))

    summary_lines = [h["summary_line"] for h in healths]
    summary_path = episodes_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + ("\n" if summary_lines else ""))

    md_lines = [
        f"# Episode Debug Health Index (`{episodes_dir.name}`)",
        "",
        (
            f"Total recorded episodes: **{len(healths)}** · "
            f"Failed: **{sum(1 for h in healths if not h['success'])}** · "
            f"False accepts: **{sum(1 for h in healths if h['false_accept'])}**"
        ),
        "",
        "| Episode | Outcome | Held Tracked | Ghosts | Air Dups | Conf. Wrong | First Divergence | Failure | Keyframes |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for h in healths:
        ep_id = h["episode_id"]
        status = "**FALSE ACCEPT**" if h["false_accept"] else ("PASS" if h["success"] else "FAIL")
        held = (
            f"{h['held_part_tracked_frames']}/{h['held_part_total_frames']}"
            if h["held_part_total_frames"] > 0
            else "—"
        )
        div = h.get("first_divergence")
        div_s = (
            f"`t={div['t']:.2f}s` f{div['frame_idx']} {div['reason']} ({div.get('object_id') or div.get('truth_id')})"
            if div
            else "—"
        )
        kf_dir = episodes_dir / ep_id / "keyframes"
        kfs = sorted(kf_dir.glob("*.png")) if kf_dir.is_dir() else []
        kf_links = " · ".join(f"[{p.stem}]({ep_id}/keyframes/{p.name})" for p in kfs) if kfs else "—"
        md_lines.append(
            f"| `{ep_id}` | {status} | {held} | {h['ghost_frames']} | {h['airborne_duplicate_frames']} | "
            f"{h['confidently_wrong_object_frames']} | {div_s} | `{h.get('failure') or '—'}` | {kf_links} |"
        )
    index_path = episodes_dir / "index.md"
    index_path.write_text("\n".join(md_lines) + "\n")
    return summary_path, index_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute episode health.json, keyframe PNGs, and run index.md.")
    ap.add_argument("episodes_dir", type=str)
    ap.add_argument("--episode", action="append", default=[], help="Specific episode id(s) to process")
    ap.add_argument("--keyframes", action="store_true", help="Also render Playwright key-frame PNGs")
    ap.add_argument(
        "--failed-only",
        action="store_true",
        help="Render key-frame PNGs only for failed or false-accept episodes",
    )
    ap.add_argument("--overwrite-keyframes", action="store_true")
    ap.add_argument("--port", type=int, default=18779)
    args = ap.parse_args()

    ep_root = Path(args.episodes_dir).resolve()
    if args.episode:
        ep_ids = list(args.episode)
    else:
        ep_ids = sorted(
            sub.name
            for sub in ep_root.iterdir()
            if sub.is_dir() and not sub.name.startswith("_") and (sub / "meta.json").exists()
        )
    health_by_ep = {}
    for ep_id in ep_ids:
        h = compute_episode_health(ep_root / ep_id)
        health_by_ep[ep_id] = h
        print(h["summary_line"])
    if args.keyframes:
        kf_ids = (
            [eid for eid in ep_ids if not health_by_ep[eid]["success"] or health_by_ep[eid]["false_accept"]]
            if args.failed_only
            else ep_ids
        )
        if kf_ids:
            render_keyframes_playwright(ep_root, kf_ids, overwrite=args.overwrite_keyframes, port=args.port)
    summary_p, index_p = write_run_index(ep_root)
    print(f"Wrote {summary_p} and {index_p}")


if __name__ == "__main__":
    main()
