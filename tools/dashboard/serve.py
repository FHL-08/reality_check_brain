#!/usr/bin/env python3
"""Local HTTP server for RoboView (Track C Episode Debug & Planner Inspector).

Usage:
    uv run python tools/dashboard/serve.py <episodes_dir> [--port 8765] [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import functools
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_RUNS_LOCK = threading.Lock()
_RUNS: list[dict] = []
_RUN_PROCS: dict[str, subprocess.Popen] = {}
_STATE_LOCK = threading.Lock()

_SELECTOR_WORDS = (
    "smallest",
    "smaller",
    "small",
    "largest",
    "larger",
    "bigger",
    "big",
    "short",
    "shorter",
    "shortest",
    "long",
    "longer",
    "longest",
    "widest",
    "mid-sized",
    "medium-sized",
    "middle-sized",
    "medium",
    "middle",
    "second-largest",
    "nearest",
    "nearer",
    "closest",
    "farthest",
    "farther",
    "furthest",
)

_ORDER_WORDS = ("first", "then", "after", "before", "next", "finally", "once", "second")


def _load_task_catalog() -> tuple[list[str], list[dict]]:
    catalog_by_id: dict[str, dict] = {
        "bolt_to_tray": {
            "task_id": "bolt_to_tray",
            "tier": "public",
            "ordered": False,
            "instruction": "Place the bolt in the tray.",
            "instructions": ["Place the bolt in the tray."],
            "n_goals": 1,
            "goals": [],
        },
        "bolt_and_nut_to_fixture": {
            "task_id": "bolt_and_nut_to_fixture",
            "tier": "public",
            "ordered": False,
            "instruction": "Insert the bolt into its hole and seat the nut in its hex pocket.",
            "instructions": ["Insert the bolt into its hole and seat the nut in its hex pocket."],
            "n_goals": 2,
            "goals": [],
        },
    }
    pack_roots = [
        REPO_ROOT / "evals" / "tasks" / "packs",
        REPO_ROOT / "out" / "symskill_evals" / "evals" / "tasks" / "packs",
    ]
    for root in pack_roots:
        if not root.exists():
            continue
        for jp in sorted(root.glob("*/*.json")):
            tid = jp.stem
            if tid in catalog_by_id:
                continue
            tier = jp.parent.name
            try:
                data = json.loads(jp.read_text())
                instrs = data.get("instructions") or []
                if not instrs and data.get("instruction"):
                    instrs = [data["instruction"]]
                goals = data.get("goals") or []
                variants = data.get("variants") or []
                if variants and isinstance(variants[0], dict):
                    v0 = variants[0]
                    if not instrs:
                        v_instrs = v0.get("instructions") or []
                        if not v_instrs and v0.get("instruction"):
                            v_instrs = [v0["instruction"]]
                        instrs = v_instrs
                    if not goals:
                        goals = v0.get("goals") or []
                catalog_by_id[tid] = {
                    "task_id": str(data.get("task_id") or tid),
                    "tier": tier,
                    "ordered": bool(data.get("ordered", False)),
                    "instruction": str(instrs[0]) if instrs else "",
                    "instructions": [str(x) for x in instrs[:3]],
                    "n_goals": len(goals),
                    "goals": goals,
                }
            except Exception:
                catalog_by_id[tid] = {
                    "task_id": tid,
                    "tier": tier,
                    "ordered": False,
                    "instruction": "",
                    "instructions": [],
                    "n_goals": 0,
                    "goals": [],
                }
    ids = sorted(catalog_by_id.keys())
    catalog = [catalog_by_id[k] for k in ids]
    return ids, catalog


def _list_available_tasks() -> list[str]:
    ids, _ = _load_task_catalog()
    return ids


def _trace_instruction_regex(text: str) -> dict:
    """Run the exact SymSkill regex parser and return step-by-step regex matches."""
    from brain.symskill import goal_binding as gb

    raw = str(text or "").strip()
    lower = raw.lower()
    if not raw:
        return {
            "raw": "",
            "tokens": [],
            "shapes": [],
            "explicit_classes": [],
            "selectors": [],
            "excluded_kinds": [],
            "clauses": [],
            "goals": [],
            "ordered": False,
        }

    parsed = gb.parse_instruction_specification(raw)

    tokens: list[dict] = []
    for m in re.finditer(r"\b(bolts?|nuts?|washers?|fasteners?|parts?|pieces?|items?)\b", lower):
        tokens.append({"start": m.start(), "end": m.end(), "text": raw[m.start() : m.end()], "kind": "shape"})
    for m in re.finditer(r"\bm(?:12|16|20|24|30|33|36)(?:x\d+)?\b", lower):
        tokens.append({"start": m.start(), "end": m.end(), "text": raw[m.start() : m.end()], "kind": "size"})
    selector_all = (
        *_SELECTOR_WORDS,
        "leftmost",
        "rightmost",
        "frontmost",
        "backmost",
        "topmost",
        "bottommost",
        "left",
        "right",
        "front",
        "back",
        "center",
        "centre",
        "standing",
        "upright",
        "flat",
    )
    for w in selector_all:
        for m in re.finditer(rf"\b{re.escape(w)}\b", lower):
            tokens.append({"start": m.start(), "end": m.end(), "text": raw[m.start() : m.end()], "kind": "selector"})
    for m in re.finditer(r"\b(tray|bin|box|hole|bore|socket|pocket|recess|hex|slot|fixture)\b", lower):
        tokens.append({"start": m.start(), "end": m.end(), "text": raw[m.start() : m.end()], "kind": "seat"})
    for w in _ORDER_WORDS:
        for m in re.finditer(rf"\b{re.escape(w)}\b", lower):
            tokens.append({"start": m.start(), "end": m.end(), "text": raw[m.start() : m.end()], "kind": "order"})
    # Deduplicate overlapping spans (prefer earlier start, then longer match, then shape > size > selector > seat > order)
    _kind_prio = {"shape": 0, "size": 1, "selector": 2, "seat": 3, "order": 4}
    tokens.sort(key=lambda t: (t["start"], -(t["end"] - t["start"]), _kind_prio.get(t["kind"], 9)))
    dedup_tokens: list[dict] = []
    last_end = -1
    for tok in tokens:
        if tok["start"] >= last_end:
            dedup_tokens.append(tok)
            last_end = tok["end"]
    tokens = dedup_tokens

    raw_clauses = gb._split_top_level_clauses(raw)
    excluded_kinds: set[str] = set()
    clause_steps: list[dict] = []
    for cl in raw_clauses:
        cl_low = cl.lower()
        if gb._is_exclusion_clause(cl_low):
            kinds = [k for _, k, _ in gb._kind_mentions(cl_low)]
            excluded_kinds.update(kinds)
            clause_steps.append(
                {
                    "text": cl,
                    "role": "exclusion",
                    "excluded_kinds": kinds,
                    "subject": "",
                    "destination": "",
                    "seat": "",
                    "on_kind": "",
                    "standing": False,
                    "refs": [],
                }
            )
            continue
        clause_steps.append({"text": cl, "role": "pending"})

    has_prior_goal = False
    last_kind = ""
    last_seat = ""
    last_bore_seat = ""
    for item in clause_steps:
        if item["role"] == "exclusion":
            continue
        cl = item["text"]
        cl_low = cl.lower()
        if gb._is_start_state_clause(cl_low, has_prior_goal=has_prior_goal):
            km = gb._kind_mentions(cl_low)
            if len(km) == 1:
                last_kind = km[0][1]
            item.update(
                {
                    "role": "start_state",
                    "subject": cl,
                    "destination": "",
                    "seat": "",
                    "on_kind": "",
                    "standing": False,
                    "refs": [],
                }
            )
            continue
        subj_text, dest_text, is_standing = gb._split_subject_and_destination(cl)
        seat, on_kind = gb._parse_seat_text(dest_text)
        if on_kind == "washer" and seat in ("", "matching_bore"):
            seat = last_bore_seat if last_bore_seat else "matching_bore"
        if not seat and not on_kind and last_seat == "tray":
            seat = "tray"
        refs = gb._parse_subject_refs(
            subj_text,
            inherited_kind=last_kind,
            excluded_kinds=tuple(sorted(excluded_kinds)),
        )
        if refs:
            has_prior_goal = True
            last_kind = refs[-1]["kind"]
        if seat:
            last_seat = seat
            if seat.startswith("bore_") or seat == "matching_bore":
                last_bore_seat = seat
        item.update(
            {
                "role": "goal",
                "subject": subj_text,
                "destination": dest_text,
                "seat": seat,
                "on_kind": on_kind,
                "standing": bool(is_standing),
                "refs": refs,
            }
        )

    goals_out = []
    for g in parsed.get("goals") or ():
        gd = asdict(g) if hasattr(g, "__dataclass_fields__") else dict(g)
        goals_out.append(gd)

    return {
        "raw": raw,
        "tokens": tokens,
        "shapes": list(parsed.get("shapes") or ()),
        "explicit_classes": list(parsed.get("explicit_classes") or ()),
        "selectors": list(parsed.get("selectors") or ()),
        "excluded_kinds": sorted(excluded_kinds),
        "clauses": clause_steps,
        "goals": goals_out,
        "ordered": bool(parsed.get("ordered", False)),
    }


def _build_episode_analysis(ep_dir: Path, rel_name: str) -> dict:
    meta = json.loads((ep_dir / "meta.json").read_text()) if (ep_dir / "meta.json").exists() else {}
    result = json.loads((ep_dir / "result.json").read_text()) if (ep_dir / "result.json").exists() else {}
    events = json.loads((ep_dir / "events.json").read_text()) if (ep_dir / "events.json").exists() else []
    planner_traces = (
        json.loads((ep_dir / "planner_trace.json").read_text())
        if (ep_dir / "planner_trace.json").exists()
        else []
    )

    instruction = str(result.get("instruction") or meta.get("instruction") or "")
    regex_trace = _trace_instruction_regex(instruction)

    input_images: dict[str, str | None] = {}
    frames_dir = ep_dir / "frames"
    for view in ("wrist", "left", "right"):
        p = frames_dir / f"f0000_{view}_rgb.jpg"
        if not p.exists() and frames_dir.exists():
            matches = sorted(frames_dir.glob(f"*_{view}_rgb.jpg"))
            p = matches[0] if matches else p
        input_images[view] = f"/episodes/{rel_name}/frames/{p.name}" if p.exists() else None

    frames_meta = json.loads((ep_dir / "frames.json").read_text()) if (ep_dir / "frames.json").exists() else []
    input_images_t = float(frames_meta[0]["t"]) if frames_meta and "t" in frames_meta[0] else 0.0

    # Stamp actions and driver_events with real recorded timestamps from events.json
    bindings = result.get("bindings") or []
    raw_actions = result.get("actions") or []
    raw_driver_events = result.get("events") or []

    timed_action_ts = [
        float(ev["t"])
        for ev in events
        if isinstance(ev.get("data"), dict) and "action" in ev["data"]
    ]
    actions = []
    for idx, a in enumerate(raw_actions):
        item = dict(a) if isinstance(a, dict) else {"action": str(a)}
        if not item.get("t") and idx < len(timed_action_ts):
            item["t"] = timed_action_ts[idx]
        actions.append(item)

    # Match each driver_event by primitive name in chronological order (preferring stage-entry timestamp)
    stage_cursors: dict[str, int] = {}
    stage_by_prim: dict[str, list[float]] = {}
    any_by_prim: dict[str, list[float]] = {}
    for ev in events:
        prim = str(ev.get("primitive") or (ev.get("data") or {}).get("primitive") or "")
        if not prim:
            continue
        t_ev = float(ev["t"])
        any_by_prim.setdefault(prim, []).append(t_ev)
        if ev.get("kind") == "stage" and str(ev.get("summary", "")).startswith("enter "):
            stage_by_prim.setdefault(prim, []).append(t_ev)

    any_cursors: dict[str, int] = {}
    driver_events = []
    for d in raw_driver_events:
        item = dict(d) if isinstance(d, dict) else {"primitive": str(d)}
        if item.get("t") is None:
            prim = str(item.get("primitive") or "")
            st_list = stage_by_prim.get(prim) or []
            si = stage_cursors.get(prim, 0)
            if si < len(st_list):
                item["t"] = st_list[si]
                stage_cursors[prim] = si + 1
            else:
                al = any_by_prim.get(prim) or []
                ai = any_cursors.get(prim, 0)
                if ai < len(al):
                    item["t"] = al[ai]
                    any_cursors[prim] = ai + 1
        driver_events.append(item)

    return {
        "episode_id": meta.get("episode_id", rel_name),
        "task_id": meta.get("task_id", rel_name),
        "seed": meta.get("seed"),
        "instruction": instruction,
        "input_images": input_images,
        "input_images_t": round(input_images_t, 2),
        "regex_trace": regex_trace,
        "bindings": bindings,
        "actions": actions,
        "driver_events": driver_events,
        "timed_events": events,
        "planner_traces": planner_traces,
        "success": bool(meta.get("success")),
        "symbolic_success": bool(meta.get("symbolic_success")),
        "seconds": meta.get("seconds"),
        "failure": meta.get("failure"),
    }


def _start_task_run(
    episodes_dir: Path,
    task: str,
    seed: int,
    perturb_cameras: bool,
    episode_seconds: int = 180,
    backend: str = "local",
    gpu: str = "L4",
) -> dict:
    run_id = uuid.uuid4().hex[:8]
    use_colab = backend == "colab"
    rec = {
        "id": run_id,
        "task": task,
        "seed": int(seed),
        "perturb_cameras": bool(perturb_cameras),
        "episode_seconds": int(episode_seconds),
        "backend": "colab" if use_colab else "local",
        "gpu": gpu if use_colab else None,
        "stage": f"Starting {gpu}…" if use_colab else f"Running {task}",
        "status": "running",
        "exit_code": None,
        "started_at": time.time(),
        "finished_at": None,
        "episode_id": f"{task}_seed{int(seed)}",
    }
    with _RUNS_LOCK:
        _RUNS.insert(0, rec)
        del _RUNS[30:]

    if use_colab:
        from tools.dashboard import colab_runner

        def _set_stage(msg: str) -> None:
            with _RUNS_LOCK:
                rec["stage"] = msg

        def _colab_worker() -> None:
            try:
                rc, out, err = colab_runner.run_episode_on_colab(
                    run_id=run_id,
                    episodes_dir=episodes_dir,
                    task=task,
                    seed=int(seed),
                    perturb_cameras=bool(perturb_cameras),
                    episode_seconds=int(episode_seconds),
                    gpu=gpu,
                    progress_cb=_set_stage,
                )
                with _RUNS_LOCK:
                    if rec["status"] == "cancelled" or rc == -15:
                        rec["status"] = "cancelled"
                        rec["exit_code"] = -15
                        rec["finished_at"] = time.time()
                        return
                    rec["exit_code"] = int(rc)
                    rec["status"] = "done" if rc == 0 else "error"
                    rec["finished_at"] = time.time()
                    if rc != 0:
                        rec["error"] = (err or out or "")[-2000:]
            except Exception as exc:
                with _RUNS_LOCK:
                    if rec["status"] == "cancelled":
                        rec["exit_code"] = -15
                        rec["finished_at"] = time.time()
                        return
                    rec["exit_code"] = -1
                    rec["status"] = "error"
                    rec["finished_at"] = time.time()
                    rec["error"] = str(exc)

        threading.Thread(target=_colab_worker, daemon=True).start()
        return rec

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "record_episode.py"),
        "--spec",
        task,
        "--seed",
        str(int(seed)),
        "--episode-seconds",
        str(int(episode_seconds)),
        "--overwrite",
        "--out",
        str(episodes_dir),
    ]
    if perturb_cameras:
        cmd.append("--perturb-cameras")

    env = dict(os.environ)
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "egl")
    env["PYTHONPATH"] = str(REPO_ROOT)

    def _worker() -> None:
        try:
            with _RUNS_LOCK:
                if rec["status"] == "cancelled":
                    rec["exit_code"] = -15
                    rec["finished_at"] = time.time()
                    return
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            with _RUNS_LOCK:
                if rec["status"] == "cancelled":
                    proc.terminate()
                    rec["exit_code"] = -15
                    rec["finished_at"] = time.time()
                    return
                _RUN_PROCS[run_id] = proc
            out, err = proc.communicate()
            with _RUNS_LOCK:
                _RUN_PROCS.pop(run_id, None)
                if rec["status"] == "cancelled":
                    rec["exit_code"] = int(proc.returncode or -15)
                    rec["finished_at"] = time.time()
                    return
                rec["exit_code"] = int(proc.returncode)
                rec["status"] = "done" if proc.returncode == 0 else "error"
                rec["finished_at"] = time.time()
                if proc.returncode != 0:
                    rec["error"] = (err or out or "")[-2000:]
        except Exception as exc:
            with _RUNS_LOCK:
                _RUN_PROCS.pop(run_id, None)
                rec["exit_code"] = -1
                rec["status"] = "error"
                rec["finished_at"] = time.time()
                rec["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return rec


def _cancel_run(run_id: str) -> bool:
    is_colab = False
    found_running = False
    with _RUNS_LOCK:
        proc = _RUN_PROCS.get(run_id)
        for r in _RUNS:
            if r["id"] == run_id and r["status"] == "running":
                r["status"] = "cancelled"
                r["finished_at"] = time.time()
                is_colab = r.get("backend") == "colab"
                found_running = True
        if proc is not None and proc.poll() is None:
            proc.terminate()
            return True
    if is_colab:
        from tools.dashboard import colab_runner

        colab_runner.cancel_colab_run(run_id)
        return True
    return found_running


def _scan_episodes(episodes_dir: Path) -> list[dict]:
    items = []
    if not episodes_dir.exists():
        return items
    for sub in sorted(episodes_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        meta_path = sub / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        instruction = str(meta.get("instruction") or "")
        if not instruction and (sub / "result.json").exists():
            try:
                res = json.loads((sub / "result.json").read_text())
                instruction = str(res.get("instruction") or "")
            except Exception:
                pass
        health = None
        health_path = sub / "health.json"
        if health_path.exists():
            try:
                h = json.loads(health_path.read_text())
                health = {
                    "held_tracked": h.get("held_part_tracked_frames", 0),
                    "held_total": h.get("held_part_total_frames", 0),
                    "ghost_frames": h.get("ghost_frames", 0),
                    "air_dup_frames": h.get("airborne_duplicate_frames", 0),
                    "conf_wrong": h.get("confidently_wrong_object_frames", 0),
                    "first_divergence": h.get("first_divergence"),
                }
            except Exception:
                health = None
        items.append(
            {
                "episode_id": meta.get("episode_id", sub.name),
                "dir": sub.name,
                "task_id": meta.get("task_id", sub.name),
                "seed": meta.get("seed"),
                "instruction": instruction,
                "success": bool(meta.get("success")),
                "symbolic_success": bool(meta.get("symbolic_success")),
                "false_accept": bool(meta.get("false_accept")),
                "false_reject": bool(meta.get("false_reject")),
                "failure": meta.get("failure"),
                "seconds": meta.get("seconds"),
                "n_frames": meta.get("n_frames", 0),
                "perturb_cameras": bool(meta.get("perturb_cameras")),
                "commit_sha": meta.get("commit_sha", ""),
                "health": health,
            }
        )
    return items


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, app_state: dict, **kwargs):
        self.app_state = app_state
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    @property
    def episodes_dir(self) -> Path:
        with _STATE_LOCK:
            return self.app_state["episodes_dir"]

    def log_message(self, format: str, *args) -> None:
        if len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _check_host(self) -> bool:
        port = self.server.server_port
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in allowed_hosts:
            self._send_json({"error": "forbidden host"}, status=HTTPStatus.FORBIDDEN)
            return False
        return True

    def _check_csrf(self) -> bool:
        if not self._check_host():
            return False
        port = self.server.server_port
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
            self._send_json({"error": "forbidden origin"}, status=HTTPStatus.FORBIDDEN)
            return False
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json({"error": "Content-Type must be application/json"}, status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return False
        return True

    def _send_json(self, payload, status=HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def _send_file(self, path: Path) -> None:
        try:
            resolved = path.resolve()
        except Exception:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not resolved.is_relative_to(self.episodes_dir):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(resolved))
        if resolved.suffix == ".bin":
            ctype = "application/octet-stream"
        elif resolved.suffix == ".json":
            ctype = "application/json; charset=utf-8"
        elif ctype is None:
            ctype = "application/octet-stream"
        data = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if resolved.suffix in (".jpg", ".jpeg", ".png", ".bin"):
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if not self._check_host():
            return
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path == "/api/episodes":
            ep_dir = self.episodes_dir
            self._send_json({"episodes_dir": str(ep_dir), "episodes": _scan_episodes(ep_dir)})
            return

        if req_path == "/api/tasks":
            ids, catalog = _load_task_catalog()
            self._send_json({"tasks": ids, "catalog": catalog})
            return

        if req_path == "/api/runs":
            with _RUNS_LOCK:
                self._send_json({"runs": list(_RUNS)})
            return

        if req_path == "/api/colab/status":
            from tools.dashboard import colab_runner

            self._send_json(colab_runner.colab_status())
            return

        if req_path.startswith("/api/episode/") and req_path.endswith("/analysis"):
            rel_name = req_path[len("/api/episode/") : -len("/analysis")].strip("/")
            ep_dir = (self.episodes_dir / rel_name).resolve()
            if not ep_dir.is_relative_to(self.episodes_dir) or not ep_dir.is_dir():
                self._send_json({"error": "episode not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(_build_episode_analysis(ep_dir, rel_name))
            return

        if req_path.startswith("/episodes/"):
            rel = req_path[len("/episodes/") :].lstrip("/")
            self._send_file(self.episodes_dir / rel)
            return

        if req_path.startswith("/meshes/"):
            rel = req_path[len("/meshes/") :].lstrip("/")
            self._send_file(self.episodes_dir / "_meshes" / rel)
            return

        if req_path in ("/", ""):
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        if not self._check_csrf():
            return
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path == "/api/parse-instruction":
            body = self._read_json_body()
            if body is None:
                self._send_json({"error": "invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                text = str(body.get("instruction", ""))
                self._send_json(_trace_instruction_regex(text))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if req_path == "/api/episodes-dir":
            body = self._read_json_body()
            if body is None or not body.get("path"):
                self._send_json({"error": "missing path"}, status=HTTPStatus.BAD_REQUEST)
                return
            new_dir = Path(str(body["path"])).expanduser().resolve()
            allowed_roots = (REPO_ROOT.resolve(), Path.home().resolve())
            if not any(new_dir.is_relative_to(r) and new_dir != r.anchor for r in allowed_roots) or new_dir == Path.home().resolve():
                self._send_json({"error": "directory must be inside repo or a subdirectory of home"}, status=HTTPStatus.FORBIDDEN)
                return
            new_dir.mkdir(parents=True, exist_ok=True)
            with _STATE_LOCK:
                self.app_state["episodes_dir"] = new_dir
            self._send_json({"episodes_dir": str(new_dir), "episodes": _scan_episodes(new_dir)})
            return

        if req_path == "/api/colab/stop":
            from tools.dashboard import colab_runner

            self._send_json(colab_runner.stop_colab_session())
            return

        if req_path.startswith("/api/runs/") and req_path.endswith("/cancel"):
            run_id = req_path[len("/api/runs/") : -len("/cancel")].strip("/")
            ok = _cancel_run(run_id)
            self._send_json({"cancelled": ok, "id": run_id})
            return

        if req_path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        body = self._read_json_body()
        if body is None:
            self._send_json({"error": "invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
            return
        task = str(body.get("task", "")).strip()
        if not task or task not in set(_list_available_tasks()):
            self._send_json({"error": f"unknown task: {task!r}"}, status=HTTPStatus.BAD_REQUEST)
            return
        try:
            seed = int(body.get("seed", 6000))
            episode_seconds = int(body.get("episode_seconds", 180))
        except Exception:
            self._send_json({"error": "invalid seed or episode_seconds"}, status=HTTPStatus.BAD_REQUEST)
            return
        perturb = bool(body.get("perturb_cameras", True))
        backend = str(body.get("backend", "local")).strip().lower()
        gpu = str(body.get("gpu", "L4")).strip().upper()
        if backend not in ("local", "colab"):
            self._send_json({"error": f"invalid backend: {backend!r}"}, status=HTTPStatus.BAD_REQUEST)
            return
        if backend == "colab":
            from tools.dashboard import colab_runner

            if gpu not in colab_runner.VALID_GPUS:
                self._send_json({"error": f"invalid GPU: {gpu!r}"}, status=HTTPStatus.BAD_REQUEST)
                return
        rec = _start_task_run(
            self.episodes_dir,
            task,
            seed,
            perturb,
            episode_seconds=episode_seconds,
            backend=backend,
            gpu=gpu,
        )
        self._send_json({"run": rec}, status=HTTPStatus.ACCEPTED)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve RoboView Episode Debug & Planner Inspector.")
    ap.add_argument(
        "episodes_dir",
        nargs="?",
        default=str(REPO_ROOT / "out" / "episodes"),
        help="Directory containing recorded episodes",
    )
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    ep_dir = Path(args.episodes_dir).resolve()
    ep_dir.mkdir(parents=True, exist_ok=True)
    app_state = {"episodes_dir": ep_dir}

    handler = functools.partial(DashboardHandler, app_state=app_state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"RoboView server serving {ep_dir}", flush=True)
    print(f"Open: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
