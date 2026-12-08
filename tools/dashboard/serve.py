#!/usr/bin/env python3
"""Local HTTP server for the Track C Episode Debug Dashboard.

Usage:
    uv run python tools/dashboard/serve.py <episodes_dir> [--port 8765] [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import functools
import json
import mimetypes
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parents[1]

_RUNS_LOCK = threading.Lock()
_RUNS: list[dict] = []


def _list_available_tasks() -> list[str]:
    tasks: set[str] = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
    packs_dir = REPO_ROOT / "out" / "symskill_evals" / "evals" / "tasks" / "packs"
    if packs_dir.exists():
        for jp in packs_dir.glob("*/*.json"):
            tasks.add(jp.stem)
    return sorted(tasks)


def _start_task_run(episodes_dir: Path, task: str, seed: int, perturb_cameras: bool) -> dict:
    run_id = uuid.uuid4().hex[:8]
    rec = {
        "id": run_id,
        "task": task,
        "seed": int(seed),
        "perturb_cameras": bool(perturb_cameras),
        "status": "running",
        "exit_code": None,
        "started_at": time.time(),
        "finished_at": None,
        "episode_id": f"{task}_seed{int(seed)}",
    }
    with _RUNS_LOCK:
        _RUNS.insert(0, rec)
        del _RUNS[20:]

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "record_episode.py"),
        "--spec",
        task,
        "--seed",
        str(int(seed)),
        "--overwrite",
        "--out",
        str(episodes_dir),
    ]
    if perturb_cameras:
        cmd.append("--perturb-cameras")

    def _worker() -> None:
        try:
            proc = subprocess.run(cmd, check=False, cwd=str(REPO_ROOT), capture_output=True, text=True)
            with _RUNS_LOCK:
                rec["exit_code"] = int(proc.returncode)
                rec["status"] = "done" if proc.returncode == 0 else "error"
                rec["finished_at"] = time.time()
                if proc.returncode != 0:
                    rec["error"] = (proc.stderr or proc.stdout or "")[-400:]
        except Exception as exc:
            with _RUNS_LOCK:
                rec["exit_code"] = -1
                rec["status"] = "error"
                rec["finished_at"] = time.time()
                rec["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return rec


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
                "instruction": meta.get("instruction", ""),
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
    def __init__(self, *args, episodes_dir: Path, **kwargs):
        self.episodes_dir = episodes_dir
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        # Keep stdout clean unless errors occur
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _send_json(self, payload, status=HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        try:
            resolved = path.resolve()
        except Exception:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        # Ensure path stays inside episodes_dir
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
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path == "/api/episodes":
            self._send_json(
                {"episodes_dir": str(self.episodes_dir), "episodes": _scan_episodes(self.episodes_dir)}
            )
            return

        if req_path == "/api/tasks":
            self._send_json({"tasks": _list_available_tasks()})
            return

        if req_path == "/api/runs":
            with _RUNS_LOCK:
                self._send_json({"runs": list(_RUNS)})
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
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)
        if req_path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
            return
        task = str(body.get("task", "")).strip()
        if not task or task not in set(_list_available_tasks()):
            self._send_json({"error": f"unknown task: {task!r}"}, status=HTTPStatus.BAD_REQUEST)
            return
        try:
            seed = int(body.get("seed", 6000))
        except Exception:
            self._send_json({"error": "invalid seed"}, status=HTTPStatus.BAD_REQUEST)
            return
        perturb = bool(body.get("perturb_cameras", True))
        rec = _start_task_run(self.episodes_dir, task, seed, perturb)
        self._send_json({"run": rec}, status=HTTPStatus.ACCEPTED)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Track C Episode Debug Dashboard.")
    ap.add_argument("episodes_dir", type=str, help="Directory containing recorded episodes")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    ep_dir = Path(args.episodes_dir).resolve()
    if not ep_dir.exists():
        print(f"Warning: episodes directory does not exist yet: {ep_dir}", file=sys.stderr)
        ep_dir.mkdir(parents=True, exist_ok=True)

    handler = functools.partial(DashboardHandler, episodes_dir=ep_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Episode Debug Dashboard serving {ep_dir}")
    print(f"Open: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
