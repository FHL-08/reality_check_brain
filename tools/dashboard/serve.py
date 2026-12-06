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
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DASHBOARD_DIR = Path(__file__).resolve().parent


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
