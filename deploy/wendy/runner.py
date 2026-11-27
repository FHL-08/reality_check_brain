"""WendyOS Edge Runner for our 3-Loop SymSkill + VPP-VC AutonomousPipeline.

Launches `AutonomousPipeline` directly on WendyOS edge hardware (`--hardware mock|sim_bridge|ur12e`)
with an embedded HTTP control & competition task server on port 8080:
  - `GET  /`            : Operator Web UI (plain-language text + finished-scene goal image upload + E-STOP)
  - `GET  /health`      : WendyOS readiness & liveness probe JSON
  - `GET  /status`      : Full 3-loop HUD telemetry + hardware geofence / E-stop state
  - `POST /task`        : Submit `(plain-language text + optional finished-scene goal image)` (aliases: `/goal`, `/prompt`)
  - `POST /estop`       : Immediate latched hardware E-stop (cancels goal + calls `speedStop`)
  - `POST /clear_estop` : Clear hardware E-stop latch
  - `POST /pause`       : Pause autonomous execution cleanly
  - `POST /resume`      : Resume execution
  - `POST /reset`       : Return robot smoothly to ready/home configuration

Supports `APRILTAGS_ALLOWED=0` (strict competition tag-free mode) by default.
"""
from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig
from deploy.wendy.ur12e_hardware import (
    HardwareGeofenceConfig,
    UR12eHardwareAdapter,
    create_hardware_adapter,
)

logger = logging.getLogger(__name__)

CONTROL_UI_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Reality Check Brain — WendyOS UR12e Edge Runner</title>
<style>
  body { background:#0d1117; color:#e6edf3; font-family:system-ui,sans-serif; max-width:960px; margin:24px auto; padding:0 16px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; margin-bottom:14px; }
  h1 { font-size:20px; margin:0 0 12px; }
  h3 { font-size:13px; color:#8b949e; margin:0 0 10px; text-transform:uppercase; letter-spacing:.05em; }
  input[type=text] { width:72%; padding:10px 12px; border-radius:6px; border:1px solid #30363d; background:#0d1117; color:#fff; font-size:15px; }
  input[type=file] { margin-top:8px; color:#8b949e; }
  button { padding:9px 14px; border:0; border-radius:6px; font-weight:600; cursor:pointer; margin:4px 4px 4px 0; }
  .primary { background:#2563eb; color:#fff; }
  .danger { background:#dc2626; color:#fff; }
  .ok { background:#16a34a; color:#fff; }
  .muted { background:#334155; color:#e2e8f0; }
  pre { background:#090d12; padding:12px; border-radius:6px; overflow:auto; font-size:12px; color:#7ee787; max-height:420px; }
</style>
</head>
<body>
  <h1>UR12e + Robotiq 2F-140 — SymSkill + VPP-VC WendyOS Edge Runner</h1>
  <div class="card">
    <h3>Submit Competition Task (Plain-Language Text + Finished-Scene Goal Image)</h3>
    <form onsubmit="submitTask(event)">
      <input id="promptInput" type="text" placeholder="e.g. Seat the M8 nut into the hex pocket on the fixture plate"/>
      <button type="submit" class="primary">Submit Task</button>
      <div>
        <label style="font-size:12px; color:#8b949e;">Optional Finished-Scene Goal Image (PNG/JPEG): </label>
        <input id="goalImageInput" type="file" accept="image/png,image/jpeg"/>
      </div>
    </form>
  </div>
  <div class="card">
    <h3>Hardware Safety &amp; Execution Controls</h3>
    <button class="danger" onclick="post('/estop', {reason:'web_ui_estop'})">EMERGENCY STOP</button>
    <button class="ok" onclick="post('/clear_estop', {})">Clear E-Stop</button>
    <button class="muted" onclick="post('/pause', {})">Pause</button>
    <button class="primary" onclick="post('/resume', {})">Resume</button>
    <button class="muted" onclick="post('/reset', {})">Reset Home</button>
  </div>
  <div class="card">
    <h3>Live 3-Loop Telemetry</h3>
    <pre id="statusBox">Connecting...</pre>
  </div>
<script>
async function post(path, body) {
  const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  refresh();
  return r.json();
}
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}
async function submitTask(e) {
  e.preventDefault();
  const prompt = document.getElementById('promptInput').value.trim();
  const fileEl = document.getElementById('goalImageInput');
  let goal_image_b64 = null;
  if (fileEl.files && fileEl.files.length > 0) {
    goal_image_b64 = await fileToBase64(fileEl.files[0]);
  }
  if (prompt || goal_image_b64) {
    await post('/task', {prompt, goal_image_b64});
  }
}
async function refresh() {
  try {
    const r = await (await fetch('/status')).json();
    document.getElementById('statusBox').textContent = JSON.stringify(r, null, 2);
  } catch (err) {
    document.getElementById('statusBox').textContent = 'Disconnected: ' + err;
  }
}
refresh();
setInterval(refresh, 500);
</script>
</body>
</html>"""


@dataclass
class WendyEdgeConfig:
    """Configuration for the WendyOS `AutonomousPipeline` edge runner."""

    hardware_mode: str = "mock"
    control_hz: float = 240.0
    perception_hz: float = 25.0
    perception_mode: Literal["multicam", "sim_debug"] = "sim_debug"
    apriltags_allowed: bool = False
    vlm_backend: str | None = None
    vlm_model_id: str | None = None
    http_host: str = "0.0.0.0"
    http_port: int = 8080
    enable_http: bool = True
    telemetry_dir: str | None = None
    speed_scale: float = 0.75
    enable_sca: bool = True
    enable_eca: bool = True
    daniel_onnx_path: str | None = None

    @classmethod
    def from_env(cls) -> WendyEdgeConfig:
        hw = os.environ.get("HARDWARE_MODE", "mock").strip().lower()
        default_perc: Literal["multicam", "sim_debug"] = "multicam" if hw == "ur12e" else "sim_debug"
        perc_env = os.environ.get("PERCEPTION_MODE", default_perc).strip().lower()
        perc_mode: Literal["multicam", "sim_debug"] = "multicam" if perc_env == "multicam" else "sim_debug"
        return cls(
            hardware_mode=hw,
            control_hz=float(os.environ.get("CONTROL_HZ", "240")),
            perception_hz=float(os.environ.get("PERCEPTION_HZ", "25")),
            perception_mode=perc_mode,
            apriltags_allowed=os.environ.get("APRILTAGS_ALLOWED", "0").strip() in ("1", "true", "yes"),
            vlm_backend=os.environ.get("VLM_BACKEND") or None,
            vlm_model_id=os.environ.get("VLM_MODEL") or None,
            http_host=os.environ.get("HTTP_HOST", "0.0.0.0"),
            http_port=int(os.environ.get("HTTP_PORT", "8080")),
            telemetry_dir=os.environ.get("TELEMETRY_DIR") or None,
            daniel_onnx_path=os.environ.get("DANIEL_ONNX_PATH") or None,
        )


def decode_goal_image(
    *,
    goal_image: np.ndarray | Image.Image | None = None,
    goal_image_b64: str | None = None,
    goal_image_path: str | Path | None = None,
) -> np.ndarray | None:
    """Decode an optional finished-scene goal image from ndarray, PIL, base64 string, or path."""
    if goal_image is not None:
        if isinstance(goal_image, Image.Image):
            return np.asarray(goal_image.convert("RGB"), dtype=np.uint8)
        arr = np.asarray(goal_image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.clip(arr, 0, 255).astype(np.uint8)

    if goal_image_b64:
        b64_clean = goal_image_b64.split(",", 1)[-1].strip()
        raw = base64.b64decode(b64_clean)
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(pil, dtype=np.uint8)

    if goal_image_path:
        p = Path(goal_image_path)
        if not p.exists():
            raise FileNotFoundError(f"Goal image path not found: {p}")
        pil = Image.open(p).convert("RGB")
        return np.asarray(pil, dtype=np.uint8)

    return None


class WendyAutonomousRunner:
    """WendyOS edge service hosting our full 3-loop `AutonomousPipeline` + HTTP task/E-stop API."""

    def __init__(
        self,
        config: WendyEdgeConfig | None = None,
        *,
        adapter: UR12eHardwareAdapter | None = None,
        pipeline: AutonomousPipeline | None = None,
    ) -> None:
        self.cfg = config if config is not None else WendyEdgeConfig.from_env()
        self._lock = threading.RLock()
        self._start_wall_s = time.monotonic()
        self._paused: bool = False
        self._active_goal_image: np.ndarray | None = None
        self._active_goal_image_meta: dict[str, Any] = {}
        self._last_task_prompt: str = ""
        self._last_request_id: str = ""

        if adapter is not None:
            self.adapter = adapter
        else:
            geofence = HardwareGeofenceConfig(speed_scale=self.cfg.speed_scale)
            self.adapter = create_hardware_adapter(
                self.cfg.hardware_mode,
                safety_config=geofence,
                control_hz=self.cfg.control_hz,
                daniel_onnx_path=self.cfg.daniel_onnx_path,
            )

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            p_cfg = PipelineConfig(
                control_hz=self.cfg.control_hz,
                perception_hz=self.cfg.perception_hz,
                control_mode="velocity",
                perception_mode=self.cfg.perception_mode,
                apriltags_allowed=self.cfg.apriltags_allowed,
                vlm_backend=self.cfg.vlm_backend,
                vlm_model_id=self.cfg.vlm_model_id,
                enable_sca=self.cfg.enable_sca,
                enable_eca=self.cfg.enable_eca,
            )
            self.pipeline = AutonomousPipeline(
                twin=self.adapter.twin,
                config=p_cfg,
                adapter=self.adapter,  # type: ignore[arg-type]
                camera_sim=self.adapter.make_camera_bridge(),  # type: ignore[arg-type]
            )

        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._bound_port: int | None = None
        self._telemetry_fh: Any = None

    # ------------------------------------------------------------------
    # Competition Task Submission (Plain-Language Text + Goal Image)
    # ------------------------------------------------------------------

    def submit_task(
        self,
        prompt: str = "",
        *,
        goal_image: np.ndarray | Image.Image | None = None,
        goal_image_b64: str | None = None,
        goal_image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Accept plain-language text and/or a finished-scene goal image without blocking control."""
        text = str(prompt or "").strip()
        goal_rgb = decode_goal_image(
            goal_image=goal_image,
            goal_image_b64=goal_image_b64,
            goal_image_path=goal_image_path,
        )
        if not text and goal_rgb is None:
            raise ValueError("Task submission requires at least a prompt or a goal image.")

        if self.adapter.is_estopped:
            raise RuntimeError(f"Cannot accept task while E-STOP is active ({self.adapter.estop_reason}).")

        saved_path: str | None = None
        if goal_rgb is not None and self.cfg.telemetry_dir:
            gdir = Path(self.cfg.telemetry_dir) / "goal_images"
            gdir.mkdir(parents=True, exist_ok=True)
            out_png = gdir / f"goal_{int(time.time() * 1000)}.png"
            Image.fromarray(goal_rgb).save(out_png)
            saved_path = str(out_png)

        effective_prompt = text or "Replicate the finished-scene goal image arrangement."

        # Forward goal_image directly if AutonomousPipeline.submit_goal supports it (Round 2 extension)
        sig = inspect.signature(self.pipeline.submit_goal)
        submit_kwargs: dict[str, Any] = {}
        if goal_rgb is not None:
            for param_name in ("goal_image", "goal_image_rgb", "goal_rgb"):
                if param_name in sig.parameters:
                    submit_kwargs[param_name] = goal_rgb
                    break

        req_id = self.pipeline.submit_goal(effective_prompt, **submit_kwargs)

        with self._lock:
            self._paused = False
            self._last_task_prompt = effective_prompt
            self._last_request_id = req_id
            self._active_goal_image = goal_rgb
            self._active_goal_image_meta = {
                "provided": goal_rgb is not None,
                "shape": list(goal_rgb.shape) if goal_rgb is not None else None,
                "saved_path": saved_path,
                "received_at": round(time.time(), 3),
            }

        event = {
            "event": "task_submitted",
            "ts": time.time(),
            "request_id": req_id,
            "prompt": effective_prompt,
            "has_goal_image": goal_rgb is not None,
            "goal_image_shape": list(goal_rgb.shape) if goal_rgb is not None else None,
        }
        self._log_telemetry(event)
        return {
            "ok": True,
            "request_id": req_id,
            "prompt": effective_prompt,
            "goal_image": dict(self._active_goal_image_meta),
        }

    # ------------------------------------------------------------------
    # Safety & Operator Controls
    # ------------------------------------------------------------------

    def trigger_estop(self, reason: str = "operator_estop") -> dict[str, Any]:
        self.adapter.trigger_estop(reason)
        self.pipeline.cancel_goal()
        self._log_telemetry({"event": "estop", "ts": time.time(), "reason": reason})
        return {"ok": True, "estopped": True, "reason": reason}

    def clear_estop(self) -> dict[str, Any]:
        self.adapter.clear_estop()
        self._log_telemetry({"event": "clear_estop", "ts": time.time()})
        return {"ok": True, "estopped": False}

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._paused = True
        self.pipeline.set_manual_override(True)
        self.adapter.stop()
        return {"ok": True, "paused": True}

    def resume(self) -> dict[str, Any]:
        with self._lock:
            self._paused = False
        self.pipeline.set_manual_override(False)
        self.adapter.safety.pet_watchdog()
        return {"ok": True, "paused": False}

    def reset_home(self) -> dict[str, Any]:
        self.pipeline.reset_scene()
        with self._lock:
            self._paused = False
        return {"ok": True, "reset": True}

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "estopped" if self.adapter.is_estopped else ("paused" if self._paused else "ready"),
            "hardware_mode": self.cfg.hardware_mode,
            "estopped": self.adapter.is_estopped,
            "estop_reason": self.adapter.estop_reason,
            "pipeline_running": self.pipeline.is_running,
            "apriltags_allowed": self.pipeline.apriltags_allowed,
            "uptime_s": round(time.monotonic() - self._start_wall_s, 2),
        }

    def status_snapshot(self) -> dict[str, Any]:
        hud = self.pipeline.get_hud_packet(include_bboxes=False)
        rstate = self.adapter.get_robot_state()
        with self._lock:
            goal_img_meta = dict(self._active_goal_image_meta)
            last_req = self._last_request_id
            last_prompt = self._last_task_prompt
            paused = self._paused
        return {
            **self.health_snapshot(),
            "paused": paused,
            "last_request_id": last_req,
            "last_prompt": last_prompt,
            "goal_image": goal_img_meta,
            "hardware": {
                "mode": self.cfg.hardware_mode,
                "ee_pos": [round(float(v), 4) for v in rstate.ee_pose.pos],
                "gripper_norm": round(float(rstate.gripper_norm), 3),
                "safety": self.adapter.last_safety_report.to_dict(),
                "wrist_depth_backend": self.adapter.daniel.backend_name,
            },
            "hud": hud,
        }

    # ------------------------------------------------------------------
    # Telemetry & HTTP Server
    # ------------------------------------------------------------------

    def _open_telemetry(self) -> None:
        if not self.cfg.telemetry_dir:
            return
        tdir = Path(self.cfg.telemetry_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        path = tdir / f"wendy_run_{int(time.time())}.jsonl"
        self._telemetry_fh = path.open("a", encoding="utf-8")

    def _log_telemetry(self, rec: dict[str, Any]) -> None:
        if self._telemetry_fh is not None:
            self._telemetry_fh.write(json.dumps(rec) + "\n")
            self._telemetry_fh.flush()

    def _close_telemetry(self) -> None:
        if self._telemetry_fh is not None:
            self._telemetry_fh.close()
            self._telemetry_fh = None

    def start_http_server(self) -> int:
        runner = self

        class EdgeHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, obj: Any, code: int = 200) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/":
                    body = CONTROL_UI_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/health":
                    self._send_json(runner.health_snapshot(), code=200)
                elif self.path == "/status":
                    self._send_json(runner.status_snapshot(), code=200)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send_json({"ok": False, "error": "invalid_json"}, code=400)
                    return

                if self.path in ("/task", "/goal", "/prompt"):
                    try:
                        res = runner.submit_task(
                            prompt=str(data.get("prompt", data.get("text", ""))),
                            goal_image_b64=data.get("goal_image_b64"),
                            goal_image_path=data.get("goal_image_path"),
                        )
                        self._send_json(res, code=200)
                    except (ValueError, FileNotFoundError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, code=400)
                    except RuntimeError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, code=409)
                elif self.path == "/estop":
                    res = runner.trigger_estop(str(data.get("reason", "http_estop")))
                    self._send_json(res, code=200)
                elif self.path == "/clear_estop":
                    self._send_json(runner.clear_estop(), code=200)
                elif self.path == "/pause":
                    self._send_json(runner.pause(), code=200)
                elif self.path == "/resume":
                    self._send_json(runner.resume(), code=200)
                elif self.path == "/reset":
                    self._send_json(runner.reset_home(), code=200)
                else:
                    self.send_error(404)

        self._http_server = ThreadingHTTPServer((self.cfg.http_host, self.cfg.http_port), EdgeHandler)
        self._bound_port = int(self._http_server.server_address[1])
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever,
            daemon=True,
            name="wendy-edge-http",
        )
        self._http_thread.start()
        return self._bound_port

    def stop_http_server(self) -> None:
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
            self._bound_port = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> int | None:
        self.adapter.connect()
        self._open_telemetry()
        port: int | None = None
        if self.cfg.enable_http:
            port = self.start_http_server()
            logger.info("WendyOS HTTP server listening on http://%s:%d", self.cfg.http_host, port)
        self.pipeline.start()
        return port

    def stop(self) -> None:
        self.pipeline.close()
        self.stop_http_server()
        self._close_telemetry()
        self.adapter.disconnect()

    def run_steps(self, duration_s: float) -> dict[str, Any]:
        """Deterministic bounded execution helper (ideal for dry-run CLI and tests)."""
        self.adapter.connect()
        self._open_telemetry()
        try:
            return self.pipeline.step_headless(sim_duration_s=duration_s, stop_on_terminal=False)
        finally:
            self._close_telemetry()
            self.pipeline.close()
            self.adapter.disconnect()

    def run_forever(self) -> None:
        """Launch the 3-loop `AutonomousPipeline` + HTTP server until interrupted."""
        port = self.start()
        print(
            f"[wendy_runner] Running AutonomousPipeline (hardware={self.cfg.hardware_mode}, "
            f"perception={self.cfg.perception_mode}, port={port})",
            flush=True,
        )
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="WendyOS edge runner for the 3-loop SymSkill + VPP-VC AutonomousPipeline."
    )
    ap.add_argument(
        "--hardware",
        default=os.environ.get("HARDWARE_MODE", "mock"),
        choices=["mock", "sim_bridge", "ur12e"],
    )
    ap.add_argument(
        "--perception",
        default=None,
        choices=["multicam", "sim_debug"],
        help="Perception source (defaults to multicam for ur12e, sim_debug for mock)",
    )
    ap.add_argument("--hz", type=float, default=float(os.environ.get("CONTROL_HZ", "240")))
    ap.add_argument("--perception-hz", type=float, default=float(os.environ.get("PERCEPTION_HZ", "25")))
    ap.add_argument("--http-port", type=int, default=int(os.environ.get("HTTP_PORT", "8080")))
    ap.add_argument("--no-http", action="store_true")
    ap.add_argument("--vlm-backend", default=os.environ.get("VLM_BACKEND") or None)
    ap.add_argument("--prompt", default=None, help="Optional initial plain-language task prompt")
    ap.add_argument("--goal-image", default=None, help="Optional path to finished-scene goal image")
    ap.add_argument("--duration", type=float, default=0.0, help="Run bounded simulation seconds and exit (0 = forever)")
    ap.add_argument("--telemetry-dir", default=os.environ.get("TELEMETRY_DIR") or None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    perc_mode: Literal["multicam", "sim_debug"] = (
        args.perception if args.perception is not None else ("multicam" if args.hardware == "ur12e" else "sim_debug")
    )
    cfg = WendyEdgeConfig(
        hardware_mode=args.hardware,
        control_hz=args.hz,
        perception_hz=args.perception_hz,
        perception_mode=perc_mode,
        http_port=args.http_port,
        enable_http=not args.no_http,
        vlm_backend=args.vlm_backend,
        telemetry_dir=args.telemetry_dir,
    )
    runner = WendyAutonomousRunner(cfg)
    if args.prompt or args.goal_image:
        runner.submit_task(prompt=args.prompt or "", goal_image_path=args.goal_image)

    if args.duration > 0.0:
        summary = runner.run_steps(duration_s=args.duration)
        print(json.dumps(summary, indent=2))
    else:
        runner.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
