"""High-throughput interactive Isaac Sim 3D dashboard server & headless smoke-test runner.

Runs Isaac Sim (`SimulationApp`) on the main thread (required by Kit/PhysX) with:
- Async OpenCV JPEG encoder thread (never blocks the PhysX/RTX loop)
- Zero-polling Condition-based MJPEG streaming (`X-Accel-Buffering: no`)
- Latest-wins `/api/camera` 3D third-person orbit/pan/zoom navigation endpoint
- Stacked auxiliary camera streams (`/stream/overhead.mjpg`, `/stream/wrist.mjpg`)
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
INDEX_HTML = (HERE / "index.html").read_bytes()


class SharedState:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.jpegs: dict[str, bytes] = {}
        self.seq: dict[str, int] = {}
        self.telemetry: dict = {"status": "booting"}
        self.cmd_queue: queue.Queue = queue.Queue()
        self._cam_lock = threading.Lock()
        self._pending_camera: dict | None = None

        # Background encoder queue (size 1, drops stale frames if encoder ever falls behind)
        self._enc_queue: queue.Queue = queue.Queue(maxsize=1)
        self._enc_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._enc_thread.start()

    def set_camera_orbit(self, data: dict) -> None:
        with self._cam_lock:
            self._pending_camera = data

    def pop_camera_orbit(self) -> dict | None:
        with self._cam_lock:
            cam = self._pending_camera
            self._pending_camera = None
            return cam

    def submit_frames(self, frames: dict, telemetry: dict) -> None:
        with self.cond:
            self.telemetry = telemetry
        try:
            self._enc_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._enc_queue.put_nowait(frames)
        except queue.Full:
            pass

    def _encode_loop(self) -> None:
        while True:
            frames = self._enc_queue.get()
            encoded: dict[str, bytes] = {}
            for name, rgb in frames.items():
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                q = 80 if name == "hero" else 74
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    encoded[name] = buf.tobytes()
            if encoded:
                with self.cond:
                    for k, v in encoded.items():
                        self.jpegs[k] = v
                        self.seq[k] = self.seq.get(k, 0) + 1
                    self.cond.notify_all()

    def wait_for_jpeg(self, cam: str, last_seq: int, timeout: float = 0.5) -> tuple[bytes | None, int]:
        with self.cond:
            if self.seq.get(cam, 0) <= last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpegs.get(cam), self.seq.get(cam, 0)

    def get_jpeg(self, cam: str) -> bytes | None:
        with self.cond:
            return self.jpegs.get(cam)

    def get_telemetry(self) -> dict:
        with self.cond:
            return dict(self.telemetry)


def _make_handler(shared: SharedState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload: dict, code: int = 200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(INDEX_HTML)))
                self.end_headers()
                self.wfile.write(INDEX_HTML)
                return

            if self.path == "/api/state" or self.path == "/health":
                self._send_json(shared.get_telemetry())
                return

            if self.path.startswith("/frame/") and self.path.endswith(".jpg"):
                cam = self.path[len("/frame/") : -len(".jpg")]
                jpg = shared.get_jpeg(cam)
                if jpg is None:
                    self.send_error(503, "Frame not ready")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path.startswith("/stream/") and self.path.endswith(".mjpg"):
                cam = self.path[len("/stream/") : -len(".mjpg")]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        jpg, seq = shared.wait_for_jpeg(cam, last_seq, timeout=0.5)
                        if jpg is not None and seq != last_seq:
                            last_seq = seq
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json({"error": "invalid json"}, code=400)
                return

            if self.path == "/api/camera":
                shared.set_camera_orbit(data)
                self._send_json({"ok": True})
            elif self.path == "/api/targets":
                shared.cmd_queue.put(("targets", data))
                self._send_json({"ok": True})
            elif self.path == "/api/preset":
                shared.cmd_queue.put(("preset", data))
                time.sleep(0.05)
                self._send_json(shared.get_telemetry())
            elif self.path == "/api/reset":
                shared.cmd_queue.put(("reset", data))
                self._send_json({"ok": True})
            elif self.path == "/api/view":
                shared.cmd_queue.put(("view", data))
                self._send_json({"ok": True})
            elif self.path == "/api/isp":
                shared.cmd_queue.put(("isp", data))
                self._send_json({"ok": True})
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--aa", type=int, default=3, help="3=DLSS Quality (fast), 4=DLAA (crisp)")
    parser.add_argument("--smoke", action="store_true", help="Render smoke frames and exit")
    parser.add_argument("--out", type=Path, default=Path("out/smoke"))
    args = parser.parse_args()

    # Boot headless Isaac Sim before importing omni/pxr modules
    from isaacsim import SimulationApp

    sim_app = SimulationApp({
        "headless": True,
        "hide_ui": True,
        "width": 1280,
        "height": 720,
        "renderer": "RayTracedLighting",
        "extra_args": [
            "--/app/useFabricSceneDelegate=true",
            "--/rtx/verifyDriverVersion/enabled=false",
        ],
    })

    from sim.env.tabletop_env import TabletopSimEnv

    env = TabletopSimEnv(aa_op=4 if args.smoke else args.aa)

    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        for _ in range(15):
            telem = env.step()
        frames = env.render_cameras(include_aux=True)
        for name, rgb in frames.items():
            Image.fromarray(rgb).save(args.out / f"{name}.png")
        (args.out / "telemetry.json").write_text(json.dumps(telem, indent=2))
        print("SMOKE_OK", json.dumps(telem))
        sim_app.close()
        return

    shared = SharedState()
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(shared))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"Interactive 3D dashboard listening on http://{args.host}:{args.port}/", flush=True)

    presets = {
        "home": list(env.cfg.robot.home_joints),
        "ready": list(env.cfg.robot.ready_joints),
        "inspect": list(env.cfg.robot.inspect_joints),
        "low_grasp": list(env.cfg.robot.low_grasp_joints),
    }

    frame_idx = 0
    try:
        while sim_app.is_running():
            # Latest-wins 3D orbit camera pose (zero backlog during fast touchpad gestures)
            cam_cmd = shared.pop_camera_orbit()
            if cam_cmd is not None:
                env.set_hero_orbit(
                    yaw=float(cam_cmd.get("yaw", -0.85)),
                    pitch=float(cam_cmd.get("pitch", 0.42)),
                    dist=float(cam_cmd.get("dist", 1.55)),
                    target=tuple(cam_cmd.get("target", (-0.06, 0.0, 0.18))),
                )

            while not shared.cmd_queue.empty():
                kind, data = shared.cmd_queue.get_nowait()
                if kind == "targets":
                    env.set_targets(data.get("arm_joints"), data.get("gripper_norm"))
                elif kind == "preset":
                    p = presets.get(data.get("name"))
                    if p is not None:
                        env.set_targets(arm_joints=p)
                elif kind == "reset":
                    env.reset(seed=int(data.get("seed", 0)))
                elif kind == "view":
                    env.set_hero_view(str(data.get("view", "front_34")))
                elif kind == "isp":
                    env.use_isp = bool(data.get("enabled", True))

            telem = env.step()
            # Main 3D viewport every frame; stacked side cameras every 2nd frame for max responsiveness
            frames = env.render_cameras(include_aux=(frame_idx % 2 == 0))
            shared.submit_frames(frames, telem)
            frame_idx += 1
    finally:
        server.shutdown()
        sim_app.close()


if __name__ == "__main__":
    main()
