"""Verification suite for Sim-to-Real & Cloud Deployment Infrastructure under `deploy/`.

Covers:
1. WendyOS manifest (`deploy/wendy/wendy.json`) validated directly via `/home/j30695fl/.local/bin/wendy json validate`
   and `deploy/wendy/Dockerfile` sanity checks.
2. `deploy/wendy/ur12e_hardware.py`:
   - `MockUR12eHardwareAdapter` interface compatibility with `PyBulletSimAdapter` (`get_robot_state()`,
     `send_velocity_command()`, `apply_joint_command()`, `get_camera_frames()` with `DanielDepthEstimator`).
   - Independent `HardwareSafetyGuard` workspace geofence enforcement and latched E-stop guard.
   - Seamless integration with our real 3-loop `AutonomousPipeline` in `mock` mode (both `sim_debug`
     and `multicam` perception modes).
3. `deploy/wendy/runner.py`:
   - Full HTTP endpoint test (`GET /health`, `GET /status`, `POST /task` with plain-language text +
     base64 finished-scene goal image, `POST /estop`, `POST /clear_estop`).
4. `deploy/qualia/export_and_curate.py`:
   - SymSkill `Demonstration` -> LeRobot v2.1 export + offline `preflight_lerobot_dataset` validation.
   - `QualiaCLIWrapper` `--dry-run` verification for `auth status`, `robot create`, `dataset upload`,
     `check run --check vlm`, and `curate`, plus real `/home/j30695fl/.local/bin/qualia --version` check.
5. `deploy/modal_vlm.py`:
   - Clean import & config/scoring validation in `.venv` (even when `modal` is optional).
   - Real loopback HTTP integration test proving `brain/vlm/vlm_backend.py`'s `ModalVLMBackend`
     connects cleanly to BOTH `/v1` (`/v1/chat/completions`) and `/ground` endpoints.
   - Real Modal App validation using the installed `modal` CLI Python runtime (when present).
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from brain.control.dq_kinematics import UR12E_READY_Q
from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig
from brain.symskill.co_invention import DemoFrame, Demonstration
from brain.types import PoseSE3
from brain.vlm.vlm_backend import ModalVLMBackend
from deploy import modal_vlm
from deploy.qualia.export_and_curate import (
    QualiaCLIWrapper,
    export_symskill_demos_to_lerobot,
    find_qualia_binary,
    preflight_lerobot_dataset,
)
from deploy.qualia.export_and_curate import main as qualia_main
from deploy.wendy.runner import WendyAutonomousRunner, WendyEdgeConfig
from deploy.wendy.ur12e_hardware import (
    HardwareGeofenceConfig,
    HardwareSafetyGuard,
    MockUR12eHardwareAdapter,
    RealUR12eHardwareAdapter,
    SimBridgeUR12eHardwareAdapter,
    create_hardware_adapter,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WENDY_DIR = REPO_ROOT / "deploy" / "wendy"
WENDY_BIN = shutil.which("wendy") or str(Path.home() / ".local" / "bin" / "wendy")
QUALIA_BIN = find_qualia_binary()
MODAL_TOOL_PY = Path.home() / ".local" / "share" / "uv" / "tools" / "modal" / "bin" / "python"


# ---------------------------------------------------------------------------
# 1. WendyOS Manifest & Dockerfile Validation
# ---------------------------------------------------------------------------


def test_wendy_json_validate_and_dockerfile() -> None:
    wendy_json = WENDY_DIR / "wendy.json"
    dockerfile = WENDY_DIR / "Dockerfile"
    assert wendy_json.exists()
    assert dockerfile.exists()

    # Validate manifest structure
    cfg = json.loads(wendy_json.read_text(encoding="utf-8"))
    assert cfg["appId"] == "reality-check-brain-ur12e"
    entitlement_types = {e["type"] for e in cfg["entitlements"]}
    assert {"network", "http", "camera", "usb", "gpu", "persist"}.issubset(entitlement_types)

    # Validate Dockerfile references our runner and optional hardware extras
    df_text = dockerfile.read_text(encoding="utf-8")
    assert "deploy.wendy.runner" in df_text
    assert "ur-rtde" in df_text
    assert "depthai" in df_text

    # Run real installed `wendy json validate`
    assert Path(WENDY_BIN).exists(), f"wendy CLI not found at {WENDY_BIN}"
    proc = subprocess.run(
        [WENDY_BIN, "json", "validate", str(wendy_json)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"wendy json validate failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. UR12e Hardware Adapter (Mock, Safety Geofence, E-Stop, Daniel Depth, AutonomousPipeline)
# ---------------------------------------------------------------------------


def test_hardware_factory_and_safety_geofence_and_estop() -> None:
    mock_hw = create_hardware_adapter("mock")
    sim_hw = create_hardware_adapter("sim_bridge", base_url="http://127.0.0.1:8030")
    real_hw = create_hardware_adapter("ur12e", ur_host="192.168.1.102")
    assert isinstance(mock_hw, MockUR12eHardwareAdapter)
    assert isinstance(sim_hw, SimBridgeUR12eHardwareAdapter)
    assert isinstance(real_hw, RealUR12eHardwareAdapter)

    # Test HardwareSafetyGuard geofence & E-stop directly
    guard = HardwareSafetyGuard(HardwareGeofenceConfig(z_min=0.05, z_max=0.55))
    q_ready = UR12E_READY_Q.copy()
    tcp_ready = guard.kin.fk_ee(q_ready).pos
    viol, reasons = guard.geofence_violation_margin(tcp_ready)
    assert viol == 0.0 and not reasons

    # Verify point below floor or outside mat triggers geofence violation
    viol_floor, reasons_floor = guard.geofence_violation_margin(np.array([0.0, 0.0, 0.001]))
    assert viol_floor > 0.0 and "geofence_z_min" in reasons_floor
    viol_ped, reasons_ped = guard.geofence_violation_margin(np.array([-0.58, 0.0, 0.25]))
    assert viol_ped > 0.0 and "pedestal_keepout" in reasons_ped

    # Verify E-stop immediately zeroes velocity and latches until clear_estop()
    mock_hw.connect()
    try:
        mock_hw.trigger_estop("unit_test_estop")
        assert mock_hw.is_estopped
        rep = mock_hw.send_velocity_command(np.array([0.4, -0.3, 0.2, 0.0, 0.0, 0.0]), gripper_norm=0.8)
        assert rep.estopped is True
        st = mock_hw.get_robot_state()
        assert np.allclose(st.q_dot, 0.0)
        assert np.allclose(st.q, UR12E_READY_Q)

        # Clear E-stop and verify smooth velocity integration resumes
        mock_hw.clear_estop()
        assert not mock_hw.is_estopped
        rep2 = mock_hw.send_velocity_command(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), gripper_norm=0.2, dt=0.01)
        assert rep2.estopped is False
        st2 = mock_hw.get_robot_state()
        assert st2.q[0] > UR12E_READY_Q[0]
    finally:
        mock_hw.disconnect()


def test_mock_hardware_camera_frames_use_daniel_depth() -> None:
    with MockUR12eHardwareAdapter() as hw:
        oh, wr = hw.get_camera_frames()
        assert oh.camera_name == "overhead"
        assert wr.camera_name == "wrist"
        assert oh.rgb.shape == (240, 320, 3) and oh.rgb.dtype == np.uint8
        assert wr.rgb.shape == (240, 320, 3) and wr.rgb.dtype == np.uint8
        assert oh.depth_m is not None and oh.depth_m.shape == (240, 320)
        assert wr.depth_m is not None and wr.depth_m.shape == (240, 320)
        assert np.all(np.isfinite(wr.depth_m))
        assert wr.depth_source in ("daniel_onnx_metric", "monocular_table_prior")


def test_mock_hardware_runs_cleanly_with_autonomous_pipeline() -> None:
    hw = MockUR12eHardwareAdapter(control_hz=240.0)
    hw.connect()
    p_cfg = PipelineConfig(
        control_hz=240.0,
        perception_hz=25.0,
        control_mode="velocity",
        perception_mode="sim_debug",
        apriltags_allowed=False,
        vlm_backend="local_parser",
    )
    pipeline = AutonomousPipeline(
        twin=hw.twin,
        config=p_cfg,
        adapter=hw,  # type: ignore[arg-type]
        camera_sim=hw.make_camera_bridge(),  # type: ignore[arg-type]
    )
    try:
        req_id = pipeline.submit_goal("put the M8 bolt onto the fixture plate")
        assert isinstance(req_id, str) and len(req_id) > 0
        # Wait briefly for local_parser async grounding, then step headless control + perception
        res = pipeline.step_headless(sim_duration_s=0.35, stop_on_terminal=False)
        assert res["steps_executed"] >= 80
        assert res["jnt_violations"] == 0
        # Also verify multicam perception mode works cleanly over HardwareCameraBridge
        pipeline.set_perception_mode("multicam")
        belief = pipeline.perception_monitor_step(run_monitor=False)
        assert belief.source_mode == "multicam"
        assert belief.apriltags_used is False
    finally:
        pipeline.close()
        hw.disconnect()


# ---------------------------------------------------------------------------
# 3. WendyOS HTTP Runner (Text + Finished-Scene Goal Image + /estop + /health)
# ---------------------------------------------------------------------------


def _http_req(url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def test_wendy_runner_http_task_with_goal_image_and_estop(tmp_path: Path) -> None:
    cfg = WendyEdgeConfig(
        hardware_mode="mock",
        control_hz=120.0,
        perception_hz=15.0,
        perception_mode="sim_debug",
        apriltags_allowed=False,
        vlm_backend="local_parser",
        http_host="127.0.0.1",
        http_port=0,  # ephemeral port
        enable_http=True,
        telemetry_dir=str(tmp_path / "telemetry"),
    )
    runner = WendyAutonomousRunner(cfg)
    port = runner.start()
    assert port is not None and port > 0
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /health
        code, health = _http_req(f"{base}/health")
        assert code == 200
        assert health["ok"] is True
        assert health["hardware_mode"] == "mock"
        assert health["apriltags_allowed"] is False

        # 2. Submit (plain-language text + finished-scene goal image)
        goal_img = np.full((64, 80, 3), (30, 120, 60), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(goal_img).save(buf, format="PNG")
        goal_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        code, task_resp = _http_req(
            f"{base}/task",
            {"prompt": "place the M8 nut on the fixture plate", "goal_image_b64": goal_b64},
        )
        assert code == 200
        assert task_resp["ok"] is True
        assert task_resp["goal_image"]["provided"] is True
        assert task_resp["goal_image"]["shape"] == [64, 80, 3]
        assert Path(task_resp["goal_image"]["saved_path"]).exists()

        # 3. /status includes pipeline HUD & goal_image metadata
        code, status = _http_req(f"{base}/status")
        assert code == 200
        assert status["goal_image"]["provided"] is True
        assert "hud" in status

        # 4. /estop latches E-stop and rejects new tasks with HTTP 409 until cleared
        code, estop_resp = _http_req(f"{base}/estop", {"reason": "test_button"})
        assert code == 200 and estop_resp["estopped"] is True
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_req(f"{base}/task", {"prompt": "pick up bolt"})
        assert exc_info.value.code == 409

        # 5. /clear_estop restores readiness
        code, clr = _http_req(f"{base}/clear_estop", {})
        assert code == 200 and clr["estopped"] is False
    finally:
        runner.stop()


# ---------------------------------------------------------------------------
# 4. Qualia SymSkill -> LeRobot v2.1 Export + Preflight + Dry-Run CLI
# ---------------------------------------------------------------------------


def _make_synthetic_symskill_demos() -> list[Demonstration]:
    demos: list[Demonstration] = []
    for idx, prompt in enumerate(
        [
            "pick up the 3D-printed M8 bolt and place it on the fixture plate",
            "seat the 3D-printed M8 nut into the fixture hex pocket",
        ]
    ):
        frames: list[DemoFrame] = []
        for t in range(12):
            frac = t / 11.0
            ee_pos = np.array([-0.05 + 0.13 * frac, -0.10 + 0.25 * frac, 0.12 - 0.06 * abs(frac - 0.5)])
            bolt_pos = ee_pos.copy() if frac >= 0.4 else np.array([-0.05, -0.10, 0.01])
            rgb = np.zeros((120, 160, 3), dtype=np.uint8)
            rgb[:, :, 1] = 100
            rgb[40:60, 60:90] = [230, 120, 30]
            frames.append(
                DemoFrame(
                    timestamp=t / 30.0,
                    ee_pose=PoseSE3(pos=ee_pos),
                    gripper_norm=0.8 if 0.35 <= frac <= 0.85 else 0.0,
                    object_poses={
                        "bolt_m8_0": PoseSE3(pos=bolt_pos),
                        "fixture_plate": PoseSE3(pos=np.array([0.08, 0.16, 0.011])),
                    },
                    object_types={"bolt_m8_0": "bolt", "fixture_plate": "fixture"},
                    rgb_frame=rgb,
                )
            )
        demos.append(
            Demonstration(
                demo_id=f"symskill_demo_{idx:03d}",
                frames=frames,
                metadata={"prompt": prompt, "success": True, "source": "symskill_pybullet"},
            )
        )
    return demos


def test_qualia_lerobot_export_preflight_and_dry_run(tmp_path: Path) -> None:
    demos = _make_synthetic_symskill_demos()
    lerobot_dir = tmp_path / "lerobot_symskill_v21"

    summary = export_symskill_demos_to_lerobot(demos, lerobot_dir, fps=30.0)
    assert summary["format"] == "lerobot_v2_1"
    assert summary["total_episodes"] == 2
    assert summary["total_frames"] == 24
    assert summary["total_videos"] == 2

    # Offline preflight check must pass cleanly
    report = preflight_lerobot_dataset(lerobot_dir)
    assert report.valid is True, f"Preflight failed: {report.issues}"
    assert report.format_detected == "lerobot_v2_1"
    assert report.total_episodes == 2
    assert report.readable_videos == 2

    # Real qualia CLI binary must exist and respond to --version
    assert Path(QUALIA_BIN).exists(), f"qualia CLI not found at {QUALIA_BIN}"
    ver = subprocess.run([QUALIA_BIN, "--version"], capture_output=True, text=True, timeout=15, check=False)
    assert ver.returncode == 0

    # Dry-run full curation pipeline: auth status, robot create, dataset upload, check run --check vlm, curate
    cli = QualiaCLIWrapper(dry_run=True, qualia_bin=QUALIA_BIN)
    plan = cli.curate(
        lerobot_dir,
        "UR12e SymSkill Competition Demos v1",
        version_tag="v1.0",
        mixture_name="ur12e-symskill-mix",
    )
    assert plan["preflight"]["valid"] is True
    assert plan["auth_status"]["argv"][1:3] == ["auth", "status"]
    assert plan["robot_create"]["argv"][1:3] == ["robot", "create"]
    assert plan["dataset_upload"]["argv"][1:3] == ["dataset", "upload"]
    assert "--check" in plan["check_run_vlm"]["argv"] and "vlm" in plan["check_run_vlm"]["argv"]
    assert plan["keep_clean"]["argv"][1:3] == ["dataset", "keep"]
    assert plan["pin_version"]["argv"][1:3] == ["dataset", "pin"]
    assert plan["mixture_create"]["argv"][1:3] == ["mixture", "create"]

    # CLI entrypoint `--dry-run curate` exits 0
    rc = qualia_main(["--dry-run", "curate", str(lerobot_dir), "UR12e SymSkill Test"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 5. Modal Qwen3-VL Endpoint & Isaac Sim Competition Eval Stub
# ---------------------------------------------------------------------------


def test_modal_vlm_protocol_and_modal_vlm_backend_roundtrip() -> None:
    cfg = modal_vlm.ModalVLMConfig()
    assert "Qwen3-VL" in cfg.model_id

    # Verify official competition scoring formula
    assert abs(modal_vlm.compute_competition_task_score(finished=True, precision=1.0, elapsed_s=60.0) - 75.0) < 1e-4
    assert abs(modal_vlm.compute_competition_task_score(finished=True, precision=1.0, elapsed_s=30.0) - 85.0) < 1e-4
    assert abs(modal_vlm.compute_competition_task_score(finished=True, precision=1.0, elapsed_s=15.0) - 95.0) < 1e-4
    assert modal_vlm.compute_competition_task_score(finished=False, precision=1.0, elapsed_s=60.0, progress=1.0) <= 14.9

    # Deterministic mock inference engine validating both `/v1/chat/completions` and `/ground`
    def _mock_infer(
        prompt: str,
        system_prompt: str | None,
        images: list[Image.Image],
        json_schema: dict[str, Any] | None,
        max_new_tokens: int,
        temperature: float,
    ) -> tuple[str, dict[str, int]]:
        assert len(images) == 1
        out = {
            "atoms": [["OnSurface", "bolt_m8_0", "fixture_plate"]],
            "avoid_objects": [],
            "confidence": 0.96,
            "reasoning": "Mock Qwen3-VL-8B grounded bolt_m8_0 onto fixture_plate.",
        }
        return json.dumps(out), {"prompt_tokens": 128, "completion_tokens": 36}

    class _LoopbackModalHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json({"object": "list", "data": [{"id": cfg.model_id, "object": "model"}]})
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/chat/completions":
                self._send_json(modal_vlm.handle_chat_completions_request(body, infer_fn=_mock_infer))
            elif self.path == "/ground":
                self._send_json(modal_vlm.handle_ground_request(body, infer_fn=_mock_infer))
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackModalHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    sample_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    try:
        # Path A: ModalVLMBackend pointed at OpenAI-compatible `/v1`
        be_v1 = ModalVLMBackend(endpoint_url=f"http://127.0.0.1:{port}/v1", model_id=cfg.model_id)
        txt1, usage1 = be_v1.generate_raw("Put M8 bolt on fixture", images=[sample_rgb])
        parsed1 = json.loads(txt1)
        assert parsed1["atoms"] == [["OnSurface", "bolt_m8_0", "fixture_plate"]]
        assert usage1["prompt_tokens"] == 128

        # Path B: ModalVLMBackend pointed at direct `/ground`
        be_g = ModalVLMBackend(endpoint_url=f"http://127.0.0.1:{port}/ground", model_id=cfg.model_id)
        txt2, usage2 = be_g.generate_raw("Put M8 bolt on fixture", images=[sample_rgb])
        parsed2 = json.loads(txt2)
        assert parsed2["atoms"] == [["OnSurface", "bolt_m8_0", "fixture_plate"]]
        assert usage2["completion_tokens"] == 36
    finally:
        srv.shutdown()
        srv.server_close()

    # Validate real Modal App registration using the installed `modal` CLI runtime when present
    if MODAL_TOOL_PY.exists():
        proc = subprocess.run(
            [
                str(MODAL_TOOL_PY),
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                    "import deploy.modal_vlm as m; "
                    "assert m.HAS_MODAL and m.app is not None and m.Qwen3VLServer is not None "
                    "and m.run_isaac_sim_competition_eval is not None; "
                    "print('MODAL_APP_OK', m.app.name)"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Modal runtime import failed:\n{proc.stdout}\n{proc.stderr}"
        assert "MODAL_APP_OK reality-check-brain-vlm" in proc.stdout
