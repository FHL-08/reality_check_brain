"""Zero-cheat NVIDIA Isaac Sim 6.2 PhysX + AutonomousPipeline server & headless qualification runner.

Runs `SimulationApp` + `TabletopSimEnv` + `IsaacSimAdapter` + `IsaacCameraProvider` + `AutonomousPipeline`
strictly on the main thread (required by Omniverse Kit / PhysX), while a background FastAPI/Uvicorn thread
serves the instant-boot Three.js studio (`local_studio.html` + `/api/bootstrap` + 60 Hz WebSocket pose stream
+ on-demand RTX camera JPEGs).

Usage inside Isaac Sim 6.2 container (`/isaac-sim/python.sh`):
  # Live interactive studio on port 8030 (zero-cheat PhysX + Modal Qwen3-VL)
  /isaac-sim/python.sh -m sim.dashboard.isaac_brain_server --host 0.0.0.0 --port 8030

  # Headless zero-cheat PhysX qualification benchmark (saves RTX PNGs + report.json)
  /isaac-sim/python.sh -m sim.dashboard.isaac_brain_server --qualify --out /tmp/isaac_qualify
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from sim.config import ASSETS_DIR

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "local_studio.html"
VENDOR_DIR = HERE / "vendor"


class _IsaacBridgeState:
    """Thread-safe snapshot store shared between the main-thread PhysX loop and FastAPI/Uvicorn."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        self.lock = threading.RLock()
        self.manifest = manifest
        self.latest_packet: dict[str, Any] = {"physics_engine": "isaac_sim_physx_6.2", "status": "booting"}
        self.latest_jpegs: dict[str, bytes] = {}
        self.cmd_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self.seq: int = 0

    def publish(self, packet: dict[str, Any], frames: dict[str, np.ndarray] | None = None) -> None:
        encoded: dict[str, bytes] = {}
        if frames:
            for name, rgb in frames.items():
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    encoded[name] = buf.tobytes()
        with self.lock:
            self.latest_packet = packet
            self.seq += 1
            if encoded:
                self.latest_jpegs.update(encoded)

    def get_packet(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.latest_packet)

    def get_jpeg(self, cam: str) -> bytes | None:
        with self.lock:
            return self.latest_jpegs.get(cam)


def _decode_b64_rgb(b64_str: str | None) -> np.ndarray | None:
    if not b64_str:
        return None
    raw = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _build_fastapi_app(bridge: _IsaacBridgeState):
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    class CachedStaticFiles(StaticFiles):
        def __init__(self, *args: Any, cache_control: str = "public, max-age=86400", **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._cache_control = cache_control

        async def get_response(self, path: str, scope: Any) -> Response:
            resp = await super().get_response(path, scope)
            if resp.status_code == 200:
                resp.headers["Cache-Control"] = self._cache_control
            return resp

    app = FastAPI(title="Reality Check Brain — Isaac Sim 6.2 PhysX Studio")
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if VENDOR_DIR.exists():
        app.mount(
            "/vendor",
            CachedStaticFiles(directory=str(VENDOR_DIR), cache_control="public, max-age=31536000, immutable"),
            name="vendor",
        )
    app.mount(
        "/assets",
        CachedStaticFiles(directory=str(ASSETS_DIR), cache_control="public, max-age=86400"),
        name="assets",
    )

    clients: set[WebSocket] = set()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/health")
    async def health():
        pkt = bridge.get_packet()
        return JSONResponse({
            "ok": True,
            "physics_engine": "isaac_sim_physx_6.2",
            "zero_cheat_physics": True,
            "step": pkt.get("step", 0),
        })

    @app.get("/api/scene")
    async def api_scene():
        return JSONResponse(bridge.manifest, headers={"Cache-Control": "no-store"})

    @app.get("/api/bootstrap")
    async def api_bootstrap():
        return JSONResponse(
            {"scene": bridge.manifest, "state": bridge.get_packet()},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/state")
    async def api_state():
        return JSONResponse(bridge.get_packet(), headers={"Cache-Control": "no-store"})

    @app.get("/api/pipeline")
    async def api_pipeline():
        pkt = bridge.get_packet()
        pipe = pkt.get("pipeline", {})
        return JSONResponse({"enabled": bool(pipe), **pipe}, headers={"Cache-Control": "no-store"})

    @app.get("/api/competition_tasks")
    async def api_competition_tasks():
        from brain.runtime.domain_randomizer import HIDDEN_COMPETITION_TASKS, PUBLIC_COMPETITION_TASKS

        tasks = [
            {
                "task_id": t.task_id,
                "instruction": t.instruction,
                "is_hidden": t.is_hidden,
                "slots": [list(pair) for pair in t.slot_assignments],
            }
            for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)
        ]
        return JSONResponse({"tasks": tasks}, headers={"Cache-Control": "no-store"})

    @app.get("/frame/{cam}.jpg")
    async def api_frame(cam: str):
        jpg = bridge.get_jpeg(cam)
        if jpg is None:
            return Response(status_code=503, content=b"Frame not ready")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/goal")
    async def api_goal(req: Request):
        body = await req.json()
        prompt = str(body.get("prompt", "")).strip()
        if not prompt and not body.get("goal_image_b64"):
            return JSONResponse({"ok": False, "error": "Empty prompt and no goal_image_b64"}, status_code=400)
        bridge.cmd_queue.put(("goal", body))
        return JSONResponse({"ok": True, "queued": True, "prompt": prompt})

    @app.post("/api/competition_task")
    async def api_competition_task(req: Request):
        body = await req.json()
        bridge.cmd_queue.put(("competition_task", body))
        return JSONResponse({"ok": True, "queued": True, "task_id": body.get("task_id", "")})

    @app.post("/api/randomize")
    async def api_randomize(req: Request):
        body = await req.json()
        bridge.cmd_queue.put(("randomize", body))
        return JSONResponse({"ok": True, "queued": True})

    @app.post("/api/cancel")
    async def api_cancel():
        bridge.cmd_queue.put(("cancel_goal", {}))
        return JSONResponse({"ok": True})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_text(json.dumps(bridge.get_packet()))
            while True:
                msg = await ws.receive_text()
                data = json.loads(msg)
                cmd = str(data.get("cmd", ""))
                if cmd:
                    bridge.cmd_queue.put((cmd, data))
        except (WebSocketDisconnect, Exception):
            clients.discard(ws)

    @app.on_event("startup")
    async def _start_broadcaster():
        async def _broadcast():
            last_seq = -1
            while True:
                if clients and bridge.seq != last_seq:
                    last_seq = bridge.seq
                    payload = json.dumps(bridge.get_packet())
                    dead = []
                    for ws in list(clients):
                        try:
                            await ws.send_text(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        clients.discard(ws)
                await asyncio.sleep(1.0 / 45.0)

        asyncio.create_task(_broadcast())

    return app


def _run_qualification(
    env: Any,
    pipeline: Any,
    out_dir: Path,
    task_ids: list[str] | None = None,
    max_sim_s: float = 28.0,
    perception_mode: str = "multicam",
) -> dict[str, Any]:
    """Run headless zero-cheat Isaac Sim 6.2 PhysX qualification benchmark and save RTX PNGs + report."""
    from brain.runtime.domain_randomizer import HIDDEN_COMPETITION_TASKS, PUBLIC_COMPETITION_TASKS
    from brain.symskill.predicates import compute_seating_precision
    from brain.types import SymbolicGoal, compute_competition_score

    out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = list(PUBLIC_COMPETITION_TASKS) + list(HIDDEN_COMPETITION_TASKS)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in all_tasks if t.task_id in wanted]
    else:
        tasks = all_tasks[:4]  # Default: all 4 Public tasks (or pass --tasks all for all 8)

    pipeline.set_perception_mode(perception_mode)
    # Render initial 3-camera RTX frames so user can inspect real Isaac Sim cameras
    env.render_rtx_frame()
    init_frames = env.render_cameras(include_aux=True)
    for cname, rgb in init_frames.items():
        Image.fromarray(rgb).save(out_dir / f"init_{cname}.png")

    results: list[dict[str, Any]] = []
    for idx, spec in enumerate(tasks):
        seed = 200 + idx * 17
        t_wall_0 = time.perf_counter()
        pipeline.randomize_run(
            seed=seed,
            allow_pla=True,
            perturb_camera=False,
            perturb_fixture=True,
            perturb_lighting=True,
        )
        # Render genuine RTX finished-scene picture
        goal_img = env.render_goal_scene_rgb(spec)
        Image.fromarray(goal_img).save(out_dir / f"{spec.task_id}_goal.png")

        # Build exact symbolic goal atoms for zero-cheat physics evaluation
        atoms: list[tuple[str, ...]] = []
        for obj_name, slot_name in spec.slot_assignments:
            if slot_name == "tray":
                atoms.append(("InTray", obj_name, "tray"))
            elif slot_name.startswith("hex_"):
                atoms.append(("SeatedInHexPocket", obj_name, slot_name))
            else:
                atoms.append(("SeatedInHole", obj_name, slot_name))

        goal = SymbolicGoal(
            raw_text=spec.instruction,
            target_atoms=atoms,
            backend_used="isaac_qualify_direct",
            goal_image_rgb=goal_img,
        )
        pipeline.set_symbolic_goal(goal)

        # Step in 4-second chunks so we log live PhysX contact/grasp telemetry as it runs!
        dt = float(env.cfg.physics.sim_dt)
        chunk_s = 4.0
        total_steps = 0
        qp_all: list[float] = []
        min_sca_all = float("inf")
        min_eca_all = float("inf")
        jnt_viol_all = 0
        sim_res: dict[str, Any] = {}
        while float(pipeline.adapter._sim_time) < max_sim_s - 1e-4:
            rem = min(chunk_s, max_sim_s - float(pipeline.adapter._sim_time))
            sim_res = pipeline.step_headless(
                sim_duration_s=rem,
                stop_on_terminal=True,
                perception_every_n=6,
            )
            total_steps += int(sim_res["steps_executed"])
            if sim_res["mean_qp_ms"] > 0:
                qp_all.append(float(sim_res["mean_qp_ms"]))
            min_sca_all = min(min_sca_all, float(sim_res["min_sca_score"]))
            min_eca_all = min(min_eca_all, float(sim_res["min_eca_dist_m"]))
            jnt_viol_all += int(sim_res["jnt_violations"])
            rs_now = pipeline.adapter.get_robot_state()
            ps_now = sim_res["plan_status"]
            print(
                f"[ISAAC_TRACE] {spec.task_id} t={pipeline.adapter._sim_time:.1f}s "
                f"state={ps_now['state']} skill={ps_now['active_skill']} "
                f"ee=[{rs_now.ee_pose.pos[0]:.3f},{rs_now.ee_pose.pos[1]:.3f},{rs_now.ee_pose.pos[2]:.3f}] "
                f"g={rs_now.gripper_norm:.2f} grasped={pipeline.adapter.grasped_object_name} "
                f"jnt_viol={jnt_viol_all} min_sca={min_sca_all:.2f}",
                flush=True,
            )
            if ps_now["state"] in ("SUCCEEDED", "FAILED") and not pipeline._recovering_open_gripper:
                break
        sim_res["mean_qp_ms"] = float(np.mean(qp_all)) if qp_all else 0.0
        sim_res["min_sca_score"] = min_sca_all if np.isfinite(min_sca_all) else 10.0
        sim_res["min_eca_dist_m"] = min_eca_all if np.isfinite(min_eca_all) else 1.0
        sim_res["jnt_violations"] = jnt_viol_all
        _ = (dt, total_steps)

        # Evaluate physical ground-truth precision directly from PhysX USD poses (zero cheats!)
        gt_belief = pipeline.adapter.build_sim_debug_belief(apriltags_allowed=False)
        precision = float(compute_seating_precision(gt_belief, goal))
        satisfied = sum(1 for a in atoms if pipeline.planner.evaluator.check_atom(a, gt_belief))
        finished = (satisfied == len(atoms)) and (sim_res["plan_status"]["state"] == "SUCCEEDED")
        sim_elapsed = float(pipeline.adapter._sim_time)
        score = compute_competition_score(
            finished=finished,
            precision=precision,
            elapsed_s=sim_elapsed,
            partial_progress=satisfied / max(1, len(atoms)),
        )

        # Capture end-of-run RTX hero & overhead verification PNGs
        env.render_rtx_frame()
        end_frames = env.render_cameras(include_aux=True)
        for cname in ("hero", "left", "right", "wrist"):
            if cname in end_frames:
                Image.fromarray(end_frames[cname]).save(out_dir / f"{spec.task_id}_end_{cname}.png")

        rec = {
            "task_id": spec.task_id,
            "is_hidden": spec.is_hidden,
            "physics_engine": "isaac_sim_physx_6.2",
            "zero_cheat_physics": True,
            "perception_mode": perception_mode,
            "finished": finished,
            "plan_state": sim_res["plan_status"]["state"],
            "satisfied_atoms": f"{satisfied}/{len(atoms)}",
            "precision": round(precision, 4),
            "sim_elapsed_s": round(sim_elapsed, 2),
            "wall_s": round(time.perf_counter() - t_wall_0, 2),
            "score": round(score, 2),
            "mean_qp_ms": round(sim_res["mean_qp_ms"], 3),
            "jnt_violations": int(sim_res["jnt_violations"]),
            "min_sca_score": round(sim_res["min_sca_score"], 4),
            "min_eca_dist_m": round(sim_res["min_eca_dist_m"], 4),
            "replan_count": int(sim_res["plan_status"].get("replan_count", 0)),
        }
        results.append(rec)
        print(f"[ISAAC_QUALIFY] {json.dumps(rec)}", flush=True)

    report = {
        "physics_engine": "isaac_sim_physx_6.2",
        "zero_cheat_physics": True,
        "perception_mode": perception_mode,
        "tasks_run": len(results),
        "finished_count": sum(1 for r in results if r["finished"]),
        "mean_score": round(float(np.mean([r["score"] for r in results])), 2) if results else 0.0,
        "mean_precision": round(float(np.mean([r["precision"] for r in results])), 4) if results else 0.0,
        "total_jnt_violations": sum(r["jnt_violations"] for r in results),
        "results": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ISAAC_QUALIFY_DONE {json.dumps(report)}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--aa", type=int, default=3)
    parser.add_argument("--perception-mode", choices=("multicam", "sim_debug"), default="multicam")
    parser.add_argument("--vlm-backend", default=None)
    parser.add_argument("--qualify", action="store_true", help="Run headless zero-cheat PhysX qualification and exit")
    parser.add_argument("--tasks", default="", help="Comma-separated task_ids or 'all' (for --qualify)")
    parser.add_argument("--max-sim-s", type=float, default=26.0)
    parser.add_argument("--out", type=Path, default=Path("/tmp/isaac_qualify"))
    args = parser.parse_args()

    # Sync freshly baked trained models into /workspace/assets/models (avoids Volume shadowing)
    baked_dir = Path("/workspace/baked_models")
    models_dir = ASSETS_DIR / "models"
    if baked_dir.exists():
        import shutil

        models_dir.mkdir(parents=True, exist_ok=True)
        for src in baked_dir.glob("*"):
            if src.is_file():
                shutil.copy2(src, models_dir / src.name)

    # Boot headless NVIDIA Isaac Sim 6.2 before importing omni/pxr modules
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

    from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig
    from brain.runtime.domain_randomizer import HIDDEN_COMPETITION_TASKS, PUBLIC_COMPETITION_TASKS
    from brain.runtime.isaac_adapter import IsaacCameraProvider, IsaacSimAdapter
    from sim.env.tabletop_env import TabletopSimEnv

    env = TabletopSimEnv(aa_op=args.aa)
    adapter = IsaacSimAdapter(env)
    _q0 = env.robot.get_joint_positions()
    _rs0 = adapter.get_robot_state()
    _t0_usd = env.get_prim_world_pose_xyzw(env.link_name_to_prim.get("tool0"))
    print(
        f"[ISAAC_DIAG] dof_names={env.all_dof_names} arm_idx={env.arm_dof_indices} "
        f"grip_signs={env.gripper_dof_signs} q_all={[round(float(v), 4) for v in (_q0 if _q0 is not None else [])]} "
        f"g_norm={_rs0.gripper_norm:.3f} fk_ee={np.round(_rs0.ee_pose.pos, 4).tolist()} "
        f"fk_tool0={np.round(adapter.get_tool0_pose().pos, 4).tolist()} "
        f"usd_tool0={np.round(_t0_usd[0], 4).tolist()}",
        flush=True,
    )
    pcfg = PipelineConfig(
        control_hz=1.0 / float(env.cfg.physics.sim_dt),
        perception_hz=20.0,
        perception_mode=args.perception_mode,
        vlm_backend=args.vlm_backend or os.environ.get("RCB_VLM_BACKEND"),
        overhead_res=(400, 300),
        wrist_res=(400, 300),
    )
    cam_provider = IsaacCameraProvider(env)
    pipeline = AutonomousPipeline(
        env,
        config=pcfg,
        adapter=adapter,
        camera_sim=cam_provider,
    )

    if args.qualify:
        tids: list[str] | None = None
        if args.tasks.strip().lower() == "all":
            tids = [t.task_id for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)]
        elif args.tasks.strip():
            tids = [s.strip() for s in args.tasks.split(",") if s.strip()]
        try:
            _run_qualification(
                env=env,
                pipeline=pipeline,
                out_dir=args.out,
                task_ids=tids,
                max_sim_s=args.max_sim_s,
                perception_mode=args.perception_mode,
            )
        finally:
            pipeline.close()
            sim_app.close()
        return

    # Live Interactive Zero-Cheat Isaac Sim 6.2 PhysX Studio Server
    import uvicorn

    manifest = env.get_scene_manifest()
    presets = manifest["presets"]
    bridge = _IsaacBridgeState(manifest)
    app = _build_fastapi_app(bridge)

    srv_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host=args.host, port=args.port, log_level="warning"),
        name="isaac-studio-http",
        daemon=True,
    )
    srv_thread.start()
    print(
        f"ISAAC_BRAIN_STUDIO_READY http://{args.host}:{args.port}/ "
        f"(engine=isaac_sim_physx_6.2, zero_cheat=True, perception={args.perception_mode})",
        flush=True,
    )

    all_tasks = {t.task_id: t for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)}
    sim_dt = float(env.cfg.physics.sim_dt)
    tick = 0
    try:
        while sim_app.is_running():
            # 1. Process incoming UI / WebSocket commands on the main thread
            while not bridge.cmd_queue.empty():
                cmd, data = bridge.cmd_queue.get_nowait()
                try:
                    if cmd == "targets":
                        pipeline.set_manual_override(True)
                        env.set_targets(data.get("arm_joints"), data.get("gripper_norm"))
                    elif cmd == "preset":
                        pvals = presets.get(data.get("name"))
                        if pvals is not None:
                            pipeline.set_manual_override(True)
                            env.set_targets(arm_joints=pvals)
                    elif cmd == "reset":
                        pipeline.reset_scene(seed=int(data.get("seed", 0)))
                    elif cmd == "randomize":
                        seed = data.get("seed")
                        pipeline.randomize_run(
                            seed=int(seed) if seed is not None else None,
                            allow_pla=bool(data.get("allow_pla", True)),
                            perturb_camera=bool(data.get("perturb_camera", True)),
                            perturb_fixture=bool(data.get("perturb_fixture", True)),
                            perturb_lighting=bool(data.get("perturb_lighting", True)),
                        )
                    elif cmd == "competition_task":
                        tid = str(data.get("task_id", "")).strip()
                        spec = all_tasks.get(tid)
                        if spec is not None:
                            seed = data.get("seed")
                            pipeline.launch_competition_task(
                                spec,
                                randomize=bool(data.get("randomize", True)),
                                seed=int(seed) if seed is not None else None,
                            )
                    elif cmd == "pause":
                        env.paused = bool(data.get("paused", not env.paused))
                    elif cmd == "goal":
                        prompt = str(data.get("prompt", "")).strip()
                        goal_img = _decode_b64_rgb(data.get("goal_image_b64"))
                        if prompt or goal_img is not None:
                            pipeline.submit_goal(prompt, goal_image_rgb=goal_img)
                    elif cmd == "cancel_goal":
                        pipeline.cancel_goal()
                    elif cmd == "perception_mode":
                        mode = str(data.get("mode", "multicam"))
                        if mode in ("multicam", "sim_debug"):
                            pipeline.set_perception_mode(mode)
                    elif cmd == "apriltags":
                        pipeline.set_apriltags_allowed(bool(data.get("allowed", False)))
                except Exception as exc:
                    print(f"[isaac_brain_server] command {cmd!r} error: {exc}", flush=True)

            # 2. Step zero-cheat PhysX + 120 Hz VPP control on main thread
            pipeline.control_step(dt=sim_dt, step_sim=True)

            # 3. Mid-rate 20 Hz perception + SymSkill monitor + async VLM poll
            if tick % 6 == 0:
                pipeline.perception_monitor_step(run_monitor=True)

            # 4. Publish lightweight ~10 KB JSON PhysX pose + HUD packet at 40 Hz
            if tick % 3 == 0:
                pkt = env.get_state_packet()
                pkt["pipeline"] = pipeline.get_hud_packet(include_bboxes=(tick % 6 == 0))
                frames = env.render_cameras(include_aux=True) if (tick % 12 == 0) else None
                bridge.publish(pkt, frames=frames)

            tick += 1
    finally:
        pipeline.close()
        sim_app.close()


if __name__ == "__main__":
    main()
