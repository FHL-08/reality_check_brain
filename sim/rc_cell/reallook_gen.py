"""Real-look test set generator for T-1288 (Zeus 14:16Z).

Renders ~50 judged-cell scenes (x 4 views = ~200 frames) in the OFFICIAL Isaac Sim RC cell
with grey-PLA parts, realistic lighting/room variation, and the fixture at its NOMINAL pose —
our only proxy for the real-arm final (grey 3D-printed PLA, nominal fixture, photo goal images).

Per scene: wrist/left/right 640x360 + a goal view (task parts teleported into their seats,
like the judged goal image). Ground truth saved alongside: world-frame pos+quat for every
part, fixture pose + seat world poses, camera poses, lighting/room draws.

Output layout (small, ~40 MB):
  frames/scene_00000/{left,right,wrist,goal}.jpg
  meta/scene_00000.json
  README.md
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from sim.rc_cell.judged_variation import (
    FIXTURE_NOMINAL_XY,
    FIXTURE_NOMINAL_YAW,
    PUBLIC_TASKS,
    draw_episode,
)

CONTROL_HZ = 20
PHYSICS_DT = 1.0 / 240.0
CAM_KEYS = ("left", "wrist", "right")
TASK_CYCLE = tuple(PUBLIC_TASKS.keys())


def _jpeg_bytes(rgb: np.ndarray, quality: int = 92) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def generate(
    out_dir: Path,
    *,
    n_scenes: int = 50,
    seed_start: int = 7000,
    task_ids: tuple[str, ...] = TASK_CYCLE,
    simready_root: Path | None,
    urdf_path: Path,
) -> dict[str, Any]:
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.robots import Robot
    from isaacsim.sensors.camera import Camera
    from pxr import Usd, UsdGeom

    from sim.rc_cell.rc_isaac_cell import (
        apply_rc_goal_pose,
        build_official_rc_isaac_scene,
        load_rc_cell_spec,
    )
    from sim.rc_cell.judged_variation import apply_episode_draw

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frames").mkdir(exist_ok=True)
    (out_dir / "meta").mkdir(exist_ok=True)

    world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=1.0 / CONTROL_HZ)
    stage = omni.usd.get_context().get_stage()
    scene = build_official_rc_isaac_scene(
        stage, urdf_path=urdf_path, room_name="office", seed=0, dr_scale=0.0, include_toolbox=False,
    )
    art = world.scene.add(Robot(prim_path=scene["robot_path"], name="ur12e_robot"))
    cams = {k: Camera(prim_path=scene["cameras"][k], resolution=(640, 360)) for k in CAM_KEYS}
    world.reset()
    for c in cams.values():
        c.initialize()
    from sim.robot import UR12eRobotiqController

    ctrl = UR12eRobotiqController(art, scene["robot_cfg"])
    ctrl.reset_to_home(gripper_closed_frac=0.0)
    # warm the render products through the proven step(render=True) path
    for _ in range(24):
        world.step(render=True)

    def grab(k: str) -> np.ndarray:
        rgba = cams[k].get_rgba()
        return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)

    def prim_pose(prim_path: str) -> tuple[np.ndarray, np.ndarray] | None:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return None
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = m.ExtractTranslation()
        q = m.ExtractRotationQuat()
        im = q.GetImaginary()
        return (
            np.array([t[0], t[1], t[2]], dtype=np.float64),
            np.array([q.GetReal(), im[0], im[1], im[2]], dtype=np.float64),  # wxyz
        )

    def cam_pose(k: str) -> dict[str, Any] | None:
        pp = scene["cameras"].get(k)
        st = prim_pose(pp) if pp else None
        if st is None:
            return None
        pos, quat = st
        return {"pos": pos.tolist(), "quat_wxyz": quat.tolist()}

    recs: list[dict[str, Any]] = []
    t0 = time.time()
    for i in range(n_scenes):
        seed = seed_start + i
        task_id = task_ids[i % len(task_ids)]
        draw = draw_episode(seed, task_id)
        # real-final condition: nominal fixture pose (no judged jitter)
        draw.fixture_xy = FIXTURE_NOMINAL_XY
        draw.fixture_yaw = FIXTURE_NOMINAL_YAW
        scene = apply_episode_draw(stage, scene, draw, simready_root=simready_root)
        for _ in range(30):  # settle spawned parts onto the table
            world.step(render=False)
        for _ in range(10):  # rendered warm frames so lights/textures converge
            world.step(render=True)
            for k in CAM_KEYS:
                _ = cams[k].get_rgba()

        sdir = out_dir / "frames" / f"scene_{i:05d}"
        sdir.mkdir(parents=True, exist_ok=True)
        imgs = {k: grab(k) for k in CAM_KEYS}
        for k, img in imgs.items():
            (sdir / f"{k}.jpg").write_bytes(_jpeg_bytes(img))

        # GT part poses (post-settle world frame)
        parts = []
        task_items = {s["item_name"] for s in draw.spawns}
        spec_by_item = {s["item_name"]: s for s in [*draw.spawns, *draw.clutter]}
        for item_name, ppath in scene["items"].items():
            if item_name == "fixture_plate":
                continue
            st = prim_pose(ppath)
            spec = spec_by_item.get(item_name)
            if st is None or spec is None:
                continue
            pos, quat = st
            parts.append({
                "item_name": item_name,
                "name": spec["name"],
                "kit_part": spec["kit_part"],
                "kind": spec.get("kind", ""),
                "role": "task" if item_name in task_items else "clutter",
                "pos": pos.tolist(),
                "quat_wxyz": quat.tolist(),
                "spawn_pose": spec["pose"],
            })

        # Goal view: task parts teleported into their seats (collector's approach)
        saved: dict[str, tuple] = {}
        for name, ppath in scene["items"].items():
            prim = stage.GetPrimAtPath(ppath)
            if prim and prim.IsValid():
                m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                saved[name] = (m.ExtractTranslation(), m.ExtractRotationQuat())
        goal_map = {
            s["item_name"]: g.seat
            for g in draw.task.goals
            for s in draw.spawns
            if s["name"] == g.part and g.seat
        }
        apply_rc_goal_pose(stage, scene, goal_map)
        for _ in range(10):
            world.step(render=True)
            for k in CAM_KEYS:
                _ = cams[k].get_rgba()
        for k in CAM_KEYS:
            (sdir / f"goal_{k}.jpg").write_bytes(_jpeg_bytes(grab(k)))
        from pxr import Gf
        for name, (t, q) in saved.items():
            prim = stage.GetPrimAtPath(scene["items"][name])
            if prim and prim.IsValid():
                xf = UsdGeom.Xformable(prim)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(t[0], t[1], t[2]))
                xf.AddOrientOp().Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary())))
                xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        for _ in range(6):
            world.step(render=False)

        meta = {
            "scene": i,
            "seed": seed,
            "task_id": task_id,
            "instruction": draw.instruction,
            "room": draw.room,
            "fixture": {"xy": list(draw.fixture_xy), "yaw_rad": draw.fixture_yaw},
            "seats": {sid: {"kind": s["kind"], "xyz": [float(x) for x in s["xyz"]]}
                      for sid, s in scene["seats"].items()},
            "light": {
                "dir": np.asarray(draw.light_dir).tolist(),
                "rgb": np.asarray(draw.light_rgb).tolist(),
                "ambient_scale": float(draw.ambient_scale),
                "sky_turns": int(draw.sky_turns),
            },
            "cameras": {k: cam_pose(k) for k in CAM_KEYS},
            "parts": parts,
            "goals": [
                {"part": g.part, "seat": g.seat, "pose": g.pose, "on": g.on}
                for g in draw.task.goals
            ],
        }
        (out_dir / "meta" / f"scene_{i:05d}.json").write_text(json.dumps(meta, indent=1))
        recs.append({"scene": i, "task_id": task_id, "room": draw.room, "n_parts": len(parts)})
        if i % 10 == 0:
            print(f"[reallook] scene {i}/{n_scenes} room={draw.room} task={task_id}", flush=True)

    report = {
        "scenes": len(recs),
        "frames": len(recs) * 4,
        "elapsed_s": round(time.time() - t0, 1),
        "seed_start": seed_start,
    }
    (out_dir / "collection_report.json").write_text(json.dumps({"report": report, "scenes_meta": recs}, indent=1))
    print(f"[reallook] DONE {json.dumps(report)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=7000)
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args()

    import os

    from isaacsim import SimulationApp  # noqa: E402

    app = SimulationApp({"headless": True, "width": 640, "height": 360})
    try:
        from sim.rc_cell.rc_isaac_cell import DEFAULT_URDF

        simready_root = Path(os.environ["SIMREADY_HARDWARE_DIR"]) if os.environ.get("SIMREADY_HARDWARE_DIR") else None
        report = generate(
            Path(args.out),
            n_scenes=args.scenes,
            seed_start=args.seed_start,
            task_ids=tuple(args.tasks) if args.tasks else TASK_CYCLE,
            simready_root=simready_root,
            urdf_path=Path(DEFAULT_URDF),
        )
        print("RC_REALLOOK_DONE: " + json.dumps(report), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
