"""Official Reality Check Cell runner for NVIDIA Isaac Sim 6.2 PhysX using the full `reality_check_learn` environment (`sim/rc_cell/`).

Features:
- Real `projectsim/simready-hardware` 3D rooms (`office`, `workshop`, `industrial_bay`) + HDRI
- Real SimReady USD fasteners (`bolt_m30x100`, `bolt_m24x70`, `bolt_m16x50`, `nut_m36`, `nut_m30`,
  `nut_m24`, `washer_m33`, `washer_m16`) with native PhysX collision variants + `toolbox_yellow`
- Official OmniPBR cyan `REALITY CHECK` fixture with exact chamfered bore & hex-pocket colliders
- Calibrated 640x360 `left`, `right`, `wrist` cameras + 960x540 `hero` view
- Exact 3-view finished-scene goal rendering (+ optional FLUX 3 Image API goal synthesis)
- Runs `submission/policy/reality_check_policy.py` via exact Schema v3 `act(obs)` contract!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="bolt_to_tray", help="Single task_id or comma-separated list of task_ids")
    parser.add_argument("--room", default=None, help="SimReady 3D room: office | workshop | industrial_bay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=160, help="20 Hz control steps per task (0 = smoke render only)")
    parser.add_argument("--use-flux3-goal", action="store_true", help="Use FLUX 3 Image API when BFL_API_KEY is set")
    parser.add_argument("--out", type=Path, default=Path("/tmp/official_isaac"))
    args = parser.parse_args()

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

    failed = False
    try:
        from sim.rc_cell.rc_isaac_env import OFFICIAL_RC_EVAL_TASKS, OFFICIAL_RC_TASK_BY_ID, OfficialRCIsaacEnv

        task_ids = [t.strip() for t in str(args.task).split(",") if t.strip()]
        task_specs = [OFFICIAL_RC_TASK_BY_ID.get(tid, OFFICIAL_RC_EVAL_TASKS[0]) for tid in task_ids]
        room_name = args.room or task_specs[0].room_name

        args.out.mkdir(parents=True, exist_ok=True)
        env = OfficialRCIsaacEnv(
            room_name=room_name,
            seed=args.seed,
            dr_scale=0.0,
            control_hz=20.0,
            enable_hero=True,
        )

        pol = None
        if args.steps > 0:
            sys.path.insert(0, "/workspace/submission")
            sys.path.insert(0, "/workspace/rc_sdk_pkg")
            os.environ["RC_WEIGHTS_DIR"] = "/workspace/baked_models"
            from policy.reality_check_policy import RealityCheckPolicy

            pol = RealityCheckPolicy()
            pol.load()

        multi = len(task_specs) > 1
        task_reports: list[dict] = []
        for task_spec in task_specs:
            prefix = f"{task_spec.task_id}_" if multi else ""
            obs_raw = env.reset(task_spec, use_flux3_goal=args.use_flux3_goal)
            ep_id = f"{task_spec.task_id}_s{args.seed}"
            obs_v3 = env.get_rc_schema_v3_obs(ep_id, 0)

            for view in ("wrist", "left", "right"):
                Image.fromarray(obs_raw[f"{view}_rgb"]).save(args.out / f"{prefix}init_{view}.png")
                Image.fromarray(obs_raw[f"goal_{view}_rgb"]).save(args.out / f"{prefix}goal_{view}.png")
            Image.fromarray(env._grab_rgb("hero")).save(args.out / f"{prefix}init_hero.png")

            step_i = 0
            if pol is not None:
                max_steps = args.steps if len(task_spec.placements) == 1 else max(args.steps, 340)
                while step_i < max_steps:
                    action = pol.act(obs_v3)
                    n_sub = len(action["actions"]) if action.get("type") == "action_chunk" else 1
                    obs_raw = env.step_rc_action(action)
                    step_i += n_sub
                    obs_v3 = env.get_rc_schema_v3_obs(ep_id, step_i)
                    if step_i % 20 == 0:
                        ev = env.evaluate_success()
                        print(
                            f"[OFFICIAL_TRACE] room={room_name} task={task_spec.task_id} step={step_i} "
                            f"ee={[round(x, 3) for x in obs_v3['proprio']['ee_pos']]} g={obs_v3['proprio']['gripper']:.2f} "
                            f"hits={ev['goal_hits']} dists_m={ev['dists_m']}",
                            flush=True,
                        )
                        if ev["success"]:
                            break

                for view in ("wrist", "left", "right"):
                    Image.fromarray(obs_raw[f"{view}_rgb"]).save(args.out / f"{prefix}end_{view}.png")
                Image.fromarray(env._grab_rgb("hero")).save(args.out / f"{prefix}end_hero.png")

            ev_final = env.evaluate_success()
            item_z = {k: round(float(v[2]), 4) for k, v in obs_raw["item_poses"].items() if k in task_spec.placements}
            task_reports.append({
                "task_id": task_spec.task_id,
                "instruction": task_spec.instruction,
                "steps_executed": int(step_i),
                "target_z_m": item_z,
                "eval": {
                    "success": bool(ev_final["success"]),
                    "goal_hits": {k: bool(v) for k, v in ev_final["goal_hits"].items()},
                    "dists_m": {k: float(v) for k, v in ev_final["dists_m"].items()},
                },
            })

        report = {
            "environment": "reality_check_learn_rc_isaac_env",
            "physics_engine": "isaac_sim_physx_6.2",
            "zero_cheat_physics": True,
            "room": room_name,
            "simready_items": list(env.scene.get("simready_items", [])),
            "seed": args.seed,
            "results": task_reports,
            "all_passed": all(r["eval"]["success"] for r in task_reports),
        }
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"OFFICIAL_EVAL_OK {json.dumps(report)}", flush=True)
    except BaseException:
        failed = True
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        sim_app.close()
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
