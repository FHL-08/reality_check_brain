"""Closed-loop NVIDIA Isaac Sim 6.2 PhysX environment for the official Reality Check cell (`sim/rc_isaac_cell.py`).

Uses the exact judged competition setup:
  - Real `projectsim/simready-hardware` 3D rooms (`office`, `workshop`, `industrial_bay`)
  - Exact `cell.json` dark-wood table, pedestal (`BASE_Z = +0.187`), cyan `REALITY CHECK` fixture,
    calibrated `left`/`right` Gemini 336 cameras (`54.9°` vFOV), and `157.5°` Gemini 335Lg wrist camera (`61.1°` vFOV)
  - Real SimReady USD fasteners (`bolt_m16x50`, `bolt_m24x70`, `bolt_m30x100`, `nut_m24`, `nut_m30`, `nut_m36`, `washer_m33`)
  - Official Reality Check Schema v3 observation & action interface:
      * `get_rc_obs(episode_id, step)` -> exact schema-v3 dict (`images.{wrist,left,right}`, `goal.{wrist,left,right}`,
        `proprio.{joint_pos,joint_vel,gripper (0=closed..1=open),ee_pos,ee_quat}`, `instruction`, `task_id`)
      * `step_rc_action(action)` -> accepts `joint_delta` (`±0.05 rad/step`, `gripper` `0=closed..1=open`) or `action_chunk`
      * `step_joint_pos(q6, gripper_closed)` -> direct absolute joint target stepping for FLUX 3 Action DROID
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from sim.rc_cell.flux_goal_gen import generate_goal_image_flux3, has_bfl_api_key
from sim.rc_cell.kinematics import UR12eKinematics
from sim.rc_cell.rc_isaac_cell import (
    DEFAULT_URDF,
    RC_HOME_Q,
    apply_rc_goal_pose,
    build_official_rc_isaac_scene,
    load_rc_cell_spec,
)
from sim.rc_cell.robot import UR12eRobotiqController

JOINT_LIMITS = np.array(
    [6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319],
    dtype=np.float64,
)
MAX_JOINT_DELTA = 0.05


@dataclass(frozen=True)
class RCTaskSpec:
    task_id: str
    instruction: str
    placements: dict[str, str]  # item_name -> seat_id (`tray`, `bore_m16`, `bore_m24`, `bore_m30`, `hex_m24`, `hex_m30`, `hex_m36`)
    room_name: str = "office"


OFFICIAL_RC_EVAL_TASKS: tuple[RCTaskSpec, ...] = (
    RCTaskSpec(
        task_id="bolt_to_tray",
        instruction="Pick up the bolt and place it in the tray.",
        placements={"bolt_m30x100_00": "tray"},
        room_name="office",
    ),
    RCTaskSpec(
        task_id="washer_to_tray",
        instruction="Pick up the washer and place it in the tray.",
        placements={"washer_m33_00": "tray"},
        room_name="workshop",
    ),
    RCTaskSpec(
        task_id="bolt_to_fixture",
        instruction="Pick the bolt and insert it into the matching round hole on the fixture.",
        placements={"bolt_m16x50_00": "bore_m16"},
        room_name="industrial_bay",
    ),
    RCTaskSpec(
        task_id="nut_to_fixture",
        instruction="Pick the hex nut and seat it in the matching hexagonal pocket on the fixture.",
        placements={"nut_m30_00": "hex_m30"},
        room_name="office",
    ),
    RCTaskSpec(
        task_id="bolt_and_nut_to_fixture",
        instruction="Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
        placements={"bolt_m16x50_00": "bore_m16", "nut_m30_00": "hex_m30"},
        room_name="office",
    ),
)

OFFICIAL_RC_TASK_BY_ID: dict[str, RCTaskSpec] = {t.task_id: t for t in OFFICIAL_RC_EVAL_TASKS}


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rot_to_quat_wxyz(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    return [float(qw), float(qx), float(qy), float(qz)]


class OfficialRCIsaacEnv:
    """Closed-loop Isaac Sim 6.2 PhysX environment matching the exact Reality Check competition cell."""

    def __init__(
        self,
        *,
        room_name: str = "office",
        seed: int = 42,
        dr_scale: float = 0.0,
        control_hz: float = 20.0,
        enable_hero: bool = True,
    ) -> None:
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.api.robots import Robot
        from isaacsim.sensors.camera import Camera

        self.room_name = room_name
        self.seed = int(seed)
        self.dr_scale = float(dr_scale)
        self.control_hz = float(control_hz)
        self.physics_dt = 1.0 / 240.0
        self.substeps = max(1, int(round((1.0 / self.control_hz) / self.physics_dt)))

        self.world = World(stage_units_in_meters=1.0, physics_dt=self.physics_dt, rendering_dt=1.0 / 30.0)
        self.stage = omni.usd.get_context().get_stage()
        self.scene = build_official_rc_isaac_scene(
            self.stage,
            urdf_path=DEFAULT_URDF,
            room_name=room_name,
            seed=seed,
            dr_scale=dr_scale,
            include_toolbox=True,
        )
        self.art = self.world.scene.add(Robot(prim_path=self.scene["robot_path"], name="ur12e_robot"))
        self.cameras: dict[str, Any] = {}
        for k, cpath in self.scene["cameras"].items():
            if k == "hero" and not enable_hero:
                continue
            res = (960, 540) if k == "hero" else (640, 360)
            self.cameras[k] = Camera(prim_path=cpath, resolution=res)

        self.world.reset()
        for cam in self.cameras.values():
            cam.initialize()

        # Warm up Replicator/Hydra render products until all cameras return valid RGBA buffers
        for _ in range(30):
            self.world.step(render=True)
            ready = True
            for cam in self.cameras.values():
                buf = cam.get_rgba()
                if buf is None or getattr(buf, "size", 0) == 0 or buf.ndim != 3:
                    ready = False
            if ready:
                break

        from isaacsim.core.prims import SingleRigidPrim

        self._item_rps: dict[str, Any] = {}
        for name, ppath in self.scene["items"].items():
            if name in ("fixture_plate", "toolbox_yellow"):
                continue
            prim = self.stage.GetPrimAtPath(ppath)
            if prim and prim.IsValid():
                rp = SingleRigidPrim(prim_path=ppath)
                rp.initialize()
                self._item_rps[name] = rp

        self.ctrl = UR12eRobotiqController(self.art, self.scene["robot_cfg"])
        self.kin = UR12eKinematics(tcp_offset_z=0.1314, base_pos=[0.0, 0.0, 0.0])
        self._cmd_q = RC_HOME_Q.copy()
        self._cmd_grip_open = 1.0
        self._task: RCTaskSpec = OFFICIAL_RC_EVAL_TASKS[0]
        self._goal_rgbs: dict[str, np.ndarray] = {}
        self._initial_xforms = self._capture_xforms()

    def _capture_xforms(self) -> dict[str, tuple[list[float], list[float]]]:
        out: dict[str, tuple[list[float], list[float]]] = {}
        if getattr(self, "_item_rps", None):
            for name, rp in self._item_rps.items():
                pos, qwxyz = rp.get_world_pose()
                out[name] = ([float(v) for v in pos], [float(v) for v in qwxyz])
            return out
        from pxr import Usd, UsdGeom

        for name, ppath in self.scene["items"].items():
            if name in ("fixture_plate", "toolbox_yellow"):
                continue
            prim = self.stage.GetPrimAtPath(ppath)
            if not prim or not prim.IsValid():
                continue
            mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = mat.ExtractTranslation()
            q = mat.ExtractRotationQuat()
            im = q.GetImaginary()
            out[name] = ([float(t[0]), float(t[1]), float(t[2])], [float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])])
        return out

    def _restore_xforms(self, snap: dict[str, tuple[list[float], list[float]]]) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        for name, (pos, quat) in snap.items():
            if name in self._item_rps:
                rp = self._item_rps[name]
                rp.set_world_pose(position=np.asarray(pos, dtype=np.float64), orientation=np.asarray(quat, dtype=np.float64))
                rp.set_linear_velocity(np.zeros(3, dtype=np.float64))
                rp.set_angular_velocity(np.zeros(3, dtype=np.float64))
            ppath = self.scene["items"].get(name)
            if not ppath:
                continue
            prim = self.stage.GetPrimAtPath(ppath)
            if not prim or not prim.IsValid():
                continue
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            xf.AddOrientOp().Set(Gf.Quatf(*quat))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = UsdPhysics.RigidBodyAPI(prim)
                rb.GetVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                rb.GetAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    def _grab_rgb(self, key: str) -> np.ndarray:
        rgba = self.cameras[key].get_rgba()
        tries = 0
        while (rgba is None or getattr(rgba, "size", 0) == 0 or rgba.ndim != 3) and tries < 25:
            self.world.step(render=True)
            rgba = self.cameras[key].get_rgba()
            tries += 1
        if rgba is None or getattr(rgba, "size", 0) == 0 or rgba.ndim != 3:
            raise RuntimeError(f"Camera '{key}' failed to return RGBA frame after {tries} warmup steps")
        return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)

    def reset(self, task: RCTaskSpec | None = None, *, use_flux3_goal: bool = False) -> dict[str, Any]:
        self._task = task or OFFICIAL_RC_EVAL_TASKS[0]
        self._cmd_q = RC_HOME_Q.copy()
        self._cmd_grip_open = 1.0
        self.ctrl.reset_to_home(gripper_closed_frac=0.0)
        self._restore_xforms(self._initial_xforms)
        for _ in range(8):
            self.world.step(render=False)
        for _ in range(3):
            self.world.step(render=True)

        # Capture 3 finished-scene goal views with parts cleanly seated (step PhysX/Fabric so RTX syncs!)
        saved = self._capture_xforms()
        apply_rc_goal_pose(self.stage, self.scene, self._task.placements)
        # Also push goal poses directly to SingleRigidPrim handles for Fabric Scene Delegate parity
        from pxr import Usd, UsdGeom

        for item_name in self._task.placements:
            rp = self._item_rps.get(item_name)
            ppath = self.scene["items"].get(item_name)
            if rp is not None and ppath:
                prim = self.stage.GetPrimAtPath(ppath)
                mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                t = mat.ExtractTranslation()
                q = mat.ExtractRotationQuat()
                im = q.GetImaginary()
                rp.set_world_pose(
                    position=np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float64),
                    orientation=np.array([float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])], dtype=np.float64),
                )
                rp.set_linear_velocity(np.zeros(3, dtype=np.float64))
                rp.set_angular_velocity(np.zeros(3, dtype=np.float64))
        for _ in range(5):
            self.world.step(render=True)
            for k in ("left", "right", "wrist"):
                _ = self.cameras[k].get_rgba()
        self._goal_rgbs = {k: self._grab_rgb(k) for k in ("left", "right", "wrist")}

        # Restore initial part poses & flush render pipeline
        self._restore_xforms(saved)
        self.ctrl.reset_to_home(gripper_closed_frac=0.0)
        for _ in range(4):
            self.world.step(render=False)
        for _ in range(5):
            self.world.step(render=True)
            for k in ("left", "right", "wrist"):
                _ = self.cameras[k].get_rgba()

        # Optional FLUX 3 Image API photorealistic goal synthesis when explicitly requested
        if use_flux3_goal and has_bfl_api_key():
            cur_right = self._grab_rgb("right")
            cur_left = self._grab_rgb("left")
            self._goal_rgbs["right"] = generate_goal_image_flux3(
                cur_right, self._task.instruction, extra_reference_rgbs=[cur_left]
            )
        return self.get_obs()

    def step_rc_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute an official Schema v3 `joint_delta` or `action_chunk` (1-16 steps) and return obs."""
        steps = action["actions"] if action.get("type") == "action_chunk" else [action]
        obs = self.get_obs()
        for item in steps[:16]:
            obs = self.step_joint_delta(item["values"], float(item["gripper"]))
        return obs

    def get_obs(self) -> dict[str, Any]:
        st = self.ctrl.get_state()
        q = np.asarray(st["joint_pos"], dtype=np.float64)
        qd = np.asarray(st["joint_vel"], dtype=np.float64)
        grip_closed = float(np.clip(st["gripper_closed"], 0.0, 1.0))
        grip_open = float(np.clip(1.0 - grip_closed, 0.0, 1.0))
        ee_pos, ee_R = self.kin.fk_pose(q)
        return {
            "left_rgb": self._grab_rgb("left"),
            "right_rgb": self._grab_rgb("right"),
            "wrist_rgb": self._grab_rgb("wrist"),
            "goal_left_rgb": self._goal_rgbs.get("left"),
            "goal_right_rgb": self._goal_rgbs.get("right"),
            "goal_wrist_rgb": self._goal_rgbs.get("wrist"),
            "joint_pos": q.astype(np.float32),
            "joint_vel": qd.astype(np.float32),
            "gripper_open": grip_open,
            "gripper_closed": grip_closed,
            "ee_pos": ee_pos.astype(np.float32),
            "ee_quat_wxyz": np.asarray(_rot_to_quat_wxyz(ee_R), dtype=np.float32),
            "task_id": self._task.task_id,
            "instruction": self._task.instruction,
            "item_poses": {k: v[0] for k, v in self._capture_xforms().items()},
        }

    def get_rc_schema_v3_obs(self, episode_id: str, step: int) -> dict[str, Any]:
        obs = self.get_obs()
        return {
            "schema_version": 3,
            "episode_id": str(episode_id),
            "step": int(step),
            "task_id": obs["task_id"],
            "instruction": obs["instruction"],
            "images": {k: _encode_jpeg_b64(obs[f"{k}_rgb"]) for k in ("wrist", "left", "right")},
            "goal": {k: _encode_jpeg_b64(obs[f"goal_{k}_rgb"]) for k in ("wrist", "left", "right")},
            "proprio": {
                "joint_pos": obs["joint_pos"].tolist(),
                "joint_vel": obs["joint_vel"].tolist(),
                "gripper": float(obs["gripper_open"]),
                "ee_pos": obs["ee_pos"].tolist(),
                "ee_quat": obs["ee_quat_wxyz"].tolist(),
            },
        }

    def step_joint_delta(self, delta6: Any, gripper_open: float) -> dict[str, Any]:
        d = np.clip(np.asarray(delta6, dtype=np.float64).reshape(6), -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        self._cmd_q = np.clip(self._cmd_q + d, -JOINT_LIMITS, JOINT_LIMITS)
        self._cmd_grip_open = float(np.clip(float(gripper_open), 0.0, 1.0))
        self.ctrl.set_targets(self._cmd_q.astype(np.float32), 1.0 - self._cmd_grip_open)
        for s in range(self.substeps):
            self.world.step(render=(s == self.substeps - 1))
        return self.get_obs()

    def step_joint_pos(self, q6: Any, gripper_closed: float) -> dict[str, Any]:
        q_target = np.clip(np.asarray(q6, dtype=np.float64).reshape(6), -JOINT_LIMITS, JOINT_LIMITS)
        self._cmd_q = q_target
        self._cmd_grip_open = float(np.clip(1.0 - float(gripper_closed), 0.0, 1.0))
        self.ctrl.set_targets(self._cmd_q.astype(np.float32), float(np.clip(gripper_closed, 0.0, 1.0)))
        for s in range(self.substeps):
            self.world.step(render=(s == self.substeps - 1))
        return self.get_obs()

    def evaluate_success(self) -> dict[str, Any]:
        poses = {k: np.asarray(v[0], dtype=np.float64) for k, v in self._capture_xforms().items()}
        seats = self.scene["seats"]
        goal_hits: dict[str, bool] = {}
        dists_m: dict[str, float] = {}
        for item_name, seat_id in self._task.placements.items():
            if item_name not in poses or seat_id not in seats:
                goal_hits[item_name] = False
                dists_m[item_name] = 9.9
                continue
            p = poses[item_name]
            seat = seats[seat_id]
            sx, sy, floor_z = seat["xyz"]
            top_z = float(seat["top_z"])
            d_xy = float(math.hypot(p[0] - sx, p[1] - sy))
            dists_m[item_name] = round(d_xy, 4)
            if seat["kind"] == "tray":
                z_ok = (floor_z - 0.008) <= float(p[2]) <= (top_z + 0.045)
                tol = 0.095
            else:
                # Part must be physically seated in/on the bore or hex pocket (NOT held in mid-air!)
                z_ok = (floor_z - 0.010) <= float(p[2]) <= (top_z + 0.032)
                tol = 0.025
            goal_hits[item_name] = bool(d_xy <= tol and z_ok)
        released = self._cmd_grip_open > 0.5
        return {
            "success": bool(released and goal_hits and all(goal_hits.values())),
            "goal_hits": goal_hits,
            "dists_m": dists_m,
        }
