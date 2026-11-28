"""Instant-boot (<2s) Localhost 3D Physics Studio for the UR12e + Robotiq 2F-140 Tabletop Cell.

Runs real-time 240 Hz rigid-body physics locally via PyBullet (loading the exact UR12e +
Robotiq Wrist Camera + 2F-140 URDF and all 56 generated fastener/poker/ArUco assets) and
streams 60 Hz world poses over WebSocket to a native 60 FPS Three.js PBR WebGL frontend
(`local_studio.html`) with:
- Main 3D Third-Person interactive viewport (touchpad 2-finger orbit, pinch zoom, pan, WASD)
- Vertically stacked live Overhead Boom Camera and Robotiq Wrist Camera views
- Interactive UR12e 6-DoF joint control, 2F-140 gripper control, pose presets, and re-scatter

Usage:
  uv run --with pybullet --with fastapi --with uvicorn --with websockets \
      python -m sim.dashboard.local_studio --port 8030
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as p
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from sim.config import ASSETS_DIR, DEFAULT_SCENE_CFG, GENERATED_DIR, ROBOT_DIR, SceneConfig

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "local_studio.html"
VENDOR_DIR = HERE / "vendor"


class CachedStaticFiles(StaticFiles):
    """StaticFiles with HTTP Cache-Control headers for instant repeat page loads."""

    def __init__(self, *args: Any, cache_control: str = "public, max-age=86400", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cache_control = cache_control

    async def get_response(self, path: str, scope: Any) -> Any:
        resp = await super().get_response(path, scope)
        if resp.status_code == 200:
            resp.headers["Cache-Control"] = self._cache_control
        return resp

ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Official PickNikRobotics robotiq_2f_140.xacro mimic multipliers relative to `finger_joint` (0=140mm open, 0.70=closed)
ROBOTIQ_2F140_MIMIC: dict[str, float] = {
    "finger_joint": 1.0,
    "right_outer_knuckle_joint": -1.0,
    "left_inner_knuckle_joint": -1.0,
    "right_inner_knuckle_joint": -1.0,
    "left_inner_finger_joint": 1.0,
    "right_inner_finger_joint": 1.0,
}


def _parse_floats(s: str | None, default: list[float]) -> list[float]:
    if not s:
        return list(default)
    return [float(x) for x in s.strip().split()]


def _to_asset_url(abs_or_rel_path: str) -> str:
    path = Path(abs_or_rel_path).resolve()
    try:
        rel = path.relative_to(ASSETS_DIR.resolve())
        return "/assets/" + rel.as_posix()
    except ValueError:
        return "/assets/" + path.name


def parse_urdf_visuals(urdf_path: Path) -> list[dict[str, Any]]:
    """Extract every `<visual>` geometry + local origin + color from the compiled URDF."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    named_colors: dict[str, list[float]] = {}
    for mat in root.findall("material"):
        name = mat.attrib.get("name")
        col = mat.find("color")
        if name and col is not None and "rgba" in col.attrib:
            named_colors[name] = _parse_floats(col.attrib["rgba"], [0.3, 0.3, 0.3, 1.0])

    visuals: list[dict[str, Any]] = []
    for link in root.findall("link"):
        link_name = link.attrib["name"]
        for vis in link.findall("visual"):
            origin = vis.find("origin")
            xyz = _parse_floats(origin.attrib.get("xyz") if origin is not None else None, [0.0, 0.0, 0.0])
            rpy = _parse_floats(origin.attrib.get("rpy") if origin is not None else None, [0.0, 0.0, 0.0])
            geom = vis.find("geometry")
            if geom is None:
                continue

            rgba = None
            mat = vis.find("material")
            if mat is not None:
                col = mat.find("color")
                if col is not None and "rgba" in col.attrib:
                    rgba = _parse_floats(col.attrib["rgba"], [0.25, 0.25, 0.28, 1.0])
                elif mat.attrib.get("name") in named_colors:
                    rgba = named_colors[mat.attrib["name"]]

            entry: dict[str, Any] = {
                "link": link_name,
                "xyz": xyz,
                "rpy": rpy,
                "rgba": rgba,
            }
            mesh = geom.find("mesh")
            box = geom.find("box")
            cyl = geom.find("cylinder")
            if mesh is not None:
                fname = mesh.attrib["filename"]
                entry["geom"] = "mesh"
                entry["url"] = _to_asset_url(fname)
                entry["ext"] = Path(fname).suffix.lower()
                entry["scale"] = _parse_floats(mesh.attrib.get("scale"), [1.0, 1.0, 1.0])
                visuals.append(entry)
            elif box is not None:
                entry["geom"] = "box"
                entry["size"] = _parse_floats(box.attrib.get("size"), [0.02, 0.02, 0.02])
                visuals.append(entry)
            elif cyl is not None:
                entry["geom"] = "cylinder"
                entry["radius"] = float(cyl.attrib.get("radius", "0.01"))
                entry["length"] = float(cyl.attrib.get("length", "0.05"))
                visuals.append(entry)
    return visuals


@dataclass
class SimBodyMeta:
    body_id: int
    name: str
    kind: str
    mesh_url: str
    material_key: str
    texture_url: str | None
    radius_m: float
    height_m: float
    z_offset: float  # visual mesh Z shift relative to Bullet CoM


class LocalPhysicsTwin:
    """240 Hz PyBullet rigid-body physics twin matching `sim/env/tabletop_env.py`."""

    def __init__(self, cfg: SceneConfig = DEFAULT_SCENE_CFG) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(0)
        self.sim_lock = threading.RLock()
        self.paused = False
        self.step_count = 0
        self.last_step_ms = 2.0

        self.urdf_path = ROBOT_DIR / "ur12e_2f140_wristcam.urdf"
        if not self.urdf_path.exists():
            from sim.assets.robot_assembler import assemble_ur12e_urdf
            self.urdf_path = assemble_ur12e_urdf(ROBOT_DIR)

        self.fastener_manifest = json.loads((GENERATED_DIR / "fasteners" / "manifest.json").read_text())
        self.poker_manifest = json.loads((GENERATED_DIR / "poker" / "manifest.json").read_text())
        self.urdf_visuals = parse_urdf_visuals(self.urdf_path)

        # Boot headless PyBullet physics server (<50 ms)
        self.cid = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=80,
            numSubSteps=1,
            contactBreakingThreshold=0.0005,
            enableConeFriction=1,
            physicsClientId=self.cid,
        )

        self._build_static_colliders()
        self._load_robot()
        self.bodies: list[SimBodyMeta] = []
        self._spawn_interactive_bodies()

        self.arm_targets = np.array(cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0
        self.reset(seed=0)

    def _build_static_colliders(self) -> None:
        t = self.cfg.table
        # Concrete floor
        fl_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[5.0, 5.0, 0.05], physicsClientId=self.cid)
        p.createMultiBody(0, fl_col, basePosition=[0.0, 0.0, -t.height - 0.05], physicsClientId=self.cid)

        # Workbench top (top surface at Z = 0.0)
        wb_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[t.size_x * 0.5, t.size_y * 0.5, t.thickness * 0.5], physicsClientId=self.cid
        )
        wb_id = p.createMultiBody(0, wb_col, basePosition=[0.0, 0.0, -t.thickness * 0.5], physicsClientId=self.cid)
        p.changeDynamics(wb_id, -1, lateralFriction=self.cfg.physics.table_static_friction, restitution=0.02, physicsClientId=self.cid)

        # Green Texas Hold'em felt mat (top surface at Z = mat_thickness = 0.0025)
        mat_col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[t.mat_size_x * 0.5, t.mat_size_y * 0.5, t.mat_thickness * 0.5],
            physicsClientId=self.cid,
        )
        mat_id = p.createMultiBody(0, mat_col, basePosition=[0.0, 0.0, t.mat_thickness * 0.5], physicsClientId=self.cid)
        p.changeDynamics(mat_id, -1, lateralFriction=self.cfg.physics.mat_static_friction, restitution=0.01, physicsClientId=self.cid)

        # Robot pedestal
        ped_col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=t.pedestal_radius, height=t.height, physicsClientId=self.cid
        )
        p.createMultiBody(
            0,
            ped_col,
            basePosition=[t.pedestal_pos[0], t.pedestal_pos[1], -t.height * 0.5 - 0.005],
            physicsClientId=self.cid,
        )

    def _load_robot(self) -> None:
        self.robot_id = p.loadURDF(
            str(self.urdf_path),
            basePosition=list(self.cfg.robot.base_pos),
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=True,
            physicsClientId=self.cid,
        )
        self.link_name_to_idx: dict[str, int] = {"base_link": -1}
        self.arm_joint_indices: list[int] = []
        self.gripper_joint_signs: list[tuple[int, float]] = []
        arm_map: dict[str, int] = {}

        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.cid)
        for j in range(num_joints):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            jname = info[1].decode("utf-8")
            jtype = info[2]
            lname = info[12].decode("utf-8")
            self.link_name_to_idx[lname] = j

            if "finger_pad" in lname:
                p.changeDynamics(
                    self.robot_id,
                    j,
                    lateralFriction=self.cfg.physics.gripper_pad_static_friction,
                    spinningFriction=0.08,
                    rollingFriction=0.02,
                    physicsClientId=self.cid,
                )

            if jtype == p.JOINT_REVOLUTE:
                if jname in ARM_JOINT_NAMES:
                    arm_map[jname] = j
                elif jname in ROBOTIQ_2F140_MIMIC:
                    self.gripper_joint_signs.append((j, ROBOTIQ_2F140_MIMIC[jname]))

        self.arm_joint_indices = [arm_map[n] for n in ARM_JOINT_NAMES if n in arm_map]
        self.wrist_cam_link_idx = self.link_name_to_idx.get(
            "wrist_camera_optical_frame",
            self.link_name_to_idx.get("tool0", -1),
        )
        # Only track links that actually have visual geometry
        vis_links = {v["link"] for v in self.urdf_visuals}
        self.tracked_links = [
            (lname, self.link_name_to_idx[lname])
            for lname in sorted(vis_links)
            if lname in self.link_name_to_idx
        ]

    def _spawn_box_body(
        self,
        name: str,
        kind: str,
        mesh_url: str,
        material_key: str,
        texture_url: str | None,
        half_extents: tuple[float, float, float],
        mass: float,
        radius_m: float,
        height_m: float,
        z_offset: float = 0.0,
        friction: float = 0.45,
    ) -> None:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(half_extents), physicsClientId=self.cid)
        bid = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=col,
            basePosition=[0.0, 0.0, 0.5],
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            bid, -1,
            lateralFriction=friction,
            spinningFriction=0.015,
            rollingFriction=0.008,
            restitution=0.03,
            linearDamping=0.08,
            angularDamping=0.12,
            physicsClientId=self.cid,
        )
        self.bodies.append(
            SimBodyMeta(bid, name, kind, mesh_url, material_key, texture_url, radius_m, height_m, z_offset)
        )

    def _spawn_cyl_body(
        self,
        name: str,
        kind: str,
        mesh_url: str,
        material_key: str,
        texture_url: str | None,
        radius: float,
        height: float,
        mass: float,
        radius_m: float,
        z_offset: float = 0.0,
        friction: float = 0.45,
    ) -> None:
        col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=self.cid
        )
        bid = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=col,
            basePosition=[0.0, 0.0, 0.5],
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            bid, -1,
            lateralFriction=friction,
            spinningFriction=0.015,
            rollingFriction=0.012,
            restitution=0.04,
            linearDamping=0.08,
            angularDamping=0.12,
            physicsClientId=self.cid,
        )
        self.bodies.append(
            SimBodyMeta(bid, name, kind, mesh_url, material_key, texture_url, radius_m, height, z_offset)
        )

    def _spawn_interactive_bodies(self) -> None:
        f_by_name = {f["name"]: f for f in self.fastener_manifest}

        # 1. Competition Fastener Fixture Plate (180 x 110 x 18 mm: recessed tray + 3 holes + 3 hex pockets)
        # Uses exact concave OBJ collision (baseMass=0 -> bolted to mat at randomized 6D pose each run)
        # so bolts, washers, and hex nuts physically seat inside the tray, cylindrical bores, and hex pockets!
        fix = f_by_name["fixture_plate"]
        fix_url = _to_asset_url(fix["mesh_path"])
        fix_col = p.createCollisionShape(
            p.GEOM_MESH,
            fileName=str(fix["mesh_path"]),
            collisionFramePosition=[0.0, 0.0, -0.009],
            flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
            physicsClientId=self.cid,
        )
        fix_bid = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=fix_col,
            basePosition=[0.0, 0.0, 0.5],
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            fix_bid, -1,
            lateralFriction=0.55,
            spinningFriction=0.02,
            rollingFriction=0.01,
            restitution=0.02,
            physicsClientId=self.cid,
        )
        self.bodies.append(
            SimBodyMeta(fix_bid, "fixture_plate", "fixture", fix_url, "aluminum", None, 0.106, 0.018, -0.009)
        )

        # 2. Loose competition fasteners (bolts, nuts, washers)
        # Bolts use exact 2-part compound collision (narrow threaded shank + wider hex head) with
        # tight Bullet collisionMargin (0.5 mm) so shanks drop smoothly into the concave M6/M8/M10
        # fixture bores without Bullet's default 4 mm margin causing lateral bounce.
        # Hex nuts use tight-margin cylinders matching the hex inradius so they drop cleanly into
        # the concave recessed hex pockets when C6-aligned without mesh-vs-trimesh pop-out.
        bolt_compound_specs = {
            # (capsule_r, capsule_len, shank_x, head_r, head_h, head_x, z_off)
            # Hemispherical capsule tip models a real chamfered bolt lead-in so shanks self-center
            # cleanly into concave M6/M8/M10 fixture bores without catching on the sharp 90° rim!
            "bolt_m6":  (0.0018, 0.018,  0.0025, 0.0052, 0.0040, -0.0110, -0.00575),
            "bolt_m8":  (0.0024, 0.021,  0.0030, 0.0067, 0.0053, -0.0130, -0.00750),
            "bolt_m10": (0.0032, 0.024,  0.0035, 0.0085, 0.0064, -0.0150, -0.00980),
        }
        nut_specs = {
            # (col_r_inside_hex_pocket, height_m)
            "nut_m6":  (0.0046, 0.0052),
            "nut_m8":  (0.0060, 0.0068),
            "nut_m10": (0.0078, 0.0084),
        }
        q_cyl_x = p.getQuaternionFromEuler([0.0, math.pi * 0.5, 0.0])
        fastener_set = [
            ("bolt_m6", "steel_zinc", 2),
            ("bolt_m8", "steel_dark", 2),
            ("bolt_m10", "steel_zinc", 2),
            ("nut_m6", "steel_zinc", 2),
            ("nut_m8", "brass", 2),
            ("nut_m10", "steel_dark", 2),
            ("washer_m6", "steel_zinc", 2),
            ("washer_m8", "steel_zinc", 2),
            ("washer_m10", "brass", 2),
        ]
        for fname, mat_key, count in fastener_set:
            spec = f_by_name[fname]
            url = _to_asset_url(spec["mesh_path"])
            for i in range(count):
                if fname in bolt_compound_specs:
                    sr, sl, sx, hr, hh, hx, z_off = bolt_compound_specs[fname]
                    # Chamfered capsule shank (inserts cleanly into concave M6/M8/M10 bores) +
                    # flat-faced hex head box (prevents unrealistic rolling on the tabletop!)
                    hf = hr * 0.866  # across-flats half-width
                    col = p.createCollisionShapeArray(
                        shapeTypes=[p.GEOM_CAPSULE, p.GEOM_BOX],
                        radii=[sr, 0.0],
                        lengths=[sl, 0.0],
                        halfExtents=[[0.0, 0.0, 0.0], [hh * 0.5, hf, hf]],
                        collisionFramePositions=[[sx, 0.0, 0.0], [hx, 0.0, 0.0]],
                        collisionFrameOrientations=[q_cyl_x, [0.0, 0.0, 0.0, 1.0]],
                        physicsClientId=self.cid,
                    )
                    bid = p.createMultiBody(
                        baseMass=float(spec["mass_kg"]),
                        baseCollisionShapeIndex=col,
                        basePosition=[0.0, 0.0, 0.5],
                        physicsClientId=self.cid,
                    )
                    p.changeDynamics(
                        bid, -1,
                        lateralFriction=self.cfg.physics.fastener_static_friction,
                        spinningFriction=0.015,
                        rollingFriction=0.012,
                        restitution=0.02,
                        linearDamping=0.10,
                        angularDamping=0.16,
                        collisionMargin=0.0005,
                        physicsClientId=self.cid,
                    )
                    self.bodies.append(
                        SimBodyMeta(
                            bid, f"{fname}_{i}", spec["kind"], url, mat_key, None,
                            float(spec["radius_m"]), hr * 2.0, z_off,
                        )
                    )
                elif fname in nut_specs:
                    r_col, h_nut = nut_specs[fname]
                    col = p.createCollisionShape(
                        p.GEOM_CYLINDER,
                        radius=r_col,
                        height=h_nut,
                        physicsClientId=self.cid,
                    )
                    bid = p.createMultiBody(
                        baseMass=float(spec["mass_kg"]),
                        baseCollisionShapeIndex=col,
                        basePosition=[0.0, 0.0, 0.5],
                        physicsClientId=self.cid,
                    )
                    p.changeDynamics(
                        bid, -1,
                        lateralFriction=self.cfg.physics.fastener_static_friction,
                        spinningFriction=0.015,
                        rollingFriction=0.012,
                        restitution=0.02,
                        linearDamping=0.10,
                        angularDamping=0.16,
                        collisionMargin=0.0005,
                        physicsClientId=self.cid,
                    )
                    self.bodies.append(
                        SimBodyMeta(
                            bid, f"{fname}_{i}", spec["kind"], url, mat_key, None,
                            float(spec["radius_m"]), h_nut, -h_nut * 0.5,
                        )
                    )
                else:
                    r = float(spec["radius_m"])
                    h = 0.0025
                    self._spawn_cyl_body(
                        f"{fname}_{i}", spec["kind"], url, mat_key, None,
                        radius=r, height=h, mass=float(spec["mass_kg"]),
                        radius_m=r, z_offset=-h * 0.5,
                        friction=self.cfg.physics.fastener_static_friction,
                    )

        # 3. Playing cards (12 interactive rigid cards)
        card_url = _to_asset_url(self.poker_manifest["card_mesh"])
        card_textures = self.poker_manifest["card_textures"]
        for i in range(self.cfg.num_cards):
            tex_url = _to_asset_url(card_textures[i % len(card_textures)])
            self._spawn_box_body(
                f"card_{i}", "card", card_url, "card", tex_url,
                half_extents=(0.03175, 0.04445, 0.0010), mass=0.003,
                radius_m=0.056, height_m=0.002, z_offset=0.0, friction=0.38,
            )

        # 4. Full card deck
        deck_url = _to_asset_url(self.poker_manifest["deck_mesh"])
        deck_tex = _to_asset_url(self.poker_manifest["deck_texture"])
        self._spawn_box_body(
            "card_deck", "deck", deck_url, "deck", deck_tex,
            half_extents=(0.032, 0.045, 0.009), mass=0.095,
            radius_m=0.058, height_m=0.018, z_offset=0.0, friction=0.45,
        )

        # 5. Four 3D ArUco marker cards (OpenCV DICT_4X4_50)
        aruco_url = _to_asset_url(self.poker_manifest["aruco_mesh"])
        for i, tex_path in enumerate(self.poker_manifest.get("aruco_textures", [])):
            self._spawn_box_body(
                f"aruco_{i}", "aruco", aruco_url, "aruco", _to_asset_url(tex_path),
                half_extents=(0.035, 0.035, 0.0010), mass=0.005,
                radius_m=0.048, height_m=0.002, z_offset=0.0, friction=0.50,
            )

        # 6. Five stacks of casino-spotted poker chips (red, blue, white)
        chip_url = _to_asset_url(self.poker_manifest["chip_mesh"])
        chip_colors = [
            ("chip_red", _to_asset_url(self.poker_manifest["chip_textures"]["chip_red"])),
            ("chip_blue", _to_asset_url(self.poker_manifest["chip_textures"]["chip_blue"])),
            ("chip_white", _to_asset_url(self.poker_manifest["chip_textures"]["chip_white"])),
        ]
        for s_idx in range(self.cfg.num_chip_stacks):
            col_key, tex_url = chip_colors[s_idx % len(chip_colors)]
            for c_idx in range(self.cfg.chips_per_stack):
                self._spawn_cyl_body(
                    f"chip_{s_idx}_{c_idx}", "chip", chip_url, col_key, tex_url,
                    radius=0.0195, height=0.0033, mass=0.0115,
                    radius_m=0.021, z_offset=0.0, friction=0.42,
                )

    def _set_body_pose(self, body_id: int, xyz: tuple[float, float, float], yaw: float) -> None:
        quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        p.resetBasePositionAndOrientation(body_id, list(xyz), quat, physicsClientId=self.cid)
        p.resetBaseVelocity(body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=self.cid)

    def _apply_robot_targets(self, teleport: bool = False) -> None:
        g_rad = self.cfg.robot.gripper_open_rad + float(np.clip(self.gripper_target, 0.0, 1.0)) * (
            self.cfg.robot.gripper_closed_rad - self.cfg.robot.gripper_open_rad
        )
        for k, j_idx in enumerate(self.arm_joint_indices):
            target = float(self.arm_targets[k])
            if teleport:
                p.resetJointState(self.robot_id, j_idx, target, 0.0, physicsClientId=self.cid)
            p.setJointMotorControl2(
                self.robot_id, j_idx, p.POSITION_CONTROL,
                targetPosition=target, force=320.0, maxVelocity=2.6,
                positionGain=0.22, velocityGain=0.85, physicsClientId=self.cid,
            )
        for j_idx, sign in self.gripper_joint_signs:
            target = sign * g_rad
            if teleport:
                p.resetJointState(self.robot_id, j_idx, target, 0.0, physicsClientId=self.cid)
            p.setJointMotorControl2(
                self.robot_id, j_idx, p.POSITION_CONTROL,
                targetPosition=target, force=120.0, maxVelocity=4.0,
                positionGain=0.50, velocityGain=1.0, physicsClientId=self.cid,
            )

    def set_targets(self, arm_joints: list[float] | None = None, gripper_norm: float | None = None) -> None:
        with self.sim_lock:
            if arm_joints is not None and len(arm_joints) == 6:
                self.arm_targets = np.asarray(arm_joints, dtype=np.float64)
            if gripper_norm is not None:
                self.gripper_target = float(np.clip(gripper_norm, 0.0, 1.0))

    def reset(self, seed: int | None = None) -> None:
        with self.sim_lock:
            self._reset_unlocked(seed=seed)

    def _reset_unlocked(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        t = self.cfg.table
        mat_z = t.mat_thickness + 0.001
        hx = t.mat_size_x * 0.5 - 0.055
        hy = t.mat_size_y * 0.5 - 0.065
        placed_xyr: list[tuple[float, float, float]] = []

        def _sample_xy(radius: float, x_lim=(-hx, hx), y_lim=(-hy, hy)):
            for _ in range(80):
                x = float(self.rng.uniform(*x_lim))
                y = float(self.rng.uniform(*y_lim))
                if all(math.hypot(x - px, y - py) >= (radius + pr + 0.008) for px, py, pr in placed_xyr):
                    placed_xyr.append((x, y, radius))
                    return x, y
            return float(self.rng.uniform(*x_lim)), float(self.rng.uniform(*y_lim))

        # 4 corner ArUco markers
        aruco_corners = [
            (-hx + 0.01, -hy + 0.01),
            (-hx + 0.01, hy - 0.01),
            (hx - 0.01, -hy + 0.01),
            (hx - 0.01, hy - 0.01),
        ]
        a_i = 0
        for b in self.bodies:
            if b.kind == "aruco":
                ax, ay = aruco_corners[a_i % 4]
                a_i += 1
                placed_xyr.append((ax, ay, b.radius_m))
                self._set_body_pose(b.body_id, (ax, ay, mat_z + b.height_m * 0.5), float(self.rng.uniform(-0.06, 0.06)))

        # Fixture plate
        for b in self.bodies:
            if b.kind == "fixture":
                fx, fy = _sample_xy(b.radius_m, x_lim=(0.04, hx - 0.04), y_lim=(0.12, hy - 0.04))
                self._set_body_pose(b.body_id, (fx, fy, mat_z + b.height_m * 0.5), float(self.rng.uniform(-0.2, 0.2)))

        # Deck
        for b in self.bodies:
            if b.kind == "deck":
                dx, dy = _sample_xy(b.radius_m, x_lim=(-hx + 0.02, -0.02), y_lim=(0.18, hy - 0.02))
                self._set_body_pose(b.body_id, (dx, dy, mat_z + b.height_m * 0.5), float(self.rng.uniform(-0.25, 0.25)))

        # Chip stacks
        stack_centers: dict[int, tuple[float, float]] = {}
        for b in self.bodies:
            if b.kind == "chip":
                _, s_str, c_str = b.name.split("_")
                s_idx, c_idx = int(s_str), int(c_str)
                if s_idx not in stack_centers:
                    stack_centers[s_idx] = _sample_xy(0.024)
                sx, sy = stack_centers[s_idx]
                jx = float(self.rng.normal(0.0, 0.0008))
                jy = float(self.rng.normal(0.0, 0.0008))
                z = mat_z + b.height_m * 0.5 + c_idx * (b.height_m + 0.0002)
                self._set_body_pose(b.body_id, (sx + jx, sy + jy, z), float(self.rng.uniform(0.0, 6.28)))

        # Playing cards
        for b in self.bodies:
            if b.kind == "card":
                cx, cy = _sample_xy(b.radius_m)
                self._set_body_pose(b.body_id, (cx, cy, mat_z + b.height_m * 0.5), float(self.rng.uniform(-math.pi, math.pi)))

        # Loose fasteners
        for b in self.bodies:
            if b.kind in ("bolt", "nut", "washer"):
                fx, fy = _sample_xy(b.radius_m)
                self._set_body_pose(b.body_id, (fx, fy, mat_z + b.height_m * 0.5 + 0.006), float(self.rng.uniform(-math.pi, math.pi)))

        self.arm_targets = np.array(self.cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0
        self._apply_robot_targets(teleport=True)

        for _ in range(45):
            p.stepSimulation(physicsClientId=self.cid)
        self.step_count = 0

    def step(self) -> None:
        t0 = time.perf_counter()
        with self.sim_lock:
            self._apply_robot_targets(teleport=False)
            if not self.paused:
                for _ in range(4):  # 4 x 1/240s = 60 Hz wall-clock real time
                    p.stepSimulation(physicsClientId=self.cid)
                self.step_count += 1
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0

    def get_scene_manifest(self) -> dict[str, Any]:
        t = self.cfg.table
        return {
            "table": {
                "size_x": t.size_x,
                "size_y": t.size_y,
                "thickness": t.thickness,
                "height": t.height,
                "mat_size_x": t.mat_size_x,
                "mat_size_y": t.mat_size_y,
                "mat_thickness": t.mat_thickness,
                "pedestal_pos": list(t.pedestal_pos),
                "pedestal_radius": t.pedestal_radius,
            },
            "left_cam": {
                "pos": list(self.cfg.left_cam.pos),
                "target": list(self.cfg.left_cam.target),
                "focal_length_mm": self.cfg.left_cam.focal_length_mm,
                "horizontal_aperture_mm": self.cfg.left_cam.horizontal_aperture_mm,
            },
            "right_cam": {
                "pos": list(self.cfg.right_cam.pos),
                "target": list(self.cfg.right_cam.target),
                "focal_length_mm": self.cfg.right_cam.focal_length_mm,
                "horizontal_aperture_mm": self.cfg.right_cam.horizontal_aperture_mm,
            },
            "overhead_cam": {
                "pos": list(self.cfg.overhead_cam.pos),
                "target": list(self.cfg.overhead_cam.target),
                "focal_length_mm": self.cfg.overhead_cam.focal_length_mm,
                "horizontal_aperture_mm": self.cfg.overhead_cam.horizontal_aperture_mm,
            },
            "presets": {
                "home": list(self.cfg.robot.home_joints),
                "ready": list(self.cfg.robot.ready_joints),
                "inspect": list(self.cfg.robot.inspect_joints),
                "low_grasp": list(self.cfg.robot.low_grasp_joints),
            },
            "textures": {
                "felt_mat": "/assets/generated/textures/texas_holdem_mat.png",
                "felt_mat_n": "/assets/generated/textures/texas_holdem_mat_n.png",
                "plywood": "/assets/generated/textures/plywood_table.png",
                "plywood_n": "/assets/generated/textures/plywood_table_n.png",
                "envmap": "/assets/generated/textures/makerspace_envmap.png",
            },
            "robot_visuals": self.urdf_visuals,
            "bodies": [
                {
                    "name": b.name,
                    "kind": b.kind,
                    "mesh_url": b.mesh_url,
                    "material_key": b.material_key,
                    "texture_url": b.texture_url,
                    "z_offset": b.z_offset,
                }
                for b in self.bodies
            ],
        }

    def get_state_packet(self) -> dict[str, Any]:
        with self.sim_lock:
            links: dict[str, list[float]] = {}
            for lname, idx in self.tracked_links:
                if idx == -1:
                    pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.cid)
                else:
                    st = p.getLinkState(self.robot_id, idx, computeForwardKinematics=True, physicsClientId=self.cid)
                    pos, orn = st[4], st[5]  # exact URDF link frame!
                links[lname] = [
                    round(pos[0], 5), round(pos[1], 5), round(pos[2], 5),
                    round(orn[0], 5), round(orn[1], 5), round(orn[2], 5), round(orn[3], 5),
                ]

            if self.wrist_cam_link_idx >= 0:
                wst = p.getLinkState(self.robot_id, self.wrist_cam_link_idx, computeForwardKinematics=True, physicsClientId=self.cid)
                wpos, worn = wst[4], wst[5]
            else:
                wpos, worn = (0.0, 0.0, 0.4), (0.0, 0.0, 0.0, 1.0)

            bodies_poses: list[list[float]] = []
            for b in self.bodies:
                pos, orn = p.getBasePositionAndOrientation(b.body_id, physicsClientId=self.cid)
                bodies_poses.append([
                    round(pos[0], 5), round(pos[1], 5), round(pos[2], 5),
                    round(orn[0], 5), round(orn[1], 5), round(orn[2], 5), round(orn[3], 5),
                ])

            arm_q = [round(p.getJointState(self.robot_id, j, physicsClientId=self.cid)[0], 4) for j in self.arm_joint_indices]
            return {
                "step": self.step_count,
                "step_ms": round(self.last_step_ms, 2),
                "paused": self.paused,
                "num_objects": len(self.bodies),
                "arm_joints": arm_q,
                "arm_targets": [round(float(v), 4) for v in self.arm_targets],
                "gripper_norm": round(self.gripper_target, 3),
                "wrist_cam": [
                    round(wpos[0], 5), round(wpos[1], 5), round(wpos[2], 5),
                    round(worn[0], 5), round(worn[1], 5), round(worn[2], 5), round(worn[3], 5),
                ],
                "links": links,
                "bodies": bodies_poses,
            }


def build_app(
    twin: LocalPhysicsTwin,
    *,
    pipeline: Any | None = None,
    enable_pipeline: bool = True,
    perception_mode: str = "multicam",
    vlm_backend: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Reality Check Brain — Local 3D Physics Studio")
    app.add_middleware(GZipMiddleware, minimum_size=1024)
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
    scene_manifest_cache = twin.get_scene_manifest()
    presets = scene_manifest_cache["presets"]

    active_pipeline = pipeline
    if active_pipeline is None and enable_pipeline:
        try:
            from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig

            pcfg = PipelineConfig(
                perception_mode="sim_debug" if perception_mode == "sim_debug" else "multicam",
                vlm_backend=vlm_backend,
            )
            active_pipeline = AutonomousPipeline(twin, config=pcfg)
        except Exception as exc:
            print(f"[local_studio] AutonomousPipeline unavailable ({exc}); running physics-only studio", flush=True)
            active_pipeline = None

    app.state.twin = twin
    app.state.pipeline = active_pipeline

    def _build_packet(include_bboxes: bool = True) -> dict[str, Any]:
        pkt = twin.get_state_packet()
        if active_pipeline is not None:
            pkt["pipeline"] = active_pipeline.get_hud_packet(include_bboxes=include_bboxes)
        return pkt

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/api/scene")
    async def api_scene():
        return JSONResponse(scene_manifest_cache, headers={"Cache-Control": "no-store"})

    @app.get("/api/bootstrap")
    async def api_bootstrap():
        return JSONResponse(
            {"scene": scene_manifest_cache, "state": _build_packet(include_bboxes=True)},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/state")
    async def api_state():
        return JSONResponse(_build_packet(include_bboxes=True), headers={"Cache-Control": "no-store"})

    @app.get("/api/pipeline")
    async def api_pipeline():
        if active_pipeline is None:
            return JSONResponse({"enabled": False}, headers={"Cache-Control": "no-store"})
        return JSONResponse({"enabled": True, **active_pipeline.get_hud_packet(include_bboxes=True)}, headers={"Cache-Control": "no-store"})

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

    def _decode_b64_rgb(b64_str: str | None) -> np.ndarray | None:
        if not b64_str:
            return None
        raw = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    @app.post("/api/goal")
    async def api_goal(req: Request):
        if active_pipeline is None:
            return JSONResponse({"ok": False, "error": "AutonomousPipeline is not enabled"}, status_code=503)
        body = await req.json()
        prompt = str(body.get("prompt", "")).strip()
        goal_img = _decode_b64_rgb(body.get("goal_image_b64"))
        if not prompt and goal_img is None:
            return JSONResponse({"ok": False, "error": "Empty prompt and no goal_image_b64"}, status_code=400)
        req_id = active_pipeline.submit_goal(prompt, goal_image_rgb=goal_img)
        return JSONResponse({"ok": True, "request_id": req_id, "prompt": prompt, "has_goal_image": goal_img is not None})

    @app.post("/api/randomize")
    async def api_randomize(req: Request):
        if active_pipeline is None:
            return JSONResponse({"ok": False, "error": "AutonomousPipeline is not enabled"}, status_code=503)
        body = await req.json()
        seed = body.get("seed")
        rc = active_pipeline.randomize_run(
            seed=int(seed) if seed is not None else None,
            allow_pla=bool(body.get("allow_pla", True)),
            perturb_camera=bool(body.get("perturb_camera", True)),
            perturb_fixture=bool(body.get("perturb_fixture", True)),
            perturb_lighting=bool(body.get("perturb_lighting", True)),
        )
        return JSONResponse({"ok": True, "randomization": rc.to_dict()})

    @app.post("/api/competition_task")
    async def api_competition_task(req: Request):
        if active_pipeline is None:
            return JSONResponse({"ok": False, "error": "AutonomousPipeline is not enabled"}, status_code=503)
        from brain.runtime.domain_randomizer import HIDDEN_COMPETITION_TASKS, PUBLIC_COMPETITION_TASKS

        body = await req.json()
        task_id = str(body.get("task_id", "")).strip()
        all_tasks = {t.task_id: t for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)}
        spec = all_tasks.get(task_id)
        if spec is None:
            return JSONResponse({"ok": False, "error": f"Unknown task_id {task_id!r}"}, status_code=404)
        seed = body.get("seed")
        req_id, _ = active_pipeline.launch_competition_task(
            spec,
            randomize=bool(body.get("randomize", True)),
            seed=int(seed) if seed is not None else None,
        )
        return JSONResponse({"ok": True, "request_id": req_id, "task_id": task_id, "instruction": spec.instruction})

    @app.post("/api/cancel")
    async def api_cancel():
        if active_pipeline is not None:
            active_pipeline.cancel_goal()
        return JSONResponse({"ok": True})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_text(json.dumps(_build_packet(include_bboxes=True)))
            while True:
                msg = await ws.receive_text()
                data = json.loads(msg)
                cmd = data.get("cmd")
                if cmd == "targets":
                    if active_pipeline is not None:
                        active_pipeline.set_manual_override(True)
                    twin.set_targets(data.get("arm_joints"), data.get("gripper_norm"))
                elif cmd == "preset":
                    pvals = presets.get(data.get("name"))
                    if pvals is not None:
                        if active_pipeline is not None:
                            active_pipeline.set_manual_override(True)
                        twin.set_targets(arm_joints=pvals)
                elif cmd == "reset":
                    seed = int(data.get("seed", 0))
                    if active_pipeline is not None:
                        active_pipeline.reset_scene(seed=seed)
                    else:
                        twin.reset(seed=seed)
                elif cmd == "randomize" and active_pipeline is not None:
                    seed = data.get("seed")
                    active_pipeline.randomize_run(
                        seed=int(seed) if seed is not None else None,
                        allow_pla=bool(data.get("allow_pla", True)),
                        perturb_camera=bool(data.get("perturb_camera", True)),
                        perturb_fixture=bool(data.get("perturb_fixture", True)),
                        perturb_lighting=bool(data.get("perturb_lighting", True)),
                    )
                elif cmd == "competition_task" and active_pipeline is not None:
                    from brain.runtime.domain_randomizer import (
                        HIDDEN_COMPETITION_TASKS,
                        PUBLIC_COMPETITION_TASKS,
                    )

                    tid = str(data.get("task_id", "")).strip()
                    all_tasks = {t.task_id: t for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)}
                    spec = all_tasks.get(tid)
                    if spec is not None:
                        seed = data.get("seed")
                        active_pipeline.launch_competition_task(
                            spec,
                            randomize=bool(data.get("randomize", True)),
                            seed=int(seed) if seed is not None else None,
                        )
                elif cmd == "pause":
                    twin.paused = bool(data.get("paused", not twin.paused))
                elif cmd == "goal" and active_pipeline is not None:
                    prompt = str(data.get("prompt", "")).strip()
                    goal_img = _decode_b64_rgb(data.get("goal_image_b64"))
                    if prompt or goal_img is not None:
                        active_pipeline.submit_goal(prompt, goal_image_rgb=goal_img)
                elif cmd == "cancel_goal" and active_pipeline is not None:
                    active_pipeline.cancel_goal()
                elif cmd == "perception_mode" and active_pipeline is not None:
                    mode = str(data.get("mode", "multicam"))
                    if mode in ("multicam", "sim_debug"):
                        active_pipeline.set_perception_mode(mode)
                elif cmd == "apriltags" and active_pipeline is not None:
                    active_pipeline.set_apriltags_allowed(bool(data.get("allowed", False)))
        except (WebSocketDisconnect, Exception):
            clients.discard(ws)

    @app.on_event("startup")
    async def start_physics_loop():
        if active_pipeline is not None and not active_pipeline.is_running:
            active_pipeline.start()

        async def _loop():
            dt = 1.0 / 60.0
            frame_idx = 0
            while True:
                t0 = time.perf_counter()
                if active_pipeline is None or not active_pipeline.is_running:
                    twin.step()
                if clients:
                    # Send perceived 3D bboxes every 3rd frame (20 Hz) to keep 60 Hz WS silky light
                    include_bb = (frame_idx % 3 == 0)
                    payload = json.dumps(_build_packet(include_bboxes=include_bb))
                    dead = []
                    for ws in list(clients):
                        try:
                            await ws.send_text(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        clients.discard(ws)
                frame_idx += 1
                elapsed = time.perf_counter() - t0
                await asyncio.sleep(max(0.001, dt - elapsed))

        asyncio.create_task(_loop())

    @app.on_event("shutdown")
    async def shutdown_pipeline():
        if active_pipeline is not None:
            active_pipeline.close()

    return app


def build_remote_isaac_proxy_app(remote_url: str) -> FastAPI:
    """Instant-boot local static Three.js studio (<150 ms) proxying /api/* & /ws to Modal Isaac Sim 6.2 PhysX."""
    import httpx
    import websockets
    from fastapi.responses import Response

    base = remote_url.rstrip("/")
    ws_base = base.replace("https://", "wss://").replace("http://", "ws://")

    app = FastAPI(title="Reality Check Brain — Instant Studio (Isaac Sim 6.2 PhysX Remote)")
    app.add_middleware(GZipMiddleware, minimum_size=1024)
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

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def proxy_api(path: str, req: Request):
        async with httpx.AsyncClient(timeout=60.0) as client:
            if req.method == "GET":
                r = await client.get(f"{base}/api/{path}", params=dict(req.query_params))
            else:
                body = await req.body()
                r = await client.post(
                    f"{base}/api/{path}",
                    content=body,
                    headers={"Content-Type": req.headers.get("content-type", "application/json")},
                )
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))

    @app.get("/frame/{cam}.jpg")
    async def proxy_frame(cam: str):
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(f"{base}/frame/{cam}.jpg")
        return Response(content=r.content, status_code=r.status_code, media_type="image/jpeg")

    @app.websocket("/ws")
    async def proxy_ws(ws: WebSocket):
        await ws.accept()
        try:
            async with websockets.connect(f"{ws_base}/ws", max_size=4 * 1024 * 1024) as upstream:
                async def _down():
                    async for msg in upstream:
                        await ws.send_text(msg if isinstance(msg, str) else msg.decode("utf-8"))

                async def _up():
                    while True:
                        msg = await ws.receive_text()
                        await upstream.send(msg)

                await asyncio.gather(_down(), _up())
        except (WebSocketDisconnect, Exception):
            pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--remote-isaac", default=None, help="Proxy /api/* & /ws to live Modal Isaac Sim 6.2 PhysX URL")
    parser.add_argument("--no-pipeline", action="store_true", help="Disable autonomous brain loops")
    parser.add_argument("--perception-mode", choices=("multicam", "sim_debug"), default="multicam")
    parser.add_argument("--vlm-backend", default=None, help="VLM backend override (hf_local, openai_compat, modal_endpoint, local_parser)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.remote_isaac:
        app = build_remote_isaac_proxy_app(args.remote_isaac)
        boot_s = time.perf_counter() - t0
        print(
            f"LOCAL_STUDIO_ISAAC_PROXY_READY http://{args.host}:{args.port}/ -> {args.remote_isaac} (boot={boot_s:.2f}s)",
            flush=True,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return

    twin = LocalPhysicsTwin()
    app = build_app(
        twin,
        enable_pipeline=not args.no_pipeline,
        perception_mode=args.perception_mode,
        vlm_backend=args.vlm_backend,
    )
    boot_s = time.perf_counter() - t0
    pipe_str = "enabled" if app.state.pipeline is not None else "disabled"
    print(
        f"LOCAL_STUDIO_READY http://{args.host}:{args.port}/ "
        f"(boot={boot_s:.2f}s, objects={len(twin.bodies)}, pipeline={pipe_str})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
