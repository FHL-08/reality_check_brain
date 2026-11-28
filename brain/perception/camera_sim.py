"""Real PyBullet OpenGL/TinyRenderer RGB-D camera simulator for Overhead Boom & Robotiq Wrist cameras.

Renders genuine RGB + linearized metric depth frames from the exact UR12e + Robotiq 2F-140 +
56-object tabletop scene (using the actual generated `.obj` CAD meshes in `assets/generated/`).
Perception modules ONLY consume the rendered `RGBDFrame` outputs (never peeking at PyBullet poses).
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pybullet as p
except ImportError:  # Allows importing RGBDFrame/MATERIAL_RGBA inside Isaac Sim 6.2 without PyBullet
    p = None  # type: ignore[assignment]

from brain.perception.calibration import (
    CameraIntrinsics,
    MultiCameraRig,
    cv_extrinsics_to_gl_view_matrix,
)
from brain.types import ARM_JOINT_NAMES, ROBOTIQ_2F140_MIMIC, TCP_OFFSET_IN_TOOL0, PoseSE3
from sim.config import ASSETS_DIR, DEFAULT_SCENE_CFG, GENERATED_DIR, ROBOT_DIR, SceneConfig

# Realistic PBR-matched RGBA colors (metallic + 3D-printed PLA/PETG domain-randomization colors!)
MATERIAL_RGBA: dict[str, tuple[float, float, float, float]] = {
    "steel_zinc": (0.76, 0.79, 0.83, 1.0),
    "steel_dark": (0.20, 0.22, 0.26, 1.0),
    "brass": (0.85, 0.67, 0.22, 1.0),
    "aluminum": (0.80, 0.83, 0.87, 1.0),
    "pla_orange": (0.92, 0.42, 0.12, 1.0),
    "pla_blue": (0.15, 0.45, 0.86, 1.0),
    "pla_white": (0.91, 0.91, 0.89, 1.0),
    "pla_grey": (0.52, 0.54, 0.57, 1.0),
    "pla_yellow": (0.93, 0.78, 0.14, 1.0),
    "pla_teal": (0.14, 0.65, 0.64, 1.0),
    "pla_red": (0.84, 0.18, 0.18, 1.0),
    "pla_green": (0.18, 0.64, 0.34, 1.0),
    "pla_black": (0.14, 0.15, 0.17, 1.0),
    "card": (0.95, 0.94, 0.91, 1.0),
    "deck": (0.74, 0.12, 0.15, 1.0),
    "chip_red": (0.76, 0.13, 0.16, 1.0),
    "chip_blue": (0.14, 0.26, 0.66, 1.0),
    "chip_white": (0.93, 0.92, 0.89, 1.0),
    "aruco": (0.18, 0.18, 0.18, 1.0),
}


@dataclass
class RGBDFrame:
    """Single camera RGB-D capture with calibrated intrinsics and world-frame extrinsics."""

    camera_name: str
    timestamp: float
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray | None  # (H, W) float32 metric optical-axis depth in meters
    intrinsics: CameraIntrinsics
    extrinsics: PoseSE3  # T_world_cam in OpenCV optical convention (+X right, +Y down, +Z forward)
    depth_source: str = "rendered"  # "rendered" | "daniel_onnx" | "monocular_table_prior"


@dataclass
class _VisualBodyRecord:
    name: str
    kind: str
    material_key: str
    render_body_id: int
    mesh_z_shift: float  # local Z shift from physics CoM to OBJ mesh origin (min_z=0)


def linearize_gl_depth(depth_buf: np.ndarray, near: float, far: float) -> np.ndarray:
    """Convert OpenGL NDC depth buffer in [0, 1] to metric camera-optical Z distance (meters)."""
    d = np.asarray(depth_buf, dtype=np.float64)
    denom = far - (far - near) * d
    z = (far * near) / np.maximum(denom, 1e-9)
    return z.astype(np.float32)


class PyBulletCameraSim:
    """Headless PyBullet TinyRenderer/OpenGL RGB-D sensor suite mirroring `LocalPhysicsTwin`.

    Runs its own isolated `p.DIRECT` visual-rendering client loaded with the exact generated
    `.obj` CAD meshes, textures, green felt mat, plywood workbench, and UR12e+2F-140 URDF.
    Call `sync_from_twin(twin)` to mirror live physics state without modifying the physics client.
    """

    def __init__(
        self,
        rig: MultiCameraRig | None = None,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        use_hardware_gl: bool = False,
        textured_mat: bool = False,
    ) -> None:
        self.cfg = cfg
        self.rig = rig if rig is not None else MultiCameraRig.default_ur12e_rig(cfg)
        self.renderer = p.ER_BULLET_HARDWARE_OPENGL if use_hardware_gl else p.ER_TINY_RENDERER
        self.textured_mat = bool(textured_mat)
        self.near_plane = 0.02
        self.far_plane = 4.0

        self.cid = p.connect(p.DIRECT)
        self._texture_cache: dict[str, int] = {}
        self._visual_bodies: dict[str, _VisualBodyRecord] = {}
        self._robot_id: int = -1
        self._arm_joint_indices: list[int] = []
        self._gripper_joint_signs: list[tuple[int, float]] = []
        self._link_name_to_idx: dict[str, int] = {}
        self._tool0_link_idx: int = -1
        self._wrist_cam_link_idx: int = -1
        self._robot_base_pos = np.array(cfg.robot.base_pos, dtype=np.float64)
        # Domain-randomization lighting & surface parameters (per-run configurable)
        self.light_direction: list[float] = [0.35, -0.45, 1.0]
        self.light_color: list[float] = [1.0, 0.99, 0.97]
        self.light_ambient: float = 0.68
        self.light_diffuse: float = 0.45
        self.light_specular: float = 0.18

        self._build_static_visuals()
        self._load_robot_visuals()

    def set_lighting(
        self,
        direction: Sequence[float] | None = None,
        color: Sequence[float] | None = None,
        ambient: float | None = None,
        diffuse: float | None = None,
        specular: float | None = None,
    ) -> None:
        """Update renderer lighting for domain-randomization testing."""
        if direction is not None:
            self.light_direction = [float(v) for v in direction]
        if color is not None:
            self.light_color = [float(v) for v in color]
        if ambient is not None:
            self.light_ambient = float(ambient)
        if diffuse is not None:
            self.light_diffuse = float(diffuse)
        if specular is not None:
            self.light_specular = float(specular)

    def set_mat_color(self, rgba: Sequence[float]) -> None:
        """Override tabletop mat RGBA color (tests color/material invariance)."""
        if hasattr(self, "_mat_body_id"):
            p.changeVisualShape(
                self._mat_body_id, -1, rgbaColor=[float(v) for v in rgba], physicsClientId=self.cid
            )

    def set_object_color(self, name: str, rgba: Sequence[float]) -> None:
        """Override RGBA color of a synced/spawned visual body (e.g. 3D-printed PLA colors)."""
        rec = self._visual_bodies.get(name)
        if rec is not None:
            p.changeVisualShape(
                rec.render_body_id, -1, rgbaColor=[float(v) for v in rgba], physicsClientId=self.cid
            )

    def set_rig(self, rig: MultiCameraRig) -> None:
        """Swap active calibrated/perturbed camera rig (for per-run camera pose randomization)."""
        self.rig = rig

    def _load_texture_cached(self, path: Path) -> int | None:
        key = str(path.resolve())
        if key in self._texture_cache:
            return self._texture_cache[key]
        if not path.exists():
            return None
        tid = p.loadTexture(key, physicsClientId=self.cid)
        self._texture_cache[key] = tid
        return tid

    def _build_static_visuals(self) -> None:
        t = self.cfg.table
        # Plywood workbench top (top surface at Z = 0.0)
        wb_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[t.size_x * 0.5, t.size_y * 0.5, t.thickness * 0.5],
            rgbaColor=[0.74, 0.59, 0.42, 1.0],
            physicsClientId=self.cid,
        )
        p.createMultiBody(0, -1, wb_vis, [0.0, 0.0, -t.thickness * 0.5], physicsClientId=self.cid)

        # Green Texas Hold'em felt mat (top surface at Z = mat_thickness = 0.0025)
        mat_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[t.mat_size_x * 0.5, t.mat_size_y * 0.5, t.mat_thickness * 0.5],
            rgbaColor=[0.063, 0.439, 0.220, 1.0],
            physicsClientId=self.cid,
        )
        self._mat_body_id = p.createMultiBody(
            0, -1, mat_vis, [0.0, 0.0, t.mat_thickness * 0.5], physicsClientId=self.cid
        )
        if self.textured_mat:
            tex_path = GENERATED_DIR / "textures" / "texas_holdem_mat.png"
            tid = self._load_texture_cached(tex_path)
            if tid is not None:
                p.changeVisualShape(
                    self._mat_body_id, -1, textureUniqueId=tid, rgbaColor=[1, 1, 1, 1], physicsClientId=self.cid
                )

        # Robot pedestal
        ped_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=t.pedestal_radius,
            length=t.height,
            rgbaColor=[0.22, 0.24, 0.27, 1.0],
            physicsClientId=self.cid,
        )
        p.createMultiBody(
            0,
            -1,
            ped_vis,
            [t.pedestal_pos[0], t.pedestal_pos[1], -t.height * 0.5 - 0.005],
            physicsClientId=self.cid,
        )

    def _load_robot_visuals(self) -> None:
        urdf_path = ROBOT_DIR / "ur12e_2f140_wristcam.urdf"
        if not urdf_path.exists():
            from sim.assets.robot_assembler import assemble_ur12e_urdf

            urdf_path = assemble_ur12e_urdf(ROBOT_DIR)

        self._robot_id = p.loadURDF(
            str(urdf_path),
            basePosition=list(self.cfg.robot.base_pos),
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=True,
            physicsClientId=self.cid,
        )
        arm_map: dict[str, int] = {}
        self._link_name_to_idx = {"base_link": -1}
        n_joints = p.getNumJoints(self._robot_id, physicsClientId=self.cid)
        for j in range(n_joints):
            info = p.getJointInfo(self._robot_id, j, physicsClientId=self.cid)
            jname = info[1].decode("utf-8")
            jtype = info[2]
            lname = info[12].decode("utf-8")
            self._link_name_to_idx[lname] = j
            if jtype == p.JOINT_REVOLUTE:
                if jname in ARM_JOINT_NAMES:
                    arm_map[jname] = j
                elif jname in ROBOTIQ_2F140_MIMIC:
                    self._gripper_joint_signs.append((j, ROBOTIQ_2F140_MIMIC[jname]))

        self._arm_joint_indices = [arm_map[n] for n in ARM_JOINT_NAMES if n in arm_map]
        self._tool0_link_idx = self._link_name_to_idx.get("tool0", -1)
        self._wrist_cam_link_idx = self._link_name_to_idx.get("wrist_camera_optical_frame", self._tool0_link_idx)
        self.set_robot_joints(self.cfg.robot.ready_joints, gripper_norm=0.0)

    def _resolve_asset_path(self, mesh_url_or_path: str) -> Path:
        if mesh_url_or_path.startswith("/assets/"):
            return ASSETS_DIR / mesh_url_or_path[len("/assets/") :]
        return Path(mesh_url_or_path)

    def _ensure_visual_body(
        self,
        name: str,
        kind: str,
        mesh_path: Path,
        material_key: str,
        texture_path: Path | None,
        mesh_z_shift: float,
    ) -> _VisualBodyRecord:
        if name in self._visual_bodies:
            return self._visual_bodies[name]

        rgba = list(MATERIAL_RGBA.get(material_key, (0.65, 0.65, 0.68, 1.0)))
        vis_id = p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(mesh_path),
            rgbaColor=rgba,
            visualFramePosition=[0.0, 0.0, float(mesh_z_shift)],
            physicsClientId=self.cid,
        )
        bid = p.createMultiBody(0, -1, vis_id, [0.0, 0.0, -5.0], physicsClientId=self.cid)

        # Apply crisp face texture for cards, deck, aruco, and chips if available
        if texture_path is not None and kind in ("card", "aruco"):
            tid = self._load_texture_cached(texture_path)
            if tid is not None:
                p.changeVisualShape(bid, -1, textureUniqueId=tid, rgbaColor=[1, 1, 1, 1], physicsClientId=self.cid)

        rec = _VisualBodyRecord(
            name=name,
            kind=kind,
            material_key=material_key,
            render_body_id=bid,
            mesh_z_shift=float(mesh_z_shift),
        )
        self._visual_bodies[name] = rec
        return rec

    def set_robot_joints(self, arm_q: Sequence[float], gripper_norm: float = 0.0) -> None:
        """Set UR12e arm joint angles (rad) and normalized 2F-140 gripper aperture [0, 1]."""
        for j_idx, val in zip(self._arm_joint_indices, arm_q):
            p.resetJointState(self._robot_id, j_idx, float(val), 0.0, physicsClientId=self.cid)
        g_rad = self.cfg.robot.gripper_open_rad + float(np.clip(gripper_norm, 0.0, 1.0)) * (
            self.cfg.robot.gripper_closed_rad - self.cfg.robot.gripper_open_rad
        )
        for j_idx, sign in self._gripper_joint_signs:
            p.resetJointState(self._robot_id, j_idx, float(sign * g_rad), 0.0, physicsClientId=self.cid)

    def sync_from_twin(self, twin: Any) -> None:
        """Mirror robot joint state and all rigid-body poses from a `LocalPhysicsTwin` into the renderer."""
        arm_q = [
            float(p.getJointState(twin.robot_id, j, physicsClientId=twin.cid)[0])
            for j in twin.arm_joint_indices
        ]
        self.set_robot_joints(arm_q, gripper_norm=float(getattr(twin, "gripper_target", 0.0)))

        for b in twin.bodies:
            mesh_path = self._resolve_asset_path(b.mesh_url)
            tex_path = self._resolve_asset_path(b.texture_url) if b.texture_url else None
            # Every generated OBJ has min_z=0; shift by -height_m/2 so rendered mesh sits flush on physics base
            z_shift = float(b.z_offset) if abs(float(b.z_offset)) > 1e-6 else -0.5 * float(b.height_m)
            rec = self._ensure_visual_body(
                name=b.name,
                kind=b.kind,
                mesh_path=mesh_path,
                material_key=b.material_key,
                texture_path=tex_path,
                mesh_z_shift=z_shift,
            )
            # Sync live material color overrides if domain randomizer changed material_key or rgba
            rgba_override = getattr(b, "rgba_override", None)
            if rgba_override is not None:
                p.changeVisualShape(
                    rec.render_body_id, -1, rgbaColor=[float(v) for v in rgba_override], physicsClientId=self.cid
                )
            elif b.material_key != rec.material_key:
                rec.material_key = b.material_key
                rgba = list(MATERIAL_RGBA.get(b.material_key, (0.65, 0.65, 0.68, 1.0)))
                p.changeVisualShape(rec.render_body_id, -1, rgbaColor=rgba, physicsClientId=self.cid)
            pos, orn = p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)
            p.resetBasePositionAndOrientation(rec.render_body_id, pos, orn, physicsClientId=self.cid)

    def add_or_update_object(
        self,
        name: str,
        kind: str,
        mesh_path: str | Path,
        material_key: str,
        pose: PoseSE3,
        mesh_z_shift: float = 0.0,
        texture_path: str | Path | None = None,
    ) -> None:
        """Place or update a standalone visual mesh object directly (for calibration/unit tests)."""
        rec = self._ensure_visual_body(
            name=name,
            kind=kind,
            mesh_path=Path(mesh_path),
            material_key=material_key,
            texture_path=Path(texture_path) if texture_path else None,
            mesh_z_shift=mesh_z_shift,
        )
        p.resetBasePositionAndOrientation(
            rec.render_body_id,
            pose.pos.tolist(),
            pose.quat_xyzw.tolist(),
            physicsClientId=self.cid,
        )

    def get_tool0_pose(self) -> PoseSE3:
        st = p.getLinkState(self._robot_id, self._tool0_link_idx, computeForwardKinematics=True, physicsClientId=self.cid)
        return PoseSE3(pos=st[4], quat_xyzw=st[5])

    def get_ee_tcp_pose(self) -> PoseSE3:
        T_tool0 = self.get_tool0_pose()
        T_tcp_local = PoseSE3(pos=np.array(TCP_OFFSET_IN_TOOL0, dtype=np.float64))
        return T_tool0 @ T_tcp_local

    def get_wrist_optical_pose(self) -> PoseSE3:
        """Compute wrist camera optical pose via calibrated UR12e FK (tag-free!)."""
        T_tool0 = self.get_tool0_pose()
        return self.rig.get_wrist_cam_pose_world(T_world_tool0=T_tool0)

    def get_robot_link_positions(self) -> list[np.ndarray]:
        """Return world 3D centers of ALL arm, wrist, and 2F-140 gripper links for self-masking."""
        links = [
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
            "tool0",
            "robotiq_wrist_camera_link",
            "robotiq_140_base_link",
            "left_outer_knuckle",
            "left_outer_finger",
            "left_inner_finger",
            "left_inner_finger_pad",
            "left_inner_knuckle",
            "right_outer_knuckle",
            "right_outer_finger",
            "right_inner_finger",
            "right_inner_finger_pad",
            "right_inner_knuckle",
        ]
        out: list[np.ndarray] = []
        for lname in links:
            idx = self._link_name_to_idx.get(lname)
            if idx is not None and idx >= 0:
                st = p.getLinkState(self._robot_id, idx, computeForwardKinematics=True, physicsClientId=self.cid)
                com = np.asarray(st[0], dtype=np.float64)
                org = np.asarray(st[4], dtype=np.float64)
                out.append(com)
                if float(np.linalg.norm(org - com)) > 0.012:
                    out.append(org)
        return out

    def _render_from_pose(
        self,
        camera_name: str,
        intrinsics: CameraIntrinsics,
        T_world_cam: PoseSE3,
        hide_robot: bool = False,
        hide_aruco: bool = False,
    ) -> RGBDFrame:
        hidden_aruco: list[tuple[int, tuple, tuple]] = []
        if hide_aruco:
            for rec in self._visual_bodies.values():
                if rec.kind == "aruco":
                    pos, orn = p.getBasePositionAndOrientation(rec.render_body_id, physicsClientId=self.cid)
                    hidden_aruco.append((rec.render_body_id, pos, orn))
                    p.resetBasePositionAndOrientation(
                        rec.render_body_id, [pos[0], pos[1], -5.0], orn, physicsClientId=self.cid
                    )

        if hide_robot and self._robot_id >= 0:
            p.resetBasePositionAndOrientation(
                self._robot_id,
                [self._robot_base_pos[0], self._robot_base_pos[1], -5.0],
                [0.0, 0.0, 0.0, 1.0],
                physicsClientId=self.cid,
            )

        try:
            view_mat = cv_extrinsics_to_gl_view_matrix(T_world_cam)
            aspect = float(intrinsics.width) / float(intrinsics.height)
            proj_mat = p.computeProjectionMatrixFOV(
                fov=intrinsics.fov_y_deg,
                aspect=aspect,
                nearVal=self.near_plane,
                farVal=self.far_plane,
            )
            _, _, rgba, depth_buf, _ = p.getCameraImage(
                width=intrinsics.width,
                height=intrinsics.height,
                viewMatrix=view_mat,
                projectionMatrix=proj_mat,
                lightDirection=self.light_direction,
                lightColor=self.light_color,
                lightAmbientCoeff=self.light_ambient,
                lightDiffuseCoeff=self.light_diffuse,
                lightSpecularCoeff=self.light_specular,
                shadow=0,
                renderer=self.renderer,
                flags=p.ER_NO_SEGMENTATION_MASK,
                physicsClientId=self.cid,
            )
            rgb = np.asarray(rgba, dtype=np.uint8).reshape(intrinsics.height, intrinsics.width, 4)[:, :, :3].copy()
            depth_m = linearize_gl_depth(
                np.asarray(depth_buf, dtype=np.float32).reshape(intrinsics.height, intrinsics.width),
                near=self.near_plane,
                far=self.far_plane,
            )
        finally:
            if hide_robot and self._robot_id >= 0:
                p.resetBasePositionAndOrientation(
                    self._robot_id,
                    self._robot_base_pos.tolist(),
                    [0.0, 0.0, 0.0, 1.0],
                    physicsClientId=self.cid,
                )
            for bid, pos, orn in hidden_aruco:
                p.resetBasePositionAndOrientation(bid, pos, orn, physicsClientId=self.cid)

        return RGBDFrame(
            camera_name=camera_name,
            timestamp=time.time(),
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            extrinsics=T_world_cam,
            depth_source="rendered",
        )

    def render_overhead(
        self,
        hide_robot: bool = False,
        hide_aruco: bool = False,
    ) -> RGBDFrame:
        """Render Overhead reference RGB + linearized metric depth from calibrated pose."""
        return self._render_from_pose(
            camera_name="overhead",
            intrinsics=self.rig.overhead_intrinsics,
            T_world_cam=self.rig.get_overhead_cam_pose_world(),
            hide_robot=hide_robot,
            hide_aruco=hide_aruco,
        )

    def render_left(
        self,
        hide_robot: bool = False,
        hide_aruco: bool = False,
    ) -> RGBDFrame:
        """Render Left Side Camera (-Y workbench edge) RGB + linearized metric depth."""
        assert self.rig.left_intrinsics is not None
        return self._render_from_pose(
            camera_name="left",
            intrinsics=self.rig.left_intrinsics,
            T_world_cam=self.rig.get_left_cam_pose_world(),
            hide_robot=hide_robot,
            hide_aruco=hide_aruco,
        )

    def render_right(
        self,
        hide_robot: bool = False,
        hide_aruco: bool = False,
    ) -> RGBDFrame:
        """Render Right Side Camera (+Y workbench edge) RGB + linearized metric depth."""
        assert self.rig.right_intrinsics is not None
        return self._render_from_pose(
            camera_name="right",
            intrinsics=self.rig.right_intrinsics,
            T_world_cam=self.rig.get_right_cam_pose_world(),
            hide_robot=hide_robot,
            hide_aruco=hide_aruco,
        )

    def render_wrist(
        self,
        T_world_wrist_optical: PoseSE3 | None = None,
        hide_aruco: bool = False,
    ) -> RGBDFrame:
        """Render Robotiq Wrist Camera RGB + linearized metric depth from live UR12e FK pose."""
        T_cam = T_world_wrist_optical if T_world_wrist_optical is not None else self.get_wrist_optical_pose()
        return self._render_from_pose(
            camera_name="wrist",
            intrinsics=self.rig.wrist_intrinsics,
            T_world_cam=T_cam,
            hide_robot=False,
            hide_aruco=hide_aruco,
        )

    def close(self) -> None:
        if getattr(self, "cid", -1) >= 0:
            try:
                p.disconnect(self.cid)
            except Exception:
                pass
            self.cid = -1

    def __enter__(self) -> PyBulletCameraSim:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


__all__ = [
    "MATERIAL_RGBA",
    "RGBDFrame",
    "linearize_gl_depth",
    "PyBulletCameraSim",
]
