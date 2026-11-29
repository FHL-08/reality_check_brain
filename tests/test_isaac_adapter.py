"""Unit tests for the zero-cheat NVIDIA Isaac Sim 6.2 PhysX adapter & RTX RGB-D camera provider."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from brain.runtime.isaac_adapter import IsaacCameraProvider, IsaacSimAdapter
from brain.types import FIXTURE_EXTENTS, PoseSE3
from sim.config import DEFAULT_SCENE_CFG


@dataclass
class _StubBody:
    name: str
    kind: str
    prim_path: str
    radius_m: float
    height_m: float
    material_key: str = "steel_zinc"
    spec_name: str = ""


class _StubRobot:
    def __init__(self) -> None:
        self._q = np.array([0.0, -1.25, 1.65, -1.97, -1.5708, 0.0, 0.0], dtype=np.float64)
        self._qd = np.zeros(7, dtype=np.float64)

    def get_joint_positions(self) -> np.ndarray:
        return self._q.copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self._qd.copy()


class _StubIsaacEnv:
    physics_engine = "isaac_sim_physx_6.2"

    def __init__(self) -> None:
        self.cfg = DEFAULT_SCENE_CFG
        self.sim_lock = threading.RLock()
        self.robot = _StubRobot()
        self.arm_dof_indices = [0, 1, 2, 3, 4, 5]
        self.gripper_dof_signs = [(6, 1.0)]
        self.arm_targets = np.array(self.cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0
        self._sim_time = 0.0
        self.paused = False
        self.last_cmd: dict | None = None
        self.render_calls = 0
        self.link_name_to_prim = {
            "tool0": "/World/UR12e/tool0",
            "left_inner_finger_pad": "/World/UR12e/left_inner_finger_pad",
            "right_inner_finger_pad": "/World/UR12e/right_inner_finger_pad",
        }
        self._poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "/World/UR12e/tool0": (np.array([0.0, 0.0, 0.25]), np.array([1.0, 0.0, 0.0, 0.0])),
            "/World/UR12e/left_inner_finger_pad": (np.array([0.0, -0.02, 0.08]), np.array([1.0, 0.0, 0.0, 0.0])),
            "/World/UR12e/right_inner_finger_pad": (np.array([0.0, 0.02, 0.08]), np.array([1.0, 0.0, 0.0, 0.0])),
            "/World/Objects/fixture_plate": (np.array([0.10, 0.14, 0.0025]), np.array([0.0, 0.0, 0.0, 1.0])),
            "/World/Objects/nut_m8_0": (np.array([0.0, 0.0, 0.0025]), np.array([0.0, 0.0, 0.0, 1.0])),
            "/World/Objects/bolt_m6_0": (np.array([-0.08, -0.05, 0.0025]), np.array([0.0, 0.0, 0.0, 1.0])),
        }
        self.bodies = [
            _StubBody("fixture_plate", "fixture", "/World/Objects/fixture_plate", 0.106, FIXTURE_EXTENTS[2], "aluminum", "fixture_plate"),
            _StubBody("nut_m8_0", "nut", "/World/Objects/nut_m8_0", 0.008, 0.0068, "steel_dark", "nut_m8"),
            _StubBody("bolt_m6_0", "bolt", "/World/Objects/bolt_m6_0", 0.016, 0.010, "steel_zinc", "bolt_m6"),
        ]

    def get_prim_world_pose_xyzw(self, prim_or_path: str) -> tuple[np.ndarray, np.ndarray]:
        p, q = self._poses[prim_or_path]
        return p.copy(), q.copy()

    def get_prim_linear_velocity(self, prim_path: str) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def apply_arm_command(self, q_target, q_dot_target=None, gripper_norm=None, **kwargs) -> None:
        self.last_cmd = {"q": np.asarray(q_target).copy(), "qd": q_dot_target, "g": gripper_norm, **kwargs}
        if gripper_norm is not None:
            self.gripper_target = float(gripper_norm)
            self.robot._q[6] = self.gripper_target * self.cfg.robot.gripper_closed_rad
        if kwargs.get("step_sim", True):
            self._sim_time += float(self.cfg.physics.sim_dt)

    def render_rtx_frame(self) -> None:
        self.render_calls += 1

    def set_camera_extrinsics_cv(self, cam_name: str, pos_xyz: np.ndarray, rot_world_cam_cv: np.ndarray) -> None:
        pass

    def render_rgbd(self, cam_name: str, *, force_render: bool = False) -> dict:
        rgb = np.full((60, 80, 3), 120, dtype=np.uint8)
        depth = np.full((60, 80), 0.75, dtype=np.float32)
        K = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return {
            "camera_name": cam_name,
            "timestamp": self._sim_time,
            "rgb": rgb,
            "depth_m": depth,
            "K": K,
            "width": 80,
            "height": 60,
            "pos_world": np.array([0.08, -0.68, 0.56], dtype=np.float64),
            "rot_world_cam_cv": np.eye(3, dtype=np.float64),
        }


def test_isaac_adapter_zero_cheat_contract() -> None:
    env = _StubIsaacEnv()
    adapter = IsaacSimAdapter(env)
    assert adapter.zero_cheat_physics is True
    assert not hasattr(adapter, "align_grasped_bolt_for_hole")

    rs = adapter.get_robot_state()
    assert rs.q.shape == (6,)
    assert rs.ee_pose.pos.shape == (3,)
    assert 0.05 < float(rs.ee_pose.pos[2]) < 0.80

    # Verify USD min_z=0 -> geometric center CoM Z offset for fixture & slots
    belief = adapter.build_sim_debug_belief(apriltags_allowed=False)
    fix = belief.get_object("fixture_plate")
    assert fix is not None
    assert abs(float(fix.pose.pos[2]) - (0.0025 + 0.5 * FIXTURE_EXTENTS[2])) < 1e-6
    assert "hex_m8" in belief.slot_poses and "hole_m6" in belief.slot_poses and "tray" in belief.slot_poses

    # Pure proprioceptive pinch detection right at live FK TCP pose (no weld created!)
    tcp_p = rs.ee_pose.pos
    env._poses["/World/Objects/nut_m8_0"] = (
        np.array([tcp_p[0], tcp_p[1], tcp_p[2] - 0.003]),
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    adapter.apply_joint_command(rs.q, q_dot_target=np.zeros(6), gripper_norm=0.75, step_sim=True)
    assert adapter.grasped_object_name == "nut_m8_0"

    # Disabling allow_grasp (tamping) suppresses grasp detection without modifying physics
    adapter.apply_joint_command(rs.q, q_dot_target=np.zeros(6), gripper_norm=0.95, step_sim=True, allow_grasp=False)
    assert adapter.grasped_object_name is None

    # Opening jaws releases cleanly
    adapter.release_grasp()
    assert env.gripper_target == 0.0
    assert adapter.grasped_object_name is None


def test_isaac_camera_provider_rgbd() -> None:
    env = _StubIsaacEnv()
    cam = IsaacCameraProvider(env)
    cam.sync_from_twin(env)
    assert env.render_calls == 1
    for fn in (cam.render_left, cam.render_right, cam.render_wrist, cam.render_overhead):
        fr = fn()
        assert fr is not None
        assert fr.rgb.shape == (60, 80, 3)
        assert fr.depth_m is not None and fr.depth_m.shape == (60, 80)
        assert fr.depth_source == "isaac_rtx_depth"
        assert isinstance(fr.extrinsics, PoseSE3)
    links = cam.get_robot_link_positions()
    assert len(links) == 3
