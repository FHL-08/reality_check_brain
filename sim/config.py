"""Metric scene, robot, camera, and physics configuration for the UR12e + Robotiq 2F-140 tabletop cell.

Coordinate convention (world / table frame, metres, Z-up):
- Origin (0, 0, 0): centre of the green Texas Hold'em mat on the top surface of the plywood workbench.
- +X: along the short axis of the mat, away from the robot pedestal (robot sits on the -X side of the mat).
- +Y: along the long axis of the mat (left/right across the table).
- +Z: vertically up from the tabletop surface.

Physical dimensions grounded against `environment_images/` (standard poker card 63.5 x 88.9 mm,
poker chip 39.0 mm diameter):
- Green mat: 0.90 m (Y) x 0.56 m (X), thickness 2.5 mm.
- Plywood workbench: 1.80 m (Y) x 0.90 m (X), top surface at Z = 0.0, table height 0.85 m.
- Solid robot pedestal: positioned adjacent to the -X table edge at X = -0.58 m, Y = 0.0 m,
  top mounting flange at Z = 0.0 m (flush with tabletop). UR12e has 1.30 m reach, so every point on the
  green mat (X in [-0.28, +0.28], Y in [-0.45, +0.45], max distance ~0.97 m from base) is comfortably
  inside the dexterity envelope without colliding with the overhead boom camera at Z = 1.05 m.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
GENERATED_DIR = ASSETS_DIR / "generated"
ROBOT_DIR = ASSETS_DIR / "robot"
ENV_IMAGES_DIR = REPO_ROOT / "environment_images"


@dataclass(frozen=True)
class TableConfig:
    size_x: float = 0.90        # depth across robot forward axis (m)
    size_y: float = 1.80        # width along workbench (m)
    thickness: float = 0.045    # plywood top + steel frame edge (m)
    height: float = 0.85        # floor to tabletop (m)
    mat_size_x: float = 0.56    # green felt mat short side (m)
    mat_size_y: float = 0.90    # green felt mat long side (m)
    mat_thickness: float = 0.0025
    # Pedestal next to the -X edge of the workbench (solid steel column + mounting plate)
    pedestal_pos: tuple[float, float, float] = (-0.58, 0.0, 0.0)
    pedestal_radius: float = 0.14


@dataclass(frozen=True)
class RobotConfig:
    ur_type: str = "ur12e"
    base_pos: tuple[float, float, float] = (-0.58, 0.0, 0.0)
    base_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Robotiq Wrist Camera spacer sits on tool0 (~22.5 mm thick); optical frame offset from tool0
    wrist_cam_spacer_thickness: float = 0.0225
    wrist_cam_offset_xyz: tuple[float, float, float] = (0.0, -0.056, 0.014)
    # Optical axis points along +Z of tool0 (looking down through the 2F-140 fingers)
    wrist_cam_offset_quat_wxyz: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0)
    # Default joint poses (radians) for UR12e: [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
    home_joints: tuple[float, ...] = (0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0)
    ready_joints: tuple[float, ...] = (0.0, -1.25, 1.65, -1.97, -1.5708, 0.0)
    inspect_joints: tuple[float, ...] = (0.0, -1.10, 1.35, -1.82, -1.5708, 0.0)
    low_grasp_joints: tuple[float, ...] = (0.0, -0.88, 1.72, -2.41, -1.5708, 0.0)
    # Robotiq 2F-140 finger_joint range (rad): 0.0 = fully open (140 mm), 0.70 = fully closed
    gripper_open_rad: float = 0.0
    gripper_closed_rad: float = 0.695


@dataclass(frozen=True)
class CameraSpec:
    name: str
    width: int = 640
    height: int = 480
    focal_length_mm: float = 18.0
    horizontal_aperture_mm: float = 20.955
    pos: tuple[float, float, float] = (0.0, 0.0, 1.05)
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PhysicsConfig:
    """High-accuracy PhysX settings (informed by dlsj/sim/twin/physics/params.json for small parts)."""
    sim_dt: float = 1.0 / 120.0
    decimation: int = 4                      # 30 Hz control step
    solver_position_iterations: int = 64     # critical so 2F-140 fingers don't sink into thin washers/bolts
    solver_velocity_iterations: int = 4
    max_depenetration_velocity: float = 20.0
    small_part_contact_offset: float = 0.001 # 1 mm contact offset for thin washers/cards
    small_part_rest_offset: float = 0.0
    # Friction parameters
    mat_static_friction: float = 0.65        # felt mat has higher friction than bare wood
    mat_dynamic_friction: float = 0.55
    table_static_friction: float = 0.25
    table_dynamic_friction: float = 0.20
    fastener_static_friction: float = 0.45
    fastener_dynamic_friction: float = 0.35
    gripper_pad_static_friction: float = 1.05
    gripper_pad_dynamic_friction: float = 0.95


@dataclass(frozen=True)
class SceneConfig:
    table: TableConfig = field(default_factory=TableConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    # Official 3-camera competition rig: wrist + left side + right side (two opposing oblique
    # cameras on the -Y and +Y workbench edges so the robot arm never occludes both views at once!)
    left_cam: CameraSpec = field(
        default_factory=lambda: CameraSpec(
            name="left",
            width=640,
            height=480,
            focal_length_mm=16.0,
            horizontal_aperture_mm=20.955,
            pos=(0.08, -0.68, 0.56),
            target=(0.0, 0.0, 0.02),
        )
    )
    right_cam: CameraSpec = field(
        default_factory=lambda: CameraSpec(
            name="right",
            width=640,
            height=480,
            focal_length_mm=16.0,
            horizontal_aperture_mm=20.955,
            pos=(0.08, 0.68, 0.56),
            target=(0.0, 0.0, 0.02),
        )
    )
    # Legacy top-down reference camera spec (retained for goal-image rendering & backward compatibility)
    overhead_cam: CameraSpec = field(
        default_factory=lambda: CameraSpec(
            name="overhead",
            width=640,
            height=480,
            focal_length_mm=16.0,
            horizontal_aperture_mm=20.955,
            pos=(0.06, 0.0, 1.08),
            target=(0.0, 0.0, 0.0),
        )
    )
    hero_views: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = field(
        default_factory=lambda: {
            "front_34": ((0.95, -1.10, 0.78), (-0.06, 0.0, 0.18)),
            "side": ((0.0, -1.30, 0.55), (-0.12, 0.0, 0.20)),
            "high": ((0.55, -0.55, 1.15), (-0.08, 0.0, 0.05)),
            "mat_closeup": ((0.42, -0.45, 0.38), (0.0, 0.0, 0.02)),
        }
    )
    # Counts of interactive items spawned on the green mat
    num_bolts: int = 6
    num_nuts: int = 6
    num_washers: int = 6
    num_cards: int = 12
    num_chip_stacks: int = 5
    chips_per_stack: int = 4
    include_deck: bool = True
    include_fixture: bool = True


DEFAULT_SCENE_CFG = SceneConfig()
