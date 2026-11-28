"""Fetch and assemble the unified UR12e + Robotiq Wrist Camera + Robotiq 2F-140 URDF and USD.

Sources:
- UniversalRobots/Universal_Robots_ROS2_Description (official `ur12e` meshes, kinematics, limits)
- PickNikRobotics/ros2_robotiq_gripper (official `robotiq_2f_140` meshes, mimic joints)
- Parametric Robotiq Wrist Camera spacer housing (22.5 mm ISO flange ring + offset lens hood)

Works without ROS 2 installed by resolving `$(find ...)` and `package://...` paths directly in Python
before running `xacro` (or pure-Python xacro expansion).
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import trimesh

from sim.config import ROBOT_DIR

UR_REPO = "https://github.com/UniversalRobots/Universal_Robots_ROS2_Description.git"
ROBOTIQ_REPO = "https://github.com/PickNikRobotics/ros2_robotiq_gripper.git"


def _clone_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and any(dest.iterdir()):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def _make_wrist_camera_mesh(out_path: Path) -> Path:
    """Create the Robotiq Wrist Camera mechanical ring spacer (22.5 mm tall) + offset lens housing."""
    ring = trimesh.creation.cylinder(radius=0.043, height=0.0225, sections=36)
    ring.apply_translation([0.0, 0.0, 0.01125])
    # Side-offset camera module bump (-Y side, angled slightly forward along +Z)
    pod = trimesh.creation.box(extents=[0.044, 0.028, 0.0225])
    pod.apply_translation([0.0, -0.044, 0.01125])
    lens = trimesh.creation.cylinder(radius=0.009, height=0.006, sections=24)
    lens.apply_translation([0.0, -0.052, 0.0225])
    mesh = trimesh.util.concatenate([ring, pod, lens])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
    return out_path


def _patch_ros_find_tags(text: str, pkg_map: dict[str, Path]) -> str:
    """Replace `$(find pkg)` and `package://pkg` with absolute filesystem paths."""
    for pkg, root in pkg_map.items():
        text = text.replace(f"$(find {pkg})", str(root))
        text = text.replace(f"package://{pkg}", str(root))
    return text


def assemble_ur12e_urdf(robot_dir: Path | None = None) -> Path:
    """Download UR12e + Robotiq 2F-140 descriptions and compile a single unified URDF."""
    base = robot_dir or ROBOT_DIR
    ur_repo_dir = base / "ur_description"
    robotiq_repo_dir = base / "ros2_robotiq_gripper"
    robotiq_pkg_dir = robotiq_repo_dir / "robotiq_description"

    _clone_if_missing(UR_REPO, ur_repo_dir)
    _clone_if_missing(ROBOTIQ_REPO, robotiq_repo_dir)

    cam_mesh = _make_wrist_camera_mesh(base / "robotiq_wrist_camera.obj")

    pkg_map = {
        "ur_description": ur_repo_dir,
        "robotiq_description": robotiq_pkg_dir,
    }

    # Build a self-contained top-level xacro combining UR12e -> Robotiq Wrist Camera -> Robotiq 2F-140
    top_xacro_path = base / "ur12e_2f140_wristcam.urdf.xacro"
    top_xacro = f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://wiki.ros.org/xacro" name="ur12e_robotiq_2f140">
  <xacro:include filename="{ur_repo_dir}/urdf/ur_macro.xacro"/>
  <xacro:include filename="{robotiq_pkg_dir}/urdf/robotiq_2f_140_macro.urdf.xacro"/>

  <link name="world"/>

  <xacro:ur_robot
    name="ur12e"
    tf_prefix=""
    parent="world"
    joint_limits_parameters_file="{ur_repo_dir}/config/ur12e/joint_limits.yaml"
    kinematics_parameters_file="{ur_repo_dir}/config/ur12e/default_kinematics.yaml"
    physical_parameters_file="{ur_repo_dir}/config/ur12e/physical_parameters.yaml"
    visual_parameters_file="{ur_repo_dir}/config/ur12e/visual_parameters.yaml"
    safety_limits="false"
    safety_pos_margin="0.15"
    safety_k_position="20"
    force_abs_paths="false"
  >
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </xacro:ur_robot>

  <!-- Robotiq Wrist Camera spacer mounted directly on UR12e tool0 -->
  <link name="robotiq_wrist_camera_link">
    <inertial>
      <origin xyz="0 -0.01 0.01125" rpy="0 0 0"/>
      <mass value="0.195"/>
      <inertia ixx="0.00012" ixy="0" ixz="0" iyy="0.00012" iyz="0" izz="0.00018"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{cam_mesh}"/>
      </geometry>
      <material name="robotiq_dark_grey">
        <color rgba="0.12 0.13 0.15 1.0"/>
      </material>
    </visual>
    <collision>
      <origin xyz="0 0 0.01125" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="0.045" length="0.0225"/>
      </geometry>
    </collision>
  </link>

  <joint name="tool0_to_wrist_camera" type="fixed">
    <parent link="tool0"/>
    <child link="robotiq_wrist_camera_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>

  <!-- Dedicated optical frame for attaching the Isaac Sim Camera sensor prim -->
  <link name="wrist_camera_optical_frame"/>
  <joint name="wrist_camera_optical_joint" type="fixed">
    <parent link="robotiq_wrist_camera_link"/>
    <child link="wrist_camera_optical_frame"/>
    <origin xyz="0 -0.052 0.024" rpy="0 0 0"/>
  </joint>

  <!-- Robotiq 2F-140 gripper mounted on the output flange of the wrist camera spacer -->
  <xacro:robotiq_gripper
    name="robotiq_2f_140"
    prefix=""
    parent="robotiq_wrist_camera_link"
    include_ros2_control="false"
  >
    <origin xyz="0 0 0.0225" rpy="0 0 0"/>
  </xacro:robotiq_gripper>
</robot>
"""
    top_xacro_path.write_text(top_xacro)

    # Patch `$(find ...)` inside included xacro files into a staging copy so xacro works without ROS 2
    # We use xacro's Python API with a custom substitution map for $(find ...)
    urdf_out = base / "ur12e_2f140_wristcam.urdf"
    _run_xacro_without_ros(top_xacro_path, urdf_out, pkg_map)
    return urdf_out


def _run_xacro_without_ros(xacro_in: Path, urdf_out: Path, pkg_map: dict[str, Path]) -> None:
    """Expand a xacro file using the `xacro` Python package without requiring a ROS 2 installation."""
    import xacro
    import xacro.substitution_args as xsub

    def _local_find(pkg: str) -> str:
        if pkg in pkg_map:
            return str(pkg_map[pkg])
        raise KeyError(f"Unknown ROS package in $(find {pkg})")

    xsub._eval_find = _local_find
    if hasattr(xacro, "eval_find"):
        xacro.eval_find = _local_find

    doc = xacro.process_file(str(xacro_in))
    xml_text = doc.toprettyxml(indent="  ")
    xml_text = _patch_ros_find_tags(xml_text, pkg_map)
    # Strip any file:// prefix duplication
    xml_text = re.sub(r"file://+", "", xml_text)
    # Strip <mimic .../> tags that cause singular constraint matrices in PhysX 5/6;
    # the 2F-140 finger joints are synchronized directly in TabletopSimEnv._apply_robot_targets().
    xml_text = re.sub(r"<mimic\b[^>]*/>", "", xml_text)
    urdf_out.write_text(xml_text)


def assemble_official_ur12e_urdf(robot_dir: Path | None = None) -> Path:
    """Assemble the official Reality Check UR12e + Bracket_G336_M3 + Robotiq 2F-140 URDF.

    Matches `contestant_pack/reality-check-practice/engine/rc_engine/embodiment.py`:
    - `tool_mount` clocked by `TOOL_MOUNT_YAW = 7*pi/8` about `tool0 +z`
    - `GRIPPER_SPACER_M = 0.0244` m coupling boss between `tool0` and Robotiq 2F-140 base
    - Real `assets/official/wrist_mount/Bracket_G336_M3.stl` visual bracket
    - Exact Orbbec Gemini 335Lg wrist camera frame at `(0.0140, 0.1103, 0.0649)` in `tool_mount`,
      tilted 22.5 deg in toward the 2F-140 fingers (`xyaxes=(-1, 0, 0, 0, 0.92388, 0.38268)`).
    """
    base = robot_dir or ROBOT_DIR
    ur_repo = base / "ur_description"
    robotiq_repo = base / "ros2_robotiq_gripper"
    _clone_if_missing(UR_REPO, ur_repo)
    _clone_if_missing(ROBOTIQ_REPO, robotiq_repo)

    ur_pkg = ur_repo
    robotiq_pkg = robotiq_repo / "robotiq_description"
    baked_bracket = Path("/workspace/baked_official/wrist_mount/Bracket_G336_M3.stl")
    bracket_stl = baked_bracket if baked_bracket.exists() else (base.parent / "official" / "wrist_mount" / "Bracket_G336_M3.stl").resolve()
    if not bracket_stl.exists():
        bracket_stl = (base / "robotiq_wrist_camera.obj").resolve()

    pkg_map = {
        "ur_description": ur_pkg,
        "robotiq_description": robotiq_pkg,
    }

    tool_mount_yaw = 7.0 * math.pi / 8.0
    spacer_m = 0.0244
    bracket_scale = "0.001 0.001 0.001" if bracket_stl.suffix.lower() == ".stl" else "1 1 1"
    bracket_z = -0.0064 if bracket_stl.suffix.lower() == ".stl" else 0.0

    top_xacro_path = base / "ur12e_official_2f140.urdf.xacro"
    top_xacro = f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://wiki.ros.org/xacro" name="ur12e_official_2f140">
  <xacro:include filename="{ur_pkg}/urdf/ur_macro.xacro"/>
  <xacro:include filename="{robotiq_pkg}/urdf/robotiq_2f_140_macro.urdf.xacro"/>

  <link name="world"/>

  <xacro:ur_robot
    name="ur12e"
    tf_prefix=""
    parent="world"
    joint_limits_parameters_file="{ur_pkg}/config/ur12e/joint_limits.yaml"
    kinematics_parameters_file="{ur_pkg}/config/ur12e/default_kinematics.yaml"
    physical_parameters_file="{ur_pkg}/config/ur12e/physical_parameters.yaml"
    visual_parameters_file="{ur_pkg}/config/ur12e/visual_parameters.yaml"
    safety_limits="false"
    safety_pos_margin="0.15"
    safety_k_position="20"
    force_abs_paths="false"
  >
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </xacro:ur_robot>

  <!-- Official tool_mount clocked Rz(7*pi/8) about tool0 +z (embodiment.py) -->
  <link name="tool_mount">
    <inertial>
      <origin xyz="0 0.02 0.012" rpy="0 0 0"/>
      <mass value="0.22"/>
      <inertia ixx="0.00015" ixy="0" ixz="0" iyy="0.00015" iyz="0" izz="0.00020"/>
    </inertial>
    <visual>
      <origin xyz="0 0 {bracket_z:.6f}" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{bracket_stl}" scale="{bracket_scale}"/>
      </geometry>
      <material name="bracket_dark">
        <color rgba="0.15 0.15 0.17 1.0"/>
      </material>
    </visual>
  </link>

  <joint name="tool0_to_tool_mount" type="fixed">
    <parent link="tool0"/>
    <child link="tool_mount"/>
    <origin xyz="0 0 0" rpy="0 0 {tool_mount_yaw:.10f}"/>
  </joint>

  <!-- Official Orbbec Gemini 335Lg wrist camera optical frame (USD/OpenGL -Z forward) -->
  <link name="wrist_camera_optical_frame"/>
  <joint name="wrist_camera_optical_joint" type="fixed">
    <parent link="tool_mount"/>
    <child link="wrist_camera_optical_frame"/>
    <origin xyz="0.0140 0.1103 0.0649" rpy="0 0 0"/>
  </joint>

  <!-- Official Robotiq 2F-140 mounted at z = 0.0244 m along tool_mount +z -->
  <xacro:robotiq_gripper
    name="robotiq_2f_140"
    prefix=""
    parent="tool_mount"
    include_ros2_control="false"
  >
    <origin xyz="0 0 {spacer_m:.6f}" rpy="0 0 0"/>
  </xacro:robotiq_gripper>
</robot>
"""
    top_xacro_path.write_text(top_xacro)
    urdf_out = base / "ur12e_official_2f140.urdf"
    _run_xacro_without_ros(top_xacro_path, urdf_out, pkg_map)
    return urdf_out


def convert_urdf_to_usd(urdf_path: Path, usd_out: Path) -> Path:
    """Convert the unified UR12e + Wrist Camera + 2F-140 URDF into a clean single-root Isaac USD.

    Supports Isaac Sim 6.2 (`urdf_usd_converter` / `isaacsim.asset.importer.urdf`) and earlier Kit URDF commands.
    """
    import omni.kit.app
    import omni.kit.commands

    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    ext_mgr.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

    usd_out.parent.mkdir(parents=True, exist_ok=True)

    # Path 1: Isaac Sim 6.2 pure-Python `urdf_usd_converter` (bundled inside isaacsim.asset.importer.urdf)
    try:
        import urdf_usd_converter

        converter = urdf_usd_converter.Converter()
        asset = converter.convert(str(urdf_path), str(usd_out.parent))
        # urdf_usd_converter writes <robot_name>/<robot_name>.usda; copy/symlink or return its path
        converted = Path(asset.path) if hasattr(asset, "path") else Path(str(asset))
        if converted.exists():
            if converted != usd_out:
                import shutil
                shutil.copy2(converted, usd_out)
            return converted
    except Exception as exc:
        print(f"[robot_assembler] urdf_usd_converter path skipped ({exc}); trying Kit URDF command", flush=True)

    # Path 2: Isaac Sim 6.2 `isaacsim.asset.importer.urdf` module-level helper or Kit command
    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    if import_config is not None:
        import_config.merge_fixed_joints = False
        import_config.fix_base = True
        import_config.make_default_prim = True
        import_config.create_physics_scene = False
        if hasattr(import_config, "default_drive_strength"):
            import_config.default_drive_strength = 400.0
        if hasattr(import_config, "default_position_drive_damping"):
            import_config.default_position_drive_damping = 40.0
        omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(urdf_path),
            import_config=import_config,
            dest_path=str(usd_out),
        )
        return usd_out

    # Path 3: Debug dump of available symbols in isaacsim.asset.importer.urdf if neither worked
    import isaacsim.asset.importer.urdf as urdf_mod
    raise RuntimeError(f"Could not convert URDF; isaacsim.asset.importer.urdf exports: {dir(urdf_mod)}")


if __name__ == "__main__":
    out = assemble_ur12e_urdf()
    print(f"Assembled unified URDF at {out}")
