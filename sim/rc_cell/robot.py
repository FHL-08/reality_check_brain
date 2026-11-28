"""UR12e + Robotiq Wrist Camera + Robotiq 2F-140 importer and articulation controller."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

GRIPPER_MIMIC = {
    "finger_joint": 1.0,
    "left_inner_knuckle_joint": -1.0,
    "left_inner_finger_joint": 1.0,
    "right_outer_knuckle_joint": -1.0,
    "right_inner_knuckle_joint": -1.0,
    "right_inner_finger_joint": 1.0,
}


def import_robot_urdf(stage, urdf_path: Path, prim_path: str, cfg: dict) -> str:
    """Convert unified UR12e + Robotiq Wrist Cam + 2F-140 URDF to USD (Isaac Sim 6.2 API) and reference onto stage."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    usd_dir = urdf_path.parent / f"{urdf_path.stem}_usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    cached_usds = sorted(usd_dir.glob("*.usd*"))
    if cached_usds:
        output_usd_path = cached_usds[0]
    else:
        config = URDFImporterConfig(
            urdf_path=str(urdf_path),
            usd_path=str(usd_dir),
            fix_base=True,
            merge_fixed_joints=False,
            robot_type="Manipulator",
            run_asset_transformer=False,
        )
        output_usd_path = Path(URDFImporter(config).import_urdf())
    print(f"[robot] Referencing robot USD: {output_usd_path}", flush=True)

    robot_prim = stage.DefinePrim(prim_path, "Xform")
    robot_prim.GetReferences().AddReference(str(output_usd_path))
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"Failed to reference robot USD at {prim_path} ({output_usd_path})")

    # Place robot base
    base_pos = cfg["robot"]["base_pos"]
    xf = UsdGeom.Xformable(robot_prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, base_pos)))

    # Tune PhysX articulation solver iterations for stable 2F-140 linkage + small fastener contact
    phys = cfg["physics"]
    for p in stage.Traverse():
        if not str(p.GetPath()).startswith(prim_path):
            continue
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            art = PhysxSchema.PhysxArticulationAPI.Apply(p)
            art.CreateSolverPositionIterationCountAttr().Set(int(phys["solver_position_iterations"]))
            art.CreateSolverVelocityIterationCountAttr().Set(int(phys["solver_velocity_iterations"]))
            art.CreateEnabledSelfCollisionsAttr().Set(False)

        # Enable internal gravity compensation on UR12e + gripper links (matches real UR12e controller; prevents droop)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            prb.CreateDisableGravityAttr().Set(True)

        # Tune arm vs gripper joint drives (NOTE: USD angular DriveAPI stiffness/damping are in N*m/deg!)
        # Apply PhysxJointAPI armature & maxJointVelocity so low-inertia wrist & 2F-140 links stay rock-solid.
        if p.IsA(UsdPhysics.RevoluteJoint):
            jname = p.GetName()
            drive = UsdPhysics.DriveAPI.Get(p, "angular") or UsdPhysics.DriveAPI.Apply(p, "angular")
            drive.CreateTypeAttr().Set("force")
            pjoint = PhysxSchema.PhysxJointAPI.Apply(p)
            if jname in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"):
                drive.CreateStiffnessAttr().Set(400.0)
                drive.CreateDampingAttr().Set(40.0)
                drive.CreateMaxForceAttr().Set(330.0)
                pjoint.CreateArmatureAttr().Set(0.05)
                pjoint.CreateMaxJointVelocityAttr().Set(180.0)
            elif jname in ("wrist_1_joint", "wrist_2_joint", "wrist_3_joint"):
                drive.CreateStiffnessAttr().Set(160.0)
                drive.CreateDampingAttr().Set(16.0)
                drive.CreateMaxForceAttr().Set(56.0)
                pjoint.CreateArmatureAttr().Set(0.02)
                pjoint.CreateMaxJointVelocityAttr().Set(180.0)
            elif jname in GRIPPER_MIMIC:
                gcfg = cfg["robot"]["gripper"]
                drive.CreateStiffnessAttr().Set(float(gcfg["stiffness"]))
                drive.CreateDampingAttr().Set(float(gcfg["damping"]))
                drive.CreateMaxForceAttr().Set(float(gcfg["max_force"]))
                pjoint.CreateArmatureAttr().Set(0.01)
                pjoint.CreateMaxJointVelocityAttr().Set(120.0)

        # Disable collision on internal 2F-140 linkage bodies to prevent self-jamming; keep rubber pads + base active
        sp_low = str(p.GetPath()).lower()
        if any(k in sp_low for k in ("knuckle", "outer_finger", "inner_finger")) and "pad" not in sp_low and p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)

    # High-friction rubber material on 2F-140 finger pads
    _apply_finger_pad_physics(stage, prim_path, friction=float(cfg["robot"]["gripper"]["finger_pad_friction"]))
    return prim_path


def _apply_finger_pad_physics(stage, prim_path: str, friction: float = 1.4):
    from pxr import UsdGeom, UsdPhysics, UsdShade
    from sim.rc_cell.materials import bind_material, preview_material

    mat_path = "/World/PhysicsMaterials/RobotiqRubberPad"
    mat = UsdShade.Material.Define(stage, mat_path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction)
    pm.CreateDynamicFrictionAttr(friction * 0.9)
    pm.CreateRestitutionAttr(0.02)

    vis_pad_mat = preview_material(stage, "/World/Looks/RobotiqRubberPadVis", (34, 36, 40), roughness=0.78, metallic=0.02)

    for p in stage.Traverse():
        sp = str(p.GetPath())
        if sp.startswith(prim_path) and "pad" in sp.lower():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    mat, UsdShade.Tokens.weakerThanDescendants, "physics"
                )
            if p.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(vis_pad_mat, UsdShade.Tokens.strongerThanDescendants)


def attach_wrist_camera(stage, robot_prim_path: str, cfg: dict) -> str:
    """Attach the Robotiq Wrist Camera USD Camera prim to the wrist camera optical frame."""
    from pxr import Gf, UsdGeom

    wcfg = cfg["robot"]["wrist_camera"]
    # Find robotiq_wrist_cam_optical_frame or fallback to robotiq_wrist_cam_link / wrist_3_link
    parent_path = None
    for target_name in ("robotiq_wrist_cam_optical_frame", "robotiq_wrist_cam_link", "wrist_3_link"):
        for p in stage.Traverse():
            sp = str(p.GetPath())
            if sp.startswith(robot_prim_path) and p.GetName() == target_name:
                parent_path = sp
                break
        if parent_path:
            break
    if not parent_path:
        raise RuntimeError(f"Could not find wrist camera parent link under {robot_prim_path}")

    cam_path = f"{parent_path}/WristCamera"
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(float(wcfg["focal_length_mm"]))
    cam.CreateHorizontalApertureAttr(float(wcfg["horizontal_aperture_mm"]))
    cam.CreateVerticalApertureAttr(float(wcfg["vertical_aperture_mm"]))
    cam.CreateClippingRangeAttr(Gf.Vec2f(*map(float, wcfg["clipping_range"])))

    # USD cameras look along -Z, while tool0 / optical frame has +Z pointing forward along gripper.
    # Rotate 180 deg around X so camera -Z points along link +Z (straight between 2F-140 fingers).
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    if parent_path.endswith("wrist_3_link"):
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, wcfg["optical_offset_tool0_m"])))
    xf.AddRotateXOp().Set(180.0)
    return cam_path


class UR12eRobotiqController:
    """Clean joint-position controller for the UR12e + parallel Robotiq 2F-140."""

    def __init__(self, articulation, cfg: dict):
        self.art = articulation
        self.cfg = cfg
        self.dof_names = list(articulation.dof_names)
        self.arm_indices = [self.dof_names.index(n) for n in ARM_JOINTS if n in self.dof_names]
        self.gripper_indices = {
            n: self.dof_names.index(n) for n in GRIPPER_MIMIC if n in self.dof_names
        }
        self.home_arm = np.array(cfg["robot"]["home_joints_rad"], dtype=np.float32)
        self.closed_rad = float(cfg["robot"]["gripper"]["closed_rad"])
        self.open_rad = float(cfg["robot"]["gripper"]["max_opening_rad"])

    def _build_full_targets(self, arm_rad: np.ndarray, gripper_closed_frac: float) -> np.ndarray:
        """Build full DOF target vector from 6 arm angles + gripper_closed_frac in [0=open, 1=closed]."""
        targets = np.zeros(len(self.dof_names), dtype=np.float32)
        for idx, val in zip(self.arm_indices, arm_rad):
            targets[idx] = float(val)
        g_rad = self.open_rad + np.clip(float(gripper_closed_frac), 0.0, 1.0) * (self.closed_rad - self.open_rad)
        for name, idx in self.gripper_indices.items():
            targets[idx] = g_rad * GRIPPER_MIMIC[name]
        return targets

    def reset_to_home(self, gripper_closed_frac: float = 0.0):
        q = self._build_full_targets(self.home_arm, gripper_closed_frac)
        self.art.set_joint_positions(q)
        self.art.set_joint_velocities(np.zeros_like(q))
        self.set_targets(self.home_arm, gripper_closed_frac)

    def set_targets(self, arm_rad: np.ndarray, gripper_closed_frac: float):
        try:
            from isaacsim.core.utils.types import ArticulationAction
        except ImportError:
            from omni.isaac.core.utils.types import ArticulationAction

        q = self._build_full_targets(arm_rad, gripper_closed_frac)
        self.art.apply_action(ArticulationAction(joint_positions=q))

    def get_state(self) -> dict:
        q = np.asarray(self.art.get_joint_positions(), dtype=np.float32)
        qd = np.asarray(self.art.get_joint_velocities(), dtype=np.float32)
        arm_q = q[self.arm_indices]
        arm_qd = qd[self.arm_indices]
        f_idx = self.gripper_indices.get("finger_joint")
        g_frac = float((q[f_idx] - self.open_rad) / max(self.closed_rad - self.open_rad, 1e-6)) if f_idx is not None else 0.0
        return {"joint_pos": arm_q, "joint_vel": arm_qd, "gripper_closed": g_frac}
