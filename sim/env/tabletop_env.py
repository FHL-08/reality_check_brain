"""Photorealistic interactive Isaac Sim / Isaac Lab tabletop environment.

Combines:
- Plywood workbench + stainless-steel edge + green Texas Hold'em felt mat (PBR albedo + normal maps)
- Solid steel robot pedestal next to the table + UR12e + Robotiq Wrist Camera + Robotiq 2F-140
- Interactive rigid-body metric fasteners (M6/M8/M10 hex bolts, hex nuts, flat washers) + fixture plate
- Interactive rigid-body poker clutter (cards, deck, red/blue/white poker chip stacks)
- Overhead boom camera + Robotiq Wrist Camera + selectable Hero camera
- High-iteration PhysX contact settings (64 pos / 4 vel iterations) + ISP camera post-processing
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim.assets.fasteners import FastenerSpec, build_all_fasteners
from sim.assets.poker_props import build_all_poker_props
from sim.assets.robot_assembler import assemble_ur12e_urdf, convert_urdf_to_usd
from sim.config import DEFAULT_SCENE_CFG, ENV_IMAGES_DIR, GENERATED_DIR, ROBOT_DIR, SceneConfig
from sim.sensors.isp import apply_isp
from sim.visuals.lighting import LightingPreset, configure_rtx_render_settings, spawn_makerspace_lighting
from sim.visuals.materials import build_material_library
from sim.visuals.real_photo_pipeline import build_real_scene_textures

ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


@dataclass
class SpawnedBody:
    name: str
    kind: str
    prim_path: str
    radius_m: float
    height_m: float


def _look_at_quat_xyzw(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Return OpenGL-convention camera orientation quaternion (w, x, y, z) -> (x, y, z, w) looking from eye to target."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    forward = t - e
    forward /= np.linalg.norm(forward) + 1e-12
    up_ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, up_ref)) > 0.99:
        up_ref = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up_ref)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, forward)
    # OpenGL camera looks along -Z, with +X right, +Y up
    R = np.column_stack([right, up, -forward])
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


def _bind_material(prim, material) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _create_uv_quad_mesh(stage, prim_path: str, size_x: float, size_y: float, z_pos: float) -> Any:
    """Create a horizontal textured quad with clean [0, 1] UV coordinates."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    hx, hy = size_x * 0.5, size_y * 0.5
    pts = [
        Gf.Vec3f(-hx, -hy, z_pos),
        Gf.Vec3f(hx, -hy, z_pos),
        Gf.Vec3f(hx, hy, z_pos),
        Gf.Vec3f(-hx, hy, z_pos),
    ]
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 1), Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1)]))
    return mesh.GetPrim()


def _import_obj_as_usd_mesh(stage, prim_path: str, obj_path: Path) -> Any:
    """Load a trimesh OBJ directly into a USD Mesh prim with normals and UVs."""
    import trimesh
    from pxr import Gf, Sdf, UsdGeom, Vt

    loaded = trimesh.load(str(obj_path), force="mesh")
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    verts = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in loaded.vertices]
    faces = loaded.faces
    mesh.CreatePointsAttr(verts)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).astype(int).tolist())
    if loaded.vertex_normals is not None and len(loaded.vertex_normals) == len(verts):
        norms = [Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in loaded.vertex_normals]
        mesh.CreateNormalsAttr(norms)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    # Planar top-down UVs so card textures map cleanly onto card top faces
    bounds = loaded.bounds
    span = np.maximum(bounds[1] - bounds[0], 1e-6)
    uvs = [
        Gf.Vec2f(float((v[0] - bounds[0][0]) / span[0]), float((v[1] - bounds[0][1]) / span[1]))
        for v in loaded.vertices
    ]
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray(uvs))
    return mesh.GetPrim()


class TabletopSimEnv:
    """Interactive photorealistic Isaac Sim environment for UR12e + Robotiq 2F-140 + fasteners + poker clutter."""

    def __init__(
        self,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        aa_op: int = 4,
        hero_view: str = "front_34",
        use_isp: bool = True,
    ):
        self.cfg = cfg
        self.aa_op = aa_op
        self.hero_view = hero_view
        self.use_isp = use_isp
        self.rng = np.random.default_rng(0)

        # Ensure generated fastener, poker, and real-photo textures exist
        self.fastener_specs: list[FastenerSpec] = build_all_fasteners(GENERATED_DIR)
        self.poker_manifest: dict = build_all_poker_props(GENERATED_DIR)
        if ENV_IMAGES_DIR.exists() and any(ENV_IMAGES_DIR.glob("*.jpeg")):
            real_tex = build_real_scene_textures(ENV_IMAGES_DIR, GENERATED_DIR)
            self.poker_manifest.update(real_tex)

        # Assemble unified UR12e + Robotiq Wrist Camera + 2F-140 URDF -> USD
        urdf_path = assemble_ur12e_urdf(ROBOT_DIR)
        self.robot_usd = ROBOT_DIR / "ur12e_2f140_wristcam_v2.usd"
        if not self.robot_usd.exists():
            self.robot_usd = convert_urdf_to_usd(urdf_path, self.robot_usd)

        # Isaac Sim / USD stage setup
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation

        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=cfg.physics.sim_dt,
            rendering_dt=cfg.physics.sim_dt * cfg.physics.decimation,
        )
        self.stage = omni.usd.get_context().get_stage()

        configure_rtx_render_settings(aa_op=self.aa_op)
        self._configure_physx_scene()
        spawn_makerspace_lighting(self.stage, LightingPreset(aa_op=self.aa_op))
        self.materials = build_material_library(self.stage, self.poker_manifest)
        self.phys_materials = self._build_physics_materials()

        self._build_static_environment()
        self._spawn_robot()
        self.bodies: list[SpawnedBody] = []
        self._spawn_interactive_objects()
        self._setup_cameras()

        self.world.reset()
        self.robot = SingleArticulation(prim_path="/World/UR12e")
        self.robot.initialize()
        self._configure_robot_drives()

        self.arm_targets = np.array(cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0  # 0.0 = open, 1.0 = closed
        self.last_step_ms = 0.0
        self.step_count = 0

        self.reset(seed=0)

    def _configure_physx_scene(self) -> None:
        """Apply NVIDIA Isaac Lab Factory/IndustReal PhysX 6.2 scene settings (TGS solver, CCD, high iterations)."""
        from pxr import PhysxSchema, UsdPhysics

        scene_prim = None
        for prim in self.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene_prim = prim
                break
        if scene_prim is None:
            scene_prim = UsdPhysics.Scene.Define(self.stage, "/physicsScene").GetPrim()

        ps = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        for method_name, val in [
            ("CreateSolverTypeAttr", "TGS"),
            ("CreateEnableStabilizationAttr", True),
            ("CreateEnableCCDAttr", True),
            ("CreateBounceThresholdAttr", 0.2),
            ("CreateFrictionOffsetThresholdAttr", 0.01),
            ("CreateFrictionCorrelationDistanceAttr", 0.00625),
            ("CreateMinPositionIterationCountAttr", 32),
            ("CreateMaxPositionIterationCountAttr", 192),
            ("CreateMinVelocityIterationCountAttr", 1),
            ("CreateMaxVelocityIterationCountAttr", 4),
        ]:
            fn = getattr(ps, method_name, None)
            if fn is not None:
                fn(val)

    def _build_physics_materials(self) -> dict[str, object]:
        """Create bound UsdPhysics + PhysxMaterialAPI materials for felt, wood, fasteners, and compliant gripper pads."""
        from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        UsdGeom.Scope.Define(self.stage, "/World/PhysicsMaterials")
        p = self.cfg.physics
        specs = {
            "felt_mat": (p.mat_static_friction, p.mat_dynamic_friction, 0.0, "average", None, None),
            "wood_table": (p.table_static_friction, p.table_dynamic_friction, 0.0, "min", None, None),
            "fastener": (p.fastener_static_friction, p.fastener_dynamic_friction, 0.05, "max", None, None),
            "poker_prop": (0.40, 0.32, 0.04, "average", None, None),
            "gripper_pad": (p.gripper_pad_static_friction, p.gripper_pad_dynamic_friction, 0.0, "average", 12000.0, 80.0),
        }
        out = {}
        for name, (sf, df, rest, comb, k_comp, d_comp) in specs.items():
            mat = UsdShade.Material.Define(self.stage, f"/World/PhysicsMaterials/{name}")
            prim = mat.GetPrim()
            pm = UsdPhysics.MaterialAPI.Apply(prim)
            pm.CreateStaticFrictionAttr(float(sf))
            pm.CreateDynamicFrictionAttr(float(df))
            pm.CreateRestitutionAttr(float(rest))
            pxm = PhysxSchema.PhysxMaterialAPI.Apply(prim)
            if hasattr(pxm, "CreateFrictionCombineModeAttr"):
                pxm.CreateFrictionCombineModeAttr(comb)
            if k_comp is not None and d_comp is not None:
                if hasattr(pxm, "CreateCompliantContactStiffnessAttr"):
                    pxm.CreateCompliantContactStiffnessAttr(float(k_comp))
                if hasattr(pxm, "CreateCompliantContactDampingAttr"):
                    pxm.CreateCompliantContactDampingAttr(float(d_comp))
            out[name] = mat
        return out

    @staticmethod
    def _bind_physics_material(prim, phys_mat) -> None:
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def _build_static_environment(self) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        t = self.cfg.table
        # Floor (physics collider only; visual hidden so the 3D Gaussian Splat room floor shows cleanly)
        floor = UsdGeom.Cube.Define(self.stage, "/World/Floor")
        floor.GetSizeAttr().Set(1.0)
        fxf = UsdGeom.Xformable(floor.GetPrim())
        fxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -t.height - 0.025))
        fxf.AddScaleOp().Set(Gf.Vec3f(6.0, 6.0, 0.05))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        floor.GetPurposeAttr().Set(UsdGeom.Tokens.guide)

        # Plywood workbench top (top surface at Z = 0.0)
        bench = UsdGeom.Cube.Define(self.stage, "/World/Workbench")
        bench.GetSizeAttr().Set(1.0)
        bxf = UsdGeom.Xformable(bench.GetPrim())
        bxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -t.thickness * 0.5))
        bxf.AddScaleOp().Set(Gf.Vec3f(t.size_x, t.size_y, t.thickness))
        UsdPhysics.CollisionAPI.Apply(bench.GetPrim())
        self._bind_physics_material(bench.GetPrim(), self.phys_materials["wood_table"])
        _bind_material(bench.GetPrim(), self.materials["steel_edge"])

        # Textured plywood top skin quad (0.2 mm above bench box)
        ply_prim = _create_uv_quad_mesh(self.stage, "/World/WorkbenchTop", t.size_x - 0.02, t.size_y - 0.02, 0.0002)
        _bind_material(ply_prim, self.materials["plywood"])

        # Green Texas Hold'em felt mat (thin physics box + textured top quad)
        mat_box = UsdGeom.Cube.Define(self.stage, "/World/GreenMatCollider")
        mat_box.GetSizeAttr().Set(1.0)
        mxf = UsdGeom.Xformable(mat_box.GetPrim())
        mxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, t.mat_thickness * 0.5))
        mxf.AddScaleOp().Set(Gf.Vec3f(t.mat_size_x, t.mat_size_y, t.mat_thickness))
        UsdPhysics.CollisionAPI.Apply(mat_box.GetPrim())
        self._bind_physics_material(mat_box.GetPrim(), self.phys_materials["felt_mat"])
        mat_box.GetPurposeAttr().Set(UsdGeom.Tokens.guide)

        mat_vis = _create_uv_quad_mesh(
            self.stage, "/World/GreenMatVisual", t.mat_size_x, t.mat_size_y, t.mat_thickness + 0.0002
        )
        _bind_material(mat_vis, self.materials["felt_mat"])

        # Solid steel robot pedestal beside the -X edge of the table (5 mm clearance below UR12e base)
        ped = UsdGeom.Cylinder.Define(self.stage, "/World/RobotPedestal")
        ped.CreateRadiusAttr(t.pedestal_radius)
        ped.CreateHeightAttr(t.height)
        pxf = UsdGeom.Xformable(ped.GetPrim())
        pxf.AddTranslateOp().Set(Gf.Vec3d(t.pedestal_pos[0], t.pedestal_pos[1], -t.height * 0.5 - 0.005))
        UsdPhysics.CollisionAPI.Apply(ped.GetPrim())
        _bind_material(ped.GetPrim(), self.materials["pedestal"])

        # Articulated black anodized overhead camera boom stand (modeled from environment_images/)
        self._build_overhead_camera_stand()

        # Build clean 3D makerspace room modeled after environment_images/ (zero humans, wires, or splat floaters)
        from sim.visuals.makerspace_room import build_makerspace_room

        build_makerspace_room(self.stage, self.materials, table_height=self.cfg.table.height)
        self.splat_backdrop = None

    def _build_overhead_camera_stand(self) -> None:
        """Build the black articulated floor-standing overhead camera boom stand seen in `environment_images/`."""
        from pxr import Gf, UsdGeom

        UsdGeom.Xform.Define(self.stage, "/World/OverheadCameraStand")
        m_black = self.materials["steel_dark"]
        m_silver = self.materials["aluminum"]
        m_body = self.materials["pedestal"]

        def _box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float], mat, rot_y: float = 0.0, rot_z: float = 0.0) -> None:
            c = UsdGeom.Cube.Define(self.stage, f"/World/OverheadCameraStand/{name}")
            c.GetSizeAttr().Set(1.0)
            xf = UsdGeom.Xformable(c.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            if abs(rot_z) > 1e-3:
                xf.AddRotateZOp().Set(float(rot_z))
            if abs(rot_y) > 1e-3:
                xf.AddRotateYOp().Set(float(rot_y))
            xf.AddScaleOp().Set(Gf.Vec3f(*size))
            _bind_material(c.GetPrim(), mat)

        def _cyl(name: str, pos: tuple[float, float, float], radius: float, height: float, mat, rot_x: float = 0.0, rot_y: float = 0.0, rot_z: float = 0.0) -> None:
            c = UsdGeom.Cylinder.Define(self.stage, f"/World/OverheadCameraStand/{name}")
            c.CreateRadiusAttr(float(radius))
            c.CreateHeightAttr(float(height))
            xf = UsdGeom.Xformable(c.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            if abs(rot_z) > 1e-3:
                xf.AddRotateZOp().Set(float(rot_z))
            if abs(rot_y) > 1e-3:
                xf.AddRotateYOp().Set(float(rot_y))
            if abs(rot_x) > 1e-3:
                xf.AddRotateXOp().Set(float(rot_x))
            _bind_material(c.GetPrim(), mat)

        t = self.cfg.table
        z_floor = -t.height  # -0.85 m
        sx = t.size_x * 0.5 + 0.045  # +0.495 m (just outside +X steel edge of workbench)
        sy = 0.0

        # 1. Grounded floor tripod base (3 legs angling DOWNWARD from center hub to rubber feet on z_floor)
        z_hub = z_floor + 0.16
        _cyl("TripodHub", (sx, sy, z_hub), 0.024, 0.10, m_black)
        foot_r = 0.28
        z_foot = z_floor + 0.010
        leg_len = math.hypot(foot_r, z_hub - z_foot)
        leg_tilt_deg = -math.degrees(math.atan2(foot_r, z_hub - z_foot))  # negative Y tilt slopes outer end DOWN
        for i, deg in enumerate([0.0, 120.0, 240.0]):
            rad = math.radians(deg)
            fx = sx + foot_r * math.cos(rad)
            fy = sy + foot_r * math.sin(rad)
            _cyl(f"TripodLeg_{i}", (0.5 * (sx + fx), 0.5 * (sy + fy), 0.5 * (z_hub + z_foot)), 0.010, leg_len, m_black, rot_y=leg_tilt_deg, rot_z=deg)
            _cyl(f"TripodFoot_{i}", (fx, fy, z_floor + 0.008), 0.016, 0.016, m_body)

        # 2. Lower vertical stand column (floor hub -> lower hinge bracket at z=0.06m)
        z_low_hinge = 0.06
        col_h = z_low_hinge - z_hub
        _cyl("LowerColumn", (sx, sy, z_hub + col_h * 0.5), 0.013, col_h, m_black)

        # Table-edge stabilizer C-clamp gripping the +X workbench frame
        _box("TableClampBody", (sx - 0.025, sy, -t.thickness * 0.5), (0.065, 0.048, t.thickness + 0.024), m_black)
        _cyl("TableClampKnob", (sx + 0.028, sy, -t.thickness * 0.5), 0.016, 0.022, m_black, rot_y=90.0)

        # 3. Articulated dual-bar scissor column (lower hinge -> upper elbow at z=0.62m)
        z_elbow = 0.62
        arm_h = z_elbow - z_low_hinge
        _box("LowerHingeBracket", (sx, sy, z_low_hinge), (0.056, 0.026, 0.058), m_black)
        _cyl("LowerPivotPin", (sx, sy, z_low_hinge), 0.005, 0.032, m_silver, rot_x=90.0)
        _box("ScissorBarFront", (sx - 0.015, sy, z_low_hinge + arm_h * 0.5), (0.013, 0.014, arm_h), m_black)
        _box("ScissorBarBack", (sx + 0.015, sy, z_low_hinge + arm_h * 0.5), (0.013, 0.014, arm_h), m_black)
        _cyl("TensionSpring", (sx + 0.028, sy, z_low_hinge + 0.14), 0.006, 0.18, m_silver)

        # Upper elbow hinge bracket + silver pivot bolts + tightening knob
        _box("ElbowBracket", (sx, sy, z_elbow), (0.064, 0.028, 0.068), m_black)
        _cyl("ElbowPivotPin_0", (sx - 0.014, sy, z_elbow + 0.014), 0.0055, 0.034, m_silver, rot_x=90.0)
        _cyl("ElbowPivotPin_1", (sx + 0.014, sy, z_elbow - 0.014), 0.0055, 0.034, m_silver, rot_x=90.0)
        _cyl("ElbowKnob", (sx, sy - 0.028, z_elbow), 0.016, 0.020, m_black, rot_x=90.0)

        # 4. Diagonal upper boom arm from elbow (sx, 0, 0.62) to overhead camera mount (0.06, 0, 1.135)
        cam_x, cam_y = self.cfg.overhead_cam.pos[0], self.cfg.overhead_cam.pos[1]
        z_mount = self.cfg.overhead_cam.pos[2] + 0.055  # 1.135 m (clears overhead camera optical center at 1.08 m)
        dx = cam_x - sx
        dz = z_mount - z_elbow
        boom_len = math.hypot(dx, dz)
        boom_angle_deg = math.degrees(math.atan2(dx, dz))  # negative Y rotation tilts +Z toward -X
        mid_x = 0.5 * (sx + cam_x)
        mid_z = 0.5 * (z_elbow + z_mount)
        _box("UpperBoomArm", (mid_x, sy, mid_z), (0.016, 0.016, boom_len), m_black, rot_y=boom_angle_deg)

        # 5. Swivel ball-head clamp + black overhead camera body & lens (strictly above z=1.08m)
        _cyl("BallHeadMount", (cam_x, cam_y, z_mount - 0.008), 0.014, 0.028, m_black)
        _box("OverheadCamBody", (cam_x, cam_y, z_mount - 0.024), (0.034, 0.092, 0.026), m_body)
        _cyl("OverheadCamLens", (cam_x, cam_y, z_mount - 0.040), 0.011, 0.010, m_black)

    def _spawn_robot(self) -> None:
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        robot_prim = self.stage.DefinePrim("/World/UR12e", "Xform")
        robot_prim.GetReferences().AddReference(str(self.robot_usd))
        rxf = UsdGeom.Xformable(robot_prim)
        rxf.ClearXformOpOrder()
        rxf.AddTranslateOp().Set(Gf.Vec3d(*self.cfg.robot.base_pos))
        w, x, y, z = self.cfg.robot.base_quat_wxyz
        rxf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))

        # Disable self-collisions & tune articulation solver before world.reset()
        art = PhysxSchema.PhysxArticulationAPI.Apply(robot_prim)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(self.cfg.physics.solver_position_iterations)
        art.CreateSolverVelocityIterationCountAttr(self.cfg.physics.solver_velocity_iterations)

        # Ensure base_link is fixed to world, all links have safe non-singular inertias, and drives are stable
        base_link_path = None
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if not p.startswith("/World/UR12e"):
                continue
            if p.endswith("/base_link") or p.endswith("/base_link_inertia"):
                base_link_path = p if base_link_path is None else base_link_path
            if "finger_pad" in p and prim.HasAPI(UsdPhysics.CollisionAPI):
                self._bind_physics_material(prim, self.phys_materials["gripper_pad"])
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                m_api = UsdPhysics.MassAPI.Apply(prim)
                m_val = m_api.GetMassAttr().Get()
                if m_val is None or m_val < 0.05:
                    m_api.CreateMassAttr(0.05)
                diag = m_api.GetDiagonalInertiaAttr().Get()
                if diag is None or min(diag) < 1e-4:
                    m_api.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
            if prim.IsA(UsdPhysics.RevoluteJoint):
                jname = prim.GetName()
                drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
                is_arm = jname in ARM_JOINT_NAMES
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(400.0 if is_arm else 10.0)
                drive.CreateDampingAttr(40.0 if is_arm else 1.5)
                drive.CreateMaxForceAttr(330.0 if is_arm else 25.0)

        if base_link_path is not None:
            fix = UsdPhysics.FixedJoint.Define(self.stage, "/World/UR12eFixedBase")
            fix.CreateBody1Rel().SetTargets([base_link_path])

    def _configure_robot_drives(self) -> None:
        """Identify UR12e + 2F-140 DOF indices and apply explicit controller PD gains."""
        dof_names = list(self.robot.dof_names or [])
        self.arm_dof_indices = [dof_names.index(j) for j in ARM_JOINT_NAMES if j in dof_names]
        # Official PickNikRobotics robotiq_2f_140.xacro mimic multipliers relative to `finger_joint`
        mimic_2f140 = {
            "finger_joint": 1.0,
            "right_outer_knuckle_joint": -1.0,
            "left_inner_knuckle_joint": -1.0,
            "right_inner_knuckle_joint": -1.0,
            "left_inner_finger_joint": 1.0,
            "right_inner_finger_joint": 1.0,
        }
        self.gripper_dof_signs = []
        for i, n in enumerate(dof_names):
            if n in mimic_2f140:
                self.gripper_dof_signs.append((i, mimic_2f140[n]))
        self.gripper_dof_indices = [i for i, _ in self.gripper_dof_signs]
        self.all_dof_names = dof_names

        if dof_names:
            kp = np.full(len(dof_names), 10.0, dtype=np.float32)
            kd = np.full(len(dof_names), 1.5, dtype=np.float32)
            for idx in self.arm_dof_indices:
                kp[idx] = 400.0
                kd[idx] = 40.0
            self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)

    def _spawn_rigid_mesh(
        self,
        prim_path: str,
        obj_path: Path,
        mass_kg: float,
        material_key: str,
        use_sdf: bool = False,
    ) -> None:
        from pxr import PhysxSchema, UsdPhysics

        prim = _import_obj_as_usd_mesh(self.stage, prim_path, obj_path)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(mass_kg))

        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        if use_sdf:
            # NVIDIA Factory/IndustReal SDF collision for hollow nuts, washers, and machined fixture
            mesh_col.CreateApproximationAttr("sdf")
            sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
            if hasattr(sdf_api, "CreateSdfResolutionAttr"):
                sdf_api.CreateSdfResolutionAttr(256)
        else:
            mesh_col.CreateApproximationAttr("convexHull")

        pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        pcol.CreateContactOffsetAttr(self.cfg.physics.small_part_contact_offset)
        pcol.CreateRestOffsetAttr(self.cfg.physics.small_part_rest_offset)

        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        prb.CreateSolverPositionIterationCountAttr(self.cfg.physics.solver_position_iterations)
        prb.CreateSolverVelocityIterationCountAttr(self.cfg.physics.solver_velocity_iterations)
        prb.CreateMaxDepenetrationVelocityAttr(self.cfg.physics.max_depenetration_velocity)
        prb.CreateEnableCCDAttr(True)

        pmat_key = "fastener" if material_key in ("steel_zinc", "steel_dark", "brass", "aluminum") else "poker_prop"
        self._bind_physics_material(prim, self.phys_materials[pmat_key])
        _bind_material(prim, self.materials[material_key])

    def _spawn_interactive_objects(self) -> None:
        from pxr import UsdGeom

        UsdGeom.Xform.Define(self.stage, "/World/Objects")
        by_kind: dict[str, list[FastenerSpec]] = {"bolt": [], "nut": [], "washer": [], "fixture": []}
        for s in self.fastener_specs:
            by_kind[s.kind].append(s)

        # 1. Bolts, nuts, washers (loose competition fasteners)
        for kind, count in [("bolt", self.cfg.num_bolts), ("nut", self.cfg.num_nuts), ("washer", self.cfg.num_washers)]:
            pool = by_kind[kind]
            for i in range(count):
                spec = pool[i % len(pool)]
                p = f"/World/Objects/{kind}_{i}"
                self._spawn_rigid_mesh(
                    p, Path(spec.mesh_path), spec.mass_kg, spec.material, use_sdf=(kind in ("nut", "washer"))
                )
                self.bodies.append(SpawnedBody(f"{kind}_{i}", kind, p, spec.radius_m, spec.height_m))

        # 2. Machined fixture plate
        if self.cfg.include_fixture and by_kind["fixture"]:
            fspec = by_kind["fixture"][0]
            p = "/World/Objects/fixture_plate"
            self._spawn_rigid_mesh(p, Path(fspec.mesh_path), fspec.mass_kg, fspec.material, use_sdf=True)
            self.bodies.append(SpawnedBody("fixture_plate", "fixture", p, fspec.radius_m, fspec.height_m))

        # 3. Interactive playing cards
        card_obj = Path(self.poker_manifest["card_mesh"])
        n_tex = len(self.poker_manifest["card_textures"])
        for i in range(self.cfg.num_cards):
            p = f"/World/Objects/card_{i}"
            self._spawn_rigid_mesh(p, card_obj, 0.0025, f"card_{i % n_tex}", use_sdf=False)
            self.bodies.append(SpawnedBody(f"card_{i}", "card", p, 0.052, 0.0012))

        # 4. Red card deck
        if self.cfg.include_deck:
            p = "/World/Objects/card_deck"
            self._spawn_rigid_mesh(p, Path(self.poker_manifest["deck_mesh"]), 0.095, "card_deck", use_sdf=False)
            self.bodies.append(SpawnedBody("card_deck", "deck", p, 0.055, 0.018))

        # 4b. 4 real 3D laminated ArUco marker cards (interactable rigid bodies at mat corners)
        aruco_obj = Path(self.poker_manifest["aruco_mesh"])
        for i in range(len(self.poker_manifest.get("aruco_textures", []))):
            p = f"/World/Objects/aruco_{i}"
            self._spawn_rigid_mesh(p, aruco_obj, 0.004, f"aruco_{i}", use_sdf=False)
            self.bodies.append(SpawnedBody(f"aruco_{i}", "aruco", p, 0.048, 0.0012))

        # 5. Interactive poker chip stacks (red, blue, white)
        chip_obj = Path(self.poker_manifest["chip_mesh"])
        chip_colors = ["chip_red", "chip_blue", "chip_white"]
        for s_idx in range(self.cfg.num_chip_stacks):
            col_key = chip_colors[s_idx % len(chip_colors)]
            for c_idx in range(self.cfg.chips_per_stack):
                p = f"/World/Objects/chip_{s_idx}_{c_idx}"
                self._spawn_rigid_mesh(p, chip_obj, 0.0115, col_key, use_sdf=False)
                self.bodies.append(SpawnedBody(f"chip_{s_idx}_{c_idx}", "chip", p, 0.021, 0.0033))

    def _setup_cameras(self) -> None:
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        # 1. Overhead boom camera (use camera_axes="usd" for OpenGL -Z forward convention)
        oc = self.cfg.overhead_cam
        live_mode = self.aa_op == 3
        aux_res = (480, 360) if live_mode else (oc.width, oc.height)
        hero_res = (960, 540) if live_mode else (800, 480)
        self.overhead_cam = Camera(
            prim_path="/World/Cameras/OverheadCam",
            resolution=aux_res,
        )
        self.overhead_cam.initialize()
        self.overhead_cam.set_world_pose(
            position=np.array(oc.pos),
            orientation=np.array(_look_at_quat_xyzw(oc.pos, oc.target)),
            camera_axes="usd",
        )
        self.overhead_cam.set_focal_length(oc.focal_length_mm / 10.0)

        # 2. Interactive 3D Third-Person Orbit Viewport Camera
        eye, target = self.cfg.hero_views[self.hero_view]
        self.hero_cam = Camera(
            prim_path="/World/Cameras/HeroCam",
            resolution=hero_res,
        )
        self.hero_cam.initialize()
        self.hero_cam.set_world_pose(
            position=np.array(eye),
            orientation=np.array(_look_at_quat_xyzw(eye, target)),
            camera_axes="usd",
        )
        self.hero_cam.set_focal_length(2.2)

        # 3. Robotiq Wrist Camera mounted directly under the robot's optical frame prim
        wrist_parent = self._find_prim_by_suffix("/World/UR12e", "wrist_camera_optical_frame")
        if wrist_parent is None:
            wrist_parent = self._find_prim_by_suffix("/World/UR12e", "tool0") or "/World/UR12e"
        wrist_cam_path = f"{wrist_parent}/RobotiqWristCam"
        cam_prim = UsdGeom.Camera.Define(self.stage, wrist_cam_path)
        cam_prim.CreateFocalLengthAttr(18.0)
        cam_prim.CreateHorizontalApertureAttr(20.955)
        cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
        wxf = UsdGeom.Xformable(cam_prim.GetPrim())
        wxf.ClearXformOpOrder()
        # Rotate so OpenGL camera (-Z look) looks forward along tool0 +Z through the 2F-140 fingers
        wxf.AddRotateXOp().Set(180.0)

        self.wrist_cam = Camera(prim_path=wrist_cam_path, resolution=aux_res)
        self.wrist_cam.initialize()

    def _find_prim_by_suffix(self, root_path: str, suffix: str) -> str | None:
        root = self.stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return None
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if p.startswith(root_path) and p.endswith(suffix):
                return p
        return None

    def _set_body_pose(self, prim_path: str, xyz: tuple[float, float, float], yaw: float) -> None:
        from pxr import Gf, UsdGeom

        prim = self.stage.GetPrimAtPath(prim_path)
        xf = UsdGeom.Xformable(prim)
        ta = prim.GetAttribute("xformOp:translate")
        oa = prim.GetAttribute("xformOp:orient")
        q_w, q_z = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        if ta and oa:
            ta.Set(Gf.Vec3f(*xyz) if str(ta.GetTypeName()) == "float3" else Gf.Vec3d(*xyz))
            oa.Set(Gf.Quatf(q_w, 0.0, 0.0, q_z) if str(oa.GetTypeName()) == "quatf" else Gf.Quatd(q_w, 0.0, 0.0, q_z))
            return
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*xyz))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(q_w, 0.0, 0.0, q_z))

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset robot to ready pose and randomly scatter fasteners, fixture, cards, and chips on the green mat."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        t = self.cfg.table
        mat_z = t.mat_thickness + 0.002
        hx = t.mat_size_x * 0.5 - 0.055
        hy = t.mat_size_y * 0.5 - 0.065

        placed_xyr: list[tuple[float, float, float]] = []

        def _sample_xy(radius: float, x_lim: tuple[float, float] = (-hx, hx), y_lim: tuple[float, float] = (-hy, hy)):
            for _ in range(80):
                x = float(self.rng.uniform(*x_lim))
                y = float(self.rng.uniform(*y_lim))
                if all(math.hypot(x - px, y - py) >= (radius + pr + 0.008) for px, py, pr in placed_xyr):
                    placed_xyr.append((x, y, radius))
                    return x, y
            return float(self.rng.uniform(*x_lim)), float(self.rng.uniform(*y_lim))

        # Place 4 real 3D ArUco marker cards at the 4 corners of the green mat
        aruco_corners = [
            (-hx + 0.01, -hy + 0.01),
            (-hx + 0.01, hy - 0.01),
            (hx - 0.01, -hy + 0.01),
            (hx - 0.01, hy - 0.01),
        ]
        aruco_idx = 0
        for b in self.bodies:
            if b.kind == "aruco":
                ax, ay = aruco_corners[aruco_idx % len(aruco_corners)]
                aruco_idx += 1
                placed_xyr.append((ax, ay, b.radius_m))
                self._set_body_pose(b.prim_path, (ax, ay, mat_z + 0.001), float(self.rng.uniform(-0.08, 0.08)))

        # Place fixture plate first (clean corner of the mat)
        for b in self.bodies:
            if b.kind == "fixture":
                fx, fy = _sample_xy(b.radius_m, x_lim=(0.04, hx - 0.04), y_lim=(0.12, hy - 0.04))
                self._set_body_pose(b.prim_path, (fx, fy, mat_z), float(self.rng.uniform(-0.2, 0.2)))

        # Place deck near upper-right player area
        for b in self.bodies:
            if b.kind == "deck":
                dx, dy = _sample_xy(b.radius_m, x_lim=(-hx + 0.02, -0.02), y_lim=(0.18, hy - 0.02))
                self._set_body_pose(b.prim_path, (dx, dy, mat_z), float(self.rng.uniform(-0.3, 0.3)))

        # Place poker chip stacks neatly stacked
        stack_centers: dict[int, tuple[float, float]] = {}
        for b in self.bodies:
            if b.kind == "chip":
                _, s_str, c_str = b.name.split("_")
                s_idx, c_idx = int(s_str), int(c_str)
                if s_idx not in stack_centers:
                    stack_centers[s_idx] = _sample_xy(0.024)
                sx, sy = stack_centers[s_idx]
                jitter_x = float(self.rng.normal(0.0, 0.0012))
                jitter_y = float(self.rng.normal(0.0, 0.0012))
                z = mat_z + c_idx * 0.0035
                self._set_body_pose(b.prim_path, (sx + jitter_x, sy + jitter_y, z), float(self.rng.uniform(0, 6.28)))

        # Place interactive playing cards scattered across the mat
        for b in self.bodies:
            if b.kind == "card":
                cx, cy = _sample_xy(b.radius_m)
                self._set_body_pose(b.prim_path, (cx, cy, mat_z + 0.001), float(self.rng.uniform(-math.pi, math.pi)))

        # Place loose competition bolts, nuts, and washers scattered across the green mat
        for b in self.bodies:
            if b.kind in ("bolt", "nut", "washer"):
                fx, fy = _sample_xy(b.radius_m)
                self._set_body_pose(b.prim_path, (fx, fy, mat_z + 0.004), float(self.rng.uniform(-math.pi, math.pi)))

        self.arm_targets = np.array(self.cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0
        self._apply_robot_targets(teleport=True)

        # Settle physics for a few ticks so fasteners, chips, and cards rest naturally on the felt
        for _ in range(12):
            self.world.step(render=False)
        self.world.step(render=True)
        self.step_count = 0
        return self.get_telemetry()

    def _apply_robot_targets(self, teleport: bool = False) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        n_dofs = self.robot.num_dof
        pos = np.zeros(n_dofs, dtype=np.float64)
        cur = self.robot.get_joint_positions()
        if cur is not None and len(cur) == n_dofs:
            pos[:] = cur
        for k, idx in enumerate(self.arm_dof_indices):
            pos[idx] = self.arm_targets[k]
        g_rad = self.cfg.robot.gripper_open_rad + np.clip(self.gripper_target, 0.0, 1.0) * (
            self.cfg.robot.gripper_closed_rad - self.cfg.robot.gripper_open_rad
        )
        for idx, sign in getattr(self, "gripper_dof_signs", []):
            pos[idx] = sign * g_rad

        if teleport:
            self.robot.set_joint_positions(pos)
        self.robot.apply_action(ArticulationAction(joint_positions=pos))

    def set_targets(self, arm_joints: list[float] | None = None, gripper_norm: float | None = None) -> None:
        if arm_joints is not None and len(arm_joints) == 6:
            self.arm_targets = np.asarray(arm_joints, dtype=np.float64)
        if gripper_norm is not None:
            self.gripper_target = float(np.clip(gripper_norm, 0.0, 1.0))

    def set_hero_view(self, view_name: str) -> None:
        if view_name not in self.cfg.hero_views:
            return
        self.hero_view = view_name
        eye, target = self.cfg.hero_views[view_name]
        self.set_hero_pose(eye, target)

    def set_hero_pose(self, eye: tuple[float, float, float], target: tuple[float, float, float]) -> None:
        """Directly set the interactive 3D third-person viewport camera pose."""
        self.hero_cam.set_world_pose(
            position=np.array(eye, dtype=np.float64),
            orientation=np.array(_look_at_quat_xyzw(eye, target), dtype=np.float64),
            camera_axes="usd",
        )

    def set_hero_orbit(
        self,
        yaw: float,
        pitch: float,
        dist: float,
        target: tuple[float, float, float] = (-0.06, 0.0, 0.16),
    ) -> None:
        """Orbit the 3D third-person viewport camera around `target` (spherical coordinates, Z-up)."""
        pitch = float(np.clip(pitch, 0.06, 1.50))
        dist = float(np.clip(dist, 0.35, 3.80))
        tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
        ex = tx + dist * math.cos(pitch) * math.cos(yaw)
        ey = ty + dist * math.cos(pitch) * math.sin(yaw)
        ez = max(tz + dist * math.sin(pitch), -0.65)
        self.set_hero_pose((ex, ey, ez), (tx, ty, tz))

    def step(self) -> dict[str, Any]:
        """Advance one control tick (4 PhysX substeps + RTX render)."""
        t0 = time.perf_counter()
        self._apply_robot_targets(teleport=False)
        for _ in range(self.cfg.physics.decimation - 1):
            self.world.step(render=False)
        self.world.step(render=True)
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        self.step_count += 1
        return self.get_telemetry()

    def render_cameras(self, include_aux: bool = True) -> dict[str, np.ndarray]:
        """Return uint8 RGB frames for `hero` and optionally `overhead` + `wrist` cameras."""
        cams = [("hero", self.hero_cam)]
        if include_aux:
            cams.extend([("overhead", self.overhead_cam), ("wrist", self.wrist_cam)])
        frames = {}
        for name, cam in cams:
            rgba = cam.get_rgba()
            if rgba is None or rgba.size == 0:
                continue
            rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
            frames[name] = apply_isp(rgb, name, self.rng) if (self.use_isp and name != "hero") else rgb
        return frames

    def get_telemetry(self) -> dict[str, Any]:
        cur = self.robot.get_joint_positions()
        arm_q = [float(cur[i]) for i in self.arm_dof_indices] if cur is not None else [0.0] * 6
        grip_q = float(cur[self.gripper_dof_indices[0]]) if (cur is not None and self.gripper_dof_indices) else 0.0
        return {
            "step": self.step_count,
            "step_ms": round(self.last_step_ms, 1),
            "fps": round(1000.0 / max(self.last_step_ms, 1.0), 1),
            "arm_joints_rad": [round(v, 4) for v in arm_q],
            "arm_targets_rad": [round(float(v), 4) for v in self.arm_targets],
            "gripper_rad": round(grip_q, 4),
            "gripper_norm": round(self.gripper_target, 3),
            "hero_view": self.hero_view,
            "use_isp": self.use_isp,
            "num_objects": len(self.bodies),
        }
