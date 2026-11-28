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
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim.assets.fasteners import FastenerSpec, build_all_fasteners
from sim.assets.poker_props import build_all_poker_props
from sim.assets.robot_assembler import assemble_ur12e_urdf, convert_urdf_to_usd
from sim.config import ASSETS_DIR, DEFAULT_SCENE_CFG, ENV_IMAGES_DIR, GENERATED_DIR, ROBOT_DIR, SceneConfig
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

# Convert USD/OpenGL camera axes (+X right, +Y up, -Z forward) <-> OpenCV optical axes (+X right, +Y down, +Z forward)
_USD_TO_CV_CAM = np.diag([1.0, -1.0, -1.0])


def _asset_url(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(ASSETS_DIR.resolve())
        return "/assets/" + rel.as_posix()
    except ValueError:
        return str(path)


def _parse_urdf_visuals(urdf_path: Path) -> list[dict[str, Any]]:
    """Extract robot link visual mesh URLs & local origins from URDF for the Three.js studio."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    visuals: list[dict[str, Any]] = []
    for link in root.findall("link"):
        lname = link.attrib.get("name", "")
        for vis in link.findall("visual"):
            geom = vis.find("geometry")
            if geom is None:
                continue
            origin = vis.find("origin")
            xyz = [float(x) for x in origin.attrib.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(x) for x in origin.attrib.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rgba = [0.68, 0.72, 0.76, 1.0]
            mat = vis.find("material")
            if mat is not None:
                col = mat.find("color")
                if col is not None and "rgba" in col.attrib:
                    rgba = [float(x) for x in col.attrib["rgba"].split()]
            mesh = geom.find("mesh")
            box = geom.find("box")
            cyl = geom.find("cylinder")
            if mesh is not None and "filename" in mesh.attrib:
                raw_fn = mesh.attrib["filename"].replace("file://", "")
                p_mesh = Path(raw_fn)
                if not p_mesh.is_absolute():
                    p_mesh = (urdf_path.parent / p_mesh).resolve()
                scale = [float(x) for x in mesh.attrib.get("scale", "1 1 1").split()]
                visuals.append({
                    "link": lname,
                    "type": "mesh",
                    "url": _asset_url(p_mesh),
                    "xyz": xyz,
                    "rpy": rpy,
                    "scale": scale,
                    "rgba": rgba,
                })
            elif box is not None:
                size = [float(x) for x in box.attrib.get("size", "0.02 0.02 0.02").split()]
                visuals.append({"link": lname, "type": "box", "size": size, "xyz": xyz, "rpy": rpy, "rgba": rgba})
            elif cyl is not None:
                visuals.append({
                    "link": lname,
                    "type": "cylinder",
                    "radius": float(cyl.attrib.get("radius", "0.01")),
                    "length": float(cyl.attrib.get("length", "0.02")),
                    "xyz": xyz,
                    "rpy": rpy,
                    "rgba": rgba,
                })
    return visuals


@dataclass
class SpawnedBody:
    name: str
    kind: str
    prim_path: str
    radius_m: float
    height_m: float
    material_key: str = "steel_zinc"
    mesh_url: str = ""
    texture_url: str | None = None
    z_offset: float = 0.0
    spec_name: str = ""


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
        self.sim_lock = threading.RLock()
        self.paused: bool = False
        self.active_randomization: Any = None
        self.physics_engine: str = "isaac_sim_physx_6.2"

        # Ensure generated fastener, poker, and real-photo textures exist
        self.fastener_specs: list[FastenerSpec] = build_all_fasteners(GENERATED_DIR)
        self.poker_manifest: dict = build_all_poker_props(GENERATED_DIR)
        if ENV_IMAGES_DIR.exists() and any(ENV_IMAGES_DIR.glob("*.jpeg")):
            real_tex = build_real_scene_textures(ENV_IMAGES_DIR, GENERATED_DIR)
            self.poker_manifest.update(real_tex)

        # Assemble unified UR12e + Robotiq Wrist Camera + 2F-140 URDF -> USD
        urdf_path = assemble_ur12e_urdf(ROBOT_DIR)
        self.urdf_path = urdf_path
        self.urdf_visuals = _parse_urdf_visuals(urdf_path)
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
        self._index_robot_links()
        self._init_live_physx_prims()

        self.arm_targets = np.array(cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0  # 0.0 = open, 1.0 = closed
        self.last_step_ms = 0.0
        self.step_count = 0
        self._sim_time = 0.0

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
            "fastener": (p.fastener_static_friction, p.fastener_dynamic_friction, 0.02, "max", None, None),
            "poker_prop": (0.40, 0.32, 0.02, "average", None, None),
            # High-friction compliant silicone Robotiq 2F-140 pads for true zero-cheat pinch grasping
            "gripper_pad": (1.45, 1.30, 0.0, "max", 18000.0, 150.0),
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

        # Disable self-collisions on EVERY ArticulationRootAPI prim inside `/World/UR12e`
        # (urdf_usd_converter puts ArticulationRootAPI on a nested child prim, not just `/World/UR12e`!)
        art = PhysxSchema.PhysxArticulationAPI.Apply(robot_prim)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(self.cfg.physics.solver_position_iterations)
        art.CreateSolverVelocityIterationCountAttr(self.cfg.physics.solver_velocity_iterations)

        heavy_arm = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"}
        wrist_arm = {"wrist_1_joint", "wrist_2_joint", "wrist_3_joint"}
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if not p.startswith("/World/UR12e"):
                continue
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                pa = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                pa.CreateEnabledSelfCollisionsAttr(False)
                pa.CreateSolverPositionIterationCountAttr(self.cfg.physics.solver_position_iterations)
                pa.CreateSolverVelocityIterationCountAttr(self.cfg.physics.solver_velocity_iterations)
            if "finger_pad" in p and prim.HasAPI(UsdPhysics.CollisionAPI):
                self._bind_physics_material(prim, self.phys_materials["gripper_pad"])
                pcol_pad = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                pcol_pad.CreateContactOffsetAttr(0.0006)
                pcol_pad.CreateRestOffsetAttr(0.0)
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
                drive.CreateTypeAttr("force")
                if jname in heavy_arm:
                    drive.CreateStiffnessAttr(6000.0)
                    drive.CreateDampingAttr(180.0)
                    drive.CreateMaxForceAttr(330.0)
                elif jname in wrist_arm:
                    drive.CreateStiffnessAttr(1200.0)
                    drive.CreateDampingAttr(35.0)
                    drive.CreateMaxForceAttr(54.0)
                else:
                    drive.CreateStiffnessAttr(40.0)
                    drive.CreateDampingAttr(2.0)
                    drive.CreateMaxForceAttr(45.0)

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
            kp = np.full(len(dof_names), 40.0, dtype=np.float32)
            kd = np.full(len(dof_names), 2.0, dtype=np.float32)
            for k, idx in enumerate(self.arm_dof_indices):
                kp[idx] = 6000.0 if k < 3 else 1200.0
                kd[idx] = 180.0 if k < 3 else 35.0
            self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)
            self._default_kps = kp
            self._default_kds = kd
            self._drive_mode = "position"

    def _index_robot_links(self) -> None:
        """Map URDF link names -> exact USD prim paths for fast FK readout & studio pose streaming."""
        self.link_name_to_prim: dict[str, Any] = {}
        wanted = {v["link"] for v in self.urdf_visuals}
        wanted.update({
            "base_link",
            "tool0",
            "wrist_camera_optical_frame",
            "left_inner_finger_pad",
            "right_inner_finger_pad",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
        })
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if not p.startswith("/World/UR12e"):
                continue
            name = prim.GetName()
            if name in wanted and name not in self.link_name_to_prim:
                self.link_name_to_prim[name] = prim

    def _init_live_physx_prims(self) -> None:
        """Wrap interactive rigid bodies with live PhysX/Fabric `SingleRigidPrim` views.

        Do NOT wrap `/World/UR12e` child links with `SingleXFormPrim` (which mutates xformOpOrder
        and invalidates PhysX's articulation simulationView); robot FK is read directly from live
        PhysX articulation joint angles `robot.get_joint_positions()` via `UR12eDQKinematics`.
        """
        from isaacsim.core.prims import SingleRigidPrim

        self._rigid_prims: dict[str, Any] = {}
        self._link_xforms: dict[str, Any] = {}
        for b in self.bodies:
            rp = SingleRigidPrim(prim_path=b.prim_path)
            rp.initialize()
            self._rigid_prims[b.prim_path] = rp

    def _spawn_rigid_mesh(
        self,
        prim_path: str,
        obj_path: Path,
        mass_kg: float,
        material_key: str,
        collision_approx: str = "convexHull",
        kinematic: bool = False,
    ) -> None:
        from pxr import PhysxSchema, UsdPhysics

        prim = _import_obj_as_usd_mesh(self.stage, prim_path, obj_path)
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        if kinematic:
            rb.CreateKinematicEnabledAttr(True)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(mass_kg))

        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        if collision_approx == "sdf":
            # NVIDIA Factory/IndustReal SDF collision for watertight hollow hex nuts & washers
            mesh_col.CreateApproximationAttr("sdf")
            sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
            if hasattr(sdf_api, "CreateSdfResolutionAttr"):
                sdf_api.CreateSdfResolutionAttr(256)
        elif collision_approx == "convexDecomposition":
            # Exact multi-hull convex decomposition for chamfered concave fixture & narrow-shank bolts!
            mesh_col.CreateApproximationAttr("convexDecomposition")
            cd_api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            if hasattr(cd_api, "CreateMaxConvexHullsAttr"):
                cd_api.CreateMaxConvexHullsAttr(64)
            if hasattr(cd_api, "CreateVoxelResolutionAttr"):
                cd_api.CreateVoxelResolutionAttr(500000)
            if hasattr(cd_api, "CreateShrinkWrapAttr"):
                cd_api.CreateShrinkWrapAttr(True)
        else:
            mesh_col.CreateApproximationAttr("convexHull")

        pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        pcol.CreateContactOffsetAttr(self.cfg.physics.small_part_contact_offset)
        pcol.CreateRestOffsetAttr(self.cfg.physics.small_part_rest_offset)

        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        prb.CreateSolverPositionIterationCountAttr(self.cfg.physics.solver_position_iterations)
        prb.CreateSolverVelocityIterationCountAttr(self.cfg.physics.solver_velocity_iterations)
        prb.CreateMaxDepenetrationVelocityAttr(self.cfg.physics.max_depenetration_velocity)
        if not kinematic:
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

        # 1. Bolts, nuts, washers with exact competition naming (bolt_m6_0, nut_m8_0, washer_m10_0, ...)
        for kind, count in [("bolt", self.cfg.num_bolts), ("nut", self.cfg.num_nuts), ("washer", self.cfg.num_washers)]:
            pool = by_kind[kind]
            if not pool:
                continue
            for i in range(count):
                spec = pool[i % len(pool)]
                inst_idx = i // len(pool)
                bname = f"{spec.name}_{inst_idx}"
                p = f"/World/Objects/{bname}"
                # Bolts use convexDecomposition (narrow shank + hex head); hollow nuts & washers use SDF!
                approx = "sdf" if kind in ("nut", "washer") else "convexDecomposition"
                self._spawn_rigid_mesh(
                    p, Path(spec.mesh_path), spec.mass_kg, spec.material, collision_approx=approx
                )
                self.bodies.append(
                    SpawnedBody(
                        name=bname,
                        kind=kind,
                        prim_path=p,
                        radius_m=spec.radius_m,
                        height_m=spec.height_m,
                        material_key=spec.material,
                        mesh_url=_asset_url(Path(spec.mesh_path)),
                        texture_url=None,
                        z_offset=0.0,
                        spec_name=spec.name,
                    )
                )

        # 2. Machined fixture plate (bolted kinematic rigid body with high-res convexDecomposition for 7 chamfered slots!)
        if self.cfg.include_fixture and by_kind["fixture"]:
            fspec = by_kind["fixture"][0]
            p = "/World/Objects/fixture_plate"
            self._spawn_rigid_mesh(
                p, Path(fspec.mesh_path), fspec.mass_kg, fspec.material, collision_approx="convexDecomposition", kinematic=True
            )
            self.bodies.append(
                SpawnedBody(
                    name="fixture_plate",
                    kind="fixture",
                    prim_path=p,
                    radius_m=fspec.radius_m,
                    height_m=fspec.height_m,
                    material_key=fspec.material,
                    mesh_url=_asset_url(Path(fspec.mesh_path)),
                    texture_url=None,
                    z_offset=0.0,
                    spec_name="fixture_plate",
                )
            )

        # 3. Interactive playing cards
        card_obj = Path(self.poker_manifest["card_mesh"])
        card_texs = self.poker_manifest["card_textures"]
        n_tex = len(card_texs)
        for i in range(self.cfg.num_cards):
            p = f"/World/Objects/card_{i}"
            tex_p = Path(card_texs[i % n_tex])
            self._spawn_rigid_mesh(p, card_obj, 0.0025, f"card_{i % n_tex}", collision_approx="convexHull")
            self.bodies.append(
                SpawnedBody(
                    name=f"card_{i}",
                    kind="card",
                    prim_path=p,
                    radius_m=0.052,
                    height_m=0.0012,
                    material_key=f"card_{i % n_tex}",
                    mesh_url=_asset_url(card_obj),
                    texture_url=_asset_url(tex_p),
                    z_offset=0.0,
                )
            )

        # 4. Red card deck
        if self.cfg.include_deck:
            p = "/World/Objects/card_deck"
            deck_obj = Path(self.poker_manifest["deck_mesh"])
            self._spawn_rigid_mesh(p, deck_obj, 0.095, "card_deck", collision_approx="convexHull")
            self.bodies.append(
                SpawnedBody(
                    name="card_deck",
                    kind="deck",
                    prim_path=p,
                    radius_m=0.055,
                    height_m=0.018,
                    material_key="card_deck",
                    mesh_url=_asset_url(deck_obj),
                    texture_url=_asset_url(Path(self.poker_manifest["deck_back_tex"])) if "deck_back_tex" in self.poker_manifest else None,
                    z_offset=0.0,
                )
            )

        # 4b. 4 real 3D laminated ArUco marker cards (interactable rigid bodies at mat corners)
        aruco_obj = Path(self.poker_manifest["aruco_mesh"])
        aruco_texs = self.poker_manifest.get("aruco_textures", [])
        for i, atex in enumerate(aruco_texs):
            p = f"/World/Objects/aruco_{i}"
            self._spawn_rigid_mesh(p, aruco_obj, 0.004, f"aruco_{i}", collision_approx="convexHull")
            self.bodies.append(
                SpawnedBody(
                    name=f"aruco_{i}",
                    kind="aruco",
                    prim_path=p,
                    radius_m=0.048,
                    height_m=0.0012,
                    material_key=f"aruco_{i}",
                    mesh_url=_asset_url(aruco_obj),
                    texture_url=_asset_url(Path(atex)),
                    z_offset=0.0,
                )
            )

        # 5. Interactive poker chip stacks (red, blue, white)
        chip_obj = Path(self.poker_manifest["chip_mesh"])
        chip_texs = self.poker_manifest.get("chip_textures", {})
        chip_colors = ["chip_red", "chip_blue", "chip_white"]
        for s_idx in range(self.cfg.num_chip_stacks):
            col_key = chip_colors[s_idx % len(chip_colors)]
            for c_idx in range(self.cfg.chips_per_stack):
                p = f"/World/Objects/chip_{s_idx}_{c_idx}"
                self._spawn_rigid_mesh(p, chip_obj, 0.0115, col_key, collision_approx="convexHull")
                self.bodies.append(
                    SpawnedBody(
                        name=f"chip_{s_idx}_{c_idx}",
                        kind="chip",
                        prim_path=p,
                        radius_m=0.021,
                        height_m=0.0033,
                        material_key=col_key,
                        mesh_url=_asset_url(chip_obj),
                        texture_url=_asset_url(Path(chip_texs[col_key])) if col_key in chip_texs else None,
                        z_offset=0.0,
                    )
                )

    def _setup_cameras(self) -> None:
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        oc = self.cfg.overhead_cam
        lc = self.cfg.left_cam
        rc = self.cfg.right_cam
        live_mode = self.aa_op == 3
        aux_res = (400, 300) if live_mode else (480, 360)
        hero_res = (960, 540) if live_mode else (800, 480)

        def _make_fixed_cam(prim_path: str, spec, res: tuple[int, int]) -> Any:
            cam = Camera(prim_path=prim_path, resolution=res)
            cam.initialize()
            cam.set_world_pose(
                position=np.array(spec.pos, dtype=np.float64),
                orientation=np.array(_look_at_quat_xyzw(spec.pos, spec.target), dtype=np.float64),
                camera_axes="usd",
            )
            cam.set_focal_length(spec.focal_length_mm / 10.0)
            if hasattr(cam, "set_horizontal_aperture"):
                cam.set_horizontal_aperture(spec.horizontal_aperture_mm / 10.0)
            if hasattr(cam, "add_distance_to_image_plane_to_frame"):
                cam.add_distance_to_image_plane_to_frame()
            return cam

        # 1. Official 3-camera competition rig: Left Side + Right Side + Robotiq Wrist
        self.left_cam = _make_fixed_cam("/World/Cameras/LeftCam", lc, aux_res)
        self.right_cam = _make_fixed_cam("/World/Cameras/RightCam", rc, aux_res)
        # Legacy top-down boom camera (used for goal-image rendering & overhead diagnostic view)
        self.overhead_cam = _make_fixed_cam("/World/Cameras/OverheadCam", oc, aux_res)

        # 2. Interactive 3D Third-Person Orbit Viewport Camera
        eye, target = self.cfg.hero_views[self.hero_view]
        self.hero_cam = Camera(prim_path="/World/Cameras/HeroCam", resolution=hero_res)
        self.hero_cam.initialize()
        self.hero_cam.set_world_pose(
            position=np.array(eye, dtype=np.float64),
            orientation=np.array(_look_at_quat_xyzw(eye, target), dtype=np.float64),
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
        if hasattr(self.wrist_cam, "add_distance_to_image_plane_to_frame"):
            self.wrist_cam.add_distance_to_image_plane_to_frame()

        self._cam_map: dict[str, Any] = {
            "left": self.left_cam,
            "right": self.right_cam,
            "wrist": self.wrist_cam,
            "overhead": self.overhead_cam,
            "hero": self.hero_cam,
        }

    def _find_prim_by_suffix(self, root_path: str, suffix: str) -> str | None:
        root = self.stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return None
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if p.startswith(root_path) and p.endswith(suffix):
                return p
        return None

    def _set_body_pose(
        self,
        prim_path: str,
        xyz: tuple[float, float, float],
        yaw: float = 0.0,
        quat_wxyz: tuple[float, float, float, float] | None = None,
    ) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        if quat_wxyz is None:
            q_w, q_x, q_y, q_z = math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)
        else:
            q_w, q_x, q_y, q_z = [float(v) for v in quat_wxyz]

        # Push directly into live PhysX/Fabric via SingleRigidPrim when initialized
        rp = getattr(self, "_rigid_prims", {}).get(prim_path)
        if rp is not None:
            rp.set_world_pose(
                position=np.array(xyz, dtype=np.float64),
                orientation=np.array([q_w, q_x, q_y, q_z], dtype=np.float64),
            )
            if "fixture_plate" not in prim_path and hasattr(rp, "set_linear_velocity"):
                try:
                    rp.set_linear_velocity(np.zeros(3, dtype=np.float64))
                    rp.set_angular_velocity(np.zeros(3, dtype=np.float64))
                except Exception:
                    pass
            return

        prim = self.stage.GetPrimAtPath(prim_path)
        xf = UsdGeom.Xformable(prim)
        ta = prim.GetAttribute("xformOp:translate")
        oa = prim.GetAttribute("xformOp:orient")
        if ta and oa:
            ta.Set(Gf.Vec3f(*xyz) if str(ta.GetTypeName()) == "float3" else Gf.Vec3d(*xyz))
            oa.Set(
                Gf.Quatf(q_w, q_x, q_y, q_z)
                if str(oa.GetTypeName()) == "quatf"
                else Gf.Quatd(q_w, q_x, q_y, q_z)
            )
        else:
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*xyz))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(q_w, q_x, q_y, q_z))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(prim)
            if rb.GetVelocityAttr():
                rb.GetVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            if rb.GetAngularVelocityAttr():
                rb.GetAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    def get_prim_world_pose_xyzw(self, prim_or_path: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return live PhysX/Fabric `(pos_xyz, quat_xyzw)` in world frame."""
        key = prim_or_path if isinstance(prim_or_path, str) else str(prim_or_path.GetPath())
        wrapper = getattr(self, "_rigid_prims", {}).get(key) or getattr(self, "_link_xforms", {}).get(key)
        if wrapper is not None:
            pos_w, quat_wxyz = wrapper.get_world_pose()
            pos = np.asarray(pos_w, dtype=np.float64).reshape(3)
            qw = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
            quat = np.array([qw[1], qw[2], qw[3], qw[0]], dtype=np.float64)
            n = float(np.linalg.norm(quat))
            if n > 1e-12:
                quat /= n
                if quat[3] < 0.0:
                    quat = -quat
            else:
                quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            return pos, quat

        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath(prim_or_path) if isinstance(prim_or_path, str) else prim_or_path
        if prim is None or not prim.IsValid():
            return np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        xf_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        trans = xf_mat.ExtractTranslation()
        rot_q = xf_mat.ExtractRotationQuat()
        im = rot_q.GetImaginary()
        pos = np.array([float(trans[0]), float(trans[1]), float(trans[2])], dtype=np.float64)
        quat = np.array([float(im[0]), float(im[1]), float(im[2]), float(rot_q.GetReal())], dtype=np.float64)
        n = float(np.linalg.norm(quat))
        if n > 1e-12:
            quat /= n
            if quat[3] < 0.0:
                quat = -quat
        else:
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return pos, quat

    def get_prim_linear_velocity(self, prim_path: str) -> np.ndarray:
        rp = getattr(self, "_rigid_prims", {}).get(prim_path)
        if rp is not None and hasattr(rp, "get_linear_velocity"):
            try:
                v = rp.get_linear_velocity()
                if v is not None:
                    return np.asarray(v, dtype=np.float64).reshape(3)
            except Exception:
                pass
        from pxr import UsdPhysics

        prim = self.stage.GetPrimAtPath(prim_path)
        if prim is None or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return np.zeros(3, dtype=np.float64)
        v = UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Get()
        if v is None:
            return np.zeros(3, dtype=np.float64)
        return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)

    def set_body_material(self, body_name: str, material_key: str) -> None:
        """Bind a PBR material from `self.materials` onto an interactive body."""
        mat = self.materials.get(material_key)
        if mat is None:
            return
        for b in self.bodies:
            if b.name == body_name:
                prim = self.stage.GetPrimAtPath(b.prim_path)
                if prim.IsValid():
                    _bind_material(prim, mat)
                    b.material_key = material_key
                return

    def set_camera_extrinsics_cv(self, cam_name: str, pos_xyz: np.ndarray, rot_world_cam_cv: np.ndarray) -> None:
        """Set a fixed camera's world pose from OpenCV optical extrinsics (`+X right, +Y down, +Z forward`)."""
        from brain.types import rot_to_quat_xyzw

        cam = self._cam_map.get(cam_name)
        if cam is None:
            return
        R_usd = np.asarray(rot_world_cam_cv, dtype=np.float64) @ _USD_TO_CV_CAM
        q_xyzw = rot_to_quat_xyzw(R_usd)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        cam.set_world_pose(
            position=np.asarray(pos_xyz, dtype=np.float64),
            orientation=q_wxyz,
            camera_axes="usd",
        )

    def apply_arm_command(
        self,
        q_target: np.ndarray,
        q_dot_target: np.ndarray | None = None,
        gripper_norm: float | None = None,
        *,
        tau_target: np.ndarray | None = None,
        mode: str = "velocity",
        step_sim: bool = True,
        render: bool = False,
    ) -> None:
        """Apply zero-cheat PhysX joint command directly to the UR12e + Robotiq 2F-140 articulation."""
        from isaacsim.core.utils.types import ArticulationAction

        q_arr = np.asarray(q_target, dtype=np.float64).reshape(6)
        with self.sim_lock:
            self.arm_targets = q_arr.copy()
            if gripper_norm is not None:
                self.gripper_target = float(np.clip(gripper_norm, 0.0, 1.0))

            n_dofs = self.robot.num_dof
            pos = np.zeros(n_dofs, dtype=np.float64)
            cur = self.robot.get_joint_positions()
            if cur is not None and len(cur) == n_dofs:
                pos[:] = cur
            vel = np.zeros(n_dofs, dtype=np.float64)
            eff = np.zeros(n_dofs, dtype=np.float64)

            for k, idx in enumerate(self.arm_dof_indices):
                pos[idx] = q_arr[k]
                if q_dot_target is not None:
                    vel[idx] = float(q_dot_target[k])
                if tau_target is not None:
                    eff[idx] = float(tau_target[k])

            g_rad = self.cfg.robot.gripper_open_rad + self.gripper_target * (
                self.cfg.robot.gripper_closed_rad - self.cfg.robot.gripper_open_rad
            )
            for idx, sign in getattr(self, "gripper_dof_signs", []):
                pos[idx] = sign * g_rad

            if mode == "torque" and tau_target is not None:
                if getattr(self, "_drive_mode", "position") != "torque":
                    kp = self._default_kps.copy()
                    kd = self._default_kds.copy()
                    for idx in self.arm_dof_indices:
                        kp[idx] = 0.0
                        kd[idx] = 0.0
                    self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)
                    self._drive_mode = "torque"
                # Arm uses pure torque efforts; 2F-140 fingers keep PD position drives
                self.robot.apply_action(
                    ArticulationAction(joint_positions=pos, joint_efforts=eff)
                )
            else:
                if getattr(self, "_drive_mode", "position") != "position":
                    self.robot.get_articulation_controller().set_gains(
                        kps=self._default_kps, kds=self._default_kds
                    )
                    self._drive_mode = "position"
                # Feedforward velocity + position PD: tau = kp*(q_cmd - q) + kd*(q_dot_cmd - q_dot)
                # (Eliminates velocity-damping drag while keeping zero gravity sag & crisp finger stroke!)
                if q_dot_target is not None:
                    self.robot.apply_action(
                        ArticulationAction(joint_positions=pos, joint_velocities=vel)
                    )
                else:
                    self.robot.apply_action(ArticulationAction(joint_positions=pos))

            if step_sim and not self.paused:
                t0 = time.perf_counter()
                self.world.step(render=bool(render))
                self.last_step_ms = (time.perf_counter() - t0) * 1000.0
                self._sim_time += float(self.cfg.physics.sim_dt)
                self.step_count += 1

    def render_rtx_frame(self) -> None:
        """Force a single RTX render pass without advancing physics if supported, else one step(render=True)."""
        with self.sim_lock:
            if hasattr(self.world, "render"):
                self.world.render()
            else:
                self.world.step(render=True)

    def render_rgbd(self, cam_name: str, *, force_render: bool = False) -> dict[str, Any] | None:
        """Capture genuine RTX RGB `(H,W,3) uint8` + metric optical-axis depth `(H,W) float32` + exact K & T_world_cam_cv."""
        from brain.types import quat_xyzw_to_rot

        cam = self._cam_map.get(cam_name)
        if cam is None:
            return None
        with self.sim_lock:
            if force_render:
                self.render_rtx_frame()
            rgba = cam.get_rgba()
            if rgba is None or rgba.size == 0:
                self.render_rtx_frame()
                rgba = cam.get_rgba()
            if rgba is None or rgba.size == 0:
                return None
            rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()
            if self.use_isp and cam_name != "hero":
                rgb = apply_isp(rgb, cam_name, self.rng)

            depth_m = None
            if hasattr(cam, "get_depth"):
                d = cam.get_depth()
                if d is not None and np.asarray(d).size > 0:
                    depth_m = np.asarray(d, dtype=np.float32).squeeze().copy()
            if depth_m is None and hasattr(cam, "get_current_frame"):
                fr = cam.get_current_frame()
                if isinstance(fr, dict) and "distance_to_image_plane" in fr and fr["distance_to_image_plane"] is not None:
                    depth_m = np.asarray(fr["distance_to_image_plane"], dtype=np.float32).squeeze().copy()
            if depth_m is not None:
                depth_m = np.nan_to_num(depth_m, nan=4.0, posinf=4.0, neginf=0.0).astype(np.float32)

            # Exact intrinsics K from Isaac Sim Camera
            h, w = rgb.shape[:2]
            if hasattr(cam, "get_intrinsics_matrix"):
                K = np.asarray(cam.get_intrinsics_matrix(), dtype=np.float64).reshape(3, 3)
            else:
                fx = (18.0 / 20.955) * w
                K = np.array([[fx, 0.0, w * 0.5], [0.0, fx, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

            # Exact world extrinsics converted USD -> OpenCV optical convention (+X right, +Y down, +Z forward)
            pos_usd, q_wxyz_usd = cam.get_world_pose(camera_axes="usd")
            q_xyzw_usd = np.array([q_wxyz_usd[1], q_wxyz_usd[2], q_wxyz_usd[3], q_wxyz_usd[0]], dtype=np.float64)
            R_world_cam_cv = quat_xyzw_to_rot(q_xyzw_usd) @ _USD_TO_CV_CAM

        return {
            "camera_name": cam_name,
            "timestamp": float(self._sim_time),
            "rgb": rgb,
            "depth_m": depth_m,
            "K": K,
            "width": int(w),
            "height": int(h),
            "pos_world": np.asarray(pos_usd, dtype=np.float64).reshape(3),
            "rot_world_cam_cv": R_world_cam_cv,
        }

    def render_goal_scene_rgb(
        self,
        task_spec: Any,
        *,
        rand_cfg: Any | None = None,
    ) -> np.ndarray:
        """Render a genuine RTX finished-scene RGB picture with target fasteners seated in their target slots."""
        from pxr import UsdGeom

        from brain.runtime.domain_randomizer import compute_seated_object_pose
        from brain.types import FIXTURE_SLOTS, PoseSE3

        with self.sim_lock:
            fix_body = next((b for b in self.bodies if b.kind == "fixture"), None)
            if fix_body is None:
                out = self.render_rgbd("overhead", force_render=True)
                return out["rgb"] if out is not None else np.zeros((240, 320, 3), dtype=np.uint8)

            f_prim_pos, f_quat = self.get_prim_world_pose_xyzw(fix_body.prim_path)
            f_pose_prim = PoseSE3(pos=f_prim_pos, quat_xyzw=f_quat)
            f_com_pos = f_prim_pos + f_pose_prim.rot_matrix() @ np.array([0.0, 0.0, 0.5 * fix_body.height_m])
            fixture_pose = PoseSE3(pos=f_com_pos, quat_xyzw=f_quat)

            # Save robot visibility & original target fastener transforms
            robot_prim = self.stage.GetPrimAtPath("/World/UR12e")
            robot_img = UsdGeom.Imageable(robot_prim)
            prev_robot_vis = robot_img.GetVisibilityAttr().Get()
            saved_poses: list[tuple[str, np.ndarray, np.ndarray]] = []

            try:
                robot_img.MakeInvisible()
                body_by_name = {b.name: b for b in self.bodies}
                tray_count = 0
                for obj_name, slot_name in task_spec.slot_assignments:
                    if slot_name not in FIXTURE_SLOTS or obj_name not in body_by_name:
                        continue
                    b = body_by_name[obj_name]
                    orig_p, orig_q = self.get_prim_world_pose_xyzw(b.prim_path)
                    saved_poses.append((b.prim_path, orig_p, orig_q))
                    seated_com = compute_seated_object_pose(fixture_pose, obj_name, slot_name, tray_index=tray_count)
                    if slot_name == "tray":
                        tray_count += 1
                    prim_p = seated_com.pos - seated_com.rot_matrix() @ np.array([0.0, 0.0, 0.5 * b.height_m])
                    q = seated_com.quat_xyzw
                    self._set_body_pose(
                        b.prim_path,
                        (float(prim_p[0]), float(prim_p[1]), float(prim_p[2])),
                        quat_wxyz=(float(q[3]), float(q[0]), float(q[1]), float(q[2])),
                    )

                self.render_rtx_frame()
                self.render_rtx_frame()
                cap = self.render_rgbd("overhead", force_render=False)
                goal_rgb = cap["rgb"].copy() if cap is not None else np.zeros((240, 320, 3), dtype=np.uint8)
            finally:
                for ppath, op, oq in saved_poses:
                    self._set_body_pose(
                        ppath,
                        (float(op[0]), float(op[1]), float(op[2])),
                        quat_wxyz=(float(oq[3]), float(oq[0]), float(oq[1]), float(oq[2])),
                    )
                if prev_robot_vis is not None:
                    robot_img.GetVisibilityAttr().Set(prev_robot_vis)
                else:
                    robot_img.MakeVisible()
                self.render_rtx_frame()
            return goal_rgb

    def get_scene_manifest(self) -> dict[str, Any]:
        """Exact Three.js studio manifest matching `local_studio.html` (driven by Isaac Sim 6.2 PhysX)."""
        t = self.cfg.table
        return {
            "physics_engine": self.physics_engine,
            "zero_cheat_physics": True,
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
        """Compact ~10 KB JSON PhysX pose packet streamed at 60 Hz to `local_studio.html`."""
        with self.sim_lock:
            links: dict[str, list[float]] = {}
            for lname, prim in self.link_name_to_prim.items():
                pos, quat = self.get_prim_world_pose_xyzw(prim)
                links[lname] = [
                    round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5),
                    round(float(quat[0]), 5), round(float(quat[1]), 5), round(float(quat[2]), 5), round(float(quat[3]), 5),
                ]

            wprim = self.link_name_to_prim.get("wrist_camera_optical_frame") or self.link_name_to_prim.get("tool0")
            if wprim is not None:
                wpos, wquat = self.get_prim_world_pose_xyzw(wprim)
            else:
                wpos, wquat = np.array([0.0, 0.0, 0.4]), np.array([0.0, 0.0, 0.0, 1.0])

            bodies_poses: list[list[float]] = []
            for b in self.bodies:
                pos, quat = self.get_prim_world_pose_xyzw(b.prim_path)
                bodies_poses.append([
                    round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5),
                    round(float(quat[0]), 5), round(float(quat[1]), 5), round(float(quat[2]), 5), round(float(quat[3]), 5),
                ])

            cur = self.robot.get_joint_positions()
            arm_q = [round(float(cur[i]), 4) for i in self.arm_dof_indices] if cur is not None else [0.0] * 6
            return {
                "physics_engine": self.physics_engine,
                "zero_cheat_physics": True,
                "step": self.step_count,
                "step_ms": round(self.last_step_ms, 2),
                "paused": self.paused,
                "num_objects": len(self.bodies),
                "arm_joints": arm_q,
                "arm_targets": [round(float(v), 4) for v in self.arm_targets],
                "gripper_norm": round(self.gripper_target, 3),
                "wrist_cam": [
                    round(float(wpos[0]), 5), round(float(wpos[1]), 5), round(float(wpos[2]), 5),
                    round(float(wquat[0]), 5), round(float(wquat[1]), 5), round(float(wquat[2]), 5), round(float(wquat[3]), 5),
                ],
                "links": links,
                "bodies": bodies_poses,
            }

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

        # Settle physics + warm up all 5 Replicator/RTX camera render products so Frame 0 RGB-D is ready!
        for _ in range(18):
            self.world.step(render=False)
        for _ in range(4):
            self.world.step(render=True)
        self.step_count = 0
        self._sim_time = 0.0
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
            self.robot.set_joint_velocities(np.zeros(n_dofs, dtype=np.float64))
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
        """Return uint8 RGB frames for `hero` and optionally `left`, `right`, `wrist`, `overhead` cameras."""
        cams = [("hero", self.hero_cam)]
        if include_aux:
            cams.extend([
                ("left", self.left_cam),
                ("right", self.right_cam),
                ("wrist", self.wrist_cam),
                ("overhead", self.overhead_cam),
            ])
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
