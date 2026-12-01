"""Zero-cheat NVIDIA Isaac Sim 6.2 PhysX implementation of the official Reality Check Competition Cell.

Reproduces 100% of the official competition hardware, geometry, cameras, and Schema v3 API
using NVIDIA Isaac Sim 6.2 PhysX (ZERO shortcuts, ZERO grasp welds, ZERO mid-air teleports):
- Official UR12e + Bracket_G336_M3 + Robotiq 2F-140 (clocked 7*pi/8, spacer 24.4 mm, HOME_Q)
  on its pedestal at world (0, 0, +0.187) above tabletop Z = 0.0 (`cell.json`).
- Official dark wood workbench (2.5473 x 1.0639 m, `tabletop.png`) + pedestal (`cell.json`).
- Official cyan 3D-printed `REALITY CHECK` fixture v3 (`250 x 230 x 115 mm`, `fixture_body.stl` +
  `fixture_text.stl`) with exact convex box + convexHull wedge prism colliders from `fixture_v3.json`
  (8 mm 45-deg hole chamfers, 4 mm hex-pocket lead-ins, PLA sliding friction 0.4).
- Official 13 SimReady Hardware grey PLA parts (`bolt_m16x50`, `bolt_m24x70`, `bolt_m30x100`,
  `nut_m24`, `nut_m30`, `nut_m36`, `washer_m33`, plus M12-M20 clutter) with exact `manifest.json`
  primitive/hull colliders and 680 kg/m^3 PLA masses.
- Official 3 cameras (`wrist`, `left`, `right`) at 640x360 matching `cell.json` (`left` low at
  z=0.191 m, `right` at z=0.560 m, `wrist` Gemini 335Lg tilted 22.5 deg on bracket).
- Exact 3-view RTX finished-scene goal image rendering (`goal.wrist`, `goal.left`, `goal.right`)
  + optional Black Forest Labs FLUX API photorealistic goal image hook.
- Exact Schema v3 observation envelope (`proprio` in robot base frame, `gripper` 0=closed..1=open)
  and 20 Hz `joint_delta` (`|dq| <= 0.05 rad`) / `action_chunk` (1-16) execution + `engine-v2` scorer.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim.assets.robot_assembler import assemble_official_ur12e_urdf, convert_urdf_to_usd
from sim.config import ASSETS_DIR, ROBOT_DIR
from sim.visuals.lighting import LightingPreset, configure_rtx_render_settings
from sim.visuals.materials import create_pbr_material

_BAKED_OFFICIAL = Path("/workspace/baked_official")
OFFICIAL_DIR = _BAKED_OFFICIAL if _BAKED_OFFICIAL.is_dir() else (ASSETS_DIR / "official")
CELL_PATH = OFFICIAL_DIR / "cell" / "cell.json"
FIXTURE_SPEC_PATH = OFFICIAL_DIR / "fixture" / "fixture_v3.json"
FASTENERS_DIR = OFFICIAL_DIR / "fasteners"
TASKS_DIR = OFFICIAL_DIR / "tasks"

ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Official Reality Check competition constants (`embodiment.py`, `tabletop.py`, `score.py`)
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], dtype=np.float64)
MAX_JOINT_DELTA = 0.05
ELBOW_LIMIT = math.radians(160.0)
JOINT_LIMIT = 2.0 * math.pi
PART_DENSITY_PLA = 680.0  # kg/m^3 (20% infill, 3 walls grey PLA)
MM = 0.001
HOLE_SIDES = 24
_FEATURE_MARGIN_MM = 4.0

# Body +X (bolt head direction) onto world +Z (head up, shank down into bore)
_HEAD_UP_QUAT_WXYZ = (math.cos(-math.pi / 4.0), 0.0, math.sin(-math.pi / 4.0), 0.0)
# Body +X onto world -Z (standing on head, shank up)
_HEAD_DOWN_QUAT_WXYZ = (math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)


def _xyaxes_to_quat_wxyz(xyaxes: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    """Convert MuJoCo/USD camera `xyaxes` (x_right, y_up) to unit quaternion (w, x, y, z)."""
    x = np.asarray(xyaxes[:3], dtype=np.float64)
    y = np.asarray(xyaxes[3:6], dtype=np.float64)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = y - np.dot(y, x) * x
    y = y / (np.linalg.norm(y) + 1e-12)
    z = np.cross(x, y)
    R = np.column_stack([x, y, z])
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 0.5 / math.sqrt(tr + 1.0)
        w = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return (float(w), float(qx), float(qy), float(qz))


def _look_at_xyaxes(eye: np.ndarray, target: np.ndarray) -> list[float]:
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd /= np.linalg.norm(fwd) + 1e-12
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_ref))) > 0.99:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, fwd)
    return [float(v) for v in (*right, *up)]


def _quat_mul_wxyz(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _clip_poly(poly: list[tuple[float, float]], nx: float, ny: float, c: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p0, p1 = poly[i], poly[(i + 1) % n]
        dp = nx * p0[0] + ny * p0[1] - c
        dq = nx * p1[0] + ny * p1[1] - c
        if dp >= 0:
            out.append(p0)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
    return out


def _poly_area(poly: list[tuple[float, float]]) -> float:
    return 0.5 * abs(sum(p0[0] * p1[1] - p1[0] * p0[1] for p0, p1 in zip(poly, poly[1:] + poly[:1])))


def _subtract_rects(
    bounds: tuple[float, float, float, float],
    holes: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    x0, x1, y0, y1 = bounds
    xs = sorted({x0, x1, *[min(max(h[0], x0), x1) for h in holes], *[min(max(h[1], x0), x1) for h in holes]})
    rects: list[tuple[float, float, float, float]] = []
    for xa, xb in zip(xs, xs[1:]):
        if xb - xa < 1e-6:
            continue
        mid = 0.5 * (xa + xb)
        covered = sorted((h[2], h[3]) for h in holes if h[0] < mid < h[1])
        y = y0
        for cy0, cy1 in covered:
            if cy0 > y + 1e-6:
                rects.append((xa, xb, y, min(cy0, y1)))
            y = max(y, cy1)
        if y < y1 - 1e-6:
            rects.append((xa, xb, y, y1))
    return rects


def compute_fixture_collider_layout(fixture_spec: dict[str, Any]) -> dict[str, list]:
    """Pure-Python convex decomposition of `fixture_v3.json` into boxes + chamfered convex wedge prisms."""
    fx, fy = fixture_spec["footprint"]
    X0, X1, Y0, Y1 = -fx / 2, fx / 2, -fy / 2, fy / 2
    floor = fixture_spec["base_floor_z"]
    tray = fixture_spec["tray"]
    wall, wall_top = tray["wall"], tray["wall_top_z"]
    bx0, bx1 = fixture_spec["block"]["x"]
    by0, by1 = fixture_spec["block"]["y"]
    top = fixture_spec["block"]["top_z"]

    boxes = [
        ((X0, Y0, 0.0), (X1, Y1, floor)),
        ((X0, Y0, floor), (X0 + wall, Y1, wall_top)),
        ((X0 + wall, Y0, floor), (bx0, Y0 + wall, wall_top)),
        ((X0 + wall, Y1 - wall, floor), (bx0, Y1, wall_top)),
    ]

    feats: list[dict[str, Any]] = []
    for bore in fixture_spec["bores"]:
        h = 0.5 * bore["diameter"] + bore["mouth_chamfer"] + _FEATURE_MARGIN_MM
        feats.append({"id": bore["id"], "cx": bore["xy"][0], "cy": bore["xy"][1], "hx": h, "hy": h, "floor": bore["floor_z"]})
    for pocket in fixture_spec["hex_pockets"]:
        a = 0.5 * pocket["across_flats"] + pocket["mouth_chamfer"]
        corner = a / math.cos(math.pi / 6.0)
        feats.append({"id": pocket["id"], "cx": pocket["xy"][0], "cy": pocket["xy"][1], "hx": corner + _FEATURE_MARGIN_MM, "hy": a + _FEATURE_MARGIN_MM, "floor": pocket["floor_z"]})

    levels = sorted({floor, top, *(f["floor"] for f in feats)})
    for z_lo, z_hi in zip(levels, levels[1:]):
        cuts = [(f["cx"] - f["hx"], f["cx"] + f["hx"], f["cy"] - f["hy"], f["cy"] + f["hy"]) for f in feats if f["floor"] <= z_lo + 1e-9]
        for rx0, rx1, ry0, ry1 in _subtract_rects((bx0, bx1, by0, by1), cuts):
            boxes.append(((rx0, ry0, z_lo), (rx1, ry1, z_hi)))

    def _pieces(hx: float, hy: float, normals: list[float], apothems: list[float]):
        k = len(normals)
        sq = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        out = []
        for i in range(k):
            yaw = normals[i]
            lo = 0.5 * (normals[i - 1] + yaw) if i > 0 else yaw - 0.5 * (normals[1] - normals[0])
            hi = 0.5 * (yaw + normals[(i + 1) % k]) if i < k - 1 else yaw + 0.5 * (normals[1] - normals[0])
            lvls = []
            for ap in apothems:
                poly = _clip_poly(sq, -math.sin(lo), math.cos(lo), 0.0)
                poly = _clip_poly(poly, math.sin(hi), -math.cos(hi), 0.0)
                poly = _clip_poly(poly, math.cos(yaw), math.sin(yaw), ap)
                lvls.append(poly)
            out.append(lvls)
        return out

    prisms = []
    by_id = {f["id"]: f for f in feats}
    for bore in fixture_spec["bores"]:
        f = by_id[bore["id"]]
        r, ch = 0.5 * bore["diameter"], bore["mouth_chamfer"]
        normals = [2.0 * math.pi * (i + 0.5) / HOLE_SIDES for i in range(HOLE_SIDES)]
        for bot, mouth, rim in _pieces(f["hx"], f["hy"], normals, [r, r, r + ch]):
            if _poly_area(bot) > 1e-3:
                prisms.append((bot, f["floor"], bot, top - ch, f["cx"], f["cy"]))
            if ch > 0 and _poly_area(mouth) > 1e-3 and _poly_area(rim) > 1e-3:
                prisms.append((mouth, top - ch, rim, top, f["cx"], f["cy"]))
    for pocket in fixture_spec["hex_pockets"]:
        f = by_id[pocket["id"]]
        a, ch = 0.5 * pocket["across_flats"], pocket["mouth_chamfer"]
        normals = [math.radians(30 + 60 * i) for i in range(6)]
        for bot, mouth, rim in _pieces(f["hx"], f["hy"], normals, [a, a, a + ch]):
            if _poly_area(bot) > 1e-3:
                prisms.append((bot, f["floor"], bot, top - ch, f["cx"], f["cy"]))
            if ch > 0 and _poly_area(mouth) > 1e-3 and _poly_area(rim) > 1e-3:
                prisms.append((mouth, top - ch, rim, top, f["cx"], f["cy"]))
    return {"boxes": boxes, "prisms": prisms}


def _import_mesh_prim(stage, prim_path: str, mesh_path: Path, scale: float = 1.0, flat_normals: bool = False) -> Any:
    import trimesh
    from pxr import Gf, UsdGeom

    loaded = trimesh.load(str(mesh_path), force="mesh")
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateSubdivisionSchemeAttr("none")
    if flat_normals:
        # Unweld triangles with crisp per-face normals so CAD STLs have zero smooth-shading creases
        tri_verts = (loaded.vertices[loaded.faces.reshape(-1)]) * float(scale)
        n_tris = len(loaded.faces)
        pts = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in tri_verts]
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr([3] * n_tris)
        mesh.CreateFaceVertexIndicesAttr(list(range(len(pts))))
        fnorms = np.repeat(loaded.face_normals, 3, axis=0)
        mesh.CreateNormalsAttr([Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in fnorms])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        return mesh.GetPrim()

    verts = loaded.vertices * float(scale)
    pts = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts]
    faces = loaded.faces
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).astype(int).tolist())
    if loaded.vertex_normals is not None and len(loaded.vertex_normals) == len(pts):
        norms = [Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in loaded.vertex_normals]
        mesh.CreateNormalsAttr(norms)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return mesh.GetPrim()


def _create_convex_prism_prim(
    stage,
    prim_path: str,
    bottom_mm: list[tuple[float, float]],
    z0_mm: float,
    top_mm: list[tuple[float, float]],
    z1_mm: float,
    cx_mm: float,
    cy_mm: float,
) -> Any:
    import trimesh
    from pxr import Gf, UsdGeom

    pts_3d = np.array(
        [[(x + cx_mm) * MM, (y + cy_mm) * MM, z0_mm * MM] for x, y in bottom_mm]
        + [[(x + cx_mm) * MM, (y + cy_mm) * MM, z1_mm * MM] for x, y in top_mm],
        dtype=np.float64,
    )
    hull = trimesh.Trimesh(vertices=pts_3d).convex_hull
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in hull.vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(hull.faces))
    mesh.CreateFaceVertexIndicesAttr(hull.faces.reshape(-1).astype(int).tolist())
    mesh.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    return mesh.GetPrim()


def generate_flux_goal_image(
    base_rgb: np.ndarray,
    instruction: str,
    api_key: str | None = None,
    model: str = "flux-kontext-pro",
) -> np.ndarray | None:
    """Optional Black Forest Labs FLUX API photorealistic goal-image editor (when BFL_API_KEY is set)."""
    key = api_key or os.environ.get("BFL_API_KEY") or os.environ.get("FLUX_API_KEY")
    if not key:
        return None
    import urllib.request

    buf = io.BytesIO()
    Image.fromarray(np.asarray(base_rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=92)
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = json.dumps({
        "prompt": (
            f"Photorealistic robotics bench photo matching exact camera perspective and cyan REALITY CHECK fixture: "
            f"{instruction}. Keep the grey 3D-printed PLA fasteners crisp and accurately seated."
        ),
        "input_image": b64_img,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.bfl.ai/v1/{model}",
        data=payload,
        headers={"x-key": key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        job = json.loads(resp.read().decode("utf-8"))
    poll_url = job.get("polling_url")
    if not poll_url:
        return None
    for _ in range(30):
        time.sleep(1.0)
        preq = urllib.request.Request(poll_url, headers={"x-key": key})
        with urllib.request.urlopen(preq, timeout=20) as presp:
            res = json.loads(presp.read().decode("utf-8"))
        if res.get("status") == "Ready":
            img_url = res["result"]["sample"]
            with urllib.request.urlopen(img_url, timeout=20) as iresp:
                img = Image.open(io.BytesIO(iresp.read())).convert("RGB")
                return np.asarray(img.resize((base_rgb.shape[1], base_rgb.shape[0])), dtype=np.uint8)
        if res.get("status") in ("Error", "Failed"):
            return None
    return None


@dataclass
class OfficialPartBody:
    body_id: str
    part_id: str
    kind: str  # "bolt" | "nut" | "washer"
    prim_path: str
    meta: dict[str, Any]


class OfficialCellIsaacEnv:
    """Zero-cheat NVIDIA Isaac Sim 6.2 PhysX replica of the official Reality Check competition cell."""

    physics_engine: str = "isaac_sim_physx_6.2"

    def __init__(
        self,
        task_id: str = "bolt_and_nut_to_fixture",
        *,
        seed: int = 0,
        aa_op: int = 4,
        right_cam_z_override_m: float | None = None,
    ) -> None:
        self.cell = json.loads(CELL_PATH.read_text(encoding="utf-8"))
        self.fixture_spec = json.loads(FIXTURE_SPEC_PATH.read_text(encoding="utf-8"))
        self.fastener_manifest = json.loads((FASTENERS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.part_catalog = {Path(p["file"]).stem: p for p in self.fastener_manifest["parts"]}
        self.tasks = {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(TASKS_DIR.glob("*.json"))
        }
        self.base_z = -float(self.cell["table_z_in_base"])  # +0.187 m above tabletop Z=0
        self.aa_op = aa_op
        self.right_cam_z_override_m = right_cam_z_override_m
        self.sim_lock = threading.RLock()
        self.rng = np.random.default_rng(seed)

        # Assemble official UR12e + Bracket_G336_M3 + 2F-140 URDF -> USD
        urdf_path = assemble_official_ur12e_urdf(ROBOT_DIR)
        cached_usda = ROBOT_DIR / "ur12e_official_2f140" / "ur12e_official_2f140.usda"
        if cached_usda.exists():
            self.robot_usd = cached_usda
        else:
            self.robot_usd = convert_urdf_to_usd(urdf_path, ROBOT_DIR / "ur12e_official_2f140_v1.usd")

        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation

        self.physics_dt = 1.0 / 120.0
        self.control_dt = 0.05  # 20 Hz official control rate (6 PhysX substeps)
        self.substeps = 6
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.physics_dt,
            rendering_dt=self.control_dt,
        )
        self.stage = omni.usd.get_context().get_stage()

        configure_rtx_render_settings(aa_op=self.aa_op)
        self._configure_physx_scene()
        self._build_lighting()
        self._build_materials()
        self._build_table_and_pedestal()
        self._build_fixture()
        self._spawn_robot()
        self.parts: dict[str, OfficialPartBody] = {}
        self._spawn_all_kit_parts()
        self._setup_cameras()

        self.world.reset()
        self.robot = SingleArticulation(prim_path="/World/UR12e")
        self.robot.initialize()
        self._configure_robot_drives()
        self._init_rigid_prims()

        self.q_target = HOME_Q.copy()
        self.gripper_target = 1.0  # Official convention: 1.0 = open, 0.0 = closed!
        self.fixture_pose = (
            float(self.cell["fixture"]["nominal"]["xy"][0]),
            float(self.cell["fixture"]["nominal"]["xy"][1]),
            math.radians(float(self.cell["fixture"]["nominal"]["yaw_deg"])),
        )
        self.step_count = 0
        self.episode_id = "ep0"
        self.active_task_id = task_id
        self.active_variant: dict[str, Any] = {}
        self.active_instruction = ""
        self.active_part_ids: list[str] = []
        self.goal_jpegs: dict[str, str] = {}

        self.reset(task_id=task_id, seed=seed)

    def _configure_physx_scene(self) -> None:
        from pxr import PhysxSchema, UsdPhysics

        scene_prim = next((p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)), None)
        if scene_prim is None:
            scene_prim = UsdPhysics.Scene.Define(self.stage, "/physicsScene").GetPrim()
        ps = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        for method, val in [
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
            fn = getattr(ps, method, None)
            if fn is not None:
                fn(val)

    def _build_lighting(self) -> None:
        from pxr import Gf, UsdGeom, UsdLux

        UsdGeom.Scope.Define(self.stage, "/World/Lights")
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Lights/VenueDome")
        dome.CreateIntensityAttr(1350.0)
        dome.CreateColorAttr(Gf.Vec3f(0.95, 0.96, 0.99))

        key = UsdLux.RectLight.Define(self.stage, "/World/Lights/OverheadPanel")
        key.CreateWidthAttr(1.8)
        key.CreateHeightAttr(1.0)
        key.CreateIntensityAttr(4600.0)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
        kxf = UsdGeom.Xformable(key.GetPrim())
        kxf.AddTranslateOp().Set(Gf.Vec3d(0.65, 0.0, 1.55))

        fill = UsdLux.SphereLight.Define(self.stage, "/World/Lights/SideFill")
        fill.CreateRadiusAttr(0.35)
        fill.CreateIntensityAttr(1600.0)
        fill.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))
        fxf = UsdGeom.Xformable(fill.GetPrim())
        fxf.AddTranslateOp().Set(Gf.Vec3d(1.45, -0.45, 1.25))

    def _build_materials(self) -> None:
        from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        UsdGeom.Scope.Define(self.stage, "/World/Looks")
        UsdGeom.Scope.Define(self.stage, "/World/PhysicsMaterials")

        self.materials = {
            "table_wood": create_pbr_material(
                self.stage,
                "/World/Looks/TableWood",
                diffuse_rgb=(0.30, 0.28, 0.24),
                roughness=0.52,
                metallic=0.0,
                clearcoat=0.14,
                albedo_tex=OFFICIAL_DIR / "cell" / "tabletop.png",
            ),
            "table_side": create_pbr_material(
                self.stage,
                "/World/Looks/TableSide",
                diffuse_rgb=(0.24, 0.22, 0.19),
                roughness=0.62,
                metallic=0.0,
            ),
            "pedestal_col": create_pbr_material(
                self.stage, "/World/Looks/PedestalCol", diffuse_rgb=(0.16, 0.16, 0.17), roughness=0.55, metallic=0.4
            ),
            "pedestal_disc": create_pbr_material(
                self.stage, "/World/Looks/PedestalDisc", diffuse_rgb=(0.62, 0.63, 0.64), roughness=0.45, metallic=0.5
            ),
            "fixture_cyan": create_pbr_material(
                self.stage,
                "/World/Looks/FixtureCyan",
                diffuse_rgb=tuple(self.cell["fixture"]["rgba"][:3]),
                roughness=0.48,
                metallic=0.0,
                clearcoat=0.12,
            ),
            "fixture_text": create_pbr_material(
                self.stage, "/World/Looks/FixtureText", diffuse_rgb=(0.94, 0.94, 0.92), roughness=0.55, metallic=0.0
            ),
            "pla_grey": create_pbr_material(
                self.stage, "/World/Looks/GreyPLA", diffuse_rgb=(0.62, 0.63, 0.65), roughness=0.54, metallic=0.0
            ),
            "room_wall": create_pbr_material(
                self.stage, "/World/Looks/RoomWall", diffuse_rgb=(0.74, 0.73, 0.70), roughness=0.88, metallic=0.0
            ),
            "room_floor": create_pbr_material(
                self.stage, "/World/Looks/RoomFloor", diffuse_rgb=(0.35, 0.35, 0.34), roughness=0.85, metallic=0.0
            ),
        }

        self.phys_mats: dict[str, Any] = {}
        for name, (sf, df, rest, comb, k_c, d_c) in {
            "table": (0.55, 0.45, 0.02, "average", None, None),
            "fixture_pla": (0.40, 0.34, 0.01, "min", None, None),  # Parts slide down 45-deg chamfers!
            "part_pla": (0.95, 0.85, 0.02, "average", None, None),
            "gripper_pad": (1.45, 1.30, 0.0, "max", 18000.0, 150.0),
        }.items():
            mat = UsdShade.Material.Define(self.stage, f"/World/PhysicsMaterials/{name}")
            prim = mat.GetPrim()
            pm = UsdPhysics.MaterialAPI.Apply(prim)
            pm.CreateStaticFrictionAttr(sf)
            pm.CreateDynamicFrictionAttr(df)
            pm.CreateRestitutionAttr(rest)
            pxm = PhysxSchema.PhysxMaterialAPI.Apply(prim)
            if hasattr(pxm, "CreateFrictionCombineModeAttr"):
                pxm.CreateFrictionCombineModeAttr(comb)
            if k_c is not None:
                if hasattr(pxm, "CreateCompliantContactStiffnessAttr"):
                    pxm.CreateCompliantContactStiffnessAttr(k_c)
                if hasattr(pxm, "CreateCompliantContactDampingAttr"):
                    pxm.CreateCompliantContactDampingAttr(d_c)
            self.phys_mats[name] = mat

    @staticmethod
    def _bind_vis(prim, mat) -> None:
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    @staticmethod
    def _bind_phys(prim, pmat) -> None:
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")

    def _build_table_and_pedestal(self) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt

        tbl = self.cell["table"]
        cx, cy = float(tbl["centre_xy"][0]), float(tbl["centre_xy"][1])
        sx, sy = float(tbl["size"][0]), float(tbl["size"][1])
        thick = float(tbl["thickness"])
        height = float(tbl["height"])
        yaw = float(tbl["yaw_deg"])

        # Table collision box (top surface at world Z = 0.0)
        bench = UsdGeom.Cube.Define(self.stage, "/World/Table")
        bench.GetSizeAttr().Set(1.0)
        bxf = UsdGeom.Xformable(bench.GetPrim())
        bxf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, -thick * 0.5))
        bxf.AddRotateZOp().Set(yaw)
        bxf.AddScaleOp().Set(Gf.Vec3f(sx, sy, thick))
        UsdPhysics.CollisionAPI.Apply(bench.GetPrim())
        self._bind_phys(bench.GetPrim(), self.phys_mats["table"])
        self._bind_vis(bench.GetPrim(), self.materials["table_side"])

        # Tiled textured top quad matching cell.json tile_m (explicitly triangulated for crisp RTX rendering)
        tile = float(tbl.get("tile_m", 0.5445))
        u_rep, v_rep = sx / tile, sy / tile
        q = UsdGeom.Mesh.Define(self.stage, "/World/TableTopVisual")
        hx, hy = sx * 0.5, sy * 0.5
        q.CreatePointsAttr([Gf.Vec3f(-hx, -hy, 0.0006), Gf.Vec3f(hx, -hy, 0.0006), Gf.Vec3f(hx, hy, 0.0006), Gf.Vec3f(-hx, hy, 0.0006)])
        q.CreateFaceVertexCountsAttr([3, 3])
        q.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        q.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
        q.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        pv = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(u_rep, 0), Gf.Vec2f(u_rep, v_rep), Gf.Vec2f(0, v_rep)]))
        qxf = UsdGeom.Xformable(q.GetPrim())
        qxf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0.0))
        qxf.AddRotateZOp().Set(yaw)
        self._bind_vis(q.GetPrim(), self.materials["table_wood"])

        # Robot pedestal column from floor (-height) to base_z (+0.187)
        ped = self.cell["pedestal"]
        col_w = float(ped["column_width"])
        col_h = height + self.base_z
        col = UsdGeom.Cube.Define(self.stage, "/World/PedestalColumn")
        col.GetSizeAttr().Set(1.0)
        cxf = UsdGeom.Xformable(col.GetPrim())
        cxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, self.base_z - col_h * 0.5 - 0.002))
        cxf.AddScaleOp().Set(Gf.Vec3f(col_w, col_w, col_h))
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        self._bind_vis(col.GetPrim(), self.materials["pedestal_col"])

        # Clean matte venue room enclosure (floor + back walls)
        fl = UsdGeom.Cube.Define(self.stage, "/World/Floor")
        fl.GetSizeAttr().Set(1.0)
        fxf = UsdGeom.Xformable(fl.GetPrim())
        fxf.AddTranslateOp().Set(Gf.Vec3d(0.6, 0.0, -height - 0.025))
        fxf.AddScaleOp().Set(Gf.Vec3f(6.0, 6.0, 0.05))
        self._bind_vis(fl.GetPrim(), self.materials["room_floor"])

        for wname, pos, scl in [
            ("WallBack", (-1.1, 0.0, 0.6), (0.05, 6.0, 3.0)),
            ("WallRight", (0.6, -2.2, 0.6), (6.0, 0.05, 3.0)),
            ("WallLeft", (0.6, 2.2, 0.6), (6.0, 0.05, 3.0)),
            ("WallFront", (2.6, 0.0, 0.6), (0.05, 6.0, 3.0)),
        ]:
            w = UsdGeom.Cube.Define(self.stage, f"/World/{wname}")
            w.GetSizeAttr().Set(1.0)
            wxf = UsdGeom.Xformable(w.GetPrim())
            wxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            wxf.AddScaleOp().Set(Gf.Vec3f(*scl))
            self._bind_vis(w.GetPrim(), self.materials["room_wall"])

    def _build_fixture(self) -> None:
        """Build the exact cyan REALITY CHECK fixture v3 with visual STLs + exact convex box/prism colliders."""
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        root = UsdGeom.Xform.Define(self.stage, "/World/Fixture")
        rprim = root.GetPrim()
        nom = self.cell["fixture"]["nominal"]
        nom_yaw = math.radians(float(nom["yaw_deg"]))
        fxf = UsdGeom.Xformable(rprim)
        self._fixture_t_op = fxf.AddTranslateOp()
        self._fixture_o_op = fxf.AddOrientOp()
        self._fixture_t_op.Set(Gf.Vec3d(float(nom["xy"][0]), float(nom["xy"][1]), 0.0))
        self._fixture_o_op.Set(Gf.Quatf(math.cos(0.5 * nom_yaw), 0.0, 0.0, math.sin(0.5 * nom_yaw)))
        rb = UsdPhysics.RigidBodyAPI.Apply(rprim)
        rb.CreateKinematicEnabledAttr(True)

        # Visual STL meshes (fixture_body.stl + REALITY CHECK text inlay, scaled mm -> m, flat CAD normals!)
        body_vis = _import_mesh_prim(
            self.stage, "/World/Fixture/BodyVisual", OFFICIAL_DIR / "fixture" / "fixture_body.stl", scale=MM, flat_normals=True
        )
        self._bind_vis(body_vis, self.materials["fixture_cyan"])
        text_vis = _import_mesh_prim(
            self.stage, "/World/Fixture/TextVisual", OFFICIAL_DIR / "fixture" / "fixture_text.stl", scale=MM, flat_normals=True
        )
        self._bind_vis(text_vis, self.materials["fixture_text"])

        # Exact convex box + convexHull wedge prism colliders from fixture_v3.json (ZERO SDF warnings!)
        layout = compute_fixture_collider_layout(self.fixture_spec)
        for i, (lo, hi) in enumerate(layout["boxes"]):
            cube = UsdGeom.Cube.Define(self.stage, f"/World/Fixture/ColBox_{i}")
            cube.GetSizeAttr().Set(1.0)
            cprim = cube.GetPrim()
            cxf = UsdGeom.Xformable(cprim)
            cxf.AddTranslateOp().Set(Gf.Vec3d(0.5 * (lo[0] + hi[0]) * MM, 0.5 * (lo[1] + hi[1]) * MM, 0.5 * (lo[2] + hi[2]) * MM))
            cxf.AddScaleOp().Set(Gf.Vec3f((hi[0] - lo[0]) * MM, (hi[1] - lo[1]) * MM, (hi[2] - lo[2]) * MM))
            cube.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cprim)
            pcol = PhysxSchema.PhysxCollisionAPI.Apply(cprim)
            pcol.CreateContactOffsetAttr(0.0008)
            pcol.CreateRestOffsetAttr(0.0)
            self._bind_phys(cprim, self.phys_mats["fixture_pla"])

        for i, (bot, z0, top, z1, cx, cy) in enumerate(layout["prisms"]):
            pprim = _create_convex_prism_prim(self.stage, f"/World/Fixture/ColPrism_{i}", bot, z0, top, z1, cx, cy)
            UsdPhysics.CollisionAPI.Apply(pprim)
            UsdPhysics.MeshCollisionAPI.Apply(pprim).CreateApproximationAttr("convexHull")
            pcol = PhysxSchema.PhysxCollisionAPI.Apply(pprim)
            pcol.CreateContactOffsetAttr(0.0008)
            pcol.CreateRestOffsetAttr(0.0)
            self._bind_phys(pprim, self.phys_mats["fixture_pla"])

    def _spawn_robot(self) -> None:
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        robot_prim = self.stage.DefinePrim("/World/UR12e", "Xform")
        robot_prim.GetReferences().AddReference(str(self.robot_usd))
        rxf = UsdGeom.Xformable(robot_prim)
        rxf.ClearXformOpOrder()
        rxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, self.base_z))
        rxf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        heavy_arm = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"}
        wrist_arm = {"wrist_1_joint", "wrist_2_joint", "wrist_3_joint"}
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if not p.startswith("/World/UR12e"):
                continue
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.HasAPI(PhysxSchema.PhysxArticulationAPI) or p == "/World/UR12e":
                pa = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                pa.CreateEnabledSelfCollisionsAttr(False)
                pa.CreateSolverPositionIterationCountAttr(64)
                pa.CreateSolverVelocityIterationCountAttr(4)
            if "finger_pad" in p and prim.HasAPI(UsdPhysics.CollisionAPI):
                self._bind_phys(prim, self.phys_mats["gripper_pad"])
                pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                pcol.CreateContactOffsetAttr(0.0006)
                pcol.CreateRestOffsetAttr(0.0)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                m_api = UsdPhysics.MassAPI.Apply(prim)
                if m_api.GetMassAttr().Get() is None or m_api.GetMassAttr().Get() < 0.05:
                    m_api.CreateMassAttr(0.05)
                diag = m_api.GetDiagonalInertiaAttr().Get()
                if diag is None or min(diag) < 1e-4:
                    m_api.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
            if prim.IsA(UsdPhysics.RevoluteJoint):
                jname = prim.GetName()
                drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
                drive.CreateTypeAttr("force")
                if jname in heavy_arm:
                    drive.CreateStiffnessAttr(4000.0)
                    drive.CreateDampingAttr(200.0)
                    drive.CreateMaxForceAttr(330.0)
                elif jname in wrist_arm:
                    drive.CreateStiffnessAttr(900.0)
                    drive.CreateDampingAttr(35.0)
                    drive.CreateMaxForceAttr(54.0)
                else:
                    drive.CreateStiffnessAttr(40.0)
                    drive.CreateDampingAttr(2.5)
                    drive.CreateMaxForceAttr(50.0)

    def _configure_robot_drives(self) -> None:
        dof_names = list(self.robot.dof_names or [])
        self.arm_dof_indices = [dof_names.index(j) for j in ARM_JOINT_NAMES if j in dof_names]
        mimic_2f140 = {
            "finger_joint": 1.0,
            "right_outer_knuckle_joint": -1.0,
            "left_inner_knuckle_joint": -1.0,
            "right_inner_knuckle_joint": -1.0,
            "left_inner_finger_joint": 1.0,
            "right_inner_finger_joint": 1.0,
        }
        self.gripper_dof_signs = [(i, mimic_2f140[n]) for i, n in enumerate(dof_names) if n in mimic_2f140]
        if dof_names:
            kp = np.full(len(dof_names), 40.0, dtype=np.float32)
            kd = np.full(len(dof_names), 2.5, dtype=np.float32)
            for k, idx in enumerate(self.arm_dof_indices):
                kp[idx] = 4000.0 if k < 3 else 900.0
                kd[idx] = 200.0 if k < 3 else 35.0
            self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)

    def _spawn_part(self, body_id: str, part_id: str) -> OfficialPartBody:
        """Spawn one official SimReady Hardware grey PLA fastener with exact visual mesh + convex colliders."""
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        meta = self.part_catalog[part_id]
        kind = str(meta["kind"])
        prim_path = f"/World/Parts/{body_id}"
        root = UsdGeom.Xform.Define(self.stage, prim_path)
        rprim = root.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rprim)
        mass_kg = max(0.002, float(meta["volume_m3"]) * PART_DENSITY_PLA)
        UsdPhysics.MassAPI.Apply(rprim).CreateMassAttr(mass_kg)
        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(rprim)
        prb.CreateSolverPositionIterationCountAttr(64)
        prb.CreateSolverVelocityIterationCountAttr(4)
        prb.CreateEnableCCDAttr(True)
        prb.CreateMaxDepenetrationVelocityAttr(10.0)

        # Visual SimReady Hardware OBJ mesh (grey PLA)
        vis = _import_mesh_prim(self.stage, f"{prim_path}/Visual", FASTENERS_DIR / meta["file"], scale=1.0)
        self._bind_vis(vis, self.materials["pla_grey"])

        # Exact PhysX colliders matching manifest.json (ZERO cylinder proxies for hex nuts!)
        if kind == "nut":
            hull_file = FASTENERS_DIR / f"{part_id}_hull.obj"
            cprim = _import_mesh_prim(self.stage, f"{prim_path}/ColHull", hull_file if hull_file.exists() else FASTENERS_DIR / meta["file"])
            UsdGeom.Mesh(cprim).GetPurposeAttr().Set(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cprim)
            UsdPhysics.MeshCollisionAPI.Apply(cprim).CreateApproximationAttr("convexHull")
            pcol = PhysxSchema.PhysxCollisionAPI.Apply(cprim)
            pcol.CreateContactOffsetAttr(0.0008)
            pcol.CreateRestOffsetAttr(0.0)
            self._bind_phys(cprim, self.phys_mats["part_pla"])
        elif kind == "bolt":
            # Exact hex-prism head + cylindrical shank (bolt lies along +X, head at +X)
            import trimesh

            d = float(meta["diameter"])
            L = float(meta["length"])
            k_h = float(meta["head_height"])
            s_af = float(meta["across_flats"])
            total = k_h + L
            head_x = 0.5 * total - 0.5 * k_h
            shank_x = -0.5 * total + 0.5 * L
            # 6-sided hex prism head rotated onto X axis
            head_mesh = trimesh.creation.cylinder(radius=s_af / math.sqrt(3.0), height=k_h, sections=6)
            head_mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
            head_mesh.apply_translation([head_x, 0.0, 0.0])
            h_usd = UsdGeom.Mesh.Define(self.stage, f"{prim_path}/ColHead")
            h_usd.CreatePointsAttr([Gf.Vec3f(*[float(c) for c in v]) for v in head_mesh.vertices])
            h_usd.CreateFaceVertexCountsAttr([3] * len(head_mesh.faces))
            h_usd.CreateFaceVertexIndicesAttr(head_mesh.faces.reshape(-1).astype(int).tolist())
            h_usd.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(h_usd.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(h_usd.GetPrim()).CreateApproximationAttr("convexHull")
            PhysxSchema.PhysxCollisionAPI.Apply(h_usd.GetPrim()).CreateContactOffsetAttr(0.0008)
            self._bind_phys(h_usd.GetPrim(), self.phys_mats["part_pla"])

            # Cylindrical threaded shank along X
            shank = UsdGeom.Cylinder.Define(self.stage, f"{prim_path}/ColShank")
            shank.CreateAxisAttr("X")
            shank.CreateRadiusAttr(0.5 * d)
            shank.CreateHeightAttr(L)
            UsdGeom.Xformable(shank.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(shank_x, 0.0, 0.0))
            shank.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(shank.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(shank.GetPrim()).CreateContactOffsetAttr(0.0008)
            self._bind_phys(shank.GetPrim(), self.phys_mats["part_pla"])
        else:
            # Washer: 16-box hollow ring preserving exact ID, OD, and thickness
            od = float(meta["outer_diameter"])
            id_ = float(meta["inner_diameter"])
            th = float(meta["thickness"])
            r_mid = 0.25 * (od + id_)
            rad_w = 0.5 * (od - id_)
            n_seg = 16
            seg_len = 2.0 * r_mid * math.tan(math.pi / n_seg) * 1.02
            for s_i in range(n_seg):
                ang = 2.0 * math.pi * s_i / n_seg
                seg = UsdGeom.Cube.Define(self.stage, f"{prim_path}/ColRing_{s_i}")
                seg.GetSizeAttr().Set(1.0)
                sxf = UsdGeom.Xformable(seg.GetPrim())
                sxf.AddTranslateOp().Set(Gf.Vec3d(r_mid * math.cos(ang), r_mid * math.sin(ang), 0.0))
                sxf.AddRotateZOp().Set(math.degrees(ang))
                sxf.AddScaleOp().Set(Gf.Vec3f(rad_w, seg_len, th))
                seg.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(seg.GetPrim())
                PhysxSchema.PhysxCollisionAPI.Apply(seg.GetPrim()).CreateContactOffsetAttr(0.0006)
                self._bind_phys(seg.GetPrim(), self.phys_mats["part_pla"])

        return OfficialPartBody(body_id=body_id, part_id=part_id, kind=kind, prim_path=prim_path, meta=meta)

    def _spawn_all_kit_parts(self) -> None:
        from pxr import UsdGeom

        UsdGeom.Xform.Define(self.stage, "/World/Parts")
        # Spawn reusable pool covering both public tasks (`bolt_to_tray`, `bolt_and_nut_to_fixture`) + extra kit parts
        pool = [
            ("bolt_m30x100_0", "bolt_m30x100"),
            ("bolt_m24x70_0", "bolt_m24x70"),
            ("bolt_m16x50_0", "bolt_m16x50"),
            ("nut_m30_0", "nut_m30"),
            ("nut_m24_0", "nut_m24"),
            ("nut_m36_0", "nut_m36"),
            ("washer_m33_0", "washer_m33"),
            ("washer_m16_0", "washer_m16"),
            ("nut_m16_0", "nut_m16"),
            # the rest of the kit (engine clutter draws from it): one body per class
            ("nut_m12_0", "nut_m12"),
            ("nut_m20_0", "nut_m20"),
            ("washer_m12_0", "washer_m12"),
            ("washer_m20_0", "washer_m20"),
        ]
        for bid, pid in pool:
            if pid in self.part_catalog:
                self.parts[bid] = self._spawn_part(bid, pid)

    def _setup_cameras(self) -> None:
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        # Exact 640x360 (16:9) competition camera specs from `cell.json`
        res = (640, 360)
        h_ap_cm = 2.0955  # 20.955 mm sensor width
        v_ap_cm = h_ap_cm * (res[1] / res[0])

        def _f_cm(fovy_deg: float) -> float:
            return v_ap_cm / (2.0 * math.tan(math.radians(fovy_deg) * 0.5))

        self.cams: dict[str, Any] = {}
        for cname in ("left", "right"):
            cspec = self.cell["cameras"][cname]
            pos = np.asarray(cspec["pos"], dtype=np.float64) + np.array([0.0, 0.0, self.base_z])
            xyaxes = list(cspec["xyaxes"])
            if cname == "right" and self.right_cam_z_override_m is not None:
                pos[2] = float(self.right_cam_z_override_m)
                fix_nom = self.cell["fixture"]["nominal"]["xy"]
                xyaxes = _look_at_xyaxes(pos, np.array([fix_nom[0], fix_nom[1], 0.05]))
            q_wxyz = _xyaxes_to_quat_wxyz(xyaxes)
            cam = Camera(prim_path=f"/World/Cameras/{cname.capitalize()}Cam", resolution=res)
            cam.initialize()
            cam.set_world_pose(position=pos, orientation=np.array(q_wxyz), camera_axes="usd")
            cam.set_horizontal_aperture(h_ap_cm)
            cam.set_vertical_aperture(v_ap_cm)
            cam.set_focal_length(_f_cm(float(cspec["fovy"])))
            UsdGeom.Camera(cam.prim).CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
            if hasattr(cam, "add_distance_to_image_plane_to_frame"):
                cam.add_distance_to_image_plane_to_frame()
            self.cams[cname] = cam

        # Official Gemini 335Lg wrist camera mounted on `tool_mount` (embodiment.py)
        mount_path = None
        for prim in self.stage.Traverse():
            p = str(prim.GetPath())
            if p.startswith("/World/UR12e") and p.endswith("tool_mount"):
                mount_path = p
                break
        if mount_path is None:
            mount_path = "/World/UR12e"
        wcam_path = f"{mount_path}/OfficialWristCam"
        wprim = UsdGeom.Camera.Define(self.stage, wcam_path)
        w_fovy = float(self.cell["cameras"]["wrist"]["fovy"])
        wprim.CreateHorizontalApertureAttr(h_ap_cm * 10.0)
        wprim.CreateVerticalApertureAttr(v_ap_cm * 10.0)
        wprim.CreateFocalLengthAttr(_f_cm(w_fovy) * 10.0)
        wprim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
        wxf = UsdGeom.Xformable(wprim.GetPrim())
        wxf.ClearXformOpOrder()
        wxf.AddTranslateOp().Set(Gf.Vec3d(0.0140, 0.1103, 0.0649))
        qw, qx, qy, qz = _xyaxes_to_quat_wxyz([-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268])
        wxf.AddOrientOp().Set(Gf.Quatf(qw, qx, qy, qz))
        wcam = Camera(prim_path=wcam_path, resolution=res)
        wcam.initialize()
        if hasattr(wcam, "add_distance_to_image_plane_to_frame"):
            wcam.add_distance_to_image_plane_to_frame()
        self.cams["wrist"] = wcam

        # Diagnostic 3/4 Hero view
        hero = Camera(prim_path="/World/Cameras/HeroCam", resolution=(960, 540))
        hero.initialize()
        eye = np.array([1.25, -0.78, 0.62], dtype=np.float64)
        tgt = np.array([0.58, -0.04, 0.10], dtype=np.float64)
        hero.set_world_pose(position=eye, orientation=np.array(_xyaxes_to_quat_wxyz(_look_at_xyaxes(eye, tgt))), camera_axes="usd")
        hero.set_focal_length(2.0)
        UsdGeom.Camera(hero.prim).CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        self.cams["hero"] = hero

    def _init_rigid_prims(self) -> None:
        from isaacsim.core.prims import SingleRigidPrim

        self.fixture_rp = SingleRigidPrim(prim_path="/World/Fixture")
        self.fixture_rp.initialize()
        self.part_rps: dict[str, Any] = {}
        for bid, part in self.parts.items():
            rp = SingleRigidPrim(prim_path=part.prim_path)
            rp.initialize()
            self.part_rps[bid] = rp

    def _set_part_pose(self, bid: str, xyz: tuple[float, float, float], quat_wxyz: tuple[float, float, float, float]) -> None:
        rp = self.part_rps[bid]
        rp.set_world_pose(position=np.array(xyz, dtype=np.float64), orientation=np.array(quat_wxyz, dtype=np.float64))
        rp.set_linear_velocity(np.zeros(3, dtype=np.float64))
        rp.set_angular_velocity(np.zeros(3, dtype=np.float64))

    def _fixture_seats_world(self) -> dict[str, dict[str, Any]]:
        fx, fy, fyaw = self.fixture_pose
        c, s = math.cos(fyaw), math.sin(fyaw)

        def _w(lx_mm: float, ly_mm: float) -> tuple[float, float]:
            lx, ly = lx_mm * MM, ly_mm * MM
            return (fx + c * lx - s * ly, fy + s * lx + c * ly)

        seats: dict[str, dict[str, Any]] = {}
        tray = self.fixture_spec["tray"]
        tx, ty = _w(0.5 * sum(tray["inner_x"]), 0.5 * sum(tray["inner_y"]))
        seats["tray"] = {
            "kind": "tray",
            "xy": (tx, ty),
            "floor_z": tray["floor_z"] * MM,
            "top_z": tray["wall_top_z"] * MM,
            "half": (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM),
        }
        top_z = self.fixture_spec["block"]["top_z"] * MM
        for b in self.fixture_spec["bores"]:
            seats[b["id"]] = {
                "kind": "hole_vertical",
                "xy": _w(b["xy"][0], b["xy"][1]),
                "floor_z": b["floor_z"] * MM,
                "top_z": top_z,
                "diameter": b["diameter"] * MM,
            }
        for p in self.fixture_spec["hex_pockets"]:
            seats[p["id"]] = {
                "kind": "hex_pocket",
                "xy": _w(p["xy"][0], p["xy"][1]),
                "floor_z": p["floor_z"] * MM,
                "top_z": top_z,
                "across_flats": p["across_flats"] * MM,
                "yaw": math.pi / 2.0 + fyaw,
            }
        return seats

    def _seated_pose_for_goal(self, part_meta: dict[str, Any], seat_id: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        seats = self._fixture_seats_world()
        seat = seats[seat_id]
        sx, sy = seat["xy"]
        kind = str(part_meta["kind"])
        if seat["kind"] == "tray":
            if kind == "bolt":
                z = seat["floor_z"] + 0.5 * float(part_meta["across_flats"]) + 0.002
                yaw = self.fixture_pose[2] + math.pi * 0.5
                return (sx, sy, z), (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
            if kind == "washer":
                z = seat["floor_z"] + 0.5 * float(part_meta["thickness"]) + 0.001
                return (sx, sy, z), (1.0, 0.0, 0.0, 0.0)
            z = seat["floor_z"] + 0.5 * float(part_meta.get("thickness", part_meta.get("height", 0.025))) + 0.001
            return (sx, sy, z), (1.0, 0.0, 0.0, 0.0)
        if seat["kind"] == "hole_vertical":
            # Bolt stands head-up (`+X` -> `+Z`), bearing face resting on `top_z` (115 mm)
            k_h = float(part_meta["head_height"])
            L = float(part_meta["length"])
            # Body origin is middle of (k_h + L); under-head bearing face is at local x = 0.5*(L - k_h)
            under_head_x = 0.5 * (L - k_h)
            z_center = seat["top_z"] - under_head_x + 0.001
            return (sx, sy, z_center), _HEAD_UP_QUAT_WXYZ
        # hex_pocket: nut sits flat on pocket floor with flats aligned (`seat["yaw"]`)
        h_nut = float(part_meta.get("height", part_meta.get("thickness", 0.025)))
        yaw = seat["yaw"]
        return (sx, sy, seat["floor_z"] + 0.5 * h_nut + 0.001), (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))

    def _apply_targets(self, teleport: bool = False) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        n_dofs = self.robot.num_dof
        pos = np.zeros(n_dofs, dtype=np.float64)
        for k, idx in enumerate(self.arm_dof_indices):
            pos[idx] = self.q_target[k]
        # Official convention: gripper 1.0 = open (0.0 rad), 0.0 = closed (0.695 rad)
        g_rad = (1.0 - float(np.clip(self.gripper_target, 0.0, 1.0))) * 0.695
        for idx, sign in self.gripper_dof_signs:
            pos[idx] = sign * g_rad
        if teleport:
            self.robot.set_joint_positions(pos)
            self.robot.set_joint_velocities(np.zeros(n_dofs, dtype=np.float64))
        self.robot.apply_action(ArticulationAction(joint_positions=pos))

    def reset(self, task_id: str = "bolt_and_nut_to_fixture", seed: int = 0) -> dict[str, Any]:
        """Reset official competition scene, render exact 3-view RTX goal JPEGs, and return step-0 obs."""
        self.rng = np.random.default_rng(seed)
        self.active_task_id = task_id
        self.episode_id = f"{task_id}_s{seed}"
        self.step_count = 0

        tdef = self.tasks[task_id]
        if "variants" in tdef:
            var = tdef["variants"][seed % len(tdef["variants"])]
        else:
            var = tdef
        self.active_variant = var
        instrs = var["instructions"]
        raw_i = instrs[int(self.rng.integers(0, len(instrs)))]
        self.active_instruction = raw_i["text"] if isinstance(raw_i, dict) else str(raw_i)

        # Fixture pose (nominal with official public jitter ±4 cm, ±15 deg when seed > 0)
        nom = self.cell["fixture"]["nominal"]
        if seed == 0:
            fx, fy, fyaw = float(nom["xy"][0]), float(nom["xy"][1]), math.radians(float(nom["yaw_deg"]))
        else:
            fx = float(nom["xy"][0]) + float(self.rng.uniform(-0.04, 0.04))
            fy = float(nom["xy"][1]) + float(self.rng.uniform(-0.04, 0.04))
            fyaw = math.radians(float(nom["yaw_deg"]) + float(self.rng.uniform(-15.0, 15.0)))
        self.fixture_pose = (fx, fy, fyaw)
        from pxr import Gf

        q_fix = (math.cos(0.5 * fyaw), 0.0, 0.0, math.sin(0.5 * fyaw))
        self._fixture_t_op.Set(Gf.Vec3d(fx, fy, 0.0))
        self._fixture_o_op.Set(Gf.Quatf(*q_fix))
        self.fixture_rp.set_world_pose(
            position=np.array([fx, fy, 0.0], dtype=np.float64),
            orientation=np.array(q_fix, dtype=np.float64),
        )

        # Park unused kit parts far off-table, spawn active task parts in exact official spawn regions
        for idx_p, bid in enumerate(self.parts):
            self._set_part_pose(bid, (2.5 + 0.15 * idx_p, 2.5, 0.10), (1.0, 0.0, 0.0, 0.0))

        self.task_part_map: dict[str, str] = {}  # logical task part id -> body_id
        self.active_part_ids = []
        for pspec in var["parts"]:
            pid = str(pspec["part"])
            bid = f"{pid}_0"
            if bid not in self.parts:
                continue
            self.task_part_map[str(pspec["id"])] = bid
            self.active_part_ids.append(bid)
            sp = pspec["spawn"]
            jx, jy = sp.get("jitter", [0.0, 0.0])
            px = float(sp["xy"][0]) + (0.0 if seed == 0 else float(self.rng.uniform(-jx, jx)))
            py = float(sp["xy"][1]) + (0.0 if seed == 0 else float(self.rng.uniform(-jy, jy)))
            yaw = math.radians(float(sp.get("yaw_deg", 0.0)) + (0.0 if seed == 0 else float(self.rng.uniform(-sp.get("yaw_jitter_deg", 0.0), sp.get("yaw_jitter_deg", 0.0)))))
            meta = self.parts[bid].meta
            kind = str(meta["kind"])
            if kind == "bolt":
                z = 0.5 * float(meta["across_flats"]) + 0.002
            elif kind == "nut":
                z = 0.5 * float(meta.get("thickness", meta.get("height", 0.025))) + 0.002
            else:
                z = 0.5 * float(meta.get("thickness", 0.005)) + 0.002
            self._set_part_pose(bid, (px, py, z), (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)))

        # Reset robot to official HOME_Q with gripper open (1.0)
        self.q_target = HOME_Q.copy()
        self.gripper_target = 1.0
        self._apply_targets(teleport=True)

        for _ in range(18):
            self.world.step(render=False)
        for _ in range(4):
            self.world.step(render=True)

        # Render genuine 3-view RTX finished-scene goal images (`goal.wrist`, `goal.left`, `goal.right`)
        self.goal_jpegs = self._render_goal_views(var["goals"])
        return self.get_schema_v3_obs()

    def _render_goal_views(self, goals: list[dict[str, Any]]) -> dict[str, str]:
        """Render exact 640x360 RTX `goal.{wrist,left,right}` with every goal part physically seated."""
        saved: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for bid in self.active_part_ids:
            p, q = self.part_rps[bid].get_world_pose()
            saved[bid] = (np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))

        try:
            for g in goals:
                bid = self.task_part_map.get(str(g["part"]))
                seat_id = str(g["seat"])
                if bid is None:
                    continue
                xyz, qwxyz = self._seated_pose_for_goal(self.parts[bid].meta, seat_id)
                self._set_part_pose(bid, xyz, qwxyz)
            # Step PhysX + Fabric so RTX renders the exact physically seated goal scene
            for _ in range(5):
                self.world.step(render=True)
            goal_b64: dict[str, str] = {}
            for cname in ("wrist", "left", "right"):
                rgb = self.render_rgb(cname)
                goal_b64[cname] = self._encode_jpeg_b64(rgb)
            return goal_b64
        finally:
            for bid, (op, oq) in saved.items():
                self._set_part_pose(bid, tuple(op.tolist()), tuple(oq.tolist()))
            self._apply_targets(teleport=True)
            for _ in range(4):
                self.world.step(render=True)

    @staticmethod
    def _encode_jpeg_b64(rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def render_rgb(self, cam_name: str) -> np.ndarray:
        rgba = self.cams[cam_name].get_rgba()
        if rgba is None or rgba.size == 0:
            self.world.render()
            rgba = self.cams[cam_name].get_rgba()
        return np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()

    def get_schema_v3_obs(self) -> dict[str, Any]:
        """Return exact Schema v3 observation envelope matching `docs/api.md`."""
        q_all = self.robot.get_joint_positions()
        qd_all = self.robot.get_joint_velocities()
        q = [float(q_all[i]) for i in self.arm_dof_indices]
        qd = [float(qd_all[i]) for i in self.arm_dof_indices]
        g_open = float(self.gripper_target)
        if self.gripper_dof_signs:
            fj_idx, sign = self.gripper_dof_signs[0]
            fj_rad = float(q_all[fj_idx]) * sign
            g_open = float(np.clip(1.0 - fj_rad / 0.695, 0.0, 1.0))

        # Exact base-frame TCP pose via DQ kinematics (origin at UR base_link; 0.1314 = spacer 0.0244 + base_mount 0.007 + palm 0.100)
        from brain.control.dq_kinematics import UR12eDQKinematics

        kin = UR12eDQKinematics(base_pos=(0.0, 0.0, 0.0), tcp_offset=(0.0, 0.0, 0.1314))
        ee = kin.fk_ee(np.asarray(q, dtype=np.float64))
        # Rotate quat xyzw -> official wxyz
        qx, qy, qz, qw = ee.quat_xyzw.tolist()
        images = {cname: self._encode_jpeg_b64(self.render_rgb(cname)) for cname in ("wrist", "left", "right")}
        return {
            "schema_version": 3,
            "episode_id": self.episode_id,
            "step": self.step_count,
            "task_id": self.active_task_id,
            "instruction": self.active_instruction,
            "images": images,
            "goal": dict(self.goal_jpegs),
            "proprio": {
                "joint_pos": q,
                "joint_vel": qd,
                "gripper": g_open,
                "ee_pos": [round(float(v), 5) for v in ee.pos.tolist()],
                "ee_quat": [round(float(v), 6) for v in (qw, qx, qy, qz)],
            },
        }

    def step_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Apply one `joint_delta` or `action_chunk` (1-16) under official action limits and return next obs."""
        steps = action["actions"] if action.get("type") == "action_chunk" else [action]
        for act in steps[:16]:
            dq = np.clip(np.asarray(act["values"], dtype=np.float64).reshape(6), -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
            q_next = self.q_target + dq
            for j in range(6):
                lim = ELBOW_LIMIT if j == 2 else JOINT_LIMIT
                q_next[j] = float(np.clip(q_next[j], -lim, lim))
            self.q_target = q_next
            self.gripper_target = float(np.clip(float(act["gripper"]), 0.0, 1.0))
            self._apply_targets(teleport=False)
            for _ in range(self.substeps - 1):
                self.world.step(render=False)
            self.world.step(render=True)
            self.step_count += 1
        return self.get_schema_v3_obs()

    def evaluate_state(self) -> dict[str, Any]:
        """Compute official geometric goal check on live PhysX part poses."""
        seats = self._fixture_seats_world()
        goals = self.active_variant.get("goals", [])
        met = 0
        details = []
        for g in goals:
            bid = self.task_part_map.get(str(g["part"]))
            sid = str(g["seat"])
            seat = seats[sid]
            if bid is None:
                continue
            pos, qwxyz = self.part_rps[bid].get_world_pose()
            pos = np.asarray(pos, dtype=np.float64)
            xy_err = math.hypot(float(pos[0] - seat["xy"][0]), float(pos[1] - seat["xy"][1]))
            ok = False
            if seat["kind"] == "tray":
                fx, fy, fyaw = self.fixture_pose
                c, s = math.cos(fyaw), math.sin(fyaw)
                dx, dy = float(pos[0] - seat["xy"][0]), float(pos[1] - seat["xy"][1])
                lx, ly = c * dx + s * dy, -s * dx + c * dy
                ok = bool(abs(lx) <= seat["half"][0] and abs(ly) <= seat["half"][1] and float(pos[2]) <= seat["top_z"] + 0.03)
            elif seat["kind"] == "hole_vertical":
                ok = bool(xy_err <= 0.010 and float(pos[2]) <= seat["top_z"] + 0.025)
            else:
                ok = bool(xy_err <= 0.008 and abs(float(pos[2]) - (seat["floor_z"] + 0.013)) <= 0.015)
            if ok:
                met += 1
            details.append({"part": bid, "seat": sid, "xy_err_mm": round(float(xy_err) * 1000.0, 2), "z_mm": round(float(pos[2]) * 1000.0, 2), "ok": bool(ok)})
        return {"goals_met": int(met), "goals_total": int(len(goals)), "success": bool(met == len(goals) and len(goals) > 0), "details": details}
