"""Clean 3D architectural makerspace room modeled directly from `environment_images/` (sans humans & wires).

Reproduces the actual makerspace surrounding the workbench:
- Light polished concrete floor + matte off-white/grey walls + dark structural columns
- Glass window bay on the far wall + industrial ceiling beams & bright LED fluorescent fixtures
- Neighboring plywood/steel workbenches & wooden makerspace stools
- Iconic hanging orange cable reels & yellow quad power boxes seen overhead in `environment_images/`
"""
from __future__ import annotations

from sim.visuals.materials import create_pbr_material


def _bind(prim, mat) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _add_box(stage, path: str, pos: tuple[float, float, float], size: tuple[float, float, float], mat, yaw_deg: float = 0.0):
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if abs(yaw_deg) > 1e-3:
        xf.AddRotateZOp().Set(float(yaw_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    _bind(cube.GetPrim(), mat)
    return cube.GetPrim()


def _add_cyl(stage, path: str, pos: tuple[float, float, float], radius: float, height: float, mat, rot_x: float = 0.0):
    from pxr import Gf, UsdGeom

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    xf = UsdGeom.Xformable(cyl.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if abs(rot_x) > 1e-3:
        xf.AddRotateXOp().Set(float(rot_x))
    _bind(cyl.GetPrim(), mat)
    return cyl.GetPrim()


def build_makerspace_room(stage, materials: dict, table_height: float = 0.85) -> None:
    """Build the clean 3D makerspace architecture around the workbench under `/World/Room`."""
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, "/World/Room")
    z_floor = -table_height  # -0.85 m

    # Room PBR materials matched to environment_images/
    m_floor = create_pbr_material(stage, "/World/Looks/RoomConcrete", (0.64, 0.64, 0.62), roughness=0.78, metallic=0.0)
    m_wall = create_pbr_material(stage, "/World/Looks/RoomWall", (0.82, 0.83, 0.84), roughness=0.88, metallic=0.0)
    m_col = create_pbr_material(stage, "/World/Looks/RoomColumn", (0.14, 0.15, 0.17), roughness=0.55, metallic=0.35)
    m_ceil = create_pbr_material(stage, "/World/Looks/RoomCeiling", (0.58, 0.60, 0.62), roughness=0.82, metallic=0.05)
    m_glass = create_pbr_material(stage, "/World/Looks/RoomGlass", (0.18, 0.24, 0.30), roughness=0.12, metallic=0.2, clearcoat=0.8)
    m_wood_stool = create_pbr_material(stage, "/World/Looks/StoolWood", (0.76, 0.54, 0.24), roughness=0.45, clearcoat=0.3)
    m_steel = materials["steel_edge"]
    m_ply = materials["plywood"]
    m_orange = create_pbr_material(stage, "/World/Looks/PowerReelOrange", (0.86, 0.36, 0.06), roughness=0.42)
    m_yellow = create_pbr_material(stage, "/World/Looks/PowerBoxYellow", (0.90, 0.74, 0.08), roughness=0.45)
    m_blue_cab = create_pbr_material(stage, "/World/Looks/CabinetBlue", (0.12, 0.26, 0.56), roughness=0.50, metallic=0.2)
    m_light_bar = create_pbr_material(stage, "/World/Looks/FluorescentBar", (0.98, 0.99, 0.97), roughness=0.2)

    # 1. Concrete floor slab (10 x 10 m)
    _add_box(stage, "/World/Room/FloorSlab", (0.0, 0.0, z_floor - 0.025), (10.0, 10.0, 0.05), m_floor)

    # 2. Four room walls (8 x 8 m hall, 3.6 m ceiling height)
    h_room = 3.6
    z_mid = z_floor + h_room * 0.5
    _add_box(stage, "/World/Room/WallBack", (-3.8, 0.0, z_mid), (0.12, 8.2, h_room), m_wall)
    _add_box(stage, "/World/Room/WallFront", (4.2, 0.0, z_mid), (0.12, 8.2, h_room), m_wall)
    _add_box(stage, "/World/Room/WallLeft", (0.2, -4.0, z_mid), (8.2, 0.12, h_room), m_wall)
    _add_box(stage, "/World/Room/WallRight", (0.2, 4.0, z_mid), (8.2, 0.12, h_room), m_wall)
    _add_box(stage, "/World/Room/Ceiling", (0.2, 0.0, z_floor + h_room), (8.4, 8.4, 0.10), m_ceil)

    # Dark structural columns & glass window bay (matching environment_images/)
    for i, (cx, cy) in enumerate([(-3.5, -2.2), (-3.5, 2.2), (3.8, -2.2), (3.8, 2.2), (-1.4, -3.7), (1.8, -3.7)]):
        _add_box(stage, f"/World/Room/Column_{i}", (cx, cy, z_mid), (0.34, 0.34, h_room), m_col)
    _add_box(stage, "/World/Room/WindowBay", (-3.72, 0.0, z_floor + 1.85), (0.04, 4.0, 2.1), m_glass)

    # 3. Workbench legs under our main table (flush from floor to underside of 45 mm top)
    leg_h = table_height - 0.045
    for i, (lx, ly) in enumerate([(-0.38, -0.82), (-0.38, 0.82), (0.38, -0.82), (0.38, 0.82)]):
        _add_box(stage, f"/World/Room/MainBenchLeg_{i}", (lx, ly, z_floor + leg_h * 0.5), (0.055, 0.055, leg_h), m_steel)

    # 4. Neighboring makerspace workbenches + 3D-printer/cabinet bays in background
    neighbor_benches = [
        ("BenchBack", (-2.15, 0.0, 0.0), (0.95, 2.8, 0.045)),
        ("BenchRight", (0.1, 2.55, 0.0), (1.0, 1.8, 0.045)),
        ("BenchLeft", (-1.9, -2.55, 0.0), (1.2, 1.4, 0.045)),
    ]
    for name, (bx, by, bz), (sx, sy, sz) in neighbor_benches:
        _add_box(stage, f"/World/Room/{name}_Top", (bx, by, bz - sz * 0.5), (sx, sy, sz), m_ply)
        for j, (dx, dy) in enumerate([(-sx * 0.44, -sy * 0.44), (sx * 0.44, -sy * 0.44), (-sx * 0.44, sy * 0.44), (sx * 0.44, sy * 0.44)]):
            _add_box(stage, f"/World/Room/{name}_Leg_{j}", (bx + dx, by + dy, z_floor + leg_h * 0.5), (0.05, 0.05, leg_h), m_steel)

    # Dark 3D printers sitting on the back workbench (as seen behind the table in environment_images/)
    for i, py in enumerate([-0.95, -0.25, 0.45, 1.10]):
        _add_box(stage, f"/World/Room/Printer_{i}", (-2.25, py, 0.24), (0.44, 0.42, 0.48), m_col)

    # Blue makerspace storage cabinets along the right wall
    for i, cx in enumerate([-2.6, -1.5, -0.4]):
        _add_box(stage, f"/World/Room/BlueCab_{i}", (cx, 3.62, z_floor + 0.45), (0.95, 0.62, 0.90), m_blue_cab)

    # 5. Wooden makerspace stools around the benches (each stool grouped under one rotated Xform)
    from pxr import Gf

    stools = [(-1.35, -0.65), (-1.35, 0.75), (0.95, -0.65), (0.95, 0.55), (-1.15, 2.1)]
    c_leg = 0.132
    for i, (sx, sy) in enumerate(stools):
        sp = f"/World/Room/Stool_{i}"
        s_xf = UsdGeom.Xform.Define(stage, sp)
        s_xf.AddTranslateOp().Set(Gf.Vec3d(sx, sy, z_floor))
        s_xf.AddRotateZOp().Set(float(15 * i))
        _add_box(stage, f"{sp}/Seat", (0.0, 0.0, 0.640), (0.34, 0.34, 0.032), m_wood_stool)
        for j, (dx, dy) in enumerate([(-c_leg, -c_leg), (c_leg, -c_leg), (-c_leg, c_leg), (c_leg, c_leg)]):
            _add_box(stage, f"{sp}/Leg_{j}", (dx, dy, 0.312), (0.022, 0.022, 0.624), m_col)
        for r_idx, z_rail in enumerate([0.612, 0.20]):
            _add_box(stage, f"{sp}/RailX0_{r_idx}", (0.0, -c_leg, z_rail), (c_leg * 2, 0.018, 0.018), m_col)
            _add_box(stage, f"{sp}/RailX1_{r_idx}", (0.0, c_leg, z_rail), (c_leg * 2, 0.018, 0.018), m_col)
            _add_box(stage, f"{sp}/RailY0_{r_idx}", (-c_leg, 0.0, z_rail), (0.018, c_leg * 2, 0.018), m_col)
            _add_box(stage, f"{sp}/RailY1_{r_idx}", (c_leg, 0.0, z_rail), (0.018, c_leg * 2, 0.018), m_col)

    # 6. Overhead ceiling fluorescent light bars & hanging orange/yellow power reels
    for i, ly in enumerate([-1.8, -0.6, 0.6, 1.8]):
        _add_box(stage, f"/World/Room/CeilLight_{i}", (-0.4, ly, 2.38), (2.2, 0.14, 0.05), m_light_bar)
    for i, (rx, ry) in enumerate([(-1.2, -0.8), (-1.2, 0.8), (0.8, 1.4), (-2.2, 1.5)]):
        _add_cyl(stage, f"/World/Room/PowerReel_{i}", (rx, ry, 1.95), 0.14, 0.10, m_orange, rot_x=90.0)
        _add_box(stage, f"/World/Room/PowerBox_{i}", (rx, ry, 1.55), (0.14, 0.12, 0.26), m_yellow)
