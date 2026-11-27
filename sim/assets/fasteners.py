"""Parametric metric fasteners (M6/M8/M10 hex bolts, hex nuts, flat washers) and modular fixture plate.

Generates watertight, sim-ready OBJ meshes with accurate ISO metric dimensions and realistic masses
for NVIDIA Isaac Sim / PhysX. Drop-in custom CAD overrides are supported by placing matching
`.obj` / `.stl` / `.usd` files in `assets/custom_cad/`.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh

from sim.config import GENERATED_DIR


@dataclass(frozen=True)
class FastenerSpec:
    name: str
    kind: str  # "bolt" | "nut" | "washer" | "fixture"
    mass_kg: float
    material: str  # "steel_zinc" | "steel_dark" | "brass" | "aluminum"
    mesh_path: str
    # Nominal bounding dimensions (m) for scatter placement and clearance checks
    radius_m: float
    height_m: float


def _annular_prism(
    outer_r: float,
    inner_r: float,
    height: float,
    outer_sides: int = 32,
    inner_sides: int = 24,
    z_offset: float = 0.0,
) -> trimesh.Trimesh:
    """Create a watertight hollow prism (washer or hex nut) centred at Z in [z_offset, z_offset + height]."""
    # Use a common angular resolution for clean top/bottom quad rings if outer_sides == inner_sides,
    # otherwise triangulate cleanly via shapely/2D polygon extrusion when available or radial strips.
    n = math.lcm(outer_sides, inner_sides) if math.lcm(outer_sides, inner_sides) <= 96 else max(outer_sides, inner_sides)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)

    # For a hex outer profile (outer_sides == 6), evaluate exact flat-sided hex radius at each angle
    def _poly_radius(theta: np.ndarray, sides: int, circum_r: float) -> np.ndarray:
        if sides >= 20:
            return np.full_like(theta, circum_r)
        sector = 2.0 * math.pi / sides
        local = ((theta + sector / 2.0) % sector) - sector / 2.0
        apothem = circum_r * math.cos(math.pi / sides)
        return apothem / np.cos(local)

    r_out = _poly_radius(angles, outer_sides, outer_r)
    r_in = np.full_like(angles, inner_r)

    z0 = z_offset
    z1 = z_offset + height

    # 4 rings of n vertices: outer bottom, outer top, inner bottom, inner top
    ob = np.column_stack([r_out * np.cos(angles), r_out * np.sin(angles), np.full(n, z0)])
    ot = np.column_stack([r_out * np.cos(angles), r_out * np.sin(angles), np.full(n, z1)])
    ib = np.column_stack([r_in * np.cos(angles), r_in * np.sin(angles), np.full(n, z0)])
    it = np.column_stack([r_in * np.cos(angles), r_in * np.sin(angles), np.full(n, z1)])

    verts = np.vstack([ob, ot, ib, it])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        ob_i, ob_j = i, j
        ot_i, ot_j = n + i, n + j
        ib_i, ib_j = 2 * n + i, 2 * n + j
        it_i, it_j = 3 * n + i, 3 * n + j
        # Outer wall (+radial)
        faces.append([ob_i, ob_j, ot_j])
        faces.append([ob_i, ot_j, ot_i])
        # Inner bore wall (-radial)
        faces.append([ib_i, it_j, ib_j])
        faces.append([ib_i, it_i, it_j])
        # Top cap (+Z)
        faces.append([ot_i, ot_j, it_j])
        faces.append([ot_i, it_j, it_i])
        # Bottom cap (-Z)
        faces.append([ob_i, ib_j, ob_j])
        faces.append([ob_i, ib_i, ib_j])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def make_hex_bolt(
    shank_d: float,
    shank_len: float,
    head_af: float,
    head_h: float,
    thread_pitch: float,
) -> trimesh.Trimesh:
    """ISO hex-head bolt with ribbed thread rings along the lower shank (lying along +Z, head at Z=0)."""
    head_r = head_af / math.sqrt(3.0)  # across-flats -> circumradius
    head = trimesh.creation.cylinder(radius=head_r, height=head_h, sections=6)
    head.apply_translation([0.0, 0.0, head_h / 2.0])

    # Small washer-face collar under head
    collar = trimesh.creation.cylinder(radius=head_af * 0.48, height=0.0008, sections=24)
    collar.apply_translation([0.0, 0.0, head_h + 0.0004])

    # Core shank
    core_r = shank_d * 0.44
    shank = trimesh.creation.cylinder(radius=core_r, height=shank_len, sections=24)
    shank.apply_translation([0.0, 0.0, head_h + shank_len / 2.0])

    parts = [head, collar, shank]

    # Subtle machined thread ridges on the lower 70% of the shank for realistic metallic speculars
    thread_start = head_h + shank_len * 0.25
    thread_end = head_h + shank_len - thread_pitch * 0.6
    z = thread_start
    ridge_r = shank_d * 0.50
    ridge_h = thread_pitch * 0.52
    while z < thread_end:
        ring = trimesh.creation.cylinder(radius=ridge_r, height=ridge_h, sections=20)
        ring.apply_translation([0.0, 0.0, z])
        parts.append(ring)
        z += thread_pitch

    mesh = trimesh.util.concatenate(parts)
    # Orient bolt horizontally (resting stably on the mat) with centre of mass near origin
    rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0])
    mesh.apply_transform(rot)
    bounds = mesh.bounds
    mesh.apply_translation([-(bounds[0][0] + bounds[1][0]) / 2.0, 0.0, -bounds[0][2]])
    return mesh


def make_hex_nut(across_flats: float, bore_d: float, height: float) -> trimesh.Trimesh:
    """ISO hex nut with true hollow bore."""
    outer_r = across_flats / math.sqrt(3.0)
    return _annular_prism(outer_r=outer_r, inner_r=bore_d / 2.0, height=height, outer_sides=6, inner_sides=24)


def make_flat_washer(outer_d: float, inner_d: float, thickness: float) -> trimesh.Trimesh:
    """ISO flat washer with true hollow bore (minimum 2.0 mm thickness for robust PhysX contact)."""
    h = max(thickness, 0.0020)
    return _annular_prism(outer_r=outer_d / 2.0, inner_r=inner_d / 2.0, height=h, outer_sides=36, inner_sides=24)


def _tile_with_cutout(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    cx: float,
    cy: float,
    z_bottom: float,
    z_top: float,
    inner_r: float,
    inner_sides: int,
    inner_yaw: float = 0.0,
    chamfer_m: float = 0.0014,
) -> trimesh.Trimesh:
    """Create a watertight rectangular tile [x0,x1] x [y0,y1] x [z_bottom,z_top] with a chamfered cutout.

    `inner_sides == 6` produces an exact flat-sided hex pocket (circumradius `inner_r`, flat-aligned
    with `make_hex_nut` at `inner_yaw = 0.0`); `inner_sides >= 24` produces a smooth cylindrical bore.
    A machined `chamfer_m` x 45 deg lead-in bevel at `z_top` guides nuts/bolts flush when nudged in.
    """
    n_ring = 48 if inner_sides == 6 else max(24, inner_sides)

    # Corner angles of the outer rectangle wrt (cx, cy) so rectangle edges are exact
    corners = [(x1, y1), (x0, y1), (x0, y0), (x1, y0)]
    corner_angles = [math.atan2(qy - cy, qx - cx) % (2.0 * math.pi) for qx, qy in corners]
    base_angles = list(np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False))
    if inner_sides == 6:
        # Include exact hex vertices (every 60 deg + inner_yaw)
        for k in range(6):
            base_angles.append((inner_yaw + k * math.pi / 3.0) % (2.0 * math.pi))
    all_angles = sorted(base_angles + corner_angles)
    # Deduplicate angles closer than 1e-4 rad
    angles_list: list[float] = []
    for a in all_angles:
        if not angles_list or abs(a - angles_list[-1]) > 1e-4:
            angles_list.append(a)
    if len(angles_list) > 1 and (2.0 * math.pi - angles_list[-1] + angles_list[0]) < 1e-4:
        angles_list.pop()
    angles = np.asarray(angles_list, dtype=np.float64)
    n = len(angles)

    # Inner polygon radius along each ray (exact cavity radius + wider top lead-in chamfer mouth)
    ch = max(0.0, min(float(chamfer_m), 0.35 * (z_top - z_bottom)))
    z_ch = z_top - ch
    if inner_sides < 20:
        sector = 2.0 * math.pi / inner_sides
        rel = ((angles - inner_yaw + sector * 0.5) % sector) - sector * 0.5
        apothem = inner_r * math.cos(math.pi / inner_sides)
        r_in = apothem / np.cos(rel)
        apothem_ch = (inner_r + ch) * math.cos(math.pi / inner_sides)
        r_ch = apothem_ch / np.cos(rel)
    else:
        r_in = np.full(n, inner_r, dtype=np.float64)
        r_ch = np.full(n, inner_r + ch, dtype=np.float64)

    # Outer rectangle intersection distance along each ray from (cx, cy)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    r_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        t_best = float("inf")
        ca, sa = float(cos_a[i]), float(sin_a[i])
        if ca > 1e-9:
            t_best = min(t_best, (x1 - cx) / ca)
        elif ca < -1e-9:
            t_best = min(t_best, (x0 - cx) / ca)
        if sa > 1e-9:
            t_best = min(t_best, (y1 - cy) / sa)
        elif sa < -1e-9:
            t_best = min(t_best, (y0 - cy) / sa)
        r_out[i] = t_best
    # Clamp chamfer mouth safely inside outer tile boundary
    r_ch = np.minimum(r_ch, r_out - 0.0005)

    ob = np.column_stack([cx + r_out * cos_a, cy + r_out * sin_a, np.full(n, z_bottom)])
    ot = np.column_stack([cx + r_out * cos_a, cy + r_out * sin_a, np.full(n, z_top)])
    ib = np.column_stack([cx + r_in * cos_a, cy + r_in * sin_a, np.full(n, z_bottom)])
    im = np.column_stack([cx + r_in * cos_a, cy + r_in * sin_a, np.full(n, z_ch)])
    it = np.column_stack([cx + r_ch * cos_a, cy + r_ch * sin_a, np.full(n, z_top)])
    # Center vertex for bottom underside cap (at z_bottom)
    c_bot = np.array([[cx, cy, z_bottom]], dtype=np.float64)

    verts = np.vstack([ob, ot, ib, im, it, c_bot])
    c_idx = 5 * n
    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        ob_i, ob_j = i, j
        ot_i, ot_j = n + i, n + j
        ib_i, ib_j = 2 * n + i, 2 * n + j
        im_i, im_j = 3 * n + i, 3 * n + j
        it_i, it_j = 4 * n + i, 4 * n + j
        # Outer wall (+outward)
        faces.append([ob_i, ob_j, ot_j])
        faces.append([ob_i, ot_j, ot_i])
        # Vertical inner cavity wall (z_bottom -> z_ch)
        faces.append([ib_i, im_j, ib_j])
        faces.append([ib_i, im_i, im_j])
        # 45-deg machined CNC lead-in chamfer funnel (z_ch -> z_top)
        faces.append([im_i, it_j, im_j])
        faces.append([im_i, it_i, it_j])
        # Top annular deck (+Z)
        faces.append([ot_i, ot_j, it_j])
        faces.append([ot_i, it_j, it_i])
        # Bottom underside of solid annulus (-Z)
        faces.append([ob_i, ib_j, ob_j])
        faces.append([ob_i, ib_i, ib_j])
        # Cavity floor (+Z, facing up inside the hole/pocket)
        faces.append([c_idx, ib_i, ib_j])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def make_fixture_plate() -> trimesh.Trimesh:
    """Competition Fastener Fixture Plate (`180 x 110 x 18 mm`, OBJ base at Z=0, top at Z=0.018 m).

    Exact CAD slot coordinates (expressed in fixture CoM frame where bottom=-0.009m, top=+0.009m;
    add +0.009m to convert to OBJ Z-from-base coordinates):
    - Recessed Sorting Tray (`tray`): left half `X in [-0.084, -0.012], Y in [-0.043, +0.043]`
      (`72 x 86 mm`, recessed `10 mm` deep, floor at `z_base = 0.008 m` / `local_z = -0.001 m`).
    - 3 Cylindrical Bolt/Washer Holes (right-top row `Y = +0.0275 m`, depth `12 mm`, floor `z_base = 0.006 m`):
        * `hole_m6`  at `X = +0.0170 m`, radius `4.0 mm` (Ø8.0 mm bore for M6 shank/washer)
        * `hole_m8`  at `X = +0.0460 m`, radius `5.0 mm` (Ø10.0 mm bore for M8 shank/washer)
        * `hole_m10` at `X = +0.0750 m`, radius `6.0 mm` (Ø12.0 mm bore for M10 shank/washer)
    - 3 Recessed Hex Nut Pockets (right-bottom row `Y = -0.0275 m`, `local_yaw = 0.0` rad):
        * `hex_m6`   at `X = +0.0170 m`, circumradius `6.6 mm`, depth `6.0 mm` (floor `z_base = 0.012 m`)
        * `hex_m8`   at `X = +0.0460 m`, circumradius `8.4 mm`, depth `7.0 mm` (floor `z_base = 0.011 m`)
        * `hex_m10`  at `X = +0.0750 m`, circumradius `10.8 mm`, depth `8.0 mm` (floor `z_base = 0.010 m`)
    """
    parts: list[trimesh.Trimesh] = []

    def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
        b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
        b.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
        return b

    # 1. Continuous solid bottom base slab (Z in [0.000, 0.006], 180 x 110 mm)
    parts.append(_box(-0.090, 0.090, -0.055, 0.055, 0.000, 0.006))

    # 2. Left half: Recessed Sorting Tray (72 x 86 mm, 10 mm deep, floor at z_base=0.008 m)
    parts.append(_box(-0.084, -0.012, -0.043, 0.043, 0.006, 0.008))   # tray floor
    parts.append(_box(-0.090, -0.084, -0.055, 0.055, 0.006, 0.018))   # left outer wall
    parts.append(_box(-0.012, 0.002, -0.055, 0.055, 0.006, 0.018))    # center divider wall
    parts.append(_box(-0.084, -0.012, 0.043, 0.055, 0.006, 0.018))    # +Y tray wall
    parts.append(_box(-0.084, -0.012, -0.055, -0.043, 0.006, 0.018))  # -Y tray wall

    # 3. Right-top row (Y in [0.000, 0.055]): 3 Cylindrical Bolt/Washer Holes (depth 12 mm -> z_floor=0.006)
    hole_tiles = [
        (0.002, 0.0315, 0.0170, 0.0040),  # hole_m6
        (0.0315, 0.0605, 0.0460, 0.0050),  # hole_m8
        (0.0605, 0.0900, 0.0750, 0.0060),  # hole_m10
    ]
    for x0, x1, cx, r_hole in hole_tiles:
        parts.append(
            _tile_with_cutout(
                x0=x0, x1=x1, y0=0.000, y1=0.055,
                cx=cx, cy=0.0275,
                z_bottom=0.006, z_top=0.018,
                inner_r=r_hole, inner_sides=16,
            )
        )

    # 4. Right-bottom row (Y in [-0.055, 0.000]): 3 Recessed Hex Nut Pockets (6-sided, local_yaw=0.0)
    hex_tiles = [
        (0.002, 0.0315, 0.0170, 0.0066, 0.012),  # hex_m6 (depth 6 mm)
        (0.0315, 0.0605, 0.0460, 0.0084, 0.011),  # hex_m8 (depth 7 mm)
        (0.0605, 0.0900, 0.0750, 0.0108, 0.010),  # hex_m10 (depth 8 mm)
    ]
    for x0, x1, cx, r_hex, z_floor in hex_tiles:
        # Solid backing sub-slab between z=0.006 and pocket floor z_floor
        if z_floor > 0.006:
            parts.append(_box(x0, x1, -0.055, 0.000, 0.006, z_floor))
        parts.append(
            _tile_with_cutout(
                x0=x0, x1=x1, y0=-0.055, y1=0.000,
                cx=cx, cy=-0.0275,
                z_bottom=z_floor, z_top=0.018,
                inner_r=r_hex, inner_sides=6, inner_yaw=0.0,
            )
        )

    return trimesh.util.concatenate(parts)


def build_all_fasteners(out_dir: Path | None = None) -> list[FastenerSpec]:
    """Generate all metric fastener + fixture OBJ meshes and write a manifest JSON."""
    target_dir = (out_dir or GENERATED_DIR) / "fasteners"
    target_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        # Metric hex bolts (M6x25, M8x30, M10x35)
        (
            "bolt_m6", "bolt", 0.0085, "steel_zinc", 0.016, 0.010,
            lambda: make_hex_bolt(0.006, 0.025, 0.010, 0.004, 0.0012),
        ),
        (
            "bolt_m8", "bolt", 0.0165, "steel_dark", 0.019, 0.013,
            lambda: make_hex_bolt(0.008, 0.030, 0.013, 0.0053, 0.0015),
        ),
        (
            "bolt_m10", "bolt", 0.0290, "steel_zinc", 0.022, 0.017,
            lambda: make_hex_bolt(0.010, 0.035, 0.017, 0.0064, 0.0018),
        ),
        # Metric hex nuts (M6, M8, M10)
        (
            "nut_m6", "nut", 0.0025, "steel_zinc", 0.006, 0.005,
            lambda: make_hex_nut(0.010, 0.0055, 0.0052),
        ),
        (
            "nut_m8", "nut", 0.0052, "steel_dark", 0.008, 0.0068,
            lambda: make_hex_nut(0.013, 0.0072, 0.0068),
        ),
        (
            "nut_m10", "nut", 0.0110, "brass", 0.010, 0.0084,
            lambda: make_hex_nut(0.017, 0.0090, 0.0084),
        ),
        # Metric flat washers (M6, M8, M10)
        (
            "washer_m6", "washer", 0.0012, "steel_zinc", 0.0065, 0.0020,
            lambda: make_flat_washer(0.0125, 0.0064, 0.0020),
        ),
        (
            "washer_m8", "washer", 0.0022, "steel_zinc", 0.0085, 0.0020,
            lambda: make_flat_washer(0.0160, 0.0084, 0.0020),
        ),
        (
            "washer_m10", "washer", 0.0040, "brass", 0.0105, 0.0022,
            lambda: make_flat_washer(0.0200, 0.0105, 0.0022),
        ),
        # Competition Fastener Fixture Plate (180 x 110 x 18 mm: tray + 3 holes + 3 hex pockets)
        (
            "fixture_plate", "fixture", 0.680, "aluminum", 0.106, 0.018,
            make_fixture_plate,
        ),
    ]

    specs: list[FastenerSpec] = []
    for name, kind, mass_kg, material, radius_m, height_m, fn in builders:
        mesh = fn()
        obj_path = target_dir / f"{name}.obj"
        mesh.export(obj_path)
        specs.append(
            FastenerSpec(
                name=name,
                kind=kind,
                mass_kg=mass_kg,
                material=material,
                mesh_path=str(obj_path),
                radius_m=radius_m,
                height_m=height_m,
            )
        )

    (target_dir / "manifest.json").write_text(json.dumps([asdict(s) for s in specs], indent=2))
    return specs


if __name__ == "__main__":
    built = build_all_fasteners()
    print(f"Generated {len(built)} fastener/fixture meshes in {GENERATED_DIR / 'fasteners'}")
