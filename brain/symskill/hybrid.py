"""Geometry-first hybrid manipulation primitives.

Hand-owned schemas own the symbolic contract and contact geometry. Continuous execution is a
stable pose-error field inside waypoints whose clearance is checked explicitly against the fixture
and table model. Learning may adapt continuous offsets and reliability later; it does not invent
object names, seat names, or contact-critical geometry here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.scene import object_poses

BASE_Z = 0.187  # robot base is 187 mm above the tabletop world frame
PAD_PINCH_Z = 0.264  # proven 2F-140 pinch point along tool0 +Z
TCP_Z = 0.1314  # compiled gripperframe offset along tool0 +Z
PINCH_BEYOND_TCP = PAD_PINCH_Z - TCP_Z

# Robotiq 2F-140 gap calibration measured in MuJoCo by the proven submission runtime.
_G2F_CMD = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_G2F_GAP = np.array([-0.0006, -0.0004, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272])

PARTS = {
    "bolt_m16x50": dict(kind="bolt", across_flats=0.024, diameter=0.016, length=0.050, head_height=0.010),
    "bolt_m24x70": dict(kind="bolt", across_flats=0.036, diameter=0.024, length=0.070, head_height=0.015),
    "bolt_m30x100": dict(kind="bolt", across_flats=0.046, diameter=0.030, length=0.100, head_height=0.0187),
    "nut_m12": dict(kind="nut", across_flats=0.018, thickness=0.0108),
    "nut_m16": dict(kind="nut", across_flats=0.024, thickness=0.0148),
    "nut_m20": dict(kind="nut", across_flats=0.030, thickness=0.0180),
    "nut_m24": dict(kind="nut", across_flats=0.036, thickness=0.0215),
    "nut_m30": dict(kind="nut", across_flats=0.046, thickness=0.0256),
    "nut_m36": dict(kind="nut", across_flats=0.055, thickness=0.0310),
    "washer_m12": dict(kind="washer", outer_diameter=0.024, thickness=0.0025),
    "washer_m16": dict(kind="washer", outer_diameter=0.030, thickness=0.0030),
    "washer_m20": dict(kind="washer", outer_diameter=0.037, thickness=0.0030),
    "washer_m33": dict(kind="washer", outer_diameter=0.060, thickness=0.0050),
}

FIXTURE_BLOCK_MIN = np.array([-0.026, -0.115])
FIXTURE_BLOCK_MAX = np.array([0.125, 0.115])
FIXTURE_SEATS_LOCAL = {
    "tray": dict(xy=(-0.0735, 0.000), floor_z=0.004, top_z=0.022, kind="tray"),
    "hex_m24": dict(xy=(0.07735, -0.0825), floor_z=0.105, top_z=0.115, kind="hex_pocket", flats_m=0.041),
    "hex_m30": dict(xy=(0.07735, 0.0775), floor_z=0.102, top_z=0.115, kind="hex_pocket", flats_m=0.051),
    "hex_m36": dict(xy=(0.07735, -0.0050), floor_z=0.100, top_z=0.115, kind="hex_pocket", flats_m=0.060),
}

# Modelled tool footprint in the horizontal tool-mount frame. The opening-axis endpoints are the
# wide jaws; +Y is the wrist-camera side. Clearance selection uses these points, not a mean TCP.
JAW_HALF_SPAN_M = 0.046
WRIST_SIDE_M = 0.110
MIN_HORIZONTAL_CLEARANCE_M = 0.006
POSE_MARGIN_M = 0.004
ROTATION_RATE_RAD_S = 2.0
CLEARANCE_RISK_FREE_M = 0.050
CLEARANCE_RISK_SECONDS = 0.20


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def R_down_with_yaw(finger_open_yaw: float) -> np.ndarray:
    """tool_mount rotation: +Z down, +X finger-opening axis at world yaw."""
    x = np.array([math.cos(finger_open_yaw), math.sin(finger_open_yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def g2f_cmd_for_gap(gap_m: float) -> float:
    return float(np.clip(np.interp(gap_m, _G2F_GAP[1:], _G2F_CMD[1:]), 0.0, 1.0))


def seat_world_pos(fixture_xy: np.ndarray, fixture_yaw: float, seat_id: str) -> np.ndarray:
    s = FIXTURE_SEATS_LOCAL[seat_id]
    c, sn = math.cos(fixture_yaw), math.sin(fixture_yaw)
    lx, ly = s["xy"]
    return np.array([fixture_xy[0] + c * lx - sn * ly,
                     fixture_xy[1] + sn * lx + c * ly, float(s["top_z"])], dtype=np.float64)


def signed_hex_yaw_delta(current_yaw: float, desired_yaw: float) -> float:
    """Signed nearest 60-degree-equivalent rotation from a nut yaw to its seat yaw."""
    return (desired_yaw - current_yaw + math.pi / 6.0) % (math.pi / 3.0) - math.pi / 6.0


def seat_tool_yaw_for_measured_nut(T_part_world: np.ndarray, fixture_yaw: float, base_tool_yaw: float) -> float:
    """Tool yaw that rotates the measured held nut onto the pocket's nearest equivalent flat alignment.

    Grasping does not guarantee that the nut's body x flat normal starts aligned with the gripper's
    opening axis. The wrist rotation is therefore corrected by the measured held-nut yaw error rather
    than assuming a fixed nominal grasp alignment.
    """
    R = np.asarray(T_part_world, dtype=np.float64)[:3, :3]
    nut_yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    desired = fixture_yaw + math.pi / 2.0
    yaw = base_tool_yaw + signed_hex_yaw_delta(nut_yaw, desired)
    return (yaw + math.pi) % (2.0 * math.pi) - math.pi


def fixture_yaw(T_fixture: np.ndarray) -> float:
    return float(math.atan2(T_fixture[1, 0], T_fixture[0, 0]))


def obb_xy_distance(p_xy: np.ndarray, fixture_xy: np.ndarray, yaw: float) -> float:
    """Signed horizontal distance to the fixture block OBB (negative inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p_xy, dtype=np.float64) - fixture_xy
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    q = np.maximum(np.maximum(FIXTURE_BLOCK_MIN - local, local - FIXTURE_BLOCK_MAX), 0.0)
    outside = float(np.linalg.norm(q))
    if outside > 0.0:
        return outside
    return float(-min(local[0] - FIXTURE_BLOCK_MIN[0], FIXTURE_BLOCK_MAX[0] - local[0],
                     local[1] - FIXTURE_BLOCK_MIN[1], FIXTURE_BLOCK_MAX[1] - local[1]))


def tool_clearance(center_xy: np.ndarray, yaw: float, fixture_xy: np.ndarray, fixture_y: float) -> float:
    """Minimum explicit horizontal clearance of the modelled jaw/wrist footprint to the fixture."""
    x = np.array([math.cos(yaw), math.sin(yaw)])
    y = np.array([math.sin(yaw), -math.cos(yaw)])
    pts = [center_xy, center_xy + JAW_HALF_SPAN_M * x, center_xy - JAW_HALF_SPAN_M * x,
           center_xy + WRIST_SIDE_M * y]
    return min(obb_xy_distance(p, fixture_xy, fixture_y) for p in pts)



# ---------------------------------------------------------------------------
# CAD collision geometry used by swept-path feasibility checks
# ---------------------------------------------------------------------------

FIXTURE_TOP_Z = 0.115
CAMERA_CENTER_LOCAL = np.array([0.0140, 0.1100, -0.2140])  # proven wrist bracket, relative to pinch
CAMERA_RADIUS_M = 0.048
GRIPPER_CENTER_LOCAL = np.array([0.0, 0.0, -0.1015])
GRIPPER_RADIUS_M = 0.028
PAD_HALF_WIDTH_Y = 0.0135
PAD_RADIUS_M = 0.006
SWEEP_STEP_M = 0.010
TABLE_CONTACT_SLOP_M = 0.0005  # measured resting-contact numerical penetration allowance

BORES_LOCAL = {
    "bore_m16": dict(xy=(0.0072, 0.0035), floor_z=0.060, top_z=0.115, radius=0.010),
    "bore_m24": dict(xy=(0.0072, 0.0860), floor_z=0.040, top_z=0.115, radius=0.014),
    "bore_m30": dict(xy=(0.0072, -0.0825), floor_z=0.010, top_z=0.115, radius=0.0175),
}


TRAY_SOLID_BOXES_LOCAL = (
    # CAD tray floor and perimeter walls, metres, fixture local.
    (np.array([-0.125, -0.115, 0.000]), np.array([0.125, 0.115, 0.004])),
    (np.array([-0.125, -0.115, 0.004]), np.array([-0.121, 0.115, 0.022])),
    (np.array([-0.121, -0.115, 0.004]), np.array([-0.026, -0.111, 0.022])),
    (np.array([-0.121, 0.111, 0.004]), np.array([-0.026, 0.115, 0.022])),
)


def sd_box3(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Signed distance to an axis-aligned box (negative inside)."""
    c = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    q = np.abs(np.asarray(p, dtype=np.float64) - c) - half
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(np.max(q)), 0.0))


def regular_hex_vertices(across_flats: float) -> np.ndarray:
    r = float(across_flats) / math.sqrt(3.0)
    return np.array([[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)]
                     for k in range(6)], dtype=np.float64)


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(u, v, w):
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True

    def on_segment(u, v, w):
        return (min(u[0], v[0]) - 1e-12 <= w[0] <= max(u[0], v[0]) + 1e-12
                and min(u[1], v[1]) - 1e-12 <= w[1] <= max(u[1], v[1]) + 1e-12)

    return ((abs(o1) < 1e-12 and on_segment(a, b, c))
            or (abs(o2) < 1e-12 and on_segment(a, b, d))
            or (abs(o3) < 1e-12 and on_segment(c, d, a))
            or (abs(o4) < 1e-12 and on_segment(c, d, b)))


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Monotonic-chain convex hull, robust for duplicate and nearly collinear projected vertices."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=np.float64)})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 1e-14:
            lower.pop()
        lower.append(q)
    upper = []
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 1e-14:
            upper.pop()
        upper.append(q)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull if hull else pts, dtype=np.float64)


def convex_polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact overlap test for two convex xy polygons, including edge crossing without vertices inside."""
    def inside(poly, q):
        signs = []
        for i in range(len(poly)):
            u, v = poly[i], poly[(i + 1) % len(poly)]
            signs.append((v[0] - u[0]) * (q[1] - u[1]) - (v[1] - u[1]) * (q[0] - u[0]))
        signs = np.asarray(signs)
        return bool(np.all(signs >= -1e-12) or np.all(signs <= 1e-12))

    if any(inside(b, q) for q in a) or any(inside(a, q) for q in b):
        return True
    for i in range(len(a)):
        a0, a1 = a[i], a[(i + 1) % len(a)]
        for j in range(len(b)):
            if _segments_intersect(a0, a1, b[j], b[(j + 1) % len(b)]):
                return True
    return False


def hex_xy_sd(p_xy: np.ndarray, across_flats: float) -> float:
    """Exact xy signed distance to a regular hexagon with flat normals at ±y (fixture-local CAD)."""
    r = float(across_flats) / math.sqrt(3.0)
    verts = np.array([[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)]
                      for k in range(6)], dtype=np.float64)
    p = np.asarray(p_xy, dtype=np.float64)
    dmin = float("inf")
    inside = True
    for i in range(6):
        a, b = verts[i], verts[(i + 1) % 6]
        edge = b - a
        dmin = min(dmin, float(np.linalg.norm(p - (a + np.clip(np.dot(p - a, edge) / np.dot(edge, edge), 0.0, 1.0) * edge))))
        if edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0]) < 0.0:
            inside = False
    return -dmin if inside else dmin


def sd_extruded_xy_shape(p: np.ndarray, xy_center, floor_z: float, top_z: float, xy_sd: float) -> float:
    """Signed distance to a vertical prism whose horizontal cross-section signed distance is xy_sd."""
    zc = 0.5 * (floor_z + top_z)
    zh = 0.5 * (top_z - floor_z)
    zsd = abs(float(p[2]) - zc) - zh
    if xy_sd <= 0.0 and zsd <= 0.0:
        return float(max(xy_sd, zsd))
    return float(math.hypot(max(xy_sd, 0.0), max(zsd, 0.0)))


def fixture_sdf(p_world: np.ndarray, fixture_xy: np.ndarray, fyaw: float) -> float:
    """CAD signed distance to the fixture solid in tabletop world coordinates.

    The raised block is exact. Hex pockets and cylindrical bores are subtracted as vertical CAD
    prisms, including the 4 mm linear pocket lead-ins. This is the collision geometry used
    for swept feasibility, not a target-point OBB.
    """
    x, y, z = np.asarray(p_world, dtype=np.float64)
    c, sn = math.cos(fyaw), math.sin(fyaw)
    dx, dy = x - float(fixture_xy[0]), y - float(fixture_xy[1])
    lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    p = np.array([lx, ly, z], dtype=np.float64)
    lo = np.array([FIXTURE_BLOCK_MIN[0], FIXTURE_BLOCK_MIN[1], 0.0])
    hi = np.array([FIXTURE_BLOCK_MAX[0], FIXTURE_BLOCK_MAX[1], FIXTURE_TOP_Z])
    sd = sd_box3(p, lo, hi)
    for blo, bhi in TRAY_SOLID_BOXES_LOCAL:
        sd = min(sd, sd_box3(p, blo, bhi))
    for seat in FIXTURE_SEATS_LOCAL.values():
        if seat["kind"] != "hex_pocket":
            continue
        flats = float(seat["flats_m"])
        # Hex pockets have a 4 mm linear lead-in over the top 4 mm (fixture CAD). Model the
        # frustum rather than falsely treating the mouth as a sharp vertical extrusion.
        chamfer = 0.004
        z_mouth = float(seat["top_z"]) - chamfer
        if float(p[2]) > z_mouth:
            frac = min(1.0, (float(p[2]) - z_mouth) / chamfer)
            flats += 2.0 * chamfer * frac
        hxy = hex_xy_sd(np.array([lx, ly]) - np.asarray(seat["xy"]), flats)
        void = sd_extruded_xy_shape(p, seat["xy"], float(seat["floor_z"]), float(seat["top_z"]), hxy)
        sd = max(sd, -void)
    for bore in BORES_LOCAL.values():
        radial = float(np.linalg.norm(np.array([lx, ly]) - np.asarray(bore["xy"]))) - float(bore["radius"])
        void = sd_extruded_xy_shape(p, bore["xy"], float(bore["floor_z"]), float(bore["top_z"]), radial)
        sd = max(sd, -void)
    return float(sd)


def gap_for_g2f_cmd(cmd: float) -> float:
    """Measured 2F-140 inner pad gap for a normalized command, inverse of the calibration curve."""
    return float(np.interp(cmd, _G2F_CMD, _G2F_GAP))


_HULL_CACHE: dict[str, np.ndarray] = {}


def part_hull_points(part_class: str) -> np.ndarray:
    """Full collision-hull vertices in the part body frame, loaded from the engine CAD assets."""
    if part_class in _HULL_CACHE:
        return _HULL_CACHE[part_class]
    from brain.symskill.cell import import_engine  # noqa: PLC0415

    import_engine()
    import rc_engine.tasks.tabletop as tabletop  # noqa: PLC0415

    path = tabletop.KIT[part_class].hull_path or tabletop.KIT[part_class].mesh_path
    pts = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("v "):
            pts.append([float(x) for x in line.split()[1:4]])
    if not pts:
        raise ValueError(f"no collision hull vertices in {path}")
    out = np.asarray(pts, dtype=np.float64)
    _HULL_CACHE[part_class] = out
    return out


def tool_collision_spheres(center: np.ndarray, R: np.ndarray, gap_m: float) -> list[tuple[np.ndarray, float, str]]:
    """Conservative collision spheres of the camera bracket, gripper body and both pads.

    Positions are relative to the calibrated pinch point in the tool-mount frame. The bracket
    centre/radius is the proven real-cell envelope from kinematics_safety; pad spheres cover the
    rubber pad faces at the measured aperture.
    """
    out = [(center + R @ CAMERA_CENTER_LOCAL, CAMERA_RADIUS_M, "wrist_camera"),
           (center + R @ GRIPPER_CENTER_LOCAL, GRIPPER_RADIUS_M, "gripper_body")]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 0.0, 1.0):
            local = np.array([sx * 0.5 * gap_m, sy * PAD_HALF_WIDTH_Y, 0.0])
            out.append((center + R @ local, PAD_RADIUS_M, "finger_pad"))
    return out


def swept_fixture_clearance(p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, R1: np.ndarray,
                            fixture_xy: np.ndarray, fyaw: float, gap_m: float,
                            part_class: str | None = None, step_m: float = SWEEP_STEP_M,
                            part_rel: tuple[np.ndarray, np.ndarray] | None = None,
                            gap1_m: float | None = None) -> tuple[float, dict]:
    """Minimum fixture/table clearance along the swept pose path of tool and optional held nut.

    Linear translation and SLERP rotation sample the continuous path at <=10 mm translation. The
    held part is represented by all collision-hull vertices in the measured part-in-tool transform,
    not by a mean TCP point. Positive means clear; negative means penetration.
    """
    from scipy.spatial.transform import Rotation, Slerp  # noqa: PLC0415

    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    trans_n = int(math.ceil(float(np.linalg.norm(p1 - p0)) / step_m)) + 1
    rot_angle = float(np.linalg.norm(ur_ik._pose_err(np.block([[R0, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]),
                                                    np.block([[R1, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))[3:]))
    rot_n = int(math.ceil(rot_angle * PAD_PINCH_Z / step_m)) + 1
    n = max(4, trans_n, rot_n)
    times = np.linspace(0.0, 1.0, n)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))
    rots = slerp(times)
    best = (float("inf"), {"kind": "none"})
    part_pts = None
    if part_class is not None and part_class in PARTS and PARTS[part_class]["kind"] == "nut":
        part_pts = part_hull_points(part_class)
    for i, a in enumerate(times):
        p = (1.0 - a) * p0 + a * p1
        R = rots[i].as_matrix()
        gap = gap_m if gap1_m is None else (1.0 - a) * gap_m + a * float(gap1_m)
        for c, rad, kind in tool_collision_spheres(p, R, gap):
            raw_tbl = float(c[2] - rad)
            tbl = raw_tbl + TABLE_CONTACT_SLOP_M
            # Fast exact-sign broadphase: above the highest fixture solid there can be no fixture
            # contact. The positive value is a lower-bound surrogate only; negative/edge cases still
            # use the detailed CAD signed distance. Contact slop applies to the table only, never
            # to this fixture-height broadphase.
            if raw_tbl > FIXTURE_TOP_Z:
                cl = min(raw_tbl - FIXTURE_TOP_Z, tbl)
            else:
                cl = min(fixture_sdf(c, fixture_xy, fyaw) - rad, tbl)
            if cl < best[0]:
                best = (cl, {"kind": kind, "point": c.tolist(), "radius": rad, "t": float(a)})
        if part_pts is not None:
            if part_rel is None:
                raise ValueError("carried-part sweep requires the measured part-in-tool transform")
            rel_R, rel_pos = part_rel
            centre = p + R @ rel_pos
            world = centre[None, :] + (part_pts @ rel_R.T @ R.T)
            for j, q in enumerate(world):
                raw_z = float(q[2])
                if raw_z > FIXTURE_TOP_Z:
                    cl = min(raw_z - FIXTURE_TOP_Z, raw_z + TABLE_CONTACT_SLOP_M)
                else:
                    cl = min(fixture_sdf(q, fixture_xy, fyaw), raw_z + TABLE_CONTACT_SLOP_M)
                if cl < best[0]:
                    best = (cl, {"kind": "held_part", "point": q.tolist(), "sample": int(j), "t": float(a)})
    return best

def pose_uncertainty_margin(cov: np.ndarray | None) -> float:
    if cov is None or not np.asarray(cov).size:
        return POSE_MARGIN_M
    c = np.asarray(cov, dtype=np.float64)
    return float(max(POSE_MARGIN_M, 3.0 * math.sqrt(max(c[0, 0], c[1, 1]))))


def choose_clear_yaw(center_xy, fixture_xy, fyaw: float, preferred_yaw: float, symmetry: float,
                     margin: float = MIN_HORIZONTAL_CLEARANCE_M) -> tuple[float, float] | None:
    """Best finger-opening yaw among object-symmetry equivalents, or None if none is feasible."""
    best = None
    n = max(1, int(round(2 * math.pi / symmetry)))
    for k in range(n):
        yaw = preferred_yaw + k * symmetry
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        cl = tool_clearance(center_xy, yaw, fixture_xy, fyaw)
        align = abs((yaw - preferred_yaw + math.pi) % (2 * math.pi) - math.pi)
        score = cl - 0.002 * align
        if best is None or score > best[1]:
            best = (yaw, cl)
    if best is None or best[1] < margin:
        return None
    return best


@dataclass(frozen=True)
class PrimitiveSchema:
    """Auditable hand-owned primitive contract."""
    name: str
    params: tuple[str, ...]
    pre: frozenset
    add: frozenset
    delete: frozenset
    contact_critical: bool
    symmetry_rad: float


SCHEMAS = {
    "pick_flat_nut": PrimitiveSchema(
        "pick_flat_nut", ("part",),
        frozenset({("GripperOpen",), ("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Holding", "part", "flat_nut")}),
        frozenset({("GripperOpen",), ("AtTable", "part")}), True, math.pi / 3.0),
    "topple_edge_nut": PrimitiveSchema(
        "topple_edge_nut", ("part",),
        frozenset({("GripperOpen",), ("AtTable", "part"), ("Posture", "part", "on_edge")}),
        frozenset({("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Posture", "part", "on_edge")}), True, math.pi),
    "seat_nut_pocket": PrimitiveSchema(
        "seat_nut_pocket", ("part", "seat"),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat"), ("FitsSeat", "part", "seat")}),
        frozenset({("GripperOpen",), ("InSeat", "part", "seat")}),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat")}), True, math.pi / 3.0),
}


def validate_schemas() -> None:
    for s in SCHEMAS.values():
        assert s.contact_critical, f"{s.name}: contact-critical primitive lacks explicit geometry flag"
        assert s.params and "part" in s.params, f"{s.name}: schemas bind measured object ids, not invented atoms"


@dataclass
class MoveResult:
    ok: bool
    pos_err: float
    ori_err: float
    reason: str = ""


class HybridExecutor:
    """Execute hand-owned nut primitives through the existing rate-free servo adapter."""

    def __init__(self, sim, budget_s: float | None = None):
        self.sim = sim
        self.budget_s = budget_s or sim.budget_s
        self.t0 = sim.time()
        self.events: list[dict] = []
        self.grasp_yaw: float | None = None
        self.motion_observer = None

    def out_of_time(self) -> bool:
        return self.sim.time() - self.t0 >= self.budget_s or self.sim.done()

    def _world_pos(self, T: np.ndarray) -> np.ndarray:
        p = T[:3, 3].copy()
        p[2] += BASE_Z
        return p

    def tcp_target_for_pinch(self, p_world: np.ndarray, R_tool: np.ndarray) -> np.ndarray:
        """gripperframe target for a desired 2F-140 pinch pose in tabletop world coordinates."""
        p_base = np.asarray(p_world, dtype=np.float64).copy()
        p_base[2] -= BASE_Z
        zax = R_tool[:, 2]
        T = np.eye(4)
        T[:3, :3] = R_tool @ rz(-math.pi / 2.0)
        T[:3, 3] = p_base - zax * PINCH_BEYOND_TCP
        return T

    def _scaled_pose_error(self, Tcur: np.ndarray, Ttgt: np.ndarray, max_lin: float, max_ang: float) -> np.ndarray:
        e = ur_ik._pose_err(Tcur, Ttgt)
        dt = self.sim.PERIOD
        lp = float(np.linalg.norm(e[:3]))
        la = float(np.linalg.norm(e[3:]))
        s = min(1.0, max_lin * dt / max(lp, 1e-12), max_ang * dt / max(la, 1e-12))
        return e * s

    def move_pinch(self, p_world, R_tool, gripper: float, timeout_s: float = 5.0,
                   pos_tol: float = 0.0015, ori_tol: float = 0.04,
                   max_lin: float = 0.22, max_ang: float = 2.0,
                   collision_context: dict | None = None) -> MoveResult:
        """Servo the pinch point with a contractive pose-error field, rate-limited per control period."""
        Ttgt = self.tcp_target_for_pinch(p_world, R_tool)
        # Progress-based completion: compare measured error reduction with the contraction the
        # field commanded over a sliding window. There is no extrapolated wall/simulated-clock
        # deadline; `timeout_s` remains only for interface compatibility with older callers.
        progress: list[tuple[float, float, float]] = []
        prev_p = self.pinch_pos_world() if collision_context is not None else None
        prev_R = self.current_tool_rotation() if collision_context is not None else None
        prev_gap = gap_for_g2f_cmd(float(self.sim.gripper())) if collision_context is not None else None
        last = MoveResult(False, 1e9, 1e9, "timeout")
        while not self.out_of_time():
            Tcur = ur_ik.fk_tcp(self.sim.q())
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            err_scalar = pe / max(max_lin, 1e-9) + oe / max(max_ang, 1e-9)
            now = self.sim.time()
            while progress and now - progress[0][0] > 1.0 + 1e-9:
                progress.pop(0)
            if progress and now - progress[0][0] >= 1.0 - 1e-9:
                expected = sum(row[2] for row in progress)
                actual = progress[0][1] - err_scalar
                if expected > 1e-6 and actual < 0.10 * expected:
                    return MoveResult(False, pe, oe, "progress stall")
            last = MoveResult(False, pe, oe, "progress stall")
            if pe <= pos_tol and oe <= ori_tol:
                return MoveResult(True, pe, oe)
            e = self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang)
            commanded = (float(np.linalg.norm(e[:3])) / max(max_lin, 1e-9)
                         + float(np.linalg.norm(e[3:])) / max(max_ang, 1e-9))
            progress.append((now, err_scalar, commanded))
            J = ur_ik.jacobian_tcp(self.sim.q())
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(6), e)
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            self.sim._send(self.sim.q() + step - self.sim.target(), gripper)
            if collision_context is not None:
                cur_p = self.pinch_pos_world()
                cur_R = self.current_tool_rotation()
                cur_gap = gap_for_g2f_cmd(float(self.sim.gripper()))
                clearance, witness = swept_fixture_clearance(
                    prev_p, prev_R, cur_p, cur_R,
                    collision_context["fixture_xy"], collision_context["fixture_yaw"],
                    prev_gap, collision_context.get("part_class"),
                    part_rel=collision_context.get("part_rel"), gap1_m=cur_gap)
                if clearance < collision_context.get("margin", -0.0002):
                    self.events.append({"primitive": "swept_clearance", "failure": "commanded joint path intersects fixture or table",
                                        "clearance": clearance, "witness": witness})
                    return MoveResult(False, pe, oe, "commanded path collision")
                prev_p, prev_R, prev_gap = cur_p, cur_R, cur_gap
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def current_tool_rotation(self) -> np.ndarray:
        """Current tool-mount rotation inferred from the TCP rotation convention used by tcp_target_for_pinch."""
        return ur_ik.fk_tcp(self.sim.q())[:3, :3] @ rz(math.pi / 2.0)

    def move_pinch_checked(self, p_world, R_tool, gripper: float, timeout_s: float = 5.0,
                           pos_tol: float = 0.0015, ori_tol: float = 0.04,
                           max_lin: float = 0.22, max_ang: float = 2.0,
                           part_class: str | None = None, sweep_margin: float = -0.0002,
                           part_name: str | None = None) -> MoveResult:
        """move_pinch gated by swept collision geometry; no descent or push starts after a failed sweep."""
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        p0 = self.pinch_pos_world()
        R0 = self.current_tool_rotation()
        gap = gap_for_g2f_cmd(float(gripper))
        part_rel = None
        if part_name is not None and part_name in poses:
            Tpart = poses[part_name][1]
            Rpart = Tpart[:3, :3]
            part_centre = self._world_pos(Tpart)
            part_rel = (R0.T @ Rpart, R0.T @ (part_centre - p0))
        clearance, witness = swept_fixture_clearance(p0, R0, np.asarray(p_world, dtype=np.float64), R_tool,
                                                     fx, fyaw, gap, part_class,
                                                     part_rel=part_rel)
        if clearance < sweep_margin:
            self.events.append({"primitive": "swept_clearance", "failure": "swept path intersects fixture or table",
                                "clearance": clearance, "witness": witness, "target": np.asarray(p_world).tolist()})
            return MoveResult(False, float("inf"), float("inf"), "swept clearance violation")
        collision_context = {"fixture_xy": fx, "fixture_yaw": fyaw, "part_class": part_class,
                             "part_rel": part_rel, "margin": sweep_margin}
        return self.move_pinch(p_world, R_tool, gripper, timeout_s, pos_tol, ori_tol, max_lin, max_ang,
                               collision_context=collision_context)

    def hold_gripper(self, g: float, seconds: float) -> None:
        self.sim.hold(g, seconds)

    def scene_parts(self) -> dict:
        return object_poses(self.sim.scene())

    def fixture_state(self, poses: dict) -> tuple[np.ndarray, float]:
        Tf = poses["fixture"][1]
        xy = self._world_pos(Tf)[:2]
        return xy, fixture_yaw(Tf)

    def nut_posture(self, T: np.ndarray) -> str:
        return "flat" if abs(float(T[2, 2])) > 0.65 else "on_edge"

    def rotation_error_to(self, R_tool: np.ndarray, p_world: np.ndarray) -> float:
        """Orientation error (rad) from the current TCP to a candidate tool pose."""
        Tcur = ur_ik.fk_tcp(self.sim.q())
        e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(p_world, R_tool))
        return float(np.linalg.norm(e[3:]))

    def yaw_total_cost(self, center: np.ndarray, yaw: float, fixture_xy: np.ndarray, fyaw: float) -> tuple[float, float, float]:
        """Expected cost: rotation time plus clearance risk; lexicographically risk first, then time.

        Clearance risk decays to zero at 50 mm. Inside the feasible set a 1-2 mm clearance difference
        is therefore not allowed to beat a multi-radian reorientation.
        """
        R = R_down_with_yaw(yaw)
        clearance = tool_clearance(center[:2], yaw, fixture_xy, fyaw)
        rotation_time = self.rotation_error_to(R, center + np.array([0.0, 0.0, 0.15])) / ROTATION_RATE_RAD_S
        risk = CLEARANCE_RISK_SECONDS * max(0.0, 1.0 - min(clearance / CLEARANCE_RISK_FREE_M, 1.0))
        return risk + rotation_time, rotation_time, clearance

    def pick_flat_nut(self, part: str, preferred_yaw: float) -> bool:
        poses = self.scene_parts()
        mid, T, cov = poses[part]
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        center = self._world_pos(T)
        margin = MIN_HORIZONTAL_CLEARANCE_M + pose_uncertainty_margin(cov)
        candidates = []
        Tcur = ur_ik.fk_tcp(self.sim.q())
        for k in range(6):
            cand = (preferred_yaw + k * math.pi / 3.0 + math.pi) % (2 * math.pi) - math.pi
            cl = tool_clearance(center[:2], cand, fx, fyaw)
            if cl < margin:
                continue
            Rtrial = R_down_with_yaw(cand)
            e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(center + [0.0, 0.0, 0.15], Rtrial))
            candidates.append((float(np.linalg.norm(e[3:])) - 0.03 * cl, cand, cl))
        if not candidates:
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "no clearance-feasible grasp yaw"})
            return False
        _cost, yaw, clearance = min(candidates)
        R = R_down_with_yaw(yaw)
        self.grasp_yaw = float(yaw)
        width = float(spec["across_flats"])
        preopen = g2f_cmd_for_gap(width + 0.024)
        close = g2f_cmd_for_gap(max(0.004, width - 0.0075))
        z0 = float(center[2])
        if not self.move_pinch_checked(center + [0.0, 0.0, 0.15], R, preopen, 5.0, 0.004, 0.08, 0.28).ok:
            return False
        r = self.move_pinch_checked(center + [0.0, 0.0, 0.005], R, preopen, 5.0, 0.0015, 0.05, 0.12)
        self.events.append({"part": part, "primitive": "pick_flat_nut", "yaw": yaw, "clearance": clearance,
                            "approach_err": r.pos_err})
        if not r.ok:
            return False
        self.hold_gripper(close, 0.65)
        lifted = center + [0.0, 0.0, 0.18]
        if not self.move_pinch_checked(lifted, R, close, 3.5, 0.006, 0.08, 0.18, part_class=mid, part_name=part).ok:
            return False
        T2 = self.scene_parts()[part][1]
        z1 = float(self._world_pos(T2)[2])
        ok = z1 > z0 + 0.025
        self.events.append({"part": part, "primitive": "pick_flat_nut", "z_before": z0, "z_after": z1, "ok": ok})
        return ok

    def seat_nut_pocket(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        seat_p = seat_world_pos(fx, fyaw, seat)
        # Correct the wrist rotation by the measured held-nut hex yaw. Hexagonal symmetry makes every
        # 60-degree rotation equivalent, but it does not make an arbitrary grasp alignment correct.
        preferred = fyaw + math.pi / 2.0
        base = self.grasp_yaw if self.grasp_yaw is not None else preferred
        base = min((preferred + k * math.pi / 3.0 for k in range(-3, 4)),
                   key=lambda y: abs((y - base + math.pi) % (2 * math.pi) - math.pi))
        yaw = seat_tool_yaw_for_measured_nut(poses[part][1], fyaw, base)
        R = R_down_with_yaw(yaw)
        close = self.sim.gripper()
        if not self.move_pinch_checked(seat_p + [0.0, 0.0, 0.15], R, close, 5.0, 0.004, 0.08, 0.24, part_class=poses[part][0], part_name=part).ok:
            return False
        r = self.move_pinch_checked(seat_p + [0.0, 0.0, 0.018], R, close, 4.0, 0.0018, 0.05, 0.10, part_class=poses[part][0], part_name=part)
        self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                            "approach_err": r.pos_err, "yaw": yaw})
        if not r.ok:
            return False
        self.hold_gripper(1.0, 0.75)
        retreat = self.move_pinch_checked(seat_p + [0.0, 0.0, 0.16], R, 1.0, 3.5, 0.008, 0.10, 0.18)
        return retreat.ok and not self.sim.done()

    def topple_edge_nut(self, part: str) -> bool:
        poses = self.scene_parts()
        mid, T, cov = poses[part]
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        center = self._world_pos(T)
        axis = T[:3, 2].copy()
        axis[2] = 0.0
        if np.linalg.norm(axis) < 1e-6:
            return False
        axis /= np.linalg.norm(axis)
        best = None
        for sign in (1.0, -1.0):
            d = sign * axis
            behind = center[:2] - 0.055 * d[:2]
            end = center[:2] + 0.040 * d[:2]
            clearance = min(obb_xy_distance(behind, fx, fyaw), obb_xy_distance(end, fx, fyaw))
            if clearance < 0.018:
                continue
            yaw_c = math.atan2(d[1], d[0]) + math.pi / 2.0
            cost, rotation_time, tool_cl = self.yaw_total_cost(center, yaw_c, fx, fyaw)
            cand = (cost, rotation_time, min(clearance, tool_cl), d, yaw_c)
            if best is None or cand[:3] < best[:3]:
                best = cand
        if best is None:
            self.events.append({"part": part, "primitive": "topple_edge_nut", "failure": "no push direction clears fixture"})
            return False
        _cost, _rotation_time, _clearance, d, yaw = best
        # fingers span the push direction, closed pads push
        R = R_down_with_yaw(yaw)
        af = float(spec["across_flats"])
        zpush = 0.78 * af + 0.0055
        start = np.array([center[0] - 0.055 * d[0], center[1] - 0.055 * d[1], zpush])
        end = np.array([center[0] + 0.040 * d[0], center[1] + 0.040 * d[1], zpush])
        if not self.move_pinch_checked(start + [0, 0, 0.12], R, 0.0, 4.0, 0.005, 0.10, 0.24).ok:
            return False
        if not self.move_pinch_checked(start, R, 0.0, 3.0, 0.002, 0.06, 0.10).ok:
            return False
        if not self.move_pinch_checked(end, R, 0.0, 2.5, 0.004, 0.08, 0.09).ok:
            return False
        if not self.move_pinch_checked(end + [0, 0, 0.14], R, 0.0, 2.5, 0.008, 0.10, 0.20).ok:
            return False
        self.hold_gripper(1.0, 0.45)
        T2 = self.scene_parts()[part][1]
        post = self.nut_posture(T2)
        self.events.append({"part": part, "primitive": "topple_edge_nut", "posture_after": post})
        return post == "flat"

    def pinch_pos_world(self) -> np.ndarray:
        """Measured pinch position in tabletop coordinates for the current TCP pose."""
        T = ur_ik.fk_tcp(self.sim.q())
        # gripperframe Z is tool0 Z; the pinch point is PINCH_BEYOND_TCP further along it
        p = T[:3, 3] + T[:3, 2] * PINCH_BEYOND_TCP
        return p + np.array([0.0, 0.0, BASE_Z])

    def pinch_z_world(self) -> float:
        return float(self.pinch_pos_world()[2])

    def flat_bolt_head_target(self, part: str) -> tuple[np.ndarray, float, float]:
        """(head-centre pinch target, finger-opening yaw, head width) for a lying flat bolt.

        The approach target is mesh-derived, not a learned mean attractor: bolt +X is the shaft
        axis toward the head; the jaws close across the hex head, perpendicular to the shaft.
        """
        poses = self.scene_parts()
        mid, T, _cov = poses[part]
        spec = PARTS[mid]
        center = self._world_pos(T)
        axis3 = T[:3, 0].copy()
        axis3 /= max(float(np.linalg.norm(axis3)), 1e-9)
        # The head position uses the measured 3D shaft axis; a leaning bolt must not be projected
        # into a false flat pose. Only the finger-opening yaw is horizontal.
        head = center + axis3 * (0.5 * float(spec["length"]))
        axis_xy = axis3[:2] / max(float(np.linalg.norm(axis3[:2])), 1e-9)
        head[2] = max(float(spec["head_height"]) + 0.010, 0.018)
        shaft_yaw = math.atan2(float(axis_xy[1]), float(axis_xy[0]))
        return head, shaft_yaw + math.pi / 2.0, float(spec["across_flats"])

    def pick_flat_bolt_head(self, part: str) -> dict:
        """Vertical-slice bolt pick approach. Returns approach metrics, including minimum pinch height."""
        head, preferred_yaw, width = self.flat_bolt_head_target(part)
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        candidates = []
        for k in range(6):
            cand = (preferred_yaw + k * math.pi / 3.0 + math.pi) % (2 * math.pi) - math.pi
            if tool_clearance(head[:2], cand, fx, fyaw) < MIN_HORIZONTAL_CLEARANCE_M:
                continue
            cost, rotation_time, clearance = self.yaw_total_cost(head, cand, fx, fyaw)
            candidates.append((cost, rotation_time, clearance, cand))
        if not candidates:
            return {"part": part, "primitive": "pick_flat_bolt_head", "ok": False,
                    "failure": "no clearance-feasible grasp yaw"}
        _cost, _rotation_time, _clearance, yaw = min(candidates)
        R = R_down_with_yaw(yaw)
        preopen = g2f_cmd_for_gap(width + 0.024)
        close = g2f_cmd_for_gap(max(0.004, width - 0.006))
        zmin = [10.0]
        low_xy = [0.0]
        last_low = [None]
        old_observer = self.motion_observer

        def observe():
            p = self.pinch_pos_world()
            zmin[0] = min(zmin[0], float(p[2]))
            if p[2] < 0.060:
                if last_low[0] is not None:
                    low_xy[0] += float(np.linalg.norm(p[:2] - last_low[0][:2]))
                last_low[0] = p.copy()
            else:
                last_low[0] = None

        self.motion_observer = observe

        # Explicit approach corridor: horizontally align high above the tabletop before descent.
        high = self.move_pinch_checked(head + [0.0, 0.0, 0.15], R, preopen, 5.0, 0.004, 0.08, 0.28)
        r = self.move_pinch_checked(head, R, preopen, 4.0, 0.0018, 0.05, 0.11) if high.ok else MoveResult(False, float("inf"), float("inf"), "high approach failed")
        lift = MoveResult(False, float("inf"), float("inf"), "not attempted")
        if r.ok:
            self.hold_gripper(close, 0.55)
            lift = self.move_pinch_checked(head + [0.0, 0.0, 0.17], R, close, 3.0, 0.006, 0.08, 0.18)
        self.motion_observer = old_observer
        out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": bool(r.ok and lift.ok),
                   "approach_err": r.pos_err, "lift_err": lift.pos_err, "lift_ok": lift.ok,
                   "min_pinch_z": zmin[0], "low_xy_travel": low_xy[0], "yaw": yaw}
        self.events.append(out)
        return out

    def run_nut_to_seat(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        preferred = fyaw + math.pi / 2.0
        for _ in range(2):
            T = self.scene_parts()[part][1]
            if self.nut_posture(T) == "flat":
                break
            if not self.topple_edge_nut(part):
                return False
        if self.nut_posture(self.scene_parts()[part][1]) != "flat":
            return False
        return self.pick_flat_nut(part, preferred) and self.seat_nut_pocket(part, seat)


# Engine/CAD success tolerances for hex pockets (rc_engine/tasks/tabletop.py): nut centre within
# radial pocket clearance + 1 mm slack, face height within 2 mm, tilt within 10 deg, and flat yaw
# within the geometric hex-fit angle + 1 deg. These are data of the seat test, not planner tuning.
FACE_HEIGHT_TOL_M = 0.002
NUT_CENTRE_SLACK_M = 0.001
NUT_YAW_SLACK_RAD = math.radians(1.0)
UPRIGHT_TILT_RAD = math.radians(10.0)
APERTURE_INTERPRETATION_3SIGMA_M = 0.001
APERTURE_CALIBRATION_3SIGMA_M = 0.001
PINCH_POSE_3SIGMA_M = 0.002
NO_CONTACT_TRACKING_MAX_M = 0.0005  # measured empty-close aperture error; stall threshold is 2x
APERTURE_STALL_MIN_M = 2.0 * NO_CONTACT_TRACKING_MAX_M


def aperture_slack_m(cov: np.ndarray | None = None) -> float:
    """Three-sigma measured-aperture slack: interpolation/calibration noise plus pose noise."""
    return APERTURE_INTERPRETATION_3SIGMA_M + APERTURE_CALIBRATION_3SIGMA_M


def grasp_pose_slack_m(cov: np.ndarray | None = None) -> float:
    """Pad-relative pose slack from pinch calibration and measured object-pose uncertainty."""
    return PINCH_POSE_3SIGMA_M + pose_uncertainty_margin(cov)


def hex_fit_yaw(part_across_flats: float, pocket_across_flats: float) -> float:
    """Largest centred yaw error clearing a hex pocket, identical to the engine CAD formula."""
    corner = part_across_flats / math.sqrt(3.0)
    apothem = 0.5 * pocket_across_flats
    return max(0.0, math.radians(30.0) - math.acos(min(1.0, apothem / corner)))


def nut_seat_geometry_ok(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """Exact geometric hex-pocket seat test using CAD dimensions and the engine's tolerances."""
    part = PARTS[part_class]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    if part["kind"] != "nut" or seat["kind"] != "hex_pocket" or not fitting_seat(part_class, seat_id):
        return False
    pos = np.asarray(T_world, dtype=np.float64)[:3, 3]
    R = np.asarray(T_world, dtype=np.float64)[:3, :3]
    tilt = math.acos(min(1.0, max(-1.0, abs(float(R[2, 2])))))
    if tilt > UPRIGHT_TILT_RAD:
        return False
    centre = np.asarray(seat["xy"], dtype=np.float64)
    clearance = 0.5 * (float(seat["flats_m"]) - float(part["across_flats"]))
    if float(np.linalg.norm(pos[:2] - centre)) > clearance + NUT_CENTRE_SLACK_M:
        return False
    z_rest = float(seat["floor_z"]) + 0.5 * float(part["thickness"])
    if abs(float(pos[2]) - z_rest) > FACE_HEIGHT_TOL_M:
        return False
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    err = (yaw - (math.pi / 2.0)) % (math.pi / 3.0)  # pocket flat normal is fixture-local +y
    err = min(err, math.pi / 3.0 - err)
    return err <= hex_fit_yaw(float(part["across_flats"]), float(seat["flats_m"])) + NUT_YAW_SLACK_RAD


def part_occupies_seat_geometry(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """Loose hex-pocket occupancy using the oriented full collision hull, not just the body centre."""
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    T = np.asarray(T_world, dtype=np.float64)
    centre = np.asarray(seat["xy"], dtype=np.float64)
    hull = part_hull_points(part_class)
    world = hull @ T[:3, :3].T + T[:3, 3]
    z0, z1 = float(np.min(world[:, 2])), float(np.max(world[:, 2]))
    vertical_overlap = z0 < float(seat["top_z"]) - 0.002 and z1 > float(seat["floor_z"])
    if not vertical_overlap:
        return False
    xy = world[:, :2] - centre
    # Projected occupancy is the convex hull of the oriented part hull vertices. Compare that full
    # footprint with the CAD pocket hexagon; vertex-in-polygon alone misses thin edge-on overlaps.
    footprint = convex_hull_2d(xy)
    pocket = regular_hex_vertices(float(seat["flats_m"]))
    if len(footprint) < 3:
        # Degenerate edge-on projection: overlap if either endpoint is inside or the segment crosses
        # the pocket boundary.
        if any(hex_xy_sd(q, float(seat["flats_m"])) <= 0.0 for q in footprint):
            return True
        return any(_segments_intersect(footprint[0], footprint[-1], pocket[j], pocket[(j + 1) % 6])
                   for j in range(6))
    return convex_polygons_overlap(footprint, pocket)

# ---------------------------------------------------------------------------
# Hand-owned symbolic interface over the existing FF/A* planner
# ---------------------------------------------------------------------------

def make_operators():
    """Hand-owned operator schemas in the planner's Operator shape (no invented vocabulary)."""
    from brain.symskill.invention import Operator  # noqa: PLC0415

    nut_classes = frozenset(k for k, v in PARTS.items() if v["kind"] == "nut")
    seat_classes = frozenset(k for k, v in FIXTURE_SEATS_LOCAL.items() if v["kind"] == "hex_pocket")
    return [
        Operator("pick_flat_nut", "pick", ("?o",), {"?o": nut_classes},
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",)), ("Posture", ("?o", "flat"))}),
                 frozenset({("Holding", ("?o", "flat_nut"))}),
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",))}),
                 0, {"hand": 1}),
        Operator("topple_edge_nut", "topple", ("?o",), {"?o": nut_classes},
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",)), ("Posture", ("?o", "on_edge"))}),
                 frozenset({("Posture", ("?o", "flat"))}),
                 frozenset({("Posture", ("?o", "on_edge"))}),
                 0, {"hand": 1}),
        Operator("seat_nut_pocket", "place", ("?o", "?s"), {"?o": nut_classes, "?s": seat_classes},
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatEmpty", ("?s",)), ("FitsSeat", ("?o", "?s"))}),
                 frozenset({("GripperOpen", ()), ("InSeat", ("?o", "?s"))}),
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatEmpty", ("?s",))}),
                 0, {"hand": 1}),
    ]


def fitting_seat(part_class: str, seat_id: str) -> bool:
    return part_class.startswith("nut_") and seat_id == "hex_" + part_class.removeprefix("nut_")


class HybridSymbolicExecutor:
    """Closed-loop schema executor: perceive hand-owned atoms, plan with the shared FF/A* planner,
    execute geometry-checked primitives, then perceive again. Continuous parameters remain in
    HybridExecutor; symbolic schemas remain owned and auditable."""

    def __init__(self, sim, goals: dict[str, str], budget_s: float | None = None, ordered: bool = False):
        self.driver = HybridExecutor(sim, budget_s)
        self.sim = sim
        self.goal_seats = dict(goals)
        self.ordered = bool(ordered)
        self.operators = make_operators()
        self.actions: list[dict] = []
        self.events: list[dict] = []

    def _part_fixture_frame(self, T: np.ndarray, fixture_xy: np.ndarray, fyaw: float) -> np.ndarray:
        """Part pose in fixture-local/tabletop coordinates, the frame of the CAD seat dimensions."""
        p = self.driver._world_pos(T)
        c, sn = math.cos(fyaw), math.sin(fyaw)
        Rfix = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        out = np.eye(4)
        out[:3, :3] = Rfix.T @ T[:3, :3]
        d = p - np.array([fixture_xy[0], fixture_xy[1], 0.0])
        out[:3, 3] = Rfix.T @ d
        return out

    def _seat_state(self, part: str, seat: str) -> bool:
        poses = self.driver.scene_parts()
        if part not in poses or "fixture" not in poses:
            return False
        mid, T, _cov = poses[part]
        if not fitting_seat(mid, seat):
            return False
        fx, fyaw = self.driver.fixture_state(poses)
        return nut_seat_geometry_ok(mid, self._part_fixture_frame(T, fx, fyaw), seat)

    def _holding_state(self, part: str) -> bool:
        """Observable grasp belief: no-load-calibrated aperture, finger stall and pad-relative pose.

        No private simulator contact state is used. Grasp evidence combines measured aperture
        against part width, command/finger stall or verified pad-centred lift, and perceived part
        pose relative to the pads.
        """
        poses = self.driver.scene_parts()
        if part not in poses:
            return False
        mid, T, cov = poses[part]
        # Width along the actual finger-opening axis, from the oriented collision hull and CAD
        # manifest geometry. Hex width varies between across-flats and corner-corner diameter.
        Rpart = T[:3, :3]
        axis = self.driver.current_tool_rotation()[:, 0]
        proj = (part_hull_points(mid) @ Rpart.T) @ axis
        width = float(np.max(proj) - np.min(proj))
        measured_cmd = float(self.sim.gripper())
        gap = gap_for_g2f_cmd(measured_cmd)
        slack = aperture_slack_m(cov)
        if gap > width + slack:
            return False
        cmd = getattr(self.sim, "g_cmd", None)
        if cmd is None:
            return False
        no_contact_gap = gap_for_g2f_cmd(float(cmd))
        stall = gap - no_contact_gap
        if gap < no_contact_gap - slack:
            return False
        centre = self.driver._world_pos(T)
        pinch = self.driver.pinch_pos_world()
        pose_slack = grasp_pose_slack_m(cov)
        xy_close = float(np.linalg.norm(centre[:2] - pinch[:2])) <= pose_slack
        z_close = abs(float(centre[2] - pinch[2])) <= 0.5 * float(PARTS[mid]["thickness"]) + pose_slack
        if not (xy_close and z_close):
            return False
        # Either the fingers observably stall against the part, or the part is observably carried
        # above any flat tabletop resting height while remaining pad-centred. The latter is pose
        # evidence produced by the pick's verified lift; both use only public observations.
        carried = float(centre[2]) > float(PARTS[mid]["thickness"]) + pose_slack
        return bool(stall >= APERTURE_STALL_MIN_M or carried)

    def _order_ready(self, part: str) -> bool:
        if not self.ordered:
            return True
        order = list(self.goal_seats)
        idx = order.index(part)
        return all(self._seat_state(prior, self.goal_seats[prior]) for prior in order[:idx])

    def perceive(self) -> frozenset:
        poses = self.driver.scene_parts()
        atoms = set()
        parts = set(self.goal_seats)
        seats = set(self.goal_seats.values())
        seated = {p: self._seat_state(p, s) for p, s in self.goal_seats.items()}
        grip_open = float(getattr(self.sim, "g_cmd", self.sim.gripper())) > 0.8
        if grip_open:
            atoms.add(("GripperOpen", ()))
        for p in parts:
            mid, T, _cov = poses[p]
            seat = self.goal_seats[p]
            atoms.add(("FitsSeat", (p, seat)))
            z = float(self.driver._world_pos(T)[2])
            holding = self._holding_state(p)
            if holding:
                atoms.add(("Holding", (p, "flat_nut")))
            else:
                posture = self.driver.nut_posture(T)
                atoms.add(("Posture", (p, posture)))
                if z < 0.055 and not seated[p]:
                    atoms.add(("AtTable", (p,)))
            if seated[p]:
                atoms.add(("InSeat", (p, seat)))
        for seat in seats:
            fx, fyaw = self.driver.fixture_state(poses)
            occupied = False
            for pname, (pmid, pT, _pcov) in poses.items():
                if pname == "fixture" or pmid not in PARTS:
                    continue
                if part_occupies_seat_geometry(pmid, self._part_fixture_frame(pT, fx, fyaw), seat):
                    occupied = True
                    break
            if not occupied:
                atoms.add(("SeatEmpty", (seat,)))
        if self.ordered:
            for pname in self.goal_seats:
                if self._order_ready(pname):
                    atoms.add(("OrderReady", (pname,)))
        return frozenset(atoms)

    def goal_atoms(self) -> frozenset:
        return frozenset({("GripperOpen", ())} | {("InSeat", (p, s)) for p, s in self.goal_seats.items()})

    def action_order_allowed(self, act) -> bool:
        part = act.args.get("?o")
        return part is None or self._order_ready(part)

    def ordered_actions(self, actions):
        """Encode task goal order as planner facts: a part is manipulable only when all earlier
        goals are seated; seating one goal publishes readiness for the next goal."""
        if not self.ordered:
            return actions
        order = list(self.goal_seats)
        out = []
        for act in actions:
            part = act.args.get("?o")
            if part not in self.goal_seats:
                out.append(act)
                continue
            idx = order.index(part)
            pre = set(act.pre) | {("OrderReady", (part,))}
            add = set(act.add)
            if act.op.name == "seat_nut_pocket" and idx + 1 < len(order):
                add.add(("OrderReady", (order[idx + 1],)))
            out.append(replace(act, pre=frozenset(pre), add=frozenset(add)))
        return out

    def execute_action(self, act) -> bool:
        if not self.action_order_allowed(act):
            self.events.append({"failure": "ordered goal precondition violated", "action": str(act)})
            return False
        args = act.args
        part = args.get("?o")
        if act.op.name == "topple_edge_nut":
            return self.driver.topple_edge_nut(part)
        if act.op.name == "pick_flat_nut":
            poses = self.driver.scene_parts()
            _fx, fyaw = self.driver.fixture_state(poses)
            return self.driver.pick_flat_nut(part, fyaw + math.pi / 2.0)
        if act.op.name == "seat_nut_pocket":
            return self.driver.seat_nut_pocket(part, args["?s"])
        raise ValueError(f"unknown hybrid primitive {act.op.name}")

    def run(self) -> dict:
        from brain.symskill.planner import ground, plan  # noqa: PLC0415

        goal = self.goal_atoms()
        failed_in_state: set[tuple[frozenset, str]] = set()
        while not self.driver.out_of_time():
            atoms = self.perceive()
            if goal <= atoms:
                self.driver.hold_gripper(1.0, 1.0)
                atoms = self.perceive()
                return {"success": bool(goal <= atoms), "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": None if goal <= atoms else "goal regressed"}
            objects = {}
            poses = self.driver.scene_parts()
            for p in self.goal_seats:
                objects[p] = poses[p][0]
            for seat in set(self.goal_seats.values()):
                objects[seat] = seat
            acts = [a for a in ground(self.operators, objects) if (atoms, str(a)) not in failed_in_state]
            acts = self.ordered_actions(acts)
            p = plan(atoms, goal, acts)
            if not p:
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": "no hybrid plan"}
            act = p[0]
            rec = {"t": round(self.sim.time() - self.driver.t0, 2), "action": str(act), "plan_len": len(p)}
            self.actions.append(rec)
            ok = self.execute_action(act)
            rec["result"] = "done" if ok else "failed"
            if not ok:
                # Failure belongs to the measured state that produced it. A later perceptual
                # change replans the same schema instead of excluding it forever.
                failed_in_state.add((atoms, str(act)))
        return {"success": False, "atoms": self.perceive(), "actions": self.actions,
                "events": self.driver.events, "failure": "budget or protective stop"}
