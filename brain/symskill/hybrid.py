"""Geometry-first hybrid manipulation primitives.

Hand-owned schemas own the symbolic contract and contact geometry. Continuous execution is a
stable pose-error field inside waypoints whose clearance is checked explicitly against the fixture
and table model. Learning may adapt continuous offsets and reliability later; it does not invent
object names, seat names, or contact-critical geometry here.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.scene import object_poses, scene_cross_covariance

BASE_Z = 0.187  # robot base is 187 mm above the tabletop world frame
PAD_PINCH_Z = 0.264  # proven 2F-140 pinch point along tool0 +Z
TCP_Z = 0.1314  # compiled gripperframe offset along tool0 +Z
PINCH_BEYOND_TCP = PAD_PINCH_Z - TCP_Z

# Robotiq 2F-140 inner-pad gap measured in MuJoCo (matching _PAD_CAL[:, 0] below).
# Used for pre-grasp/release gap commands and pad collision geometry; distinct from
# ArmReference.aperture used by the tracker's stall-gap LLR (which differs by ~4 mm).
_G2F_CMD = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_G2F_GAP = np.array([-0.0006, -0.0004, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272])

# Compiled-model pad kinematics measured in MuJoCo at the same free-space apertures. Columns are
# aperture (m), absolute pad-centre opening coordinate (m), and pad-centre depth behind the pinch
# point (m). The pads are parallel; their orientation in pinch coordinates is the fixed permutation
# in pad_box_collision_data, with only millimetre/subdegree noise across the aperture range.
_PAD_CAL = np.array([
    [-0.0006, 0.003581, -0.027018],
    [-0.0004, 0.003685, -0.027016],
    [0.0107, 0.009220, -0.027206],
    [0.0265, 0.017125, -0.028018],
    [0.0421, 0.024909, -0.029450],
    [0.0574, 0.032560, -0.031498],
    [0.0725, 0.040106, -0.034185],
    [0.1011, 0.054453, -0.041340],
    [0.1272, 0.067465, -0.050705],
])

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
CHANCE_COLLISION_EPS = 1e-3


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


def seat_world_pos(fixture_xy: np.ndarray, fixture_yaw: float, seat_id: str,
                   fixture_pose: np.ndarray | None = None) -> np.ndarray:
    s = FIXTURE_SEATS_LOCAL[seat_id]
    lx, ly = s["xy"]
    if fixture_pose is not None:
        T = np.asarray(fixture_pose, dtype=np.float64)
        return (T[:3, :3] @ np.array([lx, ly, float(s["top_z"])], dtype=np.float64) + T[:3, 3]).copy()
    c, sn = math.cos(fixture_yaw), math.sin(fixture_yaw)
    return np.array([fixture_xy[0] + c * lx - sn * ly,
                     fixture_xy[1] + sn * lx + c * ly, float(s["top_z"])], dtype=np.float64)


def signed_hex_yaw_delta(current_yaw: float, desired_yaw: float) -> float:
    """Signed nearest 60-degree-equivalent rotation from a nut yaw to its seat yaw."""
    return (desired_yaw - current_yaw + math.pi / 6.0) % (math.pi / 3.0) - math.pi / 6.0


def nearest_hex_yaw(base_yaw: float, measured_yaw: float) -> float:
    """Nearest 60-degree-equivalent measured hex-flat normal to a preferred yaw."""
    return (float(base_yaw) + signed_hex_yaw_delta(float(base_yaw), float(measured_yaw)) + math.pi) % (2.0 * math.pi) - math.pi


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
COMMANDED_PROGRESS_RESOLUTION_M = 0.002
COMMANDED_PROGRESS_RESOLUTION_RAD = 0.010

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


def hex_xy_sd_batch(points_xy: np.ndarray, across_flats: float) -> np.ndarray:
    """Vectorized exact xy signed distance to regular hexagons, same geometry as hex_xy_sd."""
    r = float(across_flats) / math.sqrt(3.0)
    verts = np.array([[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)]
                      for k in range(6)], dtype=np.float64)
    P = np.asarray(points_xy, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    d2 = np.full(len(P), np.inf)
    inside = np.ones(len(P), dtype=bool)
    for i in range(6):
        a, b = verts[i], verts[(i + 1) % 6]
        edge = b - a
        t = np.clip((P - a) @ edge / float(edge @ edge), 0.0, 1.0)
        closest = a + t[:, None] * edge
        d2 = np.minimum(d2, np.sum((P - closest) ** 2, axis=1))
        cross = edge[0] * (P[:, 1] - a[1]) - edge[1] * (P[:, 0] - a[0])
        inside &= cross >= 0.0
    distance = np.sqrt(d2)
    return np.where(inside, -distance, distance)


def sd_box3_batch(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Vectorized signed distance to an axis-aligned box."""
    c = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    q = np.abs(np.asarray(points, dtype=np.float64) - c) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)


def sd_extruded_xy_shape_batch(points: np.ndarray, floor_z: float, top_z: float, xy_sd: np.ndarray) -> np.ndarray:
    """Vectorized signed distance to vertical prisms with horizontal cross-section distance xy_sd."""
    zc = 0.5 * (floor_z + top_z)
    zh = 0.5 * (top_z - floor_z)
    zsd = np.abs(np.asarray(points, dtype=np.float64)[:, 2] - zc) - zh
    xysd = np.asarray(xy_sd, dtype=np.float64)
    inside = (xysd <= 0.0) & (zsd <= 0.0)
    outside = np.hypot(np.maximum(xysd, 0.0), np.maximum(zsd, 0.0))
    return np.where(inside, np.maximum(xysd, zsd), outside)


def fixture_sdf_batch(points_world: np.ndarray, fixture_xy: np.ndarray, fyaw: float,
                      fixture_pose: np.ndarray | None = None) -> np.ndarray:
    """Vectorized CAD fixture signed distance, numerically equivalent to repeated fixture_sdf."""
    pts = np.asarray(points_world, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if fixture_pose is not None:
        T = np.asarray(fixture_pose, dtype=np.float64)
        p = (pts - T[:3, 3]) @ T[:3, :3]
    else:
        c, sn = math.cos(fyaw), math.sin(fyaw)
        dx = pts[:, 0] - float(fixture_xy[0])
        dy = pts[:, 1] - float(fixture_xy[1])
        lx = c * dx + sn * dy
        ly = -sn * dx + c * dy
        p = np.column_stack([lx, ly, pts[:, 2]])
    lo = np.array([FIXTURE_BLOCK_MIN[0], FIXTURE_BLOCK_MIN[1], 0.0])
    hi = np.array([FIXTURE_BLOCK_MAX[0], FIXTURE_BLOCK_MAX[1], FIXTURE_TOP_Z])
    sd = sd_box3_batch(p, lo, hi)
    for blo, bhi in TRAY_SOLID_BOXES_LOCAL:
        sd = np.minimum(sd, sd_box3_batch(p, blo, bhi))
    for seat in FIXTURE_SEATS_LOCAL.values():
        if seat["kind"] != "hex_pocket":
            continue
        flats = float(seat["flats_m"])
        chamfer = 0.004
        z_mouth = float(seat["top_z"]) - chamfer
        frac = np.clip((p[:, 2] - z_mouth) / chamfer, 0.0, 1.0)
        flats_now = flats + np.where(p[:, 2] > z_mouth, 2.0 * chamfer * frac, 0.0)
        rel = p[:, :2] - np.asarray(seat["xy"], dtype=np.float64)
        # Hexagon geometry scales linearly with across-flats width; evaluating the unit hexagon at
        # scaled coordinates avoids repeating scalar segment algebra for every vertex.
        hxy = hex_xy_sd_batch(rel / flats_now[:, None], 1.0) * flats_now
        void = sd_extruded_xy_shape_batch(p, float(seat["floor_z"]), float(seat["top_z"]), hxy)
        sd = np.maximum(sd, -void)
    for bore in BORES_LOCAL.values():
        radial = np.linalg.norm(p[:, :2] - np.asarray(bore["xy"], dtype=np.float64), axis=1) - float(bore["radius"])
        void = sd_extruded_xy_shape_batch(p, float(bore["floor_z"]), float(bore["top_z"]), radial)
        sd = np.maximum(sd, -void)
    return sd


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


def convex_collision_data(vertices: np.ndarray) -> dict:
    """Convex polyhedron data for exact separating-axis overlap tests."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    v = np.asarray(vertices, dtype=np.float64)
    # CAD tessellation repeats many coplanar/interior points. SAT needs only extreme hull vertices;
    # keeping dense mesh vertices multiplies every projection and edge-axis test without changing
    # the convex geometry.
    v = v[ConvexHull(v).vertices]
    hull = ConvexHull(v)
    edges = set()
    for tri in hull.simplices:
        for i in range(3):
            a, b = sorted((int(tri[i]), int(tri[(i + 1) % 3])))
            edges.add((a, b))
    directions = []
    for a, b in edges:
        d = v[b] - v[a]
        n = float(np.linalg.norm(d))
        if n > 1e-12:
            directions.append(d / n)
    centre = np.mean(v, axis=0)
    return {"vertices": v, "normals": hull.equations[:, :3], "edges": np.asarray(directions),
            "centre": centre, "radius": float(np.max(np.linalg.norm(v - centre, axis=1)))}


def transform_convex_data(data: dict, R: np.ndarray, t: np.ndarray) -> dict:
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return {"vertices": data["vertices"] @ R.T + t,
            "normals": data["normals"] @ R.T,
            "edges": data["edges"] @ R.T,
            "centre": data["centre"] @ R.T + t,
            "radius": data["radius"]}


def sat_convex_clearance(a: dict, b: dict) -> float:
    """Exact-sign overlap test for two convex polyhedra using separating axes.

    Positive means separated (a lower-valued separating-plane gap, not necessarily Euclidean
    distance); negative means penetration. This catches face/edge intersections that vertex-only
    sampling misses.
    """
    amin = np.min(a["vertices"], axis=0)
    amax = np.max(a["vertices"], axis=0)
    bmin = np.min(b["vertices"], axis=0)
    bmax = np.max(b["vertices"], axis=0)
    axis_gap = 0.0
    separated = False
    for i in range(3):
        if amax[i] < bmin[i]:
            separated = True
            axis_gap = max(axis_gap, float(bmin[i] - amax[i]))
        if bmax[i] < amin[i]:
            separated = True
            axis_gap = max(axis_gap, float(amin[i] - bmax[i]))
    if separated:
        return axis_gap
    axes = [np.asarray(a["normals"], dtype=np.float64), np.asarray(b["normals"], dtype=np.float64)]
    if len(a["edges"]) and len(b["edges"]):
        crosses = np.cross(a["edges"][:, None, :], b["edges"][None, :, :]).reshape(-1, 3)
        norms = np.linalg.norm(crosses, axis=1)
        keep = norms > 1e-9
        if np.any(keep):
            axes.append(crosses[keep] / norms[keep, None])
    A = np.concatenate(axes, axis=0)
    pa = a["vertices"] @ A.T
    pb = b["vertices"] @ A.T
    mina = np.min(pa, axis=0)
    maxa = np.max(pa, axis=0)
    minb = np.min(pb, axis=0)
    maxb = np.max(pb, axis=0)
    sep_a = minb - maxa
    sep_b = mina - maxb
    if np.any(sep_a > 0.0):
        return float(np.max(sep_a))
    if np.any(sep_b > 0.0):
        return float(np.max(sep_b))
    overlap = np.minimum(maxa, maxb) - np.maximum(mina, minb)
    return -float(np.min(overlap))


def box_vertices(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                    dtype=np.float64)


_FIXTURE_COLLIDER_CACHE: list[dict] | None = None
_FIXTURE_WORLD_CACHE: dict[tuple, list[dict]] = {}


def fixture_colliders_local() -> list[dict]:
    """Exact convex fixture collider pieces from the engine CAD layout, fixture-local metres."""
    global _FIXTURE_COLLIDER_CACHE
    if _FIXTURE_COLLIDER_CACHE is not None:
        return _FIXTURE_COLLIDER_CACHE
    from brain.symskill.cell import import_engine  # noqa: PLC0415

    import_engine()
    from rc_engine.tasks.fixture import collider_layout  # noqa: PLC0415

    out = []
    for lo, hi in collider_layout()["boxes"]:
        out.append(convex_collision_data(box_vertices(np.asarray(lo) * 0.001, np.asarray(hi) * 0.001)))
    for bottom, z0, top, z1, cx, cy in collider_layout()["prisms"]:
        verts = [(x + cx, y + cy, z0) for x, y in bottom] + [(x + cx, y + cy, z1) for x, y in top]
        out.append(convex_collision_data(np.asarray(verts, dtype=np.float64) * 0.001))
    _FIXTURE_COLLIDER_CACHE = out
    return out


def fixture_colliders_world(fixture_xy: np.ndarray, fyaw: float) -> list[dict]:
    key = (round(float(fixture_xy[0]), 9), round(float(fixture_xy[1]), 9), round(float(fyaw), 9))
    if key in _FIXTURE_WORLD_CACHE:
        return _FIXTURE_WORLD_CACHE[key]
    c, sn = math.cos(float(fyaw)), math.sin(float(fyaw))
    R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([float(fixture_xy[0]), float(fixture_xy[1]), 0.0])
    out = [transform_convex_data(d, R, t) for d in fixture_colliders_local()]
    _FIXTURE_WORLD_CACHE[key] = out
    return out


_COLLIDER_BROADPHASE_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _collider_broadphase(colliders: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = id(colliders)
    if key not in _COLLIDER_BROADPHASE_CACHE:
        centres = np.asarray([c["centre"] for c in colliders], dtype=np.float64)
        radii = np.asarray([c["radius"] for c in colliders], dtype=np.float64)
        mins = np.asarray([np.min(c["vertices"], axis=0) for c in colliders], dtype=np.float64)
        maxs = np.asarray([np.max(c["vertices"], axis=0) for c in colliders], dtype=np.float64)
        _COLLIDER_BROADPHASE_CACHE[key] = (centres, radii, mins, maxs)
    return _COLLIDER_BROADPHASE_CACHE[key]


def collision_margin_against_fixture(shape: dict, colliders: list[dict], sdf_hint: float) -> float:
    """Exact negative collision test, evaluated only when cheap conservative bounds are near contact."""
    best = float(sdf_hint)
    centres, radii, mins, maxs = _collider_broadphase(colliders)
    margin = max(0.0, float(sdf_hint))
    dc = np.linalg.norm(centres - shape["centre"], axis=1)
    near = dc <= float(shape["radius"]) + radii + margin
    smin = np.min(shape["vertices"], axis=0) - margin
    smax = np.max(shape["vertices"], axis=0) + margin
    overlap = np.all((maxs >= smin) & (mins <= smax), axis=1)
    for index in np.nonzero(near & overlap)[0]:
        cl = sat_convex_clearance(shape, colliders[int(index)])
        if cl < best:
            best = cl
    return best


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


_PART_CONVEX_CACHE: dict[str, dict] = {}
_PAD_BOX_CACHE: dict | None = None


def part_hull_collision_data(part_class: str) -> dict:
    if part_class not in _PART_CONVEX_CACHE:
        _PART_CONVEX_CACHE[part_class] = convex_collision_data(part_hull_points(part_class))
    return _PART_CONVEX_CACHE[part_class]


_HALTON_NORMAL_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _halton_normal_samples(dim: int, n: int = 64) -> np.ndarray:
    """Deterministic quasi-Monte-Carlo standard normal samples `(n, dim)` via Halton + norm.ppf."""
    key = (int(dim), int(n))
    cached = _HALTON_NORMAL_CACHE.get(key)
    if cached is not None:
        return cached
    from scipy.stats import norm  # noqa: PLC0415

    primes = (2, 3, 5, 7, 11, 13, 17, 19)
    u = np.empty((n, dim), dtype=np.float64)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            u[i, d] = r
    z = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
    _HALTON_NORMAL_CACHE[key] = z
    return z


def pad_contact_part_width(part_class: str, rel_pose: np.ndarray) -> float:
    """Part width along the gripper jaw-opening axis (tool X) within the compiled CAD pad slab."""
    rel = np.asarray(rel_pose, dtype=np.float64)
    pts_local = part_hull_points(part_class)
    pts_tool = pts_local @ rel[:3, :3].T + rel[:3, 3]
    pad_half_z = float(np.max(np.abs(pad_box_collision_data()["vertices"][:, 2])))
    af_ref = float(PARTS.get(part_class, {}).get("across_flats", 0.04))
    z_pad_c = float(pad_centre_local(1.0, af_ref)[2])
    z_lo = z_pad_c - pad_half_z
    z_hi = z_pad_c + pad_half_z + PAD_HALF_WIDTH_Y
    in_pad = ((np.abs(pts_tool[:, 1]) <= PAD_HALF_WIDTH_Y)
              & (pts_tool[:, 2] >= z_lo) & (pts_tool[:, 2] <= z_hi))
    subset = pts_tool[in_pad] if int(np.count_nonzero(in_pad)) >= 2 else pts_tool
    return float(np.max(subset[:, 0]) - np.min(subset[:, 0]))


def pad_box_collision_data() -> dict:
    """Compiled 2F-140 pad collision box in pinch coordinates.

    The MuJoCo collider (`gripper/*_pad1`) is a box with half extents 13.5 mm across the pad face,
    32.5 mm along the finger, and 3.75 mm across the opening. In pinch coordinates those axes map
    to Y, Z, and X respectively. The orientation is fixed by the parallel-jaw linkage; only the
    centre moves with aperture. This is the engine geometry, not a spaced-point surrogate.
    """
    global _PAD_BOX_CACHE
    if _PAD_BOX_CACHE is None:
        half = np.array([0.0135, 0.0325, 0.00375])
        local = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                          for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
        # Columns are the compiled pad geom axes expressed in pinch coordinates. Signs differ
        # between left and right pads but are irrelevant for a centred symmetric box.
        Rpad = np.array([
            [0.0, 0.0042, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, -0.0042],
        ], dtype=np.float64)
        Rpad, _ = np.linalg.qr(Rpad)
        _PAD_BOX_CACHE = convex_collision_data(local @ Rpad.T)
    return _PAD_BOX_CACHE


def pad_centre_local(side: float, gap_m: float) -> np.ndarray:
    """Aperture-dependent compiled pad-centre position in pinch coordinates."""
    gaps = _PAD_CAL[:, 0]
    x = float(np.interp(gap_m, gaps, _PAD_CAL[:, 1]))
    z = float(np.interp(gap_m, gaps, _PAD_CAL[:, 2]))
    return np.array([float(side) * x, 0.0, z])


def pad_collision_boxes(center: np.ndarray, R: np.ndarray, gap_m: float) -> list[tuple[dict, np.ndarray]]:
    out = []
    data = pad_box_collision_data()
    for sx in (-1.0, 1.0):
        c = center + R @ pad_centre_local(sx, gap_m)
        out.append((transform_convex_data(data, R, c), c))
    return out


def tool_collision_spheres(center: np.ndarray, R: np.ndarray, gap_m: float) -> list[tuple[np.ndarray, float, str]]:
    """Conservative collision spheres of the camera bracket and gripper body.

    Pads are handled separately as continuous rectangular convex volumes; they are not point or
    spaced-sphere samples.
    """
    return [(center + R @ CAMERA_CENTER_LOCAL, CAMERA_RADIUS_M, "wrist_camera"),
            (center + R @ GRIPPER_CENTER_LOCAL, GRIPPER_RADIUS_M, "gripper_body")]


def rotation_angle_between(R0: np.ndarray, R1: np.ndarray) -> float:
    """Numerically stable relative rotation angle, including exactly 180 degrees."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    return float(Rotation.from_matrix(np.asarray(R0).T @ np.asarray(R1)).magnitude())


def quotient_part_error(measured: np.ndarray, predicted: np.ndarray, part_class: str) -> tuple[float, np.ndarray, float]:
    """Pose error in the part's CAD symmetry quotient: translation, rotation vector, rotation magnitude."""
    from brain.perception.pose_distribution import quotient_error  # noqa: PLC0415

    kind = PARTS.get(part_class, {}).get("kind", "nut")
    err = quotient_error(np.asarray(measured, dtype=np.float64), np.asarray(predicted, dtype=np.float64), kind)
    rotvec = np.asarray(err[3:], dtype=np.float64)
    return float(np.linalg.norm(err[:3])), rotvec, float(np.linalg.norm(rotvec))


def quotient_rotation_distance(Ra: np.ndarray, Rb: np.ndarray, part_class: str) -> float:
    """Distance between rotations modulo the part's exact CAD symmetry group."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415
    from brain.perception.pose_distribution import symmetry  # noqa: PLC0415

    kind = PARTS.get(part_class, {}).get("kind", "nut")
    rel = np.asarray(Ra, dtype=np.float64).T @ np.asarray(Rb, dtype=np.float64)
    return min(float(Rotation.from_matrix(rel @ S.T).magnitude()) for S in symmetry(kind))


def symmetry_medoid_rotation(rotations: list[np.ndarray], part_class: str) -> np.ndarray | None:
    """Robust rotation fusion under CAD symmetry: the sample with least quotient distance to the rest."""
    if not rotations:
        return None
    Rs = [np.asarray(R, dtype=np.float64) for R in rotations]
    if len(Rs) == 1:
        return Rs[0].copy()
    costs = []
    for i, Ri in enumerate(Rs):
        costs.append(sum(quotient_rotation_distance(Ri, Rj, part_class)
                         for j, Rj in enumerate(Rs) if j != i))
    return Rs[int(np.argmin(costs))].copy()


def _require_table_plane(table_plane: tuple[np.ndarray, float] | None) -> tuple[np.ndarray, float]:
    """Validate an explicit estimated tabletop plane `(normal, offset)`; forbid nominal z=0 fallback."""
    if table_plane is None:
        raise TypeError("table_plane is required; nominal z=0 fallback is forbidden")
    n = np.asarray(table_plane[0], dtype=np.float64)
    if n.shape != (3,):
        raise TypeError(f"table_plane normal must have shape (3,), got {n.shape}")
    norm = float(np.linalg.norm(n))
    if norm <= 1e-9 or abs(float(n[2])) <= 1e-6:
        raise ValueError(f"degenerate table_plane normal: {n}")
    n = n / norm
    d = float(table_plane[1]) / norm
    if n[2] < 0.0:
        n = -n
        d = -d
    return n, d


def swept_fixture_clearance(p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, R1: np.ndarray,
                            fixture_xy: np.ndarray, fyaw: float, gap_m: float,
                            part_class: str | None = None, step_m: float = SWEEP_STEP_M,
                            part_rel: tuple[np.ndarray, np.ndarray] | None = None,
                            gap1_m: float | None = None,
                            fixture_pose: np.ndarray | None = None,
                            *,
                            table_plane: tuple[np.ndarray, float],
                            pad_table_compliance_m: float = 0.0) -> tuple[float, dict]:
    """Minimum fixture/table clearance along the swept pose path of tool and optional held nut.

    Linear translation and SLERP rotation sample the continuous path at <=10 mm translation. The
    held part is represented by all collision-hull vertices in the measured part-in-tool transform,
    not by a mean TCP point. Positive means clear; negative means penetration.
    """
    from scipy.spatial.transform import Rotation, Slerp  # noqa: PLC0415

    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    trans_n = int(math.ceil(float(np.linalg.norm(p1 - p0)) / step_m)) + 1
    rot_angle = rotation_angle_between(R0, R1)
    rot_n = int(math.ceil(rot_angle * PAD_PINCH_Z / step_m)) + 1
    n = max(4, trans_n, rot_n)
    times = np.linspace(0.0, 1.0, n)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))
    rots = slerp(times)
    colliders = fixture_colliders_local()
    if fixture_pose is not None:
        Tf = np.asarray(fixture_pose, dtype=np.float64)
        fixture_R = Tf[:3, :3].copy()
        fixture_t = Tf[:3, 3].copy()
        fixture_top_world_z = float(fixture_t[2]) + FIXTURE_TOP_Z + 0.015
    else:
        c, sn = math.cos(float(fyaw)), math.sin(float(fyaw))
        fixture_R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        fixture_t = np.array([float(fixture_xy[0]), float(fixture_xy[1]), 0.0])
        fixture_top_world_z = FIXTURE_TOP_Z
    fixture_inv_R = fixture_R.T
    fixture_inv_t = -fixture_t @ fixture_R
    tbl_n, tbl_d = _require_table_plane(table_plane)
    pad_tbl_allow = max(0.0, float(pad_table_compliance_m))
    part_data = None
    if part_class is not None and part_class in PARTS and PARTS[part_class]["kind"] in ("nut", "bolt"):
        part_data = part_hull_collision_data(part_class)
    if part_data is not None and part_rel is None:
        raise ValueError("carried-part sweep requires the measured part-in-tool transform")

    # Transform every sampled collider once, then evaluate the scalar field in large vectorized
    # batches. This is the same CAD geometry as pointwise fixture_sdf calls; batching only removes
    # Python/NumPy scalar overhead that dominated the control loop.
    states = []
    sphere_points = []
    pad_points = []
    part_points = []
    pad_vertex_count = 0
    part_vertex_count = 0
    for i, a in enumerate(times):
        p = (1.0 - a) * p0 + a * p1
        R = rots[i].as_matrix()
        gap = gap_m if gap1_m is None else (1.0 - a) * gap_m + a * float(gap1_m)
        spheres = tool_collision_spheres(p, R, gap)
        sphere_points.extend([centre for centre, _rad, _kind in spheres])
        pad_boxes = pad_collision_boxes(p, R, gap)
        pad_entries = []
        for shape, shape_centre in pad_boxes:
            pad_vertex_count = len(shape["vertices"])
            pad_points.append(shape["vertices"])
            pad_entries.append((shape, shape_centre, transform_convex_data(shape, fixture_inv_R, fixture_inv_t)))
        part_entry = None
        if part_data is not None:
            rel_R, rel_pos = part_rel
            centre = p + R @ rel_pos
            part_R = R @ rel_R
            shape = transform_convex_data(part_data, part_R, centre)
            world = shape["vertices"]
            part_vertex_count = len(world)
            part_points.append(world)
            part_entry = (shape, world, transform_convex_data(shape, fixture_inv_R, fixture_inv_t))
        states.append({"t": float(a), "spheres": spheres, "pads": pad_entries, "part": part_entry})

    sphere_sdf = (fixture_sdf_batch(np.asarray(sphere_points, dtype=np.float64), fixture_xy, fyaw, fixture_pose=fixture_pose)
                  if sphere_points else np.empty(0))
    pad_sdf = (fixture_sdf_batch(np.concatenate(pad_points), fixture_xy, fyaw, fixture_pose=fixture_pose)
               if pad_points else np.empty(0))
    part_sdf = (fixture_sdf_batch(np.concatenate(part_points), fixture_xy, fyaw, fixture_pose=fixture_pose)
                if part_points else np.empty(0))

    best = (float("inf"), {"kind": "none"})
    part_initial_clearance = None
    part_contact_improved = False
    part_contact_worst = (float("inf"), None)
    sphere_index = 0
    pad_index = 0
    part_index = 0
    for state in states:
        a = state["t"]
        for centre, rad, kind in state["spheres"]:
            raw_tbl = float(np.dot(centre, tbl_n) + tbl_d - rad)
            tbl = raw_tbl + TABLE_CONTACT_SLOP_M
            # Fast exact-sign broadphase: above the highest fixture solid there can be no fixture
            # contact. The positive value is a lower-bound surrogate only; negative/edge cases still
            # use the detailed CAD signed distance. Contact slop applies to the table only, never
            # to this fixture-height broadphase.
            if float(centre[2] - rad) > fixture_top_world_z:
                cl = min(float(centre[2] - rad) - fixture_top_world_z, tbl)
            else:
                cl = min(float(sphere_sdf[sphere_index]) - rad, tbl)
            sphere_index += 1
            if cl < best[0]:
                best = (cl, {"kind": kind, "point": centre.tolist(), "radius": rad, "t": float(a)})
        for shape, shape_centre, shape_fixture in state["pads"]:
            min_corner_tbl = float(np.min(shape["vertices"] @ tbl_n + tbl_d))
            lo = pad_index * pad_vertex_count
            pad_index += 1
            sdf_hint = float(np.min(pad_sdf[lo:lo + pad_vertex_count]))
            fixture_cl = collision_margin_against_fixture(shape_fixture, colliders, sdf_hint)
            # Unified pair clearance: unintended pairs (pads<->fixture, non-pad<->table) use
            # allowed=0; intended pad<->support-table contact uses `pad_table_compliance_m`.
            cl = min(fixture_cl, min_corner_tbl + TABLE_CONTACT_SLOP_M + pad_tbl_allow)
            if cl < best[0]:
                best = (cl, {"kind": "finger_pad", "point": shape_centre.tolist(), "t": float(a)})
        if state["part"] is not None:
            _shape, world, shape_fixture = state["part"]
            lo = part_index * part_vertex_count
            part_index += 1
            world_sdf = part_sdf[lo:lo + part_vertex_count]
            sdf_hint = float("inf")
            min_z = float(np.min(world[:, 2]))
            min_tbl = float(np.min(world @ tbl_n + tbl_d))
            min_j = 0
            low = np.nonzero(world[:, 2] <= fixture_top_world_z)[0]
            if len(low):
                sdf_hint = float(np.min(world_sdf[low]))
                min_j = int(low[-1])
            if sdf_hint == float("inf"):
                sdf_hint = min_z - fixture_top_world_z
            fixture_cl = collision_margin_against_fixture(shape_fixture, colliders, sdf_hint)
            cl = min(fixture_cl, min_tbl + TABLE_CONTACT_SLOP_M)
            if part_initial_clearance is None:
                part_initial_clearance = cl
            # A verification lift starts with the grasped part resting on its support. That initial
            # contact is intentional only along a separating path: never deeper than the measured
            # initial contact, and improving beyond it somewhere along the path. A path that merely
            # preserves contact remains a collision, as does new or deeper penetration.
            witness = {"kind": "held_part", "point": world[min_j].tolist(), "sample": min_j, "t": float(a)}
            if part_initial_clearance < 0.0:
                if cl >= 0.0 or cl > part_initial_clearance + 1e-4:
                    part_contact_improved = True
                if cl >= part_initial_clearance - TABLE_CONTACT_SLOP_M:
                    if cl < part_contact_worst[0]:
                        part_contact_worst = (cl, witness)
                    cl = float("inf")
            if cl < best[0]:
                best = (cl, witness)
    if part_initial_clearance is not None and part_initial_clearance < 0.0 and not part_contact_improved:
        cl, witness = part_contact_worst
        if witness is not None and cl < best[0]:
            best = (cl, witness)
    return best

@lru_cache(maxsize=16)
def _gripper_joint_state(opening: float) -> dict:
    """Nominal articulated-gripper joint positions for a measured normalized opening.

    The individual coupler/follower joints are not separate encoders on the real cell. They are a
    deterministic function of the measured aperture in the embodiment model, so using the design
    kinematics is not object-state leakage.
    """
    from brain.perception.arm_reference import ArmReference  # noqa: PLC0415

    ref = ArmReference()
    try:
        ref.set_joints(np.zeros(6), float(opening))
        out = {}
        for joint in range(ref.model.njnt):
            name = ref.model.joint(joint).name
            if name.startswith("gripper/"):
                out[name] = float(ref.data.qpos[ref.model.jnt_qposadr[joint]])
        return out
    finally:
        ref.close()


def fixture_pose_world(poses: dict) -> np.ndarray:
    """Measured fixture pose in engine/world coordinates (not simulator truth)."""
    T = np.asarray(poses["fixture"][1], dtype=np.float64).copy()
    T[:3, 3] += np.array([0.0, 0.0, BASE_Z])
    return T


@lru_cache(maxsize=1)
def _perceived_scene_query_model() -> dict:
    """Compile a standalone robot+gripper+fixture+table MuJoCo model strictly from static CAD.

    Never touches any live simulator `env.model` or `env.data`. Runtime endpoint queries update
    only the arm/gripper joints, the estimated fixture pose, and the estimated table plane.
    """
    import mujoco  # noqa: PLC0415
    from brain.symskill import cell as symskill_cell  # noqa: PLC0415

    symskill_cell.import_engine()
    from rc_engine import cell as engine_cell  # noqa: PLC0415
    from rc_engine.embodiment import robot_spec  # noqa: PLC0415
    from rc_engine.tasks.fixture import add_fixture  # noqa: PLC0415

    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, float(engine_cell.BASE_Z)]
    add_fixture(spec)
    tab = engine_cell.TABLE
    hz = 0.5 * float(tab["thickness"])
    table_body = spec.worldbody.add_body(name="perceived_table", mocap=True)
    table_body.add_geom(
        name="perceived_table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * float(tab["size"][0]), 0.5 * float(tab["size"][1]), hz],
        pos=[0.0, 0.0, -hz],
        contype=1,
        conaffinity=1,
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    base_body_id = int(model.body("base_link").id)
    fixture_body_id = int(model.body("fixture").id)
    table_body_id = int(model.body("perceived_table").id)

    def _descendants(root_id: int) -> set[int]:
        out = {root_id}
        for bid in range(int(model.nbody)):
            cur = bid
            while cur > 0:
                if cur == root_id:
                    out.add(bid)
                    break
                cur = int(model.body_parentid[cur])
        return out

    robot_bodies = _descendants(base_body_id)
    perceived_env_bodies = _descendants(fixture_body_id) | _descendants(table_body_id)
    robot_geom_ids = {gid for gid in range(int(model.ngeom)) if int(model.geom_bodyid[gid]) in robot_bodies}
    perceived_env_geom_ids = {
        gid for gid in range(int(model.ngeom)) if int(model.geom_bodyid[gid]) in perceived_env_bodies
    }
    table_geom_id = int(model.geom("perceived_table_top").id)
    pad_geom_ids = set()
    for gid in robot_geom_ids:
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if "pad" in gname or "pad" in bname or "follower" in bname:
            pad_geom_ids.add(gid)
    gripper_joint_adr = {
        model.joint(j).name: int(model.jnt_qposadr[j])
        for j in range(int(model.njnt))
        if model.joint(j).name.startswith("gripper/")
    }
    return {
        "model": model,
        "data": data,
        "robot_geom_ids": frozenset(robot_geom_ids),
        "perceived_env_geom_ids": frozenset(perceived_env_geom_ids),
        "table_geom_id": table_geom_id,
        "pad_geom_ids": frozenset(pad_geom_ids),
        "fixture_mocap": int(model.body_mocapid[fixture_body_id]),
        "table_mocap": int(model.body_mocapid[table_body_id]),
        "table_centre_xy": np.asarray(tab["centre_xy"], dtype=np.float64),
        "table_yaw": math.radians(float(tab["yaw_deg"])),
        "gripper_joint_adr": gripper_joint_adr,
    }


def _table_plane_mocap_pose(table_plane: tuple[np.ndarray, float],
                            centre_xy: np.ndarray, table_yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert tabletop-frame plane (n.p + d = 0) to mocap pos and wxyz quat for perceived_table."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    n, d = _require_table_plane(table_plane)
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    cz = -(n[0] * cx + n[1] * cy + d) / n[2]
    pos = np.array([cx, cy, cz], dtype=np.float64)
    x0 = np.array([math.cos(table_yaw), math.sin(table_yaw), 0.0], dtype=np.float64)
    x_axis = x0 - float(np.dot(x0, n)) * n
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(n, x_axis)
    R = np.column_stack([x_axis, y_axis, n])
    quat_wxyz = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    return pos, quat_wxyz


def mujoco_fixture_robot_penetration(q: np.ndarray, fixture_pose: np.ndarray,
                                     gripper_opening: float,
                                     *,
                                     table_plane: tuple[np.ndarray, float],
                                     tolerance: float = -0.0002,
                                     check_self: bool = False,
                                     pad_table_compliance_m: float = 0.0) -> tuple[float, list[dict]]:
    """Most-negative penetration of robot/gripper geometry against perceived fixture & table at q.

    Built strictly from static robot/gripper/fixture CAD plus the estimated fixture pose and
    estimated tabletop plane. Never accesses live simulator `env.model` or `env.data`, and counts
    only contacts between robot/gripper geoms and perceived environment geoms (plus non-adjacent
    robot self-contacts when `check_self=True`). Intended pad<->table contact during a tabletop
    grasp uses `pad_table_compliance_m`; all other geom pairs use allowed penetration 0.0.
    """
    import mujoco  # noqa: PLC0415
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    tplane_valid = _require_table_plane(table_plane)
    pad_tbl_allow = max(0.0, float(pad_table_compliance_m))
    qctx = _perceived_scene_query_model()
    model = qctx["model"]
    data = qctx["data"]
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = np.asarray(q, dtype=np.float64)
    gripper_state = _gripper_joint_state(round(float(gripper_opening), 6))
    for name, qadr in qctx["gripper_joint_adr"].items():
        if name in gripper_state:
            data.qpos[qadr] = gripper_state[name]
    T = np.asarray(fixture_pose, dtype=np.float64)
    data.mocap_pos[qctx["fixture_mocap"]] = T[:3, 3]
    quat_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    data.mocap_quat[qctx["fixture_mocap"]] = np.roll(quat_xyzw, 1)
    tpos, tquat = _table_plane_mocap_pose(tplane_valid, qctx["table_centre_xy"], qctx["table_yaw"])
    data.mocap_pos[qctx["table_mocap"]] = tpos
    data.mocap_quat[qctx["table_mocap"]] = tquat
    mujoco.mj_forward(model, data)
    robot_geoms = qctx["robot_geom_ids"]
    env_geoms = qctx["perceived_env_geom_ids"]
    table_gid = qctx["table_geom_id"]
    pad_geoms = qctx["pad_geom_ids"]
    worst = 0.0
    contacts = []
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        env_hit = (g1 in robot_geoms and g2 in env_geoms) or (g2 in robot_geoms and g1 in env_geoms)
        self_hit = False
        if not env_hit and check_self and g1 in robot_geoms and g2 in robot_geoms:
            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])
            if (b1 != b2 and int(model.body_parentid[b1]) != b2
                    and int(model.body_parentid[b2]) != b1):
                self_hit = True
        if not (env_hit or self_hit):
            continue
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom{g1}"
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom{g2}"
        is_pad_table = ((g1 in pad_geoms and g2 == table_gid) or (g2 in pad_geoms and g1 == table_gid))
        allowed = pad_tbl_allow if is_pad_table else 0.0
        eff_dist = float(c.dist) + allowed
        if eff_dist < float(tolerance):
            worst = min(worst, eff_dist)
            contacts.append({"pair": [n1, n2], "dist": float(c.dist), "effective_dist": eff_dist,
                             "allowed": allowed, "pos": np.asarray(c.pos, dtype=np.float64).tolist()})
    if worst >= float(tolerance):
        return 0.0, []
    return float(worst), contacts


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


def expected_tool_clearance(center_xy, yaw: float, fixture_xy, fyaw: float,
                            cov: np.ndarray | None = None, nodes: int = 5,
                            rotation_cov: np.ndarray | None = None) -> float:
    """Gaussian expectation of horizontal tool/fixture clearance under the pose distribution.

    The quadrature integrates the relative x/y translation and z rotation as one correlated
    Gaussian. `hermite_e` nodes are already standard-normal nodes for the weight exp(-x²/2);
    they are transformed by the covariance Cholesky factor and must not be multiplied by √2.
    Off-diagonal covariance terms are therefore preserved. Orientation in other axes does not
    change this horizontal footprint functional.
    """
    if cov is None or not np.asarray(cov).size:
        return tool_clearance(center_xy, yaw, fixture_xy, fyaw)
    from itertools import product  # noqa: PLC0415

    c = np.asarray(cov if rotation_cov is None else rotation_cov, dtype=np.float64)
    inds = [0, 1, 5]
    c3 = 0.5 * (c[np.ix_(inds, inds)] + c[np.ix_(inds, inds)].T)
    if not np.any(c3):
        return tool_clearance(center_xy, yaw, fixture_xy, fyaw)
    try:
        chol = np.linalg.cholesky(c3 + 1e-15 * np.eye(3))
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(c3)
        chol = vecs @ np.diag(np.sqrt(np.maximum(vals, 0.0)))
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    total = 0.0
    norm = 0.0
    centre = np.asarray(center_xy, dtype=np.float64)
    for ix, iy, iz in product(range(nodes), repeat=3):
        weight = float(w[ix] * w[iy] * w[iz])
        z = np.array([x[ix], x[iy], x[iz]])
        d = chol @ z
        p = centre + d[:2]
        total += weight * tool_clearance(p, yaw, fixture_xy, fyaw + float(d[2]))
        norm += weight
    return float(total / max(norm, 1e-12))


def clearance_pose_covariance(object_cov: np.ndarray | None, fixture_cov: np.ndarray | None,
                              cross_cov: np.ndarray | None = None) -> np.ndarray | None:
    """Covariance of the variables entering fixture clearance: relative xy and fixture yaw.

    World-translation invariance makes the horizontal footprint a function of object-minus-fixture
    x/y error. Fixture yaw is a separate environmental variable. Object yaw is a grasp-contact
    nuisance variable here and must not be summed into this clearance covariance. The construction
    uses the full joint covariance blocks, including Cov(object, fixture).
    """
    a = (np.zeros((6, 6)) if object_cov is None or not np.asarray(object_cov).size
         else np.asarray(object_cov, dtype=np.float64))
    b = (np.zeros((6, 6)) if fixture_cov is None or not np.asarray(fixture_cov).size
         else np.asarray(fixture_cov, dtype=np.float64))
    c = (np.zeros((6, 6)) if cross_cov is None or not np.asarray(cross_cov).size
         else np.asarray(cross_cov, dtype=np.float64))
    xy = slice(0, 2)
    out = np.zeros((6, 6))
    out[:2, :2] = a[:2, :2] + b[:2, :2] - c[:2, :2] - c[:2, :2].T
    # The clearance geometry depends on object-minus-fixture yaw. Even when the gripper commands
    # object yaw, measurement error in that commanded relative angle remains collision-relevant.
    out[5, 5] = a[5, 5] + b[5, 5] - c[5, 5] - c[5, 5]
    xy_yaw = a[:2, 5] - c[:2, 5] - c[5, :2].T + b[:2, 5]
    out[:2, 5] = xy_yaw
    out[5, :2] = xy_yaw
    out = 0.5 * (out + out.T)
    vals, vecs = np.linalg.eigh(out)
    if float(vals[0]) < 0.0:
        out = out + (float(-vals[0]) + 1e-15) * np.eye(6)
    vals, vecs = np.linalg.eigh(0.5 * (out + out.T))
    return (vecs * np.maximum(vals, 0.0)) @ vecs.T


class SweptFixtureClearanceCall:
    """Picklable swept-CAD clearance task for persistent chance-sample workers."""

    def __init__(self, p0, R0, p1, R1, fixture_xy, fyaw: float, gap_m: float,
                 part_class: str | None = None, part_rel=None, gap1_m: float | None = None,
                 fixture_pose: np.ndarray | None = None,
                 *,
                 table_plane: tuple[np.ndarray, float],
                 pad_table_compliance_m: float = 0.0):
        tplane_valid = _require_table_plane(table_plane)
        self.args = (np.asarray(p0, dtype=np.float64), np.asarray(R0, dtype=np.float64),
                     np.asarray(p1, dtype=np.float64), np.asarray(R1, dtype=np.float64),
                     np.asarray(fixture_xy, dtype=np.float64), float(fyaw), float(gap_m),
                     part_class, part_rel, gap1_m,
                     None if fixture_pose is None else np.asarray(fixture_pose, dtype=np.float64),
                     tplane_valid,
                     max(0.0, float(pad_table_compliance_m)))

    def __call__(self, delta):
        (p0, R0, p1, R1, fixture_xy, fyaw, gap_m, part_class, part_rel, gap1_m,
         fixture_pose, table_plane, pad_table_compliance_m) = self.args
        d = np.asarray(delta, dtype=np.float64)
        perturbed_pose = None
        if fixture_pose is not None:
            perturbed_pose = fixture_pose.copy()
            perturbed_pose[:3, :3] = rz(float(d[2])) @ fixture_pose[:3, :3]
            perturbed_pose[:3, 3] = fixture_pose[:3, 3] + np.array([float(d[0]), float(d[1]), 0.0])
        return swept_fixture_clearance(p0, R0, p1, R1, fixture_xy + d[:2], fyaw + float(d[2]),
                                       gap_m, part_class, part_rel=part_rel, gap1_m=gap1_m,
                                       fixture_pose=perturbed_pose, table_plane=table_plane,
                                       pad_table_compliance_m=pad_table_compliance_m)[0]


_CHANCE_POOL = None
_CHANCE_POOL_WORKERS = 0


def _chance_worker(task):
    clearance_fn, delta = task
    return float(clearance_fn(np.asarray(delta, dtype=np.float64)))


def _persistent_chance_pool(workers: int):
    global _CHANCE_POOL, _CHANCE_POOL_WORKERS
    if _CHANCE_POOL is not None and _CHANCE_POOL_WORKERS == workers:
        return _CHANCE_POOL
    if _CHANCE_POOL is not None:
        _CHANCE_POOL.terminate()
        _CHANCE_POOL.join()
    import multiprocessing as mp  # noqa: PLC0415

    # Spawn rather than fork so persistent swept-CAD workers never inherit active CUDA/EGL
    # mappings from MuJoCo or PyTorch under gVisor or driver IPC.
    ctx = mp.get_context("spawn")
    _CHANCE_POOL = ctx.Pool(processes=workers)
    _CHANCE_POOL_WORKERS = workers
    return _CHANCE_POOL


def warm_chance_workers() -> None:
    """Create the persistent chance pool before camera/CUDA runtime threads when workers are enabled."""
    workers = int(os.environ.get("CHANCE_SAMPLE_WORKERS", "4"))
    if workers > 1:
        _persistent_chance_pool(workers)


def _parallel_chance_evaluations(clearance_fn, deltas: np.ndarray, parallel: bool = True) -> np.ndarray:
    workers = int(os.environ.get("CHANCE_SAMPLE_WORKERS", "4"))
    if not parallel or workers <= 1 or len(deltas) <= 1:
        return np.array([float(clearance_fn(d)) for d in deltas], dtype=np.float64)
    import pickle  # noqa: PLC0415

    try:
        pool = _persistent_chance_pool(min(workers, len(deltas)))
        tasks = [(clearance_fn, d) for d in deltas]
        chunksize = max(1, len(tasks) // (4 * min(workers, len(deltas))))
        return np.asarray(pool.map(_chance_worker, tasks, chunksize=chunksize), dtype=np.float64)
    except (OSError, RuntimeError, AttributeError, ValueError, pickle.PickleError):
        return np.array([float(clearance_fn(d)) for d in deltas], dtype=np.float64)


def importance_collision_probability(clearance_fn, covariance: np.ndarray, clearance: float,
                                     gradient: np.ndarray, samples: int | None = None,
                                     parallel: bool = True) -> dict:
    """Importance-sampled Gaussian collision probability with a normal-confidence upper bound.

    Samples are centred on the linearized dominating collision point. This concentrates the
    quadrature in the tail that can collide while the exact Gaussian likelihood ratio keeps the
    estimator unbiased for the nonlinear swept-CAD indicator. Antithetic standard-normal pairs
    reduce variance. The predicate uses estimate + 4 standard errors, not the raw estimate.
    """
    cov = 0.5 * (np.asarray(covariance, dtype=np.float64) + np.asarray(covariance, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    cov = (vecs * vals) @ vecs.T
    precision = np.linalg.pinv(cov, rcond=1e-12)
    grad = np.asarray(gradient, dtype=np.float64)
    varlin = float(grad @ cov @ grad)
    if varlin > 1e-18 and clearance > 0.0:
        mean = -float(clearance) * (cov @ grad) / varlin
    else:
        mean = np.zeros(3)
    chol = vecs @ np.diag(np.sqrt(vals))
    n = int(samples or os.environ.get("CHANCE_SAMPLES", "64"))
    n = max(8, n + (n % 2))
    rng = np.random.default_rng(0xC0FFEE)
    # Stratified mixture proposal: half nominal-posterior samples, half samples centred on the
    # linearized dominating collision point. The nominal half covers broad nonlinear collision
    # regions that a single linear shift misses; the shifted half resolves small tail masses.
    z0 = rng.standard_normal((n // 4, 3))
    z0 = np.concatenate([z0, -z0], axis=0)
    z1 = rng.standard_normal((n // 4, 3))
    z1 = np.concatenate([z1, -z1], axis=0)
    deltas = np.concatenate([z0 @ chol.T, mean + z1 @ chol.T], axis=0)
    values = _parallel_chance_evaluations(clearance_fn, deltas, parallel=parallel)
    zero = np.zeros(3)
    def log_gaussian(x, mu):
        d = x - mu
        return -0.5 * np.sum(d * (d @ precision), axis=1)
    log_f = log_gaussian(deltas, zero)
    log_q = np.logaddexp(log_gaussian(deltas, zero), log_gaussian(deltas, mean)) - math.log(2.0)
    log_ratio = log_f - log_q
    # Strictly the ratio is finite for a nonsingular Gaussian. Clamping only controls roundoff in
    # nearly singular posteriors; it cannot create a collision because the indicator remains exact.
    log_ratio = np.clip(log_ratio, -700.0, 700.0)
    ratio = np.exp(log_ratio)
    weighted = np.where(values <= 0.0, ratio, 0.0)
    estimate = float(np.mean(weighted))
    if len(weighted) > 1:
        standard_error = float(np.std(weighted, ddof=1) / math.sqrt(len(weighted)))
    else:
        standard_error = 0.0
    upper = min(1.0, estimate + 4.0 * standard_error)
    if estimate == 0.0 and upper == 0.0:
        # A zero-frequency tail estimate is evidence, never a proof of exactly zero risk.
        upper = float(np.finfo(np.float64).eps)
    return {"estimate": estimate, "upper": upper, "standard_error": standard_error,
            "samples": int(len(weighted)), "colliding_samples": int(np.sum(values <= 0.0)),
            "importance_mean": mean}


def normal_upper_tail(x: float) -> float:
    """P(Z > x) for Z~N(0,1), accurate in the tail."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def linearized_collision_probability(clearance: float, gradient: np.ndarray,
                                     covariance: np.ndarray | None) -> float:
    """First-order Gaussian chance estimate P(clearance <= 0), preserving covariance coupling."""
    g = float(clearance)
    if covariance is None or not np.asarray(covariance).size:
        return 1.0 if g <= 0.0 else 0.0
    grad = np.asarray(gradient, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    var = float(grad @ cov @ grad)
    if var <= 1e-18:
        return 1.0 if g <= 0.0 else 0.0
    sigma = math.sqrt(var)
    return normal_upper_tail(g / sigma)


def clearance_chance(clearance_fn, covariance: np.ndarray | None,
                     eps: float = CHANCE_COLLISION_EPS,
                     steps=(2e-4, 2e-4, 2e-4), parallel: bool = True) -> dict:
    """Linearized swept-CAD collision chance for tangent coordinates [x, y, yaw].

    `clearance_fn(delta)` must return the signed minimum swept CAD clearance after perturbing the
    relative pose by `delta`; collision is clearance <= 0. The active constraint is finite
    differenced once, then the full 3x3 covariance (including off-diagonal terms) is propagated
    through that constraint. Feasibility is the single chance predicate P(collision) <= eps.
    """
    inds = [0, 1, 5]
    cov3 = np.zeros((3, 3))
    if covariance is not None and np.asarray(covariance).size:
        c = np.asarray(covariance, dtype=np.float64)
        cov3 = 0.5 * (c[np.ix_(inds, inds)] + c[np.ix_(inds, inds)].T)
    d0 = np.zeros(3)
    g0 = float(clearance_fn(d0))
    grad = np.zeros(3)
    if not np.any(cov3):
        # Deterministic clearance needs no finite-difference covariance propagation. Skipping those
        # six extra swept-CAD evaluations is exact, not an approximation.
        linear_probability = linearized_collision_probability(g0, grad, cov3)
        probability = linear_probability
        sampling = {"estimate": probability, "upper": probability, "standard_error": 0.0,
                    "samples": 0, "colliding_samples": int(g0 <= 0.0)}
        return {"feasible": bool(probability <= eps), "probability": float(probability),
                "linear_probability": float(linear_probability), "sampling": sampling,
                "clearance": g0, "gradient": grad, "covariance": cov3, "eps": float(eps)}
    fd_deltas = []
    for i in range(3):
        h = float(steps[i])
        dp = np.zeros(3); dp[i] = h
        dm = np.zeros(3); dm[i] = -h
        fd_deltas.extend([dp, dm])
    fd_values = _parallel_chance_evaluations(clearance_fn, np.asarray(fd_deltas), parallel=parallel)
    for i in range(3):
        h = float(steps[i])
        grad[i] = (float(fd_values[2 * i]) - float(fd_values[2 * i + 1])) / (2.0 * h)
    linear_probability = linearized_collision_probability(g0, grad, cov3)
    if g0 <= 0.0:
        probability = 1.0
        sampling = {"estimate": 1.0, "upper": 1.0, "standard_error": 0.0,
                    "samples": 0, "colliding_samples": 1}
    else:
        sampling = importance_collision_probability(clearance_fn, cov3, g0, grad, parallel=parallel)
        probability = float(sampling["upper"])
    return {"feasible": bool(probability <= eps), "probability": float(probability),
            "linear_probability": float(linear_probability), "sampling": sampling,
            "clearance": g0, "gradient": grad, "covariance": cov3, "eps": float(eps)}


def chance_tool_clearance(center_xy, yaw: float, fixture_xy, fyaw: float,
                          covariance: np.ndarray | None,
                          eps: float = CHANCE_COLLISION_EPS) -> dict:
    """Chance constraint for the horizontal grasp-footprint clearance functional."""
    centre = np.asarray(center_xy, dtype=np.float64)
    fixture = np.asarray(fixture_xy, dtype=np.float64)
    return clearance_chance(
        lambda d: tool_clearance(centre + d[:2], yaw, fixture, fyaw + float(d[2])),
        covariance, eps, parallel=False)


def chance_swept_fixture_clearance(p0, R0, p1, R1, fixture_xy, fyaw: float, gap_m: float,
                                   part_class: str | None = None, part_rel=None,
                                   covariance: np.ndarray | None = None,
                                   gap1_m: float | None = None,
                                   eps: float = CHANCE_COLLISION_EPS,
                                   fixture_pose: np.ndarray | None = None,
                                   *,
                                   table_plane: tuple[np.ndarray, float],
                                   pad_table_compliance_m: float = 0.0) -> dict:
    """Chance-constrained exact swept-CAD clearance under the relative pose posterior."""
    fixture = np.asarray(fixture_xy, dtype=np.float64)

    sweep = SweptFixtureClearanceCall(p0, R0, p1, R1, fixture, fyaw, gap_m,
                                      part_class, part_rel=part_rel, gap1_m=gap1_m,
                                      fixture_pose=fixture_pose, table_plane=table_plane,
                                      pad_table_compliance_m=pad_table_compliance_m)
    return clearance_chance(sweep, covariance, eps, parallel=True)


def combined_covariance(*covs: np.ndarray | None) -> np.ndarray | None:
    """Sum independent pose-error covariances (relative pose uncertainty)."""
    out = None
    for cov in covs:
        if cov is not None and np.asarray(cov).size:
            out = np.asarray(cov, dtype=np.float64).copy() if out is None else out + np.asarray(cov, dtype=np.float64)
    return out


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
    "grasp_reorient_edge_nut_direct": PrimitiveSchema(
        "grasp_reorient_edge_nut_direct", ("part", "seat"),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge"), ("FitsSeat", "part", "seat")}),
        frozenset({("Holding", "part", "flat_nut")}),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge"), ("AtTable", "part")}), True, math.pi / 3.0),
    "reorient_edge_nut_flat": PrimitiveSchema(
        "reorient_edge_nut_flat", ("part",),
        frozenset({("GripperOpen",), ("Posture", "part", "on_edge")}),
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
        self.grasp_tracking: dict[str, dict] = {}
        self.grasp_evidence: dict[str, dict] = {}
        self.verified_seats: dict[tuple[str, str], dict] = {}
        self.grasp_candidate_log: list[dict] | None = None
        self._last_wrist_servo: dict[str, dict] = {}

    @staticmethod
    def _candidate_geom_record(pinch_world: np.ndarray, R_tool: np.ndarray) -> dict:
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        p = np.asarray(pinch_world, dtype=np.float64)
        R = np.asarray(R_tool, dtype=np.float64)
        cam_c = p + R @ CAMERA_CENTER_LOCAL
        tcp_p = p - R[:, 2] * PINCH_BEYOND_TCP
        return {
            "pinch_pos": [float(p[0]), float(p[1]), float(p[2])],
            "quat_xyzw": [float(v) for v in Rotation.from_matrix(R).as_quat()],
            "cam_center_z_m": float(cam_c[2]),
            "tcp_z_m": float(tcp_p[2]),
            "cam_minus_tcp_z_m": float(cam_c[2] - tcp_p[2]),
            "camera_table_side": bool(float(R[2, 1]) < -1e-4),
        }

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

    def part_pose_world(self, T: np.ndarray) -> np.ndarray:
        out = np.asarray(T, dtype=np.float64).copy()
        out[2, 3] += BASE_Z
        return out

    def tool_pose_world(self) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.current_tool_rotation()
        out[:3, 3] = self.pinch_pos_world()
        return out

    def tool_pose_for_q(self, q: np.ndarray) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.tool_rotation_for_q(q)
        out[:3, 3] = self.pinch_pos_for_q(q)
        return out

    def observed_scene_and_tool_pose(self) -> tuple[object, np.ndarray]:
        """Newest posterior and tool pose at that posterior's exposure, as one pair."""
        sim = getattr(self, "sim", None)
        state = getattr(sim, "observation_state", None)
        if state is not None:
            scene, q = state()
        else:
            scene, q = sim.scene(), sim.q()
        return scene, self.tool_pose_for_q(q)

    def observed_tool_pose_world(self) -> np.ndarray:
        """Tool pose at the exposure time of the newest camera posterior."""
        return self.observed_scene_and_tool_pose()[1]

    @staticmethod
    def _scene_stamp(scene) -> tuple:
        return tuple(sorted((str(k), float(v)) for k, v in scene.timestamps.items()))

    def _sim_time(self) -> float:
        sim = getattr(self, "sim", None)
        return float(sim.time()) if sim is not None and hasattr(sim, "time") else 0.0

    def _wait_for_observation_after(self, exposure_time: float) -> bool:
        sim = getattr(self, "sim", None)
        wait = getattr(sim, "wait_for_observation_after", None)
        return True if wait is None else bool(wait(exposure_time))

    @staticmethod
    def _scene_object(scene, part: str):
        return next((o for o in scene.objects if o.id == part), None)

    def _posterior_part_measurement(self, scene, part: str, mid: str,
                                    prediction: np.ndarray | None = None,
                                    prefer_hand: bool = False):
        """Pose measurement selected from the object's full table/hand posterior.

        The scene mean is deliberately table-dominated before contact because a wrist-network held
        hypothesis can appear while the gripper is merely closed near a part. Once a verification
        lift starts, support "hand" modes become admissible; among them the rigid part-in-tool
        prediction is the temporal association measurement.
        """
        scene_parts = object_poses(scene)
        if part not in scene_parts:
            return None
        _mid, Tbase, cov = scene_parts[part]
        fallback = (self.part_pose_world(Tbase), cov, {"support": "mean", "weight": 1.0})
        if not prefer_hand:
            return fallback
        obj = self._scene_object(scene, part)
        modes = list(getattr(obj, "pose_modes", ()) or ()) if obj is not None else []
        candidates = [m for m in modes if m.get("support") == "hand"
                      and not bool(m.get("tracked_prediction", False))]
        if not candidates:
            # Oracle scenes have no table/hand decomposition; their object mean is the authoritative
            # dynamic measurement. Camera scenes do. There, accepting the table mean during a verified
            # lift would drag the rigid attachment back to the stale pre-grasp table pose. Occlusion is
            # absence of evidence, so keep the encoder-propagated attachment unchanged.
            return fallback if not modes else None

        def cost(mode) -> float:
            Tmode = self.part_pose_world(np.asarray(mode["pose"], dtype=np.float64))
            weight = max(float(mode.get("weight", 1e-12)), 1e-12)
            if prediction is None:
                return -2.0 * math.log(weight)
            _terr, rotvec, _rerr = quotient_part_error(Tmode, prediction, mid)
            err = np.r_[Tmode[:3, 3] - prediction[:3, 3], rotvec]
            C = np.asarray(mode.get("covariance", cov), dtype=np.float64)
            if C.shape != (6, 6) or not np.all(np.isfinite(C)):
                C = np.asarray(cov, dtype=np.float64)
            C = (C + C.T) / 2.0 + 1e-12 * np.eye(6)
            return float(err @ np.linalg.pinv(C) @ err - 2.0 * math.log(weight))

        mode = min(candidates, key=cost)
        Tmode = self.part_pose_world(np.asarray(mode["pose"], dtype=np.float64))
        mcov = np.asarray(mode.get("covariance", cov), dtype=np.float64)
        if mcov.shape != (6, 6) or not np.all(np.isfinite(mcov)):
            mcov = cov
        return Tmode, mcov, mode

    def capture_visible_table_reference(self, part: str):
        """Best table-supported part measurement while the gripper does not occlude it.

        The final pre-closure camera view is often already occluded by the open jaws. In that view
        the table fit can collapse to a zero-existence ghost while the wrist network reports a
        hand-following false positive. Grasp attachment therefore anchors to the newest confident
        table mode captured before the approach, then uses encoder FK at the descended pose.
        """
        try:
            scene = self.sim.scene()
            scene_parts = object_poses(scene)
        except (AttributeError, TypeError):
            scene = None
            scene_parts = self.scene_parts()
        if part not in scene_parts:
            return None
        mid, Tbase, cov = scene_parts[part]
        obj = self._scene_object(scene, part) if scene is not None else None
        modes = [m for m in (getattr(obj, "pose_modes", ()) or ()) if m.get("support") == "table"] if obj is not None else []
        if modes:
            mode = max(modes, key=lambda m: (float(m.get("source_existence", 1.0))
                                             * float(m.get("weight", 0.0))))
            Tmeasure = np.asarray(mode.get("pose", Tbase), dtype=np.float64)
            mcov = np.asarray(mode.get("covariance", cov), dtype=np.float64)
            if mcov.shape != (6, 6) or not np.all(np.isfinite(mcov)):
                mcov = cov
        else:
            mode = {"support": "mean", "weight": 1.0}
            Tmeasure = Tbase
            mcov = cov
        try:
            exposure_time = (float(self.sim.observation_time())
                             if hasattr(self.sim, "observation_time") else self._sim_time())
        except AttributeError:
            exposure_time = 0.0
        return {"mid": mid, "pose": self.part_pose_world(Tmeasure), "covariance": mcov,
                "mode": dict(mode), "exposure_time": exposure_time}

    def start_grasp_tracking(self, part: str, reference: dict | None = None) -> bool:
        """Capture the measured part-in-tool transform before a verification lift."""
        scene, Ttool = self.observed_scene_and_tool_pose()
        scene_parts = object_poses(scene)
        stamp = self._scene_stamp(scene)
        start_time = (float(self.sim.observation_time())
                      if hasattr(self.sim, "observation_time") else self._sim_time())
        if reference is not None:
            Tpart = np.asarray(reference["pose"], dtype=np.float64)
        elif part in scene_parts:
            Tpart = self.part_pose_world(scene_parts[part][1])
        else:
            self.grasp_tracking[part] = {"samples": [], "active": False, "stamp": stamp,
                                         "start_time": start_time}
            return False
        Ttool_live = self.tool_pose_world() if hasattr(getattr(self, "sim", None), "q") else Ttool
        entry = {"rel": np.linalg.inv(Ttool) @ Tpart,
                 "samples": [], "active": True,
                 "stamp": stamp,
                 "start_time": start_time,
                 "attachment_rebased": False,
                 "reference": reference}
        ref_cov = reference.get("covariance") if isinstance(reference, dict) else None
        if ref_cov is not None and np.asarray(ref_cov).shape == (6, 6) and np.any(ref_cov):
            mid_ref = (scene_parts[part][0] if part in scene_parts
                       else getattr(self, "_bound_classes", {}).get(part))
            cov_1s = (self._detail_part_covariance_1sigma(np.asarray(ref_cov, dtype=np.float64), mid_ref)
                      if getattr(getattr(self, "sim", None), "provider", None) is not None
                      else np.asarray(ref_cov, dtype=np.float64))
            att_cov = (self._covariance_world_to_tool(cov_1s, Ttool_live)
                       + np.diag([0.002**2] * 3 + [math.radians(2.0) ** 2] * 3))
            att_cov = 0.5 * (att_cov + att_cov.T)
            vals_a, vecs_a = np.linalg.eigh(att_cov)
            entry["attachment_covariance"] = ((vecs_a * np.maximum(vals_a, 0.0)) @ vecs_a.T).tolist()
        self.grasp_tracking[part] = entry
        return True

    def update_grasp_tracking(self, part: str) -> None:
        tr = self.grasp_tracking.get(part)
        if tr is None or not tr.get("active"):
            return
        scene, Ttool = self.observed_scene_and_tool_pose()
        stamp = self._scene_stamp(scene)
        if stamp == tr.get("stamp"):
            return
        valid_after = max(float(tr.get("start_time", 0.0)), float(tr.get("motion_start_time", 0.0)))
        if float(self.sim.observation_time()) < valid_after - 1e-9:
            tr["stamp"] = stamp
            return
        scene_parts = object_poses(scene)
        if part not in scene_parts:
            tr["stamp"] = stamp
            return
        mid = scene_parts[part][0]
        pred = Ttool @ tr["rel"]
        prefer_hand = float(tr.get("motion_start_time", 0.0)) > 0.0
        measured = self._posterior_part_measurement(scene, part, mid, prediction=pred,
                                                    prefer_hand=prefer_hand)
        if measured is None:
            tr["stamp"] = stamp
            return
        Tpart, measurement_cov, mode = measured
        Tpart = np.asarray(Tpart, dtype=np.float64).copy()
        if "pre_closure_rel" not in tr and isinstance(tr.get("rel"), np.ndarray):
            tr["pre_closure_rel"] = tr["rel"].copy()
        if (PARTS.get(mid, {}).get("kind") == "bolt"
                and mode.get("support") == "hand"
                and isinstance(tr.get("pre_closure_rel"), np.ndarray)):
            # When the gripper pads occlude the hex head in the wrist view, the held-bolt network
            # resolves the 3D shaft line accurately (<2 deg) but can flip the discrete head/tip
            # sign by 180 deg. A bolt held inside closed parallel jaws cannot invert end-for-end,
            # so enforce physical continuity of +X against the multi-view pre-closure reference.
            pre_axis = (Ttool @ tr["pre_closure_rel"])[:3, 0]
            if float(np.dot(Tpart[:3, 0], pre_axis)) < 0.0:
                Tpart[:3, :3] = Tpart[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        ood_held_nut_ori = False
        part_kind_now = PARTS.get(mid, {}).get("kind")
        if (
            part_kind_now in ("nut", "bolt")
            and mode.get("support") == "hand"
            and isinstance(tr.get("pre_closure_rel"), np.ndarray)
        ):
            # Precision-weighted SO(3) fusion in tool frame between pad-constrained prior (free around
            # jaw-opening axis X, tight across pads Y/Z) and live HeldNet covariance; never modifies
            # measured world translation so a left-behind part cannot appear to co-move.
            from brain.perception.tracker import (  # noqa: PLC0415
                _adjoint_rotate_cov,
                _apply_tangent,
                _fuse_se3_quotient,
                quotient_error,
            )

            pre_rel = tr["pre_closure_rel"]
            rel_meas = np.linalg.inv(Ttool) @ Tpart
            mcov_arr = np.asarray(measurement_cov, dtype=np.float64) if measurement_cov is not None else np.zeros(0)
            zero_rot_cov = mcov_arr.shape == (6, 6) and np.all(np.isfinite(mcov_arr)) and not np.any(mcov_arr[3:, 3:])
            if mcov_arr.shape == (6, 6) and np.all(np.isfinite(mcov_arr)):
                R_meas_tool = _adjoint_rotate_cov(Ttool[:3, :3].T, mcov_arr)
            else:
                R_meas_tool = np.diag([1.0] * 3 + [math.radians(15.0) ** 2] * 3)
            R_rot = np.zeros((6, 6), dtype=np.float64)
            R_rot[:3, :3] = np.eye(3, dtype=np.float64)
            R_rot[3:, 3:] = R_meas_tool[3:, 3:]
            P_pre = np.zeros((6, 6), dtype=np.float64)
            P_pre[:3, :3] = np.eye(3, dtype=np.float64)
            P_pre[3:, 3:] = np.diag([math.radians(12.0) ** 2, math.radians(6.0) ** 2, math.radians(15.0) ** 2])
            T_pre_rot = rel_meas.copy()
            T_pre_rot[:3, :3] = pre_rel[:3, :3]
            post_rel, _, fused_ori = _fuse_se3_quotient(
                T_pre_rot, P_pre, rel_meas, R_rot, part_kind_now, max_mahalanobis2=16.0
            )
            if fused_ori:
                if zero_rot_cov:
                    Tpart[:3, :3] = Ttool[:3, :3] @ rel_meas[:3, :3]
                else:
                    e_meas = quotient_error(post_rel, rel_meas, part_kind_now)
                    Tpart[:3, :3] = Ttool[:3, :3] @ _apply_tangent(rel_meas, e_meas)[:3, :3]
                ood_held_nut_ori = bool(float(np.max(np.diag(R_meas_tool[3:, 3:]))) > math.radians(25.0) ** 2)
            else:
                Tpart[:3, :3] = Ttool[:3, :3] @ pre_rel[:3, :3]
                ood_held_nut_ori = True
        lifted_above_table = (
            hasattr(self, "table_z_at")
            and float(Tpart[2, 3]) > self.table_z_at(Tpart[:2, 3]) + 0.04
        )
        if (float(tr.get("motion_start_time", 0.0)) > 0.0
                and not bool(tr.get("attachment_rebased", False))
                and not ood_held_nut_ori
                and (mode.get("support") in {"hand", "mean"} or lifted_above_table)):
            # Closure can rotate or seat the part within the pads. The pre-closure table pose is a
            # useful acquisition reference, but it is not the post-contact rigid attachment. The
            # first closed-grasp exposure once lift motion begins therefore rebases that attachment;
            # subsequent exposures remain independent co-motion evidence.
            tr["rel"] = np.linalg.inv(Ttool) @ Tpart
            tr["attachment_rebased"] = True
            tr["attachment_baseline_exposure_time"] = float(self.sim.observation_time())
            pred = Ttool @ tr["rel"]
        terr, rotvec, rerr = quotient_part_error(Tpart, pred, mid)
        center_err = Tpart[:3, 3] - pred[:3, 3]
        if PARTS.get(mid, {}).get("kind") == "bolt":
            # A bolt can be gripped at its hex head (+0.5*length along body +X) or along its shaft.
            # Evaluate center, head-point, and gripped pinch-point displacement so neither pendulum
            # pivot about the stationary gripped region nor orientation jitter masks co-motion.
            head_local = np.array([0.5 * float(PARTS[mid]["length"]), 0.0, 0.0], dtype=np.float64)
            head_err = (Tpart[:3, :3] @ head_local + Tpart[:3, 3]) - (pred[:3, :3] @ head_local + pred[:3, 3])
            cands_err = [center_err, head_err]
            if isinstance(tr.get("rel"), np.ndarray) and tr["rel"].shape == (4, 4):
                pinch_local = np.linalg.inv(tr["rel"])[:3, 3]
                pinch_err = (Tpart[:3, :3] @ pinch_local + Tpart[:3, 3]) - (pred[:3, :3] @ pinch_local + pred[:3, 3])
                cands_err.append(pinch_err)
            translation_vec = min(cands_err, key=lambda v: float(np.linalg.norm(v)))
            terr = float(np.linalg.norm(translation_vec))
        else:
            translation_vec = center_err
        tr["samples"].append({"translation": translation_vec,
                              "rotvec": rotvec, "terr": terr, "rerr": rerr,
                              "attachment_baseline": bool(len(tr["samples"]) == 0 and tr.get("attachment_rebased", False)),
                              "part_pose": Tpart.copy(), "tool_pose": Ttool.copy(),
                              "measurement_covariance": np.asarray(measurement_cov).copy(),
                              "mode_support": mode.get("support"), "mode_label": mode.get("label"),
                              "mode_source": mode.get("source_id"),
                              "ood_held_nut_ori": bool(ood_held_nut_ori),
                              "exposure_time": float(self.sim.observation_time())})
        tr["stamp"] = stamp

    def collect_grasp_observations(self, part: str, minimum_samples: int = 1,
                                   after_time: float | None = None, max_exposures: int = 3) -> bool:
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return False
        sim = getattr(self, "sim", None)

        def fresh_count() -> int:
            if after_time is None:
                return len(tr.get("samples", []))
            return sum(x.get("exposure_time", float("inf")) >= float(after_time)
                       for x in tr.get("samples", []) if isinstance(x, dict))

        if sim is None or not hasattr(sim, "wait_for_observation_after"):
            return fresh_count() >= minimum_samples
        exposures = 0
        while fresh_count() < minimum_samples and not self.out_of_time():
            self.update_grasp_tracking(part)
            if fresh_count() >= minimum_samples:
                return True
            if exposures >= max_exposures:
                return False
            newest = float(sim.observation_time())
            if not self._wait_for_observation_after(newest + 1e-9):
                return False
            exposures += 1
        self.update_grasp_tracking(part)
        return fresh_count() >= minimum_samples

    def table_plane_world(self) -> tuple[np.ndarray, float]:
        """Measured tabletop plane (normal, offset) in tabletop world coordinates (n.p + d = 0)."""
        sim = getattr(self, "sim", None)
        if sim is None or not hasattr(sim, "scene"):
            raise RuntimeError("table_plane_world requires sim.scene() with an estimated table plane")
        table = getattr(sim.scene(), "table", None)
        if table is None:
            raise RuntimeError("table_plane_world: scene has no estimated table plane")
        n = np.asarray(table.normal, dtype=np.float64)
        norm = float(np.linalg.norm(n))
        if norm <= 1e-9 or abs(float(n[2])) <= 1e-6:
            raise ValueError(f"degenerate scene table plane normal: {n}")
        n = n / norm
        d_base = float(table.offset) / norm
        if n[2] < 0.0:
            n = -n
            d_base = -d_base
        return n, float(d_base - n[2] * BASE_Z)

    def table_z_at(self, xy) -> float:
        """Measured tabletop world Z at horizontal point xy."""
        n, d = self.table_plane_world()
        xy = np.asarray(xy, dtype=np.float64)
        return float(-(n[0] * xy[0] + n[1] * xy[1] + d) / n[2])

    def support_separation_m(self, part: str) -> float:
        """Observed clearance of the lowest hull point above the highest possible fixture support."""
        poses = self.scene_parts()
        Tw = self.tracked_part_pose_world(part)
        mid = None
        if part in poses:
            mid, T, _cov = poses[part]
            if Tw is None:
                Tw = self.part_pose_world(T)
        else:
            mid = getattr(self, "_bound_classes", {}).get(part)
        if Tw is None or mid is None or mid not in PARTS:
            return float("nan")
        pts = part_hull_points(mid) @ Tw[:3, :3].T + Tw[:3, 3]
        fixture_z = float(fixture_pose_world(poses)[2, 3]) if "fixture" in poses else 0.0
        return float(np.min(pts[:, 2])) - (fixture_z + FIXTURE_TOP_Z)

    def measure_part_in_wrist(self, part_class: str, T_prior_world: np.ndarray,
                              *, support_plane: tuple[np.ndarray, float] | None = None) -> dict:
        """Fit CAD directly on the wrist image anchored to the support plane (cancels side-cam error)."""
        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        wmode = (getattr(perc, "_last_modes", None) or {}).get("wrist") if perc is not None else None
        if perc is None or wmode is None or part_class not in getattr(perc.objects, "cad", {}):
            return {"visible": False, "reason": "no wrist mode"}
        import cv2  # noqa: PLC0415
        from scipy.optimize import least_squares  # noqa: PLC0415
        from scipy.spatial.transform import Rotation  # noqa: PLC0415
        from brain.perception.contours import peaks, support_points  # noqa: PLC0415
        from brain.perception.held_keypoint_observations import SURFACES  # noqa: PLC0415
        from brain.perception.online_calibration import project_points  # noqa: PLC0415

        verts, pspec = perc.objects.cad[part_class]
        T_prior = np.asarray(T_prior_world, dtype=np.float64).copy()
        n_hat, d_plane = support_plane if support_plane is not None else self.table_plane_world()
        n_hat = np.asarray(n_hat, dtype=np.float64)
        n_hat /= max(float(np.linalg.norm(n_hat)), 1e-9)
        h_plane = -float(d_plane)
        uv0, front0 = project_points(T_prior[None, :3, 3], wmode.T, wmode.K)
        H_m, W_m = wmode.grad.shape[1:]
        if not front0[0] or not (16.0 <= uv0[0, 0] < W_m - 16.0 and 16.0 <= uv0[0, 1] < H_m - 16.0):
            return {"visible": False, "reason": "outside wrist fov"}
        assign_idx = None
        if len(wmode.uv):
            ds = np.linalg.norm(wmode.uv - uv0[0], axis=1)
            j_min = int(np.argmin(ds))
            if float(ds[j_min]) <= 75.0:
                assign_idx = j_min

        # Strictly mask edge peaks to the wrist part-surface ROI so tabletop wood-grain/shadows never drag yaw.
        hmaps = getattr(perc, "_last_held_maps", None)
        part_roi_full, part_mean_in = None, 0.0
        if hmaps is not None and getattr(hmaps, "surface", None) is not None:
            psurf = hmaps.surface[SURFACES.index("part")].astype(np.float32)
            uv_h, fr_h = project_points(verts @ T_prior[:3, :3].T + T_prior[:3, 3], wmode.T, wmode.K)
            if np.any(fr_h):
                m_full = np.zeros((H_m, W_m), dtype=np.uint8)
                cv2.fillConvexPoly(m_full, cv2.convexHull(np.rint(np.clip(uv_h[fr_h], -1e5, 1e5)).astype(np.int32)), 1)
                m_low = cv2.resize(m_full, (psurf.shape[1], psurf.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                m_dil = cv2.dilate(m_low.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                if np.any(m_dil):
                    part_mean_in = float(np.max(psurf[m_dil]))
            roi_low = cv2.dilate((psurf > 0.18).astype(np.uint8), np.ones((5, 5), np.uint8))
            part_roi_full = cv2.resize(roi_low, (W_m, H_m), interpolation=cv2.INTER_NEAREST) > 0
        if assign_idx is None and part_mean_in < 0.25:
            return {"visible": False, "reason": "part not visible in wrist"}

        ref_v = np.array([1.0, 0.0, 0.0]) if abs(float(n_hat[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = ref_v - float(np.dot(ref_v, n_hat)) * n_hat
        t1 /= max(float(np.linalg.norm(t1)), 1e-9)
        t2 = np.cross(n_hat, t1)
        radius = int(perc.objects.sensor["radius"])
        T = T_prior.copy()
        if pspec.get("kind") == "nut" and abs(float(np.dot(T[:3, 2], n_hat))) >= 0.5:
            # Flat-posture tabletop nuts rest with ±Z normal to the support plane; project off any
            # occluded side-camera tilt noise before solving support height.
            s_z = 1.0 if float(np.dot(T[:3, 2], n_hat)) >= 0.0 else -1.0
            R_align, _ = Rotation.align_vectors([n_hat], [s_z * T[:3, 2]])
            T[:3, :3] = R_align.as_matrix() @ T[:3, :3]
        T[:3, 3] += (h_plane - float(np.dot(n_hat, T[:3, 3])) - float(np.min((verts @ T[:3, :3].T) @ n_hat))) * n_hat
        n_edges = 0
        cov3 = np.diag([0.008**2, 0.008**2, math.radians(10.0) ** 2])
        for _ in range(5):
            sup = support_points(verts, np.linalg.solve(wmode.T, T), wmode.K)
            if sup is None:
                break
            local, uv, n_uv = sup
            pad_px = float(radius + 1)
            w_vis = np.where((uv[:, 0] >= pad_px) & (uv[:, 0] < W_m - pad_px)
                             & (uv[:, 1] >= pad_px) & (uv[:, 1] < H_m - pad_px), 1.0, 0.0)
            ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, W_m - 1)
            iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, H_m - 1)
            if wmode.occluder is not None and len(uv):
                z_s = (((local @ T[:3, :3].T + T[:3, 3]) - wmode.T[:3, 3]) @ wmode.T[:3, :3])[:, 2]
                d_occ = wmode.occluder[iy, ix]
                w_vis *= np.where((d_occ <= 0.0) | (z_s <= d_occ + 0.008), 1.0, 0.0)
            if part_roi_full is not None and len(uv):
                w_vis *= np.where(part_roi_full[iy, ix], 1.0, 0.0)
            obs_c, score = peaks(wmode.grad, uv, n_uv, radius)
            score = score * w_vis
            keep = score > 0.05
            local_k, n_k, obs_k, sc_k = local[keep], n_uv[keep], obs_c[keep], score[keep]
            n_edges = int(len(local_k))

            def pose_of(u):
                P = T.copy()
                P[:3, :3] = Rotation.from_rotvec(float(u[2]) * n_hat).as_matrix() @ T[:3, :3]
                P[:3, 3] = T[:3, 3] + float(u[0]) * t1 + float(u[1]) * t2
                P[:3, 3] += (h_plane - float(np.dot(n_hat, P[:3, 3])) - float(np.min((verts @ P[:3, :3].T) @ n_hat))) * n_hat
                return P

            def res(u):
                P = pose_of(u)
                outs = [u / np.array([0.04, 0.04, 0.15])]
                if assign_idx is not None:
                    uv_c, fr_c = project_points(P[None, :3, 3], wmode.T, wmode.K)
                    outs.append(np.where(fr_c[0], (uv_c[0] - wmode.uv[assign_idx]) / 3.0, np.zeros(2, dtype=np.float64)))
                    if pspec["kind"] == "bolt":
                        dist = np.array([pspec["length"] / 2.0, -(pspec["length"] + pspec["head_height"]) / 2.0])
                        uv_e, fr_e = project_points((dist[:, None] * np.eye(3)[0]) @ P[:3, :3].T + P[:3, 3], wmode.T, wmode.K)
                        outs.append(
                            np.where(fr_e[:, None], (uv_e - wmode.endpoints[assign_idx]) / 4.0, np.zeros((2, 2), dtype=np.float64)).ravel()
                        )
                if n_edges >= 6:
                    uv_p, fr_p = project_points(local_k @ P[:3, :3].T + P[:3, 3], wmode.T, wmode.K)
                    outs.append(np.where(fr_p, ((uv_p - obs_k) * n_k).sum(1) * np.sqrt(sc_k) / 1.5, 0.0))
                return np.concatenate(outs)

            sol = least_squares(res, np.zeros(3), loss="soft_l1", f_scale=2.0, max_nfev=15)
            T = pose_of(sol.x)
            try:
                cov3 = np.linalg.pinv(sol.jac.T @ sol.jac)
            except np.linalg.LinAlgError:
                pass
            if float(np.linalg.norm(sol.x[:2])) < 4e-4 and abs(float(sol.x[2])) < 4e-3:
                break

        if float(np.linalg.norm(T[:2, 3] - T_prior[:2, 3])) > 0.045:
            return {"visible": False, "reason": "wrist fit diverged"}
        _scene, T_tool_exp = self.observed_scene_and_tool_pose()
        return {
            "visible": True, "T_world": T, "T_rel": np.linalg.inv(T_tool_exp) @ T,
            "sigma_xy": math.sqrt(max(float(cov3[0, 0] + cov3[1, 1]), 1e-8)),
            "sigma_yaw": math.sqrt(max(float(cov3[2, 2]), 1e-8)),
            "n_edges": n_edges,
            "exposure_time": float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else self._sim_time(),
        }

    def servo_descent_to_grasp(
        self, part: str, mid: str, T_init_world: np.ndarray, target_fn, preopen_cmd: float, *,
        rel_cov=None, pos_tol: float = 0.002, ori_tol: float = 0.05,
        pad_table_compliance_m: float = 0.0, bias_xy: np.ndarray | None = None,
    ) -> tuple[MoveResult, dict]:
        """Closed-loop wrist visual servoing descent to closure with uncertainty-modulated speed."""
        T_est = np.asarray(T_init_world, dtype=np.float64).copy()
        bias = np.zeros(2, dtype=np.float64) if bias_xy is None else np.asarray(bias_xy, dtype=np.float64).reshape(2)
        T_biased = T_est.copy()
        T_biased[:2, 3] += bias
        p_tgt, R_tgt = target_fn(T_biased)
        if getattr(getattr(self, "sim", None), "provider", None) is None:
            r = self.move_pinch_checked(
                p_tgt, R_tgt, preopen_cmd, pos_tol, ori_tol, 0.12,
                uncertainty_cov=rel_cov, fresh_observation=True, pad_table_compliance_m=pad_table_compliance_m,
            )
            return r, {"servoed": False, "T_final_world": T_est, "updates": 0, "paused_ticks": 0}

        poses0 = self.scene_parts()
        fx, fyaw = self.fixture_state(poses0)
        fpose = fixture_pose_world(poses0) if "fixture" in poses0 else None
        tplane = self.table_plane_world()
        gap = gap_for_g2f_cmd(float(preopen_cmd))
        ch0 = chance_swept_fixture_clearance(
            self.pinch_pos_world(), self.current_tool_rotation(), p_tgt, R_tgt,
            fx, fyaw, gap, covariance=rel_cov, fixture_pose=fpose, table_plane=tplane,
            pad_table_compliance_m=pad_table_compliance_m,
        )
        if not ch0["feasible"]:
            self.events.append({"primitive": "swept_clearance", "failure": "swept-path collision chance exceeds tolerance",
                                "collision_probability": ch0["probability"], "target": np.asarray(p_tgt).tolist()})
            return MoveResult(False, float("inf"), float("inf"), "swept collision chance violation"), {
                "servoed": True, "T_final_world": T_est, "updates": 0, "paused_ticks": 0,
            }

        last_chance_p = np.asarray(p_tgt, dtype=np.float64).copy()
        last_obs_t, sigma_xy, sigma_yaw = -1.0, 0.004, 0.05
        updates = paused_ticks = consec_unseen = stall_steps = 0
        T_final_rel, prev_err, start_t = None, float("inf"), self._sim_time()
        last_res = MoveResult(False, 1e9, 1e9, "progress stall")
        while not self.out_of_time() and self._sim_time() - start_t <= 16.0:
            obs_t = float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else self._sim_time()
            if obs_t > last_obs_t + 1e-9:
                last_obs_t = obs_t
                wres = self.measure_part_in_wrist(mid, T_est, support_plane=tplane)
                if wres.get("visible") and float(wres.get("sigma_xy", 1.0)) <= 0.025:
                    consec_unseen = 0
                    T_cand = wres["T_world"]
                    T_cb = T_cand.copy()
                    T_cb[:2, 3] += bias
                    p_cand, R_cand = target_fn(T_cb)
                    cur_p_now, cur_R_now = self.pinch_pos_world(), self.current_tool_rotation()
                    cl_u, _ = swept_fixture_clearance(cur_p_now, cur_R_now, p_cand, R_cand, fx, fyaw, gap,
                                                      fixture_pose=fpose, table_plane=tplane,
                                                      pad_table_compliance_m=pad_table_compliance_m)
                    feasible_u = cl_u >= -0.0002
                    if feasible_u and float(np.linalg.norm(p_cand - last_chance_p)) > 0.004:
                        ch_u = chance_swept_fixture_clearance(
                            cur_p_now, cur_R_now, p_cand, R_cand, fx, fyaw, gap, covariance=rel_cov,
                            fixture_pose=fpose, table_plane=tplane, pad_table_compliance_m=pad_table_compliance_m)
                        feasible_u = bool(ch_u["feasible"])
                        if feasible_u:
                            last_chance_p = np.asarray(p_cand, dtype=np.float64).copy()
                    if feasible_u:
                        T_est, p_tgt, R_tgt, T_final_rel = T_cand, p_cand, R_cand, wres["T_rel"]
                        sigma_xy, sigma_yaw = float(wres["sigma_xy"]), float(wres["sigma_yaw"])
                        prev_err, stall_steps = float("inf"), 0
                        updates += 1
                else:
                    consec_unseen += 1
                    if consec_unseen <= 2 and updates > 0:
                        paused_ticks += 1
                        self.hold_gripper(preopen_cmd, self.sim.PERIOD)
                        continue
            qcur = self.sim.q()
            Tcur, Ttgt = ur_ik.fk_tcp(qcur), self.tcp_target_for_pinch(p_tgt, R_tgt)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            last_res = MoveResult(False, pe, oe, "progress stall")
            if pe <= pos_tol and oe <= ori_tol:
                last_res = MoveResult(True, pe, oe)
                break
            err_comb = pe + 0.05 * oe
            stall_steps = (stall_steps + 1) if err_comb >= prev_err - 1e-4 else 0
            if stall_steps >= 25:
                if pe <= pos_tol + 0.002 and oe <= ori_tol + 0.03:
                    last_res = MoveResult(True, pe, oe)
                break
            if stall_steps == 0:
                prev_err = err_comb
            max_lin = float(np.clip(0.13 / (1.0 + (sigma_xy / 0.005) ** 2), 0.03, 0.13))
            max_ang = float(np.clip(1.6 / (1.0 + (sigma_yaw / 0.10) ** 2), 0.4, 1.6))
            J = ur_ik.jacobian_tcp(qcur)
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(6), self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang))
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                last_res = MoveResult(False, pe, oe, "robot limits veto")
                break
            qnext = qcur + step
            cl, witness = swept_fixture_clearance(
                self.pinch_pos_for_q(qcur), self.tool_rotation_for_q(qcur),
                self.pinch_pos_for_q(qnext), self.tool_rotation_for_q(qnext),
                fx, fyaw, gap_for_g2f_cmd(float(self.sim.gripper())), gap1_m=gap,
                fixture_pose=fpose, table_plane=tplane, pad_table_compliance_m=pad_table_compliance_m)
            if cl < -0.0002:
                self.events.append({"primitive": "swept_clearance", "failure": "candidate joint path intersects fixture or table",
                                    "clearance": cl, "witness": witness})
                last_res = MoveResult(False, pe, oe, "candidate path collision")
                break
            self.sim._send(qnext - self.sim.target(), preopen_cmd)
            if self.motion_observer is not None:
                self.motion_observer()

        w_final = self.measure_part_in_wrist(mid, T_est, support_plane=tplane)
        if w_final.get("visible"):
            T_est, T_final_rel = w_final["T_world"], w_final["T_rel"]
            sigma_xy, sigma_yaw = float(w_final["sigma_xy"]), float(w_final["sigma_yaw"])
        p_ideal, _ = target_fn(T_est)
        info = {
            "servoed": True, "T_final_world": T_est, "T_final_rel": T_final_rel,
            "p_target": np.asarray(p_tgt, dtype=np.float64), "R_target": np.asarray(R_tgt, dtype=np.float64),
            "sigma_xy": sigma_xy, "sigma_yaw": sigma_yaw, "updates": updates, "paused_ticks": paused_ticks,
            "closure_offset_xy": (np.asarray(p_ideal, dtype=np.float64)[:2] - self.pinch_pos_world()[:2]).tolist(),
        }
        self._last_wrist_servo[part] = info
        return last_res, info

    def verify_grasp_checkpoint(self, part: str, mid: str, cad_width_m: float, close_cmd: float, rel_est: np.ndarray) -> dict:
        """Checkpoint 1: stall-gap likelihood (measured - commanded vs CAD width) + wrist visual presence."""
        from scipy.special import expit  # noqa: PLC0415
        from brain.perception.tracker_model import (  # noqa: PLC0415
            load_tracker_model, opening_to_aperture_m, stall_gap_llr, wrist_presence_features, wrist_visual_presence_llr,
        )
        model = load_tracker_model()
        spec = PARTS.get(mid, {})
        dims = [float(spec[k]) for k in ("across_flats", "thickness", "diameter") if k in spec]
        meas_open = float(self.sim.gripper()) if hasattr(self.sim, "gripper") else float(close_cmd)
        llr_stall, stall_m = stall_gap_llr(meas_open, close_cmd, float(cad_width_m), min(dims) if dims else float(cad_width_m), model)
        llr_wrist, p_wrist = 0.0, 0.5
        perc = getattr(getattr(getattr(self, "sim", None), "provider", None), "perception", None)
        if perc is not None and mid in getattr(perc.objects, "cad", {}):
            wmode = (getattr(perc, "_last_modes", None) or {}).get("wrist")
            hmaps = getattr(perc, "_last_held_maps", None)
            ref_v = getattr(perc, "_last_reference", None)
            hs = (getattr(perc, "_last_hands", None) or {}).get(ref_v) if ref_v is not None else None
            if wmode is not None and hmaps is not None and hs is not None:
                H_t = np.asarray(hs["H"], dtype=np.float64)
                pad_c_h = np.linalg.solve(H_t, np.r_[np.asarray(hs["pad_centre"], dtype=np.float64), 1.0])[:3]
                T_h = np.linalg.solve(H_t, self.tool_pose_world() @ np.asarray(rel_est, dtype=np.float64))
                feats = wrist_presence_features(perc.objects.cad[mid][0], T_h, H_t, wmode, hmaps, pad_c_h,
                                                np.asarray(hs["pad_size"], dtype=np.float64), opening_to_aperture_m(meas_open, model))
                p_wrist, llr_wrist = wrist_visual_presence_llr(feats, model)
        p_held = float(expit(np.clip(float(llr_stall + llr_wrist), -20.0, 20.0)))
        return {
            "ok": bool(llr_stall > -2.0 and p_held >= 0.5), "p_held": p_held,
            "llr_stall": float(llr_stall), "llr_wrist": float(llr_wrist), "p_wrist": float(p_wrist),
            "stall_gap_mm": round(stall_m * 1e3, 2), "measured_opening": meas_open,
            "commanded_opening": float(close_cmd), "cad_width_m": float(cad_width_m),
        }

    def _verification_view_evidences(self, fpose_v: np.ndarray, provider, perc, wframe, hmaps) -> tuple[dict, dict]:
        """Build wrist + side-camera ViewEvidence objects and full-res arm masks for CAD verification."""
        import cv2  # noqa: PLC0415
        from brain.perception.grasp_manifold import make_evidence  # noqa: PLC0415

        occ_ref = getattr(provider, "occlusion_ref", None)
        q_w, open_w = np.asarray(wframe.q, dtype=np.float64), float(wframe.opening)
        ref_use = occ_ref if occ_ref is not None else perc.ref
        calib = getattr(provider, "calibration", None)
        side_T = dict(getattr(calib, "side", None) or {})
        arm_masks_full: dict[str, np.ndarray] = {}
        if occ_ref is not None:
            ref_use.set_joints(q_w, open_w)
            occ_depth_w, arm_mask_w = ref_use.render_occluders("wrist", side_T, fpose_v)
            arm_masks_full["wrist"] = arm_mask_w
        else:
            ref_use.set_joints(q_w, open_w)
            occ_depth_w = None
        K_w, T_w = ref_use.camera("wrist")
        evs = {"wrist": make_evidence(wframe.rgb, K_w, T_w, q_w, open_w, "wrist", hmaps, robot_depth=occ_depth_w)}
        last_frames = getattr(perc, "_last_frames", None) or {}
        last_modes = getattr(perc, "_last_modes", None) or {}
        held_kp = getattr(perc, "_held_kp", None)
        if held_kp is not None and side_T:
            for v_s in ("left", "right"):
                if v_s in last_frames and v_s in last_modes and v_s in side_T:
                    m_s = last_modes[v_s]
                    fr_s = last_frames[v_s]
                    occ_d_s = None
                    if occ_ref is not None:
                        ref_use.set_joints(np.asarray(fr_s.q, dtype=np.float64), float(fr_s.opening))
                        occ_raw_s, arm_raw_s = ref_use.render_occluders(v_s, side_T, fpose_v)
                        refK_s = ref_use.camera(v_s)[0]
                        H_warp = m_s.K @ np.linalg.inv(refK_s)
                        occ_d_s = cv2.warpPerspective(occ_raw_s, H_warp, (640, 360), flags=cv2.INTER_NEAREST)
                        arm_masks_full[v_s] = (
                            cv2.warpPerspective(arm_raw_s.astype(np.uint8), H_warp, (640, 360), flags=cv2.INTER_NEAREST) > 0
                        )
                    evs[v_s] = make_evidence(
                        fr_s.rgb, m_s.K, m_s.T, q_w, open_w, v_s, held_kp.maps(fr_s.rgb), robot_depth=occ_d_s,
                    )
        if occ_ref is not None:
            ref_use.set_fixture(np.eye(4))
        return evs, arm_masks_full

    @staticmethod
    def _build_verification_rois(
        verts: np.ndarray, evs: dict, arm_masks_full: dict, roi_poses: list[np.ndarray],
        *, bore_radius: float = 0.0,
    ) -> tuple[dict, dict, object]:
        """Build fixed per-view ROIs, pixel rays, and vectorized convex-hull ray z-buffer occlusion fn."""
        import cv2  # noqa: PLC0415
        from scipy.spatial import ConvexHull  # noqa: PLC0415
        from brain.perception.grasp_manifold import projected_mask  # noqa: PLC0415

        faces = ConvexHull(verts).simplices
        rois: dict[str, np.ndarray] = {}
        rays_roi: dict[str, np.ndarray] = {}
        for v, ev_v in evs.items():
            h_low, w_low = ev_v.part_probability.shape
            u_m = np.zeros((h_low, w_low), dtype=bool)
            for T_r in roi_poses:
                m_r, _ = projected_mask(verts, T_r, ev_v)
                u_m |= m_r
            roi_v = cv2.dilate(u_m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            roi_v &= ev_v.usability > 0.05
            if v in arm_masks_full:
                arm_low = cv2.resize(arm_masks_full[v].astype(np.uint8), (w_low, h_low), interpolation=cv2.INTER_NEAREST) > 0
                roi_v &= ~arm_low
            rois[v] = roi_v
            if roi_v.any():
                gy_idx, gx_idx = np.nonzero(roi_v)
                u_px = (640.0 / float(w_low)) * (gx_idx + 0.5) - 0.5
                v_px = (360.0 / float(h_low)) * (gy_idx + 0.5) - 0.5
                Kinv_v = np.linalg.inv(ev_v.K)
                rays_roi[v] = (Kinv_v @ np.vstack([u_px, v_px, np.ones_like(u_px)])).T

        def _visible_hull_on_roi(T_obj: np.ndarray, ev_v, roi_mask: np.ndarray, rays_c: np.ndarray) -> np.ndarray:
            V_c = ((verts @ T_obj[:3, :3].T + T_obj[:3, 3]) - ev_v.T[:3, 3]) @ ev_v.T[:3, :3]
            A = V_c[faces[:, 0]]
            E1 = V_c[faces[:, 1]] - A
            E2 = V_c[faces[:, 2]] - A
            D = rays_c[:, None, :]
            P_vec = np.cross(D, E2[None, :, :])
            det = np.sum(E1[None, :, :] * P_vec, axis=-1)
            T_vec = -A
            u_bary = np.sum(T_vec[None, :, :] * P_vec, axis=-1)
            Q_vec = np.cross(T_vec, E1)
            v_bary = np.sum(D * Q_vec[None, :, :], axis=-1)
            num_t = np.sum(E2 * Q_vec, axis=-1)
            nz_det = np.abs(det) > 1e-12
            inv_det = np.where(nz_det, 1.0 / np.where(nz_det, det, 1.0), 0.0)
            u_b = u_bary * inv_det
            v_b = v_bary * inv_det
            z_hit = num_t[None, :] * inv_det
            hit = nz_det & (u_b >= -1e-5) & (v_b >= -1e-5) & (u_b + v_b <= 1.0 + 1e-5) & (z_hit > 1e-3)
            t_in = np.min(np.where(hit, z_hit, np.inf), axis=1)
            if bore_radius > 0.0:
                t_out = np.max(np.where(hit, z_hit, -np.inf), axis=1)
                valid = np.isfinite(t_in) & (t_out >= t_in)
                R_oc = T_obj[:3, :3].T @ ev_v.T[:3, :3]
                o_n = T_obj[:3, :3].T @ (ev_v.T[:3, 3] - T_obj[:3, 3])
                d_n = rays_c @ R_oc.T
                t_in_s = np.where(valid, t_in, 0.0)
                t_out_s = np.where(valid, t_out, 0.0)
                p_in = o_n[None, :] + t_in_s[:, None] * d_n
                p_out = o_n[None, :] + t_out_s[:, None] * d_n
                rb2 = float(bore_radius) ** 2
                r2_in = p_in[:, 0] ** 2 + p_in[:, 1] ** 2
                r2_out = p_out[:, 0] ** 2 + p_out[:, 1] ** 2
                in_bore_top = valid & (r2_in < rb2)
                through_hole = in_bore_top & (r2_out < rb2)
                hit_bore_wall = in_bore_top & (r2_out >= rb2)
                a_q = np.maximum(d_n[:, 0] ** 2 + d_n[:, 1] ** 2, 1e-12)
                b_q = o_n[0] * d_n[:, 0] + o_n[1] * d_n[:, 1]
                c_q = o_n[0] ** 2 + o_n[1] ** 2 - rb2
                disc = np.maximum(b_q ** 2 - a_q * c_q, 0.0)
                t_wall = (-b_q + np.sqrt(disc)) / a_q
                z_part = np.where(
                    through_hole,
                    np.inf,
                    np.where(hit_bore_wall, np.clip(t_wall, t_in_s, t_out_s), t_in),
                )
            else:
                z_part = t_in
            vis_roi = np.isfinite(z_part)
            if ev_v.robot_depth is not None:
                d_occ = ev_v.robot_depth[roi_mask]
                vis_roi &= (d_occ <= 0.0) | (z_part < d_occ + 0.002)
            return vis_roi

        return rois, rays_roi, _visible_hull_on_roi

    @staticmethod
    def _score_multiview_cad(
        verts: np.ndarray, T_c: np.ndarray | None, evs: dict, rois: dict, rays_roi: dict, visible_fn,
        *, side_weight: float | dict[str, float] = 1.0, edge_weight: float = 0.35,
    ) -> float:
        """Sum multi-view ROI Bernoulli log-likelihood + edge alignment for one 3D pose."""
        from brain.perception.grasp_manifold import edge_score  # noqa: PLC0415

        tot = 0.0
        for v, ev_v in evs.items():
            roi_v = rois[v]
            if not roi_v.any():
                continue
            w_v = float(side_weight.get(v, 1.0)) if isinstance(side_weight, dict) else (1.0 if v == "wrist" else float(side_weight))
            p_roi = np.clip(ev_v.part_probability[roi_v], 1e-4, 1.0 - 1e-4)
            n_roi = float(len(p_roi))
            if T_c is None:
                ll = float(np.log1p(-p_roi).mean())
                ed = -2.0
            else:
                vis_c_roi = visible_fn(T_c, ev_v, roi_v, rays_roi[v])
                ll = (
                    (float(np.log(p_roi[vis_c_roi]).sum()) if np.any(vis_c_roi) else 0.0)
                    + (float(np.log1p(-p_roi[~vis_c_roi]).sum()) if np.any(~vis_c_roi) else 0.0)
                ) / n_roi
                ed = float(edge_score(verts, T_c, ev_v))
            tot += w_v * (ll + float(edge_weight) * ed)
        return float(tot)

    def verify_nut_seated_with_wrist(self, part: str, mid: str, seat: str) -> tuple[bool, dict]:
        """Checkpoint 2: look into the pocket with the wrist camera, fit CAD fresh, and decide directly."""
        poses = self.scene_parts()
        if "fixture" not in poses:
            return False, {"failure": "fixture unobserved"}
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        seat_p = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is None:
            if part not in poses:
                return False, {"observed_directly": False, "failure": "part unobserved after release"}
            Tloc = np.linalg.inv(fpose) @ self.part_pose_world(poses[part][1])
            return bool(nut_seat_geometry_ok(mid, Tloc, seat)), {
                "observed_directly": True, "fresh_cad_fit": False, **nut_seat_geometry_diagnostics(mid, Tloc, seat),
            }

        view_ev = self.observe_bolt_axis_with_wrist(
            f"verify_{seat}", seat_p + np.array([0.0, 0.0, 0.015], dtype=np.float64), mid,
            elev_range=(math.radians(35.0), math.radians(55.0)), az_range=(0.0, 2.0 * math.pi),
        )
        if not view_ev.get("ok"):
            view_ev = self.observe_bolt_axis_with_wrist(f"verify_{seat}", seat_p, mid)
            if not view_ev.get("ok"):
                self._wait_for_observation_after(self._sim_time() + 1e-9)

        perc = getattr(provider, "perception", None)
        wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
        hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
        if perc is None or wframe is None or hmaps is None or mid not in perc.objects.cad:
            return False, {"observed_directly": False, "failure": "no wrist verification exposure"}
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        poses_v = self.scene_parts()
        fpose_v = fixture_pose_world(poses_v) if "fixture" in poses_v else fpose
        evs, arm_masks_full = self._verification_view_evidences(fpose_v, provider, perc, wframe, hmaps)

        verts, cad_meta = perc.objects.cad[mid]
        hole_d = float(cad_meta.get("hole", 0.0)) if isinstance(cad_meta, dict) else 0.0
        bore_r = 0.425 * hole_d if hole_d > 0.0 else 0.0
        seat_spec = FIXTURE_SEATS_LOCAL[seat]
        top_z, floor_z = float(seat_spec["top_z"]), float(seat_spec["floor_z"])
        z_mouth = top_z - 0.004
        z_rest = floor_z + 0.5 * float(PARTS[mid]["thickness"])
        rim_dz = max(0.008, top_z - floor_z)
        f_in = 0.5 * float(seat_spec["flats_m"])
        f_mouth = f_in + 0.004
        c_wall = max(0.0018, 0.5 * (float(seat_spec["flats_m"]) - float(PARTS[mid]["across_flats"])))
        N_HEX = np.array([[0.0, 1.0], [math.sqrt(3.0) / 2.0, 0.5], [-math.sqrt(3.0) / 2.0, 0.5]], dtype=np.float64)
        Rz90 = Rotation.from_euler("z", math.pi / 2.0).as_matrix()
        T_seated = fpose_v.copy()
        T_seated[:3, 3] = fpose_v[:3, :3] @ np.array([seat_spec["xy"][0], seat_spec["xy"][1], z_rest]) + fpose_v[:3, 3]
        T_seated[:3, :3] = fpose_v[:3, :3] @ Rz90

        # Physically non-penetrating static equilibria: empty, seated, rim-hung, and chamfer/wall-jammed tilts.
        cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
        for dyaw_deg in (-6.0, 0.0, 6.0):
            R_dy = Rotation.from_euler("z", math.radians(dyaw_deg)).as_matrix()
            for dx in (-0.003, -0.0015, 0.0, 0.0015, 0.003):
                for dy in (-0.003, -0.0015, 0.0, 0.0015, 0.003):
                    if math.hypot(dx, dy) > 0.0034:
                        continue
                    T_c = T_seated.copy()
                    T_c[:3, :3] = T_seated[:3, :3] @ R_dy
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, 0.0])
                    cands.append(("seated", T_c))
        for dz in (rim_dz, rim_dz + 0.004):
            for dx in (-0.012, -0.006, 0.0, 0.006, 0.012):
                for dy in (-0.012, -0.006, 0.0, 0.006, 0.012):
                    if math.hypot(dx, dy) < 0.004:
                        continue
                    T_c = T_seated.copy()
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, dz])
                    cands.append((f"high_{dz * 1000:.1f}", T_c))
        for dyaw_rim in (15.0, 30.0, 45.0):
            T_c = T_seated.copy()
            T_c[:3, :3] = T_seated[:3, :3] @ Rotation.from_euler("z", math.radians(dyaw_rim)).as_matrix()
            T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([0.0, 0.0, rim_dz])
            cands.append((f"rim_yaw_{dyaw_rim:.0f}", T_c))
        xy_shifts_jam = [(0.0, 0.0)] + [
            (s * c_wall * float(nx), s * c_wall * float(ny)) for nx, ny in N_HEX for s in (-1.0, 1.0)
        ]
        for tilt_deg in (22.0, 35.0, 65.0):
            for az_i in range(8):
                az = az_i * math.pi / 4.0
                R_t = (
                    Rotation.from_euler("Z", az).as_matrix()
                    @ Rotation.from_euler("X", math.radians(tilt_deg)).as_matrix()
                    @ Rotation.from_euler("Z", -az).as_matrix()
                )
                pts_base = verts @ (Rz90 @ R_t).T
                for sx, sy in (xy_shifts_jam if tilt_deg <= 28.0 else [(0.0, 0.0)]):
                    pts_loc = pts_base + np.array([sx, sy, 0.0], dtype=np.float64)
                    d_hex = np.max(np.abs(pts_loc[:, :2] @ N_HEX.T), axis=1)
                    req_z = floor_z - float(pts_loc[:, 2].min())
                    out_in = d_hex > f_in
                    if np.any(out_in):
                        frac = np.clip((d_hex[out_in] - f_in) / max(f_mouth - f_in, 1e-6), 0.0, 1.0)
                        wall_z = z_mouth + (top_z - z_mouth) * frac
                        req_z = max(req_z, float(np.max(wall_z - pts_loc[out_in, 2])))
                    dz_t = max(0.45 * rim_dz, req_z - z_rest)
                    T_c = T_seated.copy()
                    T_c[:3, :3] = T_seated[:3, :3] @ R_t
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([sx, sy, dz_t])
                    cands.append((f"tilt_{tilt_deg:.0f}", T_c))

        roi_poses = []
        for dz_r in (0.0, 0.0075, rim_dz):
            T_r = T_seated.copy()
            T_r[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([0.0, 0.0, dz_r])
            roi_poses.append(T_r)
        rois, rays_roi, visible_fn = self._build_verification_rois(
            verts, evs, arm_masks_full, roi_poses, bore_radius=bore_r,
        )

        ev_w = evs["wrist"]
        if rois["wrist"].any():
            vis_s_roi = visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"])
            p_in_seat = float(ev_w.part_probability[rois["wrist"]][vis_s_roi].mean()) if np.any(vis_s_roi) else 0.0
        else:
            p_in_seat = 0.0

        d_w = max(float(np.linalg.norm(ev_w.T[:3, 3] - T_seated[:3, 3])), 0.1)
        scale_w = float(ev_w.K[0, 0]) / d_w
        view_weights: dict[str, float] = {"wrist": 1.0}
        for v_s in ("left", "right"):
            if v_s in evs:
                d_s = max(float(np.linalg.norm(evs[v_s].T[:3, 3] - T_seated[:3, 3])), 0.1)
                view_weights[v_s] = min(1.0, (float(evs[v_s].K[0, 0]) / d_s) / scale_w)

        def _score_all() -> tuple[float, str, np.ndarray | None, float, float]:
            b_sc, b_tag, b_T = float("-inf"), "empty", None
            b_seated, b_other = float("-inf"), float("-inf")
            for tag, T_c in cands:
                tot = self._score_multiview_cad(
                    verts, T_c, evs, rois, rays_roi, visible_fn, side_weight=view_weights, edge_weight=0.15,
                )
                if tag == "seated":
                    if tot > b_seated:
                        b_seated = tot
                elif tot > b_other:
                    b_other = tot
                if tot > b_sc:
                    b_sc, b_tag, b_T = tot, tag, T_c
            return b_sc, b_tag, b_T, b_seated, b_other

        best_sc, best_tag, best_T, best_seated_sc, best_other_sc = _score_all()

        # Complementary oblique wrist view on non-empty disagreement (e.g. gripper shadow across the pocket).
        if (
            best_tag not in ("seated", "empty")
            and view_ev.get("ok")
            and "az_deg" in view_ev
            and not self.sim.done()
        ):
            az1 = math.radians(float(view_ev["az_deg"]))
            view_ev2 = self.observe_bolt_axis_with_wrist(
                f"verify_{seat}_alt", seat_p + np.array([0.0, 0.0, 0.015], dtype=np.float64), mid,
                elev_range=(math.radians(35.0), math.radians(55.0)),
                az_range=(az1 + 0.5 * math.pi, az1 + 1.5 * math.pi),
            )
            wframe2 = getattr(perc, "_last_wrist_frame", None)
            hmaps2 = getattr(perc, "_last_held_maps", None)
            if view_ev2.get("ok") and wframe2 is not None and hmaps2 is not None:
                evs2, arm_masks2 = self._verification_view_evidences(fpose_v, provider, perc, wframe2, hmaps2)
                if "wrist" in evs2:
                    evs["wrist2"] = evs2["wrist"]
                    if "wrist" in arm_masks2:
                        arm_masks_full["wrist2"] = arm_masks2["wrist"]
                    d_w2 = max(float(np.linalg.norm(evs["wrist2"].T[:3, 3] - T_seated[:3, 3])), 0.1)
                    view_weights["wrist2"] = min(1.0, (float(evs["wrist2"].K[0, 0]) / d_w2) / scale_w)
                    rois, rays_roi, visible_fn = self._build_verification_rois(
                        verts, evs, arm_masks_full, roi_poses, bore_radius=bore_r,
                    )
                    best_sc, best_tag, best_T, best_seated_sc, best_other_sc = _score_all()

        if best_T is None:
            return False, {
                "observed_directly": True, "fresh_cad_fit": True, "p_in_seat": round(p_in_seat, 3),
                "sc_seat": round(best_seated_sc, 3), "best_sc": round(best_sc, 3),
                "best_tag": best_tag, "seat_margin": round(best_seated_sc - best_other_sc, 3),
                "views_used": list(evs), "view_ok": bool(view_ev.get("ok")), "failure": "pocket_empty",
            }
        Tloc = np.linalg.inv(fpose_v) @ best_T
        diag = nut_seat_geometry_diagnostics(mid, Tloc, seat)
        seat_margin = float(best_seated_sc - best_other_sc)
        ok_seat = bool(best_tag == "seated" and nut_seat_geometry_ok(mid, Tloc, seat))
        return ok_seat, {
            "observed_directly": True, "fresh_cad_fit": True, "p_in_seat": round(p_in_seat, 3),
            "sc_seat": round(best_seated_sc, 3), "best_sc": round(best_sc, 3),
            "best_tag": best_tag, "seat_margin": round(seat_margin, 3),
            "views_used": list(evs), "view_ok": bool(view_ev.get("ok")), "best_T": best_T.copy(), **diag,
        }

    def tracked_part_pose_world(self, part: str) -> np.ndarray | None:
        """Propagate the verified fused part-in-tool attachment to the present tool pose."""
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return None
        rel = tr.get("rel")
        if isinstance(rel, np.ndarray) and rel.shape == (4, 4):
            return self.tool_pose_world() @ rel
        samples = [x for x in tr.get("samples", [])
                   if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x]
        if not samples:
            return None
        newest = max(samples, key=lambda x: float(x.get("exposure_time", float("-inf"))))
        return self.tool_pose_world() @ np.linalg.inv(newest["tool_pose"]) @ newest["part_pose"]

    @staticmethod
    def _pose_rotation_block(R: np.ndarray) -> np.ndarray:
        out = np.zeros((6, 6))
        out[:3, :3] = R
        out[3:, 3:] = R
        return out

    @classmethod
    def _covariance_world_to_tool(cls, covariance: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        """Small-error object-pose covariance expressed in the rigid tool/attachment frame."""
        A = cls._pose_rotation_block(np.asarray(tool_pose, dtype=np.float64)[:3, :3])
        return A.T @ np.asarray(covariance, dtype=np.float64) @ A

    @classmethod
    def _covariance_tool_to_world(cls, covariance: np.ndarray, tool_rotation: np.ndarray) -> np.ndarray:
        A = cls._pose_rotation_block(np.asarray(tool_rotation, dtype=np.float64))
        return A @ np.asarray(covariance, dtype=np.float64) @ A.T

    def update_grasp_covariance(self, part: str) -> np.ndarray | None:
        """Fuse repeated rigid-attachment exposures in the attachment frame.

        World-frame covariances from different wrist orientations must not be averaged directly:
        rotating one hand-frame uncertainty into many world directions creates artificial spread.
        The rigid quantity is the part-in-tool error, so both measurement covariance and empirical
        transform dispersion are fused in that frame. Symmetry aliases are quotient errors, not motion.
        """
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is None:
            return None
        samples = [x for x in tr.get("samples", [])
                   if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
                   and "measurement_covariance" in x]
        if not samples:
            return None
        measurement_covs = []
        rel_samples = []
        for x in samples:
            cov = np.asarray(x["measurement_covariance"], dtype=np.float64)
            tool = np.asarray(x["tool_pose"], dtype=np.float64)
            if cov.shape != (6, 6) or tool.shape != (4, 4):
                continue
            measurement_covs.append(self._covariance_world_to_tool(cov, tool))
            rel_samples.append(np.linalg.inv(tool) @ np.asarray(x["part_pose"], dtype=np.float64))
        if not measurement_covs:
            return None
        cov = sum(measurement_covs) / len(measurement_covs)
        n = max(1, len(measurement_covs))
        fused_cov = cov / n
        all_ood_ori = all(bool(x.get("ood_held_nut_ori")) for x in samples)
        if all_ood_ori:
            # Orientation was held at the single pre-closure tabletop-manifold estimate rather
            # than independently refined across exposures: do not shrink its variance by 1/n,
            # and propagate the resting-manifold projection residual as angular uncertainty.
            fused_cov[3:6, 3:6] = cov[3:6, 3:6]
            fused_cov[:3, 3:6] = cov[:3, 3:6] / math.sqrt(float(n))
            fused_cov[3:6, :3] = cov[3:6, :3] / math.sqrt(float(n))
            ori_res = float(tr.get("pre_closure_ori_residual_rad", 0.0))
            if ori_res > 0.0:
                fused_cov[3:6, 3:6] = fused_cov[3:6, 3:6] + (ori_res ** 2) * np.eye(3)
        if len(rel_samples) > 1:
            parts = getattr(self, "scene_parts", lambda: {})()
            mid = parts.get(part, ("nut", None, None))[0] if isinstance(parts, dict) else "nut"
            reference = np.eye(4)
            reference[:3, 3] = np.median([x[:3, 3] for x in rel_samples], axis=0)
            medoid = symmetry_medoid_rotation([x[:3, :3] for x in rel_samples], mid)
            reference[:3, :3] = medoid if medoid is not None else rel_samples[-1][:3, :3]
            errors = [quotient_part_error(x, reference, mid) for x in rel_samples]
            deviations = np.column_stack([
                np.array([x[:3, 3] - reference[:3, 3] for x in rel_samples], dtype=np.float64),
                np.array([e[1] for e in errors], dtype=np.float64)])
            empirical = np.cov(deviations.T)
            # Dispersion across repeated measurements estimates noise in each measurement. The
            # fused attachment uses their robust centre, so its standard error scales down with
            # the number of independent exposures rather than retaining one sample's full spread.
            fused_cov = fused_cov + 0.5 * (empirical + empirical.T) / len(rel_samples)
        fused_cov = fused_cov + 1e-12 * np.eye(6)
        vals, vecs = np.linalg.eigh(0.5 * (fused_cov + fused_cov.T))
        fused_cov = (vecs * np.maximum(vals, 0.0)) @ vecs.T
        tr["attachment_covariance"] = fused_cov.tolist()
        tr["world_covariance_sample_count"] = len(measurement_covs)
        return fused_cov

    def verify_grasp_co_motion(self, part: str) -> bool:
        """Verify support separation plus rigid part/tool co-motion over the checked lift."""
        tr = self.grasp_tracking.get(part)
        samples = list(tr["samples"]) if tr is not None else []
        if tr is None or not samples:
            self.grasp_evidence[part] = {"verified": False, "sample_count": len(samples)}
            return False
        parts = self.scene_parts()
        if part not in parts:
            self.grasp_evidence[part] = {"verified": False, "sample_count": len(samples),
                                         "failure": "part unobserved"}
            return False
        _mid, _T, scene_cov = parts[part]
        measurement_covs = [np.asarray(x["measurement_covariance"], dtype=np.float64)
                            for x in samples
                            if isinstance(x, dict) and "measurement_covariance" in x
                            and np.asarray(x["measurement_covariance"]).shape == (6, 6)]
        cov = (sum(measurement_covs) / len(measurement_covs)) if measurement_covs else scene_cov
        pos_tol = max(0.010, grasp_pose_slack_m(cov))
        # Orientation covariance in the current perception stand-in is large; translation co-motion
        # over a 150 mm lift is therefore the decisive measurement, with rotation as a loose check.
        rot_cov = float(max(np.diag(np.asarray(cov, dtype=np.float64))[3:], default=0.0)) if np.asarray(cov).shape == (6, 6) else 0.0
        rot_tol = max(0.50, 3.0 * math.sqrt(max(rot_cov, 0.0)) / math.sqrt(max(len(samples), 1)))
        if isinstance(samples[0], dict):
            fused_translation = np.median([x["translation"] for x in samples], axis=0)
            fused_rotvec = np.median([x["rotvec"] for x in samples], axis=0)
            mean_rerr = float(np.linalg.norm(fused_rotvec))
            mean_terr = float(np.linalg.norm(fused_translation))
            translation_errors = [float(x["terr"]) for x in samples]
            rotation_errors = [float(x["rerr"]) for x in samples]
            # The pre-closure transform is only the initial attachment measurement. During-lift
            # co-motion exposures provide independent part-in-tool transforms; their median corrects
            # millimetre-scale static-pose bias before precision insertion. Rotation is fused by a
            # symmetry-aware medoid without treating hex/flip aliases as motion. Verification still
            # compares those exposures with the pre-closure attachment: a constant transform offset
            # can be a false held hypothesis, so transform self-consistency alone is not evidence.
            rel_samples = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in samples
                           if "tool_pose" in x and "part_pose" in x and not x.get("ood_held_nut_ori")]
            if rel_samples and "rel" in tr:
                tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rel_samples], axis=0)
                rel_rotations = [x[:3, :3] for x in rel_samples]
                fused_rotation = symmetry_medoid_rotation(rel_rotations, _mid)
                if fused_rotation is not None:
                    tr["rel"][:3, :3] = fused_rotation
                    distances = [quotient_rotation_distance(fused_rotation, R, _mid) for R in rel_rotations]
                    tr["rel_rotation_spread"] = float(max(distances, default=0.0))
                rel_translation_array = np.array([x[:3, 3] for x in rel_samples])
                tr["rel_translation_spread"] = np.cov(rel_translation_array.T).tolist()
                tr["rel_translation_sample_count"] = len(rel_samples)
            self.update_grasp_covariance(part)
        else:
            mean_terr = float(np.median([x[0] for x in samples]))
            mean_rerr = float(np.median([x[1] for x in samples]))
            translation_errors = [float(x[0]) for x in samples]
            rotation_errors = [float(x[1]) for x in samples]
        if cov is None or not np.asarray(cov).size:
            measurement_margin = POSE_MARGIN_M
        else:
            c = np.asarray(cov, dtype=np.float64)
            measurement_margin = 3.0 * math.sqrt(max(float(c[0, 0]), float(c[1, 1]), 0.0))
        pos_tol = max(0.010, PINCH_POSE_ALLOWANCE_M
                      + 1.25 * measurement_margin / math.sqrt(len(samples)))
        final_good = mean_terr <= pos_tol and mean_rerr <= rot_tol
        # Unified off-centre contact-pivot co-motion check: when the gripped CAD contact region
        # is offset from the part's body origin (e.g. a leaning bolt pivoting around its gripped
        # hex head on lift), verify that the gripped contact centroid stays rigidly inside the
        # compiled pad envelope and consistent across suspended samples.
        if not final_good and isinstance(samples[0], dict) and "rel" in tr and _mid in PARTS:
            rel_samples_c = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in samples
                             if "tool_pose" in x and "part_pose" in x]
            if rel_samples_c:
                pts_loc = part_hull_points(_mid)
                pad_half_z = float(np.max(np.abs(pad_box_collision_data()["vertices"][:, 2])))
                rel_ref = np.asarray(tr["rel"], dtype=np.float64)
                pts_ref = pts_loc @ rel_ref[:3, :3].T + rel_ref[:3, 3]
                # Continuous pad-proximity weighting finds the gripped CAD region even for wide
                # hex heads (e.g. M30 bolt) whose corner vertices lie past +/-PAD_HALF_WIDTH_Y,
                # while keeping symmetric centred parts (nuts/washers) at contact_local ~ 0.
                d2_pinch = np.sum(pts_ref ** 2, axis=1)
                w_pad = np.exp(-0.5 * d2_pinch / max(pad_half_z ** 2, 1e-6))
                w_sum = float(np.sum(w_pad))
                contact_local = (np.sum(pts_loc * w_pad[:, None], axis=0) / w_sum
                                 if w_sum > 1e-12 else np.zeros(3, dtype=np.float64))
                if float(np.linalg.norm(contact_local)) > PAD_HALF_WIDTH_Y:
                    contact_pts_tool = np.array([r_s[:3, :3] @ contact_local + r_s[:3, 3] for r_s in rel_samples_c])
                    contact_med = np.median(contact_pts_tool, axis=0)
                    contact_spread = float(np.max(np.linalg.norm(contact_pts_tool - contact_med, axis=1)))
                    if float(np.linalg.norm(contact_med)) <= pad_half_z and contact_spread <= pos_tol:
                        final_good = True
        separated = self.support_separation_m(part) > grasp_pose_slack_m(cov)
        # Aperture is independent proprioceptive evidence. A wrist false positive can co-move with
        # an empty hand, but a fully closed empty gripper cannot contain the measured part width.
        aperture_consistent = True
        measured_gap = None
        aperture_width = None
        aperture_slack = None
        sim = getattr(self, "sim", None)
        if sim is not None and hasattr(sim, "gripper") and isinstance(tr.get("rel"), np.ndarray):
            aperture_width = pad_contact_part_width(_mid, tr["rel"])
            measured_gap = gap_for_g2f_cmd(float(sim.gripper()))
            attachment_cov = tr.get("attachment_covariance")
            aperture_cov = (np.asarray(attachment_cov, dtype=np.float64)
                            if attachment_cov is not None and np.asarray(attachment_cov).shape == (6, 6)
                            else cov)
            aperture_slack = aperture_slack_m(aperture_cov)
            if tr.get("close_cmd") is not None:
                from brain.perception.tracker_model import stall_gap_llr  # noqa: PLC0415
                llr_sg, _ = stall_gap_llr(float(sim.gripper()), float(tr["close_cmd"]), aperture_width, aperture_width)
                aperture_consistent = bool(llr_sg > -2.0 and measured_gap <= aperture_width + aperture_slack)
            else:
                aperture_consistent = (aperture_width - GRASP_CONTACT_COMPRESSION_M - aperture_slack
                                       <= measured_gap <= aperture_width + aperture_slack)
        ok = separated and final_good and aperture_consistent
        self.grasp_evidence[part] = {"verified": bool(ok), "rel": tr["rel"].copy(),
                                     "support_separation": self.support_separation_m(part),
                                     "co_motion_fraction": (1.0 if final_good else 0.0),
                                     "aperture_consistent": aperture_consistent,
                                     "measured_aperture_gap": measured_gap,
                                     "aperture_part_width": aperture_width,
                                     "aperture_slack": aperture_slack,
                                     "sample_count": len(samples),
                                     "max_translation_error": max(translation_errors, default=float("inf")),
                                     "max_rotation_error": max(rotation_errors, default=float("inf")),
                                     "fused_translation_error": mean_terr,
                                     "fused_rotation_error": mean_rerr,
                                     "rel_translation_spread": tr.get("rel_translation_spread"),
                                     "rel_translation_sample_count": tr.get("rel_translation_sample_count", 0),
                                     "last_translation_error": translation_errors[-1] if translation_errors else float("inf"),
                                     "last_rotation_error": rotation_errors[-1] if rotation_errors else float("inf"),
                                     "position_tolerance": pos_tol, "rotation_tolerance": rot_tol}
        tr["active"] = False
        return bool(ok)

    def validate_grasp_attachment(self, part: str) -> bool:
        """Re-test the measured part-in-tool transform; clear belief when attachment is lost."""
        ev = self.grasp_evidence.get(part)
        poses = self.scene_parts()
        if part not in poses:
            self.grasp_evidence.pop(part, None)
            return False
        if not ev or not ev.get("verified"):
            return False
        if getattr(self, "sim", None) is None:
            Tpart = self.part_pose_world(poses[part][1])
            pred = self.tool_pose_world() @ ev["rel"]
            mid, _T, cov = poses[part]
        else:
            scene, Ttool = self.observed_scene_and_tool_pose()
            scene_parts = object_poses(scene)
            if part not in scene_parts:
                ev["verified"] = False
                return False
            mid, _Tpart_scene, cov = scene_parts[part]
            pred = Ttool @ ev["rel"]
            measured = self._posterior_part_measurement(scene, part, mid, prediction=pred,
                                                        prefer_hand=True)
            if measured is None:
                ev["verified"] = False
                return False
            Tpart, cov, _mode = measured
        terr, _rotvec, rerr = quotient_part_error(Tpart, pred, mid)
        ok = terr <= max(0.012, grasp_pose_slack_m(cov)) and rerr <= 0.55
        if not ok:
            ev["verified"] = False
        return bool(ok)

    def move_pinch(self, p_world, R_tool, gripper: float,
                   pos_tol: float = 0.0015, ori_tol: float = 0.04,
                   max_lin: float = 0.22, max_ang: float = 2.0,
                   collision_context: dict | None = None) -> MoveResult:
        """Servo the pinch point with a contractive pose-error field, rate-limited per control period."""
        Ttgt = self.tcp_target_for_pinch(p_world, R_tool)
        # Progress-based completion: compare measured error reduction with the contraction the
        # field commanded over a sliding window. There is no extrapolated wall/simulated-clock
        # deadline.
        # The window is the time the field needs to command one resolvable progress increment.
        # Two consecutive bad windows are required (hysteresis), so a single noisy or transitioning
        # measurement does not fail a still-progressing motion. The window is anchored to its start,
        # not to whichever control tick happens to cross one second.
        noise_norm = (COMMANDED_PROGRESS_RESOLUTION_M / max(max_lin, 1e-9)
                      + COMMANDED_PROGRESS_RESOLUTION_RAD / max(max_ang, 1e-9))
        # In the normalized error coordinates one dimension can contract at most at unit rate
        # (error/rate-limit). The window is therefore the time needed to command one measurement-
        # resolvable normalised increment in the slowest single-dimensional case.
        progress_window_s = max(2.0 * self.sim.PERIOD, noise_norm)
        window_start = None
        window_err0 = 0.0
        window_expected = 0.0
        stall_votes = 0
        joint_fallback = False
        q_goal = None
        try:
            from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

            q_now = self.sim.q()
            branches = [q for q in ur_ik.ik_tcp_all(Ttgt) if robot_limits_ok(q)]
            if branches and collision_context is not None:
                if collision_context.get("fixture_pose") is not None:
                    free_branches = [q for q in branches
                                     if mujoco_fixture_robot_penetration(
                                         q, collision_context["fixture_pose"],
                                         collision_context["gripper_opening"],
                                         table_plane=collision_context["table_plane"],
                                         pad_table_compliance_m=float(collision_context.get("pad_table_compliance_m", 0.0)))[0] == 0.0]
                    if free_branches:
                        branches = free_branches
                q_goal = ur_ik.nearest_branch(branches, q_now)[0]
        except Exception:
            q_goal = None
        prev_p = self.pinch_pos_world() if collision_context is not None else None
        prev_R = self.current_tool_rotation() if collision_context is not None else None
        prev_gap = gap_for_g2f_cmd(float(self.sim.gripper())) if collision_context is not None else None
        last = MoveResult(False, 1e9, 1e9, "progress stall")
        while not self.out_of_time():
            qcur = self.sim.q()
            Tcur = ur_ik.fk_tcp(qcur)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            err_scalar = pe / max(max_lin, 1e-9) + oe / max(max_ang, 1e-9)
            now = self.sim.time()
            if window_start is None:
                window_start, window_err0, window_expected = now, err_scalar, 0.0
            last = MoveResult(False, pe, oe, "progress stall")
            if pe <= pos_tol and oe <= ori_tol:
                return MoveResult(True, pe, oe)
            e = self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang)
            commanded = (float(np.linalg.norm(e[:3])) / max(max_lin, 1e-9)
                         + float(np.linalg.norm(e[3:])) / max(max_ang, 1e-9))
            window_expected += commanded
            if now - window_start >= progress_window_s - 1e-9:
                actual = window_err0 - err_scalar
                near_tolerance = (pe <= pos_tol + COMMANDED_PROGRESS_RESOLUTION_M
                                  and oe <= ori_tol + COMMANDED_PROGRESS_RESOLUTION_RAD)
                stall = (window_expected > noise_norm and actual < noise_norm)
                stall_votes = stall_votes + 1 if stall else 0
                req_votes = 4 if near_tolerance else 2
                if stall_votes >= req_votes:
                    if q_goal is not None and not joint_fallback:
                        joint_fallback = True
                        stall_votes = 0
                    else:
                        return MoveResult(False, pe, oe, "progress stall")
                window_start, window_err0, window_expected = now, err_scalar, 0.0
            J = ur_ik.jacobian_tcp(qcur)
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(6), e)
            if joint_fallback and q_goal is not None:
                qerr = np.asarray(q_goal, dtype=np.float64) - qcur
                qmax = float(np.abs(qerr).max()) if len(qerr) else 0.0
                if qmax > 1e-12:
                    task_step = float(np.abs(dq).max())
                    step_scale = min(qmax, max(task_step, 0.25 * self.sim.CLAMP))
                    dq = qerr * (step_scale / qmax)
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            qnext = qcur + step
            if collision_context is not None:
                # Gate the candidate joint motion before sending it. The gripper aperture is the
                # commanded aperture for this candidate; opening can only lag smaller, never larger.
                # Restart every segment at measured joints/aperture. The previous command is not
                # state: joint servo lag and gripper contact can leave it millimetres from truth.
                cur_p = self.pinch_pos_for_q(qcur)
                cur_R = self.tool_rotation_for_q(qcur)
                cur_gap = gap_for_g2f_cmd(float(self.sim.gripper()))
                cand_p = self.pinch_pos_for_q(qnext)
                cand_R = self.tool_rotation_for_q(qnext)
                cand_gap = gap_for_g2f_cmd(float(gripper))
                clearance, witness = swept_fixture_clearance(
                    cur_p, cur_R, cand_p, cand_R,
                    collision_context["fixture_xy"], collision_context["fixture_yaw"],
                    cur_gap, collision_context.get("part_class"),
                    part_rel=collision_context.get("part_rel"), gap1_m=cand_gap,
                    fixture_pose=collision_context.get("fixture_pose"),
                    table_plane=collision_context["table_plane"],
                    pad_table_compliance_m=float(collision_context.get("pad_table_compliance_m", 0.0)))
                if clearance < collision_context.get("margin", -0.0002):
                    self.events.append({"primitive": "swept_clearance", "failure": "candidate joint path intersects fixture or table",
                                        "clearance": clearance, "witness": witness})
                    return MoveResult(False, pe, oe, "candidate path collision")
            self.sim._send(qnext - self.sim.target(), gripper)
            if collision_context is not None and collision_context.get("part_name") is not None:
                self.update_grasp_tracking(collision_context["part_name"])
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def current_tool_rotation(self) -> np.ndarray:
        """Current tool-mount rotation inferred from the TCP rotation convention used by tcp_target_for_pinch."""
        return ur_ik.fk_tcp(self.sim.q())[:3, :3] @ rz(math.pi / 2.0)

    def move_pinch_checked(self, p_world, R_tool, gripper: float,
                           pos_tol: float = 0.0015, ori_tol: float = 0.04,
                           max_lin: float = 0.22, max_ang: float = 2.0,
                           part_class: str | None = None, sweep_margin: float = -0.0002,
                           part_name: str | None = None,
                           uncertainty_cov: np.ndarray | None = None,
                           fresh_observation: bool = False,
                           pad_table_compliance_m: float = 0.0) -> MoveResult:
        """move_pinch gated by the chance-constrained swept collision predicate."""
        if fresh_observation:
            # Contact-critical execution uses the same predicate on a newly exposed posterior,
            # not on whichever asynchronous measurement happened to be newest.
            self._wait_for_observation_after(self._sim_time())
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        p0 = self.pinch_pos_world()
        R0 = self.current_tool_rotation()
        gap = gap_for_g2f_cmd(float(gripper))
        part_rel = None
        if part_name is not None:
            # During transport the object is defined by the measured part-in-tool grasp transform.
            # The camera object hypothesis can disappear under occlusion even when that measurement
            # remains valid, so do not reconstruct carriage from object presence in the scene.
            measured = getattr(self, "grasp_tracking", {}).get(part_name, {}).get("rel")
            if measured is None:
                measured = getattr(self, "grasp_evidence", {}).get(part_name, {}).get("rel")
            if measured is not None:
                measured = np.asarray(measured, dtype=np.float64)
                part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
            elif part_name in poses:
                Tpart = poses[part_name][1]
                Rpart = Tpart[:3, :3]
                part_centre = self._world_pos(Tpart)
                part_rel = (R0.T @ Rpart, R0.T @ (part_centre - p0))
        if part_class is not None and part_rel is None:
            self.events.append({"primitive": "swept_clearance",
                                "failure": "carried part transform unobserved",
                                "part": part_name})
            return MoveResult(False, float("inf"), float("inf"), "carried part transform unobserved")
        if uncertainty_cov is None:
            uncertainty_cov = (self.relative_fixture_covariance(part_name, poses)
                               if part_name is not None and part_name in poses
                               else poses.get("fixture", (None, None, None))[2])
        chance = chance_swept_fixture_clearance(p0, R0, np.asarray(p_world, dtype=np.float64), R_tool,
                                                fx, fyaw, gap, part_class, part_rel=part_rel,
                                                covariance=uncertainty_cov,
                                                fixture_pose=fpose, table_plane=tplane,
                                                pad_table_compliance_m=pad_table_compliance_m)
        if not chance["feasible"]:
            clearance, witness = swept_fixture_clearance(p0, R0, np.asarray(p_world, dtype=np.float64), R_tool,
                                                         fx, fyaw, gap, part_class, part_rel=part_rel,
                                                         fixture_pose=fpose, table_plane=tplane,
                                                         pad_table_compliance_m=pad_table_compliance_m)
            self.events.append({"primitive": "swept_clearance",
                                "failure": "swept-path collision chance exceeds tolerance",
                                "collision_probability": chance["probability"],
                                "chance_eps": chance["eps"], "clearance": clearance,
                                "witness": witness, "target": np.asarray(p_world).tolist()})
            return MoveResult(False, float("inf"), float("inf"), "swept collision chance violation")
        collision_context = {"fixture_xy": fx, "fixture_yaw": fyaw, "part_class": part_class,
                             "part_rel": part_rel, "margin": sweep_margin, "part_name": part_name,
                             "fixture_pose": fpose, "table_plane": tplane,
                             "gripper_opening": float(gripper),
                             "pad_table_compliance_m": float(pad_table_compliance_m)}
        return self.move_pinch(p_world, R_tool, gripper, pos_tol, ori_tol, max_lin, max_ang,
                               collision_context=collision_context)

    def _joint_path_chance_clearance(self, q0: np.ndarray, q1: np.ndarray, gripper: float,
                                     fx: np.ndarray, fyaw: float,
                                     part_class: str | None = None,
                                     part_rel: tuple[np.ndarray, np.ndarray] | None = None,
                                     covariance: np.ndarray | None = None,
                                     fixture_pose: np.ndarray | None = None,
                                     *,
                                     table_plane: tuple[np.ndarray, float],
                                     n_segments: int = 8,
                                     pad_table_compliance_m: float = 0.0) -> dict:
        """Check robot limits and chance-constrained swept clearance along a straight joint segment."""
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        tplane_valid = _require_table_plane(table_plane)
        q0 = np.asarray(q0, dtype=np.float64)
        q1 = np.asarray(q1, dtype=np.float64)
        n_seg = max(1, int(n_segments))
        gap = gap_for_g2f_cmd(float(gripper))
        waypoints = [q0 + (i / n_seg) * (q1 - q0) for i in range(n_seg + 1)]
        for q_wp in waypoints[1:]:
            if not robot_limits_ok(q_wp):
                return {"feasible": False, "reason": "robot_limits", "clearance": float("-inf"),
                        "probability": 1.0, "eps": CHANCE_COLLISION_EPS}
        if fixture_pose is not None:
            pen, _ = mujoco_fixture_robot_penetration(
                q1, fixture_pose, float(gripper), table_plane=tplane_valid,
                pad_table_compliance_m=pad_table_compliance_m)
            if pen < 0.0:
                return {"feasible": False, "reason": "endpoint_penetration", "clearance": float(pen),
                        "probability": 1.0, "eps": CHANCE_COLLISION_EPS}
        min_clearance = float("inf")
        max_prob = 0.0
        for i in range(n_seg):
            p_a = self.pinch_pos_for_q(waypoints[i])
            R_a = self.tool_rotation_for_q(waypoints[i])
            p_b = self.pinch_pos_for_q(waypoints[i + 1])
            R_b = self.tool_rotation_for_q(waypoints[i + 1])
            ch = chance_swept_fixture_clearance(
                p_a, R_a, p_b, R_b, fx, fyaw, gap, part_class,
                part_rel=part_rel, covariance=covariance,
                fixture_pose=fixture_pose, table_plane=tplane_valid,
                pad_table_compliance_m=pad_table_compliance_m)
            min_clearance = min(min_clearance, float(ch["clearance"]))
            max_prob = max(max_prob, float(ch["probability"]))
            if not ch["feasible"]:
                return {"feasible": False, "reason": "swept_chance", "clearance": min_clearance,
                        "probability": max_prob, "eps": float(ch["eps"])}
        return {"feasible": True, "reason": "ok", "clearance": min_clearance,
                "probability": max_prob, "eps": CHANCE_COLLISION_EPS}

    def move_to_q_checked(self, q_goal, gripper: float,
                          q_tol: float = 0.012,
                          part_class: str | None = None,
                          sweep_margin: float = -0.0002,
                          part_name: str | None = None,
                          uncertainty_cov: np.ndarray | None = None,
                          n_segments: int = 8,
                          pos_tol: float | None = None,
                          ori_tol: float | None = None) -> MoveResult:
        """Execute a chance-checked joint-space motion without Cartesian wrist singularities."""
        q_goal = np.asarray(q_goal, dtype=np.float64)
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        p0 = self.pinch_pos_world()
        R0 = self.current_tool_rotation()
        part_rel = None
        if part_name is not None:
            measured = getattr(self, "grasp_tracking", {}).get(part_name, {}).get("rel")
            if measured is None:
                measured = getattr(self, "grasp_evidence", {}).get(part_name, {}).get("rel")
            if measured is not None:
                measured = np.asarray(measured, dtype=np.float64)
                part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
            elif part_name in poses:
                Tpart = poses[part_name][1]
                Rpart = Tpart[:3, :3]
                part_centre = self._world_pos(Tpart)
                part_rel = (R0.T @ Rpart, R0.T @ (part_centre - p0))
        if part_class is not None and part_rel is None:
            self.events.append({"primitive": "swept_clearance",
                                "failure": "carried part transform unobserved",
                                "part": part_name})
            return MoveResult(False, float("inf"), float("inf"), "carried part transform unobserved")
        if uncertainty_cov is None:
            uncertainty_cov = (self.relative_fixture_covariance(part_name, poses)
                               if part_name is not None and part_name in poses
                               else poses.get("fixture", (None, None, None))[2])
        q_start = self.sim.q()
        path_check = self._joint_path_chance_clearance(
            q_start, q_goal, gripper, fx, fyaw, part_class=part_class, part_rel=part_rel,
            covariance=uncertainty_cov, fixture_pose=fpose, table_plane=tplane, n_segments=n_segments)
        if not path_check["feasible"]:
            self.events.append({"primitive": "swept_clearance",
                                "failure": f"joint path check failed: {path_check['reason']}",
                                "collision_probability": path_check["probability"],
                                "chance_eps": path_check["eps"],
                                "clearance": path_check["clearance"]})
            return MoveResult(False, float("inf"), float("inf"), f"joint path {path_check['reason']}")
        if fpose is not None:
            for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0):
                q_wp = q_start + s_wp * (q_goal - q_start)
                pen_wp, cts_wp = mujoco_fixture_robot_penetration(
                    q_wp, fpose, gripper, table_plane=tplane, check_self=True)
                if pen_wp < 0.0:
                    self.events.append({"primitive": "swept_clearance",
                                        "failure": "joint path robot/self penetration",
                                        "clearance": float(pen_wp), "contacts": cts_wp[:2]})
                    return MoveResult(False, float("inf"), float("inf"), "joint path robot/self penetration")
        Ttgt = ur_ik.fk_tcp(q_goal)
        progress_window_s = max(4.0 * self.sim.PERIOD, 0.20)
        window_start = None
        window_qerr0 = 0.0
        stall_votes = 0
        q_trim = np.zeros_like(q_goal)
        last = MoveResult(False, 1e9, 1e9, "progress stall")
        while not self.out_of_time():
            qcur = self.sim.q()
            Tcur = ur_ik.fk_tcp(qcur)
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            qerr = q_goal - qcur
            qnorm = float(np.linalg.norm(qerr))
            qmax = float(np.abs(qerr).max())
            last = MoveResult(False, pe, oe, "progress stall")
            if qmax <= q_tol or (pos_tol is not None and ori_tol is not None and pe <= pos_tol and oe <= ori_tol):
                return MoveResult(True, pe, oe)
            now = self.sim.time()
            if window_start is None:
                window_start, window_qerr0 = now, qnorm
            elif now - window_start >= progress_window_s - 1e-9:
                if (window_qerr0 - qnorm) < 0.002 and qmax > q_tol + 0.005:
                    stall_votes += 1
                    if stall_votes >= 2:
                        return MoveResult(False, pe, oe, "progress stall")
                else:
                    stall_votes = 0
                window_start, window_qerr0 = now, qnorm
            if qmax <= 0.08:
                q_trim = np.clip(q_trim + 0.15 * qerr, -0.05, 0.05)
            q_eff_err = (q_goal + q_trim) - qcur
            q_eff_max = float(np.abs(q_eff_err).max())
            max_jstep = min(0.035, 0.5 * float(self.sim.CLAMP))
            dq_cmd = q_eff_err * (max_jstep / q_eff_max) if q_eff_max > max_jstep else q_eff_err
            step = self.sim._admissible_step(dq_cmd)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            qnext = qcur + step
            cur_p = self.pinch_pos_for_q(qcur)
            cur_R = self.tool_rotation_for_q(qcur)
            cur_gap = gap_for_g2f_cmd(float(self.sim.gripper()))
            cand_p = self.pinch_pos_for_q(qnext)
            cand_R = self.tool_rotation_for_q(qnext)
            cand_gap = gap_for_g2f_cmd(float(gripper))
            clearance, witness = swept_fixture_clearance(
                cur_p, cur_R, cand_p, cand_R, fx, fyaw, cur_gap, part_class,
                part_rel=part_rel, gap1_m=cand_gap, fixture_pose=fpose, table_plane=tplane)
            if clearance < sweep_margin:
                self.events.append({"primitive": "swept_clearance",
                                    "failure": "candidate joint path intersects fixture or table",
                                    "clearance": clearance, "witness": witness})
                return MoveResult(False, pe, oe, "candidate path collision")
            self.sim._send(qnext - self.sim.target(), gripper)
            if part_name is not None:
                self.update_grasp_tracking(part_name)
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def hold_gripper(self, g: float, seconds: float, until=None) -> None:
        if until is None:
            self.sim.hold(g, seconds)
        else:
            self.sim.hold(g, seconds, until=until)

    def open_gripper_for_regrasp(self, *, retreat_clear: bool = True) -> bool:
        """Open jaws wide, wait one gravity free-fall settle interval, retreat clear of table occlusion, then observe."""
        self.hold_gripper(1.0, 1.2, until=lambda: float(self.sim.gripper()) >= 0.8)
        opened = float(self.sim.gripper()) >= 0.8
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if opened:
            # Physics free-fall + bounce settle duration from current pinch height above estimated table.
            drop_h = 0.20
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "q"):
                p_now = self.pinch_pos_world()
                drop_h = max(0.0, float(p_now[2]) - float(self.table_z_at(p_now[:2])))
            t_settle = max(0.45, 2.5 * math.sqrt(2.0 * drop_h / 9.81))
            self.hold_gripper(1.0, t_settle)
            if retreat_clear and provider is not None and hasattr(self.sim, "q") and drop_h < 0.14:
                p_now = self.pinch_pos_world()
                p_ret = np.array([float(p_now[0]), float(p_now[1]), float(self.table_z_at(p_now[:2])) + 0.16], dtype=np.float64)
                self.move_pinch_checked(p_ret, self.current_tool_rotation(), 1.0, 0.012, 0.12, 0.22)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        settled_at = self._sim_time()
        fresh = self._wait_for_observation_after(settled_at + 1e-9)
        return bool(opened and fresh)

    def scene_parts(self) -> dict:
        return object_poses(self.sim.scene())

    def scene_parts_with_existence(self) -> tuple[dict, dict]:
        scene = self.sim.scene()
        existence = {o.id: float(getattr(o, "existence_probability", 1.0)) for o in scene.objects}
        return object_poses(scene), existence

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

    def yaw_total_cost(self, center: np.ndarray, yaw: float, fixture_xy: np.ndarray, fyaw: float,
                       clearance_value: float | None = None) -> tuple[float, float, float]:
        """Expected cost: rotation time plus clearance risk; lexicographically risk first, then time.

        Clearance risk decays to zero at 50 mm. Inside the feasible set a 1-2 mm clearance difference
        is therefore not allowed to beat a multi-radian reorientation.
        """
        R = R_down_with_yaw(yaw)
        clearance = (tool_clearance(center[:2], yaw, fixture_xy, fyaw)
                     if clearance_value is None else float(clearance_value))
        rotation_time = self.rotation_error_to(R, center + np.array([0.0, 0.0, 0.15])) / ROTATION_RATE_RAD_S
        # Chance feasibility is a hard constraint imposed by the caller. Inside that feasible set
        # expected cost is motion time; clearance is reported for diagnostics/tie inspection only.
        return rotation_time, rotation_time, clearance

    @staticmethod
    def _detail_part_covariance_1sigma(cov: np.ndarray | None, part_class: str | None,
                                       *, n_views: int = 2, held: bool = False,
                                       shared: np.ndarray | None = None) -> np.ndarray | None:
        """Convert a tail-calibrated part covariance to true 1-sigma Gaussian covariance."""
        if cov is None:
            return None
        C = np.asarray(cov, dtype=np.float64)
        if C.shape != (6, 6) or not np.any(C):
            return C
        kind = PARTS.get(part_class or "", {}).get("kind", "all")
        try:
            from brain.perception import pose_distribution  # noqa: PLC0415
            return pose_distribution.gaussian_covariance(
                C, kind, n_views=n_views, held=held, shared=shared
            )
        except Exception:
            return C

    def relative_fixture_covariance(self, part: str, poses: dict,
                                    *, de_tail: bool = False,
                                    part_class: str | None = None,
                                    fixture_cov_override: np.ndarray | None = None) -> np.ndarray | None:
        """Joint object-minus-fixture covariance, including camera-published cross-covariance.

        When `de_tail=False` (default, for collision chance constraints), retains the full
        collision-tail-calibrated part covariance. When `de_tail=True` (for calibrated event
        probability integrals like `P(InSeat)`), removes the fitted conformal collision-tail
        multiplier from the part covariance block via `measurement.json`.
        """
        entry = poses.get(part, (None, None, None))
        obs_mid = entry[0]
        cov = entry[2]
        evidence = getattr(self, "grasp_evidence", {}).get(part, {})
        tr = getattr(self, "grasp_tracking", {}).get(part, {})
        is_oracle_zero = (cov is not None and np.asarray(cov).size > 0 and not np.any(cov))
        held_used = False
        if (evidence.get("verified") and tr.get("attachment_covariance") is not None
                and not is_oracle_zero):
            cov = self._covariance_tool_to_world(np.asarray(tr["attachment_covariance"], dtype=np.float64),
                                                 self.current_tool_rotation())
            held_used = True
        if de_tail and cov is not None and not is_oracle_zero:
            cls_for_tail = part_class if (part_class in PARTS) else obs_mid
            cov = self._detail_part_covariance_1sigma(cov, cls_for_tail, held=held_used)
        fixture_cov = (fixture_cov_override if fixture_cov_override is not None
                       else poses.get("fixture", (None, None, None))[2])
        if de_tail:
            # Full 6-DoF relative pose covariance (x, y, z, roll, pitch, yaw) for 6-DoF CAD
            # seat-probability integration; do NOT zero out z/roll/pitch as 2D clearance does.
            a = (np.zeros((6, 6), dtype=np.float64) if cov is None or not np.asarray(cov).size
                 else np.asarray(cov, dtype=np.float64))
            b = (np.zeros((6, 6), dtype=np.float64) if fixture_cov is None or not np.asarray(fixture_cov).size
                 else np.asarray(fixture_cov, dtype=np.float64))
            out = 0.5 * ((a + b) + (a + b).T)
            vals, vecs = np.linalg.eigh(out)
            return (vecs * np.maximum(vals, 0.0)) @ vecs.T
        cross = None
        if fixture_cov_override is None:
            try:
                cross = scene_cross_covariance(self.sim.scene(), part, "fixture")
            except Exception:
                cross = None
        return clearance_pose_covariance(cov, fixture_cov, cross)

    def _clear_held_class_prior(self) -> None:
        sim = getattr(self, "sim", None)
        clear = getattr(sim, "clear_held_class_prior", None)
        if clear is not None:
            clear()

    def _set_held_class_prior_for_part(self, part: str) -> None:
        """Give the held tracker the bound instance's perceived class posterior.

        The posterior is runtime camera evidence carried by that instance. It is not a task-part
        name and it does not reveal which truth object was assigned in the scene.
        """
        sim = getattr(self, "sim", None)
        setter = getattr(sim, "set_held_class_prior", None) if sim is not None else None
        if setter is None:
            return
        try:
            scene = self.sim.scene()
        except (AttributeError, TypeError):
            return
        obj = self._scene_object(scene, part)
        if obj is not None:
            setter(dict(getattr(obj, "class_distribution", {}) or {}))

    def _move_pinch_or_ik(self, p: np.ndarray, R: np.ndarray, grip: float, fpose, tplane,
                          *, pos_tol: float = 0.008, ori_tol: float = 0.08, max_lin: float = 0.24,
                          max_ang: float = 1.6, part_class: str | None = None, part_name: str | None = None,
                          uncertainty_cov=None, max_elbow: float | None = None) -> MoveResult:
        res = self.move_pinch_checked(p, R, grip, pos_tol, ori_tol, max_lin, max_ang,
                                      part_class=part_class, part_name=part_name, uncertainty_cov=uncertainty_cov)
        if res.ok or not hasattr(getattr(self, "sim", None), "q"):
            return res
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415
        q_now = self.sim.q()
        for q_s in ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p, R)), q_now):
            if not robot_limits_ok(q_s) or (max_elbow is not None and abs(float(q_s[2])) > max_elbow):
                continue
            if fpose is not None and mujoco_fixture_robot_penetration(q_s, fpose, grip, table_plane=tplane, check_self=True)[0] != 0.0:
                continue
            res_q = self.move_to_q_checked(q_s, grip, part_class=part_class, part_name=part_name, uncertainty_cov=uncertainty_cov)
            if res_q.ok:
                return res_q
            res = res_q
        return res

    def _finish_checkpoint_lift(self, part: str, mid: str, width: float, close_cmd: float,
                                rel_close: np.ndarray, lift_end: float) -> tuple[bool, dict, np.ndarray]:
        self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end, max_exposures=1)
        ckpt = self.verify_grasp_checkpoint(part, mid, width, close_cmd, rel_close)
        tr_p = self.grasp_tracking.get(part) or {}
        rel_fin = np.asarray(tr_p.get("rel", rel_close), dtype=np.float64)
        if ckpt["ok"]:
            self.update_grasp_covariance(part)
            self.grasp_evidence[part] = {
                "verified": True, "rel": rel_fin.copy(), "aperture_part_width": width, "aperture_slack": 0.014,
                "measured_aperture_gap": gap_for_g2f_cmd(float(self.sim.gripper())),
                "aperture_consistent": True, "grasp_checkpoint": ckpt,
            }
        return bool(ckpt["ok"]), ckpt, rel_fin

    def pick_flat_nut(self, part: str, preferred_yaw: float, part_class: str | None = None,
                      excluded_yaws: set[int] | None = None) -> bool:
        poses = self.scene_parts()
        if part not in poses:
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "part unobserved"})
            return False
        obs_mid, T, cov = poses[part]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if "across_flats" not in PARTS.get(mid, {}):
            self.events.append({"part": part, "primitive": "pick_flat_nut",
                                "failure": f"non-nut class {mid}"})
            return False
        self._set_held_class_prior_for_part(part)
        reference = self.capture_visible_table_reference(part)
        if reference is not None:
            T = np.asarray(reference["pose"], dtype=np.float64).copy()
            T[2, 3] -= BASE_Z
            cov = np.asarray(reference["covariance"], dtype=np.float64)
            poses = dict(poses)
            poses[part] = (mid, T, cov)
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_tbl = np.asarray(tplane[0], dtype=np.float64)
        n_tbl /= max(float(np.linalg.norm(n_tbl)), 1e-9)
        if abs(float(np.dot(T[:3, 2], n_tbl))) <= 0.65:
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "nut_not_flat"})
            return False
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        s_z = 1.0 if float(np.dot(T[:3, 2], n_tbl)) >= 0.0 else -1.0
        R_align, _ = Rotation.align_vectors([n_tbl], [s_z * T[:3, 2]])
        T = np.asarray(T, dtype=np.float64).copy()
        T[:3, :3] = R_align.as_matrix() @ T[:3, :3]
        z_flat = self.table_z_at(T[:2, 3]) + 0.5 * float(spec["thickness"]) - BASE_Z
        if float(T[2, 3]) < z_flat + 0.035:
            T[2, 3] = z_flat
        center = self._world_pos(T)
        rel_cov = self.relative_fixture_covariance(part, poses)
        candidates = []
        Tcur = ur_ik.fk_tcp(self.sim.q())
        # Parallel pads must close on opposite hex flats. Fixture-seat alignment chooses only the
        # preferred 60-degree sector; the measured nut yaw chooses the exact flat normal inside it.
        nut_yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
        preferred_yaw = nearest_hex_yaw(preferred_yaw, nut_yaw)
        grasp_bottom_z = float(center[2]) + 0.005 - PAD_RADIUS_M
        fixture_top_z = (float(fpose[2, 3]) + FIXTURE_TOP_Z
                         if fpose is not None else FIXTURE_TOP_Z)
        horizontally_exposed = grasp_bottom_z <= fixture_top_z + PINCH_POSE_ALLOWANCE_M
        excluded = set(excluded_yaws or ())
        cand_log = getattr(self, "grasp_candidate_log", None)
        logged_nut_cands = [] if cand_log is not None else None
        for k in range(6):
            cand = (preferred_yaw + k * math.pi / 3.0 + math.pi) % (2 * math.pi) - math.pi
            cand_deg = int(round(math.degrees(cand)))
            if any(abs(((cand_deg - ex_deg + 180) % 360) - 180) <= 5 for ex_deg in excluded):
                if logged_nut_cands is not None:
                    Rtrial_dbg = R_down_with_yaw(cand)
                    logged_nut_cands.append({
                        "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)), "pitch_deg": 0.0,
                        **self._candidate_geom_record(center, Rtrial_dbg),
                        "rejected_by": "excluded_yaw", "margin_m": None, "collision_probability": None,
                        "tray_ok": None, "rank_tuple": None, "chosen": False,
                    })
                continue
            # Horizontal footprint filtering is needed only when the pad volume reaches fixture
            # height. A nut resting on a pocket lip protrudes high enough that the measured grasp is
            # above the rim; exact swept convex geometry remains the collision authority.
            chance = (chance_tool_clearance(center[:2], cand, fx, fyaw, rel_cov)
                      if horizontally_exposed else {"feasible": True, "probability": 0.0,
                                                     "clearance": float("inf")})
            if not chance["feasible"]:
                if logged_nut_cands is not None:
                    Rtrial_dbg = R_down_with_yaw(cand)
                    logged_nut_cands.append({
                        "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)), "pitch_deg": 0.0,
                        **self._candidate_geom_record(center, Rtrial_dbg),
                        "rejected_by": "chance_tool_clearance",
                        "margin_m": float(chance["clearance"]),
                        "collision_probability": float(chance["probability"]),
                        "tray_ok": None, "rank_tuple": None, "chosen": False,
                    })
                continue
            Rtrial = R_down_with_yaw(cand)
            e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(center + [0.0, 0.0, 0.15], Rtrial))
            rot_cost = float(np.linalg.norm(e[3:]))
            candidates.append((rot_cost, cand, float(chance["clearance"]),
                               float(chance["probability"])))
            if logged_nut_cands is not None:
                logged_nut_cands.append({
                    "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)), "pitch_deg": 0.0,
                    **self._candidate_geom_record(center, Rtrial),
                    "rejected_by": None,
                    "margin_m": (float(chance["clearance"]) if math.isfinite(float(chance["clearance"])) else None),
                    "collision_probability": float(chance["probability"]),
                    "tray_ok": None,
                    "rank_tuple": [rot_cost, float(cand),
                                   (float(chance["clearance"]) if math.isfinite(float(chance["clearance"])) else 1e9),
                                   float(chance["probability"])],
                    "chosen": False,
                })
        if not candidates:
            if cand_log is not None:
                cand_log.append({
                    "t": float(self._sim_time()), "primitive": "pick_flat_nut",
                    "part": part, "part_class": mid, "candidates": logged_nut_cands,
                })
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "no clearance-feasible grasp yaw"})
            return False
        _cost, yaw, clearance, collision_probability = min(candidates)
        if cand_log is not None:
            for item in logged_nut_cands:
                if item["rejected_by"] is None and abs(item["yaw_rad"] - float(yaw)) < 1e-9:
                    item["chosen"] = True
                    break
            cand_log.append({
                "t": float(self._sim_time()), "primitive": "pick_flat_nut",
                "part": part, "part_class": mid, "candidates": logged_nut_cands,
            })
        R = R_down_with_yaw(yaw)
        self.grasp_yaw = float(yaw)
        width = float(spec["across_flats"])
        preopen = g2f_cmd_for_gap(width + 0.024)
        from brain.perception.tracker_model import close_cmd_for_contact_width  # noqa: PLC0415
        close = close_cmd_for_contact_width(width)
        z0 = float(center[2])

        def _cleanup_open():
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.hold_gripper(1.0, 0.8, until=lambda: float(self.sim.gripper()) >= 0.8)

        fixture_cov_hi = poses.get("fixture", (None, None, None))[2]
        high_pt = center + np.array([0.0, 0.0, 0.14])
        hi_move = self.move_pinch_checked(high_pt, R, preopen, 0.004, 0.08, 0.28,
                                          uncertainty_cov=fixture_cov_hi)
        if not hi_move.ok and hasattr(getattr(self, "sim", None), "q"):
            now_p = self.pinch_pos_world()
            now_R = self.current_tool_rotation()
            z_clr = max(float(now_p[2]), float(high_pt[2]), 0.28)
            p_lift_clr = np.array([float(now_p[0]), float(now_p[1]), z_clr], dtype=np.float64)
            up_clr = self.move_pinch_checked(p_lift_clr, now_R, preopen, 0.010, 0.12, 0.24,
                                             uncertainty_cov=fixture_cov_hi)
            if up_clr.ok:
                hi_move = self.move_pinch_checked(high_pt, R, preopen, 0.004, 0.08, 0.28,
                                                  uncertainty_cov=fixture_cov_hi)
        if not hi_move.ok:
            _cleanup_open()
            return False
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            poses_hi = self.scene_parts()
            if part in poses_hi and abs(float(np.dot(poses_hi[part][1][:3, 2], n_tbl))) <= 0.65:
                _cleanup_open()
                self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "nut_on_edge_at_pregrasp"})
                return False
        # Choose the lowest chance-feasible pinch height above the estimated (possibly tilted) table
        # plane while remaining within the nut's vertical flat engagement span.
        preopen_gap = gap_for_g2f_cmd(preopen)
        max_z_off = max(0.005, min(0.013, 0.5 * float(spec["thickness"]) + 0.003))
        z_offsets = sorted({0.005, min(0.009, max_z_off), max_z_off})
        chosen_z_off = 0.005
        for z_off in z_offsets:
            cand_pt = center + np.array([0.0, 0.0, float(z_off)])
            ch_desc = chance_swept_fixture_clearance(
                high_pt, R, cand_pt, R, fx, fyaw, preopen_gap,
                covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
            if ch_desc["feasible"]:
                chosen_z_off = float(z_off)
                break

        T_init_w = self.part_pose_world(T)
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _nut_target(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ny = math.atan2(float(Tw[1, 0]), float(Tw[0, 0]))
            wy = nearest_hex_yaw(yaw, ny)
            return Tw[:3, 3] + np.array([0.0, 0.0, chosen_z_off], dtype=np.float64), R_down_with_yaw(wy)

        r, servo_info = self.servo_descent_to_grasp(
            part, mid, T_init_w, _nut_target, preopen,
            rel_cov=rel_cov, pos_tol=PINCH_POSE_ALLOWANCE_M, ori_tol=0.05, bias_xy=bias_xy,
        )
        R_close = np.asarray(servo_info.get("R_target", R), dtype=np.float64)
        self.grasp_yaw = float(math.atan2(float(R_close[1, 0]), float(R_close[0, 0])))
        self.events.append({"part": part, "primitive": "pick_flat_nut", "yaw": self.grasp_yaw,
                            "clearance": clearance, "collision_probability": collision_probability,
                            "approach_err": r.pos_err, "approach_reason": r.reason,
                            "wrist_servo_updates": servo_info.get("updates", 0),
                            "wrist_servo_sigma_xy": servo_info.get("sigma_xy"),
                            "wrist_servo_paused_ticks": servo_info.get("paused_ticks", 0)})
        if not r.ok:
            _cleanup_open()
            return False

        # Anchor part-in-tool transform from the close-range wrist servo estimate (or table ref).
        T_part_close = np.asarray(servo_info.get("T_final_world", T_init_w), dtype=np.float64)
        rel_close = np.linalg.inv(self.tool_pose_world()) @ T_part_close
        self.start_grasp_tracking(part, reference={"pose": T_part_close, "covariance": cov})
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["rel"] = rel_close.copy()
        self.hold_gripper(close, 0.65)
        closed_at = self._sim_time()
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["motion_start_time"] = closed_at
            self.grasp_tracking[part]["close_cmd"] = float(close)
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            self._wait_for_observation_after(closed_at)
            ckpt = self.verify_grasp_checkpoint(part, mid, width, close, rel_close)
            if not ckpt["ok"]:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append({"part": part, "primitive": "pick_flat_nut", "ok": False,
                                    "co_motion_verified": False, "failure": "empty_jaws_stall_gap",
                                    "grasp_checkpoint": ckpt,
                                    "regrasp_observation_ready": self.open_gripper_for_regrasp()})
                return False
        else:
            ckpt = None

        lifted = T_part_close[:3, 3] + np.array([0.0, 0.0, 0.18], dtype=np.float64)
        lift_move = self.move_pinch_checked(lifted, R_close, close, 0.006, 0.08, 0.18, part_class=mid,
                                            part_name=part, uncertainty_cov=rel_cov)
        if not lift_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "lift motion failed",
                                "lift_reason": lift_move.reason, "lift_err": lift_move.pos_err,
                                "regrasp_observation_ready": self.open_gripper_for_regrasp()})
            return False

        if ckpt is not None:
            ok, ckpt_lifted, rel_fin = self._finish_checkpoint_lift(part, mid, width, close, rel_close, self._sim_time())
            fail_lift = None if ok else "dropped_during_lift"
            if ok and abs(float(rel_fin[2, 2])) <= 0.75:
                self.move_pinch_checked(
                    T_part_close[:3, 3] + np.array([0.0, 0.0, 0.045], dtype=np.float64),
                    R_close, close, 0.010, 0.12, 0.16, part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                )
                ok = False
                fail_lift = "tilted_in_jaws_after_flat_pick"
            self.grasp_tracking.get(part, {})["active"] = False
            z1 = float((self.tool_pose_world() @ rel_fin)[2, 3])
            self.events.append({"part": part, "primitive": "pick_flat_nut", "z_before": z0, "z_after": z1,
                                "co_motion_verified": ok, "ok": ok, "grasp_checkpoint": ckpt_lifted,
                                "grasp_rel_translation": rel_fin[:3, 3].tolist(),
                                "failure": fail_lift})
        else:
            lift_end = self._sim_time()
            self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end)
            T2 = self.scene_parts()[part][1]
            tracked_pose = self.tracked_part_pose_world(part)
            z1 = float(tracked_pose[2, 3] if tracked_pose is not None else self._world_pos(T2)[2])
            attached = self.verify_grasp_co_motion(part)
            ok = bool(z1 > z0 + 0.025 and attached)
            self.events.append({"part": part, "primitive": "pick_flat_nut", "z_before": z0, "z_after": z1,
                                "co_motion_verified": attached, "ok": ok})
        if not ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "pick_flat_nut",
                                "regrasp_observation_ready": self.open_gripper_for_regrasp()})
        return ok

    def grasp_part_offset_world(self, part: str, R_tool: np.ndarray) -> np.ndarray:
        """Measured held-part centre offset from the pinch point in world coordinates."""
        tr = getattr(self, "grasp_tracking", {}).get(part, {})
        rel = tr.get("rel")
        if rel is None:
            ev = getattr(self, "grasp_evidence", {}).get(part, {})
            rel = ev.get("rel")
        if rel is None:
            return np.zeros(3)
        return np.asarray(R_tool, dtype=np.float64) @ np.asarray(rel, dtype=np.float64)[:3, 3]

    def seat_pinch_target(self, part: str, seat_p: np.ndarray, z_above_seat: float,
                          R_tool: np.ndarray, full_3d: bool = False) -> np.ndarray:
        """Pinch target whose measured held-part centre is over the pocket centre.

        For flat-picked nuts (`full_3d=False`) preserves horizontal XY compensation; for tilted
        reoriented grasps (`full_3d=True`) applies exact 3D offset compensation so the nut centre
        reaches `seat_p + [0, 0, z_above_seat]`.
        """
        target = np.asarray(seat_p, dtype=np.float64) + np.array([0.0, 0.0, z_above_seat])
        off = self.grasp_part_offset_world(part, R_tool)
        if full_3d:
            target -= off
        else:
            target[:2] -= off[:2]
        return target

    @staticmethod
    def _nut_seating_rotations_from_rel(rel_R: np.ndarray, fyaw: float,
                                        table_plane: tuple[np.ndarray, float]) -> list[tuple[float, np.ndarray]]:
        """12 D6-equivalent tool rotations aligning a held nut's hole axis vertically and hex flats with the pocket."""
        n_hat, _ = _require_table_plane(table_plane)
        out: list[tuple[float, np.ndarray]] = []
        rel_RT = np.asarray(rel_R, dtype=np.float64).T
        for sign_z in (-1.0, 1.0):
            nz = sign_z * n_hat
            for k in range(6):
                yaw_f = float(fyaw) + math.pi / 2.0 + k * math.pi / 3.0
                nx0 = np.array([math.cos(yaw_f), math.sin(yaw_f), 0.0], dtype=np.float64)
                nx = nx0 - float(np.dot(nx0, n_hat)) * n_hat
                nx /= max(float(np.linalg.norm(nx)), 1e-9)
                ny = np.cross(nz, nx)
                ny /= max(float(np.linalg.norm(ny)), 1e-9)
                R_nut_w = np.column_stack([nx, ny, nz])
                R_tool_w = R_nut_w @ rel_RT
                # Tool must approach from above/oblique (never from underneath the pocket) and
                # jaw-opening axis must be roughly horizontal (no pad trapped underneath the nut).
                if float(np.dot(R_tool_w[:, 2], -n_hat)) < -0.02:
                    continue
                if abs(float(np.dot(R_tool_w[:, 0], n_hat))) > 0.42:
                    continue
                yaw_t = math.atan2(float(R_tool_w[1, 0]), float(R_tool_w[0, 0]))
                out.append((yaw_t, R_tool_w))
        return out

    def seat_release_motion(self, part: str, part_class: str, seat_p: np.ndarray,
                            base_yaw: float, fx: np.ndarray, fyaw: float,
                            gripper: float, covariance: np.ndarray | None,
                            fixture_pose: np.ndarray | None = None,
                            *,
                            table_plane: tuple[np.ndarray, float],
                            excluded_candidates: set[tuple[float, int]] | None = None) -> dict | None:
        """Choose hex-equivalent tool pose and release height by the same swept-CAD chance constraint.

        Supports both flat-picked nuts (vertical tool +Z) and reoriented on-edge hex-flat grasps
        (general 3D part-in-tool transform `rel`). Lower release is preferred only when the exact
        posterior chance predicate proves that descent feasible; otherwise the safe higher release
        remains authoritative.
        """
        tplane = _require_table_plane(table_plane)
        measured = getattr(self, "grasp_tracking", {}).get(part, {}).get("rel")
        if measured is None:
            measured = getattr(self, "grasp_evidence", {}).get(part, {}).get("rel")
        if measured is None:
            return None
        measured = np.asarray(measured, dtype=np.float64)
        part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
        gap = gap_for_g2f_cmd(float(gripper))
        half_thickness = 0.5 * float(PARTS[part_class]["thickness"])
        tilted_grasp = abs(float(measured[2, 2])) <= 0.92
        # Derive the lowest release height from the part's CAD half-thickness so position-controlled
        # descent does not drive a tall nut (e.g. M36, 31 mm) into the pocket wall before release.
        min_z_above = max(0.010, round(half_thickness + (0.004 if tilted_grasp else 0.0), 4))
        z_levels = tuple(sorted({min_z_above, max(min_z_above, 0.014), max(min_z_above, 0.018),
                                 max(min_z_above + 0.005, 0.022)}))
        excluded = set(excluded_candidates or ())
        candidates = []
        if tilted_grasp:
            from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

            rot_cands = self._nut_seating_rotations_from_rel(measured[:3, :3], fyaw, table_plane)
            has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
            q_ref = self.sim.q() if has_sim else None
            rel_gap = float(PARTS[part_class]["across_flats"]) + 0.022
            rel_cmd = g2f_cmd_for_gap(rel_gap)
            for z_above in z_levels:
                for yaw, R in rot_cands:
                    yaw_deg = int(round(math.degrees(yaw)))
                    if any(abs(z_above - ez) < 5e-4 and abs(((yaw_deg - ey + 180) % 360) - 180) <= 5
                           for ez, ey in excluded):
                        continue
                    high = self.seat_pinch_target(part, seat_p, 0.15, R, full_3d=True)
                    descent = self.seat_pinch_target(part, seat_p, z_above, R, full_3d=True)
                    # Check IK-independent descent and jaw-opening chance constraints first
                    # before running the 6-segment joint-path chance checks across IK branches.
                    chance = chance_swept_fixture_clearance(
                        high, R, descent, R, fx, fyaw, gap, part_class,
                        part_rel=part_rel, covariance=covariance,
                        fixture_pose=fixture_pose, table_plane=table_plane)
                    if not chance["feasible"]:
                        continue
                    ch_open = chance_swept_fixture_clearance(
                        descent, R, descent, R, fx, fyaw, rel_gap,
                        covariance=covariance, fixture_pose=fixture_pose, table_plane=table_plane)
                    if not ch_open["feasible"]:
                        continue
                    q_hi_best = None
                    q_desc = None
                    if has_sim:
                        sols = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(descent, R)), q_ref)
                        for q_s in sols:
                            if not robot_limits_ok(q_s) or abs(float(q_s[2])) > 2.45:
                                continue
                            if fixture_pose is not None:
                                pen_c, _ = mujoco_fixture_robot_penetration(
                                    q_s, fixture_pose, float(gripper), table_plane=table_plane)
                                pen_o, _ = mujoco_fixture_robot_penetration(
                                    q_s, fixture_pose, rel_cmd, table_plane=table_plane)
                                if pen_c < 0.0 or pen_o < 0.0:
                                    continue
                            sols_h = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(high, R)), q_s)
                            q_h = next(
                                (qs for qs in sols_h
                                 if robot_limits_ok(qs) and abs(float(qs[2])) <= 2.45
                                 and float(np.linalg.norm(qs - q_s)) <= 1.5
                                 and all(robot_limits_ok(q_ref + s * (qs - q_ref)) for s in (0.25, 0.5, 0.75, 1.0))
                                 and (fixture_pose is None or mujoco_fixture_robot_penetration(
                                     qs, fixture_pose, float(gripper), table_plane=table_plane)[0] == 0.0)),
                                None,
                            )
                            if q_h is None:
                                continue
                            # Ensure the joint path from current configuration q_ref to q_h is
                            # chance-feasible and free of arm/fixture/table/self penetrations.
                            if float(np.linalg.norm(q_h - q_ref)) > 0.05:
                                if fixture_pose is not None and any(
                                    mujoco_fixture_robot_penetration(
                                        q_ref + s_wp * (q_h - q_ref), fixture_pose, float(gripper),
                                        table_plane=table_plane, check_self=True)[0] < 0.0
                                    for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
                                ):
                                    continue
                                jp = self._joint_path_chance_clearance(
                                    q_ref, q_h, float(gripper), fx, fyaw,
                                    part_class=part_class, part_rel=part_rel,
                                    covariance=covariance, fixture_pose=fixture_pose,
                                    table_plane=table_plane, n_segments=6)
                                if not jp["feasible"]:
                                    continue
                            q_desc = q_s
                            q_hi_best = q_h
                            break
                        if q_desc is None or q_hi_best is None:
                            continue
                    dq_cost = (float(np.linalg.norm(q_hi_best - q_ref))
                               if (has_sim and q_hi_best is not None and q_ref is not None)
                               else self.rotation_error_to(R, high))
                    candidates.append({"z_above": z_above, "yaw": yaw, "R": R, "high": high,
                                       "descent": descent, "chance": chance, "tilted": True,
                                       "release_cmd": rel_cmd, "q_high": q_hi_best,
                                       "q_descent": q_desc,
                                       "rotation_cost": dq_cost})
                if candidates:
                    break
        else:
            for z_above in z_levels:
                for k in range(6):
                    yaw = (base_yaw + k * math.pi / 3.0 + math.pi) % (2.0 * math.pi) - math.pi
                    yaw_deg = int(round(math.degrees(yaw)))
                    if any(abs(z_above - ez) < 5e-4 and abs(((yaw_deg - ey + 180) % 360) - 180) <= 5
                           for ez, ey in excluded):
                        continue
                    R = R_down_with_yaw(yaw)
                    high = self.seat_pinch_target(part, seat_p, 0.15, R)
                    descent = self.seat_pinch_target(part, seat_p, z_above, R)
                    chance = chance_swept_fixture_clearance(
                        high, R, descent, R, fx, fyaw, gap, part_class,
                        part_rel=part_rel, covariance=covariance,
                        fixture_pose=fixture_pose, table_plane=table_plane)
                    rotation_cost = self.rotation_error_to(R, high)
                    candidates.append({"z_above": z_above, "yaw": yaw, "R": R, "high": high,
                                       "descent": descent, "chance": chance, "tilted": False,
                                       "rotation_cost": rotation_cost})
                if any(c["chance"]["feasible"] for c in candidates):
                    break
        for z_above in z_levels:
            feasible = [c for c in candidates if c["z_above"] == z_above and c["chance"]["feasible"]]
            if feasible:
                return min(feasible, key=lambda c: (float(c["chance"]["probability"]),
                                                    float(c["rotation_cost"])))
        return None

    def observe_held_part(self, part: str, part_class: str | None = None, view_index: int = 0) -> dict:
        """Move a held part to a clear viewing pose to tighten the attachment-frame posterior."""
        poses = self.scene_parts()
        mid = part_class if (part_class is not None and part_class in PARTS) else (poses[part][0] if part in poses else None)
        close, p_cur, R_cur = float(self.sim.gripper()), self.pinch_pos_world(), self.current_tool_rotation()
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None:
            tr["active"], tr["motion_start_time"] = True, self._sim_time()
        rel_cov = self.relative_fixture_covariance(part, poses)
        cov_before = float(np.trace(rel_cov)) if rel_cov is not None and np.asarray(rel_cov).shape == (6, 6) else None
        z_target, dyaw = ((0.28, math.radians(35.0)), (0.33, math.radians(-35.0)),
                          (0.28, math.radians(70.0)), (0.33, math.radians(-70.0)))[int(view_index) % 4]
        p_view = np.array([float(p_cur[0]), float(p_cur[1]), max(float(p_cur[2]), z_target)], dtype=np.float64)
        R_view = R_down_with_yaw((math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0])) + dyaw + math.pi) % (2.0 * math.pi) - math.pi)
        move = self.move_pinch_checked(p_view, R_view, close, 0.008, 0.08, 0.18, 1.0,
                                       part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        obs_start, samples_added = self._sim_time(), 0
        if tr is not None:
            n_before = len(tr.get("samples", []))
            self.collect_grasp_observations(part, minimum_samples=2, after_time=obs_start, max_exposures=3)
            all_s = [x for x in tr.get("samples", []) if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x]
            samples_added = max(0, len(all_s) - n_before)
            if all_s and isinstance(tr.get("rel"), np.ndarray):
                rels = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in all_s[-6:]]
                tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rels], axis=0)
                rot_s = [x for x in all_s[-6:] if not x.get("ood_held_nut_ori")]
                rels_rot = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in rot_s]
                if mid is not None and rels_rot and (fused_r := symmetry_medoid_rotation([x[:3, :3] for x in rels_rot], mid)) is not None:
                    tr["rel"][:3, :3] = fused_r
                self.update_grasp_covariance(part)
        else:
            self._wait_for_observation_after(obs_start)
        rel_cov_after = self.relative_fixture_covariance(part, self.scene_parts())
        cov_after = float(np.trace(rel_cov_after)) if rel_cov_after is not None and np.asarray(rel_cov_after).shape == (6, 6) else None
        ev = {"part": part, "primitive": "observe_held_part", "ok": bool(move.ok or samples_added > 0),
              "move_ok": bool(move.ok), "samples_added": samples_added, "cov_trace_before": cov_before, "cov_trace_after": cov_after}
        self.events.append(ev)
        return ev

    def observe_table_part(self, part: str) -> dict:
        """Active observation action when static table-part uncertainty blocks a grasp."""
        poses = self.scene_parts()
        if part not in poses:
            ev = {"part": part, "primitive": "observe_table_part", "ok": False, "failure": "part unobserved"}
            self.events.append(ev)
            return ev
        _mid, T, cov_before_m = poses[part]
        center = self._world_pos(T)
        cov_before = float(np.trace(cov_before_m)) if cov_before_m is not None and np.asarray(cov_before_m).shape == (6, 6) else None
        p_view = np.array([float(center[0]), float(center[1]), max(float(center[2]) + 0.28, 0.30)], dtype=np.float64)
        move = self.move_pinch_checked(p_view, self.current_tool_rotation(), 1.0, 0.010, 0.12, 0.22, 1.2)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        fresh = self._wait_for_observation_after(self._sim_time() + 1e-9)
        poses_after = self.scene_parts()
        cov_after = float(np.trace(np.asarray(poses_after[part][2], dtype=np.float64))) if part in poses_after and poses_after[part][2] is not None else None
        ev = {"part": part, "primitive": "observe_table_part", "ok": bool(fresh), "move_ok": bool(move.ok),
              "cov_trace_before": cov_before, "cov_trace_after": cov_after}
        self.events.append(ev)
        return ev

    def release_held_for_regrasp(self, part: str, part_class: str | None = None) -> dict:
        """Place a held part back on a clear tabletop region so replanning gets a genuinely new grasp."""
        poses = self.scene_parts()
        fx, _fyaw = self.fixture_state(poses)
        rel_cov = self.relative_fixture_covariance(part, poses)
        mid = part_class if (part_class is not None and part_class in PARTS) else (poses[part][0] if part in poses else None)
        close, R_cur = float(self.sim.gripper()), self.current_tool_rotation()
        drop_xy = np.array([float(np.clip(fx[0], 0.52, 0.72)), -0.32 if float(fx[1]) >= 0.0 else 0.32], dtype=np.float64)
        tbl_z = self.table_z_at(drop_xy)
        high_drop = np.array([drop_xy[0], drop_xy[1], tbl_z + 0.18], dtype=np.float64)
        if self.move_pinch_checked(high_drop, R_cur, close, 0.010, 0.12, 0.22, 1.2,
                                   part_class=mid, part_name=part, uncertainty_cov=rel_cov).ok:
            self.move_pinch_checked(np.array([drop_xy[0], drop_xy[1], tbl_z + 0.055]), R_cur, close, 0.010, 0.12, 0.14, 1.0,
                                    part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        self.grasp_tracking.get(part, {})["active"] = False
        self._clear_held_class_prior()
        ready = self.open_gripper_for_regrasp(retreat_clear=False)
        self.move_pinch_checked(high_drop, R_cur, 1.0, 0.012, 0.14, 0.22, 1.2)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        self._wait_for_observation_after(self._sim_time())
        ev = {"part": part, "primitive": "release_held_for_regrasp", "ok": bool(ready), "drop_xy": drop_xy.tolist()}
        self.events.append(ev)
        return ev

    def seat_nut_pocket(self, part: str, seat: str, part_class: str | None = None,
                        excluded_candidates: set[tuple[float, int]] | None = None) -> bool:
        poses = self.scene_parts()
        if part not in poses and self.tracked_part_pose_world(part) is None:
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "failure": "part unobserved before seat"})
            return False
        obs_mid = poses[part][0] if part in poses else None
        mid = (part_class if (part_class is not None and part_class in PARTS)
               else obs_mid)
        if mid is None or mid not in PARTS:
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "failure": "part class unavailable before seat"})
            return False
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        fixture_cov_pre = poses.get("fixture", (None, None, None))[2]
        tplane = self.table_plane_world()
        rel_cov = self.relative_fixture_covariance(part, poses, part_class=mid)
        seat_p = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        # Correct the wrist rotation by the measured held-nut hex yaw. Hexagonal symmetry makes every
        # 60-degree rotation equivalent, but it does not make an arbitrary grasp alignment correct.
        preferred = fyaw + math.pi / 2.0
        base = self.grasp_yaw if self.grasp_yaw is not None else preferred
        base = min((preferred + k * math.pi / 3.0 for k in range(-3, 4)),
                   key=lambda y: abs((y - base + math.pi) % (2 * math.pi) - math.pi))
        close = self.sim.gripper()
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None:
            tr["active"] = True
            tr["motion_start_time"] = self._sim_time()
        rel_pre = (tr.get("rel") if isinstance(tr, dict) else None)
        if rel_pre is None:
            rel_pre = getattr(self, "grasp_evidence", {}).get(part, {}).get("rel")
        tilted_pre = (rel_pre is not None and np.asarray(rel_pre).shape == (4, 4)
                      and abs(float(np.asarray(rel_pre)[2, 2])) <= 0.92)
        pre_rel_key = None
        pre_q_high = None
        if tilted_pre:
            pre_rel = self.seat_release_motion(part, mid, seat_p, preferred,
                                               fx, fyaw, close, rel_cov, fpose,
                                               table_plane=tplane,
                                               excluded_candidates=excluded_candidates)
            if pre_rel is None:
                self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                    "failure": "no chance-feasible seat release motion"})
                return False
            R = np.asarray(pre_rel["R"], dtype=np.float64)
            yaw = float(pre_rel["yaw"])
            high_target = np.asarray(pre_rel["high"], dtype=np.float64)
            pre_rel_key = (round(float(pre_rel["z_above"]), 4), int(round(math.degrees(yaw))))
            pre_q_high = pre_rel.get("q_high")
        else:
            tracked = self.tracked_part_pose_world(part)
            Tmeasured = tracked if tracked is not None else poses[part][1]
            yaw = seat_tool_yaw_for_measured_nut(Tmeasured, fyaw, base)
            R = R_down_with_yaw(yaw)
            high_target = self.seat_pinch_target(part, seat_p, 0.15, R)
        transport_start = self._sim_time()
        # Separate the vertical and horizontal transport segments. A direct diagonal can graze the
        # fixture while still ascending; the chance constraint correctly rejects that nominal razor-
        # thin path. First rise at fixed xy, then cross the fixture only at corridor height.
        now_p = self.pinch_pos_world()
        vertical_target = np.array([now_p[0], now_p[1], max(float(now_p[2]), float(high_target[2]))])
        R_cur_pre = self.current_tool_rotation()
        if tilted_pre:
            vertical = (MoveResult(True, 0.0, 0.0, "") if float(now_p[2]) >= float(high_target[2]) - 0.025
                        else self._move_pinch_or_ik(vertical_target, R_cur_pre, close, fpose, tplane, pos_tol=0.012,
                                                    ori_tol=0.12, max_lin=0.18, part_class=mid, part_name=part, uncertainty_cov=rel_cov))
            if vertical.ok and pre_q_high is not None and hasattr(self.sim, "q"):
                transport = self.move_to_q_checked(
                    pre_q_high, close, part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                    pos_tol=0.008, ori_tol=0.08,
                )
            elif vertical.ok:
                transport = self._move_pinch_or_ik(high_target, R, close, fpose, tplane, pos_tol=0.008, ori_tol=0.08,
                                                   max_lin=0.24, part_class=mid, part_name=part, uncertainty_cov=rel_cov, max_elbow=2.45)
            else:
                transport = vertical
        else:
            vertical = self.move_pinch_checked(vertical_target, R, close, 0.004, 0.08, 0.18,
                                               part_class=mid, part_name=part, uncertainty_cov=rel_cov)
            transport = (self.move_pinch_checked(high_target, R, close, 0.004, 0.08, 0.24,
                                                 part_class=mid, part_name=part, uncertainty_cov=rel_cov) if vertical.ok else vertical)
        if not transport.ok:
            ev_tr = {"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                     "failure": "seat transport failed", "reason": transport.reason,
                     "pos_err": transport.pos_err, "ori_err": transport.ori_err}
            if pre_rel_key is not None:
                ev_tr["failed_release_key"] = list(pre_rel_key)
            self.events.append(ev_tr)
            return False
        transport_end = self._sim_time()
        if tr is not None:
            fresh_transport = self.collect_grasp_observations(part, minimum_samples=1, after_time=transport_end,
                                                              max_exposures=1)
        else:
            fresh_transport = self._wait_for_observation_after(transport_end)
        if not fresh_transport:
            # A verified closed grasp is rigidly encoder-propagated. Wrist occlusion during transport
            # is absence of refinement evidence, not evidence that the attachment vanished. Keep the
            # verified transform and covariance rather than deadlock or accept a stale table ghost.
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "transport_observation": "occluded_attachment_propagated"})
        # Re-measure after the transport rotation. Compliant contact can shift the nut in the jaws;
        # the same feedback law corrects alignment before the contact-critical descent rather than
        # assuming the lift transform remained perfectly rigid.
        if tr is not None and isinstance(tr.get("rel"), np.ndarray):
            transport_samples = [x for x in tr.get("samples", [])
                                 if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
                                 and not x.get("ood_held_nut_ori")
                                 and float(x.get("exposure_time", float("-inf"))) >= transport_end - 1e-9]
            rel_samples = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in transport_samples]
            if rel_samples:
                tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rel_samples], axis=0)
                fused_rotation = symmetry_medoid_rotation([x[:3, :3] for x in rel_samples], mid)
                if fused_rotation is not None:
                    tr["rel"][:3, :3] = fused_rotation
            self.update_grasp_covariance(part)
        poses_now = self.scene_parts()
        # The fixture is rigidly mounted to the tabletop. Hovering directly above the pocket can
        # occlude fixture corners in side views and inflate instantaneous fixture covariance; keep
        # whichever fixture estimate (pre-transport unobstructed vs current) has lower XY+yaw variance.
        fixture_cov_now = poses_now.get("fixture", (None, None, None))[2]
        fixture_cov_use = fixture_cov_now
        if (fixture_cov_pre is not None and np.asarray(fixture_cov_pre).shape == (6, 6)
                and np.any(fixture_cov_pre)):
            tr_pre = float(fixture_cov_pre[0, 0] + fixture_cov_pre[1, 1] + 0.01 * fixture_cov_pre[5, 5])
            if (fixture_cov_now is None or np.asarray(fixture_cov_now).shape != (6, 6)
                    or not np.any(fixture_cov_now)
                    or float(fixture_cov_now[0, 0] + fixture_cov_now[1, 1] + 0.01 * fixture_cov_now[5, 5]) > tr_pre):
                fixture_cov_use = fixture_cov_pre
        rel_cov = self.relative_fixture_covariance(
            part, poses_now, part_class=mid, fixture_cov_override=fixture_cov_use)
        rel_pose = tr.get("rel") if isinstance(tr, dict) else None
        Tpart_now = (self.tool_pose_world() @ np.asarray(rel_pose, dtype=np.float64)) if rel_pose is not None else None
        if Tpart_now is None:
            Tpart_now = self.tracked_part_pose_world(part)
        if Tpart_now is None and part in poses_now:
            Tpart_now = self.part_pose_world(poses_now[part][1])
        Rcur = self.current_tool_rotation()
        current_yaw = math.atan2(float(Rcur[1, 0]), float(Rcur[0, 0]))
        base_yaw = seat_tool_yaw_for_measured_nut(Tpart_now, fyaw, current_yaw)
        if excluded_candidates:
            release_motion = self.seat_release_motion(part, mid, seat_p, base_yaw,
                                                      fx, fyaw, close, rel_cov, fpose,
                                                      table_plane=tplane,
                                                      excluded_candidates=excluded_candidates)
        else:
            release_motion = self.seat_release_motion(part, mid, seat_p, base_yaw,
                                                      fx, fyaw, close, rel_cov, fpose,
                                                      table_plane=tplane)
        if release_motion is None:
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "failure": "no chance-feasible seat release motion"})
            return False
        yaw = float(release_motion["yaw"])
        R = np.asarray(release_motion["R"], dtype=np.float64)
        release_key = (round(float(release_motion["z_above"]), 4), int(round(math.degrees(yaw))))
        self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                            "release_height": float(release_motion["z_above"]),
                            "release_yaw": yaw,
                            "release_collision_probability": float(release_motion["chance"]["probability"])})
        align_p = np.asarray(release_motion["high"], dtype=np.float64)
        align = (self._move_pinch_or_ik(align_p, R, close, fpose, tplane, pos_tol=0.002, ori_tol=0.025,
                                        max_lin=0.12, max_ang=0.8, part_class=mid, part_name=part, uncertainty_cov=rel_cov)
                 if release_motion.get("tilted") else
                 self.move_pinch_checked(align_p, R, close, 0.002, 0.025, 0.12, 0.8,
                                         part_class=mid, part_name=part, uncertainty_cov=rel_cov))
        if not align.ok:
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "failure": "seat alignment failed", "reason": align.reason,
                                "failed_release_key": list(release_key),
                                "pos_err": align.pos_err, "ori_err": align.ori_err})
            return False
        descent_target = np.asarray(release_motion["descent"], dtype=np.float64)
        predicted_centre = descent_target + self.grasp_part_offset_world(part, R)
        centre_err = float(np.linalg.norm(predicted_centre[:2] - seat_p[:2]))
        r = self.move_pinch_checked(descent_target, R, close, 0.0018, 0.05, 0.10,
                                    part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                                    fresh_observation=True)
        self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                            "approach_err": r.pos_err, "reason": r.reason, "yaw": yaw,
                            "release_height": float(release_motion["z_above"]),
                            "failed_release_key": (None if r.ok else list(release_key)),
                            "predicted_centre_error": centre_err,
                            "predicted_centre": predicted_centre.tolist(), "seat_centre": seat_p.tolist(),
                            "relative_covariance_diag": (None if rel_cov is None else np.diag(rel_cov).tolist())})
        if not r.ok:
            # Retreat smoothly above the pocket so the next replanned candidate starts unobstructed.
            self.move_pinch_checked(np.asarray(release_motion["high"], dtype=np.float64), R, close,
                                    0.008, 0.08, 0.18, part_class=mid, part_name=part,
                                    uncertainty_cov=rel_cov)
            return False
        if release_motion.get("tilted"):
            rel_cmd = float(release_motion.get("release_cmd", g2f_cmd_for_gap(float(PARTS[mid]["across_flats"]) + 0.022)))
            self.hold_gripper(rel_cmd, 0.55)
            q_ret = release_motion.get("q_high")
            if q_ret is not None and hasattr(self.sim, "q"):
                retreat = self.move_to_q_checked(q_ret, rel_cmd)
                if not retreat.ok:
                    retreat = self.move_pinch_checked(descent_target + np.array([0.0, 0.0, 0.14]), R, rel_cmd, 0.010, 0.10, 0.18)
            else:
                retreat = self.move_pinch_checked(descent_target + np.array([0.0, 0.0, 0.14]), R, rel_cmd, 0.010, 0.10, 0.18)
            self.hold_gripper(1.0, 0.35)
        else:
            self.hold_gripper(1.0, 0.75)
            retreat = self.move_pinch_checked(seat_p + [0.0, 0.0, 0.16], R, 1.0, 0.008, 0.10, 0.18)
        if part in getattr(self, "grasp_tracking", {}):
            self.grasp_tracking[part]["active"] = False
        if part in getattr(self, "grasp_evidence", {}):
            self.grasp_evidence[part]["verified"] = False
        self._clear_held_class_prior()
        if not retreat.ok or self.sim.done():
            self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                                "failure": "seat retreat failed", "reason": retreat.reason,
                                "pos_err": retreat.pos_err, "ori_err": retreat.ori_err})
            return False

        # Checkpoint 2: Look into the pocket with the wrist camera and fit the CAD fresh.
        # Task success = this direct verification, never release prediction or filter history.
        seated_ok, seat_diag = self.verify_nut_seated_with_wrist(part, mid, seat)
        if (
            not seated_ok
            and seat_diag.get("best_T") is not None
            and seat_diag.get("best_tag") != "empty"
            and float(seat_diag.get("centre_error", 1.0)) <= 0.012
            and not self.sim.done()
        ):
            close_press = g2f_cmd_for_gap(0.0)
            R_press = R_down_with_yaw(yaw)
            p_cur_v = self.pinch_pos_world()
            R_cur_v = self.current_tool_rotation()
            z_clear = max(float(p_cur_v[2]), float(seat_p[2]) + 0.16, 0.28)
            p_up_v = np.array([float(p_cur_v[0]), float(p_cur_v[1]), z_clear], dtype=np.float64)
            p_above_seat = np.array([float(seat_p[0]), float(seat_p[1]), z_clear], dtype=np.float64)
            fixture_cov_p = poses_now.get("fixture", (None, None, None))[2]
            up_res = self._move_pinch_or_ik(
                p_up_v, R_cur_v, 1.0, fpose, tplane,
                pos_tol=0.010, ori_tol=0.10, max_lin=0.20, uncertainty_cov=fixture_cov_p,
            )
            over_res = (
                self._move_pinch_or_ik(
                    p_above_seat, R_press, 1.0, fpose, tplane,
                    pos_tol=0.008, ori_tol=0.08, max_lin=0.22, uncertainty_cov=fixture_cov_p,
                )
                if up_res.ok else up_res
            )
            if over_res.ok:
                seat_spec_p = FIXTURE_SEATS_LOCAL[seat]
                z_nut_top_local = float(seat_spec_p["floor_z"]) + float(PARTS[mid]["thickness"])
                p_press_hi = fpose[:3, :3] @ np.array([seat_spec_p["xy"][0], seat_spec_p["xy"][1], z_nut_top_local + 0.05]) + fpose[:3, 3]
                p_press_lo = fpose[:3, :3] @ np.array([seat_spec_p["xy"][0], seat_spec_p["xy"][1], z_nut_top_local + 0.006]) + fpose[:3, 3]
                pressed = False
                self.hold_gripper(close_press, 0.45)
                try:
                    if self.move_pinch_checked(p_press_hi, R_press, close_press, 0.006, 0.08, 0.16, uncertainty_cov=rel_cov).ok:
                        dn_res = self.move_pinch_checked(p_press_lo, R_press, close_press, 0.003, 0.06, 0.06, uncertainty_cov=rel_cov)
                        pressed = bool(dn_res.ok)
                        self.move_pinch_checked(seat_p + np.array([0.0, 0.0, 0.16]), R_press, close_press, 0.008, 0.10, 0.18)
                finally:
                    self.hold_gripper(1.0, 0.35)
                if pressed and not self.sim.done():
                    seated_ok, seat_diag = self.verify_nut_seated_with_wrist(part, mid, seat)
        if seated_ok:
            if not hasattr(self, "verified_seats") or self.verified_seats is None:
                self.verified_seats = {}
            self.verified_seats[(part, seat)] = {k: v for k, v in seat_diag.items() if k != "best_T"}
        self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                            "post_release_in_seat": bool(seated_ok),
                            "observed_directly": bool(seat_diag.get("observed_directly", False)),
                            "failure": (None if seated_ok else seat_diag.get("failure", "not verified seated")),
                            **{f"seat_{k}": v for k, v in seat_diag.items()
                               if k not in ("observed_directly", "failure", "best_T")}})
        return bool(seated_ok)

    @staticmethod
    def _project_on_edge_nut_to_table_manifold(R_nut: np.ndarray,
                                               n_hat: np.ndarray) -> tuple[np.ndarray, float]:
        """Project a perceived on-edge nut rotation onto the gravity-stable tabletop-flat manifold.

        A hex nut resting on its edge on the estimated tabletop plane `(n_hat, d_table)` has its
        bore axis orthogonal to `n_hat` and one of its 3 opposite hex-flat normals parallel to
        `n_hat`. Returns `(R_stable, residual_rad)` where `residual_rad` measures how far the raw
        visual orientation estimate deviates from the physical resting manifold.
        """
        R = np.asarray(R_nut, dtype=np.float64)
        nh = np.asarray(n_hat, dtype=np.float64)
        nh = nh / max(float(np.linalg.norm(nh)), 1e-9)
        a_raw = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-9)
        a_proj = a_raw - float(np.dot(a_raw, nh)) * nh
        na = float(np.linalg.norm(a_proj))
        if na < 1e-4:
            return R.copy(), math.pi / 2.0
        a_proj /= na
        best_dot = -1.0
        best_k = 0
        best_s = 1.0
        for k in range(3):
            ang = k * math.pi / 3.0
            f_w = R @ np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            d = float(np.dot(f_w, nh))
            if abs(d) > best_dot:
                best_dot = abs(d)
                best_k = k
                best_s = 1.0 if d >= 0.0 else -1.0
        u_f = best_s * nh
        v_f = np.cross(a_proj, u_f)
        v_f /= max(float(np.linalg.norm(v_f)), 1e-9)
        ang = best_k * math.pi / 3.0
        c, s = math.cos(ang), math.sin(ang)
        nx = c * u_f - s * v_f
        ny = s * u_f + c * v_f
        R_stable = np.column_stack([nx, ny, a_proj])
        tr_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(R.T @ R_stable)) - 1.0)))
        return R_stable, float(math.acos(tr_val))

    def plan_edge_nut_grasp(self, part: str, seat: str | None = None,
                            part_class: str | None = None,
                            excluded_keys: set[tuple] | None = None) -> dict | None:
        """Unified planner over on-edge nut grasp modes and post-grasp strategies.

        Evaluates BOTH opposite-hex-flats grasps (width = across_flats) and end-faces grasps
        (width = thickness), jointly with BOTH post-grasp strategies:
          (a) direct_seat: lift, rotate wrist so nut axis is vertical, seat directly into `seat`;
          (b) place_flat: lift, rotate wrist so nut axis is vertical, place flat on clear tabletop
              for a standard flat seating grasp.

        Every candidate is gated by exact IK reachability, joint limits, zero perceived-scene
        penetration, and the `CHANCE_COLLISION_EPS = 1e-3` swept-CAD chance constraint under the
        perceived pose posterior. Selects the single minimum-expected-cost feasible plan.
        """
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        poses = self.scene_parts()
        if part not in poses:
            return None
        obs_mid, T_raw, _cov = poses[part]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if mid not in PARTS or PARTS[mid].get("kind") != "nut":
            return None
        if "fixture" not in poses:
            return None
        spec = PARTS[mid]
        af = float(spec["across_flats"])
        th = float(spec["thickness"])
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        n_table, d_table = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        rel_cov = self.relative_fixture_covariance(part, poses)
        T_nut_w = self.part_pose_world(T_raw).copy()
        p_nut = T_nut_w[:3, 3].copy()
        R_nut_raw = T_nut_w[:3, :3].copy()
        R_nut, ori_residual_rad = self._project_on_edge_nut_to_table_manifold(R_nut_raw, n_hat)
        T_nut_w[:3, :3] = R_nut
        a_w = R_nut[:, 2] / max(float(np.linalg.norm(R_nut[:, 2])), 1e-9)
        pts_local = part_hull_points(mid)
        has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
        q_cur = self.sim.q() if has_sim else None
        R_cur = self.current_tool_rotation() if has_sim else R_down_with_yaw(0.0)
        excluded = set(excluded_keys or ())
        seat_p = (seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
                  if (seat is not None and seat in FIXTURE_SEATS_LOCAL) else None)

        # Cache lookup keyed by quantized nut pose, seat, and excluded keys so perceive() stays fast.
        cache = getattr(self, "_edge_plan_cache", None)
        if cache is None:
            cache = {}
            self._edge_plan_cache = cache
        cache_key = (
            part, mid, seat,
            round(float(p_nut[0]), 3), round(float(p_nut[1]), 3), round(float(p_nut[2]), 3),
            round(float(a_w[0]), 2), round(float(a_w[1]), 2), round(float(a_w[2]), 2),
            round(float(ori_residual_rad), 2),
            tuple(sorted(excluded)),
        )
        if cache_key in cache:
            return cache[cache_key]

        raw_picks: list[dict] = []

        # --- Family 1: Opposite hex flats (width = across_flats) ---
        pre_hf_cmd = g2f_cmd_for_gap(af + 0.024)
        cls_hf_cmd = g2f_cmd_for_gap(max(0.004, af - GRASP_CONTACT_COMPRESSION_M))
        pre_hf_gap = gap_for_g2f_cmd(pre_hf_cmd)
        cls_hf_gap = gap_for_g2f_cmd(cls_hf_cmd)
        pad_c_hf = pad_centre_local(1.0, cls_hf_gap)
        z_lo_hf, z_hi_hf = float(pad_c_hf[2]) - 0.0325, float(pad_c_hf[2]) + 0.0325
        for k in range(3):
            u_loc = np.array([math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0), 0.0], dtype=np.float64)
            u_w = R_nut @ u_loc
            u_w /= max(float(np.linalg.norm(u_w)), 1e-9)
            if abs(float(np.dot(u_w, n_hat))) > 0.85:
                continue  # resting bottom/top flat pair
            v_w = np.cross(a_w, u_w)
            nv = float(np.linalg.norm(v_w))
            if nv < 1e-6:
                continue
            v_w /= nv
            if float(np.dot(v_w, -n_hat)) < 0.0:
                v_w = -v_w
            for sign_x in (-1.0, 1.0):
                x0 = sign_x * u_w
                for alpha_deg in (20.0, 30.0, 10.0, 35.0, 0.0):
                    for sign_a in ((1.0,) if alpha_deg == 0.0 else (1.0, -1.0)):
                        key = ("hex_flats", k, int(sign_x), int(round(alpha_deg * sign_a)))
                        if key in excluded:
                            continue
                        al = math.radians(alpha_deg)
                        z_t = math.cos(al) * v_w + (sign_a * math.sin(al)) * a_w
                        z_t /= max(float(np.linalg.norm(z_t)), 1e-9)
                        if float(np.dot(z_t, -n_hat)) < 0.45:
                            continue
                        y_t = np.cross(z_t, x0)
                        ny = float(np.linalg.norm(y_t))
                        if ny < 1e-6:
                            continue
                        y_t /= ny
                        x_t = np.cross(y_t, z_t)
                        R_pick = np.column_stack([x_t, y_t, z_t])
                        # Pull back along -z_t only as much as needed so open pads clear the estimated table plane.
                        # Table plane convention is n_hat · p + d_table = 0.
                        min_h = min(
                            float(np.min(b[0]["vertices"] @ n_hat) + d_table)
                            for b in pad_collision_boxes(p_nut, R_pick, pre_hf_gap)
                        )
                        pull_back = max(0.0, (0.005 - min_h) / max(float(np.dot(-z_t, n_hat)), 1e-6))
                        p_pick = p_nut - pull_back * z_t
                        T_pick = np.eye(4)
                        T_pick[:3, :3] = R_pick
                        T_pick[:3, 3] = p_pick
                        rel_pred = np.linalg.inv(T_pick) @ T_nut_w
                        pts_tool = pts_local @ rel_pred[:3, :3].T + rel_pred[:3, 3]
                        flat_pts = pts_tool[np.abs(pts_tool[:, 0]) >= 0.45 * af]
                        if len(flat_pts) < 2:
                            continue
                        ov_z = max(0.0, min(float(flat_pts[:, 2].max()), z_hi_hf)
                                   - max(float(flat_pts[:, 2].min()), z_lo_hf))
                        if ov_z < max(0.0045, 0.13 * af):
                            continue
                        p_pre = p_pick - 0.075 * z_t
                        p_high = p_pre + 0.10 * n_hat
                        rot_pick = rotation_angle_between(R_cur, R_pick)
                        cam_up_pen = 0.0 if float(np.dot(-x_t, n_hat)) >= 0.0 else 0.4
                        raw_picks.append({
                            "mode": "hex_flats", "key": key, "width": af,
                            "pre_cmd": pre_hf_cmd, "close_cmd": cls_hf_cmd,
                            "pre_gap": pre_hf_gap, "close_gap": cls_hf_gap,
                            "R_pick": R_pick, "p_pick": p_pick, "p_pre": p_pre, "p_high": p_high,
                            "rel_pred": rel_pred, "ov_z": ov_z, "pull_back": pull_back,
                            "rot_pick": rot_pick, "sort_key": (cam_up_pen, -ov_z, rot_pick),
                        })

        # --- Family 2: End faces (width = thickness) ---
        pre_ef_cmd = g2f_cmd_for_gap(th + 0.024)
        cls_ef_cmd = g2f_cmd_for_gap(max(0.004, th - GRASP_CONTACT_COMPRESSION_M))
        pre_ef_gap = gap_for_g2f_cmd(pre_ef_cmd)
        cls_ef_gap = gap_for_g2f_cmd(cls_ef_cmd)
        a_h = a_w - float(np.dot(a_w, n_hat)) * n_hat
        na_h = float(np.linalg.norm(a_h))
        if na_h > 1e-4:
            a_h /= na_h
            for sign_x in (1.0, -1.0):
                key = ("end_faces", 0, int(sign_x), 0)
                if key in excluded:
                    continue
                x_t = sign_x * a_h
                z_t = -n_hat
                y_t = np.cross(z_t, x_t)
                y_t /= max(float(np.linalg.norm(y_t)), 1e-9)
                x_t = np.cross(y_t, z_t)
                R_pick = np.column_stack([x_t, y_t, z_t])
                p_pick = p_nut + 0.003 * n_hat
                p_pre = p_pick + 0.08 * n_hat
                p_high = p_pick + 0.15 * n_hat
                T_pick = np.eye(4)
                T_pick[:3, :3] = R_pick
                T_pick[:3, 3] = p_pick
                rel_pred = np.linalg.inv(T_pick) @ T_nut_w
                rot_pick = rotation_angle_between(R_cur, R_pick)
                raw_picks.append({
                    "mode": "end_faces", "key": key, "width": th,
                    "pre_cmd": pre_ef_cmd, "close_cmd": cls_ef_cmd,
                    "pre_gap": pre_ef_gap, "close_gap": cls_ef_gap,
                    "R_pick": R_pick, "p_pick": p_pick, "p_pre": p_pre, "p_high": p_high,
                    "rel_pred": rel_pred, "ov_z": min(af, 0.0325), "pull_back": 0.0,
                    "rot_pick": rot_pick, "sort_key": (0.0, -min(af, 0.0325), rot_pick),
                })

        # Filter pick candidates: IK + limits + MuJoCo penetration + exact chance-constrained swept clearance.
        hf_raw = sorted([c for c in raw_picks if c["mode"] == "hex_flats"], key=lambda c: c["sort_key"])
        ef_raw = sorted([c for c in raw_picks if c["mode"] == "end_faces"], key=lambda c: c["sort_key"])
        feasible_picks: list[dict] = []
        cand_log = getattr(self, "grasp_candidate_log", None)
        edge_log_entries: list[dict] | None = [] if cand_log is not None else None

        def _record_edge(cand: dict, rejected_by: str | None, margin_m: float | None,
                         prob: float | None = None) -> None:
            if edge_log_entries is None:
                return
            R_p = cand["R_pick"]
            yaw_r = float(math.atan2(float(R_p[1, 0]), float(R_p[0, 0])))
            pitch_d = float(math.degrees(math.acos(max(-1.0, min(1.0, float(-R_p[2, 2]))))))
            edge_log_entries.append({
                "mode": cand["mode"], "key": list(cand["key"]),
                "yaw_rad": yaw_r, "yaw_deg": float(math.degrees(yaw_r)), "pitch_deg": pitch_d,
                **self._candidate_geom_record(cand["p_pick"], R_p),
                "rejected_by": rejected_by,
                "margin_m": (None if margin_m is None else float(margin_m)),
                "collision_probability": (None if prob is None else float(prob)),
                "tray_ok": None,
                "rank_tuple": [float(v) for v in cand["sort_key"]],
                "chosen": False,
            })

        def _pick_feasible(cand: dict) -> bool:
            R_p = cand["R_pick"]
            p_p, p_pre, p_hi = cand["p_pick"], cand["p_pre"], cand["p_high"]
            if has_sim:
                sols_p = ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_p, R_p)), q_cur)
                q_p = None
                had_lim_p = False
                best_pen_p = float("-inf")
                for qs in sols_p:
                    if not robot_limits_ok(qs):
                        continue
                    had_lim_p = True
                    pen, _ = mujoco_fixture_robot_penetration(qs, fpose, cand["pre_cmd"], table_plane=tplane)
                    if pen > best_pen_p:
                        best_pen_p = float(pen)
                    if pen < 0.0:
                        continue
                    q_p = qs
                    break
                if q_p is None:
                    _record_edge(cand, "mujoco_penetration" if had_lim_p else "ik_limits",
                                 best_pen_p if had_lim_p else None)
                    return False
                sols_pre = ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_pre, R_p)), q_p)
                pre_ok = False
                had_lim_pre = False
                best_pen_pre = float("-inf")
                for qs in sols_pre:
                    if not robot_limits_ok(qs):
                        continue
                    had_lim_pre = True
                    pen_pre = mujoco_fixture_robot_penetration(qs, fpose, cand["pre_cmd"], table_plane=tplane)[0]
                    if pen_pre > best_pen_pre:
                        best_pen_pre = float(pen_pre)
                    if pen_pre == 0.0:
                        pre_ok = True
                        break
                if not pre_ok:
                    _record_edge(cand, "mujoco_penetration" if had_lim_pre else "ik_limits",
                                 best_pen_pre if had_lim_pre else None)
                    return False
                cand["q_pick"] = q_p
            ch_hi = chance_swept_fixture_clearance(
                p_hi, R_p, p_pre, R_p, fx, fyaw, cand["pre_gap"],
                covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
            if not ch_hi["feasible"]:
                _record_edge(cand, "swept_clearance", ch_hi["clearance"], ch_hi["probability"])
                return False
            ch_desc = chance_swept_fixture_clearance(
                p_pre, R_p, p_p, R_p, fx, fyaw, cand["pre_gap"],
                covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
            if not ch_desc["feasible"]:
                _record_edge(cand, "swept_clearance", ch_desc["clearance"], ch_desc["probability"])
                return False
            cand["pick_prob"] = float(max(ch_hi["probability"], ch_desc["probability"]))
            cand["pick_clearance"] = float(min(ch_hi["clearance"], ch_desc["clearance"]))
            _record_edge(cand, None, cand["pick_clearance"], cand["pick_prob"])
            return True

        hf_kept = 0
        for cand in hf_raw:
            if hf_kept >= 6:
                break
            if _pick_feasible(cand):
                feasible_picks.append(cand)
                hf_kept += 1
        ef_kept = 0
        for cand in ef_raw:
            if ef_kept >= 2:
                break
            if _pick_feasible(cand):
                feasible_picks.append(cand)
                ef_kept += 1

        if not feasible_picks:
            if cand_log is not None and edge_log_entries is not None:
                cand_log.append({
                    "t": float(self._sim_time()), "primitive": "plan_edge_nut_grasp",
                    "part": part, "part_class": mid, "candidates": edge_log_entries,
                })
            cache[cache_key] = None
            return None

        # Find clear tabletop drop spots away from fixture and other perceived table objects.
        other_xy = [
            self._world_pos(T_o)[:2]
            for oid, (_m_o, T_o, _c_o) in poses.items()
            if oid not in ("fixture", part)
        ]
        drop_spots: list[np.ndarray] = []
        if (obb_xy_distance(p_nut[:2], fx, fyaw) >= 0.14
                and not any(float(np.linalg.norm(p_nut[:2] - oxy)) < 0.09 for oxy in other_xy)):
            drop_spots.append(p_nut[:2].copy())
        grid_spots: list[np.ndarray] = []
        for sx in (0.48, 0.56, 0.64):
            for sy in (-0.30, -0.22, -0.38, 0.22, 0.30):
                dxy = np.array([sx, sy], dtype=np.float64)
                if obb_xy_distance(dxy, fx, fyaw) < 0.14:
                    continue
                if any(float(np.linalg.norm(dxy - oxy)) < 0.09 for oxy in other_xy):
                    continue
                grid_spots.append(dxy)
        grid_spots.sort(key=lambda dxy: float(np.linalg.norm(dxy - p_nut[:2])))
        drop_spots.extend(grid_spots[:3])
        drop_spots = drop_spots[:4]

        plans: list[dict] = []
        REGRASP_AND_SEAT_TIME = 16.0

        for cand in feasible_picks:
            rel_pred = cand["rel_pred"]
            part_rel = (rel_pred[:3, :3].copy(), rel_pred[:3, 3].copy())
            pick_time = 4.5 + cand["rot_pick"] / ROTATION_RATE_RAD_S
            contact_pen = max(0.0, 0.014 - float(cand["ov_z"])) * 350.0
            q_seed = cand.get("q_pick", q_cur)

            # --- Strategy (a): direct_seat (hex_flats only) ---
            if cand["mode"] == "hex_flats" and seat_p is not None:
                rot_cands = self._nut_seating_rotations_from_rel(rel_pred[:3, :3], fyaw, tplane)
                rel_gap_s = af + 0.022
                rel_cmd_s = g2f_cmd_for_gap(rel_gap_s)
                min_za = max(0.010, round(0.5 * th + 0.004, 4))
                z_lvls = (min_za, max(min_za, 0.018), max(min_za + 0.006, 0.022))
                best_seat = None
                for z_ab in z_lvls:
                    for yaw_s, R_s in rot_cands:
                        p_s_desc = seat_p + z_ab * n_hat - R_s @ rel_pred[:3, 3]
                        p_s_hi = p_s_desc + 0.15 * n_hat
                        if has_sim:
                            sols_s = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_s_desc, R_s)), q_seed)
                            q_sd = next(
                                (qs for qs in sols_s
                                 if robot_limits_ok(qs) and abs(float(qs[2])) <= 2.45
                                 and mujoco_fixture_robot_penetration(qs, fpose, cand["close_cmd"], table_plane=tplane)[0] == 0.0
                                 and mujoco_fixture_robot_penetration(qs, fpose, rel_cmd_s, table_plane=tplane)[0] == 0.0),
                                None,
                            )
                            if q_sd is None:
                                continue
                            sols_sh = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_s_hi, R_s)), q_sd)
                            if not any(
                                robot_limits_ok(qs) and abs(float(qs[2])) <= 2.45
                                and mujoco_fixture_robot_penetration(qs, fpose, cand["close_cmd"], table_plane=tplane)[0] == 0.0
                                for qs in sols_sh
                            ):
                                continue
                        ch_s = chance_swept_fixture_clearance(
                            p_s_hi, R_s, p_s_desc, R_s, fx, fyaw, cand["close_gap"], mid,
                            part_rel=part_rel, covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
                        if not ch_s["feasible"]:
                            continue
                        ch_so = chance_swept_fixture_clearance(
                            p_s_desc, R_s, p_s_desc, R_s, fx, fyaw, rel_gap_s,
                            covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
                        if not ch_so["feasible"]:
                            continue
                        rot_reor = rotation_angle_between(cand["R_pick"], R_s)
                        p_s_prob = float(max(ch_s["probability"], ch_so["probability"]))
                        # Direct pocket entry needs tight angular alignment (<~3 deg), whereas
                        # place_flat lands into gravity's ~59 deg flat-face self-righting cone.
                        # When the perceived on-edge pose deviates strongly from the physical
                        # tabletop-resting manifold, include that orientation-ambiguity risk in
                        # direct_seat's expected cost so the planner chooses place_flat.
                        ori_risk_pen = 30.0 * max(0.0, (ori_residual_rad - 0.18) / 0.10)
                        cost_a = (pick_time + 2.0 + rot_reor / ROTATION_RATE_RAD_S + 6.0
                                  + contact_pen + ori_risk_pen
                                  + 1000.0 * (cand["pick_prob"] + p_s_prob))
                        if best_seat is None or cost_a < best_seat["expected_cost"]:
                            best_seat = {
                                **cand, "strategy": "direct_seat", "seat": seat,
                                "R_target": R_s, "seat_z_above": z_ab,
                                "seat_prob": p_s_prob, "expected_cost": float(cost_a),
                            }
                    if best_seat is not None:
                        break
                if best_seat is not None:
                    plans.append(best_seat)

            # --- Strategy (b): place_flat on clear tabletop + standard flat pick & seat ---
            rel_gap_b = (af + 0.022) if cand["mode"] == "hex_flats" else (th + 0.016)
            rel_cmd_b = g2f_cmd_for_gap(rel_gap_b)
            best_place = None
            for dxy in drop_spots:
                tbl_z = self.table_z_at(dxy)
                pl_rot_cands: list[tuple[np.ndarray, float]] = []
                if cand["mode"] == "hex_flats":
                    for sign_z in (-1.0, 1.0):
                        nz = sign_z * n_hat
                        for deg in (0, 60, 120, 180, 240, 300):
                            ang = math.radians(deg)
                            nx0 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                            nx = nx0 - float(np.dot(nx0, n_hat)) * n_hat
                            nx /= max(float(np.linalg.norm(nx)), 1e-9)
                            ny = np.cross(nz, nx)
                            ny /= max(float(np.linalg.norm(ny)), 1e-9)
                            R_pl = np.column_stack([nx, ny, nz]) @ rel_pred[:3, :3].T
                            if float(np.dot(R_pl[:, 2], -n_hat)) < 0.05 or abs(float(np.dot(R_pl[:, 0], n_hat))) > 0.35:
                                continue
                            pl_rot_cands.append((R_pl, 0.0))
                else:
                    # end_faces: nut hole axis is along tool_x. Pitch tool_z downward by beta (25..35 deg)
                    # with -tool_x (wrist camera) pointing upward so gripper body & camera clear the table
                    # while nut tilt (beta <= 35 deg) remains well inside the ~59 deg flat stability cone.
                    for beta_deg in (25.0, 30.0, 35.0):
                        b = math.radians(beta_deg)
                        for deg in (0, 60, 120, 180, 240, 300):
                            ang = math.radians(deg)
                            h0 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                            h = h0 - float(np.dot(h0, n_hat)) * n_hat
                            h /= max(float(np.linalg.norm(h)), 1e-9)
                            z_t = math.cos(b) * h + math.sin(b) * (-n_hat)
                            x_t = -math.sin(b) * h + math.cos(b) * (-n_hat)
                            y_t = np.cross(z_t, x_t)
                            y_t /= max(float(np.linalg.norm(y_t)), 1e-9)
                            x_t = np.cross(y_t, z_t)
                            pl_rot_cands.append((np.column_stack([x_t, y_t, z_t]), beta_deg))
                for R_pl, beta_deg in pl_rot_cands:
                    if cand["mode"] == "hex_flats":
                        pts_pl = pts_local @ (R_pl @ rel_pred[:3, :3]).T + R_pl @ rel_pred[:3, 3]
                        min_nut_dz = float(np.min(pts_pl @ n_hat))
                        min_pad_dz = min(
                            float(np.min(b[0]["vertices"] @ n_hat))
                            for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
                        )
                        base_pinch_z = max(tbl_z - min_nut_dz + 0.005, tbl_z - min_pad_dz + 0.004)
                        z_offsets = (0.0, 0.025, 0.055)
                    else:
                        min_pad_dz = min(
                            float(np.min(b[0]["vertices"] @ n_hat))
                            for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
                        )
                        base_pinch_z = tbl_z - min_pad_dz + 0.006
                        z_offsets = (0.0, 0.025)
                    p_pl = None
                    p_pl_hi = None
                    for dz_off in z_offsets:
                        cand_p_pl = np.array([float(dxy[0]), float(dxy[1]), float(base_pinch_z + dz_off)],
                                             dtype=np.float64)
                        cand_p_hi = cand_p_pl + 0.14 * n_hat
                        cand_p_ret = (cand_p_pl - 0.065 * R_pl[:, 2]) if cand["mode"] == "end_faces" else cand_p_hi
                        if has_sim:
                            sols_pl = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cand_p_pl, R_pl)), q_seed)
                            q_pl = next(
                                (qs for qs in sols_pl
                                 if robot_limits_ok(qs)
                                 and mujoco_fixture_robot_penetration(qs, fpose, cand["close_cmd"], table_plane=tplane)[0] == 0.0
                                 and mujoco_fixture_robot_penetration(qs, fpose, rel_cmd_b, table_plane=tplane)[0] == 0.0),
                                None,
                            )
                            if q_pl is None:
                                continue
                            if cand["mode"] == "end_faces":
                                sols_ret = ur_ik.nearest_branch(
                                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cand_p_ret, R_pl)), q_pl)
                                if not any(
                                    robot_limits_ok(qs)
                                    and mujoco_fixture_robot_penetration(qs, fpose, rel_cmd_b, table_plane=tplane)[0] == 0.0
                                    for qs in sols_ret
                                ):
                                    continue
                        p_pl = cand_p_pl
                        p_pl_hi = cand_p_hi
                        break
                    if p_pl is None:
                        continue
                    ch_pl = chance_swept_fixture_clearance(
                        p_pl_hi, R_pl, p_pl, R_pl, fx, fyaw, cand["close_gap"], mid,
                        part_rel=part_rel, covariance=rel_cov, fixture_pose=fpose, table_plane=tplane)
                    if not ch_pl["feasible"]:
                        continue
                    rot_reor = rotation_angle_between(cand["R_pick"], R_pl)
                    cost_b = (pick_time + 2.0 + rot_reor / ROTATION_RATE_RAD_S + 5.0
                              + REGRASP_AND_SEAT_TIME + contact_pen + 0.02 * beta_deg
                              + 1000.0 * (cand["pick_prob"] + float(ch_pl["probability"])))
                    if best_place is None or cost_b < best_place["expected_cost"]:
                        best_place = {
                            **cand, "strategy": "place_flat", "seat": seat,
                            "drop_xy": dxy.copy(), "R_target": R_pl, "p_place": p_pl,
                            "release_gap": rel_gap_b, "release_cmd": rel_cmd_b,
                            "place_beta_deg": float(beta_deg),
                            "place_prob": float(ch_pl["probability"]),
                            "expected_cost": float(cost_b),
                        }
                if best_place is not None:
                    break
            if best_place is not None:
                plans.append(best_place)

        if not plans:
            if cand_log is not None and edge_log_entries is not None:
                cand_log.append({
                    "t": float(self._sim_time()), "primitive": "plan_edge_nut_grasp",
                    "part": part, "part_class": mid, "candidates": edge_log_entries,
                })
            cache[cache_key] = None
            return None
        best = min(plans, key=lambda p: float(p["expected_cost"]))
        if cand_log is not None and edge_log_entries is not None:
            best_key = list(best["key"])
            for item in edge_log_entries:
                if item.get("key") == best_key and item["rejected_by"] is None:
                    item["chosen"] = True
                    item["expected_cost"] = float(best["expected_cost"])
                    item["strategy"] = best["strategy"]
                    break
            cand_log.append({
                "t": float(self._sim_time()), "primitive": "plan_edge_nut_grasp",
                "part": part, "part_class": mid, "candidates": edge_log_entries,
            })
        best["evaluated_options"] = [
            {"mode": p["mode"], "strategy": p["strategy"], "cost": round(float(p["expected_cost"]), 2),
             "ov_z_mm": round(float(p["ov_z"]) * 1000.0, 1)}
            for p in sorted(plans, key=lambda x: float(x["expected_cost"]))[:6]
        ]
        best["ori_residual_deg"] = round(math.degrees(ori_residual_rad), 2)
        best["R_nut_stable"] = R_nut.copy()
        # Reference expected cost of stochastic topple (8s push / 0.72 first-push rate + 16s regrasp/seat
        # + stochastic re-association/recovery overhead ~ 9s => ~36.1s). Logged for audit comparison.
        best["topple_reference_cost"] = 36.1
        cache[cache_key] = best
        return best

    def grasp_reorient_edge_nut(self, part: str, seat: str | None = None,
                                part_class: str | None = None,
                                excluded_keys: set[tuple] | None = None) -> bool:
        """Deterministic 6-DoF grasp-and-reorient for an on-edge nut.

        Uses the unified `plan_edge_nut_grasp` planner to choose between opposite-hex-flats and
        end-faces grasps and between (a) direct pocket seating (`Holding(part, flat_nut)`) and
        (b) placing flat on clear tabletop for re-grasp (`Posture(part, flat)`).
        """
        from scipy.spatial.transform import Rotation  # noqa: PLC0415
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        poses = self.scene_parts()
        if part not in poses:
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "failure": "part unobserved"})
            return False
        obs_mid = poses[part][0]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if mid not in PARTS or PARTS[mid].get("kind") != "nut":
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut",
                                "failure": f"invalid nut class {mid!r}"})
            return False
        plan_choice = self.plan_edge_nut_grasp(part, seat=seat, part_class=mid, excluded_keys=excluded_keys)
        if plan_choice is None:
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut",
                                "failure": "no clearance-feasible edge grasp"})
            return False

        self._set_held_class_prior_for_part(part)
        reference = self.capture_visible_table_reference(part)
        mode = plan_choice["mode"]
        strategy = plan_choice["strategy"]
        R_pick = plan_choice["R_pick"]
        p_pick = plan_choice["p_pick"]
        p_pre = plan_choice["p_pre"]
        p_high = plan_choice["p_high"]
        pre_cmd = float(plan_choice["pre_cmd"])
        from brain.perception.tracker_model import close_cmd_for_contact_width  # noqa: PLC0415
        edge_contact_w = (float(PARTS[mid]["thickness"]) if mode == "end_faces"
                          else float(PARTS[mid]["across_flats"]))
        close_cmd = close_cmd_for_contact_width(edge_contact_w)
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_table, _d_table = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        rel_cov = self.relative_fixture_covariance(part, poses)
        z0 = float(self._world_pos(poses[part][1])[2])

        def _cleanup_open():
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.hold_gripper(1.0, 0.8, until=lambda: float(self.sim.gripper()) >= 0.8)

        # 1. Move to high approach -> pre-grasp -> grasp pinch along finger axis.
        # Empty-handed high approach uses fixture_cov (not part_cov + fixture_cov).
        fixture_cov_edge = poses.get("fixture", (None, None, None))[2]
        m_hi = self._move_pinch_or_ik(p_high, R_pick, pre_cmd, fpose, tplane, pos_tol=0.008, ori_tol=0.08,
                                      max_lin=0.24, uncertainty_cov=fixture_cov_edge)
        if not m_hi.ok:
            _cleanup_open()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "plan_key": list(plan_choice["key"]),
                                "failure": "edge approach high failed", "reason": m_hi.reason})
            return False
        m_pre = self.move_pinch_checked(p_pre, R_pick, pre_cmd, 0.005, 0.06, 0.16, uncertainty_cov=rel_cov)
        if not m_pre.ok:
            _cleanup_open()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "plan_key": list(plan_choice["key"]),
                                "failure": "edge pre-grasp failed", "reason": m_pre.reason})
            return False
        T_edge_init = self.part_pose_world(poses[part][1])
        edge_offset = np.asarray(p_pick, dtype=np.float64) - T_edge_init[:3, 3]
        yaw_init = math.atan2(float(T_edge_init[1, 0]), float(T_edge_init[0, 0]))
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _edge_target_fn(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dy = math.atan2(float(Tw[1, 0]), float(Tw[0, 0])) - yaw_init
            R_dy = rz(dy)
            return Tw[:3, 3] + R_dy @ edge_offset, R_dy @ R_pick

        m_desc, servo_info = self.servo_descent_to_grasp(
            part, mid, T_edge_init,
            _edge_target_fn,
            pre_cmd, rel_cov=rel_cov, pos_tol=PINCH_POSE_ALLOWANCE_M, ori_tol=0.05, bias_xy=bias_xy,
        )
        if not m_desc.ok:
            _cleanup_open()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "plan_key": list(plan_choice["key"]),
                                "failure": "edge descent failed", "reason": m_desc.reason})
            return False

        # 2. Close jaws and run Checkpoint 1 (stall gap + wrist visual presence).
        T_edge_close = np.asarray(servo_info.get("T_final_world", T_edge_init), dtype=np.float64).copy()
        T_edge_close[:3, :3] = np.asarray(plan_choice.get("R_nut_stable", T_edge_init[:3, :3]), dtype=np.float64)
        self.start_grasp_tracking(part, reference={"pose": T_edge_close, "covariance": poses[part][2]})
        tr_init = self.grasp_tracking.get(part)
        if tr_init is not None and "rel" in tr_init:
            T_tool_init = self.tool_pose_world()
            R_tool_init = T_tool_init[:3, :3]
            R_nut_stab, ori_res_pre = self._project_on_edge_nut_to_table_manifold(T_edge_close[:3, :3], n_hat)
            rel_stab = np.linalg.inv(T_tool_init) @ T_edge_close
            rel_R = R_tool_init.T @ R_nut_stab
            if mode == "hex_flats":
                z_t_loc = np.array([0.0, float(rel_R[1, 2]), float(rel_R[2, 2])], dtype=np.float64)
                nz_loc = float(np.linalg.norm(z_t_loc))
                if nz_loc > 1e-6:
                    z_t_loc /= nz_loc
                    R_align_jaw, _ = Rotation.align_vectors([z_t_loc], [rel_R[:, 2]])
                    rel_R = R_align_jaw.as_matrix() @ rel_R
            rel_stab[:3, :3] = rel_R
            tr_init["rel"] = rel_stab
            tr_init["pre_closure_rel"] = rel_stab.copy()
            tr_init["pre_closure_ori_residual_rad"] = float(
                max(ori_res_pre, math.radians(float(plan_choice.get("ori_residual_deg", 0.0))))
            )
        rel_edge_close = (np.asarray(tr_init["rel"], dtype=np.float64)
                          if tr_init is not None and "rel" in tr_init else plan_choice["rel_pred"])
        self.hold_gripper(close_cmd, 0.65)
        closed_at = self._sim_time()
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["motion_start_time"] = closed_at
            self.grasp_tracking[part]["close_cmd"] = float(close_cmd)
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if has_provider:
            self._wait_for_observation_after(closed_at)
            ckpt = self.verify_grasp_checkpoint(part, mid, edge_contact_w, close_cmd, rel_edge_close)
            if not ckpt["ok"]:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                    "strategy": strategy, "plan_key": list(plan_choice["key"]),
                                    "co_motion_verified": False, "grasp_checkpoint": ckpt,
                                    "failure": "empty_jaws_stall_gap",
                                    "regrasp_observation_ready": self.open_gripper_for_regrasp()})
                return False
        p_pick_now = np.asarray(servo_info.get("p_target", p_pick), dtype=np.float64)
        p_lift = np.array([float(p_pick_now[0]), float(p_pick_now[1]), max(float(p_pick_now[2]) + 0.18, 0.24)],
                          dtype=np.float64)
        lift_move = self.move_pinch_checked(p_lift, R_pick, close_cmd, 0.008, 0.08, 0.18,
                                            part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        if not lift_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "failure": "edge lift failed",
                                "reason": lift_move.reason,
                                "regrasp_observation_ready": self.open_gripper_for_regrasp()})
            return False
        lift_end = self._sim_time()
        if has_provider:
            ok_l, ckpt_l, _rel_fin = self._finish_checkpoint_lift(part, mid, edge_contact_w, close_cmd, rel_edge_close, lift_end)
            if not ok_l:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                    "strategy": strategy, "plan_key": list(plan_choice["key"]),
                                    "co_motion_verified": False, "grasp_checkpoint": ckpt_l,
                                    "failure": "dropped_during_lift",
                                    "regrasp_observation_ready": self.open_gripper_for_regrasp()})
                return False
        else:
            if not self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end):
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                return False
            tracked_pose = self.tracked_part_pose_world(part)
            z1 = float(tracked_pose[2, 3] if tracked_pose is not None else z0)
            if not (z1 > z0 + 0.025 and self.verify_grasp_co_motion(part)):
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.open_gripper_for_regrasp()
                return False

        # 3. Rotate the wrist in free space so the nut's hole axis becomes vertical, driven by the
        #    live held in-hand pose estimate (`tr["rel"]`).
        tr = self.grasp_tracking.get(part, {})
        rel_now = tr.get("rel")
        if rel_now is None:
            rel_now = self.grasp_evidence.get(part, {}).get("rel", plan_choice["rel_pred"])
        rel_now = np.asarray(rel_now, dtype=np.float64)
        p_reor = np.array([float(p_lift[0]), float(p_lift[1]), max(float(p_lift[2]), 0.28)], dtype=np.float64)
        R_cur_now = self.current_tool_rotation()
        q_now = self.sim.q() if hasattr(self.sim, "q") else None
        poses_now = self.scene_parts()
        rel_cov = self.relative_fixture_covariance(part, poses_now, part_class=mid)

        if strategy == "direct_seat" and seat is not None:
            # Choose best vertical-axis direct-seat orientation from the live in-hand `rel_now`,
            # preferring orientations that are also chance-feasible directly over `seat`.
            seat_p_live = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
            pre_s = self.seat_release_motion(part, mid, seat_p_live, fyaw + math.pi / 2.0,
                                             fx, fyaw, close_cmd, rel_cov, fpose,
                                             table_plane=tplane)
            rot_cands = self._nut_seating_rotations_from_rel(rel_now[:3, :3], fyaw, tplane)
            rot_cands.sort(key=lambda yr: rotation_angle_between(R_cur_now, yr[1]))
            if pre_s is not None:
                rot_cands = [(float(pre_s["yaw"]), np.asarray(pre_s["R"], dtype=np.float64))] + rot_cands
            R_reor = rot_cands[0][1] if rot_cands else plan_choice["R_target"]
            reor_move = MoveResult(False, float("inf"), float("inf"), "no reachable reorient q")
            part_rel_live = (rel_now[:3, :3].copy(), rel_now[:3, 3].copy())
            if q_now is not None:
                xy_cands = (
                    np.asarray(p_reor[:2], dtype=np.float64),
                    0.5 * (np.asarray(p_reor[:2], dtype=np.float64) + np.asarray(seat_p_live[:2], dtype=np.float64)),
                    np.asarray(seat_p_live[:2], dtype=np.float64),
                )
                for xy_try in xy_cands:
                    for z_try in (float(p_reor[2]), max(float(p_reor[2]) + 0.06, 0.34)):
                        p_try = np.array([float(xy_try[0]), float(xy_try[1]), z_try], dtype=np.float64)
                        for _y_r, R_cand in (rot_cands or [(0.0, R_reor)]):
                            sols_r = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_try, R_cand)), q_now)
                            q_r = None
                            for qs in sols_r:
                                if not robot_limits_ok(qs) or abs(float(qs[2])) > 2.45:
                                    continue
                                if not all(robot_limits_ok(q_now + s * (qs - q_now)) for s in (0.25, 0.5, 0.75, 1.0)):
                                    continue
                                if fpose is not None and any(
                                    mujoco_fixture_robot_penetration(
                                        q_now + s_wp * (qs - q_now), fpose, close_cmd,
                                        table_plane=tplane, check_self=True)[0] < 0.0
                                    for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
                                ):
                                    continue
                                jp_r = self._joint_path_chance_clearance(
                                    q_now, qs, close_cmd, fx, fyaw, part_class=mid, part_rel=part_rel_live,
                                    covariance=rel_cov, fixture_pose=fpose, table_plane=tplane, n_segments=6)
                                if jp_r["feasible"]:
                                    q_r = qs
                                    break
                            if q_r is None:
                                continue
                            reor_move = self.move_to_q_checked(
                                q_r, close_cmd, part_class=mid, part_name=part, uncertainty_cov=rel_cov)
                            if reor_move.ok:
                                R_reor = R_cand
                                break
                        if reor_move.ok:
                            break
                    if reor_move.ok:
                        break
            else:
                reor_move = self.move_pinch_checked(p_reor, R_reor, close_cmd, 0.008, 0.08, 0.18,
                                                    part_class=mid, part_name=part, uncertainty_cov=rel_cov)
            reor_end = self._sim_time()
            if not reor_move.ok:
                # Never leave an un-reoriented nut held when direct_seat reorientation fails.
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.open_gripper_for_regrasp()
            elif tr is not None:
                self.collect_grasp_observations(part, minimum_samples=1, after_time=reor_end, max_exposures=1)
                reor_samples = [x for x in tr.get("samples", [])
                                if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
                                and not x.get("ood_held_nut_ori")
                                and float(x.get("exposure_time", float("-inf"))) >= reor_end - 1e-9]
                if reor_samples and isinstance(tr.get("rel"), np.ndarray):
                    rels_r = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in reor_samples]
                    tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rels_r], axis=0)
                    fused_r = symmetry_medoid_rotation([x[:3, :3] for x in rels_r], mid)
                    if fused_r is not None:
                        tr["rel"][:3, :3] = fused_r
                    if part in self.grasp_evidence:
                        self.grasp_evidence[part]["rel"] = tr["rel"].copy()
                    self.update_grasp_covariance(part)
            self.grasp_yaw = float(math.atan2(float(R_reor[1, 0]), float(R_reor[0, 0])))
            self.events.append({
                "part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                "strategy": strategy, "seat": seat, "ok": bool(reor_move.ok),
                "plan_key": list(plan_choice["key"]),
                "expected_cost": float(plan_choice["expected_cost"]),
                "topple_reference_cost": float(plan_choice.get("topple_reference_cost", 36.1)),
                "evaluated_options": plan_choice.get("evaluated_options", []),
                "co_motion_verified": True, "reorient_ok": bool(reor_move.ok),
                "reorient_reason": reor_move.reason,
            })
            return bool(reor_move.ok)

        # --- Strategy (b): place_flat on clear tabletop ---
        drop_xy = np.asarray(plan_choice["drop_xy"], dtype=np.float64)
        R_pl = np.asarray(plan_choice["R_target"], dtype=np.float64)
        if mode == "hex_flats":
            # Recompute R_pl from live measured `rel_now` so in-hand slip is corrected before placing flat.
            R_nut_des = R_pl @ plan_choice["rel_pred"][:3, :3]
            nz_des = n_hat if float(np.dot(R_nut_des[:, 2], n_hat)) >= 0.0 else -n_hat
            nx_des = R_nut_des[:, 0] - float(np.dot(R_nut_des[:, 0], n_hat)) * n_hat
            nx_des /= max(float(np.linalg.norm(nx_des)), 1e-9)
            ny_des = np.cross(nz_des, nx_des)
            ny_des /= max(float(np.linalg.norm(ny_des)), 1e-9)
            R_pl = np.column_stack([nx_des, ny_des, nz_des]) @ rel_now[:3, :3].T
        rel_gap_b = float(plan_choice["release_gap"])
        rel_cmd_b = float(plan_choice["release_cmd"])
        tbl_z = self.table_z_at(drop_xy)
        if mode == "hex_flats":
            pts_pl = part_hull_points(mid) @ (R_pl @ rel_now[:3, :3]).T + R_pl @ rel_now[:3, 3]
            min_nut_dz = float(np.min(pts_pl @ n_hat))
            min_pad_dz = min(
                float(np.min(b[0]["vertices"] @ n_hat))
                for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
            )
            pinch_z = max(tbl_z - min_nut_dz + 0.005, tbl_z - min_pad_dz + 0.004)
        else:
            min_pad_dz = min(
                float(np.min(b[0]["vertices"] @ n_hat))
                for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
            )
            pinch_z = tbl_z - min_pad_dz + 0.006
        p_pl = np.array([float(drop_xy[0]), float(drop_xy[1]), float(pinch_z)], dtype=np.float64)
        p_pl_hi = p_pl + 0.14 * n_hat

        # Reorient in joint space to high above drop_xy, then descend cleanly and release flat.
        pl_hi_move = MoveResult(False, float("inf"), float("inf"), "no reachable place_flat high q")
        if q_now is not None:
            sols_ph = ur_ik.nearest_branch(
                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_pl_hi, R_pl)), q_now)
            q_ph = next(
                (qs for qs in sols_ph
                 if robot_limits_ok(qs)
                 and (fpose is None or mujoco_fixture_robot_penetration(qs, fpose, close_cmd, table_plane=tplane)[0] == 0.0)),
                None,
            )
            if q_ph is not None:
                pl_hi_move = self.move_to_q_checked(
                    q_ph, close_cmd, part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        if not pl_hi_move.ok:
            pl_hi_move = self.move_pinch_checked(p_pl_hi, R_pl, close_cmd, 0.010, 0.10, 0.18,
                                                 part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        if not pl_hi_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.open_gripper_for_regrasp()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "failure": "place_flat high move failed",
                                "reason": pl_hi_move.reason})
            return False
        pl_desc = self.move_pinch_checked(p_pl, R_pl, close_cmd, 0.006, 0.08, 0.12,
                                          part_class=mid, part_name=part, uncertainty_cov=rel_cov)
        if not pl_desc.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.open_gripper_for_regrasp()
            self.events.append({"part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
                                "strategy": strategy, "failure": "place_flat descent failed",
                                "reason": pl_desc.reason})
            return False
        self.grasp_tracking.get(part, {})["active"] = False
        self._clear_held_class_prior()
        z_ret_flat = float(self.table_z_at(drop_xy)) + 0.18
        if mode == "end_faces":
            # Partial open so lower pad clears table, slide lower pad horizontally out from under
            # the flat nut, then open fully and lift clear of side-camera sightlines.
            self.hold_gripper(rel_cmd_b, 0.45)
            p_slide = p_pl - 0.065 * R_pl[:, 2]
            self.move_pinch_checked(p_slide, R_pl, rel_cmd_b, 0.010, 0.10, 0.14)
            self.hold_gripper(1.0, 0.45)
            p_ret_ef = p_slide + 0.18 * n_hat
            p_ret_ef[2] = max(float(p_ret_ef[2]), z_ret_flat)
            self.move_pinch_checked(p_ret_ef, R_pl, 1.0, 0.012, 0.12, 0.20)
        else:
            self.hold_gripper(1.0, 0.55)
            p_ret_hf = np.asarray(p_pl_hi, dtype=np.float64).copy()
            p_ret_hf[2] = max(float(p_ret_hf[2]), z_ret_flat)
            self.move_pinch_checked(p_ret_hf, R_pl, 1.0, 0.012, 0.12, 0.20)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        settled_at = self._sim_time()
        fresh = self._wait_for_observation_after(settled_at + 1e-9)
        poses_after = self.scene_parts()
        post = self.nut_posture(poses_after[part][1]) if (fresh and part in poses_after) else "unobserved"
        if post == "unobserved":
            # Nut moved to drop_xy; check if newly associated track at drop_xy is flat.
            matches = [
                (float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)), pid, T_c)
                for pid, (m_c, T_c, _c_c) in poses_after.items()
                if m_c == mid and float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)) <= 0.10
            ]
            if matches:
                post = self.nut_posture(min(matches)[2])
            elif provider is not None:
                p_obs_flat = np.array([float(drop_xy[0]), float(drop_xy[1]), float(self.table_z_at(drop_xy)) + 0.015], dtype=np.float64)
                self.observe_bolt_axis_with_wrist(part, p_obs_flat, mid)
                fresh = True
                poses_after = self.scene_parts()
                if part in poses_after:
                    post = self.nut_posture(poses_after[part][1])
                else:
                    matches = [
                        (float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)), pid, T_c)
                        for pid, (m_c, T_c, _c_c) in poses_after.items()
                        if m_c == mid and float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)) <= 0.10
                    ]
                    if matches:
                        post = self.nut_posture(min(matches)[2])
        self.events.append({
            "part": part, "primitive": "grasp_reorient_edge_nut", "mode": mode,
            "strategy": strategy, "seat": seat, "posture_after": post,
            "expected_cost": float(plan_choice["expected_cost"]),
            "topple_reference_cost": float(plan_choice.get("topple_reference_cost", 36.1)),
            "evaluated_options": plan_choice.get("evaluated_options", []),
            "drop_xy": drop_xy.tolist(), "ok": bool(fresh and post == "flat"),
        })
        return bool(fresh and post == "flat")

    def pinch_pos_for_q(self, q: np.ndarray) -> np.ndarray:
        """Pinch position in tabletop coordinates for an arbitrary joint configuration."""
        T = ur_ik.fk_tcp(q)
        p = T[:3, 3] + T[:3, 2] * PINCH_BEYOND_TCP
        return p + np.array([0.0, 0.0, BASE_Z])

    def tool_rotation_for_q(self, q: np.ndarray) -> np.ndarray:
        return ur_ik.fk_tcp(q)[:3, :3] @ rz(math.pi / 2.0)

    def pinch_pos_world(self) -> np.ndarray:
        """Measured pinch position in tabletop coordinates for the current TCP pose."""
        return self.pinch_pos_for_q(self.sim.q())

    def pinch_z_world(self) -> float:
        return float(self.pinch_pos_world()[2])

    def _resolve_bolt_class_posterior(self, part: str, poses: dict | None = None) -> tuple[str | None, float]:
        """Combine live perceived class posterior with carried bound-instance class prior.

        Returns `(map_bolt_class, p_bolt)` without silently indexing non-bolt CAD fields when
        class identity flickers across incompatible fastener kinds (e.g. after staging).
        """
        poses = self.scene_parts() if poses is None else poses
        dist: dict[str, float] = {}
        scene = (self.sim.scene()
                 if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
                 else None)
        if scene is not None:
            obj = next((o for o in scene.objects if o.id == part), None)
            if obj is not None and getattr(obj, "class_distribution", None):
                dist = {str(k): max(float(v), 0.0) for k, v in obj.class_distribution.items() if str(k) in PARTS}
        if not dist and part in poses and poses[part][0] in PARTS:
            dist = {str(poses[part][0]): 1.0}
        bound_cls = getattr(self, "_bound_classes", {}).get(part)
        # Multiply live likelihood by the carried bound-instance class prior when both exist.
        if bound_cls in PARTS and dist:
            eps_prior = 1e-3
            posterior = {
                cls: prob * (1.0 if cls == bound_cls else eps_prior)
                for cls, prob in dist.items()
            }
            if sum(posterior.values()) > 0.0:
                dist = posterior
        elif bound_cls in PARTS and not dist:
            dist = {str(bound_cls): 1.0}
        total = sum(dist.values())
        if total <= 0.0:
            return None, 0.0
        norm_dist = {k: v / total for k, v in dist.items()}
        bolt_probs = {k: v for k, v in norm_dist.items() if PARTS[k].get("kind") == "bolt"}
        p_bolt = float(sum(bolt_probs.values()))
        if not bolt_probs or p_bolt < 0.5:
            return None, p_bolt
        map_bolt = max(bolt_probs, key=lambda k: bolt_probs[k])
        return map_bolt, p_bolt

    def _bolt_grasp_geometry(self, Tw: np.ndarray, mid: str) -> dict:
        """Unified 3D bolt pinch point, jaw width, approach yaw, and candidate pitches for lying or standing bolts."""
        spec = PARTS[mid]
        n_t, _ = self.table_plane_world()
        n_hat = n_t / max(float(np.linalg.norm(n_t)), 1e-9)
        ax = Tw[:3, 0] / max(float(np.linalg.norm(Tw[:3, 0])), 1e-9)
        s_n = float(np.dot(ax, n_hat))
        L = float(spec["length"])
        hh = float(spec["head_height"])
        af = float(spec["across_flats"])
        diam = float(spec["diameter"])
        ax_flat = ax - s_n * n_hat
        n_flat = float(np.linalg.norm(ax_flat))
        if abs(s_n) > 0.94:
            table_z = self.table_z_at(Tw[:2, 3])
            z_top = table_z + L + hh
            ax_xy = (ax_flat / n_flat) if n_flat > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            ax_xy = np.array([float(ax_xy[0]), float(ax_xy[1]), 0.0], dtype=np.float64)
            ax_xy /= max(float(np.linalg.norm(ax_xy)), 1e-9)
            base_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0])) + math.pi / 2.0
            if s_n < 0.0:
                # Standing head-down: pinch upper 25 mm along the 3D shaft centerline with straight-down jaws.
                pinch = Tw[:3, 3] - ax * (0.5 * (L + hh) - 0.025)
                pinch = np.array([float(pinch[0]), float(pinch[1]), max(float(pinch[2]), table_z + hh + 0.010)], dtype=np.float64)
                return {
                    "posture": "standing_head_down", "pinch": pinch, "yaw": base_yaw, "width": diam,
                    "axis_xy": ax_xy, "pitches": (0.0,), "high_dz": max(0.14, z_top + 0.10 - float(pinch[2])),
                }
            # Standing head-up: pinch top hex head.
            pinch = Tw[:3, 3] + ax * (0.5 * L)
            pinch = np.array([float(pinch[0]), float(pinch[1]), max(float(pinch[2]), table_z + 0.5 * hh)], dtype=np.float64)
            return {
                "posture": "standing_head_up", "pinch": pinch, "yaw": base_yaw, "width": af,
                "axis_xy": ax_xy, "pitches": (30.0, 35.0), "high_dz": 0.14,
            }
        head = Tw[:3, 3] + ax * (0.5 * L)
        min_head_z = self.table_z_at(head[:2]) + 0.5 * af
        if float(head[2]) < min_head_z:
            head = np.array([float(head[0]), float(head[1]), float(min_head_z)], dtype=np.float64)
        ax_xy = np.array([float(ax[0]), float(ax[1]), 0.0], dtype=np.float64)
        n_xy = float(np.linalg.norm(ax_xy))
        ax_xy = ax_xy / n_xy if n_xy > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        shaft_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0]))
        return {
            "posture": "lying", "pinch": head, "yaw": shaft_yaw + math.pi / 2.0, "width": af,
            "axis_xy": ax_xy, "pitches": (0.0, 20.0, 30.0, 35.0, 45.0, -30.0), "high_dz": 0.14,
        }

    def flat_bolt_head_target(self, part: str) -> tuple[np.ndarray, float, float]:
        """(pinch target, finger-opening yaw, grip width) from unified 3D bolt posture geometry."""
        poses = self.scene_parts()
        obs_mid, T, _cov = poses[part]
        mid, p_bolt = self._resolve_bolt_class_posterior(part, poses)
        if mid is None:
            raise ValueError(f"unresolved bolt class posterior for {part!r} (obs={obs_mid!r}, p_bolt={p_bolt:.3f})")
        g = self._bolt_grasp_geometry(self.part_pose_world(T), mid)
        return g["pinch"], float(g["yaw"]), float(g["width"])

    def pick_flat_bolt_head(self, part: str, rebind_fn=None) -> dict:
        """Vertical-slice bolt pick approach with wrist visual servoing and stall-gap verification."""
        if rebind_fn is not None and part not in self.scene_parts():
            rb = rebind_fn()
            if rb is not None:
                part = rb
        self._set_held_class_prior_for_part(part)
        # Active head/tip disambiguation driven by expected task loss: compute P(head_forward)
        # across the full pose mixture and take a wrist observation iff expected mis-grasp loss
        # exceeds the viewing cost.
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            poses_pre = self.scene_parts()
            if part in poses_pre:
                mid_pre, _p_bolt = self._resolve_bolt_class_posterior(part, poses_pre)
                if mid_pre is not None:
                    T_w_pre = self.part_pose_world(poses_pre[part][1])
                    ev_pre = self._bolt_axis_event_probabilities(part, T_w_pre[:3, 0])
                    c_wrong_pick = 25.0
                    c_view = 5.0
                    if (1.0 - ev_pre["p_head_forward"]) * c_wrong_pick > c_view:
                        cov_pre = poses_pre[part][2]
                        rot_cov_pre = (np.asarray(cov_pre, dtype=np.float64)[3:6, 3:6]
                                       if cov_pre is not None and np.asarray(cov_pre).shape == (6, 6) else None)
                        self.observe_bolt_axis_with_wrist(
                            part, T_w_pre[:3, 3], mid_pre,
                            expected_axis=T_w_pre[:3, 0],
                            prior_rot_cov=rot_cov_pre)
                        reassoc = self._associate_bolt_track(part, T_w_pre[:3, 3], mid_pre)
                        if reassoc is not None:
                            if reassoc != part and part in getattr(self, "_bound_classes", {}):
                                self._bound_classes[reassoc] = self._bound_classes[part]
                            part = reassoc
        reference = self.capture_visible_table_reference(part)
        try:
            head, preferred_yaw, width = self.flat_bolt_head_target(part)
        except (KeyError, ValueError) as exc:
            out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": False,
                   "failure": f"unresolved bolt class posterior: {exc}"}
            self.events.append(out)
            return out
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        rel_cov = self.relative_fixture_covariance(part, poses)

        def pitched_bolt_rotation(cand_yaw: float, axis_xy: np.ndarray, pitch_deg: float) -> np.ndarray:
            R0 = R_down_with_yaw(cand_yaw)
            if abs(pitch_deg) <= 1e-6:
                return R0
            x = R0[:, 0].copy()
            th = math.radians(pitch_deg)
            z = math.cos(th) * np.array([0.0, 0.0, -1.0]) + math.sin(th) * axis_xy
            z /= max(float(np.linalg.norm(z)), 1e-9)
            y = np.cross(z, x)
            y /= max(float(np.linalg.norm(y)), 1e-9)
            x = np.cross(y, z)
            return np.column_stack([x, y, z])

        def predict_upright_tray_feasible(head_pos: np.ndarray, R_pick: np.ndarray,
                                          T_bolt_w: np.ndarray, mid_bolt: str,
                                          close_cmd: float) -> bool:
            if "fixture" not in poses or getattr(self, "sim", None) is None or not hasattr(self.sim, "q"):
                return True
            from scipy.spatial.transform import Rotation  # noqa: PLC0415
            from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

            q_ref = self.sim.q()
            fpose_p = fixture_pose_world(poses)
            tplane_p = self.table_plane_world()
            axis_b = T_bolt_w[:3, 0] / max(float(np.linalg.norm(T_bolt_w[:3, 0])), 1e-9)
            n_t, _ = tplane_p
            n_hat = n_t / max(float(np.linalg.norm(n_t)), 1e-9)
            des = -n_hat
            s_n_b = float(np.dot(axis_b, n_hat))
            if abs(s_n_b) > 0.94:
                axis_eval = -n_hat if s_n_b < 0.0 else n_hat
                ref_e = np.array([1.0, 0.0, 0.0]) if abs(float(axis_eval[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
                y_eval = np.cross(axis_eval, ref_e)
                y_eval /= max(float(np.linalg.norm(y_eval)), 1e-9)
            else:
                # Project lying/slightly pitched shaft onto the estimated table plane so single-view
                # pitch noise cannot falsely certify pitch=0 (which drives wrist_1 into the table).
                axis_flat = axis_b - s_n_b * n_hat
                n_af = float(np.linalg.norm(axis_flat))
                axis_eval = (axis_flat / n_af) if n_af > 1e-3 else axis_b
                y_eval = np.cross(n_hat, axis_eval)
                ny_eval = float(np.linalg.norm(y_eval))
                y_eval = (y_eval / ny_eval) if ny_eval > 1e-6 else T_bolt_w[:3, 1]
            z_eval = np.cross(axis_eval, y_eval)
            T_bolt_eval = np.eye(4)
            T_bolt_eval[:3, :3] = np.column_stack([axis_eval, y_eval, z_eval])
            T_bolt_eval[:3, 3] = T_bolt_w[:3, 3]
            T_pick = np.eye(4)
            T_pick[:3, :3] = R_pick
            T_pick[:3, 3] = head_pos
            rel_pred = np.linalg.inv(T_pick) @ T_bolt_eval
            corr, _ = Rotation.align_vectors([des], [axis_eval])
            R_al = corr.as_matrix() @ R_pick
            # Require tool +Z to angle at least 15 deg downward after standing (dot(tool_z, -n_table) >= 0.25)
            # so wrist_1 clears a perturbed/tilted table even if the bolt shifts slightly in the jaws.
            if float(np.dot(R_al[:, 2], des)) < 0.25:
                return False
            bd = self._upright_pad_yaw_delta(R_al, fyaw)
            tray = FIXTURE_SEATS_LOCAL["tray"]
            spec_b = PARTS[mid_bolt]
            centre_h = 0.5 * (float(spec_b["length"]) + float(spec_b["head_height"]))
            target_pos = (fpose_p @ np.array([tray["xy"][0], tray["xy"][1], float(tray["floor_z"]) + centre_h, 1.0]))[:3]
            for deg in (0, 90, 180, 270):
                rzd = Rotation.from_euler("z", bd + math.radians(deg)).as_matrix()
                Tpt = np.eye(4)
                Tpt[:3, :3] = rzd @ corr.as_matrix() @ T_bolt_eval[:3, :3]
                Tpt[:3, 3] = target_pos
                Ttt = Tpt @ np.linalg.inv(rel_pred)
                cp_t, cR_t = Ttt[:3, 3], Ttt[:3, :3]
                for h_t in (0.009, 0.018, 0.032):
                    sols = ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cp_t + np.array([0.0, 0.0, h_t]), cR_t)), q_ref)
                    for q_t in sols:
                        if not robot_limits_ok(q_t):
                            continue
                        pen, _ = mujoco_fixture_robot_penetration(q_t, fpose_p, close_cmd, table_plane=tplane_p)
                        if pen == 0.0:
                            return True
            return False

        def bolt_grasp_candidates(head_xy, base_yaw, width_m: float, fixed_pitch: float | None = None):
            # A downward gripper can close only across the horizontal perpendicular to the shaft.
            # Rotating that opening by 60 degrees is not a bolt-head symmetry: hex rotation about
            # the shaft is fixed by the measured part pose. Only the sign of the same axis is free.
            # Pitching tool +Z slightly toward the bolt head (+axis_xy) around the horizontal
            # finger-opening axis ensures that after rotating the bolt head-down (+axis -> -Z),
            # tool +Z still angles downward so wrist_1 clears the tabletop and fixture walls.
            from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

            fixture_cov = poses["fixture"][2]
            poses_now = self.scene_parts()
            if part not in poses_now:
                return []
            mid_b, _p_bolt_b = self._resolve_bolt_class_posterior(part, poses_now)
            if mid_b is None or mid_b not in PARTS:
                return []
            _, T_raw, _ = poses_now[part]
            T_w = self.part_pose_world(T_raw)
            g_now = self._bolt_grasp_geometry(T_w, mid_b)
            axis_xy = g_now["axis_xy"]
            preopen_c = g2f_cmd_for_gap(width_m + 0.024)
            close_c = g2f_cmd_for_gap(max(0.004, width_m - 0.006))
            fpose_p = fixture_pose_world(poses_now) if "fixture" in poses_now else None
            tplane_p = self.table_plane_world()
            has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
            q_ref = self.sim.q() if has_sim else None
            pitches = (fixed_pitch,) if fixed_pitch is not None else g_now["pitches"]
            yaw_angles = (
                tuple(base_yaw + math.radians(deg) for deg in (180, 0, 90, -90, 45, -45, 135, -135))
                if g_now["posture"] == "standing_head_down"
                else (base_yaw + math.pi, base_yaw)
            )
            from scipy.stats import norm  # noqa: PLC0415

            sigma_z_var = 0.0
            try:
                sc_tbl = getattr(self.sim.scene(), "table", None)
                tcov = getattr(sc_tbl, "covariance", None) if sc_tbl is not None else None
                if tcov is not None and np.asarray(tcov).shape == (4, 4):
                    hp = np.array(
                        [float(head_xy[0]), float(head_xy[1]), float(head_xy[2]) - BASE_Z, 1.0],
                        dtype=np.float64,
                    )
                    sigma_z_var += max(0.0, float(hp @ np.asarray(tcov, dtype=np.float64) @ hp))
            except Exception:
                pass
            if fixture_cov is not None and np.asarray(fixture_cov).shape == (6, 6):
                sigma_z_var += max(0.0, float(np.asarray(fixture_cov, dtype=np.float64)[2, 2]))
            sigma_z = max(math.sqrt(sigma_z_var), 1e-3)

            out = []
            cand_log = getattr(self, "grasp_candidate_log", None)
            logged_bolt_cands: list[dict] | None = [] if cand_log is not None else None
            for pitch_deg in pitches:
                for cand0 in yaw_angles:
                    cand = (cand0 + math.pi) % (2 * math.pi) - math.pi
                    chance = chance_tool_clearance(head_xy[:2], cand, fx, fyaw, fixture_cov)
                    if not chance["feasible"]:
                        if logged_bolt_cands is not None:
                            R_dbg = pitched_bolt_rotation(cand, axis_xy, float(pitch_deg))
                            logged_bolt_cands.append({
                                "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)),
                                "pitch_deg": float(pitch_deg),
                                **self._candidate_geom_record(head_xy, R_dbg),
                                "rejected_by": "chance_tool_clearance",
                                "margin_m": float(chance["clearance"]),
                                "collision_probability": float(chance["probability"]),
                                "tray_ok": None, "rank_tuple": None, "chosen": False,
                            })
                        continue
                    R_cand = pitched_bolt_rotation(cand, axis_xy, float(pitch_deg))
                    ch_desc_p = None
                    swept_margin = None
                    if has_sim:
                        if fpose_p is not None:
                            # Intended tabletop-contact grasp: arm/wrist/camera vs table and all
                            # pairs vs fixture use allowed=0; pads<->support-table uses physical
                            # silicone pad compliance GRASP_CONTACT_COMPRESSION_M.
                            ch_desc_p = chance_swept_fixture_clearance(
                                head_xy + np.array([0.0, 0.0, 0.05], dtype=np.float64), R_cand,
                                head_xy, R_cand, fx, fyaw, gap_for_g2f_cmd(preopen_c),
                                covariance=fixture_cov, fixture_pose=fpose_p, table_plane=tplane_p,
                                pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M)
                            swept_margin = float(ch_desc_p["clearance"])
                            if not ch_desc_p["feasible"]:
                                if logged_bolt_cands is not None:
                                    logged_bolt_cands.append({
                                        "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)),
                                        "pitch_deg": float(pitch_deg),
                                        **self._candidate_geom_record(head_xy, R_cand),
                                        "rejected_by": "swept_clearance",
                                        "margin_m": float(ch_desc_p["clearance"]),
                                        "collision_probability": float(ch_desc_p["probability"]),
                                        "tray_ok": None, "rank_tuple": None, "chosen": False,
                                    })
                                continue
                        sols_p = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(head_xy, R_cand)), q_ref)
                        pick_ok = False
                        had_lim_b = False
                        best_pen_b = float("-inf")
                        for q_p in sols_p:
                            if not robot_limits_ok(q_p):
                                continue
                            had_lim_b = True
                            if fpose_p is not None:
                                pen_p, _ = mujoco_fixture_robot_penetration(
                                    q_p, fpose_p, preopen_c, table_plane=tplane_p,
                                    pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M)
                                if pen_p > best_pen_b:
                                    best_pen_b = float(pen_p)
                                if pen_p < 0.0:
                                    continue
                            pick_ok = True
                            break
                        if not pick_ok:
                            if logged_bolt_cands is not None:
                                logged_bolt_cands.append({
                                    "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)),
                                    "pitch_deg": float(pitch_deg),
                                    **self._candidate_geom_record(head_xy, R_cand),
                                    "rejected_by": ("mujoco_penetration" if (had_lim_b and fpose_p is not None) else "ik_limits"),
                                    "margin_m": (float(best_pen_b) if (had_lim_b and fpose_p is not None) else None),
                                    "collision_probability": None,
                                    "tray_ok": None, "rank_tuple": None, "chosen": False,
                                })
                            continue
                    tray_ok = (True if fixed_pitch is not None else
                               predict_upright_tray_feasible(head_xy, R_cand, T_w, mid_b, close_c))
                    p_swept = (float(ch_desc_p["probability"]) if ch_desc_p is not None
                               else float(chance["probability"]))
                    g_margin = (float(swept_margin) if swept_margin is not None
                                else float(chance["clearance"]))
                    log_p_vert = float(norm.logsf(g_margin / sigma_z))
                    p_vert = float(norm.sf(g_margin / sigma_z))
                    p_col = float(1.0 - (1.0 - p_swept) * (1.0 - p_vert))
                    log_p_col = math.log(max(p_col, 1e-300)) if p_swept > 1e-12 else log_p_vert
                    out.append({
                        "tray_ok": bool(tray_ok),
                        "log_collision_probability": float(log_p_col),
                        "collision_probability": float(p_col),
                        "margin_m": float(g_margin),
                        "pitch_deg": float(pitch_deg),
                        "yaw_rad": float(cand),
                        "R": R_cand,
                    })
                    if logged_bolt_cands is not None:
                        logged_bolt_cands.append({
                            "yaw_rad": float(cand), "yaw_deg": float(math.degrees(cand)),
                            "pitch_deg": float(pitch_deg),
                            **self._candidate_geom_record(head_xy, R_cand),
                            "rejected_by": None,
                            "margin_m": float(g_margin),
                            "collision_probability": float(p_col),
                            "log_collision_probability": float(log_p_col),
                            "tray_ok": bool(tray_ok),
                            "rank_tuple": [float(log_p_col)],
                            "chosen": False,
                        })
            # Tray feasibility as a constraint; choose among feasible candidates by ONE quantity:
            # the chance-constrained collision probability (lowest log collision probability).
            tray_feasible = [c for c in out if c["tray_ok"]]
            feasible_pool = tray_feasible if tray_feasible else out
            if cand_log is not None and logged_bolt_cands is not None:
                if feasible_pool:
                    winner = min(feasible_pool, key=lambda c: c["log_collision_probability"])
                    win_pitch, win_yaw = float(winner["pitch_deg"]), float(winner["yaw_rad"])
                    for item in logged_bolt_cands:
                        if (item["rejected_by"] is None
                                and abs(item["pitch_deg"] - win_pitch) < 1e-6
                                and abs(item["yaw_rad"] - win_yaw) < 1e-9):
                            item["chosen"] = True
                            break
                cand_log.append({
                    "t": float(self._sim_time()), "primitive": "pick_flat_bolt_head",
                    "part": part, "part_class": mid_b,
                    "fixed_pitch": (None if fixed_pitch is None else float(fixed_pitch)),
                    "candidates": logged_bolt_cands,
                })
            return feasible_pool

        candidates = bolt_grasp_candidates(head, preferred_yaw, width)
        if not candidates:
            return {"part": part, "primitive": "pick_flat_bolt_head", "ok": False,
                    "failure": "no clearance-feasible grasp yaw"}
        best_cand = min(candidates, key=lambda c: c["log_collision_probability"])
        chosen_pitch, yaw, R = float(best_cand["pitch_deg"]), float(best_cand["yaw_rad"]), best_cand["R"]
        from brain.perception.tracker_model import close_cmd_for_contact_width  # noqa: PLC0415
        preopen = g2f_cmd_for_gap(width + 0.024)
        close = close_cmd_for_contact_width(width)
        mid_bolt_pick, p_bolt_pick = self._resolve_bolt_class_posterior(part, poses)
        if mid_bolt_pick is None or mid_bolt_pick not in PARTS or PARTS[mid_bolt_pick].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                mid_bolt_pick = bound_c
            else:
                out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": False,
                       "failure": f"unresolved bolt class posterior ({p_bolt_pick:.3f})"}
                self.events.append(out)
                return out
        spec_bolt_pick = PARTS[mid_bolt_pick]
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
        poses_init = self.scene_parts()
        if part not in poses_init and rebind_fn is not None:
            rb = rebind_fn()
            if rb is not None:
                part = rb
                poses_init = self.scene_parts()
        if part not in poses_init:
            self.motion_observer = old_observer
            return {"part": part, "primitive": "pick_flat_bolt_head", "ok": False, "failure": "bolt unobserved"}
        T_bolt_init_w = self.part_pose_world(poses_init[part][1])
        bolt_z0 = float(T_bolt_init_w[2, 3])
        fixture_cov_b = poses_init.get("fixture", (None, None, None))[2]

        g_init = self._bolt_grasp_geometry(T_bolt_init_w, mid_bolt_pick)
        # Move to high approach neighbourhood above the bolt grasp site, then wrist-visual-servo to closure.
        high = self.move_pinch_checked(head + [0.0, 0.0, float(g_init["high_dz"])], R, preopen, 0.004, 0.08, 0.28)
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _bolt_target(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Tw_c = np.asarray(Tw, dtype=np.float64).copy()
            if float(np.dot(Tw_c[:3, 0], T_bolt_init_w[:3, 0])) < 0.0:
                Tw_c[:3, :3] = Tw_c[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            g_t = self._bolt_grasp_geometry(Tw_c, mid_bolt_pick)
            if g_init["posture"] == "standing_head_down":
                cand_y = yaw
            else:
                cand_y = min(
                    ((g_t["yaw"] + math.pi) % (2 * math.pi) - math.pi,
                     g_t["yaw"] % (2 * math.pi) - math.pi),
                    key=lambda yv: abs((yv - yaw + math.pi) % (2 * math.pi) - math.pi),
                )
            return g_t["pinch"], pitched_bolt_rotation(cand_y, g_t["axis_xy"], chosen_pitch)

        if high.ok:
            r, servo_info = self.servo_descent_to_grasp(
                part, mid_bolt_pick, T_bolt_init_w, _bolt_target, preopen,
                rel_cov=fixture_cov_b, pos_tol=0.0025, ori_tol=0.05,
                pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M, bias_xy=bias_xy,
            )
        else:
            r = MoveResult(False, float("inf"), float("inf"), "high approach failed")
            servo_info = {"servoed": False, "T_final_world": T_bolt_init_w, "R_target": R, "p_target": head}

        R_close = np.asarray(servo_info.get("R_target", R), dtype=np.float64)
        head_close = np.asarray(servo_info.get("p_target", head), dtype=np.float64)
        T_bolt_close = np.asarray(servo_info.get("T_final_world", T_bolt_init_w), dtype=np.float64)
        lift = MoveResult(False, float("inf"), float("inf"), "not attempted")
        attached = False
        ckpt_ev = None
        bolt_z_close = bolt_z0
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if r.ok:
            rel_close = (np.linalg.inv(self.tool_pose_world()) @ T_bolt_close
                         if getattr(self, "sim", None) is not None else np.eye(4))
            try:
                self.start_grasp_tracking(part, reference={"pose": T_bolt_close, "covariance": poses_init[part][2]})
                if part in self.grasp_tracking:
                    self.grasp_tracking[part]["rel"] = rel_close.copy()
            except AttributeError:
                pass
            self.hold_gripper(close, 0.55)
            closed_at = self._sim_time()
            if part in getattr(self, "grasp_tracking", {}):
                self.grasp_tracking[part]["motion_start_time"] = closed_at + 1e-6
                self.grasp_tracking[part]["closure_fresh"] = True
                self.grasp_tracking[part]["close_cmd"] = float(close)
            if has_provider:
                self._wait_for_observation_after(closed_at)
                ckpt_ev = self.verify_grasp_checkpoint(part, mid_bolt_pick, width, close, rel_close)
                if not ckpt_ev["ok"]:
                    self.motion_observer = old_observer
                    self.open_gripper_for_regrasp()
                    self._clear_held_class_prior()
                    out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": False,
                           "failure": "empty_jaws_stall_gap", "grasp_checkpoint": ckpt_ev,
                           "co_motion_verified": False, "close_cmd": close}
                    self.events.append(out)
                    return out
            lift = self.move_pinch_checked(head_close + [0.0, 0.0, 0.17], R_close, close, 0.006, 0.08, 0.18,
                                           part_class=mid_bolt_pick, part_name=part,
                                           uncertainty_cov=fixture_cov_b)
            if lift.ok:
                lift_end = self._sim_time()
                if has_provider:
                    attached, ckpt_ev, _rel_fin = self._finish_checkpoint_lift(
                        part, mid_bolt_pick, width, close, rel_close, lift_end)
                else:
                    if not self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end):
                        lift = MoveResult(False, float("inf"), float("inf"), "no fresh observation after verification lift")
                    if lift.ok:
                        try:
                            attached = self.verify_grasp_co_motion(part)
                        except AttributeError:
                            attached = False
        self.motion_observer = old_observer
        poses_after = self.scene_parts()
        tracked_after = self.tracked_part_pose_world(part)
        if tracked_after is not None:
            bolt_z1 = float(tracked_after[2, 3])
        elif part in poses_after:
            bolt_z1 = float(self._world_pos(poses_after[part][1])[2])
        else:
            bolt_z1 = bolt_z_close
        bolt_displacement = bolt_z1 - bolt_z_close
        evidence = dict(getattr(self, "grasp_evidence", {}).get(part, {}))
        evidence.pop("rel", None)
        ok = bool(r.ok and lift.ok and attached)
        out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": ok,
               "grasp_evidence": evidence, "grasp_checkpoint": ckpt_ev,
               "wrist_servo_updates": servo_info.get("updates", 0),
               "wrist_servo_sigma_xy": servo_info.get("sigma_xy"),
               "approach_err": r.pos_err, "lift_err": lift.pos_err, "lift_reason": lift.reason,
               "lift_ok": bool(lift.ok and attached), "support_separation": self.support_separation_m(part),
               "co_motion_verified": bool(attached),
               "bolt_z_before": bolt_z0, "bolt_z_at_closure": bolt_z_close, "bolt_z_after": bolt_z1,
               "bolt_displacement": bolt_displacement,
               "min_pinch_z": zmin[0], "low_xy_travel": low_xy[0], "yaw": yaw, "close_cmd": close}
        if not ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.open_gripper_for_regrasp()
            self._clear_held_class_prior()
        self.events.append(out)
        return out

    def bolt_pose_world_and_covariance(self, part: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Measured bolt pose and 6x6 world covariance, preferring verified held tracking when active."""
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None and tr.get("active"):
            tracked = self.tracked_part_pose_world(part)
            if tracked is not None:
                cov_tool = tr.get("attachment_covariance")
                if cov_tool is not None and np.asarray(cov_tool).shape == (6, 6):
                    cov_world = self._covariance_tool_to_world(
                        np.asarray(cov_tool, dtype=np.float64), self.current_tool_rotation())
                    return tracked, cov_world
                return tracked, None
        poses = self.scene_parts()
        if part not in poses:
            return None, None
        _mid, T, cov = poses[part]
        return self.part_pose_world(T), (None if cov is None else np.asarray(cov, dtype=np.float64))

    def bolt_axis_world(self, part: str) -> np.ndarray:
        """Measured bolt shaft axis (local +X) in tabletop world coordinates."""
        T, _cov = self.bolt_pose_world_and_covariance(part)
        if T is None:
            T = self.scene_parts()[part][1]
        axis = T[:3, 0].copy()
        return axis / max(float(np.linalg.norm(axis)), 1e-9)

    def _runtime_camera_poses_world(self, p_cand: np.ndarray, R_cand: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Runtime-known camera centres and optical forward axes in tabletop world coordinates.

        Uses only candidate wrist FK and online-localised side cameras (never truth or nominal).
        """
        cams = []
        T_tcp = self.tcp_target_for_pinch(p_cand, R_cand)
        wrist_pos = T_tcp[:3, 3] + np.array([0.0, 0.0, BASE_Z], dtype=np.float64)
        wrist_fwd = R_cand[:, 2] / max(float(np.linalg.norm(R_cand[:, 2])), 1e-9)
        cams.append(("wrist", wrist_pos, wrist_fwd))
        provider = getattr(getattr(self, "sim", None), "provider", None)
        cal = getattr(provider, "calibration", None)
        side = getattr(cal, "side", None) if cal is not None else None
        if isinstance(side, dict):
            for view in ("left", "right"):
                T_cam = side.get(view)
                if T_cam is not None and np.asarray(T_cam).shape == (4, 4):
                    T_cam = np.asarray(T_cam, dtype=np.float64)
                    cams.append((view, T_cam[:3, 3].copy(), T_cam[:3, 2].copy()))
        return cams

    def expected_axis_information_gain(self, p_cand: np.ndarray, R_cand: np.ndarray,
                                       rel: np.ndarray, prior_rot_cov: np.ndarray | None = None,
                                       part_class: str = "bolt_m24x70") -> float:
        """Expected Shannon information gain (nats) on the 2D bolt shaft-tilt tangent at (p_cand, R_cand).

        Perspective projection of a bolt of length L at distance d along unit ray u constrains
        2D shaft tilt with Fisher information I_v = (w_v * (L / (2*d))^2 / sigma_angle^2) * B^T (I - u u^T) B.
        """
        p_cand = np.asarray(p_cand, dtype=np.float64)
        R_cand = np.asarray(R_cand, dtype=np.float64)
        rel = np.asarray(rel, dtype=np.float64)
        p_bolt = p_cand + R_cand @ rel[:3, 3]
        axis = R_cand @ rel[:3, :3][:, 0]
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, ref)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(axis, e1)
        B = np.column_stack([e1, e2])  # 3x2 tangent basis perpendicular to shaft axis
        spec_ig = PARTS.get(part_class, {})
        L = float(spec_ig.get("length", spec_ig.get("across_flats", 0.036)))
        # Prior precision on 2D shaft tilt (default conservative 0.25 rad sigma if uninformative).
        if prior_rot_cov is not None and np.asarray(prior_rot_cov).shape == (3, 3):
            cov2 = B.T @ np.asarray(prior_rot_cov, dtype=np.float64) @ B
            cov2 = 0.5 * (cov2 + cov2.T) + 1e-6 * np.eye(2)
            I_prior = np.linalg.inv(cov2)
        else:
            I_prior = np.eye(2) / (0.25 ** 2)
        I_views = np.zeros((2, 2), dtype=np.float64)
        sigma_img_rad = 0.004  # ~2.5 px angular noise at ~600 px focal length
        for view, cam_pos, cam_fwd in self._runtime_camera_poses_world(p_cand, R_cand):
            ray = p_bolt - cam_pos
            dist = float(np.linalg.norm(ray))
            if dist < 0.05:
                continue
            u = ray / dist
            cos_fov = float(np.dot(u, cam_fwd))
            if cos_fov < 0.35:
                continue
            weight = cos_fov
            # Perspective foreshortening / self-occlusion: an end-on view along the shaft axis
            # projects head and tip onto the same pixel (zero visible shaft baseline), whereas a
            # broadside view (axis perpendicular to u) exposes the full length L.
            sin2_axis = max(0.0, 1.0 - float(np.dot(axis, u)) ** 2)
            weight *= sin2_axis
            if weight <= 1e-6:
                continue
            if view != "wrist":
                # Penalize views where the trailing gripper body / arm lies between camera and bolt.
                occl = float(np.dot(-R_cand[:, 2], u))
                if occl > 0.75:
                    continue
                weight *= max(0.1, 1.0 - max(0.0, occl))
            scale = (0.5 * L) / (dist * sigma_img_rad)
            proj = B.T @ (np.eye(3) - np.outer(u, u)) @ B
            I_views += weight * (scale ** 2) * proj
        _, logdet_post = np.linalg.slogdet(I_prior + I_views)
        _, logdet_prior = np.linalg.slogdet(I_prior)
        return float(max(0.0, 0.5 * (logdet_post - logdet_prior)))

    def _standing_bolt_target(self, part: str, yaw_delta: float = 0.0,
                              tray_local_xy: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pinch pose that places the measured held bolt centre at the engine tray-standing pose.

        The measured part-in-tool transform is preserved. yaw_delta rotates the cylindrically
        symmetric standing bolt about world Z without changing its upright axis or target centre.
        Returns (pinch, tool rotation, target centre, part-in-tool transform).
        """
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        poses = self.scene_parts()
        Tpart, _cov = self.bolt_pose_world_and_covariance(part)
        _mid, _p_bolt_st = self._resolve_bolt_class_posterior(part, poses)
        if part in poses:
            _obs_mid, Tpart_meas, _scov = poses[part]
            if Tpart is None:
                Tpart = self.part_pose_world(Tpart_meas)
            if _mid is None:
                _mid = _obs_mid
        if _mid is None or _mid not in PARTS or PARTS[_mid].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                _mid = bound_c
            else:
                raise ValueError(f"unresolved bolt class posterior for {part!r} (p_bolt={_p_bolt_st:.3f})")
        Ttool = self.tool_pose_world()
        rel = np.linalg.inv(Ttool) @ Tpart
        Tf = fixture_pose_world(poses)
        tray = FIXTURE_SEATS_LOCAL["tray"]
        spec = PARTS[_mid]
        local_xy = (np.asarray(tray["xy"], dtype=np.float64) if tray_local_xy is None
                    else np.asarray(tray_local_xy, dtype=np.float64))
        centre_height = 0.5 * (float(spec["length"]) + float(spec["head_height"]))
        local_pt = np.array([local_xy[0], local_xy[1], float(tray["floor_z"]) + centre_height, 1.0])
        target_pos = (Tf @ local_pt)[:3]
        rzdelta = Rotation.from_euler("z", float(yaw_delta)).as_matrix()
        Tpt = np.eye(4)
        Tpt[:3, :3] = rzdelta @ Tpart[:3, :3]
        Tpt[:3, 3] = np.asarray(target_pos, dtype=np.float64)
        Ttarget_tool = Tpt @ np.linalg.inv(rel)
        return Ttarget_tool[:3, 3].copy(), Ttarget_tool[:3, :3].copy(), np.asarray(target_pos, dtype=np.float64), rel

    @staticmethod
    def _upright_pad_yaw_delta(R_tool: np.ndarray, fixture_yaw: float = 0.0) -> float:
        """World-Z yaw aligning the horizontal 65 mm pad-depth axis with the tray's long axis."""
        hz = R_tool[:, 2].copy()
        hz[2] = 0.0
        n = float(np.linalg.norm(hz[:2]))
        if n < 1e-6:
            return 0.0
        hz /= n
        ang = math.atan2(float(hz[1]), float(hz[0]))
        long_yaw = float(fixture_yaw) + math.pi / 2.0
        plus = (long_yaw - ang + math.pi) % (2.0 * math.pi) - math.pi
        minus = (long_yaw + math.pi - ang + math.pi) % (2.0 * math.pi) - math.pi
        return float(plus if abs(plus) <= abs(minus) else minus)

    def upright_axis_tolerance(self, part: str) -> float:
        """Observation-precision bound for judging/correcting the measured bolt shaft axis."""
        _T, cov = self.bolt_pose_world_and_covariance(part)
        if cov is None or not np.asarray(cov).size:
            return math.radians(1.0)
        c = np.asarray(cov, dtype=np.float64)
        if getattr(getattr(self, "sim", None), "provider", None) is not None and c.shape == (6, 6):
            c = self._detail_part_covariance_1sigma(c, "bolt_m24x70")
        # Shaft tilt is changed by rotations about the two axes perpendicular to the shaft. Two
        # sigma is the measurement floor; the engine/CAD upright limit remains the outer bound.
        sigma = math.sqrt(max(float(c[3, 3]), float(c[4, 4]), 0.0))
        return min(UPRIGHT_TILT_RAD, max(math.radians(0.5), 2.0 * sigma))

    def _wrist_cam_to_tcp_cad(self) -> np.ndarray | None:
        """Exact CAD transform T_cam_tcp mapping desired wrist-camera world pose to TCP pose."""
        cached = getattr(self, "_cached_T_cam_tcp", None)
        if cached is not None:
            return cached
        provider = getattr(getattr(self, "sim", None), "provider", None)
        ref = getattr(getattr(provider, "perception", None), "ref", None)
        if ref is None:
            return None
        q0 = np.zeros(6, dtype=np.float64)
        ref.set_joints(q0, 1.0)
        _, Tcam0 = ref.camera("wrist")
        Ttcp0 = ur_ik.fk_tcp(q0).copy()
        Ttcp0[2, 3] += BASE_Z
        T_cam_tcp = np.linalg.inv(np.linalg.inv(Ttcp0) @ np.asarray(Tcam0, dtype=np.float64))
        self._cached_T_cam_tcp = T_cam_tcp
        return T_cam_tcp

    def _associate_bolt_track(self, part: str, expected_pos_world: np.ndarray | None,
                              part_class: str | None) -> str | None:
        """Joint Bayesian track association using class posterior and Mahalanobis pose distance."""
        poses = self.scene_parts()
        if expected_pos_world is None or part_class is None:
            return part if part in poses else None
        scene = (self.sim.scene()
                 if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
                 else None)
        objs_by_id = {o.id: o for o in scene.objects} if scene is not None else {}
        p_exp = np.asarray(expected_pos_world, dtype=np.float64).reshape(3)
        # Expected placement / post-release dispersion floor derived from CAD bolt half-length.
        spec = PARTS.get(part_class, {})
        half_len = 0.5 * float(spec.get("length", 0.05) + spec.get("head_height", 0.015))
        base_var = (0.5 * half_len) ** 2
        # 99.9% chi-square gate for 2D position (chi2.ppf(0.999, df=2) = 13.8155).
        chi2_gate = 13.8155
        best_id = None
        best_loglik = -float("inf")
        for pid, (m_c, T_c, cov_c) in poses.items():
            if pid == "fixture":
                continue
            obj = objs_by_id.get(pid)
            dist = getattr(obj, "class_distribution", None) if obj is not None else None
            if dist:
                p_cls = float(dist.get(part_class, 0.0))
            else:
                p_cls = 1.0 if m_c == part_class else 0.0
            if p_cls <= 1e-6:
                continue
            p_c = self.part_pose_world(T_c)[:3, 3]
            dxy = p_c[:2] - p_exp[:2]
            cov_xy = np.eye(2, dtype=np.float64) * base_var
            if cov_c is not None and np.asarray(cov_c).shape == (6, 6):
                cov_1s = (self._detail_part_covariance_1sigma(cov_c, part_class)
                          if getattr(getattr(self, "sim", None), "provider", None) is not None
                          else np.asarray(cov_c, dtype=np.float64))
                cov_xy = cov_xy + np.asarray(cov_1s, dtype=np.float64)[:2, :2]
            cov_xy = 0.5 * (cov_xy + cov_xy.T)
            try:
                maha2 = float(dxy @ np.linalg.solve(cov_xy, dxy))
                _, logdet = np.linalg.slogdet(cov_xy)
            except np.linalg.LinAlgError:
                continue
            if maha2 > chi2_gate:
                continue
            loglik = math.log(p_cls) - 0.5 * (maha2 + float(logdet))
            if loglik > best_loglik:
                best_loglik = loglik
                best_id = pid
        if best_id is not None:
            return best_id
        return part if part in poses else None

    def _bolt_axis_event_probabilities(self, part: str, desired_axis: np.ndarray) -> dict:
        """Compute posterior event probabilities over the full pose mixture and covariance.

        Evaluates:
        - `p_upright`: P(angle(axis, desired_axis) <= UPRIGHT_TILT_RAD)
        - `p_head_forward`: P(dot(axis, MAP_axis) > 0)
        Never defaults to certainty when a camera provider is active and covariance is missing.
        """
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        desired = np.asarray(desired_axis, dtype=np.float64).reshape(3)
        desired /= max(float(np.linalg.norm(desired)), 1e-9)
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        scene = (self.sim.scene()
                 if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
                 else None)
        poses = object_poses(scene) if scene is not None else self.scene_parts()
        if part not in poses:
            return {"observed": False, "p_upright": 0.0, "p_head_forward": 0.5,
                    "map_tilt": math.pi, "axis_sigma": math.pi}

        _mid, T_raw, cov_raw = poses[part]
        T_map = self.part_pose_world(T_raw)
        a_map = T_map[:3, 0] / max(float(np.linalg.norm(T_map[:3, 0])), 1e-9)
        map_tilt = math.acos(max(-1.0, min(1.0, float(np.dot(a_map, desired)))))

        obj = next((o for o in scene.objects if o.id == part), None) if scene is not None else None
        n_views_obj = len(getattr(obj, "views", None) or ("left", "right")) if obj is not None else 2
        raw_modes = [m for m in (getattr(obj, "pose_modes", None) or ()) if m.get("support", "table") == "table"]
        components: list[tuple[float, np.ndarray, np.ndarray | None]] = []
        if raw_modes:
            w_tot = sum(max(float(m.get("weight", 0.0)), 0.0) for m in raw_modes)
            for m in raw_modes:
                wm = max(float(m.get("weight", 0.0)), 0.0) / max(w_tot, 1e-12)
                Tm = self.part_pose_world(np.asarray(m["pose"], dtype=np.float64))
                # Use the exact 1-sigma Gaussian covariance (removing the 99.9% conformal
                # collision-tail multiplier from measurement.json) for calibrated event integration.
                Cgm = m.get("gaussian_covariance")
                if Cgm is not None:
                    Cm_arr = np.asarray(Cgm, dtype=np.float64)
                else:
                    Cm = m.get("covariance")
                    Cm_arr = np.asarray(Cm, dtype=np.float64) if Cm is not None else None
                    if has_provider and Cm_arr is not None:
                        shared_m = m.get("shared_covariance")
                        Cm_arr = self._detail_part_covariance_1sigma(
                            Cm_arr, _mid, n_views=n_views_obj,
                            shared=(np.asarray(shared_m, dtype=np.float64) if shared_m is not None else None),
                        )
                components.append((wm, Tm, Cm_arr))
        else:
            Cm_arr = np.asarray(cov_raw, dtype=np.float64) if cov_raw is not None else None
            if has_provider and Cm_arr is not None:
                Cm_arr = self._detail_part_covariance_1sigma(Cm_arr, _mid, n_views=n_views_obj)
            components.append((1.0, T_map, Cm_arr))

        # Calibrated measurement.json covariances include the collision-tail multiplier (~5-6x);
        # convert back to 1-sigma only via the actual published scale when available, or integrate
        # directly with unscented sigma points on the 2D tangent plane of the bolt axis.
        p_upright = 0.0
        p_head_fwd = 0.0
        rot_var_total = 0.0
        for wm, Tm, Cm in components:
            ax_m = Tm[:3, 0] / max(float(np.linalg.norm(Tm[:3, 0])), 1e-9)
            # Least-aligned Cartesian basis (no arbitrary cutoff).
            alt = np.eye(3)[int(np.argmin(np.abs(ax_m)))]
            e1 = np.cross(ax_m, alt)
            e1 /= max(float(np.linalg.norm(e1)), 1e-9)
            e2 = np.cross(ax_m, e1)
            B = np.column_stack([e1, e2])
            if Cm is None or Cm.shape != (6, 6):
                if has_provider:
                    # Missing covariance under a camera provider is unknown uncertainty, never certainty.
                    p_upright += wm * 0.5
                    p_head_fwd += wm * 0.5
                    rot_var_total += wm * (math.pi / 2.0) ** 2
                else:
                    t_m = math.acos(max(-1.0, min(1.0, float(np.dot(ax_m, desired)))))
                    p_upright += wm * (1.0 if t_m <= UPRIGHT_TILT_RAD else 0.0)
                    p_head_fwd += wm * (1.0 if float(np.dot(ax_m, a_map)) > 0.0 else 0.0)
                continue
            C_rot = 0.5 * (Cm[3:6, 3:6] + Cm[3:6, 3:6].T)
            C_ax = B.T @ C_rot @ B
            C_ax = 0.5 * (C_ax + C_ax.T)
            eigvals, eigvecs = np.linalg.eigh(C_ax)
            eigvals = np.maximum(eigvals, 0.0)
            rot_var_total += wm * float(np.max(eigvals))
            if float(np.max(eigvals)) <= 1e-12:
                t_m = math.acos(max(-1.0, min(1.0, float(np.dot(ax_m, desired)))))
                p_upright += wm * (1.0 if t_m <= UPRIGHT_TILT_RAD else 0.0)
                p_head_fwd += wm * (1.0 if float(np.dot(ax_m, a_map)) > 0.0 else 0.0)
                continue
            # Quasi-Monte-Carlo 2D tangent-plane Gaussian integration (64 Halton normal samples).
            L2 = eigvecs * np.sqrt(eigvals)[None, :]
            z2_qmc = _halton_normal_samples(2, 64)
            up_hits = 0
            hf_hits = 0
            for z_row in z2_qmc:
                d2 = L2 @ z_row
                rotvec = B @ d2
                ax_s = Rotation.from_rotvec(rotvec).as_matrix() @ ax_m
                t_s = math.acos(max(-1.0, min(1.0, float(np.dot(ax_s, desired)))))
                if t_s <= UPRIGHT_TILT_RAD:
                    up_hits += 1
                if float(np.dot(ax_s, a_map)) > 0.0:
                    hf_hits += 1
            p_upright += wm * (float(up_hits) / float(len(z2_qmc)))
            p_head_fwd += wm * (float(hf_hits) / float(len(z2_qmc)))

        return {
            "observed": True,
            "p_upright": float(max(0.0, min(1.0, p_upright))),
            "p_head_forward": float(max(0.0, min(1.0, p_head_fwd))),
            "map_tilt": float(map_tilt),
            "axis_sigma": float(math.sqrt(max(rot_var_total, 0.0))),
        }

    def observe_bolt_axis_with_wrist(self, part: str, target_pos: np.ndarray, part_class: str,
                                     *, expected_axis: np.ndarray | None = None,
                                     prior_rot_cov: np.ndarray | None = None,
                                     elev_range: tuple[float, float] | None = None,
                                     az_range: tuple[float, float] | None = None) -> dict:
        """Active perception action: select the reachable, chance-feasible wrist viewpoint
        maximizing expected task-information gain minus joint-travel cost using calibrated optics."""
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        T_cam_tcp = self._wrist_cam_to_tcp_cad()
        if T_cam_tcp is None or getattr(self, "sim", None) is None or not hasattr(self.sim, "q"):
            return {"part": part, "primitive": "observe_bolt_axis_with_wrist", "ok": False,
                    "failure": "no camera provider"}
        poses = self.scene_parts()
        if "fixture" not in poses:
            return {"part": part, "primitive": "observe_bolt_axis_with_wrist", "ok": False,
                    "failure": "fixture unobserved"}
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        n_table, _ = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        ax_ref = (-n_hat if expected_axis is None
                  else np.asarray(expected_axis, dtype=np.float64)
                  / max(float(np.linalg.norm(expected_axis)), 1e-9))
        p_target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        q_cur = self.sim.q()
        spec = PARTS.get(part_class, {})
        L = float(spec.get("length", spec.get("across_flats", 0.036)))
        head_h = float(spec.get("head_height", spec.get("thickness", 0.020)))
        bolt_half_len = 0.5 * (L + head_h)
        bolt_radius = 0.5 * float(spec.get("across_flats", spec.get("outer_diameter", 0.036)))

        # Least-aligned Cartesian basis around ax_ref (no angular threshold switch).
        ref_v = np.eye(3)[int(np.argmin(np.abs(ax_ref)))]
        e1 = np.cross(ax_ref, ref_v)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(ax_ref, e1)
        B = np.column_stack([e1, e2])
        if prior_rot_cov is not None and np.asarray(prior_rot_cov).shape == (3, 3):
            cov2 = B.T @ np.asarray(prior_rot_cov, dtype=np.float64) @ B
            cov2 = 0.5 * (cov2 + cov2.T) + float(np.finfo(np.float32).eps) * np.eye(2)
            I_prior = np.linalg.inv(cov2)
        else:
            # Haar-uniform SO(3) tangent variance per axis: (pi^2 / 3 + 2) / 3.
            haar_var = (math.pi ** 2 / 3.0 + 2.0) / 3.0
            I_prior = np.eye(2) / haar_var
        _, logdet_prior = np.linalg.slogdet(I_prior)

        # Calibrated intrinsics & online-localised side cameras (never nominal or truth).
        provider = getattr(self.sim, "provider", None)
        cal = getattr(provider, "calibration", None)
        side = getattr(cal, "side", None) if cal is not None else None
        side_cams = []
        if isinstance(side, dict):
            for vname in ("left", "right"):
                T_s = side.get(vname)
                if T_s is not None and np.asarray(T_s).shape == (4, 4):
                    T_s = np.asarray(T_s, dtype=np.float64)
                    side_cams.append((vname, T_s[:3, 3].copy(), T_s[:3, 2].copy()))

        # Derive optimal camera standoff & angular pixel noise from calibrated wrist camera K and edge model.
        last_scene = getattr(provider, "last_scene", None)
        cams_meta = getattr(last_scene, "cameras", None) or {}
        wrist_meta = cams_meta.get("wrist")
        if wrist_meta is not None and "K" in wrist_meta:
            K_w = np.asarray(wrist_meta["K"], dtype=np.float64)
            f_px = math.sqrt(max(float(K_w[0, 0] * K_w[1, 1]), 1.0))
            h_px = max(2.0 * float(K_w[1, 2]), 1.0)
            cos_half_fov = f_px / math.hypot(f_px, 0.5 * h_px)
        else:
            f_px = 500.0
            h_px = 360.0
            cos_half_fov = f_px / math.hypot(f_px, 0.5 * h_px)
        edge_sigma_px = float(getattr(getattr(getattr(provider, "perception", None), "objects", None),
                                      "edge", None).sigma_px) if (
            getattr(getattr(getattr(provider, "perception", None), "objects", None), "edge", None) is not None
        ) else 1.5
        sigma_img_rad = edge_sigma_px / f_px
        # Distance where the bolt occupies ~35% of vertical FOV, bounded by gripper-body clearance.
        d_opt = max(2.5 * bolt_half_len, (L + head_h) * f_px / (0.35 * h_px))
        # Minimum tray-rim elevation angle from fixture CAD (wall height over half tray width).
        tray_spec = FIXTURE_SEATS_LOCAL.get("tray", {})
        rim_h = max(0.0, float(tray_spec.get("top_z", 0.022)) - float(tray_spec.get("floor_z", 0.0)))
        tray_half_w = max(0.03, 0.5 * float(tray_spec.get("width", 0.09)))
        min_elev_rad = math.atan2(rim_h, tray_half_w) + math.radians(15.0)
        elev_lo, elev_hi = (elev_range if elev_range is not None else (min_elev_rad, math.radians(70.0)))
        az_lo, az_hi = (az_range if az_range is not None else (math.pi, 1.5 * math.pi))
        elev_grid = np.linspace(elev_lo, elev_hi, 4)
        az_grid = np.linspace(az_lo, az_hi, 8 if (az_hi - az_lo) > math.pi else 5, endpoint=(az_hi - az_lo) < 1.99 * math.pi)
        dist_grid = (0.85 * d_opt, d_opt, 1.15 * d_opt)
        # CAD fixture boxes for exact ray-box occlusion checks against the tray rim.
        fixture_boxes = getattr(getattr(provider, "perception", None), "fixture_boxes", None) or ()
        fpose_inv = np.linalg.inv(fpose)

        def _ray_clear_of_fixture(p0_w: np.ndarray, p1_w: np.ndarray) -> bool:
            if not fixture_boxes:
                return True
            p0_l = (fpose_inv[:3, :3] @ p0_w) + fpose_inv[:3, 3]
            p1_l = (fpose_inv[:3, :3] @ p1_w) + fpose_inv[:3, 3]
            d_l = p1_l - p0_l
            for lo, hi in fixture_boxes:
                tmin, tmax = 0.0, 1.0
                hit = True
                for axis_i in range(3):
                    if abs(float(d_l[axis_i])) <= 1e-12:
                        if p0_l[axis_i] < lo[axis_i] or p0_l[axis_i] > hi[axis_i]:
                            hit = False
                            break
                    else:
                        t1 = (lo[axis_i] - p0_l[axis_i]) / d_l[axis_i]
                        t2 = (hi[axis_i] - p0_l[axis_i]) / d_l[axis_i]
                        if t1 > t2:
                            t1, t2 = t2, t1
                        tmin = max(tmin, t1)
                        tmax = min(tmax, t2)
                        if tmax < tmin:
                            hit = False
                            break
                if hit and 1e-3 < tmin < 0.99:
                    return False
            return True

        # Bolt endpoint CAD points in world frame for exact ray visibility scoring.
        p_head_est = p_target + bolt_half_len * ax_ref
        p_tip_est = p_target - bolt_half_len * ax_ref
        # Minimum TCP-to-bolt clearance from CAD bolt bounding sphere + gripper pad half-length.
        min_pinch_bolt_clr = bolt_half_len + PAD_HALF_WIDTH_Y

        candidates = []
        for el in elev_grid:
            for az in az_grid:
                for dist_cam in dist_grid:
                    d_vec = np.array([math.cos(el) * math.cos(az),
                                      math.cos(el) * math.sin(az),
                                      math.sin(el)], dtype=np.float64)
                    p_cam_w = p_target + dist_cam * d_vec
                    if p_cam_w[2] < self.table_z_at(p_cam_w[:2]) + bolt_half_len + 0.05:
                        continue
                    z_cam = -d_vec / max(float(np.linalg.norm(d_vec)), 1e-9)
                    up_w = np.eye(3)[int(np.argmin(np.abs(z_cam)))]
                    x_cam = np.cross(z_cam, up_w)
                    x_cam /= max(float(np.linalg.norm(x_cam)), 1e-9)
                    y_cam = np.cross(z_cam, x_cam)
                    T_cam_w = np.eye(4)
                    T_cam_w[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
                    T_cam_w[:3, 3] = p_cam_w
                    T_tcp_b = T_cam_w @ T_cam_tcp
                    T_tcp_b[2, 3] -= BASE_Z
                    sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp_b), q_cur)
                    q_best = None
                    cl_best = -1.0
                    open_gap_obs = gap_for_g2f_cmd(1.0)
                    for q_c in sols:
                        if not robot_limits_ok(q_c):
                            continue
                        p_pinch_c = self.pinch_pos_for_q(q_c)
                        if float(np.linalg.norm(p_pinch_c - p_target)) < min_pinch_bolt_clr:
                            continue
                        if float(np.linalg.norm(p_pinch_c - p_head_est)) < bolt_radius + PAD_HALF_WIDTH_Y:
                            continue
                        pen_c, _ = mujoco_fixture_robot_penetration(q_c, fpose, 1.0, table_plane=tplane, check_self=True)
                        if pen_c < 0.0:
                            continue
                        R_pinch_c = self.tool_rotation_for_q(q_c)
                        cl_c, _ = swept_fixture_clearance(
                            p_pinch_c, R_pinch_c, p_pinch_c, R_pinch_c, fx, fyaw, open_gap_obs,
                            fixture_pose=fpose, table_plane=tplane)
                        if cl_c < 0.025:
                            continue
                        q_best = q_c
                        cl_best = float(cl_c)
                        break
                    if q_best is None:
                        continue
                    # Expected Fisher information gain using calibrated optics & CAD ray visibility.
                    I_views = np.zeros((2, 2), dtype=np.float64)
                    for vname, cpos, cfwd in [("wrist", p_cam_w, z_cam)] + side_cams:
                        ray = p_target - cpos
                        dist = float(np.linalg.norm(ray))
                        if dist <= bolt_half_len:
                            continue
                        u = ray / dist
                        cos_fov = float(np.dot(u, cfwd))
                        if cos_fov < cos_half_fov:
                            continue
                        vis_frac = 0.5 * (float(_ray_clear_of_fixture(cpos, p_head_est))
                                          + float(_ray_clear_of_fixture(cpos, p_tip_est)))
                        sin2_ax = max(0.0, 1.0 - float(np.dot(ax_ref, u)) ** 2)
                        w_v = cos_fov * sin2_ax * vis_frac
                        if w_v <= 1e-6:
                            continue
                        sc = (0.5 * L) / (dist * sigma_img_rad)
                        I_views += w_v * (sc ** 2) * (B.T @ (np.eye(3) - np.outer(u, u)) @ B)
                    _, logdet_post = np.linalg.slogdet(I_prior + I_views)
                    ig_nats = float(max(0.0, 0.5 * (logdet_post - logdet_prior)))
                    travel_s = float(np.linalg.norm(q_best - q_cur)) / ROTATION_RATE_RAD_S
                    # Objective: prefer viewpoints with >= 35 mm fixture clearance so the next
                    # manipulation move never traps at t=0.0, then maximize info value minus travel.
                    score = ig_nats - 0.5 * travel_s
                    candidates.append((cl_best >= 0.035, score, ig_nats, math.degrees(el), math.degrees(az), dist_cam, q_best))

        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        fixture_cov = poses["fixture"][2]
        chosen = None
        for _wide_cl, score, ig_nats, elev_deg, az_deg, dist_cam, q_cand in candidates:
            if any(
                mujoco_fixture_robot_penetration(
                    q_cur + s_wp * (q_cand - q_cur), fpose, 1.0, table_plane=tplane, check_self=True)[0] < 0.0
                for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
            ):
                continue
            ch = self._joint_path_chance_clearance(
                q_cur, q_cand, 1.0, fx, fyaw, covariance=fixture_cov,
                fixture_pose=fpose, table_plane=tplane, n_segments=6)
            if ch["feasible"]:
                chosen = (ig_nats, elev_deg, az_deg, dist_cam, q_cand)
                break
        if chosen is None:
            ev = {"part": part, "primitive": "observe_bolt_axis_with_wrist", "ok": False,
                  "candidate_count": len(candidates), "failure": "no chance-feasible observation viewpoint"}
            self.events.append(ev)
            return ev
        ig_nats, elev_deg, az_deg, dist_cam, q_cand = chosen
        move = self.move_to_q_checked(q_cand, 1.0, q_tol=0.015, n_segments=8)
        if not move.ok:
            ev = {"part": part, "primitive": "observe_bolt_axis_with_wrist", "ok": False, "info_gain": ig_nats,
                  "elev_deg": elev_deg, "az_deg": az_deg, "dist": dist_cam, "failure": f"observe move failed: {move.reason}"}
            self.events.append(ev)
            return ev
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        fresh = self._wait_for_observation_after(self._sim_time() + 1e-9)
        reassoc_after = self._associate_bolt_track(part, p_target, part_class) or part
        ev = {"part": part, "primitive": "observe_bolt_axis_with_wrist", "ok": bool(fresh), "info_gain": ig_nats,
              "elev_deg": elev_deg, "az_deg": az_deg, "dist": dist_cam,
              "after": self._bolt_axis_event_probabilities(reassoc_after, ax_ref)}
        self.events.append(ev)
        return ev

    def measure_bolt_upright_in_tray_with_wrist(self, target_pos: np.ndarray, mid: str) -> dict | None:
        """Evaluate bolt-in-tray CAD hypotheses (head-down, head-up, fallen, empty) directly on fresh views."""
        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
        hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
        poses = self.scene_parts()
        if perc is None or wframe is None or hmaps is None or mid not in perc.objects.cad or "fixture" not in poses:
            return None
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        fpose_v = fixture_pose_world(poses)
        evs, arm_masks_full = self._verification_view_evidences(fpose_v, provider, perc, wframe, hmaps)
        verts = perc.objects.cad[mid][0]
        spec = PARTS[mid]
        L = float(spec["length"])
        hh = float(spec["head_height"])
        af = float(spec["across_flats"])
        floor_z = float(FIXTURE_SEATS_LOCAL["tray"]["floor_z"])
        loc_target = (np.linalg.inv(fpose_v) @ np.r_[np.asarray(target_pos, dtype=np.float64), 1.0])[:3]
        x_lo, x_hi = -0.121 + 0.5 * af, -0.026 - 0.5 * af
        if x_lo > x_hi:
            x_lo = x_hi = -0.0735
        y_lo, y_hi = -0.111 + 0.5 * af, 0.111 - 0.5 * af
        x0 = float(np.clip(loc_target[0], x_lo, x_hi))
        y0 = float(np.clip(loc_target[1], y_lo, y_hi))

        def _pose_loc(R_loc: np.ndarray, xyz_loc: np.ndarray) -> np.ndarray:
            T_l = np.eye(4)
            T_l[:3, :3] = R_loc
            T_l[:3, 3] = xyz_loc
            return fpose_v @ T_l

        cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
        R_hd = Rotation.from_euler("y", math.pi / 2.0).as_matrix()
        z_hd = floor_z + 0.5 * (L + hh)
        xs_hd = sorted({float(np.clip(x0 + dx, x_lo, x_hi)) for dx in (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)})
        ys_hd = sorted({float(np.clip(y0 + dy, y_lo, y_hi)) for dy in (-0.032, -0.020, -0.010, 0.0, 0.010, 0.020, 0.032)})
        for x_c in xs_hd:
            for y_c in ys_hd:
                cands.append(("upright_head_down", _pose_loc(R_hd, np.array([x_c, y_c, z_hd]))))

        R_hu = Rotation.from_euler("y", -math.pi / 2.0).as_matrix()
        xs_hu = sorted({float(np.clip(x0 + dx, x_lo, x_hi)) for dx in (-0.010, 0.0, 0.010)})
        ys_hu = sorted({float(np.clip(y0 + dy, y_lo, y_hi)) for dy in (-0.015, 0.0, 0.015)})
        for x_c in xs_hu:
            for y_c in ys_hu:
                cands.append(("upright_head_up", _pose_loc(R_hu, np.array([x_c, y_c, z_hd]))))

        roi_lying: list[np.ndarray] = []
        for az_i in range(8):
            R_ly = Rotation.from_euler("z", math.radians(az_i * 45.0)).as_matrix()
            z_ly = floor_z - float(np.min((verts @ R_ly.T)[:, 2]))
            if az_i % 2 == 0:
                roi_lying.append(_pose_loc(R_ly, np.array([x0, y0, z_ly])))
            for dx in (-0.012, 0.0, 0.012):
                for dy in (-0.020, 0.0, 0.020):
                    x_c = float(np.clip(x0 + dx, -0.121, -0.026))
                    y_c = float(np.clip(y0 + dy, -0.115, 0.115))
                    cands.append(("fallen", _pose_loc(R_ly, np.array([x_c, y_c, z_ly]))))

        for tilt_deg in (28.0, 55.0):
            for az_i in range(8):
                R_ln = (
                    Rotation.from_euler("z", math.radians(az_i * 45.0)).as_matrix()
                    @ Rotation.from_euler("y", math.radians(90.0 - tilt_deg)).as_matrix()
                )
                z_ln = floor_z - float(np.min((verts @ R_ln.T)[:, 2]))
                cands.append(("fallen", _pose_loc(R_ln, np.array([x0, y0, z_ln]))))

        roi_poses = [_pose_loc(R_hd, np.array([x0, y0, z_hd]))] + roi_lying
        rois, rays_roi, visible_fn = self._build_verification_rois(verts, evs, arm_masks_full, roi_poses)

        sc_by_cat = {"upright_head_down": -1e9, "upright_head_up": -1e9, "fallen": -1e9, "empty": -1e9}
        best_sc, best_cat, best_T = float("-inf"), "empty", None
        for cat, T_c in cands:
            tot = self._score_multiview_cad(verts, T_c, evs, rois, rays_roi, visible_fn)
            if tot > sc_by_cat[cat]:
                sc_by_cat[cat] = tot
            if tot > best_sc:
                best_sc, best_cat, best_T = tot, cat, T_c

        max_cat_sc = max(sc_by_cat.values())
        w_cat = {cat: math.exp((sc_by_cat[cat] - max_cat_sc) / 0.08) for cat in sc_by_cat}
        p_up = float(w_cat["upright_head_down"] / max(sum(w_cat.values()), 1e-12))
        if best_cat != "upright_head_down":
            p_up = min(p_up, 0.49)
        return {
            "best_tag": best_cat,
            "best_T": best_T,
            "p_upright": p_up,
            "sc_hd": float(sc_by_cat["upright_head_down"]),
            "best_sc": float(best_sc),
        }

    def observe_continuous_upright(self, part: str, seconds: float = 2.0,
                                   target_pos: np.ndarray | None = None,
                                   part_class: str | None = None) -> dict:
        """Observe `seconds` of sustained upright, settled support under the pose & motion posterior."""
        n_table, _d_table = self.table_plane_world()
        desired = -n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        active_obs_ev = None
        # Expected task-loss parameters (in seconds): false-certify fails the episode (~120 s),
        # re-standing costs ~25 s, an active wrist view costs ~5 s.
        c_false_certify = 120.0
        c_restand = 25.0
        c_view = 5.0
        p_certify_req = 1.0 - c_restand / c_false_certify  # ~0.792
        p_reject_req = 1.0 - c_view / c_restand            # 0.800

        obs_part = part
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if target_pos is not None and part_class is not None and has_provider:
            reassoc = self._associate_bolt_track(obs_part, target_pos, part_class)
            if reassoc is not None:
                obs_part = reassoc
            ev0 = self._bolt_axis_event_probabilities(obs_part, desired)
            # Take an active wrist view when the upright axis is unconfirmed or unobserved.
            if (not ev0["observed"]) or (ev0["p_upright"] < p_certify_req):
                _T_p, cov_p = self.bolt_pose_world_and_covariance(obs_part)
                rot_cov_p = (cov_p[3:6, 3:6] if cov_p is not None and np.asarray(cov_p).shape == (6, 6) else None)
                active_obs_ev = self.observe_bolt_axis_with_wrist(
                    obs_part, target_pos, part_class, expected_axis=desired, prior_rot_cov=rot_cov_p,
                    elev_range=(math.radians(48.0), math.radians(75.0)), az_range=(0.0, 2.0 * math.pi),
                )

        window_start = self._sim_time()
        max_window = max(6.0 * float(seconds), float(seconds) + 2.0)
        upright_start = None
        non_upright_start = None
        last_obs_time = None
        last_pos = None
        last_pos_cov = None
        samples = 0
        reset_count = 0
        max_speed = 0.0

        while not self.out_of_time():
            if upright_start is None and (self._sim_time() - window_start) >= max_window:
                return {"ok": False, "observed_seconds": 0.0, "sample_count": samples,
                        "reset_count": reset_count, "tilt_tolerance": UPRIGHT_TILT_RAD,
                        "max_speed": max_speed, "active_observation": active_obs_ev,
                        "failure": "upright not observed within window"}
            poses = self.scene_parts()
            obs_time = float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else self._sim_time()
            if last_obs_time is None or obs_time > last_obs_time:
                if target_pos is not None and part_class is not None and has_provider:
                    reassoc = self._associate_bolt_track(obs_part, target_pos, part_class)
                    if reassoc is not None and reassoc != obs_part:
                        obs_part = reassoc
                        last_pos = None
                        last_pos_cov = None
                pose_ok = obs_part in poses
                T = pos = pos_cov = p_up = tilt = None
                if pose_ok:
                    ev_s = self._bolt_axis_event_probabilities(obs_part, desired)
                    T = self.part_pose_world(poses[obs_part][1])
                    pos = T[:3, 3].copy()
                    cov = poses[obs_part][2]
                    pos_cov = (np.asarray(cov, dtype=np.float64)[:3, :3]
                               if cov is not None and np.asarray(cov).shape == (6, 6)
                               else np.zeros((3, 3), dtype=np.float64))
                    p_up = ev_s["p_upright"]
                    tilt = ev_s["map_tilt"]
                if target_pos is not None and part_class is not None and has_provider and ((not pose_ok) or p_up < p_certify_req):
                    tray_m = self.measure_bolt_upright_in_tray_with_wrist(target_pos, part_class)
                    if tray_m is not None and tray_m["best_T"] is not None:
                        T = tray_m["best_T"]
                        pos = T[:3, 3].copy()
                        pos_cov = np.diag([0.008**2, 0.012**2, 0.006**2])
                        p_up = float(tray_m["p_upright"])
                        tilt = float(math.acos(np.clip(float(np.dot(T[:3, 0], desired)), -1.0, 1.0)))
                        pose_ok = True
                if not pose_ok:
                    upright_start = None
                    non_upright_start = None
                    reset_count += 1
                else:
                    dt = max(obs_time - last_obs_time, 1e-9) if last_obs_time is not None else 0.0
                    speed = float(np.linalg.norm(pos - last_pos) / dt) if last_pos is not None and dt > 0 else 0.0
                    max_speed = max(max_speed, speed)
                    # Posterior settling test: velocity difference relative to combined position
                    # covariance Sigma_v = (Sigma_p(t) + Sigma_p(t-1)) / dt^2 plus physical resting
                    # velocity scale (chi2.ppf(0.999, df=3) = 16.266).
                    if last_pos is not None and dt > 0.0:
                        v_hat = (pos - last_pos) / dt
                        v_rest_var = (0.002 ** 2) / 3.0
                        Sigma_v = (pos_cov + (last_pos_cov if last_pos_cov is not None else pos_cov)) / (dt ** 2)
                        Sigma_v = 0.5 * (Sigma_v + Sigma_v.T) + v_rest_var * np.eye(3)
                        v_maha2 = float(v_hat @ np.linalg.solve(Sigma_v, v_hat))
                        settled = v_maha2 <= 16.266
                    else:
                        settled = True

                    if p_up >= p_certify_req and settled:
                        non_upright_start = None
                        if upright_start is None:
                            upright_start = obs_time
                        samples += 1
                        if samples >= 2 and obs_time - upright_start >= seconds:
                            return {"ok": True, "observed_seconds": obs_time - upright_start,
                                    "sample_count": samples, "reset_count": reset_count,
                                    "tilt_tolerance": UPRIGHT_TILT_RAD, "final_tilt": tilt,
                                    "p_upright": p_up, "max_speed": max_speed,
                                    "settled_pose": pos.tolist(), "settled_axis": T[:3, 0].tolist(),
                                    "active_observation": active_obs_ev}
                    else:
                        upright_start = None
                        reset_count += 1
                        if (1.0 - p_up) >= p_reject_req and settled:
                            if non_upright_start is None:
                                non_upright_start = obs_time
                            elif obs_time - non_upright_start >= seconds:
                                return {"ok": False, "observed_seconds": 0.0, "sample_count": samples,
                                        "reset_count": reset_count, "tilt_tolerance": UPRIGHT_TILT_RAD,
                                        "final_tilt": tilt, "p_upright": p_up, "max_speed": max_speed,
                                        "settled_pose": pos.tolist(), "settled_axis": T[:3, 0].tolist(),
                                        "active_observation": active_obs_ev,
                                        "failure": "bolt settled non-upright under pose posterior"}
                        else:
                            non_upright_start = None
                    last_pos = pos
                    last_pos_cov = pos_cov
                last_obs_time = obs_time
            self.sim.hold(1.0, self.sim.PERIOD)
        return {"ok": False, "observed_seconds": 0.0, "sample_count": samples,
                "reset_count": reset_count, "tilt_tolerance": UPRIGHT_TILT_RAD,
                "max_speed": max_speed, "active_observation": active_obs_ev,
                "failure": "budget or protective stop before continuous observation"}

    def stand_bolt_in_tray(self, part: str, rebind_fn=None) -> dict:
        """Lift a lying bolt, reorient it head-down, release it in the tray, and verify standing.

        Every contact-critical pose is measured through the perception scene. The vertical axis is
        the measured bolt local +X axis; standing means that axis points downward. The tray target
        is the engine seat definition, while success is the engine's own settled goal check.
        """
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        out = {"part": part, "primitive": "stand_bolt_in_tray", "ok": False}
        pick = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn)
        part = pick.get("part", part)
        out["part"] = part
        out["pick"] = pick
        if not pick.get("ok"):
            out["failure"] = "pick failed"
            self.events.append(out)
            return out

        close = float(pick.get("close_cmd", self.sim.gripper()))
        tr_stand = getattr(self, "grasp_tracking", {}).get(part)
        if tr_stand is not None:
            tr_stand["active"] = True
            tr_stand["motion_start_time"] = self._sim_time()
        poses = self.scene_parts()
        mid, p_bolt_s = self._resolve_bolt_class_posterior(part, poses)
        if mid is None or mid not in PARTS or PARTS[mid].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                mid = bound_c
            else:
                if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                    self.release_held_for_regrasp(part)
                out["failure"] = f"unresolved bolt class posterior ({p_bolt_s:.3f})"
                self.events.append(out)
                return out
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_table, _d_table = tplane
        desired = -n_table / max(float(np.linalg.norm(n_table)), 1e-9)

        # If fixture proximity forced a straight-down (pitch=0) pick, rotating the bolt head-down
        # leaves tool +Z nearly horizontal (dot(tool_z, -n_table) < 0.25), driving wrist_1/wrist_2
        # into the tabletop at the tray. Stage the bolt once onto clear open tabletop oriented so a
        # CAD-verified 30 deg pitched regrasp clears both the fixture and the tray descent.
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        Tbolt_chk, _ = self.bolt_pose_world_and_covariance(part)
        axis_chk = (Tbolt_chk[:3, 0] / max(float(np.linalg.norm(Tbolt_chk[:3, 0])), 1e-9)
                    if Tbolt_chk is not None else self.bolt_axis_world(part))
        R_chk = self.current_tool_rotation()
        corr_chk, _ = Rotation.align_vectors([desired], [axis_chk])
        R_al_chk = corr_chk.as_matrix() @ R_chk
        if (float(np.dot(R_al_chk[:, 2], desired)) < 0.25 and fpose is not None
                and hasattr(getattr(self, "sim", None), "q") and part in poses):
            width_st = float(PARTS[mid]["across_flats"])
            preopen_st, fixture_cov_st = g2f_cmd_for_gap(width_st + 0.024), poses["fixture"][2]
            p_cur_st, q_cur_st = self.pinch_pos_world(), self.sim.q()
            other_xys = [self._world_pos(T_o)[:2] for oid, (_m_o, T_o, _c_o) in poses.items() if oid not in (part, "fixture")]
            axis_cur_xy = np.array([axis_chk[0], axis_chk[1], 0.0], dtype=np.float64)
            axis_cur_xy = axis_cur_xy / max(float(np.linalg.norm(axis_cur_xy)), 1e-6) if float(np.linalg.norm(axis_cur_xy)) > 1e-6 else np.array([1.0, 0.0, 0.0])
            cur_shaft_yaw, best_stage = math.atan2(float(axis_cur_xy[1]), float(axis_cur_xy[0])), None
            for sx in (0.45, 0.52, 0.58, 0.65):
                for sy in (-0.28, -0.22, -0.15, 0.0, 0.15, 0.22, 0.28):
                    sxy = np.array([sx, sy], dtype=np.float64)
                    dist_fx = float(np.linalg.norm(sxy - fx))
                    if dist_fx < 0.28:
                        continue
                    min_other = min((float(np.linalg.norm(sxy - oxy)) for oxy in other_xys), default=1.0)
                    if min_other < 0.14:
                        continue
                    hz_st = self.table_z_at(sxy) + 0.5 * width_st
                    head_st = np.array([sx, sy, hz_st], dtype=np.float64)
                    for deg in (0, 90, 180, 270):
                        ang = math.radians(deg)
                        axis_st = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                        yaw_pick = ((ang + math.pi / 2.0) + math.pi) % (2.0 * math.pi) - math.pi
                        if not (chance_tool_clearance(sxy, yaw_pick, fx, fyaw, fixture_cov_st)["feasible"]
                                and chance_tool_clearance(sxy, yaw_pick + math.pi / 2.0, fx, fyaw, fixture_cov_st)["feasible"]):
                            continue
                        R0_st = R_down_with_yaw(yaw_pick)
                        z_st = math.cos(math.radians(30.0)) * np.array([0.0, 0.0, -1.0]) + math.sin(math.radians(30.0)) * axis_st
                        z_st /= max(float(np.linalg.norm(z_st)), 1e-9)
                        y_st = np.cross(z_st, R0_st[:, 0])
                        y_st /= max(float(np.linalg.norm(y_st)), 1e-9)
                        R_pick30 = np.column_stack([np.cross(y_st, z_st), y_st, z_st])
                        if not chance_swept_fixture_clearance(
                            head_st + [0.0, 0.0, 0.05], R_pick30, head_st, R_pick30, fx, fyaw, gap_for_g2f_cmd(preopen_st),
                            covariance=fixture_cov_st, fixture_pose=fpose, table_plane=tplane,
                            pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M)["feasible"]:
                            continue
                        if not any(robot_limits_ok(qs) and mujoco_fixture_robot_penetration(qs, fpose, preopen_st, table_plane=tplane,
                                   pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M)[0] == 0.0
                                   for qs in ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(head_st, R_pick30)), q_cur_st)):
                            continue
                        dyaw = (ang - cur_shaft_yaw + math.pi) % (2.0 * math.pi) - math.pi
                        R_place = rz(dyaw) @ R_chk
                        rel_st = tr_stand.get("rel") if isinstance(tr_stand, dict) else None
                        place_z, part_rel_st = hz_st + 0.008, None
                        if isinstance(rel_st, np.ndarray) and rel_st.shape == (4, 4):
                            part_rel_st = (rel_st[:3, :3].copy(), rel_st[:3, 3].copy())
                            pts_st = part_hull_points(mid) @ (R_place @ rel_st[:3, :3]).T + R_place @ rel_st[:3, 3]
                            place_z = max(place_z, self.table_z_at(sxy) - float(np.min(pts_st[:, 2])) + 0.015)
                        place_pt = np.array([sx, sy, place_z], dtype=np.float64)
                        if not chance_swept_fixture_clearance(
                            np.array([sx, sy, max(float(p_cur_st[2]), 0.28)]), R_place, place_pt, R_place, fx, fyaw,
                            gap_for_g2f_cmd(close), part_class=mid, part_rel=part_rel_st,
                            covariance=self.relative_fixture_covariance(part, poses), fixture_pose=fpose, table_plane=tplane)["feasible"]:
                            continue
                        if not any(robot_limits_ok(qs) and mujoco_fixture_robot_penetration(qs, fpose, close, table_plane=tplane)[0] == 0.0
                                   for qs in ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(place_pt, R_place)), q_cur_st)):
                            continue
                        score_st = (dist_fx + 0.25 * min(min_other, 0.30)
                                    - 0.3 * float(np.linalg.norm(sxy - p_cur_st[:2])) - 0.05 * abs(dyaw))
                        if best_stage is None or score_st > best_stage[0]:
                            best_stage = (score_st, place_pt, R_place, sxy)
            if best_stage is not None:
                _sc, place_pt, R_place, stage_xy = best_stage
                z_st_high = max(float(p_cur_st[2]), 0.28)
                m_hi = self.move_pinch_checked(np.array([stage_xy[0], stage_xy[1], z_st_high]), R_place, close, 0.006, 0.08, 0.22,
                                               part_class=mid, part_name=part)
                m_dn = (self.move_pinch_checked(place_pt, R_place, close, 0.005, 0.06, 0.14, part_class=mid, part_name=part)
                        if m_hi.ok else MoveResult(False, float("inf"), float("inf"), "stage high failed"))
                if m_dn.ok:
                    self.open_gripper_for_regrasp(retreat_clear=False)
                    self.move_pinch_checked(np.array([stage_xy[0], stage_xy[1], z_st_high]), R_down_with_yaw(0.0), 1.0, 0.008, 0.08, 0.24)
                    if hasattr(self, "grasp_tracking"):
                        self.grasp_tracking.pop(part, None)
                    self._clear_held_class_prior()
                    provider_st = getattr(getattr(self, "sim", None), "provider", None)
                    if provider_st is not None and hasattr(provider_st, "invalidate_table_cache"):
                        provider_st.invalidate_table_cache()
                    self._wait_for_observation_after(self._sim_time())
                    stage_pos3 = np.array([float(stage_xy[0]), float(stage_xy[1]), float(self.table_z_at(stage_xy)) + 0.5 * width_st])
                    reassoc_st = self._associate_bolt_track(part, stage_pos3, mid) or (rebind_fn() if rebind_fn is not None else None)
                    part = reassoc_st if reassoc_st is not None else part
                    self._bound_classes = getattr(self, "_bound_classes", None) or {}
                    self._bound_classes[part] = mid
                    out["stage_regrasp"] = {"staged": True, "xy": stage_xy.tolist(), "part": part}
                    if part not in self.scene_parts():
                        out["failure"] = "staged bolt unobserved"
                        self.events.append(out)
                        return out
                    pick2 = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn)
                    part, out["pick_after_stage"] = pick2.get("part", part), pick2
                    if not pick2.get("ok"):
                        out["failure"] = "pick after stage failed"
                        self.events.append(out)
                        return out
                    close = float(pick2.get("close_cmd", self.sim.gripper()))
                    tr_stand = getattr(self, "grasp_tracking", {}).get(part)
                    if tr_stand is not None:
                        tr_stand["active"], tr_stand["motion_start_time"] = True, self._sim_time()
                    poses = self.scene_parts()
                    fx, fyaw = self.fixture_state(poses)
                    fpose = fixture_pose_world(poses) if "fixture" in poses else None
                    tplane = self.table_plane_world()
                    desired = -tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)

        # Gain clearance before the large wrist reorientation.
        p = self.pinch_pos_world().copy()
        p[2] += 0.03
        raise_move = self.move_pinch_checked(p, self.current_tool_rotation(), close, 0.006, 0.08, 0.15,
                                             part_class=mid, part_name=part)
        out["raise"] = {"ok": raise_move.ok, "reason": raise_move.reason, "pos_err": raise_move.pos_err}
        if not raise_move.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "raise failed"
            self.events.append(out)
            return out

        # Closed-loop reorientation driven by measured bolt axis and expected Fisher information
        # gain on shaft tilt across wrist and online-localised side cameras. World-Z yaw and
        # clearance height are chosen jointly for IK reachability, joint limits, exact chance-
        # constrained clearance (P <= 1e-3), and maximal axis observability, with no fixed retries.
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        reorient_moves = []
        visited_poses: list[tuple[np.ndarray, np.ndarray]] = []
        previous_tilt = float("inf")
        previous_sigma = float("inf")
        gap_closed = gap_for_g2f_cmd(close)
        while not self.out_of_time():
            Tbolt, cov_bolt = self.bolt_pose_world_and_covariance(part)
            if Tbolt is None:
                self._wait_for_observation_after(self._sim_time())
                Tbolt, cov_bolt = self.bolt_pose_world_and_covariance(part)
                if Tbolt is None:
                    break
            axis = Tbolt[:3, 0] / max(float(np.linalg.norm(Tbolt[:3, 0])), 1e-9)
            tilt = float(math.acos(max(-1.0, min(1.0, float(np.dot(axis, desired))))))
            tilt_tolerance = self.upright_axis_tolerance(part)
            rot_cov3 = (cov_bolt[3:6, 3:6] if cov_bolt is not None and cov_bolt.shape == (6, 6) else None)
            axis_sigma = (math.sqrt(max(float(rot_cov3[0, 0]), float(rot_cov3[1, 1]), 0.0))
                          if rot_cov3 is not None else 0.0)
            axis_constrained = (tilt + 2.0 * axis_sigma <= UPRIGHT_TILT_RAD) or (axis_sigma == 0.0)
            if tilt <= tilt_tolerance and axis_constrained:
                break
            p_cur = self.pinch_pos_world()
            Rcur = self.current_tool_rotation()
            q_cur = self.sim.q()
            Ttool = self.tool_pose_world()
            rel_now = np.linalg.inv(Ttool) @ Tbolt
            part_rel = (rel_now[:3, :3].copy(), rel_now[:3, 3].copy())
            rel_cov = self.relative_fixture_covariance(part, self.scene_parts())
            correction, _ = Rotation.align_vectors([desired], [axis])
            R_aligned = correction.as_matrix() @ Rcur
            z_candidates = sorted({float(p_cur[2]), max(float(p_cur[2]) + 0.03, 0.28), 0.38})
            kin_candidates = []
            need_new_view = (tilt <= tilt_tolerance and not axis_constrained)
            for z_c in z_candidates:
                p_cand = np.array([p_cur[0], p_cur[1], z_c], dtype=np.float64)
                for deg in range(0, 360, 45):
                    Rz = Rotation.from_euler("z", math.radians(deg)).as_matrix()
                    R_cand = Rz @ R_aligned
                    if need_new_view and any(
                        float(np.linalg.norm(p_cand - vp)) < 0.02
                        and float(np.linalg.norm(Rotation.from_matrix(R_cand @ vR.T).as_rotvec())) < math.radians(15.0)
                        for vp, vR in visited_poses + [(p_cur, Rcur)]
                    ):
                        continue
                    T_tcp = self.tcp_target_for_pinch(p_cand, R_cand)
                    sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp), q_cur)
                    q_kin = None
                    for q_sol in sols:
                        if not all(robot_limits_ok(q_cur + s * (q_sol - q_cur)) for s in (0.25, 0.5, 0.75, 1.0)):
                            continue
                        if fpose is not None:
                            pen, _ = mujoco_fixture_robot_penetration(q_sol, fpose, close, table_plane=tplane)
                            if pen < 0.0:
                                continue
                        q_kin = q_sol
                        break
                    if q_kin is None:
                        continue
                    ig = self.expected_axis_information_gain(p_cand, R_cand, rel_now, rot_cov3, mid)
                    dq = float(np.linalg.norm(q_kin - q_cur))
                    kin_candidates.append((ig - 0.15 * dq, ig, -dq, p_cand, R_cand, q_kin, deg, z_c))
            kin_candidates.sort(key=lambda x: (x[0], x[2]), reverse=True)
            chosen_view = None
            for score_c, ig_c, neg_dq_c, p_cand, R_cand, q_kin, deg, z_c in kin_candidates:
                ch_ok = self._joint_path_chance_clearance(
                    q_cur, q_kin, close, fx, fyaw, part_class=mid, part_rel=part_rel,
                    covariance=rel_cov, fixture_pose=fpose, table_plane=tplane, n_segments=6)
                if ch_ok["feasible"]:
                    chosen_view = (score_c, ig_c, float(ch_ok["clearance"]), neg_dq_c,
                                   p_cand, R_cand, q_kin, deg, z_c)
                    break
            if chosen_view is None:
                reorient_moves.append({"ok": False, "reason": "no feasible information-gain reorientation pose",
                                       "tilt_before": tilt, "axis_sigma": axis_sigma})
                break
            _score, best_ig, best_cl, _neg_dq, p_best, R_best, q_best, best_deg, best_z = chosen_view
            if need_new_view and best_ig <= 1e-4:
                break
            visited_poses.append((p_best.copy(), R_best.copy()))
            # Execute the verified chance-feasible joint trajectory directly to avoid Cartesian
            # Jacobian singularities during large wrist reorientations.
            move = self.move_to_q_checked(q_best, close, q_tol=0.008,
                                          part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                                          n_segments=8)
            move_end = self._sim_time()
            # Measure the resulting shaft axis from a fresh observation (wrist/side), never by open-loop assumption.
            tr_part = getattr(self, "grasp_tracking", {}).get(part)
            if tr_part is not None and tr_part.get("active"):
                self.collect_grasp_observations(part, minimum_samples=1, after_time=move_end, max_exposures=2)
                valid_samples = [
                    x for x in tr_part.get("samples", [])
                    if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
                    and not x.get("ood_held_nut_ori")
                ][-6:]
                if valid_samples:
                    rels = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in valid_samples]
                    tr_part["rel"][:3, 3] = np.median([x[:3, 3] for x in rels], axis=0)
                    fused_r = symmetry_medoid_rotation([x[:3, :3] for x in rels], mid)
                    if fused_r is not None:
                        tr_part["rel"][:3, :3] = fused_r
                    self.update_grasp_covariance(part)
            else:
                self._wait_for_observation_after(move_end)
            reorient_moves.append({"ok": move.ok, "reason": move.reason, "pos_err": move.pos_err,
                                   "ori_err": move.ori_err, "tilt_before": tilt,
                                   "info_gain": best_ig, "yaw_deg": best_deg, "z": best_z,
                                   "clearance": best_cl, "axis_sigma": axis_sigma})
            if not move.ok:
                break
            T_after, cov_after = self.bolt_pose_world_and_covariance(part)
            axis_after = (T_after[:3, 0] / max(float(np.linalg.norm(T_after[:3, 0])), 1e-9)
                          if T_after is not None else self.bolt_axis_world(part))
            tilt_after = float(math.acos(max(-1.0, min(1.0, float(np.dot(axis_after, desired))))))
            sigma_after = (math.sqrt(max(float(cov_after[3, 3]), float(cov_after[4, 4]), 0.0))
                           if cov_after is not None and np.asarray(cov_after).shape == (6, 6) else 0.0)
            if need_new_view and tilt_after <= tilt_tolerance and sigma_after >= 0.95 * previous_sigma:
                break
            if need_new_view and tilt_after > tilt_tolerance:
                # The new viewpoint revealed previously unobservable tilt; correct it before stopping.
                previous_tilt = float("inf")
            if not need_new_view and (previous_tilt - tilt_after) < 0.25 * tilt_tolerance and tilt_after > tilt_tolerance:
                break
            previous_tilt = min(previous_tilt, tilt_after)
            previous_sigma = min(previous_sigma, sigma_after)
        axis = self.bolt_axis_world(part)
        tilt_tolerance = self.upright_axis_tolerance(part)
        tilt_deg = math.degrees(float(math.acos(max(-1.0, min(1.0, float(np.dot(axis, desired)))))))
        out["reorientation"] = {"axis": axis.tolist(), "tilt_deg": tilt_deg, "moves": reorient_moves,
                                "measured_vertical": bool(tilt_deg <= math.degrees(max(tilt_tolerance, UPRIGHT_TILT_RAD)))}
        if not out["reorientation"]["measured_vertical"]:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "vertical axis not measured"
            self.events.append(out)
            return out

        # Choose the yaw that points the long pad-depth envelope along the tray's long dimension.
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        p0, R0, _target0, _rel0 = self._standing_bolt_target(part, 0.0)
        base_delta = self._upright_pad_yaw_delta(R0, fyaw)
        # Both directions along the tray's long axis are geometrically equivalent for the bolt
        # (180 degrees is a hex-head symmetry), but not for the trailing gripper body. Score both
        # descent corridors with the same swept CAD collision invariant instead of fixing a sign.
        yaw_choices = []
        from brain.symskill.sim_interface import robot_limits_ok  # noqa: PLC0415

        tray_spec = FIXTURE_SEATS_LOCAL["tray"]
        spec = PARTS[mid]
        # Use hex circumradius (across_flats / sqrt(3)) plus clearance so bolt head corners
        # stay strictly inside the tray floor and never catch the beveled tray rim on release.
        radial_margin = float(spec["across_flats"]) / math.sqrt(3.0) + 0.006
        xlo = float(tray_spec["xy"][0]) - 0.0475 + radial_margin
        xhi = float(tray_spec["xy"][0]) + 0.0475 - radial_margin
        ylo = float(tray_spec["xy"][1]) - 0.111 + radial_margin
        yhi = float(tray_spec["xy"][1]) + 0.111 - radial_margin
        xgrid = np.linspace(xlo, xhi, 3)
        ygrid = np.linspace(ylo, yhi, 3)
        # Span from tray floor contact up to clearing the tray rim by the 27 mm CAD pad height + margin.
        # The chance-constrained planner still prefers lower heights once clearance and P<=1e-3 are met.
        release_hi = max(0.0, float(tray_spec["top_z"]) - float(tray_spec["floor_z"])) + 0.035
        height_grid = np.linspace(0.0, release_hi, 13)
        fpose_tray = fixture_pose_world(poses)
        tplane_tray = self.table_plane_world()
        q_tray_ref = self.sim.q()

        def endpoint_robot_free_sols(cp: np.ndarray, cR: np.ndarray) -> tuple[list[np.ndarray], list[dict]]:
            tcp_target = self.tcp_target_for_pinch(cp, cR)
            contacts = []
            free_sols = []
            for q in ur_ik.nearest_branch(ur_ik.ik_tcp_all(tcp_target), q_tray_ref):
                if not robot_limits_ok(q):
                    continue
                penetration, witness = mujoco_fixture_robot_penetration(
                    q, fpose_tray, close, table_plane=tplane_tray)
                if penetration == 0.0:
                    free_sols.append(q)
                elif witness:
                    contacts.append({"penetration": penetration, "contact": witness[0]})
            return free_sols, contacts

        def find_transport_and_descent_q(
            chigh: np.ndarray, cp_dest: np.ndarray, cR: np.ndarray,
            q_dest_sols: list[np.ndarray], crel: np.ndarray
        ) -> tuple[list[np.ndarray] | None, np.ndarray | None]:
            """Find a chance-feasible joint path (1-, 2-, or 3-segment) to chigh and matching descent q_dest."""
            part_rel_c = (crel[:3, :3].copy(), crel[:3, 3].copy())
            high_sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(chigh, cR)), q_tray_ref)
            z_transit = max(float(self.pinch_pos_world()[2]), float(chigh[2]) + 0.16, 0.36)
            R_cur_tray = self.current_tool_rotation()
            for qh in high_sols:
                if not robot_limits_ok(qh):
                    continue
                q_dest_match = None
                for qd in q_dest_sols:
                    if not all(robot_limits_ok(qh + s * (qd - qh)) for s in (0.25, 0.5, 0.75)):
                        continue
                    ch_desc = self._joint_path_chance_clearance(
                        qh, qd, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                        covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=8)
                    if ch_desc["feasible"]:
                        q_dest_match = qd
                        break
                if q_dest_sols and q_dest_match is None:
                    continue
                ch_tr = self._joint_path_chance_clearance(
                    q_tray_ref, qh, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                    covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                if ch_tr["feasible"]:
                    return [qh], q_dest_match
                # Two-segment high-altitude transit via z_transit above chigh[:2] with final orientation cR.
                c_via = np.array([chigh[0], chigh[1], z_transit])
                via_sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, cR)), qh)
                for qv in via_sols[:3]:
                    if not robot_limits_ok(qv):
                        continue
                    ch2 = self._joint_path_chance_clearance(
                        qv, qh, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                        covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                    if not ch2["feasible"]:
                        continue
                    ch1 = self._joint_path_chance_clearance(
                        q_tray_ref, qv, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                        covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                    if ch1["feasible"]:
                        return [qv, qh], q_dest_match
                    # Three-segment transit: translate horizontally at z_transit keeping current
                    # orientation, then rotate to cR at z_transit, then descend to chigh.
                    mid_sols = ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, R_cur_tray)), q_tray_ref)
                    for qm in mid_sols[:3]:
                        if not robot_limits_ok(qm):
                            continue
                        ch_a = self._joint_path_chance_clearance(
                            q_tray_ref, qm, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                            covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                        if not ch_a["feasible"]:
                            continue
                        ch_b = self._joint_path_chance_clearance(
                            qm, qv, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                            covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                        if ch_b["feasible"]:
                            return [qm, qv, qh], q_dest_match
                        # Four-segment transit: split large in-place orientation change at z_transit
                        # into two half-angle steps so wrist joints never hit mid-segment limits.
                        rotvec = Rotation.from_matrix(cR @ R_cur_tray.T).as_rotvec()
                        if float(np.linalg.norm(rotvec)) > math.radians(45.0):
                            R_half = Rotation.from_rotvec(0.5 * rotvec).as_matrix() @ R_cur_tray
                            half_sols = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, R_half)), qm)
                            for q_half in half_sols[:2]:
                                if not robot_limits_ok(q_half):
                                    continue
                                ch_b1 = self._joint_path_chance_clearance(
                                    qm, q_half, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                                    covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                                if not ch_b1["feasible"]:
                                    continue
                                ch_b2 = self._joint_path_chance_clearance(
                                    q_half, qv, close, fx, fyaw, part_class=mid, part_rel=part_rel_c,
                                    covariance=rel_cov, fixture_pose=fpose_tray, table_plane=tplane_tray, n_segments=6)
                                if ch_b2["feasible"]:
                                    return [qm, q_half, qv, qh], q_dest_match
            return None, None

        rel_cov = self.relative_fixture_covariance(part, poses)
        closed_gap_plan = gap_for_g2f_cmd(close)
        release_gap_plan = min(gap_for_g2f_cmd(1.0), float(spec["across_flats"]) + 0.008)
        fixture_cov_plan = poses.get("fixture", (None, None, None))[2]
        for local_xy in np.array([(x, y) for x in xgrid for y in ygrid]):
            for extra_deg in range(0, 360, 30):
                cand_delta = base_delta + math.radians(extra_deg)
                cp, cR, ctarget, crel = self._standing_bolt_target(part, cand_delta, local_xy)
                robot_free_heights = []
                free_sols_by_h: dict[float, list[np.ndarray]] = {}
                robot_contacts = []
                for height in height_grid:
                    h_f = float(height)
                    sols_h, contacts = endpoint_robot_free_sols(cp + np.array([0.0, 0.0, h_f]), cR)
                    if sols_h:
                        robot_free_heights.append(h_f)
                        free_sols_by_h[h_f] = sols_h
                    elif contacts and not robot_contacts:
                        robot_contacts = contacts[:2]
                if not robot_free_heights:
                    continue
                min_robot_free_height = min(robot_free_heights)
                eval_robot_free_height = max(robot_free_heights)
                cp_eval = cp + np.array([0.0, 0.0, eval_robot_free_height])
                chigh = cp_eval.copy()
                chigh[2] += 0.15
                high_sols_k = [q for q in ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(chigh, cR)), q_tray_ref)
                    if robot_limits_ok(q)]
                if not high_sols_k:
                    continue
                kin_descent_ok = any(
                    all(robot_limits_ok(qh + s * (qd - qh)) for s in (0.25, 0.5, 0.75))
                    for qh in high_sols_k for qd in free_sols_by_h[eval_robot_free_height]
                )
                # Fast nominal swept clearance first (exact necessary condition for P <= 1e-3);
                # full Monte Carlo chance checks then run only on the top ranked candidates below.
                nom_desc_cl, _ = swept_fixture_clearance(
                    chigh, cR, cp_eval, cR, fx, fyaw, closed_gap_plan, mid,
                    part_rel=(crel[:3, :3].copy(), crel[:3, 3].copy()),
                    fixture_pose=fpose_tray, table_plane=tplane_tray)
                nom_open_cl, _ = swept_fixture_clearance(
                    cp_eval, cR, cp_eval, cR, fx, fyaw, closed_gap_plan,
                    gap1_m=release_gap_plan, fixture_pose=fpose_tray, table_plane=tplane_tray)
                nom_both_ok = bool(nom_desc_cl >= -0.0002 and nom_open_cl >= -0.0002)
                nom_min_cl = min(float(nom_desc_cl), float(nom_open_cl))
                witness = {"nominal_descent_clearance": float(nom_desc_cl),
                           "nominal_open_clearance": float(nom_open_cl)}
                turn_cost = abs((cand_delta + math.pi) % (2.0 * math.pi) - math.pi)
                robot_dir_world = -np.asarray(fx, dtype=np.float64)
                robot_dir_world /= max(float(np.linalg.norm(robot_dir_world)), 1e-9)
                robot_dir_local = rz(fyaw)[:2, :2].T @ robot_dir_world
                robot_score = float(np.dot(local_xy, robot_dir_local))
                tray_center_dist = float(np.linalg.norm(local_xy - np.asarray(tray_spec["xy"], dtype=np.float64)))
                witness["robot_free_heights"] = robot_free_heights
                witness["robot_endpoint_contacts"] = robot_contacts
                yaw_choices.append((kin_descent_ok, True, nom_both_ok,
                                    -round(min_robot_free_height, 3), nom_min_cl, -tray_center_dist,
                                    -turn_cost, robot_score,
                                    cand_delta, cp, cR, ctarget, crel, witness, local_xy.copy(),
                                    free_sols_by_h))
        if not yaw_choices:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "no reachable chance-feasible tray release pose"
            out["release_search"] = {"x_grid": xgrid.tolist(), "y_grid": ygrid.tolist(),
                                     "radial_margin": radial_margin}
            self.events.append(out)
            return out
        yaw_choices.sort(key=lambda x: x[:8], reverse=True)
        chosen_yaw_entry = yaw_choices[0]
        found_tray_entry = False
        for entry in yaw_choices[:24]:
            _cp_e, _cR_e, _crel_e, _w_e, _fsols = entry[9], entry[10], entry[12], entry[13], entry[15]
            for h_e in sorted(_w_e["robot_free_heights"]):
                cp_e = _cp_e + np.array([0.0, 0.0, h_e])
                chigh_e = cp_e + np.array([0.0, 0.0, 0.15])
                ch_e = chance_swept_fixture_clearance(
                    chigh_e, _cR_e, cp_e, _cR_e, fx, fyaw, closed_gap_plan, mid,
                    part_rel=(_crel_e[:3, :3].copy(), _crel_e[:3, 3].copy()), covariance=rel_cov,
                    fixture_pose=fpose_tray, table_plane=tplane_tray)
                op_e = chance_swept_fixture_clearance(
                    cp_e, _cR_e, cp_e, _cR_e, fx, fyaw, closed_gap_plan,
                    covariance=fixture_cov_plan, gap1_m=release_gap_plan,
                    fixture_pose=fpose_tray, table_plane=tplane_tray)
                if not (ch_e["feasible"] and op_e["feasible"]):
                    continue
                q_tr_e, _ = find_transport_and_descent_q(chigh_e, cp_e, _cR_e, _fsols[h_e], _crel_e)
                if q_tr_e is not None:
                    chosen_yaw_entry = entry
                    found_tray_entry = True
                    break
            if found_tray_entry:
                break
        (_transport_ok, _robot_free, _feasible, _neg_robot_height, _neg_probability, _clearance_score,
         _neg_turn, _robot_score, yaw_delta, pdest, Rdest, target_pos, rel, descent_witness,
         tray_local_xy, _chosen_fsols) = chosen_yaw_entry
        clearance = _clearance_score
        # The parallel pads are 27 mm tall in the vertical-release orientation. Release height is
        # therefore part of collision geometry, not a fixed task constant.
        release_offset = 0.0
        release_clearance = clearance
        release_witness = descent_witness

        def offset_chance(offset: float) -> dict:
            cp = pdest + np.array([0.0, 0.0, offset])
            chigh = cp.copy()
            chigh[2] += 0.15
            closed_gap_h = gap_for_g2f_cmd(close)
            release_gap_h = min(gap_for_g2f_cmd(1.0), float(spec["across_flats"]) + 0.008)
            fixture_cov_h = poses.get("fixture", (None, None, None))[2]
            chance = chance_swept_fixture_clearance(
                chigh, Rdest, cp, Rdest, fx, fyaw, closed_gap_h, mid,
                part_rel=(rel[:3, :3].copy(), rel[:3, 3].copy()), covariance=rel_cov,
                fixture_pose=fpose_tray, table_plane=tplane_tray)
            open_ch = chance_swept_fixture_clearance(
                cp, Rdest, cp, Rdest, fx, fyaw, closed_gap_h,
                covariance=fixture_cov_h, gap1_m=release_gap_h,
                fixture_pose=fpose_tray, table_plane=tplane_tray)
            sols_h, robot_contacts = endpoint_robot_free_sols(cp, Rdest)
            chance["robot_endpoint_free"] = bool(sols_h)
            chance["sols_h"] = sols_h
            chance["cp"] = cp
            chance["chigh"] = chigh
            chance["open_feasible"] = bool(open_ch["feasible"])
            chance["open_probability"] = float(open_ch["probability"])
            chance["open_clearance"] = float(open_ch["clearance"])
            chance["robot_endpoint_contacts"] = robot_contacts[:3]
            return chance

        # Release height is a planner decision under the same chance predicate. Do not choose the
        # lowest barely feasible height: that is a zero-margin contact plan by construction. Score a
        # continuous-height grid by feasibility, collision probability, then exact swept clearance.
        # A small lower-height term breaks exact ties toward less drop without overriding clearance.
        height_candidates = []
        evaluations = 0
        for height in height_grid:
            c = offset_chance(float(height))
            evaluations += 1
            both_ok = bool(c["feasible"] and c["open_feasible"])
            max_p = max(float(c["probability"]), float(c["open_probability"]))
            min_c = min(float(c["clearance"]), float(c["open_clearance"]))
            safe_margin = min(min_c, 0.006) if both_ok else min_c
            height_candidates.append((
                bool(c["robot_endpoint_free"]),
                both_ok,
                round(safe_margin, 4),
                (-float(height) if both_ok else -max_p),
                -max_p,
                float(height),
                c,
            ))
        height_candidates.sort(key=lambda x: x[:5], reverse=True)
        chosen_tuple = height_candidates[0]
        q_tr_path_chosen = None
        q_dest_chosen = None
        for cand_h in height_candidates:
            c_h = cand_h[6]
            if not c_h.get("sols_h"):
                continue
            q_tr_h, q_desc_h = find_transport_and_descent_q(
                c_h["chigh"], c_h["cp"], Rdest, c_h["sols_h"], rel)
            if q_tr_h is not None:
                chosen_tuple = cand_h
                q_tr_path_chosen = q_tr_h
                q_dest_chosen = q_desc_h
                break
        release_offset = float(chosen_tuple[5])
        chosen = chosen_tuple[6]
        release_clearance = float(chosen["clearance"])
        release_witness = {"collision_probability": chosen["probability"], "chance_eps": chosen["eps"]}
        offset_trials = {"continuous_bracket": [0.0, release_hi], "evaluations": evaluations}
        pdest = pdest + np.array([0.0, 0.0, release_offset])
        high = pdest.copy()
        high[2] += 0.15
        release_witness["robot_endpoint_free"] = chosen.get("robot_endpoint_free")
        release_witness["robot_endpoint_contacts"] = chosen.get("robot_endpoint_contacts", [])
        cov_diag = (np.diag(rel_cov).tolist() if rel_cov is not None and np.asarray(rel_cov).shape == (6, 6)
                    else None)
        out["descent_precheck"] = {"clearance": release_clearance, "witness": release_witness,
                                   "candidate_count": len(yaw_choices),
                                   "tray_local_xy": np.asarray(tray_local_xy).tolist(),
                                   "release_offset": release_offset, "offset_trials": offset_trials,
                                   "covariance_diag": cov_diag}
        if q_tr_path_chosen:
            highmove = MoveResult(True, 0.0, 0.0)
            for q_seg in q_tr_path_chosen:
                highmove = self.move_to_q_checked(q_seg, close, q_tol=0.012,
                                                  part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                                                  n_segments=8)
                if not highmove.ok:
                    break
        else:
            highmove = self.move_pinch_checked(high, Rdest, close, 0.005, 0.06, 0.24, 1.2,
                                               part_class=mid, part_name=part)
        out["transport"] = {"ok": highmove.ok, "reason": highmove.reason, "pos_err": highmove.pos_err,
                            "yaw_delta_deg": math.degrees(yaw_delta)}
        if not highmove.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "transport failed"
            self.events.append(out)
            return out

        if q_dest_chosen is not None:
            descend = self.move_to_q_checked(q_dest_chosen, close, q_tol=0.006,
                                             part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                                             n_segments=8)
        else:
            descend = self.move_pinch_checked(pdest, Rdest, close, 0.0025, 0.035, 0.08, 0.6,
                                              part_class=mid, part_name=part)
        if not descend.ok and descend.reason == "candidate path collision":
            # Perception/tracking can shift by 1-4 mm during transport; retry higher checked release heights
            # from the live pose before aborting. Every retry runs full chance-constrained move_to_q_checked.
            q_live = self.sim.q()
            for dz_retry in (0.005, 0.010, 0.015):
                if release_offset + dz_retry > release_hi + 0.015 + 1e-6:
                    break
                p_try = pdest + np.array([0.0, 0.0, dz_retry], dtype=np.float64)
                for q_try in ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_try, Rdest)), q_live):
                    if not robot_limits_ok(q_try):
                        continue
                    retry_res = self.move_to_q_checked(q_try, close, q_tol=0.006,
                                                       part_class=mid, part_name=part, uncertainty_cov=rel_cov,
                                                       n_segments=8)
                    if retry_res.ok:
                        descend = retry_res
                        pdest = p_try
                        release_offset += dz_retry
                        break
                if descend.ok:
                    break
        out["descent"] = {"ok": descend.ok, "reason": descend.reason, "pos_err": descend.pos_err,
                          "target_pinch": pdest.tolist(), "target_part": target_pos.tolist(),
                          "target_rotation": Rdest.tolist(), "actual_pinch": self.pinch_pos_world().tolist(),
                          "actual_q": self.sim.q().tolist()}
        if not descend.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "descent failed"
            self.events.append(out)
            return out

        Tbefore, _ = self.bolt_pose_world_and_covariance(part)
        pose_before = (Tbefore[:3, 3].copy() if Tbefore is not None
                       else self.part_pose_world(self.scene_parts()[part][1])[:3, 3].copy())
        release_pose = self.pinch_pos_world().copy()
        release_R = self.current_tool_rotation().copy()
        full_open_gap = gap_for_g2f_cmd(1.0)
        closed_gap = gap_for_g2f_cmd(close)
        # Release requires clearing the hex head, not opening the jaws to their full 127 mm stroke.
        # Full opening is much wider than the tray corridor and was the measured collision source.
        release_gap = min(full_open_gap, float(spec["across_flats"]) + 0.008)
        release_cmd = g2f_cmd_for_gap(release_gap)
        fixture_cov = poses.get("fixture", (None, None, None))[2]
        open_chance = chance_swept_fixture_clearance(
            release_pose, release_R, release_pose, release_R, fx, fyaw, closed_gap,
            covariance=fixture_cov, gap1_m=release_gap,
            fixture_pose=fpose_tray, table_plane=tplane_tray)
        retreat_candidates = []
        Rfix = rz(fyaw)[:2, :2]
        tool_back = -release_R[:, 2] / max(float(np.linalg.norm(release_R[:, 2])), 1e-9)
        up_back = tool_back + np.array([0.0, 0.0, 0.7])
        retreat_dirs = [("tool_back", tool_back), ("tool_up_back", up_back / max(float(np.linalg.norm(up_back)), 1e-9))]
        for label, local in (("tray_long_positive", [0.0, 1.0]), ("tray_long_negative", [0.0, -1.0]),
                             ("tray_short_positive", [1.0, 0.0]), ("tray_short_negative", [-1.0, 0.0])):
            dxy = Rfix @ np.asarray(local, dtype=np.float64)
            d_up = np.array([dxy[0], dxy[1], 0.55])
            retreat_dirs.extend([(label, np.array([dxy[0], dxy[1], 0.0])),
                                 (f"{label}_up", d_up / max(float(np.linalg.norm(d_up)), 1e-9))])
        for label, direction in retreat_dirs:
            if float(np.dot(direction, release_R[:, 2])) > math.sin(math.radians(15.0)) or abs(float(np.dot(direction, release_R[:, 0]))) > math.sin(math.radians(20.0)):
                continue
            target = release_pose + 0.14 * direction
            chance = chance_swept_fixture_clearance(release_pose, release_R, target, release_R, fx, fyaw, release_gap,
                                                    covariance=fixture_cov, fixture_pose=fpose_tray, table_plane=tplane_tray)
            clearance, witness = swept_fixture_clearance(release_pose, release_R, target, release_R, fx, fyaw, release_gap,
                                                         fixture_pose=fpose_tray, table_plane=tplane_tray)
            retreat_candidates.append({
                "label": label, "direction": direction, "target": target, "chance": chance, "clearance": float(clearance),
                "witness": witness, "score": (bool(chance["feasible"]), 1 if label in ("tool_back", "tool_up_back") else 0,
                                              -float(chance["probability"]), float(clearance)),
            })
        chosen_retreat = max(retreat_candidates, key=lambda c: c["score"])
        out["release_plan"] = {
            "strategy": "place_open_lateral_retreat", "release_gap": release_gap, "release_cmd": release_cmd,
            "open_collision_probability": open_chance["probability"], "open_feasible": bool(open_chance["feasible"]),
            "candidates": [{"label": c["label"], "feasible": bool(c["chance"]["feasible"]),
                            "collision_probability": c["chance"]["probability"], "clearance": c["clearance"]}
                           for c in retreat_candidates],
            "chosen": chosen_retreat["label"], "collision_probability": chosen_retreat["chance"]["probability"],
            "clearance": chosen_retreat["clearance"],
        }
        if not open_chance["feasible"] or not chosen_retreat["chance"]["feasible"]:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "release collision chance exceeds tolerance"
            self.events.append(out)
            return out
        self.hold_gripper(release_cmd, 0.7)
        if part in getattr(self, "grasp_tracking", {}):
            self.grasp_tracking[part]["active"] = False
        self._clear_held_class_prior()
        poses_rel = self.scene_parts()
        pose_after = self.part_pose_world(poses_rel[part][1])[:3, 3].copy() if part in poses_rel else pose_before.copy()
        retreat = self.move_pinch_checked(chosen_retreat["target"], release_R, release_cmd, 0.008, 0.08, 0.16)
        if not retreat.ok and q_tr_path_chosen:
            retreat = self.move_to_q_checked(q_tr_path_chosen[-1], release_cmd, q_tol=0.015, n_segments=8)
            if retreat.ok:
                self.hold_gripper(1.0, 0.15)
        elif retreat.ok:
            lift_p = self.pinch_pos_world() + np.array([0.0, 0.0, 0.12])
            lift = self.move_pinch_checked(lift_p, self.current_tool_rotation(), 1.0, 0.008, 0.08, 0.16)
            retreat = MoveResult(bool(lift.ok), lift.pos_err, lift.ori_err, lift.reason if not lift.ok else retreat.reason)
        self._wait_for_observation_after(self._sim_time())
        standing_observation = self.observe_continuous_upright(part, seconds=2.0, target_pos=target_pos, part_class=mid)
        poses_fin = self.scene_parts()
        obs_fin_part = part
        if obs_fin_part not in poses_fin or float(np.linalg.norm(self.part_pose_world(poses_fin[obs_fin_part][1])[:2, 3] - target_pos[:2])) > 0.15:
            fin_matches = [(float(np.linalg.norm(self.part_pose_world(T_c)[:2, 3] - target_pos[:2])), pid)
                           for pid, (m_c, T_c, _c) in poses_fin.items()
                           if m_c == mid and float(np.linalg.norm(self.part_pose_world(T_c)[:2, 3] - target_pos[:2])) <= 0.15]
            if fin_matches:
                obs_fin_part = min(fin_matches)[1]
        if standing_observation.get("settled_pose") is not None and (obs_fin_part not in poses_fin or standing_observation.get("ok")):
            final_pose = np.asarray(standing_observation["settled_pose"], dtype=np.float64)
            final_axis = np.asarray(standing_observation["settled_axis"], dtype=np.float64)
        else:
            final_pose = self.part_pose_world(poses_fin[obs_fin_part][1])[:3, 3].copy() if obs_fin_part in poses_fin else pose_after.copy()
            final_axis = self.bolt_axis_world(obs_fin_part) if obs_fin_part in poses_fin else desired.copy()
        out.update({
            "release": {"pose_before": pose_before.tolist(), "pose_after": pose_after.tolist()},
            "retreat": {"ok": retreat.ok, "reason": retreat.reason}, "settled_pose": final_pose.tolist(),
            "settled_axis": final_axis.tolist(),
            "settled_tilt_deg": math.degrees(float(math.acos(max(-1.0, min(1.0, float(np.dot(final_axis, desired))))))),
            "standing_observation": standing_observation, "protective_stop": self.sim.stop,
            "co_motion_verified": bool(pick.get("co_motion_verified")),
            "settle_hold_s": float(standing_observation.get("observed_seconds", 0.0)),
            "ok": bool(standing_observation.get("ok") and self.sim.stop is None),
        })
        if not out["ok"]:
            out["failure"] = "continuous upright observation failed"
        self.events.append(out)
        return out

    def run_nut_to_seat(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        preferred = fyaw + math.pi / 2.0
        T = self.scene_parts()[part][1]
        if self.nut_posture(T) != "flat":
            if not self.grasp_reorient_edge_nut(part, seat=seat):
                return False
            if self.grasp_evidence.get(part, {}).get("verified") and float(self.sim.gripper()) < 0.8:
                return self.seat_nut_pocket(part, seat)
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
STANDING_SETTLE_HOLD_S = 2.2
APERTURE_INTERPRETATION_ALLOWANCE_M = 0.001
APERTURE_CALIBRATION_ALLOWANCE_M = 0.001
GRASP_CONTACT_COMPRESSION_M = 0.0075  # compliant-pad/object indentation already used by the close target
PINCH_POSE_ALLOWANCE_M = 0.002  # measured servo/pinch positioning allowance; see design constants audit


def aperture_slack_m(cov: np.ndarray | None = None) -> float:
    """Aperture slack: calibration/interpolation noise plus measured object-pose covariance.

    The 1 mm calibration terms come from the MuJoCo gap-table repeatability measurements. Object
    aperture interpretation additionally inherits the perceived pose covariance; ignoring it would
    reject feasible contact solely because perception uncertainty was large.
    """
    return (APERTURE_INTERPRETATION_ALLOWANCE_M + APERTURE_CALIBRATION_ALLOWANCE_M
            + pose_uncertainty_margin(cov))


def grasp_pose_slack_m(cov: np.ndarray | None = None) -> float:
    """Pad-relative pose slack from pinch calibration and measured object-pose uncertainty."""
    return PINCH_POSE_ALLOWANCE_M + pose_uncertainty_margin(cov)


def hex_fit_yaw(part_across_flats: float, pocket_across_flats: float) -> float:
    """Largest centred yaw error clearing a hex pocket, identical to the engine CAD formula."""
    corner = part_across_flats / math.sqrt(3.0)
    apothem = 0.5 * pocket_across_flats
    return max(0.0, math.radians(30.0) - math.acos(min(1.0, apothem / corner)))


def nut_seat_geometry_diagnostics(part_class: str, T_world: np.ndarray, seat_id: str) -> dict:
    """Measured components of the exact hex-pocket seat test."""
    part = PARTS[part_class]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    pos = np.asarray(T_world, dtype=np.float64)[:3, 3]
    R = np.asarray(T_world, dtype=np.float64)[:3, :3]
    tilt = math.acos(min(1.0, max(-1.0, abs(float(R[2, 2])))))
    centre = np.asarray(seat["xy"], dtype=np.float64)
    clearance = 0.5 * (float(seat["flats_m"]) - float(part["across_flats"]))
    centre_error = float(np.linalg.norm(pos[:2] - centre))
    z_rest = float(seat["floor_z"]) + 0.5 * float(part["thickness"])
    z_error = float(pos[2] - z_rest)
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    yaw_err = (yaw - (math.pi / 2.0)) % (math.pi / 3.0)  # pocket flat normal is fixture-local +y
    yaw_err = float(min(yaw_err, math.pi / 3.0 - yaw_err))
    yaw_limit = float(hex_fit_yaw(float(part["across_flats"]), float(seat["flats_m"])) + NUT_YAW_SLACK_RAD)
    return {"centre_error": centre_error, "centre_limit": float(clearance + NUT_CENTRE_SLACK_M),
            "z": float(pos[2]), "z_rest": float(z_rest), "z_error": z_error,
            "z_limit": float(FACE_HEIGHT_TOL_M), "tilt": float(tilt), "tilt_limit": float(UPRIGHT_TILT_RAD),
            "yaw_error": yaw_err, "yaw_limit": yaw_limit,
            "valid_target": bool(part["kind"] == "nut" and seat["kind"] == "hex_pocket" and fitting_seat(part_class, seat_id))}


def nut_seat_geometry_ok(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """Exact geometric hex-pocket seat test using CAD dimensions and the engine's tolerances."""
    d = nut_seat_geometry_diagnostics(part_class, T_world, seat_id)
    return bool(d["valid_target"] and d["tilt"] <= d["tilt_limit"] and
                d["centre_error"] <= d["centre_limit"] and abs(d["z_error"]) <= d["z_limit"] and
                d["yaw_error"] <= d["yaw_limit"])


_POCKET_VOID_CACHE: dict[str, dict] = {}


def pocket_void_collision_data(seat_id: str) -> dict:
    """Convex CAD pocket void: vertical hex prism plus its linear mouth frustum."""
    if seat_id in _POCKET_VOID_CACHE:
        return _POCKET_VOID_CACHE[seat_id]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    flats = float(seat["flats_m"])
    chamfer = 0.004
    z_mouth = float(seat["top_z"]) - chamfer
    verts = []
    for z, fl in ((float(seat["floor_z"]), flats), (z_mouth, flats),
                  (float(seat["top_z"]), flats + 2.0 * chamfer)):
        for x, y in regular_hex_vertices(fl):
            verts.append([x + float(seat["xy"][0]), y + float(seat["xy"][1]), z])
    _POCKET_VOID_CACHE[seat_id] = convex_collision_data(np.asarray(verts, dtype=np.float64))
    return _POCKET_VOID_CACHE[seat_id]


def part_occupies_seat_geometry(part_class: str, T_world: np.ndarray, seat_id: str) -> bool:
    """True when the oriented part collision hull overlaps the chamfered CAD pocket void."""
    T = np.asarray(T_world, dtype=np.float64)
    shape = transform_convex_data(part_hull_collision_data(part_class), T[:3, :3], T[:3, 3])
    void = pocket_void_collision_data(seat_id)
    return bool(sat_convex_clearance(shape, void) < -1e-9)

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
                 frozenset({("GripperOpen", ()), ("GraspableFlat", ("?o",)), ("Posture", ("?o", "flat"))}),
                 frozenset({("Holding", ("?o", "flat_nut"))}),
                 frozenset({("GripperOpen", ()), ("GraspableFlat", ("?o",)), ("AtTable", ("?o",))}),
                 0, {"hand": 1}),
        Operator("grasp_reorient_edge_nut_direct", "pick", ("?o", "?s"),
                 {"?o": nut_classes, "?s": seat_classes},
                 frozenset({("GripperOpen", ()), ("Posture", ("?o", "on_edge")),
                            ("FitsSeat", ("?o", "?s")), ("SeatAvailableFor", ("?o", "?s")),
                            ("DirectEdgeGraspPreferred", ("?o", "?s"))}),
                 frozenset({("Holding", ("?o", "flat_nut"))}),
                 frozenset({("GripperOpen", ()), ("Posture", ("?o", "on_edge")), ("AtTable", ("?o",))}),
                 0, {"hand": 1}),
        Operator("reorient_edge_nut_flat", "reorient", ("?o",), {"?o": nut_classes},
                 frozenset({("GripperOpen", ()), ("Posture", ("?o", "on_edge"))}),
                 frozenset({("Posture", ("?o", "flat")), ("GraspableFlat", ("?o",))}),
                 frozenset({("Posture", ("?o", "on_edge"))}),
                 0, {"hand": 1}),
        Operator("seat_nut_pocket", "place", ("?o", "?s"), {"?o": nut_classes, "?s": seat_classes},
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatAvailableFor", ("?o", "?s")), ("FitsSeat", ("?o", "?s"))}),
                 frozenset({("GripperOpen", ()), ("InSeat", ("?o", "?s"))}),
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatAvailableFor", ("?o", "?s"))}),
                 0, {"hand": 1}),
    ]


def fitting_seat(part_class: str, seat_id: str) -> bool:
    return part_class.startswith("nut_") and seat_id == "hex_" + part_class.removeprefix("nut_")


class HybridSymbolicExecutor:
    """Closed-loop schema executor: perceive hand-owned atoms, plan with the shared FF/A* planner,
    execute geometry-checked primitives, then perceive again. Continuous parameters remain in
    HybridExecutor; symbolic schemas remain owned and auditable."""

    def __init__(self, sim, goals: dict[str, str] | None = None, budget_s: float | None = None,
                 ordered: bool = False, goal_specifications=None):
        self.driver = HybridExecutor(sim, budget_s)
        self.sim = sim
        self.goal_seats = dict(goals or {})
        self.goal_specifications = tuple(goal_specifications) if goal_specifications is not None else None
        self.bindings = []
        self.binding_history: list[dict] = []
        self._bound_classes: dict[str, str] = {}
        self._binding_locked = False
        self.ordered = bool(ordered)
        self.operators = make_operators()
        self.actions: list[dict] = []
        self.events: list[dict] = []

    def _binding_expected_cost(self, scene, obj, seat: str) -> float:
        """Continuous surrogate for planner cost: travel distance, posture recovery and uncertainty."""
        try:
            poses = object_poses(scene)
            fx, fyaw = self.driver.fixture_state(poses)
            seat_xy = seat_world_pos(fx, fyaw, seat)
            xy = float(np.linalg.norm(obj.pose.to_matrix()[:3, 3][:2] - seat_xy[:2]))
        except Exception:
            xy = 0.0
        posture_penalty = 0.0
        try:
            if self.driver.nut_posture(obj.pose.to_matrix()) == "edge":
                posture_penalty = 0.10
        except Exception:
            pass
        cov = np.asarray(getattr(obj, "pose_covariance", np.zeros((6, 6))), dtype=np.float64)
        uncertainty = math.sqrt(max(float(np.trace(cov[:3, :3])), 0.0)) if cov.shape == (6, 6) else 0.0
        return xy + posture_penalty + uncertainty

    def _refresh_goal_binding(self, only_parts: set[str] | None = None) -> None:
        """Re-bind all unseated, unheld goals probabilistically over the current perceived scene."""
        if self.goal_specifications is None:
            return
        from brain.symskill.goal_binding import (  # noqa: PLC0415
            _normalized_distribution,
            bind_goal_instances,
            expand_quantified_goals,
        )

        scene = self.sim.scene()
        scene_ids = {o.id for o in scene.objects}

        def _log_binding(b, rebound_from=None):
            obj = next((o for o in scene.objects if o.id == b.object_id), None) if b.object_id else None
            rec = {
                "goal_index": b.goal_index, "target_class": b.target_class, "seat": b.seat,
                "object_id": b.object_id, "posterior": b.posterior, "class_probability": b.class_probability,
                "existence": b.existence, "assignment_confidence": b.assignment_confidence,
                "expected_cost": b.expected_cost, "alternatives": [dict(a.__dict__) for a in b.alternatives],
                "object_pose": (obj.pose.to_matrix().tolist() if obj is not None else None),
            }
            if rebound_from is not None:
                rec["rebound_from"] = rebound_from
            self.binding_history.append(rec)

        def _expand_specs_with_flags() -> tuple[list, list[bool]]:
            expanded_all: list = []
            from_all: list[bool] = []
            for raw_spec in self.goal_specifications:
                is_all = getattr(raw_spec, "quantifier", "one") == "all"
                for item in expand_quantified_goals([raw_spec], scene):
                    expanded_all.append(replace(item, order=len(expanded_all)))
                    from_all.append(is_all)
            return expanded_all, from_all

        established = getattr(self, "_established_goal_classes", None)
        if established is None:
            established = {}
            self._established_goal_classes = established

        if not self.bindings:
            self._expanded_goal_specs, self._expanded_from_all = _expand_specs_with_flags()
            new_bindings = list(bind_goal_instances(
                self.goal_specifications, scene,
                cost_of=lambda obj, seat: self._binding_expected_cost(scene, obj, seat)))
            for b in new_bindings:
                is_quant_all = (
                    self._expanded_from_all[b.goal_index]
                    if b.goal_index < len(self._expanded_from_all)
                    else False
                )
                if (
                    not is_quant_all
                    and b.object_id is not None
                    and b.assignment_confidence >= 0.5
                    and b.class_probability >= 0.5
                ):
                    established[b.goal_index] = (b.target_class, b.seat)
                _log_binding(b)
        else:
            expanded_specs = getattr(self, "_expanded_goal_specs", None)
            expanded_from_all = getattr(self, "_expanded_from_all", None)
            if not expanded_specs or expanded_from_all is None:
                expanded_specs, expanded_from_all = _expand_specs_with_flags()
                self._expanded_goal_specs = expanded_specs
                self._expanded_from_all = expanded_from_all
            pinned_ids, pinned_seats, specs_to_rebind, indices_to_rebind = set(), set(), [], []
            for idx, b in enumerate(self.bindings):
                spec_b = (
                    expanded_specs[b.goal_index]
                    if b.goal_index < len(expanded_specs)
                    else self.goal_specifications[b.goal_index]
                )
                is_pinned = (b.object_id is not None and (
                    self._seat_state(b.object_id, b.seat)
                    or self._holding_state(b.object_id)
                    or (only_parts is not None and b.object_id not in only_parts)
                ))
                if is_pinned:
                    pinned_ids.add(b.object_id)
                    if b.seat and b.seat != "tray" and not spec_b.on_kind:
                        pinned_seats.add(b.seat)
                else:
                    is_qa = (
                        expanded_from_all[b.goal_index]
                        if b.goal_index < len(expanded_from_all)
                        else False
                    )
                    est_b = established.get(b.goal_index)
                    if (
                        not is_qa
                        and est_b is not None
                        and getattr(spec_b, "target_class", None) is None
                        and est_b[0] in PARTS
                        and est_b[1] in FIXTURE_SEATS_LOCAL
                        and len(self.bindings) > 1
                    ):
                        spec_b = replace(spec_b, target_class=est_b[0], seat=est_b[1])
                    specs_to_rebind.append(spec_b)
                    indices_to_rebind.append(idx)
            if not specs_to_rebind:
                return
            filtered_scene = replace(scene, objects=tuple(o for o in scene.objects if o.id not in pinned_ids))
            rebound = bind_goal_instances(
                specs_to_rebind, filtered_scene,
                cost_of=lambda obj, seat: self._binding_expected_cost(filtered_scene, obj, seat),
                occupied_seats=pinned_seats)
            new_bindings = list(self.bindings)
            rebind_set = set(indices_to_rebind)
            claimed_classes = {
                nb.target_class for i_nb, nb in enumerate(new_bindings)
                if i_nb not in rebind_set and nb.object_id is not None
            } | {rb_o.target_class for rb_o in rebound if rb_o.object_id is not None}
            unclaimed_old = [
                (new_bindings[i_nb].target_class, new_bindings[i_nb].seat)
                for i_nb in indices_to_rebind
                if new_bindings[i_nb].target_class in PARTS
                and new_bindings[i_nb].target_class not in claimed_classes
            ]
            for idx, rb in zip(indices_to_rebind, rebound, strict=True):
                old = new_bindings[idx]
                updated = replace(rb, goal_index=old.goal_index)
                is_quant_all = (
                    expanded_from_all[old.goal_index]
                    if old.goal_index < len(expanded_from_all)
                    else (
                        getattr(self.goal_specifications[old.goal_index], "quantifier", "one") == "all"
                        if old.goal_index < len(self.goal_specifications)
                        else False
                    )
                )
                est = established.get(old.goal_index)
                spec_upd = (
                    expanded_specs[old.goal_index]
                    if old.goal_index < len(expanded_specs)
                    else (
                        self.goal_specifications[old.goal_index]
                        if old.goal_index < len(self.goal_specifications)
                        else None
                    )
                )
                if not is_quant_all:
                    if est is not None and updated.object_id is not None and (updated.target_class != est[0] or updated.seat != est[1]):
                        p_est = 0.0
                        if updated.object_id == old.object_id:
                            obj_same = next((o for o in scene.objects if o.id == updated.object_id), None)
                            if obj_same is not None:
                                p_est = float(_normalized_distribution(obj_same).get(est[0], 0.0))
                        if updated.object_id == old.object_id and p_est >= 0.15:
                            updated = replace(updated, target_class=est[0], seat=est[1], class_probability=p_est)
                        elif (
                            updated.object_id == old.object_id
                            and updated.class_probability >= 0.70
                            and (spec_upd is None or getattr(spec_upd, "target_class", None) is None)
                        ):
                            # Same physical track refined its class posterior under a wildcard/size-matching
                            # goal spec; adopt the refined class/seat instead of hallucinating the stale one.
                            established[old.goal_index] = (updated.target_class, updated.seat)
                        else:
                            # Do not silently switch an established comparative/spatial goal to a different-class
                            # decoy when the true target is temporarily occluded; leave unbound for active look.
                            updated = replace(updated, object_id=None, target_class=est[0], seat=est[1])
                    elif est is None and updated.object_id is not None and updated.assignment_confidence >= 0.5 and updated.class_probability >= 0.5:
                        established[old.goal_index] = (updated.target_class, updated.seat)
                elif updated.object_id is None:
                    if old.target_class in PARTS and old.target_class not in claimed_classes:
                        updated = replace(updated, target_class=old.target_class, seat=old.seat)
                        claimed_classes.add(old.target_class)
                        if (old.target_class, old.seat) in unclaimed_old:
                            unclaimed_old.remove((old.target_class, old.seat))
                    elif unclaimed_old:
                        u_cls, u_seat = unclaimed_old.pop(0)
                        updated = replace(updated, target_class=u_cls, seat=u_seat)
                        claimed_classes.add(u_cls)
                new_bindings[idx] = updated
                if updated.object_id != old.object_id or updated.target_class != old.target_class:
                    _log_binding(updated, rebound_from=old.object_id)

        self.bindings = new_bindings
        self.goal_seats = {b.object_id: b.seat for b in new_bindings if b.object_id is not None}
        self._bound_classes = {b.object_id: b.target_class for b in new_bindings if b.object_id is not None}
        self.driver._bound_classes = dict(self._bound_classes)

    def _active_look_for_unbound(self, *, target_pos: np.ndarray | None = None) -> bool:
        """Look again via the existing EIG active wrist view when a goal binding is unresolved."""
        if getattr(getattr(self, "sim", None), "provider", None) is None:
            newest = float(self.sim.observation_time()) if hasattr(self.sim, "observation_time") else 0.0
            if hasattr(self.sim, "wait_for_observation_after"):
                return bool(self.driver._wait_for_observation_after(newest + 1e-9))
            return False
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        bindings_list = list(getattr(self, "bindings", ()) or ())
        slot_cls = next(
            (b.target_class for b in bindings_list if b.object_id is None and b.target_class in PARTS),
            None,
        )
        if slot_cls is None:
            slot_cls = next((b.target_class for b in bindings_list if b.target_class in PARTS), "nut_m30")
        if target_pos is None:
            cands_look: list[np.ndarray] = []
            if "fixture" in poses:
                fx, fyaw = self.driver.fixture_state(poses)
                fpose = fixture_pose_world(poses)
                for b in bindings_list:
                    if b.seat in FIXTURE_SEATS_LOCAL and (
                        b.object_id is None or (b.object_id, b.seat) not in getattr(self.driver, "verified_seats", {})
                    ):
                        cands_look.append(seat_world_pos(fx, fyaw, b.seat, fixture_pose=fpose))
            non_fix = [self.driver.part_pose_world(T)[:3, 3] for pid, (_m, T, _c) in poses.items() if pid != "fixture"]
            if non_fix:
                cands_look.append(np.mean(non_fix, axis=0))
            if "fixture" in poses:
                fpose = fixture_pose_world(poses)
                for loc in ([-0.18, 0.0, 0.02], [0.0, -0.22, 0.02], [0.0, 0.22, 0.02]):
                    cands_look.append(fpose[:3, :3] @ np.array(loc, dtype=np.float64) + fpose[:3, 3])
            txy = np.array([0.48, 0.0], dtype=np.float64)
            cands_look.append(np.array([txy[0], txy[1], self.driver.table_z_at(txy) + 0.02], dtype=np.float64))
            idx = int(getattr(self, "_active_look_cursor", 0))
            self._active_look_cursor = idx + 1
            target_pos = cands_look[idx % len(cands_look)]
        res = self.driver.observe_bolt_axis_with_wrist("active_rebind", target_pos, slot_cls)
        return bool(res.get("ok"))

    def _rebind_standing_bolt(self) -> str | None:
        self._refresh_goal_binding()
        return self.bindings[0].object_id if self.bindings else None

    def run_standing_bolt(self) -> dict:
        """Execute a standing-bolt goal with dynamic re-binding and failure-informed retries."""
        alpha, beta = 2.0, 1.0
        last_failure = None
        while not self.driver.out_of_time():
            bound_part = self._rebind_standing_bolt()
            if bound_part is None:
                self._active_look_for_unbound()
                bound_part = self._rebind_standing_bolt()
                if bound_part is None:
                    beta += 1.0
                    if alpha / (alpha + beta) < 0.25:
                        break
                    continue
            standing = self.driver.stand_bolt_in_tray(bound_part, rebind_fn=self._rebind_standing_bolt)
            if standing.get("ok"):
                return {"success": True, "atoms": set(), "failure": None,
                        "events": self.driver.events, "bindings": list(self.binding_history)}
            last_failure = standing.get("failure")
            beta += 1.0
            if alpha / (alpha + beta) < 0.25:
                break
        return {"success": False, "atoms": set(), "failure": last_failure or "stand_bolt_in_tray failed",
                "events": self.driver.events, "bindings": list(self.binding_history)}

    def _rebind_missing_goals(self, missing_ids: list[str]) -> bool:
        """Re-bind missing goals via probabilistic `_refresh_goal_binding`."""
        before = dict(self.goal_seats)
        self._refresh_goal_binding(only_parts=set(missing_ids))
        return self.goal_seats != before

    def _part_fixture_frame(self, T: np.ndarray, fixture_xy: np.ndarray, fyaw: float,
                            fixture_pose: np.ndarray | None = None) -> np.ndarray:
        """Part pose in fixture-local/tabletop coordinates, the frame of the CAD seat dimensions."""
        p = self.driver._world_pos(T)
        if fixture_pose is not None:
            Tworld = np.eye(4)
            Tworld[:3, :3] = T[:3, :3]
            Tworld[:3, 3] = p
            return np.linalg.inv(np.asarray(fixture_pose, dtype=np.float64)) @ Tworld
        c, sn = math.cos(fyaw), math.sin(fyaw)
        Rfix = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        out = np.eye(4)
        out[:3, :3] = Rfix.T @ T[:3, :3]
        d = p - np.array([fixture_xy[0], fixture_xy[1], 0.0])
        out[:3, 3] = Rfix.T @ d
        return out

    def _seat_state(self, part: str, seat: str) -> bool:
        if (part, seat) in getattr(self.driver, "verified_seats", {}):
            return True
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            # In camera-fed mode, task seating requires Checkpoint 2 direct wrist CAD verification
            # (or a freshly matched, non-predicted static camera observation).
            scene = self.sim.scene()
            obj = next((o for o in scene.objects if o.id == part), None)
            modes = getattr(obj, "pose_modes", ()) or () if obj is not None else ()
            if modes and bool(modes[0].get("tracked_prediction", False)):
                return False
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        if part not in poses or "fixture" not in poses:
            return False
        mid, T, _cov = poses[part]
        mid = getattr(self, "_bound_classes", {}).get(part, mid)
        if not fitting_seat(mid, seat):
            return False
        fx, fyaw = self.driver.fixture_state(poses)
        world_pos = getattr(self.driver, "_world_pos", None)
        fpose = None
        if world_pos is not None:
            Tf = np.asarray(poses["fixture"][1], dtype=np.float64).copy()
            Tf[:3, 3] = world_pos(Tf)
            fpose = Tf
        return nut_seat_geometry_ok(mid, self._part_fixture_frame(T, fx, fyaw, fpose), seat)

    def _holding_state(self, part: str) -> bool:
        """Observable grasp belief: calibrated aperture, no-load tracking, pad-relative pose and
        verified support/co-motion lift evidence.

        No private simulator contact state is used. Grasp evidence combines measured aperture
        against part width, perceived part pose relative to the pads, and the verified attachment
        lift. Compliant pads make raw finger stall ambiguous, so stall is not treated as decisive.
        """
        if not hasattr(self.driver, "scene_parts"):
            return False
        poses = self.driver.scene_parts()
        tracked_fn = getattr(self.driver, "tracked_part_pose_world", None)
        tracked = tracked_fn(part) if tracked_fn is not None else None
        evidence = getattr(self.driver, "grasp_evidence", {}).get(part, {})
        use_tracked = bool(evidence.get("verified")) and tracked is not None
        bound_classes = getattr(self, "_bound_classes", {})
        if part in poses:
            mid, T, cov = poses[part]
            mid = bound_classes.get(part, mid)
        elif use_tracked:
            mid = bound_classes.get(part)
            T = tracked
            cov = getattr(self.driver, "grasp_tracking", {}).get(part, {}).get("covariance")
        else:
            return False
        # Width along the actual finger-opening axis, from the oriented collision hull and CAD
        # manifest geometry. Hex width varies between across-flats and corner-corner diameter.
        if (use_tracked and evidence.get("aperture_part_width") is not None
                and evidence.get("aperture_slack") is not None):
            width = float(evidence["aperture_part_width"])
            slack = float(evidence["aperture_slack"])
        else:
            if mid is None or mid not in PARTS:
                return False
            Rpart = tracked[:3, :3] if use_tracked else T[:3, :3]
            axis = self.driver.current_tool_rotation()[:, 0]
            proj = (part_hull_points(mid) @ Rpart.T) @ axis
            width = float(np.max(proj) - np.min(proj))
            slack = aperture_slack_m(cov)
        measured_cmd = float(self.sim.gripper())
        gap = gap_for_g2f_cmd(measured_cmd)
        if not (width - GRASP_CONTACT_COMPRESSION_M - slack <= gap <= width + slack):
            return False
        centre = tracked[:3, 3] if use_tracked else self.driver._world_pos(T)
        pinch = self.driver.pinch_pos_world()
        pose_slack = grasp_pose_slack_m(cov)
        rel = evidence.get("rel") if use_tracked else None
        if isinstance(rel, np.ndarray) and rel.shape == (4, 4):
            # The pinch point is not the part centre. Compare the centre with the verified
            # part-in-tool attachment instead of requiring a millimetre-scale offset to vanish.
            expected = pinch + self.driver.current_tool_rotation() @ rel[:3, 3]
            pose_close = float(np.linalg.norm(centre - expected)) <= max(0.012, pose_slack)
        else:
            xy_close = float(np.linalg.norm(centre[:2] - pinch[:2])) <= pose_slack
            thickness = PARTS[mid].get("thickness")
            z_close = (thickness is None or
                       abs(float(centre[2] - pinch[2])) <= 0.5 * float(thickness) + pose_slack)
            pose_close = xy_close and z_close
        if not pose_close:
            return False
        # A grasp is believed only after a lift has produced both support separation and rigid
        # part/tool co-motion. Absolute height is not evidence: a nut seated in a deep pocket is high
        # but still supported. Do not re-test that verified attachment against an asynchronous
        # camera scene: during transport its exposure predates the current encoder pose, so even a
        # correct grasp can look inconsistent. Aperture plus the propagated attachment pose above
        # remain the current evidence; verified support separation plus co-motion is the decisive
        # attachment test.
        return bool(evidence.get("verified"))

    def _order_ready(self, part: str) -> bool:
        if not self.ordered:
            return True
        order = list(self.goal_seats)
        idx = order.index(part)
        return all(self._seat_state(prior, self.goal_seats[prior]) for prior in order[:idx])

    def perceive(self) -> frozenset:
        with_existence = getattr(self.driver, "scene_parts_with_existence", None)
        if with_existence is None:
            poses = self.driver.scene_parts()
            existence = {name: 1.0 for name in poses}
        else:
            poses, existence = with_existence()
        atoms = set()
        parts = set(self.goal_seats)
        seats = set(self.goal_seats.values())
        seated = {p: self._seat_state(p, s) for p, s in self.goal_seats.items()}
        grip_open = float(getattr(self.sim, "g_cmd", self.sim.gripper())) > 0.8
        if grip_open:
            atoms.add(("GripperOpen", ()))
        fpose = None
        world_pos = getattr(self.driver, "_world_pos", None)
        if "fixture" in poses and world_pos is not None:
            Tf = np.asarray(poses["fixture"][1], dtype=np.float64).copy()
            Tf[:3, 3] = world_pos(Tf)
            fpose = Tf
        table_z_fn = getattr(self.driver, "table_z_at", lambda _xy: 0.0)
        for p in parts:
            seat = self.goal_seats[p]
            if p not in poses:
                if seated[p]:
                    atoms.add(("InSeat", (p, seat)))
                elif self._holding_state(p):
                    atoms.add(("FitsSeat", (p, seat)))
                    atoms.add(("Holding", (p, "flat_nut")))
                continue
            mid, T, _cov = poses[p]
            mid = getattr(self, "_bound_classes", {}).get(p, mid)
            atoms.add(("FitsSeat", (p, seat)))
            pw = self.driver._world_pos(T)
            z_above_table = float(pw[2]) - float(table_z_fn(pw[:2]))
            holding = self._holding_state(p)
            fx, fyaw = self.driver.fixture_state(poses)
            Tfix = self._part_fixture_frame(T, fx, fyaw, fpose)
            mouth_resting = (not seated[p] and fitting_seat(mid, seat)
                             and part_occupies_seat_geometry(mid, Tfix, seat))
            if holding:
                atoms.add(("Holding", (p, "flat_nut")))
            else:
                posture = self.driver.nut_posture(T)
                atoms.add(("Posture", (p, posture)))
                if z_above_table < 0.055 and not seated[p]:
                    atoms.add(("AtTable", (p,)))
                if mouth_resting:
                    atoms.add(("OnSeatMouth", (p, seat)))
                # Lip resting is an explicit supported-flat state. The same pick schema can re-grasp
                # it; there is no recovery-only action or hidden retry branch.
                if posture == "flat" and not seated[p] and (z_above_table < 0.055 or mouth_resting):
                    atoms.add(("GraspableFlat", (p,)))
                if posture == "on_edge" and not seated[p] and hasattr(self.driver, "plan_edge_nut_grasp"):
                    excl_edge = getattr(self, "_excluded_edge_keys", {}).get(p)
                    edge_plan = self.driver.plan_edge_nut_grasp(
                        p, seat=seat, part_class=mid, excluded_keys=excl_edge)
                    if edge_plan is not None and edge_plan.get("strategy") == "direct_seat":
                        atoms.add(("DirectEdgeGraspPreferred", (p, seat)))
            if seated[p]:
                atoms.add(("InSeat", (p, seat)))
        fx, fyaw = self.driver.fixture_state(poses)
        overlapping: dict[str, dict[str, float]] = {seat: {} for seat in seats}
        for seat in seats:
            for pname, (pmid, pT, _pcov) in poses.items():
                if pname == "fixture" or pmid not in PARTS:
                    continue
                if part_occupies_seat_geometry(pmid, self._part_fixture_frame(pT, fx, fyaw, fpose), seat):
                    overlapping[seat][pname] = float(existence.get(pname, 1.0))
        for pname, seat in getattr(self.driver, "verified_seats", {}):
            if seat in overlapping:
                overlapping[seat][pname] = 1.0

        def independent_union(probabilities) -> float:
            return float(1.0 - np.prod([1.0 - np.clip(p, 0.0, 1.0) for p in probabilities]))

        occupancy_probability = {seat: independent_union(parts.values()) for seat, parts in overlapping.items()}
        for seat in seats:
            if occupancy_probability[seat] < 0.5:
                atoms.add(("SeatEmpty", (seat,)))
        # SeatEmpty is the geometric void test. SeatAvailableFor is the planning fact: the same goal
        # part may be the sole lip occupant and can be re-grasped without treating its own presence as
        # another part blocking the seat.
        for p, seat in self.goal_seats.items():
            others = [probability for name, probability in overlapping.get(seat, {}).items() if name != p]
            if independent_union(others) < 0.5:
                atoms.add(("SeatAvailableFor", (p, seat)))
        if self.ordered:
            for pname in self.goal_seats:
                if self._order_ready(pname):
                    atoms.add(("OrderReady", (pname,)))
        return frozenset(atoms)

    def unobserved_unseated_goal_parts(self, poses: dict) -> list[str]:
        """Goal parts whose absence from the camera scene blocks progress.

        A verified seated part may remain occluded inside its pocket for the rest of the episode,
        and a verified held part is encoder-propagated through wrist occlusion. Only unseated,
        unheld goal parts need a table observation before planning can continue.
        """
        return [p for p, seat in self.goal_seats.items()
                if p not in poses and not self._seat_state(p, seat) and not self._holding_state(p)]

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


    def latest_pick_verification_event(self, part: str) -> dict | None:
        """Newest pick verification verdict, skipping later recovery/cleanup events."""
        for event in reversed(self.driver.events):
            if (event.get("primitive") == "pick_flat_nut" and event.get("part") == part
                    and "co_motion_verified" in event):
                return event
        return None

    def _latest_primitive_event(self, primitive: str, part: str | None) -> dict | None:
        for event in reversed(self.driver.events):
            if event.get("primitive") == primitive and (part is None or event.get("part") == part):
                return event
        return None

    def execute_action(self, act) -> bool:
        if not self.action_order_allowed(act):
            self.events.append({"failure": "ordered goal precondition violated", "action": str(act)})
            return False
        args = act.args
        part = args.get("?o")
        bound_class = getattr(self, "_bound_classes", {}).get(part) if part is not None else None
        if act.op.name in ("grasp_reorient_edge_nut_direct", "reorient_edge_nut_flat"):
            seat_arg = args.get("?s") or self.goal_seats.get(part)
            excl_edge = getattr(self, "_excluded_edge_keys", {}).get(part)
            return self.driver.grasp_reorient_edge_nut(
                part, seat=seat_arg, part_class=bound_class, excluded_keys=excl_edge)
        if act.op.name == "pick_flat_nut":
            poses = self.driver.scene_parts()
            _fx, fyaw = self.driver.fixture_state(poses)
            excl_yaws = getattr(self, "_excluded_pick_yaws", {}).get(part)
            return self.driver.pick_flat_nut(part, fyaw + math.pi / 2.0, part_class=bound_class,
                                             excluded_yaws=excl_yaws)
        if act.op.name == "seat_nut_pocket":
            excl_seat = getattr(self, "_excluded_seat_candidates", {}).get(part)
            return self.driver.seat_nut_pocket(part, args["?s"], part_class=bound_class,
                                               excluded_candidates=excl_seat)
        raise ValueError(f"unknown hybrid primitive {act.op.name}")

    def run(self) -> dict:
        out = self._run_control()
        out["bindings"] = list(self.binding_history)
        return out

    def _run_control(self) -> dict:
        from brain.symskill.planner import ground, plan  # noqa: PLC0415

        self._excluded_seat_candidates: dict[str, set[tuple[float, int]]] = {}
        self._excluded_pick_yaws: dict[str, set[int]] = {}
        self._excluded_edge_keys: dict[str, set[tuple]] = {}
        self._observe_attempts: dict[tuple[str, str], int] = {}
        # Failure-informed Bayesian retry beliefs keyed by goal seat (never a hard retry counter):
        # tracks last observed (pos, posture), conjugate Gaussian grasp offset (mu, var), and Beta(a, b) success rate.
        retry_belief: dict[str, dict] = {}
        self.driver._retry_bias_xy = {}
        regrasp_releases: dict[str, int] = {}
        unbound_looks = 0
        while not self.driver.out_of_time():
            self._refresh_goal_binding()
            holding_bound = any(
                b.object_id is not None and self._holding_state(b.object_id) for b in self.bindings
            ) or any(
                self._holding_state(pid) for pid in getattr(self.driver, "grasp_tracking", {})
            )
            unbound = [b for b in self.bindings if b.object_id is None]
            if self.goal_specifications is not None and unbound and not holding_bound:
                if unbound_looks < 3:
                    unbound_looks += 1
                    self._active_look_for_unbound()
                    continue
                atoms = self.perceive()
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events,
                        "failure": f"target classes unobserved: {[b.target_class for b in unbound]}"}
            if not unbound:
                unbound_looks = 0
            atoms = self.perceive()
            goal = self.goal_atoms()
            if goal <= atoms:
                self.driver.hold_gripper(1.0, 1.0)
                atoms = self.perceive()
                return {"success": bool(goal <= atoms), "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": None if goal <= atoms else "goal regressed"}
            objects = {}
            poses = self.driver.scene_parts()
            object_classes = getattr(self, "_object_classes", None)
            if object_classes is None:
                object_classes = {}
                self._object_classes = object_classes
            object_classes.update({pname: mid for pname, (mid, _T, _cov) in poses.items()})
            holding_any = any(a[0] == "Holding" for a in atoms)
            missing = self.unobserved_unseated_goal_parts(poses)
            if missing and not holding_any:
                if self._active_look_for_unbound():
                    continue
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": f"goal parts unobserved: {missing}"}
            bound_classes = {b.object_id: b.target_class for b in self.bindings if b.object_id is not None}
            for p in self.goal_seats:
                objects[p] = bound_classes.get(p, object_classes[p])
            for seat in set(self.goal_seats.values()):
                objects[seat] = seat
            acts = self.ordered_actions(ground(self.operators, objects))
            p = plan(atoms, goal, acts)
            if not p and holding_any:
                held_parts = [a[1][0] for a in atoms if a[0] == "Holding" and a[1][0] in self.goal_seats]
                for hp in held_parts:
                    p = plan(atoms, {("InSeat", (hp, self.goal_seats[hp])), ("GripperOpen", ())}, acts)
                    if p:
                        break
            if not p:
                if self._active_look_for_unbound():
                    continue
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": "no hybrid plan"}
            act = p[0]
            target_part = act.args.get("?o")
            target_seat = self.goal_seats.get(target_part, "") if target_part is not None else ""
            rb = retry_belief.setdefault(target_seat, {
                "alpha": 2.0, "beta": 1.0, "mu_xy": np.zeros(2, dtype=np.float64),
                "var_xy": 0.008 ** 2, "last_pos": None, "last_posture": None,
            })
            # Bound retries by remaining episode budget and expected success of the next attempt.
            p_succ_est = float(rb["alpha"] / (rb["alpha"] + rb["beta"]))
            if p_succ_est < 0.25:
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events,
                        "failure": f"expected success too low ({p_succ_est:.2f})"}
            pre_pos = (self.driver._world_pos(poses[target_part][1]).copy()
                       if target_part in poses else None)
            pre_posture = (self.driver.nut_posture(poses[target_part][1])
                           if target_part in poses and hasattr(self.driver, "nut_posture") else None)
            if target_part is not None:
                self.driver._retry_bias_xy[target_part] = np.asarray(rb["mu_xy"], dtype=np.float64).copy()

            rec = {"t": round(self.sim.time() - self.driver.t0, 2), "action": str(act), "plan_len": len(p)}
            self.actions.append(rec)
            ok = self.execute_action(act)
            rec["result"] = "done" if ok else "failed"
            if ok:
                rb["alpha"] = min(rb["alpha"] + 1.0, 6.0)
                if target_part is not None:
                    self._excluded_seat_candidates.pop(target_part, None)
                    self._excluded_pick_yaws.pop(target_part, None)
                    self._excluded_edge_keys.pop(target_part, None)
                    self._observe_attempts.pop((target_part, "held"), None)
                continue

            # Failure is evidence: observe the NEW part state and update Bayesian target belief.
            if hasattr(self.sim, "observation_time") and hasattr(self.sim, "wait_for_observation_after"):
                self.driver._wait_for_observation_after(float(self.sim.observation_time()) + 1e-9)
            poses_post = self.driver.scene_parts()
            post_pos = (self.driver._world_pos(poses_post[target_part][1]).copy()
                        if target_part in poses_post else None)
            post_posture = (self.driver.nut_posture(poses_post[target_part][1])
                            if target_part in poses_post and hasattr(self.driver, "nut_posture") else None)
            moved = (pre_pos is not None and post_pos is not None
                     and float(np.linalg.norm(post_pos[:2] - pre_pos[:2])) > 0.010)
            posture_changed = (pre_posture is not None and post_posture is not None
                               and post_posture != pre_posture)
            if moved or posture_changed:
                rb.update(alpha=2.0, beta=1.0, mu_xy=np.zeros(2, dtype=np.float64), var_xy=0.008 ** 2)
                if target_part is not None:
                    self._excluded_pick_yaws.pop(target_part, None)
                    self._excluded_edge_keys.pop(target_part, None)
            else:
                rb["beta"] += 1.0
                ws = getattr(self.driver, "_last_wrist_servo", {}).get(target_part)
                if ws is not None and "closure_offset_xy" in ws:
                    obs_off = np.asarray(ws["closure_offset_xy"], dtype=np.float64)
                    obs_var = max(float(ws.get("sigma_xy", 0.005)) ** 2, 0.004 ** 2)
                    k_gain = float(rb["var_xy"]) / (float(rb["var_xy"]) + obs_var)
                    rb["mu_xy"] = np.clip(rb["mu_xy"] + k_gain * (obs_off - rb["mu_xy"]), -0.015, 0.015)
                    rb["var_xy"] = max((1.0 - k_gain) * float(rb["var_xy"]), 0.001 ** 2)
            rb["last_pos"], rb["last_posture"] = post_pos, post_posture

            def _try_observe(kind_k: str, fn_name: str, label: str, *args, **kwargs):
                n_obs = self._observe_attempts.get((target_part, kind_k), 0)
                if n_obs < (2 if kind_k == "held" else 1) and hasattr(self.driver, fn_name):
                    self._observe_attempts[(target_part, kind_k)] = n_obs + 1
                    orec = {"t": round(self.sim.time() - self.driver.t0, 2), "action": label, "plan_len": len(p)}
                    self.actions.append(orec)
                    oev = getattr(self.driver, fn_name)(*args, **kwargs)
                    orec["result"] = "done" if oev.get("ok") else "failed"
                    return oev
                return None

            bound_class = getattr(self, "_bound_classes", {}).get(target_part) if target_part is not None else None
            if act.op.name == "seat_nut_pocket" and target_part is not None:
                last_seat = self._latest_primitive_event("seat_nut_pocket", target_part) or {}
                failed_rel_key = last_seat.get("failed_release_key")
                if failed_rel_key is not None and len(failed_rel_key) == 2:
                    self._excluded_seat_candidates.setdefault(target_part, set()).add((float(failed_rel_key[0]), int(failed_rel_key[1])))
                elif last_seat.get("failure") == "no chance-feasible seat release motion":
                    obs_n = self._observe_attempts.get((target_part, "held"), 0)
                    if _try_observe("held", "observe_held_part", f"observe_held_part(?o={target_part})",
                                    target_part, part_class=bound_class, view_index=obs_n) is None:
                        if regrasp_releases.get(target_part, 0) < 1 and hasattr(self.driver, "release_held_for_regrasp"):
                            regrasp_releases[target_part] = regrasp_releases.get(target_part, 0) + 1
                            rrec = {"t": round(self.sim.time() - self.driver.t0, 2),
                                    "action": f"release_held_for_regrasp(?o={target_part})", "plan_len": len(p)}
                            self.actions.append(rrec)
                            rrec["result"] = "done" if self.driver.release_held_for_regrasp(target_part, part_class=bound_class).get("ok") else "failed"
                            self._excluded_seat_candidates.pop(target_part, None)
                            self._observe_attempts.pop((target_part, "held"), None)
            elif act.op.name in ("grasp_reorient_edge_nut_direct", "reorient_edge_nut_flat") and target_part is not None:
                last_edge = self._latest_primitive_event("grasp_reorient_edge_nut", target_part) or {}
                failed_key = last_edge.get("plan_key")
                if last_edge.get("failure") == "no clearance-feasible edge grasp":
                    oev = _try_observe("table", "observe_table_part", f"observe_table_part(?o={target_part})", target_part)
                    if oev is not None and oev.get("ok"):
                        self._excluded_edge_keys.pop(target_part, None)
                elif failed_key is not None and len(failed_key) == 4:
                    self._excluded_edge_keys.setdefault(target_part, set()).add(
                        (str(failed_key[0]), int(failed_key[1]), int(failed_key[2]), int(failed_key[3])))
            elif act.op.name == "pick_flat_nut" and target_part is not None:
                last_pick = self._latest_primitive_event("pick_flat_nut", target_part) or {}
                if last_pick.get("failure") == "no clearance-feasible grasp yaw":
                    oev = _try_observe("table", "observe_table_part", f"observe_table_part(?o={target_part})", target_part)
                    if oev is not None and oev.get("ok"):
                        self._excluded_pick_yaws.pop(target_part, None)
                elif "yaw" in last_pick and "co_motion_verified" not in last_pick:
                    self._excluded_pick_yaws.setdefault(target_part, set()).add(int(round(math.degrees(float(last_pick["yaw"])))))
        return {"success": False, "atoms": self.perceive(), "actions": self.actions,
                "events": self.driver.events, "failure": "budget or protective stop"}
