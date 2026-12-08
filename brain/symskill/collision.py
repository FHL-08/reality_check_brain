"""CAD geometry, fixture SDF, swept collision clearance, and chance constraints.

Pure geometry and collision-checking layer for the UR12e + Robotiq 2F-140 cell:
- Tabletop / fixture signed distance fields and convex-hull SAT clearance
- Swept gripper-pad and carried-part clearance checks
- MuJoCo robot-fixture and self-collision penetration queries
- Importance-sampled Gaussian collision probability under pose uncertainty
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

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
_PAD_CAL = np.array(
    [
        [-0.0006, 0.003581, -0.027018],
        [-0.0004, 0.003685, -0.027016],
        [0.0107, 0.009220, -0.027206],
        [0.0265, 0.017125, -0.028018],
        [0.0421, 0.024909, -0.029450],
        [0.0574, 0.032560, -0.031498],
        [0.0725, 0.040106, -0.034185],
        [0.1011, 0.054453, -0.041340],
        [0.1272, 0.067465, -0.050705],
    ]
)

PARTS = {
    "bolt_m16x50": {
        "kind": "bolt",
        "across_flats": 0.024,
        "diameter": 0.016,
        "length": 0.050,
        "head_height": 0.010,
    },
    "bolt_m24x70": {
        "kind": "bolt",
        "across_flats": 0.036,
        "diameter": 0.024,
        "length": 0.070,
        "head_height": 0.015,
    },
    "bolt_m30x100": {
        "kind": "bolt",
        "across_flats": 0.046,
        "diameter": 0.030,
        "length": 0.100,
        "head_height": 0.0187,
    },
    "nut_m12": {"kind": "nut", "across_flats": 0.018, "thickness": 0.0108},
    "nut_m16": {"kind": "nut", "across_flats": 0.024, "thickness": 0.0148},
    "nut_m20": {"kind": "nut", "across_flats": 0.030, "thickness": 0.0180},
    "nut_m24": {"kind": "nut", "across_flats": 0.036, "thickness": 0.0215},
    "nut_m30": {"kind": "nut", "across_flats": 0.046, "thickness": 0.0256},
    "nut_m36": {"kind": "nut", "across_flats": 0.055, "thickness": 0.0310},
    "washer_m12": {"kind": "washer", "outer_diameter": 0.024, "hole": 0.013, "thickness": 0.0025},
    "washer_m16": {"kind": "washer", "outer_diameter": 0.030, "hole": 0.017, "thickness": 0.0030},
    "washer_m20": {"kind": "washer", "outer_diameter": 0.037, "hole": 0.021, "thickness": 0.0030},
    "washer_m33": {"kind": "washer", "outer_diameter": 0.060, "hole": 0.034, "thickness": 0.0050},
}

FIXTURE_BLOCK_MIN = np.array([-0.026, -0.115])
FIXTURE_BLOCK_MAX = np.array([0.125, 0.115])
FIXTURE_SEATS_LOCAL = {
    "tray": {"xy": (-0.0735, 0.000), "floor_z": 0.004, "top_z": 0.022, "kind": "tray"},
    "bore_m16": {
        "xy": (0.0072, 0.0035),
        "floor_z": 0.060,
        "top_z": 0.115,
        "kind": "hole_vertical",
        "diameter": 0.020,
        "radius": 0.010,
        "chamfer": 0.008,
    },
    "bore_m24": {
        "xy": (0.0072, 0.0860),
        "floor_z": 0.040,
        "top_z": 0.115,
        "kind": "hole_vertical",
        "diameter": 0.028,
        "radius": 0.014,
        "chamfer": 0.008,
    },
    "bore_m30": {
        "xy": (0.0072, -0.0825),
        "floor_z": 0.010,
        "top_z": 0.115,
        "kind": "hole_vertical",
        "diameter": 0.035,
        "radius": 0.0175,
        "chamfer": 0.008,
    },
    "hex_m24": {
        "xy": (0.07735, -0.0825),
        "floor_z": 0.105,
        "top_z": 0.115,
        "kind": "hex_pocket",
        "flats_m": 0.041,
    },
    "hex_m30": {
        "xy": (0.07735, 0.0775),
        "floor_z": 0.102,
        "top_z": 0.115,
        "kind": "hex_pocket",
        "flats_m": 0.051,
    },
    "hex_m36": {
        "xy": (0.07735, -0.0050),
        "floor_z": 0.100,
        "top_z": 0.115,
        "kind": "hex_pocket",
        "flats_m": 0.060,
    },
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


def seat_world_pos(
    fixture_xy: np.ndarray, fixture_yaw: float, seat_id: str, fixture_pose: np.ndarray | None = None
) -> np.ndarray:
    s = FIXTURE_SEATS_LOCAL[seat_id]
    lx, ly = s["xy"]
    if fixture_pose is not None:
        T = np.asarray(fixture_pose, dtype=np.float64)
        return (T[:3, :3] @ np.array([lx, ly, float(s["top_z"])], dtype=np.float64) + T[:3, 3]).copy()
    c, sn = math.cos(fixture_yaw), math.sin(fixture_yaw)
    return np.array(
        [fixture_xy[0] + c * lx - sn * ly, fixture_xy[1] + sn * lx + c * ly, float(s["top_z"])],
        dtype=np.float64,
    )


def signed_hex_yaw_delta(current_yaw: float, desired_yaw: float) -> float:
    """Signed nearest 60-degree-equivalent rotation from a nut yaw to its seat yaw."""
    return (desired_yaw - current_yaw + math.pi / 6.0) % (math.pi / 3.0) - math.pi / 6.0


def nearest_hex_yaw(base_yaw: float, measured_yaw: float) -> float:
    """Nearest 60-degree-equivalent measured hex-flat normal to a preferred yaw."""
    return (float(base_yaw) + signed_hex_yaw_delta(float(base_yaw), float(measured_yaw)) + math.pi) % (
        2.0 * math.pi
    ) - math.pi


def seat_tool_yaw_for_measured_nut(
    T_part_world: np.ndarray, fixture_yaw: float, base_tool_yaw: float
) -> float:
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
    return float(
        -min(
            local[0] - FIXTURE_BLOCK_MIN[0],
            FIXTURE_BLOCK_MAX[0] - local[0],
            local[1] - FIXTURE_BLOCK_MIN[1],
            FIXTURE_BLOCK_MAX[1] - local[1],
        )
    )


def tool_clearance(center_xy: np.ndarray, yaw: float, fixture_xy: np.ndarray, fixture_y: float) -> float:
    """Minimum explicit horizontal clearance of the modelled jaw/wrist footprint to the fixture."""
    x = np.array([math.cos(yaw), math.sin(yaw)])
    y = np.array([math.sin(yaw), -math.cos(yaw)])
    pts = [
        center_xy,
        center_xy + JAW_HALF_SPAN_M * x,
        center_xy - JAW_HALF_SPAN_M * x,
        center_xy + WRIST_SIDE_M * y,
    ]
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
    "bore_m16": {"xy": (0.0072, 0.0035), "floor_z": 0.060, "top_z": 0.115, "radius": 0.010, "chamfer": 0.008},
    "bore_m24": {"xy": (0.0072, 0.0860), "floor_z": 0.040, "top_z": 0.115, "radius": 0.014, "chamfer": 0.008},
    "bore_m30": {
        "xy": (0.0072, -0.0825),
        "floor_z": 0.010,
        "top_z": 0.115,
        "radius": 0.0175,
        "chamfer": 0.008,
    },
}


def bolt_head_sink_m(bolt_class: str, seat_id: str) -> float:
    """CAD distance a seated bolt's bearing face sinks below top_z on the bore's 45-deg mouth chamfer."""
    part = PARTS[bolt_class]
    seat = FIXTURE_SEATS_LOCAL[seat_id]
    corner = float(part["across_flats"]) / math.sqrt(3.0)
    chamfer = float(seat.get("chamfer", 0.008))
    return float(np.clip(float(seat["radius"]) + chamfer - corner, 0.0, chamfer))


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
    return np.array(
        [[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)] for k in range(6)],
        dtype=np.float64,
    )


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(u, v, w):
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True

    def on_segment(u, v, w):
        return (
            min(u[0], v[0]) - 1e-12 <= w[0] <= max(u[0], v[0]) + 1e-12
            and min(u[1], v[1]) - 1e-12 <= w[1] <= max(u[1], v[1]) + 1e-12
        )

    return (
        (abs(o1) < 1e-12 and on_segment(a, b, c))
        or (abs(o2) < 1e-12 and on_segment(a, b, d))
        or (abs(o3) < 1e-12 and on_segment(c, d, a))
        or (abs(o4) < 1e-12 and on_segment(c, d, b))
    )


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
    verts = np.array(
        [[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)] for k in range(6)],
        dtype=np.float64,
    )
    p = np.asarray(p_xy, dtype=np.float64)
    dmin = float("inf")
    inside = True
    for i in range(6):
        a, b = verts[i], verts[(i + 1) % 6]
        edge = b - a
        dmin = min(
            dmin,
            float(
                np.linalg.norm(p - (a + np.clip(np.dot(p - a, edge) / np.dot(edge, edge), 0.0, 1.0) * edge))
            ),
        )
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
    verts = np.array(
        [[r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0)] for k in range(6)],
        dtype=np.float64,
    )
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


def sd_extruded_xy_shape_batch(
    points: np.ndarray, floor_z: float, top_z: float, xy_sd: np.ndarray
) -> np.ndarray:
    """Vectorized signed distance to vertical prisms with horizontal cross-section distance xy_sd."""
    zc = 0.5 * (floor_z + top_z)
    zh = 0.5 * (top_z - floor_z)
    zsd = np.abs(np.asarray(points, dtype=np.float64)[:, 2] - zc) - zh
    xysd = np.asarray(xy_sd, dtype=np.float64)
    inside = (xysd <= 0.0) & (zsd <= 0.0)
    outside = np.hypot(np.maximum(xysd, 0.0), np.maximum(zsd, 0.0))
    return np.where(inside, np.maximum(xysd, zsd), outside)


def fixture_sdf_batch(
    points_world: np.ndarray, fixture_xy: np.ndarray, fyaw: float, fixture_pose: np.ndarray | None = None
) -> np.ndarray:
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
        b_chamfer = float(bore.get("chamfer", 0.008))
        z_bmouth = float(bore["top_z"]) - b_chamfer
        b_frac = np.clip((p[:, 2] - z_bmouth) / b_chamfer, 0.0, 1.0)
        b_radius = float(bore["radius"]) + np.where(p[:, 2] > z_bmouth, b_chamfer * b_frac, 0.0)
        radial = np.linalg.norm(p[:, :2] - np.asarray(bore["xy"], dtype=np.float64), axis=1) - b_radius
        void = sd_extruded_xy_shape_batch(p, float(bore["floor_z"]), float(bore["top_z"]), radial)
        sd = np.maximum(sd, -void)
    return sd


def fixture_sdf(p_world: np.ndarray, fixture_xy: np.ndarray, fyaw: float) -> float:
    """CAD signed distance to the fixture solid in tabletop world coordinates.

    The raised block is exact. Hex pockets and cylindrical bores are subtracted as vertical CAD
    prisms, including the 4 mm linear pocket lead-ins and 8 mm bore chamfers. This is the collision
    geometry used for swept feasibility, not a target-point OBB.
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
        b_chamfer = float(bore.get("chamfer", 0.008))
        z_bmouth = float(bore["top_z"]) - b_chamfer
        b_radius = float(bore["radius"])
        if float(p[2]) > z_bmouth:
            b_radius += b_chamfer * min(1.0, (float(p[2]) - z_bmouth) / b_chamfer)
        radial = float(np.linalg.norm(np.array([lx, ly]) - np.asarray(bore["xy"]))) - b_radius
        void = sd_extruded_xy_shape(p, bore["xy"], float(bore["floor_z"]), float(bore["top_z"]), radial)
        sd = max(sd, -void)
    return float(sd)


def convex_collision_data(vertices: np.ndarray) -> dict:
    """Convex polyhedron data for exact separating-axis overlap tests."""
    from scipy.spatial import ConvexHull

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
    return {
        "vertices": v,
        "normals": hull.equations[:, :3],
        "edges": np.asarray(directions),
        "centre": centre,
        "radius": float(np.max(np.linalg.norm(v - centre, axis=1))),
    }


def transform_convex_data(data: dict, R: np.ndarray, t: np.ndarray) -> dict:
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return {
        "vertices": data["vertices"] @ R.T + t,
        "normals": data["normals"] @ R.T,
        "edges": data["edges"] @ R.T,
        "centre": data["centre"] @ R.T + t,
        "radius": data["radius"],
    }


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
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=np.float64
    )


_FIXTURE_COLLIDER_CACHE: list[dict] | None = None
_FIXTURE_WORLD_CACHE: dict[tuple, list[dict]] = {}


def fixture_colliders_local() -> list[dict]:
    """Exact convex fixture collider pieces from the engine CAD layout, fixture-local metres."""
    global _FIXTURE_COLLIDER_CACHE
    if _FIXTURE_COLLIDER_CACHE is not None:
        return _FIXTURE_COLLIDER_CACHE
    from brain.symskill.cell import import_engine

    import_engine()
    from rc_engine.tasks.fixture import collider_layout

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
        best = min(best, cl)
    return best


def gap_for_g2f_cmd(cmd: float) -> float:
    """Measured 2F-140 inner pad gap for a normalized command, inverse of the calibration curve."""
    return float(np.interp(cmd, _G2F_CMD, _G2F_GAP))


_HULL_CACHE: dict[str, np.ndarray] = {}


def part_hull_points(part_class: str) -> np.ndarray:
    """Full collision-hull vertices in the part body frame, loaded from the engine CAD assets."""
    if part_class in _HULL_CACHE:
        return _HULL_CACHE[part_class]
    from brain.symskill.cell import import_engine

    import_engine()
    from rc_engine.tasks import tabletop

    path = tabletop.KIT[part_class].hull_path or tabletop.KIT[part_class].mesh_path
    pts = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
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
    from scipy.stats import norm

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
    in_pad = (
        (np.abs(pts_tool[:, 1]) <= PAD_HALF_WIDTH_Y) & (pts_tool[:, 2] >= z_lo) & (pts_tool[:, 2] <= z_hi)
    )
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
        local = np.array(
            [
                [sx * half[0], sy * half[1], sz * half[2]]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        )
        # Columns are the compiled pad geom axes expressed in pinch coordinates. Signs differ
        # between left and right pads but are irrelevant for a centred symmetric box.
        Rpad = np.array(
            [
                [0.0, 0.0042, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, -0.0042],
            ],
            dtype=np.float64,
        )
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


def tool_collision_spheres(
    center: np.ndarray, R: np.ndarray, gap_m: float
) -> list[tuple[np.ndarray, float, str]]:
    """Conservative collision spheres of the camera bracket and gripper body.

    Pads are handled separately as continuous rectangular convex volumes; they are not point or
    spaced-sphere samples.
    """
    return [
        (center + R @ CAMERA_CENTER_LOCAL, CAMERA_RADIUS_M, "wrist_camera"),
        (center + R @ GRIPPER_CENTER_LOCAL, GRIPPER_RADIUS_M, "gripper_body"),
    ]


def rotation_angle_between(R0: np.ndarray, R1: np.ndarray) -> float:
    """Numerically stable relative rotation angle, including exactly 180 degrees."""
    from scipy.spatial.transform import Rotation

    return float(Rotation.from_matrix(np.asarray(R0).T @ np.asarray(R1)).magnitude())


def quotient_part_error(
    measured: np.ndarray, predicted: np.ndarray, part_class: str
) -> tuple[float, np.ndarray, float]:
    """Pose error in the part's CAD symmetry quotient: translation, rotation vector, rotation magnitude."""
    from brain.perception.pose_distribution import quotient_error

    kind = PARTS.get(part_class, {}).get("kind", "nut")
    err = quotient_error(
        np.asarray(measured, dtype=np.float64), np.asarray(predicted, dtype=np.float64), kind
    )
    rotvec = np.asarray(err[3:], dtype=np.float64)
    return float(np.linalg.norm(err[:3])), rotvec, float(np.linalg.norm(rotvec))


def quotient_rotation_distance(Ra: np.ndarray, Rb: np.ndarray, part_class: str) -> float:
    """Distance between rotations modulo the part's exact CAD symmetry group."""
    from scipy.spatial.transform import Rotation

    from brain.perception.pose_distribution import symmetry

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
        costs.append(sum(quotient_rotation_distance(Ri, Rj, part_class) for j, Rj in enumerate(Rs) if j != i))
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


def swept_fixture_clearance(
    p0: np.ndarray,
    R0: np.ndarray,
    p1: np.ndarray,
    R1: np.ndarray,
    fixture_xy: np.ndarray,
    fyaw: float,
    gap_m: float,
    part_class: str | None = None,
    step_m: float = SWEEP_STEP_M,
    part_rel: tuple[np.ndarray, np.ndarray] | None = None,
    gap1_m: float | None = None,
    fixture_pose: np.ndarray | None = None,
    *,
    table_plane: tuple[np.ndarray, float],
    pad_table_compliance_m: float = 0.0,
) -> tuple[float, dict]:
    """Minimum fixture/table clearance along the swept pose path of tool and optional held nut.

    Linear translation and SLERP rotation sample the continuous path at <=10 mm translation. The
    held part is represented by all collision-hull vertices in the measured part-in-tool transform,
    not by a mean TCP point. Positive means clear; negative means penetration.
    """
    from scipy.spatial.transform import Rotation, Slerp

    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    trans_n = math.ceil(float(np.linalg.norm(p1 - p0)) / step_m) + 1
    rot_angle = rotation_angle_between(R0, R1)
    rot_n = math.ceil(rot_angle * PAD_PINCH_Z / step_m) + 1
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
            pad_entries.append(
                (shape, shape_centre, transform_convex_data(shape, fixture_inv_R, fixture_inv_t))
            )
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

    sphere_sdf = (
        fixture_sdf_batch(
            np.asarray(sphere_points, dtype=np.float64), fixture_xy, fyaw, fixture_pose=fixture_pose
        )
        if sphere_points
        else np.empty(0)
    )
    pad_sdf = (
        fixture_sdf_batch(np.concatenate(pad_points), fixture_xy, fyaw, fixture_pose=fixture_pose)
        if pad_points
        else np.empty(0)
    )
    part_sdf = (
        fixture_sdf_batch(np.concatenate(part_points), fixture_xy, fyaw, fixture_pose=fixture_pose)
        if part_points
        else np.empty(0)
    )

    best = (float("inf"), {"kind": "none"})
    part_initial_clearance = None
    part_contact_improved = False
    part_contact_worst = (float("inf"), None)
    sphere_index = 0
    pad_index = 0
    part_index = 0
    robot_initial_clearance: float | None = None
    robot_contact_improved = False
    robot_contact_worst: tuple[float, dict | None] = (float("inf"), None)
    for state in states:
        a = state["t"]
        step_robot_min = float("inf")
        step_robot_witness: dict | None = None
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
            if cl < step_robot_min:
                step_robot_min = cl
                step_robot_witness = {"kind": kind, "point": centre.tolist(), "radius": rad, "t": float(a)}
        for shape, shape_centre, shape_fixture in state["pads"]:
            min_corner_tbl = float(np.min(shape["vertices"] @ tbl_n + tbl_d))
            lo = pad_index * pad_vertex_count
            pad_index += 1
            sdf_hint = float(np.min(pad_sdf[lo : lo + pad_vertex_count]))
            fixture_cl = collision_margin_against_fixture(shape_fixture, colliders, sdf_hint)
            # Unified pair clearance: unintended pairs (pads<->fixture, non-pad<->table) use
            # allowed=0; intended pad<->support-table contact uses `pad_table_compliance_m`.
            cl = min(fixture_cl, min_corner_tbl + TABLE_CONTACT_SLOP_M + pad_tbl_allow)
            if cl < step_robot_min:
                step_robot_min = cl
                step_robot_witness = {"kind": "finger_pad", "point": shape_centre.tolist(), "t": float(a)}
        if step_robot_witness is not None:
            if robot_initial_clearance is None:
                robot_initial_clearance = step_robot_min
            cl_rob = step_robot_min
            # Unified separating-path rule for all robot colliders (spheres + finger pads):
            # light grazing / MC-boundary contact at t=0 (>= -6 mm) is allowed only along a
            # strictly separating path that never penetrates deeper and improves beyond t=0.
            if -0.006 <= robot_initial_clearance < 0.0:
                if cl_rob >= 0.0 or cl_rob > robot_initial_clearance + 1e-4:
                    robot_contact_improved = True
                if cl_rob >= robot_initial_clearance - TABLE_CONTACT_SLOP_M:
                    if cl_rob < robot_contact_worst[0]:
                        robot_contact_worst = (cl_rob, step_robot_witness)
                    cl_rob = float("inf")
            if cl_rob < best[0]:
                best = (cl_rob, step_robot_witness)
        if state["part"] is not None:
            _shape, world, shape_fixture = state["part"]
            lo = part_index * part_vertex_count
            part_index += 1
            world_sdf = part_sdf[lo : lo + part_vertex_count]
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
    if (
        robot_initial_clearance is not None
        and -0.006 <= robot_initial_clearance < 0.0
        and not robot_contact_improved
    ):
        cl, witness = robot_contact_worst
        if witness is not None and cl < best[0]:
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
    from brain.perception.arm_reference import ArmReference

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
    import mujoco

    from brain.symskill import cell as symskill_cell

    symskill_cell.import_engine()
    from rc_engine import cell as engine_cell
    from rc_engine.embodiment import robot_spec
    from rc_engine.tasks.fixture import add_fixture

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


def _table_plane_mocap_pose(
    table_plane: tuple[np.ndarray, float], centre_xy: np.ndarray, table_yaw: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert tabletop-frame plane (n.p + d = 0) to mocap pos and wxyz quat for perceived_table."""
    from scipy.spatial.transform import Rotation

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


def mujoco_fixture_robot_penetration(
    q: np.ndarray,
    fixture_pose: np.ndarray,
    gripper_opening: float,
    *,
    table_plane: tuple[np.ndarray, float],
    tolerance: float = -0.0002,
    check_self: bool = False,
    pad_table_compliance_m: float = 0.0,
) -> tuple[float, list[dict]]:
    """Most-negative penetration of robot/gripper geometry against perceived fixture & table at q.

    Built strictly from static robot/gripper/fixture CAD plus the estimated fixture pose and
    estimated tabletop plane. Never accesses live simulator `env.model` or `env.data`, and counts
    only contacts between robot/gripper geoms and perceived environment geoms (plus non-adjacent
    robot self-contacts when `check_self=True`). Intended pad<->table contact during a tabletop
    grasp uses `pad_table_compliance_m`; all other geom pairs use allowed penetration 0.0.
    """
    import mujoco
    from scipy.spatial.transform import Rotation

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
            if b1 != b2 and int(model.body_parentid[b1]) != b2 and int(model.body_parentid[b2]) != b1:
                self_hit = True
        if not (env_hit or self_hit):
            continue
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom{g1}"
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom{g2}"
        is_pad_table = (g1 in pad_geoms and g2 == table_gid) or (g2 in pad_geoms and g1 == table_gid)
        allowed = pad_tbl_allow if is_pad_table else 0.0
        eff_dist = float(c.dist) + allowed
        if eff_dist < float(tolerance):
            worst = min(worst, eff_dist)
            contacts.append(
                {
                    "pair": [n1, n2],
                    "dist": float(c.dist),
                    "effective_dist": eff_dist,
                    "allowed": allowed,
                    "pos": np.asarray(c.pos, dtype=np.float64).tolist(),
                }
            )
    if worst >= float(tolerance):
        return 0.0, []
    return float(worst), contacts


def pose_uncertainty_margin(cov: np.ndarray | None) -> float:
    if cov is None or not np.asarray(cov).size:
        return POSE_MARGIN_M
    c = np.asarray(cov, dtype=np.float64)
    return float(max(POSE_MARGIN_M, 3.0 * math.sqrt(max(c[0, 0], c[1, 1]))))


def choose_clear_yaw(
    center_xy,
    fixture_xy,
    fyaw: float,
    preferred_yaw: float,
    symmetry: float,
    margin: float = MIN_HORIZONTAL_CLEARANCE_M,
) -> tuple[float, float] | None:
    """Best finger-opening yaw among object-symmetry equivalents, or None if none is feasible."""
    best = None
    n = max(1, round(2 * math.pi / symmetry))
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


def expected_tool_clearance(
    center_xy,
    yaw: float,
    fixture_xy,
    fyaw: float,
    cov: np.ndarray | None = None,
    nodes: int = 5,
    rotation_cov: np.ndarray | None = None,
) -> float:
    """Gaussian expectation of horizontal tool/fixture clearance under the pose distribution.

    The quadrature integrates the relative x/y translation and z rotation as one correlated
    Gaussian. `hermite_e` nodes are already standard-normal nodes for the weight exp(-x²/2);
    they are transformed by the covariance Cholesky factor and must not be multiplied by √2.
    Off-diagonal covariance terms are therefore preserved. Orientation in other axes does not
    change this horizontal footprint functional.
    """
    if cov is None or not np.asarray(cov).size:
        return tool_clearance(center_xy, yaw, fixture_xy, fyaw)
    from itertools import product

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


def clearance_pose_covariance(
    object_cov: np.ndarray | None, fixture_cov: np.ndarray | None, cross_cov: np.ndarray | None = None
) -> np.ndarray | None:
    """Covariance of the variables entering fixture clearance: relative xy and fixture yaw.

    World-translation invariance makes the horizontal footprint a function of object-minus-fixture
    x/y error. Fixture yaw is a separate environmental variable. Object yaw is a grasp-contact
    nuisance variable here and must not be summed into this clearance covariance. The construction
    uses the full joint covariance blocks, including Cov(object, fixture).
    """
    a = (
        np.zeros((6, 6))
        if object_cov is None or not np.asarray(object_cov).size
        else np.asarray(object_cov, dtype=np.float64)
    )
    b = (
        np.zeros((6, 6))
        if fixture_cov is None or not np.asarray(fixture_cov).size
        else np.asarray(fixture_cov, dtype=np.float64)
    )
    c = (
        np.zeros((6, 6))
        if cross_cov is None or not np.asarray(cross_cov).size
        else np.asarray(cross_cov, dtype=np.float64)
    )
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

    def __init__(
        self,
        p0,
        R0,
        p1,
        R1,
        fixture_xy,
        fyaw: float,
        gap_m: float,
        part_class: str | None = None,
        part_rel=None,
        gap1_m: float | None = None,
        fixture_pose: np.ndarray | None = None,
        *,
        table_plane: tuple[np.ndarray, float],
        pad_table_compliance_m: float = 0.0,
    ):
        tplane_valid = _require_table_plane(table_plane)
        self.args = (
            np.asarray(p0, dtype=np.float64),
            np.asarray(R0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
            np.asarray(R1, dtype=np.float64),
            np.asarray(fixture_xy, dtype=np.float64),
            float(fyaw),
            float(gap_m),
            part_class,
            part_rel,
            gap1_m,
            None if fixture_pose is None else np.asarray(fixture_pose, dtype=np.float64),
            tplane_valid,
            max(0.0, float(pad_table_compliance_m)),
        )

    def __call__(self, delta):
        (
            p0,
            R0,
            p1,
            R1,
            fixture_xy,
            fyaw,
            gap_m,
            part_class,
            part_rel,
            gap1_m,
            fixture_pose,
            table_plane,
            pad_table_compliance_m,
        ) = self.args
        d = np.asarray(delta, dtype=np.float64)
        perturbed_pose = None
        if fixture_pose is not None:
            perturbed_pose = fixture_pose.copy()
            perturbed_pose[:3, :3] = rz(float(d[2])) @ fixture_pose[:3, :3]
            perturbed_pose[:3, 3] = fixture_pose[:3, 3] + np.array([float(d[0]), float(d[1]), 0.0])
        return swept_fixture_clearance(
            p0,
            R0,
            p1,
            R1,
            fixture_xy + d[:2],
            fyaw + float(d[2]),
            gap_m,
            part_class,
            part_rel=part_rel,
            gap1_m=gap1_m,
            fixture_pose=perturbed_pose,
            table_plane=table_plane,
            pad_table_compliance_m=pad_table_compliance_m,
        )[0]


_CHANCE_POOL = None
_CHANCE_POOL_WORKERS = 0


def _chance_worker(task):
    clearance_fn, delta = task
    return float(clearance_fn(np.asarray(delta, dtype=np.float64)))


def _persistent_chance_pool(workers: int):
    global _CHANCE_POOL, _CHANCE_POOL_WORKERS
    if _CHANCE_POOL is not None and workers == _CHANCE_POOL_WORKERS:
        return _CHANCE_POOL
    if _CHANCE_POOL is not None:
        _CHANCE_POOL.terminate()
        _CHANCE_POOL.join()
    import multiprocessing as mp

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
    import pickle

    try:
        pool = _persistent_chance_pool(min(workers, len(deltas)))
        tasks = [(clearance_fn, d) for d in deltas]
        chunksize = max(1, len(tasks) // (4 * min(workers, len(deltas))))
        return np.asarray(pool.map(_chance_worker, tasks, chunksize=chunksize), dtype=np.float64)
    except (OSError, RuntimeError, AttributeError, ValueError, pickle.PickleError):
        return np.array([float(clearance_fn(d)) for d in deltas], dtype=np.float64)


def importance_collision_probability(
    clearance_fn,
    covariance: np.ndarray,
    clearance: float,
    gradient: np.ndarray,
    samples: int | None = None,
    parallel: bool = True,
) -> dict:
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
    return {
        "estimate": estimate,
        "upper": upper,
        "standard_error": standard_error,
        "samples": len(weighted),
        "colliding_samples": int(np.sum(values <= 0.0)),
        "importance_mean": mean,
    }


def normal_upper_tail(x: float) -> float:
    """P(Z > x) for Z~N(0,1), accurate in the tail."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def linearized_collision_probability(
    clearance: float, gradient: np.ndarray, covariance: np.ndarray | None
) -> float:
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


def clearance_chance(
    clearance_fn,
    covariance: np.ndarray | None,
    eps: float = CHANCE_COLLISION_EPS,
    steps=(2e-4, 2e-4, 2e-4),
    parallel: bool = True,
) -> dict:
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
        sampling = {
            "estimate": probability,
            "upper": probability,
            "standard_error": 0.0,
            "samples": 0,
            "colliding_samples": int(g0 <= 0.0),
        }
        return {
            "feasible": bool(probability <= eps),
            "probability": float(probability),
            "linear_probability": float(linear_probability),
            "sampling": sampling,
            "clearance": g0,
            "gradient": grad,
            "covariance": cov3,
            "eps": float(eps),
        }
    fd_deltas = []
    for i in range(3):
        h = float(steps[i])
        dp = np.zeros(3)
        dp[i] = h
        dm = np.zeros(3)
        dm[i] = -h
        fd_deltas.extend([dp, dm])
    fd_values = _parallel_chance_evaluations(clearance_fn, np.asarray(fd_deltas), parallel=parallel)
    for i in range(3):
        h = float(steps[i])
        grad[i] = (float(fd_values[2 * i]) - float(fd_values[2 * i + 1])) / (2.0 * h)
    linear_probability = linearized_collision_probability(g0, grad, cov3)
    if g0 <= 0.0:
        probability = 1.0
        sampling = {
            "estimate": 1.0,
            "upper": 1.0,
            "standard_error": 0.0,
            "samples": 0,
            "colliding_samples": 1,
        }
    else:
        sampling = importance_collision_probability(clearance_fn, cov3, g0, grad, parallel=parallel)
        probability = float(sampling["upper"])
    return {
        "feasible": bool(probability <= eps),
        "probability": float(probability),
        "linear_probability": float(linear_probability),
        "sampling": sampling,
        "clearance": g0,
        "gradient": grad,
        "covariance": cov3,
        "eps": float(eps),
    }


def chance_tool_clearance(
    center_xy,
    yaw: float,
    fixture_xy,
    fyaw: float,
    covariance: np.ndarray | None,
    eps: float = CHANCE_COLLISION_EPS,
) -> dict:
    """Chance constraint for the horizontal grasp-footprint clearance functional."""
    centre = np.asarray(center_xy, dtype=np.float64)
    fixture = np.asarray(fixture_xy, dtype=np.float64)
    return clearance_chance(
        lambda d: tool_clearance(centre + d[:2], yaw, fixture, fyaw + float(d[2])),
        covariance,
        eps,
        parallel=False,
    )


def chance_swept_fixture_clearance(
    p0,
    R0,
    p1,
    R1,
    fixture_xy,
    fyaw: float,
    gap_m: float,
    part_class: str | None = None,
    part_rel=None,
    covariance: np.ndarray | None = None,
    gap1_m: float | None = None,
    eps: float = CHANCE_COLLISION_EPS,
    fixture_pose: np.ndarray | None = None,
    *,
    table_plane: tuple[np.ndarray, float],
    pad_table_compliance_m: float = 0.0,
) -> dict:
    """Chance-constrained exact swept-CAD clearance under the relative pose posterior."""
    fixture = np.asarray(fixture_xy, dtype=np.float64)

    sweep = SweptFixtureClearanceCall(
        p0,
        R0,
        p1,
        R1,
        fixture,
        fyaw,
        gap_m,
        part_class,
        part_rel=part_rel,
        gap1_m=gap1_m,
        fixture_pose=fixture_pose,
        table_plane=table_plane,
        pad_table_compliance_m=pad_table_compliance_m,
    )
    return clearance_chance(sweep, covariance, eps, parallel=True)


def combined_covariance(*covs: np.ndarray | None) -> np.ndarray | None:
    """Sum independent pose-error covariances (relative pose uncertainty)."""
    out = None
    for cov in covs:
        if cov is not None and np.asarray(cov).size:
            out = (
                np.asarray(cov, dtype=np.float64).copy()
                if out is None
                else out + np.asarray(cov, dtype=np.float64)
            )
    return out


UPRIGHT_TILT_RAD = math.radians(10.0)
GRASP_CONTACT_COMPRESSION_M = 0.0075  # compliant-pad/object indentation already used by the close target
PINCH_POSE_ALLOWANCE_M = 0.002  # measured servo/pinch positioning allowance; see design constants audit


@dataclass
class MoveResult:
    ok: bool
    pos_err: float
    ori_err: float
    reason: str = ""
