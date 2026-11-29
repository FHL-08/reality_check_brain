"""BRAIN_FAST_LAY_SPOT=1 (default off): lay a part flat nearer the seat it goes to next, so the regrasp detour is shorter.

Same plan, same grasps, same lay motion: only the lay spot moves, by at most 8 cm along world +y, and only when
  - the forearm sweep of the lay (the segment 0.34 m along +y from the spot) stays at least as far from the fixture
    as it is today, and at least a wrist radius (8 cm; 9.1 cm at the nominal fixture pose),
  - the laid part stays 20 cm clear of the fixture, so the re-pick is still a free-table pick,
  - no other known part lies within 12 cm of the new spot,
  - the right camera shows nothing on the table within 9.5 cm of the new spot (`_seen_empty`),
  - the spot is the unverified fallback (0.80, -0.38); a spot the camera search verified empty is kept as it is.
Otherwise the spot is the one symskill_runtime already chose. Test: tests/test_fast_layflat.py.
shortcut: the part of the 9.5 cm disk below the right camera's frame is not checked (today's fallback is not checked at
all); add the wrist view to `_seen_empty` if clutter is ever placed that close to the table edge.
"""
from __future__ import annotations

import math
import os
from typing import Any

import cv2
import numpy as np

from policy import perception as P

_HALF = (0.125, 0.115)  # fixture footprint (block + tray) in its own frame: perception._FIXTURE_BLOCK_VERTS / _TRAY_VERTS


def lay_spot_on() -> bool:
    return os.environ.get("BRAIN_FAST_LAY_SPOT", "0").strip() == "1"


def _fixture_gap(xy: tuple[float, float], fixture_pose: tuple[float, float, float]) -> float:
    fx, fy, fyaw = fixture_pose
    c, s = math.cos(fyaw), math.sin(fyaw)
    lx, ly = c * (xy[0] - fx) + s * (xy[1] - fy), -s * (xy[0] - fx) + c * (xy[1] - fy)
    return math.hypot(max(abs(lx) - _HALF[0], 0.0), max(abs(ly) - _HALF[1], 0.0))


def _sweep_gap(xy: tuple[float, float], fixture_pose: tuple[float, float, float]) -> float:
    """Distance from the fixture to the whole sweep segment, not to samples of it: the distance to a convex footprint
    is convex along a line, so a ternary search finds its true minimum (to 1e-11 m after 60 rounds)."""
    lo, hi = 0.0, 0.34
    for _ in range(60):
        a, b = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if _fixture_gap((xy[0], xy[1] + a), fixture_pose) <= _fixture_gap((xy[0], xy[1] + b), fixture_pose):
            hi = b
        else:
            lo = a
    return _fixture_gap((xy[0], xy[1] + (lo + hi) / 2.0), fixture_pose)


def _seen_empty(cur_right: np.ndarray, xy: tuple[float, float]) -> bool:
    """perception.find_open_tabletop_spot's occupancy test at `xy`: no part, clutter or fixture pixel inside the 9.5 cm
    disk. That function wants the whole disk in the frame, which no x = 0.80 spot gives (the disk runs off the bottom
    edge), so here the disk centre must be in the frame and the visible part of the disk must be empty. The test is
    repeated here, not shared, so that the switched-off path stays byte-identical."""
    hsv = cv2.cvtColor(cur_right, cv2.COLOR_RGB2HSV)
    occ = (P.tabletop_mask_for_view("right") > 0) & (P._part_pixel_mask(hsv, v_min=72) | P._is_cyan_mask(hsv))
    ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    pts = np.array([[xy[0], xy[1], 0.012]] + [[xy[0] + 0.095 * math.cos(a), xy[1] + 0.095 * math.sin(a), 0.012] for a in ang])
    uv = np.round(P.project_world_to_cam(pts, *P.cam_pose_and_fovy("right"))).astype(np.int32)
    if not (10 <= int(uv[0, 0]) < P.CAM_W - 10 and 95 <= int(uv[0, 1]) < P.CAM_H - 10):
        return False
    m = np.zeros((P.CAM_H, P.CAM_W), dtype=np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv[1:]), 1)  # drawn clipped to the frame
    return not bool(np.logical_and(m > 0, occ).any())


def closer_lay_spot(rt: Any, op: Any, cur_right: np.ndarray | None) -> np.ndarray:
    """`rt.open_table_spot`, moved toward the seat the laid part goes to next when every check above passes."""
    spot = rt.open_table_spot
    part = op.binding_dict[op.schema.target_var]
    dest = next((rt.seats[o.binding_dict[o.schema.ref_var]].pos for o in rt.plan[rt.op_idx + 1:]
                 if o.binding_dict.get(o.schema.ref_var) in rt.seats and part in o.binding_dict.values()), None)
    if dest is None or cur_right is None or not np.allclose(spot[:2], (0.80, -0.38)):
        return spot
    x, y = float(spot[0]), float(spot[1])
    min_gap = max(_sweep_gap((x, y), rt.fixture_pose) - 1e-9, 0.08)  # today's gap, and never under a wrist radius
    for shift in (0.08, 0.06, 0.04, 0.02):
        new = (x, y + shift)
        if (new[1] <= 0.095  # the lay keeps its approach side (symskill_runtime side_yaw)
                and math.hypot(new[0] - dest[0], new[1] - dest[1]) < math.hypot(x - dest[0], y - dest[1])
                and _sweep_gap(new, rt.fixture_pose) >= min_gap
                and _fixture_gap(new, rt.fixture_pose) >= 0.20
                and all(math.hypot(new[0] - float(p.pos[0]), new[1] - float(p.pos[1])) >= 0.12
                        for pid, p in rt.parts.items() if pid != part)
                and _seen_empty(cur_right, new)):
            print(f"[symskill] BRAIN_FAST_LAY_SPOT: lay spot ({x:.3f}, {y:.3f}) -> ({new[0]:.3f}, {new[1]:.3f})", flush=True)
            return np.array([new[0], new[1], float(spot[2])], dtype=np.float64)
    print(f"[symskill] BRAIN_FAST_LAY_SPOT: lay spot ({x:.3f}, {y:.3f}) kept", flush=True)
    return spot
