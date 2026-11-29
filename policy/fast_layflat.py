"""BRAIN_FAST_LAY_SPOT=1 (default off): lay a part flat nearer the seat it goes to next, so the regrasp detour is shorter.

Same plan, same grasps, same lay motion: only the lay spot moves, by at most 8 cm along world +y, and only when
  - the forearm sweep of the lay (0.34 m along +y from the spot) stays at least as far from the fixture as it is today,
    and at least a wrist radius (8 cm; 9.1 cm at the nominal fixture pose),
  - the laid part stays 20 cm clear of the fixture, so the re-pick is still a free-table pick,
  - no other known part lies within 12 cm of the new spot.
  - the spot is the unverified fallback (0.80, -0.38); a spot the camera search verified empty is kept as it is.
Otherwise the spot is the one symskill_runtime already chose. Test: tests/test_fast_layflat.py.
shortcut: the new spot is checked against known parts only, not the camera image (the fallback it replaces is not
checked at all); use find_open_tabletop_spot's occupancy test here if unlisted clutter ever shows up on the table.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

_HALF = (0.125, 0.115)  # fixture footprint (block + tray) in its own frame: perception._FIXTURE_BLOCK_VERTS / _TRAY_VERTS


def lay_spot_on() -> bool:
    return os.environ.get("BRAIN_FAST_LAY_SPOT", "0").strip() == "1"


def _fixture_gap(xy: tuple[float, float], fixture_pose: tuple[float, float, float]) -> float:
    fx, fy, fyaw = fixture_pose
    c, s = math.cos(fyaw), math.sin(fyaw)
    lx, ly = c * (xy[0] - fx) + s * (xy[1] - fy), -s * (xy[0] - fx) + c * (xy[1] - fy)
    return math.hypot(max(abs(lx) - _HALF[0], 0.0), max(abs(ly) - _HALF[1], 0.0))


def _sweep_gap(xy: tuple[float, float], fixture_pose: tuple[float, float, float]) -> float:
    return min(_fixture_gap((xy[0], xy[1] + dy), fixture_pose) for dy in np.linspace(0.0, 0.34, 18))


def closer_lay_spot(rt: Any, op: Any) -> np.ndarray:
    """`rt.open_table_spot`, moved toward the seat the laid part goes to next when every check above passes."""
    spot = rt.open_table_spot
    part = op.binding_dict[op.schema.target_var]
    dest = next((rt.seats[o.binding_dict[o.schema.ref_var]].pos for o in rt.plan[rt.op_idx + 1:]
                 if o.binding_dict.get(o.schema.ref_var) in rt.seats and part in o.binding_dict.values()), None)
    if dest is None or not np.allclose(spot[:2], (0.80, -0.38)):
        return spot
    x, y = float(spot[0]), float(spot[1])
    for shift in (0.08, 0.06, 0.04, 0.02):
        new = (x, y + shift)
        if (new[1] <= 0.095  # the lay keeps its approach side (symskill_runtime side_yaw)
                and math.hypot(new[0] - dest[0], new[1] - dest[1]) < math.hypot(x - dest[0], y - dest[1])
                and _sweep_gap(new, rt.fixture_pose) >= max(_sweep_gap((x, y), rt.fixture_pose) - 1e-9, 0.08)  # 0.08: wrist radius
                and _fixture_gap(new, rt.fixture_pose) >= 0.20
                and all(math.hypot(new[0] - float(p.pos[0]), new[1] - float(p.pos[1])) >= 0.12
                        for pid, p in rt.parts.items() if pid != part)):
            print(f"[symskill] BRAIN_FAST_LAY_SPOT: lay spot ({x:.3f}, {y:.3f}) -> ({new[0]:.3f}, {new[1]:.3f})", flush=True)
            return np.array([new[0], new[1], float(spot[2])], dtype=np.float64)
    return spot
