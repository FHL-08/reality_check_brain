"""Port of the pack's always-on SafetyBox (engine/rc_engine/arm_limits.py, pack a4979fc).

The judged engine ends a repetition, unsuccessful, when:
- any UR joint origin (shoulder..wrist_3, tool0) leaves the base-frame box
  x in [-0.50, 0.95], y in [-0.60, 0.45], z >= -0.20;
- J1 leaves HOME_Q[0] +-90 deg or J3 leaves [-160, -30] deg;
- the tool0 flange moves faster than 0.6 m/s (hard stop, per 5 ms substep).

Demo collection must never ship a would-stop episode: the collector checks the
commanded joint target every 50 ms tick (a monotone move toward it can't leave
the box without the target leaving it first) and caps the commanded flange
speed at ~0.5 m/s so the real 0.6 stop stays clear.
"""
from __future__ import annotations

import math

import numpy as np

from sim.rc_cell.rc_isaac_cell import RC_HOME_Q

CONTROL_DT = 0.05           # 20 Hz
FLANGE_CAP = 0.5            # m/s commanded (hard stop is 0.6)
MAX_STEP_RAD = 0.05         # pack schema.MAX_JOINT_DELTA

J1_RANGE = (RC_HOME_Q[0] - math.radians(90.0), RC_HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
# name -> (base-frame axis, bound m, +1 lower / -1 upper). No top plane.
SAFETY_PLANES = {
    "bottom": (2, -0.20, 1),
    "left": (1, 0.45, -1),
    "right": (1, -0.60, 1),
    "back": (0, -0.50, 1),
    "front": (0, 0.95, -1),
}


def joint_violation(q: np.ndarray) -> tuple[str, float] | None:
    """("joint:J1"|"joint:J3", degrees) of the first arm joint outside its range."""
    q = np.asarray(q, dtype=np.float64).reshape(6)
    if not J1_RANGE[0] <= q[0] <= J1_RANGE[1]:
        return "joint:J1", math.degrees(float(q[0]))
    if not J3_RANGE[0] <= q[2] <= J3_RANGE[1]:
        return "joint:J3", math.degrees(float(q[2]))
    return None


def box_points(kin, q: np.ndarray) -> np.ndarray:
    """The 7 joint origins (6 joints + tool0) in the base frame for SafetyBox."""
    frames, T_tool0, _ = kin.fk_chain(np.asarray(q, dtype=np.float64).reshape(6))
    return np.array([f[:3, 3] for f in frames] + [T_tool0[:3, 3]], dtype=np.float64)


def plane_violation(points: np.ndarray) -> tuple[str, float] | None:
    """("plane:<name>", coordinate) of the first plane a point is outside."""
    for name, (axis, bound, sign) in SAFETY_PLANES.items():
        v = points[:, axis]
        worst = float(v.min() if sign > 0 else v.max())
        if sign * (worst - bound) < 0:
            return f"plane:{name}", worst
    return None


def check_target(kin, q_next: np.ndarray) -> tuple[str, float] | None:
    """First SafetyBox violation the commanded joint target would reach, else None."""
    if out := joint_violation(q_next):
        return out
    return plane_violation(box_points(kin, q_next))


def cap_flange_speed(kin, q_now: np.ndarray, q_next: np.ndarray,
                     cap: float = FLANGE_CAP) -> np.ndarray:
    """Scale q_now->q_next so the tool0 origin moves at most `cap` m/s this tick."""
    dq = np.asarray(q_next, dtype=np.float64) - np.asarray(q_now, dtype=np.float64)
    d = np.linalg.norm(kin.fk_tool0(q_next)[:3, 3] - kin.fk_tool0(q_now)[:3, 3])
    if d <= cap * CONTROL_DT or d < 1e-9:
        return np.asarray(q_next, dtype=np.float64)
    return np.asarray(q_now, dtype=np.float64) + dq * (cap * CONTROL_DT / d)
