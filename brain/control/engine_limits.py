"""Live safety contract exported by the installed Reality Check engine."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from brain.control.dq_kinematics import UR12E_Q_MAX, UR12E_Q_MIN


@dataclass(frozen=True)
class EngineLimits:
    dt: float
    physics_dt: float
    joint_step_cap: float
    joint_min: np.ndarray
    joint_max: np.ndarray
    servo_lookahead_s: float
    servo_lead_s: np.ndarray
    flange_mps: float
    elbow_mps: float
    tcp_mps: float
    box_bodies: tuple[str, ...]
    box_axes: np.ndarray
    box_signs: np.ndarray
    box_bounds: np.ndarray


@cache
def engine_limits() -> EngineLimits:
    """Load a pack with the SafetyBox enabled, usually configured via RC_PACK_DIR."""
    if pack := os.environ.get("RC_PACK_DIR"):
        path = Path(pack).expanduser().resolve() / "engine"
        if not (path / "rc_engine" / "arm_limits.py").is_file():
            raise ValueError("RC_PACK_DIR must point to a Reality Check contestant pack")
        sys.path.insert(0, str(path))
    from rc_engine import arm_limits
    from rc_engine.embodiment import ARM_KP, ARM_KV, PHYSICS_DT, SERVOJ_LOOKAHEAD
    from rc_engine.tasks.tabletop import CONTROL_DT

    if not callable(getattr(getattr(arm_limits, "SafetyBox", None), "check", None)):
        raise TypeError("the installed rc_engine does not implement the required SafetyBox")

    joint_min = UR12E_Q_MIN.copy()
    joint_max = UR12E_Q_MAX.copy()
    for i, (lo, hi) in arm_limits.JOINT_RANGES.values():
        joint_min[i], joint_max[i] = lo, hi
    axes, bounds, signs = zip(*arm_limits.SAFETY_PLANES.values(), strict=True)
    return EngineLimits(
        CONTROL_DT,
        PHYSICS_DT,
        arm_limits.JOINT_STEP_CLAMP,
        joint_min,
        joint_max,
        SERVOJ_LOOKAHEAD,
        SERVOJ_LOOKAHEAD + np.asarray(ARM_KV) / np.asarray(ARM_KP),
        arm_limits.STOP_SPEED,
        arm_limits.ELBOW_SPEED_LIMIT,
        arm_limits.TCP_SPEED_LIMIT,
        arm_limits.BOX_BODIES,
        np.asarray(axes),
        np.asarray(signs),
        np.asarray(bounds),
    )
