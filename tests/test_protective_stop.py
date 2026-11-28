"""The SafetyController keeps a step clear of the engine's always-on protective stop (contestants/SAFETY.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

from policy.kinematics_safety import (  # noqa: E402
    CONTROL_DT,
    HOME_Q,
    JOINT_RANGES,
    MAX_FLANGE_PEAK_MPS,
    SafetyController,
    box_margin,
    ur12e_jacobian_world,
)


def _flange_speed(q: np.ndarray, dq: np.ndarray) -> float:
    return float(np.linalg.norm(ur12e_jacobian_world(q + dq, tcp_z=0.0)[:3] @ dq)) / CONTROL_DT


def test_fast_step_scaled_under_half_a_metre_per_second() -> None:
    q = HOME_Q.copy()
    dq = np.array([0.05, 0.05, 0.05, 0.0, 0.0, 0.0])
    assert _flange_speed(q, dq) > 0.6  # would protective-stop unscaled
    out = SafetyController().limit_protective_stop(q, dq)
    assert _flange_speed(q, out) <= MAX_FLANGE_PEAK_MPS
    assert np.allclose(out / np.linalg.norm(out), dq / np.linalg.norm(dq))  # direction kept


def test_step_out_of_the_box_is_stopped_at_the_margin() -> None:
    # Pan J1 from HOME until wrist 2 reaches the left plane (y <= 0.45).
    q = HOME_Q.copy()
    sc = SafetyController()
    for _ in range(1000):
        q = q + sc.limit_protective_stop(q, np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert 0.0 <= box_margin(q) < 1e-3  # pushed up against the 2 cm margin, never past it
    assert q[0] < JOINT_RANGES[0][1]  # the box stopped it, not the J1 limit
