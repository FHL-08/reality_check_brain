"""UR12e dual-quaternion kinematics and engine joint limits."""

from __future__ import annotations

from brain.control.dq_kinematics import (
    COLLISION_LINK_NAMES,
    UR12E_BASE_POS,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    UR12E_READY_Q,
    UR12E_TAU_MAX,
    IKResult,
    UR12eDQKinematics,
    dq_conj,
    dq_from_dh,
    dq_from_pos_quat_xyzw,
    dq_from_pose,
    dq_mul,
    dq_normalize,
    dq_to_pos_quat_xyzw,
    dq_to_pose,
)

__all__ = [
    "COLLISION_LINK_NAMES",
    "UR12E_BASE_POS",
    "UR12E_Q_DDOT_MAX",
    "UR12E_Q_DOT_MAX",
    "UR12E_Q_MAX",
    "UR12E_Q_MIN",
    "UR12E_READY_Q",
    "UR12E_TAU_MAX",
    "IKResult",
    "UR12eDQKinematics",
    "dq_conj",
    "dq_from_dh",
    "dq_from_pos_quat_xyzw",
    "dq_from_pose",
    "dq_mul",
    "dq_normalize",
    "dq_to_pos_quat_xyzw",
    "dq_to_pose",
]
