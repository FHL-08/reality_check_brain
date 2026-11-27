"""Low-level Kinematics & Viability-Preserving Passive Control (`brain/control`).

Uses PEP 562 lazy attribute loading so callers needing only `dq_kinematics` or
`precision_seating` do not require optional `torch`/`pybullet` imports at package import time.
"""
from __future__ import annotations

from typing import Any

from brain.control.dq_kinematics import (
    COLLISION_LINK_NAMES,
    HAS_DQROBOTICS,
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
from brain.control.precision_seating import (
    PrecisionSeatingConfig,
    PrecisionSeatingController,
    SeatingOutput,
    SeatingTelemetry,
    infer_symmetry_from_skill,
    symmetry_aligned_target_pose,
)

_VIABILITY_EXPORTS = {
    "DEFAULT_SCA_MODEL_PATH",
    "DEFAULT_SDF_MODEL_PATH",
    "JointViabilityModel",
    "LinkBernsteinSDF",
    "SelfCollisionViabilityModel",
    "SelfCollisionViabilityNet",
    "WholeBodyBernsteinSDF",
}

_CONTROLLER_EXPORTS = {
    "COMPETITION_Q_DDOT_MAX",
    "COMPETITION_Q_DOT_MAX",
    "UR12eDynamics",
    "VPPCommand",
    "VPPConfig",
    "VPPController",
    "build_anisotropic_damping",
}


def __getattr__(name: str) -> Any:
    if name in _VIABILITY_EXPORTS:
        from brain.control import viability_models

        return getattr(viability_models, name)
    if name in _CONTROLLER_EXPORTS:
        from brain.control import vpp_controller

        return getattr(vpp_controller, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "COLLISION_LINK_NAMES",
    "COMPETITION_Q_DDOT_MAX",
    "COMPETITION_Q_DOT_MAX",
    "DEFAULT_SCA_MODEL_PATH",
    "DEFAULT_SDF_MODEL_PATH",
    "HAS_DQROBOTICS",
    "UR12E_BASE_POS",
    "UR12E_Q_DDOT_MAX",
    "UR12E_Q_DOT_MAX",
    "UR12E_Q_MAX",
    "UR12E_Q_MIN",
    "UR12E_READY_Q",
    "UR12E_TAU_MAX",
    "IKResult",
    "JointViabilityModel",
    "LinkBernsteinSDF",
    "PrecisionSeatingConfig",
    "PrecisionSeatingController",
    "SeatingOutput",
    "SeatingTelemetry",
    "SelfCollisionViabilityModel",
    "SelfCollisionViabilityNet",
    "UR12eDQKinematics",
    "UR12eDynamics",
    "VPPCommand",
    "VPPConfig",
    "VPPController",
    "WholeBodyBernsteinSDF",
    "build_anisotropic_damping",
    "dq_conj",
    "dq_from_dh",
    "dq_from_pos_quat_xyzw",
    "dq_from_pose",
    "dq_mul",
    "dq_normalize",
    "dq_to_pos_quat_xyzw",
    "dq_to_pose",
    "infer_symmetry_from_skill",
    "symmetry_aligned_target_pose",
]
