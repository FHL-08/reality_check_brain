"""Kinematics and viability filtering. Controller dependencies load on first use."""

from __future__ import annotations

from typing import Any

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
    "VPPCommand",
    "VPPConfig",
    "VPPController",
}


def __getattr__(name: str) -> Any:
    if name in _VIABILITY_EXPORTS:
        from brain.control import viability_models

        return getattr(viability_models, name)
    if name == "EnvViability":
        from brain.control.env_viability import EnvViability

        return EnvViability
    if name in _CONTROLLER_EXPORTS:
        from brain.control import vpp_controller

        return getattr(vpp_controller, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "COLLISION_LINK_NAMES",
    "DEFAULT_SCA_MODEL_PATH",
    "DEFAULT_SDF_MODEL_PATH",
    "UR12E_BASE_POS",
    "UR12E_Q_DDOT_MAX",
    "UR12E_Q_DOT_MAX",
    "UR12E_Q_MAX",
    "UR12E_Q_MIN",
    "UR12E_READY_Q",
    "UR12E_TAU_MAX",
    "EnvViability",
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
    "VPPCommand",
    "VPPConfig",
    "VPPController",
    "WholeBodyBernsteinSDF",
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
