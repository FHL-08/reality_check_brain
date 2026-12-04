"""Rigid payload inertia and gravity envelopes from the catalogue and scene."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import posterior_radius


@dataclass(frozen=True)
class PayloadBounds:
    mass_matrix: np.ndarray
    connection: np.ndarray
    gravity: np.ndarray
    inertia_hessian: np.ndarray


@cache
def _catalogue():
    engine_limits()
    from rc_engine.tasks.tabletop import KIT, PART_DENSITY

    catalogue = {}
    for key, part in KIT.items():
        mass, com, tensor = part.mass_properties(PART_DENSITY)
        xx, yy, zz, xy, xz, yz = tensor
        inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        catalogue[key] = (part.shape, mass, np.linalg.norm(com), np.linalg.eigvalsh(inertia)[-1])
    return catalogue


def rigid_payload_bounds(scene, tcp_offset: np.ndarray, gravity: float, *, nominal=False) -> PayloadBounds:
    """An envelope over every positive held-part posterior hypothesis.

    A slip, release or contact force is a separate disturbance. This
    function bounds the load of a part attached at a fixed hand pose.
    With nominal inertia included in the plant, enclose its posterior
    error around the single identified catalogue part's mean hand pose.
    """
    mass_matrix = np.zeros((6, 6))
    connection = np.zeros((6, 6, 6))
    gravitational_torque = np.zeros(6)
    hessian = np.zeros((6, 6, 6, 6))
    hypotheses = [item for item in getattr(scene, "held_parts", ()) if item.probability > 0]
    if not hypotheses:
        return PayloadBounds(mass_matrix, connection, gravitational_torque, hessian)
    by_id = {obj.id: obj for obj in scene.objects}
    catalogue = _catalogue()
    if nominal and len(hypotheses) != 1:
        raise ValueError("nominal inertia requires one identified payload")
    for hypothesis in hypotheses:
        obj = by_id[hypothesis.object_id]
        part_id = getattr(obj, "catalogue_id", None) or obj.type_id
        if nominal and part_id not in catalogue:
            raise ValueError("nominal inertia requires an identified catalogue part")
        geometry = ([catalogue[part_id]] if part_id in catalogue else
                    [values for values in catalogue.values() if values[0] == obj.type_id])
        if not geometry:
            raise ValueError(f"unknown rigid payload type {obj.type_id!r}")
        transform = np.asarray(hypothesis.T_hand_object)
        covariance = np.asarray(hypothesis.pose_covariance)
        cov_xyz = covariance[:3, :3]
        translation_radius = posterior_radius(6) * np.sqrt(np.maximum(0, np.linalg.eigvalsh(cov_xyz)[-1]))
        for _, mass, com_radius, inertia in geometry:
            lever = (
                np.abs(UR12E_DH_A) + np.abs(UR12E_DH_D)
            )[::-1].cumsum()[::-1] + (
                np.linalg.norm(tcp_offset) + np.linalg.norm(transform[:3, 3]) + translation_radius + com_radius
            )
            candidate_mass = mass * np.outer(lever, lever) + inertia
            # Jp is a first position derivative and its derivative is
            # bounded by the full lever. A world inertia derivative adds
            # at most 2 Imax, and the two angular axes add Imax apiece.
            derivative = mass * lever[0] * (lever[:, None] + lever[None]) + 4 * inertia
            second = derivative + 2 * mass * lever[0] ** 2 + 12 * inertia
            if nominal:
                angle = posterior_radius(6) * np.sqrt(np.maximum(0, np.linalg.eigvalsh(covariance[3:, 3:])[-1]))
                rotation = 2 * np.sin(min(angle, np.pi) / 2)
                displacement = translation_radius + rotation * com_radius
                tensor = 2 * inertia * rotation
                # The arm carries both offset alternatives in the same
                # hand frame. Each column error is at most displacement.
                columns = lever[:, None] + lever[None, :]
                candidate_mass = mass * displacement * (columns + displacement) + tensor
                derivative = mass * displacement * (4 * columns + 4 * displacement) + 4 * tensor
                second = 16 * candidate_mass + 8 * derivative
            candidate_connection = 0.5 * (
                derivative[:, :, None] + derivative[:, None, :] + derivative[None, :, :]
            )
            mass_matrix = np.maximum(mass_matrix, candidate_mass)
            connection = np.maximum(connection, candidate_connection)
            gravitational_torque = np.maximum(gravitational_torque, mass * gravity * lever)
            hessian = np.maximum(hessian, second[..., None, None])
    return PayloadBounds(mass_matrix, connection, gravitational_torque, hessian)
