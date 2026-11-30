"""Hard rows for affine servo predictions with a certified state-error bound."""

from __future__ import annotations

import numpy as np

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_D
from brain.control.hard_barrier import box_geometry


def upper_rows(affine, upper, witness_error, box_error, width):
    """Bound y(u) + e(u) with certified errors at zero and at the box radius.

    The last QP variable rho bounds the normalized action radius. The
    caller supplies a bound e(u) <= e(0) + rho (e(box) - e(0)).
    """
    slope = affine[..., 1:]
    penalty = box_error - witness_error
    rhs = upper - affine[..., 0] - witness_error
    keep = np.abs(slope) @ width + penalty > rhs
    return np.column_stack((slope[keep], np.broadcast_to(penalty, rhs.shape)[keep])), rhs[keep]


def margin_rows(jets, position, witness_error, box_error, width):
    """Second-order chain rule over a full (coupled) plant response."""
    slope = position[..., 1:]
    move = np.abs(slope) @ width
    joint_radius = box_error + move

    def error_at(radius, state_error):
        return (
            np.sum(np.abs(jets.gradients) * state_error, axis=-1)
            + 0.5 * np.einsum("ni,nij,nj->n", radius, jets.hessians, radius)
        )

    linear = -np.einsum("ni,nij->nj", jets.gradients, slope)
    affine = np.column_stack((-jets.values, linear))
    error_zero = error_at(witness_error, witness_error)
    error_full = error_at(joint_radius, box_error)
    return upper_rows(affine, 0.0, error_zero, error_full, width)


def geometry_rows(kin, limits, position, witness_error, box_error, width):
    values, gradients, joint_count = box_geometry(kin, limits, position[..., 0])
    # Each signed body coordinate is a sum of DH translations. In each
    # second derivative, rotation factors have operator norm at most one.
    length = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
    active = np.arange(6) < joint_count[:, None]
    initial = witness_error @ active.T
    full = (box_error + np.abs(position[..., 1:]) @ width) @ active.T
    remainder_zero = 0.5 * length * initial[:, :, None] ** 2
    remainder_full = 0.5 * length * full[:, :, None] ** 2
    linear = -np.einsum("sbpi,sij->sbpj", gradients, position[..., 1:])
    affine = np.concatenate((-values[..., None], linear), axis=-1)
    absolute = np.abs(gradients)
    error_zero = absolute @ witness_error[:, None, :, None]
    error_full = absolute @ box_error[:, None, :, None]
    return upper_rows(
        affine, 0, error_zero[..., 0] + remainder_zero, error_full[..., 0] + remainder_full, width
    )


def plant_rows(prediction, predictor, kin, sca, environment, scene, pairs, speed_sign_rows, speed_caps):
    """Build one hold-reference program's linear plant inequalities."""
    width = prediction.action_width
    position = prediction.position
    area = position.box_error + np.abs(position.affine[..., 1:]) @ width
    q_centre = position.affine[..., 0]
    sca_jets = sca.jets(q_centre, np.empty((len(q_centre), 0)), area)
    env_jets = environment.jets(q_centre, area, scene, pairs)
    n_pairs = len(env_jets.values) // len(q_centre)
    velocity, torque = prediction.velocity, prediction.torque
    actuator = predictor.tool
    limits = predictor.limits
    target = prediction.actuator_target
    rows = [
        upper_rows(position.affine, kin.q_max, position.witness_error, position.box_error, width),
        upper_rows(-position.affine, -kin.q_min, position.witness_error, position.box_error, width),
        upper_rows(torque.affine, actuator.force_high, torque.witness_error, torque.box_error, width),
        upper_rows(-torque.affine, -actuator.force_low, torque.witness_error, torque.box_error, width),
        upper_rows(target, actuator.control_high, 0, 0, width),
        upper_rows(-target, -actuator.control_low, 0, 0, width),
        upper_rows(
            speed_sign_rows @ velocity.affine,
            speed_caps,
            velocity.witness_error @ np.abs(speed_sign_rows).T,
            velocity.box_error @ np.abs(speed_sign_rows).T,
            width,
        ),
        geometry_rows(kin, limits, position.affine, position.witness_error, position.box_error, width),
        margin_rows(sca_jets, position.affine, position.witness_error, position.box_error, width),
        margin_rows(
            env_jets,
            np.repeat(position.affine, n_pairs, axis=0),
            np.repeat(position.witness_error, n_pairs, axis=0),
            np.repeat(position.box_error, n_pairs, axis=0),
            width,
        ),
    ]
    action_box = np.column_stack((np.vstack((np.eye(6), -np.eye(6))), -np.tile(width, 2)))
    rows.append((np.vstack((action_box, np.r_[np.zeros(6), 1.0])), np.r_[np.zeros(12), 1.0]))
    return np.vstack([a for a, _ in rows]), np.concatenate([b for _, b in rows])
