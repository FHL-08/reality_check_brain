"""Hard rows for affine servo predictions with a certified state-error bound."""

from __future__ import annotations

from dataclasses import dataclass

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


def margin_rows(jets, position, witness_error, change_error, width):
    """Second-order chain rule over a full (coupled) plant response."""
    slope = position[..., 1:]
    displacement = change_error + np.abs(slope) @ width
    grad = np.abs(jets.gradients)
    hessian = jets.hessians

    def curvature(left, right):
        return np.einsum("ni,nij,nj->n", left, hessian, right)

    linear = -np.einsum("ni,nij->nj", jets.gradients, slope)
    anchor = jets.values - (grad * witness_error).sum(axis=1) - 0.5 * curvature(witness_error, witness_error)
    penalty = (
        (grad * change_error).sum(axis=1)
        + curvature(witness_error, displacement)
        + 0.5 * curvature(displacement, displacement)
    )
    return np.column_stack((linear, penalty)), anchor


def geometry_rows(kin, limits, position, witness_error, change_error, width):
    values, gradients, joint_count = box_geometry(kin, limits, position[..., 0])
    # Each signed body coordinate is a sum of DH translations. In each
    # second derivative, rotation factors have operator norm at most one.
    length = np.abs(UR12E_DH_A).sum() + np.abs(UR12E_DH_D).sum()
    active = np.arange(6) < joint_count[:, None]
    initial = witness_error @ active.T
    displacement = (change_error + np.abs(position[..., 1:]) @ width) @ active.T
    remainder_zero = 0.5 * length * initial[:, :, None] ** 2
    remainder_change = length * (initial * displacement + 0.5 * displacement**2)[:, :, None]
    linear = -np.einsum("sbpi,sij->sbpj", gradients, position[..., 1:])
    absolute = np.abs(gradients)
    error_zero = absolute @ witness_error[:, None, :, None]
    error_change = absolute @ change_error[:, None, :, None]
    return (
        np.concatenate((linear, error_change + remainder_change[..., None]), axis=-1),
        values - error_zero[..., 0] - remainder_zero,
    )


@dataclass(frozen=True)
class PlantRows:
    dynamic: dict[str, tuple[np.ndarray, np.ndarray]]
    static_a: np.ndarray
    static_b: np.ndarray
    width: np.ndarray

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        a, b = [self.static_a], [self.static_b]
        for left, right in self.dynamic.values():
            keep = np.abs(left[..., :6]) @ self.width + left[..., 6] > right
            a.append(left[keep])
            b.append(right[keep])
        return np.vstack(a), np.concatenate(b)

    def continuation(self, action: np.ndarray, substeps: int) -> dict[str, np.ndarray]:
        result = {}
        for name, (left, right) in self.dynamic.items():
            margin = right - left @ action
            tail = len(margin) - 1
            result[name] = margin[np.minimum(np.arange(len(margin)) + substeps, tail)]
        return result


def plant_rows(prediction, predictor, kin, sca, environment, scene, pairs, speed_sign_rows, speed_caps, prior=None):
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
    def dynamic_upper(affine, upper, witness_error, change_error):
        return np.concatenate((affine[..., 1:], change_error[..., None]), axis=-1), (
            upper - affine[..., 0] - witness_error
        )

    def learned(jets, count):
        a, b = margin_rows(
            jets,
            np.repeat(position.affine, count, axis=0),
            np.repeat(position.witness_error, count, axis=0),
            np.repeat(position.change_error, count, axis=0),
            width,
        )
        return a.reshape(len(q_centre), count, 7), b.reshape(len(q_centre), count)

    dynamic = {
        "joint_upper": dynamic_upper(position.affine, kin.q_max, position.witness_error, position.change_error),
        "joint_lower": dynamic_upper(-position.affine, -kin.q_min, position.witness_error, position.change_error),
        "force_upper": dynamic_upper(torque.affine, actuator.force_high, torque.witness_error, torque.change_error),
        "force_lower": dynamic_upper(-torque.affine, -actuator.force_low, torque.witness_error, torque.change_error),
        "speed": dynamic_upper(
            speed_sign_rows @ velocity.affine,
            speed_caps,
            velocity.witness_error @ np.abs(speed_sign_rows).T,
            velocity.change_error @ np.abs(speed_sign_rows).T,
        ),
        "box": geometry_rows(kin, limits, position.affine, position.witness_error, position.change_error, width),
        "sca": learned(sca_jets, 1),
        "environment": learned(env_jets, n_pairs),
    }
    if prior is not None:
        for name, carried in prior.items():
            left, fresh = dynamic[name]
            dynamic[name] = left, np.maximum(fresh, carried)
    rows = [
        upper_rows(target, actuator.control_high, 0, 0, width),
        upper_rows(-target, -actuator.control_low, 0, 0, width),
    ]
    action_box = np.column_stack((np.vstack((np.eye(6), -np.eye(6))), -np.tile(width, 2)))
    rows.append((np.vstack((action_box, np.r_[np.zeros(6), 1.0])), np.r_[np.zeros(12), 1.0]))
    return PlantRows(dynamic, np.vstack([a for a, _ in rows]), np.concatenate([b for _, b in rows]), width)
