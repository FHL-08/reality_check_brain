"""Closest-feature clearance for calibrated, fixed cell geometry.

The model is a kinematic CAD copy with no simulated parts or live MjData.
Workspace geometry and the tool configuration must match its calibration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import mujoco
import numpy as np

from brain.control.env_viability import ContactPair


@dataclass(frozen=True)
class Clearance:
    distance_m: float
    grad_q: np.ndarray


class CellClearance:
    """Query robot self-clearance and static workcell clearance using encoder q."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm_joints: Sequence[str],
        *,
        robot_root: str,
        query_distance_m: float,
        fixed_joint_positions: Mapping[str, float] | None = None,
        calibration_error_m: float = 0.0,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        joints = [model.joint(name).id for name in arm_joints]
        self.qpos = model.jnt_qposadr[joints]
        self.calibration_error_m = calibration_error_m
        for name, position in (fixed_joint_positions or {}).items():
            if name in arm_joints:
                raise ValueError(f"calibrated fixed joint {name} also appears in the arm")
            self.data.qpos[model.joint(name).qposadr[0]] = position
        self.dofs = model.jnt_dofadr[joints]
        self.bodies = model.geom_bodyid
        self.robot = model.body_rootid[self.bodies] == model.body(robot_root).id
        self.names = tuple(model.geom(i).name or model.body(body).name for i, body in enumerate(self.bodies))
        # Retain the CAD model's collision filtering and request closest
        # features before they touch. This model is dedicated to clearance.
        self.model.geom_margin[self.robot] = query_distance_m
        self.query_distance = query_distance_m
        self.static_pairs = [
            (a, b)
            for a in np.flatnonzero(self.robot)
            for b in np.flatnonzero(~self.robot)
            if (model.geom_contype[a] & model.geom_conaffinity[b])
            or (model.geom_contype[b] & model.geom_conaffinity[a])
        ]
        self.segment = np.empty(6)
        self.jac_a = np.zeros((3, model.nv))
        self.jac_b = self.jac_a.copy()

    def rows(
        self,
        q: np.ndarray,
        allowed_contact_pairs: AbstractSet[ContactPair],
    ) -> list[Clearance]:
        data, model = self.data, self.model
        data.qpos[self.qpos] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        rows = []
        for contact in data.contact:
            a, b = contact.geom
            if self.robot[a] and self.robot[b] and self._pair(a, b) not in allowed_contact_pairs:
                rows.append(self._linearize(a, b, contact.pos, contact.frame[:3], contact.dist))

        # Static closest-feature queries include separated edge/edge pairs for
        # which the physics contact manifold does not yet need a contact.
        for a, b in self.static_pairs:
            if self._pair(a, b) in allowed_contact_pairs:
                continue
            distance = mujoco.mj_geomDistance(model, data, a, b, self.query_distance, self.segment)
            if distance < self.query_distance:
                start, end = self.segment[:3], self.segment[3:]
                direction = (end - start) / distance if distance != 0.0 else np.zeros(3)
                rows.append(self._linearize(a, b, (start + end) / 2, direction, distance))
        return rows

    def _pair(self, a: int, b: int) -> ContactPair:
        return frozenset((self.names[a], self.names[b]))

    def _linearize(
        self,
        a: int,
        b: int,
        position: np.ndarray,
        direction: np.ndarray,
        distance: float,
    ) -> Clearance:
        mujoco.mj_jac(self.model, self.data, self.jac_a, None, position, self.bodies[a])
        mujoco.mj_jac(self.model, self.data, self.jac_b, None, position, self.bodies[b])
        grad = direction @ (self.jac_b - self.jac_a)[:, self.dofs]
        return Clearance(float(distance - self.calibration_error_m), grad)
