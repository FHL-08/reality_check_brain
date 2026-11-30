"""Independent pose and differential checks against the compiled official cell."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from brain.control.dq_kinematics import CELL_HOME_Q
from brain.types import PoseSE3


def errors(pose, pos, rotation):
    return (
        float(np.linalg.norm(pose.pos - pos)),
        float(Rotation.from_matrix(pose.rot_matrix() @ rotation.T).magnitude()),
    )


def frame_audit(env, kin, rng, samples=128):
    """Audit direct MuJoCo poses and independent analytical site Jacobians."""
    model = env.model
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in kin.joint_names]
    qpos = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    tcp = model.site("gripperframe").id
    maxima = {}
    jacobian_max = 0.0
    positions = np.vstack((CELL_HOME_Q, rng.uniform(kin.q_min, kin.q_max, size=(samples - 1, 6))))
    for q in positions:
        data.qpos[qpos] = q
        mujoco.mj_forward(model, data)
        frames, _, _ = kin.fk_chain(q)
        named = {
            name: (PoseSE3.from_pos_rot(*frames[name]), data.body(name))
            for name in frames
            if name != "gripper_link"
        }
        tool = kin.official_tool_frames(q)
        named.update(
            {
                "tool0": (kin.fk_tool0(q), data.body("tool0")),
                "flange": (tool["flange"], data.body("flange")),
                "gripper/base_mount": (tool["gripper/base_mount"], data.body("gripper/base_mount")),
                "gripperframe": (kin.fk_ee(q), data.site(tcp)),
                "wrist_mount_puck_collision": (
                    tool["wrist_mount_puck_collision"],
                    data.geom("wrist_mount_puck_collision"),
                ),
                "wrist_camera_collision": (
                    tool["wrist_camera_collision"],
                    data.geom("wrist_camera_collision"),
                ),
                "wrist": (tool["wrist"], data.camera("wrist")),
            }
        )
        for name, (expected, actual) in named.items():
            error = errors(expected, actual.xpos, actual.xmat.reshape(3, 3))
            maxima[name] = np.maximum(maxima.get(name, np.zeros(2)), error).tolist()
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, tcp)
        jacobian_max = max(jacobian_max, float(np.abs(kin.jacobian(q) - np.vstack((jp, jr))[:, dofs]).max()))
    return {"samples": samples, "max_m_rad": maxima, "max_abs_jacobian_error": jacobian_max}
