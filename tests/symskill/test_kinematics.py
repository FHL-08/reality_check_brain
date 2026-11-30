"""Kinematics verification against the compiled MuJoCo engine model."""
from __future__ import annotations

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill import cell  # noqa: E402

cell.import_engine()
import mujoco  # noqa: E402
from rc_engine.cell import BASE_Z  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from brain.control.dq_kinematics import UR12eDQKinematics  # noqa: E402
from brain.symskill.kinematics import (  # noqa: E402
    T_TOOL_POS,
    T_TOOL_QUAT_XYZW,
    quat_xyzw_to_mat,
    tcp_pose,
)

ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


@pytest.fixture(scope="module")
def engine():
    env = TabletopEnv("bolt_and_nut_to_fixture")
    env.render = False
    env.reset(3, {"profile": "nominal"})
    return env


def _set_q(env, q):
    m, d = env.model, env.data
    adr = [int(m.joint(n).qposadr[0]) for n in ARM]
    d.qpos[adr] = q
    mujoco.mj_forward(m, d)


def _quat_angle_err(q1_xyzw, q2_xyzw):
    dot = abs(float(np.dot(q1_xyzw, q2_xyzw)))
    return 2.0 * np.arccos(min(1.0, dot))


def test_fk_tool0_matches_mujoco(engine):
    kin = UR12eDQKinematics(base_pos=(0, 0, 0), tcp_offset=(0, 0, 0))
    rng = np.random.default_rng(0)
    max_pos, max_rot = 0.0, 0.0
    for _ in range(25):
        q = rng.uniform(-1.5, 1.5, 6)
        _set_q(engine, q)
        bid = engine.model.body("tool0").id
        mj_pos = engine.data.xpos[bid] - np.array([0, 0, BASE_Z])
        w, x, y, z = engine.data.xquat[bid]
        mj_quat = np.array([x, y, z, w])
        pose = kin.fk_tool0(q)
        max_pos = max(max_pos, float(np.linalg.norm(pose.pos - mj_pos)))
        max_rot = max(max_rot, float(_quat_angle_err(pose.quat_xyzw, mj_quat)))
    print(f"fk_tool0 max pos err {max_pos:.3e} m, max rot err {max_rot:.3e} rad")
    assert max_pos < 1e-4
    assert max_rot < 1e-3


def test_tcp_matches_gripperframe(engine):
    rng = np.random.default_rng(1)
    max_pos, max_rot = 0.0, 0.0
    for _ in range(25):
        q = rng.uniform(-1.5, 1.5, 6)
        _set_q(engine, q)
        sid = engine.model.site("gripperframe").id
        mj_pos = engine.data.site_xpos[sid] - np.array([0, 0, BASE_Z])
        w, x, y, z = engine.data.site_xquat[sid]
        mj_quat = np.array([x, y, z, w])
        pos, quat = tcp_pose(q)
        max_pos = max(max_pos, float(np.linalg.norm(pos - mj_pos)))
        max_rot = max(max_rot, float(_quat_angle_err(quat, mj_quat)))
    print(f"tcp max pos err {max_pos:.3e} m, max rot err {max_rot:.3e} rad")
    assert max_pos < 1e-4
    assert max_rot < 1e-3


def test_t_tool_matches_model(engine):
    _set_q(engine, np.zeros(6))
    m, d = engine.model, engine.data
    bid = m.body("tool0").id
    sid = m.site("gripperframe").id
    w, x, y, z = d.xquat[bid]
    R0 = quat_xyzw_to_mat(np.array([x, y, z, w]))
    rel_p = R0.T @ (d.site_xpos[sid] - d.xpos[bid])
    ws, xs, ys, zs = d.site_xquat[sid]
    Rs = quat_xyzw_to_mat(np.array([xs, ys, zs, ws]))
    rel_R = R0.T @ Rs
    from brain.symskill.kinematics import mat_to_quat_xyzw

    rel_q = mat_to_quat_xyzw(rel_R)
    if float(np.dot(rel_q, T_TOOL_QUAT_XYZW)) < 0:
        rel_q = -rel_q
    assert np.linalg.norm(rel_p - T_TOOL_POS) < 1e-4, f"T_TOOL pos {rel_p} != {T_TOOL_POS}"
    assert np.linalg.norm(rel_q - T_TOOL_QUAT_XYZW) < 1e-3, f"T_TOOL quat {rel_q} != {T_TOOL_QUAT_XYZW}"
