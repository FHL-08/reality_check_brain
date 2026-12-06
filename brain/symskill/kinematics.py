"""TCP (gripperframe) forward kinematics in the robot base frame.

`UR12eDQKinematics.fk_tool0` with base_pos = tcp_offset = 0 reproduces the MuJoCo `tool0` body
pose in the robot base frame exactly (verified in tests/symskill/test_kinematics.py against the
compiled engine model: positions identical, quaternions identical, no base-frame compensation
needed). The engine's TCP is the `gripperframe` site, which is rigidly fixed to `tool0` through
the tool_mount bracket chain, so one constant transform T_TOOL finishes the chain.

T_TOOL provenance: derived once from the compiled engine model (`TabletopEnv` bolt_and_nut_to_fixture,
arm qpos zero, mj_forward) as the relative pose of site `gripperframe` w.r.t. body `tool0`:
translation (0, 0, 0.1314) m along tool0 +z, rotation Rz(67.5 deg) — the tool_mount yaw of
7*pi/8 (157.5 deg) composed with the site's own Rz(-90 deg), per rc_engine/embodiment.py.
Re-derived numerically and asserted in the test, so any engine change that alters the bracket
or site fails loudly here.
"""

from __future__ import annotations

import numpy as np

from brain.control.dq_kinematics import UR12eDQKinematics

# tool0 -> gripperframe, derived from the compiled engine model (see module docstring).
T_TOOL_POS = np.array([0.0, 0.0, 0.1314], dtype=np.float64)
T_TOOL_QUAT_XYZW = np.array(
    [0.0, 0.0, 0.5555702330196022, 0.8314696123025452], dtype=np.float64
)  # Rz(67.5 deg)

_KIN = UR12eDQKinematics(base_pos=(0.0, 0.0, 0.0), tcp_offset=(0.0, 0.0, 0.0))


def quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def tcp_pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TCP (gripperframe) pose in the robot base frame: (pos(3), quat_xyzw(4))."""
    pose = _KIN.fk_tool0(np.asarray(q, dtype=np.float64).reshape(6))
    R0 = quat_xyzw_to_mat(pose.quat_xyzw)
    Rt = quat_xyzw_to_mat(T_TOOL_QUAT_XYZW)
    pos = pose.pos + R0 @ T_TOOL_POS
    quat = mat_to_quat_xyzw(R0 @ Rt)
    return pos, quat


def tcp_poses(qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized TCP poses for a (T, 6) joint array: (pos(T,3), quat_xyzw(T,4))."""
    qs = np.asarray(qs, dtype=np.float64)
    out_p = np.empty((len(qs), 3), dtype=np.float64)
    out_q = np.empty((len(qs), 4), dtype=np.float64)
    for i, q in enumerate(qs):
        out_p[i], out_q[i] = tcp_pose(q)
    return out_p, out_q
