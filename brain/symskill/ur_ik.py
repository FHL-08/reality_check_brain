"""Closed-form UR12e kinematics in the robot base frame (tool0 and the gripperframe TCP).

DH constants come from brain.control.dq_kinematics (the UR12e URDF); the base_link ->
base_link_inertia Rz(pi) and the tool0 -> gripperframe constant T_TOOL come from
brain.symskill.kinematics. `fk_tool0` is checked against `kinematics.tcp_pose` (itself checked
against the compiled MuJoCo model) in tests/symskill/test_ur_ik.py, and `ik_tool0` is checked by
round trip, so a sign error anywhere fails loudly.

The analytic solution is the standard one for the UR geometry (Hawkins 2013): up to 8 branches
(shoulder left/right x wrist up/down x elbow up/down), each polished by two Gauss-Newton steps
so numerical error stays below 1e-9 m.
"""

from __future__ import annotations

import math

import numpy as np

from brain.control.dq_kinematics import UR12E_DH_A, UR12E_DH_ALPHA, UR12E_DH_D
from brain.symskill.kinematics import T_TOOL_POS, T_TOOL_QUAT_XYZW, quat_xyzw_to_mat

D = UR12E_DH_D
A = UR12E_DH_A
ALPHA = UR12E_DH_ALPHA
_RZ_PI = np.diag([-1.0, -1.0, 1.0])  # base_link -> base_link_inertia (DH frame 0)

T_TOOL = np.eye(4)
T_TOOL[:3, :3] = quat_xyzw_to_mat(T_TOOL_QUAT_XYZW)
T_TOOL[:3, 3] = T_TOOL_POS
T_TOOL_INV = np.linalg.inv(T_TOOL)


def _dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array(
        [[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0.0, sa, ca, d], [0, 0, 0, 1.0]]
    )


def _fk_dh(q: np.ndarray) -> list[np.ndarray]:
    """Cumulative DH frames T_0i for i = 1..6 (DH frame 0 = base_link_inertia)."""
    out, T = [], np.eye(4)
    for i in range(6):
        T = T @ _dh(float(q[i]), D[i], A[i], ALPHA[i])
        out.append(T)
    return out


def fk_tool0(q: np.ndarray) -> np.ndarray:
    """4x4 tool0 pose in the robot base frame."""
    T = _fk_dh(np.asarray(q, dtype=np.float64))[-1]
    out = np.eye(4)
    out[:3, :3] = _RZ_PI @ T[:3, :3]
    out[:3, 3] = _RZ_PI @ T[:3, 3]
    return out


def fk_tcp(q: np.ndarray) -> np.ndarray:
    """4x4 gripperframe (TCP) pose in the robot base frame."""
    return fk_tool0(q) @ T_TOOL


def jacobian_tcp(q: np.ndarray) -> np.ndarray:
    """6x6 geometric Jacobian of the TCP in the base frame, rows [v; w]."""
    frames = _fk_dh(np.asarray(q, dtype=np.float64))
    p_t = (frames[-1] @ T_TOOL)[:3, 3]
    J = np.zeros((6, 6))
    z_prev, o_prev = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    for i in range(6):
        J[:3, i] = np.cross(z_prev, p_t - o_prev)
        J[3:, i] = z_prev
        z_prev, o_prev = frames[i][:3, 2], frames[i][:3, 3]
    J[:3] = _RZ_PI @ J[:3]
    J[3:] = _RZ_PI @ J[3:]
    return J


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose_err(T_cur: np.ndarray, T_tgt: np.ndarray) -> np.ndarray:
    dp = T_tgt[:3, 3] - T_cur[:3, 3]
    R = T_tgt[:3, :3] @ T_cur[:3, :3].T
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    th = math.acos(c)
    if th < 1e-9:
        w = np.zeros(3)
    else:
        w = th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.concatenate([dp, w])


def _polish(q: np.ndarray, T_tgt: np.ndarray, iters: int = 2) -> np.ndarray:
    for _ in range(iters):
        e = _pose_err(fk_tcp(q), T_tgt)
        if np.linalg.norm(e) < 1e-12:
            break
        q = q + np.linalg.lstsq(jacobian_tcp(q), e, rcond=None)[0]
    return q


def ik_tool0_dh(T06: np.ndarray) -> list[np.ndarray]:
    """All analytic solutions for a DH-frame-6 pose expressed in DH frame 0."""
    d1, d4, d5, d6 = D[0], D[3], D[4], D[5]
    a2, a3 = A[1], A[2]
    sols = []
    p05 = T06 @ np.array([0.0, 0.0, -d6, 1.0])
    r = math.hypot(p05[0], p05[1])
    if r < abs(d4):
        return sols
    phi = math.atan2(p05[1], p05[0])
    psi = math.acos(max(-1.0, min(1.0, d4 / r)))
    for t1 in (phi + psi + math.pi / 2, phi - psi + math.pi / 2):
        s1, c1 = math.sin(t1), math.cos(t1)
        num = T06[0, 3] * s1 - T06[1, 3] * c1 - d4
        if abs(num) > abs(d6) + 1e-9:
            continue
        acos5 = math.acos(max(-1.0, min(1.0, num / d6)))
        for t5 in (acos5, -acos5):
            s5 = math.sin(t5)
            T60 = np.linalg.inv(T06)
            X60, Y60 = T60[:3, 0], T60[:3, 1]
            if abs(s5) < 1e-9:
                t6 = 0.0
            else:
                t6 = math.atan2((-X60[1] * s1 + Y60[1] * c1) / s5, (X60[0] * s1 - Y60[0] * c1) / s5)
            T01 = _dh(t1, d1, 0.0, ALPHA[0])
            T45 = _dh(t5, d5, 0.0, ALPHA[4])
            T56 = _dh(t6, d6, 0.0, ALPHA[5])
            T14 = np.linalg.inv(T01) @ T06 @ np.linalg.inv(T45 @ T56)
            p13 = T14 @ np.array([0.0, -d4, 0.0, 1.0]) - np.array([0, 0, 0, 1.0])
            n13 = float(np.linalg.norm(p13[:3]))
            c3 = (n13 * n13 - a2 * a2 - a3 * a3) / (2 * a2 * a3)
            if abs(c3) > 1.0 + 1e-9:
                continue
            acos3 = math.acos(max(-1.0, min(1.0, c3)))
            for t3 in (acos3, -acos3):
                t2 = -math.atan2(p13[1], -p13[0]) + math.asin(max(-1.0, min(1.0, a3 * math.sin(t3) / n13)))
                T12 = _dh(t2, D[1], a2, ALPHA[1])
                T23 = _dh(t3, D[2], a3, ALPHA[2])
                T34 = np.linalg.inv(T12 @ T23) @ T14
                t4 = math.atan2(T34[1, 0], T34[0, 0])
                sols.append(_wrap(np.array([t1, t2, t3, t4, t5, t6])))
    return sols


def ik_tcp_all(T_tcp: np.ndarray) -> list[np.ndarray]:
    """Every exact solution (<=8, polished) for a TCP pose in the robot base frame."""
    if not np.all(np.isfinite(T_tcp)):
        raise ValueError("non-finite TCP target")
    T_tool0 = T_tcp @ T_TOOL_INV
    T06 = T_tool0.copy()
    T06[:3, :3] = _RZ_PI.T @ T_tool0[:3, :3]
    T06[:3, 3] = _RZ_PI.T @ T_tool0[:3, 3]
    out = []
    for q_raw in ik_tool0_dh(T06):
        q = _polish(q_raw, T_tcp)
        if np.linalg.norm(_pose_err(fk_tcp(q), T_tcp)) < 1e-6:
            out.append(q)
    return out


def nearest_branch(sols: list[np.ndarray], q_ref: np.ndarray) -> list[np.ndarray]:
    """Solutions with every joint unwrapped to the 2pi-equivalent nearest q_ref, sorted by
    distance to q_ref (joint ranges permitting: the arm's revolute joints span +-2pi)."""
    q_ref = np.asarray(q_ref, dtype=np.float64)
    limit = 2.0 * math.pi - 0.15
    out = []
    for q in sols:
        q_u = q_ref + _wrap(q - q_ref)
        for j in range(len(q_u)):
            while q_u[j] > limit:
                q_u[j] -= 2.0 * math.pi
            while q_u[j] < -limit:
                q_u[j] += 2.0 * math.pi
        out.append(q_u)
    return sorted(out, key=lambda q: float(np.abs(q - q_ref).max()))


def pose(pos, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T
