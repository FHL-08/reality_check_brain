"""Unit tests for Stage 1 Dual-Quaternion Log + VFI/CBF QP controller."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from brain.control.dq_cbf_qp import (
    CBFConstraint,
    build_fixture_and_table_cbfs,
    dq_from_T,
    dq_log_twist,
    rate_limited_dq_twist,
    solve_dq_cbf_qp,
    viability_velocity_bounds,
)
from brain.control.dq_kinematics import UR12E_Q_MAX, UR12E_Q_MIN


def _T(pos, rotvec=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def test_dq_log_twist_identity_translation_rotation():
    T0 = _T([0.4, -0.1, 0.25], [0.1, -0.2, 0.3])
    assert np.allclose(dq_log_twist(dq_from_T(T0), dq_from_T(T0)), np.zeros(6), atol=1e-9)

    # Pure translation
    T1 = _T([0.5, 0.1, 0.35], [0.1, -0.2, 0.3])
    tw = dq_log_twist(dq_from_T(T0), dq_from_T(T1))
    assert np.allclose(tw[:3], [0.1, 0.2, 0.1], atol=1e-9)
    assert np.allclose(tw[3:], [0.0, 0.0, 0.0], atol=1e-9)

    # Pure Z rotation (+30 deg from cur to des)
    T_cur = _T([0.3, 0.0, 0.2], [0.0, 0.0, 0.0])
    T_des = _T([0.3, 0.0, 0.2], [0.0, 0.0, math.radians(30.0)])
    tw_r = dq_log_twist(dq_from_T(T_cur), dq_from_T(T_des))
    assert np.allclose(tw_r[:3], [0.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(tw_r[3:], [0.0, 0.0, math.radians(30.0)], atol=1e-8)


def test_rate_limited_dq_twist_and_stage2_velocity_field_hook():
    xc = dq_from_T(_T([0.0, 0.0, 0.0]))
    xd = dq_from_T(_T([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
    v = rate_limited_dq_twist(xc, xd, max_lin=0.20, max_ang=1.5, period_s=0.05)
    # Uniform geodesic scaling: linear (1.0/0.05 = 20) hits max_lin=0.20 first (scale=0.01),
    # synchronizing angular velocity to 1.0/0.05 * 0.01 = 0.20 rad/s (<= max_ang=1.5).
    assert math.isclose(float(np.linalg.norm(v[:3])), 0.20, rel_tol=1e-6)
    assert math.isclose(float(np.linalg.norm(v[3:])), 0.20, rel_tol=1e-6)

    # Stage 2 custom velocity field (e.g. DQ-LPV-DS) is respected and rate-limited identically
    v_ds = rate_limited_dq_twist(
        xc,
        xd,
        max_lin=0.10,
        max_ang=1.0,
        period_s=0.05,
        velocity_field_fn=lambda _c, _d: np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0]),
    )
    assert np.allclose(v_ds, [0.0, 0.10, 0.0, 0.0, 0.0, 0.0], atol=1e-9)


def test_viability_bounds_shrink_near_joint_limits():
    q_near_hi = UR12E_Q_MAX.copy()
    q_near_hi[2] -= 0.002
    v_lo, v_hi = viability_velocity_bounds(q_near_hi, dt=0.05, clamp_rad=0.10)
    assert v_hi[2] < 0.25
    assert v_lo[2] < -1.0

    q_near_lo = UR12E_Q_MIN.copy()
    q_near_lo[0] += 0.002
    v_lo2, _v_hi2 = viability_velocity_bounds(q_near_lo, dt=0.05, clamp_rad=0.10)
    assert v_lo2[0] > -0.25


def test_cbf_qp_deflects_tangentially_around_obstacle():
    # Identity Jacobian: q_dot == v_ee. Command motion into wall (-z) + sideways (+x) at h = 0.001 m.
    J = np.eye(6, dtype=np.float64)
    q = np.zeros(6, dtype=np.float64)
    v_des = np.array([0.10, 0.0, -0.20, 0.0, 0.0, 0.0], dtype=np.float64)
    # Wall normal is +z: grad_q = [0, 0, 1, 0, 0, 0], h = 0.001, gamma = 4.0 -> v_z >= -0.004
    cbf = CBFConstraint(
        name="table_plane",
        h=0.001,
        grad_q=np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        gamma=4.0,
    )
    res = solve_dq_cbf_qp(J, v_des, q, dt=0.05, clamp_rad=0.15, cbfs=[cbf])
    assert res.qp_ok
    assert res.active_cbfs == ("table_plane",)
    assert res.slack < 1e-4
    q_dot = res.dq / 0.05
    # Normal velocity strictly obeys CBF (-0.004 m/s), while tangential +x velocity stays ~0.10 m/s!
    assert q_dot[2] >= -4.0 * 0.001 - 1e-4
    assert q_dot[0] > 0.08


def test_build_fixture_and_table_cbfs_lazy_activation():
    q = np.zeros(6, dtype=np.float64)
    assert build_fixture_and_table_cbfs(q, lambda _q: 0.10, activation_dist_m=0.045) == []
    cbfs = build_fixture_and_table_cbfs(q, lambda q_e: 0.015 + float(q_e[2]), activation_dist_m=0.045)
    assert len(cbfs) == 1
    assert math.isclose(cbfs[0].h, 0.013, abs_tol=1e-9)
    assert math.isclose(float(cbfs[0].grad_q[2]), 1.0, abs_tol=1e-4)
