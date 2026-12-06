"""Closed-form UR12e kinematics: FK equals the engine-verified tcp_pose, IK round-trips."""

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.kinematics import quat_xyzw_to_mat, tcp_pose


def test_fk_matches_engine_verified_tcp_pose():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        p, quat = tcp_pose(q)
        T = ur_ik.fk_tcp(q)
        np.testing.assert_allclose(T[:3, 3], p, atol=1e-10)
        np.testing.assert_allclose(T[:3, :3], quat_xyzw_to_mat(quat), atol=1e-10)


def test_ik_recovers_every_configuration():
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(-np.pi, np.pi, 6)
        sols = ur_ik.ik_tcp_all(ur_ik.fk_tcp(q))
        assert any(np.abs(ur_ik._wrap(s - q)).max() < 1e-6 for s in sols)
        for s in sols:
            np.testing.assert_allclose(ur_ik.fk_tcp(s), ur_ik.fk_tcp(q), atol=1e-7)


def test_jacobian_matches_finite_differences():
    q = np.array([0.3, -1.2, -1.9, -1.0, 1.4, 0.2])
    J = ur_ik.jacobian_tcp(q)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        num = ur_ik._pose_err(ur_ik.fk_tcp(q), ur_ik.fk_tcp(q + dq)) / eps
        np.testing.assert_allclose(J[:, i], num, atol=1e-5)
