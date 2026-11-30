"""Certified SE(3) LPV-DS: fit, convergence, and an injected-defect check on the certificate."""
import numpy as np
import pytest

from brain.symskill.invention import exp_so3, log_so3
from brain.symskill.lpv_ds import SE3LPVDS, certify


def _demos(n=8, seed=0):
    """Curved approach trajectories (up-over-down) to the origin with a 1 rad rotation."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        start = np.array([0.3, 0.0, 0.05]) + rng.normal(0, 0.02, 3)
        w0 = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.05, 3)
        T = []
        for s in np.linspace(0, 1, 80):
            p = (1 - s) * start + np.array([0.0, 0.0, 0.15 * np.sin(np.pi * s)])
            M = np.eye(4)
            M[:3, :3] = exp_so3((1 - s) * w0)
            M[:3, 3] = p
            T.append(M)
        out.append(np.array(T))
    return out


def test_fit_is_certified_and_converges_from_demo_starts():
    demos = _demos()
    ds = SE3LPVDS.fit(demos, dt=0.05)
    assert certify(ds)["ok"]
    for d in demos[:3]:
        x, R = d[0][:3, 3].copy(), d[0][:3, :3].copy()
        for _ in range(4000):
            v, w = ds.scaled_velocity(x, R)
            x, R = x + v * 0.05, exp_so3(w * 0.05) @ R
        assert np.linalg.norm(x - ds.x_att) < 1e-3
        assert np.linalg.norm(log_so3(R @ ds.R_att.T)) < 1e-2
    assert 1.0 <= ds.time_scale <= 1.0 / (0.05 * max(np.abs(np.linalg.eigvals(a)).max() for a in ds.A)) + 1e-9


def test_injected_defect_breaks_certificate():
    """Injected defect: one component's matrix made expansive. The certificate must catch it."""
    ds = SE3LPVDS.fit(_demos(), dt=0.05)
    ds.A[0] = -ds.A[0] + np.eye(3)
    assert not certify(ds)["ok"]
