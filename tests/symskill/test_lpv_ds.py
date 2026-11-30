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
        out.append((np.linspace(0.0, 4.0, 80), np.array(T)))  # timestamps (s), any sampling works
    return out


def test_fit_is_certified_and_converges_from_demo_starts():
    demos = _demos()
    ds = SE3LPVDS.fit(demos)
    assert certify(ds)["ok"]
    for _t, d in demos[:3]:
        x, R = ds.flow(d[0][:3, 3], d[0][:3, :3], 200.0)  # exact continuous-time flow, no step size
        assert np.linalg.norm(x - ds.x_att) < 1e-3
        assert np.linalg.norm(log_so3(R @ ds.R_att.T)) < 1e-2
    assert ds.time_scale >= 1.0


def test_fit_is_rate_independent():
    """The same motions sampled at 20 Hz and at 5 Hz give the same attractor and flows tracing the
    same path from the same start (within 1 cm over a ~30 cm motion)."""
    fast = _demos()
    keep = np.r_[0:80:4, 79]  # every 4th sample and the end
    slow = [(t[keep], T[keep]) for t, T in fast]
    ds_a, ds_b = SE3LPVDS.fit(fast), SE3LPVDS.fit(slow)
    np.testing.assert_allclose(ds_a.x_att, ds_b.x_att, atol=1e-9)

    def path(ds, x, R):
        pts = [x]
        for _ in range(200):
            x, R = ds.flow(x, R, 0.05)
            pts.append(x)
        return np.array(pts)

    T0 = fast[0][1][0]
    pa, pb = path(ds_a, T0[:3, 3], T0[:3, :3]), path(ds_b, T0[:3, 3], T0[:3, :3])
    d = max(np.min(np.linalg.norm(pb - p, axis=1)) for p in pa)
    assert d < 0.01, d


def test_injected_defect_breaks_certificate():
    """Injected defect: one component's matrix made expansive. The certificate must catch it."""
    ds = SE3LPVDS.fit(_demos())
    ds.A[0] = -ds.A[0] + np.eye(3)
    assert not certify(ds)["ok"]
