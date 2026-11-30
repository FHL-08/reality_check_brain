"""Lyapunov-certified SE(3) LPV-DS (Figueroa & Billard 2018; SymSkill Sec. V-D), learned from data.

Position:     v(x) = sum_k g_k(x) A_k (x - x*)
Orientation:  w(x, R) = sum_k g_k(x) B_k e,   e = log(R R*^T)   (spatial frame)

g_k: posterior of a Gaussian mixture on demonstrated positions (size chosen by BIC).
x*, R*: mean of the demonstrated end poses.
P: Lyapunov matrix of V(x) = (x - x*)^T P (x - x*), estimated from the demonstrations by the
   P-QLF program (minimise the squared violations of dV/dt < 0 along the data, P > 0, tr P = 3).
A_k: least squares on demonstrated velocities subject to A_k^T P + P A_k <= -eps I (SDP).
B_k: least squares on demonstrated angular velocities subject to B_k + B_k^T <= -eps I.

The certificate (max eigenvalues of the symmetric parts) is computed and stored; a skill without
a certificate is never returned. There is no transit envelope, clearance override or speed
shaping here: clearance comes from what the demonstrations did, speed limits belong to the
controller. Numerical constants: EPS (strictness of the matrix inequalities), MAX_FIT_POINTS
(subsample size for the convex programs).
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from brain.symskill.invention import chordal_mean, exp_so3, log_so3

EPS = 1e-3  # strict negative-definiteness margin of the Lyapunov inequalities
CONVERGED_POS = 0.002  # m: servo tracking resolution, lower bound of a skill's convergence radius
CONVERGED_ANG = 0.02  # rad
ROLLOUT_DEMOS = 10  # demonstrations rolled out to learn the time scale
CHI2_3 = 11.344866730144373  # 99% quantile of chi-square with 3 dof
MAX_FIT_POINTS = 1500
BIC_MAX_K = 6


def _bic_gmm(X: np.ndarray):
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415

    best, best_bic = None, np.inf
    for k in range(1, min(BIC_MAX_K, max(1, len(X) // 10)) + 1):
        g = GaussianMixture(k, covariance_type="full", reg_covar=1e-6, n_init=2, random_state=0).fit(X)
        b = g.bic(X)
        if b < best_bic:
            best, best_bic = g, b
    return best


def _posterior(x: np.ndarray, w, mu, cov_inv, logdet) -> np.ndarray:
    X = np.atleast_2d(x)
    lp = np.empty((len(X), len(w)))
    for k in range(len(w)):
        d = X - mu[k]
        lp[:, k] = np.log(w[k]) - 0.5 * (np.einsum("ij,jk,ik->i", d, cov_inv[k], d) + logdet[k])
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(axis=1, keepdims=True)
    return p


def _solve(prob: cp.Problem):
    for solver in ("CLARABEL", "SCS"):
        if solver in cp.installed_solvers():
            try:
                prob.solve(solver=solver)
            except cp.error.SolverError:
                continue
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return solver
    raise RuntimeError(f"convex program failed: {prob.status}")


def certify(ds) -> dict:
    """Recompute the Lyapunov certificate of a skill from its matrices (never trusts the stored
    one): max eigenvalue of sym(A_k^T P + P A_k) and of sym(B_k), min eigenvalue of P."""
    pos = max(np.linalg.eigvalsh(0.5 * (a.T @ ds.P + ds.P @ a)).max() for a in ds.A)
    rot = max(np.linalg.eigvalsh(0.5 * (b + b.T)).max() for b in ds.B)
    pmin = np.linalg.eigvalsh(ds.P).min()
    return {"ok": bool(pos < 0 and rot < 0 and pmin > 0), "pos_max_eig": float(pos), "rot_max_eig": float(rot),
            "P_min_eig": float(pmin)}


def _discrete_lmi(A, P, h):
    """Discrete-time Lyapunov condition at the execution period h, (I+hA)^T P (I+hA) < P, as an
    LMI by Schur complement: [[P, (I+hA)^T P], [P (I+hA), P]] > 0 -- the skill stays contractive
    when its velocity is applied for one control period."""
    M = np.eye(3) + h * A
    blk = cp.bmat([[P, M.T @ P], [P @ M, P]])
    return 0.5 * (blk + blk.T) >> EPS * np.eye(6)


def discrete_contractive(ds, s: float, h: float) -> bool:
    """(I + s h A_k)^T P (I + s h A_k) < P and the same for B_k with identity: the skill, sped up
    by s, stays contractive at the execution period h."""
    for A, P in [(a, ds.P) for a in ds.A] + ([(b, np.eye(3)) for b in ds.B] if ds.orientation else []):
        M = np.eye(3) + s * h * A
        if np.linalg.eigvalsh(M.T @ P @ M - P).max() >= 0:
            return False
    return True


def estimate_P(dX: np.ndarray, V: np.ndarray) -> np.ndarray:
    """P-QLF: the quadratic Lyapunov function most consistent with the demonstrations."""
    n = np.linalg.norm(dX, axis=1) * np.linalg.norm(V, axis=1)
    keep = n > 1e-12
    dX, V, n = dX[keep], V[keep], n[keep]
    P = cp.Variable((3, 3), PSD=True)
    viol = cp.pos(cp.sum(cp.multiply(dX @ P, V), axis=1) / n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(viol)), [P >> EPS * np.eye(3), cp.trace(P) == 3])
    _solve(prob)
    P = 0.5 * (P.value + P.value.T)
    return P


@dataclass
class SE3LPVDS:
    x_att: np.ndarray
    R_att: np.ndarray
    w: np.ndarray
    mu: np.ndarray
    cov: np.ndarray
    A: np.ndarray  # (K,3,3)
    B: np.ndarray  # (K,3,3)
    P: np.ndarray
    certificate: dict
    end_spread: dict  # std of demonstrated end poses: position (m), angle (rad)
    n_demos: int
    fit_rmse: dict
    time_scale: float = 1.0  # learned: demonstrated duration / DS duration from the same starts
    end_cov: tuple = ()  # (3x3 position, 3x3 rotation-vector) covariance of the demonstrated end poses
    orientation: bool = True  # False: position-only skill (orientation held by the controller)

    def __post_init__(self):
        self._cinv = np.array([np.linalg.inv(c) for c in self.cov])
        self._logdet = np.array([np.linalg.slogdet(c)[1] for c in self.cov])

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__post_init__()

    def gating(self, x) -> np.ndarray:
        return _posterior(np.asarray(x, dtype=np.float64), self.w, self.mu, self._cinv, self._logdet)[0]

    def velocity(self, x: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(linear velocity, spatial angular velocity) in the skill's reference frame."""
        g = self.gating(x)
        dx = np.asarray(x) - self.x_att
        v = np.einsum("k,kij,j->i", g, self.A, dx)
        if not self.orientation:
            return v, np.zeros(3)
        e = log_so3(R @ self.R_att.T)
        om = np.einsum("k,kij,j->i", g, self.B, e)
        return v, om

    def at_attractor(self, x, R) -> bool:
        """At the attractor within the servo resolution."""
        if float(np.linalg.norm(np.asarray(x) - self.x_att)) >= CONVERGED_POS:
            return False
        return not self.orientation or float(np.linalg.norm(log_so3(R @ self.R_att.T))) < CONVERGED_ANG

    def converged(self, x, R) -> bool:
        """Inside the demonstrated end-pose distribution: squared Mahalanobis distance of position
        and rotation error within the 99% chi-square quantile, under the end-pose covariance plus
        the servo resolution (anisotropic: grasps spread along a shank but not across it)."""
        Sp = self.end_cov[0] + CONVERGED_POS ** 2 * np.eye(3)
        Sr = self.end_cov[1] + CONVERGED_ANG ** 2 * np.eye(3)
        dp = np.asarray(x) - self.x_att
        if float(dp @ np.linalg.solve(Sp, dp)) >= CHI2_3:
            return False
        if not self.orientation:
            return True
        dr = log_so3(R @ self.R_att.T)
        return float(dr @ np.linalg.solve(Sr, dr)) < CHI2_3

    def lyapunov(self, x) -> float:
        d = np.asarray(x) - self.x_att
        return float(d @ self.P @ d)

    def scaled_velocity(self, x, R):
        v, w = self.velocity(x, R)
        return self.time_scale * v, self.time_scale * w

    def rollout(self, x0, R0, dt, steps) -> list[tuple[np.ndarray, np.ndarray]]:
        x, R = np.array(x0, dtype=np.float64), np.array(R0, dtype=np.float64)
        out = [(x.copy(), R.copy())]
        for _ in range(steps):
            v, om = self.velocity(x, R)
            x = x + v * dt
            R = exp_so3(om * dt) @ R
            out.append((x.copy(), R.copy()))
        return out

    @staticmethod
    def fit(trajs: list[np.ndarray], dt: float, orientation: bool = True) -> "SE3LPVDS":
        """trajs: list of (T, 4, 4) poses of the controlled frame in the reference frame.
        orientation=False fits a position-only skill (the controller holds orientation)."""
        trajs = [np.asarray(t) for t in trajs if len(t) >= 3]
        if not trajs:
            raise ValueError("no trajectories")
        ends = np.array([t[-1][:3, 3] for t in trajs])
        x_att = ends.mean(axis=0)
        R_att = chordal_mean([t[-1][:3, :3] for t in trajs])
        Xs, Vs, Es, Ws = [], [], [], []
        for t in trajs:
            p = t[:, :3, 3]
            v = np.gradient(p, dt, axis=0)
            om = np.array([log_so3(t[i + 1][:3, :3] @ t[i][:3, :3].T) / dt for i in range(len(t) - 1)]
                          + [np.zeros(3)])
            e = np.array([log_so3(Ri[:3, :3] @ R_att.T) for Ri in t])
            Xs.append(p)
            Vs.append(v)
            Es.append(e)
            Ws.append(om)
        X, V, E, W = (np.concatenate(a) for a in (Xs, Vs, Es, Ws))
        # moving samples only: speed above the robust noise floor of the data itself
        sp = np.linalg.norm(V, axis=1) + np.linalg.norm(W, axis=1) * 0.05
        med = np.median(sp)
        floor = 3.0 * 1.4826 * np.median(np.abs(sp[sp <= med] - np.median(sp[sp <= med])))
        mov = sp > floor
        X, V, E, W = X[mov], V[mov], E[mov], W[mov]
        if len(X) > MAX_FIT_POINTS:
            idx = np.linspace(0, len(X) - 1, MAX_FIT_POINTS).astype(int)
            X, V, E, W = X[idx], V[idx], E[idx], W[idx]
        gmm = _bic_gmm(X)
        w, mu, cov = gmm.weights_, gmm.means_, gmm.covariances_
        cinv = np.array([np.linalg.inv(c) for c in cov])
        logdet = np.array([np.linalg.slogdet(c)[1] for c in cov])
        G = _posterior(X, w, mu, cinv, logdet)
        dX = X - x_att
        P = estimate_P(dX, V)
        K = len(w)
        A = [cp.Variable((3, 3)) for _ in range(K)]
        pred = sum(cp.multiply(G[:, [k]], dX @ A[k].T) for k in range(K))
        cons = [A[k].T @ P + P @ A[k] << -EPS * np.eye(3) for k in range(K)]
        cons += [_discrete_lmi(A[k], P, dt) for k in range(K)]
        _solve(cp.Problem(cp.Minimize(cp.sum_squares(pred - V) / len(X)), cons))
        A = np.array([a.value for a in A])
        Bv = [cp.Variable((3, 3)) for _ in range(K)]
        predw = sum(cp.multiply(G[:, [k]], E @ Bv[k].T) for k in range(K))
        consw = [Bv[k] + Bv[k].T << -EPS * np.eye(3) for k in range(K)]
        consw += [_discrete_lmi(Bv[k], np.eye(3), dt) for k in range(K)]
        _solve(cp.Problem(cp.Minimize(cp.sum_squares(predw - W) / len(X)), consw))
        B = np.array([b.value for b in Bv])
        cert = {
            "pos_max_eig": float(max(np.linalg.eigvalsh(0.5 * (a.T @ P + P @ a)).max() for a in A)),
            "rot_max_eig": float(max(np.linalg.eigvalsh(0.5 * (b + b.T)).max() for b in B)),
            "P_min_eig": float(np.linalg.eigvalsh(P).min()),
        }
        if not (cert["pos_max_eig"] < 0 and cert["rot_max_eig"] < 0 and cert["P_min_eig"] > 0):
            raise RuntimeError(f"LPV-DS not certified: {cert}")
        Vh = np.einsum("nk,kij,nj->ni", G, A, dX)
        Wh = np.einsum("nk,kij,nj->ni", G, B, E)
        ang_end = [np.linalg.norm(log_so3(t[-1][:3, :3] @ R_att.T)) for t in trajs]
        ds = SE3LPVDS(
            x_att=x_att, R_att=R_att, w=w, mu=mu, cov=cov, A=A, B=B, P=P, certificate=cert,
            end_spread={"pos": float(np.sqrt(np.mean(np.sum((ends - x_att) ** 2, axis=1)))),
                        "ang": float(np.sqrt(np.mean(np.square(ang_end))))},
            n_demos=len(trajs),
            fit_rmse={"lin": float(np.sqrt(np.mean(np.sum((Vh - V) ** 2, axis=1)))),
                      "ang": float(np.sqrt(np.mean(np.sum((Wh - W) ** 2, axis=1))))},
        )
        ds.orientation = orientation
        ev = np.array([log_so3(t[-1][:3, :3] @ R_att.T) for t in trajs])
        ds.end_cov = (np.cov((ends - x_att).T, bias=True), np.cov(ev.T, bias=True))
        ds.time_scale = ds._learn_time_scale(trajs, dt)
        return ds

    def _learn_time_scale(self, trajs, dt) -> float:
        """Uniform time scaling s (v -> s v keeps the flow and its Lyapunov certificate) matching
        the demonstrated durations: median over demos of (DS time to converge from the demo's
        start) / (demo duration), capped by the largest s that keeps the skill contractive at the
        execution period (discrete Lyapunov condition, bisection)."""
        idx = np.linspace(0, len(trajs) - 1, min(ROLLOUT_DEMOS, len(trajs))).astype(int)
        ratios = []
        for i in idx:
            t = trajs[i]
            x, R = t[0][:3, 3].copy(), t[0][:3, :3].copy()
            limit = 20 * len(t)
            k = 0
            while k < limit and not self.converged(x, R):
                v, w = self.velocity(x, R)
                x = x + v * dt
                R = exp_so3(w * dt) @ R
                k += 1
            ratios.append(k / max(len(t) - 1, 1))
        want = max(float(np.median(ratios)), 1.0)
        if discrete_contractive(self, want, dt):
            return want
        lo, hi = 1.0, want
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if discrete_contractive(self, mid, dt) else (lo, mid)
        return lo
