"""Upgraded SE(3) LPV-DS + Quaternion-DS with Open-Source Lyapunov SDP (CVXPY + CLARABEL/SCS).

Implements:
- Globally asymptotically stable Linear Parameter-Varying Dynamical Systems (LPV-DS) in R^3:
      v(x) = sum_{k=1}^K gamma_k(x) * A_k @ (x - x*)
  with mixing weights gamma_k(x) from a fitted Gaussian Mixture Model (GMM) and system matrices
  A_k learned via a convex Semi-Definite Program (SDP) enforcing the strict Lyapunov stability
  conditions:
      A_k^T P + P A_k <= -eps * I   (and with P = I default, A_k + A_k^T <= -eps * I < 0)
  solved 100% with open-source CVXPY + CLARABEL (fallback SCS) — NO MOSEK license needed.
- Globally convergent Quaternion-DS on SO(3) in tangent space so(3):
      e = log(R(q) @ R(q*)^T)
      omega(q) = sum_{k=1}^K gamma_k^o(e) * A_{o,k} @ e
  with its own Lyapunov-certified SDP matrices A_{o,k}.
- Continuous gripper aperture profile g_target in [0, 1] (0=open 140mm, 1=closed) with smooth
  distance-to-attractor shaping so the Robotiq 2F-140 grasps tiny M6 nuts cleanly without
  knocking adjacent poker chips.
- Optional Khansari-Zadeh & Billard (2012) local ellipsoid obstacle modulation M(O) f(x).
- Online attractor transform f' = T_sample f for SymSkill failure-recovery resampling while
  preserving exact global Lyapunov stability around the resampled attractor.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SE(3) / SO(3) math helpers (quaternion convention: xyzw matching PyBullet)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q = q / n
    # Canonicalize hemisphere if near identity-like tie, keeping continuity handled by callers
    return q


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = quat_normalize(q1)
    x2, y2, z2, w2 = quat_normalize(q2)
    return quat_normalize(np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quat_normalize(q)).as_matrix()


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    return quat_normalize(Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat())


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3) returning rotation vector w in R^3 (||w|| <= pi)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    return Rotation.from_matrix(R).as_rotvec()


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) from rotation vector w in R^3."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    return Rotation.from_rotvec(w).as_matrix()


def quat_log_error(q: np.ndarray, q_att: np.ndarray) -> np.ndarray:
    """Tangent-space error e = log(R(q) @ R(q_att)^T) in R^3.

    When integrated with spatial angular velocity omega via
        R(t+dt) = exp([omega * dt]_x) @ R(t),
    choosing omega = A @ e with A + A^T < 0 drives R(t) -> R(q_att) exponentially.
    """
    R = quat_to_rotmat(q)
    R_att = quat_to_rotmat(q_att)
    return so3_log(R @ R_att.T)


def frechet_mean_rotations(rotmats: Sequence[np.ndarray], max_iter: int = 30, tol: float = 1e-7) -> np.ndarray:
    """Compute the Karcher/Frechet mean on SO(3) for a non-empty list of 3x3 rotation matrices."""
    mats = [np.asarray(R, dtype=np.float64).reshape(3, 3) for R in rotmats]
    if not mats:
        return np.eye(3, dtype=np.float64)
    if len(mats) == 1:
        return mats[0].copy()
    R_mean = mats[0].copy()
    for _ in range(max_iter):
        tangent_sum = np.zeros(3, dtype=np.float64)
        for R in mats:
            tangent_sum += so3_log(R_mean.T @ R)
        delta = tangent_sum / len(mats)
        R_mean = R_mean @ so3_exp(delta)
        if np.linalg.norm(delta) < tol:
            break
    # Re-orthogonalize via SVD
    u, _, vt = np.linalg.svd(R_mean)
    R_mean = u @ vt
    if np.linalg.det(R_mean) < 0:
        u[:, -1] *= -1
        R_mean = u @ vt
    return R_mean


def compose_pose(pos_a: np.ndarray, quat_a: np.ndarray, pos_b: np.ndarray, quat_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose two SE(3) transforms T_a @ T_b."""
    R_a = quat_to_rotmat(quat_a)
    pos = np.asarray(pos_a, dtype=np.float64).reshape(3) + R_a @ np.asarray(pos_b, dtype=np.float64).reshape(3)
    quat = quat_multiply(quat_a, quat_b)
    return pos, quat


def invert_pose(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert SE(3) transform T -> T^{-1}."""
    R = quat_to_rotmat(quat)
    pos_inv = -(R.T @ np.asarray(pos, dtype=np.float64).reshape(3))
    return pos_inv, quat_conjugate(quat)


def relative_pose(
    ref_pos: np.ndarray,
    ref_quat: np.ndarray,
    child_pos: np.ndarray,
    child_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute child pose expressed in ref frame: ^{ref}T_{child} = T_ref^{-1} @ T_child."""
    inv_p, inv_q = invert_pose(ref_pos, ref_quat)
    return compose_pose(inv_p, inv_q, child_pos, child_quat)


def _extract_pose_arrays(pose: Any) -> tuple[np.ndarray, np.ndarray]:
    """Accept either (pos, quat_xyzw) tuple or a PoseSE3-like object with .pos / .quat_xyzw."""
    if isinstance(pose, tuple) and len(pose) == 2:
        return np.asarray(pose[0], dtype=np.float64).reshape(3), quat_normalize(pose[1])
    if hasattr(pose, "pos") and hasattr(pose, "quat_xyzw"):
        return np.asarray(pose.pos, dtype=np.float64).reshape(3), quat_normalize(pose.quat_xyzw)
    raise TypeError(f"Unsupported pose type: {type(pose)}")


# ---------------------------------------------------------------------------
# Open-Source Lyapunov SDP Solver (CVXPY + CLARABEL / SCS)
# ---------------------------------------------------------------------------

def _solve_lyapunov_lpv_sdp(
    xi_delta: np.ndarray,
    xi_dot: np.ndarray,
    gamma: np.ndarray,
    P: np.ndarray,
    eps_stability: float = 0.25,
    max_eig_mag: float = 12.0,
    reg_weight: float = 1e-2,
    default_gain: float = 2.0,
) -> tuple[list[np.ndarray], str, float]:
    """Solve the convex Lyapunov-constrained SDP for LPV-DS matrices A_1..A_K.

    Minimizes:
        (1/M) sum_i || xi_dot_i - sum_k gamma_{ik} A_k xi_delta_i ||_2^2
        + reg_weight * sum_k || A_k + default_gain * I ||_F^2
    Subject to:
        A_k^T P + P A_k <= -eps_stability * I
        -max_eig_mag * I <= A_k^T P + P A_k     (prevents unbounded gains on sparse clusters)

    Uses open-source CLARABEL first, falling back to SCS.
    Returns (A_list, solver_name, fit_mse).
    """
    M, dim = xi_delta.shape
    K = gamma.shape[1]
    assert xi_dot.shape == (M, dim)
    assert P.shape == (dim, dim)

    # Subsample if trajectory data is very large to keep SDP solve < 100ms
    if M > 600:
        idx = np.linspace(0, M - 1, 600, dtype=int)
        xi_delta = xi_delta[idx]
        xi_dot = xi_dot[idx]
        gamma = gamma[idx]
        M = xi_delta.shape[0]

    # Build linear design matrix Phi of shape (M * dim, K * dim * dim)
    # For sample i, pred_i = sum_k gamma[i, k] * A_k @ xi_delta[i]
    # Note: vectorizing A_k as cvxpy Variables keeps CVXPY canonicalization super fast for small K, dim=3.
    A_vars = [cp.Variable((dim, dim), name=f"A_{k}") for k in range(K)]

    # Build vectorized predicted velocities: pred is (M, dim)
    # pred = sum_k (gamma[:, k:k+1] * (xi_delta @ A_k.T))
    pred_terms = []
    for k in range(K):
        weighted_xi = xi_delta * gamma[:, k : k + 1]  # (M, dim)
        pred_terms.append(weighted_xi @ A_vars[k].T)
    pred_vel = sum(pred_terms)

    I_d = np.eye(dim, dtype=np.float64)
    data_loss = cp.sum_squares(pred_vel - xi_dot) / max(M, 1)
    reg_loss = reg_weight * sum(cp.sum_squares(A_vars[k] + default_gain * I_d) for k in range(K))
    objective = cp.Minimize(data_loss + reg_loss)

    constraints = []
    for k in range(K):
        sym_k = A_vars[k].T @ P + P @ A_vars[k]
        constraints.append(sym_k << -eps_stability * I_d)
        constraints.append(sym_k >> -max_eig_mag * I_d)

    prob = cp.Problem(objective, constraints)

    solver_used = ""
    for solver_name, kwargs in [
        ("CLARABEL", {"tol_gap_abs": 1e-7, "tol_gap_rel": 1e-7, "tol_feas": 1e-7, "max_iter": 300}),
        ("SCS", {"eps": 1e-6, "max_iters": 4000}),
    ]:
        if solver_name not in cp.installed_solvers():
            continue
        try:
            prob.solve(solver=solver_name, verbose=False, **kwargs)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and all(a.value is not None for a in A_vars):
                solver_used = solver_name
                break
        except Exception as exc:
            logger.warning("CVXPY solver %s failed: %s", solver_name, exc)

    if not solver_used:
        raise RuntimeError(f"Lyapunov SDP failed with all open-source solvers (installed={cp.installed_solvers()})")

    A_list = [np.asarray(a.value, dtype=np.float64) for a in A_vars]

    # Strict post-solve Lyapunov certification (and tiny eigenvalue projection safety net for SCS inaccuracy)
    for k, A_k in enumerate(A_list):
        sym = 0.5 * (A_k.T @ P + P @ A_k)
        eigvals = np.linalg.eigvalsh(sym)
        if np.max(eigvals) >= -1e-4:
            # Project symmetric part strictly below -0.5 * eps_stability while preserving skew part
            shift = float(np.max(eigvals)) + 0.5 * eps_stability
            A_list[k] = A_k - 0.5 * shift * np.linalg.solve(P, I_d)

    # Compute final training MSE
    pred_np = np.zeros_like(xi_dot)
    for k in range(K):
        pred_np += (xi_delta * gamma[:, k : k + 1]) @ A_list[k].T
    fit_mse = float(np.mean(np.sum((pred_np - xi_dot) ** 2, axis=1)))
    return A_list, solver_used, fit_mse


# ---------------------------------------------------------------------------
# GMM Mixing Helper
# ---------------------------------------------------------------------------

def _fit_gmm_parameters(
    data: np.ndarray,
    n_components: int | None = None,
    max_components: int = 5,
    reg_covar: float = 1e-4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a Gaussian Mixture Model and return (weights, means, covariances)."""
    M, dim = data.shape
    if M < 6:
        w = np.array([1.0], dtype=np.float64)
        mu = np.mean(data, axis=0, keepdims=True)
        cov = np.cov(data.T) if M > 1 else np.eye(dim) * 1e-2
        cov = np.atleast_2d(cov) + reg_covar * np.eye(dim)
        return w, mu, cov[None, :, :]

    if n_components is not None:
        k_best = max(1, min(int(n_components), max(1, M // 4)))
        gmm = GaussianMixture(
            n_components=k_best,
            covariance_type="full",
            reg_covar=reg_covar,
            n_init=3,
            random_state=random_state,
        )
        gmm.fit(data)
    else:
        k_cap = max(1, min(max_components, M // 8))
        best_bic = np.inf
        gmm = None
        for k in range(1, k_cap + 1):
            cand = GaussianMixture(
                n_components=k,
                covariance_type="full",
                reg_covar=reg_covar,
                n_init=2,
                random_state=random_state,
            )
            cand.fit(data)
            bic = cand.bic(data)
            if bic < best_bic:
                best_bic = bic
                gmm = cand
        assert gmm is not None

    weights = np.asarray(gmm.weights_, dtype=np.float64)
    means = np.asarray(gmm.means_, dtype=np.float64)
    covs = np.asarray(gmm.covariances_, dtype=np.float64)
    # Ensure strict SPD covariances
    for k in range(len(weights)):
        covs[k] = 0.5 * (covs[k] + covs[k].T) + reg_covar * np.eye(dim)
    return weights, means, covs


def _gmm_responsibilities(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    prec_chols: list[np.ndarray] | None = None,
    log_dets: np.ndarray | None = None,
) -> np.ndarray:
    """Compute GMM posterior mixing weights gamma_k(x) with log-sum-exp stability.

    Accepts x of shape (dim,) or (M, dim). Returns (K,) or (M, K).
    """
    single = x.ndim == 1
    X = x[None, :] if single else x
    M, dim = X.shape
    K = len(weights)
    if K == 1:
        res = np.ones((M, 1), dtype=np.float64)
        return res[0] if single else res

    log_prob = np.empty((M, K), dtype=np.float64)
    for k in range(K):
        diff = X - means[k]
        if prec_chols is not None and log_dets is not None:
            y = diff @ prec_chols[k].T  # prec_chol is L^{-1} so ||L^{-1} diff||^2 = diff^T Sigma^{-1} diff
            maha = np.sum(y * y, axis=1)
            ld = float(log_dets[k])
        else:
            L = np.linalg.cholesky(covs[k])
            sol = np.linalg.solve(L, diff.T)
            maha = np.sum(sol * sol, axis=0)
            ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_prob[:, k] = np.log(max(float(weights[k]), 1e-12)) - 0.5 * (maha + ld + dim * np.log(2.0 * np.pi))

    max_lp = np.max(log_prob, axis=1, keepdims=True)
    exp_lp = np.exp(log_prob - max_lp)
    gamma = exp_lp / np.sum(exp_lp, axis=1, keepdims=True)
    return gamma[0] if single else gamma


def _precompute_gmm_cache(covs: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    prec_chols: list[np.ndarray] = []
    log_dets = np.empty(len(covs), dtype=np.float64)
    for k in range(len(covs)):
        L = np.linalg.cholesky(covs[k])
        prec_chols.append(np.linalg.inv(L))
        log_dets[k] = 2.0 * float(np.sum(np.log(np.diag(L))))
    return prec_chols, log_dets


# ---------------------------------------------------------------------------
# Position LPV-DS (R^3) and Quaternion LPV-DS (SO(3))
# ---------------------------------------------------------------------------

@dataclass
class PositionLPVDS:
    """Globally asymptotically stable 3D LPV-DS: v(x) = sum_k gamma_k(x) A_k (x - x*)."""

    attractor: np.ndarray
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    A_list: list[np.ndarray]
    lyapunov_P: np.ndarray
    solver_used: str
    fit_mse: float
    max_speed: float = 0.45
    _prec_chols: list[np.ndarray] = field(default_factory=list, repr=False)
    _log_dets: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)

    def __post_init__(self) -> None:
        self.attractor = np.asarray(self.attractor, dtype=np.float64).reshape(3)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.means = np.asarray(self.means, dtype=np.float64)
        self.covariances = np.asarray(self.covariances, dtype=np.float64)
        self.A_list = [np.asarray(A, dtype=np.float64).reshape(3, 3) for A in self.A_list]
        self.lyapunov_P = np.asarray(self.lyapunov_P, dtype=np.float64).reshape(3, 3)
        self._prec_chols, self._log_dets = _precompute_gmm_cache(self.covariances)

    @property
    def n_components(self) -> int:
        return len(self.A_list)

    def check_lyapunov_stability(self) -> tuple[bool, float]:
        """Verify A_k^T P + P A_k < 0 (and A_k + A_k^T < 0 when P=I) for all k."""
        max_eig = -np.inf
        for A_k in self.A_list:
            sym = 0.5 * (A_k.T @ self.lyapunov_P + self.lyapunov_P @ A_k)
            eig = float(np.max(np.linalg.eigvalsh(sym)))
            max_eig = max(max_eig, eig)
        return (max_eig < 0.0), max_eig

    def evaluate(self, x: np.ndarray, clamp_speed: bool = True) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(3)
        gamma = _gmm_responsibilities(x, self.weights, self.means, self.covariances, self._prec_chols, self._log_dets)
        dx = x - self.attractor
        v = np.zeros(3, dtype=np.float64)
        for k, A_k in enumerate(self.A_list):
            v += float(gamma[k]) * (A_k @ dx)
        if clamp_speed and self.max_speed > 0.0:
            speed = float(np.linalg.norm(v))
            if speed > self.max_speed:
                v = v * (self.max_speed / speed)
        return v

    @classmethod
    def fit(
        cls,
        trajectories: Sequence[np.ndarray],
        dt: float = 1.0 / 30.0,
        n_components: int | None = None,
        max_components: int = 4,
        eps_stability: float = 0.55,
        max_eig_mag: float = 16.0,
        reg_weight: float = 5e-3,
        max_speed: float = 0.90,
        lyapunov_P: np.ndarray | None = None,
    ) -> PositionLPVDS:
        """Fit a globally asymptotically stable PositionLPVDS from relative-frame trajectories.

        trajectories: sequence of (T_i, 3) position arrays in the reference frame.
        """
        valid_trajs = [np.asarray(tr, dtype=np.float64).reshape(-1, 3) for tr in trajectories if len(tr) >= 2]
        if not valid_trajs:
            raise ValueError("PositionLPVDS.fit requires at least one trajectory with >= 2 points.")

        attractor = np.mean([tr[-1] for tr in valid_trajs], axis=0)
        xs_list: list[np.ndarray] = []
        vs_list: list[np.ndarray] = []
        for tr in valid_trajs:
            # Central finite differences for smooth velocity estimation
            vel = np.gradient(tr, dt, axis=0)
            vel[-1] = np.zeros(3, dtype=np.float64)
            xs_list.append(tr)
            vs_list.append(vel)

        X = np.vstack(xs_list)
        V = np.vstack(vs_list)
        dX = X - attractor[None, :]

        # Keep points away from tiny numerical noise at the exact attractor
        mask = np.linalg.norm(dX, axis=1) > 1e-5
        if np.sum(mask) >= 6:
            X_fit, dX_fit, V_fit = X[mask], dX[mask], V[mask]
        else:
            X_fit, dX_fit, V_fit = X, dX, V

        weights, means, covs = _fit_gmm_parameters(
            X_fit,
            n_components=n_components,
            max_components=max_components,
            reg_covar=1e-4,
        )
        gamma = _gmm_responsibilities(X_fit, weights, means, covs)
        P = np.eye(3, dtype=np.float64) if lyapunov_P is None else np.asarray(lyapunov_P, dtype=np.float64).reshape(3, 3)

        A_list, solver_used, fit_mse = _solve_lyapunov_lpv_sdp(
            xi_delta=dX_fit,
            xi_dot=V_fit,
            gamma=gamma,
            P=P,
            eps_stability=eps_stability,
            max_eig_mag=max_eig_mag,
            reg_weight=reg_weight,
            default_gain=2.5,
        )
        return cls(
            attractor=attractor,
            weights=weights,
            means=means,
            covariances=covs,
            A_list=A_list,
            lyapunov_P=P,
            solver_used=solver_used,
            fit_mse=fit_mse,
            max_speed=max_speed,
        )


@dataclass
class QuaternionLPVDS:
    """Globally convergent Quaternion-DS on SO(3) in tangent space so(3).

    e(q) = log(R(q) @ R(q*)^T) in R^3
    omega(q) = sum_k gamma_k(e) * A_k @ e
    """

    attractor_quat: np.ndarray  # xyzw
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    A_list: list[np.ndarray]
    lyapunov_P: np.ndarray
    solver_used: str
    fit_mse: float
    max_ang_speed: float = 2.0
    _prec_chols: list[np.ndarray] = field(default_factory=list, repr=False)
    _log_dets: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)

    def __post_init__(self) -> None:
        self.attractor_quat = quat_normalize(self.attractor_quat)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.means = np.asarray(self.means, dtype=np.float64)
        self.covariances = np.asarray(self.covariances, dtype=np.float64)
        self.A_list = [np.asarray(A, dtype=np.float64).reshape(3, 3) for A in self.A_list]
        self.lyapunov_P = np.asarray(self.lyapunov_P, dtype=np.float64).reshape(3, 3)
        self._prec_chols, self._log_dets = _precompute_gmm_cache(self.covariances)

    def check_lyapunov_stability(self) -> tuple[bool, float]:
        max_eig = -np.inf
        for A_k in self.A_list:
            sym = 0.5 * (A_k.T @ self.lyapunov_P + self.lyapunov_P @ A_k)
            eig = float(np.max(np.linalg.eigvalsh(sym)))
            max_eig = max(max_eig, eig)
        return (max_eig < 0.0), max_eig

    def evaluate(self, q: np.ndarray, clamp_speed: bool = True) -> np.ndarray:
        e = quat_log_error(q, self.attractor_quat)
        gamma = _gmm_responsibilities(e, self.weights, self.means, self.covariances, self._prec_chols, self._log_dets)
        omega = np.zeros(3, dtype=np.float64)
        for k, A_k in enumerate(self.A_list):
            omega += float(gamma[k]) * (A_k @ e)
        if clamp_speed and self.max_ang_speed > 0.0:
            mag = float(np.linalg.norm(omega))
            if mag > self.max_ang_speed:
                omega = omega * (self.max_ang_speed / mag)
        return omega

    @classmethod
    def fit(
        cls,
        quat_trajectories: Sequence[np.ndarray],
        dt: float = 1.0 / 30.0,
        n_components: int | None = None,
        max_components: int = 3,
        eps_stability: float = 0.8,
        max_eig_mag: float = 10.0,
        reg_weight: float = 2e-2,
        max_ang_speed: float = 2.0,
        lyapunov_P: np.ndarray | None = None,
    ) -> QuaternionLPVDS:
        """Fit a globally stable Quaternion-DS from relative-frame quaternion (xyzw) trajectories."""
        valid_trajs = [np.asarray(tr, dtype=np.float64).reshape(-1, 4) for tr in quat_trajectories if len(tr) >= 2]
        if not valid_trajs:
            raise ValueError("QuaternionLPVDS.fit requires at least one trajectory with >= 2 points.")

        end_rotmats = [quat_to_rotmat(tr[-1]) for tr in valid_trajs]
        R_att = frechet_mean_rotations(end_rotmats)
        q_att = rotmat_to_quat(R_att)

        errs_list: list[np.ndarray] = []
        omegas_list: list[np.ndarray] = []
        for tr in valid_trajs:
            T = len(tr)
            R_seq = [quat_to_rotmat(tr[t]) for t in range(T)]
            e_seq = np.array([so3_log(R @ R_att.T) for R in R_seq], dtype=np.float64)
            w_seq = np.zeros((T, 3), dtype=np.float64)
            for t in range(T - 1):
                # Spatial angular velocity: R_{t+1} = exp([w_t dt]_x) R_t -> w_t = log(R_{t+1} R_t^T) / dt
                w_seq[t] = so3_log(R_seq[t + 1] @ R_seq[t].T) / dt
            w_seq[-1] = np.zeros(3, dtype=np.float64)
            errs_list.append(e_seq)
            omegas_list.append(w_seq)

        E = np.vstack(errs_list)
        W = np.vstack(omegas_list)

        mask = np.linalg.norm(E, axis=1) > 1e-4
        if np.sum(mask) >= 6:
            E_fit, W_fit = E[mask], W[mask]
        else:
            # Demonstrations had near-constant orientation: still fit a certified convergent SDP
            P = np.eye(3, dtype=np.float64) if lyapunov_P is None else np.asarray(lyapunov_P, dtype=np.float64).reshape(3, 3)
            # Generate synthetic tangent probe samples around attractor so SDP produces clean certified A_0
            rng = np.random.default_rng(0)
            E_fit = rng.normal(0.0, 0.2, size=(24, 3))
            W_fit = -3.0 * E_fit

        weights, means, covs = _fit_gmm_parameters(
            E_fit,
            n_components=n_components,
            max_components=max_components,
            reg_covar=1e-3,
        )
        gamma = _gmm_responsibilities(E_fit, weights, means, covs)
        P = np.eye(3, dtype=np.float64) if lyapunov_P is None else np.asarray(lyapunov_P, dtype=np.float64).reshape(3, 3)

        A_list, solver_used, fit_mse = _solve_lyapunov_lpv_sdp(
            xi_delta=E_fit,
            xi_dot=W_fit,
            gamma=gamma,
            P=P,
            eps_stability=eps_stability,
            max_eig_mag=max_eig_mag,
            reg_weight=reg_weight,
            default_gain=3.0,
        )
        return cls(
            attractor_quat=q_att,
            weights=weights,
            means=means,
            covariances=covs,
            A_list=A_list,
            lyapunov_P=P,
            solver_used=solver_used,
            fit_mse=fit_mse,
            max_ang_speed=max_ang_speed,
        )


# ---------------------------------------------------------------------------
# Continuous Gripper Aperture Profile (Upgrade over binary SymSkill gripper)
# ---------------------------------------------------------------------------

@dataclass
class GripperProfile:
    """Continuous gripper aperture schedule in [0, 1] (0=fully open 140mm, 1=fully closed).

    Blends smoothly from `g_approach` far from the attractor to `g_target` inside `engage_radius_m`,
    preventing premature closure during approach while closing gently and precisely on tiny
    fasteners (e.g. M6 nuts) without knocking adjacent poker chips.
    """

    g_approach: float = 0.0
    g_target: float = 0.0
    engage_radius_m: float = 0.018
    blend_width_m: float = 0.012
    obj_width_m: float | None = None

    def evaluate(self, dist_to_attractor_m: float) -> float:
        if abs(self.g_target - self.g_approach) < 1e-4:
            return float(np.clip(self.g_target, 0.0, 1.0))
        # Smoothstep transition: 0 when far (> engage_radius + blend_width), 1 when <= engage_radius
        w = max(self.blend_width_m, 1e-4)
        u = float(np.clip((self.engage_radius_m + w - dist_to_attractor_m) / w, 0.0, 1.0))
        alpha = u * u * (3.0 - 2.0 * u)
        g = (1.0 - alpha) * self.g_approach + alpha * self.g_target
        return float(np.clip(g, 0.0, 1.0))

    @staticmethod
    def aperture_for_object(obj_type: str, obj_name: str = "") -> float:
        """Recommended Robotiq 2F-140 normalized closing aperture calibrated to real URDF pad gaps.

        Measured ur12e_2f140_wristcam.urdf pad-center gaps:
          g=0.65 -> 56.4mm, g=0.72 -> 46.9mm, g=0.80 -> 36.0mm,
          g=0.90 -> 22.2mm, g=0.95 -> 15.3mm, g=0.98 -> 11.1mm, g=1.00 -> 8.3mm.
        """
        name_l = obj_name.lower()
        if "m6" in name_l:
            return 0.97
        if "m8" in name_l:
            return 0.94
        if "m10" in name_l:
            return 0.90
        defaults = {
            "nut": 0.95,
            "washer": 0.94,
            "bolt": 0.93,
            "chip": 0.80,
            "card": 0.72,
            "deck": 0.62,
            "fixture": 0.35,
        }
        return defaults.get(obj_type, 0.88)


# ---------------------------------------------------------------------------
# Khansari-Zadeh / Billard (2012) Local Ellipsoid Obstacle Modulation
# ---------------------------------------------------------------------------

def modulate_velocity_ellipsoids(
    ee_pos: np.ndarray,
    nominal_vel: np.ndarray,
    obstacles: Sequence[Any],
    ee_radius_m: float = 0.022,
    reactivity: float = 1.0,
    tail_effect: bool = True,
) -> np.ndarray:
    """Apply Khansari-Zadeh & Billard (2012) local ellipsoid modulation M(O) f(x).

    Each obstacle may be an `Obstacle3D` dataclass (with `.center`, `.radii`, `.quat_xyzw`,
    `.velocity`, `.excluded`) or a dict with those keys.
    Excluded obstacles (e.g. target object being grasped or held) are skipped.
    """
    v_nom = np.asarray(nominal_vel, dtype=np.float64).reshape(3)
    v_norm = float(np.linalg.norm(v_nom))
    if v_norm < 1e-8 or not obstacles:
        return v_nom.copy()

    x = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    active: list[tuple[float, np.ndarray, np.ndarray]] = []  # (Gamma, M_i, v_obs_i)

    for obs in obstacles:
        if isinstance(obs, dict):
            if obs.get("excluded", False):
                continue
            center = np.asarray(obs["center"], dtype=np.float64).reshape(3)
            radii = np.asarray(obs["radii"], dtype=np.float64).reshape(3) + ee_radius_m
            quat = np.asarray(obs.get("quat_xyzw", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64).reshape(4)
            v_obs = np.asarray(obs.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        else:
            if getattr(obs, "excluded", False):
                continue
            center = np.asarray(obs.center, dtype=np.float64).reshape(3)
            radii = np.asarray(obs.radii, dtype=np.float64).reshape(3) + ee_radius_m
            quat = np.asarray(getattr(obs, "quat_xyzw", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64).reshape(4)
            v_obs = np.asarray(getattr(obs, "velocity", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)

        radii = np.maximum(radii, 1e-3)
        R_obs = quat_to_rotmat(quat)
        x_local = R_obs.T @ (x - center)
        scaled = x_local / radii
        gamma = float(np.sum(scaled * scaled))

        # Far-field cutoff for speed (Gamma > 16 means >4x inflated radius away)
        if gamma > 16.0:
            continue

        # Outward unit normal in world frame
        grad_local = 2.0 * (x_local / (radii * radii))
        n_world = R_obs @ grad_local
        n_norm = float(np.linalg.norm(n_world))
        if n_norm < 1e-9:
            n_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_world = n_world / n_norm

        # Construct orthonormal tangent basis [n, e1, e2]
        ref_axis = np.array([0.0, 0.0, 1.0]) if abs(n_world[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(ref_axis, n_world)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(n_world, e1)

        E = np.column_stack([n_world, e1, e2])

        v_rel = v_nom - v_obs
        approaching = float(np.dot(n_world, v_rel)) < 0.0

        gamma_eff = max(gamma, 1.001)
        inv_g = 1.0 / (gamma_eff ** (1.0 / max(reactivity, 0.1)))

        if gamma <= 1.0:
            # Inside inflated margin: push gently outward along normal while keeping tangent motion
            lam_n = 0.0
            lam_e = 1.0 + 1.0
            M_i = E @ np.diag([lam_n, lam_e, lam_e]) @ E.T
            # Add repulsive escape velocity if inside boundary
            v_escape = 0.08 * (1.05 - gamma) * n_world
            active.append((1.001, M_i, v_obs + v_escape))
        else:
            if tail_effect and not approaching:
                lam_n = 1.0
                lam_e = 1.0
            else:
                lam_n = 1.0 - inv_g
                lam_e = 1.0 + inv_g
            M_i = E @ np.diag([lam_n, lam_e, lam_e]) @ E.T
            active.append((gamma_eff, M_i, v_obs))

    if not active:
        return v_nom.copy()

    if len(active) == 1:
        _, M_0, v_obs_0 = active[0]
        v_mod = M_0 @ (v_nom - v_obs_0) + v_obs_0
    else:
        # Normalized product weighting across multiple nearby ellipsoids
        gammas = np.array([a[0] for a in active], dtype=np.float64)
        raw_w = np.ones(len(active), dtype=np.float64)
        for i in range(len(active)):
            prod = 1.0
            for j in range(len(active)):
                if i == j:
                    continue
                denom = (gammas[i] - 1.0) + (gammas[j] - 1.0)
                if denom > 1e-9:
                    prod *= (gammas[j] - 1.0) / denom
            raw_w[i] = prod
        w_sum = float(np.sum(raw_w))
        weights = raw_w / w_sum if w_sum > 1e-9 else np.ones(len(active)) / len(active)

        v_mod = np.zeros(3, dtype=np.float64)
        for w_i, (_, M_i, v_obs_i) in zip(weights, active):
            v_mod += float(w_i) * (M_i @ (v_nom - v_obs_i) + v_obs_i)

    # Preserve nominal speed cap so modulation never creates speed spikes
    mod_norm = float(np.linalg.norm(v_mod))
    if mod_norm > v_norm * 1.15 and mod_norm > 1e-9:
        v_mod = v_mod * (v_norm * 1.15 / mod_norm)
    return v_mod


# ---------------------------------------------------------------------------
# Unified SE(3) LPV-DS Skill Policy
# ---------------------------------------------------------------------------

@dataclass
class SE3LPVDSPolicy:
    """Full SE(3) LPV-DS + Quaternion-DS skill policy in a relative reference frame.

    Supports:
    - Evaluation in world frame given (ee_pose, ref_pose) -> (v_world, omega_world, gripper_norm)
    - Online attractor resampling f' = T_sample f (SymSkill Sec. V-E) preserving Lyapunov stability
    - Optional Khansari-Zadeh/Billard local ellipsoid obstacle modulation
    - Exact Lyapunov certification metadata for verification/auditing
    """

    name: str
    position_ds: PositionLPVDS
    orientation_ds: QuaternionLPVDS
    gripper: GripperProfile
    frame_role: str = "object"  # "object" (PreMotion wrt o_int) or "reference" (Motion wrt o_ref)
    convergence_pos_tol: float = 0.012
    convergence_ori_tol: float = 0.14
    convergence_vel_tol: float = 0.025
    # Smooth C^2 world-Z transit clearance envelope (prevents horizontal carry smashing into 18mm fixture walls)
    transit_clearance_z: float = 0.0
    descent_radius_xy: float = 0.025
    # Online attractor transform (in reference frame): shifts nominal attractor to resampled target
    _attractor_pos_override: np.ndarray | None = field(default=None, repr=False)
    _attractor_quat_override: np.ndarray | None = field(default=None, repr=False)

    @property
    def nominal_attractor(self) -> tuple[np.ndarray, np.ndarray]:
        return self.position_ds.attractor.copy(), self.orientation_ds.attractor_quat.copy()

    @property
    def active_attractor(self) -> tuple[np.ndarray, np.ndarray]:
        p = self._attractor_pos_override if self._attractor_pos_override is not None else self.position_ds.attractor
        q = self._attractor_quat_override if self._attractor_quat_override is not None else self.orientation_ds.attractor_quat
        return p.copy(), q.copy()

    def set_attractor_transform(
        self,
        new_rel_pos: np.ndarray | None = None,
        new_rel_quat: np.ndarray | None = None,
        delta_pos: np.ndarray | None = None,
        delta_quat: np.ndarray | None = None,
    ) -> None:
        """Apply online attractor transform f' = T_sample f (SymSkill Sec. V-E).

        Can specify either an absolute resampled relative pose (new_rel_pos, new_rel_quat)
        or a delta transform (delta_pos, delta_quat) applied to the nominal attractor.
        """
        nom_p, nom_q = self.nominal_attractor
        if new_rel_pos is not None:
            self._attractor_pos_override = np.asarray(new_rel_pos, dtype=np.float64).reshape(3)
        elif delta_pos is not None:
            self._attractor_pos_override = nom_p + np.asarray(delta_pos, dtype=np.float64).reshape(3)

        if new_rel_quat is not None:
            self._attractor_quat_override = quat_normalize(new_rel_quat)
        elif delta_quat is not None:
            self._attractor_quat_override = quat_multiply(delta_quat, nom_q)

    def reset_attractor_transform(self) -> None:
        self._attractor_pos_override = None
        self._attractor_quat_override = None

    def check_lyapunov_stability(self) -> dict[str, Any]:
        pos_ok, pos_eig = self.position_ds.check_lyapunov_stability()
        ori_ok, ori_eig = self.orientation_ds.check_lyapunov_stability()
        return {
            "stable": bool(pos_ok and ori_ok),
            "pos_stable": bool(pos_ok),
            "pos_max_eigval": float(pos_eig),
            "ori_stable": bool(ori_ok),
            "ori_max_eigval": float(ori_eig),
            "pos_solver": self.position_ds.solver_used,
            "ori_solver": self.orientation_ds.solver_used,
            "pos_components": self.position_ds.n_components,
            "ori_components": len(self.orientation_ds.A_list),
        }

    def evaluate_relative(
        self,
        rel_pos: np.ndarray,
        rel_quat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate policy in the reference frame -> (v_rel, omega_rel, gripper_norm).

        When an online attractor override T_sample is active, maps the query state back through
        the rigid transform T_delta^{-1} = T_nom @ T_sample^{-1} into the nominal DS frame,
        evaluates the certified Lyapunov vector field, and maps the resulting twist forward by
        R_delta = R_sample @ R_nom^T. This guarantees exact global asymptotic stability at the
        new attractor T_sample!
        """
        rel_pos = np.asarray(rel_pos, dtype=np.float64).reshape(3)
        rel_quat = quat_normalize(rel_quat)

        nom_p, nom_q = self.position_ds.attractor, self.orientation_ds.attractor_quat
        if self._attractor_pos_override is None and self._attractor_quat_override is None:
            v_rel = self.position_ds.evaluate(rel_pos)
            omega_rel = self.orientation_ds.evaluate(rel_quat)
            dist = float(np.linalg.norm(rel_pos - nom_p))
        else:
            att_p = self._attractor_pos_override if self._attractor_pos_override is not None else nom_p
            att_q = self._attractor_quat_override if self._attractor_quat_override is not None else nom_q
            R_delta = quat_to_rotmat(att_q) @ quat_to_rotmat(nom_q).T
            # Map query into nominal coordinates: x_mapped = nom_p + R_delta^T (rel_pos - att_p)
            x_mapped = nom_p + R_delta.T @ (rel_pos - att_p)
            q_mapped = rotmat_to_quat(R_delta.T @ quat_to_rotmat(rel_quat))
            v_nom = self.position_ds.evaluate(x_mapped)
            w_nom = self.orientation_ds.evaluate(q_mapped)
            v_rel = R_delta @ v_nom
            omega_rel = R_delta @ w_nom
            dist = float(np.linalg.norm(rel_pos - att_p))

        g_norm = self.gripper.evaluate(dist)
        return v_rel, omega_rel, g_norm

    def evaluate_world(
        self,
        ee_pose: Any,
        ref_pose: Any,
        obstacles: Sequence[Any] | None = None,
        use_modulation: bool = True,
        obj_type_hint: str | None = None,
        obj_name_hint: str = "",
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate skill in world frame given (ee_pose, ref_pose) -> (v_world, omega_world, g_norm)."""
        ee_p, ee_q = _extract_pose_arrays(ee_pose)
        ref_p, ref_q = _extract_pose_arrays(ref_pose)
        R_ref = quat_to_rotmat(ref_q)

        rel_p, rel_q = relative_pose(ref_p, ref_q, ee_p, ee_q)
        v_rel, w_rel, g_norm = self.evaluate_relative(rel_p, rel_q)

        # Optional per-object continuous aperture refinement when grasping different fastener sizes
        if obj_type_hint is not None and self.gripper.g_target > 0.25:
            target_g = GripperProfile.aperture_for_object(obj_type_hint, obj_name_hint)
            att_p, _ = self.active_attractor
            dist = float(np.linalg.norm(rel_p - att_p))
            adapted = GripperProfile(
                g_approach=self.gripper.g_approach,
                g_target=target_g,
                engage_radius_m=self.gripper.engage_radius_m,
                blend_width_m=self.gripper.blend_width_m,
            )
            g_norm = adapted.evaluate(dist)

        v_world = R_ref @ v_rel
        w_world = R_ref @ w_rel

        # Smooth C^2 vertical transit clearance envelope for pick/place/seating skills:
        # Lifts cleanly to `transit_clearance_z` (>= 0.12-0.145 m) while `xy_err > descent_radius_xy`
        # so carried fasteners & 2F-140 pads NEVER smash into the 18 mm concave fixture side walls,
        # then smoothly hands 100% authority back to pure LPV-DS vertical descent directly over the slot!
        if self.transit_clearance_z > 0.0:
            att_p_rel, _ = self.active_attractor
            att_w_pos = ref_p + R_ref @ att_p_rel
            r_xy = float(np.hypot(ee_p[0] - att_w_pos[0], ee_p[1] - att_w_pos[1]))
            r_lo = 0.55 * max(self.descent_radius_xy, 0.010)
            r_hi = 1.45 * max(self.descent_radius_xy, 0.010)
            u = float(np.clip((r_xy - r_lo) / max(r_hi - r_lo, 1e-4), 0.0, 1.0))
            # Quintic C^2 smoothstep: 0 directly over target -> 1 during transit
            sigma = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            if sigma > 1e-4:
                z_floor = max(float(att_w_pos[2]) + 0.025, float(self.transit_clearance_z))
                z_target = (1.0 - sigma) * float(att_w_pos[2]) + sigma * z_floor
                z_err = z_target - float(ee_p[2])
                if z_err > 0.0:
                    # Lift smoothly upward to clearance height
                    v_lift = min(self.position_ds.max_speed, 5.5 * z_err)
                    v_world[2] = max(float(v_world[2]), v_lift)
                    # Throttle horizontal motion smoothly while still below safe fixture-top clearance
                    # (fixture top = 0.021 m + 41 mm pad tip + 30 mm fastener/margin = ~0.095 m)
                    z_safe_xy = min(z_floor - 0.015, max(float(att_w_pos[2]) + 0.045, 0.098))
                    z_low_xy = min(z_safe_xy - 0.030, 0.055)
                    ug = float(np.clip((float(ee_p[2]) - z_low_xy) / max(z_safe_xy - z_low_xy, 1e-4), 0.0, 1.0))
                    xy_gate = 0.08 + 0.92 * (ug * ug * (3.0 - 2.0 * ug))
                    v_world[0] *= (1.0 - sigma) + sigma * xy_gate
                    v_world[1] *= (1.0 - sigma) + sigma * xy_gate
                else:
                    # Above z_target during transit: prevent premature descent below z_target
                    v_desc_floor = 4.0 * z_err  # negative, smoothly guides onto z_target plane
                    v_world[2] = max(float(v_world[2]), v_desc_floor)

        if use_modulation and obstacles:
            v_world = modulate_velocity_ellipsoids(ee_p, v_world, obstacles)

        return v_world, w_world, g_norm

    def is_converged(
        self,
        ee_pose: Any,
        ref_pose: Any,
        v_world: np.ndarray | None = None,
    ) -> bool:
        """Check whether the skill has reached its attractor (pose & low-velocity criteria)."""
        ee_p, ee_q = _extract_pose_arrays(ee_pose)
        ref_p, ref_q = _extract_pose_arrays(ref_pose)
        rel_p, rel_q = relative_pose(ref_p, ref_q, ee_p, ee_q)
        att_p, att_q = self.active_attractor

        pos_err = float(np.linalg.norm(rel_p - att_p))
        ori_err = float(np.linalg.norm(quat_log_error(rel_q, att_q)))
        if pos_err <= self.convergence_pos_tol and ori_err <= self.convergence_ori_tol:
            return True
        if v_world is not None and float(np.linalg.norm(v_world)) < self.convergence_vel_tol and pos_err <= 2.5 * self.convergence_pos_tol:
            return True
        return False

    def rollout_relative(
        self,
        init_rel_pos: np.ndarray,
        init_rel_quat: np.ndarray,
        dt: float = 0.02,
        max_steps: int = 400,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the SE(3) LPV-DS policy in relative frame for testing/visualization."""
        pos = np.asarray(init_rel_pos, dtype=np.float64).reshape(3).copy()
        R = quat_to_rotmat(init_rel_quat)
        pos_hist = [pos.copy()]
        quat_hist = [rotmat_to_quat(R)]
        att_p, att_q = self.active_attractor

        for _ in range(max_steps):
            q = rotmat_to_quat(R)
            v, w, _ = self.evaluate_relative(pos, q)
            pos = pos + v * dt
            R = so3_exp(w * dt) @ R
            pos_hist.append(pos.copy())
            quat_hist.append(rotmat_to_quat(R))
            if (
                np.linalg.norm(pos - att_p) < 0.002
                and np.linalg.norm(quat_log_error(quat_hist[-1], att_q)) < 0.02
            ):
                break
        return np.array(pos_hist), np.array(quat_hist)

    @classmethod
    def fit(
        cls,
        name: str,
        rel_pos_trajs: Sequence[np.ndarray],
        rel_quat_trajs: Sequence[np.ndarray],
        gripper: GripperProfile | None = None,
        dt: float = 1.0 / 30.0,
        frame_role: str = "object",
        max_pos_components: int = 4,
        max_ori_components: int = 3,
        max_speed: float = 0.45,
        max_ang_speed: float = 2.0,
    ) -> SE3LPVDSPolicy:
        pos_ds = PositionLPVDS.fit(
            rel_pos_trajs,
            dt=dt,
            max_components=max_pos_components,
            max_speed=max_speed,
        )
        ori_ds = QuaternionLPVDS.fit(
            rel_quat_trajs,
            dt=dt,
            max_components=max_ori_components,
            max_ang_speed=max_ang_speed,
        )
        return cls(
            name=name,
            position_ds=pos_ds,
            orientation_ds=ori_ds,
            gripper=gripper or GripperProfile(),
            frame_role=frame_role,
        )
