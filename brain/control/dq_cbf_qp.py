"""Stage 1 Dual-Quaternion Log + VFI/CBF QP velocity controller.

Computes a joint-velocity command `q_dot` via OSQP:

    min_{q_dot, s}  0.5 * ||J_tcp(q) q_dot - v_des||_W^2 + 0.5 * lam * ||q_dot||^2 + 0.5 * w_s * s^2
    s.t.            q_dot_lo <= q_dot <= q_dot_hi                 (viability + clamp bounds)
                    grad_h_i(q)^T q_dot + gamma * h_i(q) + s >= 0 (chance-tightened VFIs/CBFs)
                    s >= 0

In Stage 1, `v_des` is the proportional DQ-log twist `-kappa * log(x_d^* x)` (the K=1 special case
of a DQ-LPV-DS). Stage 2 plugs any learned `velocity_field_fn(x_cur_dq, x_des_dq)` into the exact
same QP safety filter without changing any skill or safety constraint.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from brain.control.dq_kinematics import (
    UR12E_DH_A,
    UR12E_DH_D,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    dq_conj,
    dq_from_pos_quat_xyzw,
    dq_mul,
    dq_normalize,
    dq_to_pos_quat_xyzw,
)


@dataclass(frozen=True)
class CBFConstraint:
    """Linearized Control Barrier Function / VFI constraint: grad_q^T q_dot + gamma * h >= 0."""

    name: str
    h: float
    grad_q: np.ndarray
    gamma: float = 4.0


@dataclass(frozen=True)
class DQCBFResult:
    """Output of one Stage 1 DQ-log + VFI/CBF QP solve."""

    dq: np.ndarray
    v_des: np.ndarray
    qp_ok: bool
    active_cbfs: tuple[str, ...]
    slack: float
    min_h: float


def dq_from_T(T: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) homogeneous matrix to a unit dual quaternion [pr(4), du(4)]."""
    T_arr = np.asarray(T, dtype=np.float64)
    quat_xyzw = Rotation.from_matrix(T_arr[:3, :3]).as_quat()
    return dq_from_pos_quat_xyzw(T_arr[:3, 3], quat_xyzw)


def dq_log_vec6(x_dq: np.ndarray) -> np.ndarray:
    """Pure dual-quaternion logarithm vec6(log x) = [0.5 * phi * n_hat, 0.5 * p] in R^6.

    Follows the dual-quaternion Lie-algebra parameterization where x = r + eps * 0.5 * p * r,
    r = [cos(phi/2), sin(phi/2) * n_hat] with r_0 >= 0 (shortest geodesic on S^3).
    """
    x = dq_normalize(x_dq)
    if x[0] < 0.0:
        x = -x
    pr = x[:4]
    v_im = pr[1:4]
    v_norm = float(np.linalg.norm(v_im))
    if v_norm < 1e-10:
        z_r = v_im.copy()
    else:
        half_phi = math.atan2(v_norm, float(np.clip(pr[0], -1.0, 1.0)))
        z_r = (half_phi / v_norm) * v_im
    p, _q = dq_to_pos_quat_xyzw(x)
    z_t = 0.5 * np.asarray(p, dtype=np.float64)
    return np.concatenate([z_r, z_t]).astype(np.float64)


def dq_exp_vec6(z: np.ndarray) -> np.ndarray:
    """Inverse of `dq_log_vec6`: map z = [0.5 * phi * n_hat, 0.5 * p] in R^6 to unit dual quaternion."""
    z_arr = np.asarray(z, dtype=np.float64).reshape(6)
    z_r = z_arr[:3]
    z_t = z_arr[3:]
    half_phi = float(np.linalg.norm(z_r))
    if half_phi < 1e-10:
        q_wxyz = np.array([1.0, z_r[0], z_r[1], z_r[2]], dtype=np.float64)
    else:
        q_wxyz = np.concatenate([[math.cos(half_phi)], (math.sin(half_phi) / half_phi) * z_r]).astype(
            np.float64
        )
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
    return dq_from_pos_quat_xyzw(2.0 * z_t, q_xyzw)


def dq_G_log(x_dq: np.ndarray) -> np.ndarray:
    """6x6 Lie-algebra Jacobian G_log(x) = blkdiag(2 * Theta(r), 2 * I_3) (Chen et al. Eq. 6-7).

    Maps d/dt vec6(log x) to [omega(3), p_dot(3)] expressed in the reference frame of x.
    """
    x = dq_normalize(x_dq)
    if x[0] < 0.0:
        x = -x
    pr = x[:4]
    v_im = pr[1:4]
    v_norm = float(np.linalg.norm(v_im))
    if v_norm < 1e-10:
        theta_mat = np.eye(3, dtype=np.float64)
    else:
        phi = 2.0 * math.atan2(v_norm, float(np.clip(pr[0], -1.0, 1.0)))
        n = v_im / v_norm
        nx = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]], dtype=np.float64)
        # Left Jacobian of SO(3): Theta(r) = (sin(phi)/phi) I + (1 - sin(phi)/phi) n n^T + ((1 - cos(phi))/phi) [n]_x
        s_term = math.sin(phi) / phi
        c_term = (1.0 - math.cos(phi)) / phi
        theta_mat = s_term * np.eye(3) + (1.0 - s_term) * np.outer(n, n) + c_term * nx
    G = np.zeros((6, 6), dtype=np.float64)
    G[:3, :3] = 2.0 * theta_mat
    G[3:, 3:] = 2.0 * np.eye(3, dtype=np.float64)
    return G


def build_ur_singularity_cbfs(
    q: np.ndarray,
    *,
    phi_elbow_rad: float = math.radians(5.0),
    phi_wrist_rad: float = math.radians(5.0),
    d_shoulder_m: float = 0.05,
    gamma: float = 4.0,
    activation_margin: float = 0.12,
) -> list[CBFConstraint]:
    """Closed-form UR12e singularity CBFs (elbow, wrist, shoulder; Chen et al. Eqs. 11-14, 44-47).

    Uses the exact UR12e DH parameters (a2, a3, d5) where det(J) = a2 * a3 * sin(q3) * sin(q5) * S(q).
    Only emits constraints when within `activation_margin` of a singular manifold so normal free-space
    motions stay untouched.
    """
    q = np.asarray(q, dtype=np.float64).reshape(6)
    a2 = float(UR12E_DH_A[1])
    a3 = float(UR12E_DH_A[2])
    d5 = float(UR12E_DH_D[4])

    cbfs: list[CBFConstraint] = []

    # Elbow singularity: h_E = |sin(q3)| - sin(phi_E)
    s3 = math.sin(float(q[2]))
    h_e = abs(s3) - math.sin(float(phi_elbow_rad))
    if h_e < activation_margin:
        g_e = np.zeros(6, dtype=np.float64)
        g_e[2] = (1.0 if s3 >= 0.0 else -1.0) * math.cos(float(q[2]))
        cbfs.append(CBFConstraint(name="ur_elbow_singularity", h=h_e, grad_q=g_e, gamma=float(gamma)))

    # Wrist singularity: h_W = |sin(q5)| - sin(phi_W)
    s5 = math.sin(float(q[4]))
    h_w = abs(s5) - math.sin(float(phi_wrist_rad))
    if h_w < activation_margin:
        g_w = np.zeros(6, dtype=np.float64)
        g_w[4] = (1.0 if s5 >= 0.0 else -1.0) * math.cos(float(q[4]))
        cbfs.append(CBFConstraint(name="ur_wrist_singularity", h=h_w, grad_q=g_w, gamma=float(gamma)))

    # Shoulder singularity: h_S = |S(q)| - d_S
    q2, q23, q234 = float(q[1]), float(q[1] + q[2]), float(q[1] + q[2] + q[3])
    S_val = a2 * math.cos(q2) + a3 * math.cos(q23) + d5 * math.sin(q234)
    h_s = abs(S_val) - float(d_shoulder_m)
    if h_s < activation_margin:
        sgn_s = 1.0 if S_val >= 0.0 else -1.0
        d4_s = d5 * math.cos(q234)
        d3_s = -a3 * math.sin(q23) + d4_s
        d2_s = -a2 * math.sin(q2) + d3_s
        g_s = np.array([0.0, sgn_s * d2_s, sgn_s * d3_s, sgn_s * d4_s, 0.0, 0.0], dtype=np.float64)
        cbfs.append(CBFConstraint(name="ur_shoulder_singularity", h=h_s, grad_q=g_s, gamma=float(gamma)))

    return cbfs


def dq_log_twist(x_cur_dq: np.ndarray, x_des_dq: np.ndarray) -> np.ndarray:
    """6D world-frame SE(3) error twist [dp_world(3), domega_world(3)] from unit dual quaternions.

    Computes the Lie-algebra logarithm of `x_des^* * x_cur` on the unit dual-quaternion manifold
    and expresses the resulting contractive tangent direction in world coordinates so it composes
    directly with `ur_ik.jacobian_tcp(q)`.
    """
    xc = dq_normalize(x_cur_dq)
    xd = dq_normalize(x_des_dq)
    # Relative dual quaternion x_err = conj(xd) * xc (rotation error in desired frame)
    x_err = dq_normalize(dq_mul(dq_conj(xd), xc))
    # Ensure shortest geodesic path on S^3 (real part >= 0)
    pr = x_err[:4]
    if pr[0] < 0.0:
        x_err = -x_err
        pr = x_err[:4]

    # Log of unit quaternion pr = [cos(theta/2), sin(theta/2) * u] -> rotvec in desired frame
    v_im = pr[1:4]
    v_norm = float(np.linalg.norm(v_im))
    if v_norm < 1e-10:
        rotvec_d = 2.0 * v_im
    else:
        theta = 2.0 * math.atan2(v_norm, float(np.clip(pr[0], -1.0, 1.0)))
        rotvec_d = (theta / v_norm) * v_im

    # Map error to world frame: dp = p_des - p_cur, domega = -R_des @ rotvec_d (pointing cur -> des)
    p_cur, _q_cur = dq_to_pos_quat_xyzw(xc)
    p_des, q_des = dq_to_pos_quat_xyzw(xd)
    R_des = Rotation.from_quat(q_des).as_matrix()
    dp_world = p_des - p_cur
    domega_world = -(R_des @ rotvec_d)
    return np.concatenate([dp_world, domega_world]).astype(np.float64)


def rate_limited_dq_twist(
    x_cur_dq: np.ndarray,
    x_des_dq: np.ndarray,
    max_lin: float,
    max_ang: float,
    period_s: float,
    *,
    kappa: float = 1.0,
    velocity_field_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Compute rate-limited desired world-frame twist [v_lin(3), w_ang(3)] (m/s, rad/s).

    When `velocity_field_fn` is None, uses the Stage 1 proportional DQ-log field `kappa * log(x_d^* x)`.
    Stage 2 passes a learned DQ-LPV-DS `velocity_field_fn(x_cur_dq, x_des_dq)` into this exact hook.
    """
    if velocity_field_fn is not None:
        raw_twist = np.asarray(velocity_field_fn(x_cur_dq, x_des_dq), dtype=np.float64).reshape(6)
    else:
        raw_twist = float(kappa) * dq_log_twist(x_cur_dq, x_des_dq) / max(float(period_s), 1e-6)

    v_lin = raw_twist[:3]
    w_ang = raw_twist[3:]
    ln = float(np.linalg.norm(v_lin))
    an = float(np.linalg.norm(w_ang))
    scale = 1.0
    if ln > max_lin > 0.0:
        scale = min(scale, max_lin / ln)
    if an > max_ang > 0.0:
        scale = min(scale, max_ang / an)
    return raw_twist * scale


def viability_velocity_bounds(
    q: np.ndarray,
    dt: float,
    clamp_rad: float,
    *,
    q_min: np.ndarray = UR12E_Q_MIN,
    q_max: np.ndarray = UR12E_Q_MAX,
    q_dot_max: np.ndarray = UR12E_Q_DOT_MAX,
    q_ddot_max: np.ndarray = UR12E_Q_DDOT_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint velocity bounds combining velocity limits, per-step clamp, and stopping viability."""
    q = np.asarray(q, dtype=np.float64).reshape(6)
    dt_safe = max(float(dt), 1e-6)
    v_clamp = float(clamp_rad) / dt_safe

    dist_hi = np.maximum(np.asarray(q_max, dtype=np.float64) - q, 0.0)
    dist_lo = np.maximum(q - np.asarray(q_min, dtype=np.float64), 0.0)
    v_viab_hi = np.sqrt(2.0 * np.asarray(q_ddot_max, dtype=np.float64) * dist_hi)
    v_viab_lo = np.sqrt(2.0 * np.asarray(q_ddot_max, dtype=np.float64) * dist_lo)

    v_hi = np.minimum(np.minimum(np.asarray(q_dot_max, dtype=np.float64), v_clamp), v_viab_hi)
    v_lo = -np.minimum(np.minimum(np.asarray(q_dot_max, dtype=np.float64), v_clamp), v_viab_lo)
    return v_lo, v_hi


def build_fixture_and_table_cbfs(
    q: np.ndarray,
    clearance_fn: Callable[[np.ndarray], float],
    *,
    activation_dist_m: float = 0.045,
    safety_margin_m: float = 0.002,
    gamma: float = 4.0,
    fd_eps: float = 1e-3,
    name: str = "fixture_table_sdf",
) -> list[CBFConstraint]:
    """Build a chance-tightened scalar VFI/CBF from a signed-clearance oracle `clearance_fn(q)`.

    Only activates when `clearance_fn(q) < activation_dist_m` so free-space motions stay fast and
    exact (zero finite-difference overhead away from obstacles).
    """
    q = np.asarray(q, dtype=np.float64).reshape(6)
    c0 = float(clearance_fn(q))
    if c0 >= activation_dist_m:
        return []
    h0 = c0 - float(safety_margin_m)
    grad = np.zeros(6, dtype=np.float64)
    for j in range(6):
        q_p = q.copy()
        q_p[j] += fd_eps
        grad[j] = (float(clearance_fn(q_p)) - c0) / fd_eps
    if float(np.linalg.norm(grad)) < 1e-9:
        return []
    return [CBFConstraint(name=name, h=h0, grad_q=grad, gamma=float(gamma))]


def solve_dq_cbf_qp(
    J_tcp: np.ndarray,
    v_des: np.ndarray,
    q: np.ndarray,
    dt: float,
    clamp_rad: float,
    cbfs: list[CBFConstraint] | None = None,
    *,
    damping: float = 1e-2,
    slack_weight: float = 1e5,
    pos_weight: float = 1.0,
    ori_weight: float = 1.0,
) -> DQCBFResult:
    """Solve the 6-DoF DQ-log + VFI/CBF QP via OSQP and return joint step `dq = q_dot * dt`."""
    J = np.asarray(J_tcp, dtype=np.float64).reshape(6, 6)
    v = np.asarray(v_des, dtype=np.float64).reshape(6)
    v_lo, v_hi = viability_velocity_bounds(q, dt, clamp_rad)
    active = list(cbfs or ())

    # Fast analytical path when no CBFs are active or unconstrained DLS already satisfies all CBFs.
    # Scale uniformly (never component-wise clip) when exceeding velocity bounds so SE(3) direction is preserved.
    W = np.diag([pos_weight, pos_weight, pos_weight, ori_weight, ori_weight, ori_weight])
    H_q = J.T @ W @ J + (damping**2) * np.eye(6)
    g_q = J.T @ W @ v
    q_dot_raw = np.linalg.solve(H_q, g_q)
    scale_v = 1.0
    for j in range(6):
        if q_dot_raw[j] > v_hi[j] > 0.0:
            scale_v = min(scale_v, float(v_hi[j] / q_dot_raw[j]))
        elif q_dot_raw[j] < v_lo[j] < 0.0:
            scale_v = min(scale_v, float(v_lo[j] / q_dot_raw[j]))
    q_dot_free = np.clip(q_dot_raw * scale_v, v_lo, v_hi)
    if not active or all(float(np.dot(c.grad_q, q_dot_free)) >= -float(c.gamma) * float(c.h) for c in active):
        return DQCBFResult(
            dq=q_dot_free * float(dt),
            v_des=v,
            qp_ok=True,
            active_cbfs=(),
            slack=0.0,
            min_h=min((float(c.h) for c in active), default=float("inf")),
        )

    # 7 variables: z = [q_dot(6), s(1)] with soft slack s >= 0 on CBFs so QP is always feasible
    P_dense = np.zeros((7, 7), dtype=np.float64)
    P_dense[:6, :6] = 0.5 * (H_q + H_q.T)
    P_dense[6, 6] = float(slack_weight)
    q_vec = np.zeros(7, dtype=np.float64)
    q_vec[:6] = -(J.T @ W @ v)

    # Constraints:
    # 1) Box bounds on z: [v_lo, 0.0] <= I * z <= [v_hi, +inf]
    # 2) CBF half-spaces: grad_q^T q_dot + s >= -gamma * h
    n_cbf = len(active)
    A_dense = np.zeros((7 + n_cbf, 7), dtype=np.float64)
    l_vec = np.zeros(7 + n_cbf, dtype=np.float64)
    u_vec = np.zeros(7 + n_cbf, dtype=np.float64)

    A_dense[:7, :7] = np.eye(7, dtype=np.float64)
    l_vec[:6] = v_lo
    u_vec[:6] = v_hi
    l_vec[6] = 0.0
    u_vec[6] = np.inf

    for i, cbf in enumerate(active):
        A_dense[7 + i, :6] = cbf.grad_q
        A_dense[7 + i, 6] = 1.0
        l_vec[7 + i] = -float(cbf.gamma) * float(cbf.h)
        u_vec[7 + i] = np.inf

    prob = osqp.OSQP()
    prob.setup(
        P=sparse.csc_matrix(P_dense),
        q=q_vec,
        A=sparse.csc_matrix(A_dense),
        l=l_vec,
        u=u_vec,
        verbose=False,
        eps_abs=1e-5,
        eps_rel=1e-5,
        max_iter=200,
    )
    res = prob.solve()
    if res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
        q_dot = np.clip(np.asarray(res.x[:6], dtype=np.float64), v_lo, v_hi)
        slack = float(max(0.0, res.x[6]))
        qp_ok = True
    else:
        q_dot = np.clip(np.linalg.solve(H_q, J.T @ W @ v), v_lo, v_hi)
        slack = float("inf")
        qp_ok = False

    return DQCBFResult(
        dq=q_dot * float(dt),
        v_des=v,
        qp_ok=qp_ok,
        active_cbfs=tuple(c.name for c in active),
        slack=slack,
        min_h=min(float(c.h) for c in active),
    )
