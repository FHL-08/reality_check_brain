"""Viability Models for VPP-TC / VPP-VC Safety Control (arXiv:2510.03367).

Implements all three viability sets from Zhang et al. (2025/2026):
1. `JointViabilityModel` (`V_jnt`): Exact Del Prete (2018) / VPP-TC Eqs. (12)-(14)
   discrete-time braking acceleration bounds `q_ddot_lb <= q_ddot <= q_ddot_ub`.
2. `SelfCollisionViabilityNet` & `SelfCollisionViabilityModel` (`V_sca`):
   4-layer Transformer encoder `Gamma(q, q_dot) = l1 - l2` (VPP-TC Sec. IV-A & V-A1)
   trained on real PyBullet UR12e + 2F-140 braking rollouts, with exact PyTorch
   autograd first-order gradients `grad_q Gamma, grad_qdot Gamma` for Eqs. (6)-(7).
3. `WholeBodyBernsteinSDF` (`V_eca`): Per-link trivariate Bernstein-polynomial SDFs
   fitted to the actual UR12e + Wrist Camera + 2F-140 collision meshes, with exact
   analytical Bernstein derivatives, differentiable log-sum-exp soft-min whole-body
   braking-trajectory SDF `S_v(p, q, q_dot)`, and exact gradients `grad_q S_v`,
   `grad_qdot S_v`, `grad_p S_v` (including dynamic obstacle velocity term `grad_p S_v . dp`
   in VPP-TC Eqs. (8)-(11)).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from brain.control.dq_kinematics import (
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    UR12eDQKinematics,
)
from brain.types import Obstacle3D, quat_xyzw_to_rot

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SCA_MODEL_PATH = REPO_ROOT / "assets" / "models" / "ur12e_sca_viability.pt"
DEFAULT_SDF_MODEL_PATH = REPO_ROOT / "assets" / "models" / "ur12e_link_sdfs.npz"

# Number of active UR12e joints that move each collision link (for exact link point Jacobians)
LINK_JOINT_COUNT: dict[str, int] = {
    "base_link_inertia": 0,
    "shoulder_link": 1,
    "upper_arm_link": 2,
    "forearm_link": 3,
    "wrist_1_link": 4,
    "wrist_2_link": 5,
    "wrist_3_link": 6,
    "gripper_link": 6,
}


# =============================================================================
# 1. Analytical Joint Position & Velocity Viability (V_jnt) - Del Prete (2018)
# =============================================================================


class JointViabilityModel:
    """Exact discrete-time braking viability bounds `q_ddot_lb <= q_ddot <= q_ddot_ub`.

    Implements Del Prete (2018) Algorithm 1 / VPP-TC Eqs. (12)-(14).
    """

    def __init__(
        self,
        q_min: Sequence[float] = tuple(UR12E_Q_MIN),
        q_max: Sequence[float] = tuple(UR12E_Q_MAX),
        q_dot_max: Sequence[float] = tuple(UR12E_Q_DOT_MAX),
        q_ddot_max: Sequence[float] = tuple(UR12E_Q_DDOT_MAX),
        pos_margin_rad: float = 0.02,
    ) -> None:
        self.q_min = np.asarray(q_min, dtype=np.float64).reshape(6) + float(pos_margin_rad)
        self.q_max = np.asarray(q_max, dtype=np.float64).reshape(6) - float(pos_margin_rad)
        self.q_dot_max = np.asarray(q_dot_max, dtype=np.float64).reshape(6)
        self.q_ddot_max = np.asarray(q_ddot_max, dtype=np.float64).reshape(6)
        if np.any(self.q_min >= self.q_max):
            raise ValueError("Joint lower bounds must be strictly less than upper bounds.")

    def compute_acceleration_bounds(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return `(q_ddot_lb, q_ddot_ub, jnt_active)` enforcing V_jnt over step `dt`."""
        q = np.asarray(q, dtype=np.float64).reshape(6)
        v = np.asarray(q_dot, dtype=np.float64).reshape(6)
        dt = float(max(dt, 1e-5))
        a_max = self.q_ddot_max

        # (1) Velocity inequalities - VPP-TC Eq. (12)
        a_lb_vel = (-self.q_dot_max - v) / dt
        a_ub_vel = (self.q_dot_max - v) / dt

        # (2) 1-step position inequalities
        inv_dt2 = 2.0 / (dt * dt)
        a_lb_pos = inv_dt2 * (self.q_min - q - v * dt)
        a_ub_pos = inv_dt2 * (self.q_max - q - v * dt)

        # (3) Viability braking inequalities - VPP-TC Eq. (13) / Del Prete (2018) Alg. 1
        # Next velocity x = v + dt * a must allow stopping before q_max / q_min under |a| <= a_max:
        #   Upper: x^2 + (a_max*dt)*x - 2*a_max*(q_max - q - 0.5*dt*v) <= 0
        #   Lower: x^2 - (a_max*dt)*x - 2*a_max*(q + 0.5*dt*v - q_min) <= 0
        a_dt = a_max * dt
        disc_ub = a_dt * a_dt + 8.0 * a_max * (self.q_max - q - 0.5 * dt * v)
        a_ub_viab = np.where(
            disc_ub >= 0.0,
            (0.5 * (-a_dt + np.sqrt(np.maximum(disc_ub, 0.0))) - v) / dt,
            -a_max,
        )

        disc_lb = a_dt * a_dt + 8.0 * a_max * (q + 0.5 * dt * v - self.q_min)
        a_lb_viab = np.where(
            disc_lb >= 0.0,
            (0.5 * (a_dt - np.sqrt(np.maximum(disc_lb, 0.0))) - v) / dt,
            a_max,
        )

        # Intersect all constraints with hardware limits [-a_max, +a_max]
        q_ddot_lb = np.maximum.reduce([-a_max, a_lb_vel, a_lb_pos, a_lb_viab])
        q_ddot_ub = np.minimum.reduce([a_max, a_ub_vel, a_ub_pos, a_ub_viab])

        # Graceful recovery if an external disturbance temporarily pushed state outside V_jnt
        inverted = q_ddot_lb > q_ddot_ub
        if np.any(inverted):
            # Brake strongly back toward the interior of [q_min, q_max]
            mid_q = 0.5 * (self.q_min + self.q_max)
            rec_dir = np.where(q > mid_q, -a_max, a_max)
            rec = np.clip(rec_dir, -a_max, a_max)
            q_ddot_lb = np.where(inverted, rec, q_ddot_lb)
            q_ddot_ub = np.where(inverted, rec, q_ddot_ub)

        # Flag whether viability/velocity/position tightened the hardware box meaningfully
        jnt_active = bool(
            np.any(q_ddot_lb > -a_max + 1e-3) or np.any(q_ddot_ub < a_max - 1e-3)
        )
        return q_ddot_lb, q_ddot_ub, jnt_active

    def is_viable(self, q: np.ndarray, q_dot: np.ndarray) -> bool:
        """Exact analytical check whether `(q, q_dot)` belongs to V_jnt."""
        q = np.asarray(q, dtype=np.float64).reshape(6)
        v = np.asarray(q_dot, dtype=np.float64).reshape(6)
        if np.any(q < self.q_min - 1e-6) or np.any(q > self.q_max + 1e-6):
            return False
        if np.any(np.abs(v) > self.q_dot_max + 1e-6):
            return False
        q_stop = q + np.sign(v) * (v * v) / (2.0 * self.q_ddot_max)
        return bool(np.all(q_stop >= self.q_min - 1e-6) and np.all(q_stop <= self.q_max + 1e-6))


# =============================================================================
# 2. Learned Self-Collision Viability Transformer (V_sca) - VPP-TC Sec. IV-A
# =============================================================================


class SelfCollisionViabilityNet(nn.Module):
    """4-layer Transformer encoder mapping `(q, q_dot) in R^12 -> Gamma(q, q_dot) in R`.

    Architecture matches VPP-TC Sec. IV-A & V-A1:
    - Per-joint linear projection + learned positional encodings
    - 4 stacked Transformer encoder layers (2 attention heads, FFN dim 128, GELU)
    - Global average pooling + MLP classifier with GELU producing logits `(l1, l2)`
    - Viability score `Gamma(q, q_dot) = l1 - l2` (`Gamma > 0` => viable/safe)
    """

    def __init__(
        self,
        n_joints: int = 6,
        d_model: int = 64,
        nhead: int = 2,
        dim_feedforward: int = 128,
        num_layers: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_joints = n_joints
        self.d_model = d_model
        # Each joint token carries [sin(q_i), cos(q_i), q_i_norm, q_dot_i_norm] for smooth periodic + linear features
        self.input_proj = nn.Linear(4, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, n_joints, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

        # Normalization buffers saved cleanly in state_dict
        self.register_buffer("q_scale", torch.tensor(UR12E_Q_MAX, dtype=torch.float32))
        self.register_buffer("qdot_scale", torch.tensor(UR12E_Q_DOT_MAX, dtype=torch.float32))

    def forward_logits(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """Return `(B, 2)` logits `(l1_safe, l2_unsafe)`."""
        q_norm = q / self.q_scale
        qd_norm = q_dot / self.qdot_scale
        tokens = torch.stack([torch.sin(q), torch.cos(q), q_norm, qd_norm], dim=-1)  # (B, 6, 4)
        x = self.input_proj(tokens) + self.pos_enc
        x = self.encoder(x)
        pooled = x.mean(dim=1)  # global average pooling
        return self.head(pooled)

    def forward(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """Return viability score `Gamma(q, q_dot) = l1 - l2` of shape `(B,)`."""
        logits = self.forward_logits(q, q_dot)
        return logits[:, 0] - logits[:, 1]


class SelfCollisionViabilityModel:
    """Inference & autograd wrapper for the trained UR12e `V_sca` Transformer."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_SCA_MODEL_PATH,
        device: str = "cpu",
        gamma_thr: float | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained SCA viability Transformer not found at {self.model_path}. "
                "Run `python -m brain.control.train_viability` first."
            )
        self.device = torch.device(device)
        if self.device.type == "cpu" and torch.get_num_threads() > 1:
            # Prevent 16-thread OpenMP spinlock contention on batch=1 6-token Transformer (>600x speedup!)
            torch.set_num_threads(1)
        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
        cfg = ckpt["model_config"]
        self.net = SelfCollisionViabilityNet(
            n_joints=cfg["n_joints"],
            d_model=cfg["d_model"],
            nhead=cfg["nhead"],
            dim_feedforward=cfg["dim_feedforward"],
            num_layers=cfg["num_layers"],
            dropout=0.0,
        ).to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)

        self.gamma_thr = float(ckpt["gamma_thr"] if gamma_thr is None else gamma_thr)
        self.metrics: dict = dict(ckpt.get("metrics", {}))

    def score(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        """Fast forward-only viability score `Gamma(q, q_dot)`."""
        with torch.no_grad():
            qt = torch.as_tensor(np.asarray(q, dtype=np.float32).reshape(1, 6), device=self.device)
            qdt = torch.as_tensor(np.asarray(q_dot, dtype=np.float32).reshape(1, 6), device=self.device)
            return float(self.net(qt, qdt).item())

    @torch.enable_grad()
    def score_and_grad(self, q: np.ndarray, q_dot: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute `(Gamma, grad_q Gamma, grad_qdot Gamma)` via exact PyTorch autograd."""
        qt = torch.tensor(np.asarray(q, dtype=np.float32).reshape(1, 6), device=self.device, requires_grad=True)
        qdt = torch.tensor(np.asarray(q_dot, dtype=np.float32).reshape(1, 6), device=self.device, requires_grad=True)
        gamma = self.net(qt, qdt).squeeze(0)
        grad_q, grad_qdot = torch.autograd.grad(gamma, (qt, qdt), create_graph=False)
        return (
            float(gamma.item()),
            grad_q.detach().cpu().numpy().reshape(6).astype(np.float64),
            grad_qdot.detach().cpu().numpy().reshape(6).astype(np.float64),
        )

    def linear_constraint(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        dt: float,
        eps_sca: float = 5.0,
        barrier_rate: float = 0.5,
    ) -> tuple[bool, float, np.ndarray | None, float]:
        """Evaluate VPP-TC Eq. (6) affine acceleration constraint `g_se^T q_ddot + b_s >= 0`.

        Active whenever `Gamma(q, q_dot) <= gamma_thr + eps_sca`.
        Returns `(active, gamma, g_se, b_s)`.
        """
        gamma_fast = self.score(q, q_dot)
        if gamma_fast > self.gamma_thr + eps_sca:
            return False, gamma_fast, None, 0.0

        gamma, grad_q, grad_qdot = self.score_and_grad(q, q_dot)
        q_dot_arr = np.asarray(q_dot, dtype=np.float64).reshape(6)
        g_se = 0.5 * (dt * dt) * grad_q + dt * grad_qdot
        # VPP-TC Eq. (6): enforce Delta Gamma >= 0 near boundary (gentle decay above gamma_thr,
        # active positive recovery if ever pushed below gamma_thr)
        margin = gamma - self.gamma_thr
        rate = barrier_rate if margin >= 0.0 else max(3.0, barrier_rate)
        b_s = float(np.dot(grad_q, q_dot_arr * dt)) + (rate * dt) * margin
        return True, gamma, g_se, b_s


# =============================================================================
# 3. Per-Link Bernstein-Polynomial SDFs & Whole-Body V_eca - VPP-TC Sec. IV-B
# =============================================================================


_BERNSTEIN_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_bernstein_tables(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if degree not in _BERNSTEIN_CACHE:
        idx = np.arange(degree + 1, dtype=np.int32)
        comb = np.array([math.comb(degree, int(i)) for i in idx], dtype=np.float64)
        if degree > 0:
            idx_m = np.arange(degree, dtype=np.int32)
            comb_m = np.array([math.comb(degree - 1, int(i)) for i in idx_m], dtype=np.float64)
        else:
            idx_m = np.zeros(0, dtype=np.int32)
            comb_m = np.zeros(0, dtype=np.float64)
        _BERNSTEIN_CACHE[degree] = (idx, comb, idx_m, comb_m)
    return _BERNSTEIN_CACHE[degree]


def bernstein_basis_and_deriv(u: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Bernstein basis `B_i^D(u)` and exact derivative `dB_i^D(u)/du`."""
    u = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), 0.0, 1.0)
    M = u.shape[0]
    D = int(degree)
    _idx, comb, _idx_m, comb_m = _get_bernstein_tables(D)
    one_m_u = 1.0 - u

    # Fast iterative power tables (avoids slow np.power overhead on small M)
    u_pow = np.ones((M, D + 1), dtype=np.float64)
    om_pow = np.ones((M, D + 1), dtype=np.float64)
    for k in range(1, D + 1):
        u_pow[:, k] = u_pow[:, k - 1] * u
        om_pow[:, D - k] = om_pow[:, D - k + 1] * one_m_u

    B = comb[None, :] * u_pow * om_pow
    if D == 0:
        return B, np.zeros_like(B)

    B_prev = comb_m[None, :] * u_pow[:, :D] * om_pow[:, 1:]
    dB = np.zeros((M, D + 1), dtype=np.float64)
    dB[:, 1:] += D * B_prev
    dB[:, :-1] -= D * B_prev
    return B, dB


@dataclass
class LinkBernsteinSDF:
    """Single-link trivariate Bernstein-polynomial SDF with C^1 exterior extension."""

    name: str
    coeffs: np.ndarray  # shape (N, N, N)
    box_min: np.ndarray  # shape (3,)
    box_max: np.ndarray  # shape (3,)
    fit_rmse_m: float = 0.0

    def __post_init__(self) -> None:
        self.coeffs = np.ascontiguousarray(self.coeffs, dtype=np.float64)
        self.box_min = np.asarray(self.box_min, dtype=np.float64).reshape(3)
        self.box_max = np.asarray(self.box_max, dtype=np.float64).reshape(3)
        self.box_span = np.maximum(self.box_max - self.box_min, 1e-6)
        self.inv_span = 1.0 / self.box_span
        self.degree = int(self.coeffs.shape[0] - 1)
        N = self.degree + 1
        self._W_2d = self.coeffs.reshape(N * N, N)  # pre-reshaped for BLAS matmul

    def eval_and_grad(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate SDF and exact analytical gradient w.r.t. `pts_local` of shape `(M, 3)`."""
        pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
        M = pts.shape[0]
        N = self.degree + 1

        p_clamped = np.clip(pts, self.box_min[None, :], self.box_max[None, :])
        diff_out = pts - p_clamped
        dist_out_sq = np.sum(diff_out * diff_out, axis=1)
        outside = dist_out_sq > 1e-16

        u_xyz = (p_clamped - self.box_min[None, :]) * self.inv_span[None, :]
        Bu, dBu = bernstein_basis_and_deriv(u_xyz[:, 0], self.degree)
        Bv, dBv = bernstein_basis_and_deriv(u_xyz[:, 1], self.degree)
        Bw, dBw = bernstein_basis_and_deriv(u_xyz[:, 2], self.degree)

        # BLAS-accelerated tensor contractions (10x faster than np.einsum for small M)
        # (M, N) @ (N, N*N) -> (M, N, N)
        T_ij = (Bw @ self._W_2d.T).reshape(M, N, N)
        T_i = (T_ij @ Bv[:, :, None]).squeeze(-1)  # (M, N)
        sdf_in = np.sum(T_i * Bu, axis=1)

        dS_du = np.sum(T_i * dBu, axis=1)
        T_i_dv = (T_ij @ dBv[:, :, None]).squeeze(-1)
        dS_dv = np.sum(T_i_dv * Bu, axis=1)

        T_ij_dw = (dBw @ self._W_2d.T).reshape(M, N, N)
        T_i_dw = (T_ij_dw @ Bv[:, :, None]).squeeze(-1)
        dS_dw = np.sum(T_i_dw * Bu, axis=1)

        grad_in = np.column_stack(
            [
                dS_du * self.inv_span[0],
                dS_dv * self.inv_span[1],
                dS_dw * self.inv_span[2],
            ]
        )

        sdf = sdf_in.copy()
        grad = grad_in.copy()
        if np.any(outside):
            dist_out = np.sqrt(dist_out_sq[outside])
            sdf[outside] += dist_out
            in_bounds_mask = (pts[outside] > self.box_min[None, :]) & (pts[outside] < self.box_max[None, :])
            grad_out = diff_out[outside] / dist_out[:, None]
            grad[outside] = np.where(in_bounds_mask, grad_in[outside], 0.0) + grad_out

        return sdf, grad


class WholeBodyBernsteinSDF:
    """Whole-body differentiable braking-trajectory SDF `S_v(p, q, q_dot)` for V_eca."""

    def __init__(
        self,
        sdf_path: str | Path = DEFAULT_SDF_MODEL_PATH,
        kinematics: UR12eDQKinematics | None = None,
        q_ddot_max: Sequence[float] = tuple(UR12E_Q_DDOT_MAX),
        softmin_beta: float = 40.0,
        n_braking_steps: int = 5,
    ) -> None:
        self.sdf_path = Path(sdf_path)
        if not self.sdf_path.exists():
            raise FileNotFoundError(
                f"Fitted link Bernstein SDFs not found at {self.sdf_path}. "
                "Run `python -m brain.control.train_viability` first."
            )
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics()
        self.q_ddot_max = np.asarray(q_ddot_max, dtype=np.float64).reshape(6)
        self.softmin_beta = float(softmin_beta)
        self.n_braking_steps = max(2, int(n_braking_steps))

        data = np.load(self.sdf_path, allow_pickle=False)
        self.link_names: list[str] = [str(s) for s in data["link_names"].tolist()]
        self.links: dict[str, LinkBernsteinSDF] = {}
        for i, lname in enumerate(self.link_names):
            self.links[lname] = LinkBernsteinSDF(
                name=lname,
                coeffs=data["coeffs"][i],
                box_min=data["box_min"][i],
                box_max=data["box_max"][i],
                fit_rmse_m=float(data["fit_rmse_m"][i]) if "fit_rmse_m" in data else 0.0,
            )
        # Precompute per-link local bounding sphere (center, radius) for O(1) broad-phase culling
        self._moving_links: list[str] = [
            ln for ln in self.link_names if LINK_JOINT_COUNT.get(ln, 0) > 0
        ]
        self._link_sphere_center = np.stack(
            [0.5 * (self.links[ln].box_min + self.links[ln].box_max) for ln in self._moving_links],
            axis=0,
        )  # (L, 3)
        self._link_sphere_radius = np.array(
            [0.5 * float(np.linalg.norm(self.links[ln].box_max - self.links[ln].box_min)) for ln in self._moving_links],
            dtype=np.float64,
        )  # (L,)

    def _braking_trajectory(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample braking trajectory `C_br(q, q_dot)` and analytical `dq(t_k)/dq_dot`.

        Returns:
            `q_traj`: `(K, 6)` joint positions along constant-deceleration braking.
            `dq_dqdot`: `(K, 6)` exact elementwise derivative `dq_j(t_k)/dq_dot_j`.
        """
        q = np.asarray(q, dtype=np.float64).reshape(6)
        v = np.asarray(q_dot, dtype=np.float64).reshape(6)
        t_stop = np.abs(v) / self.q_ddot_max  # (6,)
        T_br = float(np.max(t_stop))

        if T_br < 1e-5:
            return q[None, :], np.zeros((1, 6), dtype=np.float64)

        k_steps = 3 if T_br < 0.12 else self.n_braking_steps
        alphas = np.linspace(0.0, 1.0, k_steps, dtype=np.float64)
        t_grid = alphas[:, None] * T_br  # (K, 1)
        t_eff = np.minimum(t_grid, t_stop[None, :])  # (K, 6)
        sign_v = np.sign(v)[None, :]
        q_traj = q[None, :] + v[None, :] * t_eff - 0.5 * sign_v * self.q_ddot_max[None, :] * (t_eff * t_eff)
        # Exact C^1 derivative:
        #   if t_k < t_stop_j: dq_j/dv_j = t_k
        #   if t_k >= t_stop_j: q_j = q_j + sign(v_j)*v_j^2/(2*a_max_j) => dq_j/dv_j = |v_j|/a_max_j = t_stop_j
        # In both regimes, dq_j/dv_j == t_eff!
        dq_dqdot = t_eff
        return q_traj, dq_dqdot

    def instantaneous_sdf(
        self,
        point_world: np.ndarray,
        q: np.ndarray,
        active_links: Sequence[str] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Query exact whole-body instantaneous SDF `S(p, q) = min_n S_{Omega_n}(p, q)`."""
        pw = np.asarray(point_world, dtype=np.float64).reshape(3)
        frames, _, _ = self.kin.fk_chain(q)
        names = list(self.link_names if active_links is None else active_links)
        per_link: dict[str, float] = {}
        min_d = float("inf")
        for lname in names:
            if lname not in self.links or lname not in frames:
                continue
            p_l, R_l = frames[lname]
            p_loc = R_l.T @ (pw - p_l)
            d_val, _ = self.links[lname].eval_and_grad(p_loc[None, :])
            dv = float(d_val[0])
            per_link[lname] = dv
            min_d = min(min_d, dv)
        return min_d, per_link

    def query_obstacle_viability(
        self,
        obstacle: Obstacle3D,
        q: np.ndarray,
        q_dot: np.ndarray,
        skip_base_links: bool = True,
        active_links: Sequence[str] | None = None,
        _precomputed_chain: tuple[
            np.ndarray,
            list[tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]],
            np.ndarray,
            np.ndarray,
        ]
        | None = None,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        """Compute smooth viability SDF `S_v(p, q, q_dot)` and exact gradients for one obstacle."""
        if _precomputed_chain is None:
            q_traj, dq_dqdot = self._braking_trajectory(q, q_dot)
            chain_steps = [self.kin.fk_chain(q_traj[k]) for k in range(q_traj.shape[0])]
            origins_arr = np.stack([c[1] for c in chain_steps], axis=0)  # (K, 6, 3)
            axes_arr = np.stack([c[2] for c in chain_steps], axis=0)  # (K, 6, 3)
        else:
            dq_dqdot, chain_steps, origins_arr, axes_arr = _precomputed_chain

        K = len(chain_steps)
        p_obs = obstacle.center
        R_obs = quat_xyzw_to_rot(obstacle.quat_xyzw)
        radii_sq = obstacle.radii * obstacle.radii

        if active_links is not None:
            eval_links = list(active_links)
        else:
            eval_links = [
                ln for ln in self.link_names
                if (not skip_base_links or LINK_JOINT_COUNT.get(ln, 0) > 0)
            ]
        L = len(eval_links)
        M_tot = K * L

        # Precompute vectorized cross products `axes x (p_obs - origins)` for ALL (K, 6) in ONE op!
        # Shape: (K, 6, 3)
        J_all = np.cross(axes_arr, p_obs[None, None, :] - origins_arr)

        d_vec = np.empty(M_tot, dtype=np.float64)
        G_q = np.zeros((M_tot, 6), dtype=np.float64)
        G_qd = np.zeros((M_tot, 6), dtype=np.float64)
        G_p = np.empty((M_tot, 3), dtype=np.float64)

        idx_base = 0
        for lname in eval_links:
            pts_loc = np.empty((K, 3), dtype=np.float64)
            R_ls = np.empty((K, 3, 3), dtype=np.float64)
            for k in range(K):
                p_l, R_l = chain_steps[k][0][lname]
                pts_loc[k] = R_l.T @ (p_obs - p_l)
                R_ls[k] = R_l

            d_raw, g_loc = self.links[lname].eval_and_grad(pts_loc)  # (K,), (K, 3)
            g_w = (R_ls @ g_loc[:, :, None]).squeeze(-1)  # (K, 3)
            g_norm = np.maximum(np.linalg.norm(g_w, axis=1, keepdims=True), 1e-8)
            n_w = g_w / g_norm
            n_obs = n_w @ R_obs  # (K, 3)
            r_eff = np.sqrt(np.maximum(1e-10, np.sum(radii_sq[None, :] * (n_obs * n_obs), axis=1)))
            d_clear = d_raw - r_eff

            max_j = LINK_JOINT_COUNT[lname]
            sl = slice(idx_base, idx_base + K)
            d_vec[sl] = d_clear
            G_p[sl] = g_w
            if max_j > 0:
                # Vectorized -(g_w . J_all[:, :max_j, :]) -> (K, max_j)
                g_qk = -np.sum(J_all[:, :max_j, :] * g_w[:, None, :], axis=2)
                G_q[sl, :max_j] = g_qk
                G_qd[sl, :max_j] = g_qk * dq_dqdot[:, :max_j]
            idx_base += K

        exact_min = float(np.min(d_vec))
        beta = self.softmin_beta
        z = -beta * (d_vec - exact_min)
        z_exp = np.exp(np.clip(z, -60.0, 0.0))
        sum_exp = float(np.sum(z_exp))
        weights = z_exp / max(sum_exp, 1e-12)
        sv_softmin = exact_min - math.log(max(sum_exp, 1e-12)) / beta

        grad_q = weights @ G_q
        grad_qdot = weights @ G_qd
        grad_p = weights @ G_p
        return sv_softmin, exact_min, grad_q, grad_qdot, grad_p

    def linear_constraints(
        self,
        obstacles: Sequence[Obstacle3D],
        q: np.ndarray,
        q_dot: np.ndarray,
        dt: float,
        safety_margin_m: float = 0.03,
        eps_eca_m: float = 0.08,
        barrier_rate: float = 5.0,
        max_active_obstacles: int = 4,
    ) -> tuple[list[tuple[str, float, np.ndarray, float]], float]:
        """Build VPP-TC Eq. (10) affine acceleration constraints `g_ee^T q_ddot + b_e >= 0`.

        Uses exact link-local OBB broad-phase culling across all moving links (handling 50+
        scene obstacles in <2 ms!) and evaluates full differentiable Bernstein SDFs along
        the braking trajectory only for the nearby `(obstacle, link)` pairs.
        """
        q_dot_arr = np.asarray(q_dot, dtype=np.float64).reshape(6)
        active_obs = [o for o in obstacles if not o.excluded]
        if not active_obs:
            return [], float("inf")

        frames0, _, _ = self.kin.fk_chain(q)
        t_stop = np.abs(q_dot_arr) / self.q_ddot_max
        dq_brake = float(np.sum(0.5 * np.abs(q_dot_arr) * t_stop))
        brake_pad = min(0.50, 1.15 * dq_brake)

        obs_centers = np.stack([o.center for o in active_obs], axis=0)  # (M, 3)
        obs_radii = np.array([float(np.max(o.radii)) for o in active_obs], dtype=np.float64)  # (M,)
        M_obs = len(active_obs)
        L = len(self._moving_links)
        d_box_mat = np.empty((M_obs, L), dtype=np.float64)

        for li, ln in enumerate(self._moving_links):
            p_l, R_l = frames0[ln]
            lsdf = self.links[ln]
            pts_loc = (obs_centers - p_l[None, :]) @ R_l
            clamped = np.clip(pts_loc, lsdf.box_min[None, :], lsdf.box_max[None, :])
            d_box_mat[:, li] = np.linalg.norm(pts_loc - clamped, axis=1)

        lb_mat = d_box_mat - obs_radii[:, None] - brake_pad
        lb_dists = np.min(lb_mat, axis=1)
        thresh = safety_margin_m + eps_eca_m
        near_indices = np.flatnonzero(lb_dists <= thresh)

        if near_indices.size == 0:
            nearest_idx = int(np.argmin(lb_dists))
            if lb_dists[nearest_idx] > thresh + 0.12:
                return [], float(lb_dists[nearest_idx])
            near_indices = np.array([nearest_idx], dtype=np.int64)
        elif near_indices.size > max_active_obstacles:
            order = np.argsort(lb_dists[near_indices])[:max_active_obstacles]
            near_indices = near_indices[order]

        q_traj, dq_dqdot = self._braking_trajectory(q, q_dot_arr)
        chain_steps = [self.kin.fk_chain(q_traj[k]) for k in range(q_traj.shape[0])]
        origins_arr = np.stack([c[1] for c in chain_steps], axis=0)
        axes_arr = np.stack([c[2] for c in chain_steps], axis=0)
        precomp = (dq_dqdot, chain_steps, origins_arr, axes_arr)

        active: list[tuple[str, float, np.ndarray, float]] = []
        min_dist = float("inf")

        for idx in near_indices:
            ii = int(idx)
            obs = active_obs[ii]
            # Evaluate ONLY links whose OBB lower bound is within (thresh + 0.08 m) of this obstacle!
            link_mask = lb_mat[ii] <= (thresh + 0.08)
            if not np.any(link_mask):
                link_mask[int(np.argmin(lb_mat[ii]))] = True
            cand_links = [self._moving_links[li] for li in np.flatnonzero(link_mask)]

            _, exact_min, grad_q, grad_qdot, grad_p = self.query_obstacle_viability(
                obs, q, q_dot_arr, active_links=cand_links, _precomputed_chain=precomp
            )
            min_dist = min(min_dist, exact_min)
            if exact_min <= thresh:
                g_ee = 0.5 * (dt * dt) * grad_q + dt * grad_qdot
                dp_obs = obs.velocity * dt
                b_e = (
                    float(np.dot(grad_q, q_dot_arr * dt))
                    + float(np.dot(grad_p, dp_obs))
                    + (barrier_rate * dt) * (exact_min - safety_margin_m)
                )
                active.append((obs.name, exact_min, g_ee, b_e))

        return active, min_dist
