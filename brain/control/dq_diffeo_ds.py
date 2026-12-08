"""Diffeomorphic Stable SE(3) Motion Policy in Dual-Quaternion Lie Algebra.

Implements Chen, Bertolin, Adorno & Wilson ("Learning Diffeomorphic Stable SE(3) Motion Policy
from Kinesthetic Demonstrations", Section III, Eqs. 50-64 & Algorithm 1):

  1. Relative dual quaternion:  x_tilde = x_cur^* * x_goal,  z = vec6(log x_tilde) in R^6
  2. Invertible ResNet diffeomorphism:
       Phi_theta(z) = (psi_K o ... o psi_1)(z) - Phi_raw(0),  Phi_theta(0) = 0
       psi_k(u) = u + alpha * W3 tanh(W2 tanh(W1 u + b1) + b2) + b3
     with spectral normalization (||W_i||_2 <= 1) and 0 < alpha < 1 => Lip(h_k) < 1 (global bijection).
  3. Latent globally asymptotically stable (GAS) DS:
       phi(y) = -s * y / sqrt(||y||^2 + eps),   V(y) = sqrt(||y||^2 + eps) - sqrt(eps)
  4. Pullback vector field:
       z_dot = f_theta(z) = J_{Phi_theta}(z)^{-1} phi(Phi_theta(z))
     provably GAS at z = 0 for arbitrary non-contractive curved SE(3) trajectories.
  5. Lie-algebra GP trajectory augmentation (Eqs. 63-64) & variance-balanced loss (Eqs. 53-54).
  6. World-frame velocity adapter (`make_world_velocity_field`) plugging directly into Stage 1
     `dq_cbf_qp.rate_limited_dq_twist` + `solve_dq_cbf_qp` safety filter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from brain.control.dq_cbf_qp import dq_exp_vec6, dq_from_T, dq_log_twist, dq_log_vec6
from brain.control.dq_kinematics import dq_conj, dq_mul


class _InvertibleResBlock(nn.Module):
    """Single 1-Lipschitz invertible residual block psi_k(u) = u + alpha * g_k(u) (Eqs. 57-61)."""

    def __init__(self, dim: int = 6, hidden_dim: int = 64, alpha: float = 0.9) -> None:
        super().__init__()
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1) for global invertibility, got {alpha}")
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.fc1 = spectral_norm(nn.Linear(dim, hidden_dim))
        self.fc2 = spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = spectral_norm(nn.Linear(hidden_dim, dim))
        # Small init so initial diffeomorphism is close to identity (stable early training)
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.xavier_uniform_(layer.weight, gain=0.4)
            nn.init.zeros_(layer.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(self.fc1(u))
        h2 = torch.tanh(self.fc2(h1))
        return u + self.alpha * self.fc3(h2)

    def forward_with_jacobian(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (psi(u), J_psi(u)) analytically in batched form: u (B, 6) -> y (B, 6), J (B, 6, 6)."""
        W1 = self.fc1.weight  # (H, D)
        W2 = self.fc2.weight  # (H, H)
        W3 = self.fc3.weight  # (D, H)

        a1 = F.linear(u, W1, self.fc1.bias)
        h1 = torch.tanh(a1)
        dh1 = 1.0 - h1 * h1  # (B, H)

        a2 = F.linear(h1, W2, self.fc2.bias)
        h2 = torch.tanh(a2)
        dh2 = 1.0 - h2 * h2  # (B, H)

        y = u + self.alpha * F.linear(h2, W3, self.fc3.bias)

        # Chain rule: J_g = W3 @ diag(dh2) @ W2 @ diag(dh1) @ W1
        # Step 1: M1 = diag(dh1) @ W1 -> (B, H, D)
        M1 = dh1.unsqueeze(-1) * W1.unsqueeze(0)
        # Step 2: M2 = W2 @ M1 -> (B, H, D)
        M2 = torch.einsum("ij,bjd->bid", W2, M1)
        # Step 3: M3 = diag(dh2) @ M2 -> (B, H, D)
        M3 = dh2.unsqueeze(-1) * M2
        # Step 4: J_g = W3 @ M3 -> (B, D, D)
        J_g = torch.einsum("oj,bjd->bod", W3, M3)
        eye = torch.eye(self.dim, dtype=u.dtype, device=u.device).unsqueeze(0)
        return y, eye + self.alpha * J_g


class DiffeoSE3DS(nn.Module):
    """Globally asymptotically stable diffeomorphic SE(3) motion policy on dual-quaternion Lie algebra."""

    def __init__(
        self,
        *,
        n_blocks: int = 4,
        hidden_dim: int = 64,
        alpha: float = 0.9,
        latent_eps: float = 1e-3,
        init_speed: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_blocks = int(n_blocks)
        self.hidden_dim = int(hidden_dim)
        self.alpha = float(alpha)
        self.latent_eps = float(latent_eps)
        self.blocks = nn.ModuleList(
            [_InvertibleResBlock(6, hidden_dim=hidden_dim, alpha=alpha) for _ in range(n_blocks)]
        )
        # Positive learnable latent speed scale s = softplus(log_speed) > 0 preserves GAS proof
        self.log_speed = nn.Parameter(
            torch.tensor(math.log(math.expm1(max(init_speed, 1e-3))), dtype=torch.float32)
        )

    def latent_speed(self) -> torch.Tensor:
        return F.softplus(self.log_speed) + 1e-4

    def phi_raw(self, z: torch.Tensor) -> torch.Tensor:
        u = z
        for blk in self.blocks:
            u = blk(u)
        return u

    def phi(self, z: torch.Tensor) -> torch.Tensor:
        """Origin-aligned diffeomorphism Phi_theta(z) = Psi(z) - Psi(0) (Eq. 52)."""
        zero = torch.zeros((1, 6), dtype=z.dtype, device=z.device)
        return self.phi_raw(z) - self.phi_raw(zero)

    def phi_and_jacobian(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (Phi_theta(z), J_{Phi_theta}(z)) in one analytical batched forward pass."""
        u = z
        J = torch.eye(6, dtype=z.dtype, device=z.device).unsqueeze(0).expand(z.shape[0], 6, 6)
        for blk in self.blocks:
            u, J_blk = blk.forward_with_jacobian(u)
            J = torch.bmm(J_blk, J)
        zero = torch.zeros((1, 6), dtype=z.dtype, device=z.device)
        y = u - self.phi_raw(zero)
        return y, J

    def latent_ds(self, y: torch.Tensor) -> torch.Tensor:
        """Latent GAS dynamics phi(y) = -s * y / sqrt(||y||^2 + eps) (Eq. 55)."""
        denom = torch.sqrt(torch.sum(y * y, dim=-1, keepdim=True) + self.latent_eps)
        return -self.latent_speed() * y / denom

    def lyapunov(self, z: torch.Tensor) -> torch.Tensor:
        """Lyapunov function V(z) = sqrt(||Phi_theta(z)||^2 + eps) - sqrt(eps) >= 0."""
        y = self.phi(z)
        return torch.sqrt(torch.sum(y * y, dim=-1) + self.latent_eps) - math.sqrt(self.latent_eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate pullback vector field z_dot = J_{Phi}(z)^{-1} phi(Phi(z)) (Eq. 51)."""
        y, J = self.phi_and_jacobian(z)
        y_dot = self.latent_ds(y)
        z_dot = torch.linalg.solve(J, y_dot.unsqueeze(-1)).squeeze(-1)
        return z_dot

    @torch.no_grad()
    def predict_z_dot(self, z_np: np.ndarray) -> np.ndarray:
        """Fast single-state numpy inference: z (6,) -> z_dot (6,)."""
        self.eval()
        dev = next(self.parameters()).device
        z_t = torch.as_tensor(np.asarray(z_np, dtype=np.float32).reshape(1, 6), device=dev)
        return self.forward(z_t)[0].detach().cpu().numpy().astype(np.float64)

    def make_world_velocity_field(self, *, dt_step: float = 0.05):
        """Return Stage 1 `velocity_field_fn(x_cur_dq, x_des_dq) -> twist_world(6)` (Algorithm 1).

        Operates in the fixed goal frame `x_rel = x_des^* * x_cur` (`p_rel = R_des^T (p_cur - p_des)`),
        so rotation of `x_cur` never injects a spurious `-omega x (p_des - p_cur)` orbital swing
        into world linear velocity at large orientation errors (up to pi rad):
          x_rel = x_des^* * x_cur
          z = vec6(log x_rel)
          z_dot = f_theta(z)
          x_next = x_des * exp(z + z_dot * eps)
          twist_world = dq_log_twist(x_cur, x_next) / eps
        """
        dt = max(float(dt_step), 1e-4)

        def _field(x_cur_dq: np.ndarray, x_des_dq: np.ndarray) -> np.ndarray:
            x_rel = dq_mul(dq_conj(x_des_dq), x_cur_dq)
            z = dq_log_vec6(x_rel)
            z_norm = float(np.linalg.norm(z))
            if z_norm < 1e-10:
                return np.zeros(6, dtype=np.float64)
            z_dot = self.predict_z_dot(z)
            zd_norm = float(np.linalg.norm(z_dot))
            if zd_norm < 1e-12:
                return np.zeros(6, dtype=np.float64)
            # Positive scalar time-reparameterization preserves exact GAS streamlines
            # (dV/dt = gamma(z) * grad(V)^T f_theta(z) < 0 for all gamma(z) > 0) while keeping
            # commanded speed responsive down to the 5 mm handover (prevents stall near eps).
            target_rate = z_norm / dt
            if zd_norm < target_rate:
                z_dot = z_dot * (target_rate / zd_norm)
                zd_norm = target_rate
            # Evaluate the exact tangent differential via an infinitesimal step `eps` so
            # large rotation errors (up to pi rad) never incur finite-step screw-arc distortion.
            eps = min(1e-3, 1e-2 / max(zd_norm, 1e-6), 0.1 * z_norm / max(zd_norm, 1e-6))
            x_rel_next = dq_exp_vec6(z + z_dot * eps)
            x_next = dq_mul(x_des_dq, x_rel_next)
            return dq_log_twist(x_cur_dq, x_next) / max(eps, 1e-9)

        return _field

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "n_blocks": self.n_blocks,
                    "hidden_dim": self.hidden_dim,
                    "alpha": self.alpha,
                    "latent_eps": self.latent_eps,
                },
                "state_dict": self.state_dict(),
                "meta": meta or {},
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> DiffeoSE3DS:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            n_blocks=cfg["n_blocks"],
            hidden_dim=cfg["hidden_dim"],
            alpha=cfg["alpha"],
            latent_eps=cfg["latent_eps"],
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


def demos_rel_to_lie_algebra(
    demos: list[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert target-relative demos (times, T_rel = T_goal^{-1} T_cur) to (times, z, z_dot).

    Uses the fixed goal-frame relative pose `x_rel = x_des^* * x_cur = T_rel` so world
    translation evolves as `p_cur_dot = R_des @ p_rel_dot` with zero `-omega x p` coupling.
    Returns list of (times (T,), z (T, 6), z_dot (T, 6)).
    """
    out = []
    for ts, T_rel_arr in demos:
        ts_a = np.asarray(ts, dtype=np.float64)
        T_arr = np.asarray(T_rel_arr, dtype=np.float64)
        if len(ts_a) < 4:
            continue
        z = np.zeros((len(ts_a), 6), dtype=np.float64)
        for i in range(len(ts_a)):
            z[i] = dq_log_vec6(dq_from_T(T_arr[i]))
        # Ensure exact zero at final equilibrium (Eq. 62 goal alignment)
        z = z - z[-1:]
        # Strictly increasing timestamps for gradient
        dt_diff = np.diff(ts_a)
        if np.any(dt_diff <= 0.0):
            ts_a = np.linspace(0.0, max(float(ts_a[-1] - ts_a[0]), 0.05 * len(ts_a)), len(ts_a))
        z_dot = np.gradient(z, ts_a, axis=0)
        out.append((ts_a, z, z_dot))
    return out


def augment_lie_trajectories(
    lie_demos: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_aug: int = 100,
    sigma_0r: float = math.radians(2.0),
    sigma_0t: float = 0.02,
    sigma_sr: float = math.radians(1.0),
    sigma_st: float = 0.01,
    length_scale: float = 0.50,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Lie-algebra GP trajectory augmentation (Chen et al. Section III-E, Eqs. 63-64)."""
    if not lie_demos:
        return []
    rng = np.random.default_rng(seed)
    A0 = np.array([sigma_0r, sigma_0r, sigma_0r, sigma_0t, sigma_0t, sigma_0t], dtype=np.float64)
    As = np.array([sigma_sr, sigma_sr, sigma_sr, sigma_st, sigma_st, sigma_st], dtype=np.float64)

    augmented: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = list(lie_demos)
    for k_aug in range(n_aug):
        ts, z, _z_dot = lie_demos[k_aug % len(lie_demos)]
        T_len = len(ts)
        # Normalized arc-length s in [0, 1] (Eq. 63)
        ds = np.linalg.norm(np.diff(z, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        total = float(cum[-1])
        s = cum / total if total > 1e-12 else np.linspace(0.0, 1.0, T_len)

        # Initial pose offset n_0[k] = 0.5 * (1 + cos(pi * s)) * g_0
        W0 = 0.5 * (1.0 + np.cos(math.pi * s))[:, None]
        g0 = rng.normal(0.0, 1.0, size=(1, 6)) * A0[None, :]
        n0 = W0 * g0

        # Smooth RBF-GP mid-trajectory offset n_s[k] = sin(pi * s) * A_s * g_s[k] (Eq. 64)
        diff_s = s[:, None] - s[None, :]
        K_rbf = np.exp(-0.5 * (diff_s / max(length_scale, 1e-3)) ** 2) + 1e-6 * np.eye(T_len)
        L_chol = np.linalg.cholesky(K_rbf)
        gs = L_chol @ rng.normal(0.0, 1.0, size=(T_len, 6))
        Ws = np.sin(math.pi * s)[:, None]
        ns = Ws * (gs * As[None, :])

        z_aug = z + n0 + ns
        z_aug[-1] = 0.0
        z_dot_aug = np.gradient(z_aug, ts, axis=0)
        augmented.append((ts, z_aug, z_dot_aug))
    return augmented


def compute_balanced_loss_weights(z_dot: np.ndarray) -> np.ndarray:
    """Normalized diagonal weight matrix W balancing rot/trans mean-square velocities (Eqs. 53-54)."""
    ms_r = float(np.mean(np.sum(z_dot[:, :3] ** 2, axis=1)))
    ms_t = float(np.mean(np.sum(z_dot[:, 3:] ** 2, axis=1)))
    wr = 3.0 / max(ms_r, 1e-8)
    wt = 3.0 / max(ms_t, 1e-8)
    w_diag = np.array([wr, wr, wr, wt, wt, wt], dtype=np.float64)
    return (6.0 / float(np.sum(w_diag))) * w_diag


@dataclass
class DiffeoTrainReport:
    epochs_run: int
    best_val_loss: float
    train_loss: float
    convergence_rate: float
    mean_final_err: float
    weights_diag: list[float]


def train_diffeo_ds(
    lie_demos: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_blocks: int = 4,
    hidden_dim: int = 64,
    alpha: float = 0.9,
    latent_eps: float = 1e-3,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 128,
    max_epochs: int = 400,
    patience: int = 60,
    seed: int = 0,
    device: str | None = None,
) -> tuple[DiffeoSE3DS, DiffeoTrainReport]:
    """Train DiffeoSE3DS with Adam + ReduceLROnPlateau + early stopping (Section IV-B)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lie_demos))
    n_val = max(1, int(0.15 * len(lie_demos)))
    val_idx = set(perm[:n_val].tolist())
    tr_z, tr_zd, va_z, va_zd = [], [], [], []
    for i, (_ts, z, zd) in enumerate(lie_demos):
        # Drop stationary tail points near exact equilibrium
        keep = np.linalg.norm(z, axis=1) > 1e-4
        if not np.any(keep):
            continue
        if i in val_idx:
            va_z.append(z[keep])
            va_zd.append(zd[keep])
        else:
            tr_z.append(z[keep])
            tr_zd.append(zd[keep])
    if not tr_z:
        tr_z, tr_zd = va_z, va_zd
    if not va_z:
        va_z, va_zd = tr_z, tr_zd

    Z_tr = np.concatenate(tr_z, axis=0)
    Zd_tr = np.concatenate(tr_zd, axis=0)
    Z_va = np.concatenate(va_z, axis=0)
    Zd_va = np.concatenate(va_zd, axis=0)

    w_diag = compute_balanced_loss_weights(Zd_tr)
    W_t = torch.as_tensor(w_diag, dtype=torch.float32, device=dev)

    # Initialize speed scale from median demonstrated Lie-algebra speed
    init_speed = float(np.median(np.linalg.norm(Zd_tr, axis=1)))
    model = DiffeoSE3DS(
        n_blocks=n_blocks,
        hidden_dim=hidden_dim,
        alpha=alpha,
        latent_eps=latent_eps,
        init_speed=max(init_speed, 0.1),
    ).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(10, patience // 4)
    )

    Z_tr_t = torch.as_tensor(Z_tr, dtype=torch.float32, device=dev)
    Zd_tr_t = torch.as_tensor(Zd_tr, dtype=torch.float32, device=dev)
    Z_va_t = torch.as_tensor(Z_va, dtype=torch.float32, device=dev)
    Zd_va_t = torch.as_tensor(Zd_va, dtype=torch.float32, device=dev)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    last_tr = float("inf")
    epochs_run = 0

    n_tr = Z_tr_t.shape[0]
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        idx_perm = torch.randperm(n_tr, device=dev)
        tr_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            b_idx = idx_perm[start : start + batch_size]
            pred = model(Z_tr_t[b_idx])
            diff = pred - Zd_tr_t[b_idx]
            loss = torch.mean(torch.sum(diff * diff * W_t, dim=-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_sum += float(loss.item())
            n_batches += 1
        last_tr = tr_sum / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            v_pred = model(Z_va_t)
            v_diff = v_pred - Zd_va_t
            v_loss = float(torch.mean(torch.sum(v_diff * v_diff * W_t, dim=-1)).item())
        sched.step(v_loss)
        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Rollout convergence check on validation starts (Algorithm 1)
    conv_ok = 0
    final_errs = []
    val_demos = [lie_demos[i] for i in sorted(val_idx)]
    for ts, z, _zd in val_demos[:20]:
        zc = z[0].copy()
        dur = max(float(ts[-1] - ts[0]), 1.0)
        dt_sim = 0.02
        n_steps = int(min(1500, (3.0 * dur) / dt_sim))
        for _ in range(n_steps):
            if float(np.linalg.norm(zc)) < 1e-3:
                break
            zc = zc + model.predict_z_dot(zc) * dt_sim
        err = float(np.linalg.norm(zc))
        final_errs.append(err)
        if err < 0.01:
            conv_ok += 1

    conv_rate = conv_ok / max(len(final_errs), 1)
    return model, DiffeoTrainReport(
        epochs_run=epochs_run,
        best_val_loss=best_val,
        train_loss=last_tr,
        convergence_rate=conv_rate,
        mean_final_err=float(np.mean(final_errs)) if final_errs else 0.0,
        weights_diag=[round(float(x), 4) for x in w_diag],
    )
