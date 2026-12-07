"""Unit tests for Chen et al. Diffeomorphic Stable SE(3) DQ policy & UR12e singularity CBFs."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from brain.control.dq_cbf_qp import (
    build_ur_singularity_cbfs,
    dq_exp_vec6,
    dq_from_T,
    dq_G_log,
    dq_log_twist,
    dq_log_vec6,
    rate_limited_dq_twist,
    solve_dq_cbf_qp,
)
from brain.control.dq_diffeo_ds import (
    DiffeoSE3DS,
    augment_lie_trajectories,
    demos_rel_to_lie_algebra,
    train_diffeo_ds,
)
from brain.symskill import ur_ik


def test_ur_singularity_cbfs_detect_elbow_wrist_and_shoulder():
    # Near elbow singularity (q3 = 2 deg < 5 deg)
    q_elbow = np.array([-3.0, -1.6, math.radians(2.0), -1.0, 1.57, 0.2], dtype=np.float64)
    cbfs = build_ur_singularity_cbfs(q_elbow)
    names = {c.name for c in cbfs}
    assert "ur_elbow_singularity" in names
    c_e = next(c for c in cbfs if c.name == "ur_elbow_singularity")
    assert c_e.h < 0.0
    assert c_e.grad_q[2] > 0.9

    # Near wrist singularity (q5 = -3 deg)
    q_wrist = np.array([-3.0, -1.6, -1.8, -1.0, -math.radians(3.0), 0.2], dtype=np.float64)
    cbfs_w = build_ur_singularity_cbfs(q_wrist)
    assert any(c.name == "ur_wrist_singularity" and c.h < 0.0 for c in cbfs_w)

    # Safe normal tabletop configuration -> no singularity barriers active
    q_safe = np.array([-3.0, -1.6, -2.0, -1.0, 1.57, 0.2], dtype=np.float64)
    assert build_ur_singularity_cbfs(q_safe) == []


def test_diffeo_analytic_jacobian_matches_autograd_and_preserves_gas():
    torch.manual_seed(0)
    model = DiffeoSE3DS(n_blocks=3, hidden_dim=32, alpha=0.85)
    model.eval()
    z = torch.randn(5, 6, dtype=torch.float32)

    # 1. Exact origin alignment Phi(0) = 0
    y0 = model.phi(torch.zeros(1, 6))
    assert float(torch.linalg.norm(y0)) < 1e-6

    # 2. Analytic batched Jacobian matches PyTorch autograd Jacobian
    y, J_ana = model.phi_and_jacobian(z)
    J_auto = torch.func.vmap(torch.func.jacrev(lambda zi: model.phi(zi.unsqueeze(0)).squeeze(0)))(z)
    assert torch.allclose(J_ana, J_auto, atol=1e-5)

    # 3. Strict Lyapunov decrease dV/dt < 0 everywhere away from origin
    z_dot = model(z)
    y_dot = torch.bmm(J_ana, z_dot.unsqueeze(-1)).squeeze(-1)
    v_dot = torch.sum(y * y_dot, dim=-1) / torch.sqrt(torch.sum(y * y, dim=-1) + model.latent_eps)
    assert bool(torch.all(v_dot < 0.0))


def test_diffeo_non_contractive_curve_training_and_stage1_qp_hook(tmp_path):
    # Generate non-contractive curved SE(3) demos (arcing upward before descending to target)
    rng = np.random.default_rng(123)
    demos = []
    for _ in range(4):
        ts = np.linspace(0.0, 2.0, 35)
        p0 = rng.uniform([-0.10, -0.10, 0.04], [0.10, 0.10, 0.08])
        r0 = rng.uniform(-0.4, 0.4, size=3)
        poses = np.zeros((len(ts), 4, 4), dtype=np.float64)
        for i, s in enumerate(np.linspace(0.0, 1.0, len(ts))):
            # Non-contractive hump in +z mid-trajectory
            p = p0 * (1.0 - s) + np.array([0.0, 0.0, 0.12 * math.sin(math.pi * s)])
            R = Rotation.from_rotvec(r0 * (1.0 - s)).as_matrix()
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = p
            poses[i] = T
        demos.append((ts, poses))

    lie = demos_rel_to_lie_algebra(demos)
    aug = augment_lie_trajectories(lie, n_aug=20, seed=0)
    assert len(aug) == len(lie) + 20
    # Verify augmented trajectories end at exact equilibrium z = 0
    for _ts, z_a, _zd in aug:
        assert float(np.linalg.norm(z_a[-1])) < 1e-10

    model, report = train_diffeo_ds(
        aug, n_blocks=2, hidden_dim=32, max_epochs=40, patience=20, batch_size=64, device="cpu"
    )
    assert report.convergence_rate >= 0.9

    # Save / reload round-trip
    ckpt = tmp_path / "diffeo.pt"
    model.save(ckpt)
    loaded = DiffeoSE3DS.load(ckpt, map_location="cpu")

    # Stage 1 QP integration hook
    vf = loaded.make_world_velocity_field(dt_step=0.05)
    q_cur = np.array([-3.0, -1.6, -2.0, -1.0, 1.57, 0.2], dtype=np.float64)
    T_cur = ur_ik.fk_tcp(q_cur)
    T_des = T_cur.copy()
    T_des[:3, 3] += np.array([0.04, -0.03, 0.02])
    T_des[:3, :3] = Rotation.from_euler("z", 0.2).as_matrix() @ T_cur[:3, :3]

    assert float(np.linalg.norm(vf(dq_from_T(T_des), dq_from_T(T_des)))) < 1e-10
    v_des = rate_limited_dq_twist(dq_from_T(T_cur), dq_from_T(T_des), 0.22, 1.5, 0.05, velocity_field_fn=vf)
    J = ur_ik.jacobian_tcp(q_cur)
    res = solve_dq_cbf_qp(J, v_des, q_cur, 0.05, 0.05, build_ur_singularity_cbfs(q_cur))
    assert res.qp_ok
    assert np.all(np.isfinite(res.dq))


def test_dq_G_log_and_exp_roundtrip():
    rng = np.random.default_rng(9)
    R = Rotation.random(random_state=rng).as_matrix()
    p = rng.normal(size=3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    x = dq_from_T(T)
    z = dq_log_vec6(x)
    x2 = dq_exp_vec6(z)
    assert np.allclose(x, x2, atol=1e-10) or np.allclose(x, -x2, atol=1e-10)
    G = dq_G_log(x)
    assert G.shape == (6, 6)
    assert abs(float(np.linalg.det(G))) > 1e-4
    # Verify dq_log_twist zero at identity
    assert float(np.linalg.norm(dq_log_twist(x, x))) < 1e-10
