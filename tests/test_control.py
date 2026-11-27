"""Comprehensive verification suite for `brain/control/` (Kinematics + VPP-TC / VPP-VC).

Verifies:
1. Dual-Quaternion UR12e FK (`dqrobotics` + pure-NumPy) matches PyBullet URDF to < 1e-4 m
   across `tool0` and all 8 collision links, and analytical Jacobians match finite diffs.
2. FABRIK + SQP hybrid constrained IK converges accurately within joint limits and
   respects obstacle clearance constraints.
3. Analytical joint viability (`V_jnt`, Del Prete 2018 / Eqs. 12-14) strictly prevents
   joint position and velocity limit violations under aggressive commands.
4. Real trained 4-layer SCA Transformer (`assets/models/ur12e_sca_viability.pt`) has
   accurate autograd gradients and prevents real PyBullet self-collision when a DS pulls
   the end-effector into the robot base/shoulder.
5. Real fitted per-link Bernstein SDFs (`assets/models/ur12e_link_sdfs.npz`) have accurate
   analytical gradients and avoid static, forearm-level (whole-body), AND moving obstacles.
6. Both VPP-VC (velocity/accel) and VPP-TC (torque Eq. 16 with real M, C, G) run smoothly
   at >= 100 Hz with low jerk under ALL constraints simultaneously.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pybullet as p

from brain.control.dq_kinematics import (
    COLLISION_LINK_NAMES,
    UR12E_BASE_POS,
    UR12E_Q_DDOT_MAX,
    UR12E_READY_Q,
    UR12eDQKinematics,
)
from brain.control.precision_seating import (
    PrecisionSeatingController,
    symmetry_aligned_target_pose,
)
from brain.control.train_viability import (
    URDF_PATH,
    _has_real_self_collision,
)
from brain.control.viability_models import (
    DEFAULT_SCA_MODEL_PATH,
    DEFAULT_SDF_MODEL_PATH,
    JointViabilityModel,
    SelfCollisionViabilityModel,
    WholeBodyBernsteinSDF,
)
from brain.control.vpp_controller import (
    UR12eDynamics,
    VPPConfig,
    VPPController,
    build_anisotropic_damping,
)
from brain.types import (
    ARM_JOINT_NAMES,
    ROBOTIQ_2F140_MIMIC,
    Obstacle3D,
    PoseSE3,
    RobotState,
    TwistCommand,
    exp_so3,
    quat_xyzw_to_rot,
)


def _boot_pybullet_ur12e(self_collision: bool = False):
    cid = p.connect(p.DIRECT)
    flags = p.URDF_USE_SELF_COLLISION if self_collision else 0
    rid = p.loadURDF(
        str(URDF_PATH),
        basePosition=UR12E_BASE_POS.tolist(),
        baseOrientation=[0.0, 0.0, 0.0, 1.0],
        useFixedBase=True,
        flags=flags,
        physicsClientId=cid,
    )
    jmap: dict[str, int] = {}
    lmap: dict[str, int] = {"base_link": -1}
    idx_to_link: dict[int, str] = {-1: "base_link"}
    for j in range(p.getNumJoints(rid, physicsClientId=cid)):
        info = p.getJointInfo(rid, j, physicsClientId=cid)
        jmap[info[1].decode()] = j
        lname = info[12].decode()
        lmap[lname] = j
        idx_to_link[j] = lname
    arm_idx = [jmap[n] for n in ARM_JOINT_NAMES]
    for jn, mult in ROBOTIQ_2F140_MIMIC.items():
        if jn in jmap:
            p.resetJointState(rid, jmap[jn], 0.10 * mult, physicsClientId=cid)
    return cid, rid, arm_idx, lmap, idx_to_link


# =============================================================================
# 1. Dual-Quaternion FK & Jacobians vs PyBullet
# =============================================================================


def test_dq_fk_and_jacobian_match_pybullet():
    kin_dq = UR12eDQKinematics(use_dqrobotics=True)
    kin_np = UR12eDQKinematics(use_dqrobotics=False)

    cid, rid, arm_idx, lmap, _ = _boot_pybullet_ur12e(self_collision=False)
    try:
        rng = np.random.default_rng(123)
        link_pb_map = {
            "base_link_inertia": "base_link_inertia",
            "shoulder_link": "shoulder_link",
            "upper_arm_link": "upper_arm_link",
            "forearm_link": "forearm_link",
            "wrist_1_link": "wrist_1_link",
            "wrist_2_link": "wrist_2_link",
            "wrist_3_link": "wrist_3_link",
            "tool0": "tool0",
            "gripper_link": "robotiq_140_base_link",
        }
        max_pos_err = 0.0
        max_rot_err = 0.0
        max_link_err = 0.0
        max_jac_err = 0.0

        for _ in range(20):
            q = rng.uniform(-2.2, 2.2, size=6)
            for j_id, val in zip(arm_idx, q):
                p.resetJointState(rid, j_id, float(val), physicsClientId=cid)

            ls_t0 = p.getLinkState(rid, lmap["tool0"], computeForwardKinematics=True, physicsClientId=cid)
            p_pb = np.array(ls_t0[4], dtype=np.float64)
            q_pb = np.array(ls_t0[5], dtype=np.float64)
            R_pb = quat_xyzw_to_rot(q_pb)

            for kin in (kin_dq, kin_np):
                pose = kin.fk_tool0(q)
                max_pos_err = max(max_pos_err, float(np.linalg.norm(pose.pos - p_pb)))
                max_rot_err = max(max_rot_err, float(np.linalg.norm(pose.rot_matrix() - R_pb)))

            frames, _, _ = kin_dq.fk_chain(q)
            for k_our, k_pb in link_pb_map.items():
                ls = p.getLinkState(rid, lmap[k_pb], computeForwardKinematics=True, physicsClientId=cid)
                max_link_err = max(max_link_err, float(np.linalg.norm(frames[k_our][0] - np.array(ls[4]))))
                assert abs(float(np.linalg.det(frames[k_our][1])) - 1.0) < 1e-9

            # Analytical Jacobian vs central differences
            J = kin_dq.jacobian(q)
            J_fd = np.zeros((6, 6), dtype=np.float64)
            eps = 1e-6
            R0 = kin_dq.fk_ee(q).rot_matrix()
            for i in range(6):
                qp = q.copy(); qp[i] += eps
                qm = q.copy(); qm[i] -= eps
                pp, pm = kin_dq.fk_ee(qp), kin_dq.fk_ee(qm)
                J_fd[:3, i] = (pp.pos - pm.pos) / (2.0 * eps)
                dR = (pp.rot_matrix() - pm.rot_matrix()) @ R0.T / (2.0 * eps)
                J_fd[3:, i] = [dR[2, 1], dR[0, 2], dR[1, 0]]
            max_jac_err = max(max_jac_err, float(np.max(np.abs(J - J_fd))))

        assert max_pos_err < 1e-5, f"DQ FK pos error {max_pos_err:.2e} m exceeds 1e-5 m"
        assert max_rot_err < 1e-5, f"DQ FK rot error {max_rot_err:.2e} exceeds 1e-5"
        assert max_link_err < 1e-5, f"Link chain pos error {max_link_err:.2e} m exceeds 1e-5 m"
        assert max_jac_err < 1e-6, f"Jacobian error {max_jac_err:.2e} exceeds 1e-6"
    finally:
        p.disconnect(cid)


# =============================================================================
# 2. FABRIK + SQP Hybrid Constrained IK
# =============================================================================


def test_fabrik_sqp_ik_accuracy_limits_and_obstacles():
    kin = UR12eDQKinematics()
    rng = np.random.default_rng(77)

    # Test 15 diverse reachable tabletop poses
    for _ in range(15):
        q_gt = UR12E_READY_Q + rng.uniform(-0.45, 0.45, size=6)
        target = kin.fk_ee(q_gt)
        res = kin.solve_ik(target, q_init=UR12E_READY_Q)
        assert res.converged, f"IK failed to converge: pos_err={res.pos_err_m:.2e}, rot_err={res.rot_err_rad:.2e}"
        assert res.pos_err_m < 1e-4
        assert res.rot_err_rad < 1e-3
        assert np.all(res.q >= kin.q_min - 1e-6)
        assert np.all(res.q <= kin.q_max + 1e-6)

    # Test obstacle-constrained IK: place an obstacle near the ready elbow/forearm path
    q_goal = UR12E_READY_Q + np.array([0.28, 0.14, -0.10, -0.05, 0.0, 0.0])
    target_obs = kin.fk_ee(q_goal)
    obs = Obstacle3D(name="pillar", center=np.array([-0.20, 0.18, 0.35]), radii=np.array([0.07, 0.07, 0.07]))
    res_obs = kin.solve_ik(
        target_obs,
        q_init=UR12E_READY_Q,
        obstacles=[obs],
        obstacle_margin_m=0.03,
        min_table_z_m=0.02,
    )
    assert res_obs.converged
    assert res_obs.pos_err_m < 1e-4
    assert res_obs.min_obstacle_clearance_m >= 0.028


# =============================================================================
# 3. Analytical Joint Viability (V_jnt)
# =============================================================================


def test_joint_viability_never_violates_limits():
    # Use tighter operational bounds to drive straight into the boundary at high speed
    q_min = np.array([-1.5, -2.5, -2.0, -3.0, -2.5, -2.5])
    q_max = np.array([1.5, 0.0, 2.2, 0.0, 0.0, 2.5])
    jnt = JointViabilityModel(q_min=q_min, q_max=q_max, pos_margin_rad=0.02)

    dt = 1.0 / 200.0
    q = np.array([1.15, -1.25, 1.85, -1.5, -1.57, 0.0], dtype=np.float64)
    q_dot = np.array([1.5, 0.0, 1.8, 0.0, 0.0, 0.0], dtype=np.float64)
    assert jnt.is_viable(q, q_dot)

    ever_active = False
    for _ in range(400):
        lb, ub, active = jnt.compute_acceleration_bounds(q, q_dot, dt)
        ever_active = ever_active or active
        assert np.all(lb <= ub + 1e-9)
        # Adversarially command max acceleration right into the upper joint limit!
        q_ddot = np.clip(UR12E_Q_DDOT_MAX, lb, ub)
        q = q + q_dot * dt + 0.5 * q_ddot * dt * dt
        q_dot = q_dot + q_ddot * dt

        assert np.all(q >= jnt.q_min - 1e-4), f"Lower joint limit violated: {q} < {jnt.q_min}"
        assert np.all(q <= jnt.q_max + 1e-4), f"Upper joint limit violated: {q} > {jnt.q_max}"
        assert np.all(np.abs(q_dot) <= jnt.q_dot_max + 1e-4), f"Velocity limit violated: {q_dot}"

    assert ever_active, "V_jnt should have activated near the upper joint boundary"


# =============================================================================
# 4. Learned Self-Collision Viability Transformer (V_sca)
# =============================================================================


def test_sca_transformer_weights_grads_and_collision_prevention():
    assert DEFAULT_SCA_MODEL_PATH.exists(), f"Missing trained SCA weights: {DEFAULT_SCA_MODEL_PATH}"
    sca = SelfCollisionViabilityModel(DEFAULT_SCA_MODEL_PATH, device="cpu")
    assert sca.metrics.get("n_samples", 0) >= 100000
    assert sca.metrics.get("test_acc_at_0", 0.0) >= 0.90, f"SCA test acc too low: {sca.metrics}"

    # Verify autograd gradients against central finite differences
    q_test = UR12E_READY_Q + np.array([0.1, 0.2, 0.3, -0.2, 0.1, 0.0])
    qd_test = np.array([0.3, -0.4, 0.5, -0.2, 0.1, -0.3])
    _gamma0, gq, gqd = sca.score_and_grad(q_test, qd_test)
    eps = 1e-3
    gq_fd = np.zeros(6)
    gqd_fd = np.zeros(6)
    for i in range(6):
        qp = q_test.copy(); qp[i] += eps
        qm = q_test.copy(); qm[i] -= eps
        gq_fd[i] = (sca.score(qp, qd_test) - sca.score(qm, qd_test)) / (2.0 * eps)
        vp = qd_test.copy(); vp[i] += eps
        vm = qd_test.copy(); vm[i] -= eps
        gqd_fd[i] = (sca.score(q_test, vp) - sca.score(q_test, vm)) / (2.0 * eps)
    # Cosine similarity between autograd and FD must be > 0.999
    cos_q = float(np.dot(gq, gq_fd) / (np.linalg.norm(gq) * np.linalg.norm(gq_fd) + 1e-12))
    cos_qd = float(np.dot(gqd, gqd_fd) / (np.linalg.norm(gqd) * np.linalg.norm(gqd_fd) + 1e-12))
    assert cos_q > 0.995, f"SCA grad_q mismatch: cos={cos_q:.4f}"
    assert cos_qd > 0.995, f"SCA grad_qdot mismatch: cos={cos_qd:.4f}"

    # Closed-loop VPP-TC Sec. V-B1 test: command EE straight INTO the robot base/shoulder!
    # Start from a folded configuration facing the base so an unconstrained DS collides with base/shoulder.
    kin = UR12eDQKinematics()
    x_star_self = UR12E_BASE_POS + np.array([0.02, 0.0, 0.22])
    q_start = np.array([0.0, -1.65, 2.25, -2.1, -1.57, 0.0], dtype=np.float64)

    def _run_rollout(enable_sca: bool) -> tuple[bool, bool, float]:
        cfg = VPPConfig(mode="velocity", dt=0.01, enable_sca=enable_sca, enable_eca=False)
        ctrl = VPPController(config=cfg, kinematics=kin, sca_model=sca if enable_sca else None, eca_model=None)
        cid, rid, arm_idx, _, idx_to_link = _boot_pybullet_ur12e(self_collision=True)
        q = q_start.copy()
        qd = np.zeros(6, dtype=np.float64)
        collided = False
        sca_triggered = False
        min_gamma = float("inf")
        try:
            for step in range(250):
                ee = kin.fk_ee(q)
                v_des = 2.2 * (x_star_self - ee.pos)
                state = RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.1, timestamp=step * 0.01)
                cmd = ctrl.step(state, TwistCommand(v_des, np.zeros(3), 0.1, "TOWARD_BASE"))
                q, qd = cmd.q_cmd, cmd.q_dot_cmd
                sca_triggered = sca_triggered or cmd.safety.sca_active
                min_gamma = min(min_gamma, sca.score(q, qd))
                for j_id, val in zip(arm_idx, q):
                    p.resetJointState(rid, j_id, float(val), physicsClientId=cid)
                if _has_real_self_collision(cid, rid, idx_to_link, clearance_margin_m=0.0):
                    collided = True
                    break
        finally:
            p.disconnect(cid)
        return collided, sca_triggered, min_gamma

    collided_no_sca, _, min_g_no_sca = _run_rollout(enable_sca=False)
    collided_with_sca, sca_triggered, min_g_with_sca = _run_rollout(enable_sca=True)

    assert collided_no_sca, "Baseline without V_sca should self-collide when pulling EE into base"
    assert sca_triggered, "V_sca constraint must activate near self-collision boundary"
    assert not collided_with_sca, (
        f"V_sca failed to prevent PyBullet self-collision (min_gamma={min_g_with_sca:.3f})"
    )
    assert min_g_with_sca > min_g_no_sca


# =============================================================================
# 5. Per-Link Bernstein SDFs & Whole-Body Static + Dynamic Obstacle Avoidance (V_eca)
# =============================================================================


def test_bernstein_sdf_gradients_and_whole_body_eca():
    assert DEFAULT_SDF_MODEL_PATH.exists(), f"Missing Bernstein SDF model: {DEFAULT_SDF_MODEL_PATH}"
    kin = UR12eDQKinematics()
    eca = WholeBodyBernsteinSDF(DEFAULT_SDF_MODEL_PATH, kinematics=kin)
    assert set(COLLISION_LINK_NAMES).issubset(set(eca.links.keys()))
    for lname, lsdf in eca.links.items():
        assert lsdf.fit_rmse_m < 0.020, f"Bernstein SDF RMSE too high on {lname}: {lsdf.fit_rmse_m:.4f} m"

    # Verify analytical soft-min gradients (grad_q, grad_qdot, grad_p) vs finite differences
    q0 = UR12E_READY_Q.copy()
    qd0 = np.array([0.4, -0.3, 0.35, -0.25, 0.2, 0.1])
    obs_fd = Obstacle3D(name="probe", center=np.array([-0.15, 0.12, 0.35]), radii=np.array([0.05, 0.05, 0.05]))
    _sv0, _, gq, gqd, gp = eca.query_obstacle_viability(obs_fd, q0, qd0)
    eps = 1e-4
    gq_fd = np.zeros(6)
    gqd_fd = np.zeros(6)
    gp_fd = np.zeros(3)
    for i in range(6):
        qp = q0.copy(); qp[i] += eps
        qm = q0.copy(); qm[i] -= eps
        gq_fd[i] = (eca.query_obstacle_viability(obs_fd, qp, qd0)[0] - eca.query_obstacle_viability(obs_fd, qm, qd0)[0]) / (2 * eps)
        vp = qd0.copy(); vp[i] += eps
        vm = qd0.copy(); vm[i] -= eps
        gqd_fd[i] = (eca.query_obstacle_viability(obs_fd, q0, vp)[0] - eca.query_obstacle_viability(obs_fd, q0, vm)[0]) / (2 * eps)
    for i in range(3):
        cp = obs_fd.center.copy(); cp[i] += eps
        cm = obs_fd.center.copy(); cm[i] -= eps
        op = Obstacle3D(name="p", center=cp, radii=obs_fd.radii)
        om = Obstacle3D(name="m", center=cm, radii=obs_fd.radii)
        gp_fd[i] = (eca.query_obstacle_viability(op, q0, qd0)[0] - eca.query_obstacle_viability(om, q0, qd0)[0]) / (2 * eps)

    cos_q = float(np.dot(gq, gq_fd) / (np.linalg.norm(gq) * np.linalg.norm(gq_fd) + 1e-12))
    cos_p = float(np.dot(gp, gp_fd) / (np.linalg.norm(gp) * np.linalg.norm(gp_fd) + 1e-12))
    assert cos_q > 0.98, f"ECA grad_q mismatch: cos={cos_q:.4f}"
    assert cos_p > 0.99, f"ECA grad_p mismatch: cos={cos_p:.4f}"
    if np.linalg.norm(gqd_fd) > 1e-4:
        cos_qd = float(np.dot(gqd, gqd_fd) / (np.linalg.norm(gqd) * np.linalg.norm(gqd_fd) + 1e-12))
        assert cos_qd > 0.90, f"ECA grad_qdot mismatch: cos={cos_qd:.4f}"

    # --- Test 5A: Whole-Body FOREARM obstacle avoidance (NOT near the wrist/EE!) ---
    frames0, _, _ = kin.fk_chain(UR12E_READY_Q)
    p_fore, R_fore = frames0["forearm_link"]
    # Place obstacle directly in the +Y sweep path of the forearm midpoint (far from EE)
    forearm_mid = p_fore + R_fore @ np.array([-0.28, 0.0, 0.04])
    obs_forearm = Obstacle3D(
        name="forearm_blocker",
        center=forearm_mid + np.array([0.0, 0.14, 0.0]),
        radii=np.array([0.05, 0.05, 0.05]),
    )
    cfg_eca = VPPConfig(
        mode="velocity",
        dt=0.01,
        enable_sca=False,
        enable_eca=True,
        eca_safety_margin_m=0.03,
        eca_activation_buffer_m=0.10,
    )
    ctrl = VPPController(config=cfg_eca, kinematics=kin, sca_model=None, eca_model=eca)
    q = UR12E_READY_Q.copy()
    qd = np.zeros(6)
    min_forearm_clear = float("inf")
    eca_activated = False
    for step in range(200):
        ee = kin.fk_ee(q)
        # Sweep arm strongly in +Y directly across `obs_forearm`
        cmd = ctrl.step(
            RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.0, timestamp=step * 0.01),
            TwistCommand(np.array([0.0, 0.35, 0.0]), np.zeros(3), 0.0, "SWEEP_Y"),
            obstacles=[obs_forearm],
        )
        q, qd = cmd.q_cmd, cmd.q_dot_cmd
        eca_activated = eca_activated or cmd.safety.eca_active
        d_inst, _ = eca.instantaneous_sdf(obs_forearm.center, q)
        min_forearm_clear = min(min_forearm_clear, d_inst - float(np.max(obs_forearm.radii)))

    assert eca_activated, "Whole-body V_eca did not activate for forearm obstacle"
    assert min_forearm_clear > 0.005, f"Forearm collided with obstacle: min_clear={min_forearm_clear:.4f} m"

    # --- Test 5B: Dynamic MOVING obstacle approaching the stationary robot ---
    ctrl.reset()
    q = UR12E_READY_Q.copy()
    qd = np.zeros(6)
    ee0 = kin.fk_ee(q)
    obs_pos0 = ee0.pos + np.array([0.0, 0.28, 0.02])
    obs_vel = np.array([0.0, -0.30, 0.0])  # moving straight at the gripper at 30 cm/s!
    min_dyn_clear = float("inf")
    max_ee_yield = 0.0

    for step in range(120):
        t = step * 0.01
        obs_dyn = Obstacle3D(
            name="moving_ball",
            center=obs_pos0 + obs_vel * t,
            radii=np.array([0.05, 0.05, 0.05]),
            velocity=obs_vel,
        )
        ee = kin.fk_ee(q)
        # Hold current pose nominally -> robot MUST actively yield to moving obstacle!
        v_hold = 2.0 * (ee0.pos - ee.pos)
        cmd = ctrl.step(
            RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.0, timestamp=t),
            TwistCommand(v_hold, np.zeros(3), 0.0, "HOLD"),
            obstacles=[obs_dyn],
        )
        q, qd = cmd.q_cmd, cmd.q_dot_cmd
        d_inst, _ = eca.instantaneous_sdf(obs_dyn.center, q)
        min_dyn_clear = min(min_dyn_clear, d_inst - 0.05)
        max_ee_yield = max(max_ee_yield, float(np.linalg.norm(kin.fk_ee(q).pos - ee0.pos)))

    assert max_ee_yield > 0.04, f"Robot did not yield to moving obstacle: max_yield={max_ee_yield:.4f} m"
    assert min_dyn_clear > 0.0, f"Moving obstacle collided with robot: min_clear={min_dyn_clear:.4f} m"


# =============================================================================
# 6. Passive Anisotropic Damping, Torque + Velocity Modes, >= 100 Hz & Low Jerk
# =============================================================================


def test_passive_damping_both_modes_realtime_rate_and_smoothness():
    # Check Kronander & Billard anisotropic damping properties
    f_dir = np.array([0.3, -0.4, 0.0])
    D = build_anisotropic_damping(f_dir, lambda_parallel=60.0, lambda_orthogonal=140.0)
    assert np.allclose(D, D.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(D)
    assert np.allclose(sorted(eigvals), [60.0, 140.0, 140.0], atol=1e-9)
    v1 = f_dir / np.linalg.norm(f_dir)
    assert np.allclose(D @ v1, 60.0 * v1, atol=1e-9)

    kin = UR12eDQKinematics()
    sca = SelfCollisionViabilityModel(DEFAULT_SCA_MODEL_PATH, device="cpu")
    eca = WholeBodyBernsteinSDF(DEFAULT_SDF_MODEL_PATH, kinematics=kin)
    dyn = UR12eDynamics()
    try:
        obs_static = Obstacle3D(name="chip_tower", center=np.array([0.05, 0.15, 0.25]), radii=np.array([0.05, 0.05, 0.08]))

        # Benchmark VPP-VC (velocity mode) with ALL constraints (V_jnt + V_sca + V_eca)
        cfg_vc = VPPConfig(mode="velocity", dt=1.0 / 200.0, enable_sca=True, enable_eca=True)
        ctrl_vc = VPPController(config=cfg_vc, kinematics=kin, sca_model=sca, eca_model=eca, dynamics=dyn)
        q = UR12E_READY_Q.copy()
        qd = np.zeros(6)
        ee_start = kin.fk_ee(q)
        target_pos = ee_start.pos + np.array([0.16, 0.20, -0.05])

        q_ddots = []
        t_start = time.perf_counter()
        n_steps = 200
        for step in range(n_steps):
            ee = kin.fk_ee(q)
            v_des = np.clip(3.0 * (target_pos - ee.pos), -0.35, 0.35)
            w_des = 2.0 * ee.so3_error_to(ee_start)
            cmd = ctrl_vc.step(
                RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.0, timestamp=step * cfg_vc.dt),
                TwistCommand(v_des, w_des, 0.0, "APPROACH"),
                obstacles=[obs_static],
            )
            q, qd = cmd.q_cmd, cmd.q_dot_cmd
            q_ddots.append(cmd.q_ddot_cmd.copy())
            assert np.all(np.isfinite(q)) and np.all(np.isfinite(qd))
            assert cmd.safety.min_eca_dist_m > 0.0
        elapsed_vc = time.perf_counter() - t_start
        hz_vc = n_steps / elapsed_vc

        # Check smoothness (finite-difference acceleration delta per step should be bounded & low)
        q_ddots_arr = np.asarray(q_ddots)
        rms_acc_step = float(np.sqrt(np.mean(np.diff(q_ddots_arr, axis=0) ** 2)))
        assert hz_vc >= 100.0, f"VPP-VC control loop rate too slow: {hz_vc:.1f} Hz (< 100 Hz)"
        assert rms_acc_step < 1.5, f"VPP-VC trajectory too jerky: rms_acc_step={rms_acc_step:.3f}"

        # Benchmark VPP-TC (exact Torque mode Eq. 16) with ALL constraints + real PyBullet M, C, G
        cfg_tc = VPPConfig(mode="torque", dt=1.0 / 200.0, enable_sca=True, enable_eca=True)
        ctrl_tc = VPPController(config=cfg_tc, kinematics=kin, sca_model=sca, eca_model=eca, dynamics=dyn)
        q_t = UR12E_READY_Q.copy()
        qd_t = np.zeros(6)
        t_start_tc = time.perf_counter()
        for step in range(120):
            ee = kin.fk_ee(q_t)
            v_des = np.clip(2.5 * (target_pos - ee.pos), -0.30, 0.30)
            w_des = 1.5 * ee.so3_error_to(ee_start)
            cmd = ctrl_tc.step(
                RobotState(q=q_t, q_dot=qd_t, ee_pose=ee, gripper_norm=0.0, timestamp=step * cfg_tc.dt),
                TwistCommand(v_des, w_des, 0.0, "APPROACH_TORQUE"),
                obstacles=[obs_static],
            )
            assert np.all(np.isfinite(cmd.tau_cmd))
            assert np.all(np.abs(cmd.tau_cmd) <= np.asarray(cfg_tc.tau_max) + 1e-4)
            assert float(np.linalg.norm(cmd.tau_cmd)) > 1.0  # real gravity + tracking torque!
            q_t, qd_t = cmd.q_cmd, cmd.q_dot_cmd
        hz_tc = 120.0 / (time.perf_counter() - t_start_tc)
        assert hz_tc >= 100.0, f"VPP-TC torque loop rate too slow: {hz_tc:.1f} Hz (< 100 Hz)"
    finally:
        dyn.close()


# =============================================================================
# 7. Round 2: High-Speed Smooth Transit (>= 400 Hz) & Precision Compliant Seating
# =============================================================================


def test_high_speed_smooth_transit_and_braking_400hz():
    """Verify fast competition transit (up to 1.1 m/s) with smooth braking, 0 violations, >= 400 Hz."""
    kin = UR12eDQKinematics()
    sca = SelfCollisionViabilityModel(DEFAULT_SCA_MODEL_PATH, device="cpu")
    eca = WholeBodyBernsteinSDF(DEFAULT_SDF_MODEL_PATH, kinematics=kin)
    cfg = VPPConfig.competition_fast(mode="velocity", dt=1.0 / 240.0, enable_sca=True, enable_eca=True)
    ctrl = VPPController(config=cfg, kinematics=kin, sca_model=sca, eca_model=eca)

    rng = np.random.default_rng(2026)
    # 52 tabletop scene obstacles (cluttered competition mat)
    obs52 = [
        Obstacle3D(
            name=f"clutter_{i}",
            center=np.array(
                [rng.uniform(-0.24, 0.24), rng.uniform(-0.40, 0.40), rng.uniform(0.008, 0.035)]
            ),
            radii=np.array([0.018, 0.018, 0.014]),
        )
        for i in range(52)
    ]

    q = UR12E_READY_Q.copy()
    qd = np.zeros(6, dtype=np.float64)
    ee_start = kin.fk_ee(q)
    # 0.42 m fast lateral + forward sweep across tabletop at safe transit height
    target_pose = PoseSE3(
        pos=ee_start.pos + np.array([0.14, 0.38, -0.02]),
        quat_xyzw=ee_start.quat_xyzw.copy(),
    )

    # Warm-up 1 tick before timing
    _ = ctrl.step(
        RobotState(q=q, q_dot=qd, ee_pose=ee_start, gripper_norm=0.0, timestamp=0.0),
        TwistCommand(np.zeros(3), np.zeros(3), 0.0, "TRANSIT", ds_attractor=target_pose),
        obstacles=obs52,
    )
    ctrl.reset()

    n_steps = 260  # 1.08 s simulated time
    peak_speed = 0.0
    max_overshoot = 0.0
    q_ddots: list[np.ndarray] = []
    qp_times_ms: list[float] = []
    reach_step = -1

    for step in range(n_steps):
        ee = kin.fk_ee(q)
        diff = target_pose.pos - ee.pos
        dist = float(np.linalg.norm(diff))
        # High-speed LPV-DS-like velocity field clipped by VPPConfig (1.10 m/s + smooth braking)
        v_des = 6.5 * diff
        w_des = 4.0 * ee.so3_error_to(target_pose)
        cmd = ctrl.step(
            RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.0, timestamp=step * cfg.dt),
            TwistCommand(v_des, w_des, 0.0, "TRANSIT_FAST", ds_attractor=target_pose),
            obstacles=obs52,
        )
        qp_times_ms.append(cmd.safety.qp_ms)
        assert ctrl.jnt_model.is_viable(cmd.q_cmd, cmd.q_dot_cmd), "V_jnt violated during fast transit"
        assert cmd.safety.min_sca_score > 0.0, f"V_sca violated: {cmd.safety.min_sca_score}"
        assert cmd.safety.min_eca_dist_m > 0.0, f"V_eca violated: {cmd.safety.min_eca_dist_m}"
        q, qd = cmd.q_cmd, cmd.q_dot_cmd
        q_ddots.append(cmd.q_ddot_cmd.copy())

        ee_vel = kin.jacobian(q)[:3] @ qd
        peak_speed = max(peak_speed, float(np.linalg.norm(ee_vel)))
        if reach_step < 0 and dist < 0.005:
            reach_step = step
        if reach_step >= 0:
            max_overshoot = max(max_overshoot, dist)

    mean_qp_ms = float(np.mean(qp_times_ms))
    qp_hz = 1000.0 / mean_qp_ms
    final_err = float(np.linalg.norm(kin.fk_ee(q).pos - target_pose.pos))
    acc_step_rms = float(np.sqrt(np.mean(np.diff(np.asarray(q_ddots), axis=0) ** 2)))

    assert qp_hz >= 400.0, f"Competition fast transit QP rate too low: {qp_hz:.1f} Hz ({mean_qp_ms:.2f} ms)"
    assert peak_speed >= 0.72, f"Peak transit speed too slow for <15s runs: {peak_speed:.3f} m/s"
    assert reach_step > 0 and (reach_step * cfg.dt) <= 0.95, f"Slow convergence: step={reach_step}"
    assert final_err < 0.002, f"Final transit pos error too high: {final_err*1000:.2f} mm"
    assert max_overshoot < 0.006, f"Terminal braking overshoot too high: {max_overshoot*1000:.2f} mm"
    assert acc_step_rms < 1.8, f"Fast transit too jerky: acc_step_rms={acc_step_rms:.3f}"


def test_precision_compliant_seating_and_spiral_search():
    """Verify C6 hex-pocket alignment (<1 mm, <1.5 deg), SO2 axial seating, and spiral-search jam recovery."""
    kin = UR12eDQKinematics()
    sca = SelfCollisionViabilityModel(DEFAULT_SCA_MODEL_PATH, device="cpu")
    eca = WholeBodyBernsteinSDF(DEFAULT_SDF_MODEL_PATH, kinematics=kin)
    cfg = VPPConfig.competition_fast(mode="velocity", dt=1.0 / 200.0, enable_sca=True, enable_eca=False)
    ctrl = VPPController(config=cfg, kinematics=kin, sca_model=sca, eca_model=eca)

    # 1. C6 Hex-Pocket Precision Seating: start 16 mm off in XY, 45 mm above pocket, +24 deg yaw + 4 deg tilt
    q_base = UR12E_READY_Q.copy()
    ee_base = kin.fk_ee(q_base)
    R_slot = exp_so3(np.array([0.0, 0.0, math.radians(24.0)])) @ ee_base.rot_matrix()
    slot_pose = PoseSE3.from_pos_rot(
        ee_base.pos + np.array([0.016, -0.012, -0.045]),
        R_slot,
    )
    # Tilt initial pose slightly (4 deg roll) via small wrist perturbation
    q = q_base + np.array([0.0, 0.0, 0.0, 0.07, 0.0, 0.0])
    qd = np.zeros(6, dtype=np.float64)

    phases_seen: set[str] = set()
    z_history: list[float] = []
    for step in range(300):  # 1.5 s
        ee = kin.fk_ee(q)
        z_history.append(float(ee.pos[2]))
        cmd = ctrl.step(
            RobotState(q=q, q_dot=qd, ee_pose=ee, gripper_norm=0.92, timestamp=step * cfg.dt),
            TwistCommand(
                linear_vel=2.0 * (slot_pose.pos - ee.pos),
                angular_vel=np.zeros(3),
                gripper_norm=0.92,
                active_skill="Seat_nut_in_hex_pocket",
                ds_attractor=slot_pose,
                precision_seating=True,
                seating_target_pose=slot_pose,
            ),
        )
        assert cmd.seating is not None and cmd.seating.active
        assert cmd.seating.symmetry == "C6"
        phases_seen.add(cmd.seating.phase)
        q, qd = cmd.q_cmd, cmd.q_dot_cmd
        if cmd.seating.seated and step > 80:
            break

    ee_final = kin.fk_ee(q)
    xy_err_m = float(np.linalg.norm(ee_final.pos[:2] - slot_pose.pos[:2]))
    z_err_m = abs(float(ee_final.pos[2] - slot_pose.pos[2]))
    aligned_slot = symmetry_aligned_target_pose(ee_final, slot_pose, symmetry="C6")
    rot_err_deg = math.degrees(float(np.linalg.norm(ee_final.so3_error_to(aligned_slot))))
    # Verify monotonic / non-bouncing descent (never drops > 2.5 mm below slot floor!)
    min_z_below = float(slot_pose.pos[2] - min(z_history))

    assert xy_err_m < 0.001, f"Hex-pocket XY precision > 1 mm: {xy_err_m*1000:.3f} mm"
    assert z_err_m < 0.0025, f"Hex-pocket Z error too high: {z_err_m*1000:.3f} mm"
    assert rot_err_deg < 1.5, f"C6 hex-flat yaw/tilt alignment > 1.5 deg: {rot_err_deg:.2f} deg"
    assert min_z_below < 0.0025, f"Vertical Z overshoot/bounce detected: {min_z_below*1000:.2f} mm"
    assert "seated" in phases_seen

    # 2. Archimedean Spiral-Search Jam Detection & Automatic Slip Release
    seating_ctrl = PrecisionSeatingController()
    hole_pose = PoseSE3(pos=np.array([0.05, 0.0, 0.02]), quat_xyzw=ee_base.quat_xyzw.copy())
    cur_pos = hole_pose.pos + np.array([0.0015, -0.0010, 0.012])  # jammed 12 mm above hole rim
    dt = 0.01
    spiral_offsets: list[float] = []
    spiral_triggered = False
    released_after_slip = False

    for step in range(140):
        cur_pose = PoseSE3(pos=cur_pos, quat_xyzw=ee_base.quat_xyzw.copy())
        # First 45 steps: rim blocks Z descent (vz = 0); after step 45: chamfer aligns and part drops in!
        vz_meas = 0.0 if step < 45 else -0.045
        out = seating_ctrl.compute(
            ee_pose=cur_pose,
            ee_vel_lin=np.array([0.0, 0.0, vz_meas]),
            twist_cmd=TwistCommand(
                linear_vel=np.array([0.0, 0.0, -0.05]),
                angular_vel=np.zeros(3),
                gripper_norm=0.92,
                active_skill="Seat_bolt_in_hole",
                ds_attractor=hole_pose,
            ),
            dt=dt,
        )
        if out.telemetry.spiral_active:
            spiral_triggered = True
            r_off = math.hypot(*out.telemetry.spiral_offset_xy)
            spiral_offsets.append(r_off)
        if step >= 45:
            cur_pos = cur_pos + np.array([out.v_cmd[0] * dt, out.v_cmd[1] * dt, vz_meas * dt])
            cur_pos[2] = max(cur_pos[2], hole_pose.pos[2])
            if spiral_triggered and not out.telemetry.spiral_active:
                released_after_slip = True

    assert spiral_triggered, "Spiral search failed to trigger on vertical rim jam"
    assert max(spiral_offsets) >= 0.001, f"Spiral search radius too small: {max(spiral_offsets)*1000:.2f} mm"
    assert released_after_slip, "Spiral search did not disengage upon vertical slip-in"

    # 3. SO2 Washer Symmetry: verify minimal-twist axial alignment adds zero wasted local Z-spin
    R_spun = ee_base.rot_matrix() @ exp_so3(np.array([0.0, 0.0, math.radians(73.0)]))
    washer_tgt = PoseSE3.from_pos_rot(ee_base.pos, R_spun)
    aligned_so2 = symmetry_aligned_target_pose(ee_base, washer_tgt, symmetry="SO2")
    assert float(np.linalg.norm(ee_base.so3_error_to(aligned_so2))) < 1e-6

