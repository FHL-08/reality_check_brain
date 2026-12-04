from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from brain.control.braking import stop_distance, stoppable_rate
from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_Q_DDOT_MAX, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import EnvViability, SceneObject, TablePlane, ViabilityScene
from brain.control.learned_envelope import MarginEnvelope, MarginNet
from scripts.eval_control_legacy import LegacyRateFilter
from brain.types import PoseSE3, RobotState, TwistCommand


@pytest.fixture
def kin():
    return UR12eDQKinematics.official_cell()


@pytest.fixture
def scene():
    return ViabilityScene(
        (SceneObject("block", "fixture", PoseSE3.identity(), np.zeros((6, 6))),),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4))),
    )


@pytest.fixture
def controller(kin, tmp_path):
    sca = MarginNet(0, 1).double()
    model = MarginNet(40, 1).double()
    with torch.no_grad():
        for layer in (sca, model):
            for parameter in layer.parameters():
                parameter.zero_()
            layer.last.bias.fill_(1)
    path = tmp_path / "scene.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "threshold": 0.0,
            "dt": engine_limits().dt,
            "acceleration": UR12E_Q_DDOT_MAX.tolist(),
        },
        path,
    )
    return LegacyRateFilter(kin, sca=MarginEnvelope(sca, 0), environment=EnvViability(path))


def command(ctl, q, desired, scene, pairs=frozenset()):
    mech = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0.0, 0.0)
    twist = TwistCommand(desired[:3], desired[3:], 0.0, "stress")
    return ctl.step(mech, twist, scene=scene, allowed_contact_pairs=pairs)


def test_stopping_distance_inverse_with_actuator_lead():
    rng = np.random.default_rng(18)
    dt = 0.05
    for _ in range(32):
        slew = rng.uniform(0.01, 0.5, size=6)
        speed = rng.uniform(0.0, 3.0, size=6)
        lead = rng.uniform(0, 0.12, size=6)
        ticks = np.arange(int(np.ceil(np.max(speed / slew))))
        distances = dt * np.maximum(0.0, speed - ticks[:, None] * slew).sum(axis=0) + lead * speed
        np.testing.assert_allclose(stop_distance(speed, slew, dt, lead), distances, atol=1e-14)
        np.testing.assert_allclose(stoppable_rate(distances, slew, dt, lead), speed, atol=1e-14)


def test_joint_feedforward_reserve_binds_inside_protective_stop(controller, scene):
    ctl = controller
    q = CELL_HOME_Q.copy()
    q[2] = ctl.q_min[2] + 0.009
    # Isolate the joint row from the physical workspace for this injected fixture.
    limits = replace(ctl.limits, box_bounds=ctl.limits.box_bounds - 100 * ctl.limits.box_signs)
    ctl.limits = limits
    ctl.reset(q)
    request = -100 * ctl.kin.jacobian(q)[:, 2]
    cmd = command(ctl, q, request, scene)
    speed = -cmd.q_dot_cmd[2]
    assert speed > 0
    from rc_engine.embodiment import ARM_KP, ARM_KV, PHYSICS_DT, SERVOJ_LOOKAHEAD

    plant_lead = SERVOJ_LOOKAHEAD + ARM_KV[2] / ARM_KP[2]
    expected_bound = (0.009 - PHYSICS_DT) / (limits.dt + plant_lead)
    assert expected_bound - 1e-7 <= speed <= expected_bound + 1e-7

    q[2] = ctl.q_min[2]
    ctl.reset(q)
    cmd = command(ctl, q, request, scene)
    assert cmd.q_cmd[2] >= ctl.q_min[2] - 1e-9


def test_real_safety_box_row_blocks_outward_twist(controller, scene):
    from rc_engine.arm_limits import SAFETY_PLANES

    ctl = controller

    def clearance(yaw):
        q = CELL_HOME_Q.copy()
        q[0] = yaw
        frames, _, _ = ctl.kin.fk_chain(q)
        return SAFETY_PLANES["left"][1] - max(frames[name][0][1] for name in ctl.limits.box_bodies)

    wall = brentq(clearance, CELL_HOME_Q[0], ctl.q_max[0])
    q = CELL_HOME_Q.copy()
    q[0] = wall - 1e-6
    frames, _, _ = ctl.kin.fk_chain(q)
    wall_body = max(ctl.limits.box_bodies, key=lambda name: frames[name][0][1])
    desired = np.array([0.0, 400.0, 0.0, 0.0, 0.0, 0.0])
    result = command(ctl, q, desired, scene)
    next_frames, _, _ = ctl.kin.fk_chain(result.q_cmd)
    assert next_frames[wall_body][0][1] <= SAFETY_PLANES["left"][1] + 1e-9
    assert ctl.limits.box_signs.size == len(SAFETY_PLANES)
    assert result.max_constraint_residual <= np.sqrt(np.finfo(float).eps)


def test_learned_viability_normal_sign_and_pair_exemption(controller, scene):
    net = MarginNet(40, 1).double()
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        # Positive gripper-fixture viability requires q6 >= the current q6.
        net.first.weight[0, 5] = 1
        net.first.bias[0] = -np.sin(CELL_HOME_Q[5])
        net.first.weight[0, 12:16] = 1
        net.first.weight[0, 12 + 5] = 1  # table is away from this constraint
        net.last.weight[0, 0] = 1
    controller.environment.envelope = MarginEnvelope(net, 0)
    q = CELL_HOME_Q.copy()
    target = -100 * controller.kin.jacobian(q)[:, 5]
    controller.reset(q)
    restricted = command(controller, q, target, scene)
    controller.reset(q)
    free = command(controller, q, target, scene, frozenset((frozenset(("gripper", "block")),)))
    assert restricted.q_dot_cmd[5] >= -1e-8
    assert free.q_dot_cmd[5] < -0.30


def test_learned_jet_error_is_a_taylor_bound():
    torch.manual_seed(93)
    net = MarginNet(0, 10).double()
    env = MarginEnvelope(net, 0)
    rng = np.random.default_rng(5)
    q = rng.normal(size=(32, 6))
    width = rng.uniform(0, 0.4, q.shape)
    displacement = rng.uniform(-1, 1, q.shape) * width
    context = np.empty((len(q), 0))
    jets = env.jets(q, context, width)
    exact = net(torch.from_numpy(q + displacement), torch.from_numpy(context)).detach().numpy()
    linear = jets.values + np.sum(jets.gradients * displacement, axis=1)
    remainder = 0.5 * np.einsum("ni,nij,nj->n", np.abs(displacement), jets.hessians, np.abs(displacement))
    assert np.all(np.abs(exact - linear) <= remainder + 1e-12)


def test_command_uses_the_shared_braking_law(controller, scene):
    ctl = controller
    q = CELL_HOME_Q.copy()
    previous = np.zeros(6)
    for tick in range(22):
        target = np.array([30.0, 30.0, 20.0, 10.0, -80.0, -40.0]) * (-1) ** (tick // 7)
        result = command(ctl, q, target, scene)
        rate = result.q_dot_cmd
        dt = ctl.limits.dt
        np.testing.assert_allclose(result.q_cmd, q + dt * rate, atol=1e-13)
        np.testing.assert_array_less(np.abs(rate - previous), UR12E_Q_DDOT_MAX * dt + 1e-8)
        remaining = np.where(rate > 0, ctl.q_max - q, q - ctl.q_min)
        assert np.max(stop_distance(np.abs(rate), ctl.slew, dt, ctl.limits.servo_lead_s) - remaining) <= 1e-8
        assert result.flange_bound_mps <= ctl.limits.flange_mps
        assert result.elbow_bound_mps <= ctl.limits.elbow_mps
        previous, q = rate, result.q_cmd


def test_differentiable_environment_scores_share_pair_schema(controller, scene):
    q = torch.tensor(CELL_HOME_Q, dtype=torch.float64, requires_grad=True)
    v = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    exempt = frozenset(("gripper", "block"))
    pairs = frozenset((exempt,))
    predictor = controller.environment
    individual = predictor.forward(q, v, scene, pairs)
    assert exempt not in individual
    assert len(individual) == 9
    score = predictor(q, v, scene, pairs)
    grads = torch.autograd.grad(score, (q, v))
    assert score.item() == 1.0
    assert all(grad.shape == (6,) for grad in grads)


def test_negative_braking_witness_rejected_before_solving(controller, scene, monkeypatch):
    import clarabel

    from brain.control.vpp_controller import CommandKernelError

    def unexpected_solve(*_args, **_kwargs):
        pytest.fail("an uncertified braking witness reached the solver")

    controller.sca.threshold = 1.5
    monkeypatch.setattr(clarabel, "DefaultSolver", unexpected_solve)
    with pytest.raises(CommandKernelError, match="outside certified command kernel"):
        command(controller, CELL_HOME_Q, np.zeros(6), scene)


def test_posterior_updates_keep_the_same_certified_pose_support(controller, scene):
    from brain.control.env_viability import SceneSupportError

    net = MarginNet(40, 2).double()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.first.weight[0, 22] = 5.0
        net.first.weight[1, 27] = 2.0
        net.last.weight[0] = torch.tensor([1.0, -1.0])
        net.last.bias.fill_(2.0)
    controller.environment.envelope = MarginEnvelope(net, 0.0)
    cov = np.diag([4e-6, 9e-6, 4e-6, 9e-4, 9e-4, 4e-4])
    cov[0, 5] = cov[5, 0] = 2e-5
    original = replace(scene.objects[0], pose_covariance=cov)
    first = replace(scene, objects=(original,))
    zero = np.zeros(6)
    initial = command(controller, CELL_HOME_Q, zero, first)
    check, context, radius = controller.environment.bind_support(first, frozenset())
    q = torch.from_numpy(CELL_HOME_Q)
    for x in (-0.006, -0.002, 0.0, 0.004, 0.008):
        pose = PoseSE3.from_pos_rot(
            np.r_[x, 0.0, 0.0],
            np.array([[np.cos(x), -np.sin(x), 0.0], [np.sin(x), np.cos(x), 0.0], [0.0, 0.0, 1.0]]),
        )
        revised = replace(scene, objects=(replace(original, pose=pose),))
        check(revised)
        updated_context, updated_radius = controller.environment.checked_context(revised, frozenset())
        np.testing.assert_array_equal(context, updated_context)
        np.testing.assert_array_equal(radius, updated_radius)
        next_result = command(controller, CELL_HOME_Q, zero, revised)
        assert next_result.brake_env_margin == pytest.approx(initial.brake_env_margin, abs=1e-8)
        assert next_result.brake_env_margin <= controller.environment(q, torch.zeros_like(q), revised).item()
    departed = replace(scene, objects=(replace(original, pose=PoseSE3(np.array([2.0, 0.0, 0.0]))),))
    with pytest.raises(SceneSupportError, match="left the admitted"):
        check(departed)
    with pytest.raises(SceneSupportError, match="left the admitted"):
        command(controller, CELL_HOME_Q, zero, departed)


def test_reconstructed_filter_matches_all_exact_substep_rates():
    from brain.control.servo_filter import filtered_substeps

    limits = engine_limits()
    actual_start = CELL_HOME_Q
    actual_target = actual_start + np.array([0.021, -0.032, 0.011, 0.012, -0.037, 0.048])
    positions, velocities = filtered_substeps(actual_start, actual_target, limits)
    alpha = limits.physics_dt / limits.servo_lookahead_s
    decay = (1 - alpha) ** np.arange(1, round(limits.dt / limits.physics_dt) + 1)
    closed_form = actual_target + decay[:, None] * (actual_start - actual_target)
    np.testing.assert_allclose(positions, closed_form, rtol=0, atol=1e-14)
    expected_rates = np.diff(np.vstack((actual_start, closed_form)), axis=0) / limits.physics_dt
    np.testing.assert_allclose(velocities, expected_rates, rtol=0, atol=1e-12)


def test_moving_object_uses_declared_support_in_the_qp(controller, scene):
    from brain.control.env_viability import SceneSupportError

    net = MarginNet(40, 1).double()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.first.weight[0, 5] = 1
        net.first.weight[0, 22] = 1  # object world X
        net.first.weight[0, 17] = 1  # table is away from the boundary
        net.last.weight[0, 0] = 1
    controller.environment.envelope = MarginEnvelope(net, 0.0)
    q = CELL_HOME_Q.copy()
    x = -np.sin(q[5]) + 0.04
    obj = replace(
        scene.objects[0], pose=PoseSE3(np.array([x, 0.0, 0.0])), translation_drift_m=0.04
    )
    desired = -100 * controller.kin.jacobian(q)[:, 5]
    no_motion = replace(scene, objects=(replace(obj, translation_drift_m=0),))
    nominal = command(controller, q, desired, no_motion)

    controller.reset(q)
    with_support = command(controller, q, desired, replace(scene, objects=(obj,)))
    assert nominal.q_dot_cmd[5] < -0.30
    assert with_support.q_dot_cmd[5] >= -1e-8
    for shift in (-0.04, 0.04):
        changed = replace(obj, pose=PoseSE3(np.array([x + shift, 0.0, 0.0])))
        result = command(controller, with_support.q_cmd, desired, replace(scene, objects=(changed,)))
        assert result.q_dot_cmd[5] >= -1e-8

    changed = replace(obj, pose=PoseSE3(np.array([x + 0.041, 0.0, 0.0])))
    with pytest.raises(SceneSupportError, match="left the admitted"):
        command(controller, with_support.q_cmd, desired, replace(scene, objects=(changed,)))
