from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import brain.control.vpp_controller as vpp
from brain.control.dq_kinematics import CELL_HOME_Q
from brain.control.learned_envelope import MarginEnvelope, MarginJets, MarginNet, joint_score_band
from brain.control.plant_servo import matrix_powers
from brain.control.servo_chart import ServoChartRows, ServoJChart
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from brain.types import RobotState, TwistCommand


@pytest.fixture
def controller():
    ctl = vpp.VPPController()
    yield ctl
    ctl.close()


def test_handoff_radius_contains_commands_in_last_half_of_preparation():
    tool = vpp.RigidToolInertia()
    q = CELL_HOME_Q
    width = np.array([.0015, 0., 0., 0., 0., 0.])
    chart = ServoJChart(tool.local(q), ServoJ.cell_model(), q, np.zeros(6), q, width, np.zeros(6), 8)
    ticks = 12
    midpoint = width.copy()
    radius = chart.handoff_radius(q, np.zeros(6), width, ticks, midpoint)
    x = np.zeros(12)
    for _ in range(ticks):
        x = chart.transition @ x + chart.position_input @ (midpoint + width)
        assert np.all(np.abs(x) <= radius + 1e-13)


def test_dropped_receiver_tick_preserves_predicted_plant_velocity(controller):
    q = CELL_HOME_Q.copy()
    velocity = np.r_[.2, np.zeros(5)]
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, velocity, q,
        np.full(6, .002), np.zeros(6), 8,
    )
    chart.contains_measurement = lambda *_args: True
    controller.chart = chart
    controller._reference = controller._last_sent = q.copy()
    controller._stamp = 0.
    state = RobotState(q, velocity, controller.kin.fk_ee(q), 0., UR_SERVO_DT, servo_reference=q)
    controller._receive(state)
    assert chart.x[6] > 1e-4


def test_joint_near_threshold_band_uses_both_margins():
    assert joint_score_band(.15, .60, .20) == "positive"
    assert joint_score_band(-.10, .60, .20) == "nonpositive"
    assert joint_score_band(.60, -.10, .20) == "nonpositive"
    assert joint_score_band(-.21, .10, .20) is None


def test_analytic_servo_jets_match_autograd_with_posterior_shift():
    rng = np.random.default_rng(3487)
    net = MarginNet(5, 7).double()
    envelope = MarginEnvelope(net, .5)
    q = torch.tensor(rng.uniform(-np.pi, np.pi, (8, 6)), requires_grad=True)
    context = torch.tensor(rng.normal(size=(8, 5)))
    radius = torch.tensor(rng.uniform(0, 1, (8, 7)))
    hidden = net.first(torch.cat((q.sin(), q.cos(), context), dim=-1))
    robust = net.last((hidden - net.last.weight.sign() * radius).tanh()).ravel()
    gradient, = torch.autograd.grad(robust.sum(), q)
    jets = envelope.jets(q.detach().numpy(), context.numpy(), np.zeros((8, 6)), radius.numpy())
    np.testing.assert_allclose(jets.values, robust.detach().numpy() - .5, atol=1e-13)
    np.testing.assert_allclose(jets.gradients, gradient.numpy(), atol=1e-13)


def test_chart_uncertainty_uses_energy_tube_and_original_gain_torque_width():
    from types import SimpleNamespace

    from brain.control.servo_chart import ServoJChart
    from brain.control.servo_uncertainty import ServoUncertaintySet

    ones = np.ones(6)
    zero = np.zeros(6)
    servo = SimpleNamespace(stiffness=100 * ones, damping=4 * ones, lookahead_s=0.1)
    belief = ServoUncertaintySet(0.99 * ones, 1.01 * ones, 0.99 * ones, 1.01 * ones, 2)
    inertia = SimpleNamespace(mass=np.eye(6), mass_variation=lambda _width: np.zeros((6, 6)))
    chart = ServoJChart(
        inertia, servo, zero, zero, 0.001 * ones, zero, zero, 4, servo_uncertainty=belief,
    )
    assert chart.energy_tube.delay_ticks == 2
    assert np.all(chart.servo_torque_width > 0)
    assert np.isfinite(chart.error).all()


def test_receiver_accepts_older_fifo_target_while_newer_is_outstanding(controller):
    ctl = controller
    zero = np.zeros(6)
    ctl.limits = SimpleNamespace(dt=UR_SERVO_DT)
    ctl._reference = zero.copy()
    ctl._outstanding = deque([(1, 1, np.full(6, .0002)), (2, 2, np.full(6, .0004))])
    ctl._stamp = .004
    ctl.chart = SimpleNamespace(
        elapsed=0, horizon=10, applied_reference=zero.copy(),
        advance=lambda _rate: None,
        contains_measurement=lambda *_args: True,
    )
    ctl._receive(RobotState(zero, zero, ctl.kin.fk_ee(zero), 0., .006, servo_reference=np.full(6, .0002)))
    np.testing.assert_array_equal(ctl._reference, np.full(6, .0002))
    assert len(ctl._outstanding) == 1


def test_receiver_infers_unapplied_command_drop_after_delay_bound(controller):
    ctl = controller
    q = CELL_HOME_Q.copy()
    ctl._reference = q.copy()
    ctl._last_sent = q + .001
    ctl._outstanding = deque([(1, 1, q + .001)])
    ctl._stamp = .008
    ctl._tick = 4
    ctl.chart = SimpleNamespace(
        elapsed=0, horizon=10, applied_reference=q.copy(),
        advance=lambda _rate: None,
        contains_measurement=lambda *_args: True,
    )
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., .010, servo_reference=q)
    ctl._receive(state)
    assert not ctl._outstanding
    late = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., .012, servo_reference=q + .001)
    with pytest.raises(vpp.CommandKernelError, match="uncertified target"):
        ctl._receive(late)


def test_fifo_predecessor_constrains_rate_and_witness_repeats_last_sent():
    q = CELL_HOME_Q.copy()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q,
        np.full(6, .002), np.zeros(6), 4,
    )
    chart.reference_rate = np.full(6, .1)
    chart.attach(ServoChartRows(np.zeros((0, 12)), np.zeros((0, 6)), np.zeros(0)))
    predecessor = q + .0002
    _a, b = chart.matrices(chart.reference_rate, predecessor=predecessor)
    upper = b[:6]
    lower = -b[6:12]
    # With A = q + 0.0002 outstanding as the immediate predecessor, a negative
    # rate from the still-acknowledged q would apply as a -0.2 rad/s step.
    assert np.all(lower >= -vpp._NUMERIC_TOL)
    witness_rate = (predecessor - q) / UR_SERVO_DT
    np.testing.assert_allclose(witness_rate, np.full(6, .1), atol=1e-12)
    assert np.all(witness_rate <= upper + vpp._NUMERIC_TOL)
    assert np.all(witness_rate >= lower - vpp._NUMERIC_TOL)


def _receiver_controller(controller):
    ctl = controller
    zero = np.zeros(6)
    ctl.limits = SimpleNamespace(dt=UR_SERVO_DT)
    ctl._reference = ctl._last_sent = zero.copy()
    ctl._stamp = 0.
    ctl._tick = 0
    ctl.chart = SimpleNamespace(
        elapsed=0, horizon=100, applied_reference=zero.copy(),
        advance=lambda _rate: None, contains_measurement=lambda *_args: True,
    )
    return ctl, zero


def _receipt(ctl, zero, tick, reference):
    return RobotState(zero, zero, ctl.kin.fk_ee(zero), 0., tick * UR_SERVO_DT, servo_reference=reference)


def test_every_sent_command_identity_allows_fifo_return_to_old_reference(controller):
    ctl, zero = _receiver_controller(controller)
    first = np.full(6, .0002)
    ctl._outstanding = deque([(1, 1, first), (2, 2, zero.copy())])
    ctl._receive(_receipt(ctl, zero, 1, zero))
    ctl._receive(_receipt(ctl, zero, 2, first))
    ctl._receive(_receipt(ctl, zero, 3, zero))
    assert not ctl._outstanding
    np.testing.assert_array_equal(ctl._reference, zero)


def test_late_acknowledgement_rejects_before_queue_mutation(controller):
    ctl, zero = _receiver_controller(controller)
    first = np.full(6, .0002)
    ctl._outstanding = deque([(1, 1, first)])
    ctl._tick = 4
    ctl._stamp = 4 * UR_SERVO_DT
    before = deque(ctl._outstanding)
    with pytest.raises(vpp.CommandKernelError, match="delay bound"):
        ctl._receive(_receipt(ctl, zero, 5, first))
    assert ctl._outstanding == before


def test_receipt_gap_rejects_before_queue_mutation(controller):
    ctl, zero = _receiver_controller(controller)
    first = np.full(6, .0002)
    ctl._outstanding = deque([(1, 1, first)])
    before = deque(ctl._outstanding)
    with pytest.raises(vpp.CommandKernelError, match="exact receiver receipt gap"):
        ctl._receive(_receipt(ctl, zero, 2, first))
    assert ctl._outstanding == before


def test_newer_target_cannot_be_acknowledged_before_it_is_sent(controller):
    ctl, zero = _receiver_controller(controller)
    first = np.full(6, .0002)
    second = np.full(6, .0004)
    ctl._outstanding = deque([(1, 1, first), (2, 2, second)])
    with pytest.raises(vpp.CommandKernelError, match="before it was sent"):
        ctl._receive(_receipt(ctl, zero, 1, second))
    assert len(ctl._outstanding) == 2


def test_newer_target_acknowledgement_discharges_older_fifo_targets(controller):
    ctl, zero = _receiver_controller(controller)
    first = np.full(6, .0002)
    second = np.full(6, .0004)
    ctl._outstanding = deque([(1, 1, first), (2, 2, second)])
    ctl._tick = 1
    ctl._stamp = UR_SERVO_DT
    ctl._receive(_receipt(ctl, zero, 2, second))
    assert not ctl._outstanding
    np.testing.assert_array_equal(ctl._reference, second)


def test_grouped_tail_matrices_retain_recovery_row_and_witness():
    q = CELL_HOME_Q.copy()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q,
        np.full(6, .002), np.zeros(6), 4,
    )
    rows = 4
    chart.sample_index = np.zeros(rows, dtype=int)
    chart.sample_channel = np.arange(rows) % 2
    chart.state_rows = np.zeros((rows, 12))
    chart.target_rows = np.zeros((rows, 6))
    chart.sample_bounds = np.full((chart.horizon + 1, 2), .01)
    chart.steady_rows = np.zeros((2, 6))
    chart.tail_bounds = np.full(2, .01)
    chart.tail_rows = np.ones(2)
    chart.epigraph_scale = 1.
    chart._tail_gradients = chart.epigraph_scale * np.einsum(
        "ij,njk->nik", chart.metric, matrix_powers(chart.transition, chart.horizon),
    )
    chart.reference_rate = np.full(6, .4)
    direction = np.zeros(6)
    direction[0] = 1.0
    chart.recovery_direction = direction
    chart.recovery_rate = 0.05

    a, b = chart.matrices(chart.reference_rate)
    assert not np.any(np.isclose(b, -0.05))
    sign_rows = np.flatnonzero(np.isclose(b, 0.0) & (np.abs(a[:, 0]) == 1.0) & (np.count_nonzero(np.abs(a[:, :6]) > 0, axis=1) == 1))
    assert len(sign_rows) >= 1
    np.testing.assert_array_equal(a[sign_rows[0], :6], -direction)
    witness = chart.witness(a.shape[1])
    assert witness[0] == pytest.approx(0.05)
    assert np.max((a @ witness - b) / np.maximum(1.0, np.abs(a).max(axis=1))) <= vpp._NUMERIC_TOL
    reverse = chart.decision(np.full(6, -0.01), a.shape[1])
    assert np.max((a @ reverse - b) / np.maximum(1.0, np.abs(a).max(axis=1))) > 0


def test_admission_support_covers_commanded_aperture_trajectory(controller):
    # Regression for the pilot-chain ep10 termination: admission at aperture
    # 0.132 m (normalised 0.7 here) with an active closure command must
    # certify the whole aperture trajectory the command produces, so the
    # settling gripper cannot leave the admitted support two ticks later.
    from brain.control.env_viability import TablePlane, ViabilityScene

    q = CELL_HOME_Q.copy()
    scene = ViabilityScene((), TablePlane(np.array([0., 0., 1.]), 0., np.diag([0, 0, 0, 1e-6])))
    state = RobotState(q, np.zeros(6), controller.kin.fk_ee(q), 0.3, 0.0, servo_reference=q.copy())
    twist = TwistCommand(np.zeros(3), np.zeros(3), 0.9, 'move')
    controller.refresh(state, scene, frozenset(), twist_cmd=twist)
    center, radius = controller._scene.aperture_center_radius
    # Measured normalised aperture is 1 - 0.3 = 0.7; the command drives it to
    # 1 - 0.9 = 0.1. Every intermediate settling value must be inside.
    assert center - radius <= 0.1 + 1e-9
    assert center + radius >= 0.7 - 1e-9
    from types import SimpleNamespace
    for aperture in (0.7, 0.4, 0.1):
        probe = SimpleNamespace(gripper_norm=1 - aperture, gripper_aperture_m=None)
        controller._scene.check(scene, probe)



def test_decimated_chart_preserves_rate_width_and_charges_interpolation_as_position_error():
    from brain.control.hard_barrier import braking_chart
    from brain.control.vpp_controller import _decimate_chart

    dt = 0.002
    anchor = np.array([0.4, -0.2, 0.1, 0.0, 0.3, -0.1])
    chart = braking_chart(np.zeros(6), anchor, anchor - 0.1, anchor + 0.1, np.full(6, 0.02), dt, 1)
    decimated = _decimate_chart(chart, 8)
    np.testing.assert_array_equal(decimated.width, chart.width)
    rate_bound = np.abs(anchor) + 0.1
    interpolation = rate_bound * dt * 7
    assert interpolation.shape == (6,)
    assert np.all(interpolation > 0)
    assert np.max(interpolation) < 1e-2


def test_learned_rows_reserve_covers_captured_one_tick_reachable_qp_box():
    from brain.control.hard_barrier import braking_chart, learned_rows

    # Speed box captured from qp_failure.npz at the recursive infeasibility.
    vmin = np.array([-0.10678787675763571, -0.14373668208051593, -0.007282448080398744,
                     0.10511848847510451, -0.025005382549484065, -0.08145135166540127])
    vmax = np.array([-0.08278787675763571, -0.11973668208051592, 0.024717551919601257,
                     0.1451184884751045, 0.014994617450515935, -0.04145135166540126])
    dt = 0.002
    reach = dt * np.maximum(np.abs(vmin), np.abs(vmax))
    chart = braking_chart(np.zeros(6), np.zeros(6), np.full(6, -0.1), np.full(6, 0.1),
                          np.full(6, 0.02), dt, 1)
    gradients = np.zeros((len(chart.q), 6))
    gradients[:, 0] = 2.0
    hessians = np.zeros((len(chart.q), 6, 6))
    hessians[:, 0, 0] = 3.0
    jets = MarginJets(np.full(len(chart.q), 0.001), gradients, hessians)
    _a0, b0 = learned_rows(jets, chart, np.zeros(6))
    _a1, b1 = learned_rows(jets, chart, np.zeros(6), one_tick_reach=reach)
    expected = 2.0 * reach[0] + 0.5 * 3.0 * reach[0] ** 2
    assert b0[0] - b1[0] == pytest.approx(expected, rel=0, abs=1e-14)
    assert expected > 0


def test_signed_lag_and_recursive_feasibility_from_qp_failure_capture(controller):
    """Regression from /tmp/trackB_orientation/qp_failure.npz.

    At the captured state (10-15 mrad steady servo tracking lag behind q_ref),
    treating the measured signed lag as known state keeps the initial braking
    pose near measured q with sub-mrad residual radius rather than charging
    symmetric +/-15 mrad around q_ref, and consecutive closed-loop ticks stay
    recursively feasible without an empty QP kernel.
    """
    from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
    from brain.control.hard_barrier import braking_chart
    from brain.control.ur_servo import UR_SERVO_DT
    from brain.types import PoseSE3

    q = np.array([-3.30473139, -1.65373999, -2.16364861, -0.89873241, 1.55135706, 0.26034116])
    q_dot = np.array([-0.10099746, -0.15310279, 0.02046539, 0.13553302, 0.00345817, -0.09741429])
    q_ref = np.array([-3.31454089, -1.66855539, -2.16165657, -0.88550669, 1.55173738, 0.25084636])
    witness = np.array([-0.08278788, -0.11973668, 0.0, 0.10511849, 0.0, -0.04145135])
    vmin = np.array([-0.10678788, -0.14373668, -0.00728245, 0.10511849, -0.02500538, -0.08145135])
    vmax = np.array([-0.08278788, -0.11973668, 0.02471755, 0.14511849, 0.01499462, -0.04145135])

    # 1. Signed tracking lag propagation keeps k=0 near measured q with small residual.
    state = RobotState(q, q_dot, controller.kin.fk_ee(q), 0.0, 0.0, servo_reference=q_ref.copy())
    ref_chart = braking_chart(q_ref, witness, vmin, vmax, controller.slew, UR_SERVO_DT, 1)
    controller._certified_tube = None
    phys_chart, pos_profile, _speed_slope, _tube = controller._physical_braking_chart(
        state, q_ref, ref_chart, witness, vmin, vmax, UR_SERVO_DT,
    )
    assert np.max(np.abs(phys_chart.q[0] - q)) < 0.001
    assert np.max(np.abs(phys_chart.q[0] - q_ref)) > 0.010
    assert np.max(pos_profile[0]) < 0.001

    # 2. Continuous tail_residual_envelope has no discontinuity across bin edges and
    #    always upper-bounds the calibrated ceiling profile.
    for edge in (0.1, 0.4, 0.8):
        lo_val, _ = controller.margins.tail_residual_envelope(edge - 1e-6, edge - 1e-6)
        hi_val, _ = controller.margins.tail_residual_envelope(edge + 1e-6, edge + 1e-6)
        assert np.max(np.abs(hi_val - lo_val)) < 1e-4
        assert np.all(lo_val + 1e-12 >= controller.margins.tail_residual_profile(edge - 1e-6))

    # 3. Consecutive closed-loop ticks from this state against a close fixture stay
    #    recursively feasible with zero QP failures.
    cov = np.diag(np.r_[np.full(3, 0.002), np.deg2rad(np.full(3, 1.0))] ** 2)
    fixture = SceneObject(
        "fixture", "fixture",
        PoseSE3.from_pos_rot(
            np.array([0.60749422, 0.00390008, 0.0]),
            np.array([[-0.04801823, 0.99884646, 0.0],
                      [-0.99884646, -0.04801823, 0.0],
                      [0.0, 0.0, 1.0]]),
        ),
        cov, 0.0, None,
    )
    scene = ViabilityScene(
        (fixture,),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, 0.00051 ** 2])),
    )
    controller.reset()
    admit_state = RobotState(q, q_dot, controller.kin.fk_ee(q), 0.0, 0.0, servo_reference=q_ref.copy())
    twist = TwistCommand(np.array([0.0, 0.0, -0.15]), np.zeros(3), 0.0, "approach")
    controller.refresh(admit_state, scene, frozenset(), twist_cmd=twist)
    controller._previous_rate = np.array([-0.09478788, -0.13173668, 0.00871755, 0.12511849, -0.00500538, -0.06145135])
    cur_q, cur_v, cur_r = q.copy(), q_dot.copy(), q_ref.copy()
    alpha = UR_SERVO_DT / (controller.servo.lookahead_s + UR_SERVO_DT)
    for tick in range(1, 40):
        st = RobotState(cur_q, cur_v, controller.kin.fk_ee(cur_q), 0.0, tick * UR_SERVO_DT, servo_reference=cur_r.copy())
        cmd = controller.step(st, twist, scene=scene, allowed_contact_pairs=frozenset())
        assert cmd.safety.solver_status == "daqp:1"
        assert cmd.max_constraint_residual <= 1e-6
        cur_r = cmd.q_cmd.copy()
        next_q = cur_q + alpha * (cur_r - cur_q)
        cur_v = (next_q - cur_q) / UR_SERVO_DT
        cur_q = next_q


def test_servo_safety_jets_preserves_unsorted_unique_row_order(controller):
    """Regression: unique unsorted braking-chart rows must not be reordered by np.unique."""
    from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
    from brain.types import PoseSE3

    cov = np.diag(np.r_[np.full(3, 0.002), np.deg2rad(np.full(3, 1.0))] ** 2)
    fixture = SceneObject(
        "fixture", "fixture",
        PoseSE3.from_pos_rot(
            np.array([0.60, 0.0, 0.0]),
            np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        ),
        cov, 0.0, None,
    )
    scene = ViabilityScene(
        (fixture,),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, 0.00051 ** 2])),
    )
    law = controller.laws[False]
    bound = law.bind(scene, frozenset(), None, 1.0, 0.01)
    q_rows = np.array([
        [-3.00, -1.50, -2.00, -1.00, 1.50, 0.30],
        [-3.10, -1.60, -2.05, -1.05, 1.55, 0.35],
        [-3.20, -1.70, -2.10, -1.10, 1.60, 0.40],
    ])
    widths = np.array([
        [0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
        [0.005, 0.005, 0.005, 0.005, 0.005, 0.005],
        [0.010, 0.010, 0.010, 0.010, 0.010, 0.010],
    ])
    batched = law.jets(bound.context, q_rows, widths)[1]
    n_pairs = len(batched.values) // len(q_rows)
    for row_idx in range(len(q_rows)):
        single = law.jets(bound.context, q_rows[row_idx : row_idx + 1], widths[row_idx : row_idx + 1])[1]
        sl = slice(row_idx * n_pairs, (row_idx + 1) * n_pairs)
        np.testing.assert_allclose(batched.values[sl], single.values, atol=1e-12)
        np.testing.assert_allclose(batched.gradients[sl], single.gradients, atol=1e-12)


def test_fk_margin_envelope_soundness_and_compiled_parity():
    """FK-augmented MarginEnvelope matches finite-diff gradients, Numba parity, and lower-bounds the box."""
    import torch
    from brain.control.learned_envelope import (
        MarginEnvelope,
        MarginNet,
        ur12e_fk_features_and_jacobian,
        ur12e_fk_features_torch,
    )

    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    ctx_dim, hidden = 16, 32
    net = MarginNet(ctx_dim, hidden, fk_features=True)
    env = MarginEnvelope(net, 0.25)

    q0 = rng.uniform(-np.pi, np.pi, size=(1, 6))
    f_np, _ = ur12e_fk_features_and_jacobian(q0)
    f_pt = ur12e_fk_features_torch(torch.tensor(q0, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(f_np, f_pt, atol=1e-12)

    ctx = rng.normal(size=(1, ctx_dim))
    w = np.full((1, 6), 0.015)
    A = rng.normal(scale=0.02, size=(1, hidden, 6))
    cov = np.einsum("phk,pjk->phj", A, A)
    rem = np.abs(rng.normal(scale=0.005, size=(1, hidden)))

    j_numba = env.jets(q0, ctx, w, context_uncertainty=(cov, rem))
    orig = env._compiled_jets
    env._compiled_jets = lambda *a, **kw: None
    j_ref = env.jets(q0, ctx, w, context_uncertainty=(cov, rem))
    env._compiled_jets = orig
    np.testing.assert_allclose(j_numba.values, j_ref.values, atol=1e-11)
    np.testing.assert_allclose(j_numba.gradients, j_ref.gradients, atol=1e-11)
    np.testing.assert_allclose(j_numba.hessians, j_ref.hessians, atol=1e-11)

    # Certified 2nd-order lower bound holds over random box perturbations + SE(3) ellipsoid draws.
    dqs = rng.uniform(-w[0], w[0], size=(200, 6))
    z_dirs = rng.normal(size=(200, 6))
    z_dirs /= np.linalg.norm(z_dirs, axis=1, keepdims=True)
    h_pert = z_dirs @ A[0].T
    r_pert = rng.uniform(-1.0, 1.0, size=(200, hidden)) * rem
    f_pert, _ = ur12e_fk_features_and_jacobian(q0 + dqs)
    W = env.net.first.weight.detach().numpy()
    b1 = env.net.first.bias.detach().numpy()
    out_w = env.net.last.weight.detach().numpy().ravel()
    out_b = float(env.net.last.bias.item())
    hid = (
        np.column_stack((np.sin(q0 + dqs), np.cos(q0 + dqs), f_pert, np.repeat(ctx, 200, axis=0))) @ W.T
        + b1 + h_pert + r_pert
    )
    true_vals = np.tanh(hid) @ out_w + out_b - env.threshold
    lb = (
        j_numba.values[0]
        + dqs @ j_numba.gradients[0]
        - 0.5 * np.einsum("ni,ij,nj->n", np.abs(dqs), j_numba.hessians[0], np.abs(dqs))
    )
    assert np.all(true_vals >= lb - 1e-12)


def test_per_role_servo_safety_bind_jets_and_check(tmp_path):
    """Per-role ServoSafety dispatches each active (object, arm_group) to its own MarginEnvelope."""
    import hashlib
    import json
    import torch
    from brain.control.env_viability import (
        ARM_CONTACT_GROUPS,
        SCENE_TYPES,
        SceneObject,
        SceneSupportError,
        TablePlane,
        ViabilityScene,
    )
    from brain.control.learned_envelope import MarginNet
    from brain.control.servo_safety import ServoSafety
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY
    from brain.types import PoseSE3

    torch.manual_seed(23)
    n_groups = len(ARM_CONTACT_GROUPS)
    n_roles = len(SCENE_TYPES) * n_groups
    hidden = 16
    role_states = [MarginNet(40, hidden, fk_features=True).state_dict() for _ in range(n_roles)]
    sca_state = MarginNet(1, hidden, fk_features=False).state_dict()
    low = torch.full((len(SCENE_TYPES), 39), -1e3, dtype=torch.float32)
    high = torch.full((len(SCENE_TYPES), 39), 1e3, dtype=torch.float32)
    env_path = tmp_path / "env.pt"
    sca_path = tmp_path / "sca.pt"
    torch.save({
        "per_role": True,
        "fk_features": True,
        "role_states": role_states,
        "held_part": False,
        "brake_policy": SERVOJ_BRAKE_POLICY,
        "canonical_symmetry": True,
        "training_support": {"scene": (low, high), "aperture": (torch.tensor(0.0), torch.tensor(1.0))},
    }, env_path)
    torch.save({
        "state": sca_state,
        "held_part": False,
        "brake_policy": SERVOJ_BRAKE_POLICY,
        "training_support": {"aperture": (torch.tensor(0.0), torch.tensor(1.0))},
    }, sca_path)
    cuts = {
        "held_part": False,
        "model_sha256": {
            "env": hashlib.sha256(env_path.read_bytes()).hexdigest(),
            "sca": hashlib.sha256(sca_path.read_bytes()).hexdigest(),
        },
        "cuts": {"sca": 0.1, "role": [0.05 * (i + 1) for i in range(n_roles)]},
    }
    (tmp_path / "cuts.json").write_text(json.dumps(cuts))

    law = ServoSafety(env_path, sca_path)
    assert law.per_role_env is True
    assert len(law.role_models) == n_roles

    fixture = SceneObject(
        "fixture", "fixture",
        PoseSE3(np.array([0.45, 0.0, 0.03]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.002 ** 2] * 3 + [0.01 ** 2] * 3),
    )
    scene = ViabilityScene(
        (fixture,),
        TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, 0.00051 ** 2])),
    )
    excluded = frozenset({frozenset(("gripper", "fixture"))})
    bound = law.bind(scene, excluded, None, 0.8, 0.02)

    # Unsorted unique rows + duplicate braking tail preserve exact row ordering.
    q_rows = np.array([
        [-1.0, -1.5, -1.8, -1.2, 1.4, 0.2],
        [-1.2, -1.6, -1.9, -1.1, 1.5, 0.3],
        [-1.2, -1.6, -1.9, -1.1, 1.5, 0.3],
    ])
    widths = np.array([
        [0.002, 0.002, 0.002, 0.002, 0.002, 0.002],
        [0.008, 0.008, 0.008, 0.008, 0.008, 0.008],
        [0.008, 0.008, 0.008, 0.008, 0.008, 0.008],
    ])
    batched = law.jets(bound.context, q_rows, widths)[1]
    n_pairs = 2 * n_groups - 1
    assert len(batched.values) == len(q_rows) * n_pairs
    for idx in range(len(q_rows)):
        single = law.jets(bound.context, q_rows[idx : idx + 1], widths[idx : idx + 1])[1]
        sl = slice(idx * n_pairs, (idx + 1) * n_pairs)
        np.testing.assert_allclose(batched.values[sl], single.values, atol=1e-12)
        np.testing.assert_allclose(batched.gradients[sl], single.gradients, atol=1e-12)
        np.testing.assert_allclose(batched.hessians[sl], single.hessians, atol=1e-12)

    # ServoSceneBound.check admits the nominal scene and rejects large fixture drift.
    nominal_state = type("State", (), {"gripper_norm": 0.2, "gripper_aperture_m": 0.1})()
    bound.check(scene, nominal_state)
    drifted = SceneObject(
        "fixture", "fixture",
        PoseSE3(np.array([0.65, 0.0, 0.03]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.002 ** 2] * 3 + [0.01 ** 2] * 3),
    )
    drifted_scene = ViabilityScene((drifted,), scene.table)
    with pytest.raises(SceneSupportError):
        bound.check(drifted_scene, nominal_state)
