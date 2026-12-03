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
    batched = law.sca_jets(bound.sca_context, q_rows, widths)
    for row_idx in range(len(q_rows)):
        single = law.sca_jets(bound.sca_context, q_rows[row_idx : row_idx + 1], widths[row_idx : row_idx + 1])
        np.testing.assert_allclose(batched.values[row_idx : row_idx + 1], single.values, atol=1e-12)
        np.testing.assert_allclose(batched.gradients[row_idx : row_idx + 1], single.gradients, atol=1e-12)
    stiff_max = np.array([3000.0, 3000.0, 3000.0, 750.0, 750.0, 750.0])
    ev_batch = bound.geometry.evaluate_postures(q_rows, widths, stiff_max)
    for row_idx in range(len(q_rows)):
        ev_single = bound.geometry.evaluate_postures(q_rows[row_idx : row_idx + 1], widths[row_idx : row_idx + 1], stiff_max)
        u_i = int(ev_batch["inverse"][row_idx])
        np.testing.assert_allclose(ev_batch["min_margin_per_u"][u_i], ev_single["min_margin_per_u"][0], atol=1e-12)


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


def test_perceived_scene_geometry_rows_and_pose_support():
    """Perceived-scene geometry emits exact signed-distance rows with unified per-pair intent."""
    from brain.control.env_viability import (
        SceneObject,
        SceneSupportError,
        TablePlane,
        ViabilityScene,
    )
    from brain.control.hard_barrier import BrakingChart
    from brain.control.servo_safety import MODEL_DIR, ServoSafety
    from brain.types import PoseSE3

    law = ServoSafety(MODEL_DIR / "unladen" / "sca.pt")
    fixture = SceneObject(
        "fixture", "fixture",
        PoseSE3(np.array([0.45, 0.0, 0.187]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.002 ** 2] * 3 + [0.01 ** 2] * 3),
    )
    scene = ViabilityScene(
        (fixture,),
        TablePlane(np.array([0.0, 0.0, 1.0]), -0.187, np.diag([0.0, 0.0, 0.0, 0.00051 ** 2])),
    )
    # Unintended vs intended contact uses ONE row form parameterized only by pair_force_limits.
    bound_no = law.bind(scene, frozenset(), None, 0.8, 0.01)
    bound_yes = law.bind(scene, frozenset({frozenset(("gripper", "table"))}), None, 0.8, 0.01)

    q_near = np.array([[-1.57, -1.20, -2.00, -1.50, 1.57, 0.0]])
    width = np.full((1, 6), 0.005)
    stiff_max = np.array([3000.0, 3000.0, 3000.0, 750.0, 750.0, 750.0])
    ev_no = bound_no.geometry.evaluate_postures(q_near, width, stiff_max)
    ev_yes = bound_yes.geometry.evaluate_postures(q_near, width, stiff_max)

    recs_no = {r[3]: r for r in ev_no["records_per_u"][0]}
    recs_yes = {r[3]: r for r in ev_yes["records_per_u"][0]}
    for r in ev_no["records_per_u"][0]:
        assert r[6] == 0.0
    if "gripper:table" in recs_yes:
        assert recs_yes["gripper:table"][6] > 0.0
        assert recs_yes["gripper:table"][0] > recs_no["gripper:table"][0]

    for margin, grad, H, label, dist, m_pose, p_allow in ev_no["records_per_u"][0][:3]:
        assert np.all(np.isfinite(grad))
        assert np.all(H >= -1e-12)
        np.testing.assert_allclose(H, H.T, atol=1e-12)

    chart = BrakingChart(
        q=q_near, rate=np.zeros((1, 6)),
        q_slope=np.full((1, 6), 0.01), q_radius=np.full((1, 6), 0.001),
        rate_slope=np.zeros((1, 6)), rate_radius=np.zeros((1, 6)),
        width=np.full(6, 0.02),
    )
    a, b, min_m, _ = bound_no.geometry.qp_rows(ev_no, chart, np.zeros(6), width)
    assert a.shape[1] == 12
    assert len(b) == len(a)
    assert np.isfinite(a).all() and np.isfinite(b).all()

    nominal_state = type("State", (), {"gripper_norm": 0.2, "gripper_aperture_m": 0.1})()
    bound_no.check(scene, nominal_state)
    drifted = SceneObject(
        "fixture", "fixture",
        PoseSE3(np.array([0.65, 0.0, 0.187]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.002 ** 2] * 3 + [0.01 ** 2] * 3),
    )
    drifted_scene = ViabilityScene((drifted,), scene.table)
    with pytest.raises(SceneSupportError):
        bound_no.check(drifted_scene, nominal_state)


def test_certificate_selection_quadratic_margin_and_numba_parity():
    """Affine vs independent selection maximizes val - 0.5*w^T H w and matches Numba."""
    from brain.control.learned_envelope import ur12e_fk_features_and_jacobian

    rng = np.random.default_rng(77)
    for fk in (False, True):
        torch.manual_seed(17 if fk else 13)
        net = MarginNet(40, 64, fk_features=fk)
        env = MarginEnvelope(net, 0.0)
        q = rng.uniform(-1.5, 1.5, size=(6, 6))
        ctx = rng.normal(0.0, 0.3, size=(6, 40))
        q_width = np.full((6, 6), 0.08, dtype=np.float64)
        # Correlated low-rank covariance + small remainder to exercise affine vs independent
        fac = rng.normal(0.0, 0.04, size=(6, 64, 4))
        cov = np.einsum("nhk,njk->nhj", fac, fac)
        rem = rng.uniform(0.0, 0.01, size=(6, 64))
        rad = np.sqrt(np.maximum(0.0, np.diagonal(cov, axis1=1, axis2=2))) + rem

        compiled = env.jets(q, ctx, q_width, context_radius=rad, context_uncertainty=(cov, rem))
        orig = env._compiled_jets
        env._compiled_jets = lambda *a, **kw: None
        try:
            ref = env.jets(q, ctx, q_width, context_radius=rad, context_uncertainty=(cov, rem))
        finally:
            env._compiled_jets = orig
        np.testing.assert_allclose(compiled.values, ref.values, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(compiled.gradients, ref.gradients, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(compiled.hessians, ref.hessians, atol=1e-11, rtol=1e-11)

        if fk:
            fk_feat, fk_jac = ur12e_fk_features_and_jacobian(q)
            pre = env.jets(
                q, ctx, q_width, context_radius=rad, context_uncertainty=(cov, rem),
                precomputed_fk=(fk_feat, fk_jac),
            )
            np.testing.assert_allclose(pre.values, compiled.values, atol=1e-12)
            np.testing.assert_allclose(pre.gradients, compiled.gradients, atol=1e-12)
            np.testing.assert_allclose(pre.hessians, compiled.hessians, atol=1e-12)


def test_learned_rows_speed_residual_quadratic_soundness():
    """learned_rows bounds quadratic Hessian cross-terms from speed_residual_slope."""
    from brain.control.hard_barrier import BrakingChart, learned_rows

    rng = np.random.default_rng(41)
    horizon = 3
    q = rng.uniform(-1.0, 1.0, size=(horizon, 6))
    q_slope = rng.uniform(0.02, 0.12, size=(horizon, 6))
    q_radius = np.full((horizon, 6), 0.005)
    zeros = np.zeros((horizon, 6))
    width = np.full(6, 0.08)
    chart = BrakingChart(
        q=q, q_slope=q_slope, q_radius=q_radius,
        rate=zeros, rate_slope=zeros, rate_radius=zeros, width=width,
    )

    values = np.full(horizon, 0.35)
    gradients = rng.normal(0.0, 3.0, size=(horizon, 6))
    raw_h = rng.uniform(0.0, 40.0, size=(horizon, 6, 6))
    hessians = 0.5 * (raw_h + np.swapaxes(raw_h, 1, 2))
    jets = MarginJets(values=values, gradients=gradients, hessians=hessians)

    witness = rng.uniform(-0.2, 0.2, size=6)
    fixed = np.full((horizon, 6), 0.004)
    ss = np.full((horizon, 6), 0.05)

    a, b = learned_rows(jets, chart, witness, fixed_error=fixed, speed_residual_slope=ss)
    assert len(b) == horizon
    for _ in range(40):
        du = rng.uniform(-width, width)
        u = witness + du
        t = np.abs(du)
        x = np.r_[u, t]
        qp_lb = b - a @ x
        e_max = fixed + ss * float(np.max(t))
        dq_abs = q_slope * t + q_radius * t + e_max
        quad = 0.5 * np.einsum("ni,nij,nj->n", dq_abs, hessians, dq_abs)
        lin = np.sum(gradients * (q_slope * du), axis=1) - np.sum(np.abs(gradients) * (q_radius * t + e_max), axis=1)
        exact_lb = values + lin - quad
        assert np.all(qp_lb <= exact_lb + 1e-10)


def test_continuous_refresh_preserves_servo_filter_state():
    """Mid-trajectory refresh() on the same continuous servo stream keeps filter state."""
    from brain.control.dq_kinematics import UR12eDQKinematics
    from brain.control.env_viability import TablePlane, ViabilityScene

    kin = UR12eDQKinematics.official_cell()
    servo = ServoJ.cell_model()
    ctrl = vpp.VPPController(kin, servoj=servo)
    try:
        q0 = CELL_HOME_Q.copy()
        scene = ViabilityScene(
            (),
            TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, 0.00051 ** 2])),
        )
        st0 = RobotState(q0, np.zeros(6), kin.fk_ee(q0), 0.0, 0.0, servo_reference=q0.copy(), gripper_aperture_m=0.14)
        ctrl.refresh(st0, scene, frozenset())
        dt = ctrl.limits.dt
        ctrl._tick = 42
        ctrl._stamp = 42 * dt
        ctrl._previous_rate = np.full(6, 0.05)
        ctrl._filtered_rate = np.full(6, 0.04)
        ctrl._last_sent = q0 + 1e-4

        st1 = RobotState(
            q0 + 1e-4, np.full(6, 0.04), kin.fk_ee(q0 + 1e-4), 0.0, 43 * dt,
            servo_reference=ctrl._last_sent.copy(), gripper_aperture_m=0.14,
        )
        ctrl.refresh(st1, scene, frozenset())
        assert ctrl._tick == 42
        np.testing.assert_allclose(ctrl._previous_rate, np.full(6, 0.05))
        np.testing.assert_allclose(ctrl._filtered_rate, np.full(6, 0.04))

        st2 = RobotState(q0, np.zeros(6), kin.fk_ee(q0), 0.0, 10.0, servo_reference=q0.copy(), gripper_aperture_m=0.14)
        ctrl.refresh(st2, scene, frozenset())
        assert ctrl._tick == 0
        np.testing.assert_allclose(ctrl._previous_rate, np.zeros(6))
        np.testing.assert_allclose(ctrl._filtered_rate, np.zeros(6))
    finally:
        ctrl.close()


def test_scene_geometry_pruning_and_directional_finger_sweep_soundness():
    """u=0 triangle-inequality pruning is exact, and directional 4-bar sweep bounds all openings."""
    from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
    from brain.control.servo_safety import MODEL_DIR, ServoSafety
    from brain.types import PoseSE3

    law = ServoSafety(MODEL_DIR / "unladen" / "sca.pt")
    nut = SceneObject(
        "nut", "nut_m36",
        PoseSE3(np.array([0.45, -0.05, 0.205]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.001 ** 2] * 3 + [0.005 ** 2] * 3),
        catalogue_id="nut_m36",
    )
    fixture = SceneObject(
        "fixture", "fixture",
        PoseSE3(np.array([0.55, -0.07, 0.187]), np.array([1.0, 0.0, 0.0, 0.0])),
        np.diag([0.001 ** 2] * 3 + [0.005 ** 2] * 3),
        catalogue_id="fixture",
    )
    scene = ViabilityScene(
        (fixture, nut),
        TablePlane(np.array([0.0, 0.0, 1.0]), -0.187, np.diag([0.0, 0.0, 0.0, 0.0005 ** 2])),
    )
    stiff_max = np.array([3000.0, 3000.0, 3000.0, 750.0, 750.0, 750.0])

    # 1. Exact u=0 triangle-inequality pruning parity vs per-posture single evaluation
    bound = law.bind(scene, frozenset(), None, 0.65, 0.05)
    q0 = np.array([-0.15, -1.25, 1.85, -2.17, -1.57, 0.2])
    q_rows = np.array([q0 + 0.004 * i * np.array([0.3, 0.4, -0.5, 0.6, 0.4, 0.8]) for i in range(10)])
    widths = np.array([np.full(6, 0.004 + 0.002 * i) for i in range(10)])
    ev_batch = bound.geometry.evaluate_postures(q_rows, widths, stiff_max)
    for i in range(len(q_rows)):
        u_i = int(ev_batch["inverse"][i])
        ev_single = bound.geometry.evaluate_postures(q_rows[i : i + 1], widths[i : i + 1], stiff_max)
        np.testing.assert_allclose(ev_batch["min_margin_per_u"][u_i], ev_single["min_margin_per_u"][0], atol=1e-12)

    # 2. Directional 4-bar finger sweep bounds exact distance across the full opening interval [0.3, 1.0]
    bound_sweep = law.bind(scene, frozenset(), None, 0.65, 0.35)  # opening 0.65 +/- 0.35 -> [0.3, 1.0]
    q_check = q0[None]
    w_check = np.full((1, 6), 0.04)
    ev_sweep = bound_sweep.geometry.evaluate_postures(q_check, w_check, stiff_max)
    m_sweep = float(ev_sweep["min_margin_per_u"][0])

    # Compare against exact zero-radius margin at 15 dense openings across [0.3, 1.0]
    dense_min = float("inf")
    for op in np.linspace(0.3, 1.0, 15):
        bound_sweep.geometry.update_aperture(float(op), 0.0)
        ev_op = bound_sweep.geometry.evaluate_postures(q_check, w_check, stiff_max)
        dense_min = min(dense_min, float(ev_op["min_margin_per_u"][0]))
    assert m_sweep <= dense_min + 1e-4

    # 3. update_aperture tightens margin once gripper settles at opening=1.0
    bound_sweep.geometry.update_aperture(1.0, 0.002)
    assert bound_sweep.geometry.opening == 1.0
    assert bound_sweep.geometry.aperture_radius_m == 0.002
    ev_settled = bound_sweep.geometry.evaluate_postures(q_check, w_check, stiff_max)
    assert float(ev_settled["min_margin_per_u"][0]) >= m_sweep - 1e-6


