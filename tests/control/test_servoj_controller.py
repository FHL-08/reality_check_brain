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


def test_worker_binds_identified_payload_and_posterior(controller):
    transport = np.eye(4)
    transport[:3, 3] = [0.005, -0.006, 0.043]
    covariance = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
    part_id = "bolt_m16x50"
    held = SimpleNamespace(object_id="bolt", T_hand_object=transport, pose_covariance=covariance, probability=1.)
    scene = SimpleNamespace(objects=[SimpleNamespace(id="bolt", type_id=part_id)], held_parts=[held])
    compiler = vpp._ChartCompiler(controller.kin, controller.servo, controller.laws)
    compiler.bind_plant(scene, (part_id, transport))
    unloaded = vpp.RigidToolInertia().mass_at(CELL_HOME_Q)
    expected = vpp.RigidToolInertia(rigid_payload=(part_id, transport)).mass_at(CELL_HOME_Q)
    assert not np.allclose(expected, unloaded)
    np.testing.assert_allclose(compiler.tool.mass_at(CELL_HOME_Q), expected, atol=1e-11)
    assert np.all(compiler.payload.mass_matrix > 0)
    assert np.all(compiler.payload.gravity > 0)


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


def _ready_to_refresh(ctl):
    q = CELL_HOME_Q
    ctl._reference = q.copy()
    ctl._scene = SimpleNamespace(context=())
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._latency = deque(((10., .016),))
    return RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)


def test_worker_receives_radius_for_its_entire_deadline(controller, monkeypatch):
    ctl = controller
    state = _ready_to_refresh(ctl)
    monkeypatch.setattr(vpp.time, "perf_counter", lambda: 10.)
    intervals = []
    requests = []

    def radius(q, velocity, width, ticks, midpoint, center_shift):
        intervals.append(ticks)
        return np.full(12, ticks, dtype=float)

    def submit(_, *args):
        requests.append(args)
        return Future()

    ctl.chart = SimpleNamespace(horizon=900, elapsed=0, reference=state.q,
                                reference_width=np.full(6, .01), reference_rate=ctl.rate_cap,
                                transition=np.eye(12), handoff_radius=radius)
    monkeypatch.setattr(ctl._worker, "submit", submit)
    ctl._poll_refresh(state, np.zeros(6))
    assert intervals == [ctl._refresh_deadline - ctl._tick]
    assert intervals[0] >= np.ceil(.016 / UR_SERVO_DT)
    np.testing.assert_array_equal(requests[0][3], np.full(12, intervals[0]))
    ctl._pending.cancel()
    ctl._pending = None


@pytest.mark.parametrize("tick", [9, 10])
def test_late_refresh_does_not_reach_admission(controller, monkeypatch, tick):
    ctl = controller
    state = _ready_to_refresh(ctl)
    ctl._tick = tick
    ctl._refresh_deadline = 9
    ctl._deadline_wall = 10.015
    ctl._sent = 10.
    ctl._pending = Future()
    finished = 10.016 if tick == 9 else 10.014
    ctl._pending.set_result(vpp.PreparedChart(None, (), np.zeros(3), .014, finished))
    monkeypatch.setattr(vpp.time, "perf_counter", lambda: 10.020)
    monkeypatch.setattr(ctl, "_admit", lambda *args: pytest.fail("late chart reached admission"))
    ctl.chart = SimpleNamespace(horizon=80, elapsed=10, reference=state.q, reference_width=np.full(6, .01),
                                reference_rate=ctl.rate_cap, transition=np.eye(12),
                                handoff_radius=lambda *args: np.zeros(12))
    monkeypatch.setattr(ctl._worker, "submit", lambda *args: Future())
    ctl._poll_refresh(state, np.zeros(6))
    assert ctl.late_refreshes == ctl.rejected_refreshes == 1
    ctl._pending.cancel()
    ctl._pending = None


def test_grouped_tail_rows_keep_an_exact_hold_feasible_to_the_qp(controller):
    ctl = controller
    servo = ServoJ.cell_model()
    q = CELL_HOME_Q.copy()
    width = np.full(6, .002)
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), servo, q, np.zeros(6), q, width, np.full(6, .005), 4,
    )
    rng = np.random.default_rng(97)
    rows = 18
    chart.sample_index = np.zeros(rows, dtype=int)
    chart.sample_channel = np.arange(rows) % 2
    chart.state_rows = np.zeros((rows, 12))
    chart.target_rows = rng.normal(size=(rows, 6))
    chart.sample_bounds = np.full((chart.horizon + 1, 2), .0005)
    chart.steady_rows = np.zeros((2, 6))
    chart.tail_bounds = np.full(2, -1e-9)
    chart.tail_rows = np.ones(2)
    chart.epigraph_scale = 1.
    chart._tail_gradients = chart.epigraph_scale * np.einsum("ij,njk->nik", chart.metric, matrix_powers(chart.transition, chart.horizon))
    offset = np.zeros(6)
    offset[0] = width[0] / 100
    chart.applied_reference = chart.reference + offset
    chart.reference_rate = np.full(6, .4)
    chart.levers = np.ones((3, 6))

    a, b = chart.matrices(chart.reference_rate)
    assert a.shape == (52, 24)
    witness = chart.witness(a.shape[1])
    assert np.max(a @ witness - b) <= vpp._NUMERIC_TOL

    chart.servo_uncertainty = ctl.identification.prior
    ctl.chart = chart
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._margins = np.zeros(3)
    ctl._reference = ctl._last_sent = chart.applied_reference.copy()
    ctl._previous_rate = np.zeros(6)
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    command = ctl._solve_chart(state, TwistCommand(np.zeros(3), np.zeros(3), 0., "grouped hold"))
    assert command.safety.solver_status.split(";", 1)[0] in ("Solved", "AlmostSolved")
    assert np.max(np.abs(command.q_dot_cmd)) < 1e-9
    assert command.max_constraint_residual <= vpp._NUMERIC_TOL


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


def test_qp_infeasible_solver_step_is_clipped_to_certified_hold(controller, monkeypatch):
    ctl = controller
    q = CELL_HOME_Q.copy()
    width = np.full(6, .002)
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q, width,
        np.full(6, .005), 4,
    )
    chart.reference_rate = np.full(6, .4)
    chart.levers = np.ones((3, 6))
    chart.matrices = lambda *args, **kwargs: (np.vstack((np.eye(6), -np.eye(6))), np.zeros(12))
    chart.servo_uncertainty = ctl.identification.prior
    ctl.chart = chart
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._margins = np.zeros(3)
    ctl._reference = ctl._last_sent = chart.applied_reference.copy()
    ctl._previous_rate = np.zeros(6)

    class Result:
        status = __import__("clarabel").SolverStatus.Solved
        x = np.r_[np.full(6, 100.), np.zeros(18)]

    class Solver:
        def solve(self):
            return Result()

    monkeypatch.setattr(ctl, "_solver", lambda *args, **kwargs: Solver())
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    command = ctl._solve_chart(state, TwistCommand(np.zeros(3), np.zeros(3), 0., "residual gate"))
    assert command.max_constraint_residual <= vpp._NUMERIC_TOL
    assert np.max(np.abs(command.q_dot_cmd)) <= 2e-8


def test_qp_malformed_solver_output_is_a_surfaced_defect(controller, monkeypatch):
    ctl = controller
    q = CELL_HOME_Q.copy()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q,
        np.full(6, .002), np.full(6, .005), 4,
    )
    chart.reference_rate = np.full(6, .4)
    chart.levers = np.ones((3, 6))
    chart.matrices = lambda *args, **kwargs: (np.vstack((np.eye(6), -np.eye(6))), np.zeros(12))
    chart.servo_uncertainty = ctl.identification.prior
    ctl.chart = chart
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._margins = np.zeros(3)
    ctl._reference = ctl._last_sent = chart.applied_reference.copy()
    ctl._previous_rate = np.zeros(6)

    class Result:
        status = __import__("clarabel").SolverStatus.Solved
        x = np.r_[np.nan, np.zeros(17)]

    class Solver:
        def solve(self):
            return Result()

    monkeypatch.setattr(ctl, "_solver", lambda *args, **kwargs: Solver())
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    with pytest.raises(vpp.CommandKernelError, match="malformed rate"):
        ctl._solve_chart(state, TwistCommand(np.zeros(3), np.zeros(3), 0., "malformed solver"))


def test_qp_solver_exception_is_a_surfaced_defect(controller, monkeypatch):
    ctl = controller
    q = CELL_HOME_Q.copy()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q,
        np.full(6, .002), np.full(6, .005), 4,
    )
    chart.reference_rate = np.full(6, .4)
    chart.levers = np.ones((3, 6))
    chart.matrices = lambda *args, **kwargs: (np.vstack((np.eye(6), -np.eye(6))), np.zeros(12))
    chart.servo_uncertainty = ctl.identification.prior
    ctl.chart = chart
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._margins = np.zeros(3)
    ctl._reference = ctl._last_sent = chart.applied_reference.copy()
    ctl._previous_rate = np.full(6, .3)

    def broken(*_args, **_kwargs):
        raise RuntimeError("injected solver crash")

    monkeypatch.setattr(ctl, "_solver", broken)
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    with pytest.raises(vpp.CommandKernelError, match="admission solve failed"):
        ctl._solve_chart(state, TwistCommand(np.zeros(3), np.zeros(3), 0., "solver crash"))


def test_uncertainty_inflation_surfaces_old_narrow_chart_defect(controller):
    ctl = controller
    q = CELL_HOME_Q.copy()
    chart = SimpleNamespace(servo_uncertainty=SimpleNamespace(covers=lambda _reachable: False))
    ctl.chart = chart
    ctl._reference = q.copy()
    ctl._previous_rate = np.zeros(6)
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    chart.reference_rate = np.full(6, .4)
    chart.matrices = lambda *args, **kwargs: (np.vstack((np.eye(6), -np.eye(6))), np.zeros(12))
    chart.decision = lambda rate, variables: rate
    chart.transition = np.eye(12)
    chart.x = np.zeros(12)
    chart.position_input = np.zeros((12, 6))
    chart.reference = q.copy()
    chart.error = np.zeros((2, 12))
    chart.elapsed = 0
    chart.levers = np.ones((3, 6))
    ctl._last_sent = q.copy()
    ctl._tracking = np.zeros((6, 6)), np.eye(6)
    ctl._margins = np.zeros(3)
    with pytest.raises(vpp.CommandKernelError, match="does not cover"):
        ctl._solve_chart(state, TwistCommand(np.zeros(3), np.zeros(3), 0., "invalidated chart"))


def test_refresh_dispatch_keeps_identified_nominal_payload(controller, monkeypatch):
    ctl = controller
    q = CELL_HOME_Q.copy()
    transport = np.eye(4)
    transport[:3, 3] = [.005, -.006, .043]
    held = SimpleNamespace(object_id="bolt", T_hand_object=transport, probability=1.)
    scene = SimpleNamespace(objects=[SimpleNamespace(id="bolt", type_id="bolt_m16x50")], held_parts=[held])
    state = RobotState(q, np.zeros(6), ctl.kin.fk_ee(q), 0., 0., servo_reference=q)
    bound = SimpleNamespace(context=(), check=lambda *_args: None)
    law = SimpleNamespace(bind=lambda *_args, **_kwargs: bound)
    monkeypatch.setitem(ctl.laws, True, law)
    submissions = []

    class Immediate:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

    def submit(function, *args):
        submissions.append((function, args))
        if function is vpp._bind_worker:
            return Immediate(.001)
        return Immediate(vpp.PreparedChart(None, (), np.zeros(3), .001, 0.))

    monkeypatch.setattr(ctl._worker, "submit", submit)
    monkeypatch.setattr(ctl, "_admit", lambda *_args: True)
    ctl.refresh(state, scene, twist_cmd=TwistCommand(np.zeros(3), np.zeros(3), 0., "payload"))
    payload_calls = [args[1] for function, args in submissions if function is vpp._bind_worker]
    assert payload_calls
    assert all(nominal is not None and nominal[0] == "bolt_m16x50" for nominal in payload_calls)
    assert all(np.array_equal(nominal[1], transport) for nominal in payload_calls)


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


def test_effort_rows_use_exact_preclipping_parameter_endpoints(controller):
    ctl = controller
    q = CELL_HOME_Q.copy()
    servo = ServoJ.cell_model()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), servo, q, np.zeros(6), q,
        np.full(6, .002), np.zeros(6), 4,
        servo_uncertainty=__import__("brain.control.servo_uncertainty", fromlist=["ServoUncertaintySet"]).ServoUncertaintySet(
            .99 * np.ones(6), 1.01 * np.ones(6), .99 * np.ones(6), 1.01 * np.ones(6), 2,
        ),
    )
    chart.reference_rate = np.full(6, .4)
    empty = MarginJets(np.array([10.]), np.zeros((1, 6)), np.zeros((1, 6, 6)))
    rows = vpp.servo_chart_rows(
        chart, ctl.kin, ctl.limits, -vpp.UR12E_TAU_MAX, vpp.UR12E_TAU_MAX,
        np.zeros((1, 6)), np.zeros(1), empty, empty,
    )
    torque_start = 37
    rows_per_joint = 8
    assert len(rows.labels) >= torque_start + 6 * rows_per_joint
    np.testing.assert_allclose(
        rows.limits[torque_start:torque_start + 6 * rows_per_joint],
        np.concatenate([np.tile(np.repeat(vpp.UR12E_TAU_MAX[joint], 2), 4) for joint in range(6)]),
    )
    joint0 = rows.plant[torque_start:torque_start + rows_per_joint, 0]
    assert np.any(np.isclose(joint0, -0.99 * chart.kp[0]))
    assert np.any(np.isclose(joint0, -1.01 * chart.kp[0]))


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


def test_recovery_certificate_does_not_delete_negative_margin_rows(controller):
    q = CELL_HOME_Q.copy()
    chart = ServoJChart(
        vpp.RigidToolInertia().local(q), ServoJ.cell_model(), q, np.zeros(6), q,
        np.full(6, .002), np.zeros(6), 4,
    )
    chart.recovery_certificate = object()
    negative = MarginJets(np.array([-0.2]), np.ones((1, 6)) / np.sqrt(6), np.zeros((1, 6, 6)))
    rows = vpp.servo_chart_rows(
        chart, ctl_kin(controller), controller.limits, -vpp.UR12E_TAU_MAX, vpp.UR12E_TAU_MAX,
        np.zeros((1, 6)), np.zeros(1), negative,
    )
    labels = np.asarray(rows.labels)
    margin_limits = rows.limits[labels == "scene-margin"]
    assert len(margin_limits) == 1
    assert margin_limits[0] == pytest.approx(-0.2)


def ctl_kin(controller):
    return controller.kin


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
