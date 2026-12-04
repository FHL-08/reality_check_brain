import numpy as np

from brain.control.dq_kinematics import CELL_HOME_Q
from brain.control.servo_energy import certify_servo_energy
from brain.control.servo_uncertainty import ServoUncertaintySet
from brain.control.ur_servo import ServoJ
from brain.control.vpp_controller import RigidToolInertia


def _certify(scan=False):
    servo = ServoJ.cell_model()
    mass = RigidToolInertia().local(CELL_HOME_Q).mass
    return certify_servo_energy(
        mass, servo.stiffness, servo.damping, ServoUncertaintySet.wide_assumption(),
        reference_rate=np.full(6, 0.01), full_vertex_scan=scan,
    ), mass, servo


def test_affine_energy_lmi_covers_wide_uncertainty_box():
    certificate, _, _ = _certify()
    assert certificate.stable
    assert certificate.damping_margin > 40
    assert certificate.inertial_margin > 0
    assert certificate.delay_input_energy_bound > 0


def test_full_vertex_energy_scan_contracts_and_worst_vertex_is_covered():
    certificate, _mass, _servo = _certify(scan=True)
    assert certificate.worst_vertex_energy_ratio < 1
    assert certificate.worst_vertex_energy_ratio > 0.998


def test_dropping_worst_affine_vertex_loses_certificate_margin():
    certificate, _mass, servo = _certify()
    uncertainty = ServoUncertaintySet.wide_assumption()
    # The damping/inertial affine worst case is high stiffness + low damping.
    # Dropping that vertex must remove the binding proof obligation.
    stiffness = servo.stiffness * uncertainty.stiffness_low
    damping = servo.damping * uncertainty.damping_high
    wrong_margin = np.linalg.eigvalsh(2 * np.diag(damping) - 0.002 * np.diag(stiffness))[0]
    assert wrong_margin > certificate.damping_margin
    assert certificate.damping_margin < 200


def test_exact_energy_schur_factorization_for_dense_mass_matrix():
    from brain.control.servo_energy import energy_matrix, servo_core_matrix

    rng = np.random.default_rng(4)
    dt = 0.002
    for _ in range(10):
        basis = rng.normal(size=(6, 6))
        mass = basis.T @ basis + np.eye(6)
        stiffness = np.diag(rng.uniform(150.0, 400.0, 6))
        damping = np.diag(rng.uniform(30.0, 90.0, 6))
        c1 = mass + 2 * dt * damping - dt**2 * stiffness
        c2 = 2 * damping - dt * stiffness
        if np.linalg.eigvalsh(c1)[0] <= 0 or np.linalg.eigvalsh(c2)[0] <= 0:
            continue
        transition = servo_core_matrix(mass, np.diag(stiffness), np.diag(damping), dt)
        metric = energy_matrix(mass, np.diag(stiffness), dt)
        decrease = metric - transition.T @ metric @ transition
        q11 = decrease[:6, :6]
        q01 = decrease[:6, 6:]
        q22 = decrease[6:, 6:]
        capacity = mass + dt * damping
        expected_q11 = dt**2 * stiffness @ np.linalg.solve(capacity, c1 @ np.linalg.solve(capacity, stiffness))
        # solve(C,K) is C^-1 K; transpose symmetry makes the sandwich exact.
        np.testing.assert_allclose(q11, expected_q11, rtol=1e-10, atol=1e-10)
        schur = q22 - q01.T @ np.linalg.solve(q11, q01)
        expected_schur = mass @ np.linalg.solve(c1, c2) / dt
        np.testing.assert_allclose(schur, expected_schur, rtol=1e-8, atol=1e-8)
        assert np.linalg.eigvalsh(decrease)[0] > 0
        return
    raise AssertionError("random gain draw did not enter the certified positive cone")


def test_delay_input_bound_scales_with_every_queued_tick():
    certificate, _mass, servo = _certify()
    rate = np.full(6, 0.01)
    stiffness = servo.stiffness * ServoUncertaintySet.wide_assumption().stiffness_high
    one_tick = float(np.sqrt((0.002 * rate) @ np.diag(stiffness) @ (0.002 * rate)))
    assert certificate.delay_ticks == 2
    assert certificate.delay_input_energy_bound == np.float64(3 * one_tick)
    assert certificate.delay_input_energy_bound > 2 * one_tick


def _impulse_fixture(horizon=24, width=5e-4, payload=0.0):
    from brain.control.servo_energy import certify_lifted_impulse_tube

    servo = ServoJ.cell_model()
    uncertainty = ServoUncertaintySet.wide_assumption()
    center_k = servo.stiffness * (uncertainty.stiffness_low + uncertainty.stiffness_high) / 2
    center_d = servo.damping * (uncertainty.damping_low + uncertainty.damping_high) / 2
    mass = RigidToolInertia().local(CELL_HOME_Q).mass
    payload_matrix = payload * np.diag([1.0, 0.8, 0.6, 0.4, 0.2, 0.1])
    tube = certify_lifted_impulse_tube(
        mass, payload, center_k, center_d, uncertainty,
        horizon=horizon, reference_rate=np.full(6, 0.2),
        reference_width=np.full(6, width), disturbance_torque=np.zeros(6),
        mass_variation_matrix=payload_matrix, delay_ticks=2,
    )
    return tube, mass, servo, uncertainty, center_k, center_d, payload_matrix, width, horizon


def _commands(width, horizon, seed=11):
    rng = np.random.default_rng(seed)
    commands = np.zeros((horizon, 6))
    x = np.zeros(6)
    for tick in range(horizon):
        x += rng.uniform(-1.0, 1.0, 6) * 0.2 * 0.002
        x = np.clip(x, -width, width)
        commands[tick] = x
    return commands


def _simulate_delay_deviation(mass, stiffness, damping, nominal, commands, delay, disturbance_mass=None):
    from brain.control.plant_servo import AffineServo
    from brain.control.ur_servo import UR_SERVO_DT

    mass = mass if disturbance_mass is None else disturbance_mass
    actual_model = AffineServo(mass, stiffness, damping, UR_SERVO_DT, 1.0, velocity_feedforward=False)
    a_actual = actual_model.transition[:12, :12]
    b_actual = actual_model.force_input[:12] * stiffness
    a_nominal, b_nominal = nominal
    actual = np.zeros(12)
    nominal_state = np.zeros(12)
    queue = [np.zeros(6) for _ in range(delay)]
    rows = []
    for command in commands:
        queue.append(command)
        delayed = queue.pop(0)
        actual = a_actual @ actual + b_actual @ delayed
        nominal_state = a_nominal @ nominal_state + b_nominal @ command
        rows.append(np.abs(actual - nominal_state))
    return np.asarray(rows)


def _tube_limits_by_tick(tube):
    return np.column_stack((
        tube.position_radius[1:], 0.002 * tube.velocity_radius[1:],
    ))


def _assert_contained_by_tick(rows, tube, tolerance=2e-5):
    assert np.all(rows <= _tube_limits_by_tick(tube) + tolerance)


def test_lifted_impulse_tube_contains_vertices_interior_delay_and_payload_extremes():
    tube, mass, servo, uncertainty, center_k, center_d, payload_matrix, width, horizon = _impulse_fixture(payload=0.05)
    assert tube.vertex_count >= 4096
    assert tube.queue_radius.shape == (horizon + 1, 2, 6)
    assert np.all(tube.queue_radius >= 0)
    assert tube.delay_ticks == 2

    from brain.control.plant_servo import AffineServo
    from brain.control.servo_energy import _dense_servo_system, _servo_vertices
    from brain.control.ur_servo import UR_SERVO_DT

    nominal_model = AffineServo(mass, center_k, center_d, UR_SERVO_DT, 1.0, velocity_feedforward=False)
    nominal = nominal_model.transition[:12, :12], nominal_model.force_input[:12] * center_k
    commands = _commands(width, horizon)

    # Batch every gain-ratio vertex at the centre mass, with the actuator
    # target queue shifting commands by two ticks.
    stiffness_rows, damping_rows = _servo_vertices(center_k, center_d, uncertainty)
    a, b, _torque = _dense_servo_system(mass, stiffness_rows, damping_rows, UR_SERVO_DT)
    a = a.astype(float)
    b = b.astype(float)
    actual = np.zeros((len(a), 12))
    nominal_state = np.zeros(12)
    queue = [np.zeros(6), np.zeros(6)]
    vertex_rows = []
    for command in commands:
        queue.append(command)
        delayed = queue.pop(0)
        actual = np.einsum("nij,nj->ni", a, actual) + np.einsum("nij,j->ni", b, delayed)
        nominal_state = nominal[0] @ nominal_state + nominal[1] @ command
        vertex_rows.append(np.max(np.abs(actual - nominal_state), axis=0))
    _assert_contained_by_tick(np.asarray(vertex_rows), tube)

    # Interior ratio draws are covered too; they are not used as proof points.
    rng = np.random.default_rng(19)
    for _ in range(6):
        stiffness = servo.stiffness * rng.uniform(uncertainty.stiffness_low, uncertainty.stiffness_high)
        damping = servo.damping * rng.uniform(uncertainty.damping_low, uncertainty.damping_high)
        rows = _simulate_delay_deviation(mass, stiffness, damping, nominal, commands, 2)
        _assert_contained_by_tick(rows, tube)

    # Payload inertia is in the mass matrix. Check both no-extra-payload and
    # full-positive-payload extremes rather than an additive torque residual.
    stiffness = servo.stiffness * uncertainty.stiffness_high
    damping = servo.damping * uncertainty.damping_low
    for actual_mass in (mass, mass + 0.37 * payload_matrix, mass + payload_matrix):
        rows = _simulate_delay_deviation(
            mass, stiffness, damping, nominal, commands, 2, disturbance_mass=actual_mass,
        )
        _assert_contained_by_tick(rows, tube)


def test_lifted_impulse_tube_payload_and_delay_are_load_bearing():
    # Isolate payload and delay in an exact-gain plant; the wide gain box is
    # conservative enough otherwise to mask this mutant even when unsafe.
    tube, mass, servo, _uncertainty, _center_k, _center_d, payload_matrix, width, horizon = _impulse_fixture(payload=0.05)
    exact = ServoUncertaintySet(np.ones(6), np.ones(6), np.ones(6), np.ones(6), 2)
    nominal_model = __import__("brain.control.plant_servo", fromlist=["AffineServo"]).AffineServo(
        mass, servo.stiffness, servo.damping, 0.002, 1.0, velocity_feedforward=False,
    )
    nominal = nominal_model.transition[:12, :12], nominal_model.force_input[:12] * servo.stiffness
    commands = _commands(width, horizon, seed=23)
    payload_peak = _simulate_delay_deviation(
        mass, servo.stiffness, servo.damping, nominal, commands, 0,
        disturbance_mass=mass + payload_matrix,
    )

    from brain.control.servo_energy import certify_lifted_impulse_tube
    no_payload = certify_lifted_impulse_tube(
        mass, 0.0, servo.stiffness, servo.damping, exact,
        horizon=horizon, reference_rate=np.full(6, 0.2),
        reference_width=np.full(6, width), disturbance_torque=np.zeros(6),
        mass_variation_matrix=np.zeros((6, 6)), delay_ticks=0,
    )
    assert np.any(payload_peak > _tube_limits_by_tick(no_payload) + 1e-8)

    no_delay = certify_lifted_impulse_tube(
        mass, 0.0, servo.stiffness, servo.damping, exact,
        horizon=horizon, reference_rate=np.full(6, 0.2),
        reference_width=np.full(6, width), disturbance_torque=np.zeros(6),
        mass_variation_matrix=np.zeros((6, 6)), delay_ticks=0,
    )
    assert no_delay.queue_radius.shape[1] == 0
    assert np.max(tube.queue_radius) > 0
    delayed_peak = _simulate_delay_deviation(
        mass, servo.stiffness, servo.damping, nominal, commands, 2,
    )
    assert np.any(delayed_peak > _tube_limits_by_tick(no_delay) + 1e-8)


def test_lifted_impulse_tube_dropping_binding_vertex_loses_containment():
    from brain.control.plant_servo import AffineServo
    from brain.control.servo_energy import certify_lifted_impulse_tube

    horizon, width = 24, 5e-4
    servo = ServoJ.cell_model()
    mass = RigidToolInertia().local(CELL_HOME_Q).mass
    low = np.ones(6)
    high = np.ones(6)
    low[0], high[0] = 0.5, 1.5
    box = ServoUncertaintySet(low, high, np.ones(6), np.ones(6), 2)
    center_k = servo.stiffness * (box.stiffness_low + box.stiffness_high) / 2
    center_d = servo.damping.copy()
    common = {
        "horizon": horizon, "reference_rate": np.full(6, 0.2), "reference_width": np.full(6, width),
        "disturbance_torque": np.zeros(6), "mass_variation_matrix": np.zeros((6, 6)), "delay_ticks": 0,
    }
    full = certify_lifted_impulse_tube(mass, 0.0, center_k, center_d, box, **common)
    low_only_box = ServoUncertaintySet(np.ones(6), np.ones(6), np.ones(6), np.ones(6), 2)
    low_only = certify_lifted_impulse_tube(mass, 0.0, servo.stiffness, servo.damping, low_only_box, **common)
    full_limit = np.r_[full.position_radius[-1], 0.002 * full.velocity_radius[-1]]
    low_limit = np.r_[low_only.position_radius[-1], 0.002 * low_only.velocity_radius[-1]]
    assert np.all(np.asarray(low_limit) <= np.asarray(full_limit) + 1e-12)

    nominal_model = AffineServo(mass, center_k, center_d, 0.002, 1.0, velocity_feedforward=False)
    nominal = nominal_model.transition[:12, :12], nominal_model.force_input[:12] * center_k
    commands = _commands(width, horizon, seed=31)
    high_stiffness = servo.stiffness * high
    high_peak = _simulate_delay_deviation(mass, high_stiffness, servo.damping, nominal, commands, 0)
    _assert_contained_by_tick(high_peak, full)
    assert np.any(high_peak > _tube_limits_by_tick(low_only) + 1e-8)


def test_dense_payload_interior_and_parameter_entry_counterexamples_are_contained():
    from brain.control.servo_energy import _dense_servo_system, certify_lifted_impulse_tube

    servo = ServoJ.cell_model()
    one = np.ones(6)
    zero = np.zeros(6)
    force = np.zeros(6)
    force[0] = 1.0
    mass = np.eye(6)
    mass[2, 3] = mass[3, 2] = .2
    variation = .2 * np.eye(6)
    payload = variation.copy()
    payload[:2, :2] = .1
    uncertainty = ServoUncertaintySet(.9 * one, 1.1 * one, .9 * one, 1.1 * one, 0)
    tube = certify_lifted_impulse_tube(
        mass, .2, servo.stiffness, servo.damping, uncertainty, horizon=2,
        reference_rate=zero, reference_width=zero, disturbance_torque=force,
        mass_variation_matrix=variation,
    )
    actual_mass = mass + .37 * payload
    impulse = .002**2 * np.linalg.solve(actual_mass + .002 * np.diag(servo.damping), force)
    assert abs(impulse[1]) <= tube.position_radius[1, 1]

    exact = ServoUncertaintySet(one, one, one, one, 0)
    entry = np.zeros(12)
    entry[7] = .002
    tube = certify_lifted_impulse_tube(
        mass, .2, servo.stiffness, servo.damping, exact, horizon=2,
        reference_rate=zero, reference_width=zero, disturbance_torque=zero,
        initial_radius=entry, mass_variation_matrix=variation,
    )
    transition, _, _ = _dense_servo_system(
        mass + variation, servo.stiffness[None], servo.damping[None], .002,
    )
    actual_velocity = (transition[0] @ entry)[7] / .002
    assert actual_velocity <= tube.velocity_radius[1, 1]


def test_grouped_impulse_layout_matches_flat_backend(monkeypatch):
    import sys

    from brain.control.servo_energy import _IMPULSE_CACHE, _impulse_coefficients

    servo = ServoJ.cell_model()
    mass = RigidToolInertia().local(CELL_HOME_Q).mass
    uncertainty = ServoUncertaintySet.wide_assumption()
    args = ((mass,), servo.stiffness, servo.damping, uncertainty, 12, 0.002)
    _IMPULSE_CACHE.clear()
    grouped = _impulse_coefficients(*args)
    monkeypatch.setitem(sys.modules, "torch", None)
    _IMPULSE_CACHE.clear()
    flat = _impulse_coefficients(*args)
    for grouped_series, flat_series in zip(grouped[:3], flat[:3], strict=True):
        np.testing.assert_allclose(grouped_series, flat_series, rtol=2e-5, atol=2e-6)
    assert grouped[3] == flat[3]
