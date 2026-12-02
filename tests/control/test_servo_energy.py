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
