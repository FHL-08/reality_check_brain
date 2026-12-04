from types import SimpleNamespace

import numpy as np
import pytest
import torch

from brain.control.dq_kinematics import CELL_HOME_Q, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.learned_envelope import MarginJets, interval_margin, load_envelope
from brain.control.payload_bounds import rigid_payload_bounds
from brain.control.plant_barrier import plant_rows, upper_rows
from brain.control.plant_prediction import PlantPredictor
from brain.control.plant_servo import AffineServo
from brain.control.rigid_dynamics import RigidToolInertia, christoffel


@pytest.fixture(scope="module")
def rigid_tool():
    return RigidToolInertia()


def test_frozen_affine_response_reproduces_the_implicit_step(rigid_tool):
    from rc_engine.embodiment import ARM_KP, ARM_KV

    q = CELL_HOME_Q.copy()
    mass = rigid_tool.mass_at(q)
    kp, kv = np.asarray(ARM_KP), np.asarray(ARM_KV)
    dt = 0.005
    alpha = 0.05
    n = 10
    rng = np.random.default_rng(2139)
    v = rng.normal(0.0, 0.1, 6)
    f = q + dt * rng.normal(size=6)
    u = rng.normal(0.0, 0.2, 6)
    bias = rng.normal(size=6)
    target = q + dt * n * u
    a = AffineServo(mass, kp, kv, dt, alpha)
    path = a.predict(q, v, f, q, bias, n, 40)
    coefficients = np.r_[1, u]
    expected_q, expected_v, expected_tau = [], [], []
    for sample in range(40):
        feedforward = u if sample < n else 0
        f = (1 - alpha) * f + alpha * target
        effort = kp * (f - q) + kv * (feedforward - v)
        v += dt * np.linalg.solve(mass + dt * np.diag(kv), effort - bias)
        q += dt * v
        expected_q.append(q.copy())
        expected_v.append(v.copy())
        expected_tau.append(effort)
    np.testing.assert_allclose(path.position @ coefficients, expected_q, atol=1e-14)
    np.testing.assert_allclose(path.velocity @ coefficients, expected_v, atol=1e-14)
    np.testing.assert_allclose(path.torque @ coefficients, expected_tau, atol=1e-11)


def test_local_inertia_enclosure_and_velocity_bias(rigid_tool):
    import mujoco

    rng = np.random.default_rng(117)
    q = CELL_HOME_Q.copy()
    width = np.linspace(0.05, 0.1, 6)
    inertia = rigid_tool.local(q)
    v = rng.uniform(-0.5, 0.5, size=6)
    v_width = np.full(6, 0.2)
    allowed = inertia.mass_variation(width)
    allowed_bias = inertia.coriolis_variation(width, v, v_width)
    assert np.any(allowed_bias > 0)
    for _ in range(50):
        angle = q + rng.uniform(-width, width)
        rate = v + rng.uniform(-v_width, v_width)
        assert np.all(abs(rigid_tool.mass_at(angle) - inertia.mass) <= allowed + 1e-14)
        data = rigid_tool.data
        data.qvel[:6] = rate
        mujoco.mj_forward(rigid_tool.model, data)
        bias = data.qfrc_bias[:6].copy()
        data.qvel[:6] = 0.0
        mujoco.mj_forward(rigid_tool.model, data)
        bias -= data.qfrc_bias[:6]
        assert np.all(abs(bias - inertia.coriolis(v)) <= allowed_bias + 1e-12)
        exact_model = rigid_tool.local(angle)
        np.testing.assert_allclose(exact_model.coriolis(rate), bias, atol=1e-11)


def test_iss_tube_encloses_a_nonlinear_held_reference_continuation(rigid_tool):
    limits = engine_limits()
    predictor = PlantPredictor(limits, rigid_tool)
    q0 = CELL_HOME_Q.copy()
    v0 = np.array([0.0, 0.20, 0.15, 0.13, 0.08, 0.07])
    filtered = q0 - v0 * limits.dt
    u = np.array([0.15, -0.10, 0.08, 0.03, -0.02, 0.09])
    force_bound = np.full(6, 0.15)
    prediction = predictor.predict(q0, v0, filtered, q0, np.full(6, 0.23), force_bound)
    q, v, f = q0.copy(), v0.copy(), filtered.copy()
    dt, impulse = limits.physics_dt, limits.dt * u
    kp, kv = predictor.kp, predictor.kv
    rho = np.max(abs(u) / prediction.action_width)
    coeff = np.r_[1, u]
    rng = np.random.default_rng(4012)
    for j in range(2 * predictor.horizon):
        plant = rigid_tool.local(q)
        bias = np.einsum("ijk,j,k->i", christoffel(plant.gradient), v, v)
        f += predictor.alpha * (q0 + impulse - f)
        feedforward = u if j < predictor.substeps else 0
        torque = kp * (f - q) + kv * (feedforward - v)
        v += dt * np.linalg.solve(
            plant.mass + dt * np.diag(kv), torque - bias + rng.uniform(-force_bound, force_bound)
        )
        q += dt * v
        s = min(j, predictor.horizon)
        for measured, output in ((q, prediction.position), (v, prediction.velocity), (torque, prediction.torque)):
            radius = (1 - rho) * output.witness_error[s] + rho * output.box_error[s]
            assert np.all(np.abs(measured - output.affine[s] @ coeff) <= radius + 1e-11)


def test_change_tube_cancels_shared_disturbance_through_terminal_hold(rigid_tool):
    limits = engine_limits()
    predictor = PlantPredictor(limits, rigid_tool)
    dt = limits.physics_dt
    q = CELL_HOME_Q.copy()
    v = np.array([0.03, 0.16, 0.11, 0.09, -0.04, 0.035])
    f = q - v * limits.dt
    force = np.linspace(0.03, 0.09, 6)
    model = predictor.predict(q, v, f, q, np.full(6, 0.2), force)
    u = np.array([0.35, -0.7, 0.25, 0.6, -0.2, 0.4]) * model.action_width
    rho = 0.7
    actual_q = np.repeat(q[None], 2, axis=0)
    actual_v = np.repeat(v[None], 2, axis=0)
    actual_f = np.repeat(f[None], 2, axis=0)
    targets = np.vstack((q, q + limits.dt * u))
    rng = np.random.default_rng(52817)
    kp, kv = predictor.kp, predictor.kv
    for i in range(3 * predictor.horizon):
        actual_f += predictor.alpha * (targets - actual_f)
        actions = np.vstack((np.zeros(6), u if i < predictor.substeps else np.zeros(6)))
        actual_tau = kp * (actual_f - actual_q) + kv * (actions - actual_v)
        external = rng.uniform(-force, force)
        for j in range(2):
            local = rigid_tool.local(actual_q[j])
            actual_v[j] += dt * np.linalg.solve(
                local.mass + dt * np.diag(kv),
                actual_tau[j] - local.coriolis(actual_v[j]) + external,
            )
            actual_q[j] += dt * actual_v[j]
        s = min(i, predictor.horizon)
        for actual, output in ((actual_q, model.position), (actual_v, model.velocity), (actual_tau, model.torque)):
            diff = actual[1] - actual[0] - output.affine[s, :, 1:] @ u
            assert np.all(np.abs(diff) <= rho * output.change_error[s] + 1e-12)


def test_plant_row_accounts_for_a_disturbance_at_the_witness_and_box_radius():
    value = np.array([[0.4, -0.1, 0.6, 0, 0, 0, 0]])
    width = np.full(6, 0.8)
    a, b = upper_rows(value, 0.65, np.array([0.1]), np.array([0.2]), width)
    np.testing.assert_allclose(a[0], np.r_[value[0, 1:], 0.1])
    np.testing.assert_allclose(b, [0.15])
    assert (a @ np.zeros(7) <= b).all()
    assert (a @ np.r_[0, 0.2, 0, 0, 0, 0, 0.5] > b).all()


def test_plant_rows_reject_coasting_across_the_j3_stop(rigid_tool):
    limits = engine_limits()
    q = CELL_HOME_Q.copy()
    q[1:4] = [-1.2, limits.joint_max[2] - 0.0009, -1.37]
    rate = np.zeros(6)
    rate[2] = 0.2
    predictor = PlantPredictor(limits, rigid_tool)
    stopped = predictor.predict(q, np.zeros(6), q, q, np.zeros(6), np.zeros(6))
    coasting = predictor.predict(q, rate, q, q, np.zeros(6), np.zeros(6))

    class Clear:
        def jets(self, q_centre, *_):
            return MarginJets(np.ones(len(q_centre)), np.zeros_like(q_centre), np.zeros((len(q_centre), 6, 6)))

    clear = Clear()
    kin = UR12eDQKinematics.official_cell()
    speed_rows = np.vstack((np.eye(6), -np.eye(6)))
    stopped_rows = plant_rows(
        stopped, predictor, kin, clear, clear, None, frozenset(), speed_rows, 1.0,
    )
    stopped_a, stopped_b = stopped_rows.matrices()
    coast_a, coast_b = plant_rows(
        coasting, predictor, kin, clear, clear, None, frozenset(), speed_rows, 1.0,
    ).matrices()
    assert np.all(stopped_a @ np.zeros(7) <= stopped_b + np.finfo(float).eps)
    assert np.any(coast_a @ np.zeros(7) > coast_b)
    old_upper = stopped_rows.dynamic["joint_upper"][1]
    carry = stopped_rows.continuation(np.zeros(7), predictor.substeps)
    np.testing.assert_array_equal(
        carry["joint_upper"][:-predictor.substeps], old_upper[predictor.substeps:]
    )
    np.testing.assert_array_equal(
        carry["joint_upper"][-predictor.substeps:], np.broadcast_to(old_upper[-1], (predictor.substeps, 6))
    )


def test_held_pose_hypothesis_changes_gravity_and_inertial_bounds():
    transform = np.eye(4)
    transform[:3, 3] = [0.0, 0.0, 0.04]
    objects = [SimpleNamespace(id="bolt1", type_id="bolt"), SimpleNamespace(id="bolt2", type_id="bolt")]
    held = SimpleNamespace(object_id="bolt2", probability=0.7, T_hand_object=transform, pose_covariance=np.zeros((6, 6)))
    kin = UR12eDQKinematics.official_cell()
    one = rigid_payload_bounds(SimpleNamespace(objects=objects, held_parts=[held]), kin.tcp_offset, 9.81)
    held.pose_covariance[:3, :3] = np.eye(3) * 1e-4
    wider = rigid_payload_bounds(SimpleNamespace(objects=objects, held_parts=[held]), kin.tcp_offset, 9.81)
    assert np.all(wider.gravity > one.gravity)
    assert np.all(wider.mass_matrix > one.mass_matrix)
    assert np.all(wider.connection > one.connection)
    held.pose_covariance.fill(0)
    objects[1].type_id = "bolt_m16x50"
    identified = rigid_payload_bounds(SimpleNamespace(objects=objects, held_parts=[held]), kin.tcp_offset, 9.81)
    assert np.all(identified.gravity < one.gravity)
    assert np.all(identified.mass_matrix < one.mass_matrix)
    assert np.all(identified.connection < one.connection)


def test_identified_payload_inertia_matches_the_hand_frame_jacobian(rigid_tool):
    from scipy.spatial.transform import Rotation

    from rc_engine.tasks.tabletop import KIT, PART_DENSITY

    part_id = "bolt_m16x50"
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec([0.4, -0.2, 0.7]).as_matrix()
    transform[:3, 3] = [0.003, -0.006, 0.04]
    loaded = RigidToolInertia(rigid_payload=(part_id, transform))
    kin = UR12eDQKinematics.official_cell()
    q = CELL_HOME_Q.copy()
    hand_rotation = kin.fk_ee(q).rot_matrix()
    part_rotation = hand_rotation @ transform[:3, :3]
    mass, com, inertia = KIT[part_id].mass_properties(PART_DENSITY)
    xx, yy, zz, xy, xz, yz = inertia
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    offset = hand_rotation @ transform[:3, 3] + part_rotation @ com
    linear, angular = np.split(kin.jacobian(q), 2)
    jacobian_com = linear + np.cross(angular.T, offset).T
    expected = mass * jacobian_com.T @ jacobian_com + angular.T @ part_rotation @ tensor @ part_rotation.T @ angular
    np.testing.assert_allclose(loaded.mass_at(q) - rigid_tool.mass_at(q), expected, atol=1e-9)


def test_training_support_margin_includes_closed_faces_and_rejects_outliers():
    lower = torch.tensor([0.0, 0.0, -2.0])
    upper = torch.tensor([1.0, 0.0, 2.0])
    features = torch.tensor([[0.5, 0.0, 0.0], [0.1, 0.2, 0.0], [0.1, 0.0, 3.0]])
    torch.testing.assert_close(interval_margin(features, lower, upper), torch.tensor([0.0, -0.2, -0.25]))


def test_hold_reference_artifact_cannot_enter_slew_controller(tmp_path):
    archive = tmp_path / "plant.pt"
    torch.save({"brake_policy": "hold-reference"}, archive)
    with pytest.raises(ValueError, match="requires the hold-reference plant controller"):
        load_envelope(str(archive))
