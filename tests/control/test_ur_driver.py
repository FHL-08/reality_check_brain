from __future__ import annotations

import mujoco
import numpy as np
import pytest

from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_TAU_MAX
from brain.control.engine_limits import engine_limits
from brain.control.mujoco_driver import MujocoURDriver
from brain.control.plant_prediction import PlantPredictor
from brain.control.rigid_dynamics import RigidToolInertia
from brain.control.servo_chart import ServoChartRows, ServoJChart
from brain.control.ur_servo import UR_SERVO_DT, ServoJ
from scripts.eval_control_plant import CachedPlantRateExperiment


def test_servoj_speedj_and_latched_cell_stop():
    servo = ServoJ.cell_model()
    from rc_engine.embodiment import robot_spec

    model = robot_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = CELL_HOME_Q
    driver = MujocoURDriver(model, data, {}, servo)
    initial = driver.read()
    target = initial.q + 0.003
    expected_force = servo.stiffness * (target - initial.q - servo.lookahead_s * initial.q_dot)
    actual = driver.servoj(target)
    np.testing.assert_allclose(actual.tau, expected_force, atol=1e-11)
    assert actual.timestamp == initial.timestamp + UR_SERVO_DT
    np.testing.assert_array_equal(driver.reference, target)
    assert driver.stop is None

    rate = np.array([0.4, 0.2, -0.7, 0.1, 0.3, 0.2])
    acceleration = 1.2
    delta = rate - actual.q_dot
    expected_change = delta * (UR_SERVO_DT * acceleration / np.max(np.abs(delta)))
    speedj_state = driver.speedj(rate, acceleration)
    np.testing.assert_allclose(driver.speed_reference, actual.q_dot + expected_change)
    np.testing.assert_allclose(driver.reference, actual.q + servo.lookahead_s * driver.speed_reference)
    np.testing.assert_allclose(speedj_state.tau, servo.stiffness * servo.lookahead_s * expected_change, atol=1e-11)
    assert driver.stop is None

    data.qpos[driver.qadr[2]] = engine_limits().joint_max[2] + 0.001
    data.qvel[:] = 0
    driver.servoj(data.qpos[driver.qadr])
    stop = driver.stop
    assert stop is not None and stop.limit == "joint:J3"
    held = driver.reference.copy()
    actual = driver.servoj(CELL_HOME_Q)
    np.testing.assert_array_equal(driver.reference, held)
    assert driver.stop == stop
    assert np.all(np.abs(actual.tau) <= UR12E_TAU_MAX)


def test_force_meter_encloses_the_rigid_tool_and_its_payload():
    servo = ServoJ.cell_model()
    from rc_engine.embodiment import robot_spec

    spec = robot_spec()
    payload = spec.body("gripper/base_mount").add_body(name="rigid_payload")
    payload.add_geom(name="payload_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01])
    spec.worldbody.add_geom(name="environment_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01])
    model = spec.compile()
    data = mujoco.MjData(model)
    driver = MujocoURDriver(model, data, {}, servo, rigid_payload_body="rigid_payload")
    assert driver.meter.gripper_geom[model.geom("payload_geom").id]
    assert not driver.meter.gripper_geom[model.geom("environment_geom").id]
    with pytest.raises(ValueError, match="rigidly attached"):
        MujocoURDriver(model, data, {}, servo, rigid_payload_body="base_link")


def test_cached_rate_box_updates_all_qp_coefficients():
    experiment = CachedPlantRateExperiment(None, servoj=ServoJ.cell_model(), refresh_ticks=8)
    a = np.vstack((np.eye(6), -np.eye(6)))
    try:
        original = experiment._solver(np.eye(6), np.ones(6), a, np.ones(12))
        original.solve()
        rng = np.random.default_rng(32)
        jacobian = rng.normal(size=(6, 6))
        hessian = jacobian.T @ jacobian + np.eye(6)
        linear = rng.normal(size=6)
        bounds = rng.uniform(0.1, 0.4, size=12)
        reused = experiment._solver(hessian, linear, a, bounds)
        assert reused is original
        result = reused.solve()
        fresh = experiment._solver(hessian, linear, np.vstack((a, np.zeros(6))), np.r_[bounds, 1.0]).solve()
        assert result.status == fresh.status
        np.testing.assert_allclose(result.x, fresh.x, atol=2e-8)
        assert np.all(a @ result.x <= bounds + 2e-8)
    finally:
        experiment.close()


def test_servoj_plant_prediction_has_direct_target_and_covers_hold_tail():
    servo = ServoJ.cell_model()
    tool = RigidToolInertia()
    predictor = PlantPredictor(engine_limits(), tool, servoj=servo)
    reference = CELL_HOME_Q.copy()
    q = reference.copy()
    v = np.array([0.0, 0.07, 0.04, -0.02, 0.0, 0.0])
    u = np.array([0.0, 0.2, -0.3, 0.15, 0.1, 0.1])
    width = np.full(6, 0.5)
    force = np.full(6, 0.05)
    prediction = predictor.predict(q, v, reference, reference, width, force)
    coefficients = np.r_[1, u]
    target = reference + UR_SERVO_DT * u
    np.testing.assert_allclose(prediction.actuator_target @ coefficients, [target, target], atol=1e-13)
    for step in range(predictor.horizon * 4):
        local = tool.local(q)
        torque = servo.stiffness * (target - q - servo.lookahead_s * v)
        mass = local.mass + UR_SERVO_DT * np.diag(servo.damping)
        v += UR_SERVO_DT * np.linalg.solve(mass, torque - local.coriolis(v) + force)
        q += UR_SERVO_DT * v
        s = min(step, predictor.horizon)
        for measured, output in ((q, prediction.position), (v, prediction.velocity), (torque, prediction.torque)):
            assert np.all(np.abs(measured - output.affine[s] @ coefficients) <= output.box_error[s] + 1e-11)


def test_servoj_refresh_rows_preserve_a_hard_hold_witness():
    servo = ServoJ.cell_model()
    tool = RigidToolInertia()
    rate_cap = np.full(6, 0.4)
    refresh = 8
    q = CELL_HOME_Q.copy()
    v = np.zeros(6)
    force = np.linspace(0.01, 0.04, 6)
    chart = ServoJChart(tool.local(q), servo, q, v, q, refresh * UR_SERVO_DT * rate_cap, force, refresh)
    directions = np.eye(12)[[2, 8]]
    limits = np.array([0.0035, 0.12 * UR_SERVO_DT])
    chart.attach(ServoChartRows(directions, np.zeros((2, 6)), limits))
    rng = np.random.default_rng(239)
    blocked = 0
    for tick in range(refresh):
        a, b = chart.matrices(rate_cap)
        witness = chart.witness(a.shape[1])
        assert (a @ witness <= b + 1e-13).all()
        u = rng.uniform(-rate_cap, rate_cap)
        u[2] = rate_cap[2]
        if tick % 2 == 0:
            u *= 0.05
        variables = chart.decision(u, a.shape[1])
        if np.any(a @ variables > b + 1e-13):
            blocked += 1
            u = witness[:6]
        r = chart.advance(u)
        local = tool.local(q)
        tau = servo.stiffness * (r - q - servo.lookahead_s * v)
        mass = local.mass + UR_SERVO_DT * np.diag(servo.damping)
        v += UR_SERVO_DT * np.linalg.solve(mass, tau - local.coriolis(v) + rng.uniform(-force, force))
        q += UR_SERVO_DT * v
        assert chart.contains_measurement(q, v, 1e-13)
        assert (directions @ np.r_[q - chart.reference, UR_SERVO_DT * v] <= limits).all()
    assert 0 < blocked < refresh


def test_prepared_servoj_chart_admits_a_later_encoder_sample():
    servo = ServoJ.cell_model()
    tool = RigidToolInertia()
    q = CELL_HOME_Q.copy()
    v = np.zeros(6)
    entry = q.copy()
    width = np.full(6, UR_SERVO_DT * 0.4)
    force = np.full(6, 0.02)
    refresh = 8
    inertia = tool.local(q)
    active = ServoJChart(inertia, servo, q, v, q, width, force, refresh)
    upper = np.vstack((np.eye(12), -np.eye(12)))
    rows = ServoChartRows(upper, np.zeros((24, 6)), np.full(24, 0.01))
    active.attach(rows)
    radius = active.handoff_radius(q, v, width, refresh)
    prepared = ServoJChart(inertia, servo, q, v, q, width, force, refresh, entry_radius=radius)
    prepared.attach(rows)
    for _ in range(refresh):
        rate = width / (2 * refresh * UR_SERVO_DT)
        a, b = active.matrices(np.ones(6), ((entry, width),))
        assert (a @ active.decision(rate, a.shape[1]) <= b + 1e-13).all()
        reference = active.advance(rate)
        local = tool.local(q)
        tau = servo.stiffness * (reference - q - servo.lookahead_s * v)
        mass = local.mass + UR_SERVO_DT * np.diag(servo.damping)
        v += UR_SERVO_DT * np.linalg.solve(mass, tau - local.coriolis(v) + force)
        q += UR_SERVO_DT * v
    # The active program still certifies its held reference at the planned refresh tick.
    a, b = active.matrices(np.ones(6))
    assert (a @ active.witness(a.shape[1]) <= b + 1e-13).all()
    assert not prepared.enter(q, v + (2 * radius[6:] + width) / UR_SERVO_DT, reference, 1e-13)
    assert prepared.enter(q, v, reference, 1e-13)
    a, b = prepared.matrices(np.ones(6))
    assert (a @ prepared.witness(a.shape[1]) <= b + 1e-13).all()
