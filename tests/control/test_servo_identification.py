from __future__ import annotations

import mujoco
import numpy as np

from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_TAU_MAX
from brain.control.mujoco_driver import MujocoURDriver
from brain.control.servo_identification import ServoIdentification
from brain.control.ur_servo import ServoJ


def _driver(stiffness_scale=None, damping_scale=None, delay=0):
    servo = ServoJ.cell_model()
    from rc_engine.embodiment import robot_spec

    model = robot_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = CELL_HOME_Q
    return servo, MujocoURDriver(
        model, data, {}, servo, servo_stiffness_scale=stiffness_scale,
        servo_damping_scale=damping_scale, actuator_delay_ticks=delay,
    )


def _chirp(driver, estimator, ticks=600):
    state = driver.read()
    for tick in range(ticks):
        target = CELL_HOME_Q + 0.03 * np.sin(
            2 * np.pi * np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0]) * tick * driver.dt
        )
        state = driver.servoj(target)
        estimator.observe(state.actuator_q, state.actuator_q_dot, state.actuator_reference, state.tau)
    return state


def test_identification_shrinks_to_corner_plant_ratios():
    stiffness = np.array([0.8, 1.2, 0.9, 1.1, 0.75, 1.3])
    damping = np.array([1.2, 0.8, 1.1, 0.9, 1.25, 0.7])
    servo, driver = _driver(stiffness, damping)
    estimator = ServoIdentification(servo.stiffness, servo.damping, torque_limit=UR12E_TAU_MAX)
    _chirp(driver, estimator)
    assert estimator.flush()
    assert np.all(estimator.current.stiffness_low <= stiffness)
    assert np.all(estimator.current.stiffness_high >= stiffness)
    assert np.all(estimator.current.damping_low <= damping)
    assert np.all(estimator.current.damping_high >= damping)
    assert np.max(estimator.current.stiffness_high - estimator.current.stiffness_low) < 0.05
    assert estimator.inconsistencies == 0


def test_identification_inflates_after_nominal_theta_mutation():
    servo, driver = _driver()
    estimator = ServoIdentification(servo.stiffness, servo.damping, torque_limit=UR12E_TAU_MAX)
    _chirp(driver, estimator)
    assert estimator.flush()
    assert np.max(estimator.current.stiffness_high - estimator.current.stiffness_low) < 0.05
    driver.model.actuator_gainprm[driver.actuators, 0] *= 1.2
    driver.model.actuator_biasprm[driver.actuators, 1] *= 1.2
    before = estimator.inconsistencies
    state = driver.read()
    for _ in range(20):
        state = driver.servoj(CELL_HOME_Q + 0.02)
        estimator.observe(state.actuator_q, state.actuator_q_dot, state.actuator_reference, state.tau)
    assert estimator.inconsistencies > before
    assert estimator.current.inflation > 0
    assert np.all(estimator.current.stiffness_low >= estimator.prior.stiffness_low)
    assert np.all(estimator.current.stiffness_high <= estimator.prior.stiffness_high)


def test_bounded_correlated_error_cannot_exclude_truth():
    ones = np.ones(6)
    zero = np.zeros(6)
    estimator = ServoIdentification(ones, ones)
    for tick in range(100):
        reference = (1 if tick % 2 else -1) * ones
        velocity = (1 if tick % 4 >= 2 else -1) * ones
        # Worst-case bounded error correlated with the stiffness regressor.
        torque = 1.05 * reference - velocity
        estimator.observe(zero, velocity, reference, torque)
    assert estimator.inconsistencies == 0
    assert np.all(estimator.current.stiffness_low <= 1)
    assert np.all(estimator.current.stiffness_high >= 1)


def test_duplicate_actuator_ticks_are_not_double_counted():
    ones = np.ones(6)
    estimator = ServoIdentification(ones, ones)
    assert estimator.observe(np.zeros(6), ones, ones, ones, timestamp=0.002)
    assert not estimator.observe(np.zeros(6), ones, ones, ones, timestamp=0.002)
    assert estimator.samples == 1


def test_actuator_delay_is_visible_in_acknowledged_target():
    _servo, driver = _driver(delay=2)
    target = CELL_HOME_Q + 0.01
    first = driver.servoj(target)
    np.testing.assert_array_equal(first.servo_reference, CELL_HOME_Q)
    driver.servoj(target)
    third = driver.servoj(target)
    np.testing.assert_array_equal(third.servo_reference, target)


def test_saturated_torque_is_not_used_as_linear_evidence():
    servo, driver = _driver()
    estimator = ServoIdentification(
        servo.stiffness, servo.damping, torque_limit=np.full(6, 1e-9), min_new_samples=100,
    )
    _chirp(driver, estimator, ticks=150)
    assert estimator.updates == 0
    np.testing.assert_array_equal(estimator.current.stiffness_low, estimator.prior.stiffness_low)


def test_parameter_box_propagates_drift_before_use():
    ones = np.ones(6)
    zero = np.zeros(6)
    estimator = ServoIdentification(ones, ones, min_new_samples=2)
    width = estimator._strip_width(0)
    for stamp, reference in [(0.0, ones), (0.002, ones), (1.0, zero), (2.0, zero)]:
        truth = 1 + estimator.drift_ratio_per_s * stamp
        estimator.observe(zero, zero, reference, truth * reference - width * np.abs(reference), timestamp=stamp)
    assert estimator.jump_count == 0
    assert estimator.current_at(2.0).stiffness_high[0] >= 1.002
    assert estimator.current_at(2.0).stiffness_low[0] <= 1.002


def test_jump_allowance_is_carried_before_detection():
    ones = np.ones(6)
    zero = np.zeros(6)
    estimator = ServoIdentification(ones, ones, min_new_samples=4)
    width = estimator._strip_width(0)
    for stamp in (0.0, 0.002):
        estimator.observe(zero, zero, ones, (1.0 - width) * ones, timestamp=stamp)
    assert estimator.current_at(0.004).stiffness_high[0] >= 1.01


def test_edge_numerical_residual_does_not_create_false_jumps():
    ones = np.ones(6)
    estimator = ServoIdentification(
        100 * ones, 4 * ones, friction_torque=.02, model_error_torque=.01,
        encoder_position_error=.00002, encoder_velocity_error=.0002, reference_error=.00001,
    )
    zero = np.zeros(6)
    for tick in range(100):
        sign = (-1) ** tick
        reference = sign * .01 * ones
        velocity = (-1) ** (tick // 2) * .3 * ones
        torque = 150 * (reference + sign * .00003) - 6 * (velocity - sign * .0002) + sign * .08
        estimator.observe(zero, velocity, reference, torque, timestamp=tick * 0.002)
    assert estimator.jump_count == 0


def test_strip_age_drift_inflates_lp_measurement_interval():
    ones = np.ones(6)
    zero = np.zeros(6)
    estimator = ServoIdentification(
        ones, ones, torque_noise=1e-6, friction_torque=0.0, model_error_torque=0.0,
        encoder_position_error=0.0, encoder_velocity_error=0.0, reference_error=0.0,
    )
    estimator.observe(zero, zero, ones, ones, timestamp=0.0)
    low, high = estimator._joint_box(0, 1.0)
    assert low[0] <= 1.001 <= high[0]
    assert high[0] >= 1.001 - 1e-12
