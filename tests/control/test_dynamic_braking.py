from types import SimpleNamespace

import mujoco
import numpy as np

from brain.control.braking import brake
from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from scripts.eval_control_dynamic import ServoBrakeReplay


def test_dynamic_replay_matches_engine_driver_and_samples_the_terminal_state():
    from rc_engine.arm_limits import SpeedScaler
    from rc_engine.embodiment import GRIPPER_ACTUATOR, robot_spec
    from rc_engine.tasks.tabletop import TabletopEnv

    limits = engine_limits()
    model = robot_spec().compile()
    initial = mujoco.MjData(model)
    initial.qpos[:6] = CELL_HOME_Q
    initial.qvel[:6] = np.array([0.1, -0.2, 0.15, -0.2, 0.1, 0.2])
    grip_act = model.actuator(GRIPPER_ACTUATOR).id
    grip = model.actuator_ctrlrange[grip_act, 0]
    initial.ctrl[grip_act] = grip
    mujoco.mj_forward(model, initial)
    actual = mujoco.MjData(model)
    expected = mujoco.MjData(model)
    mujoco.mj_copyData(actual, model, initial)
    mujoco.mj_copyData(expected, model, initial)

    rate = np.array([0.9, -0.25, 0.7, -0.4, 0.4, 0.3])
    reference = CELL_HOME_Q.copy()
    filtered = reference - limits.dt * rate
    slew = limits.dt * UR12E_Q_DDOT_MAX
    replay = ServoBrakeReplay(model, limits)
    positions = []
    replay.replay(actual, reference, filtered, rate, slew, lambda _, qpos, _terminal: positions.append(qpos[:6].copy()))

    speed = SpeedScaler(model, limits.dt)
    driver = SimpleNamespace(model=model, data=None, grip_act=grip_act, ctrl_range=model.actuator_ctrlrange)
    lo, hi = model.actuator_ctrlrange[:6].T
    ticks = int(np.ceil(np.max(np.abs(rate) / slew))) + replay.settle_ticks
    for _ in range(ticks):
        rate = brake(rate, slew)
        delta = np.clip(limits.dt * rate, -limits.joint_step_cap, limits.joint_step_cap)
        target = np.clip(reference + delta, lo, hi)
        scale, _, _ = speed.scale_step(reference, target - reference)
        reference = reference + scale * (target - reference)
        filtered = TabletopEnv._drive(driver, expected, reference, filtered, scale * delta / limits.dt, grip)

    np.testing.assert_array_equal(actual.qpos, expected.qpos)
    np.testing.assert_array_equal(actual.qvel, expected.qvel)
    assert len(positions) == ticks * replay.substeps + 1
    np.testing.assert_array_equal(positions[0], initial.qpos[:6])
    np.testing.assert_array_equal(positions[-1], expected.qpos[:6])
