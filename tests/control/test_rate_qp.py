import numpy as np
import torch

from brain.control.dq_kinematics import CELL_HOME_Q, UR12eDQKinematics
from brain.control.env_viability import EnvViability
from brain.control.vpp_controller import (
    CONTROL_DT,
    ELBOW_SPEED_LIMIT,
    FLANGE_SPEED_LIMIT,
    JOINT_STEP_CAP,
    SERVO_LOOKAHEAD,
    VPPController,
    _stoppable_rate,
    _stopping_distance,
)
from brain.types import RobotState, TwistCommand


def test_stopping_inverse_matches_integrated_braking():
    rng = np.random.default_rng(18)
    for _ in range(32):
        slew = rng.uniform(0.01, 0.5, size=6)
        speed = rng.uniform(0.0, 3.0, size=6)
        ticks = np.arange(int(np.ceil(np.max(speed / slew))))
        distances = CONTROL_DT * np.maximum(0.0, speed - ticks[:, None] * slew).sum(axis=0)
        np.testing.assert_allclose(_stopping_distance(speed, slew, CONTROL_DT), distances, atol=1e-14)
        np.testing.assert_allclose(_stoppable_rate(distances, slew, CONTROL_DT), speed, atol=1e-14)


def test_joint_command_envelope_when_tracking_demands_alternate():
    rng = np.random.default_rng(17)
    kin = UR12eDQKinematics.official_cell()
    ctrl = VPPController(kinematics=kin)
    vmax = JOINT_STEP_CAP / CONTROL_DT
    slew = vmax * CONTROL_DT / SERVO_LOOKAHEAD
    q_min = kin.q_min + vmax * SERVO_LOOKAHEAD
    q_max = kin.q_max - vmax * SERVO_LOOKAHEAD
    q = CELL_HOME_Q.copy()
    q[2] = q_min[2] + JOINT_STEP_CAP
    v = np.zeros(6)
    for i in range(64):
        twist = rng.normal(size=6) * 30
        next_step = ctrl.step(
            RobotState(q, v, kin.fk_ee(q), 0.0, i * CONTROL_DT),
            TwistCommand(twist[:3], twist[3:], 0.0, "stress"),
        )
        u = next_step.q_dot_cmd
        np.testing.assert_allclose(next_step.q_cmd, q + CONTROL_DT * u, rtol=0, atol=1e-14)
        assert np.max(np.abs(u)) <= vmax + 1e-8
        assert np.max(np.abs(u - v)) <= slew + 1e-8
        remaining = np.where(u > 0, q_max - q, q - q_min)
        assert np.max(_stopping_distance(np.abs(u), slew, CONTROL_DT) - remaining) <= 1e-8
        assert next_step.flange_bound_mps <= FLANGE_SPEED_LIMIT + 1e-8
        assert next_step.elbow_bound_mps <= ELBOW_SPEED_LIMIT + 1e-8
        assert np.linalg.norm(kin.jacobian(q, np.zeros(3))[:3] @ u) <= FLANGE_SPEED_LIMIT
        q, v = next_step.q_cmd, u


def test_env_autograd_and_pair_exemption_only_affect_named_pair():
    finger_table = frozenset(("finger", "table"))
    wrist_table = frozenset(("wrist", "table"))
    finger_fixture = frozenset(("finger", "fixture"))
    q = CELL_HOME_Q.copy()

    def gamma(joints: torch.Tensor, velocities: torch.Tensor, scene: object):
        return {
            finger_table: (joints[5] - float(scene)) + velocities[5],
            wrist_table: joints[4] - q[4],
            finger_fixture: torch.tensor(0.25, device=joints.device),
        }

    env = EnvViability(gamma)
    rows = env.linearize(q, np.zeros(6), q[5], frozenset((finger_fixture,)))
    assert set(rows) == {finger_table, wrist_table}
    np.testing.assert_array_equal(rows[finger_table].grad_q, np.eye(6)[5])
    np.testing.assert_array_equal(rows[finger_table].grad_qdot, np.eye(6)[5])
    np.testing.assert_array_equal(rows[wrist_table].grad_qdot, np.zeros(6))

    kin = UR12eDQKinematics.official_cell()
    ctrl = VPPController(kinematics=kin, env_viability=env)
    state = RobotState(q, np.zeros(6), kin.fk_ee(q), 0.0, 0.0)
    direction = -kin.jacobian(q)[3:, 5]
    twist = TwistCommand(np.zeros(3), 6 * direction, 0.0, "contact")
    restricted = ctrl.step(state, twist, scene=q[5])
    ctrl.reset(q)
    exempt = ctrl.step(state, twist, scene=q[5], allowed_contact_pairs=frozenset((finger_table,)))
    assert restricted.q_dot_cmd[5] >= -1e-8
    assert exempt.q_dot_cmd[5] < restricted.q_dot_cmd[5] - 0.1
    assert exempt.q_dot_cmd[4] >= -1e-8


def test_unattainable_env_halfspace_preserves_braking_feasibility():
    pair = frozenset(("finger", "fixture"))
    q = CELL_HOME_Q.copy()

    def gamma(_joints: torch.Tensor, velocities: torch.Tensor, _scene: object):
        return {pair: velocities[5]}

    kin = UR12eDQKinematics.official_cell()
    ctrl = VPPController(kinematics=kin, env_viability=EnvViability(gamma))
    state = RobotState(q, np.r_[np.zeros(5), 2.0], kin.fk_ee(q), 0.0, 0.0)
    twist = TwistCommand(np.zeros(3), -4 * kin.jacobian(q)[3:, 5], 0.0, "contact")
    cmd = ctrl.step(state, twist)
    # At v=2 the affine sign condition is u>=0. Override it with a
    # measurement below the boundary whose linearization is inconsistent.
    assert cmd.q_dot_cmd[5] >= -1e-8

    def incompatible(_joints: torch.Tensor, velocities: torch.Tensor, _scene: object):
        return {pair: velocities[5] - 3.0}

    ctrl = VPPController(kinematics=kin, env_viability=EnvViability(incompatible))
    cmd = ctrl.step(state, twist)
    assert abs(cmd.q_dot_cmd[5]) <= 1e-8
    assert cmd.safety.slack > 0
    assert not cmd.safety.safe
