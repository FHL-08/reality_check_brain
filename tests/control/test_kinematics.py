import os
from pathlib import Path

import numpy as np
import pytest

from brain.control.dq_kinematics import CELL_HOME_Q, CELL_Q_MAX, CELL_Q_MIN, UR12eDQKinematics
from brain.types import PoseSE3


@pytest.mark.parametrize("near_lock", [0.0, 1e-9])
def test_goal_configuration_at_wrist_singularity(near_lock):
    kin = UR12eDQKinematics.official_cell()
    goal_q = CELL_HOME_Q.copy()
    goal_q[4] = near_lock
    current = goal_q + [0, 0.01, -0.01, 0, 1e-6, -0.02]
    goal = kin.fk_ee(goal_q)
    solution = kin.solve_goal_configuration(goal.to_matrix(), current)
    assert solution.converged, solution
    assert solution.pos_err_m < 1e-7
    assert solution.rot_err_rad < 1e-7
    assert np.linalg.norm(solution.q - current) <= np.linalg.norm(goal_q - current) + 1e-5


@pytest.mark.parametrize(
    ("index", "edge"), [(0, CELL_Q_MIN[0]), (0, CELL_Q_MAX[0]), (2, CELL_Q_MIN[2]), (2, CELL_Q_MAX[2])]
)
def test_goal_configuration_at_protective_stop_edges(index, edge):
    kin = UR12eDQKinematics.official_cell()
    target = CELL_HOME_Q.copy()
    target[index] = edge
    current = target + 0.05 * (CELL_HOME_Q - target)
    solution = kin.solve_goal_configuration(kin.fk_ee(target), current)
    assert solution.converged, solution
    assert np.all(solution.q >= CELL_Q_MIN)
    assert np.all(solution.q <= CELL_Q_MAX)
    np.testing.assert_allclose(solution.q, target, atol=1e-6, rtol=0)


def test_branch_ranking_keeps_current_revolution():
    kin = UR12eDQKinematics.official_cell()
    q = CELL_HOME_Q.copy()
    equivalent = q.copy()
    equivalent[5] -= 2 * np.pi
    goal = kin.fk_ee(q)
    for reference in (q, equivalent):
        solution = kin.solve_goal_configuration(goal, reference)
        assert solution.converged
        np.testing.assert_allclose(solution.q, reference, atol=1e-6, rtol=0)


def test_unreachable_goal_stays_in_joint_bounds():
    kin = UR12eDQKinematics.official_cell()
    goal = PoseSE3(np.array([4.0, 0.0, 2.0]))
    solution = kin.solve_goal_configuration(goal, CELL_HOME_Q)
    assert not solution.converged
    assert np.isfinite(solution.pos_err_m)
    assert np.all(solution.q >= CELL_Q_MIN)
    assert np.all(solution.q <= CELL_Q_MAX)


def test_analytic_dq_jacobian():
    kin = UR12eDQKinematics.official_cell()
    rng = np.random.default_rng(16)
    h = np.cbrt(np.finfo(float).eps)
    for q in rng.uniform(kin.q_min, kin.q_max, size=(12, 6)):
        for offset in (None, kin.tcp_offset):
            dq = kin.fk_dq(q, offset)
            finite_diff = []
            for vector in h * np.eye(6):
                before, after = kin.fk_dq(q - vector, offset), kin.fk_dq(q + vector, offset)
                before *= np.sign(before[:4] @ dq[:4])
                after *= np.sign(after[:4] @ dq[:4])
                finite_diff.append((after - before) / (2 * h))
            np.testing.assert_allclose(kin.dq_jacobian(q, offset), np.array(finite_diff).T, atol=1e-9, rtol=0)


def test_official_cell_frames_and_jacobian(monkeypatch):
    pack = os.environ.get("RC_PACK_DIR")
    if not pack:
        pytest.skip("Set RC_PACK_DIR to run the measured official-cell FK regression")
    monkeypatch.syspath_prepend(str(Path(pack) / "engine"))
    from rc_engine.tasks.tabletop import TabletopEnv

    from scripts.eval_control_cell import frame_audit

    env = TabletopEnv("bolt_to_tray")
    try:
        kin = UR12eDQKinematics.official_cell()
        audit = frame_audit(env, kin, np.random.default_rng(32), samples=24)
        for name, (position_error, rotation_error) in audit["max_m_rad"].items():
            assert position_error < 1e-8, (name, position_error)
            assert rotation_error < 1e-7, (name, rotation_error)
        assert audit["max_abs_jacobian_error"] < 1e-8
    finally:
        env.close()
