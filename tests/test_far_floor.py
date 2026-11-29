"""BRAIN_FAST_FAR_FLOOR: the far-field floor speeds a descent up above 3 cm and leaves the last 3 cm alone."""
import numpy as np

from policy.symskill_runtime import LearnedLPVDSSkill, _far_descent


def _skill(max_speed: float = 0.30) -> LearnedLPVDSSkill:
    eye = np.eye(3)[None]
    t = {
        "s.pos_attractor": np.zeros(3), "s.pos_weights": np.ones(1), "s.pos_means": np.zeros((1, 3)), "s.pos_A": -2.1 * eye,
        "s.pos_covs": eye, "s.ori_attractor_quat": np.array([0.0, 0.0, 0.0, 1.0]), "s.ori_weights": np.ones(1),
        "s.ori_means": np.zeros((1, 3)), "s.ori_A": -2.0 * eye, "s.ori_covs": eye,
    }
    meta = dict(tcp_z=0.264, max_speed=max_speed, max_ang=1.0, gripper_approach=1.0, gripper_end=0.0, hold_steps=6, allow_table=True, allow_fixture=False)
    return LearnedLPVDSSkill.from_tensors("s", t, meta)


def _descend(far: bool, z0: float = 0.13, **floor) -> tuple[int, float]:
    sk, z, n, lowest = _skill(), z0, 0, z0
    while z > 0.0045 and n < 200:
        v, _, _, _ = sk.evaluate_world_twist(np.array([0.0, 0.0, z]), np.eye(3), np.zeros(3), np.eye(3), far_clear=(z if far else 0.0), **floor)
        z += 0.1 * float(v[2])  # one 2-step chunk holds the twist for 100 ms
        n += 2
        lowest = min(lowest, z)
    return n, lowest


def test_far_floor_is_faster_and_never_passes_the_goal():
    n_off, _ = _descend(False)
    n_on, lowest = _descend(True)
    assert n_on <= n_off - 4, (n_on, n_off)
    assert lowest > 0.0  # the commanded pose stays above the attractor


def test_far_floor_changes_nothing_inside_3cm():
    sk = _skill()
    for z in (0.004, 0.01, 0.02, 0.03):
        a = sk.evaluate_world_twist(np.array([0.0, 0.0, z]), np.eye(3), np.zeros(3), np.eye(3))[0]
        b = sk.evaluate_world_twist(np.array([0.0, 0.0, z]), np.eye(3), np.zeros(3), np.eye(3), far_clear=z)[0]
        assert np.allclose(a, b)
    v = sk.evaluate_world_twist(np.array([0.0, 0.0, 0.10]), np.eye(3), np.zeros(3), np.eye(3), far_clear=0.10)[0]
    assert abs(float(np.linalg.norm(v)) - 0.30) < 1e-9  # capped by the skill's own max_speed


def test_tray_tail_floor_keeps_its_last_3cm_and_brakes_at_most_1p2():
    """BRAIN_FAST_TRAY_DESCENT runs the far curve on top of upstream's faster tray tail (0.16 m/s floor, gain 6)."""
    tail = dict(floor_v=0.16, floor_gain=6.0, floor_min_err=0.004)
    n_off, _ = _descend(False, **tail)
    n_on, lowest = _descend(True, **tail)
    assert n_on < n_off and lowest > 0.0, (n_on, n_off, lowest)
    sk, z, prev = _skill(), 0.13, None
    while z > 0.0045:
        a = sk.evaluate_world_twist(np.array([0.0, 0.0, z]), np.eye(3), np.zeros(3), np.eye(3), **tail)[0]
        b = sk.evaluate_world_twist(np.array([0.0, 0.0, z]), np.eye(3), np.zeros(3), np.eye(3), far_clear=z, **tail)[0]
        if z <= 0.03:
            assert np.allclose(a, b), z
        speed = float(np.linalg.norm(b))
        if prev is not None and z > 0.03:
            assert prev - speed <= 0.1 * 1.2 + 0.03, (z, prev, speed)  # one chunk never sheds more than 1.2 m/s^2 plus the cap edge
        prev, z = speed, z + 0.1 * float(b[2])


def test_lateral_error_near_contact_height_never_speeds_up():
    """Review case: 5 mm above the goal with 65 mm of lateral error must give the switch-off twist exactly."""
    sk = _skill()
    for tail in ({}, dict(floor_v=0.16, floor_gain=6.0, floor_min_err=0.004)):
        for dz in (0.0, 0.005, 0.02, 0.03):
            for lat in (0.02, 0.065, 0.15):
                pos = np.array([lat, 0.0, dz])
                a = sk.evaluate_world_twist(pos, np.eye(3), np.zeros(3), np.eye(3), **tail)[0]
                b = sk.evaluate_world_twist(pos, np.eye(3), np.zeros(3), np.eye(3), far_clear=dz, **tail)[0]
                assert np.allclose(a, b), (dz, lat)


def test_high_air_cap_needs_measured_height_too():
    """Review case: commanded +70 mm but measured +5 mm must keep the skill's own cap and the switch-off floor."""
    assert _far_descent(True, True, 0.005) == (None, 0.005)
    assert _far_descent(True, True, 0.07) == (0.42, 0.07)
    assert _far_descent(True, False, 0.07) == (None, 0.07)
    assert _far_descent(False, True, 0.20) == (None, 0.0)
    v = _skill().evaluate_world_twist(np.array([0.15, 0.0, 0.07]), np.eye(3), np.zeros(3), np.eye(3), far_clear=0.005)[0]
    assert float(np.linalg.norm(v)) <= 0.30 + 1e-9  # never above the skill cap
