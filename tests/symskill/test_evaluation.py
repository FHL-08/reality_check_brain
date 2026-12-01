"""The geometric success criterion (evaluation.geometric_success) on the engine's own geometry:
false at a task's start, true once the engine seats every goal part (its own goal construction)."""
import mujoco
import numpy as np

from brain.symskill import cell
from brain.symskill.evaluation import geometric_success
from brain.symskill.kinematics import mat_to_quat_xyzw

cell.import_engine()
from rc_engine.cell import BASE_Z  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

SPEC = cell.engine_tasks_dir() / "bolt_and_nut_to_fixture.json"


def _snap(env, t, holding=False):
    objs = {}
    for name in env.part_qpos:
        pos, R = env.part_pose(name)
        objs[name] = [*(np.asarray(pos) - [0, 0, BASE_Z]), *mat_to_quat_xyzw(R)]
    return {"t": t, "objects": objs, "q": list(env.data.qpos[:6]), "holding": holding}


def test_start_fails_seated_goal_succeeds():
    env = TabletopEnv(cell.load_task_spec(SPEC))
    env.render = False
    env.reset(1000, {"profile": "public"})
    start = _snap(env, 0.0)
    env._seat_goals(env.data)
    mujoco.mj_forward(env.model, env.data)
    seated = [_snap(env, 1.0), _snap(env, 2.0)]
    env.close()
    assert not geometric_success(SPEC, 1000, [start, start])["success"]
    r = geometric_success(SPEC, 1000, [start, *seated])
    assert r["success"], r
    assert not geometric_success(SPEC, 1000, [start, seated[0], {**seated[1], "holding": True}])["success"]


def test_sim_scene_carries_measured_perception_covariance():
    """Regression: the runtime perception stand-in must not claim zero-covariance ground truth."""
    import numpy as np

    from brain.symskill.scene import perception_covariance

    c = perception_covariance()
    assert c.shape == (6, 6)
    assert np.all(np.linalg.eigvalsh(c) > 0)
