"""Isaac Sim 6.2 PhysX twin (sim/env/official_cell_env.py) as a sim interface.

The same Executor (planner + learned rate-free skills) drives it through the same adapter API as
the MuJoCo engine (sim_interface.ServoAdapter): the twin's own control period and per-step joint
clamp (read from the twin, not copied), gripper command 0 closed .. 1 open.

Audit of the twin for this use (read from sim/env/official_cell_env.py):
- Parts are free rigid bodies (RigidBodyAPI + convex colliders); grasping is pad friction only.
  There is no fixed joint, weld or attachment anywhere in the env.
- `_set_part_pose` / `teleport=True` are used only at reset and for goal-image rendering (which
  restores the scene); this backend never calls them during execution. Scenario setup (below)
  places parts once, before the first step, exactly like an engine reset.
- The twin has no protective stops (force, speed, safety box): they are not counted here.
- Actuation: the UR controller carries the arm's and the tool's weight, and the a4979fc engine
  models that with gravcomp=1 on every arm and gripper body. The twin's PD joint drives have no
  gravity term, so its arm hangs below its joint targets under load. `setup_scenario` gives the
  robot's links the same compensation (PhysX: no gravity on the articulation's links), so the two
  simulators differ in contact and friction physics, not in what the robot's servo does.
- Perception stand-in: object poses read from the PhysX rigid prims (`get_world_pose`) and carry
  the same measured Track-A covariance as the MuJoCo stand-in (scene.perception_covariance).
"""
from __future__ import annotations

import numpy as np

from brain.symskill.invention import class_model
from brain.symskill.scene import FIXTURE, Scene, SceneObject, TablePlane, _T, perception_covariance
from brain.symskill.sim_interface import ServoAdapter
from brain.types import PoseSE3


def _quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class IsaacAdapter(ServoAdapter):
    def __init__(self, ienv, name_map: dict, budget_s: float, plane_z: float):
        """name_map: scenario part name -> Isaac body id (one kit body per part id)."""
        super().__init__()
        from sim.env.official_cell_env import MAX_JOINT_DELTA  # noqa: PLC0415

        self.e = ienv
        self.PERIOD = float(ienv.control_dt)
        self.CLAMP = float(MAX_JOINT_DELTA)
        self.name_map = name_map
        self.budget_s = budget_s
        self.plane_z = plane_z
        self.base_z = float(ienv.base_z)
        self.t = 0.0
        self.q_meas = self._q()
        self.g_meas = self._gripper()

    def _q(self) -> np.ndarray:
        qa = self.e.robot.get_joint_positions()
        return np.array([qa[i] for i in self.e.arm_dof_indices], dtype=np.float64)

    def _gripper(self) -> float:
        qa = self.e.robot.get_joint_positions()
        idx, sign = self.e.gripper_dof_signs[0]
        return float(np.clip(1.0 - float(qa[idx]) * sign / 0.695, 0.0, 1.0))

    def target(self) -> np.ndarray:
        return np.array(self.e.q_target, dtype=np.float64)

    def time(self) -> float:
        return self.t

    def _send(self, delta, g) -> None:
        e = self.e
        e.q_target = e.q_target + np.clip(np.asarray(delta, dtype=np.float64), -self.CLAMP, self.CLAMP)
        e.gripper_target = float(np.clip(g, 0.0, 1.0))
        e._apply_targets(teleport=False)
        for _ in range(e.substeps):
            e.world.step(render=False)
        e.step_count += 1
        self.t += self.PERIOD
        self.q_meas = self._q()
        self.g_meas = self._gripper()

    def scene(self) -> Scene:
        """What the runtime perceives (scene contract): the perception stand-in over the truth."""
        return self.truth()

    def truth(self) -> Scene:
        """The twin's true object poses (PhysX rigid prims; evaluation, and the stand-in's input)."""
        objs = []
        for name, bid in self.name_map.items():
            p, q = self.e.part_rps[bid].get_world_pose()
            mid = self.e.parts[bid].part_id
            cm = class_model(mid)
            T = _T(_quat_wxyz_to_R(np.asarray(q, dtype=np.float64)), np.asarray(p, dtype=np.float64) - [0, 0, self.base_z])
            objs.append(SceneObject(name, mid, PoseSE3.from_matrix(T), perception_covariance(), {mid: 1.0},
                                    {"family": cm.family}))
        p, q = self.e.fixture_rp.get_world_pose()
        Tf = _T(_quat_wxyz_to_R(np.asarray(q, dtype=np.float64)), np.asarray(p, dtype=np.float64) - [0, 0, self.base_z])
        objs.append(SceneObject(FIXTURE, FIXTURE, PoseSE3.from_matrix(Tf), perception_covariance(), {FIXTURE: 1.0},
                                {"family": "C1"}))
        return Scene(tuple(objs), TablePlane(np.array([0.0, 0.0, 1.0]), -self.plane_z, np.zeros((4, 4))),
                     {"step": int(self.e.step_count)})


def compensate_robot_gravity(ienv) -> None:
    """The robot's own gravity compensation (module docstring): its links feel no gravity, as with
    MuJoCo's gravcomp=1. Parts, fixture and everything else keep gravity. Set through the
    articulation's PhysX view (authoring USD physics attributes after the twin has built its views
    invalidates them)."""
    ienv.robot.disable_gravity()


def setup_scenario(ienv, scenario: dict) -> dict:
    """Place the fixture and the scenario's parts (base-frame poses from the MuJoCo reset of the
    same task and seed), park every other kit body, home the arm with the robot's gravity
    compensation. Returns the name map."""
    import math  # noqa: PLC0415

    from pxr import Gf  # noqa: PLC0415

    compensate_robot_gravity(ienv)

    base_z = float(ienv.base_z)
    fx, fy, fyaw = scenario["fixture_xy_yaw"]
    ienv.fixture_pose = (fx, fy, fyaw)
    q_fix = (math.cos(0.5 * fyaw), 0.0, 0.0, math.sin(0.5 * fyaw))
    ienv._fixture_t_op.Set(Gf.Vec3d(fx, fy, 0.0))
    ienv._fixture_o_op.Set(Gf.Quatf(*q_fix))
    ienv.fixture_rp.set_world_pose(position=np.array([fx, fy, 0.0]), orientation=np.array(q_fix))
    for k, bid in enumerate(ienv.parts):
        ienv._set_part_pose(bid, (2.5 + 0.15 * k, 2.5, 0.10), (1.0, 0.0, 0.0, 0.0))
    name_map = {}
    for name, (mid, pos, quat_wxyz) in scenario["parts"].items():
        bid = f"{mid}_0"
        if bid not in ienv.parts or bid in name_map.values():
            raise ValueError(f"scenario part {name} ({mid}) has no free Isaac kit body")
        name_map[name] = bid
        ienv._set_part_pose(bid, (pos[0], pos[1], pos[2] + base_z), tuple(quat_wxyz))
    from sim.env.official_cell_env import HOME_Q  # noqa: PLC0415

    ienv.q_target = HOME_Q.copy()
    ienv.gripper_target = 1.0
    ienv._apply_targets(teleport=True)
    for _ in range(40):
        ienv.world.step(render=False)
    return name_map
