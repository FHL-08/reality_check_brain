"""Closed-loop execution of invented operators with their learned LPV-DS skills (MuJoCo).

One flow, every control cycle of every operator: perceive (contract scene) -> abstract state ->
plan from it (A* + FF) -> run the first operator's skills -> perceive again and re-plan. A
failed or surprising outcome is never special-cased: the next plan starts from whatever the
updated belief says.

Control: a skill gives a twist of its controlled frame (TCP, or the held object) in its
reference frame; resolved-rate control maps it to a joint delta (damped least squares on the
analytic UR12e Jacobian). The only limits applied are the robot's: per-step joint delta and
flange speed under the engine's protective-stop thresholds (Track B's controller is the
intended replacement for this minimal resolved-rate layer).

Ground truth: none at runtime except through `scene.sim_scene`, the stated perception stand-in.
The goal is the task spec's goal mapped onto invented predicates by `goal_atoms`, which seats
the goal parts in a separate nominal goal scene (the task definition, not the live state).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.invention import TABLE, class_model, inv, log_so3
from brain.symskill.lpv_ds import CONVERGED_ANG, CONVERGED_POS
from brain.symskill.planner import ground, plan
from brain.symskill.scene import abstract_state, object_poses, plane_height, sim_scene
from brain.symskill.skills import approach_frame, displacement, plane_frame, sym_T

DQ_STEP = 0.04  # rad per control step, under the engine's 0.05 clamp
FLANGE_SPEED = 0.4  # m/s, under the 0.6 m/s protective stop
DLS_DAMPING = 0.01
DT = 0.05
SO2_CANDIDATES = 24
PLANE_MARGIN = 0.01  # m inside the safety planes (robot limit, rc_engine/arm_limits.py)


@dataclass
class RunLog:
    actions: list = field(default_factory=list)
    events: list = field(default_factory=list)
    success: bool = False
    steps: int = 0
    protective_stop: dict | None = None
    failure: str | None = None
    goal_reached: bool = False


class MujocoCell:
    """The a4979fc MuJoCo engine as an execution backend (protective stops per RC_SAFETY_STOP)."""

    def __init__(self, env):
        self.env = env
        self.budget = int(env.spec.episode_length)

    def q(self) -> np.ndarray:
        return np.array(self.env.data.qpos[:6], dtype=np.float64)

    def target(self) -> np.ndarray:
        return np.array(self.env.target, dtype=np.float64)

    def step(self, dq, g) -> dict:
        from rc_engine.schema import JointDelta  # noqa: PLC0415

        res = self.env.step(JointDelta(np.asarray(dq, dtype=np.float64), float(g)))
        lim = res.limits or {}
        return {"q": np.array(res.obs.joint_pos, dtype=np.float64), "gripper": float(res.obs.gripper),
                "success": bool(res.success), "stop": lim.get("protective_stop")}

    def scene(self):
        return sim_scene(self.env)


class Executor:
    def __init__(self, cell, lib, budget: int | None = None):
        self.cell = cell
        self.lib = lib
        self.gm = lib.gripper_model
        self.budget = budget or cell.budget
        self.grip = deque(maxlen=4 * self.gm.settle_frames + 8)
        self.cmd = 1.0
        self.log = RunLog()
        self.q = cell.q()
        self.trace: list | None = None  # optional per-step skill trace (debugging/reporting)

    # ---- I/O
    def step(self, dq, g):
        r = self.cell.step(dq, g)
        self.cmd = float(g)
        self.q = r["q"]
        self.grip.append((r["gripper"], float(g)))
        self.log.steps += 1
        if r["stop"]:
            self.log.protective_stop = r["stop"]
        if r["success"]:
            self.log.success = True
        return r

    def out_of_time(self) -> bool:
        return self.log.steps >= self.budget or self.log.success or self.log.protective_stop is not None

    def holding(self) -> bool:
        if not self.grip:
            return False
        o = np.array([g[0] for g in self.grip])
        c = np.array([g[1] for g in self.grip])
        return bool(self.gm.holding(o, c)[-1])

    def wait(self, g, n):
        for _ in range(n):
            if self.out_of_time():
                return
            self.step(np.zeros(6), g)

    # ---- control
    def twist_step(self, v, w, g) -> bool:
        """One resolved-rate step toward twist (v, w); returns False when the robot's limits
        (safety box, J1/J3 ranges) leave no admissible fraction of the step."""
        J = ur_ik.jacobian_tcp(self.q)
        tw = np.concatenate([v, w])
        dq = J.T @ np.linalg.solve(J @ J.T + DLS_DAMPING ** 2 * np.eye(6), tw) * DT
        s = 1.0
        m = float(np.abs(dq).max())
        if m > DQ_STEP:
            s = DQ_STEP / m
        f0 = ur_ik.fk_tool0(self.q)[:3, 3]
        f1 = ur_ik.fk_tool0(self.q + dq * s)[:3, 3]
        sp = float(np.linalg.norm(f1 - f0)) / DT
        if sp > FLANGE_SPEED:
            s *= FLANGE_SPEED / sp
        # largest admissible fraction of the step under the robot's safety box and joint ranges
        for frac in (1.0, 0.5, 0.25, 0.0):
            if frac == 0.0 or robot_limits_ok(self.q + dq * s * frac):
                break
        # command relative to the servo target, so the target tracks the measured state
        target_next = self.q + dq * s * frac
        self.step(target_next - self.cell.target(), g)
        return frac > 0.0

    def run_skill(self, ds, frame, kind, g, obj=None, T_S=None) -> bool:
        """Follow a skill until its attractor is reached (within its own demonstrated end spread,
        at least the servo resolution). kind: 'rigid' (TCP in frame), 'disp' (TCP displacement
        from anchor frame), 'object' (held object in frame)."""
        hist = deque(maxlen=2 * self.gm.settle_frames)  # controlled-frame poses over a settle window
        while not self.out_of_time():
            T_tcp = ur_ik.fk_tcp(self.q)
            if kind == "object":
                T_obj = object_poses(self.cell.scene())[obj][1] @ T_S
                X = inv(frame) @ T_obj
            elif kind == "disp":
                X = displacement(frame, T_tcp)
            else:
                X = inv(frame) @ T_tcp
            if ds.at_attractor(X[:3, 3], X[:3, :3]):
                return True
            # stopped: the controlled frame moved less than the servo resolution over a gripper-
            # settle window (blocked, or the flow's tail is below what the servo resolves). Done if
            # it stopped inside the demonstrated end-pose distribution, else back to planning
            V = ds.lyapunov(X[:3, 3])
            if len(hist) == hist.maxlen:
                X0 = hist[0]
                moved = (float(np.linalg.norm(X[:3, 3] - X0[:3, 3])) >= CONVERGED_POS
                         or (ds.orientation and float(np.linalg.norm(log_so3(X[:3, :3] @ X0[:3, :3].T))) >= CONVERGED_ANG))
                if not moved:
                    return bool(ds.converged(X[:3, 3], X[:3, :3]))
            hist.append(X.copy())
            v, w = ds.scaled_velocity(X[:3, 3], X[:3, :3])
            if self.trace is not None:
                self.trace.append((self.log.steps, kind, V, float(np.linalg.norm(v)), float(np.linalg.norm(w))))
            if kind == "disp":
                v_b, w_b = v, frame[:3, :3] @ w if ds.orientation else np.zeros(3)
            else:
                v_b, w_b = frame[:3, :3] @ v, frame[:3, :3] @ w
            if kind == "object":
                v_b = v_b + np.cross(w_b, T_tcp[:3, 3] - T_obj[:3, 3])
            moved = self.twist_step(v_b, w_b, g)
            if self.trace is not None and not moved:
                self.trace.append((self.log.steps, "limits", V, 0.0, 0.0))
        return False

    # ---- operators
    def do_pick(self, act, scene) -> str:
        op = act.op
        o = act.args["?o"]
        mid, T_obj, _ = object_poses(scene)[o]
        cm = class_model(mid)
        ds = op.skill
        T_att = np.eye(4)
        T_att[:3, :3], T_att[:3, 3] = ds.R_att, ds.x_att
        # symmetric equivalents of the grasp: the one whose TCP approach axis agrees best with the
        # operator's demonstrated world approach axis (then the shortest joint motion)
        best = None
        for S in _symmetry_candidates(cm):
            F = approach_frame(T_obj, cm, S)
            T_goal = F @ T_att
            sols = [q for q in ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_goal), self.q) if _limits_ok(q)]
            if sols:
                key = (-round(float(T_goal[:3, 2] @ op.approach), 2), float(np.abs(sols[0] - self.q).sum()))
                if best is None or key < best[0]:
                    best = (key, F)
        if best is None:
            return "grasp pose unreachable"
        g_pre = op.gripper.get("preshape", 1.0)
        if not self.run_skill(ds, best[1], "rigid", g_pre):
            return "approach did not converge"
        self.wait(op.gripper.get("close", 0.0), self.gm.settle_frames + 3)
        if op.retreat is not None:
            self.run_skill(op.retreat, ur_ik.fk_tcp(self.q), "disp", op.gripper.get("close", 0.0))
        return "done"

    def do_place(self, act, scene, held) -> str:
        op = act.op
        o, r = act.args["?o"], act.args["?r"]
        poses = object_poses(scene)
        mid, T_obj, _ = poses[o]
        cm = class_model(mid)
        F = plane_frame(T_obj, plane_height(scene)) if r == TABLE else poses[r][1]
        ds = op.skill
        R_rel = (inv(F) @ T_obj)[:3, :3]
        Rc = cm.canonical_R(R_rel, ds.R_att)
        TS = sym_T(cm, R_rel.T @ Rc)
        g_hold = self.cmd
        if not self.run_skill(ds, F, "object", g_hold, obj=o, T_S=TS):
            return "transport did not converge"
        g_rel = op.gripper.get("release", 1.0)
        self.wait(g_rel, self.gm.settle_frames + 3)
        if op.retreat is not None:
            self.run_skill(op.retreat, ur_ik.fk_tcp(self.q), "disp", g_rel)
        return "done"

    # ---- the one loop
    def run(self, goal: frozenset) -> RunLog:
        pending = None
        while not self.out_of_time():
            scene = self.cell.scene()
            atoms, _sup, held = abstract_state(scene, self.lib, self.holding(), ur_ik.fk_tcp(self.q))
            if pending is not None:  # did the last operator produce its add effects?
                pending["effects_ok"] = bool(pending.pop("_add") <= atoms)
                pending = None
            self.log.goal_reached = bool(goal <= atoms)
            if goal <= atoms:
                self.wait(self.cmd, 5)
                continue
            objects = {o.id: o.type_id for o in scene.objects}
            objects[TABLE] = TABLE
            p = plan(atoms, goal, ground(self.lib.operators, objects))
            if not p:
                self.log.failure = "no plan from the current belief"
                self.log.events.append({"step": self.log.steps, "state": sorted(map(str, atoms))})
                self.wait(self.cmd, 20)  # the belief may change (parts settling); plan again
                continue
            act = p[0]
            pending = {"step": self.log.steps, "action": str(act), "op": act.op.name, "kind": act.op.kind,
                       "plan_len": len(p), "_add": act.add}
            self.log.actions.append(pending)
            res = self.do_pick(act, scene) if act.op.kind == "pick" else self.do_place(act, scene, held)
            pending["result"] = res
        if pending is not None:
            pending.pop("_add", None)
        return self.log


def _symmetry_candidates(cm) -> list[np.ndarray]:
    a = cm.axis
    n = SO2_CANDIDATES if cm.order is None else cm.order
    base = [_rot(a, 2 * math.pi * k / n) for k in range(n)]
    if cm.flip:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        F = _rot(np.cross(a, ref), math.pi)
        base += [B @ F for B in base]
    return base


def _rot(a, ang):
    from brain.symskill.invention import rot_axis  # noqa: PLC0415

    return rot_axis(a, ang)


def _limits_ok(q) -> bool:
    """J1/J3 inside their ranges by one control step (the servo can overshoot its target by about
    one step's motion)."""
    from rc_engine.arm_limits import J1_RANGE, J3_RANGE  # noqa: PLC0415

    m = DQ_STEP
    return J1_RANGE[0] + m <= q[0] <= J1_RANGE[1] - m and J3_RANGE[0] + m <= q[2] <= J3_RANGE[1] - m


_KIN = None


def robot_limits_ok(q) -> bool:
    """The real arm's safety configuration (rc_engine/arm_limits.py): J1/J3 ranges and every UR
    joint origin inside the safety planes (PLANE_MARGIN inside), from the URDF link chain."""
    global _KIN
    from rc_engine.arm_limits import BOX_BODIES, SAFETY_PLANES  # noqa: PLC0415

    if not _limits_ok(q):
        return False
    if _KIN is None:
        from brain.control.dq_kinematics import UR12eDQKinematics  # noqa: PLC0415

        _KIN = UR12eDQKinematics(base_pos=(0.0, 0.0, 0.0), tcp_offset=(0.0, 0.0, 0.0))
    frames, _, _ = _KIN.fk_chain(np.asarray(q, dtype=np.float64))
    pts = np.array([frames[b][0] for b in BOX_BODIES])
    return all(np.min(sign * (pts[:, axis] - bound)) >= PLANE_MARGIN for axis, bound, sign in SAFETY_PLANES.values())


def goal_atoms(task, seed: int, lib) -> frozenset:
    """The task's goal as invented atoms: seat the goal parts in a nominal goal scene (the task
    definition, built in its own env) and classify every goal part's relation there with the
    same code as learning. Unclassifiable goal relations make the goal unreachable (reported)."""
    import mujoco  # noqa: PLC0415
    from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

    genv = TabletopEnv(task)
    genv.render = False
    genv.reset(seed, {"profile": "nominal"})
    d = mujoco.MjData(genv.model)
    d.qpos[:] = genv.data.qpos
    d.mocap_pos[:] = genv.data.mocap_pos
    d.mocap_quat[:] = genv.data.mocap_quat
    genv._seat_goals(d)
    mujoco.mj_kinematics(genv.model, d)
    genv.data = d  # the goal scene (separate env; never the executed episode)
    scene = sim_scene(genv)
    atoms, _sup, _held = abstract_state(scene, lib, False, np.eye(4))
    parts = {g.part for g in genv.task.goals}
    goal = frozenset(a for a in atoms if a[1] and a[1][0] in parts) | {("F0", ())}
    missing = parts - {a[1][0] for a in goal if a[1]}
    genv.close()
    return goal, sorted(missing)
