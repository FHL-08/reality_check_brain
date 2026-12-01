"""Closed-loop execution of invented operators with their learned LPV-DS skills.

One flow: perceive (contract scene) -> abstract state -> plan from it (A* + FF) -> run the first
operator's skills -> perceive again and re-plan. A failed or surprising outcome is never
special-cased: the next plan starts from whatever the updated belief says.

Rate independence: nothing here has a control period or a per-step limit. A skill is a
continuous-time field; each request to follow it (`SkillTick`) goes to a sim interface
(`sim_interface.EngineAdapter` for the a4979fc engine today, Track B's 2 ms driver later), which
integrates the field over its own period, enforces the robot's and the simulator's limits and
steps the simulator. Times come from the interface's clock; the gripper model is applied after
resampling the gripper signal to the rate it was learned at.

Ground truth: none at runtime except through the interface's `scene()`, the stated perception
stand-in (`scene.sim_scene`). The goal is the task spec's goal mapped onto invented predicates by
`goal_atoms` in a separate nominal goal scene (the task definition, not the live state).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.invention import TABLE, class_model, inv, log_so3, rot_axis
from brain.symskill.planner import ground, plan
from brain.symskill.scene import abstract_state, object_poses, plane_height, sim_scene
from brain.symskill.sim_interface import SkillTick, robot_limits_ok
from brain.symskill.skills import FRAME_ARGS, approach_frame, displacement, from_displacement, plane_frame, sym_T

SO2_CANDIDATES = 24  # discretisation of a continuous symmetry when choosing a grasp equivalent
STALL_PROGRESS_RATIO = 0.1  # numerical detector ratio: actual motion / field-commanded motion
# Goal atom for a goal part whose goal relation no invented predicate expresses: it is never true in
# any state and no operator adds it, so such a goal is unachievable -- never "satisfied" by omission.
UNEXPRESSED = "unexpressed"


@dataclass
class RunLog:
    actions: list = field(default_factory=list)
    events: list = field(default_factory=list)
    success: bool = False
    steps: int = 0
    seconds: float = 0.0
    protective_stop: dict | None = None
    failure: str | None = None
    goal_reached: bool = False


class Executor:
    def __init__(self, sim, lib, budget_s: float | None = None):
        self.sim = sim
        self.lib = lib
        self.gm = lib.gripper_model
        self.settle_s = self.gm.settle_frames / self.gm.fps  # learned gripper settle time (s)
        self.budget_s = budget_s or sim.budget_s
        self.t0 = sim.time()
        self.grip = deque()  # (time, measured opening, command)
        self.log = RunLog()
        self.trace: list | None = None  # optional per-tick skill trace
        # The gripper command actually sent last (owned here, never the plan's intention): holds and
        # transports continue it. Initially the measured opening, i.e. leave the gripper as it is.
        self.g_sent = float(sim.gripper())
        self.op_outcomes: dict[str, list[int]] = {}  # op name -> [observed successes, failures]

    # ---- state
    def now(self) -> float:
        return self.sim.time() - self.t0

    def out_of_time(self) -> bool:
        self.log.seconds = self.now()
        self.log.success = self.sim.success
        self.log.protective_stop = self.sim.stop
        # only the budget or the simulator ending the episode (a protective stop) stops the loop; the
        # engine's success verdict is recorded, never read to decide anything
        return self.now() >= self.budget_s or self.sim.done()

    def _record_gripper(self, g_cmd: float):
        t = self.now()
        self.grip.append((t, self.sim.gripper(), float(g_cmd)))
        while self.grip and self.grip[0][0] < t - 4 * self.settle_s - 1.0:
            self.grip.popleft()

    def holding(self) -> bool:
        """Gripper model on the recent gripper signal, resampled to the model's own rate."""
        if len(self.grip) < 2:
            return False
        t = np.array([g[0] for g in self.grip])
        ts = np.arange(t[0], t[-1] + 1e-9, 1.0 / self.gm.fps)
        o = np.interp(ts, t, [g[1] for g in self.grip])
        c = np.interp(ts, t, [g[2] for g in self.grip])
        return bool(self.gm.holding(o, c)[-1])

    def q(self):
        return self.sim.q()

    def hold(self, g, seconds):
        t_end = self.now() + seconds
        while not self.out_of_time() and self.now() < t_end:
            self.sim.hold(g, 0.0)
            self.g_sent = float(g)
            self._record_gripper(g)

    # ---- skills
    def run_skill(self, ds, frame, kind, g, obj=None, T_S=None) -> bool:
        """Follow a skill until it reaches its attractor (servo resolution) or the controlled frame
        stops moving (blocked, or the field's tail is below what the servo resolves) -- the latter
        counts as done only inside the demonstrated end-pose distribution. kind: 'rigid' (TCP in
        frame), 'disp' (TCP displacement from anchor frame), 'object' (held part in frame)."""
        window = deque()  # (time, X, commanded linear travel, commanded angular travel)
        cmd_lin = cmd_ang = 0.0
        last_t = last_v = last_w = None
        while not self.out_of_time():
            T_tcp = ur_ik.fk_tcp(self.q())
            if kind == "object":
                T_obj = object_poses(self.sim.scene())[obj][1] @ T_S
                X = inv(frame) @ T_obj
                T_tcp_obj = inv(T_tcp) @ T_obj
                to_tcp = lambda X1, F=frame, G=T_tcp_obj: F @ X1 @ inv(G)  # noqa: E731
            elif kind == "disp":
                X = displacement(frame, T_tcp)
                to_tcp = lambda X1, F=frame: from_displacement(F, X1)  # noqa: E731
            else:
                X = inv(frame) @ T_tcp
                to_tcp = lambda X1, F=frame: F @ X1  # noqa: E731
            if ds.at_attractor(X[:3, 3], X[:3, :3]):
                return True
            t = self.now()
            v, w = ds.velocity(X[:3, 3], X[:3, :3])
            if last_t is not None and t > last_t:
                # The motion the continuous field commanded over the elapsed interface time. Stalling
                # is measured as missing progress relative to this command, never as fixed mm/rad.
                cmd_lin += float(np.linalg.norm(last_v)) * (t - last_t)
                if ds.orientation:
                    cmd_ang += float(np.linalg.norm(last_w)) * (t - last_t)
            window.append((t, X.copy(), cmd_lin, cmd_ang))
            while window and window[0][0] < t - 2 * self.settle_s:
                window.popleft()
            if t - window[0][0] >= 2 * self.settle_s * 0.999:
                t0, X0, c0l, c0a = window[0]
                dp = float(np.linalg.norm(X[:3, 3] - X0[:3, 3]))
                da = float(np.linalg.norm(log_so3(X[:3, :3] @ X0[:3, :3].T))) if ds.orientation else 0.0
                moved = (dp >= STALL_PROGRESS_RATIO * max(cmd_lin - c0l, 1e-12)
                         or (ds.orientation and da >= STALL_PROGRESS_RATIO * max(cmd_ang - c0a, 1e-12)))
                if not moved:
                    return bool(ds.converged(X[:3, 3], X[:3, :3]))
            if self.trace is not None:
                self.trace.append((round(t, 3), kind, ds.lyapunov(X[:3, 3]), float(np.linalg.norm(v)),
                                   float(np.linalg.norm(w))))
            last_t, last_v, last_w = t, v.copy(), w.copy()
            moved = self.sim.advance(SkillTick(X, ds, to_tcp, g))
            self.g_sent = float(g)
            if self.trace is not None and not moved:
                self.trace.append((round(t, 3), "limits", 0.0, 0.0, 0.0))
            self._record_gripper(g)
        return False

    def action_cost(self, act) -> float:
        """Measured negative-log reliability of this operator, beta(1,1) prior. Duplicate skill
        modes are therefore ranked by what execution has observed, not by unit cost."""
        s, f = self.op_outcomes.get(act.op.name, [0, 0])
        return -math.log((s + 1.0) / (s + f + 2.0))

    # ---- operators
    def do_pick(self, act, scene) -> str:
        op = act.op
        (o,) = (act.args[v] for v in FRAME_ARGS["pick"])
        mid, T_obj, _ = object_poses(scene)[o]
        cm = class_model(mid)
        ds = op.skill
        T_att = np.eye(4)
        T_att[:3, :3], T_att[:3, 3] = ds.R_att, ds.x_att
        # symmetric equivalents of the grasp: the one whose TCP approach axis agrees best with the
        # operator's demonstrated world approach axis, then the shortest joint motion
        q = self.q()
        best = None
        for S in _symmetry_candidates(cm):
            F = approach_frame(T_obj, cm, S)
            T_goal = F @ T_att
            sols = [s for s in ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_goal), q) if robot_limits_ok(s)]
            if sols:
                key = (-round(float(T_goal[:3, 2] @ op.approach), 2), float(np.abs(sols[0] - q).sum()))
                if best is None or key < best[0]:
                    best = (key, F)
        if best is None:
            return "grasp pose unreachable"
        if not self.run_skill(ds, best[1], "rigid", op.gripper.get("preshape", 1.0)):
            return "approach did not converge"
        g_close = op.gripper.get("close", 0.0)
        self.hold(g_close, self.settle_s)
        if op.retreat is not None:
            self.run_skill(op.retreat, ur_ik.fk_tcp(self.q()), "disp", g_close)
        return "done"

    def do_place(self, act, scene, g_hold) -> str:
        op = act.op
        o, r = (act.args[v] for v in FRAME_ARGS["place"])
        poses = object_poses(scene)
        mid, T_obj, _ = poses[o]
        cm = class_model(mid)
        F = plane_frame(T_obj, plane_height(scene)) if r == TABLE else poses[r][1]
        ds = op.skill
        T_att = np.eye(4)
        T_att[:3, :3], T_att[:3, 3] = ds.R_att, ds.x_att
        T_tcp_obj = inv(ur_ik.fk_tcp(self.q())) @ T_obj
        # symmetric equivalents of the target: the one whose final TCP pose is reachable inside the
        # robot's limits with the least joint motion (as for grasps)
        q = self.q()
        best = None
        for S in _symmetry_candidates(cm):
            TS_k = sym_T(cm, S)
            T_fin = F @ T_att @ inv(TS_k) @ inv(T_tcp_obj)
            sols = [s_ for s_ in ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_fin), q) if robot_limits_ok(s_)]
            if sols:
                d = float(np.abs(sols[0] - q).sum())
                if best is None or d < best[0]:
                    best = (d, TS_k)
        if best is None:
            return "release pose unreachable"
        if not self.run_skill(ds, F, "object", g_hold, obj=o, T_S=best[1]):
            return "transport did not converge"
        g_rel = op.gripper.get("release", 1.0)
        self.hold(g_rel, self.settle_s)
        if op.retreat is not None:
            self.run_skill(op.retreat, ur_ik.fk_tcp(self.q()), "disp", g_rel)
        return "done"

    # ---- the one loop
    def run(self, goal: frozenset) -> RunLog:
        pending = None
        # Part of the belief: grounded actions found unable to start (no reachable target) from the
        # abstract state they were tried in. Without it an unchanged belief re-yields the same plan
        # while no time passes. It is cleared whenever the abstract state changes.
        cannot_start: set[str] = set()
        cannot_start_in = None
        while not self.out_of_time():
            scene = self.sim.scene()
            atoms, _sup, _held = abstract_state(scene, self.lib, self.holding(), ur_ik.fk_tcp(self.q()))
            if pending is not None:  # did the last operator produce its add effects?
                pending["effects_ok"] = bool(pending.pop("_add") <= atoms)
                st = self.op_outcomes.setdefault(pending["op"], [0, 0])
                st[0 if pending["effects_ok"] else 1] += 1
                pending = None
            if atoms != cannot_start_in:
                cannot_start, cannot_start_in = set(), atoms
            self.log.goal_reached = bool(goal <= atoms)
            if {a for a in goal if a[0] != UNEXPRESSED} <= atoms:  # nothing left the vocabulary can do
                self.hold(self.g_sent, self.settle_s)
                continue
            objects = {o.id: o.type_id for o in scene.objects}
            objects[TABLE] = TABLE
            # plan for what the vocabulary expresses; an unexpressed goal part keeps the goal unreached
            expressible = frozenset(a for a in goal if a[0] != UNEXPRESSED)
            actions = [a for a in ground(self.lib.operators, objects) if str(a) not in cannot_start]
            p = plan(atoms, expressible, actions, cost_of=self.action_cost)
            if not p:
                self.log.failure = "no plan from the current belief"
                self.log.events.append({"t": round(self.now(), 2), "state": sorted(map(str, atoms)),
                                        "cannot_start": sorted(cannot_start)})
                self.hold(self.g_sent, self.settle_s)  # the belief may change (parts settling); plan again
                continue
            act = p[0]
            pending = {"t": round(self.now(), 2), "action": str(act), "op": act.op.name, "kind": act.op.kind,
                       "plan_len": len(p), "_add": act.add}
            self.log.actions.append(pending)
            t_start = self.sim.time()
            # whatever the outcome, the gripper keeps the command last sent (a failed transport keeps
            # holding; only a completed place sends its release) -- effects are read from perception
            res = self.do_pick(act, scene) if act.op.kind == "pick" else self.do_place(act, scene, self.g_sent)
            pending["result"] = res
            if res != "done":
                # Feasibility is updated after every failure, including time-consuming ones. The
                # same unchanged belief must not reselect an action whose observed outcome failed;
                # a changed abstract state clears the set above and allows evidence-based retry.
                cannot_start.add(str(act))
        if pending is not None:
            pending.pop("_add", None)
        return self.log


def _symmetry_candidates(cm) -> list[np.ndarray]:
    a = cm.axis
    n = SO2_CANDIDATES if cm.order is None else cm.order
    base = [rot_axis(a, 2 * math.pi * k / n) for k in range(n)]
    if cm.flip:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        F = rot_axis(np.cross(a, ref), math.pi)
        base += [B @ F for B in base]
    return base


def goal_atoms(task, seed: int, lib):
    """(goal atoms, unmapped goal parts): seat the goal parts in a nominal goal scene (the task
    definition, built in its own env) and classify every goal part's relation there with the
    same code as learning. A goal part whose relation is unclassifiable enters the goal as an
    explicit (UNEXPRESSED, (part,)) atom: the goal is then unachievable, never satisfied."""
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
    missing = sorted(parts - {a[1][0] for a in goal if a[1]})
    genv.close()
    return goal | {(UNEXPRESSED, (m,)) for m in missing}, missing
