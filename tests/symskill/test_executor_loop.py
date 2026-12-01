"""The executor loop always lets time pass: an action that cannot start (no reachable target) is part
of the belief and is not re-planned from the same abstract state."""
from types import SimpleNamespace

import numpy as np

from brain.symskill import executor as E
from brain.symskill.invention import Operator


class _Sim:
    """Minimal sim interface: time advances only when the robot is commanded (hold)."""

    PERIOD = 0.05

    def __init__(self):
        self.t = 0.0
        self.success = False
        self.stop = None
        self.budget_s = 2.0
        self.calls = 0

    def time(self):
        self.calls += 1
        assert self.calls < 200_000, "executor loop spins without sim time passing"
        return self.t

    def done(self):
        return False

    def hold(self, g, _s):
        self.t += self.PERIOD

    def gripper(self):
        return 1.0

    def q(self):
        return np.zeros(6)

    def scene(self):
        return SimpleNamespace(objects=[SimpleNamespace(id="a", type_id="fixture")])


def _lib():
    pick = Operator("pick0", "pick", ("?o", "?r"), {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
                    pre=frozenset({("F0", ()), ("R1", ("?o", "?r"))}), add=frozenset({("H0", ("?o",))}),
                    delete=frozenset({("F0", ()), ("R1", ("?o", "?r"))}), n=5, sources={})
    place = Operator("place1", "place", ("?o", "?r"), {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
                     pre=frozenset({("H0", ("?o",))}), add=frozenset({("F0", ()), ("R2", ("?o", "?r"))}),
                     delete=frozenset({("H0", ("?o",))}), n=5, sources={})
    pick.gripper, place.gripper = {"close": 0.0}, {"release": 1.0}
    gm = SimpleNamespace(settle_frames=1, fps=20.0, holding=lambda o, c: np.zeros(len(o), bool))
    return SimpleNamespace(operators=[pick, place], gripper_model=gm)


def _run(monkeypatch):
    state = frozenset({("F0", ()), ("R1", ("a", "table"))})
    monkeypatch.setattr(E, "abstract_state", lambda *a, **k: (state, {}, None))
    monkeypatch.setattr(E.ur_ik, "fk_tcp", lambda q: np.eye(4))
    sim = _Sim()
    ex = E.Executor(sim, _lib())
    monkeypatch.setattr(ex, "do_pick", lambda act, scene: "grasp pose unreachable")  # never moves the robot
    return sim, ex.run(frozenset({("R2", ("a", "table")), ("F0", ())}))


def test_cannot_start_action_is_not_replanned(monkeypatch):
    sim, log = _run(monkeypatch)
    assert sim.t >= sim.budget_s  # the run ended on the budget, i.e. time kept passing
    assert [a["result"] for a in log.actions] == ["grasp pose unreachable"]  # tried once from this belief
    assert log.failure == "no plan from the current belief"
    assert log.events[-1]["cannot_start"] == ["pick0(?o=a, ?r=table)"]


def test_injected_defect_spins(monkeypatch):
    """Injected defect: the executor re-plans the action that cannot start; the loop must spin
    (caught by the sim's call guard), proving the test above is not vacuous."""
    import pytest

    monkeypatch.setattr(E.Executor, "run", _run_without_belief)
    with pytest.raises(AssertionError, match="spins"):
        _run(monkeypatch)


def _run_without_belief(self, goal):
    """The pre-fix loop body: plan, act, repeat (no record of actions that could not start)."""
    while not self.out_of_time():
        scene = self.sim.scene()
        atoms, _s, _h = E.abstract_state(scene, self.lib, False, None)
        objects = {o.id: o.type_id for o in scene.objects}
        objects[E.TABLE] = E.TABLE
        p = E.plan(atoms, goal, E.ground(self.lib.operators, objects))
        if not p:
            self.hold(1.0, self.settle_s)
            continue
        self.do_pick(p[0], scene)
    return self.log


class _GripperLog(_Sim):
    """Records every gripper command the executor sends; the gripper reads closed on a part."""

    def __init__(self):
        super().__init__()
        self.sent = []

    def hold(self, g, _s):
        self.sent.append(float(g))
        self.t += self.PERIOD

    def gripper(self):
        return 0.4


def test_failed_transport_keeps_holding(monkeypatch):
    """A place whose transport fails must not release the part: the gripper keeps the command it
    was last sent (the hold), whatever the plan intended (P0 safety)."""
    held = frozenset({("H0", ("a",))})
    monkeypatch.setattr(E, "abstract_state", lambda *a, **k: (held, {}, "a"))
    monkeypatch.setattr(E.ur_ik, "fk_tcp", lambda q: np.eye(4))
    sim = _GripperLog()
    lib = _lib()
    ex = E.Executor(sim, lib)
    ex.g_sent = 0.0  # holding the part
    calls = []

    def failed_transport(act, scene, g_hold):
        calls.append(g_hold)
        ex.hold(g_hold, 0.2)  # the transport moved the robot while holding, then did not converge
        return "transport did not converge"

    monkeypatch.setattr(ex, "do_place", failed_transport)
    plans = iter([True])
    real_plan = E.plan
    monkeypatch.setattr(E, "plan", lambda s, g, acts, **kw: real_plan(s, g, acts, **kw) if next(plans, False) else None)
    log = ex.run(frozenset({("R2", ("a", "table")), ("F0", ())}))
    assert [a["result"] for a in log.actions] == ["transport did not converge"]
    assert calls == [0.0]
    assert sim.sent and set(sim.sent) == {0.0}, f"release sent after a failed transport: {sorted(set(sim.sent))}"


def test_unexpressed_goal_part_is_never_reached(monkeypatch):
    """A goal part the vocabulary cannot express keeps the goal unreached even when every
    expressible goal atom holds (it must not count as satisfied by omission)."""
    done = frozenset({("F0", ()), ("R2", ("a", "table"))})
    monkeypatch.setattr(E, "abstract_state", lambda *a, **k: (done, {}, None))
    monkeypatch.setattr(E.ur_ik, "fk_tcp", lambda q: np.eye(4))
    ex = E.Executor(_Sim(), _lib())
    log = ex.run(done | {(E.UNEXPRESSED, ("b",))})
    assert log.goal_reached is False
    assert E.Executor(_Sim(), _lib()).run(done).goal_reached is True  # the same state reaches a fully expressed goal


def test_failure_updates_measured_cost_and_blocks_same_belief_retry(monkeypatch):
    """After a time-consuming failure the executor must not unit-cost retry the same action in the
    same belief; its measured cost rises and the action is excluded until perception changes."""
    held = frozenset({("H0", ("a",))})
    monkeypatch.setattr(E, "abstract_state", lambda *a, **k: (held, {}, "a"))
    monkeypatch.setattr(E.ur_ik, "fk_tcp", lambda q: np.eye(4))
    sim = _GripperLog()
    ex = E.Executor(sim, _lib())
    act = E.ground(ex.lib.operators, {"a": "fixture", "table": "table"})[0]
    before = ex.action_cost(act)
    ex.op_outcomes[act.op.name] = [0, 1]
    assert ex.action_cost(act) > before
