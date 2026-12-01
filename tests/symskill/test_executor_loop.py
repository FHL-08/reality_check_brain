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
