"""A* + FF over invented-style operators."""
from brain.symskill.invention import Operator
from brain.symskill.planner import ground, plan


def _ops():
    pick = Operator("pick0", "pick", ("?o", "?r"), {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
                    pre=frozenset({("F0", ()), ("R1", ("?o", "?r"))}), add=frozenset({("H0", ("?o",))}),
                    delete=frozenset({("F0", ()), ("R1", ("?o", "?r"))}), n=5, sources={})
    place = Operator("place1", "place", ("?o", "?r"), {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
                     pre=frozenset({("H0", ("?o",))}), add=frozenset({("F0", ()), ("R2", ("?o", "?r"))}),
                     delete=frozenset({("H0", ("?o",))}), n=5, sources={})
    return [pick, place]


def test_plan_pick_then_place():
    objs = {"a": "fixture", "table": "table"}
    acts = ground(_ops(), objs)
    p = plan(frozenset({("F0", ()), ("R1", ("a", "table"))}), frozenset({("R2", ("a", "table")), ("F0", ())}), acts)
    assert [a.op.name for a in p] == ["pick0", "place1"]


def test_unreachable_goal_returns_none():
    objs = {"a": "fixture", "table": "table"}
    assert plan(frozenset({("F0", ())}), frozenset({("R2", ("a", "table"))}), ground(_ops(), objs)) is None
