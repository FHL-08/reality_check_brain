"""A* + FF over invented-style operators."""

from brain.symskill.invention import Operator
from brain.symskill.planner import ground, plan


def _ops():
    pick = Operator(
        "pick0",
        "pick",
        ("?o", "?r"),
        {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
        pre=frozenset({("F0", ()), ("R1", ("?o", "?r"))}),
        add=frozenset({("H0", ("?o",))}),
        delete=frozenset({("F0", ()), ("R1", ("?o", "?r"))}),
        n=5,
        sources={},
    )
    place = Operator(
        "place1",
        "place",
        ("?o", "?r"),
        {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})},
        pre=frozenset({("H0", ("?o",))}),
        add=frozenset({("F0", ()), ("R2", ("?o", "?r"))}),
        delete=frozenset({("H0", ("?o",))}),
        n=5,
        sources={},
    )
    return [pick, place]


def test_plan_pick_then_place():
    objs = {"a": "fixture", "table": "table"}
    acts = ground(_ops(), objs)
    p = plan(
        frozenset({("F0", ()), ("R1", ("a", "table"))}), frozenset({("R2", ("a", "table")), ("F0", ())}), acts
    )
    assert [a.op.name for a in p] == ["pick0", "place1"]


def test_unreachable_goal_returns_none():
    objs = {"a": "fixture", "table": "table"}
    assert plan(frozenset({("F0", ())}), frozenset({("R2", ("a", "table"))}), ground(_ops(), objs)) is None


_DET = r"""
import json, sys
from brain.symskill.invention import Operator
from brain.symskill.planner import ground, plan
cls = {"?o": frozenset({"fixture"}), "?r": frozenset({"table"})}
ops = []
for k in range(3):  # three grasp modes, each placeable into two relations: many equal-cost plans
    ops.append(Operator(f"pick{k}", "pick", ("?o", "?r"), cls, pre=frozenset({("F0", ()), ("R0", ("?o", "?r"))}),
                        add=frozenset({(f"H{k}", ("?o",))}), delete=frozenset({("F0", ()), ("R0", ("?o", "?r"))}), n=5, sources={}))
    for j in (1, 2):
        ops.append(Operator(f"place{k}{j}", "place", ("?o", "?r"), cls, pre=frozenset({(f"H{k}", ("?o",))}),
                            add=frozenset({("F0", ()), (f"R{j}", ("?o", "?r"))}), delete=frozenset({(f"H{k}", ("?o",))}),
                            n=5, sources={}))
objs = {o: "fixture" for o in "abcd"} | {"table": "table"}
s0 = frozenset({("F0", ())} | {("R0", (o, "table")) for o in "abcd"})
goal = frozenset({("F0", ()), ("R1", ("a", "table")), ("R2", ("b", "table")), ("R1", ("c", "table")), ("R2", ("d", "table"))})
print(json.dumps([str(a) for a in plan(s0, goal, ground(ops, objs))]))
"""


def test_plan_is_independent_of_string_hashing():
    """Equal-cost plans are broken the same way in every process (PYTHONHASHSEED varies)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    plans = set()
    for h in range(8):
        env = dict(os.environ, PYTHONHASHSEED=str(h), PYTHONPATH=str(root))
        out = subprocess.run(
            [sys.executable, "-c", _DET], env=env, capture_output=True, text=True, check=True
        )
        plans.add(out.stdout.strip())
    assert len(plans) == 1, plans
