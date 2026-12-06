"""Operator induction -> grounding -> dispatch contract (learn.induce_operators, skills.FRAME_ARGS).

Synthetic instances (lifted atoms only; no simulator): consensus preconditions, delete/add lists,
skill-frame parameters for places whose effect names no reference, and that every induced
operator grounds and exposes its skill frame's arguments to the executor."""

from types import SimpleNamespace

import numpy as np

from brain.symskill import learn as L
from brain.symskill.planner import ground
from brain.symskill.skills import FRAME_ARGS


def _inst(kind, before, after, cls):
    return L.Instance(
        kind, "ep", "sim", {}, cls, frozenset(before), frozenset(after), SimpleNamespace(), None
    )


def _instances():
    cls = {"?o": "fixture", "?r": "fixture", "?s": "table"}  # a part resting on a part on the table
    picks = []
    for k in range(
        5
    ):  # R9(?r, ?s) holds in every pick's before-state and is unchanged: a consensus precondition
        before = {("F0", ()), ("R1", ("?o", "?r")), ("R9", ("?r", "?s"))}
        if k == 0:
            before.add(("R7", ("?r", "?s")))  # a minority atom (1 of 5): not a precondition
        after = (before - {("F0", ()), ("R1", ("?o", "?r"))}) | {("H0", ("?o",))}
        picks.append(_inst("pick", before, after, cls))
    # a place whose after-state names no relation of the part (released onto an unclassified rest):
    # its only effect is the free hand, yet its skill still runs in the reference frame ?r
    places = [
        _inst("place", {("H0", ("?o",))}, {("F0", ())}, {"?o": "fixture", "?r": "table"}) for _ in range(3)
    ]
    return picks + places


def test_consensus_preconditions_and_effects():
    ops = {o.kind: o for o in L.induce_operators(_instances())}
    pick = ops["pick"]
    assert ("R9", ("?r", "?s")) in pick.pre, "a precondition held in every instance must be kept"
    assert ("R7", ("?r", "?s")) not in pick.pre, "a minority atom is not a precondition"
    assert pick.add == {("H0", ("?o",))} and pick.delete == {("F0", ()), ("R1", ("?o", "?r"))}


def test_every_operator_grounds_and_dispatches():
    ops = L.induce_operators(_instances())
    place = next(o for o in ops if o.kind == "place")
    assert set(FRAME_ARGS["place"]) <= set(place.params), "a place must bind its reference frame ?r"
    for op in ops:
        op.skill = SimpleNamespace(P=np.eye(3), A=[-np.eye(3)], B=[-np.eye(3)])  # certified stand-in
        op.gripper = {"close": 0.0} if op.kind == "pick" else {"release": 1.0}
    assert L.validate_operators(ops) == []
    acts = ground(ops, {"a": "fixture", "b": "fixture", "table": "table"})
    for kind in ("pick", "place"):
        act = next(a for a in acts if a.op.kind == kind)
        assert all(v in act.args for v in FRAME_ARGS[kind])


def test_validation_rejects_an_operator_without_its_frame():
    ops = L.induce_operators(_instances())
    place = next(o for o in ops if o.kind == "place")
    place.params = ("?o",)  # the pre-fix induction: parameters from atoms only
    place.skill, place.gripper = (
        SimpleNamespace(P=np.eye(3), A=[-np.eye(3)], B=[-np.eye(3)]),
        {"release": 1.0},
    )
    assert any("?r" in p for p in L.validate_operators([place]))


def test_pooling_ignores_incid_context_but_keeps_core_support():
    """Equivalent transitions pool across unrelated context, but a different manipulated-part
    support deletion is a different physical transition, not noise."""
    cls = {"?o": "fixture", "?r": "table"}
    insts = []
    for k in range(4):
        before = {("F0", ()), ("R1", ("?o", "?r"))}
        if k % 2:
            before.add(("R9", ("?r", "?r")))  # unchanged incidental context: never part of the key
        after = (before - {("F0", ()), ("R1", ("?o", "?r"))}) | {("H0", ("?o",))}
        insts.append(_inst("pick", before, after, cls))
    assert len([o for o in L.induce_operators(insts) if o.kind == "pick"]) == 1
    insts2 = []
    for rel in ("R1", "R2"):
        before = {("F0", ()), (rel, ("?o", "?r"))}
        after = {("H0", ("?o",))}
        insts2 += [_inst("pick", before, after, cls) for _ in range(3)]
    picks = [o for o in L.induce_operators(insts2) if o.kind == "pick"]
    assert len(picks) == 2
    assert all(any(a[0] in {"R1", "R2"} and a[1] == ("?o", "?r") for a in o.pre) for o in picks)
