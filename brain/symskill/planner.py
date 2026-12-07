"""A* over invented operators with the FF delete-relaxation heuristic (SymSkill Sec. V-E).

States are sets of invented atoms (predicate name, object tuple). Operators come from the
co-invention library: parameters ?o/?r/?s are bound to scene objects whose class is compatible
with the classes the operator was demonstrated on (same measured symmetry family for parts; the
exact class for the fixture and the table). No operator or predicate is named here.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from brain.symskill.scene import TABLE, class_model

FIXED_CLASSES = ("fixture", TABLE)


@dataclass
class Operator:
    name: str
    kind: str  # "pick" | "place"
    params: tuple  # parameter variables, e.g. ("?o", "?r", "?s")
    param_classes: dict  # variable -> frozenset of mesh classes (or {"table"})
    pre: frozenset  # atoms over variables: (predicate_name, (vars...))
    add: frozenset
    delete: frozenset
    n: int = 1
    sources: dict = field(default_factory=dict)
    skill: object = None
    retreat: object = None
    gripper: dict = field(default_factory=dict)
    approach: object = None
    key: tuple = ()


@dataclass(frozen=True)
class GroundedAction:
    op: object  # invention.Operator
    binding: tuple  # ((var, object), ...)
    pre: frozenset
    add: frozenset
    delete: frozenset

    @property
    def args(self) -> dict:
        return dict(self.binding)

    def __str__(self):
        return f"{self.op.name}({', '.join(f'{v}={o}' for v, o in self.binding)})"


def _compatible(obj_class: str, demo_classes: frozenset) -> bool:
    if obj_class in demo_classes:
        return True
    if obj_class in FIXED_CLASSES or any(c in FIXED_CLASSES for c in demo_classes):
        return False
    try:
        fam = class_model(obj_class).family
        return any(class_model(c).family == fam for c in demo_classes)
    except FileNotFoundError:
        return False  # hand-owned schema types (seats) are exact-match only


def _subst(atoms, b: dict) -> frozenset:
    return frozenset((n, tuple(b.get(v, v) for v in args)) for n, args in atoms)


def ground(operators, objects: dict) -> list[GroundedAction]:
    """objects: {name: mesh class} (include "table": "table")."""
    out = []
    for op in operators:
        doms = []
        for v in op.params:
            doms.append([o for o, c in objects.items() if _compatible(c, op.param_classes[v])])
        for combo in itertools.product(*doms):
            if len(set(combo)) < len(combo):
                continue
            b = dict(zip(op.params, combo, strict=False))
            out.append(
                GroundedAction(
                    op, tuple(sorted(b.items())), _subst(op.pre, b), _subst(op.add, b), _subst(op.delete, b)
                )
            )
    return out


def _ff_delete_relaxation_heuristic_bits(
    state_mask: int,
    goal_mask: int,
    act_pre: list[int],
    act_add: list[int],
    act_cost: list[float],
    goal_bits: list[int],
    act_pre_bits: list[list[int]],
) -> float:
    """Bitmask Fast-Forward (Hoffmann & Nebel) delete-relaxation heuristic h_FF(s).

    Uses Python arbitrary-precision int bitmasks so RPG layer expansion and backward
    relaxed-plan extraction execute in microseconds (< 2 ms total for 8-step plans!).
    """
    if (state_mask & goal_mask) == goal_mask:
        return 0.0

    facts = state_mask
    # Map bit -> (layer_idx, achieving_action_idx) for newly achieved facts
    achiever_layer: dict[int, int] = {}
    achiever_act: dict[int, int] = {}
    layer_idx = 0
    n_acts = len(act_pre)

    while (facts & goal_mask) != goal_mask:
        layer_idx += 1
        added_mask = 0
        for i in range(n_acts):
            if (facts & act_pre[i]) == act_pre[i]:
                fresh = act_add[i] & ~facts & ~added_mask
                if fresh:
                    added_mask |= fresh
                    # Record achieving action for each newly set bit
                    m = fresh
                    while m:
                        lsb = m & -m
                        achiever_layer[lsb] = layer_idx
                        achiever_act[lsb] = i
                        m ^= lsb
        if added_mask == 0:
            return float("inf")
        facts |= added_mask

    # Backward relaxed plan extraction from goal bits
    goals_by_layer: dict[int, list[int]] = {}
    for b in goal_bits:
        if not (state_mask & b):
            lvl = achiever_layer[b]
            goals_by_layer.setdefault(lvl, []).append(b)

    used_acts: set[int] = set()
    marked_mask = state_mask
    total_cost = 0.0

    for lvl in range(layer_idx, 0, -1):
        pending = goals_by_layer.get(lvl)
        if not pending:
            continue
        for g_bit in pending:
            if marked_mask & g_bit:
                continue
            a_idx = achiever_act.get(g_bit)
            if a_idx is None:
                continue
            if a_idx not in used_acts:
                used_acts.add(a_idx)
                total_cost += act_cost[a_idx]
                for p_bit in act_pre_bits[a_idx]:
                    if not (marked_mask & p_bit):
                        p_lvl = achiever_layer.get(p_bit, 0)
                        if p_lvl > 0:
                            goals_by_layer.setdefault(p_lvl, []).append(p_bit)
                marked_mask |= act_add[a_idx]

    return total_cost


def plan(
    state: frozenset,
    goal: frozenset,
    actions: list[GroundedAction],
    max_expansions: int = 20000,
    cost_of=None,
):
    """Cheapest action sequence from state to a superset of goal, or None. `cost_of(action)` is
    measured negative-log reliability when the executor supplies it; absent evidence is uniform."""
    atoms = set(state) | set(goal)
    for a in actions:
        atoms |= a.pre | a.add | a.delete
    bit = {x: 1 << i for i, x in enumerate(sorted(atoms, key=repr))}
    mask = lambda s: sum(bit[x] for x in s)
    pre = [mask(a.pre) for a in actions]
    add = [mask(a.add) for a in actions]
    dele = [mask(a.delete) for a in actions]
    cost = [float(cost_of(a)) if cost_of is not None else 1.0 for a in actions]
    g_mask = mask(goal)
    # sorted: relaxed-plan extraction must not depend on set iteration order (string hashing differs
    # per process), or equal-cost plans are broken differently run to run
    g_bits = sorted(bit[x] for x in goal)
    pre_bits = [sorted(bit[x] for x in a.pre) for a in actions]
    s0 = mask(state)
    h0 = _ff_delete_relaxation_heuristic_bits(s0, g_mask, pre, add, cost, g_bits, pre_bits)
    if h0 == float("inf"):
        return None
    frontier = [(h0, 0, next(_tie), s0)]
    parent = {s0: None}
    g_cost = {s0: 0}
    exp = 0
    while frontier and exp < max_expansions:
        _f, g, _t, s = heapq.heappop(frontier)
        if (s & g_mask) == g_mask:
            out = []
            while parent[s] is not None:
                s, i = parent[s]
                out.append(actions[i])
            return out[::-1]
        exp += 1
        for i in range(len(actions)):
            if (s & pre[i]) != pre[i]:
                continue
            s2 = (s & ~dele[i]) | add[i]
            ac = cost[i]
            if s2 in g_cost and g_cost[s2] <= g + ac:
                continue
            h = _ff_delete_relaxation_heuristic_bits(s2, g_mask, pre, add, cost, g_bits, pre_bits)
            if h == float("inf"):
                continue
            g_cost[s2] = g + ac
            parent[s2] = (s, i)
            heapq.heappush(frontier, (g + ac + h, g + ac, next(_tie), s2))
    return None


_tie = itertools.count()
