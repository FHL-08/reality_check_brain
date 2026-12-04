"""Instruction-specification parsing and perceived-instance binding.

The runtime goal specification contains classes, fixture/pocket references, order and goal
relations. It never contains simulator instance identities. Binding is therefore a posterior
inference problem over perceived instances; ambiguity and alternatives remain explicit.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

from brain.perception.part_catalog import PART_CLASSES, part_kind

# A factor-of-two posterior difference is weak evidence. Within that ambiguity band the planner's
# expected cost is allowed to choose; outside it the maximum posterior binding wins.
AMBIGUITY_LOG_ODDS = math.log(2.0)


@dataclass(frozen=True)
class InstructionGoalRelation:
    """Public instruction semantics only: seat type and target posture, never pose coordinates or part IDs."""
    seat: str
    pose: str = ""


@dataclass(frozen=True)
class InstructionSpec:
    """Stripped public instruction boundary carrying only natural-language text, seat/posture semantics, and order."""
    instruction: str = ""
    description: str = ""
    goal_relations: tuple[InstructionGoalRelation, ...] = ()
    ordered: bool = False


@dataclass(frozen=True)
class GoalSpecification:
    target_class: str
    seat: str
    pose: str = ""
    order: int = 0
    instruction_evidence: tuple = ()


@dataclass(frozen=True)
class CandidateEvidence:
    object_id: str
    posterior: float
    class_probability: float
    existence: float
    expected_cost: float


@dataclass(frozen=True)
class GoalBinding:
    goal_index: int
    target_class: str
    seat: str
    object_id: str | None
    posterior: float
    class_probability: float
    existence: float
    assignment_confidence: float
    expected_cost: float
    alternatives: tuple[CandidateEvidence, ...]


def parse_instruction_specification(text: str) -> dict:
    """Extract public shape/size evidence from the instruction sentence."""
    lower = text.lower()
    shapes = tuple(shape for shape in ("bolt", "nut", "washer") if shape in lower)
    explicit = []
    matches = [(m.start(), m.groups()) for m in re.finditer(
        r"\b(bolt|nut|washer)[^.\n,;]{0,24}?\bm(\d+)(?:x(\d+))?\b", lower)]
    matches += [(m.start(), (m.group(3), m.group(1), m.group(2))) for m in re.finditer(
        r"\bm(\d+)(?:x(\d+))?\s+(bolt|nut|washer)\b", lower)]
    for _start, (shape, size, length) in sorted(matches):
        prefix = {"bolt": "bolt_m", "nut": "nut_m", "washer": "washer_m"}[shape]
        cls = prefix + size + (("x" + length) if shape == "bolt" and length else "")
        if cls in PART_CLASSES:
            explicit.append(cls)
        elif shape != "bolt" and prefix + size in PART_CLASSES:
            explicit.append(prefix + size)
    selectors = tuple(word for word in (
        "smallest", "smaller", "small", "largest", "larger", "bigger", "big", "short", "shorter",
        "long", "longer", "mid-sized",
        "medium", "middle", "nearest", "nearer", "closest", "farthest", "farther")
        if word in lower)
    return {"shapes": shapes, "explicit_classes": tuple(dict.fromkeys(explicit)), "selectors": selectors}


def _hex_nut_class(seat: str) -> str | None:
    if not seat.startswith("hex_m"):
        return None
    cls = "nut_" + seat.removeprefix("hex_")
    return cls if cls in PART_CLASSES and part_kind(cls) == "nut" else None


def parse_goal_specification(spec: InstructionSpec) -> list[GoalSpecification]:
    """Parse public instruction semantics without reading task inventory, part IDs, or seat poses.

    `spec` carries only the natural-language instruction/description and the public `(seat, pose)`
    semantic relations (and order). All 3D seat poses come strictly from the perceived fixture pose
    plus static CAD geometry, never from the task specification.
    """
    if not isinstance(spec, InstructionSpec):
        raise TypeError("parse_goal_specification requires an InstructionSpec boundary object")
    texts = [str(spec.instruction or ""), str(spec.description or "")]
    text = "\n".join(x for x in dict.fromkeys(texts) if x)
    evidence = parse_instruction_specification(text)
    out = []
    for order, rel in enumerate(spec.goal_relations):
        seat = str(rel.seat)
        pose = str(rel.pose)
        target = _hex_nut_class(seat)
        if target is None and seat == "tray" and pose == "standing":
            bolts = [cls for cls in evidence["explicit_classes"] if part_kind(cls) == "bolt"]
            if len(bolts) == 1:
                target = bolts[0]
            elif bolts and any(word in evidence["selectors"] for word in ("short", "shorter", "long", "longer")):
                lengths = {cls: int(cls.rsplit("x", 1)[1]) for cls in bolts if "x" in cls}
                if len(lengths) == len(bolts):
                    short = any(word in evidence["selectors"] for word in ("short", "shorter"))
                    edge = min(lengths.values()) if short else max(lengths.values())
                    matches = [cls for cls in bolts if lengths[cls] == edge]
                    target = matches[0] if len(matches) == 1 else None
        if target is None:
            raise ValueError(f"instruction binding does not yet support goal seat {seat!r}")
        required_kind = part_kind(target)
        if evidence["shapes"] and required_kind not in evidence["shapes"]:
            raise ValueError(f"instruction {text!r} does not describe the {required_kind} required by {seat}")
        if evidence["explicit_classes"] and target not in evidence["explicit_classes"]:
            raise ValueError(f"instruction class evidence {evidence['explicit_classes']} contradicts {target}")
        out.append(GoalSpecification(target, seat, pose, order, evidence["selectors"]))
    return out


def _candidate_posterior(obj, target_class: str) -> tuple[float, float, float]:
    distribution = dict(getattr(obj, "class_distribution", {}) or {})
    total = float(sum(max(float(v), 0.0) for v in distribution.values()))
    class_probability = float(distribution.get(target_class, 0.0)) / max(total, 1e-12)
    existence = float(getattr(obj, "existence_probability", 1.0))
    return existence * class_probability, class_probability, existence


def bind_goal_instances(goal_specifications, scene, cost_of=None) -> list[GoalBinding]:
    """Bind each public goal class to perceived instances without using truth identities.

    Posterior is existence multiplied by target-class probability. Assignment is injective because
    one physical instance cannot satisfy two simultaneous goals. Maximum posterior is primary;
    assignments inside the weak-evidence ambiguity band are ordered by expected manipulation cost.
    Every returned binding keeps its alternatives and uncertainty.
    """
    goals = list(goal_specifications)
    objects = [o for o in scene.objects if o.id != "fixture"]
    per_goal = []
    for index, goal in enumerate(goals):
        candidates = []
        for obj in objects:
            posterior, class_probability, existence = _candidate_posterior(obj, goal.target_class)
            if posterior <= 0.0:
                continue
            expected_cost = float(cost_of(obj, goal.seat)) if cost_of is not None else 0.0
            candidates.append(CandidateEvidence(obj.id, posterior, class_probability, existence, expected_cost))
        candidates.sort(key=lambda c: (-c.posterior, c.expected_cost, c.object_id))
        per_goal.append(candidates)

    assignments = []
    for combo in itertools.product(*per_goal):
        ids = [c.object_id for c in combo]
        if len(set(ids)) != len(ids):
            continue
        log_posterior = sum(math.log(max(c.posterior, 1e-300)) for c in combo)
        expected_cost = sum(c.expected_cost for c in combo)
        assignments.append((log_posterior, expected_cost, combo))
    if assignments:
        best_log = max(a[0] for a in assignments)
        ambiguous = [a for a in assignments if best_log - a[0] <= AMBIGUITY_LOG_ODDS]
        min_cost = min(a[1] for a in ambiguous)
        cheapest = [a for a in ambiguous if abs(a[1] - min_cost) <= 1e-12]
        chosen = max(cheapest, key=lambda a: a[0])[2]
    else:
        chosen = tuple(candidates[0] if candidates else None for candidates in per_goal)

    out = []
    for index, (goal, candidates) in enumerate(zip(goals, per_goal, strict=True)):
        selected = chosen[index] if index < len(chosen) else None
        mass = sum(c.posterior for c in candidates)
        if selected is None:
            out.append(GoalBinding(index, goal.target_class, goal.seat, None, 0.0, 0.0, 0.0,
                                   0.0, 0.0, tuple(candidates)))
            continue
        confidence = selected.posterior / mass if mass > 0.0 else 0.0
        out.append(GoalBinding(index, goal.target_class, goal.seat, selected.object_id,
                               selected.posterior, selected.class_probability, selected.existence,
                               confidence, selected.expected_cost, tuple(candidates)))
    return out
