import math
from types import SimpleNamespace

import numpy as np
import pytest

from brain.symskill.goal_binding import (
    InstructionGoalRelation,
    InstructionSpec,
    bind_goal_instances,
    parse_goal_specification,
)
from brain.symskill.scene import Scene, SceneObject, TablePlane
from brain.types import PoseSE3


def _object(object_id, x, class_distribution, existence=1.0):
    T = np.eye(4)
    T[:3, 3] = [x, 0.0, 0.01]
    return SceneObject(object_id, max(class_distribution, key=class_distribution.get),
                       PoseSE3.from_matrix(T), np.eye(6), class_distribution,
                       {"family": "D6"}, (), existence)


def _scene(objects):
    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
    return Scene(tuple(objects), table, {}, {})


def test_goal_specification_uses_instruction_and_seat_not_part_names():
    spec = InstructionSpec(
        instruction="Seat the smaller nut in the hex pocket that matches its size.",
        goal_relations=(InstructionGoalRelation(seat="hex_m30"),),
    )
    goals = parse_goal_specification(spec)
    assert [g.target_class for g in goals] == ["nut_m30"]
    assert [g.seat for g in goals] == ["hex_m30"]
    # Raw task objects carrying inventory/part fields are rejected at the boundary.
    with pytest.raises(TypeError):
        parse_goal_specification(SimpleNamespace(instruction="Seat the nut.", goals=[]))


def test_goal_specification_accepts_size_before_shape_in_description():
    spec = InstructionSpec(
        instruction="Stand the bolt upright on its head in the tray.",
        description="Hidden-like variant: stand the M30x100 bolt on its head (shank up) inside the tray.",
        goal_relations=(InstructionGoalRelation(seat="tray", pose="standing"),),
    )
    goals = parse_goal_specification(spec)
    assert [g.target_class for g in goals] == ["bolt_m30x100"]
    assert [g.pose for g in goals] == ["standing"]


def test_goal_specification_uses_short_selector_between_bolt_lengths():
    spec = InstructionSpec(
        instruction="",
        description=("Tier D: the M16x50 bolt standing on its head in the tray, with the "
                     "M24x70 bolt as a decoy. The short bolt has a 24 mm head."),
        goal_relations=(InstructionGoalRelation(seat="tray", pose="standing"),),
    )
    assert [g.target_class for g in parse_goal_specification(spec)] == ["bolt_m16x50"]


def test_binding_prefers_maximum_posterior_and_keeps_uncertainty():
    scene = _scene([
        _object("perceived_a", 0.1, {"nut_m30": 0.90, "nut_m24": 0.10}, 0.9),
        _object("perceived_b", 0.2, {"nut_m30": 0.40, "nut_m24": 0.60}, 0.95),
    ])
    goals = parse_goal_specification(InstructionSpec(
        instruction="Seat the nut in its hex pocket.",
        goal_relations=(InstructionGoalRelation(seat="hex_m30"),),
    ))
    binding = bind_goal_instances(goals, scene)[0]
    assert binding.object_id == "perceived_a"
    assert binding.class_probability == pytest.approx(0.90)
    assert binding.existence == pytest.approx(0.9)
    assert binding.posterior == pytest.approx(0.81)
    assert binding.assignment_confidence == pytest.approx(0.81 / (0.81 + 0.38))
    assert len(binding.alternatives) == 2


def test_binding_expected_cost_breaks_only_posterior_ambiguity():
    scene = _scene([
        _object("near", 0.1, {"nut_m30": 0.60, "nut_m24": 0.40}, 1.0),
        _object("far", 0.6, {"nut_m30": 0.58, "nut_m24": 0.42}, 1.0),
    ])
    goals = parse_goal_specification(InstructionSpec(
        instruction="Seat the nut in its hex pocket.",
        goal_relations=(InstructionGoalRelation(seat="hex_m30"),),
    ))

    def cost(obj, _seat):
        return 1.0 if obj.id == "far" else 0.0

    binding = bind_goal_instances(goals, scene, cost_of=cost)[0]
    assert binding.object_id == "near"
    assert math.isfinite(binding.expected_cost)


def test_multiple_goals_cannot_bind_one_perceived_instance_twice():
    scene = _scene([
        _object("only_m24", 0.1, {"nut_m24": 0.95}, 1.0),
        _object("only_m36", 0.2, {"nut_m36": 0.95}, 1.0),
    ])
    spec = InstructionSpec(
        instruction="Seat each nut in its matching hex pocket.",
        goal_relations=(InstructionGoalRelation(seat="hex_m24"), InstructionGoalRelation(seat="hex_m36")),
    )
    bindings = bind_goal_instances(parse_goal_specification(spec), scene)
    assert [b.object_id for b in bindings] == ["only_m24", "only_m36"]
