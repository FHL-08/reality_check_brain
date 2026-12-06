import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from brain.symskill.goal_binding import (
    GoalSpecification,
    InstructionSpec,
    bind_goal_instances,
    expand_quantified_goals,
    parse_goal_specification,
    parse_instruction_specification,
)
from brain.symskill.scene import Scene, SceneObject, TablePlane
from brain.types import PoseSE3

# Fixed seed for the 70/30 dev / held-out split across all distinct pack phrasings.
PHRASING_SPLIT_SEED = 20261204


def _object(object_id, x, class_distribution, existence=1.0, y=0.0, cov_scale=1e-5):
    T = np.eye(4)
    T[:3, 3] = [x, y, 0.01]
    return SceneObject(
        object_id,
        max(class_distribution, key=class_distribution.get),
        PoseSE3.from_matrix(T),
        np.eye(6) * cov_scale,
        class_distribution,
        {"family": "D6"},
        (),
        existence,
    )


def _fixture(x=0.594, y=0.009, yaw=-math.pi / 2.0):
    Tf = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    Tf[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    Tf[:3, 3] = [x, y, -0.187]
    return SceneObject(
        "fixture", "fixture", PoseSE3.from_matrix(Tf), np.eye(6) * 1e-6, {"fixture": 1.0}, {"family": "C1"}
    )


def _scene(objects, include_fixture=True):
    all_objs = ([_fixture()] if include_fixture else []) + list(objects)
    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.eye(4) * 1e-6)
    return Scene(tuple(all_objs), table, {}, {})


def test_instruction_boundary_accepts_only_natural_language():
    spec = InstructionSpec(instruction="Seat the smaller nut in the hex pocket that matches its size.")
    goals = parse_goal_specification(spec)
    assert len(goals) == 1
    assert goals[0].target_class is None
    assert goals[0].part_kind == "nut"
    assert goals[0].size_selector == "smallest"
    assert goals[0].seat == "matching_hex"
    # Raw task objects carrying inventory/goals/description fields are rejected at the boundary.
    with pytest.raises(TypeError):
        parse_goal_specification(SimpleNamespace(instruction="Seat the nut.", goals=[]))
    # InstructionSpec itself rejects goal_relations or description metadata.
    with pytest.raises(TypeError):
        InstructionSpec(instruction="Seat the nut.", description="M30 nut")


def test_smaller_nut_binds_probabilistically_from_class_posteriors():
    # hv_17 scenario: smaller nut (M30) vs decoy larger nut (M36), uncertain posteriors.
    scene = _scene(
        [
            _object("perceived_a", 0.50, {"nut_m30": 0.85, "nut_m36": 0.15}, 0.92),
            _object("perceived_b", 0.65, {"nut_m36": 0.90, "nut_m30": 0.10}, 0.95),
        ]
    )
    goals = parse_goal_specification(
        InstructionSpec(
            instruction="Seat the smaller nut in the hex pocket that matches its size.",
        )
    )
    binding = bind_goal_instances(goals, scene)[0]
    assert binding.object_id == "perceived_a"
    assert binding.target_class == "nut_m30"
    assert binding.seat == "hex_m30"
    assert binding.class_probability == pytest.approx(0.85)
    assert binding.existence == pytest.approx(0.92)
    assert 0.0 < binding.assignment_confidence < 1.0
    assert len(binding.alternatives) >= 2


def test_middle_nut_uses_exact_inclusion_exclusion_over_three_nuts():
    scene = _scene(
        [
            _object("perceived_s", 0.45, {"nut_m24": 0.90, "nut_m30": 0.10}, 0.95),
            _object("perceived_m", 0.55, {"nut_m30": 0.80, "nut_m24": 0.10, "nut_m36": 0.10}, 0.95),
            _object("perceived_l", 0.65, {"nut_m36": 0.92, "nut_m30": 0.08}, 0.95),
        ]
    )
    goals = parse_goal_specification(
        InstructionSpec(
            instruction="Drop the medium nut into the hex pocket made for it.",
        )
    )
    binding = bind_goal_instances(goals, scene)[0]
    assert binding.object_id == "perceived_m"
    assert binding.target_class == "nut_m30"
    assert binding.seat == "hex_m30"
    assert binding.assignment_confidence > 0.8


def test_short_bolt_standing_in_tray_selects_from_perceived_bolts():
    scene = _scene(
        [
            _object("perceived_short", 0.50, {"bolt_m16x50": 0.92, "bolt_m24x70": 0.08}, 0.96),
            _object("perceived_long", 0.70, {"bolt_m24x70": 0.94, "bolt_m16x50": 0.06}, 0.96),
        ]
    )
    goals = parse_goal_specification(
        InstructionSpec(
            instruction="Stand the shorter bolt upright on its head in the tray.",
        )
    )
    assert len(goals) == 1
    assert goals[0].seat == "tray"
    assert goals[0].pose == "standing"
    assert goals[0].size_selector == "smallest"
    binding = bind_goal_instances(goals, scene)[0]
    assert binding.object_id == "perceived_short"
    assert binding.target_class == "bolt_m16x50"
    assert binding.seat == "tray"


def test_spatial_selector_propagates_pose_uncertainty_for_tray_and_robot():
    # Fixture at (0.594, 0.009, yaw=-pi/2) -> tray at (0.594, 0.0825).
    scene = _scene(
        [
            _object("near_robot", 0.25, {"nut_m24": 0.95, "nut_m30": 0.05}, 0.98, y=-0.05),
            _object("near_tray", 0.58, {"nut_m30": 0.95, "nut_m24": 0.05}, 0.98, y=0.05),
        ]
    )
    g_tray = parse_goal_specification(
        InstructionSpec(
            instruction="Drop the nut closest to the tray into the hex pocket made for it.",
        )
    )
    b_tray = bind_goal_instances(g_tray, scene)[0]
    assert b_tray.object_id == "near_tray"
    assert b_tray.target_class == "nut_m30"
    assert b_tray.seat == "hex_m30"

    g_robot = parse_goal_specification(
        InstructionSpec(
            instruction="Seat the nut farther from the robot in the hex pocket that matches its size.",
        )
    )
    b_robot = bind_goal_instances(g_robot, scene)[0]
    assert b_robot.object_id == "near_tray"
    assert b_robot.seat == "hex_m30"


def test_ordering_words_set_ordered_and_preserve_clause_order():
    parsed = parse_instruction_specification(
        "First seat the larger nut in the hex pocket that matches its size, "
        "then put the smaller nut flat in its matching hex pocket."
    )
    assert parsed["ordered"] is True
    scene = _scene(
        [
            _object("p_small", 0.50, {"nut_m24": 0.95}, 0.99),
            _object("p_large", 0.65, {"nut_m36": 0.95}, 0.99),
        ]
    )
    bindings = bind_goal_instances(parsed["goals"], scene)
    assert [(b.object_id, b.target_class, b.seat) for b in bindings] == [
        ("p_large", "nut_m36", "hex_m36"),
        ("p_small", "nut_m24", "hex_m24"),
    ]
    # "shank first" is an insertion orientation, not multi-goal ordering.
    single = parse_instruction_specification(
        "Please lower the screw, shank first, into the socket made for it."
    )
    assert single["ordered"] is False


def test_binding_prefers_maximum_posterior_and_keeps_uncertainty():
    scene = _scene(
        [
            _object("perceived_a", 0.1, {"nut_m30": 0.90, "nut_m24": 0.10}, 0.9),
            _object("perceived_b", 0.2, {"nut_m30": 0.40, "nut_m24": 0.60}, 0.95),
        ]
    )
    goals = [GoalSpecification(target_class="nut_m30", seat="hex_m30")]
    binding = bind_goal_instances(goals, scene)[0]
    assert binding.object_id == "perceived_a"
    assert binding.class_probability == pytest.approx(0.90)
    assert binding.existence == pytest.approx(0.9)
    assert binding.posterior == pytest.approx(0.81)
    assert binding.assignment_confidence == pytest.approx(0.81 / (0.81 + 0.38))
    assert len(binding.alternatives) == 2


def test_binding_expected_cost_breaks_only_posterior_ambiguity():
    scene = _scene(
        [
            _object("near", 0.1, {"nut_m30": 0.60, "nut_m24": 0.40}, 1.0),
            _object("far", 0.6, {"nut_m30": 0.58, "nut_m24": 0.42}, 1.0),
        ]
    )
    goals = [GoalSpecification(target_class="nut_m30", seat="hex_m30")]

    def cost(obj, _seat):
        return 1.0 if obj.id == "far" else 0.0

    binding = bind_goal_instances(goals, scene, cost_of=cost)[0]
    assert binding.object_id == "near"
    assert math.isfinite(binding.expected_cost)


def test_multiple_goals_cannot_bind_one_perceived_instance_twice():
    scene = _scene(
        [
            _object("only_m24", 0.1, {"nut_m24": 0.95}, 1.0),
            _object("only_m36", 0.2, {"nut_m36": 0.95}, 1.0),
        ]
    )
    spec = InstructionSpec(instruction="Seat each nut in its matching hex pocket.")
    bindings = bind_goal_instances(parse_goal_specification(spec), scene)
    assert {b.object_id for b in bindings} == {"only_m24", "only_m36"}
    assert {b.seat for b in bindings} == {"hex_m24", "hex_m36"}


# ---------------------------------------------------------------------------
# 70/30 phrasing split across ALL task packs (goal metadata used ONLY as test labels)
# ---------------------------------------------------------------------------


def _load_pack_phrasing_split():
    repo_root = Path(__file__).resolve().parents[2]
    packs_root = repo_root / "out/symskill_evals/evals/tasks/packs"
    if not packs_root.is_dir():
        pytest.skip(f"task packs directory not present at {packs_root}")
    phrasing_records: dict[str, list[tuple]] = {}
    for path in sorted(packs_root.rglob("*.json")):
        doc = json.loads(path.read_text())
        if doc.get("kind", "tabletop") != "tabletop":
            continue
        variants = doc.get("variants") or [{}]
        for vi, var in enumerate(variants):
            merged = dict(doc, **var)
            pool = merged.get("instructions") or (
                [merged["instruction"]] if merged.get("instruction") else []
            )
            parts = tuple(
                (pt["id"], pt["part"], tuple(pt.get("spawn", {}).get("xy", (0.6, -0.3))))
                for pt in merged.get("parts", [])
            )
            part_cls = {pid: cls for pid, cls, _ in parts}
            goals = tuple(
                (
                    g.get("part"),
                    part_cls.get(g.get("part")),
                    g.get("seat") or "",
                    g.get("pose", ""),
                    g.get("on", ""),
                )
                for g in merged.get("goals", [])
            )
            ordered = bool(merged.get("ordered", False))
            for entry in pool:
                text = entry["text"].strip() if isinstance(entry, dict) else str(entry).strip()
                when = tuple(entry.get("when", ())) if isinstance(entry, dict) else ()
                phrasing_records.setdefault(text, []).append(
                    (str(path.relative_to(packs_root)), vi, ordered, goals, parts, when)
                )
    all_phrasings = sorted(phrasing_records.keys())
    rng = random.Random(PHRASING_SPLIT_SEED)
    shuffled = list(all_phrasings)
    rng.shuffle(shuffled)
    n_holdout = max(1, round(0.30 * len(shuffled)))
    holdout_set = set(shuffled[:n_holdout])
    dev_list = [t for t in all_phrasings if t not in holdout_set]
    holdout_list = [t for t in all_phrasings if t in holdout_set]
    return phrasing_records, dev_list, holdout_list


def _scene_for_label(parts, when):
    tray_xy = np.array([0.594, 0.0825])
    robot_xy = np.array([0.0, 0.0])
    pos_map = {pid: np.array(xy, dtype=float) for pid, _cls, xy in parts}
    for cond in when:
        bits = cond.split(":")
        if len(bits) == 3 and bits[0] == "nearest":
            target_pid, anchor = bits[1], bits[2]
            target_kind = next(cls.split("_")[0] for pid, cls, _ in parts if pid == target_pid)
            anchor_xy = tray_xy if anchor == "tray" else robot_xy
            same_kind = [pid for pid, cls, _ in parts if cls.split("_")[0] == target_kind]
            for k, pid in enumerate(same_kind):
                if pid == target_pid:
                    pos_map[pid] = anchor_xy + np.array([0.15, -0.05])
                else:
                    pos_map[pid] = anchor_xy + np.array([0.55 + 0.08 * k, -0.25])
    objs = [
        _object(pid, pos_map[pid][0], {cls: 1.0}, 0.99, y=pos_map[pid][1], cov_scale=1e-6)
        for pid, cls, _ in parts
    ]
    return _scene(objs, include_fixture=True)


def _score_phrasings(phrasing_records, phrasing_list):
    ok_phrasings = 0
    failures = []
    for text in phrasing_list:
        all_ok = True
        for path, _vi, ordered, goals, parts, when in phrasing_records[text]:
            scene = _scene_for_label(parts, when)
            try:
                parsed = parse_instruction_specification(text)
                g_specs = parse_goal_specification(InstructionSpec(instruction=text))
                bindings = bind_goal_instances(g_specs, scene)
                exp_specs = expand_quantified_goals(g_specs, scene)
                pred = [
                    (b.object_id, b.target_class, b.seat, s.pose)
                    for b, s in zip(bindings, exp_specs, strict=True)
                ]
                gold = [(pid, cls, seat, pose) for pid, cls, seat, pose, _on in goals]
                order_ok = (not ordered) or (parsed["ordered"] and pred == gold)
                set_ok = (pred == gold) if ordered else (sorted(pred) == sorted(gold))
                if not (order_ok and set_ok):
                    all_ok = False
                    failures.append((path, text, ordered, parsed["ordered"], gold, pred))
            except Exception as exc:
                all_ok = False
                failures.append((path, text, ordered, None, goals, f"ERR: {exc}"))
        if all_ok:
            ok_phrasings += 1
    return ok_phrasings, len(phrasing_list), failures


def test_dev_pack_phrasings_parse_and_bind():
    phrasing_records, dev_list, _holdout_list = _load_pack_phrasing_split()
    ok, total, failures = _score_phrasings(phrasing_records, dev_list)
    assert ok == total, f"dev phrasing accuracy {ok}/{total}; first failures: {failures[:5]}"


def test_heldout_pack_phrasings_parse_and_bind():
    """Evaluate once on the held-out 30% phrasings (seed PHRASING_SPLIT_SEED); goal metadata is test-only."""
    phrasing_records, _dev_list, holdout_list = _load_pack_phrasing_split()
    ok, total, failures = _score_phrasings(phrasing_records, holdout_list)
    accuracy = ok / total if total else 1.0
    assert accuracy >= 0.90, (
        f"held-out accuracy {ok}/{total} ({100 * accuracy:.1f}%); failures: {failures[:10]}"
    )


def test_occupied_seats_excludes_pinned_pocket_for_ambiguous_nut_and_rejects_duplicate():
    goals = [GoalSpecification(seat="matching_hex", part_kind="nut")]
    ambiguous = _object("p2", 0.4, {"nut_m36": 0.68, "nut_m30": 0.31}, 0.99)
    bindings_amb = bind_goal_instances(goals, _scene([ambiguous]), occupied_seats={"hex_m36"})
    assert len(bindings_amb) == 1
    assert bindings_amb[0].object_id == "p2"
    assert bindings_amb[0].target_class == "nut_m30"
    assert bindings_amb[0].seat == "hex_m30"

    pure_dup = _object("p_dup", 0.4, {"nut_m36": 1.0}, 0.99)
    bindings_dup = bind_goal_instances(goals, _scene([pure_dup]), occupied_seats={"hex_m36"})
    assert len(bindings_dup) == 1
    assert bindings_dup[0].object_id is None


def test_refresh_goal_binding_quantifier_all_respects_pinned_seat():
    from brain.symskill.hybrid import HybridSymbolicExecutor

    scene = _scene(
        [
            _object("p1", 0.3, {"nut_m36": 0.99}, 0.99),
            _object("p2", 0.4, {"nut_m36": 0.68, "nut_m30": 0.31}, 0.99),
        ]
    )
    ex = object.__new__(HybridSymbolicExecutor)
    ex.goal_specifications = tuple(
        parse_goal_specification(InstructionSpec("Seat each nut in its matching hex pocket."))
    )
    ex.bindings, ex.binding_history, ex.goal_seats, ex._bound_classes = [], [], {}, {}
    ex._seat_state = lambda oid, seat: oid == "p1" and seat == "hex_m36"
    ex._holding_state = lambda _oid: False
    ex.driver = SimpleNamespace(
        fixture_state=lambda _p: (np.array([0.594, 0.009]), -math.pi / 2.0),
        nut_posture=lambda _T: "edge",
        verified_seats={},
    )
    ex.sim = SimpleNamespace(scene=lambda: scene)

    ex._refresh_goal_binding()
    assert ex.goal_seats == {"p1": "hex_m36", "p2": "hex_m30"}
    ex._refresh_goal_binding()
    assert ex.goal_seats == {"p1": "hex_m36", "p2": "hex_m30"}
    assert ex._bound_classes["p2"] == "nut_m30"
