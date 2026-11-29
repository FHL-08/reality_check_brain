from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from policy import kinematics_safety, local_vlm, perception

GROUNDING_DIR = Path(__file__).with_name("grounding")


def _load_grounding_module(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, GROUNDING_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


grounding = _load_grounding_module("grounding_check", "grounding_check.py")
vlm_replay = _load_grounding_module("vlm_replay", "vlm_replay.py")
KIT_BOXES = grounding.kit_boxes(grounding.PACK_MANIFEST)

REPLAY_MINIMUMS = {
    ("heldout60.json", "full"): {"ideal": 60, "decoys": 60, "text": 55},
    ("heldout60.json", "noseat"): {"ideal": 60, "decoys": 60, "text": 55},
    ("public_fixture.json", "full"): {"ideal": 29, "decoys": 29, "text": 29},
    ("public_fixture.json", "noseat"): {"ideal": 29, "decoys": 29, "text": 29},
}


def _analysis(
    kits: list[str],
    goal_seat_ids: list[str],
) -> perception.SceneAnalysis:
    pose = (
        *kinematics_safety.FIXTURE_NOMINAL_XY,
        kinematics_safety.FIXTURE_NOMINAL_YAW,
    )
    candidates = []
    for mark, kit in enumerate(kits, 1):
        candidate = grounding.candidate(
            kinematics_safety,
            perception,
            kit,
            KIT_BOXES[kit],
            (0.60 + 0.08 * (mark - 1), -0.20 - 0.03 * (mark - 1)),
        )
        candidate.mark_id = mark
        candidates.append(candidate)
    goal_seats = [
        perception.GoalSeatEvidence(
            seat_id,
            str(kinematics_safety.FIXTURE_SEATS_LOCAL[seat_id]["kind"]),
            2.0,
            0.0,
            kinematics_safety.seat_world_pos(*pose, seat_id),
        )
        for seat_id in goal_seat_ids
    ]
    return perception.SceneAnalysis(pose, candidates, goal_seats, [])


def _reconcile(
    analysis: perception.SceneAnalysis,
    instruction: str,
    steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    reasoner = local_vlm.LocalVLMReasoner()
    clauses = local_vlm._split_instruction_clauses(instruction)
    cleaned = reasoner._clean_vlm_steps({"steps": steps}, analysis, len(clauses))
    return reasoner._reconcile_vlm_steps(cleaned, analysis, clauses, instruction.lower())


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        (
            "begin by fitting the hex nut into its recess, and finish by sliding the long screw into its bore",
            False,
        ),
        (
            "the m33 washer goes in the tray before the m24 bolt goes in the 28 mm hole",
            False,
        ),
        ("slide the flat disc with the hole in it into the tray", False),
        ("put the nut in the large hex pocket", True),
        ("seat the two bigger nuts in the hex pockets that match their sizes", True),
        ("the washer goes over the m24 bolt's hole", True),
    ],
)
def test_clause_atomicity(clause: str, expected: bool) -> None:
    assert local_vlm._clause_is_atomic(clause) is expected


@pytest.mark.parametrize(
    ("clause", "target_type", "expected"),
    [
        ("put the shorter bolt into the medium bore", "bore", "medium"),
        ("one bolt belongs in the narrowest hole, and it is not the long one", "bore", "small"),
        ("the washer goes over the M24 bolt's hole", "bore", None),
        ("seat the two bigger nuts in the hex pockets that match their sizes", "hex_pocket", None),
        ("sliding the long screw into its bore", "bore", None),
    ],
)
def test_destination_size_only_uses_text_after_destination(
    clause: str,
    target_type: str,
    expected: str | None,
) -> None:
    assert local_vlm._dest_size(clause, target_type) == expected


def test_bore_fallback_does_not_use_excluded_part_size() -> None:
    instruction = "Keep the M30 bolt out of the fixture and seat the M16 bolt in its hole."
    analysis = _analysis(["bolt_m30x100", "bolt_m16x50"], [])
    reasoner = local_vlm.LocalVLMReasoner()

    seat_id, _, _ = reasoner._resolve_cv_seat_for_target_type(
        "bore",
        "small",
        analysis,
        set(),
        instruction.lower(),
    )

    assert seat_id == "bore_m16"


def test_unknown_bore_size_uses_m_number_from_vlm_clause() -> None:
    instruction = "Insert the M30 bolt into its hole."
    analysis = _analysis(["bolt_m30x100"], [])
    reasoner = local_vlm.LocalVLMReasoner()

    def query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        scene: perception.SceneAnalysis,
        text: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs, scene, text
        return [
            {
                "clause": 1,
                "kind": "bolt",
                "part_mark": 1,
                "target_type": "bore",
                "goal_seat": "NONE",
                "size": "any",
                "goal_pose": "default",
            }
        ]

    reasoner._query_neural_vlm = query
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)

    assert len(plan) == 1
    assert plan[0].seat_id == "bore_m30"


def test_washer_on_bolt_fallback_requires_one_standing_bolt() -> None:
    reasoner = local_vlm.LocalVLMReasoner()
    analysis = _analysis(["bolt_m30x100"], [])
    instruction = "Slip the washer over the standing bolt."

    seat_id, _, kind = reasoner._resolve_cv_seat_for_target_type(
        "washer_on_bolt",
        "any",
        analysis,
        set(),
        instruction.lower(),
    )
    assert (seat_id, kind) == ("tray", "tray")

    analysis.candidates[0].is_tall = True
    seat_id, _, kind = reasoner._resolve_cv_seat_for_target_type(
        "washer_on_bolt",
        "any",
        analysis,
        set(),
        instruction.lower(),
    )
    assert (seat_id, kind) == ("table_target", "washer_on_bolt")


def test_washer_on_bolt_detection_checks_whole_instruction() -> None:
    assert not local_vlm._wants_washer_on_bolt(
        "Slip the washer onto the standing bolt and seat the nut in its hex pocket."
    )
    assert local_vlm._wants_washer_on_bolt("Slip the washer onto the standing bolt.")


def test_landmark_screw_does_not_hide_tray_destination() -> None:
    assert local_vlm._clause_expectations("move the washer near a screw into tray t")["target_type"] == "tray"


def test_tray_destination_precedes_bolt_through_bore_cue() -> None:
    assert local_vlm._clause_expectations("move the bolt through the gap into the tray") == {
        "kind": "bolt",
        "target_type": "tray",
    }


def test_bolt_and_screw_through_object_clauses_are_bores() -> None:
    for clause in ("insert the bolt through the washer", "feed that screw down through the ring"):
        assert local_vlm._clause_expectations(clause) == {"kind": "bolt", "target_type": "bore"}

    assert local_vlm._clause_expectations("rest the flat ring over the smaller screw's bore") == {
        "target_type": "bore",
        "size": "small",
    }

    instruction = "Put the washer over the M24 hole, then insert the bolt through the washer."
    clauses = local_vlm._split_instruction_clauses(instruction)
    assert local_vlm._vlm_incomplete([{"clause": 1}], clauses)


def test_preposition_led_washer_kind_skips_possessive_screw_reference() -> None:
    assert local_vlm._clause_expectations("over the medium bore, place the washer") == {
        "kind": "washer",
        "target_type": "washer_on_bore",
        "size": "medium",
    }
    assert local_vlm._clause_expectations("hang the flat ring on the upright screw") == {}
    assert local_vlm._clause_expectations("rest the flat ring over the smaller screw's bore") == {
        "target_type": "bore",
        "size": "small",
    }


def test_reconcile_keeps_goal_image_seat_sizes_for_multiple_nuts() -> None:
    instruction = "Seat the two bigger nuts in the hex pockets that match their sizes."
    analysis = _analysis(["nut_m30", "nut_m36"], ["hex_m30", "hex_m36"])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 1,
                "kind": "nut",
                "part_mark": 1,
                "target_type": "hex_pocket",
                "goal_seat": "H30",
                "size": "any",
            },
            {
                "clause": 1,
                "kind": "nut",
                "part_mark": 2,
                "target_type": "hex_pocket",
                "goal_seat": "H36",
                "size": "any",
            },
        ],
    )

    assert [step["goal_seat"] for step in steps] == ["H30", "H36"]
    assert [step["size"] for step in steps] == ["medium", "large"]


def test_shared_clause_size_does_not_override_multiple_vlm_seats() -> None:
    instruction = "Place the two bolts into the medium bore and the large bore."
    analysis = _analysis(["bolt_m24x70", "bolt_m30x100"], ["bore_m24"])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 1,
                "kind": "bolt",
                "part_mark": 1,
                "target_type": "bore",
                "goal_seat": "B24",
                "size": "any",
            },
            {
                "clause": 1,
                "kind": "bolt",
                "part_mark": 2,
                "target_type": "bore",
                "goal_seat": "B30",
                "size": "any",
            },
        ],
    )

    assert [step["goal_seat"] for step in steps] == ["B24", "B30"]
    assert [step["size"] for step in steps] == ["medium", "large"]


def test_shared_single_destination_size_applies_to_washer_bolt_stack() -> None:
    instruction = "Stack the washer and the bolt in the medium bore."
    analysis = _analysis(["washer_m33", "bolt_m24x70"], [])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 1,
                "kind": "washer",
                "part_mark": 1,
                "target_type": "washer_on_bore",
                "goal_seat": "NONE",
                "size": "any",
            },
            {
                "clause": 1,
                "kind": "bolt",
                "part_mark": 2,
                "target_type": "bore",
                "goal_seat": "NONE",
                "size": "any",
            },
        ],
    )
    assert [step["size"] for step in steps] == ["medium", "medium"]

    reasoner = local_vlm.LocalVLMReasoner()

    def query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        scene: perception.SceneAnalysis,
        text: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs, scene, text
        return steps

    reasoner._query_neural_vlm = query
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)

    assert [placement.seat_id for placement in plan] == ["bore_m24", "bore_m24"]


def test_reconcile_preserves_distinct_compound_step_targets() -> None:
    instruction = (
        "Begin by fitting the hex nut into its recess, and finish by sliding the long screw into its bore."
    )
    analysis = _analysis(["nut_m36", "bolt_m30x100"], ["hex_m36", "bore_m30"])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 1,
                "kind": "nut",
                "part_mark": 1,
                "target_type": "hex_pocket",
                "goal_seat": "H36",
                "size": "any",
            },
            {
                "clause": 2,
                "kind": "bolt",
                "part_mark": 2,
                "target_type": "bore",
                "goal_seat": "B30",
                "size": "any",
            },
        ],
    )

    assert [(step["kind"], step["target_type"]) for step in steps] == [
        ("nut", "hex_pocket"),
        ("bolt", "bore"),
    ]
    assert [step["goal_seat"] for step in steps] == ["H36", "B30"]


def test_destination_size_keeps_b24_without_cv_completeness_duplication() -> None:
    instruction = "put the shorter bolt into the medium bore"
    bolt_kit = next(kit for kit in KIT_BOXES if kit.startswith("bolt_"))
    analysis = _analysis([bolt_kit], ["bore_m24"])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 1,
                "kind": "bolt",
                "part_mark": 1,
                "target_type": "bore",
                "goal_seat": "B24",
                "size": "small",
            }
        ],
    )
    reasoner = local_vlm.LocalVLMReasoner()

    def query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        scene: perception.SceneAnalysis,
        text: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs, scene, text
        return steps

    reasoner._query_neural_vlm = query
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)

    assert len(plan) == 1
    assert plan[0].seat_id == "bore_m24"
    assert reasoner.last_plan_source == "vlm"


def test_complete_vlm_answer_with_decoys_does_not_add_another_nut() -> None:
    instruction = "Skip the biggest nut and the smallest nut; the remaining one goes in its hex pocket."
    analysis = _analysis(["nut_m24", "nut_m30", "nut_m36"], ["hex_m30"])
    steps = _reconcile(
        analysis,
        instruction,
        [
            {
                "clause": 2,
                "kind": "nut",
                "part_mark": 2,
                "target_type": "hex_pocket",
                "goal_seat": "H30",
                "size": "any",
            }
        ],
    )
    reasoner = local_vlm.LocalVLMReasoner()

    def query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        scene: perception.SceneAnalysis,
        text: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs, scene, text
        return steps

    reasoner._query_neural_vlm = query
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)

    assert len(plan) == 1
    assert plan[0].mark_id == 2


def test_cv_recovered_vlm_placement_uses_instruction_order() -> None:
    instruction = "First put the nut in the hex pocket, then insert the bolt into its bore."
    analysis = _analysis(["bolt_m30x100", "nut_m36"], ["hex_m36"])
    reasoner = local_vlm.LocalVLMReasoner()

    def query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        scene: perception.SceneAnalysis,
        text: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs, scene, text
        return [
            {
                "clause": 2,
                "kind": "bolt",
                "part_mark": 1,
                "target_type": "bore",
                "goal_seat": "B30",
                "size": "large",
            }
        ]

    reasoner._query_neural_vlm = query
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)

    assert reasoner.last_plan_source == "vlm+cv"
    assert [placement.est_kind for placement in plan] == ["bolt", "nut"]

    vlm_replay._install_rc_sdk_stub()
    from policy import reality_check_policy

    ordered = reality_check_policy._order_plan_for_source(plan, instruction, reasoner.last_plan_source)
    assert [placement.est_kind for placement in ordered] == ["nut", "bolt"]


def test_truncated_compound_clause_is_incomplete() -> None:
    instruction = "put the m24 bolt and the nut in the tray"
    clauses = local_vlm._split_instruction_clauses(instruction)
    assert local_vlm._vlm_incomplete([{"clause": 1}], clauses)


def test_vlm_source_order_only_moves_blockers_and_required_washer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vlm_replay._install_rc_sdk_stub()
    from policy import reality_check_policy

    blocker = SimpleNamespace(is_blocker_clear=True, seat_kind="tray", seat_id="clear")
    bolt = SimpleNamespace(is_blocker_clear=False, seat_kind="hole_vertical", seat_id="bore_m24")
    nut = SimpleNamespace(is_blocker_clear=False, seat_kind="hex_pocket", seat_id="hex_m30")

    def unexpected_regex_order(plan: list[Any], instruction: str) -> list[Any]:
        del plan, instruction
        raise AssertionError("VLM ordering must not call regex ordering")

    monkeypatch.setattr(reality_check_policy, "_order_plan", unexpected_regex_order)
    ordered = reality_check_policy._order_plan_for_source(
        [bolt, nut, blocker],
        "first the nut in its pocket, then the bolt in its bore",
        "vlm",
    )

    assert ordered == [blocker, bolt, nut]


@pytest.mark.parametrize(
    ("dataset", "oracle"),
    [
        ("heldout60.json", "full"),
        ("heldout60.json", "noseat"),
        ("public_fixture.json", "full"),
        ("public_fixture.json", "noseat"),
    ],
)
def test_perfect_vlm_replay_regression(dataset: str, oracle: str) -> None:
    scores = vlm_replay.replay_scores(GROUNDING_DIR / dataset, oracle)

    for mode, expected in REPLAY_MINIMUMS[(dataset, oracle)].items():
        assert scores[mode] >= expected
