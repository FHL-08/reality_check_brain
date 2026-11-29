from __future__ import annotations

import importlib.util
import json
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


def _analysis(kits: list[str], goal_seat_ids: list[str]) -> perception.SceneAnalysis:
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


def _step(
    *,
    mark: int = 1,
    kind: str = "nut",
    target: str = "hex_pocket",
    seat: str | None = "H36",
    size: str = "any",
    clause: int = 1,
    pose: str = "default",
) -> dict[str, Any]:
    return {
        "clause": clause,
        "kind": kind,
        "part_mark": mark,
        "target_type": target,
        "goal_seat": seat,
        "size": size,
        "goal_pose": pose,
    }


def _reply(steps: list[dict[str, Any]], sub_instructions: list[str] | None = None) -> str:
    return json.dumps(
        {
            "sub_instructions": sub_instructions or ["Move the selected part to its goal."],
            "steps": steps,
            "ignored_marks": [],
        }
    )


def _fake_generate(
    monkeypatch: Any,
    reasoner: local_vlm.LocalVLMReasoner,
    replies: list[str],
    *,
    verify: str = "0",
    repair_rounds: str = "2",
) -> list[dict[str, Any]]:
    reasoner.is_neural_vlm = True
    monkeypatch.setenv("RC_VLM_VERIFY", verify)
    monkeypatch.setenv("RC_VLM_REPAIR_ROUNDS", repair_rounds)
    monkeypatch.setattr(
        reasoner,
        "_build_vlm_messages",
        lambda cur_imgs, goal_imgs, analysis, instruction: (
            [
                {"role": "system", "content": [{"type": "text", "text": "test system prompt"}]},
                {"role": "user", "content": [{"type": "text", "text": f"Instruction: {instruction}"}]},
            ],
            [],
        ),
    )
    results: list[dict[str, Any]] = []
    generated = iter(replies)

    def generate(messages: list[dict[str, Any]], images: list[Any], max_new: int) -> str:
        del images
        results.append({"messages": list(messages), "max_new": max_new})
        return next(generated)

    monkeypatch.setattr(reasoner, "_generate", generate)
    return results


def test_vlm_prompt_asks_qwen_to_decompose_and_keeps_scene_evidence(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m36"], ["hex_m36"])
    image = local_vlm.Image.new("RGB", (8, 8))
    monkeypatch.setattr(local_vlm, "render_som_cur_right", lambda *args: image)
    monkeypatch.setattr(local_vlm, "render_goal_view", lambda *args: image)
    reasoner = local_vlm.LocalVLMReasoner()
    messages, images = reasoner._build_vlm_messages(
        {"right": np.zeros((360, 640, 3), dtype=np.uint8)},
        {"right": np.zeros((360, 640, 3), dtype=np.uint8)},
        analysis,
        "Fit the nut in its pocket.",
    )
    system = messages[0]["content"][0]["text"]
    user = "\n".join(part["text"] for part in messages[1]["content"] if part["type"] == "text")

    assert len(images) == 2
    assert "First rewrite the instruction as ordered single-action sub_instructions" in system
    assert '"sub_instructions": ["<ordered single-action sub-instruction>"]' in system
    assert "First rewrite the instruction as ordered single-action sub_instructions" in user
    assert "Image 1 - CURRENT scene" in user
    assert "Image 2 - GOAL scene" in user
    assert "[1] compact, nut or washer" in user
    assert "Geometric check found these seats filled in the goal: [H36]." in user
    assert "target_type: 'bore'" in system


def test_geometry_kind_conflict_is_repaired_from_problem_prompt(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m36"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    bad_reply = _reply([_step(kind="bolt", target="bore", seat="B30")])
    good_reply = _reply([_step(kind="nut", target="hex_pocket", seat="H36")])
    calls = _fake_generate(monkeypatch, reasoner, [bad_reply, good_reply], repair_rounds="1")

    steps = reasoner._query_neural_vlm({"right": None}, {"right": None}, analysis, "Move the nut.")

    assert steps is not None and steps[0]["kind"] == "nut"
    repair_text = calls[1]["messages"][-1]["content"][0]["text"]
    assert repair_text.startswith("Your plan has these problems:\n- ")
    assert "Step 1: mark [1] looks like a nut_or_washer (" in repair_text
    assert "but you called it a bolt." in repair_text


def test_validator_reports_marks_targets_labels_and_duplicate_seats() -> None:
    analysis = _analysis(["nut_m36"], [])
    steps = [
        _step(mark=9, kind="nut", target="hex_pocket", seat="H36"),
        _step(mark=9, kind="nut", target="hex_pocket", seat="H36"),
        _step(mark=1, kind="nut", target="bore", seat="H36"),
    ]

    problems = local_vlm._validate_vlm_steps(steps, analysis, 1)

    assert "Step 1: mark [9] does not exist (valid marks: 1)." in problems
    assert "Step 2: mark [9] is already used by step 1." in problems
    assert any("goal_seat 'H36' is already used by step 1" in problem for problem in problems)
    assert any("target_type 'bore' is incompatible with kind 'nut'" in problem for problem in problems)
    assert any("goal_seat 'H36' is incompatible with target_type 'bore'" in problem for problem in problems)

    stacked = _analysis(["washer_m33", "bolt_m24x70"], [])
    assert local_vlm._validate_vlm_steps(
        [
            _step(mark=1, kind="washer", target="washer_on_bore", seat="B24"),
            _step(mark=2, kind="bolt", target="bore", seat="B24"),
        ],
        stacked,
        1,
    ) == []


def test_validator_reports_missing_sub_instructions() -> None:
    analysis = _analysis(["nut_m36"], [])
    problems = local_vlm._validate_vlm_steps([_step(clause=1)], analysis, 3)

    assert "Sub-instruction 1 has no step." not in problems
    assert "Sub-instruction 2 has no step." in problems
    assert "Sub-instruction 3 has no step." in problems


def test_validator_rejects_standing_pose_for_non_bolt() -> None:
    analysis = _analysis(["washer_m33"], [])
    problems = local_vlm._validate_vlm_steps(
        [_step(kind="washer", target="washer_on_bore", seat="B24", pose="standing")],
        analysis,
        1,
    )

    assert "Step 1: only a bolt can be placed standing; use goal_pose 'default' for a washer." in problems


def test_tray_destinations_may_share_label_and_target() -> None:
    analysis = _analysis(["nut_m24", "nut_m30"], [])
    steps = [
        _step(mark=1, kind="nut", target="tray", seat="T"),
        _step(mark=2, kind="nut", target="tray", seat="T"),
    ]

    assert local_vlm._validate_vlm_steps(steps, analysis, 1) == []


def test_invalid_replies_exhaust_repairs_and_do_not_switch_to_composer(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m36"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    # Repeated identical problem signature stops cleanly via progress-monotone repair without falling back to legacy composer
    calls = _fake_generate(monkeypatch, reasoner, ["not json", "{}", "still not json"], repair_rounds="2")

    plan = reasoner.plan_episode(
        {"right": None},
        {"right": None},
        analysis,
        "Place the nut in the tray.",
    )

    assert len(calls) == 2
    assert plan == []
    assert reasoner.last_plan_source == "vlm"
    assert reasoner.last_vlm_had_problems is True


def test_partial_valid_vlm_reply_salvages_only_valid_steps(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m36"], ["hex_m36"])
    reasoner = local_vlm.LocalVLMReasoner()
    bad_reply = _reply([
        _step(mark=1, kind="nut", target="hex_pocket", seat="H36", size="large", clause=1),
        _step(mark=99, kind="bolt", target="bore", seat="B16", size="small", clause=2),
    ], sub_instructions=["Seat the nut.", "Insert missing bolt."])
    _fake_generate(monkeypatch, reasoner, [bad_reply, bad_reply])

    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, "Seat the nut and bolt.")

    assert reasoner.last_plan_source == "vlm"
    assert reasoner.last_vlm_had_problems is True
    assert [(p.mark_id, p.seat_id) for p in plan] == [(1, "hex_m36")]


def test_valid_verification_change_is_used(monkeypatch: Any) -> None:
    analysis = _analysis(["bolt_m30x100"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    calls = _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply([_step(kind="bolt", target="bore", seat="B30", size="large")]),
            _reply([_step(kind="bolt", target="tray", seat="T", size="any")]),
        ],
        verify="1",
        repair_rounds="0",
    )

    steps = reasoner._query_neural_vlm({"right": None}, {"right": None}, analysis, "Move the bolt.")

    assert steps is not None and steps[0]["target_type"] == "tray"
    verify_text = calls[1]["messages"][-1]["content"][0]["text"]
    assert "Here is your plan:" in verify_text
    assert "Step 1 (Move the selected part to its goal.): move mark [1] (bolt) to B30, pose default" in verify_text
    assert "nothing missing, nothing extra" in verify_text


def test_invalid_verification_keeps_preverification_plan(monkeypatch: Any) -> None:
    analysis = _analysis(["bolt_m30x100"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply([_step(kind="bolt", target="bore", seat="B30", size="large")]),
            _reply([_step(mark=9, kind="bolt", target="tray", seat="T")]),
        ],
        verify="1",
        repair_rounds="0",
    )

    steps = reasoner._query_neural_vlm({"right": None}, {"right": None}, analysis, "Move the bolt.")

    assert steps is not None
    assert steps[0]["target_type"] == "bore"
    assert steps[0]["part_mark"] == 1


def test_steps_follow_clause_order_before_and_after_verification(monkeypatch: Any) -> None:
    analysis = _analysis(["bolt_m30x100", "nut_m36"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    calls = _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply(
                [
                    _step(mark=1, kind="bolt", target="bore", seat="B30", size="large", clause=2),
                    _step(mark=2, kind="nut", target="hex_pocket", seat="H36", size="large", clause=1),
                ],
                ["Fit the nut.", "Slide the bolt."],
            ),
            _reply(
                [
                    _step(mark=1, kind="bolt", target="tray", seat="T", clause=2),
                    _step(mark=2, kind="nut", target="hex_pocket", seat="H36", size="large", clause=1),
                ],
                ["Fit the nut.", "Slide the bolt."],
            ),
        ],
        verify="1",
        repair_rounds="0",
    )

    steps = reasoner._query_neural_vlm({"right": None}, {"right": None}, analysis, "Move both parts.")

    assert steps is not None
    assert [(step["clause"], step["part_mark"], step["target_type"]) for step in steps] == [
        (1, 2, "hex_pocket"),
        (2, 1, "tray"),
    ]
    verify_text = calls[1]["messages"][-1]["content"][0]["text"]
    assert "Step 1 (Fit the nut.): move mark [2] (nut) to H36, pose default" in verify_text
    assert "Step 2 (Slide the bolt.): move mark [1] (bolt) to B30, pose default" in verify_text


def test_flat_disc_tray_plan_is_not_overridden_by_hole_word(monkeypatch: Any) -> None:
    analysis = _analysis(["washer_m33"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply(
                [_step(kind="washer", target="tray", seat="T")],
                ["Slide the flat disc with the hole in it into the tray."],
            )
        ],
    )

    plan = reasoner.plan_episode(
        {"right": None},
        {"right": None},
        analysis,
        "Slide the flat disc with the hole in it into the tray.",
    )

    assert len(plan) == 1
    assert plan[0].seat_id == "tray"
    assert plan[0].seat_kind == "tray"
    assert reasoner.last_plan_source == "vlm"


def test_compound_vlm_steps_and_order_are_not_overridden_by_text(monkeypatch: Any) -> None:
    instruction = "Begin by fitting the hex nut into its recess, and finish by sliding the long screw into its bore."
    analysis = _analysis(["bolt_m30x100", "nut_m36"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply(
                [
                    _step(mark=2, kind="nut", target="hex_pocket", seat="H36", size="large", clause=1),
                    _step(mark=1, kind="bolt", target="bore", seat="B30", size="large", clause=2),
                ],
                ["Fit the nut in H36.", "Slide the screw into B30."],
            )
        ],
    )

    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)
    vlm_replay._install_rc_sdk_stub()
    from policy import reality_check_policy

    ordered = reality_check_policy._order_plan_for_source(plan, instruction, reasoner.last_plan_source)

    assert [(placement.est_kind, placement.seat_id) for placement in ordered] == [
        ("nut", "hex_m36"),
        ("bolt", "bore_m30"),
    ]
    assert reasoner.last_plan_source == "vlm"


def test_vlm_does_not_add_placements_for_decoy_parts(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m24", "nut_m30", "nut_m36"], ["hex_m30"])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [_reply([_step(mark=2, kind="nut", target="hex_pocket", seat="H30", size="medium")])],
    )

    plan = reasoner.plan_episode(
        {"right": None},
        {"right": None},
        analysis,
        "Skip the biggest and smallest nuts; move the remaining nut to its pocket.",
    )

    assert len(plan) == 1
    assert plan[0].mark_id == 2
    assert plan[0].seat_id == "hex_m30"


def test_vlm_keeps_preferred_hex_when_cv_only_detects_bore(monkeypatch: Any) -> None:
    analysis = _analysis(["nut_m36"], ["bore_m30"])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [
            _reply(
                [_step(kind="nut", target="hex_pocket", seat="H36", size="large")],
                ["Fit the nut in H36."],
            )
        ],
    )

    plan = reasoner.plan_episode(
        {"right": None},
        {"right": None},
        analysis,
        "Fit the nut in the large hex pocket.",
    )

    assert len(plan) == 1
    assert plan[0].seat_id == "hex_m36"
    assert plan[0].seat_kind == "hex_pocket"


def test_sub_instruction_indices_outside_range_map_to_zero() -> None:
    reasoner = local_vlm.LocalVLMReasoner()
    analysis = _analysis(["nut_m36"], [])
    cleaned = reasoner._clean_vlm_steps(
        {
            "steps": [
                _step(clause=1),
                _step(clause=2),
                _step(clause=0),
            ]
        },
        analysis,
        1,
    )

    assert [step["clause"] for step in cleaned] == [1, 0, 0]


def test_standing_vlm_pose_survives_policy_pose_and_ordering(monkeypatch: Any) -> None:
    instruction = "Put the bolt in the tray."
    analysis = _analysis(["bolt_m30x100"], [])
    reasoner = local_vlm.LocalVLMReasoner()
    _fake_generate(
        monkeypatch,
        reasoner,
        [_reply([_step(kind="bolt", target="tray", seat="T", pose="standing")])],
    )
    plan = reasoner.plan_episode({"right": None}, {"right": None}, analysis, instruction)
    vlm_replay._install_rc_sdk_stub()
    from policy import reality_check_policy

    processed = reality_check_policy._apply_standing_pose_policy(plan, instruction, "vlm", [])
    ordered = reality_check_policy._order_plan_for_source(processed, instruction, "vlm")

    assert ordered[0].goal_pose == "standing"


def test_composer_standing_pose_policy_is_unchanged() -> None:
    vlm_replay._install_rc_sdk_stub()
    from policy import reality_check_policy

    placement = SimpleNamespace(seat_kind="tray", goal_pose="standing")
    result = reality_check_policy._apply_standing_pose_policy([placement], "Put the bolt in the tray.", "composer", [])

    assert result[0].goal_pose == "default"


def test_washer_on_bolt_detection_checks_whole_instruction() -> None:
    assert not local_vlm._wants_washer_on_bolt(
        "Slip the washer onto the standing bolt and seat the nut in its hex pocket."
    )
    assert local_vlm._wants_washer_on_bolt("Slip the washer onto the standing bolt.")


def test_vlm_source_order_only_moves_blockers_and_required_washer(monkeypatch: Any) -> None:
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
