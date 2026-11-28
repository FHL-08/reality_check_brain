"""Offline tests for Qwen3-VL input construction, compound-instruction binding and reply reconciliation."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from policy.kinematics_safety import (
    CAM_H,
    CAM_W,
    FIXTURE_NOMINAL_XY,
    FIXTURE_NOMINAL_YAW,
    seat_world_pos,
)
from policy.local_vlm import (
    LocalVLMReasoner,
    _clause_expectations,
    _extract_json_object,
    _split_instruction_clauses,
    render_goal_view,
)
from policy.perception import DetectedCandidate, GoalSeatEvidence, SceneAnalysis

FX, FY, FYAW = FIXTURE_NOMINAL_XY[0], FIXTURE_NOMINAL_XY[1], FIXTURE_NOMINAL_YAW


class _FakeProcessor:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list = []
        self.images: list = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.messages = messages
        return "prompt"

    def __call__(self, text, images, padding, return_tensors):
        self.images = images
        batch = {"input_ids": torch.zeros((1, 4), dtype=torch.long)}
        return SimpleNamespace(to=lambda _dev: batch)

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.reply]


class _FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.max_new_tokens = 0

    def generate(self, input_ids, max_new_tokens, do_sample):
        self.max_new_tokens = max_new_tokens
        return torch.zeros((1, 8), dtype=torch.long)


def _cand(mark, kind, aspect, height, size, x):
    return DetectedCandidate(
        mark_id=mark,
        pos_world=np.array([x, -0.25, 0.015]),
        bbox_right=(100 + 80 * mark, 200, 40, 20),
        area_px=800,
        aspect=aspect,
        is_tall=False,
        est_kind=kind,
        dist_to_fixture=0.2,
        est_size_m=size,
        est_height_m=height,
    )


def _analysis() -> SceneAnalysis:
    bolt = _cand(1, "bolt", 2.6, 0.018, 0.062, 0.62)
    nut = _cand(2, "nut_or_washer", 1.1, 0.022, 0.055, 0.72)
    seats = [
        GoalSeatEvidence("bore_m16", "hole_vertical", 2.0, 0.0, seat_world_pos(FX, FY, FYAW, "bore_m16")),
        GoalSeatEvidence("hex_m36", "hex_pocket", 2.0, 0.0, seat_world_pos(FX, FY, FYAW, "hex_m36")),
    ]
    return SceneAnalysis(fixture_pose=(FX, FY, FYAW), candidates=[bolt, nut], goal_seats=seats, blockers=[])


def _imgs(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {v: rng.integers(0, 255, (CAM_H, CAM_W, 3), dtype=np.uint8) for v in ("wrist", "left", "right")}


def _reasoner(reply: dict | str) -> LocalVLMReasoner:
    r = LocalVLMReasoner()
    r.processor = _FakeProcessor(reply if isinstance(reply, str) else json.dumps(reply))
    r.model = _FakeModel()
    r.is_neural_vlm = True
    return r


def test_split_compound_instructions() -> None:
    assert _split_instruction_clauses("Insert the bolt into the small hole, then seat the nut in the largest pocket.") == [
        "insert the bolt into the small hole",
        "seat the nut in the largest pocket",
    ]
    assert _split_instruction_clauses("Put the bolt in the small hole and the nut in the large pocket") == [
        "put the bolt in the small hole",
        "the nut in the large pocket",
    ]
    assert _split_instruction_clauses("Put the bolt and the nut in the tray") == ["put the bolt and the nut in the tray"]
    assert _split_instruction_clauses("Seat the nut in the hex pocket, but first insert the bolt into the hole") == [
        "insert the bolt into the hole",
        "seat the nut in the hex pocket",
    ]


def test_clause_expectations() -> None:
    assert _clause_expectations("seat the nut in the largest pocket") == {
        "kind": "nut", "target_type": "hex_pocket", "size": "large"}
    assert _clause_expectations("place the washer over the m30 hole") == {
        "kind": "washer", "target_type": "washer_on_bore", "size": "large"}
    assert _clause_expectations("slide the washer onto the standing bolt")["target_type"] == "washer_on_bolt"
    assert _clause_expectations("match the goal photo") == {}


def test_all_three_goal_views_are_sent_and_labelled() -> None:
    r = _reasoner({"steps": []})
    r._query_neural_vlm(_imgs(0), _imgs(1), _analysis(), "Make the scene match the goal images.")
    proc = r.processor
    assert len(proc.images) == 4
    user = proc.messages[-1]["content"]
    kinds = [c["type"] for c in user]
    assert kinds[:8] == ["text", "image"] * 4
    captions = [c["text"] for c in user if c["type"] == "text"]
    assert "CURRENT" in captions[0]
    assert all("GOAL" in c for c in captions[1:4])
    assert [v in c for v, c in zip(("right", "left", "wrist"), captions[1:4])] == [True, True, True]
    assert proc.messages[0]["role"] == "system"


def _changed_px(out: np.ndarray, goal: np.ndarray) -> tuple[int, int]:
    magenta = (out[:, :, 0] == 255) & (out[:, :, 1] == 0) & (out[:, :, 2] == 255)
    return int(magenta.sum()), int((np.abs(out.astype(int) - goal.astype(int)).sum(axis=2) > 0).sum())


def test_goal_view_marks_changes_and_seats() -> None:
    goal = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    goal[:] = (60, 200, 210)  # cyan fixture everywhere, so projected seat labels are accepted
    cur = goal.copy()
    goal[150:200, 250:300] = 230
    n_mag, n_all = _changed_px(np.asarray(render_goal_view(goal, "right", (FX, FY, FYAW), cur_img=cur)), goal)
    assert n_mag > 50
    assert n_all > n_mag + 50


def test_goal_view_skips_labels_off_fixture_and_large_changes() -> None:
    goal = np.full((CAM_H, CAM_W, 3), 90, dtype=np.uint8)
    cur = goal.copy()
    goal[40:340, 40:600] = 230  # arm-sized change: not a part
    n_mag, n_all = _changed_px(np.asarray(render_goal_view(goal, "right", (FX, FY, FYAW), cur_img=cur)), goal)
    assert n_mag == 0
    assert n_all == 0


def test_swapped_marks_in_compound_instruction_are_rebound() -> None:
    # VLM swaps the parts: says the nut is mark 1 (a long bolt) and the bolt is mark 2 (a compact hex).
    reply = {
        "steps": [
            {"clause": 1, "kind": "bolt", "part_mark": 2, "target_type": "bore", "goal_seat": "B16", "size": "small"},
            {"clause": 2, "kind": "nut", "part_mark": 1, "target_type": "hex_pocket", "goal_seat": "H36", "size": "large"},
        ]
    }
    r = _reasoner(reply)
    inst = "Insert the bolt into the small hole, then seat the nut in the largest pocket."
    plan = r.plan_episode(_imgs(0), _imgs(1), _analysis(), inst)
    got = [(p.mark_id, p.est_kind, p.seat_id) for p in plan]
    assert got == [(1, "bolt", "bore_m16"), (2, "nut", "hex_m36")]
    assert r.model.max_new_tokens >= 128 + 72 * 2


def test_target_type_follows_sub_instruction_not_neighbour() -> None:
    # VLM leaks clause 1's destination ("bore") into clause 2 (the nut).
    reply = {
        "steps": [
            {"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore", "size": "small"},
            {"clause": 2, "kind": "nut", "part_mark": 2, "target_type": "bore", "size": "small"},
        ]
    }
    r = _reasoner(reply)
    plan = r.plan_episode(_imgs(0), _imgs(1), _analysis(), "Insert the bolt into the small hole, then seat the nut in the largest pocket.")
    assert [(p.mark_id, p.seat_kind, p.seat_id) for p in plan] == [(1, "hole_vertical", "bore_m16"), (2, "hex_pocket", "hex_m36")]


def test_goal_seat_label_used_for_vague_instruction() -> None:
    a = _analysis()
    a.goal_seats = []  # geometric check missed everything; only the VLM read the goal images
    reply = {"steps": [{"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore", "goal_seat": "B30", "size": "any"}]}
    r = _reasoner(reply)
    plan = r.plan_episode(_imgs(0), _imgs(1), a, "Make the scene look like the goal images.")
    assert plan[0].seat_id == "bore_m30"


def test_truncated_reply_is_salvaged() -> None:
    text = '{"steps": [{"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore"}, {"clause": 2, "kind": "nut", "par'
    parsed = _extract_json_object(text)
    assert parsed == {"steps": [{"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore"}]}


def test_clause_expectations_ignore_source_and_multi_part_clauses() -> None:
    assert _clause_expectations("move the bolt from the small bore into the tray") == {"kind": "bolt", "target_type": "tray"}
    assert _clause_expectations("take the nut out of the hex pocket and put it in the tray")["target_type"] == "tray"
    assert "kind" not in _clause_expectations("put the bolt and the nut in the tray")


def test_after_that_keeps_forward_order() -> None:
    assert _split_instruction_clauses("Insert the bolt; after that, seat the nut in the pocket") == [
        "insert the bolt",
        "seat the nut in the pocket",
    ]
    assert _split_instruction_clauses("Seat the nut in the pocket after inserting the bolt into the hole") == [
        "inserting the bolt into the hole",
        "seat the nut in the pocket",
    ]


def test_mixed_tray_load_keeps_both_parts() -> None:
    reply = {
        "steps": [
            {"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "tray"},
            {"clause": 1, "kind": "nut", "part_mark": 2, "target_type": "tray"},
        ]
    }
    plan = _reasoner(reply).plan_episode(_imgs(0), _imgs(1), _analysis(), "Put the bolt and the nut in the tray.")
    assert [(p.mark_id, p.est_kind, p.seat_id) for p in plan] == [(1, "bolt", "tray"), (2, "nut", "tray")]


def test_goal_labels_survive_partial_cv_detection() -> None:
    a = _analysis()
    a.candidates[1] = _cand(2, "bolt", 2.4, 0.018, 0.05, 0.72)
    a.goal_seats = [GoalSeatEvidence("bore_m16", "hole_vertical", 2.0, 0.0, seat_world_pos(FX, FY, FYAW, "bore_m16"))]
    reply = {
        "steps": [
            {"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore", "goal_seat": "B30"},
            {"clause": 1, "kind": "bolt", "part_mark": 2, "target_type": "bore", "goal_seat": "B16"},
        ]
    }
    plan = _reasoner(reply).plan_episode(_imgs(0), _imgs(1), a, "Make the scene look like the goal images.")
    assert [(p.mark_id, p.seat_id) for p in plan] == [(1, "bore_m30"), (2, "bore_m16")]


def test_clause_expectations_source_first_and_referent_parts() -> None:
    assert _clause_expectations("from the tray, place the washer over the small bore") == {
        "kind": "washer", "target_type": "washer_on_bore", "size": "small"}
    assert _clause_expectations("place the washer next to the bolt over the small bore") == {
        "kind": "washer", "target_type": "washer_on_bore", "size": "small"}


def test_after_that_as_determiner_reverses() -> None:
    assert _split_instruction_clauses("Seat the nut in the pocket after that bolt goes in the hole") == [
        "that bolt goes in the hole",
        "seat the nut in the pocket",
    ]
    assert _split_instruction_clauses("Insert the bolt and after that seat the nut in the pocket") == [
        "insert the bolt",
        "seat the nut in the pocket",
    ]


def test_washer_label_not_blocked_by_bolt_reservation() -> None:
    a = _analysis()
    a.candidates[1] = _cand(2, "washer", 1.0, 0.004, 0.05, 0.72)
    b16 = seat_world_pos(FX, FY, FYAW, "bore_m16")
    a.goal_seats = [
        GoalSeatEvidence("bore_m16", "hole_vertical", 2.0, 0.0, b16),
        GoalSeatEvidence("bore_m16", "washer_on_hole", 2.0, 0.0, b16),
    ]
    reply = {
        "steps": [
            {"clause": 1, "kind": "washer", "part_mark": 2, "target_type": "washer_on_bore", "goal_seat": "B24"},
            {"clause": 1, "kind": "bolt", "part_mark": 1, "target_type": "bore", "goal_seat": "B16"},
        ]
    }
    plan = _reasoner(reply).plan_episode(_imgs(0), _imgs(1), a, "Make the scene look like the goal images.")
    assert {(p.mark_id, p.seat_id) for p in plan} == {(2, "bore_m16"), (1, "bore_m16")}


def test_clause_expectations_ignore_landmarks() -> None:
    assert _clause_expectations("move the bolt from the table beside the bore into the tray") == {
        "kind": "bolt", "target_type": "tray"}
    assert _clause_expectations("near the bolt, pick up the washer and put it in the tray") == {
        "kind": "washer", "target_type": "tray"}


def test_clause_expectations_landmark_edge_cases() -> None:
    assert _clause_expectations("start by placing the washer over the small bore") == {
        "kind": "washer", "target_type": "washer_on_bore", "size": "small"}
    assert _clause_expectations("place the washer over the nearest bore to the bolt") == {
        "kind": "washer", "target_type": "washer_on_bore"}
    assert _clause_expectations("move the washer near a bore into the tray") == {
        "kind": "washer", "target_type": "tray"}
