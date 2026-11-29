"""Replay perfect VLM answers through the real local-VLM post-processing path."""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def _install_rc_sdk_stub() -> None:
    if "rc_sdk" in sys.modules:
        return
    sdk = types.ModuleType("rc_sdk")
    policy_module = types.ModuleType("rc_sdk.policy")

    class Policy:
        pass

    policy_module.Policy = Policy
    sdk.policy = policy_module
    sys.modules["rc_sdk"] = sdk
    sys.modules["rc_sdk.policy"] = policy_module


def _seat_to_target_type(kit: str, seat: str | None) -> str:
    kind = kit.split("_")[0]
    if seat is None:
        return "washer_on_bolt" if kind == "washer" else "table"
    if seat == "tray":
        return "tray"
    if seat.startswith("bore"):
        return "washer_on_bore" if kind == "washer" else "bore"
    return "hex_pocket"


def _size_for_seat(seat: str | None) -> str:
    return {
        "bore_m16": "small",
        "bore_m24": "medium",
        "bore_m30": "large",
        "hex_m24": "small",
        "hex_m30": "medium",
        "hex_m36": "large",
    }.get(seat or "", "any")


def run_perfect_vlm_replay(
    phrasings_path: str | Path,
    oracle: str = "full",
    modes: list[str] | None = None,
    max_layouts: int | None = None,
) -> dict[str, Any]:
    """Return per-mode accuracy and representative failed plans for a perfect-VLM replay."""
    if oracle not in {"full", "noseat"}:
        raise ValueError(f"unknown oracle mode: {oracle}")

    grounding_dir = Path(__file__).resolve().parent
    if str(grounding_dir) not in sys.path:
        sys.path.insert(0, str(grounding_dir))
    import grounding_check as grounding

    brain_root = grounding_dir.parents[1]
    kinematics, local_vlm, perception, reasoner = grounding.load_brain(brain_root)
    _install_rc_sdk_stub()
    from policy.reality_check_policy import _order_plan_for_source

    boxes = grounding.kit_boxes(grounding.PACK_MANIFEST)
    mode_names = modes or list(grounding.MODES)
    mode_settings = {name: grounding.MODES[name] for name in mode_names}
    layout_limit = grounding.MAX_LAYOUTS if max_layouts is None else max_layouts
    oracle_context: dict[str, Any] = {}

    def oracle_query(
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: Any,
        instruction: str,
    ) -> list[dict[str, Any]]:
        del cur_imgs, goal_imgs
        clauses = local_vlm._split_instruction_clauses(instruction)
        expectations = [local_vlm._clause_expectations(clause) for clause in clauses]
        name_by_mark = oracle_context["names"]
        kits = oracle_context["kits"]
        steps: list[dict[str, Any]] = []
        used_clauses: Counter[int] = Counter()
        for kit, seat in oracle_context["expected"]:
            mark = next(
                mark_id
                for mark_id, name in name_by_mark.items()
                if kits[name] == kit and mark_id not in {step["part_mark"] for step in steps}
            )
            kind = kit.split("_")[0]
            target_type = _seat_to_target_type(kit, seat)
            preferred_clause = 0
            for predicate in (
                lambda exp, expected_kind=kind, expected_target=target_type: (
                    exp.get("kind") == expected_kind and exp.get("target_type") == expected_target
                ),
                lambda exp, expected_target=target_type: exp.get("target_type") == expected_target,
                lambda exp, expected_kind=kind: exp.get("kind") == expected_kind,
                lambda exp: True,
            ):
                candidates = [i for i, exp in enumerate(expectations, 1) if predicate(exp)]
                if candidates:
                    preferred_clause = min(candidates, key=lambda i: (used_clauses[i], i))
                    break
            used_clauses[preferred_clause] += 1
            steps.append(
                {
                    "clause": preferred_clause,
                    "kind": kind,
                    "part_mark": mark,
                    "target_type": target_type,
                    "goal_seat": (
                        "NONE"
                        if oracle == "noseat"
                        else local_vlm.SEAT_SHORT.get(seat, "TABLE") if seat else "TABLE"
                    ),
                    "size": _size_for_seat(seat),
                    "goal_pose": "default",
                }
            )
        cleaned = reasoner._clean_vlm_steps(
            {"steps": steps, "ignored_marks": []},
            analysis,
            len(clauses),
        )
        return reasoner._reconcile_vlm_steps(cleaned, analysis, clauses, instruction.lower())

    reasoner._query_neural_vlm = oracle_query
    reasoner.is_neural_vlm = True
    data = json.loads(Path(phrasings_path).read_text())
    rows: list[dict[str, Any]] = []
    pose = (*kinematics.FIXTURE_NOMINAL_XY, kinematics.FIXTURE_NOMINAL_YAW)
    tray_xy = kinematics.seat_world_pos(*pose, "tray")[:2]

    for design in data["designs"]:
        scene = design["scene"]
        for phrasing in design["phrasings"]:
            current_scene = (
                {**scene, **scene["variants"][phrasing["variant"]]}
                if "variant" in phrasing
                else scene
            )
            kits, goals, _ = grounding.read_scene(
                current_scene,
                boxes,
                f"design {design['design']} {phrasing['id']}",
            )
            expected = [
                (item["part_kit"], item["seat"])
                for item in sorted(phrasing["expected"], key=lambda item: item.get("order", 0))
            ]
            goal_ids = [seat for seat in kinematics.ALL_SEAT_IDS if seat in {goal[1] for goal in goals}]
            on_part = next((name for name, seat, _ in goals if seat is None), None)
            layouts = [
                dict(zip(kits, slot_order))
                for slot_order in itertools.islice(
                    itertools.permutations(grounding.SLOTS, len(kits)),
                    layout_limit,
                )
            ]
            layouts = [
                layout
                for layout in layouts
                if grounding.when_holds(phrasing.get("when"), layout, kits, tray_xy)
            ]
            results: dict[str, dict[str, Any]] = {}

            for mode, (goal_cv, see_decoys) in mode_settings.items():
                visible = [
                    name
                    for name in kits
                    if see_decoys or name in {goal[0] for goal in goals}
                ]
                runs: list[tuple[bool, str, str]] = []
                for layout in layouts:
                    candidates = sorted(
                        (
                            grounding.candidate(
                                kinematics,
                                perception,
                                kits[name],
                                boxes[kits[name]],
                                layout[name],
                            )
                            for name in visible
                        ),
                        key=lambda candidate: (candidate.bbox_right[0], candidate.bbox_right[1]),
                    )
                    name_by_position = {tuple(layout[name]): name for name in visible}
                    names: dict[int, str] = {}
                    for mark, candidate in enumerate(candidates, 1):
                        candidate.mark_id = mark
                        names[mark] = name_by_position[
                            (candidate.pos_world[0], candidate.pos_world[1])
                        ]
                    seat_orders = (
                        (goal_ids, goal_ids[::-1])
                        if goal_cv and len(goal_ids) > 1
                        else (goal_ids,)
                    )
                    for seat_order in seat_orders:
                        goal_seats = (
                            [
                                perception.GoalSeatEvidence(
                                    seat,
                                    str(kinematics.FIXTURE_SEATS_LOCAL[seat]["kind"]),
                                    2.0,
                                    0.0,
                                    kinematics.seat_world_pos(*pose, seat),
                                )
                                for seat in seat_order
                            ]
                            if goal_cv
                            else []
                        )
                        if goal_cv and on_part:
                            goal_seats.append(
                                perception.GoalSeatEvidence(
                                    "table_target",
                                    "washer_on_bolt",
                                    0.9,
                                    0.0,
                                    np.array([*layout[on_part], 0.015]),
                                )
                            )
                        analysis = perception.SceneAnalysis(
                            pose,
                            [perception.DetectedCandidate(**vars(candidate)) for candidate in candidates],
                            goal_seats,
                            [],
                        )
                        oracle_context.update(names=names, kits=kits, expected=expected)
                        with contextlib.redirect_stdout(io.StringIO()):
                            plan = reasoner.plan_episode(
                                {"right": None},
                                {"right": None, "wrist": None},
                                analysis,
                                phrasing["text"],
                            )
                            plan = _order_plan_for_source(
                                plan,
                                phrasing["text"],
                                reasoner.last_plan_source,
                            )
                        actual = [
                            (
                                kits[names[placement.mark_id]],
                                None if placement.seat_id == "table_target" else placement.seat_id,
                            )
                            for placement in plan
                            if not placement.is_blocker_clear and placement.mark_id in names
                        ]
                        correct, why = grounding.judge(
                            actual,
                            expected,
                            bool(scene.get("ordered")),
                        )
                        shown_plan = "; ".join(
                            f"{kit}->{seat}" for kit, seat in actual
                        ) or "(none)"
                        runs.append((correct, why, shown_plan))

                right = sum(correct for correct, _, _ in runs)
                first_failure = next((run for run in runs if not run[0]), None)
                results[mode] = {
                    "right": right,
                    "runs": len(runs),
                    "verdict": (
                        "right"
                        if runs and right == len(runs)
                        else "wrong"
                        if right == 0
                        else "unstable"
                    ),
                    "plan": first_failure[2] if first_failure else (runs[0][2] if runs else ""),
                    "reason": first_failure[1] if first_failure else "",
                }

            rows.append(
                {
                    "id": phrasing["id"],
                    "design": design["design"],
                    "text": phrasing["text"],
                    "expected": expected,
                    "modes": results,
                }
            )

    return {
        "scores": {
            mode: sum(row["modes"][mode]["verdict"] == "right" for row in rows)
            for mode in mode_names
        },
        "rows": rows,
    }


def replay_scores(
    phrasings_path: str | Path,
    oracle: str = "full",
    modes: list[str] | None = None,
    max_layouts: int | None = None,
) -> dict[str, int]:
    """Return the perfect-VLM replay score by perception mode."""
    return run_perfect_vlm_replay(phrasings_path, oracle, modes, max_layouts)["scores"]
