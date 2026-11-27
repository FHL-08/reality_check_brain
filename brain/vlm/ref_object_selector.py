"""Open-source VLM replacement for SymSkill's offline Gemini-2.5-Pro reference-object (``o_ref``) selector.

Implements SymSkill Sec. V-A / Fig. 3 using our multi-backend open-source VLM interface:
1. Evenly samples 4 keyframes from a motion segment ``S^{mot}_{o_int}``.
2. Overlays Set-of-Mark (SoM) numbered bounding boxes onto each keyframe (marking stationary candidate
   objects ``[1]..[K]`` and highlighting the moved/held object ``o_int``) and builds a chronological
   2x2 annotated montage labeled ``t=1 .. t=4``.
3. Queries the open-source VLM (e.g., Qwen3-VL-4B-Instruct / Qwen3-VL-2B-Instruct / Ollama / Modal)
   with a strict JSON schema enum constrained ONLY to valid stationary candidate IDs (zero hallucination),
   plus automatic 1-shot self-repair if validation fails.
4. When running with ``backend="local_parser"`` (non-neural fallback), selects ``o_ref`` via
   transparent kinematic endpoint-proximity / approach-direction scoring and explicitly flags
   ``telemetry.is_neural_vlm = False``.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from brain.types import DetectedObject, SceneBelief
from brain.vlm.goal_grounder import render_som_overlay
from brain.vlm.vlm_backend import (
    ImageInput,
    VLMBackend,
    VLMTelemetry,
    create_vlm_backend,
    ensure_pil_image,
)
from sim.config import DEFAULT_SCENE_CFG, CameraSpec

logger = logging.getLogger(__name__)


@dataclass
class RefObjectSelection:
    """Result of offline reference-object (``o_ref``) selection for a SymSkill motion segment."""

    ref_object_id: str
    moved_object_id: str
    confidence: float
    reasoning: str
    candidate_ids: list[str]
    telemetry: VLMTelemetry
    montage_rgb: np.ndarray | None = None
    validation_errors: list[str] | None = None


def sample_four_keyframes(frames: Sequence[ImageInput]) -> list[ImageInput]:
    """Select 4 evenly spaced keyframes from a motion segment (matching SymSkill Fig. 3)."""
    if not frames:
        return []
    n = len(frames)
    if n <= 4:
        # Pad by repeating the final frame so downstream montage always has 4 panels
        padded = list(frames)
        while len(padded) < 4:
            padded.append(frames[-1])
        return padded
    indices = np.linspace(0, n - 1, num=4, dtype=int).tolist()
    return [frames[i] for i in indices]


def build_keyframe_montage(
    keyframes: Sequence[ImageInput],
    objects_per_frame: Sequence[Sequence[DetectedObject]] | Sequence[DetectedObject],
    moved_object_id: str,
    *,
    camera_spec: CameraSpec | None = None,
    panel_size: tuple[int, int] = (384, 288),
) -> tuple[np.ndarray, dict[int, str], str]:
    """Render a 2x2 chronological Set-of-Mark montage across 4 motion-segment keyframes."""
    sampled = sample_four_keyframes(keyframes)
    if not sampled:
        raise ValueError("build_keyframe_montage requires at least 1 keyframe.")

    # Normalize objects_per_frame to a list of 4 object lists
    if objects_per_frame and isinstance(objects_per_frame[0], DetectedObject):
        per_frame_objs: list[Sequence[DetectedObject]] = [objects_per_frame] * 4  # type: ignore[list-item]
    else:
        seq = list(objects_per_frame)  # type: ignore[arg-type]
        if len(seq) == 4:
            per_frame_objs = seq
        elif len(seq) > 4:
            idxs = np.linspace(0, len(seq) - 1, num=4, dtype=int).tolist()
            per_frame_objs = [seq[i] for i in idxs]
        else:
            per_frame_objs = list(seq) + [seq[-1]] * (4 - len(seq)) if seq else [[] for _ in range(4)]

    pw, ph = panel_size
    panels: list[np.ndarray] = []
    som_id_to_obj_id: dict[int, str] = {}
    legend_text = ""

    for k, (frame, objs) in enumerate(zip(sampled, per_frame_objs), start=1):
        som = render_som_overlay(
            frame,
            objs,
            camera_spec=camera_spec,
            held_object_id=moved_object_id,
        )
        if k == 1:
            som_id_to_obj_id = dict(som.som_id_to_obj_id)
            legend_text = som.legend_text

        panel = np.array(ensure_pil_image(som.annotated_rgb, max_side=max(pw, ph)), dtype=np.uint8)
        panel = cv2.resize(panel, (pw, ph), interpolation=cv2.INTER_AREA)

        # Top-left chronological banner
        cv2.rectangle(panel, (0, 0), (140, 26), (16, 20, 28), -1)
        cv2.putText(
            panel,
            f"Frame {k}/4",
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 220, 80),
            1,
            lineType=cv2.LINE_AA,
        )
        panels.append(panel)

    top_row = np.hstack([panels[0], panels[1]])
    bot_row = np.hstack([panels[2], panels[3]])
    montage = np.vstack([top_row, bot_row])
    return montage, som_id_to_obj_id, legend_text


def build_ref_object_schema(candidate_ids: Sequence[str]) -> dict[str, Any]:
    """Build strict constrained-enum JSON schema over candidate stationary object IDs."""
    return {
        "type": "object",
        "required": ["selected_ref_id", "confidence", "reasoning"],
        "additionalProperties": False,
        "properties": {
            "selected_ref_id": {"type": "string", "enum": list(candidate_ids)},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "reasoning": {"type": "string"},
        },
    }


def _local_kinematic_ref_selector(prompt: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Transparent deterministic kinematic fallback for ``o_ref`` when no neural VLM is active.

    Scores each stationary candidate object by:
    1. Final endpoint 3D distance to the moved object's end pose ``p_end``.
    2. Approach alignment: cosine alignment between displacement ``(p_end - p_start)`` and
       vector ``(p_cand - p_start)`` so objects the robot moved TOWARD rank above objects it moved AWAY from.
    """
    candidates: list[DetectedObject] = metadata["candidates"]
    traj: np.ndarray | None = metadata.get("moved_obj_trajectory")
    moved_obj: DetectedObject | None = metadata.get("moved_obj")

    if not candidates:
        raise ValueError("No candidate reference objects available.")

    if traj is not None and len(traj) >= 2:
        pts = np.asarray(traj, dtype=np.float64)
        p_start = pts[0]
        p_end = pts[-1]
        disp = p_end - p_start
        disp_norm = float(np.linalg.norm(disp))
    elif moved_obj is not None:
        p_start = moved_obj.pose.pos
        p_end = moved_obj.pose.pos
        disp = np.zeros(3, dtype=np.float64)
        disp_norm = 0.0
    else:
        # Pure fallback if no trajectory or pose provided
        best = candidates[0]
        return {
            "selected_ref_id": best.id,
            "confidence": 0.5,
            "reasoning": f"Kinematic fallback defaulted to first candidate {best.id} (no trajectory provided).",
        }

    best_id = candidates[0].id
    best_score = -1e9
    best_dist = float("inf")

    for cand in candidates:
        cpos = cand.pose.pos
        end_dist = float(np.linalg.norm(p_end - cpos))
        # Account for object footprint radius so large fixture plates aren't penalized vs tiny bolts
        footprint_r = 0.5 * float(np.hypot(cand.bbox_extents[0], cand.bbox_extents[1]))
        eff_dist = max(0.0, end_dist - footprint_r)

        approach_bonus = 0.0
        if disp_norm > 1e-3:
            start_dist = float(np.linalg.norm(p_start - cpos))
            # Positive if the moved object got closer to this candidate during the segment
            dist_reduction = start_dist - end_dist
            to_cand = cpos - p_start
            cos_align = float(np.dot(disp, to_cand)) / (disp_norm * max(float(np.linalg.norm(to_cand)), 1e-6))
            approach_bonus = 1.5 * dist_reduction + 0.08 * max(0.0, cos_align)

        score = -eff_dist + approach_bonus
        if score > best_score:
            best_score = score
            best_id = cand.id
            best_dist = end_dist

    return {
        "selected_ref_id": best_id,
        "confidence": float(np.clip(1.0 / (1.0 + 4.0 * best_dist), 0.35, 0.95)),
        "reasoning": (
            f"Kinematic approach fallback selected {best_id} "
            f"(endpoint_dist={best_dist:.3f}m, score={best_score:.3f})."
        ),
    }


class ReferenceObjectSelector:
    """Open-source VLM selector for SymSkill motion-segment reference object ``o_ref``."""

    def __init__(
        self,
        backend: VLMBackend | str | None = None,
        *,
        model_id: str | None = None,
        max_repairs: int = 1,
        camera_spec: CameraSpec | None = None,
    ) -> None:
        if isinstance(backend, VLMBackend):
            self.backend = backend
        else:
            self.backend = create_vlm_backend(backend, model_id=model_id)
        self.max_repairs = max(0, int(max_repairs))
        self.camera_spec = camera_spec or DEFAULT_SCENE_CFG.overhead_cam

    def select_ref_object(
        self,
        keyframes: Sequence[ImageInput] | None,
        moved_object_id: str,
        scene_or_candidates: SceneBelief | Sequence[DetectedObject],
        *,
        objects_per_frame: Sequence[Sequence[DetectedObject]] | None = None,
        moved_obj_trajectory: np.ndarray | None = None,
        exclude_ids: set[str] | None = None,
    ) -> RefObjectSelection:
        """Pick the stationary reference object ``o_ref`` that ``moved_object_id`` moves toward.

        Replaces Gemini-2.5-Pro in SymSkill Sec. V-A / Fig. 3 with constrained JSON enum output
        over 4 chronologically ordered keyframes annotated with Set-of-Mark IDs.
        """
        if isinstance(scene_or_candidates, SceneBelief):
            all_objects = list(scene_or_candidates.objects)
        else:
            all_objects = list(scene_or_candidates)

        excl = set(exclude_ids or set())
        excl.add(moved_object_id)

        moved_obj = next((o for o in all_objects if o.id == moved_object_id), None)
        candidates = [o for o in all_objects if o.id not in excl]
        if not candidates:
            raise ValueError(f"No stationary candidate objects available after excluding {excl}.")

        candidate_ids = [c.id for c in candidates]
        cand_set = set(candidate_ids)

        montage_rgb: np.ndarray | None = None
        som_id_to_obj_id: dict[int, str] = {}
        legend_text = ""

        if keyframes:
            montage_rgb, som_id_to_obj_id, legend_text = build_keyframe_montage(
                keyframes,
                objects_per_frame if objects_per_frame is not None else all_objects,
                moved_object_id=moved_object_id,
                camera_spec=self.camera_spec,
            )

        traj_pts: np.ndarray | None = None
        traj_summary = ""
        if moved_obj_trajectory is not None and len(moved_obj_trajectory) >= 2:
            traj_pts = np.asarray(moved_obj_trajectory, dtype=np.float64)
            traj_summary = (
                f"\nMoved object {moved_object_id} 3D trajectory: "
                f"start=({traj_pts[0, 0]:+.3f},{traj_pts[0, 1]:+.3f},{traj_pts[0, 2]:+.3f})m -> "
                f"end=({traj_pts[-1, 0]:+.3f},{traj_pts[-1, 1]:+.3f},{traj_pts[-1, 2]:+.3f})m.\n"
            )

        # Build concise candidate table sorted by endpoint proximity when trajectory is known
        if traj_pts is not None:
            ranked_cands = sorted(
                candidates,
                key=lambda c: float(np.linalg.norm(traj_pts[-1] - c.pose.pos)),
            )
        else:
            ranked_cands = list(candidates)

        cand_lines: list[str] = []
        for c in ranked_cands[:12]:
            pos = c.pose.pos
            dist_note = ""
            if traj_pts is not None:
                d_start = float(np.linalg.norm(traj_pts[0] - pos)) * 100.0
                d_end = float(np.linalg.norm(traj_pts[-1] - pos)) * 100.0
                delta = d_start - d_end
                trend = f"CLOSER by {delta:.1f}cm" if delta > 0.5 else f"FARTHER by {-delta:.1f}cm"
                dist_note = f" | start_dist={d_start:.1f}cm, end_dist={d_end:.1f}cm ({trend})"
            mark = next((k for k, v in som_id_to_obj_id.items() if v == c.id), None)
            prefix = f"[{mark}] " if mark is not None else "- "
            cand_lines.append(
                f"{prefix}id={c.id} name={c.name} type={c.obj_type} mat={c.material} "
                f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})m{dist_note}"
            )
        legend_text = "\n".join(cand_lines)

        system_prompt = (
            "You are an offline robot demonstration analyzer for SymSkill. "
            "Given 4 chronologically ordered keyframes (Frame 1/4 to Frame 4/4) of a manipulation segment "
            "where the gripper moves a held object toward a stationary reference object, identify WHICH "
            "stationary candidate object the held object is moving toward or interacting with. "
            "Output ONLY valid JSON adhering strictly to the candidate enum."
        )
        prompt = (
            f"The sequence of 4 keyframes (Frames 1/4 -> 2/4 -> 3/4 -> 4/4) is arranged in time.\n"
            f"The robot gripper is manipulating held object: {moved_object_id}.\n"
            f"{traj_summary}\n"
            f"STATIONARY CANDIDATE REFERENCE OBJECTS:\n{legend_text}\n\n"
            f"Allowed selected_ref_id values: {candidate_ids}\n"
            "Which single stationary candidate object is the held object moving toward or being placed on "
            "(the candidate with the smallest end_dist that the held object moved CLOSER to)?\n"
            "Return ONLY a JSON object with this EXACT structure (write 'reasoning' FIRST comparing end_dist; no extra keys, no JSON Schema wrapper):\n"
            '{"reasoning": "<identify candidate with smallest end_dist and CLOSER trend>", '
            '"selected_ref_id": "<one_id_from_allowed_list>", "confidence": 0.95}'
        )

        schema = build_ref_object_schema(candidate_ids)

        def _resolve_ref_id(raw_val: str) -> str:
            val = str(raw_val).strip()
            if val in cand_set:
                return val
            m = re.match(r"^(?:#|\[|mark_?)?(\d+)\]?$", val, flags=re.IGNORECASE)
            if m:
                idx = int(m.group(1))
                mapped = som_id_to_obj_id.get(idx)
                if mapped in cand_set:
                    return mapped
            for cid in candidate_ids:
                if cid.lower() == val.lower():
                    return cid
            return val

        def _semantic_check(parsed: dict[str, Any]) -> list[str]:
            val = _resolve_ref_id(str(parsed.get("selected_ref_id", "")))
            if val not in cand_set:
                return [
                    (
                        f"selected_ref_id {val!r} is not in allowed candidate_ids {candidate_ids}. "
                        "Choose exactly one ID from that list."
                    )
                ]
            if val == moved_object_id:
                return [f"selected_ref_id cannot be the moved object {moved_object_id!r} itself."]
            return []

        images = [montage_rgb] if montage_rgb is not None else None
        resp = self.backend.generate_json(
            prompt,
            system_prompt=system_prompt,
            images=images,
            json_schema=schema,
            semantic_validator=_semantic_check,
            max_repairs=self.max_repairs,
            max_new_tokens=256,
            temperature=0.0,
            metadata={
                "candidates": candidates,
                "moved_obj": moved_obj,
                "moved_object_id": moved_object_id,
                "moved_obj_trajectory": moved_obj_trajectory,
                "local_parser_fn": _local_kinematic_ref_selector,
            },
        )

        selected_id = ""
        confidence = 0.0
        reasoning = ""
        if resp.parsed_json is not None:
            selected_id = _resolve_ref_id(str(resp.parsed_json.get("selected_ref_id", "")))
            confidence = float(resp.parsed_json.get("confidence", 0.0))
            reasoning = str(resp.parsed_json.get("reasoning", ""))

        errors = list(resp.validation_errors)
        if selected_id not in cand_set:
            # Hard safety fallback to kinematic selector if even repair failed, recording error clearly
            fb = _local_kinematic_ref_selector(
                prompt,
                {
                    "candidates": candidates,
                    "moved_obj": moved_obj,
                    "moved_obj_trajectory": moved_obj_trajectory,
                },
            )
            selected_id = fb["selected_ref_id"]
            confidence = min(0.3, float(fb["confidence"]))
            reasoning = f"VLM validation failed ({'; '.join(errors)}); fallback: {fb['reasoning']}"

        return RefObjectSelection(
            ref_object_id=selected_id,
            moved_object_id=moved_object_id,
            confidence=confidence,
            reasoning=reasoning,
            candidate_ids=candidate_ids,
            telemetry=resp.telemetry,
            montage_rgb=montage_rgb,
            validation_errors=errors or None,
        )
