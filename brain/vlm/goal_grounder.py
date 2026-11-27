"""Async open-source VLM natural-language goal grounder with Set-of-Mark (SoM) visual grounding.

Translates arbitrary user natural-language commands + live overhead RGB image + fused ``SceneBelief``
into validated SymSkill ``SymbolicGoal`` instances without EVER blocking the real-time robot control loop.

Key components:
- ``render_som_overlay``: Draws color-coded bounding boxes and crisp numbered Set-of-Mark badges ``[1]..[N]``
  onto the overhead RGB frame so open-source VLMs (e.g., Qwen3-VL-4B / Qwen3-VL-2B) ground exact object IDs
  with near-zero hallucination.
- ``validate_grounded_goal_payload``: Enforces strict JSON schema, predicate whitelist, arity matching,
  object-ID existence in ``SceneBelief``, anti-self-relation checks, and physical plausibility, driving
  automatic 1-shot self-repair on invalid neural VLM outputs.
- ``AsyncGoalGrounder``: Dedicated single-worker background executor + asyncio interface + quantized scene
  LRU cache + streaming phase callbacks so robot motion never pauses to think.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import difflib
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from brain.types import (
    FIXTURE_SLOTS,
    DetectedObject,
    SceneBelief,
    SymbolicGoal,
)
from brain.vlm.goal_image_analyzer import (
    VisualGoalAnalysis,
    analyze_goal_image,
    compute_default_overhead_matrices,
    format_slot_inventory_text,
    hash_goal_image,
    infer_fastener_size_class,
)
from brain.vlm.vlm_backend import (
    ImageInput,
    VLMBackend,
    VLMTelemetry,
    create_vlm_backend,
    ensure_pil_image,
)
from sim.config import DEFAULT_SCENE_CFG, CameraSpec

logger = logging.getLogger(__name__)

# Canonical SymSkill + Competition Fixture predicates and their expected argument arities
DEFAULT_PREDICATE_ARITY: dict[str, int] = {
    "SeatedInHole": 2,
    "SeatedInHexPocket": 2,
    "InTray": 2,
    "OnSurface": 2,
    "StackedOn": 2,
    "ClearOf": 2,
    "Holding": 1,
    "GripperOpen": 0,
    "RelPose": 2,
}

DEFAULT_AVAILABLE_PREDICATES: list[str] = list(DEFAULT_PREDICATE_ARITY.keys())

SLOT_PREDICATE_KIND: dict[str, str] = {
    "SeatedInHole": "hole",
    "SeatedInHexPocket": "hex_pocket",
    "InTray": "tray",
}

# Special pseudo-entities allowed in specific predicate slots when not in SceneBelief.objects
SPECIAL_SURFACE_ENTITIES: frozenset[str] = frozenset({"table", "mat", "workbench", "green_mat"})
SPECIAL_ROBOT_ENTITIES: frozenset[str] = frozenset({"ee", "gripper", "tcp"})

# Card texture index mapping matching `assets/generated/poker/manifest.json`
_CARD_INDEX_ALIASES: dict[int, tuple[str, ...]] = {
    0: ("10 of hearts", "ten of hearts", "10h", "10_h", "card_10_h"),
    1: ("2 of spades", "two of spades", "2s", "2_s", "card_2_s"),
    2: ("3 of diamonds", "three of diamonds", "3d", "3_d", "card_3_d"),
    3: ("queen of clubs", "q of clubs", "qc", "q_c", "card_q_c"),
    4: ("king of hearts", "k of hearts", "kh", "k_h", "card_k_h"),
    5: ("jack of diamonds", "j of diamonds", "jd", "j_d", "card_j_d"),
    6: ("ace of spades", "a of spades", "as", "a_s", "card_a_s"),
    7: ("5 of clubs", "five of clubs", "5c", "5_c", "card_5_c"),
}

# Distinct high-contrast RGB colors per object type for Set-of-Mark overlays
_SOM_TYPE_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "bolt": (255, 196, 0),
    "nut": (0, 230, 255),
    "washer": (120, 255, 90),
    "fixture": (245, 245, 255),
    "card": (255, 95, 220),
    "deck": (255, 130, 40),
    "chip": (255, 75, 75),
    "aruco": (180, 180, 180),
}


@dataclass
class SoMOverlayResult:
    """Annotated overhead image and exact bidirectional SoM mark <-> object ID maps."""

    annotated_rgb: np.ndarray
    som_id_to_obj_id: dict[int, str]
    obj_id_to_som_id: dict[str, int]
    boxes_px: dict[str, tuple[int, int, int, int]]
    legend_text: str


@dataclass
class GroundingResult:
    """Complete result returned by goal grounding including telemetry, SoM, and goal-image analysis."""

    goal: SymbolicGoal
    telemetry: VLMTelemetry
    som_overlay: SoMOverlayResult | None = None
    goal_analysis: VisualGoalAnalysis | None = None
    validation_errors: list[str] = field(default_factory=list)
    raw_vlm_text: str = ""


@dataclass
class GroundingJob:
    """Live state of an asynchronous grounding request (polled without blocking control)."""

    request_id: str
    prompt: str
    state: str  # QUEUED | RENDERING_SOM | QUERYING_VLM | VALIDATING | DONE | FAILED | CANCELLED
    submitted_at: float
    updated_at: float
    result: GroundingResult | None = None
    error: str | None = None

    @property
    def done(self) -> bool:
        return self.state in ("DONE", "FAILED", "CANCELLED")

    @property
    def goal(self) -> SymbolicGoal | None:
        return self.result.goal if self.result is not None else None

    @property
    def telemetry(self) -> VLMTelemetry | None:
        return self.result.telemetry if self.result is not None else None


def normalize_predicates(available_predicates: Sequence[str] | None) -> tuple[list[str], dict[str, int]]:
    """Parse predicate names (accepting ``'OnSurface'`` or ``'OnSurface(obj, ref)'``) and arities."""
    if not available_predicates:
        return list(DEFAULT_AVAILABLE_PREDICATES), dict(DEFAULT_PREDICATE_ARITY)

    names: list[str] = []
    arities: dict[str, int] = dict(DEFAULT_PREDICATE_ARITY)
    for raw in available_predicates:
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?$", s)
        if not m:
            names.append(s)
            continue
        pname = m.group(1)
        arg_str = m.group(2)
        if arg_str is not None:
            args = [a.strip() for a in arg_str.split(",") if a.strip()]
            arities[pname] = len(args)
        if pname not in names:
            names.append(pname)
    return names, arities


def _compute_overhead_camera_matrices(
    width: int,
    height: int,
    camera_spec: CameraSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pinhole intrinsics ``K (3,3)`` and world-to-camera ``T_cam_world (4,4)``."""
    return compute_default_overhead_matrices(width, height, camera_spec=camera_spec)


def project_object_bbox_2d(
    obj: DetectedObject,
    img_w: int,
    img_h: int,
    *,
    camera_K: np.ndarray | None = None,
    camera_T_cam_world: np.ndarray | None = None,
    camera_spec: CameraSpec | None = None,
) -> tuple[int, int, int, int] | None:
    """Return 2D pixel bounding box ``(x1, y1, x2, y2)`` for ``obj`` in the overhead image."""
    if obj.bbox_2d_px is not None:
        x1, y1, x2, y2 = [round(v) for v in obj.bbox_2d_px]
        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(0, min(img_w - 1, x2))
        y2 = max(0, min(img_h - 1, y2))
        if x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2)

    if camera_K is None or camera_T_cam_world is None:
        camera_K, camera_T_cam_world = _compute_overhead_camera_matrices(img_w, img_h, camera_spec)

    hx, hy, hz = np.maximum(obj.bbox_extents * 0.5, 0.005)
    corners_local = np.array(
        [
            [-hx, -hy, -hz],
            [-hx, -hy, hz],
            [-hx, hy, -hz],
            [-hx, hy, hz],
            [hx, -hy, -hz],
            [hx, -hy, hz],
            [hx, hy, -hz],
            [hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_world = obj.pose.transform_point(corners_local)
    corners_cam = corners_world @ camera_T_cam_world[:3, :3].T + camera_T_cam_world[:3, 3][None, :]
    if np.all(corners_cam[:, 2] <= 1e-3):
        return None
    valid = corners_cam[corners_cam[:, 2] > 1e-3]
    proj = valid @ camera_K.T
    u = proj[:, 0] / proj[:, 2]
    v = proj[:, 1] / proj[:, 2]

    pad = 4
    x1 = int(np.floor(np.min(u))) - pad
    y1 = int(np.floor(np.min(v))) - pad
    x2 = int(np.ceil(np.max(u))) + pad
    y2 = int(np.ceil(np.max(v))) + pad

    if x2 < 0 or y2 < 0 or x1 >= img_w or y1 >= img_h:
        return None
    x1 = max(0, min(img_w - 2, x1))
    y1 = max(0, min(img_h - 2, y1))
    x2 = max(x1 + 2, min(img_w - 1, x2))
    y2 = max(y1 + 2, min(img_h - 1, y2))
    return (x1, y1, x2, y2)


def render_som_overlay(
    image: ImageInput,
    objects: Sequence[DetectedObject],
    *,
    camera_K: np.ndarray | None = None,
    camera_T_cam_world: np.ndarray | None = None,
    camera_spec: CameraSpec | None = None,
    highlight_ids: set[str] | None = None,
    held_object_id: str | None = None,
) -> SoMOverlayResult:
    """Render Set-of-Mark (SoM) numbered bounding boxes and badges onto an RGB image.

    Returns the annotated RGB numpy array ``(H, W, 3)`` plus bidirectional mark<->object maps
    and a compact textual legend suitable for open-source VLM visual grounding prompts.
    """
    pil = ensure_pil_image(image, max_side=1024)
    rgb = np.array(pil, dtype=np.uint8, copy=True)
    h, w = rgb.shape[:2]

    if camera_K is None or camera_T_cam_world is None:
        camera_K, camera_T_cam_world = _compute_overhead_camera_matrices(w, h, camera_spec)

    som_id_to_obj_id: dict[int, str] = {}
    obj_id_to_som_id: dict[str, int] = {}
    boxes_px: dict[str, tuple[int, int, int, int]] = {}
    legend_lines: list[str] = []
    placed_label_centers: list[tuple[int, int]] = []

    mark_idx = 1
    for obj in objects:
        box = project_object_bbox_2d(
            obj,
            w,
            h,
            camera_K=camera_K,
            camera_T_cam_world=camera_T_cam_world,
            camera_spec=camera_spec,
        )
        if box is None:
            continue

        x1, y1, x2, y2 = box
        boxes_px[obj.id] = box
        som_id_to_obj_id[mark_idx] = obj.id
        obj_id_to_som_id[obj.id] = mark_idx

        base_color = _SOM_TYPE_COLORS_RGB.get(obj.obj_type.lower(), (220, 220, 220))
        is_held = held_object_id is not None and obj.id == held_object_id
        is_hi = highlight_ids is not None and obj.id in highlight_ids
        if is_held:
            box_color = (255, 215, 0)
            thickness = 3
        elif is_hi:
            box_color = (0, 255, 180)
            thickness = 3
        else:
            box_color = base_color
            thickness = 2

        cv2.rectangle(rgb, (x1, y1), (x2, y2), (10, 10, 10), thickness + 2, lineType=cv2.LINE_AA)
        cv2.rectangle(rgb, (x1, y1), (x2, y2), box_color, thickness, lineType=cv2.LINE_AA)

        label = f"HELD:{mark_idx}" if is_held else str(mark_idx)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48 if len(objects) <= 30 else 0.40
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)

        # Position badge near top-left of bbox, nudging if colliding with another badge
        lx = max(2, min(w - tw - 8, x1))
        ly = max(th + 6, y1 - 2)
        for _ in range(6):
            cx_l = lx + tw // 2
            cy_l = ly - th // 2
            if all(abs(cx_l - px) > tw + 4 or abs(cy_l - py) > th + 4 for px, py in placed_label_centers):
                break
            ly = min(h - 4, ly + th + 6)
        placed_label_centers.append((lx + tw // 2, ly - th // 2))

        cv2.rectangle(rgb, (lx - 2, ly - th - 4), (lx + tw + 4, ly + baseline + 1), (15, 18, 22), -1)
        cv2.rectangle(rgb, (lx - 2, ly - th - 4), (lx + tw + 4, ly + baseline + 1), box_color, 1, lineType=cv2.LINE_AA)
        cv2.putText(rgb, label, (lx + 1, ly - 1), font, font_scale, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        pos = obj.pose.pos
        legend_lines.append(
            f"[{mark_idx}] id={obj.id} name={obj.name} type={obj.obj_type} "
            f"mat={obj.material} color={obj.color} "
            f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})m"
        )
        mark_idx += 1

    return SoMOverlayResult(
        annotated_rgb=rgb,
        som_id_to_obj_id=som_id_to_obj_id,
        obj_id_to_som_id=obj_id_to_som_id,
        boxes_px=boxes_px,
        legend_text="\n".join(legend_lines),
    )


def build_goal_json_schema(allowed_predicates: Sequence[str]) -> dict[str, Any]:
    """Build strict JSON schema constraining VLM goal grounding output."""
    return {
        "type": "object",
        "required": ["target_atoms", "avoid_objects", "confidence", "reasoning"],
        "additionalProperties": False,
        "properties": {
            "target_atoms": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["predicate", "args"],
                    "additionalProperties": False,
                    "properties": {
                        "predicate": {"type": "string", "enum": list(allowed_predicates)},
                        "args": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
            "avoid_objects": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "reasoning": {"type": "string"},
        },
    }


def _resolve_arg_token(
    token: str,
    valid_ids: set[str],
    name_to_id: dict[str, str],
    som_id_to_obj_id: dict[int, str],
) -> str:
    """Resolve exact ID, object name, or Set-of-Mark integer tag (``'3'`` / ``'#3'`` / ``'[3]'``)."""
    t = str(token).strip()
    if t in valid_ids:
        return t
    if t in name_to_id:
        return name_to_id[t]
    # Check SoM mark formats: "3", "#3", "[3]", "mark_3"
    m = re.match(r"^(?:#|\[|mark_?)?(\d+)\]?$", t, flags=re.IGNORECASE)
    if m:
        idx = int(m.group(1))
        if idx in som_id_to_obj_id:
            return som_id_to_obj_id[idx]
    low = t.lower()
    if low in FIXTURE_SLOTS:
        return low
    if low in SPECIAL_SURFACE_ENTITIES or low in SPECIAL_ROBOT_ENTITIES:
        return low
    for vid in valid_ids:
        if vid.lower() == low:
            return vid
    return t


def validate_grounded_goal_payload(
    payload: dict[str, Any],
    scene_belief: SceneBelief,
    allowed_predicates: Sequence[str],
    predicate_arities: dict[str, int],
    som_id_to_obj_id: dict[int, str] | None = None,
    user_prompt: str = "",
) -> tuple[list[tuple[str, ...]], list[str], list[str]]:
    """Validate & resolve a parsed VLM JSON payload against ``scene_belief``.

    Returns ``(resolved_atoms, resolved_avoid_objects, errors)``.
    Mutates nothing; caller checks ``not errors``.
    """
    som_map = som_id_to_obj_id or {}
    obj_by_id = scene_belief.object_map()
    valid_ids = set(obj_by_id.keys())
    name_to_id = {o.name: o.id for o in scene_belief.objects}
    allowed_set = set(allowed_predicates)

    errors: list[str] = []
    resolved_atoms: list[tuple[str, ...]] = []
    primary_manipulated: set[str] = set()

    raw_atoms = payload.get("target_atoms")
    if not isinstance(raw_atoms, list) or not raw_atoms:
        errors.append("target_atoms must be a non-empty list of {predicate, args} objects.")
        return [], [], errors

    prompt_mentions_fixture_move = bool(
        re.search(r"\b(?:pick|lift|move|grab|hold)\b.*\bfixture\b", user_prompt.lower())
    )

    for idx, entry in enumerate(raw_atoms):
        if not isinstance(entry, dict):
            errors.append(f"target_atoms[{idx}] must be an object with 'predicate' and 'args'.")
            continue
        pred = str(entry.get("predicate", "")).strip()
        args_raw = entry.get("args")
        if pred not in allowed_set:
            errors.append(
                f"target_atoms[{idx}]: unknown predicate {pred!r}; allowed: {sorted(allowed_set)}"
            )
            continue
        if not isinstance(args_raw, list):
            errors.append(f"target_atoms[{idx}]: 'args' must be a list of object ID strings.")
            continue

        expected_arity = predicate_arities.get(pred)
        if expected_arity is not None and len(args_raw) != expected_arity:
            errors.append(
                f"target_atoms[{idx}]: predicate {pred!r} expects {expected_arity} args, got {len(args_raw)}"
            )
            continue

        resolved_args: list[str] = []
        arg_ok = True
        for a_i, raw_a in enumerate(args_raw):
            res_a = _resolve_arg_token(str(raw_a), valid_ids, name_to_id, som_map)
            if pred in SLOT_PREDICATE_KIND and a_i == 1:
                expected_kind = SLOT_PREDICATE_KIND[pred]
                slot_obj = FIXTURE_SLOTS.get(res_a)
                if slot_obj is None or slot_obj.kind != expected_kind:
                    valid_slots = [s for s, spec in FIXTURE_SLOTS.items() if spec.kind == expected_kind]
                    errors.append(
                        f"target_atoms[{idx}].args[1]: invalid slot {raw_a!r} for {pred}; "
                        f"choose from {valid_slots}"
                    )
                    arg_ok = False
                resolved_args.append(res_a)
                continue

            is_valid_entity = res_a in valid_ids
            if not is_valid_entity and (
                (pred == "OnSurface" and a_i == 1 and res_a in SPECIAL_SURFACE_ENTITIES)
                or (pred == "RelPose" and a_i == 0 and res_a in SPECIAL_ROBOT_ENTITIES)
            ):
                is_valid_entity = True
            if not is_valid_entity:
                errors.append(
                    f"target_atoms[{idx}].args[{a_i}]: nonexistent object ID {raw_a!r}; "
                    f"choose only from scene IDs {sorted(valid_ids)[:20]}"
                )
                arg_ok = False
            resolved_args.append(res_a)

        if not arg_ok:
            continue

        # Anti-self-relation check
        if len(resolved_args) == 2 and resolved_args[0] == resolved_args[1]:
            errors.append(
                f"target_atoms[{idx}]: impossible self-relation {pred}({resolved_args[0]}, {resolved_args[1]})."
            )
            continue

        # Physical sanity for slot seating predicates
        if pred in SLOT_PREDICATE_KIND and len(resolved_args) == 2:
            src_obj = obj_by_id.get(resolved_args[0])
            if src_obj is not None and src_obj.obj_type == "fixture":
                errors.append(
                    f"target_atoms[{idx}]: fixture {src_obj.id!r} cannot be seated inside its own slot {resolved_args[1]!r}."
                )
                continue
            if pred == "SeatedInHexPocket" and src_obj is not None and src_obj.obj_type not in ("nut",):
                errors.append(
                    f"target_atoms[{idx}]: only a hex nut can be seated in hex pocket {resolved_args[1]!r}, "
                    f"got {src_obj.id!r} ({src_obj.obj_type})."
                )
                continue

        # Physical sanity: do not place heavy fixture plate on top of tiny fastener/card/chip
        if pred in ("OnSurface", "StackedOn") and len(resolved_args) == 2:
            src_obj = obj_by_id.get(resolved_args[0])
            dst_obj = obj_by_id.get(resolved_args[1])
            if (
                src_obj is not None
                and dst_obj is not None
                and src_obj.obj_type == "fixture"
                and dst_obj.obj_type in ("bolt", "nut", "washer", "chip", "card")
            ):
                errors.append(
                    f"target_atoms[{idx}]: physically impossible to place fixture {src_obj.id!r} "
                    f"onto small object {dst_obj.id!r}."
                )
                continue
        if pred == "Holding" and len(resolved_args) == 1:
            held_obj = obj_by_id.get(resolved_args[0])
            if held_obj is not None and held_obj.obj_type == "fixture" and not prompt_mentions_fixture_move:
                errors.append(
                    f"target_atoms[{idx}]: fixture {held_obj.id!r} is a stationary support surface; "
                    "did you mean to place a small part OnSurface of the fixture?"
                )
                continue

        atom = (pred, *resolved_args)
        if atom not in resolved_atoms:
            resolved_atoms.append(atom)
        if resolved_args and pred in ("Holding", "OnSurface", "StackedOn", "ClearOf", "SeatedInHole", "SeatedInHexPocket", "InTray"):
            primary_manipulated.add(resolved_args[0])

    resolved_avoid: list[str] = []
    raw_avoid = payload.get("avoid_objects", [])
    if not isinstance(raw_avoid, list):
        errors.append("avoid_objects must be a list of object ID strings.")
    else:
        for idx, raw_id in enumerate(raw_avoid):
            res_id = _resolve_arg_token(str(raw_id), valid_ids, name_to_id, som_map)
            if res_id not in valid_ids:
                errors.append(f"avoid_objects[{idx}]: nonexistent object ID {raw_id!r}.")
                continue
            if res_id in primary_manipulated:
                errors.append(
                    f"avoid_objects[{idx}]: {res_id!r} cannot be both manipulated target and avoided obstacle."
                )
                continue
            if res_id not in resolved_avoid:
                resolved_avoid.append(res_id)

    return resolved_atoms, resolved_avoid, errors


# ---------------------------------------------------------------------------
# Transparent Deterministic Rule + Fuzzy-Semantic Grounder (local_parser)
# ---------------------------------------------------------------------------

def _object_searchable_tokens(obj: DetectedObject) -> set[str]:
    """Collect normalized semantic tokens (type, size, material, color, card face) for an object."""
    tokens: set[str] = set()
    for text in (obj.id, obj.name, obj.obj_type, obj.material, obj.color, obj.mesh_name or ""):
        low = text.lower()
        tokens.add(low)
        for tok in re.split(r"[^a-z0-9]+", low):
            if tok:
                tokens.add(tok)

    # Material / color synonym enrichment
    mat_low = obj.material.lower()
    col_low = obj.color.lower()
    if "brass" in mat_low or "brass" in col_low or "gold" in col_low:
        tokens.update({"brass", "gold", "golden", "yellow"})
    if "zinc" in mat_low or "silver" in col_low:
        tokens.update({"zinc", "silver", "steel", "metallic"})
    if "dark" in mat_low or "black" in col_low or "dark" in col_low:
        tokens.update({"dark", "black", "steel", "oxide"})
    if "aluminum" in mat_low or "aluminium" in mat_low or obj.obj_type == "fixture":
        tokens.update({"aluminum", "aluminium", "fixture", "plate", "tray", "block"})
    if obj.obj_type == "deck":
        tokens.update({"deck", "card_deck", "cards_deck", "box", "pack"})
    if obj.obj_type == "chip":
        tokens.update({"chip", "chips", "poker_chip", "token"})
        for c in ("red", "blue", "white", "green", "black"):
            if c in mat_low or c in col_low or c in obj.name.lower() or c in obj.id.lower():
                tokens.add(c)
    if obj.obj_type == "card":
        tokens.update({"card", "cards", "playing_card"})
        # Map card_<i> indices matching assets/generated/poker/manifest.json
        m_idx = re.match(r"^card_(\d+)$", obj.id.lower())
        if m_idx:
            idx = int(m_idx.group(1)) % len(_CARD_INDEX_ALIASES)
            for alias in _CARD_INDEX_ALIASES[idx]:
                tokens.add(alias)
                tokens.update(re.split(r"[^a-z0-9]+", alias))
        # Also parse explicit card face in name/mesh_name like "card_10_H" or "10_of_hearts"
        combined = f"{obj.id} {obj.name} {obj.mesh_name or ''}".lower()
        for aliases in _CARD_INDEX_ALIASES.values():
            if any(a in combined for a in aliases):
                for a in aliases:
                    tokens.add(a)
                    tokens.update(re.split(r"[^a-z0-9]+", a))
    return tokens


def _extract_attributes(phrase: str) -> dict[str, Any]:
    """Extract object type, thread size, material, color, card face, quantifier, and spatial cues."""
    low = phrase.lower()

    # Quantifier
    quantifier: str = "single"
    count_limit: int | None = 1
    if re.search(r"\b(all|every|each)\b", low):
        quantifier = "all"
        count_limit = None
    elif re.search(r"\bboth\b", low):
        quantifier = "all"
        count_limit = 2
    else:
        m_num = re.search(r"\b(two|three|four|2|3|4)\b", low)
        if m_num and not re.search(r"\b(?:2|3|4)\s+of\s+(?:spades|hearts|diamonds|clubs)\b", low):
            num_map = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
            quantifier = "count"
            count_limit = num_map[m_num.group(1)]

    # Plural noun implies multi-object unless preceded by singular cue ("the leftmost bolt")
    is_plural = bool(re.search(r"\b(bolts|nuts|washers|chips|cards|fasteners|markers)\b", low))
    if is_plural and quantifier == "single":
        quantifier = "all"
        count_limit = None

    # Card face pattern (e.g., "10 of hearts", "king of hearts", "ace of spades")
    card_face: str | None = None
    m_card = re.search(
        r"\b(10|ten|2|two|3|three|5|five|ace|king|queen|jack|a|k|q|j)\s+of\s+(hearts|spades|diamonds|clubs)\b",
        low,
    )
    if m_card:
        rank_norm = {"ten": "10", "two": "2", "three": "3", "five": "5", "a": "ace", "k": "king", "q": "queen", "j": "jack"}.get(
            m_card.group(1), m_card.group(1)
        )
        card_face = f"{rank_norm} of {m_card.group(2)}"

    # Object type detection (order matters: deck before card!)
    obj_types: set[str] = set()
    if re.search(r"\b(deck|card deck|pack of cards)\b", low):
        obj_types.add("deck")
    elif card_face or re.search(r"\bcards?\b", low):
        obj_types.add("card")
    if re.search(r"\bbolts?\b", low):
        obj_types.add("bolt")
    if re.search(r"\bnuts?\b", low):
        obj_types.add("nut")
    if re.search(r"\bwashers?\b", low):
        obj_types.add("washer")
    if re.search(r"\bfasteners?\b", low):
        obj_types.update({"bolt", "nut", "washer"})
    if re.search(r"\bchips?\b", low):
        obj_types.add("chip")
    if re.search(r"\b(fixture|plate|tray|aluminum block|aluminium block)\b", low):
        obj_types.add("fixture")
    if re.search(r"\baruco\b", low):
        obj_types.add("aruco")

    # Thread size
    size_match = re.search(r"\b(m6|m8|m10)\b", low)
    thread_size = size_match.group(1) if size_match else None

    # Material / color
    materials: set[str] = set()
    for mat_kw in ("brass", "zinc", "aluminum", "aluminium", "steel", "dark"):
        if re.search(rf"\b{mat_kw}\b", low):
            materials.add("aluminum" if mat_kw == "aluminium" else mat_kw)

    colors: set[str] = set()
    for col_kw in ("red", "blue", "white", "gold", "golden", "silver", "black"):
        if re.search(rf"\b{col_kw}\b", low):
            colors.add(col_kw)

    # Superlative spatial cue
    superlative: str | None = None
    for cue in ("leftmost", "rightmost", "nearest", "closest", "farthest", "furthest", "topmost", "highest", "center", "middle"):
        if re.search(rf"\b{cue}\b", low):
            superlative = cue
            break

    return {
        "quantifier": quantifier,
        "count_limit": count_limit,
        "obj_types": obj_types,
        "thread_size": thread_size,
        "materials": materials,
        "colors": colors,
        "card_face": card_face,
        "superlative": superlative,
        "raw": low,
    }


def _score_object_match(obj: DetectedObject, attrs: dict[str, Any]) -> float:
    """Compute a deterministic relevance score for ``obj`` against extracted attributes."""
    tokens = _object_searchable_tokens(obj)
    raw = attrs["raw"]

    # Direct ID mention wins immediately
    if obj.id.lower() in raw:
        return 100.0

    # Strict type filter when type is explicitly specified
    if attrs["obj_types"] and obj.obj_type.lower() not in attrs["obj_types"]:
        return -1.0

    score = 1.0 if attrs["obj_types"] else 0.0

    # Specific card face match
    if attrs["card_face"]:
        if attrs["card_face"] in tokens:
            score += 20.0
        else:
            return -1.0

    # Thread size match (M6 / M8 / M10)
    if attrs["thread_size"]:
        if attrs["thread_size"] in tokens:
            score += 8.0
        else:
            return -1.0

    # Material match (prefer exact match strongly, but stay resilient to 3D-printed PLA material randomization)
    for mat in attrs["materials"]:
        if mat in tokens:
            score += 5.0
        elif mat == "steel" and ("zinc" in tokens or "dark" in tokens):
            score += 3.0
        elif obj.obj_type in ("bolt", "nut", "washer", "fixture") and attrs["obj_types"]:
            score -= 1.0
        else:
            if mat in ("brass", "aluminum", "dark"):
                return -1.0
            score -= 2.0

    # Color match
    for col in attrs["colors"]:
        if col in tokens:
            score += 5.0
        else:
            if col in ("red", "blue", "white"):
                return -1.0
            score -= 2.0

    # Fuzzy fallback if no explicit obj_type matched (handles typos like "aluminm fixtur")
    if score <= 0.0:
        words = [w for w in re.split(r"[^a-z0-9]+", raw) if len(w) >= 4]
        best_sim = 0.0
        for w in words:
            for t in tokens:
                if len(t) >= 4:
                    sim = difflib.SequenceMatcher(None, w, t).ratio()
                    best_sim = max(best_sim, sim)
        if best_sim >= 0.78:
            score = best_sim * 4.0
        else:
            return -1.0

    return score


def _select_objects_from_phrase(
    phrase: str,
    scene_belief: SceneBelief,
    *,
    default_single: bool = True,
) -> list[DetectedObject]:
    """Resolve a natural-language object phrase (including 'near <ref>' and superlatives)."""
    low = phrase.lower().strip()
    if not low:
        return []

    # Split relative spatial clause: "<target> near/next to/beside/by/closest to <anchor>"
    spatial_pat = r"\b(near|next to|beside|close to|closest to|by|around)\b"
    parts = re.split(spatial_pat, low, maxsplit=1)
    anchor_objs: list[DetectedObject] = []
    target_clause = low
    if len(parts) == 3:
        target_clause = parts[0].strip()
        anchor_clause = parts[2].strip()
        anchor_objs = _select_objects_from_phrase(anchor_clause, scene_belief, default_single=True)

    attrs = _extract_attributes(target_clause)
    scored: list[tuple[float, DetectedObject]] = []
    for obj in scene_belief.objects:
        sc = _score_object_match(obj, attrs)
        if sc > 0.0:
            scored.append((sc, obj))

    if not scored:
        return []

    # Keep highest semantic-match tier (within 1.5 of max score)
    max_sc = max(s for s, _ in scored)
    candidates = [o for s, o in scored if s >= max_sc - 1.5]

    # Spatial disambiguation by anchor proximity
    if anchor_objs:
        anchor_pos = np.mean([a.pose.pos for a in anchor_objs], axis=0)
        candidates.sort(key=lambda o: float(np.linalg.norm(o.pose.pos - anchor_pos)))
    elif attrs["superlative"]:
        sup = attrs["superlative"]
        base_pos = np.array([-0.58, 0.0, 0.0], dtype=np.float64)
        if sup == "leftmost":
            candidates.sort(key=lambda o: -float(o.pose.pos[1]))
        elif sup == "rightmost":
            candidates.sort(key=lambda o: float(o.pose.pos[1]))
        elif sup in ("nearest", "closest"):
            candidates.sort(key=lambda o: float(np.linalg.norm(o.pose.pos - base_pos)))
        elif sup in ("farthest", "furthest"):
            candidates.sort(key=lambda o: -float(np.linalg.norm(o.pose.pos - base_pos)))
        elif sup in ("topmost", "highest"):
            candidates.sort(key=lambda o: -float(o.pose.pos[2]))
        elif sup in ("center", "middle"):
            candidates.sort(key=lambda o: float(np.hypot(o.pose.pos[0], o.pose.pos[1])))
    else:
        # Deterministic ordering by object ID
        candidates.sort(key=lambda o: o.id)

    if attrs["quantifier"] == "all":
        if attrs["count_limit"] is not None:
            return candidates[: attrs["count_limit"]]
        return candidates
    if attrs["quantifier"] == "count" and attrs["count_limit"] is not None:
        return candidates[: attrs["count_limit"]]
    if default_single:
        return candidates[:1]
    return candidates


def _extract_slot_from_text(
    phrase: str,
    allowed_set: set[str],
    default_size: str | None = None,
) -> tuple[str, str] | None:
    """Resolve a fixture slot reference ('M8 hex pocket', 'hole_m6', 'sorting tray') -> (predicate, slot_id)."""
    low = phrase.lower()
    # Explicit canonical slot IDs first
    for sname, spec in FIXTURE_SLOTS.items():
        if re.search(rf"\b{re.escape(sname)}\b", low):
            if spec.kind == "hole" and "SeatedInHole" in allowed_set:
                return ("SeatedInHole", sname)
            if spec.kind == "hex_pocket" and "SeatedInHexPocket" in allowed_set:
                return ("SeatedInHexPocket", sname)
            if spec.kind == "tray" and "InTray" in allowed_set:
                return ("InTray", sname)

    sz_m = re.search(r"\b(m6|m8|m10)\b", low)
    sz = sz_m.group(1) if sz_m else default_size

    if re.search(r"\bhex(?:\s+nut)?\s*pockets?\b|\bpockets?\b", low) and "SeatedInHexPocket" in allowed_set:
        if sz in ("m6", "m8", "m10"):
            return ("SeatedInHexPocket", f"hex_{sz}")
        return ("SeatedInHexPocket", "matching_hex")

    if re.search(r"\bholes?\b|\bbores?\b", low) and "SeatedInHole" in allowed_set:
        if sz in ("m6", "m8", "m10"):
            return ("SeatedInHole", f"hole_{sz}")
        return ("SeatedInHole", "matching_hole")

    if re.search(r"\b(?:sorting\s+)?tray\b|\bcompartment\b", low) and "InTray" in allowed_set:
        return ("InTray", "tray")
    return None


def _select_multi_items_from_phrase(
    src_phrase: str,
    scene_belief: SceneBelief,
    used_ids: set[str],
) -> list[DetectedObject]:
    """Select one or more objects from a coordinated noun phrase like 'the M6 bolt and M8 brass nut'."""
    parts = [p.strip() for p in re.split(r"\s*,\s*|\s+and\s+", src_phrase) if p.strip()]
    selected: list[DetectedObject] = []
    for part in parts:
        # Strip leading verbs/articles
        cleaned = re.sub(
            r"^(?:please\s+)?(?:pick(?:\s+up)?|grab|grasp|take|move|put|place|sort|seat|insert|clear|drop|deliver)\s+",
            "",
            part.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"^(?:one|a|an|the)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if not cleaned:
            continue
        # Respect explicit "all ..." quantifier; otherwise pick single best unused match
        wants_all = bool(re.search(r"\b(all|every|each)\b", cleaned.lower()))
        matches = _select_objects_from_phrase(cleaned, scene_belief, default_single=False)
        avail = [m for m in matches if m.id not in used_ids]
        chosen = avail if wants_all else avail[:1]
        for obj in chosen:
            used_ids.add(obj.id)
            selected.append(obj)
    return selected


def _parse_competition_slot_clauses(
    clean_prompt: str,
    scene_belief: SceneBelief,
    allowed_set: set[str],
) -> list[dict[str, Any]]:
    """Parse single- or multi-clause fixture-slot sorting/seating instructions into slot atoms."""
    if not (allowed_set & {"SeatedInHole", "SeatedInHexPocket", "InTray"}):
        return []
    low = clean_prompt.lower()
    if not re.search(r"\b(tray|hole|holes|hex\s*pocket|hex\s*pockets|pocket|pockets|hole_m\d+|hex_m\d+)\b", low):
        return []

    atoms: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    # Split into clauses whenever there are multiple explicit destination slots
    # Keep "X and Y into the tray" together as one clause, while splitting "X in hole_m6, and Y in hole_m8"
    raw_clauses = [c.strip(" .;") for c in re.split(r"\s*;\s*|\s*,\s*(?:and\s+)?|\s+and\s+(?=(?:seat|put|place|insert|drop|sort|the|a|an|one)\b)", clean_prompt, flags=re.IGNORECASE) if c.strip()]

    # Merge leading object-only fragments into the next clause that specifies a destination slot
    # e.g. ["Sort the M6 bolt", "M8 brass nut into the sorting tray"] -> one clause
    merged_clauses: list[str] = []
    pending_items: list[str] = []
    for cl in raw_clauses:
        has_slot = _extract_slot_from_text(cl, allowed_set) is not None
        if has_slot:
            if pending_items:
                merged_clauses.append(", ".join([*pending_items, cl]))
                pending_items = []
            else:
                merged_clauses.append(cl)
        else:
            pending_items.append(cl)
    if pending_items and merged_clauses:
        # Trailing unslotted fragment rarely happens; ignore unless needed
        pass

    slot_split_re = re.compile(
        r"(.+?)\s+(?:and\s+(?:seat|put|place|insert|drop)(?:\s+(?:it|them))?\s+)?"
        r"(?:flush\s+)?(?:inside|into|in|onto|on|to)\s+(.+)$",
        flags=re.IGNORECASE,
    )

    for cl in merged_clauses:
        m = slot_split_re.search(cl)
        if not m:
            continue
        src_phrase = m.group(1).strip()
        dst_phrase = m.group(2).strip()
        slot_res = _extract_slot_from_text(dst_phrase, allowed_set)
        if slot_res is None:
            continue
        pred, slot_id = slot_res
        objs = _select_multi_items_from_phrase(src_phrase, scene_belief, used_ids)
        for obj in objs:
            if obj.obj_type == "fixture":
                continue
            resolved_slot = slot_id
            if slot_id == "matching_hex":
                sz = infer_fastener_size_class(obj)
                if sz in ("m6", "m8", "m10"):
                    resolved_slot = f"hex_{sz}"
                else:
                    continue
            elif slot_id == "matching_hole":
                sz = infer_fastener_size_class(obj)
                if sz in ("m6", "m8", "m10"):
                    resolved_slot = f"hole_{sz}"
                else:
                    continue
            if resolved_slot in FIXTURE_SLOTS:
                atoms.append({"predicate": pred, "args": [obj.id, resolved_slot]})
    return atoms


def local_rule_goal_parser(prompt_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Deterministic rule + fuzzy-semantic + visual goal-image grounder (used when ``backend='local_parser'``)."""
    user_prompt = str(metadata.get("user_prompt") or prompt_text).strip()
    scene_belief: SceneBelief = metadata["scene_belief"]
    allowed_predicates: list[str] = list(metadata.get("allowed_predicates") or DEFAULT_AVAILABLE_PREDICATES)
    allowed_set = set(allowed_predicates)
    goal_analysis: VisualGoalAnalysis | None = metadata.get("goal_analysis")

    # 1. Strip & resolve avoidance clauses FIRST so avoided objects never pollute target selection
    avoid_ids: list[str] = []
    clean_prompt = user_prompt
    avoid_regex = re.compile(
        r"(?:,?\s*(?:and\s+)?|\b)"
        r"(?:avoid(?:ing)?(?:\s+knocking\s+over|\s+hitting|\s+touching|\s+disturbing)?|"
        r"don'?t\s+(?:touch|hit|knock\s+over|disturb)|"
        r"do\s+not\s+(?:touch|hit|knock\s+over|disturb)|"
        r"without\s+(?:hitting|touching|knocking\s+over|disturbing)|"
        r"stay\s+clear\s+of)\s+([^.;]+)",
        flags=re.IGNORECASE,
    )
    for m in list(avoid_regex.finditer(user_prompt)):
        avoid_phrase = m.group(1).strip()
        avoid_objs = _select_objects_from_phrase(avoid_phrase, scene_belief, default_single=False)
        for o in avoid_objs:
            if o.id not in avoid_ids:
                avoid_ids.append(o.id)
    clean_prompt = avoid_regex.sub(" ", clean_prompt).strip(" ,.;")
    low = clean_prompt.lower()

    atoms: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []

    # 1b. Reconcile visual finished-scene goal analysis with explicit plain-language slot instructions.
    # - If the text gives explicit slot assignments (e.g. "seat M8 nut in hex_m8"), keep the exact
    #   requested slots (refining object-ID disambiguation from clean visual diff if compatible) so
    #   noisy visual blobs can NEVER explode a crisp instruction into bogus atoms!
    # - If the text is vague/picture-driven (e.g. "Match the finished scene picture"), use visual diff
    #   / goal-image slot occupancy directly so unseen hidden tasks generalize with zero text assumptions.
    text_slot_atoms = _parse_competition_slot_clauses(clean_prompt, scene_belief, allowed_set)
    obj_by_id = scene_belief.object_map()
    if text_slot_atoms:
        reconciled: list[dict[str, Any]] = []
        vis_by_slot: dict[str, list[str]] = {}
        if (
            goal_analysis is not None
            and goal_analysis.used_current_diff
            and 0 < len(goal_analysis.inferred_atoms) <= max(6, len(text_slot_atoms) + 2)
        ):
            for va in goal_analysis.inferred_atoms:
                if len(va) == 3 and va[0] in allowed_set:
                    vis_by_slot.setdefault(va[2], []).append(va[1])

        used_vis_ids: set[str] = set()
        for ta in text_slot_atoms:
            pred = ta["predicate"]
            t_obj_id, slot_id = ta["args"][0], ta["args"][1]
            t_obj = obj_by_id.get(t_obj_id)
            chosen_id = t_obj_id
            # Disambiguate e.g. nut_m8_0 vs nut_m8_1 if clean visual diff saw an identical-type/size part enter slot_id
            for cand_id in vis_by_slot.get(slot_id, []):
                if cand_id in used_vis_ids:
                    continue
                c_obj = obj_by_id.get(cand_id)
                if (
                    t_obj is not None
                    and c_obj is not None
                    and c_obj.obj_type == t_obj.obj_type
                    and infer_fastener_size_class(c_obj) == infer_fastener_size_class(t_obj)
                ):
                    chosen_id = cand_id
                    break
            used_vis_ids.add(chosen_id)
            reconciled.append({"predicate": pred, "args": [chosen_id, slot_id]})

        atoms.extend(reconciled)
        mode_note = (
            "reconciled with clean visual slot diff"
            if vis_by_slot
            else "verified against finished-scene goal image" if goal_analysis is not None else "parsed from text"
        )
        reasoning_parts.append(f"Grounded {len(reconciled)} competition slot atom(s) ({mode_note}).")
    elif goal_analysis is not None and goal_analysis.inferred_atoms:
        vis_atoms = [
            {"predicate": a[0], "args": list(a[1:])}
            for a in goal_analysis.inferred_atoms
            if a[0] in allowed_set
        ]
        if vis_atoms:
            atoms.extend(vis_atoms)
            src_note = (
                "visual current-vs-goal slot-occupancy diff"
                if goal_analysis.used_current_diff
                else "finished-scene goal-image-only slot analysis"
            )
            reasoning_parts.append(f"Grounded {len(vis_atoms)} slot atom(s) from {src_note}.")

    # 2. Gripper-open command
    if not atoms and re.search(r"\b(open\s+(?:the\s+)?gripper|release(?:\s+object)?|let\s+go)\b", low) and "GripperOpen" in allowed_set:
        atoms.append({"predicate": "GripperOpen", "args": []})
        reasoning_parts.append("Direct gripper release command.")

    # 3. Clear / sweep / remove off command
    elif not atoms and re.search(r"\b(clear|remove|sweep|move\s+away)\b", low) and "ClearOf" in allowed_set:
        m_clear = re.search(
            r"\b(?:clear|remove|sweep)\s+(.*?)\s+(?:off|from|away\s+from)\s+(?:of\s+)?(.+)$",
            low,
        )
        if m_clear:
            src_phrase, ref_phrase = m_clear.group(1).strip(), m_clear.group(2).strip()
            src_objs = _select_objects_from_phrase(src_phrase, scene_belief, default_single=False)
            ref_objs = _select_objects_from_phrase(ref_phrase, scene_belief, default_single=False)
        else:
            # e.g., "clear the cards" -> clear non-card movable objects off cards
            m_clear2 = re.search(r"\b(?:clear|sweep)\s+(?:off\s+)?(.+)$", low)
            ref_phrase = m_clear2.group(1).strip() if m_clear2 else "cards"
            ref_objs = _select_objects_from_phrase(ref_phrase, scene_belief, default_single=False)
            ref_id_set = {r.id for r in ref_objs}
            movable = [
                o
                for o in scene_belief.objects
                if o.id not in ref_id_set and o.obj_type in ("bolt", "nut", "washer", "chip")
            ]
            # Prioritize movable objects close to ref_objs (< 0.12 m XY)
            near_movable = [
                o
                for o in movable
                if ref_objs
                and min(float(np.hypot(o.pose.pos[0] - r.pose.pos[0], o.pose.pos[1] - r.pose.pos[1])) for r in ref_objs)
                < 0.12
            ]
            src_objs = near_movable if near_movable else movable[: min(2, len(movable))]

        if src_objs and ref_objs:
            for src in src_objs:
                nearest_ref = min(
                    ref_objs,
                    key=lambda r: float(np.linalg.norm(src.pose.pos - r.pose.pos)),
                )
                if src.id != nearest_ref.id:
                    atoms.append({"predicate": "ClearOf", "args": [src.id, nearest_ref.id]})
            reasoning_parts.append(
                f"Cleared {len(atoms)} object(s) from nearest reference object(s) in {len(ref_objs)} target region(s)."
            )

    # 4. Stack command
    elif re.search(r"\bstack\b", low) and "StackedOn" in allowed_set:
        m_stack_on = re.search(r"\bstack\s+(.+?)\s+(?:on|onto|on\s+top\s+of)\s+(.+)$", low)
        if m_stack_on:
            top_objs = _select_objects_from_phrase(m_stack_on.group(1), scene_belief, default_single=False)
            base_objs = _select_objects_from_phrase(m_stack_on.group(2), scene_belief, default_single=True)
            if top_objs and base_objs:
                prev = base_objs[0]
                for obj in top_objs:
                    if obj.id == prev.id:
                        continue
                    atoms.append({"predicate": "StackedOn", "args": [obj.id, prev.id]})
                    prev = obj
                reasoning_parts.append(f"Stacked {len(atoms)} item(s) onto base {base_objs[0].id}.")
        else:
            m_stack_all = re.search(r"\bstack\s+(.+)$", low)
            target_phrase = m_stack_all.group(1) if m_stack_all else low
            objs = _select_objects_from_phrase(target_phrase, scene_belief, default_single=False)
            if len(objs) >= 2:
                # Pick lowest-Z object (base of existing stack) first, then stack remaining in order
                objs_sorted = sorted(objs, key=lambda o: (round(float(o.pose.pos[2]), 4), o.id))
                for i in range(1, len(objs_sorted)):
                    atoms.append({"predicate": "StackedOn", "args": [objs_sorted[i].id, objs_sorted[i - 1].id]})
                reasoning_parts.append(
                    f"Chained StackedOn across {len(objs_sorted)} objects starting at base {objs_sorted[0].id}."
                )

    # 5. Pick-and-place / move / put onto destination
    if not atoms:
        place_match = re.search(
            r"^(?:please\s+)?(?:pick(?:\s+up)?|grab|grasp|take|move|put|place|sort|deliver|transfer)\s+"
            r"(.+?)\s+(?:and\s+(?:place|put|set|drop|move)(?:\s+(?:it|them))?\s+)?(?:on|onto|on\s+top\s+of|into|to)\s+(.+)$",
            low,
        )
        if place_match:
            src_phrase = place_match.group(1).strip()
            dst_phrase = place_match.group(2).strip()
            src_objs = _select_objects_from_phrase(src_phrase, scene_belief, default_single=True)
            dst_objs = _select_objects_from_phrase(dst_phrase, scene_belief, default_single=True)
            pred = "OnSurface" if "OnSurface" in allowed_set else ("RelPose" if "RelPose" in allowed_set else allowed_predicates[0])
            if src_objs and dst_objs:
                dst = dst_objs[0]
                for s in src_objs:
                    if s.id != dst.id:
                        atoms.append({"predicate": pred, "args": [s.id, dst.id]})
                reasoning_parts.append(f"Grounded placement of {[s.id for s in src_objs]} onto {dst.id}.")
            elif src_objs and re.search(r"\b(table|mat|workbench)\b", dst_phrase) and pred == "OnSurface":
                for s in src_objs:
                    atoms.append({"predicate": "OnSurface", "args": [s.id, "mat"]})
                reasoning_parts.append(f"Grounded placement of {[s.id for s in src_objs]} onto mat.")

    # 6. Pick up / grasp / hold without destination
    if not atoms:
        pick_match = re.search(r"\b(?:pick(?:\s+up)?|grab|grasp|hold|lift)\s+(.+)$", low)
        if pick_match and "Holding" in allowed_set:
            src_objs = _select_objects_from_phrase(pick_match.group(1).strip(), scene_belief, default_single=True)
            if src_objs:
                atoms.append({"predicate": "Holding", "args": [src_objs[0].id]})
                reasoning_parts.append(f"Grounded grasp target {src_objs[0].id}.")

    # 7. Last-resort fuzzy object fallback (place on fixture or hold)
    if not atoms and scene_belief.objects:
        objs = _select_objects_from_phrase(low, scene_belief, default_single=True)
        if objs:
            fixture = next((o for o in scene_belief.objects if o.obj_type == "fixture"), None)
            if fixture is not None and objs[0].id != fixture.id and "OnSurface" in allowed_set and "fixture" in low:
                atoms.append({"predicate": "OnSurface", "args": [objs[0].id, fixture.id]})
            elif "Holding" in allowed_set and objs[0].obj_type != "fixture":
                atoms.append({"predicate": "Holding", "args": [objs[0].id]})
            reasoning_parts.append(f"Fuzzy fallback matched {objs[0].id}.")

    # Ensure manipulated objects are never in avoid_objects
    manipulated = {a["args"][0] for a in atoms if a["args"]}
    avoid_ids = [aid for aid in avoid_ids if aid not in manipulated]

    return {
        "target_atoms": atoms,
        "avoid_objects": avoid_ids,
        "confidence": 0.90 if atoms else 0.0,
        "reasoning": " ".join(reasoning_parts) or "No matching objects found in scene.",
    }


def _format_spatial_inventory_lines(
    scene_belief: SceneBelief,
    som_overlay: SoMOverlayResult | None = None,
) -> str:
    """Format object inventory with SoM marks, 3D coords, and top-2 nearest-neighbor distances."""
    objs = scene_belief.objects
    obj_to_mark = som_overlay.obj_id_to_som_id if som_overlay is not None else {}
    lines: list[str] = []
    for obj in objs:
        pos = obj.pose.pos
        # Compute 2 nearest distinct neighbors in 3D so small VLMs never miscompute distances mentally
        dists = sorted(
            (
                (float(np.linalg.norm(pos - other.pose.pos)), other)
                for other in objs
                if other.id != obj.id
            ),
            key=lambda x: x[0],
        )[:2]
        near_str = ", ".join(f"{o.id}({o.name}, {d * 100.0:.1f}cm)" for d, o in dists)
        prefix = f"[{obj_to_mark[obj.id]}] " if obj.id in obj_to_mark else "- "
        lines.append(
            f"{prefix}id={obj.id} name={obj.name} type={obj.obj_type} mat={obj.material} "
            f"color={obj.color} pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})m "
            f"nearest=[{near_str}]"
        )
    return "\n".join(lines)


def build_goal_grounding_prompt(
    user_prompt: str,
    scene_belief: SceneBelief,
    allowed_predicates: Sequence[str],
    predicate_arities: dict[str, int],
    som_overlay: SoMOverlayResult | None = None,
    goal_analysis: VisualGoalAnalysis | None = None,
) -> tuple[str, str]:
    """Construct system + user prompt with Set-of-Mark legend, fixture slots, and goal-image cues."""
    pred_docs = []
    for p in allowed_predicates:
        ar = predicate_arities.get(p)
        if p == "SeatedInHole":
            pred_docs.append(
                "- SeatedInHole(obj_id, slot_id): seat a bolt or washer in cylindrical fixture hole "
                "(slot_id in {hole_m6, hole_m8, hole_m10})"
            )
        elif p == "SeatedInHexPocket":
            pred_docs.append(
                "- SeatedInHexPocket(obj_id, slot_id): seat a hex nut flush in recessed hex pocket "
                "(slot_id in {hex_m6, hex_m8, hex_m10})"
            )
        elif p == "InTray":
            pred_docs.append("- InTray(obj_id, slot_id): place fastener inside fixture sorting tray (slot_id='tray')")
        elif p == "OnSurface":
            pred_docs.append("- OnSurface(obj_id, surface_id): place obj_id resting on surface_id (e.g. fixture_plate)")
        elif p == "StackedOn":
            pred_docs.append("- StackedOn(top_id, base_id): stack top_id vertically onto base_id")
        elif p == "ClearOf":
            pred_docs.append("- ClearOf(obj_id, ref_id): move obj_id off/away from ref_id")
        elif p == "Holding":
            pred_docs.append("- Holding(obj_id): robot gripper is grasping obj_id")
        elif p == "GripperOpen":
            pred_docs.append("- GripperOpen(): gripper is open with no object held")
        elif p == "RelPose":
            pred_docs.append("- RelPose(obj_a, obj_b): relative SE(3) pose goal between obj_a and obj_b")
        else:
            pred_docs.append(f"- {p} (arity={ar})")

    inv_lines = _format_spatial_inventory_lines(scene_belief, som_overlay)
    if som_overlay is not None and som_overlay.som_id_to_obj_id:
        inventory_block = (
            "DETECTED OBJECTS (Image 1 Set-of-Mark numbers [k] match boxes drawn on current overhead image; "
            "world Z-up frame, robot base at X=-0.58m, +Y=left, -Y=right):\n"
            f"{inv_lines}"
        )
    else:
        inventory_block = (
            "DETECTED OBJECTS (world Z-up frame, robot base at X=-0.58m, +Y=left, -Y=right):\n"
            f"{inv_lines}"
        )

    wants_slot_context = goal_analysis is not None or bool(
        re.search(r"\b(tray|hole|holes|pocket|pockets|hex|seat|slot|picture|image)\b", user_prompt.lower())
    )
    slot_block = ""
    if wants_slot_context and any(p in allowed_predicates for p in ("SeatedInHole", "SeatedInHexPocket", "InTray")):
        slot_block = "\n\nFIXTURE CAD SLOTS:\n" + format_slot_inventory_text(scene_belief)

    goal_img_block = ""
    if goal_analysis is not None:
        goal_img_block = f"\n\n{goal_analysis.summary_text}"

    dual_image_note = (
        "You are given BOTH Image 1 (Current Scene with numbered SoM boxes) and Image 2 "
        "(Finished Goal Scene with fixture slots TRAY/H6/H8/H10/X6/X8/X10 marked; '*' marks visually occupied slots). "
        if (som_overlay is not None and goal_analysis is not None)
        else ""
    )

    system_prompt = (
        "You are a precision robotic manipulation goal grounder for a UR12e + Robotiq 2F-140 tabletop cell. "
        f"{dual_image_note}"
        "Translate the user's instruction (and finished-scene picture, if provided) into grounded SymSkill "
        "symbolic predicates using ONLY exact object IDs from the inventory and valid fixture slot IDs. "
        "Never invent object IDs, slot IDs, or predicates. Output strictly valid JSON."
    )
    example_pred = (
        '{"predicate": "SeatedInHexPocket", "args": ["nut_m8_0", "hex_m8"]}'
        if goal_analysis is not None and "SeatedInHexPocket" in allowed_predicates
        else '{"predicate": "OnSurface", "args": ["<obj_id>", "<surface_id>"]}'
    )
    user_text = (
        f"USER INSTRUCTION: {user_prompt}\n\n"
        "AVAILABLE PREDICATES:\n"
        + "\n".join(pred_docs)
        + "\n\n"
        + inventory_block
        + slot_block
        + goal_img_block
        + "\n\n"
        "RULES:\n"
        "1. Disambiguate spatial references ('near', 'leftmost', 'closest', 'all') by checking BOTH the SoM image AND each object's 'nearest=[...]' neighbor list.\n"
        "   For example, if an object has 'card_0(card_10_H, 2.2cm)' in its nearest=[...] list, it is near the 10 of hearts.\n"
        "   Card codes: card_10_H=10 of hearts, card_K_H=king of hearts, card_A_S=ace of spades, card_Q_C=queen of clubs.\n"
        "2. When placing parts into the competition fixture's tray, cylindrical holes, or hex pockets (or matching a finished-scene picture), "
        "use SeatedInHole(obj, hole_m6|hole_m8|hole_m10), SeatedInHexPocket(obj, hex_m6|hex_m8|hex_m10), or InTray(obj, tray).\n"
        "   For generic 'pick up X and place/put it on the fixture' without a specific slot, output OnSurface(X, fixture_plate).\n"
        "3. Put objects the user explicitly asks to avoid/not knock over into 'avoid_objects' (otherwise []).\n"
        "4. Use exact object IDs from the inventory above (e.g. 'nut_m8_1', 'fixture_plate') and exact slot IDs (e.g. 'hole_m8', 'hex_m8', 'tray').\n"
        "5. Output ONLY a JSON object with this EXACT structure (write 'reasoning' FIRST so you verify slots & distances before choosing IDs; no extra keys, no JSON Schema wrapper):\n"
        f'{{"reasoning": "<verify occupied slots, moved objects, and candidate IDs>", '
        f'"target_atoms": [{example_pred}], '
        '"avoid_objects": [], "confidence": 0.95}'
    )
    return system_prompt, user_text


class AsyncGoalGrounder:
    """Zero-blocking asynchronous natural-language goal grounder with SoM visual grounding & caching.

    - Never blocks the real-time 240 Hz control loop: ``submit()`` returns in <1 ms while grounding runs
      on a dedicated background worker thread (or via ``await ground_async(...)``).
    - Uses quantized 3D scene fingerprinting (1 cm grid) for cache hits across steady scenes while
      invalidating automatically whenever objects move.
    - Explicitly reports backend telemetry (``backend_used``, ``latency_ms``, ``is_neural_vlm``, ``repaired``).
    """

    def __init__(
        self,
        backend: VLMBackend | str | None = None,
        *,
        model_id: str | None = None,
        max_cache_size: int = 64,
        max_repairs: int = 1,
        camera_spec: CameraSpec | None = None,
    ) -> None:
        if isinstance(backend, VLMBackend):
            self.backend = backend
        else:
            self.backend = create_vlm_backend(backend, model_id=model_id)
        self.max_cache_size = max(1, int(max_cache_size))
        self.max_repairs = max(0, int(max_repairs))
        self.camera_spec = camera_spec or DEFAULT_SCENE_CFG.overhead_cam

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vlm-goal-grounder"
        )
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, GroundingResult] = OrderedDict()
        self._jobs: dict[str, GroundingJob] = {}
        self._latest_request_id: str | None = None
        self._latest_goal: SymbolicGoal | None = None
        self._cancelled_ids: set[str] = set()

    def _scene_fingerprint(
        self,
        user_prompt: str,
        scene_belief: SceneBelief,
        allowed_predicates: Sequence[str],
        goal_image_rgb: ImageInput | None = None,
    ) -> str:
        """Compute deterministic cache key quantized to 1 cm (plus goal-image hash) so changes invalidate cache."""
        norm_prompt = re.sub(r"\s+", " ", user_prompt.strip().lower())
        objs_sig = sorted(
            (
                o.id,
                o.obj_type,
                o.material,
                o.color,
                round(float(o.pose.pos[0]) * 100.0),
                round(float(o.pose.pos[1]) * 100.0),
                round(float(o.pose.pos[2]) * 100.0),
            )
            for o in scene_belief.objects
        )
        raw_key = json.dumps(
            {
                "p": norm_prompt,
                "preds": list(allowed_predicates),
                "be": self.backend.backend_name,
                "m": self.backend.model_id,
                "objs": objs_sig,
                "gimg": hash_goal_image(goal_image_rgb),
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]

    def ground_sync(
        self,
        user_prompt: str,
        scene_belief: SceneBelief,
        overhead_rgb: ImageInput | None = None,
        available_predicates: Sequence[str] | None = None,
        *,
        goal_image_rgb: ImageInput | None = None,
        use_cache: bool = True,
        camera_K: np.ndarray | None = None,
        camera_T_cam_world: np.ndarray | None = None,
        _stage_cb: Callable[[str], None] | None = None,
    ) -> GroundingResult:
        """Execute full SoM + goal-image analysis + VLM + validation synchronously."""
        t0 = time.perf_counter()
        allowed_preds, pred_arities = normalize_predicates(available_predicates)
        cache_key = self._scene_fingerprint(
            user_prompt, scene_belief, allowed_preds, goal_image_rgb=goal_image_rgb
        )

        goal_rgb_arr: np.ndarray | None = None
        if goal_image_rgb is not None:
            goal_rgb_arr = np.array(ensure_pil_image(goal_image_rgb, max_side=1024), dtype=np.uint8)

        if use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    telem = VLMTelemetry(
                        backend=cached.telemetry.backend,
                        model_id=cached.telemetry.model_id,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        is_neural_vlm=cached.telemetry.is_neural_vlm,
                        repaired=cached.telemetry.repaired,
                        repair_attempts=cached.telemetry.repair_attempts,
                        cache_hit=True,
                        prompt_tokens=0,
                        completion_tokens=0,
                        num_images=cached.telemetry.num_images,
                        warning=cached.telemetry.warning,
                    )
                    goal_copy = SymbolicGoal(
                        raw_text=user_prompt,
                        target_atoms=list(cached.goal.target_atoms),
                        avoid_objects=list(cached.goal.avoid_objects),
                        notes=cached.goal.notes,
                        backend_used=f"{telem.backend}:{telem.model_id}",
                        latency_ms=telem.latency_ms,
                        confidence=cached.goal.confidence,
                        goal_image_rgb=goal_rgb_arr if goal_rgb_arr is not None else cached.goal.goal_image_rgb,
                        slot_targets=dict(cached.goal.slot_targets),
                    )
                    return GroundingResult(
                        goal=goal_copy,
                        telemetry=telem,
                        som_overlay=cached.som_overlay,
                        goal_analysis=cached.goal_analysis,
                        validation_errors=[],
                        raw_vlm_text=cached.raw_vlm_text,
                    )

        # Stage 1: Set-of-Mark current scene overlay + Finished-scene Visual Goal Analysis
        som_overlay: SoMOverlayResult | None = None
        goal_analysis: VisualGoalAnalysis | None = None
        if (overhead_rgb is not None or goal_rgb_arr is not None) and _stage_cb:
            _stage_cb("RENDERING_SOM")
        if overhead_rgb is not None:
            som_overlay = render_som_overlay(
                overhead_rgb,
                scene_belief.objects,
                camera_K=camera_K,
                camera_T_cam_world=camera_T_cam_world,
                camera_spec=self.camera_spec,
            )
        if goal_rgb_arr is not None:
            goal_analysis = analyze_goal_image(
                goal_rgb_arr,
                scene_belief,
                current_rgb=overhead_rgb,
                user_prompt=user_prompt,
                camera_K=camera_K,
                camera_T_cam_world=camera_T_cam_world,
                camera_spec=self.camera_spec,
            )

        # Stage 2: Dual-input prompt + strict JSON schema + semantic validator
        system_prompt, prompt_text = build_goal_grounding_prompt(
            user_prompt,
            scene_belief,
            allowed_preds,
            pred_arities,
            som_overlay=som_overlay,
            goal_analysis=goal_analysis,
        )
        schema = build_goal_json_schema(allowed_preds)
        som_map = som_overlay.som_id_to_obj_id if som_overlay is not None else {}

        def _semantic_check(parsed: dict[str, Any]) -> list[str]:
            _, _, errs = validate_grounded_goal_payload(
                parsed,
                scene_belief,
                allowed_preds,
                pred_arities,
                som_id_to_obj_id=som_map,
                user_prompt=user_prompt,
            )
            return errs

        if _stage_cb:
            _stage_cb("QUERYING_VLM")

        images_list: list[np.ndarray] = []
        if som_overlay is not None:
            images_list.append(som_overlay.annotated_rgb)
        if goal_analysis is not None:
            images_list.append(goal_analysis.annotated_goal_rgb)
        images = images_list if images_list else None

        resp = self.backend.generate_json(
            prompt_text,
            system_prompt=system_prompt,
            images=images,
            json_schema=schema,
            semantic_validator=_semantic_check,
            max_repairs=self.max_repairs,
            max_new_tokens=512,
            temperature=0.0,
            metadata={
                "user_prompt": user_prompt,
                "scene_belief": scene_belief,
                "allowed_predicates": allowed_preds,
                "goal_analysis": goal_analysis,
                "local_parser_fn": local_rule_goal_parser,
            },
        )

        # Stage 3: Final validation & SymbolicGoal construction
        if _stage_cb:
            _stage_cb("VALIDATING")

        resolved_atoms: list[tuple[str, ...]] = []
        resolved_avoid: list[str] = []
        errors = list(resp.validation_errors)
        confidence = 0.0
        notes = ""

        if resp.parsed_json is not None:
            resolved_atoms, resolved_avoid, sem_errs = validate_grounded_goal_payload(
                resp.parsed_json,
                scene_belief,
                allowed_preds,
                pred_arities,
                som_id_to_obj_id=som_map,
                user_prompt=user_prompt,
            )
            for e in sem_errs:
                if e not in errors:
                    errors.append(e)
            confidence = float(resp.parsed_json.get("confidence", 0.0)) if not errors else 0.0
            notes = str(resp.parsed_json.get("reasoning", ""))

        backend_label = f"{resp.telemetry.backend}:{resp.telemetry.model_id}"
        if resp.telemetry.warning:
            notes = f"{notes} [{resp.telemetry.warning}]".strip()

        goal = SymbolicGoal(
            raw_text=user_prompt,
            target_atoms=resolved_atoms if not errors else [],
            avoid_objects=resolved_avoid if not errors else [],
            notes=notes,
            backend_used=backend_label,
            latency_ms=resp.telemetry.latency_ms,
            confidence=confidence,
            goal_image_rgb=goal_rgb_arr,
        )
        result = GroundingResult(
            goal=goal,
            telemetry=resp.telemetry,
            som_overlay=som_overlay,
            goal_analysis=goal_analysis,
            validation_errors=errors,
            raw_vlm_text=resp.raw_text,
        )

        if use_cache and not errors and goal.target_atoms:
            with self._lock:
                self._cache[cache_key] = result
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.max_cache_size:
                    self._cache.popitem(last=False)

        return result

    def submit(
        self,
        user_prompt: str,
        scene_belief: SceneBelief,
        overhead_rgb: ImageInput | None = None,
        available_predicates: Sequence[str] | None = None,
        *,
        goal_image_rgb: ImageInput | None = None,
        on_update: Callable[[GroundingJob], None] | None = None,
        use_cache: bool = True,
        camera_K: np.ndarray | None = None,
        camera_T_cam_world: np.ndarray | None = None,
    ) -> str:
        """Submit a non-blocking dual-input (text + optional finished-scene picture) grounding job (<1 ms)."""
        req_id = uuid.uuid4().hex[:12]
        now = time.monotonic()
        job = GroundingJob(
            request_id=req_id,
            prompt=user_prompt,
            state="QUEUED",
            submitted_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[req_id] = job
            self._latest_request_id = req_id

        def _notify(new_state: str) -> None:
            with self._lock:
                job.state = new_state
                job.updated_at = time.monotonic()
            if on_update is not None:
                try:
                    on_update(job)
                except Exception:
                    logger.exception("Error in grounding on_update callback")

        def _worker() -> None:
            with self._lock:
                if req_id in self._cancelled_ids:
                    job.state = "CANCELLED"
                    job.updated_at = time.monotonic()
                    return
            try:
                res = self.ground_sync(
                    user_prompt,
                    scene_belief,
                    overhead_rgb=overhead_rgb,
                    available_predicates=available_predicates,
                    goal_image_rgb=goal_image_rgb,
                    use_cache=use_cache,
                    camera_K=camera_K,
                    camera_T_cam_world=camera_T_cam_world,
                    _stage_cb=_notify,
                )
                with self._lock:
                    if req_id in self._cancelled_ids:
                        job.state = "CANCELLED"
                    elif res.validation_errors:
                        job.result = res
                        job.error = "; ".join(res.validation_errors)
                        job.state = "FAILED"
                    else:
                        job.result = res
                        job.state = "DONE"
                        self._latest_goal = res.goal
                    job.updated_at = time.monotonic()
            except Exception as exc:
                logger.exception("AsyncGoalGrounder worker failed for %s", req_id)
                with self._lock:
                    job.error = str(exc)
                    job.state = "FAILED"
                    job.updated_at = time.monotonic()
            if on_update is not None:
                try:
                    on_update(job)
                except Exception:
                    logger.exception("Error in final grounding on_update callback")

        if on_update is not None:
            try:
                on_update(job)
            except Exception:
                logger.exception("Error in initial grounding on_update callback")

        self._executor.submit(_worker)
        return req_id

    def poll(self, request_id: str | None = None) -> GroundingJob | None:
        """Non-blocking check of a submitted job (defaults to the most recent submission)."""
        with self._lock:
            rid = request_id or self._latest_request_id
            if rid is None:
                return None
            return self._jobs.get(rid)

    def get_latest_goal(self) -> SymbolicGoal | None:
        """Return the latest successfully grounded ``SymbolicGoal`` without blocking."""
        with self._lock:
            return self._latest_goal

    def cancel_pending(self) -> None:
        """Mark all unfinished queued jobs as cancelled (safe to call mid-motion)."""
        with self._lock:
            for rid, job in self._jobs.items():
                if not job.done:
                    self._cancelled_ids.add(rid)
                    job.state = "CANCELLED"
                    job.updated_at = time.monotonic()

    async def ground_async(
        self,
        user_prompt: str,
        scene_belief: SceneBelief,
        overhead_rgb: ImageInput | None = None,
        available_predicates: Sequence[str] | None = None,
        *,
        goal_image_rgb: ImageInput | None = None,
        use_cache: bool = True,
        camera_K: np.ndarray | None = None,
        camera_T_cam_world: np.ndarray | None = None,
    ) -> GroundingResult:
        """Awaitable non-blocking dual-input grounding for asyncio servers (e.g. FastAPI studio)."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.ground_sync(
                user_prompt,
                scene_belief,
                overhead_rgb=overhead_rgb,
                available_predicates=available_predicates,
                goal_image_rgb=goal_image_rgb,
                use_cache=use_cache,
                camera_K=camera_K,
                camera_T_cam_world=camera_T_cam_world,
            ),
        )

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
