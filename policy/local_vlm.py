"""Offline Local VLM Scene Reasoner (Qwen3-VL-4B-Instruct from `/weights/qwen3_vl/`) + Geometric Planner.

100% competition-compliant:
- Runs strictly offline (`local_files_only=True`, `HF_HUB_OFFLINE=1`), zero outbound network.
- Uses only judged-image packages (`torch`, `transformers`, `accelerate`, `PIL`, `cv2`, `numpy`) with PyTorch SDPA.
- When `/weights/qwen3_vl/` is present in the Hugging Face model snapshot, loads Qwen3-VL-4B-Instruct in BF16
  on the RTX PRO 6000 and runs a single Set-of-Mark (SoM) multi-view reasoning call at episode step 0 (~1.2 s
  out of the 90 s `/act` budget!) to understand ANY unknown hidden task instruction, ordering ("first X, then Y"),
  part-to-seat mapping, and decoy/blocker detection.
- Cross-validates every VLM plan against multi-view geometric goal-seat occupancy (`SceneAnalysis.goal_seats`),
  and falls back seamlessly to the geometric multi-view goal-diff + instruction composer when VLM weights are absent.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from policy.kinematics_safety import (
    ALL_SEAT_IDS,
    CAM_H,
    CAM_W,
    FIXTURE_SEATS_LOCAL,
    HOME_Q,
    cam_pose_and_fovy,
    project_world_to_cam,
    resolve_weights_dir,
    seat_world_pos,
)
from policy.perception import (
    DetectedCandidate,
    SceneAnalysis,
    _is_cyan_mask,
    _lab_delta_e,
    detect_leaning_bolts,
    tabletop_mask_for_view,
)


@dataclass
class PlannedPlacement:
    mark_id: int
    pick_pos: np.ndarray
    is_tall: bool
    est_kind: str  # "bolt" | "nut" | "washer" | "unknown"
    seat_id: str
    seat_pos: np.ndarray
    seat_kind: str  # "tray" | "hole_vertical" | "hex_pocket" | "washer_on_hole" | "washer_on_bolt"
    fixture_yaw: float
    is_blocker_clear: bool = False
    from_seat_id: str | None = None
    goal_pose: str = "default"  # "default" | "standing" (bolt upright on head, shank up)


def render_som_cur_right(cur_right: np.ndarray, candidates: list[DetectedCandidate]) -> Image.Image:
    """Draw crisp numbered Set-of-Mark `[1]..[K]` boxes on `images.right` for exact VLM grounding."""
    img = cur_right.copy()
    for c in candidates:
        x, y, w, h = c.bbox_right
        x0, y0 = max(0, x - 4), max(0, y - 4)
        x1, y1 = min(CAM_W - 1, x + w + 4), min(CAM_H - 1, y + h + 4)
        color = (255, 200, 0) if c.est_kind == "bolt" else (0, 235, 255)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        tag = f"[{c.mark_id}]"
        ty = max(18, y0 - 4)
        cv2.rectangle(img, (x0, ty - 16), (x0 + 30, ty + 2), color, -1)
        cv2.putText(img, tag, (x0 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 10, 10), 1, cv2.LINE_AA)
    return Image.fromarray(img, mode="RGB")


SEAT_SHORT: dict[str, str] = {
    "tray": "T",
    "bore_m16": "B16",
    "bore_m24": "B24",
    "bore_m30": "B30",
    "hex_m24": "H24",
    "hex_m30": "H30",
    "hex_m36": "H36",
}
SHORT_TO_SEAT: dict[str, str] = {v: k for k, v in SEAT_SHORT.items()}
SEAT_LEGEND = "T=tray, B16/B24/B30=small/medium/large round bore, H24/H30/H36=small/medium/large hex pocket"
GOAL_VIEW_ORDER: tuple[str, ...] = ("right", "left", "wrist")
_GOAL_VIEW_DESC = {
    "right": "right exterior camera, same viewpoint as Image 1",
    "left": "left exterior camera, opposite side of the table",
    "wrist": "wrist camera looking down at the fixture",
}
_CHANGE_COLOR = (255, 0, 255)


def _goal_change_contours(
    goal_img: np.ndarray,
    cur_img: np.ndarray | None,
    view: str,
    q: np.ndarray | None,
    max_regions: int = 8,
) -> list[np.ndarray]:
    """Outline tabletop regions that differ between the current and goal frame of the same camera."""
    if cur_img is None or cur_img.shape != goal_img.shape:
        return []
    de = _lab_delta_e(cv2.GaussianBlur(goal_img, (5, 5), 0), cv2.GaussianBlur(cur_img, (5, 5), 0))
    mask = (de > 22.0).astype(np.uint8) * 255
    h, w = goal_img.shape[:2]
    try:
        mask &= tabletop_mask_for_view(view, q=q if q is not None else HOME_Q, w=w, h=h)
    except (ValueError, AssertionError, cv2.error) as exc:
        print(f"[local_vlm] tabletop mask unavailable for goal.{view} ({exc})", flush=True)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Part-sized regions only: large blobs are the arm, people or lighting, not a moved fastener.
    max_area = 0.03 * w * h
    cnts = [c for c in cnts if 80.0 <= cv2.contourArea(c) <= max_area]
    cnts.sort(key=cv2.contourArea, reverse=True)
    return cnts[:max_regions]


def _labels_on_fixture(img: np.ndarray, uvs: list[tuple[int, int]], r: int = 10) -> bool:
    """True if most projected seat points sit on cyan fixture pixels (skips mis-projected `goal.wrist` poses)."""
    if not uvs:
        return False
    cyan = _is_cyan_mask(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    hits = sum(1 for u, v in uvs if cyan[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1].mean() >= 0.14)
    return hits * 2 >= len(uvs)


def render_goal_view(
    goal_img: np.ndarray,
    view: str,
    fixture_pose: tuple[float, float, float],
    cur_img: np.ndarray | None = None,
    q: np.ndarray | None = None,
) -> Image.Image:
    """Annotate a goal frame with projected fixture seat labels and outlines of what changed vs. the current frame."""
    img = goal_img.copy()
    h, w = img.shape[:2]
    cnts = _goal_change_contours(goal_img, cur_img, view, q)
    if cnts:
        cv2.drawContours(img, cnts, -1, _CHANGE_COLOR, 2, cv2.LINE_AA)
    fx, fy, fyaw = fixture_pose
    if view not in GOAL_VIEW_ORDER:
        return Image.fromarray(img, mode="RGB")
    p_cam, R_cam, fovy = cam_pose_and_fovy(view, q=q if q is not None else HOME_Q)
    pts_w = np.array([seat_world_pos(fx, fy, fyaw, sid) for sid in ALL_SEAT_IDS], dtype=np.float64)
    in_front = (-((pts_w - p_cam) @ R_cam)[:, 2]) > 0.05
    uvs = project_world_to_cam(pts_w, p_cam, R_cam, fovy, w=w, h=h)
    visible = [
        (sid, round(float(u)), round(float(v)))
        for sid, (u, v), ok in zip(ALL_SEAT_IDS, uvs, in_front)
        if ok and 10 <= round(float(u)) < w - 10 and 10 <= round(float(v)) < h - 10
    ]
    if not _labels_on_fixture(goal_img, [(u, v) for _, u, v in visible]):
        # The camera pose behind this frame is not the assumed one; wrong labels are worse than none.
        print(f"[local_vlm] goal.{view}: projected seats miss the cyan fixture, skipping seat labels", flush=True)
        visible = []
    for sid, ui, vi in visible:
        short = SEAT_SHORT.get(sid, sid)
        cv2.circle(img, (ui, vi), 4, (255, 70, 70), -1)
        cv2.putText(img, short, (ui + 5, vi - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, short, (ui + 5, vi - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    return Image.fromarray(img, mode="RGB")


def render_som_goal_seats(
    goal_right: np.ndarray,
    fx: float,
    fy: float,
    fyaw: float,
) -> Image.Image:
    """Annotate all 7 fixture seat IDs directly on `goal.right` so the VLM names exact seat IDs."""
    return render_goal_view(goal_right, "right", (fx, fy, fyaw))


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse the VLM JSON reply; salvage complete step objects if the reply was truncated or malformed."""
    text = re.sub(r"```(?:json)?", "", text.strip())
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    steps: list[dict[str, Any]] = []
    for frag in re.findall(r"\{[^{}]*\}", text):
        try:
            o = json.loads(frag)
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and "part_mark" in o:
            steps.append(o)
    return {"steps": steps} if steps else None


_PART_KINDS = ("bolt", "nut", "washer")
_DEST_RE = re.compile(
    r"\b(?:holes?|bores?|pockets?|recess(?:es)?|sockets?|trays?|tables?|fixtures?|slots?|seats?|shanks?|"
    r"through\s+it|into\s+it|onto\s+it|in\s+it|on\s+it)\b"
)
_DESTINATION_PREPOSITION_RE = re.compile(r"\b(?:into|onto|in|on|over|inside|through|to)\b")
_DESTINATION_NOUN_RE = re.compile(
    r"\b(?:trays?|holes?|bores?|hex(?:agonal)?\s+pockets?|pockets?|hex(?:agonal)?|recess(?:es)?|sockets?)\b"
)
_PART_KIND_RE = re.compile(r"\b(bolts?|screws?|nuts?|washers?)\b")
_PLACEMENT_VERB_RE = re.compile(r"\b(?:place|put|set|seat|insert|feed|move|slide|stack|press|fit|rest|hang|lay|drop|position|push|thread)\b")
_SEQ_SPLIT_RE = re.compile(
    r"\s*(?:[.;]|,?\s*\b(?:and\s+then|then|after\s+that|afterwards|next|finally|lastly|followed\s+by)\b)\s*"
)


def _split_instruction_clauses(instruction: str) -> list[str]:
    """Split a compound instruction into ordered single-action sub-instructions (execution order)."""
    inst = instruction.strip().lower()
    if not inst:
        return []
    inst = _reorder_clauses_chronological(inst.rstrip(". "))
    out: list[str] = []
    for part in _SEQ_SPLIT_RE.split(inst):
        part = re.sub(r"^(?:first(?:ly)?|and|then|,)\s+", "", part.strip(" ,")).strip(" ,")
        part = re.sub(r"\s+and$", "", part)
        if not part:
            continue
        comma_sub = [x.strip(" ,") for x in re.split(r",\s+", part) if x.strip(" ,")]
        and_sub = [x.strip(" ,") for x in re.split(r"\s+\band\b\s+", part) if x.strip(" ,")]
        if len(comma_sub) > 1 and all(_PART_KIND_RE.search(x) and _DESTINATION_PREPOSITION_RE.search(x) for x in comma_sub):
            out.extend(re.sub(r"^(?:and|then)\s+", "", x) for x in comma_sub)
        elif len(and_sub) > 1 and all(
            _PART_KIND_RE.search(x) and _DESTINATION_PREPOSITION_RE.search(x) for x in and_sub
        ):
            out.extend(and_sub)
        else:
            out.append(part)
    return out or [instruction.strip()]


def _size_from_text(text: str, target_type: str | None) -> str | None:
    has_small = bool(
        re.search(r"\b(?:small|smaller|smallest|little|tiny|short|shorter|narrow|narrower|narrowest)\b", text)
    )
    has_large = bool(re.search(r"\b(?:large|larger|largest|big|bigger|biggest|long|longer)\b", text))
    has_med = bool(re.search(r"\b(?:medium|middle|mid-sized)\b", text))
    # Never force a single size when one clause names multiple sizes (e.g. "the smaller bolt and the larger bolt")!
    if int(has_small) + int(has_large) + int(has_med) > 1:
        return None
    if has_small:
        return "small"
    if has_large:
        return "large"
    if has_med:
        return "medium"
    mm = re.search(r"\bm(16|24|30|36)\b", text)
    if mm:
        n = int(mm.group(1))
        if target_type == "hex_pocket":
            return {24: "small", 30: "medium", 36: "large"}.get(n)
        return {16: "small", 24: "medium", 30: "large"}.get(n)
    return None


def _clean_clause_text(clause: str) -> str:
    c = _strip_negated_clauses(clause.lower())
    c = re.sub(r"\b(?:from|out\s+of|off(?:\s+of)?)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}?(?:tray|table|bore|hole|pocket|fixture|seat|slot)s?\b", " ", c)
    c = re.sub(
        r"\b(?:(?:near(?:est)?|closest)\s+(?:to\s+)?(?:the|an?)|(?:next|nearest|closest)\s+to|beside|by\s+(?:the|an?))\s+"
        r"(?:(?:the|an?)\s+)?(?:[\w-]+\s+){0,2}?"
        r"(?:bolt|screw|nut|washer|tray|table|bore|hole|pocket|fixture|robot|base)s?\b",
        " ",
        c,
    )
    return c


def _part_kind_for_match(match: re.Match[str]) -> str:
    kind = match.group(1).rstrip("s")
    return "bolt" if kind == "screw" else kind


def _part_kinds_in(text: str) -> set[str]:
    return {_part_kind_for_match(match) for match in _PART_KIND_RE.finditer(text)}


def _clause_is_atomic(clause: str) -> bool:
    c = _clean_clause_text(clause)
    kinds = _part_kinds_in(c)
    prep = _DESTINATION_PREPOSITION_RE.search(c)
    moving = _part_kinds_in(c[: prep.start()] if prep else c)
    one_kind = len(kinds) == 1
    washer_before_bolt = kinds == {"washer", "bolt"} and moving == {"washer"} and not re.search(r"\band\b", c)
    destinations = (
        bool(re.search(r"\btrays?\b", c)),
        bool(re.search(r"\b(?:holes?|bores?)\b", c)),
        bool(re.search(r"\b(?:pockets?|hex|hexagonal|recess(?:es)?|sockets?)\b", c)),
    )
    return (one_kind or washer_before_bolt) and sum(destinations) <= 1


def _dest_size(clause: str, ttype: str | None) -> str | None:
    c = _clean_clause_text(clause)
    prep = _DESTINATION_PREPOSITION_RE.search(c)
    if not prep:
        return None
    tail = c[prep.end() :]
    destination = _DESTINATION_NOUN_RE.search(tail)
    size_text = tail[: destination.end()] if destination else tail
    part = _PART_KIND_RE.search(size_text)
    if part:
        size_text = size_text[: part.start()]
        size_text = re.sub(
            r"\b(?:small|smaller|smallest|little|tiny|short|shorter|narrow|narrower|narrowest|"
            r"large|larger|largest|big|bigger|biggest|long|longer|medium|middle|mid-sized|m(?:16|24|30|36))\s*$",
            "",
            size_text,
        )
    return _size_from_text(size_text, ttype)


def _destination_noun_count_after_first_preposition(clause: str) -> int:
    c = _clean_clause_text(clause)
    prep = _DESTINATION_PREPOSITION_RE.search(c)
    if not prep:
        return 0
    return sum(1 for _ in _DESTINATION_NOUN_RE.finditer(c[prep.end() :]))


def _clause_expectations(clause: str) -> dict[str, str]:
    """What a single sub-instruction explicitly asks for: moving part kind, destination type and size."""
    c = _clean_clause_text(clause)
    exp: dict[str, str] = {}
    part_matches = list(_PART_KIND_RE.finditer(c))
    prep = re.search(r"\b(?:into|onto|to|in|on|over|inside|through)\b", c)
    moving = _part_kinds_in(c[: prep.start()] if prep else c)
    if moving:
        first = next((match for match in part_matches if _part_kind_for_match(match) in moving), None)
    else:
        first = next(
            (match for match in part_matches if not re.match(r"['’]s\b", c[match.end() :])),
            None,
        )
        if first and prep and first.start() > prep.end():
            between_prep_and_part = c[prep.end() : first.start()]
            if not _PLACEMENT_VERB_RE.search(between_prep_and_part):
                first = None
    kind = _part_kind_for_match(first) if first else None
    if first and kind is not None and len(moving) <= 1:
        exp["kind"] = kind
    ttype: str | None = None
    if kind == "washer":
        if re.search(r"\b(?:holes?|bores?)\b", c):
            ttype = "washer_on_bore"
        elif re.search(r"\b(?:bolts?|shanks?)\b", c[first.end():] if first else c):
            ttype = "washer_on_bolt"
        elif "tray" in c:
            ttype = "tray"
    elif re.search(r"\b(?:hex\s+pockets?|pockets?|recess(?:es)?|sockets?|hexagonal)\b", c):
        ttype = "hex_pocket"
    elif re.search(r"\b(?:holes?|bores?)\b", c):
        ttype = "bore"
    elif "tray" in c:
        ttype = "tray"
    elif kind == "bolt" and re.search(r"\b(?:through|into\s+it)\b", c):
        ttype = "bore"
    if ttype:
        exp["target_type"] = ttype
    sz = _size_from_text(c, ttype)
    if sz:
        exp["size"] = sz
    return exp


def _vlm_incomplete(steps: list[dict[str, Any]] | None, clauses: list[str]) -> bool:
    action_clauses = [
        (clause_id, clause)
        for clause_id, clause in enumerate(clauses, 1)
        if _clause_expectations(clause).get("target_type")
    ]
    if not action_clauses:
        return False
    steps = steps or []
    clause_ids = [int(step.get("clause") or 0) for step in steps]
    if steps and all(clause_id == 0 for clause_id in clause_ids):
        return len(steps) < len(action_clauses)
    counts = {clause_id: clause_ids.count(clause_id) for clause_id, _ in action_clauses}
    for clause_id, clause in action_clauses:
        c = _clean_clause_text(clause)
        if re.search(r"\bthree\b", c):
            minimum = 3
        else:
            prep = _DESTINATION_PREPOSITION_RE.search(c)
            moving = _part_kinds_in(c[: prep.start()] if prep else c)
            multi = bool(
                re.search(r"\b(?:both|two|each|every|all)\b", c)
                or re.search(r"\b(?:bolts|nuts|washers|screws|parts)\b", c)
                or len(moving) >= 2
            )
            minimum = 2 if multi else 1
        if counts.get(clause_id, 0) < minimum:
            return True
    return False


def _candidate_geom_kind(c: DetectedCandidate) -> str:
    if c.est_kind in _PART_KINDS:
        return c.est_kind
    if c.is_tall or c.aspect >= 1.55:
        return "bolt"
    return "nut_or_washer"


def _kind_conflict(c: DetectedCandidate, kind: str | None) -> bool:
    """True when the 3D geometry of a candidate clearly contradicts the requested part kind."""
    if kind not in _PART_KINDS:
        return False
    g = _candidate_geom_kind(c)
    if kind == "bolt":
        return g != "bolt" and not c.is_tall and c.aspect < 1.4
    if g == "bolt":
        return True
    return (kind == "nut" and g == "washer") or (kind == "washer" and g == "nut")


def _describe_candidate(c: DetectedCandidate) -> str:
    g = _candidate_geom_kind(c)
    look = {
        "bolt": "elongated, bolt-like",
        "nut": "compact hex, nut-like",
        "washer": "thin flat ring, washer-like",
    }.get(g, "compact, nut or washer")
    extra = f"; currently seated in {SEAT_SHORT.get(c.from_seat_id, c.from_seat_id)}" if c.from_seat_id else ""
    return (
        f"[{c.mark_id}] {look}{' (standing upright)' if c.is_tall else ''}; size~{c.est_size_m * 1000:.0f}mm, "
        f"height~{c.est_height_m * 1000:.0f}mm; {c.dist_to_tray * 100:.0f}cm from tray, "
        f"{c.dist_to_robot * 100:.0f}cm from robot{extra}"
    )


_TARGET_FOR_KIND = {"bolt": ("bore", "tray", "table"), "nut": ("hex_pocket", "tray", "table"),
                    "washer": ("washer_on_bore", "washer_on_bolt", "tray", "table")}
_SEAT_TARGETS = {"T": ("tray",), "B": ("bore", "washer_on_bore"), "H": ("hex_pocket",)}
_SIZE_OF_SHORT = {"16": "small", "24": "medium", "30": "large"}
_SIZE_OF_HEX = {"24": "small", "30": "medium", "36": "large"}


def _seat_label_size(short: str) -> str | None:
    if short.startswith("B"):
        return _SIZE_OF_SHORT.get(short[1:])
    if short.startswith("H"):
        return _SIZE_OF_HEX.get(short[1:])
    return None


def _wants_standing_bolt_goal(instruction: str) -> bool:
    """Detect instructions asking to stand a bolt upright on its head (shank pointing UP, Zeus STANDING_ASKED)."""
    inst = instruction.lower()
    if any(kw in inst for kw in ("head-up", "head up", "shank down", "shank-down")):
        return False
    if any(
        kw in inst
        for kw in (
            "stand it upright",
            "stand the bolt",
            "upright on its head",
            "on its head",
            "standing on its head",
            "head down",
            "head-down",
            "shank up",
            "shank-up",
        )
    ):
        return True
    # "upright in the tray" / "standing in the tray" (excludes "washer on the standing bolt" & "bolt into the hole")
    if "tray" in inst and re.search(r"\b(?:upright|standing|stand)\b", inst) and "washer" not in inst:
        return True
    return False


def _wants_washer_on_bolt(instruction: str) -> bool:
    """Detect instructions asking to stack/place a washer onto a standing bolt on the table."""
    inst = instruction.lower()
    if "washer" not in inst:
        return False
    if any(kw in inst for kw in ("hole", "bore", "tray", "pocket")):
        return False
    return any(
        kw in inst
        for kw in ("standing bolt", "upright bolt", "around the shank", "onto the standing", "bolt head", "on the bolt")
    )


def _strip_negated_clauses(inst: str) -> str:
    """Remove negated / decoy exclusion clauses (`leave X out`, `keep Y empty`, `do not ...`) before parsing goals."""
    cleaned = re.sub(
        r"\b(?:leave|keep)\s+[^.,;]{1,45}\b(?:out|empty|alone|untouched|on the table)\b",
        " ",
        inst,
    )
    cleaned = re.sub(r"\b(?:do\s+not|don'?t|never)\s+[^.,;]{1,50}", " ", cleaned)
    return cleaned


def _reorder_clauses_chronological(inst: str) -> str:
    """Normalize reverse-order English (`B after A`, `before B, do A`, `B, but first A`) into execution order."""
    # Pattern: "<B>, but first <A>" -> "<A>, then <B>"
    m = re.match(r"^\s*(.+?)[,;]\s*but\s+first\s+(.+)$", inst)
    if m:
        return f"{m.group(2).strip()}, then {m.group(1).strip()}"
    # Pattern: "before <B>, <A>" -> "<A>, then <B>"
    m = re.match(r"^\s*before\s+(.+?)[,;]\s+(.+)$", inst)
    if m:
        return f"{m.group(2).strip()}, then {m.group(1).strip()}"
    # Pattern: "<B> after <A>" (when `after` is NOT at the start of the sentence)
    m = re.match(r"^\s*(.+?)\s+after\s+(.+)$", inst)
    forward_seq = m is not None and (
        re.match(r"(?:that|this)\b\s*[,;]?\s*$|(?:that|this)\s*[,;]", m.group(2)) is not None
        or (re.match(r"(?:that|this)\b", m.group(2)) is not None and re.search(r"(?:[,;.]|\band)\s*$", m.group(1)) is not None)
    )
    if m and not forward_seq and not m.group(1).strip().startswith(("first", "after")):
        return f"{m.group(2).strip()}, then {m.group(1).strip()}"
    return inst


def _detect_instruction_seat_order(instruction: str) -> list[tuple[str, str]]:
    """Extract ordered `(seat_id_or_tag, out_kind)` targets in the exact chronological order mentioned in `instruction`.

    Handles negation (`leave ... out`, `keep ... empty`), reverse-order clauses (`after`, `before`, `but first`),
    and deduplicates by specific `(seat_id, out_kind)` so multi-bolt, multi-nut, and stacked goals all stay intact!
    """
    inst = _reorder_clauses_chronological(_strip_negated_clauses(instruction.lower()))
    if _wants_washer_on_bolt(inst):
        return [("table_target", "washer_on_bolt")]
    # Strip source-referent phrases (`near/nearer/nearest/closest/farther/farthest to/from the tray|robot|fixture`) BEFORE matching destination seats!
    inst_dest = re.sub(
        r"\b(?:near(?:er|est)?|closest|far(?:ther|thest)?|furth(?:er|est))\s+(?:to\s+|from\s+)?(?:the\s+)?(?:tray|robot|fixture|base)\b",
        " ",
        inst,
    )

    mentions: list[tuple[int, str, str]] = []
    # Explicit washer-over-hole stack ("washer ... over/on ... hole/bore")
    m_wh = re.search(r"\bwasher\b.{0,45}\b(?:largest|big|m30|medium|m24|small|m16|round)?\s*(?:round\s+)?(?:hole|bore)\b", inst_dest)
    if m_wh:
        seg = m_wh.group(0)
        wsid = "bore_m30" if any(k in seg for k in ("largest", "big", "m30")) else ("bore_m24" if any(k in seg for k in ("medium", "m24")) else "bore_m16")
        mentions.append((m_wh.start(), wsid, "washer_on_hole"))

    has_pocket_word = bool(re.search(r"\b(?:pockets?|hex|hexagonal)\b", inst_dest))
    has_bore_word = bool(re.search(r"\b(?:holes?|bores?)\b", inst_dest))
    patterns: list[tuple[str, str, str]] = [
        (r"\b(?:m36|largest|biggest)\s+(?:hex\s+)?(?:nuts?|pockets?)\b", "hex_m36", "hex_pocket"),
        (r"\b(?:m24|smallest|small)\s+(?:hex\s+)?(?:nuts?|pockets?)\b", "hex_m24", "hex_pocket"),
        (r"\b(?:m30|medium)\s+(?:hex\s+)?(?:nuts?|pockets?)\b", "hex_m30", "hex_pocket"),
        (r"\b(?:smaller|shorter|small|m16)\s+(?:of\s+the\s+two\s+)?(?:bolts?|holes?|bores?)\b", "bore_m16", "hole_vertical"),
        (r"\b(?:m24|medium|middle)\s+(?:bolts?|holes?|bores?)\b", "bore_m24", "hole_vertical"),
        (r"\b(?:m30|larger|longer|big|biggest|largest)\s+(?:bolts?|holes?|bores?)\b", "bore_m30", "hole_vertical"),
        (r"\btray\b", "tray", "tray"),
    ]
    seen_pairs: set[tuple[str, str]] = {(s, k) for _, s, k in mentions}
    has_wh = any(k == "washer_on_hole" for _, _, k in mentions)
    for pat, sid, kind in patterns:
        if kind == "hex_pocket" and not has_pocket_word:
            continue
        if kind == "hole_vertical" and not has_bore_word:
            continue
        if has_wh and kind == "hole_vertical" and "bolt" not in inst_dest:
            continue
        m = re.search(pat, inst_dest)
        if m and (sid, kind) not in seen_pairs:
            mentions.append((m.start(), sid, kind))
            seen_pairs.add((sid, kind))

    # Generic single-mention fallbacks ONLY if no sized mention of that kind already matched
    if not any(k == "hex_pocket" for _, _, k in mentions):
        m = re.search(r"\b(?:hex\s+pockets?|hexagonal\s+pockets?|pockets?)\b", inst_dest)
        if m:
            mentions.append((m.start(), "hex_m30", "hex_pocket"))
    if not any(k == "hole_vertical" for _, _, k in mentions):
        if (not has_wh) or ("bolt" in inst_dest):
            m = re.search(r"\b(?:insert\s+the\s+bolt|bolt\s+through|round\s+holes?|holes?|bores?)\b", inst_dest)
            if m:
                # If washer_on_hole already picked a bore (e.g. bore_m30), share that bore for the bolt!
                wh_sid = next((s for _, s, k in mentions if k == "washer_on_hole"), "bore_m16")
                mentions.append((m.start(), wh_sid, "hole_vertical"))

    mentions.sort(key=lambda x: x[0])
    return [(sid, kind) for _, sid, kind in mentions]


class LocalVLMReasoner:
    """Offline local Qwen3-VL reasoner with strict geometric cross-validation and deterministic fallback."""

    def __init__(self) -> None:
        self.model: Any = None
        self.processor: Any = None
        self.model_dir: Path | None = None
        self.is_neural_vlm: bool = False

    def load(self, weights_dir: Path | None = None) -> None:
        """Load offline Qwen3-VL from `/weights/qwen3_vl` (or `/weights/vlm`) if present."""
        import os

        if os.environ.get("RC_DISABLE_VLM", "").strip().lower() in ("1", "true", "yes"):
            print("[local_vlm] disabled via RC_DISABLE_VLM=1; using multi-view geometric goal composer", flush=True)
            return
        wdir = weights_dir or resolve_weights_dir()
        for sub in ("qwen3_vl", "qwen3_vl_4b", "vlm"):
            cand = wdir / sub
            if cand.is_dir() and (cand / "config.json").is_file():
                self.model_dir = cand
                break
        if self.model_dir is None:
            print(f"[local_vlm] no offline VLM folder under {wdir}; using multi-view geometric goal composer", flush=True)
            return

        t0 = time.perf_counter()
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
            self.processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
            load_kw: dict[str, Any] = {
                "local_files_only": True,
                "attn_implementation": "sdpa",
                "device_map": "auto" if torch.cuda.is_available() else "cpu",
            }
            if torch.cuda.is_available():
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if total_gb < 12.0:
                    # Leave headroom for EGL + activations on 8 GB local dev GPUs (judged RTX PRO 6000 has 96 GB!)
                    load_kw["max_memory"] = {0: f"{max(2, int(total_gb - 3.5))}GiB", "cpu": "24GiB"}
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), dtype=dtype, **load_kw)
            except TypeError:
                self.model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), torch_dtype=dtype, **load_kw)
            self.model.eval()
            self.is_neural_vlm = True
            print(
                f"[local_vlm] loaded offline VLM from {self.model_dir} in {time.perf_counter() - t0:.2f}s (sdpa, {dtype})",
                flush=True,
            )
        except Exception as exc:
            self.model = None
            self.processor = None
            self.is_neural_vlm = False
            print(f"[local_vlm] offline VLM load fallback ({exc}); using multi-view geometric goal composer", flush=True)

    def _build_vlm_messages(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
        clauses: list[str],
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Interleave every image with its own caption so Qwen3-VL knows exactly which view/state it is looking at."""
        content: list[dict[str, Any]] = []
        images: list[Image.Image] = []

        def _add(caption: str, img: Image.Image) -> None:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image", "image": img})
            images.append(img)

        _add(
            f"Image 1 - CURRENT scene, right camera. Every movable part has a numbered box [1]..[{len(analysis.candidates)}].",
            render_som_cur_right(cur_imgs["right"], analysis.candidates),
        )
        for view in GOAL_VIEW_ORDER:
            if view not in goal_imgs:
                continue
            _add(
                f"Image {len(images) + 1} - GOAL scene (desired final state), {_GOAL_VIEW_DESC[view]}. "
                f"Fixture seats are labelled ({SEAT_LEGEND}); magenta outlines are hints of what changed vs. the current scene (they can include the arm or people; trust the parts).",
                render_goal_view(goal_imgs[view], view, analysis.fixture_pose, cur_imgs.get(view), HOME_Q),
            )
        n_goal = len(images) - 1

        cand_lines = "\n".join(_describe_candidate(c) for c in analysis.candidates) or "(none detected)"
        clause_lines = "\n".join(f"{i}. {c}" for i, c in enumerate(clauses, start=1))
        cv_seen: list[str] = []
        for e in analysis.goal_seats:
            if e.score >= 0.85:
                lbl = "washer on standing bolt (table)" if e.kind == "washer_on_bolt" else SEAT_SHORT.get(e.seat_id, e.seat_id)
                if lbl not in cv_seen:
                    cv_seen.append(lbl)
        goal_refs = f"Images 2-{n_goal + 1}" if n_goal > 1 else "Image 2"
        content.append(
            {
                "type": "text",
                "text": (
                    f"Instruction: {instruction}\n"
                    f"Sub-instructions in execution order:\n{clause_lines}\n"
                    f"Movable parts in Image 1:\n{cand_lines}\n"
                    f"Geometric check found these seats filled in the goal: [{', '.join(cv_seen) or 'unknown'}].\n"
                    "Task: for every part that must move, look at the goal images to see WHERE that part ends up "
                    "(which labelled seat or tray, and its pose), then output one step per moved part in execution order.\n"
                    "For each step: first copy which sub-instruction it serves, then name the part kind that sub-instruction "
                    "talks about, then pick the mark [k] in Image 1 whose shape matches that kind and size, then the seat "
                    f"label where {goal_refs} show it."
                ),
            }
        )
        system = (
            "You are the perception planner of a UR12e robot arm on a tabletop with a cyan fixture "
            "(round bores, hex pockets, a tray) and loose bolts, nuts and washers.\n"
            "The GOAL images are the ground truth for where each part must end up; the instruction tells you which "
            "parts, their order, and which parts to leave alone. Use both: never plan a placement that the goal images "
            "contradict, and never skip a part that visibly moved into a seat in the goal images.\n"
            "Keep parts separate: a bolt is elongated, a nut is a compact hexagon, a washer is a thin flat ring. Never "
            "assign one sub-instruction's part or seat to another, and never use the same mark twice.\n"
            "Rules:\n"
            "- target_type: 'bore' = bolt in a round hole, 'hex_pocket' = nut in a hex pocket, 'washer_on_bore' = washer "
            "over a round hole, 'washer_on_bolt' = washer around a standing bolt shank, 'tray' = fixture tray, "
            "'table' = elsewhere on the table.\n"
            "- goal_seat: the seat label from the goal images (T, B16, B24, B30, H24, H30, H36), 'TABLE', or 'NONE'.\n"
            "- size: small/medium/large of the destination seat, or 'any'.\n"
            "- 'nearest/closest to the tray' = smallest distance from tray; 'nearest/closest to the robot' = smallest "
            "distance from robot.\n"
            "- Negations ('leave X out', 'keep Y empty', 'do not', 'only'): exclude those parts/seats and list "
            "untouched marks in ignored_marks.\n"
            "- goal_pose='standing' ONLY when a bolt must stand upright on its head (shank up); otherwise 'default'.\n"
            "Return ONLY compact JSON, no markdown:\n"
            '{"steps": [{"clause": <int>, "kind": "bolt"|"nut"|"washer", "part_mark": <int>, '
            '"target_type": "bore"|"hex_pocket"|"tray"|"washer_on_bore"|"washer_on_bolt"|"table", '
            '"goal_seat": "<label>", "size": "small"|"medium"|"large"|"any", "goal_pose": "default"|"standing"}], '
            '"ignored_marks": [<int>]}'
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        return messages, images

    @staticmethod
    def _clean_vlm_steps(parsed: dict[str, Any], analysis: SceneAnalysis, n_clauses: int) -> list[dict[str, Any]]:
        valid_marks = {c.mark_id for c in analysis.candidates}
        valid_types = {"bore", "hex_pocket", "tray", "washer_on_bore", "washer_on_bolt", "table"}
        steps_clean: list[dict[str, Any]] = []
        for item in parsed.get("steps") or []:
            if not isinstance(item, dict):
                continue
            try:
                mk = int(item.get("part_mark", -1))
            except (TypeError, ValueError):
                mk = -1
            try:
                clause = int(item.get("clause", 0))
            except (TypeError, ValueError):
                clause = 0
            ttype = str(item.get("target_type", item.get("seat", ""))).strip().lower()
            seat_lbl = str(item.get("goal_seat", "")).strip().upper().replace("BORE_M", "B").replace("HEX_M", "H")
            if seat_lbl == "TRAY":
                seat_lbl = "T"
            if ttype.startswith("bore_"):
                ttype = "bore"
            elif ttype.startswith("hex_"):
                ttype = "hex_pocket"
            elif ttype in ("washer_on_hole", "washer_on_bore_hole"):
                ttype = "washer_on_bore"
            elif ttype.upper() in SHORT_TO_SEAT:
                seat_lbl = seat_lbl or ttype.upper()
                ttype = _SEAT_TARGETS[ttype.upper()[0]][0]
            gpose = str(item.get("goal_pose", "default")).strip().lower()
            if gpose not in ("default", "standing"):
                gpose = "default"
            if mk in valid_marks and ttype in valid_types:
                steps_clean.append(
                    {
                        "part_mark": mk,
                        "kind": str(item.get("kind", "unknown")).strip().lower(),
                        "target_type": ttype,
                        "size": str(item.get("size", "any")).strip().lower(),
                        "goal_pose": gpose,
                        "goal_seat": seat_lbl if seat_lbl in SHORT_TO_SEAT else None,
                        "clause": clause if 1 <= clause <= n_clauses else 0,
                    }
                )
        return steps_clean

    def _reconcile_vlm_steps(
        self,
        steps: list[dict[str, Any]],
        analysis: SceneAnalysis,
        clauses: list[str],
        inst_low: str,
    ) -> list[dict[str, Any]]:
        """Bind each VLM step to its sub-instruction and to a geometrically consistent, unused part mark."""
        cand_by_mark = {c.mark_id: c for c in analysis.candidates}
        used: set[int] = set()
        out: list[dict[str, Any]] = []
        clause_counts: dict[int, int] = {}
        for step in steps:
            clause_id = int(step.get("clause") or 0)
            clause_counts[clause_id] = clause_counts.get(clause_id, 0) + 1
        for st in steps:
            st = dict(st)
            clause_id = int(st.get("clause") or 0)
            clause_txt = clauses[clause_id - 1] if 1 <= clause_id <= len(clauses) else inst_low
            exp = _clause_expectations(clause_txt) if clause_txt else {}
            atomic = bool(clause_txt) and _clause_is_atomic(clause_txt)
            vlm_kind = st.get("kind")
            want_kind = exp.get("kind") if atomic else None
            if want_kind is None and vlm_kind in _PART_KINDS:
                want_kind = vlm_kind
            ttype = st["target_type"]
            exp_type = exp.get("target_type")
            compatible_types = _TARGET_FOR_KIND.get(want_kind, ())
            if atomic and exp_type in compatible_types:
                ttype = exp_type
            elif want_kind and ttype not in compatible_types:
                seat_lbl = st.get("goal_seat")
                seat_types = _SEAT_TARGETS.get(seat_lbl[0], ()) if seat_lbl else ()
                ttype = next(
                    (seat_type for seat_type in seat_types if seat_type in compatible_types),
                    exp_type if exp_type in compatible_types else compatible_types[0],
                )
            st["target_type"] = ttype
            dest_size = (
                _dest_size(clause_txt, ttype)
                if clause_txt
                and (
                    clause_counts.get(clause_id, 0) == 1
                    or _destination_noun_count_after_first_preposition(clause_txt) == 1
                )
                else None
            )
            if dest_size:
                st["size"] = dest_size
            seat_lbl = st.get("goal_seat")
            if seat_lbl and ttype not in _SEAT_TARGETS.get(seat_lbl[0], ()):
                seat_lbl = None
            lbl_size = _seat_label_size(seat_lbl) if seat_lbl else None
            labelled_seat = SHORT_TO_SEAT.get(seat_lbl or "")
            goal_seat_ids = {ev.seat_id for ev in analysis.goal_seats}
            if seat_lbl and dest_size and lbl_size and lbl_size != dest_size and labelled_seat not in goal_seat_ids:
                seat_lbl = None
            elif lbl_size:
                st["size"] = lbl_size
            st["goal_seat"] = seat_lbl
            if want_kind:
                st["kind"] = want_kind

            mk = st["part_mark"]
            c = cand_by_mark.get(mk)
            clause_txt = clause_txt.lower()
            seat_sid_est = SHORT_TO_SEAT.get(seat_lbl or "", "tray")
            seat_kind_est = {"bore": "hole_vertical", "hex_pocket": "hex_pocket", "washer_on_bore": "washer_on_hole",
                             "washer_on_bolt": "washer_on_bolt"}.get(ttype, "tray")
            if seat_sid_est == "tray" and ttype == "bore":
                seat_sid_est = {"small": "bore_m16", "medium": "bore_m24", "large": "bore_m30"}.get(st.get("size", ""), "bore_m16")
            elif seat_sid_est == "tray" and ttype == "hex_pocket":
                seat_sid_est = {"small": "hex_m24", "medium": "hex_m30", "large": "hex_m36"}.get(st.get("size", ""), "hex_m30")

            # Honor explicit spatial selection for bolts, whose geometry separates them from other part kinds.
            alts_pool = [x for x in analysis.candidates if x.mark_id not in used]
            spatial_mismatch = False
            has_spatial = bool(
                re.search(r"\b(?:near(?:er|est)?|closest|far(?:ther|thest)?|furth(?:er|est))\b", clause_txt)
                and not re.search(
                    r"\b(?:not|except|excluding|other\s+than)\s+(?:the\s+)?"
                    r"(?:near(?:er|est)?|closest|far(?:ther|thest)?|furth(?:er|est))\b",
                    clause_txt,
                )
            )
            if (
                want_kind == "bolt"
                and has_spatial
                and c is not None
                and mk not in used
                and not _kind_conflict(c, want_kind)
                and len(alts_pool) >= 2
            ):
                same_k = [x for x in alts_pool if not _kind_conflict(x, want_kind)] if want_kind else alts_pool
                if len(same_k) >= 2:
                    best_spatial, _ = self._pick_best_candidate_for_seat(same_k, seat_sid_est, seat_kind_est, clause_txt)
                    spatial_mismatch = best_spatial.mark_id != mk

            if c is None or mk in used or _kind_conflict(c, want_kind) or spatial_mismatch:
                alts = [x for x in analysis.candidates if x.mark_id not in used and x.mark_id != mk]
                if want_kind:
                    alts = [x for x in alts if not _kind_conflict(x, want_kind)]
                    exact = [x for x in alts if _candidate_geom_kind(x) == want_kind]
                    alts = exact or alts
                if alts:
                    best, _ = self._pick_best_candidate_for_seat(alts, seat_sid_est, seat_kind_est, clause_txt)
                    why_r = "spatial referent" if spatial_mismatch else f"match '{want_kind}'"
                    print(f"[local_vlm] remapped step mark [{mk}] -> [{best.mark_id}] ({why_r})", flush=True)
                    st["part_mark"] = best.mark_id
                elif mk in used or c is None:
                    print(f"[local_vlm] dropped step reusing mark [{mk}]", flush=True)
                    continue
            used.add(st["part_mark"])
            out.append(st)
        return sorted(out, key=lambda step: step["clause"] if step["clause"] > 0 else float("inf"))

    def _query_neural_vlm(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
    ) -> list[dict[str, Any]] | None:
        if not self.is_neural_vlm or self.model is None or self.processor is None:
            return None
        if "right" not in cur_imgs or "right" not in goal_imgs or not analysis.candidates:
            return None

        clauses = _split_instruction_clauses(instruction)
        messages, images = self._build_vlm_messages(cur_imgs, goal_imgs, analysis, instruction, clauses)
        n_steps = max(len(analysis.candidates), len(clauses), 1)
        max_new = min(640, 128 + 72 * n_steps)
        try:
            text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[text_in],
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            parsed = _extract_json_object(raw_text)
            if parsed:
                steps_clean = self._clean_vlm_steps(parsed, analysis, len(clauses))
                steps_clean = self._reconcile_vlm_steps(steps_clean, analysis, clauses, instruction.lower())
                if steps_clean:
                    print(f"[local_vlm] semantic plan={steps_clean} (clauses={clauses})", flush=True)
                    return steps_clean
            print(f"[local_vlm] unusable VLM reply: {raw_text[:240]!r}", flush=True)
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[local_vlm] neural VLM step skipped ({exc}); using geometric composer", flush=True)
        return None

    def _resolve_cv_seat_for_target_type(
        self,
        ttype: str,
        size_hint: str,
        analysis: SceneAnalysis,
        used_seat_pairs: set[tuple[str, str]],
        instruction_low: str,
        pref_seat: str | None = None,
        reserved_seats: frozenset[str] = frozenset(),
    ) -> tuple[str, np.ndarray, str]:
        """Map semantic `target_type` to the EXACT 3D CV-verified seat without duplicating same-kind seats.

        `pref_seat` is the seat the VLM read off the labelled goal images; it wins among CV-verified seats of the
        right kind, and over the default size ordering when CV missed that seat.
        """
        fx, fy, fyaw = analysis.fixture_pose
        # Desired CV seat kind
        if ttype in ("bore", "washer_on_bore"):
            cv_kind = "hole_vertical"
            out_kind = "washer_on_hole" if ttype == "washer_on_bore" else "hole_vertical"
        elif ttype == "hex_pocket":
            cv_kind = "hex_pocket"
            out_kind = "hex_pocket"
        elif ttype in ("washer_on_bolt", "table"):
            tbl = next((e for e in analysis.goal_seats if e.seat_id == "table_target"), None)
            if tbl is not None:
                is_wob = (ttype == "washer_on_bolt") or (tbl.kind == "washer_on_bolt") or _wants_washer_on_bolt(instruction_low)
                return "table_target", tbl.world_pos.copy(), ("washer_on_bolt" if is_wob else "tray")
            if ttype == "washer_on_bolt" or _wants_washer_on_bolt(instruction_low):
                wob = next((e for e in analysis.goal_seats if e.kind == "washer_on_bolt"), None)
                if wob is not None:
                    return wob.seat_id, wob.world_pos.copy(), "washer_on_bolt"
                standing = [
                    c for c in analysis.candidates if c.is_tall and _candidate_geom_kind(c) == "bolt"
                ]
                if len(standing) == 1:
                    return "table_target", standing[0].pos_world.copy(), "washer_on_bolt"
            return "tray", seat_world_pos(fx, fy, fyaw, "tray"), "tray"
        else:
            cv_kind = "tray"
            out_kind = "tray"

        # 1. Pick among CV-detected filled seats of this exact kind not already assigned for `(seat_id, out_kind)`.
        #    (`washer_on_hole` and `hole_vertical` have distinct `out_kind`, so a stacked washer+bolt CAN share one bore,
        #    while two `hole_vertical` bolts or two `hex_pocket` nuts NEVER reuse the same seat!)
        matches = [
            e for e in analysis.goal_seats
            if e.kind == cv_kind
            and e.seat_id != "table_target"
            and (out_kind == "tray" or (e.seat_id, out_kind) not in used_seat_pairs)
        ]
        pref_ok = (
            pref_seat in FIXTURE_SEATS_LOCAL
            and FIXTURE_SEATS_LOCAL[pref_seat]["kind"] == cv_kind
            and (out_kind == "tray" or (pref_seat, out_kind) not in used_seat_pairs)
        )
        if matches:
            if pref_ok:
                hit = next((e for e in matches if e.seat_id == pref_seat), None)
                if hit is not None:
                    return hit.seat_id, hit.world_pos.copy(), out_kind
                if cv_kind != "tray" and all(e.seat_id in reserved_seats for e in matches):
                    # Every CV-detected seat of this kind is labelled for another step; trust this step's goal label.
                    return pref_seat, seat_world_pos(fx, fy, fyaw, pref_seat), out_kind
            if len(matches) >= 2 and cv_kind in ("hole_vertical", "hex_pocket"):
                pref_map = {
                    ("hole_vertical", "small"): "bore_m16",
                    ("hole_vertical", "medium"): "bore_m24",
                    ("hole_vertical", "large"): "bore_m30",
                    ("hex_pocket", "small"): "hex_m24",
                    ("hex_pocket", "medium"): "hex_m30",
                    ("hex_pocket", "large"): "hex_m36",
                }
                pref = pref_map.get((cv_kind, size_hint))
                if pref is not None:
                    hit = next((e for e in matches if e.seat_id == pref), None)
                    if hit is not None:
                        return hit.seat_id, hit.world_pos.copy(), out_kind
                if size_hint == "small":
                    best = min(matches, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"])
                    return best.seat_id, best.world_pos.copy(), out_kind
                if size_hint == "large":
                    best = max(matches, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"])
                    return best.seat_id, best.world_pos.copy(), out_kind
            best = matches[0]
            return best.seat_id, best.world_pos.copy(), out_kind

        # 1b. If VLM hallucinated a target category with ZERO CV evidence (e.g. 'hex_pocket' when ONLY 'tray' or
        # 'washer_on_bolt' filled!), snap to the strongest unused CV-verified filled seat!
        used_sids = {s for s, _ in used_seat_pairs}
        alt_cv = [e for e in analysis.goal_seats if e.score >= 1.2 and e.seat_id not in used_sids]
        if alt_cv and not (
            (cv_kind == "hole_vertical" and any(w in instruction_low for w in ("hole", "bore")))
            or (cv_kind == "hex_pocket" and any(w in instruction_low for w in ("pocket", "hex")))
            or (cv_kind == "tray" and "tray" in instruction_low)
        ):
            fb = alt_cv[0]
            fb_kind = fb.kind if fb.kind == "washer_on_bolt" else ("tray" if fb.seat_id == "table_target" else fb.kind)
            print(f"[local_vlm] 3D CV override: no {cv_kind} filled, snapped -> {fb.seat_id} ({fb_kind}, score={fb.score:.1f})", flush=True)
            return fb.seat_id, fb.world_pos.copy(), fb_kind

        # 2. Fallback if CV missed a recessed seat: VLM goal-image seat label, then size hint + instruction cues
        if pref_ok and cv_kind in ("hole_vertical", "hex_pocket"):
            return pref_seat, seat_world_pos(fx, fy, fyaw, pref_seat), out_kind
        if cv_kind == "hole_vertical":
            explicit_size = size_hint in ("small", "medium", "large")
            if (
                not explicit_size
                and re.search(r"\bm30\b", instruction_low)
                and ("bore_m30", out_kind) not in used_seat_pairs
            ):
                order = ("bore_m30", "bore_m24", "bore_m16")
            elif not explicit_size and re.search(r"\bm24\b", instruction_low):
                order = ("bore_m24", "bore_m16", "bore_m30")
            elif size_hint == "large":
                order = ("bore_m30", "bore_m24", "bore_m16")
            elif size_hint == "medium":
                order = ("bore_m24", "bore_m16", "bore_m30")
            else:
                order = ("bore_m16", "bore_m24", "bore_m30")
            sid = next((s for s in order if (s, out_kind) not in used_seat_pairs), order[0])
        elif cv_kind == "hex_pocket":
            explicit_size = size_hint in ("small", "medium", "large")
            if not explicit_size and re.search(r"\bm36\b", instruction_low):
                order = ("hex_m36", "hex_m30", "hex_m24")
            elif not explicit_size and re.search(r"\bm24\b", instruction_low):
                order = ("hex_m24", "hex_m30", "hex_m36")
            elif size_hint == "large":
                order = ("hex_m36", "hex_m30", "hex_m24")
            elif size_hint == "small":
                order = ("hex_m24", "hex_m30", "hex_m36")
            else:
                order = ("hex_m30", "hex_m24", "hex_m36")
            sid = next((s for s in order if (s, out_kind) not in used_seat_pairs), order[0])
        else:
            sid = "tray"
        return sid, seat_world_pos(fx, fy, fyaw, sid), out_kind

    @staticmethod
    def _pick_best_candidate_for_seat(
        rem_cands: list[DetectedCandidate],
        sid: str,
        skind: str,
        inst_low: str,
    ) -> tuple[DetectedCandidate, str]:
        """Match remaining candidates to a physical seat using spatial referents, shape, & metric 3D size."""
        target_mm = float(FIXTURE_SEATS_LOCAL.get(sid, {}).get("part_size_mm", 55.0))
        wants_near_tray = bool(re.search(r"\b(?:near(?:er|est)?|closest)\b.{0,22}\btray\b", inst_low))
        wants_far_tray = bool(re.search(r"\b(?:far(?:ther|thest)?|furth(?:er|est))\b.{0,22}\btray\b", inst_low))
        wants_near_robot = bool(re.search(r"\b(?:near(?:er|est)?|closest)\b.{0,22}\b(?:robot|base|arm)\b", inst_low))
        wants_far_robot = bool(re.search(r"\b(?:far(?:ther|thest)?|furth(?:er|est))\b.{0,22}\b(?:robot|base|arm)\b", inst_low))
        if skind in ("washer_on_hole", "washer_on_bolt"):
            compact = [c for c in rem_cands if (not c.is_tall) and c.aspect < 1.65] or rem_cands
            if wants_near_tray:
                return min(compact, key=lambda c: c.dist_to_tray), "washer"
            if wants_far_tray:
                return max(compact, key=lambda c: c.dist_to_tray), "washer"
            if wants_near_robot:
                return min(compact, key=lambda c: c.dist_to_robot), "washer"
            if wants_far_robot:
                return max(compact, key=lambda c: c.dist_to_robot), "washer"
            # Honor size cues ("smaller/smallest" vs "larger/largest") across multiple washers!
            if len(compact) >= 2 and re.search(r"\b(?:small|smaller|smallest|little|tiny)\b", inst_low):
                return min(compact, key=lambda c: c.est_size_m), "washer"
            if len(compact) >= 2 and re.search(r"\b(?:large|larger|largest|big|bigger|biggest)\b", inst_low):
                return max(compact, key=lambda c: c.est_size_m), "washer"
            # Multi-view 3D stereo height cleanly separates thin flat washers (~4 mm) from tall hex nuts (~20 mm)!
            chosen = min(compact, key=lambda c: (c.est_height_m, c.aspect, abs(c.est_size_m * 1000.0 - 56.0)))
            return chosen, "washer"
        if skind == "hole_vertical":
            bolts = [c for c in rem_cands if c.aspect >= 1.45 or c.is_tall] or rem_cands
            if len(bolts) > 1:
                if wants_near_tray:
                    return min(bolts, key=lambda c: c.dist_to_tray), "bolt"
                if wants_far_tray:
                    return max(bolts, key=lambda c: c.dist_to_tray), "bolt"
                if wants_near_robot:
                    return min(bolts, key=lambda c: c.dist_to_robot), "bolt"
                if wants_far_robot:
                    return max(bolts, key=lambda c: c.dist_to_robot), "bolt"
                chosen = min(bolts, key=lambda c: abs(c.est_size_m * 1000.0 - target_mm))
            else:
                chosen = bolts[0]
            return chosen, "bolt"
        if skind == "hex_pocket":
            nuts = [c for c in rem_cands if (not c.is_tall) and c.aspect < 2.25] or rem_cands
            if len(nuts) > 1:
                if wants_near_tray:
                    return min(nuts, key=lambda c: c.dist_to_tray), "nut"
                if wants_far_tray:
                    return max(nuts, key=lambda c: c.dist_to_tray), "nut"
                if wants_near_robot:
                    return min(nuts, key=lambda c: c.dist_to_robot), "nut"
                if wants_far_robot:
                    return max(nuts, key=lambda c: c.dist_to_robot), "nut"
                chosen = min(nuts, key=lambda c: abs(c.est_size_m * 1000.0 - target_mm))
            else:
                chosen = min(nuts, key=lambda c: c.aspect)
            return chosen, "nut"
        # Tray or generic surface
        if _wants_standing_bolt_goal(inst_low):
            bolts = [c for c in rem_cands if c.is_tall or c.aspect >= 1.45] or rem_cands
            if wants_near_tray:
                return min(bolts, key=lambda c: c.dist_to_tray), "bolt"
            if wants_far_tray:
                return max(bolts, key=lambda c: c.dist_to_tray), "bolt"
            if wants_near_robot:
                return min(bolts, key=lambda c: c.dist_to_robot), "bolt"
            if wants_far_robot:
                return max(bolts, key=lambda c: c.dist_to_robot), "bolt"
            chosen = max(bolts, key=lambda c: (1 if c.is_tall else 0, c.area_px))
            return chosen, "bolt"
        if wants_near_tray:
            chosen = min(rem_cands, key=lambda c: c.dist_to_tray)
        elif wants_far_tray:
            chosen = max(rem_cands, key=lambda c: c.dist_to_tray)
        elif wants_near_robot:
            chosen = min(rem_cands, key=lambda c: c.dist_to_robot)
        elif wants_far_robot:
            chosen = max(rem_cands, key=lambda c: c.dist_to_robot)
        elif len(rem_cands) >= 2 and re.search(r"\b(?:small|smaller|smallest|little|tiny|short|shorter)\b", inst_low):
            chosen = min(rem_cands, key=lambda c: c.est_size_m)
        elif len(rem_cands) >= 2 and re.search(r"\b(?:large|larger|largest|big|bigger|biggest|long|longer)\b", inst_low):
            chosen = max(rem_cands, key=lambda c: c.est_size_m)
        else:
            chosen = max(rem_cands, key=lambda c: c.area_px)
        ek = "washer" if "washer" in inst_low else ("bolt" if (chosen.aspect >= 1.45 or chosen.is_tall) else chosen.est_kind)
        return chosen, ek

    @staticmethod
    def _assign_tray_packing_slots(
        placements: list[PlannedPlacement],
        fx: float,
        fy: float,
        fyaw: float,
    ) -> list[PlannedPlacement]:
        """Spread multi-part tray goals along the 222 mm tray long axis so parts pack cleanly without stacking."""
        tray_pls = [p for p in placements if (not p.is_blocker_clear) and p.seat_id == "tray"]
        n = len(tray_pls)
        if n >= 2:
            if n == 2:
                y_offs = (-0.056, 0.056)
            elif n == 3:
                y_offs = (-0.068, 0.0, 0.068)
            else:
                y_offs = tuple(np.linspace(-0.074, 0.074, n).tolist())
            cf, sf = math.cos(fyaw), math.sin(fyaw)
            base_x, _ = FIXTURE_SEATS_LOCAL["tray"]["xy"]
            top_z = float(FIXTURE_SEATS_LOCAL["tray"]["top_z"])
            for p, y_loc in zip(tray_pls, y_offs):
                wx = fx + cf * base_x - sf * float(y_loc)
                wy = fy + sf * base_x + cf * float(y_loc)
                p.seat_pos = np.array([wx, wy, top_z], dtype=np.float64)
        return placements

    def plan_episode(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
    ) -> list[PlannedPlacement]:
        """Compose an ordered list of verified `(part -> seat)` placements for ANY known or unknown task."""
        self.last_plan_source = "composer"
        fx, fy, fyaw = analysis.fixture_pose
        inst_low = instruction.lower()
        wants_standing = _wants_standing_bolt_goal(instruction)
        wants_wob = _wants_washer_on_bolt(instruction)
        clauses = _split_instruction_clauses(instruction)
        placements: list[PlannedPlacement] = []

        # Zeus BOLT_SECOND_LOOK (0820b9b + 4f33682): when a non-tray-only instruction names a bolt and no
        # candidate is yet a bolt, recover a small M16 bolt leaning on the fixture's +x face!
        tray_only_inst = ("tray" in inst_low) and not re.search(r"\b(?:holes?|bores?|pockets?|hex)\b", inst_low)
        if (
            (not tray_only_inst)
            and re.search(r"\b(?:bolt|screw)s?\b", inst_low)
            and not any(c.est_kind == "bolt" or c.is_tall for c in analysis.candidates)
            and cur_imgs.get("right") is not None
            and goal_imgs.get("right") is not None
        ):
            extra_bolts = [
                b for b in detect_leaning_bolts(cur_imgs["right"], goal_imgs["right"], fx, fy, fyaw)
                if all(math.hypot(float(b.pos_world[0] - c.pos_world[0]), float(b.pos_world[1] - c.pos_world[1])) >= 0.065 for c in analysis.candidates)
            ]
            if extra_bolts:
                next_mk = max((c.mark_id for c in analysis.candidates), default=0) + 1
                for b in extra_bolts:
                    b.mark_id = next_mk
                    next_mk += 1
                analysis = SceneAnalysis(analysis.fixture_pose, list(analysis.candidates) + extra_bolts, analysis.goal_seats, analysis.blockers)
                print(f"[local_vlm] bolt_second_look added leaning bolt(s): {[(b.mark_id, round(float(b.pos_world[0]), 3), round(float(b.pos_world[1]), 3)) for b in extra_bolts]}", flush=True)

        # 1. Clear any pre-existing blocker/decoy occupying a destination seat at t=0
        goal_seat_ids_set = {e.seat_id for e in analysis.goal_seats}
        for blk in analysis.blockers:
            if blk.seat_id in goal_seat_ids_set:
                clear_spot = np.array([fx - 0.14, fy - 0.26, 0.025], dtype=np.float64)
                placements.append(
                    PlannedPlacement(
                        mark_id=-1,
                        pick_pos=blk.world_pos.copy(),
                        is_tall=False,
                        est_kind="unknown",
                        seat_id="clear_table",
                        seat_pos=clear_spot,
                        seat_kind="tray",
                        fixture_yaw=fyaw,
                        is_blocker_clear=True,
                        from_seat_id=blk.seat_id,
                    )
                )

        # 2. Try local offline Qwen3-VL semantic + ordering plan, grounded STRICTLY to 3D multi-view CV seats!
        vlm_steps = self._query_neural_vlm(cur_imgs, goal_imgs, analysis, instruction)
        vlm_incomplete = _vlm_incomplete(vlm_steps, clauses)
        cand_by_mark = {c.mark_id: c for c in analysis.candidates}
        inst_seats = _detect_instruction_seat_order(instruction)
        # Zeus LONE_MARK (572327e): if instruction asks for BOTH bolt and nut, and ONLY ONE compact part
        # (`aspect < 1.45, not is_tall`) was detected, it's the nut — never send a compact nut into a bore!
        if (
            vlm_steps
            and len(analysis.candidates) == 1
            and (not analysis.candidates[0].is_tall)
            and analysis.candidates[0].aspect < 1.45
            and re.search(r"\b(?:bolt|screw)s?\b", inst_low)
            and re.search(r"\bnuts?\b", inst_low)
            and any(k == "hex_pocket" for _, k in inst_seats)
        ):
            for st in vlm_steps:
                if st.get("target_type") == "bore":
                    st["kind"] = "nut"
                    st["target_type"] = "hex_pocket"
                    st["goal_seat"] = None
                    print("[local_vlm] lone_mark: redirected single compact mark bore -> hex_pocket", flush=True)
        if vlm_steps:
            cv_added = False
            used_marks: set[int] = set()
            used_seat_pairs: set[tuple[str, str]] = set()
            vlm_seats = [SHORT_TO_SEAT.get(st.get("goal_seat") or "") for st in vlm_steps]
            for si, step in enumerate(vlm_steps):
                mk = step["part_mark"]
                if mk in used_marks or mk not in cand_by_mark:
                    continue
                c = cand_by_mark[mk]
                ttype = step["target_type"]
                clause_id = step.get("clause")
                step_instruction = (
                    clauses[clause_id - 1]
                    if isinstance(clause_id, int) and 1 <= clause_id <= len(clauses)
                    else instruction
                )
                step_inst_low = step_instruction.lower()
                if (
                    ttype in ("table", "tray")
                    and _clause_is_atomic(step_instruction)
                    and _wants_washer_on_bolt(step_instruction)
                ):
                    ttype = "washer_on_bolt"
                sid, spos, out_kind = self._resolve_cv_seat_for_target_type(
                    ttype,
                    step.get("size", "any"),
                    analysis,
                    used_seat_pairs,
                    step_inst_low,
                    pref_seat=vlm_seats[si],
                    reserved_seats=frozenset(
                        x for j, x in enumerate(vlm_seats)
                        if x and j != si and vlm_steps[j]["target_type"] == step["target_type"]
                    ),
                )
                used_marks.add(mk)
                used_seat_pairs.add((sid, out_kind))
                est_k = step["kind"] if step["kind"] in ("bolt", "nut", "washer") else c.est_kind
                if out_kind in ("washer_on_hole", "washer_on_bolt"):
                    est_k = "washer"
                gpose = (
                    "standing"
                    if (
                        out_kind == "tray"
                        and est_k == "bolt"
                        and (step.get("goal_pose") == "standing" or wants_standing)
                    )
                    else "default"
                )
                placements.append(
                    PlannedPlacement(
                        mark_id=mk,
                        pick_pos=c.pos_world.copy(),
                        is_tall=c.is_tall,
                        est_kind=est_k,
                        seat_id=sid,
                        seat_pos=spos,
                        seat_kind=out_kind,
                        fixture_yaw=fyaw,
                        from_seat_id=c.from_seat_id,
                        goal_pose=gpose,
                    )
                )
            # Ensure VLM never drops a required seat when instruction or 3D CV clearly shows an uncovered filled seat!
            covered_pairs = {(p.seat_id, p.seat_kind) for p in placements if not p.is_blocker_clear}
            rem_cands = [c for c in analysis.candidates if c.mark_id not in used_marks]
            for isid, ikind in (inst_seats if vlm_incomplete else []):
                if not rem_cands:
                    break
                # Check if this specific seat (or enough seats of this kind) is already covered
                if ikind == "washer_on_bolt":
                    if any(pk == "washer_on_bolt" for _, pk in covered_pairs):
                        continue
                    tbl = next((e for e in analysis.goal_seats if e.seat_id == "table_target" or e.kind == "washer_on_bolt"), None)
                    if tbl is None:
                        continue
                    sid, spos = tbl.seat_id, tbl.world_pos.copy()
                elif ikind == "washer_on_hole":
                    if any(pk == "washer_on_hole" for _, pk in covered_pairs):
                        continue
                    cv_match = next((e for e in analysis.goal_seats if e.kind == "hole_vertical"), None)
                    sid = cv_match.seat_id if cv_match is not None else isid
                    spos = cv_match.world_pos.copy() if cv_match is not None else seat_world_pos(fx, fy, fyaw, sid)
                else:
                    # Need one distinct seat per requested `(isid, ikind)`
                    want_count = sum(1 for _, k in inst_seats if k == ikind)
                    have_count = sum(1 for _, k in covered_pairs if k == ikind)
                    if have_count >= want_count:
                        continue
                    cv_unused = [
                        e for e in analysis.goal_seats
                        if e.kind == ikind and e.seat_id != "table_target" and (e.seat_id, ikind) not in covered_pairs
                    ]
                    if cv_unused:
                        if isid in ("bore_m16", "hex_m24"):
                            cv_match = min(cv_unused, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"])
                        elif isid in ("bore_m30", "hex_m36"):
                            cv_match = max(cv_unused, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"])
                        else:
                            cv_match = cv_unused[0]
                        sid, spos = cv_match.seat_id, cv_match.world_pos.copy()
                    else:
                        sid = isid
                        spos = seat_world_pos(fx, fy, fyaw, sid)
                best_c, ek = self._pick_best_candidate_for_seat(rem_cands, sid, ikind, inst_low)
                rem_cands.remove(best_c)
                used_marks.add(best_c.mark_id)
                used_seat_pairs.add((sid, ikind))
                covered_pairs.add((sid, ikind))
                gpose = "standing" if (ikind == "tray" and wants_standing) else "default"
                placements.append(
                    PlannedPlacement(
                        mark_id=best_c.mark_id,
                        pick_pos=best_c.pos_world.copy(),
                        is_tall=best_c.is_tall,
                        est_kind=ek,
                        seat_id=sid,
                        seat_pos=spos,
                        seat_kind=ikind,
                        fixture_yaw=fyaw,
                        from_seat_id=best_c.from_seat_id,
                        goal_pose=gpose,
                    )
                )
                cv_added = True
                print(f"[local_vlm] CV completeness added missing {ek}->{sid} ({ikind}) from mark [{best_c.mark_id}]", flush=True)

            # Add high-confidence 3D CV filled seats missed by VLM when instruction is vague (`not inst_seats`)
            # OR explicitly multi-part/plural ("both nuts", "each bolt", "two washers", "holes", "pockets")!
            wants_multi_seats = bool(re.search(r"\b(?:both|each|two|three|all|every|holes|bores|pockets|bolts|nuts|washers)\b", inst_low))
            if (not inst_seats) or (vlm_incomplete and wants_multi_seats):
                allowed_kinds = {k for _, k in inst_seats} if inst_seats else None
                for ev in analysis.goal_seats:
                    if not rem_cands:
                        break
                    ev_out_kind = ev.kind if ev.kind == "washer_on_bolt" else ("tray" if ev.seat_id == "table_target" else ev.kind)
                    if allowed_kinds and ev_out_kind not in allowed_kinds and not (ev_out_kind == "hole_vertical" and "washer_on_hole" in allowed_kinds):
                        continue
                    if ev_out_kind == "hole_vertical" and allowed_kinds == {"washer_on_hole"}:
                        ev_out_kind = "washer_on_hole"
                    if ev.score >= 1.5 and (ev.seat_id, ev_out_kind) not in covered_pairs:
                        if ev.seat_id == "table_target" and ev_out_kind != "washer_on_bolt" and covered_pairs:
                            continue
                        chosen, ek = self._pick_best_candidate_for_seat(rem_cands, ev.seat_id, ev_out_kind, inst_low)
                        rem_cands.remove(chosen)
                        used_marks.add(chosen.mark_id)
                        covered_pairs.add((ev.seat_id, ev_out_kind))
                        gpose = "standing" if (ev_out_kind == "tray" and wants_standing) else "default"
                        placements.append(
                            PlannedPlacement(
                                mark_id=chosen.mark_id,
                                pick_pos=chosen.pos_world.copy(),
                                is_tall=chosen.is_tall,
                                est_kind=ek,
                                seat_id=ev.seat_id,
                                seat_pos=ev.world_pos.copy(),
                                seat_kind=ev_out_kind,
                                fixture_yaw=fyaw,
                                from_seat_id=chosen.from_seat_id,
                                goal_pose=gpose,
                            )
                        )
                        cv_added = True
                        print(f"[local_vlm] CV novel-seat guard added {ek}->{ev.seat_id} ({ev_out_kind}) from mark [{chosen.mark_id}]", flush=True)
            if placements:
                self.last_plan_source = "vlm+cv" if cv_added else "vlm"
                return self._assign_tray_packing_slots(placements, fx, fy, fyaw)

        # 3. Deterministic multi-view geometric goal-seat + instruction composer (works offline & on unknown tasks!)
        cv_fixture_ev = [e for e in analysis.goal_seats if e.seat_id in FIXTURE_SEATS_LOCAL]
        cv_custom = next((e for e in analysis.goal_seats if e.seat_id == "table_target"), None)
        selected_pairs: list[tuple[str, str]] = []

        if wants_wob and cv_custom is not None:
            selected_pairs = [("table_target", "washer_on_bolt")]
        elif cv_fixture_ev and inst_seats:
            # Fuse CV-detected filled fixture seats (exact physical size/location from goal images!) with
            # instruction seat kinds & chronological order (preserving multi-bore, multi-nut, and washer+bolt stacks!).
            used_pairs: set[tuple[str, str]] = set()
            for isid, ikind in inst_seats:
                if ikind == "washer_on_bolt":
                    if cv_custom is not None:
                        selected_pairs.append(("table_target", "washer_on_bolt"))
                    continue
                cv_kind = "hole_vertical" if ikind == "washer_on_hole" else ikind
                cand_ev = [
                    e for e in cv_fixture_ev
                    if e.kind == cv_kind and (ikind == "tray" or (e.seat_id, ikind) not in used_pairs)
                ]
                if cand_ev:
                    # Honor relative size cues ("smaller" -> min size, "larger" -> max size) across detected CV seats!
                    if len(cand_ev) >= 2 and cv_kind in ("hole_vertical", "hex_pocket"):
                        exact = next((e for e in cand_ev if e.seat_id == isid), None)
                        if exact is not None:
                            chosen_s = exact.seat_id
                        elif isid in ("bore_m16", "hex_m24"):
                            chosen_s = min(cand_ev, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"]).seat_id
                        elif isid in ("bore_m30", "hex_m36"):
                            chosen_s = max(cand_ev, key=lambda e: FIXTURE_SEATS_LOCAL[e.seat_id]["part_size_mm"]).seat_id
                        else:
                            chosen_s = cand_ev[0].seat_id
                    else:
                        chosen_s = cand_ev[0].seat_id
                else:
                    chosen_s = isid
                selected_pairs.append((chosen_s, ikind))
                used_pairs.add((chosen_s, ikind))
            # Multi-part tray packing: ONLY when instruction asks for multiple parts (plural/all/both/and)
            if (
                len(selected_pairs) == 1
                and selected_pairs[0] == ("tray", "tray")
                and len(analysis.candidates) >= 2
                and all(e.seat_id == "tray" for e in cv_fixture_ev if e.score >= 1.2)
                and re.search(r"\b(?:all|both|two|three|four|every|bolts|nuts|washers|parts|items|fasteners)\b|\band\b", inst_low)
                and not re.search(r"\b(?:only|nearest|closest|smaller|smallest|larger|largest|one)\b", inst_low)
            ):
                selected_pairs = [("tray", "tray")] * min(4, len(analysis.candidates))
        elif cv_fixture_ev:
            # Completely novel/vague instruction ("match the goal photo") -> trust multi-view CV goal occupancy directly!
            n_target = max(1, min(len(analysis.candidates) if analysis.candidates else len(cv_fixture_ev), len(cv_fixture_ev)))
            selected_pairs = [(e.seat_id, e.kind) for e in cv_fixture_ev[:n_target]]
        elif cv_custom is not None:
            out_k = "washer_on_bolt" if (cv_custom.kind == "washer_on_bolt" or wants_wob) else "tray"
            selected_pairs = [("table_target", out_k)]
        elif inst_seats:
            selected_pairs = list(inst_seats)
        else:
            selected_pairs = [("tray", "tray")]

        # Fallback candidate if lighting made foreground diff empty
        remaining = list(analysis.candidates)
        if not remaining:
            remaining = [
                DetectedCandidate(
                    mark_id=1,
                    pos_world=np.array([0.70, -0.22, 0.018], dtype=np.float64),
                    bbox_right=(300, 200, 30, 30),
                    area_px=900,
                    aspect=1.8,
                    is_tall=False,
                    est_kind="bolt",
                    dist_to_fixture=0.25,
                )
            ]

        for sid, skind in selected_pairs:
            if not remaining:
                break
            chosen, est_kind = self._pick_best_candidate_for_seat(remaining, sid, skind, inst_low)
            remaining.remove(chosen)
            if sid == "table_target":
                spos = cv_custom.world_pos.copy() if cv_custom is not None else np.array([fx, fy - 0.30, 0.018], dtype=np.float64)
            else:
                spos = seat_world_pos(fx, fy, fyaw, sid)
            gpose = "standing" if (skind == "tray" and wants_standing) else "default"
            placements.append(
                PlannedPlacement(
                    mark_id=chosen.mark_id,
                    pick_pos=chosen.pos_world.copy(),
                    is_tall=chosen.is_tall,
                    est_kind=est_kind,
                    seat_id=sid,
                    seat_pos=spos,
                    seat_kind=skind,
                    fixture_yaw=fyaw,
                    from_seat_id=chosen.from_seat_id,
                    goal_pose=gpose,
                )
            )
        self.last_plan_source = "composer"
        return self._assign_tray_packing_slots(placements, fx, fy, fyaw)
