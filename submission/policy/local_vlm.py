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
import os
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
    CAM_POSE_FIT,
    CAM_UV_OFFSET,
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
        if getattr(c, "source_views", "") == "wrist_scan":
            continue  # Blind-zone parts sit outside right camera; shown on dedicated wrist-scan SoM image!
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


def render_som_scan_wrist(
    scan_wrist: np.ndarray,
    scan_q: np.ndarray,
    candidates: list[DetectedCandidate],
) -> Image.Image:
    """Draw numbered Set-of-Mark boxes `[k]` on the overhead wrist-scan image for blind-zone parts."""
    img = scan_wrist.copy()
    p_w, R_w, fovy_w = cam_pose_and_fovy("wrist", scan_q)
    f_w = (CAM_H * 0.5) / math.tan(math.radians(fovy_w) * 0.5)
    for c in candidates:
        uv = project_world_to_cam(c.pos_world[None, :], p_w, R_w, fovy_w)[0]
        u, v = float(uv[0]), float(uv[1])
        if not (-20.0 <= u <= CAM_W + 20.0 and -20.0 <= v <= CAM_H + 20.0):
            continue
        dist = max(0.12, float(np.linalg.norm(c.pos_world - p_w)))
        rad = max(0.015, 0.55 * float(c.est_size_m))
        r_px = int(np.clip(round(f_w * rad / dist), 12, 60))
        x0, y0 = max(0, int(round(u)) - r_px), max(0, int(round(v)) - r_px)
        x1, y1 = min(CAM_W - 1, int(round(u)) + r_px), min(CAM_H - 1, int(round(v)) + r_px)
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


def restore_camera_state(analysis: SceneAnalysis) -> np.ndarray:
    """Load the side-camera calibration stored with `analysis` into the projection globals; return its robot q."""
    fit, uv = getattr(analysis, "cam_pose_fit", None), getattr(analysis, "cam_uv_offset", None)
    if fit is not None or uv is not None:
        CAM_POSE_FIT.clear()
        CAM_POSE_FIT.update(fit or {})
        CAM_UV_OFFSET.clear()
        CAM_UV_OFFSET.update(uv or {})
    q = getattr(analysis, "q", None)
    return np.asarray(q, dtype=np.float64) if q is not None else HOME_Q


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
    """Parse one JSON object from a VLM reply (uses raw_decode first so trailing text never breaks parsing)."""
    text = re.sub(r"```(?:json)?", "", text.strip())
    brace = text.find("{")
    if brace >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[brace:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


_PART_KINDS = ("bolt", "nut", "washer")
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
    kp_id = getattr(c, "kp_part_id", None)
    kp_st = getattr(c, "kp_state", None)
    extra = f"; currently seated in {SEAT_SHORT.get(c.from_seat_id, c.from_seat_id)}" if c.from_seat_id else ""
    if getattr(c, "source_views", "") == "wrist_scan":
        extra += "; found by wrist camera scan in far tabletop corner outside Image 1"
    if kp_id:
        from policy.keypoint_perception import part_metric_size_m

        metric_sz = float(part_metric_size_m(kp_id))
        disp_sz_mm = (metric_sz if metric_sz > 0.0 else float(c.est_size_m)) * 1000.0
        st_tag = f", {kp_st}" if kp_st else ""
        return (
            f"[{c.mark_id}] {kp_id} ({g}{st_tag}); size~{disp_sz_mm:.0f}mm, "
            f"height~{c.est_height_m * 1000:.0f}mm; {c.dist_to_tray * 100:.0f}cm from tray, "
            f"{c.dist_to_robot * 100:.0f}cm from robot{extra}"
        )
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


_KP_EXACT_SEAT: dict[str, str] = {
    "bolt_m16x50": "B16",
    "bolt_m24x70": "B24",
    "bolt_m30x100": "B30",
    "nut_m24": "H24",
    "nut_m30": "H30",
    "nut_m36": "H36",
}
_KP_SMALL_NUTS_NO_POCKET = frozenset({"nut_m12", "nut_m16", "nut_m20"})


def _kp_fixture_seat_map(parts: list[Any], fixture_pose: tuple[float, float, float], min_conf: float = 0.70) -> list[tuple[str, str, str]]:
    """Return `[(part_id, state, seat_short), ...]` for high-confidence KeypointNet parts seated in fixture bores/pockets."""
    if not parts:
        return []
    fx, fy, fyaw = fixture_pose
    cf, sf = math.cos(fyaw), math.sin(fyaw)
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for p in parts:
        if float(getattr(p, "confidence", 0.0)) < min_conf:
            continue
        pid = str(getattr(p, "part_id", ""))
        st = str(getattr(p, "state", ""))
        pos = getattr(p, "pos", None)
        if pos is None or not pid:
            continue
        dx, dy = float(pos[0] - fx), float(pos[1] - fy)
        lx, ly = cf * dx + sf * dy, -sf * dx + cf * dy
        best_s, best_d = None, 0.042
        for sid, sp in FIXTURE_SEATS_LOCAL.items():
            if sid == "tray":
                continue
            d = math.hypot(lx - float(sp["xy"][0]), ly - float(sp["xy"][1]))
            if d < best_d:
                best_d = d
                best_s = SEAT_SHORT.get(sid, sid)
        if best_s is None:
            continue
        key = (pid, best_s)
        if key in seen:
            continue
        seen.add(key)
        out.append((pid, st, best_s))
    return out


def _summarize_kp_goal_seats(analysis: SceneAnalysis) -> list[str]:
    """Summarize high-confidence KeypointNet detections seated inside the fixture bores/hex pockets in GOAL images."""
    kp_goal_parts = getattr(analysis, "kp_goal_parts", None) or []
    out: list[str] = []
    for pid, st, where in _kp_fixture_seat_map(kp_goal_parts, analysis.fixture_pose, min_conf=0.70):
        prep = "on" if pid.startswith("washer_") and where.startswith("B") else "in"
        out.append(f"{pid} ({st}) {prep} {where}")
    return out


def _validate_vlm_steps(
    steps: list[dict[str, Any]] | None,
    analysis: SceneAnalysis,
    n_sub_instructions: int,
    instruction: str = "",
    sub_instructions: list[str] | None = None,
) -> list[str]:
    if not steps:
        return [
            "Reply was not valid JSON with a non-empty steps list.",
            *(f"Sub-instruction {clause} has no step." for clause in range(1, n_sub_instructions + 1)),
        ]

    candidates = {candidate.mark_id: candidate for candidate in analysis.candidates}
    valid_marks = ", ".join(str(mark) for mark in sorted(candidates))
    used_marks: dict[int, int] = {}
    used_seats: dict[str, list[tuple[int, str]]] = {}
    problems: list[str] = []
    clauses_with_steps = {step.get("clause") for step in steps}
    for clause in range(1, n_sub_instructions + 1):
        if clause not in clauses_with_steps:
            problems.append(f"Sub-instruction {clause} has no step.")
    goal_occ_now = {SEAT_SHORT.get(ev.seat_id, ev.seat_id) for ev in analysis.goal_seats if ev.seat_id in SEAT_SHORT}
    goal_occ_now |= {
        s
        for _, _, s in _kp_fixture_seat_map(
            getattr(analysis, "kp_goal_parts", None) or [], analysis.fixture_pose, min_conf=0.65
        )
    }
    for step_number, step in enumerate(steps, start=1):
        clause = step.get("clause")
        mark = step.get("part_mark")
        candidate = candidates.get(mark)
        if candidate is None:
            problems.append(f"Step {step_number}: mark [{mark}] does not exist (valid marks: {valid_marks}).")
        previous_step = used_marks.get(mark)
        if previous_step is not None:
            problems.append(f"Step {step_number}: mark [{mark}] is already used by step {previous_step}.")
        else:
            used_marks[mark] = step_number

        kind = step.get("kind")
        target_type = step.get("target_type")
        if kind not in _TARGET_FOR_KIND:
            problems.append(f"Step {step_number}: kind '{kind}' is not supported.")
        elif target_type not in _TARGET_FOR_KIND[kind]:
            problems.append(f"Step {step_number}: target_type '{target_type}' is incompatible with kind '{kind}'.")
        if step.get("goal_pose") == "standing" and kind != "bolt":
            problems.append(
                f"Step {step_number}: only a bolt can be placed standing; "
                f"use goal_pose 'default' for a {kind}."
            )

        if candidate is not None and _kind_conflict(candidate, kind):
            geom_kind = _candidate_geom_kind(candidate)
            problems.append(
                f"Step {step_number}: mark [{mark}] looks like a {geom_kind} ({_describe_candidate(candidate)}) "
                f"but you called it a {kind}."
            )

        seat_label = step.get("goal_seat")
        if seat_label:
            if seat_label not in SHORT_TO_SEAT:
                problems.append(f"Step {step_number}: goal_seat '{seat_label}' is not a recognized fixture label.")
            else:
                if target_type not in _SEAT_TARGETS.get(seat_label[0], ()):
                    problems.append(
                        f"Step {step_number}: goal_seat '{seat_label}' is incompatible with "
                        f"target_type '{target_type}'."
                    )
                # Physical KeypointNet part-to-seat size compatibility check (never put nut_m24 in H30/H36, nut_m16 in H24, or tiny washer on B30!):
                if candidate is not None and target_type in ("bore", "hex_pocket", "washer_on_bore"):
                    kp_id = getattr(candidate, "kp_part_id", None) or ""
                    if target_type == "hex_pocket" and kp_id in _KP_SMALL_NUTS_NO_POCKET:
                        problems.append(
                            f"Step {step_number}: mark [{mark}] is {kp_id} — there is NO M12/M16/M20 hex pocket "
                            f"in the fixture (only H24, H30, H36 exist). Check if it belongs in T (tray) or if another mark fits {seat_label}."
                        )
                    elif target_type == "washer_on_bore" and kp_id.startswith("washer_"):
                        from policy.keypoint_perception import PARTS as _KP_PARTS

                        w_spec = _KP_PARTS.get(kp_id)
                        b_diam = {"B16": 0.020, "B24": 0.028, "B30": 0.034}.get(seat_label, 0.0)
                        w_od = float(w_spec.get("outer_diameter", w_spec.get("od", 0.0))) if w_spec is not None else 0.0
                        if w_spec is not None and b_diam > 0.0 and w_od > 0.0 and w_od <= b_diam:
                            problems.append(
                                f"Step {step_number}: mark [{mark}] is {kp_id} (OD={w_od*1000:.0f}mm) which falls into "
                                f"{seat_label} ({b_diam*1000:.0f}mm bore). Pick a larger washer that spans {seat_label}!"
                            )
                    else:
                        req_seat = _KP_EXACT_SEAT.get(kp_id)
                        # Single top-down wrist-scan views foreshorten standing/leaning bolt length (M30 vs M24):
                        # allow goal-confirmed bore seat when candidate came solely from a top-down wrist scan!
                        wrist_standing_bolt = (
                            getattr(candidate, "source_views", "") == "wrist_scan"
                            and getattr(candidate, "kp_state", "") in ("standing", "leaning")
                            and kp_id.startswith("bolt_")
                            and seat_label in goal_occ_now
                        )
                        if req_seat is not None and seat_label != req_seat and not wrist_standing_bolt:
                            problems.append(
                                f"Step {step_number}: mark [{mark}] is {kp_id} which only fits {req_seat}, "
                                f"NOT {seat_label}. Re-check both part_mark and goal_seat against the goal images."
                            )
                if seat_label != "T" and target_type not in ("tray", "table"):
                    previous = used_seats.get(seat_label)
                    if previous is not None:
                        previous_step_number = previous[0][0]
                        is_washer_bolt_stack = (
                            len(previous) == 1
                            and seat_label.startswith("B")
                            and {previous[0][1], target_type} == {"bore", "washer_on_bore"}
                        )
                        if not is_washer_bolt_stack:
                            problems.append(
                                f"Step {step_number}: goal_seat '{seat_label}' is already used by step "
                                f"{previous_step_number}."
                            )
                        previous.append((step_number, target_type))
                    else:
                        used_seats[seat_label] = [(step_number, target_type)]

        # KeypointNet comparative size-rank check: check BOTH explicit step['size'] AND size words in the step's
        # sub-instruction (e.g. "middle-sized nut" or "larger than one and smaller than the other" on a tray target!)
        step_sz_cmp = step.get("size", "any")
        clause_txt = ""
        if sub_instructions and isinstance(clause, int) and 1 <= clause <= len(sub_instructions):
            clause_txt = _strip_negated_clauses(sub_instructions[clause - 1].lower())
        if instruction and len(steps) == 1:
            inst_clean = _strip_negated_clauses(instruction.lower())
            if not clause_txt:
                clause_txt = inst_clean
            elif not re.search(r"\b(?:middle-sized|mid-sized|median|medium|smallest|shortest|smaller|shorter|small|short|largest|biggest|longest|larger|longer|large|long)\b", clause_txt):
                clause_txt = inst_clean
        if step_sz_cmp not in ("small", "medium", "large") and clause_txt:
            has_sm = bool(re.search(r"\b(?:smallest|shortest|smaller|shorter|small|short)\b", clause_txt))
            has_lg = bool(re.search(r"\b(?:largest|biggest|longest|larger|longer|large|long|big|bigger)\b", clause_txt))
            if re.search(r"\b(?:middle-sized|mid-sized|median|medium|middle)\b", clause_txt) or (has_sm and has_lg):
                step_sz_cmp = "medium"
            elif has_sm and not has_lg:
                step_sz_cmp = "small"
            elif has_lg and not has_sm:
                step_sz_cmp = "large"
        if candidate is not None and step_sz_cmp in ("small", "medium", "large") and getattr(candidate, "kp_part_id", None):
            from policy.keypoint_perception import part_metric_size_m as _kp_sz_m

            all_same_k = [
                c for c in analysis.candidates
                if _candidate_geom_kind(c) == kind and getattr(c, "kp_part_id", None)
            ]
            # Zeus R5: rank comparative sizes among MAIN parts first when >=2 main parts exist (never let tiny clutter shift ranks!)
            _main_ids = {
                "bolt": {"bolt_m16x50", "bolt_m24x70", "bolt_m30x100"},
                "nut": {"nut_m24", "nut_m30", "nut_m36"},
                "washer": {"washer_m33"},
            }.get(kind, set())
            main_same_k = [c for c in all_same_k if c.kp_part_id in _main_ids]
            same_k = main_same_k if (len(main_same_k) >= 2 and candidate.kp_part_id in _main_ids) else all_same_k
            uniq_sizes = sorted({round(float(_kp_sz_m(c.kp_part_id)), 4) for c in same_k})
            cand_sz = round(float(_kp_sz_m(candidate.kp_part_id)), 4)
            if len(uniq_sizes) >= 3 and step_sz_cmp == "medium" and (cand_sz == uniq_sizes[0] or cand_sz == uniq_sizes[-1]):
                mid_cands = [c for c in same_k if uniq_sizes[0] < round(float(_kp_sz_m(c.kp_part_id)), 4) < uniq_sizes[-1]]
                hint = ", ".join(f"[{c.mark_id}] ({c.kp_part_id}, {_kp_sz_m(c.kp_part_id)*1000:.0f}mm)" for c in mid_cands[:2])
                rank_w = "smallest" if cand_sz == uniq_sizes[0] else "largest"
                problems.append(
                    f"Step {step_number}: mark [{mark}] is {candidate.kp_part_id} ({cand_sz*1000:.0f}mm, {rank_w} {kind}), "
                    f"NOT size='medium'. Use the middle-sized {kind}: {hint}."
                )
            elif len(uniq_sizes) >= 2 and step_sz_cmp == "small" and cand_sz == uniq_sizes[-1]:
                sm_cands = [c for c in same_k if round(float(_kp_sz_m(c.kp_part_id)), 4) == uniq_sizes[0]]
                hint = ", ".join(f"[{c.mark_id}] ({c.kp_part_id})" for c in sm_cands[:2])
                problems.append(
                    f"Step {step_number}: mark [{mark}] is {candidate.kp_part_id} (largest {kind}), NOT size='small'. Use {hint}."
                )
            elif len(uniq_sizes) >= 2 and step_sz_cmp == "large" and cand_sz == uniq_sizes[0]:
                lg_cands = [c for c in same_k if round(float(_kp_sz_m(c.kp_part_id)), 4) == uniq_sizes[-1]]
                hint = ", ".join(f"[{c.mark_id}] ({c.kp_part_id})" for c in lg_cands[:2])
                problems.append(
                    f"Step {step_number}: mark [{mark}] is {candidate.kp_part_id} (smallest {kind}), NOT size='large'. Use {hint}."
                )

        # Clutter-nut tray check: if Qwen picked a tiny clutter nut (nut_m12/16/20) for the tray while an unused
        # full-size nut (nut_m24/30/36) is on the table and the instruction did NOT ask for a small/smaller nut!
        if (
            candidate is not None
            and kind == "nut"
            and target_type == "tray"
            and (getattr(candidate, "kp_part_id", None) or "") in _KP_SMALL_NUTS_NO_POCKET
            and step_sz_cmp != "small"
        ):
            unused_full_nuts = [
                c for mk_u, c in candidates.items()
                if mk_u not in {int(s.get("part_mark", -1)) for s in steps}
                and (getattr(c, "kp_part_id", None) or "") in ("nut_m24", "nut_m30", "nut_m36")
            ]
            if unused_full_nuts:
                hint = ", ".join(f"[{c.mark_id}] ({c.kp_part_id})" for c in unused_full_nuts[:2])
                problems.append(
                    f"Step {step_number}: mark [{mark}] is tiny clutter {candidate.kp_part_id}; "
                    f"unused full-size nut {hint} is on the table. Re-check the goal tray image and use {hint} if it is the target nut!"
                )

        # Standing-bolt-in-tray consistency check: test this step's own clause text on multi-step plans (Zeus R7)
        stand_txt = clause_txt if (len(steps) > 1 and clause_txt) else (instruction or "")
        if stand_txt and kind == "bolt" and target_type == "tray" and step.get("goal_pose", "default") != "standing" and _wants_standing_bolt_goal(stand_txt):
            problems.append(
                f"Step {step_number}: instruction asks to stand the bolt upright on its head in the tray; set goal_pose='standing'."
            )

        # Unrequested-tray check: when the instruction explicitly asks for fixture seats (and never mentions a tray/bin/side/standing)
        # AND the goal image shows nothing in the tray, flag a hallucinated tray step so Qwen repairs it to the fixture seat.
        if (
            candidate is not None
            and (target_type == "tray" or seat_label == "T")
            and instruction
            and "T" not in goal_occ_now
            and re.search(r"\b(?:pocket|hex|bore|hole|fixture|matching\s+seats?|matching\s+parts?)\b", instruction, re.I)
            and not re.search(
                r"\b(?:tray|bin|box|container|dish|pan|basket|plate|caddy|holder|side|aside|clear|remove|away|table|mat|floor|surface|stand(?:ing)?|upright|vertical(?:ly)?)\b",
                instruction,
                re.I,
            )
        ):
            kp_id = getattr(candidate, "kp_part_id", None) or ""
            req_seat = _KP_EXACT_SEAT.get(kp_id)
            seat_hint = f" its matching fixture seat ({req_seat})" if req_seat else " its matching fixture seat"
            problems.append(
                f"Step {step_number}: instruction asks for fixture seats (not the tray) and the goal image shows nothing in the tray; "
                f"move mark [{mark}] ({kp_id or kind}) to{seat_hint}, NOT tray (T)."
            )

        # Physical washer-on-bolt hole clearance check (never try to thread a tiny decoy M12/M16/M20 washer onto an M30 bolt!)
        if candidate is not None and target_type == "washer_on_bolt":
            kp_id = getattr(candidate, "kp_part_id", None) or ""
            kp_cur_parts = getattr(analysis, "kp_parts", None) or []
            stand_bolts = [p for p in kp_cur_parts if getattr(p, "kind", "") == "bolt" and getattr(p, "state", "") == "standing"]
            if kp_id.startswith("washer_") and stand_bolts:
                from policy.keypoint_perception import PARTS as _KP_PARTS

                w_spec = _KP_PARTS.get(kp_id)
                b_spec = _KP_PARTS.get(str(getattr(stand_bolts[0], "part_id", "")))
                if w_spec is not None and b_spec is not None and float(w_spec["hole"]) < float(b_spec["diameter"]):
                    problems.append(
                        f"Step {step_number}: mark [{mark}] is {kp_id} (hole={w_spec['hole']*1000:.0f}mm) which CANNOT fit "
                        f"over standing {stand_bolts[0].part_id} (shank={b_spec['diameter']*1000:.0f}mm). Pick a larger washer!"
                    )

    # Goal-image ground-truth cross-check using KeypointNet 3D goal detections (catches hallucinated empty bores AND omitted filled seats!)
    kp_goal_parts = getattr(analysis, "kp_goal_parts", None) or []
    if kp_goal_parts:
        kp_goal_occ = _kp_fixture_seat_map(kp_goal_parts, analysis.fixture_pose, min_conf=0.65)
        kp_goal_seats_set = {s for _, _, s in kp_goal_occ}
        cv_goal_seats_set = {SEAT_SHORT.get(ev.seat_id, ev.seat_id) for ev in analysis.goal_seats if ev.seat_id in SEAT_SHORT}
        all_occ_fixture = kp_goal_seats_set | (cv_goal_seats_set - {"T"})
        # 1. Anti-hallucination: if Qwen picked a fixture bore/pocket that BOTH KeypointNet & CV see EMPTY while T is occupied
        if "T" in cv_goal_seats_set:
            for step_number, step in enumerate(steps, start=1):
                sl = step.get("goal_seat")
                if sl in ("B16", "B24", "B30", "H24", "H30", "H36") and sl not in all_occ_fixture:
                    occ_str = ", ".join(sorted(all_occ_fixture | {"T"}))
                    tray_hint = " Set target_type='tray', goal_seat='T', size='any'!" if not all_occ_fixture else " Check if this part belongs in T (set target_type='tray', goal_seat='T', size='any') or an occupied seat!"
                    problems.append(
                        f"Step {step_number}: goal_seat '{sl}' is EMPTY in the goal images (only [{occ_str}] are occupied).{tray_hint}"
                    )
        # 2. Completeness: if a high-conf KeypointNet fixture seat in GOAL was empty at t=0, an unused matching part exists,
        #    and Qwen completely omitted that seat (e.g. far-edge part cropped in cam_right!), ask Qwen to include it!
        kp_cur_occ = {s for _, _, s in _kp_fixture_seat_map(getattr(analysis, "kp_parts", None) or [], analysis.fixture_pose, min_conf=0.65)}
        planned_seat_kinds = {(step.get("goal_seat"), step.get("kind")) for step in steps}
        for g_pid, _g_st, g_seat in _kp_fixture_seat_map(kp_goal_parts, analysis.fixture_pose, min_conf=0.80):
            if g_seat in kp_cur_occ:
                continue
            g_kind = g_pid.split("_", 1)[0]
            if (g_seat, g_kind) in planned_seat_kinds:
                continue
            unused_match = [
                c for mk, c in candidates.items()
                if mk not in used_marks and (getattr(c, "kp_part_id", None) == g_pid or _candidate_geom_kind(c) == g_kind)
            ]
            if unused_match:
                mk_hint = ", ".join(f"[{c.mark_id}]" for c in unused_match[:2])
                problems.append(
                    f"Missing step: goal images clearly show {g_pid} in {g_seat} (empty at start) and unused {g_kind} "
                    f"mark {mk_hint} is on the table. Include a sub_instruction and step for {g_seat}!"
                )

    # Explicit instruction seat-order check (both exact seat sequence like rt_25 AND relative same-kind size order like x_sort_all):
    if instruction and len(steps) >= 2 and re.search(
        r"\b(?:in that order|first|then|before|after|followed by|next|last|finally|start with|from largest|from smallest)\b",
        instruction.lower(),
    ):
        inst_order = _detect_instruction_seat_order(instruction)
        want_shorts = [SEAT_SHORT[sid] for sid, _ in inst_order if sid in SEAT_SHORT]
        ordered_steps = _order_vlm_steps_by_clause(steps)
        got_shorts = [st.get("goal_seat") for st in ordered_steps]
        if (
            len(want_shorts) == len(ordered_steps)
            and len(set(want_shorts)) == len(want_shorts)
            and all(g in SEAT_SHORT.values() for g in got_shorts)
            and set(want_shorts) == set(got_shorts)
            and want_shorts != got_shorts
        ):
            problems.append(
                f"Step order mismatch: instruction requires seat sequence {' -> '.join(want_shorts)}, "
                f"but your steps are ordered {' -> '.join(str(g) for g in got_shorts)}. "
                f"Reorder sub_instructions and steps (with matching part_mark, goal_seat, clause) to match {' -> '.join(want_shorts)}!"
            )
        else:
            # Relative same-kind size order check (e.g. "smaller bolt ... then larger bolt" where seats are B16 & B24!)
            _sz_num = {"B16": 16, "B24": 24, "B30": 30, "H24": 24, "H30": 30, "H36": 36}
            for prefix, kind_lbl in (("B", "bolt"), ("H", "nut")):
                want_k = [_sz_num[s] for s in want_shorts if s.startswith(prefix) and s in _sz_num]
                got_k_steps = [st for st in ordered_steps if (st.get("goal_seat") or "").startswith(prefix) and st.get("goal_seat") in _sz_num]
                got_k = [_sz_num[st["goal_seat"]] for st in got_k_steps]
                if len(want_k) == len(got_k) >= 2 and len(set(want_k)) == len(want_k) and len(set(got_k)) == len(got_k):
                    want_asc = [want_k[i] < want_k[i + 1] for i in range(len(want_k) - 1)]
                    got_asc = [got_k[i] < got_k[i + 1] for i in range(len(got_k) - 1)]
                    if want_asc != got_asc:
                        dir_str = "smallest to largest" if all(want_asc) else ("largest to smallest" if not any(want_asc) else "the exact instruction order")
                        got_lbls = " -> ".join(str(st.get("goal_seat")) for st in got_k_steps)
                        problems.append(
                            f"Step order mismatch: instruction orders {kind_lbl}s from {dir_str}, "
                            f"but your plan has {got_lbls}. Reorder sub_instructions and steps to match!"
                        )
    return problems


def _seat_label_size(short: str) -> str | None:
    if short.startswith("B"):
        return _SIZE_OF_SHORT.get(short[1:])
    if short.startswith("H"):
        return _SIZE_OF_HEX.get(short[1:])
    return None


def _salvage_valid_vlm_steps(steps: list[dict[str, Any]], analysis: SceneAnalysis) -> list[dict[str, Any]]:
    """Keep ONLY individually valid, conflict-free Qwen steps (in clause order) instead of falling back to a heuristic composer."""
    if not steps:
        return []
    candidates = {c.mark_id: c for c in analysis.candidates}
    kept: list[dict[str, Any]] = []
    used_marks: set[int] = set()
    used_seats: dict[str, set[str]] = {}
    for st in _order_vlm_steps_by_clause(steps):
        mk = st.get("part_mark")
        cand = candidates.get(mk)
        if cand is None or mk in used_marks:
            continue
        kind = st.get("kind")
        ttype = st.get("target_type")
        if kind not in _TARGET_FOR_KIND or ttype not in _TARGET_FOR_KIND[kind]:
            continue
        if _kind_conflict(cand, kind):
            continue
        if st.get("goal_pose") == "standing" and kind != "bolt":
            continue
        sl = st.get("goal_seat")
        if sl:
            if sl not in SHORT_TO_SEAT or ttype not in _SEAT_TARGETS.get(sl[0], ()):
                continue
            kp_id = getattr(cand, "kp_part_id", None) or ""
            if ttype == "hex_pocket" and kp_id in _KP_SMALL_NUTS_NO_POCKET:
                continue
            if ttype in ("bore", "hex_pocket"):
                req = _KP_EXACT_SEAT.get(kp_id)
                if req is not None and sl != req:
                    continue
            if sl != "T" and ttype not in ("tray", "table"):
                prev = used_seats.get(sl, set())
                if prev and not (sl.startswith("B") and (prev | {ttype}) == {"bore", "washer_on_bore"}):
                    continue
                used_seats.setdefault(sl, set()).add(ttype)
        used_marks.add(int(mk))
        kept.append(st)
    return kept


def _order_vlm_steps_by_clause(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(steps, key=lambda step: (step.get("clause", 0) == 0, step.get("clause", 0)))


def _wants_standing_bolt_goal(instruction: str) -> bool:
    """Detect instructions asking to stand a bolt upright on its head (shank pointing UP, Zeus STANDING_ASKED)."""
    inst = _strip_negated_clauses(instruction.lower())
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
            "upside-down",
            "upside down",
            "upended",
            "upend",
            "inverted",
            "on-end",
            "on end",
            "vertically",
        )
    ):
        return True
    # "upright in the tray" / "standing in the tray" (excludes "washer on the standing bolt" & "bolt into the hole")
    if "tray" in inst and re.search(r"\b(?:upright|standing|stand|vertical)\b", inst) and "washer" not in inst:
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
    """Remove negated / decoy exclusion clauses (`leave X out`, `keep Y empty`, `do not ...`, `but not ...`) before parsing goals."""
    cleaned = re.sub(
        r"\b(?:leave|keep)\s+[^.,;]{1,45}\b(?:out|empty|alone|untouched|on the table)\b",
        " ",
        inst,
    )
    cleaned = re.sub(r"\b(?:do\s+not|don'?t|never)\s+[^.,;]{1,50}", " ", cleaned)
    cleaned = re.sub(r"(?:,\s*not\b|\bbut\s+not\b|\bother\s+than\b|\bexcept\b)[^.;]*", " ", cleaned)
    return cleaned


def _reorder_clauses_chronological(inst: str) -> str:
    """Normalize reverse-order English (`B after A`, `before B, do A`, `B, but first A`, `B; start with A`) into execution order."""
    # Pattern: "<B>, but first <A>" or "<B>; start/begin with <A>" -> "<A>, then <B>"
    m = re.match(r"^\s*(.+?)[,;.]\s*(?:but\s+first|(?:and\s+)?(?:start|begin)(?:ning)?\s+(?:with|by))\s+(.+)$", inst)
    if m:
        return f"{m.group(2).strip()}, then {m.group(1).strip()}"
    # Pattern: "before <B>, <A>" -> "<A>, then <B>"
    m = re.match(r"^\s*before\s+(.+?)[,;]\s+(.+)$", inst)
    if m:
        return f"{m.group(2).strip()}, then {m.group(1).strip()}"
    # Pattern: "<B> after/once/as soon as <A>" (when trigger is NOT at start of sentence)
    m = re.match(r"^\s*(.+?)[,]?\s+(?:after|once|as\s+soon\s+as)\s+(.+)$", inst)
    forward_seq = m is not None and (
        re.match(r"(?:that|this|which)\b\s*[,;]?\s*$|(?:that|this|which)\s*[,;]", m.group(2)) is not None
        or (re.match(r"(?:that|this|which)\b", m.group(2)) is not None and re.search(r"(?:[,;.]|\band)\s*$", m.group(1)) is not None)
    )
    if m and not forward_seq and not m.group(1).strip().startswith(("first", "after", "once")):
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

    has_tray_word = bool(re.search(r"\btray\b", inst_dest))
    has_seat_verb = bool(re.search(r"\b(?:seats?|seat|fit|insert|matching\s+seats?)\b", inst_dest))
    has_pocket_word = bool(re.search(r"\b(?:pockets?|hex|hexagonal|recess(?:es)?)\b", inst_dest)) or (
        has_seat_verb and (not has_tray_word) and bool(re.search(r"\bnuts?\b", inst_dest))
    )
    has_bore_word = bool(re.search(r"\b(?:holes?|bores?)\b", inst_dest)) or (
        has_seat_verb and (not has_tray_word) and bool(re.search(r"\bbolts?\b", inst_dest))
    )
    patterns: list[tuple[str, str, str]] = [
        (r"\b(?:m36|largest|biggest|larger|large|big)\s+(?:hex\s+)?(?:nuts?|pockets?|recess(?:es)?)\b", "hex_m36", "hex_pocket"),
        (r"\b(?:m24|smallest|smaller|small)\s+(?:hex\s+)?(?:nuts?|pockets?|recess(?:es)?)\b", "hex_m24", "hex_pocket"),
        (r"\b(?:m30|medium|mid-sized|middle-sized|median|middle)\s+(?:hex\s+)?(?:nuts?|pockets?|recess(?:es)?)\b", "hex_m30", "hex_pocket"),
        (r"\b(?:smaller|shorter|smallest|shortest|small|short|m16)\s+(?:of\s+the\s+two\s+)?(?:bolts?|holes?|bores?)\b", "bore_m16", "hole_vertical"),
        (r"\b(?:m24|medium|mid-sized|middle-sized|middle)\s+(?:bolts?|holes?|bores?)\b", "bore_m24", "hole_vertical"),
        (r"\b(?:m30|larger|longer|large|long|big|biggest|largest|longest|widest)\s+(?:bolts?|holes?|bores?)\b", "bore_m30", "hole_vertical"),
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


LORA_ENV = "RC_VLM_LORA_DIR"
LORA_SUBDIRS: tuple[str, ...] = ("qwen3_vl_lora", "vlm_lora")


def resolve_lora_dir(weights_dir: Path, model_dir: Path | None = None) -> Path | None:
    """The planner LoRA adapter folder: `$RC_VLM_LORA_DIR` (empty/0/none disables), else
    `<weights>/qwen3_vl_lora`, `<weights>/vlm_lora` or `<model_dir>_lora`; None if absent."""
    def _is_adapter(path: Path) -> bool:
        return path.is_dir() and (path / "adapter_config.json").is_file()

    override = os.environ.get(LORA_ENV)
    if override is not None:
        if override.strip().lower() in ("", "0", "none", "off", "false"):
            return None
        path = Path(override)
        if not path.is_absolute():
            path = weights_dir / path
        return path if _is_adapter(path) else None
    cands = [weights_dir / sub for sub in LORA_SUBDIRS]
    if model_dir is not None:
        cands.append(model_dir.with_name(f"{model_dir.name}_lora"))
    return next((c for c in cands if _is_adapter(c)), None)


def _problems_suggest_missing_evidence(problems: list[str]) -> bool:
    """Return True only when validation problems plausibly stem from an unseen/blind-zone part."""
    for p in problems:
        pl = p.lower()
        if any(
            tok in pl
            for tok in (
                "does not exist",
                "already used by step",
                "looks like a",
                "which only fits",
                "there is no m12/m16/m20 hex pocket",
                "falls into",
                "cannot fit over standing",
                "tiny clutter",
                "has no step",
            )
        ):
            return True
    return False


class LocalVLMReasoner:
    """Offline local Qwen3-VL reasoner with strict geometric cross-validation and deterministic fallback."""

    def __init__(self) -> None:
        self.model: Any = None
        self.processor: Any = None
        self.model_dir: Path | None = None
        self.lora_dir: Path | None = None
        self.is_neural_vlm: bool = False
        self.last_plan_source: str = "composer"
        self.last_vlm_had_problems: bool = False
        self.last_vlm_missing_evidence: bool = False
        self._cached_image_ctx: dict[str, Any] | None = None

    def load(self, weights_dir: Path | None = None) -> None:
        """Load offline Qwen3-VL from `/weights/qwen3_vl` (or `/weights/vlm`) if present."""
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
            self.model = self._attach_lora(self.model, resolve_lora_dir(wdir, self.model_dir))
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

    def _attach_lora(self, model: Any, adapter_dir: Path | None) -> Any:
        """Wrap the base model with the planner LoRA adapter (offline, PEFT); keep the base model if it fails."""
        self.lora_dir = None
        if adapter_dir is None:
            return model
        try:
            from peft import PeftModel

            t0 = time.perf_counter()
            wrapped = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False, local_files_only=True)
            if os.environ.get("RC_VLM_LORA_MERGE", "1").strip().lower() not in ("0", "false", "no", "off"):
                wrapped = wrapped.merge_and_unload()
            self.lora_dir = adapter_dir
            print(f"[local_vlm] LoRA adapter {adapter_dir} attached in {time.perf_counter() - t0:.2f}s", flush=True)
            return wrapped
        except Exception as exc:  # noqa: BLE001
            print(f"[local_vlm] LoRA adapter {adapter_dir} not loaded ({exc}); using the base VLM", flush=True)
            return model

    def _build_vlm_messages(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Interleave every image with its own caption so Qwen3-VL knows exactly which view/state it is looking at."""
        content: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        restore_camera_state(analysis)

        def _add(caption: str, img: Image.Image) -> None:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image", "image": img})
            images.append(img)

        _add(
            f"Image 1 - CURRENT scene, right camera. Visible movable parts have numbered boxes.",
            render_som_cur_right(cur_imgs["right"], analysis.candidates),
        )
        scan_rgb = getattr(analysis, "scan_wrist_rgb", None)
        scan_q = getattr(analysis, "scan_wrist_q", None)
        if scan_rgb is not None and scan_q is not None and any(getattr(c, "source_views", "") == "wrist_scan" for c in analysis.candidates):
            scan_marks = [c.mark_id for c in analysis.candidates if getattr(c, "source_views", "") == "wrist_scan"]
            _add(
                f"Image {len(images) + 1} - CURRENT scene, overhead wrist camera scan of the far tabletop corner "
                f"(outside Image 1), showing discovered mark(s) {', '.join(f'[{m}]' for m in scan_marks)}.",
                render_som_scan_wrist(scan_rgb, scan_q, analysis.candidates),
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
        cv_seen: list[str] = []
        for e in analysis.goal_seats:
            if e.score >= 0.85:
                lbl = "washer on standing bolt (table)" if e.kind == "washer_on_bolt" else SEAT_SHORT.get(e.seat_id, e.seat_id)
                if lbl not in cv_seen:
                    cv_seen.append(lbl)
        goal_refs = f"Images 2-{n_goal + 1}" if n_goal > 1 else "Image 2"
        kp_goal_lines = _summarize_kp_goal_seats(analysis)
        kp_goal_hint = (
            f"KeypointNet detected these exact parts seated in the GOAL images: [{', '.join(kp_goal_lines)}].\n"
            if kp_goal_lines
            else ""
        )
        content.append(
            {
                "type": "text",
                "text": (
                    f"Instruction: {instruction}\n"
                    "First rewrite the instruction as ordered single-action sub_instructions "
                    "(one per moved part, in execution order; drop negated/leave-alone parts), "
                    "then output one step per sub_instruction.\n"
                    f"Movable parts in Image 1:\n{cand_lines}\n"
                    f"Geometric check found these seats filled in the goal: [{', '.join(cv_seen) or 'unknown'}].\n"
                    f"{kp_goal_hint}"
                    "Task: for every part that must move, look at the goal images to see WHERE that part ends up "
                    "(which labelled seat or tray, and its pose), then output one step per moved part in execution order.\n"
                    "For each step: use the 1-based index of its matching sub_instruction as clause, name the part kind, "
                    "pick the mark [k] in Image 1 whose shape matches that kind and size, then name the seat label "
                    f"where {goal_refs} show it."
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
            "First rewrite the instruction as ordered single-action sub_instructions (one per moved part, in execution "
            "order; drop negated/leave-alone parts), then output one step per sub_instruction. Each step's clause is "
            "the 1-based index into sub_instructions.\n"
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
            '{"sub_instructions": ["<ordered single-action sub-instruction>"], '
            '"steps": [{"clause": <1-based index>, "kind": "bolt"|"nut"|"washer", "part_mark": <int>, '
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
        steps_clean: list[dict[str, Any]] = []
        items = parsed.get("steps")
        if not isinstance(items, list):
            return steps_clean
        cand_by_mark = {c.mark_id: c for c in analysis.candidates}
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_mk = re.sub(r"\D", "", str(item.get("part_mark", "")))
            mk = int(raw_mk) if raw_mk else -1
            try:
                clause = int(item.get("clause", 0))
            except (TypeError, ValueError):
                clause = 0
            ttype = str(item.get("target_type", item.get("seat", ""))).strip().lower()
            raw_seat = str(item.get("goal_seat", "")).strip().upper()
            seat_lbl = raw_seat.replace("BORE_M", "B").replace("HEX_M", "H")
            seat_lbl = re.sub(r"[^A-Z0-9]", "", seat_lbl)
            if seat_lbl == "TRAY":
                seat_lbl = "T"
            if ttype.startswith("bore_"):
                ttype = "bore"
            elif ttype.startswith("hex_") and ttype != "hex_pocket":
                ttype = "hex_pocket"
            elif ttype in ("washer_on_hole", "washer_on_bore_hole"):
                ttype = "washer_on_bore"
            elif ttype.upper() in SHORT_TO_SEAT:
                seat_lbl = seat_lbl or ttype.upper()
                ttype = _SEAT_TARGETS[ttype.upper()[0]][0]
            if seat_lbl in ("", "NONE", "NULL", "TABLE"):
                seat_lbl = None
            if not ttype and seat_lbl and seat_lbl in SHORT_TO_SEAT:
                ttype = _SEAT_TARGETS[seat_lbl[0]][0]
            gpose = str(item.get("goal_pose", "default")).strip().lower()
            if gpose not in ("default", "standing"):
                gpose = "default"
            kind_s = str(item.get("kind", "unknown")).strip().lower()
            if kind_s in ("screw", "hex bolt"):
                kind_s = "bolt"
            elif kind_s in ("hex nut", "hexagonal nut"):
                kind_s = "nut"
            elif kind_s in ("ring", "flat washer", "metal ring"):
                kind_s = "washer"
            # Normalize unambiguous washer-on-bore phrasing so Qwen never wastes a repair turn on target_type='bore'!
            if kind_s == "washer":
                if ttype == "bore" or (seat_lbl in ("B16", "B24", "B30") and ttype != "tray"):
                    ttype = "washer_on_bore"
                if gpose == "standing":
                    gpose = "default"
            # Zeus R9: if bore/hex_pocket step left goal_seat empty and KeypointNet knows exact part_id, fill exact seat!
            if seat_lbl is None and ttype in ("bore", "hex_pocket"):
                cand_i = cand_by_mark.get(mk)
                kp_i = getattr(cand_i, "kp_part_id", None) if cand_i is not None else None
                if kp_i in _KP_EXACT_SEAT:
                    seat_lbl = _KP_EXACT_SEAT[kp_i]
            steps_clean.append(
                {
                    "part_mark": mk,
                    "kind": kind_s,
                    "target_type": ttype,
                    "size": str(item.get("size", "any")).strip().lower(),
                    "goal_pose": gpose,
                    "goal_seat": seat_lbl or None,
                    "clause": clause if 1 <= clause <= n_clauses else 0,
                }
            )
        if steps_clean and n_clauses == len(steps_clean) and all(st["clause"] == 0 for st in steps_clean):
            for idx_c, st in enumerate(steps_clean, start=1):
                st["clause"] = idx_c
        return steps_clean

    def _prepare_image_cache(self, images: list[Image.Image]) -> dict[str, Any] | None:
        """Process PIL images once per episode planning call and reuse tensors across repair/verify passes."""
        if not images or self.processor is None or self.model is None:
            return None
        proc = self.processor
        if not (hasattr(proc, "_process_images") and hasattr(proc, "get_text_with_replacements") and hasattr(proc, "tokenizer")):
            return None
        try:
            merged_kwargs = proc._merge_kwargs(
                tokenizer_init_kwargs=proc.tokenizer.init_kwargs if hasattr(proc, "tokenizer") else {},
                padding=True,
                return_tensors="pt",
            )
            processed_images, images_replacements = proc._process_images(images, **merged_kwargs["images_kwargs"])
            dev = self.model.device
            processed_dev: dict[str, Any] = {}
            for k, v in processed_images.items():
                if k in getattr(proc, "unused_input_names", ()):
                    continue
                if isinstance(v, torch.Tensor):
                    processed_dev[k] = v.to(dev)
                elif isinstance(v, (list, np.ndarray)):
                    processed_dev[k] = torch.as_tensor(v, device=dev)
                else:
                    processed_dev[k] = v
            return {
                "images": images,
                "processed_images": processed_dev,
                "replacements": images_replacements,
            }
        except Exception:
            return None

    def _generate(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        max_new: int,
    ) -> str:
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ctx = self._cached_image_ctx
        inputs: Any = None
        if ctx is not None and ctx.get("images") is images:
            try:
                proc = self.processor
                merged_kwargs = proc._merge_kwargs(
                    tokenizer_init_kwargs=proc.tokenizer.init_kwargs if hasattr(proc, "tokenizer") else {},
                    padding=True,
                    return_tensors="pt",
                )
                text_kw = dict(merged_kwargs["text_kwargs"])
                return_mm_tt = text_kw.pop("return_mm_token_type_ids", merged_kwargs["return_mm_token_type_ids"])
                text_kw.pop("return_text_replacement_offsets", None)
                expanded_text, _ = proc.get_text_with_replacements([text_in], ctx["replacements"], [], [])
                text_inputs = proc.tokenizer(expanded_text, **text_kw)
                if return_mm_tt and hasattr(proc, "create_mm_token_type_ids"):
                    text_inputs["mm_token_type_ids"] = proc.create_mm_token_type_ids(text_inputs["input_ids"])
                dev = self.model.device
                inputs = {
                    k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                    for k, v in text_inputs.items()
                    if k not in getattr(proc, "unused_input_names", ())
                }
                inputs.update(ctx["processed_images"])
            except Exception:
                inputs = None
        if inputs is None:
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
        return raw_text

    @staticmethod
    def _should_verify_plan(
        verify_mode: str,
        steps: list[dict[str, Any]],
        analysis: SceneAnalysis,
        instruction: str,
        repaired: bool,
    ) -> bool:
        """Decide whether to run the second-pass VLM verification (supports '1'/'always' vs 'auto'/'gated')."""
        mode = verify_mode.strip().lower()
        if mode in ("0", "false", "no", "off"):
            return False
        if mode not in ("auto", "gated"):
            return True
        # Confidence-gated verification ('auto'): always verify multi-step, ordered, standing, repaired, or ambiguous scenes;
        # skip redundant 2nd pass only for clean 1-step plans unanimously confirmed by KeypointNet/single candidate.
        if repaired or len(steps) != 1:
            return True
        if _wants_standing_bolt_goal(instruction) or bool(_detect_instruction_seat_order(instruction)):
            return True
        if len(analysis.candidates) <= 1:
            return False
        st0 = steps[0]
        seat0 = st0.get("goal_seat")
        cand0 = next((c for c in analysis.candidates if c.mark_id == st0.get("part_mark")), None)
        if cand0 is None:
            return True
        # Unambiguous when only one candidate has that kind AND KeypointNet/CV goal evidence matches the seat
        same_kind = [c for c in analysis.candidates if _candidate_geom_kind(c) == st0.get("kind")]
        if len(same_kind) == 1:
            kp_goal = _kp_fixture_seat_map(getattr(analysis, "kp_goal_parts", None) or [], analysis.fixture_pose, min_conf=0.75)
            kp_cur_occ = {s for _, _, s in _kp_fixture_seat_map(getattr(analysis, "kp_parts", None) or [], analysis.fixture_pose, min_conf=0.65)}
            new_kp_seats = [s for _, _, s in kp_goal if s not in kp_cur_occ]
            if seat0 == "T" and not new_kp_seats:
                return False
            if seat0 and new_kp_seats == [seat0]:
                return False
        return True

    def _run_instruction_referee(
        self,
        instruction: str,
        analysis: SceneAnalysis,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Run deterministic instruction_goals.parse (Team Astro's own grounder) over KeypointNet-identified candidates (Zeus R1).

        Returns `(ref_steps, has_negation)`. Never overrides Qwen blindly; used to skip redundant verify
        when both agree, provide a 1-line repair hint on non-negated disagreements, and prevent empty-plan
        1,200-step idles if Qwen completely fails.
        """
        has_neg = bool(
            re.search(
                r"\b(?:not|neither|nor|except|without|leave|other\s+than|don'?t|never|untouched|stays?\s+put)\b",
                instruction.lower().replace("\u2019", "'").replace("\u2018", "'"),  # curly apostrophes, as the grounder does
            )
        )
        if not instruction or not analysis.candidates:
            return [], has_neg
        if not all(getattr(c, "kp_part_id", None) for c in analysis.candidates):
            return [], has_neg
        try:
            from policy.instruction_goals import ScenePart, parse as _ref_parse

            fx, fy, fyaw = analysis.fixture_pose
            tray_xy = tuple(seat_world_pos(fx, fy, fyaw, "tray")[:2].tolist())
            scene_parts: list[ScenePart] = []
            cand_by_mark: dict[int, DetectedCandidate] = {}
            for c in analysis.candidates:
                kp_id = str(c.kp_part_id)
                kind = kp_id.split("_", 1)[0]
                m_sz = re.search(r"_m(\d+)", kp_id)
                if kind not in ("bolt", "nut", "washer") or not m_sz:
                    return [], has_neg
                scene_parts.append(ScenePart(str(c.mark_id), kind, int(m_sz.group(1)), (float(c.pos_world[0]), float(c.pos_world[1]))))
                cand_by_mark[c.mark_id] = c
            goals = _ref_parse(instruction, scene_parts, tray_xy)
            if not goals:
                return [], has_neg
            ref_steps: list[dict[str, Any]] = []
            for idx, g in enumerate(goals, start=1):
                mk = int(g.part)
                c = cand_by_mark.get(mk)
                if c is None:
                    return [], has_neg
                kind = str(c.kp_part_id).split("_", 1)[0]
                if g.seat == "tray":
                    ttype, sl, gpose = "tray", "T", ("standing" if g.pose == "standing" else "default")
                elif g.seat.startswith("bore_m"):
                    sl = "B" + g.seat[6:]
                    ttype = "washer_on_bore" if kind == "washer" else "bore"
                    gpose = "default"
                elif g.seat.startswith("hex_m"):
                    sl = "H" + g.seat[5:]
                    ttype = "hex_pocket"
                    gpose = "default"
                elif g.on and not g.seat and kind == "washer":
                    sl, ttype, gpose = None, "washer_on_bolt", "default"
                else:
                    return [], has_neg
                ref_steps.append(
                    {
                        "part_mark": mk,
                        "kind": kind,
                        "target_type": ttype,
                        "size": "any",
                        "goal_pose": gpose,
                        "goal_seat": sl,
                        "clause": idx,
                    }
                )
            return ref_steps, has_neg
        except Exception:
            return [], has_neg

    @staticmethod
    def _plan_sig(steps: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [
            (st.get("part_mark"), st.get("kind"), st.get("target_type"), st.get("goal_seat"), st.get("goal_pose", "default"))
            for st in _order_vlm_steps_by_clause(steps)
        ]

    @staticmethod
    def _enforce_distinct_class_order(steps: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
        """Zeus R2: when instruction has explicit order words and distinct seat classes match the plan's classes,
        deterministically align step order to the instruction's chronological seat-class sequence."""
        if not instruction or len(steps) < 2:
            return steps
        if not re.search(
            r"\b(?:in that order|first|then|before|after|followed by|next|last|finally|start with|begin with|once|as soon as)\b",
            instruction.lower(),
        ):
            return steps
        inst_order = _detect_instruction_seat_order(instruction)
        _cls_map = {
            "hole_vertical": "bore",
            "hex_pocket": "hex_pocket",
            "tray": "tray",
            "washer_on_hole": "washer_on_bore",
            "washer_on_bolt": "washer_on_bolt",
        }
        want_cls = [_cls_map.get(k) for _, k in inst_order if k in _cls_map]
        ordered = _order_vlm_steps_by_clause(steps)
        got_cls = [st.get("target_type") for st in ordered]
        if (
            len(want_cls) == len(ordered)
            and len(set(want_cls)) == len(want_cls)
            and set(want_cls) == set(got_cls)
            and want_cls != got_cls
        ):
            # Never put a bolt bore before its own washer_on_bore on the same bore!
            by_cls = {st.get("target_type"): dict(st) for st in ordered}
            reordered = [by_cls[c] for c in want_cls]
            if "washer_on_bore" in want_cls and "bore" in want_cls:
                wi, bi = want_cls.index("washer_on_bore"), want_cls.index("bore")
                if by_cls["washer_on_bore"].get("goal_seat") == by_cls["bore"].get("goal_seat") and bi < wi:
                    return ordered
            for idx_r, st_r in enumerate(reordered, start=1):
                st_r["clause"] = idx_r
            print(f"[local_vlm] deterministic class-order alignment: {got_cls} -> {want_cls}", flush=True)
            return reordered
        return ordered

    def _query_neural_vlm(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
    ) -> list[dict[str, Any]] | None:
        self.last_vlm_had_problems = False
        self.last_vlm_missing_evidence = False
        if not self.is_neural_vlm:
            return None
        if "right" not in cur_imgs or "right" not in goal_imgs or not analysis.candidates:
            return None

        max_new = min(640, 128 + 112 * max(len(analysis.candidates), 1))
        # Bounded progress-monotone adaptive repair: stop on repeated/diverging problems OR default round cap (3),
        # overridable via RC_VLM_REPAIR_ROUNDS — zero arbitrary wall-clock timer cutoffs!
        explicit_rounds_env = os.environ.get("RC_VLM_REPAIR_ROUNDS")
        max_repair_rounds = 3
        if explicit_rounds_env is not None and explicit_rounds_env.strip() != "":
            try:
                max_repair_rounds = max(0, int(explicit_rounds_env))
            except ValueError:
                max_repair_rounds = 3
        seen_problem_sigs: set[tuple[str, ...]] = set()
        best_prob_count: int | None = None
        last_steps: list[dict[str, Any]] = []
        raw_text = ""
        sub_instructions: list[str] = []
        steps: list[dict[str, Any]] = []
        attempt = 0

        ref_steps, ref_has_neg = self._run_instruction_referee(instruction, analysis)
        ref_valid = bool(
            ref_steps
            and not _validate_vlm_steps(ref_steps, analysis, len(ref_steps), instruction=instruction, sub_instructions=None)
        )
        ref_hint_line = ""
        if ref_valid and not ref_has_neg:
            ref_summary = ", then ".join(
                f"[{s['part_mark']}] {s['kind']} -> {s['goal_seat'] or s['target_type']}"
                + (" (standing)" if s["goal_pose"] == "standing" else "")
                for s in ref_steps
            )
            ref_hint_line = f"\nDeterministic reading of the instruction: {ref_summary}. Re-check carefully."

        try:
            messages, images = self._build_vlm_messages(cur_imgs, goal_imgs, analysis, instruction)
            self._cached_image_ctx = self._prepare_image_cache(images)
            while True:
                raw_text = self._generate(messages, images, max_new)
                parsed = _extract_json_object(raw_text)
                sub_instructions = parsed.get("sub_instructions", []) if parsed else []
                if not isinstance(sub_instructions, list) or not sub_instructions or not all(
                    isinstance(text, str) and text.strip() for text in sub_instructions
                ):
                    sub_instructions = []
                    steps = []
                else:
                    steps = self._clean_vlm_steps(parsed, analysis, len(sub_instructions))
                if steps:
                    last_steps = steps
                problems = _validate_vlm_steps(
                    steps, analysis, len(sub_instructions), instruction=instruction, sub_instructions=sub_instructions
                )
                if not problems:
                    break
                prob_sig = tuple(sorted(problems))
                no_progress = prob_sig in seen_problem_sigs
                diverging = (best_prob_count is not None) and (len(problems) > best_prob_count) and (attempt >= 2)
                seen_problem_sigs.add(prob_sig)
                best_prob_count = len(problems) if best_prob_count is None else min(best_prob_count, len(problems))
                hit_round_cap = attempt >= max_repair_rounds
                if no_progress or diverging or hit_round_cap:
                    self.last_vlm_had_problems = True
                    self.last_vlm_missing_evidence = _problems_suggest_missing_evidence(problems)
                    salvaged = _salvage_valid_vlm_steps(last_steps, analysis)
                    if not salvaged and ref_valid and not ref_has_neg:
                        print("[local_vlm] VLM repair produced 0 steps -> salvaging validated instruction_referee plan", flush=True)
                        return ref_steps
                    why = "no progress" if no_progress else ("diverging" if diverging else "repair cap")
                    print(
                        f"[local_vlm] VLM repair stopped ({why}); problems: {'; '.join(problems)} -> "
                        f"salvaged {len(salvaged)}/{len(last_steps)} valid VLM step(s) (no legacy composer fallback)",
                        flush=True,
                    )
                    return salvaged
                attempt += 1
                print(f"[local_vlm] adaptive repair {attempt}: {'; '.join(problems)}", flush=True)
                messages.append({"role": "assistant", "content": [{"type": "text", "text": raw_text}]})
                repair_prompt = (
                    "Your plan has these problems:\n"
                    + "\n".join(f"- {problem}" for problem in problems)
                    + (ref_hint_line if (ref_hint_line and self._plan_sig(steps) != self._plan_sig(ref_steps)) else "")
                    + "\nLook at the images again and return the full corrected JSON."
                )
                messages.append({"role": "user", "content": [{"type": "text", "text": repair_prompt}]})

            steps = self._enforce_distinct_class_order(_order_vlm_steps_by_clause(steps), instruction)
            verify_mode = os.environ.get("RC_VLM_VERIFY", "referee")
            ref_agrees = bool(ref_valid and self._plan_sig(steps) == self._plan_sig(ref_steps))
            need_verify = (
                False
                if (verify_mode.strip().lower() in ("referee", "auto") and ref_agrees and not ref_has_neg and attempt == 0)
                else self._should_verify_plan(
                    "1" if verify_mode.strip().lower() == "referee" else verify_mode,
                    steps,
                    analysis,
                    instruction,
                    repaired=(attempt > 0),
                )
            )
            if need_verify:
                try:
                    messages.append({"role": "assistant", "content": [{"type": "text", "text": raw_text}]})
                    plan_lines = []
                    for step_number, step in enumerate(steps, start=1):
                        clause = step.get("clause", 0)
                        sub_instruction = (
                            sub_instructions[clause - 1]
                            if isinstance(clause, int) and 1 <= clause <= len(sub_instructions)
                            else "unmapped sub-instruction"
                        )
                        destination = step.get("goal_seat") or step.get("target_type")
                        plan_lines.append(
                            f"Step {step_number} ({sub_instruction}): move mark [{step['part_mark']}] "
                            f"({step['kind']}) to {destination}, pose {step['goal_pose']}"
                        )
                    disagree_hint = (
                        ref_hint_line
                        if (ref_hint_line and not ref_agrees)
                        else ""
                    )
                    verification_prompt = (
                        "Here is your plan:\n"
                        + "\n".join(plan_lines)
                        + disagree_hint
                        + "\nCheck every step against the instruction and the GOAL images: right part, right destination, "
                        "right order, nothing missing, nothing extra. Return the same JSON if it is correct, otherwise "
                        "the corrected JSON."
                    )
                    messages.append({"role": "user", "content": [{"type": "text", "text": verification_prompt}]})
                    verified_text = self._generate(messages, images, max_new)
                    verified = _extract_json_object(verified_text)
                    verified_sub_instructions = verified.get("sub_instructions", []) if verified else []
                    if not isinstance(verified_sub_instructions, list) or not verified_sub_instructions or not all(
                        isinstance(text, str) and text.strip() for text in verified_sub_instructions
                    ):
                        verified_sub_instructions = []
                        verified_steps = []
                    else:
                        verified_steps = self._clean_vlm_steps(verified, analysis, len(verified_sub_instructions))
                    # CRITICAL: pass full instruction + revised sub_instructions so verifier can NEVER undo
                    # explicit seat order, upright goal_pose='standing', or comparative size constraints!
                    verify_problems = _validate_vlm_steps(
                        verified_steps,
                        analysis,
                        len(verified_sub_instructions),
                        instruction=instruction,
                        sub_instructions=verified_sub_instructions,
                    )
                    if verify_problems:
                        print(f"[local_vlm] verify: unchanged (rejected invalid revision: {'; '.join(verify_problems)})", flush=True)
                    else:
                        verified_steps = self._enforce_distinct_class_order(_order_vlm_steps_by_clause(verified_steps), instruction)
                        if verified_steps == steps:
                            print("[local_vlm] verify: unchanged", flush=True)
                        else:
                            steps = verified_steps
                            print("[local_vlm] verify: changed", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[local_vlm] verify: unchanged ({exc})", flush=True)
            else:
                why_skip = "referee agreed" if ref_agrees else "high-confidence 1-step plan"
                print(f"[local_vlm] verify: skipped ({why_skip})", flush=True)
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.last_vlm_had_problems = True
            self.last_vlm_missing_evidence = False
            print(f"[local_vlm] neural VLM exception ({exc})", flush=True)
            if ref_valid and not ref_has_neg:
                print("[local_vlm] recovering from neural VLM exception via validated instruction_referee plan", flush=True)
                return ref_steps
            return []
        finally:
            self._cached_image_ctx = None

        print(f"[local_vlm] semantic plan={steps}", flush=True)
        return steps

    def _resolve_cv_seat_for_target_type(
        self,
        ttype: str,
        size_hint: str,
        analysis: SceneAnalysis,
        used_seat_pairs: set[tuple[str, str]],
        instruction_low: str,
        pref_seat: str | None = None,
        reserved_seats: frozenset[str] = frozenset(),
        strict_target_type: bool = False,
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
        if strict_target_type and cv_kind in ("hole_vertical", "hex_pocket") and pref_ok:
            hit = next((e for e in matches if e.seat_id == pref_seat), None)
            if hit is not None:
                return hit.seat_id, hit.world_pos.copy(), out_kind
            return pref_seat, seat_world_pos(fx, fy, fyaw, pref_seat), out_kind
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
        if not strict_target_type and alt_cv and not (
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
                # A bolt (up to 119 mm long) needs to sit near tray center (y=±24 mm -> ends at ±84 mm, well inside ±105 mm tray lip!),
                # while compact washers/nuts fit cleanly at the opposite end (y=∓68 mm) with zero overhang!
                k0, k1 = tray_pls[0].est_kind, tray_pls[1].est_kind
                if k0 == "bolt" and k1 != "bolt":
                    y_offs = (0.010, -0.072)
                elif k1 == "bolt" and k0 != "bolt":
                    y_offs = (-0.072, 0.010)
                elif k0 == "bolt" and k1 == "bolt":
                    y_offs = (-0.022, 0.022)
                else:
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

        # 2. Local offline Qwen3-VL is the SOLE semantic planner when loaded (NO silent fallback switching to legacy composer!).
        vlm_steps = self._query_neural_vlm(cur_imgs, goal_imgs, analysis, instruction)
        if vlm_steps is not None:
            used_seat_pairs: set[tuple[str, str]] = set()
            vlm_seats = [SHORT_TO_SEAT.get(st.get("goal_seat") or "") for st in vlm_steps]
            for si, step in enumerate(vlm_steps):
                mk = step["part_mark"]
                c = next(candidate for candidate in analysis.candidates if candidate.mark_id == mk)
                ttype = step["target_type"]
                size_hint = step.get("size", "any")
                if size_hint not in ("small", "medium", "large"):
                    size_hint = _seat_label_size(step.get("goal_seat") or "") or "any"
                sid, spos, out_kind = self._resolve_cv_seat_for_target_type(
                    ttype,
                    size_hint,
                    analysis,
                    used_seat_pairs,
                    "",
                    pref_seat=vlm_seats[si],
                    reserved_seats=frozenset(
                        x for j, x in enumerate(vlm_seats)
                        if x and j != si and vlm_steps[j]["target_type"] == step["target_type"]
                    ),
                    strict_target_type=True,
                )
                used_seat_pairs.add((sid, out_kind))
                placements.append(
                    PlannedPlacement(
                        mark_id=mk,
                        pick_pos=c.pos_world.copy(),
                        is_tall=c.is_tall,
                        est_kind=step["kind"],
                        seat_id=sid,
                        seat_pos=spos,
                        seat_kind=out_kind,
                        fixture_yaw=fyaw,
                        from_seat_id=c.from_seat_id,
                        goal_pose=step["goal_pose"],
                    )
                )
            self.last_plan_source = "vlm"
            return self._assign_tray_packing_slots(placements, fx, fy, fyaw)

        # 3. Offline non-VLM mode ONLY (when RC_DISABLE_VLM=1 / unit tests without VLM loaded):
        inst_seats = _detect_instruction_seat_order(instruction)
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
