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
    cam_pose_and_fovy,
    project_world_to_cam,
    resolve_weights_dir,
    seat_world_pos,
)
from policy.perception import DetectedCandidate, SceneAnalysis


@dataclass
class PlannedPlacement:
    mark_id: int
    pick_pos: np.ndarray
    is_tall: bool
    est_kind: str  # "bolt" | "nut" | "washer" | "unknown"
    seat_id: str
    seat_pos: np.ndarray
    seat_kind: str  # "tray" | "hole_vertical" | "hex_pocket" | "washer_on_hole"
    fixture_yaw: float
    is_blocker_clear: bool = False
    from_seat_id: str | None = None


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


def render_som_goal_seats(
    goal_right: np.ndarray,
    fx: float,
    fy: float,
    fyaw: float,
) -> Image.Image:
    """Annotate all 7 fixture seat IDs directly on `goal.right` so the VLM names exact seat IDs."""
    img = goal_right.copy()
    p_cam, R_cam, fovy = cam_pose_and_fovy("right")
    pts_w = np.array([seat_world_pos(fx, fy, fyaw, sid) for sid in ALL_SEAT_IDS], dtype=np.float64)
    uvs = project_world_to_cam(pts_w, p_cam, R_cam, fovy, w=CAM_W, h=CAM_H)
    for sid, (u, v) in zip(ALL_SEAT_IDS, uvs):
        ui, vi = int(round(u)), int(round(v))
        if 10 <= ui < CAM_W - 10 and 10 <= vi < CAM_H - 10:
            cv2.circle(img, (ui, vi), 4, (255, 70, 70), -1)
            short = sid.replace("bore_", "B").replace("hex_", "H").replace("tray", "T")
            cv2.putText(img, short, (ui + 5, vi - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, short, (ui + 5, vi - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 20), 1, cv2.LINE_AA)
    return Image.fromarray(img, mode="RGB")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _detect_instruction_seat_order(instruction: str) -> list[str]:
    """Extract seat kinds/IDs in the exact chronological order mentioned in `instruction`."""
    inst = instruction.lower()
    mentions: list[tuple[int, str]] = []

    # Check explicit ordered clauses ("first ... then ...", "and then ...")
    patterns = [
        (r"\b(?:m36|largest|biggest)\s+(?:hex\s+)?(?:nut|pocket)", "hex_m36"),
        (r"\b(?:m24|smallest|small)\s+(?:hex\s+)?(?:nut|pocket)", "hex_m24"),
        (r"\b(?:hex\s+pocket|hexagonal\s+pocket|pocket|nut)\b", "hex_m30"),
        (r"\b(?:smaller|shorter|small|m16)\s+(?:of\s+the\s+two\s+)?(?:bolt|hole|bore)", "bore_m16"),
        (r"\b(?:m24|medium)\s+(?:bolt|hole|bore)", "bore_m24"),
        (r"\b(?:m30|larger|longer|big|biggest)\s+(?:bolt|hole|bore)", "bore_m30"),
        (r"\b(?:round\s+hole|hole|bore)\b", "bore_m16"),
        (r"\btray\b", "tray"),
    ]
    seen_kinds: set[str] = set()
    for pat, sid in patterns:
        m = re.search(pat, inst)
        if m:
            kind = FIXTURE_SEATS_LOCAL[sid]["kind"]
            if kind not in seen_kinds:
                mentions.append((m.start(), sid))
                seen_kinds.add(kind)
    mentions.sort(key=lambda x: x[0])
    return [sid for _, sid in mentions]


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

    def _query_neural_vlm(
        self,
        cur_right: np.ndarray,
        goal_right: np.ndarray,
        goal_wrist: np.ndarray,
        analysis: SceneAnalysis,
        instruction: str,
    ) -> list[dict[str, Any]] | None:
        if not self.is_neural_vlm or self.model is None or self.processor is None:
            return None

        som_cur = render_som_cur_right(cur_right, analysis.candidates)
        goal_r_pil = Image.fromarray(goal_right, mode="RGB")

        cand_desc = ", ".join(
            f"[{c.mark_id}](xy=({c.pos_world[0]:.2f},{c.pos_world[1]:.2f}),area={c.area_px},aspect={c.aspect:.1f},tall={c.is_tall}"
            + (f",from={c.from_seat_id})" if c.from_seat_id else ")")
            for c in analysis.candidates
        )
        # Tell Qwen3-VL the 3D-CV-detected filled target CATEGORIES (not noisy B16/B24/B30 dot IDs!)
        cv_types: list[str] = []
        for e in analysis.goal_seats:
            if e.score >= 1.0:
                tname = "table" if e.seat_id == "table_target" else ("bore" if e.kind == "hole_vertical" else e.kind)
                if tname not in cv_types:
                    cv_types.append(tname)
        cv_type_str = ", ".join(cv_types) if cv_types else "unknown"
        prompt = (
            "You are a robotic manipulation planner for a UR12e fastener tabletop cell.\n"
            f"Instruction: {instruction}\n"
            f"Detected moving parts marked on Image 1 (current view): {cand_desc}\n"
            f"3D multi-view CV observed filled destination categories in Image 2 (goal state): [{cv_type_str}].\n"
            "Identify EVERY part that must be moved in the exact order required by the instruction.\n"
            "Return ONLY valid JSON matching:\n"
            '{"steps": [{"part_mark": <int>, "kind": "bolt"|"nut"|"washer", "target_type": "bore"|"hex_pocket"|"tray"|"washer_on_bore"|"table", "size": "small"|"medium"|"large"|"any"}]}\n'
            "Rules:\n"
            "- Prefer target_type values that match the instruction AND the 3D CV observed destination categories.\n"
            "- Use target_type='bore' for a bolt going into a round hole.\n"
            "- Use target_type='hex_pocket' for a hex nut going into a hexagonal pocket.\n"
            "- Use target_type='washer_on_bore' for a washer placed over a round hole.\n"
            "- Use target_type='tray' for any part going into the fixture tray.\n"
            "- Use target_type='table' if placed on open tabletop outside the fixture.\n"
            "- Include ALL moving parts mentioned in the instruction or moved in Image 2."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": som_cur},
                    {"type": "image", "image": goal_r_pil},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[text_in],
                images=[som_cur, goal_r_pil],
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=110, do_sample=False)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            parsed = _extract_json_object(raw_text)
            if parsed and isinstance(parsed.get("steps"), list):
                valid_marks = {c.mark_id for c in analysis.candidates}
                valid_types = {"bore", "hex_pocket", "tray", "washer_on_bore", "table"}
                steps_clean = []
                for item in parsed["steps"]:
                    if not isinstance(item, dict):
                        continue
                    try:
                        mk = int(item.get("part_mark", -1))
                    except (TypeError, ValueError):
                        mk = -1
                    ttype = str(item.get("target_type", item.get("seat", ""))).strip().lower()
                    # Map legacy exact seat IDs cleanly if the model ever emits one
                    if ttype.startswith("bore_"):
                        ttype = "bore"
                    elif ttype.startswith("hex_"):
                        ttype = "hex_pocket"
                    kind = str(item.get("kind", "unknown")).strip().lower()
                    sz = str(item.get("size", "any")).strip().lower()
                    if mk in valid_marks and ttype in valid_types:
                        steps_clean.append({"part_mark": mk, "kind": kind, "target_type": ttype, "size": sz})
                if steps_clean:
                    print(f"[local_vlm] semantic plan={steps_clean}", flush=True)
                    return steps_clean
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
        used_seats: set[str],
        instruction_low: str,
    ) -> tuple[str, np.ndarray, str]:
        """Map semantic `target_type` (`bore`|`hex_pocket`|`tray`|`washer_on_bore`|`table`) to the EXACT 3D CV-verified seat."""
        fx, fy, fyaw = analysis.fixture_pose
        # Desired CV seat kind
        if ttype in ("bore", "washer_on_bore"):
            cv_kind = "hole_vertical"
            out_kind = "washer_on_hole" if ttype == "washer_on_bore" else "hole_vertical"
            # Note: washer_on_bore and bore CAN share the same physical bore!
            allow_reuse = True
        elif ttype == "hex_pocket":
            cv_kind = "hex_pocket"
            out_kind = "hex_pocket"
            allow_reuse = False
        elif ttype == "table":
            tbl = next((e for e in analysis.goal_seats if e.seat_id == "table_target"), None)
            if tbl is not None:
                return "table_target", tbl.world_pos.copy(), "tray"
            return "tray", seat_world_pos(fx, fy, fyaw, "tray"), "tray"
        else:
            cv_kind = "tray"
            out_kind = "tray"
            allow_reuse = True

        # 1. Pick the HIGHEST-SCORING CV-detected filled seat of this exact kind!
        matches = [
            e for e in analysis.goal_seats
            if e.kind == cv_kind and e.seat_id != "table_target" and (allow_reuse or e.seat_id not in used_seats)
        ]
        if matches:
            # If two bores/hex pockets both have close CV scores (neighbor spillover), break ties using size hint!
            if len(matches) >= 2 and matches[1].score >= 0.75 * matches[0].score:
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
            best = matches[0]
            return best.seat_id, best.world_pos.copy(), out_kind

        # 1b. If VLM hallucinated a target category with ZERO CV evidence (e.g. 'hex_pocket' when ONLY 'tray' filled!),
        # snap to the strongest unused CV-verified filled seat instead of an empty hallucinated seat!
        alt_cv = [e for e in analysis.goal_seats if e.score >= 1.5 and e.seat_id not in used_seats]
        if alt_cv and not (
            (cv_kind == "hole_vertical" and any(w in instruction_low for w in ("hole", "bore")))
            or (cv_kind == "hex_pocket" and any(w in instruction_low for w in ("pocket", "hex")))
            or (cv_kind == "tray" and "tray" in instruction_low)
        ):
            fb = alt_cv[0]
            print(f"[local_vlm] 3D CV override: no {cv_kind} filled, snapped -> {fb.seat_id} (score={fb.score:.1f})", flush=True)
            return fb.seat_id, fb.world_pos.copy(), ("tray" if fb.seat_id == "table_target" else fb.kind)

        # 2. Fallback if CV missed a recessed seat: use size hint + instruction cues
        if cv_kind == "hole_vertical":
            if size_hint == "large" or "m30" in instruction_low or "larger" in instruction_low or "longer" in instruction_low:
                sid = "bore_m30"
            elif size_hint == "medium" or "m24" in instruction_low or "medium" in instruction_low:
                sid = "bore_m24"
            else:
                sid = "bore_m16"
        elif cv_kind == "hex_pocket":
            if size_hint == "large" or "m36" in instruction_low or "largest" in instruction_low:
                sid = "hex_m36"
            elif size_hint == "small" or "m24" in instruction_low:
                sid = "hex_m24"
            else:
                sid = "hex_m30"
        else:
            sid = "tray"
        return sid, seat_world_pos(fx, fy, fyaw, sid), out_kind

    def plan_episode(
        self,
        cur_imgs: dict[str, np.ndarray],
        goal_imgs: dict[str, np.ndarray],
        analysis: SceneAnalysis,
        instruction: str,
    ) -> list[PlannedPlacement]:
        """Compose an ordered list of verified `(part -> seat)` placements for ANY known or unknown task."""
        fx, fy, fyaw = analysis.fixture_pose
        inst_low = instruction.lower()
        placements: list[PlannedPlacement] = []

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
        vlm_steps = self._query_neural_vlm(cur_imgs["right"], goal_imgs["right"], goal_imgs["wrist"], analysis, instruction)
        cand_by_mark = {c.mark_id: c for c in analysis.candidates}
        if vlm_steps:
            used_marks: set[int] = set()
            used_seats: set[str] = set()
            for step in vlm_steps:
                mk = step["part_mark"]
                if mk in used_marks or mk not in cand_by_mark:
                    continue
                c = cand_by_mark[mk]
                sid, spos, out_kind = self._resolve_cv_seat_for_target_type(
                    step["target_type"], step.get("size", "any"), analysis, used_seats, inst_low
                )
                used_marks.add(mk)
                if out_kind != "washer_on_hole":
                    used_seats.add(sid)
                est_k = step["kind"] if step["kind"] in ("bolt", "nut", "washer") else c.est_kind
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
                    )
                )
            # Ensure VLM never drops a required part when 3D CV clearly sees an uncovered filled seat + unused candidate!
            covered_kinds = {p.seat_kind for p in placements if not p.is_blocker_clear}
            rem_cands = [c for c in analysis.candidates if c.mark_id not in used_marks]
            inst_seats = _detect_instruction_seat_order(instruction)
            for isid in inst_seats:
                ikind = FIXTURE_SEATS_LOCAL[isid]["kind"]
                if ikind not in covered_kinds and rem_cands:
                    # Find best CV seat of this missing kind (or fallback to inst_seat)
                    cv_match = next((e for e in analysis.goal_seats if e.kind == ikind and e.seat_id not in used_seats), None)
                    sid = cv_match.seat_id if cv_match is not None else isid
                    spos = cv_match.world_pos.copy() if cv_match is not None else seat_world_pos(fx, fy, fyaw, sid)
                    if ikind == "hole_vertical":
                        best_c = max(rem_cands, key=lambda x: (1 if (x.aspect >= 1.45 or x.is_tall) else 0, -x.area_px))
                        ek = "bolt"
                    elif ikind == "hex_pocket":
                        best_c = min(rem_cands, key=lambda x: x.aspect)
                        ek = "nut"
                    else:
                        best_c = max(rem_cands, key=lambda x: x.area_px)
                        ek = best_c.est_kind
                    rem_cands.remove(best_c)
                    used_seats.add(sid)
                    covered_kinds.add(ikind)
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
                        )
                    )
                    print(f"[local_vlm] CV completeness added missing {ek}->{sid} from mark [{best_c.mark_id}]", flush=True)
            for ev in analysis.goal_seats:
                if not rem_cands:
                    break
                if ev.score >= 1.8 and ev.seat_id not in used_seats and ev.kind not in covered_kinds:
                    if ev.kind == "hole_vertical":
                        chosen = max(rem_cands, key=lambda x: (1 if (x.aspect >= 1.45 or x.is_tall) else 0, -x.area_px))
                        ek = "bolt"
                    elif ev.kind == "hex_pocket":
                        chosen = min(rem_cands, key=lambda x: x.aspect)
                        ek = "nut"
                    else:
                        chosen = max(rem_cands, key=lambda x: x.area_px)
                        ek = chosen.est_kind
                    rem_cands.remove(chosen)
                    used_seats.add(ev.seat_id)
                    covered_kinds.add(ev.kind)
                    placements.append(
                        PlannedPlacement(
                            mark_id=chosen.mark_id,
                            pick_pos=chosen.pos_world.copy(),
                            is_tall=chosen.is_tall,
                            est_kind=ek,
                            seat_id=ev.seat_id,
                            seat_pos=ev.world_pos.copy(),
                            seat_kind=ev.kind,
                            fixture_yaw=fyaw,
                            from_seat_id=chosen.from_seat_id,
                        )
                    )
            if placements:
                return placements

        # 3. Deterministic multi-view geometric goal-seat + instruction composer (works offline & on unknown tasks!)
        inst_seats = _detect_instruction_seat_order(instruction)
        cv_seats = [e.seat_id for e in analysis.goal_seats if e.seat_id in FIXTURE_SEATS_LOCAL]
        cv_custom = next((e for e in analysis.goal_seats if e.seat_id == "table_target"), None)
        if cv_seats and inst_seats:
            # Fuse CV-detected goal seats (exact physical size/location from goal images!) with instruction seat kinds & order:
            # For each requested seat kind in instruction order, pick the highest-scoring CV seat of that kind (fallback to inst_seat).
            selected_seats: list[str] = []
            used_cv: set[str] = set()
            for isid in inst_seats:
                ikind = FIXTURE_SEATS_LOCAL[isid]["kind"]
                match = next((s for s in cv_seats if s not in used_cv and FIXTURE_SEATS_LOCAL[s]["kind"] == ikind), None)
                chosen_s = match if match is not None else isid
                selected_seats.append(chosen_s)
                used_cv.add(chosen_s)
        elif cv_seats:
            # Completely novel/vague instruction ("match the goal photo") -> trust multi-view CV goal occupancy directly!
            n_target = max(1, min(2, len(analysis.candidates) if analysis.candidates else len(cv_seats)))
            selected_seats = cv_seats[:n_target]
        elif cv_custom is not None:
            selected_seats = ["table_target"]
        elif inst_seats:
            selected_seats = inst_seats
        else:
            selected_seats = ["tray"]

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

        inst_low = instruction.lower()
        for sid in selected_seats:
            if not remaining:
                break
            if sid.startswith("bore_"):
                # Match elongated bolts (aspect >= 1.65 or leaning/standing); if multiple bolts, pick by bore size / instruction
                bolt_idx = [i for i, c in enumerate(remaining) if c.aspect >= 1.65 or c.is_tall]
                if len(bolt_idx) > 1:
                    if sid == "bore_m16" or "smaller" in inst_low or "shorter" in inst_low:
                        best_i = min(bolt_idx, key=lambda i: remaining[i].area_px)
                    elif sid == "bore_m30" or "larger" in inst_low or "longer" in inst_low:
                        best_i = max(bolt_idx, key=lambda i: remaining[i].area_px)
                    else:
                        best_i = max(bolt_idx, key=lambda i: remaining[i].aspect)
                elif len(bolt_idx) == 1:
                    best_i = bolt_idx[0]
                else:
                    best_i = max(range(len(remaining)), key=lambda i: remaining[i].aspect)
                est_kind = "bolt"
            elif sid.startswith("hex_"):
                # Match compact hex nuts; if multiple nuts, match area to M24/M30/M36
                nut_idx = [i for i, c in enumerate(remaining) if not c.is_tall] or list(range(len(remaining)))
                if sid == "hex_m24":
                    best_i = min(nut_idx, key=lambda i: (remaining[i].aspect, remaining[i].area_px))
                elif sid == "hex_m36":
                    best_i = max(nut_idx, key=lambda i: (-remaining[i].aspect, remaining[i].area_px))
                else:
                    best_i = min(nut_idx, key=lambda i: remaining[i].aspect)
                est_kind = "nut"
            else:
                best_i = max(range(len(remaining)), key=lambda i: remaining[i].area_px)
                est_kind = "washer" if "washer" in inst_low else ("bolt" if remaining[best_i].aspect >= 1.45 else "unknown")

            chosen = remaining.pop(best_i)
            if sid == "table_target" and cv_custom is not None:
                spos = cv_custom.world_pos.copy()
                skind = "tray"
            else:
                spos = seat_world_pos(fx, fy, fyaw, sid)
                skind = FIXTURE_SEATS_LOCAL[sid]["kind"]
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
                )
            )
        return placements
