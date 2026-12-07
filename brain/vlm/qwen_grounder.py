"""Offline Qwen3-VL-8B Goal Grounder + Live-vs-Goal Visual Completion Verifier.

Strictly offline (`local_files_only=True`, `HF_HUB_OFFLINE=1`). Lazily loads local
Qwen3-VL-8B-Instruct weights on first call, adapting memory placement to GPU VRAM
(full BF16 on >=20 GB GPUs; auto CPU-offloaded BF16 on 8 GB local GPUs).

When weights are absent or `RC_ENABLE_VLM=0`, callers fall back cleanly to the
geometric live-vs-goal ROI comparator and symbolic parser.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from brain.perception.online_calibration import project_points
from brain.perception.part_catalog import PART_CLASSES
from brain.symskill.goal_binding import BORE_SEATS, HEX_POCKET_SEATS, GoalSpecification

ALLOWED_SEATS = frozenset({"", "tray", "matching_hex", "matching_bore", *HEX_POCKET_SEATS, *BORE_SEATS})
ALLOWED_KINDS = frozenset({"", "bolt", "nut", "washer"})
ALLOWED_POSES = frozenset({"", "upright", "standing", "lying", "flat"})
ALLOWED_QUANTIFIERS = frozenset({"one", "all", "remaining"})
ALLOWED_SIZE_SELECTORS = frozenset({None, "smallest", "largest", "middle"})

_VLM_SINGLETON: dict[str, Any] = {"loaded": False, "model": None, "processor": None, "path": None}


def vlm_enabled() -> bool:
    """Return True unless explicitly disabled via `RC_ENABLE_VLM=0`."""
    raw = os.environ.get("RC_ENABLE_VLM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _is_complete_vlm_dir(p: Path) -> bool:
    """True only when `p` holds config, tokenizer files, AND actual weight shards."""
    if not (p / "config.json").exists():
        return False
    has_tok = (p / "tokenizer.json").exists() or (p / "vocab.json").exists()
    has_weights = any(p.glob("*.safetensors")) or any(p.glob("*.bin"))
    return bool(has_tok and has_weights)


def find_qwen_vl_weights() -> Path | None:
    """Locate a complete local Qwen3-VL weights directory without any network access."""
    env_path = os.environ.get("RC_VLM_WEIGHTS", "").strip()
    if env_path:
        p = Path(env_path)
        if _is_complete_vlm_dir(p):
            return p

    candidates = [
        Path("/weights/qwen3_vl"),
        Path("weights/qwen3_vl"),
        Path("out/weights/qwen3_vl"),
    ]
    for p in candidates:
        if _is_complete_vlm_dir(p):
            return p

    hf_hub = Path.home() / ".cache/huggingface/hub"
    if hf_hub.exists():
        matches = sorted(
            hf_hub.glob("models--*reality-check-brain-weights/snapshots/*/qwen3_vl/config.json"),
            key=lambda fp: fp.stat().st_mtime,
            reverse=True,
        )
        for fp in matches:
            if _is_complete_vlm_dir(fp.parent):
                return fp.parent
    return None


def _ensure_vlm_loaded() -> tuple[Any, Any] | None:
    """Lazily load Qwen3-VL-8B-Instruct offline; returns `(model, processor)` or `None`."""
    if not vlm_enabled():
        return None
    if _VLM_SINGLETON["loaded"]:
        if _VLM_SINGLETON["model"] is None:
            return None
        return _VLM_SINGLETON["model"], _VLM_SINGLETON["processor"]

    _VLM_SINGLETON["loaded"] = True
    weights_dir = find_qwen_vl_weights()
    if weights_dir is None:
        return None

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(str(weights_dir), local_files_only=True)
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if vram_gb >= 20.0:
                kwargs["device_map"] = "cuda:0"
            else:
                # 4-bit NF4 keeps Qwen3-VL-8B (~5.5 GB) resident on 8 GB GPUs with fast GPU inference.
                try:
                    from transformers import BitsAndBytesConfig

                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                    kwargs["device_map"] = "cuda:0"
                    kwargs.pop("dtype", None)
                except Exception:
                    gpu_cap = max(3, int(vram_gb) - 3)
                    kwargs["device_map"] = "auto"
                    kwargs["max_memory"] = {0: f"{gpu_cap}GiB", "cpu": "24GiB"}
        else:
            kwargs["device_map"] = "cpu"

        model = AutoModelForImageTextToText.from_pretrained(str(weights_dir), **kwargs).eval()
        _VLM_SINGLETON["model"] = model
        _VLM_SINGLETON["processor"] = processor
        _VLM_SINGLETON["path"] = str(weights_dir)
        return model, processor
    except Exception:
        _VLM_SINGLETON["model"] = None
        _VLM_SINGLETON["processor"] = None
        return None


def _extract_json_block(text: str) -> Any | None:
    """Extract the first JSON object or array from a VLM response string."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        i0 = cleaned.find(start_ch)
        i1 = cleaned.rfind(end_ch)
        if i0 != -1 and i1 > i0:
            try:
                return json.loads(cleaned[i0 : i1 + 1])
            except json.JSONDecodeError:
                continue
    return None


def parse_vlm_goal_json(raw_text: str) -> list[GoalSpecification] | None:
    """Validate and convert VLM JSON output into strict `GoalSpecification` objects."""
    data = _extract_json_block(raw_text)
    if data is None:
        return None
    items = data.get("goals") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        return None

    specs: list[GoalSpecification] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        target_class = item.get("target_class")
        if target_class is not None:
            target_class = str(target_class).strip()
            if target_class not in PART_CLASSES:
                target_class = None

        kind = str(item.get("part_kind", "") or "").strip().lower()
        if kind not in ALLOWED_KINDS:
            kind = ""
        if not kind and target_class:
            kind = target_class.split("_", 1)[0]

        seat = str(item.get("seat", "") or "").strip().lower()
        if seat not in ALLOWED_SEATS:
            seat = ""

        pose = str(item.get("pose", "") or "").strip().lower()
        if pose not in ALLOWED_POSES:
            pose = ""

        on_kind = str(item.get("on_kind", "") or "").strip().lower()
        if on_kind not in ALLOWED_KINDS:
            on_kind = ""

        quantifier = str(item.get("quantifier", "one") or "one").strip().lower()
        if quantifier not in ALLOWED_QUANTIFIERS:
            quantifier = "one"

        size_sel = item.get("size_selector")
        if size_sel is not None:
            size_sel = str(size_sel).strip().lower()
            if size_sel not in ALLOWED_SIZE_SELECTORS:
                size_sel = None

        order = int(item.get("order", idx)) if str(item.get("order", idx)).lstrip("-").isdigit() else idx
        if not kind and not target_class:
            continue
        if not seat and not on_kind and not pose:
            continue

        specs.append(
            GoalSpecification(
                target_class=target_class,
                seat=seat,
                pose=pose,
                order=order,
                instruction_evidence=("vlm_goal_views",),
                part_kind=kind,
                size_selector=size_sel,
                quantifier=quantifier,
                on_kind=on_kind,
            )
        )
    return specs if specs else None


def parse_vlm_verification_json(raw_text: str) -> dict[str, Any] | None:
    """Validate VLM completion verification JSON into `{completed, confidence, reason}`."""
    data = _extract_json_block(raw_text)
    if not isinstance(data, dict) or "completed" not in data:
        return None
    completed = bool(data["completed"])
    try:
        conf = float(np.clip(float(data.get("confidence", 0.5)), 0.0, 1.0))
    except (TypeError, ValueError):
        conf = 0.5
    reason = str(data.get("reason", "")).strip()[:200]
    return {"completed": completed, "confidence": conf, "reason": reason}


def _annotate_som(
    rgb: np.ndarray,
    parts_2d: list[tuple[str, str, tuple[float, float]]],
) -> np.ndarray:
    """Draw compact Set-of-Mark tags `[pid:cls]` on an RGB frame for VLM grounding."""
    img = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    for pid, cls_name, (u, v) in parts_2d:
        iu, iv = round(u), round(v)
        if not (0 <= iu < w and 0 <= iv < h):
            continue
        cv2.circle(img, (iu, iv), 6, (0, 230, 255), 2)
        label = f"{pid}:{cls_name}"
        cv2.putText(
            img,
            label,
            (min(w - 90, max(4, iu + 8)), max(16, iv - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )
    return img


def _run_vlm_chat(images_rgb: list[np.ndarray], prompt_text: str, *, max_new_tokens: int = 256) -> str | None:
    """Run one offline Qwen3-VL generation call on RGB numpy arrays + text prompt."""
    loaded = _ensure_vlm_loaded()
    if loaded is None:
        return None
    model, processor = loaded
    try:
        import torch
        from PIL import Image

        pil_images = []
        for im in images_rgb:
            arr = np.asarray(im, dtype=np.uint8)
            if arr.shape[1] > 448:
                scale = 448.0 / float(arr.shape[1])
                arr = cv2.resize(
                    arr, (448, max(28, round(arr.shape[0] * scale))), interpolation=cv2.INTER_AREA
                )
            pil_images.append(Image.fromarray(arr, mode="RGB"))
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in pil_images]
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=pil_images, padding=True, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
        return str(processor.batch_decode(trimmed, skip_special_tokens=True)[0])
    except Exception:
        return None


def ground_goals_from_vlm(
    instruction: str,
    cur_frames: dict[str, np.ndarray],
    goal_frames: dict[str, np.ndarray],
    perceived_parts: dict[str, tuple[str, np.ndarray, Any]] | None = None,
    cam_models: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[GoalSpecification] | None:
    """Ground natural-language instruction + live views + goal views into `GoalSpecification`s."""
    if not goal_frames:
        return None
    images: list[np.ndarray] = []
    view_desc: list[str] = []
    for vname in ("left", "right"):
        if vname in cur_frames:
            frame = cur_frames[vname]
            if perceived_parts and cam_models and vname in cam_models:
                K, T_cam = cam_models[vname]
                pts_2d = []
                for pid, (cls_name, T_p, _cov) in perceived_parts.items():
                    if pid == "fixture":
                        continue
                    uv, front = project_points(T_p[:3, 3][None, :], T_cam, K)
                    if bool(front[0]):
                        pts_2d.append((pid, cls_name, (float(uv[0, 0]), float(uv[0, 1]))))
                frame = _annotate_som(frame, pts_2d)
            images.append(frame)
            view_desc.append(f"CURRENT_{vname.upper()}")
    for vname in ("left", "right"):
        if vname in goal_frames:
            images.append(goal_frames[vname])
            view_desc.append(f"GOAL_{vname.upper()}")

    if not images:
        return None

    prompt = (
        f"You are a robotic assembly planner. Images in order: {', '.join(view_desc)}.\n"
        f"Instruction: {instruction}\n"
        "Compare CURRENT views against GOAL views to resolve any ambiguity in part choice, "
        "target seat, target posture, or step order.\n"
        "Allowed seats: tray, bore_m16, bore_m24, bore_m30, hex_m24, hex_m30, hex_m36, "
        "matching_bore, matching_hex, or empty string when placing on another part.\n"
        "Allowed part_kind / on_kind: bolt, nut, washer, or empty string.\n"
        "Allowed pose: upright, standing, lying, flat, or empty string.\n"
        "Return ONLY JSON: "
        '{"goals": [{"part_kind": "...", "target_class": null, "seat": "...", '
        '"pose": "...", "on_kind": "...", "order": 0, "quantifier": "one"}]}'
    )
    reply = _run_vlm_chat(images, prompt, max_new_tokens=320)
    if reply is None:
        return None
    return parse_vlm_goal_json(reply)


def _crop_roi(rgb: np.ndarray, uv: np.ndarray, *, pad_px: int = 48) -> np.ndarray | None:
    """Extract a zoomed square-ish RGB crop around projected 2D vertices `uv`."""
    img = np.asarray(rgb, dtype=np.uint8)
    h, w = img.shape[:2]
    if len(uv) == 0:
        return None
    u0 = max(0, int(np.floor(uv[:, 0].min())) - pad_px)
    u1 = min(w, int(np.ceil(uv[:, 0].max())) + pad_px)
    v0 = max(0, int(np.floor(uv[:, 1].min())) - pad_px)
    v1 = min(h, int(np.ceil(uv[:, 1].max())) + pad_px)
    if (u1 - u0) < 16 or (v1 - v0) < 16:
        return None
    return img[v0:v1, u0:u1]


def verify_completion_with_vlm(
    goal_desc: str,
    live_frames: dict[str, np.ndarray],
    goal_frames: dict[str, np.ndarray],
    *,
    wrist_frame: np.ndarray | None = None,
    target_verts_world: np.ndarray | None = None,
    cam_models: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any] | None:
    """Ask Qwen3-VL-8B whether the unoccluded live scene matches the goal views for `goal_desc`.

    When `target_verts_world` and `cam_models` are supplied, sends zoomed ROI crops of LIVE
    vs GOAL around the target region so small fasteners fill the VLM's vision tokens.
    """
    images: list[np.ndarray] = []
    labels: list[str] = []
    pts_w = (
        np.asarray(target_verts_world, dtype=np.float64).reshape(-1, 3)
        if target_verts_world is not None and len(target_verts_world) > 0
        else None
    )
    for vname in ("left", "right"):
        if vname in live_frames and vname in goal_frames:
            live_im = np.asarray(live_frames[vname], dtype=np.uint8)
            goal_im = np.asarray(goal_frames[vname], dtype=np.uint8)
            if pts_w is not None and cam_models and vname in cam_models:
                K, T_cam = cam_models[vname]
                uv, front = project_points(pts_w, T_cam, K)
                valid = front & np.isfinite(uv).all(axis=1)
                if np.any(valid):
                    lc = _crop_roi(live_im, uv[valid], pad_px=56)
                    gc = _crop_roi(goal_im, uv[valid], pad_px=56)
                    if lc is not None and gc is not None:
                        images.extend([lc, gc])
                        labels.extend([f"LIVE_{vname.upper()}_CROP", f"GOAL_{vname.upper()}_CROP"])
                        continue
            images.extend([live_im, goal_im])
            labels.extend([f"LIVE_{vname.upper()}", f"GOAL_{vname.upper()}"])
    if wrist_frame is not None:
        images.append(np.asarray(wrist_frame, dtype=np.uint8))
        labels.append("LIVE_WRIST_CLOSEUP")
    if not images:
        return None

    prompt = (
        f"You are verifying robotic assembly completion. Images in order: {', '.join(labels)}.\n"
        f"Target sub-goal: {goal_desc}\n"
        "Compare each LIVE view directly against its paired GOAL view (ignore any robot gripper/shadow).\n"
        "Answer true if the target part is in the same assembled position and seating as in the GOAL view; "
        "answer false if the part is missing from the target location or in a different position.\n"
        'Return ONLY JSON: {"completed": true/false, "confidence": 0.0-1.0, "reason": "brief"}'
    )
    reply = _run_vlm_chat(images, prompt, max_new_tokens=128)
    if reply is None:
        return None
    return parse_vlm_verification_json(reply)


def compare_live_vs_goal_roi(
    target_verts_world: np.ndarray,
    live_frames: dict[str, np.ndarray],
    goal_frames: dict[str, np.ndarray],
    cam_models: dict[str, tuple[np.ndarray, np.ndarray]],
    arm_masks: dict[str, np.ndarray] | None = None,
    *,
    pad_px: int = 12,
) -> dict[str, Any]:
    """Fast geometric live-vs-goal appearance & edge similarity inside the target part's ROI.

    Works strictly from calibrated static cameras (`left`, `right`) and masks out the robot
    arm so arm position differences never penalize the score. Returns similarity in `[0, 1]`.
    """
    pts_w = np.asarray(target_verts_world, dtype=np.float64).reshape(-1, 3)
    if len(pts_w) == 0 or not goal_frames:
        return {"ok": False, "score": 0.0, "per_view": {}}

    per_view: dict[str, float] = {}
    for vname in ("left", "right"):
        if vname not in live_frames or vname not in goal_frames or vname not in cam_models:
            continue
        live = np.asarray(live_frames[vname], dtype=np.uint8)
        goal = np.asarray(goal_frames[vname], dtype=np.uint8)
        if live.shape != goal.shape:
            continue
        h, w = live.shape[:2]
        K, T_cam = cam_models[vname]
        uv, front = project_points(pts_w, T_cam, K)
        valid = front & np.isfinite(uv).all(axis=1)
        if not np.any(valid):
            continue
        u0 = max(0, int(np.floor(uv[valid, 0].min())) - pad_px)
        u1 = min(w, int(np.ceil(uv[valid, 0].max())) + pad_px)
        v0 = max(0, int(np.floor(uv[valid, 1].min())) - pad_px)
        v1 = min(h, int(np.ceil(uv[valid, 1].max())) + pad_px)
        if (u1 - u0) < 8 or (v1 - v0) < 8:
            continue

        roi_live = live[v0:v1, u0:u1]
        roi_goal = goal[v0:v1, u0:u1]
        mask = np.ones((v1 - v0, u1 - u0), dtype=bool)
        if arm_masks and vname in arm_masks:
            mask &= ~np.asarray(arm_masks[vname][v0:v1, u0:u1], dtype=bool)
        if int(np.count_nonzero(mask)) < 24:
            continue

        # Normalized color similarity (Lab delta-E) + gradient magnitude correlation.
        lab_l = cv2.cvtColor(roi_live, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_g = cv2.cvtColor(roi_goal, cv2.COLOR_RGB2LAB).astype(np.float32)
        de = np.linalg.norm(lab_l[mask] - lab_g[mask], axis=1)
        color_sim = float(np.exp(-float(np.median(de)) / 28.0))

        gl = cv2.cvtColor(roi_live, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gg = cv2.cvtColor(roi_goal, cv2.COLOR_RGB2GRAY).astype(np.float32)
        el = np.hypot(cv2.Sobel(gl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gl, cv2.CV_32F, 0, 1, ksize=3))[
            mask
        ]
        eg = np.hypot(cv2.Sobel(gg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gg, cv2.CV_32F, 0, 1, ksize=3))[
            mask
        ]
        el_c = el - float(el.mean())
        eg_c = eg - float(eg.mean())
        denom = float(np.linalg.norm(el_c) * np.linalg.norm(eg_c))
        edge_sim = (
            float(np.clip((float(np.dot(el_c, eg_c)) / denom + 1.0) * 0.5, 0.0, 1.0)) if denom > 1e-6 else 0.5
        )

        per_view[vname] = round(0.55 * color_sim + 0.45 * edge_sim, 4)

    if not per_view:
        return {"ok": False, "score": 0.0, "per_view": {}}
    best_score = float(max(per_view.values()))
    return {"ok": True, "score": best_score, "per_view": per_view}


def perceive_goal_views(
    perc: Any,
    goal_frames: dict[str, np.ndarray],
    calibration: Any,
    fixture_pose: np.ndarray,
    *,
    q_goal: np.ndarray | None = None,
    opening_goal: float = 1.0,
) -> dict[str, Any]:
    """Run the existing multi-view keypoint + 6D CAD perception pipeline on static goal views.

    Stateless: does not overwrite `perc._last_*` or mutate the live object tracker.
    Returns perceived 3D goal objects, per-view keypoint/part heatmaps, and camera modes
    so both the VLM goal grounder and the completion verifier operate on structured 3D/2D
    robotics perception features rather than raw RGB pixels alone.
    """
    from types import SimpleNamespace

    from brain.perception.joint_multicam_fusion import raster_occluder

    views = [v for v in ("left", "right") if v in goal_frames]
    if not views or perc is None or calibration is None:
        return {"objects": [], "maps": {}, "modes": {}}

    q_arr = np.zeros(6, dtype=np.float64) if q_goal is None else np.asarray(q_goal, dtype=np.float64)
    rgbs = [np.asarray(goal_frames[v], dtype=np.uint8) for v in views]
    batched_maps = perc.kp.maps_batch(rgbs)
    maps_by_view: dict[str, Any] = {}
    modes: dict[str, Any] = {}
    for v, rgb, maps in zip(views, rgbs, batched_maps, strict=True):
        frame = SimpleNamespace(
            view=v,
            rgb=rgb,
            q=q_arr,
            opening=float(opening_goal),
            timestamp=0.0,
        )
        m, _pix = perc.measurement_factors(frame, maps, calibration, None)
        raster_occluder(m, perc.local, fixture_pose, boxes=perc.fixture_boxes)
        maps_by_view[v] = maps
        modes[v] = m

    objects = perc.objects.estimate(modes, calibration.plane, calibration.covariance)
    return {
        "objects": objects,
        "maps": maps_by_view,
        "modes": modes,
    }


def infer_goals_from_perceived_goal_views(
    goal_objects: list[dict[str, Any]],
    fixture_pose: np.ndarray,
    *,
    seat_radius_m: float = 0.032,
) -> list[GoalSpecification]:
    """Infer `GoalSpecification`s directly from 3D perceived goal-view objects + fixture CAD seats.

    Provides a fast, zero-VLM-weight geometric goal grounder when natural-language regex
    parsing is ambiguous or Qwen3-VL weight shards are not locally cached.
    """
    from brain.perception.part_catalog import part_kind
    from brain.symskill.collision import FIXTURE_SEATS_LOCAL

    if not goal_objects:
        return []
    fpose_inv = np.linalg.inv(np.asarray(fixture_pose, dtype=np.float64))
    specs: list[GoalSpecification] = []
    for idx, obj in enumerate(goal_objects):
        cls_name = str(obj.get("class") or obj.get("type_id") or "")
        if cls_name not in PART_CLASSES:
            continue
        T_w = obj.get("T")
        if T_w is None:
            continue
        T_arr = np.asarray(T_w, dtype=np.float64)
        if T_arr.shape != (4, 4):
            continue
        p_loc = fpose_inv[:3, :3] @ T_arr[:3, 3] + fpose_inv[:3, 3]
        best_seat = ""
        best_d = seat_radius_m
        for seat_id, seat_spec in FIXTURE_SEATS_LOCAL.items():
            sxy = np.asarray(seat_spec["xy"], dtype=np.float64)
            d_xy = float(np.linalg.norm(p_loc[:2] - sxy))
            if seat_id == "tray":
                if (
                    not best_seat
                    and abs(float(p_loc[0] - sxy[0])) <= 0.055
                    and abs(float(p_loc[1] - sxy[1])) <= 0.115
                ):
                    best_seat = "tray"
            elif d_xy < best_d:
                best_d = d_xy
                best_seat = seat_id
        if best_seat:
            specs.append(
                GoalSpecification(
                    target_class=cls_name,
                    seat=best_seat,
                    order=idx,
                    instruction_evidence=("perceived_goal_views_3d",),
                    part_kind=part_kind(cls_name),
                    quantifier="one",
                )
            )
    return specs


def compare_live_vs_goal_features(
    target_verts_world: np.ndarray,
    live_frames: dict[str, np.ndarray],
    goal_frames: dict[str, np.ndarray],
    cam_models: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    live_part_probs: dict[str, np.ndarray] | None = None,
    goal_part_probs: dict[str, np.ndarray] | None = None,
    arm_masks: dict[str, np.ndarray] | None = None,
    pad_px: int = 12,
) -> dict[str, Any]:
    """Compare live vs goal views using both RGB/edge ROI similarity and detector part-probability maps."""
    rgb_res = compare_live_vs_goal_roi(
        target_verts_world, live_frames, goal_frames, cam_models, arm_masks=arm_masks, pad_px=pad_px
    )
    if not live_part_probs or not goal_part_probs:
        return rgb_res

    pts_w = np.asarray(target_verts_world, dtype=np.float64).reshape(-1, 3)
    prob_per_view: dict[str, float] = {}
    for vname in ("left", "right"):
        if vname not in live_part_probs or vname not in goal_part_probs or vname not in cam_models:
            continue
        pl = np.asarray(live_part_probs[vname], dtype=np.float32)
        pg = np.asarray(goal_part_probs[vname], dtype=np.float32)
        if pl.shape != pg.shape:
            continue
        h, w = pl.shape[:2]
        K, T_cam = cam_models[vname]
        uv, front = project_points(pts_w, T_cam, K)
        valid = front & np.isfinite(uv).all(axis=1)
        if not np.any(valid):
            continue
        # Scale UV to heatmap resolution if downsampled.
        sx = float(w) / 640.0
        sy = float(h) / 360.0
        u0 = max(0, int(np.floor(uv[valid, 0].min() * sx)) - max(2, int(pad_px * sx)))
        u1 = min(w, int(np.ceil(uv[valid, 0].max() * sx)) + max(2, int(pad_px * sx)))
        v0 = max(0, int(np.floor(uv[valid, 1].min() * sy)) - max(2, int(pad_px * sy)))
        v1 = min(h, int(np.ceil(uv[valid, 1].max() * sy)) + max(2, int(pad_px * sy)))
        if (u1 - u0) < 3 or (v1 - v0) < 3:
            continue
        roi_l = pl[v0:v1, u0:u1]
        roi_g = pg[v0:v1, u0:u1]
        if arm_masks and vname in arm_masks:
            am = cv2.resize(arm_masks[vname].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[
                v0:v1, u0:u1
            ]
            keep = am == 0
            if int(np.count_nonzero(keep)) < 6:
                continue
            diff = np.abs(roi_l[keep] - roi_g[keep])
        else:
            diff = np.abs(roi_l - roi_g)
        prob_per_view[vname] = round(float(np.exp(-float(np.mean(diff)) / 0.25)), 4)

    if not prob_per_view:
        return rgb_res
    prob_score = float(max(prob_per_view.values()))
    fused = 0.55 * float(rgb_res["score"]) + 0.45 * prob_score if rgb_res["ok"] else prob_score
    return {
        "ok": True,
        "score": round(fused, 4),
        "rgb_score": rgb_res["score"],
        "prob_score": round(prob_score, 4),
        "per_view": rgb_res["per_view"],
        "prob_per_view": prob_per_view,
    }
