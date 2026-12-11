#!/usr/bin/env python3
"""Offline episode debug recorder for Track C manipulation episodes.

Runs the exact same code path as `scripts/symskill_hybrid_eval.py run_hybrid(perception_fed=True)`,
hooking `ObservedEngineAdapter._observe_step` and perception/planner boundaries from the outside
without modifying runtime decisions or RNG state.

Saves per-tick RGB frames, perception internals (DINOv3 PCA, detections/masks, heatmaps,
estimated-camera CAD reprojections, 3D reconstruction points), MuJoCo visual geom poses,
robot belief, estimated cameras/table, planner events, grasp candidates, and (in a separate
display-only file) simulator ground truth.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

VIEWS = ("wrist", "left", "right")
SURFACE_NAMES = ("table", "part", "fixture", "robot", "hand", "other")
SURFACE_COLORS_BGR = np.array(
    [
        [80, 68, 56],  # table: muted slate
        [30, 170, 255],  # part: bright amber/orange
        [230, 210, 30],  # fixture: cyan
        [241, 102, 99],  # robot: indigo
        [153, 72, 236],  # hand: magenta
        [90, 90, 90],  # other: grey
    ],
    dtype=np.float32,
)


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _mat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    return [float(v) for v in Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()]


def _write_mesh_bin(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.ascontiguousarray(verts, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<II", len(v), len(f)))
        fh.write(v.tobytes())
        fh.write(f.tobytes())
    tmp.replace(path)


def _export_mujoco_and_cad_meshes(env, meshes_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """Export non-room MuJoCo visual meshes and official catalogue CAD meshes to `meshes_dir`."""
    import mujoco
    import trimesh

    meshes_dir.mkdir(parents=True, exist_ok=True)
    m = env.model
    geoms_static: list[dict] = []
    mesh_files: dict[str, str] = {}

    for gid in range(int(m.ngeom)):
        b = int(m.geom_bodyid[gid])
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        gtype = int(m.geom_type[gid])
        did = int(m.geom_dataid[gid])
        mname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, did) or "") if gtype == 7 and did >= 0 else ""
        grp = int(m.geom_group[gid])
        if mname.startswith("room_") or gname.startswith("room_") or bname.startswith("room_"):
            continue
        if gname in ("floor", "ceiling") or "wall" in gname:
            continue
        if grp not in (0, 1, 2) or gname.endswith("_col"):
            continue

        matid = int(m.geom_matid[gid])
        rgba = (m.mat_rgba[matid] if matid >= 0 else m.geom_rgba[gid]).astype(float).tolist()
        # Distinguish truth parts vs robot/gripper/fixture/table for layer toggles in the 3D viewer.
        if bname.startswith("part_"):
            category = "truth_part"
            # Give metallic steel appearance to fastener parts if material is neutral grey
            if abs(rgba[0] - 0.5) < 0.05 and abs(rgba[1] - 0.5) < 0.05 and abs(rgba[2] - 0.5) < 0.05:
                rgba = [0.76, 0.79, 0.84, 1.0]
        elif bname == "fixture":
            category = "fixture"
            if "text" in gname:
                rgba = [0.95, 0.96, 0.98, 1.0]
            elif abs(rgba[0] - 0.5) < 0.05 and abs(rgba[1] - 0.5) < 0.05:
                rgba = [0.06, 0.68, 0.78, 1.0]
        elif bname == "world":
            category = "table"
            if gname == "table" and abs(rgba[0] - 0.5) < 0.05:
                rgba = [0.36, 0.40, 0.46, 1.0]
        elif bname.startswith("gripper/") or gname in ("wrist_mount_visual", "wrist_camera_visual"):
            category = "gripper"
            if bname.startswith("gripper/") and abs(rgba[0] - 0.5) < 0.05:
                rgba = [0.16, 0.18, 0.22, 1.0] if "pad" not in bname else [0.28, 0.30, 0.35, 1.0]
        else:
            category = "robot"

        mesh_key = None
        if gtype == 7 and did >= 0 and mname:
            safe = mname.replace("/", "__")
            # Part meshes are task-specific (e.g. mesh_bolt may be M16 or M30 depending on task!),
            # so disambiguate them by the part_id when available.
            if bname.startswith("part_"):
                part_key = bname[len("part_") :]
                part_obj = getattr(env, "_parts", {}).get(part_key)
                part_id = getattr(getattr(part_obj, "part", None), "part_id", None)
                if part_id:
                    safe = f"mjpart__{part_id}"
                else:
                    safe = f"mj__{safe}__{int(m.mesh_vertnum[did])}"
            else:
                safe = f"mj__{safe}"
            fname = f"{safe}.bin"
            vadr = int(m.mesh_vertadr[did])
            vnum = int(m.mesh_vertnum[did])
            fadr = int(m.mesh_faceadr[did])
            fnum = int(m.mesh_facenum[did])
            verts = m.mesh_vert[vadr : vadr + vnum]
            faces = m.mesh_face[fadr : fadr + fnum]
            _write_mesh_bin(meshes_dir / fname, verts, faces)
            mesh_key = safe
            mesh_files[safe] = fname

        geoms_static.append(
            {
                "gid": gid,
                "body": bname,
                "name": gname,
                "type": gtype,  # 2=sphere, 3=capsule, 5=cylinder, 6=box, 7=mesh
                "mesh": mesh_key,
                "category": category,
                "size": [float(s) for s in m.geom_size[gid]],
                "rgba": [float(c) for c in rgba],
            }
        )

    # Export official catalogue CAD meshes for translucent belief rendering in Three.js.
    fasteners_dir = REPO / "assets" / "official" / "fasteners"
    for obj_path in sorted(fasteners_dir.glob("*.obj")):
        if obj_path.stem.endswith("_hull"):
            continue
        key = f"cad__{obj_path.stem}"
        fname = f"{key}.bin"
        if not (meshes_dir / fname).exists():
            mesh = trimesh.load_mesh(obj_path, process=False)
            _write_mesh_bin(meshes_dir / fname, np.asarray(mesh.vertices), np.asarray(mesh.faces))
        mesh_files[key] = fname

    fixture_stl = REPO / "assets" / "official" / "fixture" / "fixture_body.stl"
    if fixture_stl.exists():
        key = "cad__fixture"
        fname = f"{key}.bin"
        if not (meshes_dir / fname).exists():
            mesh = trimesh.load_mesh(fixture_stl, process=False)
            _write_mesh_bin(meshes_dir / fname, np.asarray(mesh.vertices) * 0.001, np.asarray(mesh.faces))
        mesh_files[key] = fname

    return geoms_static, mesh_files


def _save_jpeg(path: Path, rgb: np.ndarray, quality: int = 86) -> None:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])


def _compute_dinov3_maps(
    held_kp, rgbs_by_view: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run DINOv3 backbone + heads on all views for PCA feature RGB, surface masks, and part heat."""
    import torch

    from brain.perception.held_keypoint_observations import HEIGHT, STRIDE, backbone_tokens, normalise

    views = [v for v in VIEWS if v in rgbs_by_view]
    if not views or held_kp is None:
        return {}, {}, {}
    stack = np.stack([rgbs_by_view[v] for v in views], axis=0)
    with torch.inference_mode():
        x = normalise(torch.as_tensor(stack, device=held_kp.device))
        with torch.autocast(held_kp.device.type, dtype=torch.bfloat16, enabled=held_kp.device.type == "cuda"):
            tokens = backbone_tokens(held_kp.backbone, x, held_kp.cfg["scale"])
            heat_logits, _reg, surf_logits = held_kp.heads(tokens, x)
        rows = HEIGHT // STRIDE
        heat = heat_logits[:, :, :rows].float().sigmoid().cpu().numpy()
        surf = (surf_logits[:, :, :rows].float() / held_kp.temperature).softmax(1).cpu().numpy()
        last_tok = tokens[-1].float().cpu().numpy()  # (B, C, h, w)

    # Joint PCA across the 3 cameras for consistent cross-view colour semantics.
    B, C, h, w = last_tok.shape
    flat = last_tok.transpose(0, 2, 3, 1).reshape(-1, C)
    centered = flat - flat.mean(axis=0, keepdims=True)
    # Economy SVD via covariance (C x C is small, e.g. 384x384 or 768x768)
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)
    _eigvals, eigvecs = np.linalg.eigh(cov)
    top3 = eigvecs[:, -3:][:, ::-1].copy()  # (C, 3)
    # Deterministic sign orientation so colours stay stable across frames
    for c_idx in range(3):
        anchor = int(np.argmax(np.abs(top3[:, c_idx])))
        if top3[anchor, c_idx] < 0:
            top3[:, c_idx] *= -1.0
    proj = (centered @ top3).reshape(B, h, w, 3)
    lo = np.percentile(proj, 2.0, axis=(0, 1, 2), keepdims=True)
    hi = np.percentile(proj, 98.0, axis=(0, 1, 2), keepdims=True)
    normed = np.clip((proj - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)

    pca_imgs: dict[str, np.ndarray] = {}
    surf_maps: dict[str, np.ndarray] = {}
    dino_heat: dict[str, np.ndarray] = {}
    for i, v in enumerate(views):
        # Crop bottom padding rows proportionally (360 / 368)
        crop_h = max(1, round(h * 360.0 / 368.0))
        img_small = (normed[i, :crop_h] * 255.0).astype(np.uint8)
        pca_imgs[v] = cv2.resize(img_small, (640, 360), interpolation=cv2.INTER_LINEAR)
        surf_maps[v] = surf[i]
        dino_heat[v] = heat[i]
    return pca_imgs, surf_maps, dino_heat


def _render_det_overlay(
    rgb: np.ndarray,
    surf: np.ndarray | None,
    mode,
    conv_maps,
    part_names: tuple[str, ...],
) -> tuple[np.ndarray, list[dict]]:
    """Render DINOv3 surface masks + ConvNeXt detection peaks & labels onto RGB."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    if surf is not None:
        cls_map = np.argmax(surf, axis=0)  # (90, 160)
        color_small = SURFACE_COLORS_BGR[cls_map]
        color_full = cv2.resize(color_small, (640, 360), interpolation=cv2.INTER_NEAREST)
        # Stronger alpha on parts/fixture/hand, subtle on table/robot/other
        alpha_map = np.where((cls_map == 1) | (cls_map == 2) | (cls_map == 4), 0.42, 0.14).astype(np.float32)
        alpha_full = cv2.resize(alpha_map, (640, 360), interpolation=cv2.INTER_NEAREST)[:, :, None]
        bgr = bgr * (1.0 - alpha_full) + color_full * alpha_full
    canvas = np.clip(bgr, 0, 255).astype(np.uint8)

    dets_json: list[dict] = []
    if mode is not None and len(mode.uv) > 0:
        for i in range(len(mode.uv)):
            probs = mode.classes[i]
            best_c = int(np.argmax(probs))
            best_p = float(probs[best_c])
            cls_name = part_names[best_c] if best_c < len(part_names) else f"cls{best_c}"
            u, v = float(mode.uv[i, 0]), float(mode.uv[i, 1])
            ep = (
                mode.endpoints[i].tolist() if mode.endpoints is not None and i < len(mode.endpoints) else None
            )
            if best_p >= 0.05 or i < 5:
                dets_json.append(
                    {"u": round(u, 1), "v": round(v, 1), "cls": cls_name, "prob": round(best_p, 3)}
                )
            if best_p < 0.08:
                continue
            color = (40, 220, 120) if best_p >= 0.5 else (40, 185, 255) if best_p >= 0.2 else (120, 140, 255)
            cx, cy = round(u), round(v)
            cv2.circle(canvas, (cx, cy), 6, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)
            if ep is not None and cls_name.startswith("bolt"):
                p0 = (round(ep[0][0]), round(ep[0][1]))
                p1 = (round(ep[1][0]), round(ep[1][1]))
                cv2.line(canvas, p1, p0, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, p0, 4, (0, 120, 255), -1, cv2.LINE_AA)  # head
            label = f"{cls_name} {best_p:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            lx = min(max(4, cx + 8), 634 - tw)
            ly = min(max(th + 6, cy - 6), 354)
            cv2.rectangle(canvas, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 3), (15, 23, 41), -1)
            cv2.putText(canvas, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    # Also overlay decoded fixture keypoints from ConvNeXt if available
    if conv_maps is not None:
        from brain.perception.keypoint_observations import Keypoints as ConvKp

        uv_all, prob_all = ConvKp.decode(*conv_maps)
        for j in range(15, len(uv_all)):
            if float(prob_all[j]) >= 0.25:
                fx, fy = round(float(uv_all[j, 0])), round(float(uv_all[j, 1]))
                cv2.drawMarker(canvas, (fx, fy), (235, 220, 40), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)

    # Small legend bar at bottom-left
    legend_items = [("part", (30, 170, 255)), ("fixture", (230, 210, 30)), ("robot", (241, 102, 99))]
    x0 = 8
    for lname, lcol in legend_items:
        cv2.rectangle(canvas, (x0, 342), (x0 + 10, 352), lcol, -1)
        cv2.putText(
            canvas, lname, (x0 + 14, 351), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 236, 245), 1, cv2.LINE_AA
        )
        x0 += 62
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), dets_json


def _render_heat_overlay(
    rgb: np.ndarray,
    conv_maps,
    dino_heat: np.ndarray | None,
    n_conv_parts: int,
) -> np.ndarray:
    """Render combined ConvNeXt + DINOv3 part objectness / keypoint heatmap over darkened RGB."""
    from brain.perception.joint_pose import part_presence

    hm_part = np.zeros((90, 160), dtype=np.float32)
    peak_conv = 0.0
    if conv_maps is not None:
        hm = conv_maps[0]
        p_conv = part_presence(hm[:n_conv_parts]).astype(np.float32)
        peak_conv = float(p_conv.max())
        hm_part = np.maximum(hm_part, p_conv)
    peak_dino = 0.0
    if dino_heat is not None:
        p_dino = dino_heat[:13].max(axis=0).astype(np.float32)
        peak_dino = float(p_dino.max())
        hm_part = np.maximum(hm_part, p_dino)

    hm_up = cv2.resize(hm_part, (640, 360), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm_up * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO)
    base_bgr = (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32) * 0.42).astype(np.uint8)
    alpha = np.clip(0.25 + 0.72 * hm_up, 0.25, 0.92)[:, :, None]
    blend = np.clip(base_bgr * (1.0 - alpha) + cmap_bgr * alpha, 0, 255).astype(np.uint8)

    txt = f"Peak part heat: ConvNeXt={peak_conv:.2f}  DINOv3={peak_dino:.2f}"
    cv2.rectangle(blend, (6, 6), (345, 26), (15, 23, 41), -1)
    cv2.putText(blend, txt, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(blend, cv2.COLOR_BGR2RGB)


def _render_reproj_overlay(
    rgb: np.ndarray,
    T_cam_world: np.ndarray | None,
    K: np.ndarray | None,
    belief_objs: list[dict],
    cad_verts: dict[str, np.ndarray],
    fixture_verts: np.ndarray | None,
) -> np.ndarray:
    """Reproject belief CAD silhouettes through the ESTIMATED camera pose onto RGB."""
    from brain.perception.online_calibration import project_points

    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if T_cam_world is None or K is None:
        return rgb

    overlay = canvas.copy()
    # Filter ultra-low existence clutter (<0.05) and draw low->high existence so important objects stay crisp on top
    ordered_objs = sorted(
        [o for o in belief_objs if o["id"] == "fixture" or float(o["existence"]) >= 0.05],
        key=lambda o: -1.0 if o["id"] == "fixture" else float(o["existence"]),
    )
    for obj in ordered_objs:
        oid = obj["id"]
        tid = obj["type_id"]
        ex = float(obj["existence"])
        T = np.asarray(obj["T_world"], dtype=np.float64)
        if oid == "fixture":
            verts = fixture_verts
            color = (230, 210, 30)  # cyan
        else:
            verts = cad_verts.get(tid)
            if ex >= 0.7:
                color = (85, 225, 115)  # emerald
            elif ex >= 0.3:
                color = (40, 185, 255)  # amber
            else:
                color = (95, 95, 248)  # red-coral
        if verts is None or len(verts) < 3:
            continue
        pts_w = verts @ T[:3, :3].T + T[:3, 3]
        uv, front = project_points(pts_w, T_cam_world, K)
        uv_f = uv[front]
        if len(uv_f) < 3:
            continue
        in_view = (uv_f[:, 0] >= -80) & (uv_f[:, 0] <= 720) & (uv_f[:, 1] >= -80) & (uv_f[:, 1] <= 440)
        uv_f = uv_f[in_view]
        if len(uv_f) < 3:
            continue
        hull = cv2.convexHull(uv_f.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(overlay, hull, color)
        cv2.polylines(canvas, [hull], True, color, 2, cv2.LINE_AA)

        # Label at projected centroid
        c_uv, c_front = project_points(T[:3, 3][None], T_cam_world, K)
        if c_front[0]:
            cx, cy = round(float(c_uv[0, 0])), round(float(c_uv[0, 1]))
            if -20 <= cx <= 660 and -20 <= cy <= 380:
                cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_TILTED_CROSS, 8, 1, cv2.LINE_AA)
                sup = obj.get("support", "")
                sup_s = f" [{sup}]" if sup else ""
                label = f"{oid} {tid} e={ex:.2f}{sup_s}" if oid != "fixture" else "fixture (est)"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
                lx = min(max(4, cx + 6), 634 - tw)
                ly = min(max(th + 6, cy - 6), 354)
                cv2.rectangle(canvas, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 3), (15, 23, 41), -1)
                cv2.putText(canvas, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.37, color, 1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0.0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def _render_belief_depth(
    rgb: np.ndarray,
    T_cam_world: np.ndarray | None,
    K: np.ndarray | None,
    table_est: dict | None,
    belief_objs: list[dict],
    cad_verts: dict[str, np.ndarray],
    fixture_verts: np.ndarray | None,
) -> np.ndarray:
    """Render an inferno-colormapped 3D belief depth map (bright yellow=close, dark purple/black=far).

    Uses only the robot's online estimated camera pose, estimated table plane, estimated fixture,
    and believed object poses (existence >= 0.30). Zero simulator truth is read.
    """
    import cv2

    H, W = rgb.shape[:2]
    if T_cam_world is None or K is None:
        return np.zeros((H, W, 3), dtype=np.uint8)

    # Half-resolution z-buffer for fast, smooth ray-plane + CAD rasterization
    hs, ws = H // 2, W // 2
    sx, sy = W / float(ws), H / float(hs)
    K_s = np.asarray(K, dtype=np.float64).copy()
    K_s[0, :] /= sx
    K_s[1, :] /= sy
    K_inv = np.linalg.inv(K_s)

    T_cw = np.asarray(T_cam_world, dtype=np.float64)
    R_wc = T_cw[:3, :3]
    t_wc = T_cw[:3, 3]

    z_buf = np.full((hs, ws), np.inf, dtype=np.float32)

    # 1. Estimated table plane via vectorized ray-plane intersection
    if table_est is not None and "normal" in table_est and "offset_world" in table_est:
        n_w = np.asarray(table_est["normal"], dtype=np.float64)
        n_w = n_w / max(float(np.linalg.norm(n_w)), 1e-9)
        d_w = float(table_est["offset_world"])
        uu, vv = np.meshgrid(np.arange(ws, dtype=np.float64), np.arange(hs, dtype=np.float64))
        rays_c = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ K_inv.T  # (hs, ws, 3), z=1
        rays_w = rays_c @ R_wc.T
        denom = rays_w @ n_w
        num = d_w - float(np.dot(n_w, t_wc))
        valid = np.abs(denom) > 1e-6
        t_hit = np.where(valid, num / np.where(valid, denom, 1.0), -1.0)
        hit_w = t_wc[None, None, :] + t_hit[:, :, None] * rays_w
        on_table = (
            (t_hit > 0.08)
            & (t_hit < 3.0)
            & (hit_w[:, :, 0] >= -0.05)
            & (hit_w[:, :, 0] <= 1.25)
            & (hit_w[:, :, 1] >= -0.85)
            & (hit_w[:, :, 1] <= 0.85)
        )
        z_buf = np.where(on_table, t_hit.astype(np.float32), z_buf)

    # 2. Believed fixture & objects (z-buffered per-part convex hulls, back-to-front)
    R_cw = R_wc.T
    draw_items: list[tuple[float, np.ndarray, np.ndarray]] = []
    for obj in belief_objs:
        oid = obj["id"]
        tid = obj["type_id"]
        if oid != "fixture" and float(obj.get("existence", 0.0)) < 0.30:
            continue
        T_obj = np.asarray(obj["T_world"], dtype=np.float64)
        if oid == "fixture":
            # Render fixture sub-boxes if available for crisp 3D depth structure
            try:
                from brain.symskill.collision import fixture_colliders_local

                parts_local = [c["vertices"] for c in fixture_colliders_local()]
            except Exception:
                parts_local = [fixture_verts] if fixture_verts is not None else []
        else:
            v_arr = cad_verts.get(tid)
            parts_local = [v_arr] if v_arr is not None else []
        for verts in parts_local:
            if verts is None or len(verts) < 3:
                continue
            pts_w = verts @ T_obj[:3, :3].T + T_obj[:3, 3]
            pts_c = (pts_w - t_wc) @ R_cw.T
            front = pts_c[:, 2] > 0.05
            if int(np.sum(front)) < 3:
                continue
            pc_f = pts_c[front]
            uv_h = pc_f @ K_s.T
            uv_f = uv_h[:, :2] / uv_h[:, 2:3]
            z_med = float(np.median(pc_f[:, 2]))
            draw_items.append((z_med, uv_f, pc_f[:, 2]))

    # Paint back-to-front using per-hull depth (taking min with z_buf so closer surfaces always win)
    draw_items.sort(key=lambda it: it[0], reverse=True)
    for _z_med, uv_f, z_vals in draw_items:
        hull_idx = cv2.convexHull(uv_f.astype(np.float32), returnPoints=False)
        if hull_idx is None or len(hull_idx) < 3:
            continue
        idx = hull_idx.reshape(-1)
        poly = np.round(uv_f[idx]).astype(np.int32)
        mask = np.zeros((hs, ws), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly, 255)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        # Fit linear depth plane z(u, v) over hull vertices for smooth 3D shading across each surface
        A = np.column_stack([uv_f, np.ones(len(uv_f), dtype=np.float64)])
        try:
            coeff, *_ = np.linalg.lstsq(A, z_vals.astype(np.float64), rcond=None)
            z_pix = (coeff[0] * xs + coeff[1] * ys + coeff[2]).astype(np.float32)
            z_pix = np.clip(z_pix, float(np.min(z_vals)), float(np.max(z_vals)))
        except np.linalg.LinAlgError:
            z_pix = np.full(len(xs), float(np.median(z_vals)), dtype=np.float32)
        z_buf[ys, xs] = np.minimum(z_buf[ys, xs], z_pix)

    # 3. Convert metric depth -> inverse depth (disparity) -> inferno colormap (bright yellow = close)
    valid_z = np.isfinite(z_buf)
    disp = np.zeros((hs, ws), dtype=np.float32)
    if np.any(valid_z):
        z_clip = np.clip(z_buf[valid_z], 0.14, 2.20)
        d_raw = 1.0 / z_clip
        d_lo = float(np.percentile(d_raw, 2))
        d_hi = float(np.percentile(d_raw, 99))
        if d_hi - d_lo < 1e-4:
            d_hi = d_lo + 1.0
        disp_norm = np.clip((d_raw - d_lo) / (d_hi - d_lo), 0.0, 1.0)
        disp[valid_z] = 0.08 + 0.92 * disp_norm
    u8 = np.clip(np.round(disp * 255.0), 0, 255).astype(np.uint8)
    u8_full = cv2.resize(u8, (W, H), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.applyColorMap(u8_full, cv2.COLORMAP_INFERNO)
    # Keep unmodeled background (infinite depth) pure black like Depth Anything sky
    bg_full = cv2.resize((~valid_z).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    bgr[bg_full] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _extract_3d_points(last_perception: dict, base_z: float) -> list[list[float]]:
    """Collect multi-view 3D reconstruction points: triangulated rays, fixture kps, foreground grid."""
    from brain.perception.joint_pose import triangulate

    pts: list[list[float]] = []
    modes = last_perception.get("modes") or {}
    record = last_perception.get("record")
    arrays = last_perception.get("arrays")

    # 1. Fixture 3D keypoints at estimated fixture pose (cyan)
    fixture_local = last_perception.get("fixture_local")
    if record is not None and fixture_local is not None and "fixture" in record:
        F = np.asarray(record["fixture"]["T"], dtype=np.float64)
        kps = fixture_local @ F[:3, :3].T + F[:3, 3]
        for p in kps:
            pts.append(
                [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4), 0.12, 0.86, 0.92, 0]
            )

    # 2. Multi-view ray triangulations & single-view table-plane ray intersections (gold/amber)
    plane_est = record.get("plane") if record is not None else None
    plane_n = None
    plane_d = None
    if plane_est is not None and len(plane_est) == 3:
        a, b, h = [float(v) for v in plane_est]
        v = np.array([-a, -b, 1.0], dtype=np.float64)
        vn = float(np.linalg.norm(v))
        plane_n = v / vn
        plane_d = -h / vn

    view_rays: dict[str, list[tuple[np.ndarray, np.ndarray, float, int]]] = {}
    for vname, m in modes.items():
        if m is None or len(m.uv) == 0:
            continue
        orig = np.asarray(m.T[:3, 3], dtype=np.float64)
        items = []
        for i in range(min(len(m.uv), 10)):
            pmax = float(np.max(m.classes[i]))
            cidx = int(np.argmax(m.classes[i]))
            if pmax < 0.08:
                continue
            ray = np.asarray(m.ray[i], dtype=np.float64)
            items.append((orig, ray, pmax, cidx))
            # Single-view intersection with estimated table plane
            if plane_n is not None:
                denom = float(np.dot(plane_n, ray))
                if denom < -0.08:
                    depth = -(float(np.dot(plane_n, orig)) + plane_d) / denom
                    if 0.05 < depth < 2.0:
                        X = orig + depth * ray
                        pts.append(
                            [
                                round(float(X[0]), 4),
                                round(float(X[1]), 4),
                                round(float(X[2]), 4),
                                1.0,
                                0.72,
                                0.20,
                                1,
                            ]
                        )
        view_rays[vname] = items

    # Pairwise cross-view triangulations of same-class or top peaks with small ray residual
    vnames = list(view_rays.keys())
    for i in range(len(vnames)):
        for j in range(i + 1, len(vnames)):
            for o1, r1, p1, c1 in view_rays[vnames[i]]:
                for o2, r2, p2, c2 in view_rays[vnames[j]]:
                    if c1 != c2 and min(p1, p2) < 0.25:
                        continue
                    X = triangulate(np.stack([o1, o2]), np.stack([r1, r2]))
                    # Ray-to-point perpendicular distance
                    d1 = float(np.linalg.norm((X - o1) - np.dot(X - o1, r1) * r1))
                    d2 = float(np.linalg.norm((X - o2) - np.dot(X - o2, r2) * r2))
                    if max(d1, d2) < 0.025 and -0.1 < float(X[2]) < 0.8:
                        pts.append(
                            [
                                round(float(X[0]), 4),
                                round(float(X[1]), 4),
                                round(float(X[2]), 4),
                                0.22,
                                0.96,
                                0.55,
                                2,
                            ]
                        )

    # 3. Tabletop surface evidence grid points with foreground part heat > 0.15 (coral/purple)
    if arrays is not None and "xyz" in arrays and "heat" in arrays:
        xyz = np.asarray(arrays["xyz"], dtype=np.float64).reshape(-1, 3)
        heat = np.asarray(arrays["heat"], dtype=np.float64).reshape(-1)
        idx = np.nonzero(heat >= 0.15)[0]
        if len(idx) > 400:
            top_idx = idx[np.argsort(-heat[idx])[:400]]
        else:
            top_idx = idx
        for k_i in top_idx:
            p = xyz[k_i]
            hval = float(np.clip(heat[k_i], 0.0, 1.0))
            pts.append(
                [
                    round(float(p[0]), 4),
                    round(float(p[1]), 4),
                    round(float(p[2]), 4),
                    round(0.45 + 0.55 * hval, 2),
                    round(0.25 + 0.4 * (1.0 - hval), 2),
                    0.95,
                    3,
                ]
            )
    return pts


def _scene_object_rows(scene, base_z: float) -> list[dict]:
    rows = []
    for o in scene.objects:
        T = o.pose.to_matrix().copy()
        T[2, 3] += base_z
        cov = np.asarray(o.pose_covariance, dtype=np.float64)
        diag = np.clip(np.diag(cov), 0.0, None) if cov.shape == (6, 6) else np.zeros(6)
        modes_summary = []
        top_support = ""
        held_prob = 0.0
        for m in getattr(o, "pose_modes", ()) or ():
            mp = np.asarray(m["pose"], dtype=np.float64).copy()
            mp[2, 3] += base_z
            sup = str(m.get("support", ""))
            w = float(m.get("weight", 0.0))
            if not top_support:
                top_support = sup
            if sup == "hand":
                held_prob += w
            modes_summary.append(
                {
                    "support": sup,
                    "weight": round(w, 4),
                    "label": str(m.get("label", "")),
                    "tracked_prediction": bool(m.get("tracked_prediction", False)),
                    "pos_world": [round(float(x), 5) for x in mp[:3, 3]],
                }
            )
        rows.append(
            {
                "id": str(o.id),
                "type_id": str(o.type_id),
                "existence": float(getattr(o, "existence_probability", 1.0)),
                "held_probability": round(float(held_prob), 4),
                "support": top_support,
                "class_distribution": {
                    str(k): round(float(v), 4)
                    for k, v in (getattr(o, "class_distribution", {}) or {}).items()
                },
                "pos_world": [float(x) for x in T[:3, 3]],
                "quat_xyzw": _mat_to_quat_xyzw(T[:3, :3]),
                "T_world": T.tolist(),
                "cov_6x6": cov.tolist() if cov.shape == (6, 6) else np.zeros((6, 6)).tolist(),
                "sd_mm": [round(float(x), 3) for x in np.sqrt(diag[:3]) * 1000.0],
                "sd_deg": [round(float(x), 3) for x in np.degrees(np.sqrt(diag[3:6]))],
                "modes": modes_summary,
            }
        )
    return rows


class _TimedList(list):
    """Append-only list mirror that stamps each appended event with sim time without altering list behaviour."""

    def __init__(self, sink: list[dict], kind: str, time_fn):
        super().__init__()
        self._sink = sink
        self._kind = kind
        self._time_fn = time_fn

    def append(self, item):
        super().append(item)
        try:
            t = float(self._time_fn())
        except Exception:
            t = 0.0
        self._sink.append({"t": round(t, 3), "source": self._kind, "data": item})


def _classify_event(raw: dict) -> dict:
    """Turn a raw timestamped driver/planner event into a clean timeline marker dict."""
    t = float(raw["t"])
    src = raw["source"]
    d = raw["data"]
    if src == "stage":
        return {
            "t": t,
            "kind": d.get("kind", "stage"),
            "primitive": d.get("primitive", ""),
            "part": d.get("part", ""),
            "summary": d.get("summary", ""),
            "data": d,
        }
    if not isinstance(d, dict):
        return {
            "t": t,
            "kind": "stage",
            "primitive": src,
            "part": "",
            "summary": str(d),
            "data": {"raw": str(d)},
        }
    prim = str(d.get("primitive", d.get("action", src)))
    part = str(d.get("part", ""))
    failure = d.get("failure")
    if failure:
        kind = "failure"
        summary = f"{prim}: {failure}"
    elif "release" in prim or "seat" in prim or "stand" in prim:
        kind = "release" if ("release" in str(d) or "seat" in prim) else "stage"
        summary = f"{prim}" + (f" ({part})" if part else "")
        if "ok" in d:
            summary += f" ok={d['ok']}"
    elif "pick" in prim or "grasp" in prim:
        kind = "grasp"
        summary = f"{prim}" + (f" ({part})" if part else "")
        if "yaw" in d:
            summary += f" yaw={math.degrees(float(d['yaw'])):.1f}°"
        if "ok" in d:
            summary += f" ok={d['ok']}"
    else:
        kind = "stage"
        summary = f"{prim}" + (f" ({part})" if part else "")
    return {"t": t, "kind": kind, "primitive": prim, "part": part, "summary": summary, "data": d}


def _fmt_atom(atom) -> str:
    pred, args = atom
    return f"{pred}({', '.join(str(a) for a in args)})" if args else str(pred)


def _fmt_action(act) -> str:
    op = getattr(act, "op", None)
    name = str(getattr(op, "name", getattr(act, "name", str(act))))
    binding = getattr(act, "binding", None)
    if binding:
        return f"{name}({', '.join(f'{v}={o}' for v, o in binding)})"
    return str(act)


def trace_astar_search(
    st,
    goal,
    actions,
    *,
    max_expansions: int = 20000,
    cost_of=None,
    t: float = 0.0,
    call_idx: int = 0,
) -> dict:
    import heapq
    from brain.symskill import planner as planner_mod

    atoms_set = set(st) | set(goal)
    for a in actions:
        atoms_set |= a.pre | a.add | a.delete
    sorted_atoms = sorted(atoms_set, key=repr)
    bit = {x: 1 << i for i, x in enumerate(sorted_atoms)}
    inv_bit = {1 << i: _fmt_atom(x) for i, x in enumerate(sorted_atoms)}

    def mask_of(s):
        return sum(bit[x] for x in s)

    pre = [mask_of(a.pre) for a in actions]
    add = [mask_of(a.add) for a in actions]
    dele = [mask_of(a.delete) for a in actions]
    costs = [float(cost_of(a)) if cost_of is not None else 1.0 for a in actions]
    g_mask = mask_of(goal)
    g_bits = sorted(bit[x] for x in goal)
    pre_bits = [sorted(bit[x] for x in a.pre) for a in actions]
    s0 = mask_of(st)
    h0 = planner_mod._ff_delete_relaxation_heuristic_bits(s0, g_mask, pre, add, costs, g_bits, pre_bits)
    node_ids = {s0: 0}
    nodes = {
        0: {
            "id": 0,
            "g": 0.0,
            "h": (None if h0 == float("inf") else round(float(h0), 3)),
            "f": (None if h0 == float("inf") else round(float(h0), 3)),
            "depth": 0,
            "on_path": False,
            "is_goal": bool((s0 & g_mask) == g_mask),
            "added": [],
            "deleted": [],
        }
    }
    edges: list[dict] = []
    parent: dict[int, tuple[int, int] | None] = {s0: None}
    g_cost: dict[int, float] = {s0: 0.0}
    depth_map: dict[int, int] = {s0: 0}
    goal_mask_hit: int | None = None
    exp = 0
    tie = 0
    frontier = [] if h0 == float("inf") else [(h0, 0.0, 0, s0)]
    max_trace_nodes = 120
    while frontier and exp < max_expansions:
        _f, g, _t, s = heapq.heappop(frontier)
        if (s & g_mask) == g_mask:
            goal_mask_hit = s
            break
        exp += 1
        src_id = node_ids.get(s)
        for i in range(len(actions)):
            if (s & pre[i]) != pre[i]:
                continue
            s2 = (s & ~dele[i]) | add[i]
            ac = costs[i]
            if s2 in g_cost and g_cost[s2] <= g + ac:
                continue
            h = planner_mod._ff_delete_relaxation_heuristic_bits(s2, g_mask, pre, add, costs, g_bits, pre_bits)
            if h == float("inf"):
                continue
            g_cost[s2] = g + ac
            parent[s2] = (s, i)
            depth_map[s2] = depth_map.get(s, 0) + 1
            tie += 1
            heapq.heappush(frontier, (g + ac + h, g + ac, tie, s2))
            if src_id is not None and len(node_ids) < max_trace_nodes:
                dst_id = node_ids.get(s2)
                if dst_id is None:
                    dst_id = len(node_ids)
                    node_ids[s2] = dst_id
                    added_bits = add[i] & ~s
                    del_bits = dele[i] & s
                    nodes[dst_id] = {
                        "id": dst_id,
                        "g": round(float(g + ac), 3),
                        "h": round(float(h), 3),
                        "f": round(float(g + ac + h), 3),
                        "depth": depth_map[s2],
                        "on_path": False,
                        "is_goal": bool((s2 & g_mask) == g_mask),
                        "added": [inv_bit[b] for b in inv_bit if added_bits & b][:4],
                        "deleted": [inv_bit[b] for b in inv_bit if del_bits & b][:4],
                    }
                edges.append(
                    {
                        "src": src_id,
                        "dst": dst_id,
                        "action": _fmt_action(actions[i]),
                        "cost": round(float(ac), 3),
                        "on_path": False,
                    }
                )
    sol_states: set[int] = set()
    sol_pairs: set[tuple[int, int]] = set()
    plan_steps: list[dict] = []
    if goal_mask_hit is not None:
        cur = goal_mask_hit
        while cur is not None:
            if cur in node_ids:
                sol_states.add(node_ids[cur])
            p_entry = parent.get(cur)
            if p_entry is None:
                break
            prev_s, act_idx = p_entry
            if prev_s in node_ids and cur in node_ids:
                sol_pairs.add((node_ids[prev_s], node_ids[cur]))
            act_obj = actions[act_idx]
            op_obj = getattr(act_obj, "op", None)
            plan_steps.append(
                {
                    "action": _fmt_action(act_obj),
                    "name": str(getattr(op_obj, "name", getattr(act_obj, "name", str(act_obj)))),
                    "args": [f"{v}={o}" for v, o in getattr(act_obj, "binding", ())],
                    "cost": round(float(costs[act_idx]), 3),
                }
            )
            cur = prev_s
        plan_steps.reverse()
    for nid in sol_states:
        if nid in nodes:
            nodes[nid]["on_path"] = True
    for e in edges:
        if (e["src"], e["dst"]) in sol_pairs:
            e["on_path"] = True
    return {
        "t": round(float(t), 3),
        "call_idx": int(call_idx),
        "state_atoms": sorted(_fmt_atom(a) for a in st),
        "goal_atoms": sorted(_fmt_atom(a) for a in goal),
        "n_actions": len(actions),
        "h0": (None if h0 == float("inf") else round(float(h0), 3)),
        "expansions": exp,
        "found": goal_mask_hit is not None,
        "plan": plan_steps,
        "nodes": [nodes[k] for k in sorted(nodes.keys())],
        "edges": edges,
    }


def record_single_episode(
    spec: str,
    seed: int,
    out_root: Path,
    *,
    perturb_cameras: bool = True,
    episode_seconds: float = 180.0,
    episode_id: str | None = None,
) -> dict:
    import symskill_hybrid_eval as ev
    import torch

    from brain.perception.joint_multicam_fusion import MultiCamPerception
    from brain.perception.keypoint_observations import PARTS as CONV_PARTS
    from brain.perception.keypoint_observations import Keypoints as ConvKeypoints
    from brain.symskill import cell, hybrid, perception_scoring
    from brain.symskill import sim_interface as si

    cell.import_engine()
    task = cell.load_task_spec(Path(spec))
    ep_id = episode_id or f"{task.task_id}_seed{seed}"
    ep_dir = out_root / ep_id
    frames_dir = ep_dir / "frames"
    meshes_dir = out_root / "_meshes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)

    base_z = float(cell.base_z())

    # Load fixture CAD vertices once (metres) for camera reprojection overlay.
    fixture_verts = None
    fixture_stl = REPO / "assets" / "official" / "fixture" / "fixture_body.stl"
    if fixture_stl.exists():
        import trimesh

        fmesh = trimesh.load_mesh(fixture_stl, process=False)
        pts = np.asarray(fmesh.vertices, dtype=np.float64) * 0.001
        if len(pts) > 800:
            step = max(1, len(pts) // 800)
            pts = pts[::step]
        fixture_verts = pts

    state: dict[str, Any] = {
        "k": 0,
        "frames": [],
        "truth_frames": [],
        "timed_events": [],
        "candidates": [],
        "planner_traces": [],
        "stage": "localize_cameras",
        "geoms_static": None,
        "mesh_files": {},
        "cameras_K": None,
        "perturbation": None,
        "last_conv_maps": {},
        "last_modes": {},
        "last_record": None,
        "last_arrays": None,
        "fixture_local": None,
        "sim": None,
    }

    # Save originals to restore cleanly
    from brain.symskill import planner as planner_mod

    orig_adapter_init = si.ObservedEngineAdapter.__init__
    orig_observe_step = si.ObservedEngineAdapter._observe_step
    orig_raw_scene = MultiCamPerception.raw_scene
    orig_meas_factors = MultiCamPerception.measurement_factors
    orig_maps_batch = ConvKeypoints.maps_batch
    orig_hexec_init = hybrid.HybridExecutor.__init__
    orig_hsexec_init = hybrid.HybridSymbolicExecutor.__init__
    orig_perturb = perception_scoring.perturb_cameras_and_table
    orig_planner_plan = planner_mod.plan
    orig_stage_methods = {
        "pick_flat_bolt_head": hybrid.HybridExecutor.pick_flat_bolt_head,
        "stand_bolt_in_tray": hybrid.HybridExecutor.stand_bolt_in_tray,
        "pick_flat_nut": hybrid.HybridExecutor.pick_flat_nut,
        "grasp_reorient_edge_nut": hybrid.HybridExecutor.grasp_reorient_edge_nut,
        "seat_nut_pocket": hybrid.HybridExecutor.seat_nut_pocket,
    }

    def _capture_tick(adapter, obs, g_cmd: float) -> None:
        # Preserve RNG state so recording has ZERO effect on simulation/perception randomness.
        np_rng = np.random.get_state()
        torch_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            env = adapter.env
            if state["geoms_static"] is None:
                geoms_static, mesh_files = _export_mujoco_and_cad_meshes(env, meshes_dir)
                state["geoms_static"] = geoms_static
                state["mesh_files"] = mesh_files
                state["cameras_K"] = {
                    v: adapter.provider.occlusion_ref.camera(v)[0].astype(float).tolist() for v in VIEWS
                }

            k = state["k"]
            state["k"] += 1
            t_sim = float(adapter.time())

            # Collect MuJoCo geom world poses for all active visual geoms
            geom_poses: dict[str, list[float]] = {}
            for ginfo in state["geoms_static"]:
                gid = int(ginfo["gid"])
                pos = env.data.geom_xpos[gid]
                R = env.data.geom_xmat[gid].reshape(3, 3)
                q_xyzw = _mat_to_quat_xyzw(R)
                geom_poses[str(gid)] = [
                    round(float(pos[0]), 5),
                    round(float(pos[1]), 5),
                    round(float(pos[2]), 5),
                    round(q_xyzw[0], 5),
                    round(q_xyzw[1], 5),
                    round(q_xyzw[2], 5),
                    round(q_xyzw[3], 5),
                ]

            # Belief scene + table plane + estimated camera poses
            belief_objs: list[dict] = []
            table_est = None
            try:
                sc = adapter.scene()
                belief_objs = _scene_object_rows(sc, base_z)
                n_t = np.asarray(sc.table.normal, dtype=np.float64)
                n_norm = max(float(np.linalg.norm(n_t)), 1e-9)
                n_t = n_t / n_norm
                off_base = float(sc.table.offset) / n_norm
                if n_t[2] < 0:
                    n_t, off_base = -n_t, -off_base
                off_world = float(off_base - n_t[2] * base_z)
                table_est = {
                    "normal": [float(x) for x in n_t],
                    "offset_base": float(off_base),
                    "offset_world": float(off_world),
                }
            except Exception as exc:
                belief_objs = []
                table_est = {"error": repr(exc)}

            # Estimated camera poses in MuJoCo world coordinates (OpenCV convention)
            cams_est: dict[str, dict] = {}
            cal = getattr(adapter.provider, "calibration", None)
            ref = adapter.provider.occlusion_ref
            q_meas = np.asarray(obs.joint_pos, dtype=np.float64)
            ref.set_joints(q_meas, float(obs.gripper))
            K_wrist, T_wrist = ref.camera("wrist")
            cams_est["wrist"] = {
                "pos": [float(x) for x in T_wrist[:3, 3]],
                "quat_xyzw": _mat_to_quat_xyzw(T_wrist[:3, :3]),
                "T": T_wrist.tolist(),
            }
            K_by_view: dict[str, np.ndarray] = {"wrist": K_wrist}
            T_est_by_view: dict[str, np.ndarray | None] = {"wrist": T_wrist}
            for sv in ("left", "right"):
                K_sv, _ = ref.camera(sv)
                K_by_view[sv] = K_sv
                if cal is not None and sv in cal.side:
                    Ts = np.asarray(cal.side[sv], dtype=np.float64)
                    T_est_by_view[sv] = Ts
                    cams_est[sv] = {
                        "pos": [float(x) for x in Ts[:3, 3]],
                        "quat_xyzw": _mat_to_quat_xyzw(Ts[:3, :3]),
                        "T": Ts.tolist(),
                    }
                else:
                    T_est_by_view[sv] = None

            # Simulator ground truth (DISPLAY ONLY, saved strictly to separate truth.json)
            truth_scene = adapter.truth()
            truth_objs = []
            for o in truth_scene.objects:
                T_tr = o.pose.to_matrix().copy()
                T_tr[2, 3] += base_z
                truth_objs.append(
                    {
                        "id": str(o.id),
                        "type_id": str(o.type_id),
                        "pos_world": [float(x) for x in T_tr[:3, 3]],
                        "quat_xyzw": _mat_to_quat_xyzw(T_tr[:3, :3]),
                    }
                )
            cams_true: dict[str, dict] = {}
            for v in VIEWS:
                T_ct = perception_scoring._env_camera_pose(env, v)
                cams_true[v] = {
                    "pos": [float(x) for x in T_ct[:3, 3]],
                    "quat_xyzw": _mat_to_quat_xyzw(T_ct[:3, :3]),
                    "T": T_ct.tolist(),
                }
            pert = state["perturbation"]
            if pert is not None and "true_plane" in pert:
                a, b, h = [float(x) for x in pert["true_plane"]]
                nv = np.array([-a, -b, 1.0], dtype=np.float64)
                nn = float(np.linalg.norm(nv))
                table_true = {"normal": (nv / nn).tolist(), "offset_world": float(-h / nn)}
            else:
                table_true = {"normal": [0.0, 0.0, 1.0], "offset_world": 0.0}

            state["truth_frames"].append(
                {
                    "k": k,
                    "t": round(t_sim, 3),
                    "objects": truth_objs,
                    "cameras_true": cams_true,
                    "table_true": table_true,
                }
            )

            # Render and save per-camera images + perception internals
            raw_imgs = obs.images if isinstance(obs.images, dict) else {}
            rgbs_by_view = {v: np.asarray(raw_imgs[v], dtype=np.uint8) for v in VIEWS if v in raw_imgs}

            held_kp = getattr(adapter.provider.perception, "_held_kp", None)
            pca_imgs, surf_maps, dino_heats = _compute_dinov3_maps(held_kp, rgbs_by_view)
            cad_verts = {
                cls: verts for cls, (verts, _meta) in adapter.provider.perception.objects.cad.items()
            }

            dets_by_view: dict[str, list[dict]] = {}
            for v in VIEWS:
                rgb = rgbs_by_view.get(v)
                if rgb is None:
                    continue
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_rgb.jpg", rgb, quality=88)
                pca = pca_imgs.get(v)
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_pca.jpg", pca if pca is not None else rgb, quality=85)
                det_img, dets_v = _render_det_overlay(
                    rgb,
                    surf_maps.get(v),
                    state["last_modes"].get(v),
                    state["last_conv_maps"].get(v),
                    CONV_PARTS,
                )
                dets_by_view[v] = dets_v
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_det.jpg", det_img, quality=86)
                heat_img = _render_heat_overlay(
                    rgb, state["last_conv_maps"].get(v), dino_heats.get(v), len(CONV_PARTS)
                )
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_heat.jpg", heat_img, quality=85)
                depth_img = _render_belief_depth(
                    rgb,
                    T_est_by_view.get(v),
                    K_by_view.get(v),
                    table_est,
                    belief_objs,
                    cad_verts,
                    fixture_verts,
                )
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_depth.jpg", depth_img, quality=86)
                reproj_img = _render_reproj_overlay(
                    rgb, T_est_by_view.get(v), K_by_view.get(v), belief_objs, cad_verts, fixture_verts
                )
                _save_jpeg(frames_dir / f"f{k:04d}_{v}_reproj.jpg", reproj_img, quality=86)

            pts_3d = _extract_3d_points(
                {
                    "modes": state["last_modes"],
                    "record": state["last_record"],
                    "arrays": state["last_arrays"],
                    "fixture_local": state["fixture_local"],
                },
                base_z,
            )

            # Strip 4x4 T_world from belief_objs before saving JSON (pos_world + quat_xyzw are already stored)
            belief_compact = [{kk: vv for kk, vv in b.items() if kk != "T_world"} for b in belief_objs]

            state["frames"].append(
                {
                    "k": k,
                    "t": round(t_sim, 3),
                    "step": int(env.step_count),
                    "stage": state["stage"],
                    "gripper_meas": round(float(obs.gripper), 4),
                    "gripper_cmd": round(float(g_cmd), 4),
                    "q_meas": [round(float(x), 5) for x in q_meas],
                    "geoms": geom_poses,
                    "belief": belief_compact,
                    "table_est": table_est,
                    "cameras_est": cams_est,
                    "points_3d": pts_3d,
                    "detections": dets_by_view,
                }
            )
        finally:
            np.random.set_state(np_rng)
            torch.random.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    # ---- Hook wrappers (all outside brain/, zero runtime side effects) ----
    def hooked_perturb(env, s):
        out = orig_perturb(env, s)
        state["perturbation"] = out
        return out

    def hooked_maps_batch(self, rgbs):
        res = orig_maps_batch(self, rgbs)
        state["_pending_maps_batch"] = list(res)
        return res

    def hooked_meas_factors(self, frame, maps, calibration, occluder=None):
        mode, pixels = orig_meas_factors(self, frame, maps, calibration, occluder=occluder)
        state["last_conv_maps"][frame.view] = maps
        state["last_modes"][frame.view] = mode
        return mode, pixels

    def hooked_raw_scene(self, bundle, calibration, episode, occluders=None):
        state["fixture_local"] = self.local
        record, arrays = orig_raw_scene(self, bundle, calibration, episode, occluders=occluders)
        state["last_record"] = record
        state["last_arrays"] = arrays
        return record, arrays

    def hooked_adapter_init(self, *args, **kwargs):
        orig_adapter_init(self, *args, **kwargs)
        state["sim"] = self
        state["stage"] = "initial_discovery"
        state["timed_events"].append(
            {
                "t": round(float(self.time()), 3),
                "source": "stage",
                "data": {
                    "kind": "stage",
                    "primitive": "localize_cameras",
                    "summary": f"cameras localized (t={self.time():.2f}s)",
                },
            }
        )
        if self.latest_obs is not None and self.latest_obs.images:
            _capture_tick(self, self.latest_obs, float(self.g_cmd))

    def hooked_observe_step(self, res, g):
        orig_observe_step(self, res, g)
        if not res.obs.images or getattr(self, "_localizing", False):
            return
        _capture_tick(self, res.obs, float(g))

    def hooked_hexec_init(self, *args, **kwargs):
        orig_hexec_init(self, *args, **kwargs)
        self.grasp_candidate_log = state["candidates"]
        self.events = _TimedList(state["timed_events"], "driver_event", self.sim.time)

    def hooked_hsexec_init(self, *args, **kwargs):
        orig_hsexec_init(self, *args, **kwargs)
        self.actions = _TimedList(state["timed_events"], "planner_action", self.sim.time)

    def _make_stage_wrapper(name: str, orig_fn):
        def wrapped(self, *args, **kwargs):
            part = str(args[0]) if args else ""
            prev_stage = state["stage"]
            state["stage"] = f"{name}({part})" if part else name
            t_now = float(self.sim.time()) if hasattr(self, "sim") else 0.0
            state["timed_events"].append(
                {
                    "t": round(t_now, 3),
                    "source": "stage",
                    "data": {
                        "kind": "stage",
                        "primitive": name,
                        "part": part,
                        "summary": f"enter {state['stage']}",
                    },
                }
            )
            try:
                return orig_fn(self, *args, **kwargs)
            finally:
                state["stage"] = prev_stage

        return wrapped

    def hooked_planner_plan(st, goal, actions, max_expansions=20000, cost_of=None):
        res = orig_planner_plan(st, goal, actions, max_expansions=max_expansions, cost_of=cost_of)
        try:
            t_now = float(state["sim"].time()) if state["sim"] is not None else 0.0
            state["planner_traces"].append(
                trace_astar_search(
                    st,
                    goal,
                    actions,
                    max_expansions=max_expansions,
                    cost_of=cost_of,
                    t=t_now,
                    call_idx=len(state["planner_traces"]),
                )
            )
        except Exception:
            pass
        return res

    perception_scoring.perturb_cameras_and_table = hooked_perturb
    ConvKeypoints.maps_batch = hooked_maps_batch
    MultiCamPerception.measurement_factors = hooked_meas_factors
    MultiCamPerception.raw_scene = hooked_raw_scene
    si.ObservedEngineAdapter.__init__ = hooked_adapter_init
    si.ObservedEngineAdapter._observe_step = hooked_observe_step
    hybrid.HybridExecutor.__init__ = hooked_hexec_init
    hybrid.HybridSymbolicExecutor.__init__ = hooked_hsexec_init
    planner_mod.plan = hooked_planner_plan
    for mname, mfn in orig_stage_methods.items():
        setattr(hybrid.HybridExecutor, mname, _make_stage_wrapper(mname, mfn))

    t_wall0 = time.time()
    try:
        result = ev.run_hybrid(
            spec,
            int(seed),
            perception_fed=True,
            perturb_cameras=bool(perturb_cameras),
            episode_seconds=float(episode_seconds),
        )
    finally:
        perception_scoring.perturb_cameras_and_table = orig_perturb
        ConvKeypoints.maps_batch = orig_maps_batch
        MultiCamPerception.measurement_factors = orig_meas_factors
        MultiCamPerception.raw_scene = orig_raw_scene
        si.ObservedEngineAdapter.__init__ = orig_adapter_init
        si.ObservedEngineAdapter._observe_step = orig_observe_step
        hybrid.HybridExecutor.__init__ = orig_hexec_init
        hybrid.HybridSymbolicExecutor.__init__ = orig_hsexec_init
        planner_mod.plan = orig_planner_plan
        for mname, mfn in orig_stage_methods.items():
            setattr(hybrid.HybridExecutor, mname, mfn)

    wall_s = round(time.time() - t_wall0, 1)
    success = bool(result.get("success"))
    sym_success = bool(result.get("symbolic_success"))
    false_accept = bool((not success) and sym_success)
    false_reject = bool(success and (not sym_success))

    events_clean = [_classify_event(e) for e in state["timed_events"]]
    if result.get("failure"):
        t_end = state["frames"][-1]["t"] if state["frames"] else float(result.get("seconds", 0.0) or 0.0)
        events_clean.append(
            {
                "t": round(float(t_end), 3),
                "kind": "failure",
                "primitive": "episode_end",
                "part": "",
                "summary": f"FAIL: {result['failure']}",
                "data": {"failure": result["failure"]},
            }
        )

    meta = {
        "episode_id": ep_id,
        "task_id": str(task.task_id),
        "instruction": str(result.get("instruction") or getattr(task, "instruction", "") or ""),
        "description": str(getattr(task, "description", "") or ""),
        "spec": str(spec),
        "seed": int(seed),
        "perturb_cameras": bool(perturb_cameras),
        "success": success,
        "symbolic_success": sym_success,
        "false_accept": false_accept,
        "false_reject": false_reject,
        "failure": result.get("failure"),
        "protective_stop": result.get("protective_stop"),
        "seconds": result.get("seconds"),
        "wall_s": wall_s,
        "n_frames": len(state["frames"]),
        "base_z": base_z,
        "commit_sha": _git_head_sha(),
        "cameras_K": state["cameras_K"],
        "camera_localization": result.get("camera_localization"),
        "camera_localization_final": result.get("camera_localization_final"),
        "discovery": result.get("discovery"),
        "binding_score": result.get("binding_score"),
        "geoms_static": state["geoms_static"] or [],
    }

    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (ep_dir / "frames.json").write_text(json.dumps(state["frames"], default=str))
    (ep_dir / "truth.json").write_text(json.dumps(state["truth_frames"], default=str))
    (ep_dir / "events.json").write_text(json.dumps(events_clean, indent=2, default=str))
    (ep_dir / "candidates.json").write_text(json.dumps(state["candidates"], indent=2, default=str))
    (ep_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    (ep_dir / "planner_trace.json").write_text(json.dumps(state["planner_traces"], indent=2, default=str))

    # Auto health report (health.json) strictly offline from recorded frames/truth
    try:
        import episode_health

        health = episode_health.compute_episode_health(ep_dir)
        print(f"[health] {health['summary_line']}", flush=True)
    except Exception as exc:
        print(f"[health] warning: {exc}", flush=True)

    # Update shared mesh manifest atomically (merge existing)
    manifest_path = meshes_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    existing.update(state["mesh_files"])
    tmp_m = manifest_path.with_suffix(f".tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(existing, indent=2, sort_keys=True))
    tmp_m.replace(manifest_path)

    print(
        f"[recorded] {ep_id}: phys={success} sym={sym_success} fa={false_accept} "
        f"frames={len(state['frames'])} cands={len(state['candidates'])} "
        f"sec={result.get('seconds')} wall={wall_s}s fail={result.get('failure')}",
        flush=True,
    )
    return meta


def _collect_from_run(run_dir: Path, include_false_rejects: bool = False) -> list[dict]:
    """Scan a run directory (e.g. /tmp/full17_58a5f97) for failed or false-accept episodes."""
    search_dirs = []
    if (run_dir / "camera_perturbed").is_dir():
        search_dirs.append(run_dir / "camera_perturbed")
    else:
        search_dirs.append(run_dir)

    jobs: list[dict] = []
    for sdir in search_dirs:
        for jp in sorted(sdir.glob("*.json")):
            try:
                data = json.loads(jp.read_text())
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if "spec" not in data or "seed" not in data:
                continue
            ok = bool(data.get("success"))
            sym = bool(data.get("symbolic_success"))
            false_accept = (not ok) and sym
            false_reject = ok and (not sym)
            if (not ok) or false_accept or (include_false_rejects and false_reject):
                jobs.append(
                    {
                        "spec": str(data["spec"]),
                        "seed": int(data["seed"]),
                        "perturb_cameras": bool(
                            data.get("perturbed_cameras", sdir.name == "camera_perturbed")
                        ),
                        "episode_seconds": float(data.get("episode_cap_s") or 180.0),
                        "episode_id": f"{data.get('task_id') or data.get('case') or jp.stem}_seed{int(data['seed'])}",
                        "orig_failure": data.get("failure"),
                        "orig_false_accept": false_accept,
                    }
                )
    return jobs


def _run_batch(jobs: list[dict], out_root: Path, workers: int, overwrite: bool) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    pending = []
    for job in jobs:
        meta_path = out_root / job["episode_id"] / "meta.json"
        if meta_path.exists() and not overwrite:
            print(f"[skip] {job['episode_id']} (already recorded)", flush=True)
            continue
        pending.append(job)

    print(
        f"Batch recording {len(pending)}/{len(jobs)} episodes with {workers} workers -> {out_root}",
        flush=True,
    )
    if not pending:
        return

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYTHONPATH", ".")
    env.setdefault("RC_SAFETY_STOP", "enforce")
    env.setdefault("JOINT_POSE_FIT_WORKERS", "2")
    env.setdefault("CHANCE_SAMPLE_WORKERS", "2")

    def run_one(job: dict) -> tuple[str, int, float]:
        cmd = [
            "uv",
            "run",
            "python",
            str(Path(__file__).resolve()),
            "--spec",
            job["spec"],
            "--seed",
            str(job["seed"]),
            "--episode-seconds",
            str(job["episode_seconds"]),
            "--out",
            str(out_root),
            "--episode-id",
            job["episode_id"],
        ]
        if job.get("perturb_cameras", True):
            cmd.append("--perturb-cameras")
        t0 = time.time()
        log_path = out_root / f"{job['episode_id']}.record.log"
        with log_path.open("w") as lf:
            try:
                proc = subprocess.run(
                    cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=2400, check=False
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                lf.write("\n[record_episode] timed out after 2400s\n")
                rc = 124
        return job["episode_id"], rc, round(time.time() - t0, 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for ep_id, rc, wall in pool.map(run_one, pending):
            print(f"[batch] {ep_id} rc={rc} wall={wall}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Record Track C manipulation episodes for the debug dashboard.")
    ap.add_argument("--spec", type=str, default=None, help="Path to task JSON spec")
    ap.add_argument("--seed", type=int, default=1000, help="Episode seed")
    ap.add_argument("--perturb-cameras", action="store_true", help="Perturb cameras and tabletop")
    ap.add_argument("--episode-seconds", type=float, default=180.0, help="Sim time budget (s)")
    ap.add_argument("--episode-id", type=str, default=None, help="Optional episode folder name")
    ap.add_argument(
        "--from-run", type=str, default=None, help="Re-record failed/false-accept episodes from a run dir"
    )
    ap.add_argument(
        "--include-false-rejects", action="store_true", help="Also include phys=True, sym=False episodes"
    )
    ap.add_argument(
        "--extra", action="append", default=[], help="Extra spec:seed pairs to record alongside --from-run"
    )
    ap.add_argument("--workers", type=int, default=1, help="Parallel subprocess workers for --from-run")
    ap.add_argument("--overwrite", action="store_true", help="Re-record even if meta.json exists")
    ap.add_argument(
        "--keyframes", action="store_true", help="Render Playwright dashboard key-frame PNGs and index.md"
    )
    ap.add_argument("--out", type=str, required=True, help="Output episodes directory")
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    recorded_ids: list[str] = []
    if args.from_run:
        jobs = _collect_from_run(Path(args.from_run), include_false_rejects=args.include_false_rejects)
        seen_ids = {j["episode_id"] for j in jobs}
        for item in args.extra:
            spec_s, seed_s = item.rsplit(":", 1)
            from brain.symskill import cell

            task = cell.load_task_spec(Path(spec_s))
            ep_id = f"{task.task_id}_seed{int(seed_s)}"
            if ep_id not in seen_ids:
                jobs.append(
                    {
                        "spec": spec_s,
                        "seed": int(seed_s),
                        "perturb_cameras": True,
                        "episode_seconds": float(args.episode_seconds),
                        "episode_id": ep_id,
                    }
                )
                seen_ids.add(ep_id)
        _run_batch(jobs, out_root, workers=args.workers, overwrite=args.overwrite)
        recorded_ids = [j["episode_id"] for j in jobs]
    else:
        if not args.spec:
            ap.error("--spec is required unless --from-run is given")
        meta = record_single_episode(
            args.spec,
            args.seed,
            out_root,
            perturb_cameras=args.perturb_cameras,
            episode_seconds=args.episode_seconds,
            episode_id=args.episode_id,
        )
        recorded_ids = [meta["episode_id"]]

    import episode_health

    if args.keyframes and recorded_ids:
        try:
            episode_health.render_keyframes_playwright(out_root, recorded_ids)
        except Exception as exc:
            print(
                f"[keyframes] warning (run with `uv run --with playwright scripts/episode_health.py {out_root} --keyframes`): {exc}",
                flush=True,
            )
    episode_health.write_run_index(out_root)


if __name__ == "__main__":
    main()
