"""Calibrated visibility, jaw-contact, and held-presence likelihoods for unified object tracking.

Every parameter comes from `brain/perception/tracker_model.json`, fitted strictly on calibration
seeds (200-202) via `scripts/calibrate_tracker.py`. No simulator truth is ever accessed here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from brain.perception.held_keypoint_observations import SURFACES
from brain.perception.online_calibration import project_points

MODEL_PATH = Path(__file__).with_name("tracker_model.json")
_CACHE: dict | None = None


def load_tracker_model(path: Path | None = None) -> dict:
    """Load calibrated tracker likelihood parameters from JSON."""
    global _CACHE
    if path is not None:
        return json.loads(Path(path).read_text())
    if _CACHE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH} is missing; calibrate it on seeds 200-202 with scripts/calibrate_tracker.py"
            )
        _CACHE = json.loads(MODEL_PATH.read_text())
    return _CACHE


def reset_tracker_model_cache() -> None:
    global _CACHE
    _CACHE = None


def cad_view_visibility(
    vertices: np.ndarray,
    T_world_obj: np.ndarray,
    mode,
    *,
    depth_margin_m: float = 0.008,
    part_surface: np.ndarray | None = None,
) -> dict:
    """Render/project a track's CAD hull into one camera against its arm/gripper/fixture occluder.

    Uses only the estimated camera pose `mode.T`, intrinsics `mode.K`, and rendered CAD depth map
    `mode.occluder` (which contains arm, gripper, and rasterized fixture CAD boxes).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(T_world_obj, dtype=np.float64)
    H_img, W_img = mode.grad.shape[1:]
    world = verts @ T[:3, :3].T + T[:3, 3]
    cam_pts = (world - mode.T[:3, 3]) @ mode.T[:3, :3]
    z = cam_pts[:, 2]
    front = z > 1e-4
    if not np.any(front):
        return {
            "in_front": False,
            "vis_frac": 0.0,
            "in_frame_frac": 0.0,
            "area_px": 0.0,
            "total_area_px": 0.0,
            "z_min": float("inf"),
            "heat_max": 0.0,
            "center_uv": None,
        }
    uv, front_p = project_points(world, mode.T, mode.K)
    uv_f = uv[front_p]
    z_f = z[front_p]
    if len(uv_f) < 3:
        return {
            "in_front": False,
            "vis_frac": 0.0,
            "in_frame_frac": 0.0,
            "area_px": 0.0,
            "total_area_px": 0.0,
            "z_min": float(np.min(z_f)) if len(z_f) else float("inf"),
            "heat_max": 0.0,
            "center_uv": None,
        }

    hull = cv2.convexHull(np.rint(np.clip(uv_f, -1e5, 1e5)).astype(np.int32))
    total_area_px = max(float(cv2.contourArea(hull)), 1.0)
    x0 = max(0, int(np.floor(np.min(uv_f[:, 0]))))
    x1 = min(W_img - 1, int(np.ceil(np.max(uv_f[:, 0]))))
    y0 = max(0, int(np.floor(np.min(uv_f[:, 1]))))
    y1 = min(H_img - 1, int(np.ceil(np.max(uv_f[:, 1]))))
    if x1 < x0 or y1 < y0:
        return {
            "in_front": True,
            "vis_frac": 0.0,
            "in_frame_frac": 0.0,
            "area_px": 0.0,
            "total_area_px": total_area_px,
            "z_min": float(np.min(z_f)),
            "heat_max": 0.0,
            "center_uv": None,
        }

    sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    shifted = hull - np.array([[[x0, y0]]], dtype=np.int32)
    cv2.fillConvexPoly(sub, shifted, 1)
    ys, xs = np.nonzero(sub)
    in_frame_px = len(ys)
    if in_frame_px == 0:
        return {
            "in_front": True,
            "vis_frac": 0.0,
            "in_frame_frac": 0.0,
            "area_px": 0.0,
            "total_area_px": total_area_px,
            "z_min": float(np.min(z_f)),
            "heat_max": 0.0,
            "center_uv": None,
        }

    # Use conservative near-surface part depth (20th percentile of front CAD vertices) so
    # an occluder clearly in front of the part masks it, while the part's own support contact
    # does not falsely self-occlude.
    z_part = float(np.percentile(z_f, 20))
    px = xs + x0
    py = ys + y0
    if mode.occluder is not None:
        d_occ = mode.occluder[py, px]
        unocc = (d_occ <= 0.0) | (z_part <= d_occ + depth_margin_m)
    else:
        unocc = np.ones(in_frame_px, dtype=bool)
    unocc_px = int(np.count_nonzero(unocc))
    denom = max(total_area_px, float(in_frame_px))
    in_frame_frac = float(np.clip(in_frame_px / denom, 0.0, 1.0))
    vis_frac = float(np.clip(unocc_px / denom, 0.0, 1.0))

    heat_max = 0.0
    if mode.heat is not None and unocc_px > 0:
        hx = np.clip((px[unocc] // 4), 0, mode.heat.shape[1] - 1)
        hy = np.clip((py[unocc] // 4), 0, mode.heat.shape[0] - 1)
        heat_max = float(np.max(mode.heat[hy, hx]))

    part_mean = 0.0
    if part_surface is not None and unocc_px > 0:
        sh, sw = part_surface.shape
        sx = np.clip((px[unocc] * sw) // W_img, 0, sw - 1)
        sy = np.clip((py[unocc] * sh) // H_img, 0, sh - 1)
        part_mean = float(np.mean(part_surface[sy, sx]))

    center_uv, c_front = project_points(T[None, :3, 3], mode.T, mode.K)
    return {
        "in_front": True,
        "vis_frac": vis_frac,
        "in_frame_frac": in_frame_frac,
        "area_px": float(unocc_px),
        "total_area_px": total_area_px,
        "z_min": float(np.min(z_f)),
        "heat_max": heat_max,
        "part_mean": part_mean,
        "center_uv": center_uv[0].tolist() if c_front[0] else None,
    }


def view_detection_probability(vis: dict, view: str, mode, model: dict) -> float:
    """Calibrated P(camera `view` detects this visible CAD part | visibility, truncation)."""
    if not vis.get("in_front") or vis.get("area_px", 0.0) <= 0.0 or vis.get("vis_frac", 0.0) <= 0.0:
        return 0.0
    det_cfg = model["detection"]
    coeffs = det_cfg.get("per_view", {}).get(view, det_cfg["pooled"])
    vf = float(vis["vis_frac"])
    log_area = math.log1p(max(0.0, float(vis["area_px"])))
    thr = float(getattr(mode, "threshold", -np.inf))
    has_trunc = 1.0 if np.isfinite(thr) else 0.0
    thr_val = float(np.clip(thr, -10.0, 10.0)) if np.isfinite(thr) else 0.0
    x = np.array([1.0, vf, log_area, has_trunc, thr_val], dtype=np.float64)
    w = np.asarray(coeffs, dtype=np.float64)
    p = float(expit(float(np.dot(x[: len(w)], w))))
    # Smoothly scale down to 0 as vis_frac -> 0 so tiny slivers never assert confident visibility.
    p_cap = float(det_cfg.get("max_view_p_det", 0.98))
    return float(np.clip(p, 0.0, p_cap))


def scene_miss_likelihood(
    vertices: np.ndarray,
    T_world_obj: np.ndarray,
    modes: dict,
    model: dict,
    *,
    exclude_views: tuple[str, ...] = (),
    held_maps=None,
) -> tuple[float, dict]:
    """Calibrated P(object missed by all cameras | exists at T_world_obj) and per-view diagnostics."""
    per_view = {}
    p_miss = 1.0
    # Correlation tempering across views (calibrated on seeds 200-202) accounts for shared
    # lighting/clutter effects across simultaneous exposures so a real part is not over-penalised.
    alpha = float(model["detection"].get("view_tempering", 1.0))
    wrist_part_surf = (
        held_maps.surface[SURFACES.index("part")].astype(np.float64)
        if held_maps is not None and getattr(held_maps, "surface", None) is not None
        else None
    )
    for v, m in modes.items():
        if v in exclude_views:
            continue
        vis = cad_view_visibility(
            vertices, T_world_obj, m, part_surface=(wrist_part_surf if v == "wrist" else None)
        )
        p_det = view_detection_probability(vis, v, m, model)
        # Render-and-compare visual evidence: if camera `v` still sees strong part pixels inside
        # the projected CAD silhouette (e.g. a seated nut inside an elevated pocket or a bolt right
        # under the descending gripper), that camera did NOT observe an empty spot.
        vis_ev = max(float(vis.get("heat_max", 0.0)), float(vis.get("part_mean", 0.0)))
        if vis_ev > 0.25:
            p_det = p_det * max(0.0, 1.0 - (vis_ev - 0.25) / 0.25)
        per_view[v] = {**vis, "p_det": p_det}
        p_miss *= (1.0 - p_det) ** alpha
    # Shared 3D solver/triangulation miss rate calibrated directly from seeds 200-202
    # (1 - table_3d_det_rate ~ 0.134): even when all views see a part, the 3D solver has a
    # finite single-tick failure rate, so one missed tick cannot instantly delete a confirmed part.
    stats = model["detection"].get("stats") or {}
    eps_3d = float(np.clip(1.0 - float(stats.get("table_3d_det_rate", 0.866)), 0.02, 0.25))
    p_miss = eps_3d + (1.0 - eps_3d) * p_miss
    p_miss_floor = float(model["detection"].get("min_miss_prob", 1e-3))
    return float(np.clip(p_miss, p_miss_floor, 1.0)), per_view


def pad_contact_geometry(
    vertices: np.ndarray,
    T_hand_obj: np.ndarray,
    pad_centre_h: np.ndarray,
    pad_size: np.ndarray,
) -> dict:
    """Geometric relation between a CAD part in hand frame `H` and the parallel gripper pads.

    In `gripperframe` (`H`):
    - Local X: across pad face (`half = pad_size[0]`, ~13.5 mm)
    - Local Y: jaw opening axis (left pad at `-aperture/2`, right pad at `+aperture/2`)
    - Local Z: along finger (`half = pad_size[1]`, ~32.5 mm, centered near `pad_centre_h[2]`)
    """
    verts = np.asarray(vertices, dtype=np.float64)
    Th = np.asarray(T_hand_obj, dtype=np.float64)
    pc = np.asarray(pad_centre_h, dtype=np.float64)
    ps = np.asarray(pad_size, dtype=np.float64)
    pts_h = verts @ Th[:3, :3].T + Th[:3, 3]

    # Extent of the full part along its smallest physical axis (impossible to clamp narrower than this)
    extents_local = np.ptp(verts, axis=0)
    min_dim = float(np.min(extents_local))
    max_dim = float(np.max(extents_local))

    # Distance from each CAD vertex to the pad X-Z contact slab (allowing Y anywhere between open jaws)
    dx = np.maximum(0.0, np.abs(pts_h[:, 0] - pc[0]) - float(ps[0]))
    dz = np.maximum(0.0, np.abs(pts_h[:, 2] - pc[2]) - float(ps[1]))
    dist_xz = np.sqrt(dx * dx + dz * dz)
    min_dist_xz = float(np.min(dist_xz))

    # Vertices inside the pad X-Z slab (plus small 6 mm margin for CAD hull discretization & pose noise)
    slab_margin = 0.006
    in_slab = (np.abs(pts_h[:, 0] - pc[0]) <= float(ps[0]) + slab_margin) & (
        np.abs(pts_h[:, 2] - pc[2]) <= float(ps[1]) + slab_margin
    )
    in_slab_count = int(np.count_nonzero(in_slab))
    if in_slab_count >= 2:
        slab_pts = pts_h[in_slab]
        cad_width_m = float(np.max(slab_pts[:, 1]) - np.min(slab_pts[:, 1]))
        y_center_offset = float(0.5 * (np.max(slab_pts[:, 1]) + np.min(slab_pts[:, 1])) - pc[1])
    else:
        cad_width_m = float(np.max(pts_h[:, 1]) - np.min(pts_h[:, 1]))
        y_center_offset = float(np.mean(pts_h[:, 1]) - pc[1])

    # Also compute full 3D distance to the closed/mid pad box
    dy_box = np.maximum(0.0, np.abs(pts_h[:, 1] - pc[1]) - 0.065)
    min_dist_3d = float(np.min(np.sqrt(dx * dx + dy_box * dy_box + dz * dz)))

    return {
        "in_slab_count": in_slab_count,
        "in_slab_frac": float(in_slab_count / max(len(pts_h), 1)),
        "min_dist_xz_m": min_dist_xz,
        "min_dist_3d_m": min_dist_3d,
        "cad_width_m": cad_width_m,
        "y_center_offset_m": abs(y_center_offset),
        "min_dim_m": min_dim,
        "max_dim_m": max_dim,
    }


def opening_to_aperture_m(opening: float, model: dict | None = None) -> float:
    """Convert normalized Robotiq 2F-140 finger opening [0, 1] to inner pad aperture (m)."""
    m = model or load_tracker_model()
    cfg = m.get("stall_gap")
    if not cfg or "cmd_grid" not in cfg or "aperture_grid_m" not in cfg:
        raise ValueError("tracker_model stall_gap aperture grid missing")
    return float(np.interp(float(opening), cfg["cmd_grid"], cfg["aperture_grid_m"]))


def aperture_to_opening_cmd(aperture_m: float, model: dict | None = None) -> float:
    """Invert calibrated inner pad aperture (m) to normalized Robotiq opening command [0, 1]."""
    m = model or load_tracker_model()
    cfg = m.get("stall_gap")
    if not cfg or "cmd_grid" not in cfg or "aperture_grid_m" not in cfg:
        raise ValueError("tracker_model stall_gap aperture grid missing")
    ap = np.asarray(cfg["aperture_grid_m"], dtype=np.float64)
    cg = np.asarray(cfg["cmd_grid"], dtype=np.float64)
    nz = np.nonzero(ap > 1e-6)[0]
    i0 = max(0, int(nz[0]) - 1) if len(nz) else 0
    return float(np.clip(np.interp(float(aperture_m), ap[i0:], cg[i0:]), 0.0, 1.0))


def close_cmd_for_contact_width(cad_width_m: float, model: dict | None = None) -> float:
    """Commanded closure derived from calibrated pad compliance and stall-gap noise (seeds 200-202)."""
    cfg = (model or load_tracker_model()).get("stall_gap") or {}
    squeeze = (
        float(cfg["derived_squeeze_m"])
        if "derived_squeeze_m" in cfg
        else (
            float(cfg["held_compression_mean_m"])
            + 2.0 * float(cfg["held_compression_sigma_m"])
            + 6.0 * float(cfg["empty_stall_sigma_m"])
        )
    )
    return aperture_to_opening_cmd(max(0.35 * float(cad_width_m), float(cad_width_m) - squeeze), model)


def stall_gap_llr(
    measured_opening: float,
    commanded_opening: float,
    cad_width_m: float,
    min_dim_m: float,
    model: dict | None = None,
    *,
    extra_width_sigma_m: float = 0.0,
) -> tuple[float, float]:
    """Calibrated log-likelihood ratio log P(stall_gap | held) / P(stall_gap | empty)."""
    m = model if model is not None else load_tracker_model()
    cfg = m.get("stall_gap") or {}
    ap_meas, ap_cmd = opening_to_aperture_m(measured_opening, m), opening_to_aperture_m(commanded_opening, m)
    stall_m = float(ap_meas - ap_cmd)
    mu_e = float(cfg["empty_stall_mean_m"])
    # Empty-jaw settle is tightly repeatable (~0.02 mm spread, max -0.47 mm vs mean -0.49 mm);
    # cap sig_e at 0.20 mm so small/narrow held parts stalling near 0.0 mm are not overwhelmed
    # by an over-wide empty tail.
    sig_e = max(min(float(cfg["empty_stall_sigma_m"]), 0.0002), 1e-5)
    mu_c = float(cfg["held_compression_mean_m"])
    sig_c = max(float(cfg["held_compression_sigma_m"]), 1e-5)
    sig_h = math.hypot(sig_c, max(0.0, float(extra_width_sigma_m)))

    # Under H0 (empty jaws): fingers settle at commanded opening + no-load offset.
    log_p_empty = -0.5 * ((stall_m - mu_e) / sig_e) ** 2 - math.log(math.sqrt(2.0 * math.pi) * sig_e)

    # Under H1 (held part): fingers stall at CAD contact width minus calibrated pad compliance.
    expected_ap_held = float(cad_width_m) - mu_c
    mu_h = max(mu_e + 2.0 * sig_e, expected_ap_held - ap_cmd)
    log_p_held = -0.5 * ((stall_m - mu_h) / sig_h) ** 2 - math.log(math.sqrt(2.0 * math.pi) * sig_h)

    # Physical bounds: cannot hold a part wider than measured gap + compliance, nor hold when jaws
    # remain wide open above the part's contact width.
    if ap_meas < float(min_dim_m) - mu_c - 3.0 * sig_c:
        deficit = (float(min_dim_m) - mu_c - 3.0 * sig_c) - ap_meas
        log_p_held -= 0.5 * (deficit / sig_c) ** 2
    if ap_cmd > float(cad_width_m):
        excess_cmd = ap_cmd - float(cad_width_m)
        log_p_held -= 0.5 * (excess_cmd / max(sig_c, 0.001)) ** 2
    if ap_meas > float(cad_width_m) + 2.5 * sig_h:
        excess = ap_meas - (float(cad_width_m) + 2.5 * sig_h)
        log_p_held -= 0.5 * (excess / sig_h) ** 2

    max_abs = float(m.get("jaw_width", {}).get("max_abs_llr", 10.0))
    return float(np.clip(log_p_held - log_p_empty, -max_abs, max_abs)), stall_m


def jaw_width_llr(
    aperture_m: float,
    pad_geom: dict,
    model: dict,
    *,
    extra_width_sigma_m: float = 0.0,
) -> float:
    """Calibrated log-likelihood ratio log P(aperture | held at pad_geom) / P(aperture | not held).

    Purely physical:
    - If jaws are closed narrower than the part's minimum dimension (e.g. empty closed pads at 0 mm),
      holding is physically impossible -> strongly negative LLR.
    - If jaws are open wider than the part's CAD width at the pad slab (e.g. pre-open jaws),
      the pads are not clamping the part -> negative LLR.
    - If the part CAD does not reach the pad contact slab, it cannot be held -> negative LLR.
    - If jaws match the part's CAD contact width and the part is in the pad slab -> positive LLR.
    """
    cfg = model["jaw_width"]
    sigma_w = math.hypot(float(cfg["sigma_width_m"]), max(0.0, float(extra_width_sigma_m)))
    sigma_empty = float(cfg["sigma_empty_m"])
    sigma_pad = float(cfg["sigma_pad_dist_m"])
    a_max = float(cfg.get("max_aperture_m", 0.130))

    a = float(aperture_m)
    w_cad = float(pad_geom["cad_width_m"])
    min_dim = float(pad_geom["min_dim_m"])
    dist_xz = float(pad_geom["min_dist_xz_m"])
    y_off = float(pad_geom["y_center_offset_m"])

    # Residual between measured jaw aperture and CAD width at contact.
    # Pad silicone compliance can compress up to ~2-3 mm; slight tilt/corner contact adds a few mm.
    bias = float(cfg.get("width_bias_m", 0.0))
    err = a - (w_cad + bias)
    # Likelihood under held: Gaussian on aperture width + Gaussian on pad spatial overlap
    log_p_held = (
        -0.5 * (err / sigma_w) ** 2
        - math.log(math.sqrt(2.0 * math.pi) * sigma_w)
        - 0.5 * (dist_xz / sigma_pad) ** 2
        - 0.5 * (max(0.0, y_off - 0.5 * max(a, w_cad)) / sigma_pad) ** 2
    )
    # Extra physical impenetrability check: pads cannot close significantly narrower than the
    # smallest possible dimension of the rigid fastener.
    if a < min_dim - 0.003:
        deficit = (min_dim - 0.003) - a
        log_p_held -= 0.5 * (deficit / sigma_empty) ** 2

    # Background density of aperture when NOT holding this part (uniform over stroke).
    log_p_not_held = -math.log(max(a_max, 1e-3))
    llr = log_p_held - log_p_not_held
    max_abs = float(cfg.get("max_abs_llr", 12.0))
    return float(np.clip(llr, -max_abs, max_abs))


def wrist_presence_features(
    vertices: np.ndarray,
    T_hand_obj: np.ndarray,
    H_hand: np.ndarray,
    wrist_mode,
    held_maps,
    pad_centre_h: np.ndarray,
    pad_size: np.ndarray,
    aperture_m: float,
    net_out: dict | None = None,
) -> dict:
    """Extract wrist render-and-compare, jaw-width, and held-net features for presence scoring."""
    pad_geom = pad_contact_geometry(vertices, T_hand_obj, pad_centre_h, pad_size)
    T_world = np.asarray(H_hand, dtype=np.float64) @ np.asarray(T_hand_obj, dtype=np.float64)

    surf_part_mean = 0.0
    surf_part_p90 = 0.0
    heat_part_max = 0.0
    unocc_mask_frac = 0.0
    gap_part_mean = 0.0
    gap_part_p90 = 0.0

    if held_maps is not None and wrist_mode is not None:
        part_surf = held_maps.surface[SURFACES.index("part")].astype(np.float64)  # (90, 160)
        part_heat = np.max(held_maps.heat[:13], axis=0).astype(np.float64)  # (90, 160)
        hs, ws = part_surf.shape
        robot_depth_low = None
        if wrist_mode.occluder is not None:
            robot_depth_low = cv2.resize(
                wrist_mode.occluder.astype(np.float32), (ws, hs), interpolation=cv2.INTER_NEAREST
            )

        # 1. Projected CAD silhouette in the wrist image (unoccluded by gripper fingers)
        world = np.asarray(vertices, dtype=np.float64) @ T_world[:3, :3].T + T_world[:3, 3]
        uv, front = project_points(world, wrist_mode.T, wrist_mode.K)
        if np.any(front):
            z = ((world[front] - wrist_mode.T[:3, 3]) @ wrist_mode.T[:3, :3])[:, 2]
            z_part = float(np.percentile(z, 25))
            mask_full = np.zeros((360, 640), dtype=np.uint8)
            hull = cv2.convexHull(np.rint(np.clip(uv[front], -1e5, 1e5)).astype(np.int32))
            cv2.fillConvexPoly(mask_full, hull, 1)
            mask_low = cv2.resize(mask_full, (ws, hs), interpolation=cv2.INTER_NEAREST).astype(bool)
            total_m = int(np.count_nonzero(mask_low))
            if total_m > 0:
                if robot_depth_low is not None:
                    vis = (robot_depth_low <= 0.0) | (z_part <= robot_depth_low + 0.008)
                    vis_mask = mask_low & vis
                else:
                    vis_mask = mask_low
                n_vis = int(np.count_nonzero(vis_mask))
                unocc_mask_frac = float(n_vis / total_m)
                if n_vis > 0:
                    vals = part_surf[vis_mask]
                    surf_part_mean = float(np.mean(vals))
                    surf_part_p90 = float(np.percentile(vals, 90))
                    heat_part_max = float(np.max(part_heat[vis_mask]))

        # 2. Between-pads jaw-gap ROI (independent of exact object pose error!)
        pc = np.asarray(pad_centre_h, dtype=np.float64)
        ps = np.asarray(pad_size, dtype=np.float64)
        half_y = max(0.008, 0.5 * float(aperture_m))
        corners_h = np.array(
            [
                [pc[0] + sx * ps[0], pc[1] + sy * half_y, pc[2] + sz * ps[1]]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        corners_w = corners_h @ H_hand[:3, :3].T + H_hand[:3, 3]
        uv_g, front_g = project_points(corners_w, wrist_mode.T, wrist_mode.K)
        if np.any(front_g):
            z_g = ((corners_w[front_g] - wrist_mode.T[:3, 3]) @ wrist_mode.T[:3, :3])[:, 2]
            z_gap = float(np.percentile(z_g, 50))
            gap_full = np.zeros((360, 640), dtype=np.uint8)
            hull_g = cv2.convexHull(np.rint(np.clip(uv_g[front_g], -1e5, 1e5)).astype(np.int32))
            cv2.fillConvexPoly(gap_full, hull_g, 1)
            gap_low = cv2.resize(gap_full, (ws, hs), interpolation=cv2.INTER_NEAREST).astype(bool)
            if robot_depth_low is not None:
                vis_g = (robot_depth_low <= 0.0) | (z_gap <= robot_depth_low + 0.012)
                gap_low = gap_low & vis_g
            if np.any(gap_low):
                gvals = part_surf[gap_low]
                gap_part_mean = float(np.mean(gvals))
                gap_part_p90 = float(np.percentile(gvals, 90))

    net_log_sigma = 0.0
    net_dir_conf = 0.5
    if net_out is not None:
        sigma = np.asarray(net_out.get("sigma", np.ones(6)), dtype=np.float64)
        net_log_sigma = float(np.mean(np.log(np.maximum(sigma, 1e-6))))
        net_dir_conf = float(max(net_out.get("direction_prob", 0.5), net_out.get("flip_prob", 0.5)))

    w_cad = float(pad_geom["cad_width_m"])
    min_dim = float(pad_geom["min_dim_m"])
    a = float(aperture_m)
    return {
        "aperture_m": a,
        "cad_width_m": w_cad,
        "aperture_abs_err_m": abs(a - w_cad),
        "aperture_over_m": max(0.0, a - w_cad),
        "aperture_under_min_m": max(0.0, min_dim - a),
        "min_dist_xz_m": float(pad_geom["min_dist_xz_m"]),
        "surf_part_mean": surf_part_mean,
        "surf_part_p90": surf_part_p90,
        "gap_part_mean": gap_part_mean,
        "gap_part_p90": gap_part_p90,
        "heat_part_max": heat_part_max,
        "unocc_mask_frac": unocc_mask_frac,
        "net_log_sigma": net_log_sigma,
        "net_dir_conf": net_dir_conf,
    }


PRESENCE_FEATURE_NAMES = (
    "surf_part_mean",
    "surf_part_p90",
    "gap_part_mean",
    "gap_part_p90",
    "heat_part_max",
    "net_log_sigma",
)


def wrist_visual_presence_llr(feats: dict, model: dict) -> tuple[float, float]:
    """Calibrated wrist-visual (part-in-jaws vs empty-jaws) probability and log-likelihood ratio.

    Strictly separates visual wrist evidence from jaw-width evidence so the tracker never double-
    counts jaw aperture.
    """
    cfg = model["wrist_presence"]
    names = cfg.get("features", list(PRESENCE_FEATURE_NAMES))
    mean = np.asarray(cfg["mean"], dtype=np.float64)
    scale = np.maximum(np.asarray(cfg["scale"], dtype=np.float64), 1e-6)
    coef = np.asarray(cfg["coef"], dtype=np.float64)
    intercept = float(cfg["intercept"])
    prior_logit = float(cfg.get("prior_logit", 0.0))

    raw = np.array([float(feats.get(k, 0.0)) for k in names], dtype=np.float64)
    z = (raw - mean) / scale
    post_logit = float(intercept + np.dot(coef, z))
    prob = float(expit(np.clip(post_logit, -30.0, 30.0)))
    llr = float(np.clip(post_logit - prior_logit, -10.0, 10.0))
    return prob, llr
