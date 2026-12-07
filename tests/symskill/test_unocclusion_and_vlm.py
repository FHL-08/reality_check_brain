"""Unit tests for full-scene part occluder NBV unocclusion and VLM goal/verification helpers."""

from __future__ import annotations

import math

import numpy as np

from brain.symskill.goal_binding import InstructionSpec, parse_goal_specification
from brain.symskill.unocclusion import (
    rasterize_part_occluders,
    select_best_wrist_nbv_pose,
    visible_fraction_for_camera,
)
from brain.vlm.qwen_grounder import (
    compare_live_vs_goal_features,
    infer_goals_from_perceived_goal_views,
    parse_vlm_goal_json,
    parse_vlm_verification_json,
)


def _cylinder_mesh(radius: float, z_lo: float, z_hi: float, n_ring: int = 16):
    angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    bot = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(n_ring, z_lo)])
    top = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(n_ring, z_hi)])
    center_top = np.array([[0.0, 0.0, z_hi]])
    verts = np.vstack([bot, top, center_top])
    c_idx = 2 * n_ring
    faces = []
    for i in range(n_ring):
        j = (i + 1) % n_ring
        faces.append([i, j, n_ring + j])
        faces.append([i, n_ring + j, n_ring + i])
        faces.append([n_ring + i, n_ring + j, c_idx])
    return verts, np.asarray(faces, dtype=np.int32)


def test_part_occluder_blocks_overhead_and_nbv_picks_oblique():
    """A wide cap directly above a washer blocks overhead view; Stage B NBV picks an oblique view."""
    # Washer ring at z=0.05..0.056 (radius 0.024m), overshadowed by a wider cap at z=0.075..0.095 (radius 0.032m).
    washer_verts, _ = _cylinder_mesh(0.024, 0.050, 0.056, n_ring=20)
    cap_verts, cap_faces = _cylinder_mesh(0.032, 0.075, 0.095, n_ring=20)

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera straight overhead looking down -Z at (0, 0, 0.25)
    T_overhead = np.eye(4, dtype=np.float64)
    T_overhead[:3, 1] = [0.0, -1.0, 0.0]
    T_overhead[:3, 2] = [0.0, 0.0, -1.0]
    T_overhead[:3, 3] = [0.0, 0.0, 0.25]

    occ_overhead = rasterize_part_occluders(None, K, T_overhead, [(cap_verts, cap_faces)])
    vis_overhead = visible_fraction_for_camera(washer_verts, K, T_overhead, occ_overhead)
    assert vis_overhead < 0.15, f"expected cap to shadow washer from overhead, got vis={vis_overhead}"

    cands = select_best_wrist_nbv_pose(
        np.array([0.0, 0.0, 0.053]),
        washer_verts,
        normal_world=np.array([0.0, 0.0, 1.0]),
        K_wrist=K,
        other_part_meshes_world=[(cap_verts, cap_faces)],
        standoff_m=0.20,
        elev_range=(math.radians(15.0), math.radians(80.0)),
        n_elev=6,
        n_az=8,
    )
    best = cands[0]
    assert best["visibility"] > 0.60, f"expected high oblique visibility, got {best}"
    assert best["elev_deg"] < 45.0, f"expected NBV to choose oblique angle, got {best['elev_deg']} deg"


def test_vlm_goal_and_verification_json_parsers():
    """Strict schema validation accepts valid VLM JSON and rejects invalid seats/classes."""
    raw_goal = """```json
    {"goals": [
        {"part_kind": "washer", "target_class": "washer_m16", "seat": "", "pose": "", "on_kind": "bolt", "order": 0},
        {"part_kind": "nut", "target_class": "not_a_real_class", "seat": "hex_m24", "pose": "flat", "on_kind": "", "order": 1}
    ]}
    ```"""
    specs = parse_vlm_goal_json(raw_goal)
    assert specs is not None and len(specs) == 2
    assert specs[0].target_class == "washer_m16" and specs[0].on_kind == "bolt"
    assert specs[1].target_class is None and specs[1].seat == "hex_m24"

    raw_ver = '{"completed": true, "confidence": 0.92, "reason": "washer seated at bolt base"}'
    ver = parse_vlm_verification_json(raw_ver)
    assert ver is not None and ver["completed"] is True and abs(ver["confidence"] - 0.92) < 1e-6

    # InstructionSpec stays backwards-compatible with optional goal_frames.
    spec = InstructionSpec(
        instruction="Place the washer on the standing bolt.",
        goal_frames={"left": np.zeros((4, 4, 3), dtype=np.uint8)},
    )
    parsed = parse_goal_specification(spec)
    assert len(parsed) == 1 and parsed[0].on_kind == "bolt"


def test_live_vs_goal_feature_comparator_separates_match_from_mismatch():
    """Identical live/goal ROIs score near 1.0; strongly different ROIs score much lower."""
    rng = np.random.default_rng(7)
    goal_img = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)
    live_same = goal_img.copy()
    live_diff = np.full_like(goal_img, 20)

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, 3] = [0.0, 0.0, -0.5]
    verts = np.array([[-0.03, -0.03, 0.0], [0.03, 0.03, 0.0], [0.0, 0.0, 0.02]], dtype=np.float64)

    res_same = compare_live_vs_goal_features(
        verts,
        {"left": live_same},
        {"left": goal_img},
        {"left": (K, T_cam)},
        live_part_probs={"left": np.full((90, 160), 0.8, dtype=np.float32)},
        goal_part_probs={"left": np.full((90, 160), 0.8, dtype=np.float32)},
    )
    res_diff = compare_live_vs_goal_features(
        verts,
        {"left": live_diff},
        {"left": goal_img},
        {"left": (K, T_cam)},
        live_part_probs={"left": np.zeros((90, 160), dtype=np.float32)},
        goal_part_probs={"left": np.full((90, 160), 0.9, dtype=np.float32)},
    )
    assert res_same["ok"] and res_same["score"] > 0.95
    assert res_diff["ok"] and res_diff["score"] < 0.45


def test_infer_goals_from_perceived_goal_views():
    """3D perceived goal-view objects resolve directly to fixture CAD seats without regex or VLM."""
    from brain.symskill.collision import FIXTURE_SEATS_LOCAL

    fpose = np.eye(4, dtype=np.float64)
    fpose[:3, 3] = [0.60, 0.0, 0.0]
    T_nut = np.eye(4, dtype=np.float64)
    hex_xy = FIXTURE_SEATS_LOCAL["hex_m24"]["xy"]
    T_nut[:3, 3] = [0.60 + hex_xy[0], hex_xy[1], 0.06]
    specs = infer_goals_from_perceived_goal_views([{"class": "nut_m24", "T": T_nut}], fpose)
    assert len(specs) == 1
    assert specs[0].target_class == "nut_m24" and specs[0].seat == "hex_m24"
