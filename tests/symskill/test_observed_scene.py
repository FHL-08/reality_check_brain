from types import SimpleNamespace

import numpy as np
import pytest

from brain.perception.tracker import UnifiedObjectTracker
from brain.symskill.observed_scene import ObservationSceneProvider
from brain.types import PoseSE3


def _box_verts(hx: float, hy: float, hz: float) -> np.ndarray:
    return np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )


def _det(
    pos_w,
    cls_name: str = "nut_m30",
    *,
    existence: float = 0.98,
    class_dist: dict | None = None,
    local_scale: float = 1e-5,
    shared_scale: float = 2e-6,
    source_id: str | None = None,
    n_views: int = 2,
) -> dict:
    T = np.eye(4)
    T[:3, 3] = np.asarray(pos_w, dtype=np.float64)
    local = np.eye(6) * local_scale
    shared = np.eye(6) * shared_scale
    total = local + shared
    dist = dict(class_dist) if class_dist is not None else {cls_name: 1.0}
    mode = {
        "support": "table",
        "weight": 1.0,
        "pose": T.copy(),
        "covariance": total.copy(),
        "local_covariance": local.copy(),
        "shared_covariance": shared.copy(),
        "n_views": n_views,
    }
    return {
        "source_id": source_id or f"{cls_name}:1",
        "pose": T,
        "pose_covariance": total,
        "class_distribution": dist,
        "map_class": max(dist, key=lambda k: dist[k]),
        "existence": existence,
        "modes": [mode],
        "views": tuple(f"v{i}" for i in range(n_views)),
    }


def _pinhole_mode(cam_pos, look_at, *, occluder_depth: float = 0.0):
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    look_at = np.asarray(look_at, dtype=np.float64)
    z = look_at - cam_pos
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = cam_pos
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    occ = np.full((360, 640), float(occluder_depth), dtype=np.float32)
    return SimpleNamespace(
        K=K,
        T=T,
        grad=np.zeros((2, 360, 640), dtype=np.float32),
        occluder=occ,
        threshold=-np.inf,
        heat=np.zeros((90, 160), dtype=np.float32),
    )


def _hand_at(pad_pos_w, aperture_m: float) -> dict:
    H = np.eye(4)
    pad_pos = np.asarray(pad_pos_w, dtype=np.float64)
    H[:3, 3] = pad_pos - np.array([0.0, 0.0, 0.10])
    return {
        "H": H,
        "pad_centre": pad_pos.copy(),
        "pad_size": np.array([0.0135, 0.0325, 0.00375]),
        "aperture": float(aperture_m),
    }


def test_static_table_fusion_shrinks_only_independent_covariance():
    tracker = UnifiedObjectTracker()
    d = _det([0.6, -0.3, 0.01], "nut_m24", local_scale=1e-4, shared_scale=2e-5, n_views=2)
    first = tracker.update([d])
    second = tracker.update([d])
    c1 = np.diag(first[0]["pose_covariance"])
    c2 = np.diag(second[0]["pose_covariance"])
    assert np.all(c2 < c1)
    # Shared + systematic floor cannot be averaged away below shared_scale
    assert np.all(c2 > 2e-5)
    assert second[0]["modes"][0]["fusion_samples"] == 2


def test_lifted_part_keeps_its_id():
    """A grasped, lifted, and horizontally transported part keeps its original track ID with 0 ghosts."""
    tracker = UnifiedObjectTracker()
    cad = {"nut_m36": (_box_verts(0.0275, 0.0275, 0.0155), {"kind": "nut"})}
    modes = {
        "left": _pinhole_mode([0.2, 0.6, 0.6], [0.65, -0.35, 0.02], occluder_depth=0.0),
        "right": _pinhole_mode([1.1, 0.6, 0.6], [0.65, -0.35, 0.02], occluder_depth=0.0),
    }

    # Tick 0: nut sits on table, gripper open directly above it
    p0 = [0.65, -0.40, 0.015]
    out0 = tracker.update([_det(p0, "nut_m36")], hand_state=_hand_at(p0, 0.12), modes=modes, cad_by_class=cad)
    assert len(out0) == 1
    orig_id = out0[0]["id"]
    assert out0[0]["held_probability"] < 0.1

    # Tick 1: jaws close to CAD width (55 mm, minus ~3 mm silicone compression = 52 mm) and lift +8 cm
    p1 = [0.65, -0.40, 0.095]
    out1 = tracker.update(
        [_det(p1, "nut_m36")], hand_state=_hand_at(p1, 0.052), modes=modes, cad_by_class=cad
    )
    assert len(out1) == 1
    assert out1[0]["id"] == orig_id
    assert out1[0]["held_probability"] > 0.8
    assert np.linalg.norm(out1[0]["pose"][:3, 3] - p1) < 0.02

    # Tick 2: arm translates > 20 cm horizontally AND +15 cm vertically (past the old 8 cm bug!)
    p2 = [0.55, -0.15, 0.245]
    out2 = tracker.update(
        [_det(p2, "nut_m36")], hand_state=_hand_at(p2, 0.052), modes=modes, cad_by_class=cad
    )
    assert len(out2) == 1
    assert out2[0]["id"] == orig_id
    assert out2[0]["held_probability"] > 0.9
    assert np.linalg.norm(out2[0]["pose"][:3, 3] - p2) < 0.02

    # Tick 3: even if multi-view detector temporarily misses the carried part, FK carries it cleanly!
    p3 = [0.58, -0.07, 0.220]
    out3 = tracker.update([], hand_state=_hand_at(p3, 0.052), modes=modes, cad_by_class=cad)
    assert len(out3) == 1
    assert out3[0]["id"] == orig_id
    assert out3[0]["held_probability"] > 0.8
    assert np.linalg.norm(out3[0]["pose"][:3, 3] - p3) < 0.02


def test_ghost_on_visible_empty_spot_dies_while_occluded_part_survives():
    """CAD-rendered miss likelihood kills a visible empty-table ghost while preserving an occluded part."""
    cad = {"nut_m30": (_box_verts(0.023, 0.023, 0.0128), {"kind": "nut"})}
    pos = [0.62, -0.35, 0.013]

    # Case A: unoccluded visible empty table spot -> ghost dies within a few ticks!
    tracker_vis = UnifiedObjectTracker()
    modes_vis = {
        "left": _pinhole_mode([0.2, 0.6, 0.6], pos, occluder_depth=0.0),
        "right": _pinhole_mode([1.1, 0.6, 0.6], pos, occluder_depth=0.0),
    }
    out0 = tracker_vis.update([_det(pos, "nut_m30", existence=0.95)], modes=modes_vis, cad_by_class=cad)
    assert out0[0]["existence"] > 0.9
    for _ in range(4):
        out_vis = tracker_vis.update([], modes=modes_vis, cad_by_class=cad)
    # Ghost must be dead (pruned or existence < 0.05)
    assert all(o["existence"] < 0.05 for o in out_vis)

    # Case B: occluded behind the arm/gripper (occluder depth 0.30 m in front of part at ~1.0 m) -> survives!
    tracker_occ = UnifiedObjectTracker()
    modes_occ = {
        "left": _pinhole_mode([0.2, 0.6, 0.6], pos, occluder_depth=0.30),
        "right": _pinhole_mode([1.1, 0.6, 0.6], pos, occluder_depth=0.30),
    }
    tracker_occ.update([_det(pos, "nut_m30", existence=0.95)], modes=modes_occ, cad_by_class=cad)
    for _ in range(4):
        out_occ = tracker_occ.update([], modes=modes_occ, cad_by_class=cad)
    assert len(out_occ) == 1
    assert out_occ[0]["existence"] > 0.90


def test_empty_jaws_spawn_nothing():
    """Open, pre-open, and fully closed empty jaws never spawn a track, even with held_measurer active."""
    tracker = UnifiedObjectTracker()
    cad = {"bolt_m30x100": (_box_verts(0.059, 0.023, 0.023), {"kind": "bolt"})}
    fake_net_calls = []

    def fake_measurer(part_class, kind, prior, prior_cov=None):
        fake_net_calls.append(part_class)
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, 0.134]
        return {"T_hand_object": T, "sigma": np.full(6, 0.01), "direction_prob": 0.95, "flip_prob": 0.95}

    # Empty workspace with open, pre-open (73 mm), mid (46 mm), and fully closed empty (0 mm) jaws
    for aperture in (0.128, 0.073, 0.046, 0.0):
        out = tracker.update(
            [],
            hand_state=_hand_at([0.55, -0.14, 0.42], aperture),
            cad_by_class=cad,
            held_measurer=fake_measurer,
        )
        assert out == []
    assert fake_net_calls == []

    # Now with a real bolt sitting on the table far below empty pre-open jaws (the exact hv_09 s1001 f=1 bug!)
    table_bolt = _det([0.66, -0.42, 0.005], "bolt_m30x100", existence=0.99)
    out0 = tracker.update(
        [table_bolt],
        hand_state=_hand_at([0.55, -0.14, 0.42], 0.128),
        cad_by_class=cad,
        held_measurer=fake_measurer,
    )
    assert len(out0) == 1
    # Gripper pre-opens to 0.58 (73 mm aperture) high above the table
    out1 = tracker.update(
        [table_bolt],
        hand_state=_hand_at([0.55, -0.14, 0.42], 0.073),
        cad_by_class=cad,
        held_measurer=fake_measurer,
    )
    assert len(out1) == 1
    assert out1[0]["held_probability"] < 0.05
    # Gripper closes completely empty (0 mm aperture) high above the table
    out2 = tracker.update(
        [table_bolt],
        hand_state=_hand_at([0.55, -0.14, 0.42], 0.0),
        cad_by_class=cad,
        held_measurer=fake_measurer,
    )
    assert len(out2) == 1
    assert out2[0]["held_probability"] < 0.05


def test_observed_scene_conversion_discovers_instances_without_task_inventory():
    from brain.symskill.cell import base_z

    def obj(object_id, x, class_distribution, existence):
        T = np.eye(4)
        T[:3, 3] = [x, -0.4, base_z() + 0.01]
        return SimpleNamespace(
            id=object_id,
            pose=PoseSE3.from_matrix(T),
            pose_covariance=np.eye(6) * 1e-4,
            existence_probability=existence,
            class_distribution=class_distribution,
            pose_modes=(),
        )

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(
        id="fixture",
        pose=PoseSE3.from_matrix(fixture_T),
        pose_covariance=np.eye(6),
        existence_probability=1.0,
        class_distribution={"fixture": 1.0},
        pose_modes=(),
    )
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    viability = SimpleNamespace(
        objects=(
            obj("nut_m30:1", 0.60, {"nut_m30": 0.8, "nut_m24": 0.2}, 0.91),
            obj("nut_m30:2", 0.72, {"nut_m30": 0.7, "nut_m36": 0.3}, 0.87),
            obj("washer_m12:1", 0.50, {"washer_m12": 0.95}, 0.70),
            fixture,
        ),
        table=vtable,
        held_parts=(),
        cross_covariance={},
        timestamps={},
    )
    provider = object.__new__(ObservationSceneProvider)
    scene = provider._convert(viability)
    parts = [o for o in scene.objects if o.id != "fixture"]
    assert len(parts) == 3
    assert not hasattr(provider, "part_types")
    assert all(not o.id.startswith(("nut_m30:", "washer_m12:")) for o in parts)
    nuts = [o for o in parts if o.type_id == "nut_m30"]
    assert len(nuts) == 2
    assert {round(o.existence_probability, 4) for o in nuts} == {0.91, 0.87}
    assert max(o.class_distribution["nut_m30"] for o in nuts) == pytest.approx(0.8)


def test_observed_scene_conversion_raises_without_table_plane():
    from brain.symskill.cell import base_z

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(
        id="fixture",
        pose=PoseSE3.from_matrix(fixture_T),
        pose_covariance=np.eye(6),
        existence_probability=1.0,
        class_distribution={"fixture": 1.0},
        pose_modes=(),
    )
    provider = object.__new__(ObservationSceneProvider)
    with pytest.raises(ValueError, match="table plane"):
        provider._convert(
            SimpleNamespace(objects=(fixture,), held_parts=(), cross_covariance={}, timestamps={})
        )
    with pytest.raises(ValueError, match="table plane"):
        provider._convert(
            SimpleNamespace(objects=(fixture,), table=None, held_parts=(), cross_covariance={}, timestamps={})
        )


def test_instance_track_class_posterior_does_not_flicker_in_one_frame():
    from brain.symskill.cell import base_z

    def obj(object_id, distribution):
        T = np.eye(4)
        T[:3, 3] = [0.6, -0.4, base_z() + 0.01]
        return SimpleNamespace(
            id=object_id,
            pose=PoseSE3.from_matrix(T),
            pose_covariance=np.eye(6) * 1e-4,
            existence_probability=0.95,
            class_distribution=distribution,
            pose_modes=(
                {
                    "support": "table",
                    "weight": 1.0,
                    "pose": T.copy(),
                    "covariance": np.eye(6) * 1e-4,
                    "local_covariance": np.eye(6) * 1e-4,
                    "shared_covariance": np.zeros((6, 6)),
                },
            ),
        )

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(
        id="fixture",
        pose=PoseSE3.from_matrix(fixture_T),
        pose_covariance=np.eye(6),
        existence_probability=1.0,
        class_distribution={"fixture": 1.0},
        pose_modes=(),
    )
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    provider = object.__new__(ObservationSceneProvider)
    first = provider._convert(
        SimpleNamespace(
            objects=(obj("nut_m36:1", {"nut_m36": 0.9, "bolt_m30x100": 0.1}), fixture),
            table=vtable,
            held_parts=(),
            cross_covariance={},
            timestamps={},
        )
    )
    object_id = next(o.id for o in first.objects if o.id != "fixture")
    second = provider._convert(
        SimpleNamespace(
            objects=(obj("nut_m36:1", {"nut_m36": 0.2, "bolt_m30x100": 0.8}), fixture),
            table=vtable,
            held_parts=(),
            cross_covariance={},
            timestamps={},
        )
    )
    tracked = next(o for o in second.objects if o.id == object_id)
    assert tracked.type_id == "nut_m36"
    assert tracked.class_distribution["nut_m36"] > tracked.class_distribution["bolt_m30x100"]


def test_clutter_detection_cannot_overwrite_established_table_track():
    tracker = UnifiedObjectTracker()
    good_pos = [0.636, -0.285, 0.019]
    out0 = tracker.update([_det(good_pos, "nut_m24", existence=0.99, local_scale=1e-6, shared_scale=0.0)])
    tid = out0[0]["id"]
    clutter = _det(
        [0.613, -0.263, 0.028],
        "nut_m24",
        existence=0.001,
        local_scale=100.0,
        shared_scale=0.0,
        source_id="nut_m24:9",
    )
    tracker.update([clutter])
    assert np.allclose(tracker.tracks[tid].static_pose[:3, 3], good_pos)


def test_observed_engine_adapter_feeds_open_arm_manipulation_frames_to_localizer():
    from brain.symskill.sim_interface import ObservedEngineAdapter

    calls = {"loc": 0, "upd": 0}
    adapter = object.__new__(ObservedEngineAdapter)
    adapter._localizing = False
    adapter._user_on_step = None
    adapter._last_loc_q = np.zeros(6)
    adapter.episode_seed = 7
    adapter.env = SimpleNamespace(step_count=10)
    adapter.time = lambda: 0.5
    adapter.provider = SimpleNamespace(
        localize_cameras=lambda obs, seed, t: calls.__setitem__("loc", calls["loc"] + 1),
        update=lambda obs, seed, t, block=True, commanded_opening=None: calls.__setitem__(
            "upd", calls["upd"] + 1
        ),
    )

    def step_obs(q, g):
        obs = SimpleNamespace(
            images={"left": np.zeros((2, 2, 3), dtype=np.uint8)},
            joint_pos=np.asarray(q, dtype=float),
            gripper=float(g),
        )
        adapter._observe_step(SimpleNamespace(obs=obs), float(g))

    step_obs([0.01, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 0, "upd": 1}
    step_obs([0.25, 0, 0, 0, 0, 0], 0.3)
    assert calls == {"loc": 0, "upd": 2}
    step_obs([0.25, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 1, "upd": 3}
    step_obs([0.26, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 1, "upd": 4}


def test_midair_release_outside_fixture_projects_onto_table_and_reassociates():
    tracker = UnifiedObjectTracker()
    cad = {"bolt_m24x70": (_box_verts(0.035, 0.018, 0.018), {"kind": "bolt"})}
    modes = {
        "left": _pinhole_mode([0.2, 0.6, 0.6], [0.60, -0.32, 0.02], occluder_depth=0.0),
        "right": _pinhole_mode([1.1, 0.6, 0.6], [0.60, -0.32, 0.02], occluder_depth=0.0),
    }
    bounds = {
        "table_xy": [0.60, 0.0],
        "table_size": [1.0, 1.0],
        "table_yaw": 0.0,
        "plane_normal": [0.0, 0.0, 1.0],
        "plane_offset": 0.0,
    }

    p0 = [0.60, -0.32, 0.018]
    out0 = tracker.update(
        [_det(p0, "bolt_m24x70")],
        hand_state=_hand_at(p0, 0.12),
        modes=modes,
        cad_by_class=cad,
        workspace_bounds=bounds,
    )
    orig_id = out0[0]["id"]

    p_air = [0.60, -0.32, 0.27]
    out1 = tracker.update(
        [_det(p_air, "bolt_m24x70")],
        hand_state=_hand_at(p_air, 0.033),
        modes=modes,
        cad_by_class=cad,
        workspace_bounds=bounds,
    )
    assert out1[0]["held_probability"] > 0.8

    # Release in mid-air while gripper still occludes the falling bolt on frame 2.
    tracker.update(
        [],
        hand_state=_hand_at([0.60, -0.32, 0.30], 0.12),
        modes=modes,
        cad_by_class=cad,
        workspace_bounds=bounds,
    )
    assert tracker.tracks[orig_id].held_prob < 0.5
    assert tracker.tracks[orig_id].static_pose[2, 3] <= 0.065

    # Next tick sees the fallen bolt back on the table near (0.61, -0.31, 0.020): must keep orig_id!
    p_drop = [0.61, -0.31, 0.020]
    out3 = tracker.update(
        [_det(p_drop, "bolt_m24x70", source_id="bolt_m24x70:99")],
        hand_state=_hand_at([0.60, -0.32, 0.35], 0.12),
        modes=modes,
        cad_by_class=cad,
        workspace_bounds=bounds,
    )
    assert len(out3) == 1
    assert out3[0]["id"] == orig_id
    assert abs(float(out3[0]["pose"][2, 3]) - 0.020) < 0.005
