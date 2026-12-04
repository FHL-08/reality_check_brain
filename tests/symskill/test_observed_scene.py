import numpy as np

from brain.symskill.observed_scene import ObservationSceneProvider
from brain.symskill.scene import Scene, SceneObject, TablePlane
from brain.types import PoseSE3


def _scene_with_mode(measurement_scale=1.0):
    pose = np.eye(4)
    local = np.eye(6) * measurement_scale
    shared = np.eye(6) * 0.2
    mode = {
        "support": "table", "weight": 1.0, "pose": pose.copy(),
        "covariance": local + shared, "local_covariance": local,
        "shared_covariance": shared,
    }
    obj = SceneObject("part", "nut_m24", PoseSE3.from_matrix(pose), local + shared,
                      {"nut_m24": 1.0}, {"family": "D6"}, (mode,))
    table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.zeros((4, 4)))
    return Scene((obj,), table, {"part": 0.0}, {})


def test_static_table_fusion_shrinks_only_independent_covariance():
    provider = object.__new__(ObservationSceneProvider)
    provider._static_posteriors = {}
    scene = _scene_with_mode()
    first = provider._fuse_static_table_objects(scene, 1.0)
    second = provider._fuse_static_table_objects(scene, 1.0)
    assert np.allclose(np.diag(second.objects[0].pose_covariance), 0.7 * np.ones(6))
    assert second.objects[0].pose_modes[0]["fusion_samples"] == 2


def test_static_table_fusion_resets_when_gripper_closes():
    provider = object.__new__(ObservationSceneProvider)
    provider._static_posteriors = {}
    scene = _scene_with_mode()
    provider._fuse_static_table_objects(scene, 1.0)
    assert provider._static_posteriors
    provider._fuse_static_table_objects(scene, 0.0)
    assert not provider._static_posteriors


def test_observed_scene_conversion_discovers_instances_without_task_inventory():
    from types import SimpleNamespace

    from brain.symskill.cell import base_z

    def obj(object_id, x, class_distribution, existence):
        T = np.eye(4)
        T[:3, 3] = [x, -0.4, base_z() + 0.01]
        return SimpleNamespace(id=object_id, pose=PoseSE3.from_matrix(T), pose_covariance=np.eye(6),
                               existence_probability=existence, class_distribution=class_distribution,
                               pose_modes=())

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(id="fixture", pose=PoseSE3.from_matrix(fixture_T),
                              pose_covariance=np.eye(6), existence_probability=1.0,
                              class_distribution={"fixture": 1.0}, pose_modes=())
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    viability = SimpleNamespace(
        objects=(obj("nut_m30:1", 0.60, {"nut_m30": 0.8, "nut_m24": 0.2}, 0.91),
                 obj("nut_m30:2", 0.72, {"nut_m30": 0.7, "nut_m36": 0.3}, 0.87),
                 obj("washer_m12:1", 0.50, {"washer_m12": 0.95}, 0.70), fixture),
        table=vtable, held_parts=(), cross_covariance={}, timestamps={})
    provider = object.__new__(ObservationSceneProvider)
    scene = provider._convert(viability)
    parts = [o for o in scene.objects if o.id != "fixture"]
    assert len(parts) == 3
    assert not hasattr(provider, "part_types")
    assert all(not o.id.startswith(("nut_m30:", "washer_m12:")) for o in parts)
    nuts = [o for o in parts if o.type_id == "nut_m30"]
    assert len(nuts) == 2
    assert {o.existence_probability for o in nuts} == {0.91, 0.87}
    assert max(o.class_distribution["nut_m30"] for o in nuts) == 0.8


def test_observed_scene_conversion_raises_without_table_plane():
    from types import SimpleNamespace
    import pytest

    from brain.symskill.cell import base_z

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(id="fixture", pose=PoseSE3.from_matrix(fixture_T),
                              pose_covariance=np.eye(6), existence_probability=1.0,
                              class_distribution={"fixture": 1.0}, pose_modes=())
    provider = object.__new__(ObservationSceneProvider)
    with pytest.raises(ValueError, match="table plane"):
        provider._convert(SimpleNamespace(objects=(fixture,), held_parts=(), cross_covariance={}, timestamps={}))
    with pytest.raises(ValueError, match="table plane"):
        provider._convert(SimpleNamespace(objects=(fixture,), table=None, held_parts=(),
                                          cross_covariance={}, timestamps={}))


def test_observed_scene_retains_recently_occluded_tracked_instance():
    from types import SimpleNamespace

    from brain.symskill.cell import base_z

    def obj(object_id, x):
        T = np.eye(4)
        T[:3, 3] = [x, -0.4, base_z() + 0.01]
        return SimpleNamespace(id=object_id, pose=PoseSE3.from_matrix(T), pose_covariance=np.eye(6) * 0.01,
                               existence_probability=0.9,
                               class_distribution={"nut_m30": 0.8, "nut_m24": 0.2},
                               pose_modes=({"support": "table", "weight": 1.0, "pose": T.copy(),
                                            "covariance": np.eye(6) * 0.01},))

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(id="fixture", pose=PoseSE3.from_matrix(fixture_T),
                              pose_covariance=np.eye(6), existence_probability=1.0,
                              class_distribution={"fixture": 1.0}, pose_modes=())
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    provider = object.__new__(ObservationSceneProvider)
    first = provider._convert(SimpleNamespace(objects=(obj("nut_m30:1", 0.6), fixture),
                                              table=vtable, held_parts=(), cross_covariance={}, timestamps={}))
    object_id = next(o.id for o in first.objects if o.id != "fixture")
    second = provider._convert(SimpleNamespace(objects=(fixture,), table=vtable, held_parts=(),
                                               cross_covariance={}, timestamps={}))
    retained = next((o for o in second.objects if o.id == object_id), None)
    assert retained is not None
    assert retained.existence_probability < 0.9
    assert np.trace(retained.pose_covariance) > np.trace(np.eye(6) * 0.01)
    for _ in range(6):
        scene = provider._convert(SimpleNamespace(objects=(fixture,), table=vtable, held_parts=(),
                                                  cross_covariance={}, timestamps={}))
    assert object_id not in {o.id for o in scene.objects}


def test_instance_track_class_posterior_does_not_flicker_in_one_frame():
    from types import SimpleNamespace

    from brain.symskill.cell import base_z

    def obj(object_id, distribution):
        T = np.eye(4)
        T[:3, 3] = [0.6, -0.4, base_z() + 0.01]
        return SimpleNamespace(id=object_id, pose=PoseSE3.from_matrix(T), pose_covariance=np.eye(6) * 0.01,
                               existence_probability=0.95, class_distribution=distribution,
                               pose_modes=({"support": "table", "weight": 1.0, "pose": T.copy(),
                                            "covariance": np.eye(6) * 0.01},))

    fixture_T = np.eye(4)
    fixture_T[:3, 3] = [0.6, 0.0, base_z()]
    fixture = SimpleNamespace(id="fixture", pose=PoseSE3.from_matrix(fixture_T),
                              pose_covariance=np.eye(6), existence_probability=1.0,
                              class_distribution={"fixture": 1.0}, pose_modes=())
    vtable = SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.0, covariance=np.eye(4) * 1e-6)
    provider = object.__new__(ObservationSceneProvider)
    first = provider._convert(SimpleNamespace(
        objects=(obj("nut_m36:1", {"nut_m36": 0.9, "bolt_m30x100": 0.1}), fixture),
        table=vtable, held_parts=(), cross_covariance={}, timestamps={}))
    object_id = next(o.id for o in first.objects if o.id != "fixture")
    second = provider._convert(SimpleNamespace(
        objects=(obj("nut_m36:1", {"nut_m36": 0.2, "bolt_m30x100": 0.8}), fixture),
        table=vtable, held_parts=(), cross_covariance={}, timestamps={}))
    tracked = next(o for o in second.objects if o.id == object_id)
    assert tracked.type_id == "nut_m36"
    assert tracked.class_distribution["bolt_m30x100"] > 0.2
    assert tracked.class_distribution["nut_m36"] > tracked.class_distribution["bolt_m30x100"]


def test_hand_supported_lift_association_prefers_lifted_instance_over_static_ghost():
    provider = object.__new__(ObservationSceneProvider)
    provider._instance_tracks = {
        "perceived_001": {
            "pose": np.array([[1.0, 0.0, 0.0, 0.60], [0.0, 1.0, 0.0, -0.30],
                              [0.0, 0.0, 1.0, -0.17], [0.0, 0.0, 0.0, 1.0]]),
            "class_distribution": {"nut_m30": 1.0}, "source_id": "nut_m30:1", "missed": 0,
        }
    }
    provider._next_instance_id = 2

    def candidate(x, z, support, source):
        pose = np.eye(4)
        pose[:3, 3] = [x, -0.30, z]
        mode = {"support": support, "weight": 1.0, "pose": pose.copy()}
        return {"source_id": source, "pose": pose, "pose_covariance": np.eye(6),
                "class_distribution": {"nut_m30": 1.0}, "map_class": "nut_m30",
                "existence": 0.9, "held_probability": 1.0 if support == "hand" else 0.0,
                "modes": (mode,)}

    ghost = candidate(0.60, -0.17, "table", "nut_m30:9")
    lifted = candidate(0.62, 0.01, "hand", "nut_m30:2")
    ids = provider._track_instances([ghost, lifted])
    assert ids[1] == "perceived_001"
    assert ids[0] != "perceived_001"


def test_clutter_detection_cannot_overwrite_established_table_track():
    provider = object.__new__(ObservationSceneProvider)
    good_pose = np.eye(4)
    good_pose[:3, 3] = [0.636, -0.285, -0.168]
    provider._instance_tracks = {
        "perceived_001": {
            "pose": good_pose.copy(),
            "class_distribution": {"nut_m24": 0.98},
            "class_evidence": {"nut_m24": 0.98},
            "existence_posterior": 0.99,
            "ever_table": True,
            "source_id": "nut_m24:1",
            "missed": 0,
            "candidate": {
                "pose": good_pose.copy(),
                "pose_covariance": np.eye(6) * 1e-6,
                "class_distribution": {"nut_m24": 0.98},
                "map_class": "nut_m24",
                "existence": 0.99,
                "held_probability": 0.0,
                "modes": [{"support": "table", "weight": 1.0, "pose": good_pose.copy()}],
                "source_id": "nut_m24:1",
            },
        }
    }
    provider._next_instance_id = 2
    bad_pose = np.eye(4)
    bad_pose[:3, 3] = [0.613, -0.263, -0.159]
    clutter = {
        "source_id": "nut_m24:9",
        "pose": bad_pose,
        "pose_covariance": np.eye(6) * 100.0,
        "class_distribution": {"nut_m24": 0.9},
        "map_class": "nut_m24",
        "existence": 0.001,
        "held_probability": 0.0,
        "modes": [{"support": "table", "weight": 1.0, "pose": bad_pose.copy()}],
    }
    ids = provider._track_instances([clutter])
    assert ids[0] != "perceived_001"
    assert np.allclose(provider._instance_tracks["perceived_001"]["pose"], good_pose)


def test_static_table_fusion_keeps_untouched_distant_objects_on_closure():
    provider = object.__new__(ObservationSceneProvider)
    provider._static_posteriors = {}

    def make_obj(oid, x):
        pose = np.eye(4)
        pose[:3, 3] = [x, -0.3, -0.17]
        local = np.eye(6) * 1e-5
        shared = np.eye(6) * 1e-6
        mode = {"support": "table", "weight": 1.0, "pose": pose.copy(),
                "covariance": local + shared, "local_covariance": local, "shared_covariance": shared}
        return SceneObject(oid, "nut_m24", PoseSE3.from_matrix(pose), local + shared,
                           {"nut_m24": 1.0}, {"family": "D6"}, (mode,))

    scene = Scene((make_obj("near", 0.78), make_obj("far", 0.55)),
                  TablePlane(np.array([0.0, 0.0, 1.0]), 0.187, np.zeros((4, 4))), {}, {})
    provider._fuse_static_table_objects(scene, 1.0, pinch_base=np.array([0.78, -0.3, -0.15]))
    assert set(provider._static_posteriors) == {"near", "far"}
    provider._fuse_static_table_objects(scene, 0.2, pinch_base=np.array([0.78, -0.3, -0.15]))
    assert "near" not in provider._static_posteriors
    assert "far" in provider._static_posteriors


def test_bayesian_log_pooling_resists_single_frame_class_flicker():
    provider = object.__new__(ObservationSceneProvider)
    pose = np.eye(4)
    pose[:3, 3] = [0.67, -0.28, -0.17]

    def cand(dist, src="nut_m30:1"):
        return {
            "source_id": src,
            "pose": pose.copy(),
            "pose_covariance": np.eye(6) * 1e-6,
            "class_distribution": dict(dist),
            "map_class": max(dist, key=dist.get),
            "existence": 0.99,
            "held_probability": 0.0,
            "modes": [{"support": "table", "weight": 1.0, "pose": pose.copy()}],
        }

    first = cand({"nut_m30": 0.94, "nut_m36": 0.05, "washer_m20": 0.01})
    ids = provider._track_instances([first])
    assert ids == ["perceived_001"]
    flicker = cand({"nut_m36": 0.95, "nut_m30": 0.04, "washer_m20": 0.01}, "nut_m36:1")
    ids2 = provider._track_instances([flicker])
    assert ids2 == ["perceived_001"]
    assert flicker["map_class"] == "nut_m30"


def test_observed_engine_adapter_feeds_open_arm_manipulation_frames_to_localizer():
    from types import SimpleNamespace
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
        update=lambda obs, seed, t, block=True: calls.__setitem__("upd", calls["upd"] + 1),
    )

    def step_obs(q, g):
        obs = SimpleNamespace(images={"left": np.zeros((2, 2, 3), dtype=np.uint8)},
                              joint_pos=np.asarray(q, dtype=float), gripper=float(g))
        adapter._observe_step(SimpleNamespace(obs=obs), float(g))

    # Static hold (dq = 0.01 < 0.08): updates scene but does not overcount identical localizer frame.
    step_obs([0.01, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 0, "upd": 1}
    # Closed-gripper motion: skips localizer so a carried part does not distort arm contours.
    step_obs([0.25, 0, 0, 0, 0, 0], 0.3)
    assert calls == {"loc": 0, "upd": 2}
    # Open-arm manipulation frame with significant joint motion: feeds SideCameraLocalizer.
    step_obs([0.25, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 1, "upd": 3}
    # Another static frame at the new pose: skipped.
    step_obs([0.26, 0, 0, 0, 0, 0], 1.0)
    assert calls == {"loc": 1, "upd": 4}


