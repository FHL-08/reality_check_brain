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
