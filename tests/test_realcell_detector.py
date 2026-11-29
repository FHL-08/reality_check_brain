from pathlib import Path

import numpy as np
import pytest
import torch

from policy.keypoint_perception import HOME_Q, KeypointSceneEstimator


def test_missing_astro_checkpoints_fail_before_policy_can_run(tmp_path: Path) -> None:
    root = tmp_path / "keypoint_net"
    root.mkdir()
    (root / "astro_keypoint_detector.json").touch()
    (root / "astro_keypoint_detector.safetensors").touch()

    with pytest.raises(FileNotFoundError) as exc:
        KeypointSceneEstimator.load(tmp_path, device="cpu")

    assert "astro_realcell_detector.json" in str(exc.value)
    assert "astro_realcell_detector.safetensors" in str(exc.value)


def test_incomplete_view_cannot_lock_the_episode_in_sim_mode(monkeypatch) -> None:
    est = KeypointSceneEstimator(torch.nn.Identity(), torch.device("cpu"))
    monkeypatch.setenv("RC_PERCEPTION_REAL", "auto")
    monkeypatch.setattr(est, "_infer", lambda images: ([None] * len(images), [None] * len(images)))
    monkeypatch.setattr(est, "_decode", lambda *_: ([], []))
    calls = []

    def real_probs(images):
        calls.append(tuple(images))
        return {name: float(image[0, 0, 0] == 255) for name, image in images.items()}

    monkeypatch.setattr(est, "real_probs", real_probs)
    real = np.full((1, 1, 3), 255, np.uint8)
    sim = np.zeros((1, 1, 3), np.uint8)

    assert not est.estimate({"right": real, "wrist": sim}, HOME_Q, episode_id="real").real_mode
    assert not est.estimate({"left": sim, "right": sim}, HOME_Q, episode_id="real", solve_cams=False).real_mode
    assert est.estimate({"left": real, "right": real}, HOME_Q, episode_id="real").real_mode
    assert est.estimate({"left": sim, "right": sim}, HOME_Q, episode_id="real", solve_cams=False).real_mode
    assert not est.estimate({"left": sim, "right": sim}, HOME_Q, episode_id="sim").real_mode
    assert calls == [("right", "wrist"), ("left", "right"), ("left", "right")]
