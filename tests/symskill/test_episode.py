import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill.episode import (  # noqa: E402
    Episode,
    ObjectTrack,
    iter_episodes,
    load_episode,
    save_episode,
    write_tracks,
)


def _episode(eid="ep0", n=10):
    rng = np.random.default_rng(0)
    return Episode(
        episode_id=eid,
        source="sim:test",
        task_id="bolt_and_nut_to_fixture",
        fps=20.0,
        q=rng.normal(size=(n, 6)),
        qdot=rng.normal(size=(n, 6)),
        gripper_cmd=np.linspace(0, 1, n),
        gripper_open=np.linspace(1, 0, n),
        objects={},
        contacts=None,
        meta={"seed": 3, "outcome": {"verified": True, "checker": "test"}},
    )


def _track(n=10):
    rng = np.random.default_rng(1)
    return ObjectTrack(
        mesh_id="bolt_m16x50",
        pos=rng.normal(size=(n, 3)),
        quat_xyzw=np.tile(np.array([0.0, 0, 0, 1]), (n, 1)),
        cov=np.zeros((n, 6, 6)),
        valid=np.ones(n, dtype=bool),
    )


def test_round_trip(tmp_path):
    ep = _episode()
    save_episode(ep, tmp_path)
    back = load_episode(tmp_path / "ep0.npz")
    assert back.episode_id == "ep0"
    assert back.source == "sim:test"
    assert back.fps == 20.0
    np.testing.assert_allclose(back.q, ep.q)
    np.testing.assert_allclose(back.gripper_open, ep.gripper_open)
    assert back.meta["outcome"]["verified"] is True
    assert back.objects == {}
    assert back.contacts is None


def test_round_trip_with_tracks(tmp_path):
    ep = _episode()
    ep = Episode(**{**ep.__dict__, "objects": {"bolt": _track()}})
    save_episode(ep, tmp_path)
    assert (tmp_path / "ep0.tracks.npz").is_file()
    back = load_episode(tmp_path / "ep0.npz")
    assert set(back.objects) == {"bolt"}
    tr = back.objects["bolt"]
    assert tr.mesh_id == "bolt_m16x50"
    np.testing.assert_allclose(tr.pos, ep.objects["bolt"].pos)
    assert tr.valid.all()


def test_write_tracks_separately(tmp_path):
    ep = _episode()
    save_episode(ep, tmp_path)
    write_tracks(tmp_path, "ep0", {"nut": _track()})
    back = load_episode(tmp_path / "ep0.npz")
    assert set(back.objects) == {"nut"}
    assert back.objects["nut"].mesh_id == "bolt_m16x50"


def test_iter_episodes(tmp_path):
    save_episode(_episode("a"), tmp_path)
    save_episode(_episode("b"), tmp_path)
    write_tracks(tmp_path, "a", {"x": _track()})
    ids = sorted(ep.episode_id for ep in iter_episodes(tmp_path))
    assert ids == ["a", "b"]


def test_tcp_property(tmp_path):
    ep = _episode()
    pos, quat = ep.tcp
    assert pos.shape == (10, 3)
    assert quat.shape == (10, 4)
    assert np.isfinite(pos).all()
