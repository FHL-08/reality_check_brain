"""Narrow teacher tests: grasp synthesis geometry + one fast end-to-end job."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill import teacher as T  # noqa: E402


def test_antipodal_pairs_cylinder():
    """Antipodal pairs on a cylinder side surface: opposing points, width = diameter."""
    import math

    import trimesh

    cyl = trimesh.creation.cylinder(radius=0.02, height=0.05, sections=32)
    pts, face_idx = trimesh.sample.sample_surface(cyl, 2000, seed=0)
    normals = cyl.face_normals[face_idx]
    pairs = T.antipodal_pairs(pts, normals, 0.005, 0.10, math.cos(math.atan(1.0) * 0.8))
    assert pairs, "no antipodal pairs on a cylinder"
    widths = np.array([p[2] for p in pairs])
    side = widths[np.abs(widths - 0.04) < 0.01]
    assert len(side) > 0, f"no diameter-width pairs: {sorted(set(np.round(widths, 3)))}"
    # closing axes of diameter pairs lie in the cylinder's radial plane (perpendicular to z)
    for centre, axis, w in pairs:
        if abs(w - 0.04) < 0.01:
            assert abs(axis[2]) < 0.5


def test_teacher_end_to_end_nut_pocket():
    """tier_s5 sk_b_nut_m24_pocket seed 0: verified episode, no protective stop,
    per-step |dq| <= 0.05, tracks match sim state."""
    spec = sorted(
        (Path(__file__).resolve().parents[2] / "out/unified_evals/assets/predicted/packs/tier_s5").glob(
            "sk_b_nut_m24_pocket.json"
        )
    )[0]
    env, ep, meta = T.generate_episode(spec, 0, profile="public")
    out = meta["outcome"]
    assert out["protective_stop"] is None, f"protective stop: {out['protective_stop']}"
    assert out["verified"], f"not verified: {out['failure_reason']}"
    dq = np.abs(np.diff(ep["q"], axis=0)).max()
    assert dq <= 0.05 + 1e-9, f"joint step {dq} over clamp"
    tracks = meta["_tracks"]
    assert tracks, "no tracks recorded"
    name = env.task.goals[0].part
    trk = tracks[name]
    T_len = ep["T"]
    assert trk.pos.shape == (T_len, 3)
    # final frame track vs live sim state (base frame)
    pos, xmat = env.part_pose(name)
    np.testing.assert_allclose(trk.pos[-1], pos - np.array([0, 0, T.BASE_Z]), atol=1e-9)
