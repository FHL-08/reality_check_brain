"""Teacher: measured pad geometry, antipodal grasp candidates, one engine-verified job."""
from pathlib import Path

import numpy as np
import pytest

from brain.symskill import teacher as T

SPEC = Path(T.cell.task_packs_dir()) / "tier_s1" / "sk_a_bolt_m16_lying.json"


@pytest.fixture(scope="module")
def env():
    e = T.env_from_spec(SPEC)
    e.reset(0, {"profile": "public"})
    yield e
    e.close()


def test_pad_geometry_is_measured_and_monotone(env):
    g = T.measure_gripper(env)
    # non-decreasing (to 10 um of contact compression): the most-closed commands both stop at the
    # pads' mutual contact (~0.073)
    assert np.all(np.diff(g.openings) >= 0)
    assert np.all(np.diff(g.inner) >= -1e-5) and g.inner[-1] > g.inner[0], "pads must open as the opening grows"
    # the 2F-140 linkage sweeps the pads forward while closing (measured, not assumed)
    assert g.z_hi[0] > g.z_hi[-1]
    assert 0.12 < 2 * g.inner.max() < 0.15  # ~140 mm stroke


def test_grasp_candidates_are_antipodal_and_fit_the_stroke(env):
    te = T.Teacher(env)
    name = env.task.goals[0].part
    surf = te.surface(name)
    cands = T.grasp_candidates(surf, T._part_T(env, name), te.grip)
    assert cands
    for g in cands[:50]:
        assert g.width / 2 < te.grip.inner.max()
        assert 0.0 <= g.contact_opening <= g.preshape <= 1.0


def test_one_job_engine_verified_stop_free():
    env, rec, meta = T.generate_episode(SPEC, 0)
    out = meta["outcome"]
    assert out["protective_stop"] is None
    assert out["verified"], out["failure_reason"]
    q = np.asarray(rec.q)
    assert np.abs(np.diff(q, axis=0)).max() <= 0.05 + 1e-9
    tracks = T.tracks_from_recorder(env, rec)
    name = env.task.goals[0].part
    pos, _ = env.part_pose(name)
    np.testing.assert_allclose(tracks[name].pos[-1], np.asarray(pos) - T.W2B, atol=1e-9)
    env.close()
