import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill import cell  # noqa: E402


def test_engine_build_enforced():
    assert cell.engine_build().startswith("a4979fc")
    assert cell.pack_dir().is_dir()


def test_allowed_specs_exclude_red_team_names():
    root = cell.task_packs_dir()
    specs = cell.allowed_task_specs()
    assert specs, "no specs found"
    for p in specs:
        assert not p.name.startswith(("rt_", "hx_", "x_")), p
        for part in p.parts:
            assert not part.startswith(("tier_rt", "tier_xh")), p


def test_rejected_names_raise(tmp_path):
    root = cell.task_packs_dir()
    bad_dir = root / "tier_rt1"
    # do not create anything in the real tree; test the pure predicate instead
    from brain.symskill.cell import _spec_allowed

    assert not _spec_allowed(root / "tier_rt1" / "rt_01.json", root)
    assert not _spec_allowed(root / "tier_a1" / "x_three_nuts.json", root)
    assert not _spec_allowed(root / "tier_b2" / "hx_test.json", root)
    assert not _spec_allowed(root / "tier_xh0" / "anything.json", root)
    assert _spec_allowed(root / "tier_a1" / "bolt_pick.json", root)


def test_check_task_spec_allowed_raises():
    with pytest.raises(ValueError):
        cell.check_task_spec_allowed(Path("/tmp/red_team_evals/rt_01.json"))
