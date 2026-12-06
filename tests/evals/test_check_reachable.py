"""Tests for evals/tools/check_reachable.py (reach inside the UR12e safety box, J1/J3 limits)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "evals" / "tools"))
import check_reachable as cr

sys.path.pop(0)


def test_flag_reason_thresholds() -> None:
    assert cr.flag_reason(True, 0.10, 30.0) == ""
    assert cr.flag_reason(False, 0.10, 30.0) == "no IK in limits"
    assert cr.flag_reason(True, 0.019, 30.0).startswith("box")
    assert cr.flag_reason(True, -0.01, 30.0).startswith("box")
    assert cr.flag_reason(True, 0.10, 1.5).startswith("joint")


def test_grasp_width_uses_the_widest_dimension() -> None:
    nut = SimpleNamespace(shape="nut", across_flats=0.036, outer_diameter=0.0)
    washer = SimpleNamespace(shape="washer", across_flats=0.0, outer_diameter=0.060)
    assert cr.grasp_width(nut) == pytest.approx(0.0416, abs=1e-4)  # across corners
    assert cr.grasp_width(washer) == pytest.approx(0.060)


@pytest.mark.skipif(
    not (cr.DEFAULT_PACK / "engine" / "rc_engine" / "packs.py").is_file(),
    reason="Contestant pack not present at RC_PACK",
)
def test_self_check_probes_agree_with_the_engine() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "evals" / "tools" / "check_reachable.py"), "--self-check"],
        cwd=str(REPO_ROOT),
        env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0 and "No module named" in proc.stderr:
        pytest.skip("pytest env lacks the engine's deps (mujoco/numpy); run the script via uv")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELF-CHECK OK" in proc.stdout
