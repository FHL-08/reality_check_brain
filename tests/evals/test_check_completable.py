"""Tests for evals/tools/check_completable.py (goal-pose completability of the variant suite)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "evals" / "tools"))
import check_completable as cc

sys.path.pop(0)


def test_classify_is_strict_about_known_engine_limits() -> None:
    known = {"t_limit": "engine cannot hold this pose"}
    assert cc.classify("t_ok", 4, 4, known) == "PASS"
    assert cc.classify("t_ok", 3, 4, known) == "FAIL"
    assert cc.classify("t_limit", 0, 4, known) == "XFAIL"
    assert cc.classify("t_limit", 3, 4, known) == "XFAIL"
    assert cc.classify("t_limit", 4, 4, known) == "XPASS"  # an unexpected pass must be noticed


@pytest.mark.skipif(
    not (cc.DEFAULT_PACK / "engine" / "rc_engine" / "packs.py").is_file(),
    reason="Contestant pack not present at RC_PACK",
)
def test_one_task_goal_pose_succeeds() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals" / "tools" / "check_completable.py"),
            "--tasks",
            "hv_01_bolt_m16_tray",
            "--seeds",
            "0",
            "--profiles",
            "public",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")},
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0 and "No module named" in proc.stderr:
        pytest.skip("pytest env lacks the engine's deps (mujoco/numpy); run the script via uv")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS  hv_01_bolt_m16_tray" in proc.stdout
