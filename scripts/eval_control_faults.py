"""Rerun focused QP tests with each reviewed safety defect injected in memory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = "tests/control/test_rate_qp.py"

MUTANTS = {
    "box plane signs": (
        "test_real_safety_box_row_blocks_outward_twist",
        "ctl.engine_limits = lambda: replace(original(), box_signs=-original().box_signs)",
    ),
    "viability normal sign": (
        "test_learned_viability_normal_sign_and_pair_exemption",
        """import brain.control.hard_barrier as barrier
source = inspect.getsource(barrier.learned_rows).replace("normal = grad * scale", "normal = -grad * scale")
exec(source, barrier.__dict__)
ctl.learned_rows = barrier.learned_rows""",
    ),
    "servo position lead zero": (
        "test_joint_feedforward_reserve_binds_inside_protective_stop",
        "ctl.engine_limits = lambda: replace(original(), servo_lead_s=np.zeros(6))",
    ),
    "substep position reserve zero": (
        "test_joint_feedforward_reserve_binds_inside_protective_stop",
        """source = dedent(inspect.getsource(ctl.VPPController.step)).replace(
    "substep_travel = self.limits.physics_dt * self.rate_cap", "substep_travel = np.zeros(6)"
)
exec(source, ctl.__dict__)
ctl.VPPController.step = ctl.step""",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    names = sorted({test for test, _ in MUTANTS.values()})
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *(f"{TEST_FILE}::{name}" for name in names)],
        cwd=ROOT,
        check=True,
    )
    for description, (test, mutate) in MUTANTS.items():
        injected = f"""
from dataclasses import replace
from textwrap import dedent
import inspect
import numpy as np
import pytest
import brain.control.vpp_controller as ctl
original = ctl.engine_limits
{mutate}
raise SystemExit(pytest.main(["-q", "{TEST_FILE}::{test}"]))
"""
        result = subprocess.run(
            [sys.executable, "-c", injected], cwd=ROOT, capture_output=True, text=True, check=False
        )
        if result.returncode != 1 or f"::{test}" not in result.stdout:
            raise RuntimeError(f"mutant {description} did not fail its test:\n{result.stdout}{result.stderr}")
        print(f"caught: {description} ({test})")


if __name__ == "__main__":
    main()
