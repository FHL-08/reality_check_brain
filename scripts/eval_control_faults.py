"""Rerun focused QP tests with each reviewed safety defect injected in memory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QP_TESTS = "tests/control/test_rate_qp.py"
BOUND_TESTS = "tests/control/test_barrier_certificates.py"
SERVO_TESTS = "tests/control/test_ur_driver.py"
CONTROLLER_TESTS = "tests/control/test_servoj_controller.py"

MUTANTS = {
    "box plane signs": (
        f"{QP_TESTS}::test_real_safety_box_row_blocks_outward_twist",
        "ctl.engine_limits = lambda: replace(original(), box_signs=-original().box_signs)",
    ),
    "viability normal sign": (
        f"{QP_TESTS}::test_learned_viability_normal_sign_and_pair_exemption",
        """import brain.control.hard_barrier as barrier
source = inspect.getsource(barrier.learned_rows).replace("normal = grad * scale", "normal = -grad * scale")
exec(source, barrier.__dict__)
ctl.learned_rows = barrier.learned_rows""",
    ),
    "servo position lead zero": (
        f"{QP_TESTS}::test_joint_feedforward_reserve_binds_inside_protective_stop",
        "ctl.engine_limits = lambda: replace(original(), servo_lead_s=np.zeros(6))",
    ),
    "substep position reserve zero": (
        f"{QP_TESTS}::test_joint_feedforward_reserve_binds_inside_protective_stop",
        """source = dedent(inspect.getsource(ctl.LegacyRateFilter.step)).replace(
    "substep_travel = self.limits.physics_dt * self.rate_cap", "substep_travel = np.zeros(6)"
)
exec(source, ctl.__dict__)
ctl.LegacyRateFilter.step = ctl.step""",
    ),
    "learned curvature zero": (
        f"{BOUND_TESTS}::test_learned_curvature_certificate_against_true_action_box",
        "inject(barrier, 'learned_rows', 'curvature = 0.5 * np.einsum(\"ni,nij->nj\", displacement, jets.hessians) * max_slope', 'curvature = 0.0 * max_slope')",
    ),
    "learned secant radius zero": (
        f"{BOUND_TESTS}::test_secant_radius_certificate_across_the_braking_kink",
        "inject(barrier, 'learned_rows', 'penalty = np.abs(grad) * radius + curvature', 'penalty = curvature')",
    ),
    "chart substeps omitted": (
        f"{BOUND_TESTS}::test_chart_includes_the_physics_substeps",
        "inject(barrier, 'braking_chart', 'fractions = np.arange(1, substeps + 1)[None, :, None] / substeps', 'fractions = np.ones((1, 1, 1))')",
    ),
    "box curvature zero": (
        f"{BOUND_TESTS}::test_box_curvature_certificate_against_true_kinematics",
        "inject(barrier, 'box_rows', 'error = np.abs(grad) * radius + curvature', 'error = np.abs(grad) * radius')",
    ),
    "tanh curvature bound zero": (
        f"{BOUND_TESTS}::test_hidden_tanh_curvature_is_covered",
        "inject(learned, 'MarginEnvelope', 'tanh_second = 2 * extremum * (1 - extremum**2)', 'tanh_second = 0 * extremum')",
    ),
    "witness admission disabled": (
        f"{QP_TESTS}::test_negative_braking_witness_rejected_before_solving",
        "inject(ctl, 'LegacyRateFilter', 'if witness_error > _NUMERIC_TOL:', 'if False:')",
    ),
    "object motion support omitted": (
        f"{QP_TESTS}::test_moving_object_uses_declared_support_in_the_qp",
        """import brain.control.env_viability as environment
inject(
    environment, "_pose_radius", "+ drift * np.linalg.norm(weights[:, :3], axis=1)", "",
)""",
    ),
    "servoJ lookahead damping omitted": (
        f"{SERVO_TESTS}::test_servoj_speedj_and_latched_cell_stop",
        """import brain.control.ur_servo as ur_servo
inject(ur_servo, "ServoJ", "return self.lookahead_s * self.stiffness", "return np.zeros(6)")""",
    ),
    "servoJ handoff entry radius discarded": (
        f"{SERVO_TESTS}::test_prepared_servoj_chart_admits_a_later_encoder_sample",
        """import brain.control.servo_chart as chart
inject(chart, "ServoJChart", "np.zeros(12) if entry_radius is None else np.asarray(entry_radius).copy()", "np.zeros(12)")""",
    ),
    "refresh worker drops the payload": (
        f"{CONTROLLER_TESTS}::test_worker_binds_identified_payload_and_posterior",
        'inject(servoj, "_ChartCompiler", "RigidToolInertia(rigid_payload=nominal)", "RigidToolInertia()")',
    ),
    "handoff radius evaluates only half the interval": (
        f"{CONTROLLER_TESTS}::test_handoff_radius_contains_commands_in_last_half_of_preparation",
        ('inject(chart, "ServoJChart", "powers = matrix_powers(self.transition, ticks)", '
         '"powers = matrix_powers(self.transition, ticks // 2)")'),
    ),
    "refresh request halves the handoff interval": (
        f"{CONTROLLER_TESTS}::test_worker_receives_radius_for_its_entire_deadline",
        'inject(servoj, "VPPController", "landing, ticks, midpoint", "landing, ticks // 2, midpoint")',
    ),
    "joint score band ignores environment": (
        f"{CONTROLLER_TESTS}::test_joint_near_threshold_band_uses_both_margins",
        'inject(learned, "joint_score_band", "min(environment, self_collision)", "self_collision")',
    ),
    "late chart reaches admission": (
        f"{CONTROLLER_TESTS}::test_late_refresh_does_not_reach_admission",
        'inject(servoj, "VPPController", "if late or not self._admit", "if not self._admit")',
    ),
    "dropped tick zeroes predicted plant velocity": (
        f"{CONTROLLER_TESTS}::test_dropped_receiver_tick_preserves_predicted_plant_velocity",
        (r'inject(servoj, "VPPController", "self.chart.advance((reference - self.chart.applied_reference) / dt)", '
         r'"self.chart.advance((reference - self.chart.applied_reference) / dt)\n                if dropped:\n                    self.chart.x[6:] = 0.")'),
    ),
    "QP result bypasses witness ratio test": (
        f"{CONTROLLER_TESTS}::test_qp_residual_failure_returns_certified_hold",
        ('inject(servoj, "VPPController", "alpha = min(1.0, float(np.min(-witness_excess[limiting] / direction[limiting])))", '
         '"alpha = 1.0")'),
    ),
    "phase admission drops nominal payload": (
        f"{CONTROLLER_TESTS}::test_refresh_dispatch_keeps_identified_nominal_payload",
        ("source = dedent(inspect.getsource(servoj.VPPController))\n"
         "assert source.count(\"submit(_bind_worker, scene, nominal)\") == 2\n"
         "exec(source.replace(\"submit(_bind_worker, scene, nominal)\", \"submit(_bind_worker, scene, None)\"), servoj.__dict__)"),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    names = sorted({test for test, _ in MUTANTS.values()})
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *names],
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
import scripts.eval_control_legacy as ctl
import brain.control.hard_barrier as barrier
import brain.control.learned_envelope as learned
import brain.control.servo_chart as chart
import brain.control.vpp_controller as servoj

def inject(module, name, before, after):
    source = dedent(inspect.getsource(getattr(module, name)))
    assert source.count(before) == 1
    exec(source.replace(before, after), module.__dict__)
    if module is barrier:
        setattr(ctl, name, getattr(module, name))

original = ctl.engine_limits
{mutate}
raise SystemExit(pytest.main(["-q", "{test}"]))
"""
        result = subprocess.run(
            [sys.executable, "-c", injected], cwd=ROOT, capture_output=True, text=True, check=False
        )
        if result.returncode != 1 or test not in result.stdout:
            raise RuntimeError(f"mutant {description} did not fail its test:\n{result.stdout}{result.stderr}")
        print(f"caught: {description} ({test})")


if __name__ == "__main__":
    main()
