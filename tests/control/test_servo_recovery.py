import numpy as np
import pytest

from brain.control.servo_recovery import certify_relative_degree_two_recovery


def _certificate():
    return certify_relative_degree_two_recovery(
        -4.3,
        stiffness_box=(900.0, 1400.0),
        damping_box=(35.0, 80.0),
        mass_box=(0.8, 3.0),
        acceleration_authority=6.0,
        rate_cap=0.7,
        delay_ticks=2,
        horizon_ticks=4000,
    )


def test_h_minus_43_recovers_monotonically_under_worst_vertex_with_queue():
    certificate = _certificate()
    assert certificate.recovered
    assert certificate.monotone
    assert certificate.h[0] == pytest.approx(-4.3)
    assert certificate.h[-1] >= 0
    assert certificate.clearance_tick > certificate.delay_ticks
    assert certificate.queue.shape[1] == 2
    # The braking-derived class-K rate is sqrt(a depth), rate-capped here.
    assert certificate.class_k_rate == pytest.approx(0.7)
    # At rest with old zero targets still queued, the first physical margin
    # derivatives are exactly zero. A first-order-decrease mutant cannot
    # represent this accepted certificate.
    assert np.allclose(np.diff(certificate.h[:3]), 0.0)
    # Once actuation arrives, displacement becomes strictly positive.
    assert np.diff(certificate.h[2:]).max() > 0


def test_negative_initial_margin_is_required_so_plain_h_nonnegative_mutant_dies():
    certificate = _certificate()
    assert certificate.h[0] < 0
    assert np.any(certificate.h < 0)
    with pytest.raises(ValueError, match="negative initial margin"):
        certify_relative_degree_two_recovery(
            0.0,
            stiffness_box=(900.0, 1400.0), damping_box=(35.0, 80.0), mass_box=(0.8, 3.0),
            acceleration_authority=6.0, rate_cap=0.7, delay_ticks=2, horizon_ticks=4000,
        )


def test_class_k_rate_uses_braking_authority_when_depth_is_small():
    certificate = certify_relative_degree_two_recovery(
        -0.01,
        stiffness_box=(900.0, 1400.0), damping_box=(35.0, 80.0), mass_box=(0.8, 3.0),
        acceleration_authority=6.0, rate_cap=0.7, delay_ticks=2, horizon_ticks=4000,
    )
    assert certificate.class_k_rate == pytest.approx(np.sqrt(0.06))
    assert certificate.recovered
