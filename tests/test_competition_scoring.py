import math

from brain.types import compute_competition_score


def test_official_scoring_formula_calibration() -> None:
    """Verify exact official competition formula calibration points and unfinished cap."""
    assert math.isclose(compute_competition_score(True, 1.0, 60.0), 75.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 30.0), 85.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 15.0), 95.0, abs_tol=1e-6)
    assert math.isclose(compute_competition_score(True, 1.0, 7.5), 105.0, abs_tol=1e-6)
    assert compute_competition_score(False, 0.9, 60.0, partial_progress=0.5) < 15.0
    assert compute_competition_score(False, 1.0, 60.0, partial_progress=1.0) < 15.0
    assert compute_competition_score(True, 1.0, 61.0, partial_progress=0.8) < 15.0
