"""Unit tests for STANDING_ASKED matcher and _order_plan (ported from zeus/v3-five-applied + SymSkill upgrades)."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
from policy.local_vlm import _wants_standing_bolt_goal  # noqa: E402

ASKED = [
    "Put the shorter bolt upright in the tray.",
    "Place the shorter of the two bolts upright in the tray.",
    "Stand the M30 screw head-down in the tray.",
    "Stand the bolt on its head inside the tray.",
    "Stand the bolt on its head in the tray, not in a hole or a hex pocket.",
]
NOT_ASKED = [
    "Put the washer on the bolt that stands upright.",
    "Slide the washer over the standing bolt.",
    "Put the bolt in the tray.",
    "Stand the bolt head-up in its matching hole.",
]


@pytest.mark.parametrize("text", ASKED)
def test_asked(text: str) -> None:
    assert _wants_standing_bolt_goal(text)


@pytest.mark.parametrize("text", NOT_ASKED)
def test_not_asked(text: str) -> None:
    assert not _wants_standing_bolt_goal(text)
