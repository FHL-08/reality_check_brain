"""Official measured-FK RGB perception boundary."""

from __future__ import annotations

__all__ = ["MultiCamPerception"]


def __getattr__(name):
    if name == "MultiCamPerception":
        from brain.perception.multicam_fusion import MultiCamPerception

        return MultiCamPerception
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
