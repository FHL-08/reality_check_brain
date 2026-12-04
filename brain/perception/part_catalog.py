"""Canonical fastener catalogue order for the perception detector heads.

The ConvNeXt checkpoint channel order is fixed data. Every detector consumer uses this one
catalogue so instance discovery spans every trained class, never a task inventory subset.
"""

PART_CLASSES = (
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m12",
    "nut_m16",
    "nut_m20",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m12",
    "washer_m16",
    "washer_m20",
    "washer_m33",
)


def part_kind(part_class: str) -> str:
    if part_class.startswith("bolt"):
        return "bolt"
    if part_class.startswith("washer"):
        return "washer"
    if part_class.startswith("nut"):
        return "nut"
    raise ValueError(f"unknown catalogue part class {part_class!r}")
