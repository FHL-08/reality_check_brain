"""Authoritative rotational-symmetry metadata for certified tabletop parts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SymmetryType = Literal["C1", "C2", "C6", "SO2"]


@dataclass(frozen=True)
class PartSymmetry:
    """Collision-geometry rotational symmetry about the part-local Z axis."""

    kind: SymmetryType
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)


def part_symmetry(catalogue_id: str) -> PartSymmetry:
    """Return the exact symmetry used by the safety certificate.

    Washer collision geometry is axisymmetric. Hex nuts keep the discrete
    local-yaw component. Bolts are conservatively C1 here: their threaded and
    head geometry is not represented as a continuous collision symmetry.
    """
    if catalogue_id == "washer" or catalogue_id.startswith("washer_"):
        return PartSymmetry("SO2")
    if catalogue_id == "nut" or catalogue_id.startswith("nut_"):
        return PartSymmetry("C6")
    return PartSymmetry("C1")
