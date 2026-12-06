"""Typed contracts exchanged at the RGB scene measurement boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from brain.types import PoseSE3


@dataclass
class Exposure:
    """One rectified 640x360 image. K and every pixel derived from it use OpenCV coordinates:
    pixel centres at integers, as in a rectified ROS camera_info."""

    view: str
    rgb: np.ndarray
    K: np.ndarray
    q: np.ndarray
    opening: float
    timestamp: float

    def __post_init__(self):
        if self.view not in ("left", "right", "wrist") or not np.isfinite(self.timestamp):
            raise ValueError("unknown camera or invalid exposure time")
        if (
            self.rgb.shape != (360, 640, 3)
            or self.rgb.dtype != np.uint8
            or np.shape(self.K) != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], [0, 0, 1])
        ):
            raise ValueError("expected a rectified 640x360 RGB exposure with valid intrinsics")
        if np.shape(self.q) != (6,) or not np.isfinite(self.q).all():
            raise ValueError("expected finite (6,) measured arm joints")
        if (
            self.opening is None
            or np.ndim(self.opening) != 0
            or not np.isfinite(self.opening)
            or not 0 <= self.opening <= 1
        ):
            raise ValueError("expected scalar normalized measured gripper opening in [0, 1]")


@dataclass(frozen=True)
class Symmetry:
    group: Literal["C1", "C6", "D6", "O(2)"]
    axis: tuple[int, int, int] | None = None

    def to_dict(self):
        out = {"group": self.group}
        if self.axis is not None:
            out["axis"] = list(self.axis)
        return out


@dataclass(frozen=True)
class SceneObject:
    id: str
    type_id: str
    pose: PoseSE3
    pose_covariance: np.ndarray
    class_distribution: dict[str, float]
    symmetry_modes: Symmetry
    existence_probability: float
    pose_modes: tuple[dict, ...] = ()
    axis_sets: dict = field(default_factory=dict)

    def __post_init__(self):
        if not np.isfinite(self.existence_probability) or not 0 <= self.existence_probability <= 1:
            raise ValueError("object existence probability must be finite and inside [0, 1]")


@dataclass(frozen=True)
class TablePlane:
    normal: np.ndarray
    offset: float
    covariance: np.ndarray


@dataclass(frozen=True)
class HeldPart:
    """Hand-supported alternative of scene object `object_id`, in the gripper frame at reference time."""

    object_id: str
    T_hand_object: np.ndarray
    pose_covariance: np.ndarray
    probability: float
    pose_modes: tuple[dict, ...] = ()

    def __post_init__(self):
        if not np.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("held-part probability must be finite and inside [0, 1]")


def _serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


@dataclass(frozen=True)
class ViabilityScene:
    """Track B scene estimate at reference_time, the newest exposure.

    One joint posterior: each object's existence_probability is P(on the table or in the hand), its
    pose_modes carry support "table" or "hand", held_parts give P(in the hand) per object, and
    empty_hand_probability + sum(held probabilities) = 1. Without a wrist exposure there is no hand
    evidence and empty_hand_probability is None. calibration_covariance is the shared 15-D side-camera
    and plane covariance; each mode's shared_jacobian maps it into that mode's pose tangent.
    """

    objects: tuple[SceneObject, ...]
    table: TablePlane
    timestamps: dict[str, float]
    unobserved_region: dict
    gripper_aperture_m: float | None
    held_parts: tuple[HeldPart, ...]
    empty_hand_probability: float | None
    calibration_covariance: np.ndarray
    cross_covariance: dict[tuple[str, str], np.ndarray]
    world_frame: Literal["survey_world_z_up_nominal_table"] = "survey_world_z_up_nominal_table"

    @property
    def reference_time(self):
        return max(self.timestamps.values()) if self.timestamps else None

    def to_dict(self):
        return {
            "objects": [
                {
                    "id": o.id,
                    "type_id": o.type_id,
                    "T_world_object": o.pose.to_matrix().tolist(),
                    "pose_covariance": o.pose_covariance.tolist(),
                    "class_distribution": o.class_distribution,
                    "symmetry_modes": o.symmetry_modes.to_dict(),
                    "existence_probability": o.existence_probability,
                    "pose_modes": _serializable(list(o.pose_modes)),
                    "axis_sets": _serializable(o.axis_sets),
                }
                for o in self.objects
            ],
            "table": {
                "normal": self.table.normal.tolist(),
                "offset": self.table.offset,
                "covariance": self.table.covariance.tolist(),
            },
            "timestamps": dict(self.timestamps),
            "reference_time": self.reference_time,
            "unobserved_region": _serializable(self.unobserved_region),
            "gripper_aperture_m": self.gripper_aperture_m,
            "held_parts": [
                {
                    "object_id": h.object_id,
                    "T_hand_object": h.T_hand_object.tolist(),
                    "pose_covariance": h.pose_covariance.tolist(),
                    "probability": h.probability,
                    "pose_modes": _serializable(list(h.pose_modes)),
                }
                for h in self.held_parts
            ],
            "empty_hand_probability": self.empty_hand_probability,
            "calibration_covariance": self.calibration_covariance.tolist(),
            "cross_covariance": [
                {"a": a, "b": b, "covariance": covariance.tolist()}
                for (a, b), covariance in self.cross_covariance.items()
            ],
            "world_frame": self.world_frame,
        }
