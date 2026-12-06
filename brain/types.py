"""Shared data contracts for the Reality Check Brain autonomous manipulation stack.

Coordinate & kinematic conventions (matching `sim/config.py` and `sim/dashboard/local_studio.py`):
- World frame: Right-handed, Z-up, meters. Origin (0, 0, 0) at center of green felt mat top plane
  (top surface of plywood workbench = Z 0.0, top surface of green felt mat = Z +0.0025 m).
- Robot base: UR12e pedestal mounted at (-0.58, 0.0, 0.0) with identity world orientation.
- Quaternions: Always `quat_xyzw` = [x, y, z, w] unit quaternion (matching PyBullet & SciPy).
  Use `PoseSE3.from_quat_wxyz(...)` / `pose.quat_wxyz` when interfacing with `wxyz` sources.
- Arm joints: 6-DoF UR12e order:
    `["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]`
- Gripper: Normalized aperture `gripper_norm` in [0.0, 1.0]:
    `0.0` = fully open (140 mm, `finger_joint = 0.0 rad`),
    `1.0` = fully closed (`finger_joint = 0.695 rad`).
- End-effector frame (`ee_pose`): Gripper TCP (pinch midpoint between 2F-140 finger pads,
  aligned with `tool0` orientation where +Z points forward/down through the fingers; ~0.245 m
  along `tool0` +Z when open, ~0.235 m when closed). Modules computing `tool0` FK should apply
  `TCP_OFFSET_IN_TOOL0` (or read midpoint of `left_inner_finger_pad` & `right_inner_finger_pad`)
  when converting between `tool0` and `ee_pose`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

SymmetryType = Literal["C1", "C2", "C6", "SO2"]
VALID_SYMMETRIES: tuple[str, ...] = ("C1", "C2", "C6", "SO2")
SlotKind = Literal["tray", "hole", "hex_pocket"]
SizeClass = Literal["m6", "m8", "m10", "any"]

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

ROBOTIQ_2F140_MIMIC: dict[str, float] = {
    "finger_joint": 1.0,
    "right_outer_knuckle_joint": -1.0,
    "left_inner_knuckle_joint": -1.0,
    "right_inner_knuckle_joint": -1.0,
    "left_inner_finger_joint": 1.0,
    "right_inner_finger_joint": 1.0,
}

# Nominal translation of 2F-140 pinch center expressed in `tool0` frame (meters)
# Measured in PyBullet URDF: 0.1995m (open) -> 0.2169m (mid) -> 0.2232m (closed) along tool0 +Z.
TCP_OFFSET_IN_TOOL0: tuple[float, float, float] = (0.0, 0.0, 0.217)

# Default rotational symmetry groups around object local Z axis for scene categories
OBJECT_TYPE_SYMMETRY: dict[str, SymmetryType] = {
    "bolt": "C2",
    "nut": "C6",
    "washer": "SO2",
    "chip": "SO2",
    "card": "C2",
    "deck": "C2",
    "fixture": "C1",
    "aruco": "C1",
}


def _as_vec(x: Sequence[float] | np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"{name} must have length {n}, got shape {arr.shape}")
    return arr


def _normalize_quat_xyzw(q: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = _as_vec(q, 4, "quat_xyzw").copy()
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    arr /= norm
    # Canonical hemisphere (w >= 0) for numerical consistency
    if arr[3] < 0.0:
        arr = -arr
    return arr


def quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to 3x3 rotation matrix."""
    x, y, z, w = _normalize_quat_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"Rotation matrix must be (3, 3), got {R.shape}")
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-15, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-15, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1e-15, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return _normalize_quat_xyzw([x, y, z, w])


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3) returning 3D axis-angle rotation vector."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if np.pi - theta < 1e-5:
        # Near pi: extract unit axis from diagonal of (R + I)/2
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and R[idx, j] < 0.0:
                axis[j] = -axis[j]
        n = float(np.linalg.norm(axis))
        return (theta / max(n, 1e-12)) * axis
    skew = (theta / (2.0 * np.sin(theta))) * (R - R.T)
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' formula."""
    w = _as_vec(omega, 3, "omega")
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


@dataclass
class PoseSE3:
    """Rigid 3D pose in SE(3) represented by position [x,y,z] and unit quaternion [x,y,z,w]."""

    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat_xyzw: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    def __post_init__(self) -> None:
        self.pos = _as_vec(self.pos, 3, "pos").copy()
        self.quat_xyzw = _normalize_quat_xyzw(self.quat_xyzw)

    @classmethod
    def identity(cls) -> PoseSE3:
        return cls(
            pos=np.zeros(3, dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        )

    @classmethod
    def from_pos_rot(cls, pos: Sequence[float] | np.ndarray, rot: np.ndarray) -> PoseSE3:
        return cls(pos=np.asarray(pos, dtype=np.float64), quat_xyzw=rot_to_quat_xyzw(rot))

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> PoseSE3:
        T = np.asarray(T, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"Homogeneous transform must be (4, 4), got {T.shape}")
        return cls.from_pos_rot(T[:3, 3], T[:3, :3])

    @classmethod
    def from_quat_wxyz(
        cls, pos: Sequence[float] | np.ndarray, quat_wxyz: Sequence[float] | np.ndarray
    ) -> PoseSE3:
        qw = _as_vec(quat_wxyz, 4, "quat_wxyz")
        return cls(pos=pos, quat_xyzw=np.array([qw[1], qw[2], qw[3], qw[0]], dtype=np.float64))

    @property
    def quat_wxyz(self) -> np.ndarray:
        x, y, z, w = self.quat_xyzw
        return np.array([w, x, y, z], dtype=np.float64)

    def rot_matrix(self) -> np.ndarray:
        return quat_xyzw_to_rot(self.quat_xyzw)

    def to_matrix(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rot_matrix()
        T[:3, 3] = self.pos
        return T

    def inverse(self) -> PoseSE3:
        R_inv = self.rot_matrix().T
        return PoseSE3.from_pos_rot(-(R_inv @ self.pos), R_inv)

    def compose(self, other: PoseSE3) -> PoseSE3:
        R1 = self.rot_matrix()
        R2 = other.rot_matrix()
        return PoseSE3.from_pos_rot(self.pos + R1 @ other.pos, R1 @ R2)

    def __matmul__(self, other: PoseSE3) -> PoseSE3:
        return self.compose(other)

    def relative_to(self, ref: PoseSE3) -> PoseSE3:
        """Return `self` expressed in `ref`'s coordinate frame: T_ref_self = T_world_ref^{-1} @ T_world_self."""
        return ref.inverse().compose(self)

    def transform_point(self, pts: np.ndarray) -> np.ndarray:
        """Transform a 3D point (3,) or batch of points (N, 3) from local frame to world frame."""
        arr = np.asarray(pts, dtype=np.float64)
        R = self.rot_matrix()
        if arr.ndim == 1:
            return R @ arr + self.pos
        return arr @ R.T + self.pos[None, :]

    def so3_error_to(self, target: PoseSE3) -> np.ndarray:
        """3D world-frame rotation vector rotating `self` orientation to `target` orientation."""
        R_err = target.rot_matrix() @ self.rot_matrix().T
        return log_so3(R_err)

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "pos": [round(float(v), 6) for v in self.pos],
            "quat_xyzw": [round(float(v), 6) for v in self.quat_xyzw],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PoseSE3:
        return cls(pos=d["pos"], quat_xyzw=d["quat_xyzw"])


@dataclass
class DetectedObject:
    """Perceived or tracked rigid object in the tabletop workspace."""

    id: str
    name: str
    obj_type: str
    material: str
    color: str
    pose: PoseSE3
    bbox_extents: np.ndarray  # full box dimensions [lx, ly, lz] in meters (object frame)
    symmetry: SymmetryType = "C1"
    confidence: float = 1.0
    source_cams: list[str] = field(default_factory=list)
    # Optional metadata with safe defaults
    linear_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bbox_2d_px: tuple[int, int, int, int] | None = None
    mesh_name: str | None = None

    def __post_init__(self) -> None:
        self.bbox_extents = _as_vec(self.bbox_extents, 3, "bbox_extents").copy()
        self.linear_vel = _as_vec(self.linear_vel, 3, "linear_vel").copy()
        if self.symmetry not in VALID_SYMMETRIES:
            raise ValueError(f"symmetry must be one of {VALID_SYMMETRIES}, got {self.symmetry!r}")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        self.source_cams = list(self.source_cams)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "obj_type": self.obj_type,
            "material": self.material,
            "color": self.color,
            "pose": self.pose.to_dict(),
            "bbox_extents": [round(float(v), 5) for v in self.bbox_extents],
            "symmetry": self.symmetry,
            "confidence": round(float(self.confidence), 4),
            "source_cams": list(self.source_cams),
            "linear_vel": [round(float(v), 5) for v in self.linear_vel],
            "bbox_2d_px": list(self.bbox_2d_px) if self.bbox_2d_px is not None else None,
            "mesh_name": self.mesh_name,
        }


@dataclass
class Obstacle3D:
    """3D bounding ellipsoid obstacle passed to VPP-VC/VPP-TC external collision avoidance."""

    name: str
    center: np.ndarray
    radii: np.ndarray
    quat_xyzw: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    excluded: bool = False

    def __post_init__(self) -> None:
        self.center = _as_vec(self.center, 3, "center").copy()
        self.radii = np.maximum(_as_vec(self.radii, 3, "radii").copy(), 1e-4)
        self.quat_xyzw = _normalize_quat_xyzw(self.quat_xyzw)
        self.velocity = _as_vec(self.velocity, 3, "velocity").copy()
        self.excluded = bool(self.excluded)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center": [round(float(v), 5) for v in self.center],
            "radii": [round(float(v), 5) for v in self.radii],
            "quat_xyzw": [round(float(v), 5) for v in self.quat_xyzw],
            "velocity": [round(float(v), 5) for v in self.velocity],
            "excluded": self.excluded,
        }


# Competition Fastener Fixture overall dimensions [lx, ly, lz] in meters (OBJ base at Z=0, CoM at Z=0.009)
FIXTURE_EXTENTS: tuple[float, float, float] = (0.180, 0.110, 0.018)


@dataclass(frozen=True)
class FixtureSlot:
    """Exact CAD specification of one sorting/seating slot on `fixture_plate`.

    `local_pos` is expressed in the fixture CoM frame (`DetectedObject.pose` frame where bottom = -0.009 m
    and top deck = +0.009 m). `local_pos[2]` is the slot's seating floor plane (`+0.009 - depth_m`).
    """

    name: str
    kind: SlotKind  # "tray" | "hole" | "hex_pocket"
    size_class: SizeClass  # "m6" | "m8" | "m10" | "any"
    local_pos: tuple[float, float, float]
    local_yaw: float
    radius_m: float
    depth_m: float
    extents_xy: tuple[float, float] | None = None

    def world_pose(self, fixture_pose: PoseSE3) -> PoseSE3:
        """World-frame SE(3) pose of the slot seating floor with slot yaw aligned."""
        c = math.cos(0.5 * self.local_yaw)
        s = math.sin(0.5 * self.local_yaw)
        local_se3 = PoseSE3(
            pos=np.asarray(self.local_pos, dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, s, c], dtype=np.float64),
        )
        return fixture_pose.compose(local_se3)

    def world_top_pose(self, fixture_pose: PoseSE3) -> PoseSE3:
        """World-frame SE(3) entry pose at the fixture top deck (`local_z = +0.009 m`)."""
        c = math.cos(0.5 * self.local_yaw)
        s = math.sin(0.5 * self.local_yaw)
        top_pos = np.array([self.local_pos[0], self.local_pos[1], FIXTURE_EXTENTS[2] * 0.5], dtype=np.float64)
        local_se3 = PoseSE3(pos=top_pos, quat_xyzw=np.array([0.0, 0.0, s, c], dtype=np.float64))
        return fixture_pose.compose(local_se3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "size_class": self.size_class,
            "local_pos": [round(float(v), 5) for v in self.local_pos],
            "local_yaw": round(float(self.local_yaw), 5),
            "radius_m": round(float(self.radius_m), 5),
            "depth_m": round(float(self.depth_m), 5),
            "extents_xy": [round(float(v), 5) for v in self.extents_xy]
            if self.extents_xy is not None
            else None,
        }


# Canonical CAD slot registry matching `sim/assets/fasteners.py::make_fixture_plate()`
FIXTURE_SLOTS: dict[str, FixtureSlot] = {
    "tray": FixtureSlot(
        name="tray",
        kind="tray",
        size_class="any",
        local_pos=(-0.0480, 0.0000, -0.0010),
        local_yaw=0.0,
        radius_m=0.0360,
        depth_m=0.0100,
        extents_xy=(0.0720, 0.0860),
    ),
    "hole_m6": FixtureSlot(
        name="hole_m6",
        kind="hole",
        size_class="m6",
        local_pos=(0.0170, 0.0275, -0.0030),
        local_yaw=0.0,
        radius_m=0.0040,
        depth_m=0.0120,
    ),
    "hole_m8": FixtureSlot(
        name="hole_m8",
        kind="hole",
        size_class="m8",
        local_pos=(0.0460, 0.0275, -0.0030),
        local_yaw=0.0,
        radius_m=0.0050,
        depth_m=0.0120,
    ),
    "hole_m10": FixtureSlot(
        name="hole_m10",
        kind="hole",
        size_class="m10",
        local_pos=(0.0750, 0.0275, -0.0030),
        local_yaw=0.0,
        radius_m=0.0060,
        depth_m=0.0120,
    ),
    "hex_m6": FixtureSlot(
        name="hex_m6",
        kind="hex_pocket",
        size_class="m6",
        local_pos=(0.0170, -0.0275, 0.0030),
        local_yaw=0.0,
        radius_m=0.0066,
        depth_m=0.0060,
    ),
    "hex_m8": FixtureSlot(
        name="hex_m8",
        kind="hex_pocket",
        size_class="m8",
        local_pos=(0.0460, -0.0275, 0.0020),
        local_yaw=0.0,
        radius_m=0.0084,
        depth_m=0.0070,
    ),
    "hex_m10": FixtureSlot(
        name="hex_m10",
        kind="hex_pocket",
        size_class="m10",
        local_pos=(0.0750, -0.0275, 0.0010),
        local_yaw=0.0,
        radius_m=0.0108,
        depth_m=0.0080,
    ),
}

FIXTURE_SLOT_NAMES: tuple[str, ...] = tuple(FIXTURE_SLOTS.keys())


def compute_competition_score(
    finished: bool,
    precision: float,
    elapsed_s: float,
    partial_progress: float = 0.0,
    time_cap_s: float = 60.0,
) -> float:
    """Official competition scoring formula per repetition (60 s cap):
    - Finished (t <= 60 s): `70 + precision * (5 + 10 * log2(60 / t))`
    - Not finished:         `< 15` (`14.9 * partial_progress`)
    """
    if finished and elapsed_s <= time_cap_s:
        prec = float(np.clip(precision, 0.0, 1.0))
        t_eff = max(float(elapsed_s), 0.25)
        return float(70.0 + prec * (5.0 + 10.0 * math.log2(time_cap_s / t_eff)))
    return float(min(14.9, 14.9 * float(np.clip(partial_progress, 0.0, 1.0))))


@dataclass
class SceneBelief:
    """Fused multi-camera world state consumed by SymSkill, VLM grounder, and VPP safety."""

    timestamp: float
    objects: list[DetectedObject]
    obstacles: list[Obstacle3D]
    ee_pose: PoseSE3
    gripper_norm: float
    source_mode: str = "multicam"  # "multicam" | "sim_debug"
    apriltags_used: bool = False
    slot_poses: dict[str, PoseSE3] = field(default_factory=dict)  # world poses of FIXTURE_SLOTS

    def __post_init__(self) -> None:
        self.timestamp = float(self.timestamp)
        self.gripper_norm = float(np.clip(self.gripper_norm, 0.0, 1.0))
        # Auto-populate world slot poses whenever fixture_plate is present and slot_poses not explicitly given
        if not self.slot_poses:
            fix = self.get_object("fixture_plate")
            if fix is None:
                for obj in self.objects:
                    if obj.obj_type == "fixture":
                        fix = obj
                        break
            if fix is not None:
                self.slot_poses = {sname: slot.world_pose(fix.pose) for sname, slot in FIXTURE_SLOTS.items()}

    def get_object(self, obj_id: str) -> DetectedObject | None:
        for obj in self.objects:
            if obj.id == obj_id or obj.name == obj_id:
                return obj
        return None

    def get_slot_pose(self, slot_name: str) -> PoseSE3 | None:
        if slot_name in self.slot_poses:
            return self.slot_poses[slot_name]
        slot = FIXTURE_SLOTS.get(slot_name)
        if slot is None:
            return None
        fix = self.get_object("fixture_plate")
        if fix is None:
            for obj in self.objects:
                if obj.obj_type == "fixture":
                    fix = obj
                    break
        return slot.world_pose(fix.pose) if fix is not None else None

    def object_map(self) -> dict[str, DetectedObject]:
        return {obj.id: obj for obj in self.objects}

    def active_obstacles(self) -> list[Obstacle3D]:
        return [obs for obs in self.obstacles if not obs.excluded]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 4),
            "source_mode": self.source_mode,
            "apriltags_used": self.apriltags_used,
            "ee_pose": self.ee_pose.to_dict(),
            "gripper_norm": round(self.gripper_norm, 4),
            "objects": [o.to_dict() for o in self.objects],
            "obstacles": [o.to_dict() for o in self.obstacles],
            "slot_poses": {k: v.to_dict() for k, v in self.slot_poses.items()},
        }


@dataclass
class RobotState:
    """Instantaneous 6-DoF UR12e + 2F-140 kinematic/dynamic state."""

    q: np.ndarray
    q_dot: np.ndarray
    ee_pose: PoseSE3
    gripper_norm: float
    timestamp: float
    tau: np.ndarray | None = None
    servo_reference: np.ndarray | None = None
    gripper_aperture_m: float | None = None
    actuator_q: np.ndarray | None = None
    actuator_q_dot: np.ndarray | None = None
    actuator_reference: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.q = _as_vec(self.q, 6, "q").copy()
        self.q_dot = _as_vec(self.q_dot, 6, "q_dot").copy()
        self.gripper_norm = float(np.clip(self.gripper_norm, 0.0, 1.0))
        self.timestamp = float(self.timestamp)
        if self.tau is not None:
            self.tau = _as_vec(self.tau, 6, "tau").copy()
        if self.servo_reference is not None:
            self.servo_reference = _as_vec(self.servo_reference, 6, "servo_reference").copy()
        for name in ("actuator_q", "actuator_q_dot", "actuator_reference"):
            if getattr(self, name) is not None:
                setattr(self, name, _as_vec(getattr(self, name), 6, name).copy())


@dataclass
class TwistCommand:
    """Desired world-frame end-effector twist + gripper aperture output by an SE(3) DS skill."""

    linear_vel: np.ndarray
    angular_vel: np.ndarray
    gripper_norm: float
    active_skill: str
    ds_attractor: PoseSE3 | None = None
    stiffness_scale: float = 1.0
    # Optional precision-seating hint for VPP spiral-search + compliant vertical insertion
    precision_seating: bool = False
    seating_target_pose: PoseSE3 | None = None

    def __post_init__(self) -> None:
        self.linear_vel = _as_vec(self.linear_vel, 3, "linear_vel").copy()
        self.angular_vel = _as_vec(self.angular_vel, 3, "angular_vel").copy()
        self.gripper_norm = float(np.clip(self.gripper_norm, 0.0, 1.0))
        self.stiffness_scale = float(max(0.05, self.stiffness_scale))
        self.precision_seating = bool(self.precision_seating)


@dataclass
class SafetyStatus:
    """Per-tick telemetry from a viability QP safety filter."""

    qp_ms: float
    min_sca_score: float
    min_eca_dist_m: float
    jnt_active: bool
    sca_active: bool
    eca_active: bool
    safe: bool
    slack: float | None = None
    solver_status: str = "optimal"
    min_env_margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "qp_ms": round(float(self.qp_ms), 3),
            "min_sca_score": round(float(self.min_sca_score), 4),
            "min_eca_dist_m": round(float(self.min_eca_dist_m), 4)
            if math.isfinite(self.min_eca_dist_m)
            else None,
            "jnt_active": bool(self.jnt_active),
            "sca_active": bool(self.sca_active),
            "eca_active": bool(self.eca_active),
            "safe": bool(self.safe),
            "slack": round(float(self.slack), 5) if self.slack is not None else None,
            "min_env_margin": round(float(self.min_env_margin), 4)
            if self.min_env_margin is not None
            else None,
            "solver_status": self.solver_status,
        }


@dataclass
class SymbolicGoal:
    """Grounded symbolic goal produced by the open-source VLM goal grounder.

    Supports both classic tabletop predicates (`OnSurface`, `StackedOn`, `ClearOf`, `Holding`,
    `GripperOpen`, `RelPose`) and competition fixture slot predicates:
    - `SeatedInHole(obj, slot_id)`      (e.g. `hole_m6`, `hole_m8`, `hole_m10`)
    - `SeatedInHexPocket(obj, slot_id)` (e.g. `hex_m6`, `hex_m8`, `hex_m10`)
    - `InTray(obj, slot_id)`            (e.g. `tray`)
    """

    raw_text: str
    target_atoms: list[tuple[str, ...]]
    avoid_objects: list[str] = field(default_factory=list)
    notes: str = ""
    backend_used: str = "unknown"
    latency_ms: float = 0.0
    confidence: float = 1.0
    # Dual-input competition fields (finished-scene picture + slot mapping)
    goal_image_rgb: np.ndarray | None = None
    slot_targets: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.target_atoms = [tuple(str(x) for x in atom) for atom in self.target_atoms]
        self.avoid_objects = [str(x) for x in self.avoid_objects]
        if not self.slot_targets:
            inferred: dict[str, str] = {}
            for atom in self.target_atoms:
                if len(atom) == 3 and atom[0] in ("SeatedInHole", "SeatedInHexPocket", "InTray"):
                    inferred[atom[1]] = atom[2]
            self.slot_targets = inferred

    def format_atoms(self) -> list[str]:
        out: list[str] = []
        for atom in self.target_atoms:
            if not atom:
                continue
            pred, *args = atom
            out.append(f"{pred}({', '.join(args)})" if args else pred)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "target_atoms": [list(a) for a in self.target_atoms],
            "formatted_atoms": self.format_atoms(),
            "avoid_objects": list(self.avoid_objects),
            "slot_targets": dict(self.slot_targets),
            "has_goal_image": self.goal_image_rgb is not None,
            "notes": self.notes,
            "backend_used": self.backend_used,
            "latency_ms": round(float(self.latency_ms), 2),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class PlanStatus:
    """Live planner & execution monitor state streamed to the studio HUD."""

    goal_text: str = ""
    goal_atoms: list[str] = field(default_factory=list)
    plan_steps: list[str] = field(default_factory=list)
    current_step_idx: int = 0
    active_skill: str = "IDLE"
    replan_count: int = 0
    state: str = "IDLE"  # IDLE | GROUNDING | PLANNING | EXECUTING | RECOVERING | SUCCEEDED | FAILED
    plan_ms: float = 0.0
    vlm_backend: str = ""
    message: str = ""
    elapsed_s: float = 0.0
    precision: float = 0.0
    competition_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_text": self.goal_text,
            "goal_atoms": list(self.goal_atoms),
            "plan_steps": list(self.plan_steps),
            "current_step_idx": int(self.current_step_idx),
            "active_skill": self.active_skill,
            "replan_count": int(self.replan_count),
            "state": self.state,
            "plan_ms": round(float(self.plan_ms), 2),
            "vlm_backend": self.vlm_backend,
            "message": self.message,
            "elapsed_s": round(float(self.elapsed_s), 2),
            "precision": round(float(self.precision), 4),
            "competition_score": round(float(self.competition_score), 2),
        }


__all__ = [
    "ARM_JOINT_NAMES",
    "FIXTURE_EXTENTS",
    "FIXTURE_SLOTS",
    "FIXTURE_SLOT_NAMES",
    "OBJECT_TYPE_SYMMETRY",
    "ROBOTIQ_2F140_MIMIC",
    "TCP_OFFSET_IN_TOOL0",
    "VALID_SYMMETRIES",
    "DetectedObject",
    "FixtureSlot",
    "Obstacle3D",
    "PlanStatus",
    "PoseSE3",
    "RobotState",
    "SafetyStatus",
    "SceneBelief",
    "SizeClass",
    "SlotKind",
    "SymbolicGoal",
    "SymmetryType",
    "TwistCommand",
    "compute_competition_score",
    "exp_so3",
    "log_so3",
    "quat_xyzw_to_rot",
    "rot_to_quat_xyzw",
]
