"""CAD geometry and symmetry helpers for RGB-D detections."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from brain.types import (
    OBJECT_TYPE_SYMMETRY,
    PoseSE3,
    SymmetryType,
    log_so3,
)
from sim.config import GENERATED_DIR


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def symmetry_rotations_z(symmetry: SymmetryType, so2_samples: int = 36) -> list[np.ndarray]:
    """Return Z-axis symmetry group elements in SO(3) for C1, C2, C6, or discretized SO(2)."""
    if symmetry == "C1":
        return [np.eye(3, dtype=np.float64)]
    if symmetry == "C2":
        return [_rot_z(0.0), _rot_z(math.pi)]
    if symmetry == "C6":
        return [_rot_z(k * math.pi / 3.0) for k in range(6)]
    if symmetry == "SO2":
        return [_rot_z(2.0 * math.pi * k / so2_samples) for k in range(so2_samples)]
    return [np.eye(3, dtype=np.float64)]


def symmetric_rotation_error_deg(
    R_est: np.ndarray,
    R_gt: np.ndarray,
    symmetry: SymmetryType = "C1",
) -> float:
    """Compute minimum geodesic SO(3) angle error (degrees) modulo object rotational symmetry."""
    R_est = np.asarray(R_est, dtype=np.float64)
    R_gt = np.asarray(R_gt, dtype=np.float64)
    if symmetry == "SO2":
        # Continuous axial symmetry about local Z: minimize ||R_est @ Rz(a) - R_gt|| -> align local Z axes!
        z_est = R_est[:, 2]
        z_gt = R_gt[:, 2]
        cos_ang = float(np.clip(np.dot(z_est, z_gt), -1.0, 1.0))
        return float(math.degrees(math.acos(cos_ang)))

    best = 180.0
    for S in symmetry_rotations_z(symmetry):
        R_diff = R_gt.T @ (R_est @ S)
        ang = float(math.degrees(np.linalg.norm(log_so3(R_diff))))
        if ang < best:
            best = ang
    return best


def canonicalize_pose_with_symmetry(
    pose: PoseSE3,
    ref_pose: PoseSE3,
    symmetry: SymmetryType = "C1",
) -> PoseSE3:
    """Choose the symmetry-equivalent orientation of `pose` closest to `ref_pose` (prevents yaw flips)."""
    if symmetry == "C1":
        return pose
    R_cur = pose.rot_matrix()
    R_ref = ref_pose.rot_matrix()

    if symmetry == "SO2":
        # Exact continuous optimal yaw around local Z minimizing geodesic distance to R_ref
        R_rel = R_cur.T @ R_ref
        yaw = math.atan2(R_rel[1, 0] - R_rel[0, 1], R_rel[0, 0] + R_rel[1, 1])
        return PoseSE3.from_pos_rot(pose.pos, R_cur @ _rot_z(yaw))

    best_R = R_cur
    best_ang = float("inf")
    for S in symmetry_rotations_z(symmetry):
        R_cand = R_cur @ S
        ang = float(np.linalg.norm(log_so3(R_ref.T @ R_cand)))
        if ang < best_ang:
            best_ang = ang
            best_R = R_cand
    return PoseSE3.from_pos_rot(pose.pos, best_R)


@dataclass
class CADMeshModel:
    """Pre-sampled CAD mesh model centered at its geometric bounding-box center."""

    name: str
    obj_type: str
    mesh_path: Path
    extents: np.ndarray  # [lx, ly, lz] in meters
    symmetry: SymmetryType
    pts_centered: np.ndarray  # (M, 3) surface points centered at (0, 0, 0)
    normals: np.ndarray  # (M, 3) unit outward surface normals
    top_pts_centered: np.ndarray  # subset with normal_z > 0.15 (visible from overhead/top-down)
    z_center_from_base: float  # +0.5 * lz (since generated OBJs have min_z = 0)


class CADMeshLibrary:
    """Loads and caches all generated CAD `.obj` meshes for 6D pose refinement."""

    def __init__(self, generated_dir: Path = GENERATED_DIR, n_samples: int = 384) -> None:
        self.generated_dir = Path(generated_dir)
        self.n_samples = int(n_samples)
        self._models: dict[str, CADMeshModel] = {}
        self._load_all()

    def _load_all(self) -> None:
        rng = np.random.default_rng(42)
        obj_files = sorted(self.generated_dir.glob("**/*.obj"))
        for obj_path in obj_files:
            stem = obj_path.stem
            obj_type = self._infer_type(stem)
            sym = OBJECT_TYPE_SYMMETRY.get(obj_type, "C1")
            try:
                mesh = trimesh.load(str(obj_path), force="mesh")
                bounds = mesh.bounds
                extents = (bounds[1] - bounds[0]).astype(np.float64)
                center = 0.5 * (bounds[0] + bounds[1])

                # Deterministic surface sampling with face normals (higher density for detailed competition fixture)
                n_samp = max(self.n_samples, 768) if obj_type == "fixture" else self.n_samples
                pts, face_idx = trimesh.sample.sample_surface(mesh, n_samp, seed=42)
                pts_c = (np.asarray(pts, dtype=np.float64) - center[None, :]).copy()
                norms = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
                norm_lens = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = norms / np.maximum(norm_lens, 1e-8)

                top_mask = norms[:, 2] > 0.15
                top_pts = pts_c[top_mask] if int(np.sum(top_mask)) >= 24 else pts_c

                self._models[stem] = CADMeshModel(
                    name=stem,
                    obj_type=obj_type,
                    mesh_path=obj_path,
                    extents=extents,
                    symmetry=sym,
                    pts_centered=pts_c,
                    normals=norms,
                    top_pts_centered=top_pts,
                    z_center_from_base=float(center[2] - bounds[0][2]),
                )
            except Exception:
                continue
        _ = rng

    @staticmethod
    def _infer_type(stem: str) -> str:
        s = stem.lower()
        if s.startswith("bolt"):
            return "bolt"
        if s.startswith("nut"):
            return "nut"
        if s.startswith("washer"):
            return "washer"
        if "fixture" in s:
            return "fixture"
        if "deck" in s:
            return "deck"
        if "aruco" in s:
            return "aruco"
        if "card" in s:
            return "card"
        if "chip" in s:
            return "chip"
        return "unknown"

    def get(self, name: str) -> CADMeshModel | None:
        if name in self._models:
            return self._models[name]
        # Allow prefix match e.g. "bolt_m8_0" -> "bolt_m8", "playing_card" -> "playing_card"
        for k, model in self._models.items():
            if name.startswith(k):
                return model
        alias = {
            "card": "playing_card",
            "deck": "card_deck",
            "chip": "poker_chip",
            "fixture": "fixture_plate",
            "aruco": "aruco_card",
            "bolt": "bolt_m8",
            "nut": "nut_m8",
            "washer": "washer_m8",
        }
        mapped = alias.get(name)
        return self._models.get(mapped) if mapped else None

    @property
    def names(self) -> list[str]:
        return sorted(self._models.keys())
