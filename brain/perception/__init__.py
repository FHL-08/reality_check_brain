"""Multi-camera RGB-D perception, calibration, 6D pose estimation, and SE(3) fusion."""
from __future__ import annotations

from brain.perception.calibration import (
    CalibrationResult,
    CameraIntrinsics,
    DeltilleCalibrator,
    DeltilleTargetSpec,
    MultiCameraRig,
    cv_extrinsics_to_gl_view_matrix,
    fit_plane_ransac,
    look_at_extrinsics_cv,
)
from brain.perception.camera_sim import PyBulletCameraSim, RGBDFrame, linearize_gl_depth
from brain.perception.daniel_adapter import (
    DanielConfig,
    DanielDepthEstimator,
    compute_table_plane_depth,
    daniel_crop_box,
    detect_tabletop_background_mask,
)
from brain.perception.foundation_pose_adapter import (
    CADMeshLibrary,
    CADMeshModel,
    FoundationPoseAdapter,
    FoundationPoseResult,
    canonicalize_pose_with_symmetry,
    symmetric_rotation_error_deg,
    symmetry_rotations_z,
)
from brain.perception.multicam_fusion import (
    MultiCamPerception,
    classify_object_from_obb_and_hsv,
    classify_object_geometry_first,
    fuse_poses_se3,
    localize_fixture_slots,
)

__all__ = [
    "CameraIntrinsics",
    "DeltilleTargetSpec",
    "CalibrationResult",
    "DeltilleCalibrator",
    "MultiCameraRig",
    "fit_plane_ransac",
    "look_at_extrinsics_cv",
    "cv_extrinsics_to_gl_view_matrix",
    "RGBDFrame",
    "linearize_gl_depth",
    "PyBulletCameraSim",
    "DanielConfig",
    "DanielDepthEstimator",
    "daniel_crop_box",
    "compute_table_plane_depth",
    "detect_tabletop_background_mask",
    "CADMeshModel",
    "CADMeshLibrary",
    "FoundationPoseResult",
    "FoundationPoseAdapter",
    "symmetry_rotations_z",
    "symmetric_rotation_error_deg",
    "canonicalize_pose_with_symmetry",
    "fuse_poses_se3",
    "classify_object_geometry_first",
    "classify_object_from_obb_and_hsv",
    "localize_fixture_slots",
    "MultiCamPerception",
]
