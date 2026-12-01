"""Offline camera calibration, PyBullet RGB-D geometry and historical depth baseline tests."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pybullet as p

from brain.perception.cad_geometry import symmetric_rotation_error_deg
from brain.perception.calibration import DeltilleCalibrator, DeltilleTargetSpec, MultiCameraRig
from brain.perception.camera_sim import PyBulletCameraSim
from brain.perception.daniel_adapter import (
    DanielDepthEstimator,
    compute_table_plane_depth,
    daniel_crop_box,
)
from brain.types import PoseSE3
from sim.dashboard.local_studio import LocalPhysicsTwin


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def test_deltille_and_checkerboard_corner_detection() -> None:
    cal = DeltilleCalibrator()

    # 1. Checkerboard sub-pixel detection
    cb_spec = DeltilleTargetSpec(pattern="checkerboard", rows=5, cols=7, square_size_m=0.025)
    cb_img, cb_gt = cal.render_synthetic_board(cb_spec, px_per_cell=44, margin_px=44)
    ok_cb, cb_det = cal.detect_corners(cb_img, cb_spec)
    assert ok_cb and len(cb_det) == len(cb_gt)
    # Match unordered/row-major error (allow 180-deg flip of OpenCV chessboard ordering)
    err_fwd = float(np.mean(np.linalg.norm(cb_det - cb_gt, axis=1)))
    err_rev = float(np.mean(np.linalg.norm(cb_det[::-1] - cb_gt, axis=1)))
    assert min(err_fwd, err_rev) < 0.75, f"Checkerboard corner error too high: {min(err_fwd, err_rev):.3f} px"

    # 2. Triangular Deltille monkey-saddle vertex detection (Ha et al., ICCV 2017)
    dt_spec = DeltilleTargetSpec(pattern="deltille", rows=4, cols=6, square_size_m=0.030)
    dt_img, dt_gt = cal.render_synthetic_board(dt_spec, px_per_cell=52, margin_px=52)
    ok_dt, dt_det = cal.detect_corners(dt_img, dt_spec)
    assert ok_dt and len(dt_det) == len(dt_gt)
    dt_err = float(np.mean(np.linalg.norm(dt_det - dt_gt, axis=1)))
    assert dt_err < 1.5, f"Deltille monkey-saddle corner error too high: {dt_err:.3f} px"


def test_eye_to_hand_pnp_and_tsai_lenz_hand_eye(tmp_path: Path) -> None:
    cal = DeltilleCalibrator()
    rig = MultiCameraRig.default_ur12e_rig(apriltags_allowed=False)
    assert rig.apriltags_allowed is False

    # 1. Offline eye-to-hand overhead PnP calibration from mat-sized deltille board on tabletop
    spec = DeltilleTargetSpec(pattern="deltille", rows=7, cols=10, square_size_m=0.055)
    obj_pts = spec.object_points_3d()
    # Slight 12-deg calibration wedge tilt breaks fronto-parallel planar tilt-translation coupling
    T_world_target = PoseSE3.from_pos_rot(
        np.array([0.0, 0.0, rig.table_plane_z + 0.03]),
        _rot_xyz(math.radians(12.0), math.radians(-8.0), 0.0),
    )
    T_world_cam_gt = rig.overhead_extrinsics
    T_cam_target_gt = T_world_cam_gt.inverse() @ T_world_target

    pts_cam = T_cam_target_gt.transform_point(obj_pts)
    uv, valid = rig.overhead_intrinsics.project(pts_cam)
    assert np.all(valid)

    # Exact sub-pixel check (< 0.05 mm)
    res_exact = cal.solve_pnp_extrinsics(obj_pts, uv, rig.overhead_intrinsics, T_world_target)
    assert res_exact.success and res_exact.T_world_cam is not None
    assert float(np.linalg.norm(res_exact.T_world_cam.pos - T_world_cam_gt.pos)) < 1e-4

    # Realistic 0.15 px corner noise check (< 3 mm, < 0.25 deg)
    rng = np.random.default_rng(7)
    uv_noisy = uv + rng.normal(0.0, 0.15, size=uv.shape)
    res_pnp = cal.solve_pnp_extrinsics(obj_pts, uv_noisy, rig.overhead_intrinsics, T_world_target)
    assert res_pnp.success and res_pnp.T_world_cam is not None
    pos_err_m = float(np.linalg.norm(res_pnp.T_world_cam.pos - T_world_cam_gt.pos))
    rot_err_deg = symmetric_rotation_error_deg(res_pnp.T_world_cam.rot_matrix(), T_world_cam_gt.rot_matrix(), "C1")
    assert pos_err_m < 0.003, f"PnP overhead pos error too high: {pos_err_m*1000:.2f} mm"
    assert rot_err_deg < 0.25, f"PnP overhead rot error too high: {rot_err_deg:.3f} deg"

    # 2. Offline eye-in-hand Tsai-Lenz calibration for UR12e wrist camera
    T_ee_cam_gt = rig.T_tool0_wrist_cam
    T_base_target = PoseSE3.from_pos_rot(np.array([0.55, 0.05, 0.0025]), _rot_xyz(0.0, 0.0, 0.2))
    ee_poses: list[PoseSE3] = []
    cam_target_poses: list[PoseSE3] = []
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        ee_pos = np.array([0.45 + 0.14 * math.cos(ang), 0.16 * math.sin(ang), 0.38 + 0.06 * math.sin(2 * ang)])
        ee_rot = _rot_xyz(math.pi + 0.35 * math.sin(ang), 0.35 * math.cos(ang), 0.4 * math.sin(1.5 * ang))
        T_base_ee = PoseSE3.from_pos_rot(ee_pos, ee_rot)
        T_cam_target = (T_base_ee @ T_ee_cam_gt).inverse() @ T_base_target
        ee_poses.append(T_base_ee)
        cam_target_poses.append(T_cam_target)

    res_he = cal.calibrate_hand_eye_wrist(ee_poses, cam_target_poses)
    assert res_he.success and res_he.T_ee_cam is not None
    he_pos_err_mm = float(np.linalg.norm(res_he.T_ee_cam.pos - T_ee_cam_gt.pos)) * 1000.0
    he_rot_err_deg = symmetric_rotation_error_deg(res_he.T_ee_cam.rot_matrix(), T_ee_cam_gt.rot_matrix(), "C1")
    assert he_pos_err_mm < 0.5, f"Tsai-Lenz pos error: {he_pos_err_mm:.3f} mm"
    assert he_rot_err_deg < 0.1, f"Tsai-Lenz rot error: {he_rot_err_deg:.3f} deg"

    # 3. JSON persistence & tag-free gating
    cfg_path = tmp_path / "rig.json"
    rig.save(cfg_path)
    loaded = MultiCameraRig.load(cfg_path)
    assert loaded.apriltags_allowed is False
    assert np.allclose(loaded.overhead_extrinsics.pos, rig.overhead_extrinsics.pos, atol=1e-5)
    assert np.allclose(loaded.T_tool0_wrist_cam.pos, rig.T_tool0_wrist_cam.pos, atol=1e-5)
    # Must refuse ArUco detection when apriltags_allowed=False
    dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
    assert loaded.detect_aruco_markers_if_allowed(dummy_img) == {}


def test_pybullet_rgbd_backprojection_and_daniel_metric_grounding() -> None:
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(640, 480), wrist_res=(320, 240), apriltags_allowed=False)
    twin = LocalPhysicsTwin()
    try:
        with PyBulletCameraSim(rig=rig) as cam_sim:
            cam_sim.sync_from_twin(twin)
            oh = cam_sim.render_overhead(hide_robot=True)
            wr = cam_sim.render_wrist()

            assert oh.rgb.shape == (480, 640, 3) and oh.rgb.dtype == np.uint8
            assert oh.depth_m is not None and oh.depth_m.shape == (480, 640)
            assert wr.rgb.shape == (240, 320, 3) and wr.depth_m is not None and wr.depth_m.shape == (240, 320)

            # Verify overhead backprojection matches calibrated green felt mat Z = 0.0025 m to < 1 mm!
            pts_cam, _, _ = oh.intrinsics.unproject(oh.depth_m, stride=2)
            pts_world = oh.extrinsics.transform_point(pts_cam)
            on_mat = (np.abs(pts_world[:, 0]) < 0.25) & (np.abs(pts_world[:, 1]) < 0.40)
            mat_z_med = float(np.median(pts_world[on_mat, 2]))
            assert abs(mat_z_med - rig.table_plane_z) < 0.001, (
                f"Backprojected mat Z={mat_z_med:.5f}m vs expected {rig.table_plane_z:.5f}m"
            )

            # Verify wrist optical pose from calibrated FK matches URDF optical frame to < 0.5 mm
            wst = p.getLinkState(twin.robot_id, twin.wrist_cam_link_idx, computeForwardKinematics=True, physicsClientId=twin.cid)
            gt_wrist_pos = np.asarray(wst[4], dtype=np.float64)
            fk_wrist_pose = cam_sim.get_wrist_optical_pose()
            wrist_fk_err_mm = float(np.linalg.norm(fk_wrist_pose.pos - gt_wrist_pos)) * 1000.0
            assert wrist_fk_err_mm < 0.5, f"Wrist FK mismatch: {wrist_fk_err_mm:.3f} mm"

            # Verify DANIEL adapter crop_box + table plane depth accuracy
            x0, y0, cw, ch = daniel_crop_box(480, 640, 288, 512)
            assert abs((cw / ch) - (512 / 288)) < 0.02
            z_plane = compute_table_plane_depth(oh.intrinsics, oh.extrinsics, rig.table_plane_z)
            # Compare ray-plane depth vs rendered depth on empty felt pixels
            felt_diff = np.abs(z_plane - oh.depth_m)
            assert float(np.nanpercentile(felt_diff, 30)) < 0.0015

            daniel = DanielDepthEstimator()
            z_pass, meta_pass = daniel.recover_metric_depth(
                oh.rgb, oh.intrinsics, oh.extrinsics, rig.table_plane_z, sensor_depth_m=oh.depth_m
            )
            assert meta_pass["backend_used"] == "sensor_depth"
            assert np.allclose(z_pass, oh.depth_m)

            z_mono, meta_mono = daniel.recover_metric_depth(
                oh.rgb, oh.intrinsics, oh.extrinsics, rig.table_plane_z, sensor_depth_m=None
            )
            assert meta_mono["backend_used"] in ("daniel_onnx_metric", "monocular_table_prior")
            assert z_mono.shape == (480, 640) and np.all(np.isfinite(z_mono))
    finally:
        p.disconnect(twin.cid)
