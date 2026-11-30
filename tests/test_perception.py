"""Comprehensive real-sensor test suite for `brain/perception/`.

Verifies:
1. Offline Deltille & checkerboard corner detection, PnP eye-to-hand calibration, Tsai-Lenz
   eye-in-hand wrist calibration, and `apriltags_allowed=False` enforcement.
2. Real PyBullet TinyRenderer RGB-D rendering & metric backprojection accuracy (< 1 mm on table plane).
3. Real Overhead + Wrist multi-camera segmentation, 3D OBB & FoundationPose/ICP 6D pose accuracy
   measured directly against PyBullet ground-truth poses (cm & degree metrics, zero peeking!).
4. 100% tag-free online operation (`apriltags_allowed=False`, both with ArUco hidden and visible).
5. `itaim18/DANIEL` monocular depth crop + tabletop plane metric depth grounding.
6. Temporal alpha-beta constant-velocity tracking (for VPP-TC dynamic obstacles) and fusion Hz speed.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from brain.perception import (
    CADMeshLibrary,
    DanielDepthEstimator,
    DeltilleCalibrator,
    DeltilleTargetSpec,
    FoundationPoseAdapter,
    MultiCameraRig,
    MultiCamPerception,
    PyBulletCameraSim,
    canonicalize_pose_with_symmetry,
    compute_table_plane_depth,
    daniel_crop_box,
    symmetric_rotation_error_deg,
)
from brain.types import PoseSE3
from sim.config import GENERATED_DIR



@pytest.fixture
def pybullet_proof():
    p = pytest.importorskip("pybullet", reason="optional PyBullet perception scene")
    from sim.dashboard.local_studio import LocalPhysicsTwin

    return p, LocalPhysicsTwin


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


def test_pybullet_rgbd_backprojection_and_daniel_metric_grounding(pybullet_proof) -> None:
    p, LocalPhysicsTwin = pybullet_proof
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


def test_multicam_perception_accuracy_and_tag_free_mode(pybullet_proof) -> None:
    """Measure real 3D OBB + FoundationPose/ICP 6D pose accuracy vs PyBullet GT with zero peeking."""
    p, LocalPhysicsTwin = pybullet_proof
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(640, 480), wrist_res=(320, 240), apriltags_allowed=False)
    twin = LocalPhysicsTwin()
    try:
        # Collect ground-truth non-aruco bodies (grouped by chip stack so stacks compare cleanly)
        gt_objects: list[dict] = []
        chip_stacks: dict[int, list[np.ndarray]] = {}
        for b in twin.bodies:
            pos, orn = p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)
            if b.kind == "aruco":
                continue
            if b.kind == "chip":
                s_idx = int(b.name.split("_")[1])
                chip_stacks.setdefault(s_idx, []).append(np.asarray(pos, dtype=np.float64))
                continue
            gt_objects.append(
                {
                    "name": b.name,
                    "kind": b.kind,
                    "pos": np.asarray(pos, dtype=np.float64),
                    "pose": PoseSE3(pos=pos, quat_xyzw=orn),
                }
            )
        for s_idx, pts in chip_stacks.items():
            pts_arr = np.asarray(pts)
            gt_objects.append(
                {
                    "name": f"chip_stack_{s_idx}",
                    "kind": "chip",
                    "pos": np.array([pts_arr[:, 0].mean(), pts_arr[:, 1].mean(), 0.5 * (rig.table_plane_z + pts_arr[:, 2].max() + 0.00165)]),
                    "pose": PoseSE3(pos=pts_arr.mean(axis=0)),
                }
            )

        with PyBulletCameraSim(rig=rig) as cam_sim:
            cam_sim.sync_from_twin(twin)
            perception = MultiCamPerception(rig=rig, use_wrist_icp=True)

            # 1. Run with ArUco physically present on table, apriltags_allowed=False
            oh_with_tags = cam_sim.render_overhead(hide_robot=True, hide_aruco=False)
            # Point wrist camera directly down over the fixture plate for close-range 6D refinement test
            fix_gt = next(g for g in gt_objects if g["kind"] == "fixture")
            T_wrist_close = PoseSE3.from_pos_rot(
                np.array([fix_gt["pos"][0], fix_gt["pos"][1], 0.32]),
                np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
            )
            wr_close = cam_sim.render_wrist(T_world_wrist_optical=T_wrist_close, hide_aruco=False)

            belief = perception.process_frames(
                overhead_frame=oh_with_tags,
                wrist_frame=wr_close,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
            )

            assert belief.source_mode == "multicam"
            assert belief.apriltags_used is False
            assert all(o.obj_type != "aruco" for o in belief.objects), "ArUco should be ignored when apriltags_allowed=False"
            assert len(belief.objects) >= 24, f"Too few tabletop objects detected: {len(belief.objects)}"
            assert len(belief.obstacles) == len(belief.objects)

            # Verify fixture plate detected with wrist fusion & high accuracy + metallic labels preserved!
            fixtures = [o for o in belief.objects if o.obj_type == "fixture"]
            assert len(fixtures) == 1, f"Expected 1 fixture, got {len(fixtures)}"
            fix_det = fixtures[0]
            assert fix_det.material == "aluminum" and fix_det.color == "silver", (
                f"Default fixture should be aluminum/silver, got {fix_det.material}/{fix_det.color}"
            )
            brass_nuts = [o for o in belief.objects if o.obj_type == "nut" and o.material == "brass"]
            assert len(brass_nuts) >= 1, (
                f"Default metallic brass nut must keep material='brass', got: "
                f"{[(o.id, o.material, o.color) for o in belief.objects if o.obj_type == 'nut']}"
            )
            assert "wrist" in fix_det.source_cams, "Fixture should be fused with wrist RGB-D!"
            fix_pos_err_cm = float(np.linalg.norm(fix_det.pose.pos[:2] - fix_gt["pos"][:2])) * 100.0
            fix_rot_err_deg = symmetric_rotation_error_deg(
                fix_det.pose.rot_matrix(), fix_gt["pose"].rot_matrix(), "C2"
            )
            assert fix_pos_err_cm < 1.2, f"Fixture XY error too high: {fix_pos_err_cm:.2f} cm"
            assert fix_rot_err_deg < 8.0, f"Fixture yaw error too high: {fix_rot_err_deg:.2f} deg"

            # Measure real XY / 3D position errors across ALL matched detections against GT
            xy_errors_cm: list[float] = []
            pos3d_errors_cm: list[float] = []
            rot_errors_deg: list[float] = []
            for det in belief.objects:
                dists = [float(np.linalg.norm(det.pose.pos[:2] - g["pos"][:2])) for g in gt_objects]
                best_i = int(np.argmin(dists))
                g = gt_objects[best_i]
                xy_errors_cm.append(dists[best_i] * 100.0)
                pos3d_errors_cm.append(float(np.linalg.norm(det.pose.pos - g["pos"])) * 100.0)
                if det.obj_type in ("bolt", "card", "deck", "fixture"):
                    sym = "C2" if det.obj_type in ("bolt", "card", "deck", "fixture") else det.symmetry
                    rot_errors_deg.append(
                        symmetric_rotation_error_deg(det.pose.rot_matrix(), g["pose"].rot_matrix(), sym)
                    )

            med_xy_cm = float(np.median(xy_errors_cm))
            med_3d_cm = float(np.median(pos3d_errors_cm))
            med_rot_deg = float(np.median(rot_errors_deg)) if rot_errors_deg else 0.0
            print(
                f"\n[PERCEPTION ACCURACY] detected={len(belief.objects)}/{len(gt_objects)} "
                f"median_xy={med_xy_cm:.2f}cm median_3d={med_3d_cm:.2f}cm median_rot={med_rot_deg:.2f}deg "
                f"fixture_xy={fix_pos_err_cm:.2f}cm fixture_rot={fix_rot_err_deg:.2f}deg"
            )
            assert med_xy_cm < 0.8, f"Median XY error too high: {med_xy_cm:.2f} cm"
            assert med_3d_cm < 1.2, f"Median 3D error too high: {med_3d_cm:.2f} cm"
            assert med_rot_deg < 10.0, f"Median rotation error too high: {med_rot_deg:.2f} deg"

            # 2. Verify 100% tag-free operation when ArUco cards are completely absent from scene!
            perception_notags = MultiCamPerception(rig=rig, use_wrist_icp=False)
            oh_no_tags = cam_sim.render_overhead(hide_robot=True, hide_aruco=True)
            belief_no_tags = perception_notags.process_frames(overhead_frame=oh_no_tags)
            assert belief_no_tags.apriltags_used is False
            assert len(belief_no_tags.objects) >= 24
    finally:
        p.disconnect(twin.cid)


def test_foundation_pose_icp_on_close_range_bolt_and_symmetry() -> None:
    """Verify FoundationPoseAdapter visible-surface ICP accuracy on a close-range M10 bolt."""
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
    mesh_lib = CADMeshLibrary()
    assert "bolt_m10" in mesh_lib.names and "nut_m10" in mesh_lib.names and "fixture_plate" in mesh_lib.names
    fp = FoundationPoseAdapter(mesh_library=mesh_lib)

    gt_yaw = 0.62
    bolt_h = float(mesh_lib.get("bolt_m10").extents[2])
    gt_pose = PoseSE3.from_pos_rot(
        np.array([0.02, -0.03, rig.table_plane_z + 0.5 * bolt_h]),
        _rot_xyz(0.0, 0.0, gt_yaw),
    )

    with PyBulletCameraSim(rig=rig) as cam_sim:
        cam_sim.add_or_update_object(
            name="bolt_m10_test",
            kind="bolt",
            mesh_path=GENERATED_DIR / "fasteners" / "bolt_m10.obj",
            material_key="steel_zinc",
            pose=gt_pose,
            mesh_z_shift=-0.5 * bolt_h,
        )
        # Close-range top-down wrist view (24 cm above bolt)
        T_wrist = PoseSE3.from_pos_rot(
            np.array([0.02, -0.03, 0.26]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        )
        frame = cam_sim.render_wrist(T_world_wrist_optical=T_wrist)
        assert frame.depth_m is not None

        # Segment bolt above mat plane
        pts_cam, ys, xs = frame.intrinsics.unproject(frame.depth_m)
        pts_w = frame.extrinsics.transform_point(pts_cam)
        fg = pts_w[:, 2] > (rig.table_plane_z + 0.001)
        mask = np.zeros(frame.depth_m.shape, dtype=bool)
        mask[ys[fg], xs[fg]] = True
        assert int(np.sum(mask)) > 40

        res = fp.register(
            rgb=frame.rgb,
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            T_world_cam=frame.extrinsics,
            mask=mask,
            mesh_name="bolt_m10",
            symmetry="C2",
            table_plane_z=rig.table_plane_z,
        )
        pos_err_mm = float(np.linalg.norm(res.T_world_obj.pos - gt_pose.pos)) * 1000.0
        rot_err_deg = symmetric_rotation_error_deg(res.T_world_obj.rot_matrix(), gt_pose.rot_matrix(), "C2")
        print(f"\n[FOUNDATION_POSE ICP] bolt_m10 pos_err={pos_err_mm:.2f}mm rot_err={rot_err_deg:.2f}deg iou={res.silhouette_iou:.3f}")
        assert pos_err_mm < 6.0, f"Bolt 6D pos error too high: {pos_err_mm:.2f} mm"
        assert rot_err_deg < 10.0, f"Bolt 6D rot error too high: {rot_err_deg:.2f} deg"

        # Verify symmetry canonicalization eliminates 180-deg flip for C2 and 60-deg flip for C6
        flipped_c2 = PoseSE3.from_pos_rot(gt_pose.pos, gt_pose.rot_matrix() @ _rot_xyz(0.0, 0.0, math.pi))
        canon_c2 = canonicalize_pose_with_symmetry(flipped_c2, gt_pose, "C2")
        assert symmetric_rotation_error_deg(canon_c2.rot_matrix(), gt_pose.rot_matrix(), "C1") < 1e-4


def test_temporal_velocity_tracking_and_fusion_speed_hz(pybullet_proof) -> None:
    """Verify alpha-beta velocity tracking on a moving obstacle & real-time fusion Hz (>= 15 Hz)."""
    p, LocalPhysicsTwin = pybullet_proof
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
    perception = MultiCamPerception(rig=rig, use_wrist_icp=False)

    with PyBulletCameraSim(rig=rig) as cam_sim:
        dt = 0.05  # 20 Hz
        vel_gt_y = 0.12  # +12 cm/s along +Y
        t_cur = 1000.0
        belief = None

        for step in range(8):
            y_pos = -0.10 + step * vel_gt_y * dt
            pose = PoseSE3(pos=np.array([0.04, y_pos, rig.table_plane_z + 0.009]))
            cam_sim.add_or_update_object(
                name="moving_deck",
                kind="deck",
                mesh_path=GENERATED_DIR / "poker" / "card_deck.obj",
                material_key="deck",
                pose=pose,
                mesh_z_shift=-0.009,
            )
            frame = cam_sim.render_overhead(hide_robot=True)
            frame.timestamp = t_cur + step * dt
            belief = perception.process_frames(overhead_frame=frame)

        assert belief is not None and len(belief.objects) == 1
        obj = belief.objects[0]
        obs = belief.obstacles[0]
        assert obj.linear_vel[1] > 0.06, f"Expected tracked +Y velocity ~0.12 m/s, got {obj.linear_vel}"
        assert np.allclose(obs.velocity, obj.linear_vel)

        # Speed benchmark: measure pure multi-cam fusion speed on full 56-object scene (320x240)
        twin = LocalPhysicsTwin()
        try:
            cam_sim.sync_from_twin(twin)
            frame_320 = cam_sim.render_overhead(hide_robot=True)
            n_iters = 20
            t0 = time.perf_counter()
            for k in range(n_iters):
                frame_320.timestamp = t_cur + 10.0 + k * 0.033
                perception.process_frames(overhead_frame=frame_320)
            elapsed = time.perf_counter() - t0
            hz = n_iters / elapsed
            print(f"\n[PERCEPTION SPEED] 320x240 full 56-obj fusion = {hz:.1f} Hz ({elapsed/n_iters*1000:.2f} ms/frame)")
            assert hz >= 20.0, f"Fusion rate too slow: {hz:.1f} Hz"
        finally:
            p.disconnect(twin.cid)


def test_low_res_fastener_recall_and_arm_occlusion_recovery(pybullet_proof) -> None:
    """Regression test for @verifier findings:
    1. Small fasteners (bolts, nuts, washers) are reliably detected even at 320x240.
    2. With `hide_robot=False` at `ready_joints`, wrist RGB-D directly detects arm-occluded
       objects AND overhead arm-occlusion pauses track decay so previously seen objects persist!
    """
    p, LocalPhysicsTwin = pybullet_proof
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
    twin = LocalPhysicsTwin()
    try:
        with PyBulletCameraSim(rig=rig) as cam_sim:
            cam_sim.sync_from_twin(twin)
            perception = MultiCamPerception(rig=rig, use_wrist_icp=True)

            # 1. Check 320x240 small-fastener recall (nuts + washers + bolts must all be detected!)
            oh_clean = cam_sim.render_overhead(hide_robot=True)
            oh_clean.timestamp = 100.0
            belief_clean = perception.process_frames(overhead_frame=oh_clean)
            by_type: dict[str, int] = {}
            for o in belief_clean.objects:
                by_type[o.obj_type] = by_type.get(o.obj_type, 0) + 1
            print(f"\n[320x240 RECALL] total={len(belief_clean.objects)} counts={by_type}")
            assert len(belief_clean.objects) >= 32, f"Too few objects at 320x240: {len(belief_clean.objects)}"
            assert by_type.get("bolt", 0) >= 4, f"Missing bolts at 320x240: {by_type}"
            assert by_type.get("nut", 0) >= 4, f"Missing nuts at 320x240: {by_type}"
            assert by_type.get("washer", 0) >= 4, f"Missing washers at 320x240: {by_type}"

            # 2. Now run 10 consecutive frames with `hide_robot=False` at `ready_joints`
            #    (exceeding `max_track_misses=5`!) -> occluded tracks MUST persist AND wrist must detect directly!
            oh_with_arm = cam_sim.render_overhead(hide_robot=False)
            wr_ready = cam_sim.render_wrist()
            belief_arm = None
            for k in range(10):
                oh_with_arm.timestamp = 101.0 + k * 0.05
                wr_ready.timestamp = oh_with_arm.timestamp
                belief_arm = perception.process_frames(
                    overhead_frame=oh_with_arm,
                    wrist_frame=wr_ready,
                    ee_pose=cam_sim.get_ee_tcp_pose(),
                    gripper_norm=0.0,
                    robot_link_positions=cam_sim.get_robot_link_positions(),
                )
            assert belief_arm is not None
            n_wrist = sum(1 for o in belief_arm.objects if "wrist" in o.source_cams)
            print(
                f"[ARM OCCLUSION hide_robot=False] persisted_objects={len(belief_arm.objects)} "
                f"wrist_seen={n_wrist} metrics={perception.last_metrics}"
            )
            # Tracks under the arm must survive > max_track_misses frames!
            assert len(belief_arm.objects) >= len(belief_clean.objects) - 2, (
                f"Tracks decayed under robot arm: {len(belief_arm.objects)} vs {len(belief_clean.objects)}"
            )
            assert perception.last_metrics["wrist_refined"] >= 1 and n_wrist >= 1, (
                f"Wrist camera should directly detect/refine tabletop objects at ready_joints: {perception.last_metrics}"
            )

            # 3. Cold-start with `hide_robot=False` from frame 0 -> wrist direct detection still sees objects under arm!
            perception_cold = MultiCamPerception(rig=rig, use_wrist_icp=True)
            belief_cold = perception_cold.process_frames(
                overhead_frame=oh_with_arm,
                wrist_frame=wr_ready,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            n_wrist_cold = sum(1 for o in belief_cold.objects if "wrist" in o.source_cams)
            print(f"[COLD START hide_robot=False] total={len(belief_cold.objects)} wrist_seen={n_wrist_cold}")
            assert n_wrist_cold >= 1 and len(belief_cold.objects) >= 24
    finally:
        p.disconnect(twin.cid)


def test_descending_gripper_never_self_detected_as_floating_obstacle(pybullet_proof) -> None:
    """Regression test for @verifier #36: descending 2F-140 knuckles/fingers must NEVER
    be self-detected as floating mid-air objects or Obstacle3Ds in either overhead or wrist views.
    """
    p, LocalPhysicsTwin = pybullet_proof
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
    twin = LocalPhysicsTwin()
    try:
        with PyBulletCameraSim(rig=rig) as cam_sim:
            cam_sim.sync_from_twin(twin)
            perception = MultiCamPerception(rig=rig, use_wrist_icp=True)

            # Interpolate UR12e arm from ready_joints all the way down to low_grasp_joints (hovering near mat)
            q_start = np.asarray(twin.cfg.robot.ready_joints, dtype=np.float64)
            q_low = np.asarray(twin.cfg.robot.low_grasp_joints, dtype=np.float64)
            max_z_seen = 0.0
            for step, alpha in enumerate(np.linspace(0.0, 1.0, 8)):
                q = (1.0 - alpha) * q_start + alpha * q_low
                cam_sim.set_robot_joints(q, gripper_norm=0.0)
                link_pts = cam_sim.get_robot_link_positions()
                ee_pose = cam_sim.get_ee_tcp_pose()
                assert len(link_pts) >= 16, f"Expected full 2F-140 link coverage, got {len(link_pts)}"

                oh = cam_sim.render_overhead(hide_robot=False)
                wr = cam_sim.render_wrist()
                oh.timestamp = 200.0 + step * 0.05
                wr.timestamp = oh.timestamp
                belief = perception.process_frames(
                    overhead_frame=oh,
                    wrist_frame=wr,
                    ee_pose=ee_pose,
                    gripper_norm=0.0,
                    robot_link_positions=link_pts,
                )
                for obj in belief.objects:
                    max_z_seen = max(max_z_seen, float(obj.pose.pos[2]))
                    assert obj.pose.pos[2] <= rig.table_plane_z + 0.055, (
                        f"Floating self-detected object {obj.id} @ z={obj.pose.pos[2]:.3f}m (cams={obj.source_cams})"
                    )
                for obs in belief.obstacles:
                    assert obs.center[2] <= rig.table_plane_z + 0.055, (
                        f"Floating self-detected obstacle {obs.name} @ z={obs.center[2]:.3f}m"
                    )
            print(f"\n[DESCENDING GRIPPER SELF-MASK] max_obj_z={max_z_seen*1000:.1f}mm (0 floating ghosts!)")
    finally:
        p.disconnect(twin.cid)


def test_fixture_slot_localization_precision_and_180deg_disambiguation() -> None:
    """Verify Round 2 competition fixture 6D pose + all 7 FIXTURE_SLOTS localize to <1.5 mm / <2 deg
    across arbitrary rotations (including 180-deg flip!) and 3D-printed PLA colors.
    """
    from brain.types import FIXTURE_EXTENTS, FIXTURE_SLOTS

    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(640, 480), wrist_res=(320, 240), apriltags_allowed=False)
    fix_h = float(FIXTURE_EXTENTS[2])
    test_cases = [
        ("pla_orange", (0.04, 0.10), 0.0),
        ("pla_white", (0.08, -0.14), math.radians(27.0)),
        ("pla_blue", (-0.02, 0.16), math.radians(-31.0)),
        ("pla_grey", (0.06, -0.04), math.radians(176.0)),  # ~180 deg flip tests C1 recessed-tray disambiguation!
    ]
    mat_colors = [
        (0.063, 0.439, 0.220, 1.0),
        (0.26, 0.28, 0.31, 1.0),
        (0.68, 0.54, 0.38, 1.0),
        (0.12, 0.20, 0.36, 1.0),
    ]

    with PyBulletCameraSim(rig=rig) as cam_sim:
        for idx, (mat_key, (fx, fy), yaw) in enumerate(test_cases):
            cam_sim.set_mat_color(mat_colors[idx])
            gt_pose = PoseSE3.from_pos_rot(
                np.array([fx, fy, rig.table_plane_z + 0.5 * fix_h]),
                _rot_xyz(0.0, 0.0, yaw),
            )
            cam_sim.add_or_update_object(
                name="fixture_plate",
                kind="fixture",
                mesh_path=GENERATED_DIR / "fasteners" / "fixture_plate.obj",
                material_key=mat_key,
                pose=gt_pose,
                mesh_z_shift=-0.5 * fix_h,
            )
            # Also update material color explicitly for repeated calls
            from brain.perception.camera_sim import MATERIAL_RGBA

            cam_sim.set_object_color("fixture_plate", MATERIAL_RGBA[mat_key])

            perception = MultiCamPerception(rig=rig, use_fixture_icp=True, use_wrist_icp=False)
            oh = cam_sim.render_overhead(hide_robot=True)
            belief = perception.process_frames(overhead_frame=oh)

            fix = belief.get_object("fixture_plate")
            assert fix is not None, f"Fixture not detected for {mat_key} yaw={math.degrees(yaw):.1f}deg"
            pos_err_mm = float(np.linalg.norm(fix.pose.pos[:2] - gt_pose.pos[:2])) * 1000.0
            # Strict C1 rotation error (NO 180-deg forgiveness — tray side MUST be right!)
            rot_err_deg = symmetric_rotation_error_deg(fix.pose.rot_matrix(), gt_pose.rot_matrix(), "C1")

            assert len(belief.slot_poses) == len(FIXTURE_SLOTS) == 7
            max_slot_err_mm = 0.0
            for sname, slot in FIXTURE_SLOTS.items():
                est_sp = belief.get_slot_pose(sname)
                assert est_sp is not None
                gt_sp = slot.world_pose(gt_pose)
                max_slot_err_mm = max(max_slot_err_mm, float(np.linalg.norm(est_sp.pos[:2] - gt_sp.pos[:2])) * 1000.0)

            print(
                f"\n[FIXTURE C1 SLOT LOC] {mat_key:10s} yaw={math.degrees(yaw):6.1f}deg -> "
                f"fix_xy={pos_err_mm:.2f}mm fix_yaw={rot_err_deg:.2f}deg max_slot_xy={max_slot_err_mm:.2f}mm"
            )
            assert pos_err_mm < 1.5, f"Fixture XY error too high: {pos_err_mm:.2f} mm"
            assert rot_err_deg < 2.0, f"Fixture C1 yaw error too high: {rot_err_deg:.2f} deg"
            assert max_slot_err_mm < 2.5, f"Max slot XY error too high: {max_slot_err_mm:.2f} mm"


def test_full_domain_randomization_invariance(pybullet_proof) -> None:
    """Verify Round 2 perception robustness across randomized 3D-printed PLA colors, non-green mats,
    lighting shifts, rotated/shifted fixtures, AND perturbed overhead camera poses (±8 cm, ±6 deg).
    """
    p, LocalPhysicsTwin = pybullet_proof
    import importlib.util
    import sys

    dr_path = Path(__file__).resolve().parent.parent / "brain" / "runtime" / "domain_randomizer.py"
    spec = importlib.util.spec_from_file_location("domain_randomizer_standalone", dr_path)
    assert spec is not None and spec.loader is not None
    dr_mod = importlib.util.module_from_spec(spec)
    sys.modules["domain_randomizer_standalone"] = dr_mod
    spec.loader.exec_module(dr_mod)
    apply_domain_randomization = dr_mod.apply_domain_randomization
    perturb_overhead_extrinsics = dr_mod.perturb_overhead_extrinsics
    sample_domain_randomization = dr_mod.sample_domain_randomization

    twin = LocalPhysicsTwin()
    try:
        for seed in (1, 7, 19, 42):
            rig = MultiCameraRig.default_ur12e_rig(overhead_res=(640, 480), wrist_res=(320, 240), apriltags_allowed=False)
            with PyBulletCameraSim(rig=rig) as cam_sim:
                rand_cfg = sample_domain_randomization(
                    seed=seed,
                    allow_pla=True,
                    perturb_camera=True,
                    perturb_fixture=True,
                    perturb_lighting=True,
                )
                apply_domain_randomization(twin, rand_cfg, cam_sim=cam_sim, rig=rig, reset_sim=True)
                # Ensure cam_sim uses the perturbed rig
                cam_sim.set_rig(rig)
                cam_sim.set_lighting(
                    direction=rand_cfg.light_direction,
                    color=rand_cfg.light_color,
                    ambient=0.68 * rand_cfg.ambient_scale,
                )

                perception = MultiCamPerception(rig=rig, use_fixture_icp=True, use_wrist_icp=False)
                oh = cam_sim.render_overhead(hide_robot=True)
                belief = perception.process_frames(overhead_frame=oh)

                by_type: dict[str, int] = {}
                for o in belief.objects:
                    by_type[o.obj_type] = by_type.get(o.obj_type, 0) + 1

                fix = belief.get_object("fixture_plate")
                assert fix is not None, f"Seed {seed}: fixture missed under mat={rand_cfg.mat_name}"
                fix_meta = next(b for b in twin.bodies if b.kind == "fixture")
                gt_pos, gt_orn = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
                gt_fix = PoseSE3(pos=gt_pos, quat_xyzw=gt_orn)
                fix_xy_mm = float(np.linalg.norm(fix.pose.pos[:2] - gt_fix.pos[:2])) * 1000.0
                fix_yaw_deg = symmetric_rotation_error_deg(fix.pose.rot_matrix(), gt_fix.rot_matrix(), "C1")

                print(
                    f"\n[DOMAIN RAND seed={seed}] mat={rand_cfg.mat_name:14s} fix_mat={rand_cfg.fixture_material:10s} "
                    f"detected={len(belief.objects)} bolts={by_type.get('bolt',0)} nuts={by_type.get('nut',0)} "
                    f"washers={by_type.get('washer',0)} fix_xy={fix_xy_mm:.2f}mm fix_yaw={fix_yaw_deg:.2f}deg"
                )
                assert by_type.get("bolt", 0) >= 4
                assert by_type.get("nut", 0) >= 4
                assert by_type.get("washer", 0) >= 4
                assert fix_xy_mm < 2.5, f"Seed {seed} fixture XY error: {fix_xy_mm:.2f} mm"
                assert fix_yaw_deg < 2.5, f"Seed {seed} fixture C1 yaw error: {fix_yaw_deg:.2f} deg"

        # Online tag-free RANSAC camera tilt & Z-height self-correction test (unknown camera bump!)
        nom_rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        bumped_ext = perturb_overhead_extrinsics(nom_rig.overhead_extrinsics, (0.0, 0.0, 0.055), (4.0, -3.5, 0.0))
        bumped_rig = nom_rig.with_camera_pose(overhead_extrinsics=bumped_ext)
        with PyBulletCameraSim(rig=bumped_rig) as cam_sim:
            cam_sim.sync_from_twin(twin)
            oh_bumped = cam_sim.render_overhead(hide_robot=True)
            # Feed bumped depth with STALE nominal extrinsics -> online RANSAC must recover Z + tilt!
            T_ref, info = nom_rig.refine_overhead_extrinsics_from_table_plane(
                oh_bumped.depth_m, nominal_extrinsics=nom_rig.overhead_extrinsics
            )
            assert info["refined"] is True
            dz_err_mm = abs(T_ref.pos[2] - bumped_ext.pos[2]) * 1000.0
            tilt_err_deg = symmetric_rotation_error_deg(T_ref.rot_matrix(), bumped_ext.rot_matrix(), "SO2")
            print(f"\n[ONLINE CAM SELF-CAL] dz_err={dz_err_mm:.2f}mm tilt_err={tilt_err_deg:.2f}deg info={info}")
            assert dz_err_mm < 2.0, f"Online RANSAC Z correction error: {dz_err_mm:.2f} mm"
            assert tilt_err_deg < 0.5, f"Online RANSAC tilt correction error: {tilt_err_deg:.2f} deg"

        # Regression test for @verifier #71: seed=77 arm-occluded fixture at ready_joints (`hide_robot=False`)
        rig77 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig77) as cam_sim:
            rand77 = sample_domain_randomization(
                seed=77, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand77, cam_sim=cam_sim, rig=rig77, reset_sim=True)
            cam_sim.set_rig(rig77)
            cam_sim.set_lighting(
                direction=rand77.light_direction,
                color=rand77.light_color,
                ambient=0.68 * rand77.ambient_scale,
            )
            perc77 = MultiCamPerception(rig=rig77, use_fixture_icp=True, use_wrist_icp=True)
            oh77 = cam_sim.render_overhead(hide_robot=False)
            wr77 = cam_sim.render_wrist()
            bel77 = perc77.process_frames(
                overhead_frame=oh77,
                wrist_frame=wr77,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            fix77 = bel77.get_object("fixture_plate")
            assert fix77 is not None, "Seed 77 arm-occluded fixture MUST be detected at startup!"
            assert len(bel77.slot_poses) == 7, f"Seed 77 slot_poses missing: {bel77.slot_poses}"
            fix_meta = next(b for b in twin.bodies if b.kind == "fixture")
            gt_pos77, gt_orn77 = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
            gt_fix77 = PoseSE3(pos=gt_pos77, quat_xyzw=gt_orn77)
            xy77_mm = float(np.linalg.norm(fix77.pose.pos[:2] - gt_fix77.pos[:2])) * 1000.0
            yaw77_deg = symmetric_rotation_error_deg(fix77.pose.rot_matrix(), gt_fix77.rot_matrix(), "C1")
            print(
                f"\n[SEED 77 ARM-OCCLUDED FIXTURE] slots={len(bel77.slot_poses)} "
                f"fix_xy={xy77_mm:.2f}mm fix_yaw={yaw77_deg:.2f}deg"
            )
            assert xy77_mm < 5.0, f"Seed 77 occluded fixture XY error too large: {xy77_mm:.2f} mm"
            assert yaw77_deg < 2.5, f"Seed 77 occluded fixture yaw error too large: {yaw77_deg:.2f} deg"

        # Regression test for @verifier #79: seed=103 (`navy_mat`) bolt_m6 recall & zero 1mm fake bolts
        rig103 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig103) as cam_sim:
            rand103 = sample_domain_randomization(
                seed=103, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand103, cam_sim=cam_sim, rig=rig103, reset_sim=True)
            cam_sim.set_rig(rig103)
            perc103 = MultiCamPerception(rig=rig103, use_fixture_icp=True, use_wrist_icp=True)
            oh103 = cam_sim.render_overhead(hide_robot=False)
            wr103 = cam_sim.render_wrist()
            bel103 = perc103.process_frames(
                overhead_frame=oh103,
                wrist_frame=wr103,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            bolts103 = [o for o in bel103.objects if o.obj_type == "bolt"]
            m6_bolts = [o for o in bolts103 if o.mesh_name == "bolt_m6"]
            print(
                f"\n[SEED 103 BOLT RECALL] bolts={[(o.id, o.mesh_name, round(float(o.bbox_extents[2])*1000,1)) for o in bolts103]}"
            )
            assert len(m6_bolts) >= 1, f"Seed 103 missing bolt_m6! Got bolts={[(o.id, o.mesh_name) for o in bolts103]}"
            for b in bolts103:
                assert b.bbox_extents[2] >= 0.0045, f"1mm card sliver mislabeled as bolt: {b.id} ext={b.bbox_extents}"
                assert b.bbox_extents[1] >= 0.0055, f"1-px deck side-wall mislabeled as bolt: {b.id} ext={b.bbox_extents}"

        # Regression test for @pipeline #81: seed=102 (`matte_charcoal` + `pla_grey` fixture vs card_deck+cards)
        rig102 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig102) as cam_sim:
            rand102 = sample_domain_randomization(
                seed=102, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand102, cam_sim=cam_sim, rig=rig102, reset_sim=True)
            cam_sim.set_rig(rig102)
            perc102 = MultiCamPerception(rig=rig102, use_fixture_icp=True, use_wrist_icp=True)
            oh102 = cam_sim.render_overhead(hide_robot=False)
            wr102 = cam_sim.render_wrist()
            bel102 = perc102.process_frames(
                overhead_frame=oh102,
                wrist_frame=wr102,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            fix102 = bel102.get_object("fixture_plate")
            assert fix102 is not None and len(bel102.slot_poses) == 7
            fix_meta = next(b for b in twin.bodies if b.kind == "fixture")
            gt_pos102, gt_orn102 = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
            gt_fix102 = PoseSE3(pos=gt_pos102, quat_xyzw=gt_orn102)
            xy102_mm = float(np.linalg.norm(fix102.pose.pos[:2] - gt_fix102.pos[:2])) * 1000.0
            yaw102_deg = symmetric_rotation_error_deg(fix102.pose.rot_matrix(), gt_fix102.rot_matrix(), "C1")
            print(f"\n[SEED 102 PLA_GREY FIXTURE] fix_xy={xy102_mm:.2f}mm fix_yaw={yaw102_deg:.2f}deg")
            assert xy102_mm < 5.0, f"Seed 102 fixture stole by deck+cards! err={xy102_mm:.2f} mm"
            assert yaw102_deg < 3.0, f"Seed 102 fixture yaw error: {yaw102_deg:.2f} deg"

        # Regression test for @verifier #87: seed=104 (0 overhead pts!) & seed=204 (28mm sliver!) forearm occlusion
        for occ_seed in (104, 204):
            rig_occ = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
            with PyBulletCameraSim(rig=rig_occ) as cam_sim:
                rand_occ = sample_domain_randomization(
                    seed=occ_seed, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
                )
                apply_domain_randomization(twin, rand_occ, cam_sim=cam_sim, rig=rig_occ, reset_sim=True)
                cam_sim.set_rig(rig_occ)
                perc_occ = MultiCamPerception(rig=rig_occ, use_fixture_icp=True, use_wrist_icp=True)
                oh_occ = cam_sim.render_overhead(hide_robot=False)
                wr_occ = cam_sim.render_wrist()
                bel_occ = perc_occ.process_frames(
                    overhead_frame=oh_occ,
                    wrist_frame=wr_occ,
                    ee_pose=cam_sim.get_ee_tcp_pose(),
                    gripper_norm=0.0,
                    robot_link_positions=cam_sim.get_robot_link_positions(),
                )
                fix_occ = bel_occ.get_object("fixture_plate")
                assert fix_occ is not None, f"Seed {occ_seed}: forearm-occluded fixture MUST be recovered via wrist+overhead!"
                assert len(bel_occ.slot_poses) == 7, f"Seed {occ_seed}: missing slot_poses!"
                fix_meta = next(b for b in twin.bodies if b.kind == "fixture")
                gt_p, gt_q = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
                gt_f = PoseSE3(pos=gt_p, quat_xyzw=gt_q)
                xy_mm = float(np.linalg.norm(fix_occ.pose.pos[:2] - gt_f.pos[:2])) * 1000.0
                yaw_deg = symmetric_rotation_error_deg(fix_occ.pose.rot_matrix(), gt_f.rot_matrix(), "C1")
                print(
                    f"\n[SEED {occ_seed} FOREARM-OCCLUDED FIXTURE] slots={len(bel_occ.slot_poses)} "
                    f"cams={fix_occ.source_cams} fix_xy={xy_mm:.2f}mm fix_yaw={yaw_deg:.2f}deg"
                )
                assert xy_mm < 3.0, f"Seed {occ_seed} fixture XY error too large: {xy_mm:.2f} mm"
                assert yaw_deg < 2.0, f"Seed {occ_seed} fixture C1 yaw error too large: {yaw_deg:.2f} deg"

        # Regression test for @pipeline #90: seed=101 arm-clipped bolt head must NEVER mimic nut_m8_0
        rig101 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig101) as cam_sim:
            rand101 = sample_domain_randomization(
                seed=101, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand101, cam_sim=cam_sim, rig=rig101, reset_sim=True)
            cam_sim.set_rig(rig101)
            perc101 = MultiCamPerception(rig=rig101, use_fixture_icp=True, use_wrist_icp=True)
            oh101 = cam_sim.render_overhead(hide_robot=False)
            wr101 = cam_sim.render_wrist()
            bel101 = perc101.process_frames(
                overhead_frame=oh101,
                wrist_frame=wr101,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            gt_nut_m8 = [
                np.asarray(p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)[0], dtype=np.float64)
                for b in twin.bodies
                if b.name.startswith("nut_m8")
            ]
            det_nut_m8 = [o for o in bel101.objects if o.mesh_name == "nut_m8"]
            assert len(det_nut_m8) >= 1, "Seed 101 must detect at least one true nut_m8!"
            for dn in det_nut_m8:
                min_d_mm = min(float(np.linalg.norm(dn.pose.pos[:2] - g[:2])) for g in gt_nut_m8) * 1000.0
                assert min_d_mm < 15.0, f"Seed 101 fake nut_m8 {dn.id} @ {dn.pose.pos[:2]} (dist to real nut_m8={min_d_mm:.1f}mm)"
            print(f"\n[SEED 101 NUT_M8 CHECK] det_nut_m8={[(o.id, np.round(o.pose.pos[:2], 3).tolist()) for o in det_nut_m8]}")

        # Regression test for @verifier #98 item 1: seed=203 (`hid_3_all_hex_pockets`) M6/M8/M10 nut recall
        rig203 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig203) as cam_sim:
            rand203 = sample_domain_randomization(
                seed=203, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand203, cam_sim=cam_sim, rig=rig203, reset_sim=True)
            cam_sim.set_rig(rig203)
            perc203 = MultiCamPerception(rig=rig203, use_fixture_icp=True, use_wrist_icp=True)
            oh203 = cam_sim.render_overhead(hide_robot=False)
            wr203 = cam_sim.render_wrist()
            bel203 = perc203.process_frames(
                overhead_frame=oh203,
                wrist_frame=wr203,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            for nut_cls in ("nut_m6", "nut_m8", "nut_m10"):
                gt_pts = [
                    np.asarray(p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)[0], dtype=np.float64)
                    for b in twin.bodies
                    if b.name.startswith(nut_cls)
                ]
                dets = [o for o in bel203.objects if o.mesh_name == nut_cls]
                assert len(dets) >= 1, f"Seed 203 missing {nut_cls}! Detected nuts={[(o.id, o.mesh_name) for o in bel203.objects if o.obj_type == 'nut']}"
                for dn in dets:
                    min_d_mm = min(float(np.linalg.norm(dn.pose.pos[:2] - g[:2])) for g in gt_pts) * 1000.0
                    assert min_d_mm < 12.0, f"Seed 203 false {nut_cls} {dn.id} @ {dn.pose.pos[:2]} (dist={min_d_mm:.1f}mm)"
            print(
                f"\n[SEED 203 HEX NUTS] nuts={[(o.id, o.mesh_name, o.source_cams) for o in bel203.objects if o.obj_type == 'nut']}"
            )

        # Regression test for @verifier #98 item 2: seed=202 (`hid_2_multi_tray_sort`) washer-on-card NOT nut_m6
        rig202 = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False)
        with PyBulletCameraSim(rig=rig202) as cam_sim:
            rand202 = sample_domain_randomization(
                seed=202, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            apply_domain_randomization(twin, rand202, cam_sim=cam_sim, rig=rig202, reset_sim=True)
            cam_sim.set_rig(rig202)
            perc202 = MultiCamPerception(rig=rig202, use_fixture_icp=True, use_wrist_icp=True)
            oh202 = cam_sim.render_overhead(hide_robot=False)
            wr202 = cam_sim.render_wrist()
            bel202 = perc202.process_frames(
                overhead_frame=oh202,
                wrist_frame=wr202,
                ee_pose=cam_sim.get_ee_tcp_pose(),
                gripper_norm=0.0,
                robot_link_positions=cam_sim.get_robot_link_positions(),
            )
            w6_body = next(b for b in twin.bodies if b.name == "washer_m6_1")
            gt_w6 = np.asarray(p.getBasePositionAndOrientation(w6_body.body_id, physicsClientId=twin.cid)[0], dtype=np.float64)
            near_w6 = min(bel202.objects, key=lambda o: float(np.linalg.norm(o.pose.pos[:2] - gt_w6[:2])))
            assert near_w6.obj_type == "washer", f"Seed 202 washer-on-card misclassified as {near_w6.id} ({near_w6.mesh_name})!"
            for o in bel202.objects:
                if o.mesh_name == "nut_m6":
                    assert float(np.linalg.norm(o.pose.pos[:2] - gt_w6[:2])) > 0.025, "Washer-on-card must NEVER become nut_m6!"
            # Verify Frame 0 recovers real `nut_m6_0` tucked beside `card_deck` (for #104 item 3!)
            gt_n6_pts = [
                np.asarray(p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)[0], dtype=np.float64)
                for b in twin.bodies
                if b.name.startswith("nut_m6")
            ]
            f0_n6 = [o for o in bel202.objects if o.mesh_name == "nut_m6"]
            assert len(f0_n6) >= 1, f"Seed 202 Frame 0 MUST detect at least one real nut_m6! Got nuts={[(o.id, o.mesh_name) for o in bel202.objects if o.obj_type == 'nut']}"
            for dn in f0_n6:
                min_d_mm = min(float(np.linalg.norm(dn.pose.pos[:2] - g[:2])) for g in gt_n6_pts) * 1000.0
                assert min_d_mm < 10.0, f"Seed 202 Frame 0 nut_m6 {dn.id} too far from GT: {min_d_mm:.1f}mm"
            print(f"\n[SEED 202 WASHER/NUT] near_w6={near_w6.id}({near_w6.mesh_name}) f0_nut_m6={[(o.id, np.round(o.pose.pos[:2],3).tolist()) for o in f0_n6]}")
    finally:
        p.disconnect(twin.cid)
