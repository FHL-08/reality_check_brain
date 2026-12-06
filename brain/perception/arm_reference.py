"""Calibration target rendered only from encoder readings, arm CAD and initial cell survey."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation


class ArmReference:
    def __init__(self):
        import mujoco
        from rc_engine import cell
        from rc_engine.embodiment import robot_spec
        from rc_engine.tasks.fixture import BODY_MESH

        spec = robot_spec()
        spec.body("base_link").pos = [0, 0, cell.BASE_Z]
        self.base_z = cell.BASE_Z
        tab = cell.TABLE
        hz = tab["thickness"] / 2
        spec.worldbody.add_geom(
            name="footprint",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[tab["size"][0] / 2, tab["size"][1] / 2, hz],
            pos=[*tab["centre_xy"], -hz - 1.0],
            quat=np.roll(Rotation.from_euler("z", tab["yaw_deg"], degrees=True).as_quat(), 1),
        )
        spec.add_mesh(name="reference_fixture_body", file=str(BODY_MESH), scale=[0.001, 0.001, 0.001])
        fixture_body = spec.worldbody.add_body(name="reference_fixture", mocap=True)
        fixture_body.add_geom(
            name="reference_fixture_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="reference_fixture_body",
            contype=0,
            conaffinity=0,
            density=0,
        )
        for v, (pos, axes, fovy) in cell.side_cameras().items():
            spec.worldbody.add_camera(name=v, pos=pos, xyaxes=axes, fovy=fovy)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=360, width=640)
        self.driver_range = self.model.joint("gripper/right_driver_joint").range.copy()

        # The free linkage interpenetrates before the mechanical lower stop. Find first pad contact.
        def separation(d):
            self._set_driver(d)
            return self._pad_gap()

        self.first_contact = (
            brentq(separation, *self.driver_range)
            if separation(self.driver_range[0]) < 0
            else self.driver_range[0]
        )
        self.fixture_mocap = int(self.model.body_mocapid[self.model.body("reference_fixture").id])
        self.fixture_geom = int(self.model.geom("reference_fixture_visual").id)
        self.fixture_ids = {self.fixture_geom}
        self.set_fixture(np.eye(4))
        self.set_joints(np.zeros(6), 1.0)
        self.nominal = {v: self.camera(v)[1] for v in ("left", "right")}

    def set_joints(self, joints, opening):
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("expected finite (6,) arm joint encoder readings")
        opening_arr = np.asarray(opening, dtype=float)
        if opening_arr.ndim != 0 or not np.isfinite(opening_arr):
            raise ValueError("expected finite scalar gripper opening")
        opening_value = float(opening_arr)
        if not 0.0 <= opening_value <= 1.0:
            raise ValueError("gripper opening outside normalized measured range [0, 1]")
        self.data.qpos[:6] = joints
        driver = np.interp(opening_value, [0.0, 1.0], self.driver_range)
        self._set_driver(max(self.first_contact, driver))

    def _pad_gap(self):
        left, right = (self.data.geom(f"gripper/{s}_pad1") for s in ("left", "right"))
        normal = -left.xmat.reshape(3, 3)[:, 2]
        return float(
            normal @ (right.xpos - left.xpos)
            - sum(self.model.geom(f"gripper/{s}_pad1").size[2] for s in ("left", "right"))
        )

    @property
    def aperture(self):
        return max(0.0, self._pad_gap())

    def _set_driver(self, driver):
        import mujoco

        sides = {}
        for side in ("left", "right"):
            sides[side] = {
                suffix: self.model.joint(f"gripper/{side}_{suffix}_joint").qposadr[0]
                for suffix in ("driver", "spring_link", "coupler", "follower")
            }
            self.data.qpos[sides[side]["driver"]] = driver

        coupled_suffixes = ("spring_link", "coupler", "follower")
        right_joint_ids = [
            self.model.joint(f"gripper/right_{suffix}_joint").id for suffix in coupled_suffixes
        ]
        lower = np.array([self.model.jnt_range[joint_id, 0] for joint_id in right_joint_ids], dtype=float)
        upper = np.array([self.model.jnt_range[joint_id, 1] for joint_id in right_joint_ids], dtype=float)

        def equality_residual(unknowns):
            for side in ("left", "right"):
                for suffix, value in zip(coupled_suffixes, unknowns, strict=False):
                    self.data.qpos[sides[side][suffix]] = value
            mujoco.mj_forward(self.model, self.data)
            return self.data.efc_pos[: self.data.ne].copy()

        x0 = np.clip(np.array([driver, 0.0, -driver], dtype=float), lower, upper)
        solution = least_squares(equality_residual, x0, bounds=(lower, upper))
        if not solution.success:
            raise RuntimeError(f"gripper equality-constraint solve failed: {solution.message}")
        for side in ("left", "right"):
            for suffix, value in zip(coupled_suffixes, solution.x, strict=False):
                self.data.qpos[sides[side][suffix]] = value
        mujoco.mj_forward(self.model, self.data)

    def set_fixture(self, pose):
        """Place the reference fixture mesh at a full world pose for inverse rendering."""
        import mujoco

        pose = np.asarray(pose, dtype=float)
        if pose.shape != (4, 4):
            raise ValueError("fixture pose must be 4x4")
        mid = self.fixture_mocap
        self.data.mocap_pos[mid] = pose[:3, 3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, pose[:3, :3].reshape(9))
        self.data.mocap_quat[mid] = quat
        mujoco.mj_forward(self.model, self.data)

    def camera(self, view):
        cid = self.model.camera(view).id
        f = 180 / np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2)
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = self.data.cam_xpos[cid]
        return np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1]]), T

    def render(self, view, side):
        import mujoco

        if view != "wrist":
            cid = self.model.camera(view).id
            self.model.cam_pos[cid] = side[view][:3, 3]
            R = side[view][:3, :3] @ np.diag([1, -1, -1])
            self.model.cam_quat[cid] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
            mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=view)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=view)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        table = seg[:, :, 0] == self.model.geom("footprint").id
        geom_id = seg[:, :, 0]
        fixture = np.isin(geom_id, list(self.fixture_ids))
        valid = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & ~table & ~fixture
        return np.where(valid, depth, 0), table

    def render_fixture(self, view, side, fixture_pose):
        """Visible cyan-fixture silhouette under a candidate camera and fixture pose."""
        import mujoco

        self.set_fixture(fixture_pose)
        if view != "wrist":
            cid = self.model.camera(view).id
            self.model.cam_pos[cid] = side[view][:3, 3]
            R = side[view][:3, :3] @ np.diag([1, -1, -1])
            self.model.cam_quat[cid] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
            mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=view)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=view)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        mask = seg[:, :, 0] == self.fixture_geom
        return np.where(mask, depth, 0), mask

    def render_occluders(self, view, side, fixture_pose):
        """Visible robot-arm + cyan-fixture depth and arm-only mask under a candidate camera and fixture pose."""
        import mujoco

        self.set_fixture(fixture_pose)
        if view != "wrist":
            cid = self.model.camera(view).id
            self.model.cam_pos[cid] = side[view][:3, 3]
            R = side[view][:3, :3] @ np.diag([1, -1, -1])
            self.model.cam_quat[cid] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
            mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=view)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=view)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        table = seg[:, :, 0] == self.model.geom("footprint").id
        geom_id = seg[:, :, 0]
        fixture = np.isin(geom_id, list(self.fixture_ids))
        is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        occ_valid = is_geom & ~table
        arm_mask = is_geom & ~table & ~fixture
        return np.where(occ_valid, depth, 0), arm_mask

    def close(self):
        self.renderer.close()
