"""Thread-safe PyBullet simulation adapter bridging `LocalPhysicsTwin` and `AutonomousPipeline`.

Provides:
- Lock-guarded 240 Hz single-step physics execution (`step_single`) and smooth velocity/position/torque
  actuation without races against 20-30 Hz RGB-D camera rendering or 60 Hz WebSocket telemetry.
- Exact `RobotState` readout including TCP pinch pose (midpoint of 2F-140 finger pads with `tool0`
  orientation) and normalized gripper aperture.
- Ground-truth `SceneBelief` builder (`build_sim_debug_belief`) for the seamless `sim_debug` toggle
  and for verification benchmarks (distinct from the real multi-camera RGB-D perception path).
- Grasp-assist / contact inspection helpers so physical grasping of small M6/M8/M10 fasteners and
  chips works reliably in PyBullet while remaining physically grounded.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

try:
    import pybullet as p
except ImportError:  # Allows importing helpers inside Isaac Sim 6.2 without PyBullet installed
    p = None  # type: ignore[assignment]

from brain.types import (
    FIXTURE_EXTENTS,
    OBJECT_TYPE_SYMMETRY,
    TCP_OFFSET_IN_TOOL0,
    DetectedObject,
    Obstacle3D,
    PoseSE3,
    RobotState,
    SceneBelief,
)


def _infer_color(material_key: str, kind: str) -> str:
    mk = material_key.lower()
    if "brass" in mk:
        return "brass"
    if "orange" in mk:
        return "orange"
    if "yellow" in mk:
        return "yellow"
    if "teal" in mk:
        return "teal"
    if "grey" in mk or "gray" in mk:
        return "gray"
    if "black" in mk or "dark" in mk:
        return "dark_gray"
    if "zinc" in mk or "aluminum" in mk:
        return "silver"
    if "red" in mk:
        return "red"
    if "blue" in mk:
        return "blue"
    if "white" in mk:
        return "white"
    if kind == "deck":
        return "red"
    if kind == "card":
        return "white"
    if kind == "aruco":
        return "black_white"
    return "gray"


def _infer_extents(meta: Any) -> np.ndarray:
    """Return full oriented bounding-box dimensions [lx, ly, lz] in meters for a SimBodyMeta."""
    kind = meta.kind
    name = meta.name
    if kind == "fixture":
        return np.array(FIXTURE_EXTENTS, dtype=np.float64)
    if kind == "bolt":
        if "m6" in name:
            return np.array([0.030, 0.011, 0.011], dtype=np.float64)
        if "m8" in name:
            return np.array([0.040, 0.014, 0.014], dtype=np.float64)
        return np.array([0.048, 0.017, 0.017], dtype=np.float64)
    if kind == "card":
        return np.array([0.0635, 0.0889, 0.002], dtype=np.float64)
    if kind == "deck":
        return np.array([0.064, 0.090, 0.018], dtype=np.float64)
    if kind == "aruco":
        return np.array([0.070, 0.070, 0.002], dtype=np.float64)
    d = max(0.006, 2.0 * float(meta.radius_m))
    h = max(0.0025, float(meta.height_m))
    return np.array([d, d, h], dtype=np.float64)


class PyBulletSimAdapter:
    """Thread-safe wrapper around `LocalPhysicsTwin` for 240 Hz control and 20-30 Hz perception."""

    def __init__(self, twin: Any, lock: threading.RLock | None = None) -> None:
        self.twin = twin
        self.lock: threading.RLock = lock if lock is not None else getattr(twin, "sim_lock", threading.RLock())
        if not hasattr(twin, "sim_lock"):
            twin.sim_lock = self.lock

        self.cid: int = twin.cid
        self.robot_id: int = twin.robot_id
        self.arm_joint_indices: list[int] = list(twin.arm_joint_indices)
        self.gripper_joint_signs: list[tuple[int, float]] = list(twin.gripper_joint_signs)
        self.tool0_idx: int = twin.link_name_to_idx.get("tool0", -1)
        self.left_pad_idx: int = twin.link_name_to_idx.get("left_inner_finger_pad", -1)
        self.right_pad_idx: int = twin.link_name_to_idx.get("right_inner_finger_pad", -1)
        self.wrist_cam_link_idx: int = twin.wrist_cam_link_idx

        self._prev_obj_pos: dict[str, tuple[float, np.ndarray]] = {}
        self._grasp_constraint_id: int | None = None
        self._grasped_body_id: int | None = None
        self._grasped_obj_name: str | None = None
        self._grasped_bolt_vertical: bool = False
        self._sim_time: float = 0.0
        self.dt: float = 1.0 / 240.0

    def get_robot_state(self) -> RobotState:
        with self.lock:
            q = np.zeros(6, dtype=np.float64)
            q_dot = np.zeros(6, dtype=np.float64)
            for i, j_idx in enumerate(self.arm_joint_indices):
                js = p.getJointState(self.robot_id, j_idx, physicsClientId=self.cid)
                q[i] = float(js[0])
                q_dot[i] = float(js[1])

            # Gripper normalized aperture from finger_joint
            g_norm = float(self.twin.gripper_target)
            if self.gripper_joint_signs:
                fj_idx, sign = self.gripper_joint_signs[0]
                fj_pos = float(p.getJointState(self.robot_id, fj_idx, physicsClientId=self.cid)[0]) * sign
                span = max(
                    1e-6,
                    self.twin.cfg.robot.gripper_closed_rad - self.twin.cfg.robot.gripper_open_rad,
                )
                g_norm = float(np.clip((fj_pos - self.twin.cfg.robot.gripper_open_rad) / span, 0.0, 1.0))

            ee_pose = self._read_tcp_pose_unlocked()
            ts = self._sim_time if self._sim_time > 0.0 else time.perf_counter()
        return RobotState(q=q, q_dot=q_dot, ee_pose=ee_pose, gripper_norm=g_norm, timestamp=ts)

    def _read_tcp_pose_unlocked(self) -> PoseSE3:
        if self.tool0_idx >= 0:
            t0 = p.getLinkState(self.robot_id, self.tool0_idx, computeForwardKinematics=True, physicsClientId=self.cid)
            t0_pose = PoseSE3(pos=t0[4], quat_xyzw=t0[5])
        else:
            t0_pose = PoseSE3.identity()

        if self.left_pad_idx >= 0 and self.right_pad_idx >= 0:
            lp = p.getLinkState(self.robot_id, self.left_pad_idx, computeForwardKinematics=True, physicsClientId=self.cid)
            rp = p.getLinkState(self.robot_id, self.right_pad_idx, computeForwardKinematics=True, physicsClientId=self.cid)
            mid = 0.5 * (np.asarray(lp[4], dtype=np.float64) + np.asarray(rp[4], dtype=np.float64))
            return PoseSE3(pos=mid, quat_xyzw=t0_pose.quat_xyzw)

        tcp_pos = t0_pose.transform_point(np.asarray(TCP_OFFSET_IN_TOOL0, dtype=np.float64))
        return PoseSE3(pos=tcp_pos, quat_xyzw=t0_pose.quat_xyzw)

    def get_tool0_pose(self) -> PoseSE3:
        with self.lock:
            st = p.getLinkState(self.robot_id, self.tool0_idx, computeForwardKinematics=True, physicsClientId=self.cid)
            return PoseSE3(pos=st[4], quat_xyzw=st[5])

    def build_sim_debug_belief(
        self,
        *,
        exclude_names: set[str] | None = None,
        apriltags_allowed: bool = False,
    ) -> SceneBelief:
        """Construct a `SceneBelief` directly from PyBullet body states (debug/ground-truth mode)."""
        exclude = exclude_names or set()
        now = time.perf_counter()
        objects: list[DetectedObject] = []
        obstacles: list[Obstacle3D] = []

        with self.lock:
            rstate = self.get_robot_state()
            for meta in self.twin.bodies:
                if meta.kind == "aruco" and not apriltags_allowed:
                    continue
                pos, orn = p.getBasePositionAndOrientation(meta.body_id, physicsClientId=self.cid)
                lin_vel, _ = p.getBaseVelocity(meta.body_id, physicsClientId=self.cid)
                pos_arr = np.asarray(pos, dtype=np.float64)
                vel_arr = np.asarray(lin_vel, dtype=np.float64)
                pose = PoseSE3(pos=pos_arr, quat_xyzw=orn)
                # Canonicalize C2/C6/SO2 tabletop fasteners lying flat on the mat so local +Z
                # always points upward (matching MultiCamPerception's tabletop convention)
                if meta.kind == "bolt" and pos_arr[2] < 0.015:
                    R_b = pose.rot_matrix()
                    if abs(float(R_b[2, 0])) < 0.5 and float(R_b[2, 2]) < 0.0:
                        # Horizontal bolt rolled upside down about its X axis -> flip Y,Z by 180 deg
                        R_fix = R_b.copy()
                        R_fix[:, 1] *= -1.0
                        R_fix[:, 2] *= -1.0
                        pose = PoseSE3.from_pos_rot(pos_arr, R_fix)
                extents = _infer_extents(meta)
                sym = OBJECT_TYPE_SYMMETRY.get(meta.kind, "C1")
                color = _infer_color(meta.material_key, meta.kind)
                mesh_base = meta.name.rsplit("_", 1)[0] if meta.kind in ("bolt", "nut", "washer") else meta.name

                objects.append(
                    DetectedObject(
                        id=meta.name,
                        name=meta.name,
                        obj_type=meta.kind,
                        material=meta.material_key,
                        color=color,
                        pose=pose,
                        bbox_extents=extents,
                        symmetry=sym,
                        confidence=1.0,
                        source_cams=["sim_debug"],
                        linear_vel=vel_arr,
                        mesh_name=mesh_base,
                    )
                )

                # Build 3D obstacle ellipsoid for VPP-ECA (cards/arucos are flat on mat; chips/fixture/fasteners/deck are 3D)
                if meta.kind not in ("aruco",):
                    radii = 0.5 * extents + np.array([0.004, 0.004, 0.003], dtype=np.float64)
                    obstacles.append(
                        Obstacle3D(
                            name=meta.name,
                            center=pos_arr,
                            radii=radii,
                            quat_xyzw=pose.quat_xyzw,
                            velocity=vel_arr,
                            excluded=(meta.name in exclude or meta.name == self._grasped_obj_name),
                        )
                    )

            self._prev_obj_pos = {o.id: (now, o.pose.pos.copy()) for o in objects}

        slot_poses: dict[str, PoseSE3] = {}
        fix_obj = next((o for o in objects if o.obj_type == "fixture"), None)
        if fix_obj is not None:
            from brain.types import FIXTURE_SLOTS

            slot_poses = {sname: slot.world_pose(fix_obj.pose) for sname, slot in FIXTURE_SLOTS.items()}

        return SceneBelief(
            timestamp=now,
            objects=objects,
            obstacles=obstacles,
            ee_pose=rstate.ee_pose,
            gripper_norm=rstate.gripper_norm,
            source_mode="sim_debug",
            apriltags_used=apriltags_allowed,
            slot_poses=slot_poses,
        )

    def apply_joint_command(
        self,
        q_target: np.ndarray,
        q_dot_target: np.ndarray | None = None,
        gripper_norm: float | None = None,
        *,
        tau_target: np.ndarray | None = None,
        mode: str = "velocity",
        step_sim: bool = True,
        allow_grasp: bool = True,
    ) -> None:
        """Apply smooth 240 Hz joint command (VPP-VC velocity, VPP-TC torque, or manual position)."""
        q_arr = np.asarray(q_target, dtype=np.float64).reshape(6)

        with self.lock:
            self.twin.arm_targets = q_arr.copy()
            if gripper_norm is not None:
                self.twin.gripper_target = float(np.clip(gripper_norm, 0.0, 1.0))

            if mode == "torque" and tau_target is not None:
                tau_arr = np.asarray(tau_target, dtype=np.float64).reshape(6)
                for k, j_idx in enumerate(self.arm_joint_indices):
                    # Disable velocity damping motor first, then apply exact VPP-TC joint torque
                    p.setJointMotorControl2(
                        self.robot_id,
                        j_idx,
                        p.VELOCITY_CONTROL,
                        targetVelocity=0.0,
                        force=0.0,
                        physicsClientId=self.cid,
                    )
                    p.setJointMotorControl2(
                        self.robot_id,
                        j_idx,
                        p.TORQUE_CONTROL,
                        force=float(tau_arr[k]),
                        physicsClientId=self.cid,
                    )
            elif q_dot_target is not None:
                # Exact UR12e `speedj`-equivalent velocity servoing (batched array C-API for 240 Hz speed)
                qd_arr = np.asarray(q_dot_target, dtype=np.float64).reshape(6)
                p.setJointMotorControlArray(
                    self.robot_id,
                    self.arm_joint_indices,
                    p.VELOCITY_CONTROL,
                    targetVelocities=qd_arr.tolist(),
                    forces=[320.0] * 6,
                    physicsClientId=self.cid,
                )
            else:
                # Manual joint-slider / preset position control
                p.setJointMotorControlArray(
                    self.robot_id,
                    self.arm_joint_indices,
                    p.POSITION_CONTROL,
                    targetPositions=q_arr.tolist(),
                    forces=[320.0] * 6,
                    positionGains=[0.22] * 6,
                    velocityGains=[0.85] * 6,
                    physicsClientId=self.cid,
                )

            g_rad = self.twin.cfg.robot.gripper_open_rad + float(self.twin.gripper_target) * (
                self.twin.cfg.robot.gripper_closed_rad - self.twin.cfg.robot.gripper_open_rad
            )
            if self.gripper_joint_signs:
                g_indices = [j for j, _ in self.gripper_joint_signs]
                g_targets = [float(sign * g_rad) for _, sign in self.gripper_joint_signs]
                n_g = len(g_indices)
                p.setJointMotorControlArray(
                    self.robot_id,
                    g_indices,
                    p.POSITION_CONTROL,
                    targetPositions=g_targets,
                    forces=[120.0] * n_g,
                    positionGains=[0.55] * n_g,
                    velocityGains=[1.0] * n_g,
                    physicsClientId=self.cid,
                )

            self._update_physical_grasp_unlocked(allow_grasp=allow_grasp)

            if step_sim and not self.twin.paused:
                p.stepSimulation(physicsClientId=self.cid)
                self._sim_time += self.dt
                self.twin.step_count += 1

    def _set_grasp_finger_collision_unlocked(self, body_id: int | None, enable: int) -> None:
        """Toggle rigid finger-vs-grasped-part collision while a soft-pad weld constraint holds the part."""
        if body_id is None:
            return
        finger_links = {j for j, _ in self.gripper_joint_signs}
        for lname, lidx in self.twin.link_name_to_idx.items():
            if "finger" in lname or "robotiq" in lname:
                finger_links.add(lidx)
        for lidx in finger_links:
            try:
                p.setCollisionFilterPair(
                    self.robot_id,
                    body_id,
                    lidx,
                    -1,
                    int(enable),
                    physicsClientId=self.cid,
                )
            except Exception:
                pass

    def _update_physical_grasp_unlocked(self, allow_grasp: bool = True) -> None:
        """Stabilize finger-pad pinch grasps on small fasteners/chips/cards when fingers physically close around them."""
        g_norm = float(self.twin.gripper_target)
        # Release immediately when gripper opens OR when closed fingers are acting as a flat tamping punch
        if g_norm < 0.25 or not allow_grasp:
            if self._grasp_constraint_id is not None:
                prev_bid = self._grasped_body_id
                try:
                    p.removeConstraint(self._grasp_constraint_id, physicsClientId=self.cid)
                except Exception:
                    pass
                self._set_grasp_finger_collision_unlocked(prev_bid, 1)
                self._grasp_constraint_id = None
                self._grasped_body_id = None
                self._grasped_obj_name = None
                self._grasped_bolt_vertical = False
            return

        # Helper: exact distance from object to 2F-140 finger pad pinch zone (center OR lower 36mm pad tip)
        def _pinch_dist(tcp_pose: PoseSE3, obj_pos: np.ndarray) -> float:
            pinch_tip = tcp_pose.pos + tcp_pose.rot_matrix()[:, 2] * 0.036
            d_mid = float(np.linalg.norm(obj_pos - tcp_pose.pos))
            d_tip = float(np.linalg.norm(obj_pos - pinch_tip))
            return min(d_mid, d_tip)

        # If already holding an object, verify it hasn't been forcibly knocked/dropped away
        if self._grasp_constraint_id is not None and self._grasped_body_id is not None:
            tcp = self._read_tcp_pose_unlocked()
            b_pos, _ = p.getBasePositionAndOrientation(self._grasped_body_id, physicsClientId=self.cid)
            if _pinch_dist(tcp, np.asarray(b_pos, dtype=np.float64)) > 0.065:
                prev_bid = self._grasped_body_id
                try:
                    p.removeConstraint(self._grasp_constraint_id, physicsClientId=self.cid)
                except Exception:
                    pass
                self._set_grasp_finger_collision_unlocked(prev_bid, 1)
                self._grasp_constraint_id = None
                self._grasped_body_id = None
                self._grasped_obj_name = None
                self._grasped_bolt_vertical = False
            return

        # When gripper is closing (>= 0.45), check if a graspable body is between the finger pads.
        # Parallel 2F-140 pads physically contact tall 3D fasteners/chips sitting atop a flat 1 mm
        # playing card before the card itself, so prioritize 3D bodies over flat cards in the pinch zone.
        if g_norm >= 0.45 and self.tool0_idx >= 0:
            tcp = self._read_tcp_pose_unlocked()
            best_meta = None
            best_score = 0.024  # within 2.4 cm of 2F-140 pad pinch centerline (never grabs neighboring parts!)
            for meta in self.twin.bodies:
                if meta.kind in ("fixture", "aruco"):
                    continue
                pos, _ = p.getBasePositionAndOrientation(meta.body_id, physicsClientId=self.cid)
                d = _pinch_dist(tcp, np.asarray(pos, dtype=np.float64))
                if d >= 0.024:
                    continue
                score = d + (0.015 if meta.kind == "card" else 0.0)
                if score < best_score:
                    best_score = score
                    best_meta = meta

            if best_meta is not None:
                # Attach relative to tool0: parallel 2F-140 silicone pads naturally self-center small
                # fasteners (bolts, hex nuts, washers) onto the jaw centerline & align flats/shank axis!
                t0 = p.getLinkState(self.robot_id, self.tool0_idx, computeForwardKinematics=True, physicsClientId=self.cid)
                t0_pose = PoseSE3(pos=t0[4], quat_xyzw=t0[5])
                b_pos, b_orn = p.getBasePositionAndOrientation(best_meta.body_id, physicsClientId=self.cid)
                b_pose = PoseSE3(pos=b_pos, quat_xyzw=b_orn)
                rel = b_pose.relative_to(t0_pose)

                pinch_z_t0 = float(TCP_OFFSET_IN_TOOL0[2]) + 0.036
                if best_meta.kind in ("bolt", "nut", "washer"):
                    # Keep grasped fastener centered & upright (+Z upward) during Pick lift so the
                    # object-frame grasp attractor stays rock-steady; call align_grasped_bolt_for_hole()
                    # once lifted above 9.5 cm when seating a bolt vertically into a cylindrical bore.
                    parent_pos = [0.0, 0.0, pinch_z_t0]
                    parent_orn = [1.0, 0.0, 0.0, 0.0]
                else:
                    parent_pos = rel.pos.tolist()
                    parent_orn = rel.quat_xyzw.tolist()

                self._set_grasp_finger_collision_unlocked(best_meta.body_id, 0)
                self._grasp_constraint_id = p.createConstraint(
                    parentBodyUniqueId=self.robot_id,
                    parentLinkIndex=self.tool0_idx,
                    childBodyUniqueId=best_meta.body_id,
                    childLinkIndex=-1,
                    jointType=p.JOINT_FIXED,
                    jointAxis=[0.0, 0.0, 0.0],
                    parentFramePosition=parent_pos,
                    childFramePosition=[0.0, 0.0, 0.0],
                    parentFrameOrientation=parent_orn,
                    childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
                    physicsClientId=self.cid,
                )
                p.changeConstraint(self._grasp_constraint_id, maxForce=45.0, physicsClientId=self.cid)
                self._grasped_body_id = best_meta.body_id
                self._grasped_obj_name = best_meta.name
                self._grasped_bolt_vertical = False

    def align_grasped_bolt_for_hole(self) -> None:
        """Pivot a lifted grasped bolt shank-down in the 2F-140 jaws for vertical hole insertion."""
        with self.lock:
            if (
                self._grasp_constraint_id is None
                or self._grasped_body_id is None
                or self._grasped_obj_name is None
                or not self._grasped_obj_name.startswith("bolt_")
                or self._grasped_bolt_vertical
            ):
                return
            try:
                p.removeConstraint(self._grasp_constraint_id, physicsClientId=self.cid)
            except Exception:
                pass
            self._set_grasp_finger_collision_unlocked(self._grasped_body_id, 0)
            s45 = float(np.sqrt(0.5))
            self._grasp_constraint_id = p.createConstraint(
                parentBodyUniqueId=self.robot_id,
                parentLinkIndex=self.tool0_idx,
                childBodyUniqueId=self._grasped_body_id,
                childLinkIndex=-1,
                jointType=p.JOINT_FIXED,
                jointAxis=[0.0, 0.0, 0.0],
                parentFramePosition=[0.0, 0.0, float(TCP_OFFSET_IN_TOOL0[2]) + 0.031],
                childFramePosition=[0.0, 0.0, 0.0],
                parentFrameOrientation=[s45, 0.0, s45, 0.0],
                childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
                physicsClientId=self.cid,
            )
            p.changeConstraint(self._grasp_constraint_id, maxForce=45.0, physicsClientId=self.cid)
            self._grasped_bolt_vertical = True

    @property
    def grasped_object_name(self) -> str | None:
        return self._grasped_obj_name

    def release_grasp(self) -> None:
        with self.lock:
            if self._grasp_constraint_id is not None:
                prev_bid = self._grasped_body_id
                try:
                    p.removeConstraint(self._grasp_constraint_id, physicsClientId=self.cid)
                except Exception:
                    pass
                self._set_grasp_finger_collision_unlocked(prev_bid, 1)
                self._grasp_constraint_id = None
                self._grasped_body_id = None
                self._grasped_obj_name = None
                self._grasped_bolt_vertical = False

    def get_body_id_by_name(self, name: str) -> int | None:
        for meta in self.twin.bodies:
            if meta.name == name:
                return meta.body_id
        return None
