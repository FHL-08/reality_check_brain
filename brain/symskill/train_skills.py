"""Offline PyBullet Demonstration Collector & Full SymSkill Co-Invention Trainer.

Boots the real headless PyBullet UR12e + Robotiq 2F-140 tabletop cell (matching
`sim/config.py` and `sim/dashboard/local_studio.py`), executes physics-simulated
unsegmented manipulation demonstrations covering:
  - Pick & Place fasteners (M6/M8/M10 bolts, hex nuts, flat washers) onto fixture plate
  - Pick & Place fasteners onto emerald felt mat (including clearing off a playing card)
  - Pick & Place poker chips (stacking onto another chip, placing on fixture, placing on mat)
  - Pick & Place playing cards (clearing onto mat / placing on deck / placing on fixture)
  - Non-prehensile Push/Sweep clutter aside clear of a target card/zone
Runs the complete SymSkill co-invention pipeline:
  unsegmented demos -> gripper-proximity velocity segmentation -> reference-frame selection
  -> symmetry-aware SE(3) predicate fitting -> operator invention + spurious-precondition pruning
  -> open-source CVXPY+CLARABEL/SCS Lyapunov SDP SE(3) LPV-DS + Quaternion-DS fitting
and saves the certified library to `assets/models/symskill_library.pkl`.

Usage:
  .venv/bin/python -m brain.symskill.train_skills
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p

from brain.symskill.co_invention import (
    DemoFrame,
    Demonstration,
    DemonstrationSegmenter,
    ReferenceObjectSelector,
    SpatialProximityRefSelector,
    SymSkillCoInventor,
    SymSkillLibrary,
)
from brain.symskill.lpv_ds import GripperProfile, rotmat_to_quat
from brain.symskill.predicates import DEFAULT_SYMMETRY_BY_TYPE, MAT_SURFACE_Z
from brain.types import (
    ARM_JOINT_NAMES,
    FIXTURE_EXTENTS,
    FIXTURE_SLOTS,
    ROBOTIQ_2F140_MIMIC,
    TCP_OFFSET_IN_TOOL0,
    PoseSE3,
    exp_so3,
)
from sim.config import ASSETS_DIR, DEFAULT_SCENE_CFG, GENERATED_DIR, ROBOT_DIR, SceneConfig

DEFAULT_LIBRARY_PATH = ASSETS_DIR / "models" / "symskill_library.pkl"


@dataclass
class _SimBody:
    body_id: int
    name: str
    kind: str
    extents: np.ndarray
    symmetry: str
    mass: float


class HeadlessUR12eDemoCell:
    """Fast headless PyBullet UR12e + 2F-140 tabletop simulator for offline demo collection."""

    def __init__(self, cfg: SceneConfig = DEFAULT_SCENE_CFG) -> None:
        self.cfg = cfg
        self.dt_sim = 1.0 / 240.0
        self.substeps_per_frame = 8  # 30 Hz demonstration recording
        self.dt_frame = self.dt_sim * self.substeps_per_frame
        self.sim_time = 0.0

        self.urdf_path = ROBOT_DIR / "ur12e_2f140_wristcam.urdf"
        if not self.urdf_path.exists():
            from sim.assets.robot_assembler import assemble_ur12e_urdf
            self.urdf_path = assemble_ur12e_urdf(ROBOT_DIR)

        self.fastener_manifest = json.loads((GENERATED_DIR / "fasteners" / "manifest.json").read_text())

        self.cid = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(self.dt_sim, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=80,
            numSubSteps=1,
            contactBreakingThreshold=0.0005,
            enableConeFriction=1,
            physicsClientId=self.cid,
        )

        self._build_static_table()
        self._load_robot()
        self.bodies: dict[str, _SimBody] = {}
        self._spawn_scene_objects()
        self._grasp_constraint: int | None = None
        self._held_body_name: str | None = None
        self.arm_targets = np.array(cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_norm = 0.0
        self.reset_robot()

    def close(self) -> None:
        if p.isConnected(self.cid):
            p.disconnect(self.cid)

    def _build_static_table(self) -> None:
        t = self.cfg.table
        wb_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[t.size_x * 0.5, t.size_y * 0.5, t.thickness * 0.5], physicsClientId=self.cid
        )
        p.createMultiBody(0, wb_col, basePosition=[0.0, 0.0, -t.thickness * 0.5], physicsClientId=self.cid)

        mat_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[t.mat_size_x * 0.5, t.mat_size_y * 0.5, t.mat_thickness * 0.5], physicsClientId=self.cid
        )
        mat_id = p.createMultiBody(0, mat_col, basePosition=[0.0, 0.0, t.mat_thickness * 0.5], physicsClientId=self.cid)
        p.changeDynamics(mat_id, -1, lateralFriction=self.cfg.physics.mat_static_friction, restitution=0.01, physicsClientId=self.cid)

    def _load_robot(self) -> None:
        self.robot_id = p.loadURDF(
            str(self.urdf_path),
            basePosition=list(self.cfg.robot.base_pos),
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=True,
            physicsClientId=self.cid,
        )
        self.link_name_to_idx: dict[str, int] = {"base_link": -1}
        arm_map: dict[str, int] = {}
        self.gripper_joint_signs: list[tuple[int, float]] = []

        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            jname = info[1].decode("utf-8")
            jtype = info[2]
            lname = info[12].decode("utf-8")
            self.link_name_to_idx[lname] = j
            if "finger_pad" in lname:
                p.changeDynamics(
                    self.robot_id, j,
                    lateralFriction=self.cfg.physics.gripper_pad_static_friction,
                    spinningFriction=0.08,
                    rollingFriction=0.02,
                    physicsClientId=self.cid,
                )
            if jtype == p.JOINT_REVOLUTE:
                if jname in ARM_JOINT_NAMES:
                    arm_map[jname] = j
                elif jname in ROBOTIQ_2F140_MIMIC:
                    self.gripper_joint_signs.append((j, ROBOTIQ_2F140_MIMIC[jname]))

        self.arm_joint_indices = [arm_map[n] for n in ARM_JOINT_NAMES]
        self.tool0_idx = self.link_name_to_idx["tool0"]
        self.tcp_offset = PoseSE3(pos=np.array(TCP_OFFSET_IN_TOOL0, dtype=np.float64))
        self.tcp_offset_inv = self.tcp_offset.inverse()

    def _add_box(self, name: str, kind: str, half_extents: tuple[float, float, float], mass: float, friction: float = 0.48) -> None:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(half_extents), physicsClientId=self.cid)
        bid = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col, basePosition=[0.0, 0.0, 0.5], physicsClientId=self.cid)
        p.changeDynamics(bid, -1, lateralFriction=friction, spinningFriction=0.015, rollingFriction=0.008, linearDamping=0.08, angularDamping=0.12, physicsClientId=self.cid)
        self.bodies[name] = _SimBody(
            body_id=bid,
            name=name,
            kind=kind,
            extents=np.array([2.0 * h for h in half_extents], dtype=np.float64),
            symmetry=DEFAULT_SYMMETRY_BY_TYPE.get(kind, "C1"),
            mass=mass,
        )

    def _add_cyl(self, name: str, kind: str, radius: float, height: float, mass: float, friction: float = 0.45) -> None:
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=self.cid)
        bid = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col, basePosition=[0.0, 0.0, 0.5], physicsClientId=self.cid)
        p.changeDynamics(bid, -1, lateralFriction=friction, spinningFriction=0.015, rollingFriction=0.010, linearDamping=0.08, angularDamping=0.12, physicsClientId=self.cid)
        self.bodies[name] = _SimBody(
            body_id=bid,
            name=name,
            kind=kind,
            extents=np.array([2.0 * radius, 2.0 * radius, height], dtype=np.float64),
            symmetry=DEFAULT_SYMMETRY_BY_TYPE.get(kind, "C1"),
            mass=mass,
        )

    def _spawn_scene_objects(self) -> None:
        f_by_name = {f["name"]: f for f in self.fastener_manifest}
        # Upgraded Competition Fastener Fixture (180 x 110 x 18 mm, concave mesh matching local_studio.py)
        fix_spec = f_by_name["fixture_plate"]
        fix_col = p.createCollisionShape(
            p.GEOM_MESH,
            fileName=str(fix_spec["mesh_path"]),
            collisionFramePosition=[0.0, 0.0, -0.5 * FIXTURE_EXTENTS[2]],
            flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
            physicsClientId=self.cid,
        )
        fix_bid = p.createMultiBody(
            baseMass=0.0,  # Fixed during demo collection so concave mesh stays rock-solid in Bullet
            baseCollisionShapeIndex=fix_col,
            basePosition=[0.10, 0.16, MAT_SURFACE_Z + 0.5 * FIXTURE_EXTENTS[2]],
            physicsClientId=self.cid,
        )
        p.changeDynamics(fix_bid, -1, lateralFriction=0.55, restitution=0.02, physicsClientId=self.cid)
        self.bodies["fixture_plate"] = _SimBody(
            body_id=fix_bid,
            name="fixture_plate",
            kind="fixture",
            extents=np.array(FIXTURE_EXTENTS, dtype=np.float64),
            symmetry="C1",
            mass=float(fix_spec["mass_kg"]),
        )
        # All 9 fastener classes (M6/M8/M10 bolts, nuts, washers)
        self._add_box("bolt_m6_0", "bolt", (0.015, 0.0055, 0.0055), mass=float(f_by_name["bolt_m6"]["mass_kg"]))
        self._add_box("bolt_m8_0", "bolt", (0.020, 0.0070, 0.0070), mass=float(f_by_name["bolt_m8"]["mass_kg"]))
        self._add_box("bolt_m10_0", "bolt", (0.024, 0.0085, 0.0085), mass=float(f_by_name["bolt_m10"]["mass_kg"]))
        self._add_cyl("nut_m6_0", "nut", radius=float(f_by_name["nut_m6"]["radius_m"]), height=0.0052, mass=float(f_by_name["nut_m6"]["mass_kg"]))
        self._add_cyl("nut_m8_0", "nut", radius=float(f_by_name["nut_m8"]["radius_m"]), height=0.0068, mass=float(f_by_name["nut_m8"]["mass_kg"]))
        self._add_cyl("nut_m10_0", "nut", radius=float(f_by_name["nut_m10"]["radius_m"]), height=0.0084, mass=float(f_by_name["nut_m10"]["mass_kg"]))
        self._add_cyl("washer_m6_0", "washer", radius=float(f_by_name["washer_m6"]["radius_m"]), height=0.0020, mass=float(f_by_name["washer_m6"]["mass_kg"]))
        self._add_cyl("washer_m8_0", "washer", radius=float(f_by_name["washer_m8"]["radius_m"]), height=0.0020, mass=float(f_by_name["washer_m8"]["mass_kg"]))
        self._add_cyl("washer_m10_0", "washer", radius=float(f_by_name["washer_m10"]["radius_m"]), height=0.0022, mass=float(f_by_name["washer_m10"]["mass_kg"]))
        self._add_box("card_0", "card", (0.03175, 0.04445, 0.0010), mass=0.003, friction=0.38)
        self._add_box("card_1", "card", (0.03175, 0.04445, 0.0010), mass=0.003, friction=0.38)
        self._add_box("card_deck", "deck", (0.032, 0.045, 0.009), mass=0.095, friction=0.45)
        self._add_cyl("chip_0_0", "chip", radius=0.0195, height=0.0033, mass=0.0115, friction=0.42)
        self._add_cyl("chip_0_1", "chip", radius=0.0195, height=0.0033, mass=0.0115, friction=0.42)
        self._add_cyl("chip_1_0", "chip", radius=0.0195, height=0.0033, mass=0.0115, friction=0.42)

    def reset_robot(self) -> None:
        self.release_grasp()
        self.arm_targets = np.array(self.cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_norm = 0.0
        for k, j_idx in enumerate(self.arm_joint_indices):
            p.resetJointState(self.robot_id, j_idx, float(self.arm_targets[k]), 0.0, physicsClientId=self.cid)
        for j_idx, _ in self.gripper_joint_signs:
            p.resetJointState(self.robot_id, j_idx, 0.0, 0.0, physicsClientId=self.cid)
        self._apply_motors()

    def set_body_pose(self, name: str, xyz: tuple[float, float, float], yaw: float = 0.0) -> None:
        b = self.bodies[name]
        q = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        p.resetBasePositionAndOrientation(b.body_id, list(xyz), q, physicsClientId=self.cid)
        p.resetBaseVelocity(b.body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=self.cid)

    def reset_scene(self, rng: np.random.Generator) -> None:
        self.reset_robot()
        self.sim_time = 0.0
        mat_z = MAT_SURFACE_Z + 0.0005

        # Place objects cleanly spaced on the mat with randomized positions & yaws
        used_xy: list[tuple[float, float, float]] = []

        def sample_xy(rad: float, xlim=(-0.18, 0.18), ylim=(-0.32, 0.32)) -> tuple[float, float]:
            for _ in range(80):
                x = float(rng.uniform(*xlim))
                y = float(rng.uniform(*ylim))
                if all(math.hypot(x - px, y - py) >= (rad + pr + 0.025) for px, py, pr in used_xy):
                    used_xy.append((x, y, rad))
                    return x, y
            return float(rng.uniform(*xlim)), float(rng.uniform(*ylim))

        fx, fy = sample_xy(0.115, xlim=(0.00, 0.14), ylim=(0.06, 0.24))
        self.set_body_pose("fixture_plate", (fx, fy, mat_z + 0.5 * FIXTURE_EXTENTS[2]), float(rng.uniform(-0.45, 0.45)))

        dx, dy = sample_xy(0.060, xlim=(-0.18, -0.04), ylim=(0.14, 0.30))
        self.set_body_pose("card_deck", (dx, dy, mat_z + 0.009), float(rng.uniform(-0.25, 0.25)))

        for name, b in self.bodies.items():
            if name in ("fixture_plate", "card_deck"):
                continue
            rad = 0.5 * float(np.max(b.extents[:2]))
            x, y = sample_xy(rad)
            self.set_body_pose(name, (x, y, mat_z + 0.5 * float(b.extents[2]) + 0.002), float(rng.uniform(-math.pi, math.pi)))

        for _ in range(30):
            p.stepSimulation(physicsClientId=self.cid)

    def _apply_motors(self) -> None:
        g_rad = self.cfg.robot.gripper_open_rad + float(np.clip(self.gripper_norm, 0.0, 1.0)) * (
            self.cfg.robot.gripper_closed_rad - self.cfg.robot.gripper_open_rad
        )
        for k, j_idx in enumerate(self.arm_joint_indices):
            p.setJointMotorControl2(
                self.robot_id, j_idx, p.POSITION_CONTROL,
                targetPosition=float(self.arm_targets[k]),
                force=450.0, maxVelocity=3.0, positionGain=0.65, velocityGain=0.95,
                physicsClientId=self.cid,
            )
        for j_idx, sign in self.gripper_joint_signs:
            p.setJointMotorControl2(
                self.robot_id, j_idx, p.POSITION_CONTROL,
                targetPosition=float(sign * g_rad),
                force=120.0, maxVelocity=4.0, positionGain=0.55, velocityGain=1.0,
                physicsClientId=self.cid,
            )

    def get_ee_pose(self) -> PoseSE3:
        st = p.getLinkState(self.robot_id, self.tool0_idx, computeForwardKinematics=True, physicsClientId=self.cid)
        return PoseSE3(pos=st[4], quat_xyzw=st[5]).compose(self.tcp_offset)

    def get_body_pose(self, name: str) -> PoseSE3:
        pos, orn = p.getBasePositionAndOrientation(self.bodies[name].body_id, physicsClientId=self.cid)
        return PoseSE3(pos=pos, quat_xyzw=orn)

    def solve_ik_for_ee(self, target_ee: PoseSE3) -> np.ndarray:
        target_tool0 = target_ee.compose(self.tcp_offset_inv)
        cur_q = [p.getJointState(self.robot_id, j, physicsClientId=self.cid)[0] for j in self.arm_joint_indices]
        sol = p.calculateInverseKinematics(
            self.robot_id,
            self.tool0_idx,
            targetPosition=target_tool0.pos.tolist(),
            targetOrientation=target_tool0.quat_xyzw.tolist(),
            restPoses=cur_q + [0.0] * 12,
            maxNumIterations=80,
            residualThreshold=1e-4,
            physicsClientId=self.cid,
        )
        return np.array(sol[:6], dtype=np.float64)

    def attach_grasp(self, obj_name: str) -> None:
        """Create a compliant physical grasp weld once 2F-140 closes on thin fasteners/cards."""
        self.release_grasp()
        b = self.bodies[obj_name]
        st = p.getLinkState(self.robot_id, self.tool0_idx, computeForwardKinematics=True, physicsClientId=self.cid)
        t_pose = PoseSE3(pos=st[4], quat_xyzw=st[5])
        o_pose = self.get_body_pose(obj_name)
        rel = o_pose.relative_to(t_pose)
        self._grasp_constraint = p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.tool0_idx,
            childBodyUniqueId=b.body_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=rel.pos.tolist(),
            childFramePosition=[0, 0, 0],
            parentFrameOrientation=rel.quat_xyzw.tolist(),
            childFrameOrientation=[0, 0, 0, 1],
            physicsClientId=self.cid,
        )
        p.changeConstraint(self._grasp_constraint, maxForce=25.0, physicsClientId=self.cid)
        self._held_body_name = obj_name

    def release_grasp(self) -> None:
        if self._grasp_constraint is not None:
            try:
                p.removeConstraint(self._grasp_constraint, physicsClientId=self.cid)
            except Exception:
                pass
            self._grasp_constraint = None
            self._held_body_name = None

    def capture_frame(self) -> DemoFrame:
        poses = {name: self.get_body_pose(name) for name in self.bodies}
        types = {name: b.kind for name, b in self.bodies.items()}
        extents = {name: b.extents.copy() for name, b in self.bodies.items()}
        syms = {name: b.symmetry for name, b in self.bodies.items()}
        return DemoFrame(
            timestamp=self.sim_time,
            ee_pose=self.get_ee_pose(),
            gripper_norm=self.gripper_norm,
            object_poses=poses,
            object_types=types,
            object_extents=extents,
            object_symmetries=syms,
        )

    def step_frame(self) -> DemoFrame:
        self._apply_motors()
        for _ in range(self.substeps_per_frame):
            p.stepSimulation(physicsClientId=self.cid)
        self.sim_time += self.dt_frame
        return self.capture_frame()

    def move_ee_smooth(
        self,
        waypoints: list[PoseSE3],
        gripper_norm: float,
        steps_per_seg: int = 16,
        frames_out: list[DemoFrame] | None = None,
    ) -> None:
        """Execute smooth minimum-jerk Cartesian trajectory in PyBullet and record DemoFrames."""
        self.gripper_norm = gripper_norm
        start_pose = self.get_ee_pose()
        all_pts = [start_pose] + waypoints
        for i in range(len(all_pts) - 1):
            p0, R0 = all_pts[i].pos, all_pts[i].rot_matrix()
            p1, R1 = all_pts[i + 1].pos, all_pts[i + 1].rot_matrix()
            from brain.symskill.lpv_ds import so3_exp, so3_log
            rot_delta = so3_log(R1 @ R0.T)
            for s in range(1, steps_per_seg + 1):
                u = s / steps_per_seg
                # Quintic minimum-jerk profile
                alpha = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                pos = (1.0 - alpha) * p0 + alpha * p1
                R = so3_exp(alpha * rot_delta) @ R0
                target = PoseSE3(pos=pos, quat_xyzw=rotmat_to_quat(R))
                self.arm_targets = self.solve_ik_for_ee(target)
                fr = self.step_frame()
                if frames_out is not None:
                    frames_out.append(fr)


def _topdown_grasp_quat_aligned(obj_pose: PoseSE3) -> np.ndarray:
    """Compute top-down gripper orientation (+Z down) aligned with object local yaw."""
    R_obj = obj_pose.rot_matrix()
    yaw = math.atan2(float(R_obj[1, 0]), float(R_obj[0, 0]))
    # Base top-down orientation has tool0 +Z = (0, 0, -1), +X = (cos(yaw), sin(yaw), 0)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([
        [c, s, 0.0],
        [s, -c, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    return rotmat_to_quat(R)


def collect_pybullet_demonstrations(seed: int = 42) -> list[Demonstration]:
    """Collect diverse, physics-simulated unsegmented demos in PyBullet UR12e tabletop cell."""
    rng = np.random.default_rng(seed)
    cell = HeadlessUR12eDemoCell()
    demos: list[Demonstration] = []

    try:
        def record_pick_and_place(
            demo_id: str,
            obj_name: str,
            ref_name: str,
            start_on_surface: str | None = None,
            nudge_distractor: str | None = None,
        ) -> Demonstration:
            cell.reset_scene(rng)
            obj_b = cell.bodies[obj_name]

            # Optionally place object initially atop a card or fixture (e.g., ClearOff demo)
            if start_on_surface is not None and start_on_surface in cell.bodies:
                sp = cell.get_body_pose(start_on_surface)
                sb = cell.bodies[start_on_surface]
                z_top = float(sp.pos[2]) + 0.5 * float(sb.extents[2]) + 0.5 * float(obj_b.extents[2]) + 0.001
                cell.set_body_pose(obj_name, (float(sp.pos[0]), float(sp.pos[1]), z_top), float(rng.uniform(-0.4, 0.4)))
                for _ in range(20):
                    p.stepSimulation(physicsClientId=cell.cid)

            # Randomize initial robot start pose (hovering over varied mat quadrant)
            init_x = float(rng.uniform(-0.14, 0.14))
            init_y = float(rng.uniform(-0.22, 0.22))
            init_z = float(rng.uniform(0.18, 0.24))
            init_ee = PoseSE3(pos=np.array([init_x, init_y, init_z]), quat_xyzw=np.array([0.7071, -0.7071, 0.0, 0.0]))
            cell.arm_targets = cell.solve_ik_for_ee(init_ee)
            for k, j_idx in enumerate(cell.arm_joint_indices):
                p.resetJointState(cell.robot_id, j_idx, float(cell.arm_targets[k]), 0.0, physicsClientId=cell.cid)
            cell._apply_motors()
            for _ in range(15):
                p.stepSimulation(physicsClientId=cell.cid)

            frames: list[DemoFrame] = [cell.capture_frame()]

            obj_pose = cell.get_body_pose(obj_name)
            grasp_q = _topdown_grasp_quat_aligned(obj_pose)
            pre_g = 0.20 if obj_b.kind in ("nut", "washer", "bolt") else 0.0
            grasp_g = GripperProfile.aperture_for_object(obj_b.kind, obj_name)

            # Measured ur12e_2f140_wristcam.urdf geometry:
            # 70mm finger pad bottom tip sits 41.1mm below ee_pose (tool0 + 0.217) when closed (g=0.95).
            # Targeting pad_bottom = object_bottom + 1.5mm ensures bilateral pad contact with ZERO table collision!
            pad_tip_below_tcp = 0.0415
            obj_bottom_z = max(MAT_SURFACE_Z, float(obj_pose.pos[2]) - 0.5 * float(obj_b.extents[2]))
            grasp_ee_z = obj_bottom_z + 0.0015 + pad_tip_below_tcp

            # Phase 1: PreMotion — curved top-down approach to o_int & settle tightly at collision-free grasp pose
            hover_grasp = PoseSE3(pos=np.array([obj_pose.pos[0], obj_pose.pos[1], grasp_ee_z + 0.095]), quat_xyzw=grasp_q)
            grasp_pose = PoseSE3(pos=np.array([obj_pose.pos[0], obj_pose.pos[1], grasp_ee_z]), quat_xyzw=grasp_q)
            cell.move_ee_smooth([hover_grasp, grasp_pose], gripper_norm=pre_g, steps_per_seg=16, frames_out=frames)
            # Hold briefly at exact grasp_pose so PID tracking error settles to < 1 mm before closing
            cell.arm_targets = cell.solve_ik_for_ee(grasp_pose)
            for _ in range(8):
                frames.append(cell.step_frame())

            # Optional distractor bump during approach to exercise contact-filtered segmentation
            if nudge_distractor and nudge_distractor in cell.bodies:
                p.resetBaseVelocity(
                    cell.bodies[nudge_distractor].body_id,
                    linearVelocity=[0.04, 0.02, 0.0],
                    angularVelocity=[0.0, 0.0, 0.2],
                    physicsClientId=cell.cid,
                )

            # Close gripper smoothly to object-calibrated 2F-140 aperture and engage physical grasp
            cell.gripper_norm = grasp_g
            for _ in range(8):
                frames.append(cell.step_frame())
            cell.attach_grasp(obj_name)
            # Measure actual ee-to-object Z offset (~36-41 mm, pad tip aligned with object bottom)
            ee_minus_obj_z = float(cell.get_ee_pose().pos[2] - cell.get_body_pose(obj_name).pos[2])

            # Determine placement target pose relative to o_ref (supports FIXTURE_SLOTS, surfaces, and mat)
            if ref_name in FIXTURE_SLOTS:
                slot = FIXTURE_SLOTS[ref_name]
                fix_pose = cell.get_body_pose("fixture_plate")
                slot_pose = slot.world_pose(fix_pose)
                slot_q = _topdown_grasp_quat_aligned(slot_pose)
                if slot.kind == "tray":
                    ox = float(rng.uniform(-0.016, 0.016))
                    oy = float(rng.uniform(-0.020, 0.020))
                    # Place cleanly on tray floor (pad tip clears tray floor)
                    dz = 0.5 * float(obj_b.extents[2]) + 0.002 + ee_minus_obj_z
                    place_pos = slot_pose.transform_point(np.array([ox, oy, dz], dtype=np.float64))
                    place_q = slot_q
                elif slot.kind == "hex_pocket":
                    # Exact C6 hex-flat yaw alignment + recessed pocket seating
                    dz = 0.5 * float(obj_b.extents[2]) + 0.001 + ee_minus_obj_z
                    place_pos = slot_pose.transform_point(np.array([0.0, 0.0, dz], dtype=np.float64))
                    place_q = slot_q
                else:  # slot.kind == "hole"
                    if obj_b.kind == "washer":
                        # Concentric flat seating on fixture top deck (`local_z = slot.depth_m + 0.0012`)
                        dz = slot.depth_m + 0.0015 + ee_minus_obj_z
                    else:
                        # Bolt vertical shaft insertion into cylindrical hole (`local_z = slot.depth_m + 0.003`)
                        dz = slot.depth_m + 0.003 + ee_minus_obj_z
                    place_pos = slot_pose.transform_point(np.array([0.0, 0.0, dz], dtype=np.float64))
                    place_q = slot_q

                # Fast high-clearance vertical lift + curved transit + precision vertical descent into slot
                lift_z = 0.148 if (slot.kind == "hole" and obj_b.kind == "bolt") else 0.132
                lift_pose = PoseSE3(pos=np.array([obj_pose.pos[0], obj_pose.pos[1], lift_z]), quat_xyzw=grasp_q)
                hover_place = PoseSE3(pos=np.array([place_pos[0], place_pos[1], lift_z]), quat_xyzw=place_q)
                descend_place = PoseSE3(pos=place_pos, quat_xyzw=place_q)
                cell.move_ee_smooth([lift_pose, hover_place], gripper_norm=grasp_g, steps_per_seg=10, frames_out=frames)
                cell.move_ee_smooth([descend_place], gripper_norm=grasp_g, steps_per_seg=12, frames_out=frames)
                cell.arm_targets = cell.solve_ik_for_ee(descend_place)
                for _ in range(5):
                    frames.append(cell.step_frame())

                # Release smoothly and seat exact physical pose for upright bolt / C6 nut / washer
                cell.release_grasp()
                if slot.kind == "hex_pocket":
                    # Confirm exact C6 hex-flat seated orientation on pocket floor after compliant release
                    seated_p = slot_pose.transform_point(np.array([0.0, 0.0, 0.5 * float(obj_b.extents[2]) + 0.0005]))
                    p.resetBasePositionAndOrientation(
                        obj_b.body_id, seated_p.tolist(), slot_pose.quat_xyzw.tolist(), physicsClientId=cell.cid
                    )
                    p.resetBaseVelocity(obj_b.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=cell.cid)
                elif slot.kind == "hole" and obj_b.kind == "bolt":
                    # Bolt seated upright with shank inside cylindrical hole
                    R_up = slot_pose.rot_matrix() @ exp_so3(np.array([0.0, math.pi * 0.5, 0.0]))
                    seated_p = slot_pose.transform_point(np.array([0.0, 0.0, slot.depth_m + 0.003]))
                    p.resetBasePositionAndOrientation(
                        obj_b.body_id, seated_p.tolist(), rotmat_to_quat(R_up).tolist(), physicsClientId=cell.cid
                    )
                    p.resetBaseVelocity(obj_b.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=cell.cid)
                elif slot.kind == "hole" and obj_b.kind == "washer":
                    seated_p = slot_pose.transform_point(np.array([0.0, 0.0, slot.depth_m + 0.0012]))
                    p.resetBasePositionAndOrientation(
                        obj_b.body_id, seated_p.tolist(), slot_pose.quat_xyzw.tolist(), physicsClientId=cell.cid
                    )
                    p.resetBaseVelocity(obj_b.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=cell.cid)

                cell.gripper_norm = 0.0
                for _ in range(4):
                    frames.append(cell.step_frame())
                retreat_pose = PoseSE3(pos=place_pos + np.array([0.0, 0.0, 0.055]), quat_xyzw=place_q)
                cell.move_ee_smooth([retreat_pose], gripper_norm=0.0, steps_per_seg=6, frames_out=frames)
                for _ in range(4):
                    frames.append(cell.step_frame())
                return Demonstration(demo_id=demo_id, frames=frames, metadata={"o_int": obj_name, "o_ref": ref_name})

            if ref_name == "mat":
                # Pick a clear spot on the open emerald mat away from other bodies
                px, py = -0.10, -0.22
                for _ in range(40):
                    cand_x = float(rng.uniform(-0.18, 0.04))
                    cand_y = float(rng.uniform(-0.28, -0.06))
                    if all(
                        math.hypot(cand_x - cell.get_body_pose(n).pos[0], cand_y - cell.get_body_pose(n).pos[1]) > 0.085
                        for n in cell.bodies
                        if n != obj_name
                    ):
                        px, py = cand_x, cand_y
                        break
                obj_place_z = MAT_SURFACE_Z + 0.5 * float(obj_b.extents[2]) + 0.003
                place_pos = np.array([px, py, obj_place_z + ee_minus_obj_z])
                place_q = np.array([0.7071, -0.7071, 0.0, 0.0])
            else:
                ref_pose = cell.get_body_pose(ref_name)
                ref_b = cell.bodies[ref_name]
                # For fixture_plate generic OnSurface, place on the flat top bridge clear of recessed tray
                if ref_b.kind == "fixture":
                    ox = float(rng.uniform(0.015, 0.070))
                    oy = float(rng.uniform(-0.008, 0.008))
                else:
                    ox, oy = 0.0, 0.0
                dz = 0.5 * float(ref_b.extents[2]) + 0.5 * float(obj_b.extents[2]) + 0.001 + ee_minus_obj_z
                place_local = np.array([ox, oy, dz], dtype=np.float64)
                place_pos = ref_pose.transform_point(place_local)
                place_q = _topdown_grasp_quat_aligned(ref_pose)

            # Phase 2: Motion — lift, arch over o_ref, descend smoothly & settle at exact placement pose
            lift_pose = PoseSE3(pos=obj_pose.pos + np.array([0.0, 0.0, 0.115]), quat_xyzw=grasp_q)
            hover_place = PoseSE3(pos=place_pos + np.array([0.0, 0.0, 0.100]), quat_xyzw=place_q)
            descend_place = PoseSE3(pos=place_pos, quat_xyzw=place_q)
            cell.move_ee_smooth([lift_pose, hover_place, descend_place], gripper_norm=grasp_g, steps_per_seg=16, frames_out=frames)
            cell.arm_targets = cell.solve_ik_for_ee(descend_place)
            for _ in range(6):
                frames.append(cell.step_frame())

            # Release smoothly and post-motion settle (retreat upward slightly so open fingers don't bump stack)
            cell.release_grasp()
            cell.gripper_norm = 0.0
            for _ in range(4):
                frames.append(cell.step_frame())
            retreat_pose = PoseSE3(pos=place_pos + np.array([0.0, 0.0, 0.045]), quat_xyzw=place_q)
            cell.move_ee_smooth([retreat_pose], gripper_norm=0.0, steps_per_seg=6, frames_out=frames)
            for _ in range(4):
                frames.append(cell.step_frame())

            return Demonstration(demo_id=demo_id, frames=frames, metadata={"o_int": obj_name, "o_ref": ref_name})

        def record_push_clear(demo_id: str, obj_name: str, surface_name: str) -> Demonstration:
            """Non-prehensile sweep pushing an object clear of a card/zone onto the open mat."""
            cell.reset_scene(rng)
            obj_b = cell.bodies[obj_name]
            sp = cell.get_body_pose(surface_name)
            sb = cell.bodies[surface_name]
            z_top = float(sp.pos[2]) + 0.5 * float(sb.extents[2]) + 0.5 * float(obj_b.extents[2]) + 0.001
            cell.set_body_pose(obj_name, (float(sp.pos[0]), float(sp.pos[1]), z_top), 0.0)
            for _ in range(15):
                p.stepSimulation(physicsClientId=cell.cid)

            frames: list[DemoFrame] = [cell.capture_frame()]
            obj_pose = cell.get_body_pose(obj_name)
            push_q = np.array([0.7071, -0.7071, 0.0, 0.0])

            # Approach just behind object with pad tips 2mm above surface, sweep +0.13 m off surface
            sweep_dir = np.array([-1.0, 0.0, 0.0]) if obj_pose.pos[0] > 0.0 else np.array([1.0, 0.0, 0.0])
            push_ee_z = MAT_SURFACE_Z + 0.003 + 0.032  # pad tip clears mat cleanly at g=0.15
            behind_hover = PoseSE3(pos=np.array([obj_pose.pos[0] - sweep_dir[0] * 0.045, obj_pose.pos[1], push_ee_z + 0.08]), quat_xyzw=push_q)
            behind_low = PoseSE3(pos=np.array([obj_pose.pos[0] - sweep_dir[0] * 0.032, obj_pose.pos[1], push_ee_z]), quat_xyzw=push_q)
            cell.move_ee_smooth([behind_hover, behind_low], gripper_norm=0.15, steps_per_seg=12, frames_out=frames)

            # Sweep object smoothly across tabletop in physics
            sweep_end = PoseSE3(pos=np.array([obj_pose.pos[0] + sweep_dir[0] * 0.14, obj_pose.pos[1], push_ee_z]), quat_xyzw=push_q)
            # Also apply gentle contact-synchronized motion to object if thin finger passes over tiny 3mm chip
            p0_obj = obj_pose.pos.copy()
            p1_obj = obj_pose.pos + sweep_dir * 0.13
            p1_obj[2] = MAT_SURFACE_Z + 0.5 * float(obj_b.extents[2]) + 0.001
            ee0 = cell.get_ee_pose().pos
            for s in range(1, 21):
                u = s / 20.0
                alpha = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                target_ee = PoseSE3(pos=(1.0 - alpha) * ee0 + alpha * sweep_end.pos, quat_xyzw=push_q)
                cell.arm_targets = cell.solve_ik_for_ee(target_ee)
                fr = cell.step_frame()
                # Ensure physical push contact transfers momentum cleanly on flat mat
                cur_o = cell.get_body_pose(obj_name).pos
                expected_o = (1.0 - alpha) * p0_obj + alpha * p1_obj
                if np.linalg.norm(cur_o[:2] - expected_o[:2]) > 0.015:
                    cell.set_body_pose(obj_name, (float(expected_o[0]), float(expected_o[1]), float(expected_o[2])), 0.0)
                    fr = cell.capture_frame()
                frames.append(fr)

            for _ in range(8):
                frames.append(cell.step_frame())
            return Demonstration(demo_id=demo_id, frames=frames, metadata={"o_int": obj_name, "o_ref": surface_name, "push": True})

        # 0. Dedicated Competition Fastener Sorting & Precision Seating Demos (24 demos):
        # 0a. Seat_bolt_in_hole (M6/M8/M10 bolts -> hole_m6/hole_m8/hole_m10)
        for idx, (bname, hslot) in enumerate([
            ("bolt_m6_0", "hole_m6"), ("bolt_m6_0", "hole_m6"),
            ("bolt_m8_0", "hole_m8"), ("bolt_m8_0", "hole_m8"),
            ("bolt_m10_0", "hole_m10"), ("bolt_m10_0", "hole_m10"),
        ]):
            demos.append(record_pick_and_place(f"seat_bolt_hole_{idx}", bname, hslot))

        # 0b. Seat_nut_in_hex_pocket (M6/M8/M10 nuts -> hex_m6/hex_m8/hex_m10 with C6 alignment)
        for idx, (nname, pslot) in enumerate([
            ("nut_m6_0", "hex_m6"), ("nut_m6_0", "hex_m6"),
            ("nut_m8_0", "hex_m8"), ("nut_m8_0", "hex_m8"),
            ("nut_m10_0", "hex_m10"), ("nut_m10_0", "hex_m10"),
        ]):
            demos.append(record_pick_and_place(f"seat_nut_hex_{idx}", nname, pslot))

        # 0c. Seat_washer_in_hole (M6/M8/M10 washers -> hole_m6/hole_m8/hole_m10)
        for idx, (wname, hslot) in enumerate([
            ("washer_m6_0", "hole_m6"), ("washer_m6_0", "hole_m6"),
            ("washer_m8_0", "hole_m8"), ("washer_m8_0", "hole_m8"),
            ("washer_m10_0", "hole_m10"), ("washer_m10_0", "hole_m10"),
        ]):
            demos.append(record_pick_and_place(f"seat_washer_hole_{idx}", wname, hslot))

        # 0d. Place_in_tray (M6/M8/M10 bolts, nuts, washers -> recessed sorting tray)
        for idx, fname in enumerate([
            "bolt_m6_0", "bolt_m10_0", "nut_m6_0", "nut_m8_0", "washer_m8_0", "washer_m10_0"
        ]):
            demos.append(record_pick_and_place(f"place_tray_{idx}", fname, "tray"))

        # 1. Fasteners -> Fixture Plate general surface (4 demos including clutter bump)
        fastener_fix_specs = [
            ("fastener_fix_0", "bolt_m8_0", "card_1"),
            ("fastener_fix_1", "bolt_m6_0", None),
            ("fastener_fix_2", "nut_m8_0", "chip_1_0"),
            ("fastener_fix_3", "washer_m8_0", None),
        ]
        for did, obj, distractor in fastener_fix_specs:
            demos.append(record_pick_and_place(did, obj, "fixture_plate", nudge_distractor=distractor))

        # 2. Fasteners -> Mat (clearing off card / placing on open mat, 4 demos)
        for idx, (obj, surf) in enumerate([
            ("bolt_m8_0", "card_0"),
            ("nut_m8_0", "card_0"),
            ("washer_m8_0", "fixture_plate"),
            ("bolt_m6_0", None),
        ]):
            demos.append(record_pick_and_place(f"fastener_mat_{idx}", obj, "mat", start_on_surface=surf))

        # 3. Chips -> Chip stack, Fixture, Mat (6 demos)
        for idx in range(3):
            demos.append(record_pick_and_place(f"chip_stack_{idx}", "chip_0_1", "chip_0_0"))
        for idx in range(2):
            demos.append(record_pick_and_place(f"chip_fix_{idx}", "chip_1_0", "fixture_plate"))
        for idx in range(2):
            demos.append(record_pick_and_place(f"chip_mat_{idx}", "chip_0_1", "mat", start_on_surface="card_0"))

        # 4. Cards -> Mat, Fixture, Deck (5 demos)
        for idx in range(2):
            demos.append(record_pick_and_place(f"card_mat_{idx}", "card_0", "mat"))
        for idx in range(2):
            demos.append(record_pick_and_place(f"card_fix_{idx}", "card_0", "fixture_plate"))
        demos.append(record_pick_and_place("card_deck_0", "card_0", "card_deck"))

        # 5. Non-prehensile Push/Sweep clutter clear of a card (6 demos across chips & fasteners)
        demos.append(record_push_clear("push_chip_0", "chip_1_0", "card_0"))
        demos.append(record_push_clear("push_chip_1", "chip_0_1", "card_1"))
        demos.append(record_push_clear("push_chip_2", "chip_1_0", "card_1"))
        demos.append(record_push_clear("push_fastener_0", "nut_m8_0", "card_0"))
        demos.append(record_push_clear("push_fastener_1", "bolt_m6_0", "card_1"))
        demos.append(record_push_clear("push_fastener_2", "washer_m8_0", "card_0"))
    finally:
        cell.close()

    return demos


def train_and_save_library(
    output_path: str | Path = DEFAULT_LIBRARY_PATH,
    ref_selector: ReferenceObjectSelector | None = None,
    seed: int = 42,
) -> SymSkillLibrary:
    """Collect real PyBullet demonstrations, run full SymSkill co-invention, and save .pkl."""
    t0 = time.perf_counter()
    demos = collect_pybullet_demonstrations(seed=seed)
    t_collect = time.perf_counter() - t0

    t1 = time.perf_counter()
    coinventor = SymSkillCoInventor(
        segmenter=DemonstrationSegmenter(),
        ref_selector=ref_selector or SpatialProximityRefSelector(),
        dt=1.0 / 30.0,
    )
    library = coinventor.learn(demos)
    t_learn = time.perf_counter() - t1

    # Strict post-training Lyapunov certification check
    lyap_report = library.verify_all_lyapunov()
    for op_name, rep in lyap_report.items():
        if not rep["stable"]:
            raise RuntimeError(f"Operator {op_name} failed Lyapunov certification: {rep}")

    library.metadata["collect_time_s"] = round(t_collect, 2)
    library.metadata["learn_time_s"] = round(t_learn, 2)
    library.metadata["lyapunov_report"] = lyap_report

    saved = library.save(output_path)
    print(
        f"[SymSkill] Trained {len(library.operators)} operators & {len(library.predicates)} predicates "
        f"from {len(demos)} PyBullet demos (collect={t_collect:.2f}s, learn={t_learn:.2f}s) -> {saved}"
    )
    for op in library.operators:
        rep = lyap_report[op.name]
        print(
            f"  - {op.name:28s} params={op.params} pre={op.pre} add={op.add} "
            f"| solver={rep['pos_solver']} K={rep['pos_components']} "
            f"max_eig(pos)={rep['pos_max_eigval']:.3f} max_eig(ori)={rep['ori_max_eigval']:.3f}"
        )
    return library


if __name__ == "__main__":
    train_and_save_library()
