"""Measure Track B directly against the official rc_engine tabletop pack."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_control_dynamic import NEAR_THRESHOLD_LOGIT, DynamicBrakeAudit, dynamic_counts, save_brake_records

from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_Q_DDOT_MAX, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import (
    SceneObject,
    SceneSupportError,
    TablePlane,
    ViabilityScene,
    posterior_radius,
    scene_contexts,
)
from brain.control.ur_servo import SERVOJ_BRAKE_POLICY
from brain.control.frame_audit import errors, frame_audit
from brain.control.vpp_controller import CommandKernelError, VPPController
from brain.types import PoseSE3, RobotState, TwistCommand


def goals(kin, root, rng, reach_count):
    for index in range(reach_count):
        q = CELL_HOME_Q + rng.uniform(-0.22, 0.22, size=6)
        yield "reach", index, kin.fk_ee(q), 1.0
    fixture = json.loads((root / "assets/official/cell/cell.json").read_text())["fixture"]["nominal"]
    shape = json.loads((root / "assets/official/fixture/fixture_v3.json").read_text())["block"]
    x, y = (
        np.array(fixture["xy"])
        + Rotation.from_euler("z", fixture["yaw_deg"], degrees=True).apply(
            [np.mean(shape["x"]) / 1000, 0.0, 0.0]
        )[:2]
    )
    home_pose = kin.fk_ee(CELL_HOME_Q)
    down = Rotation.from_euler("x", np.pi).as_matrix()
    yield "table", 0, PoseSE3.from_pos_rot([x, 0.25, -0.05], down), 1.0
    yield "fixture", 0, PoseSE3.from_pos_rot([x, y, shape["top_z"] / 2000], down), 1.0
    yield "self", 0, PoseSE3.from_pos_rot([0.05, 0.05, 0.35], down), 1.0
    for i, name in ((0, "J1"), (2, "J3")):
        for direction, limit in ((-1, kin.q_min[i]), (1, kin.q_max[i])):
            q = CELL_HOME_Q.copy()
            q[i] = limit + direction * np.pi / 12
            yield name, direction, kin.fk_ee(q), 1.0
    yield "high-speed", 0, PoseSE3([0.9, 0.3, 0.35], home_pose.quat_xyzw), 30.0
    q = CELL_HOME_Q.copy()
    q[1:4] = [-1.2, -0.60, -1.37]
    yield "stretched-coherent", 0, kin.fk_ee(q + [0, 0.18, 0.18, 0.18, 0, 0]), 4.0
    yield "moving-part", 0, PoseSE3.from_pos_rot([0.60, -0.20, 0.13], down), 1.0


def percentiles(values):
    return np.percentile(values, [50, 95, 99, 100]).tolist()


class SceneObservation:
    """Evaluation-only surrogate for pose posteriors. Never passed to the controller as simulator state."""

    def __init__(self, rng, env):
        self.names = [("fixture", "fixture"), *[(x.name, x.part.shape) for x in env.task.parts]]
        self.names.extend((name, env._parts[name].part.shape) for name in env.active_clutter)
        self.part_bodies = [env.part_body[name] for name, _ in self.names[1:]]
        fixture = env.fixture_pose
        self.fixture_position = np.array([[fixture.x, fixture.y, 0.0]])
        self.fixture_rotation = Rotation.from_quat(np.roll(fixture.quat(), -1)).as_quat()[None]
        self.sigma = rng.uniform(0.002, 0.006, len(self.names))
        self.angle_sigma = rng.uniform(np.deg2rad(1), np.deg2rad(3), len(self.names))
        self.covariance = tuple(
            np.diag(np.repeat([sigma**2, angle_sigma**2], 3))
            for sigma, angle_sigma in zip(self.sigma, self.angle_sigma, strict=True)
        )
        self.rng = rng
        self.translation_drift = {}
        table_sd = rng.uniform(0.0005, 0.006)
        self.table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, table_sd**2]))

    def admit_sliding_part(self, env, name, observation_interval):
        """Build a passive-slide envelope from a synthetic velocity posterior."""
        index = next(i for i, (object_name, _) in enumerate(self.names) if name == object_name)
        sigma = np.sqrt(2) * self.sigma[index] / observation_interval
        dof = env.part_dof[name]
        # The synthetic sensor has the noise of the difference of two
        # independent position measurements across observation_interval.
        velocity_mean = env.data.qvel[dof:dof + 2] + self.rng.normal(0, sigma, 2)
        velocity_support = np.linalg.norm(velocity_mean) + posterior_radius(2) * sigma
        body_id = env.part_body[name]
        part_colliders = (env.model.geom_bodyid == body_id) & (env.model.geom_contype != 0)
        friction = min(env.model.geom("table").friction[0], env.model.geom_friction[part_colliders, 0].min())
        deceleration = friction * np.linalg.norm(env.model.opt.gravity)
        self.translation_drift[name] = float(velocity_support**2 / (2 * deceleration))

    def prepare_noise(self, steps):
        draws = self.rng.normal(size=(steps, 2, len(self.names), 3))
        self.translation_noise = draws[:, 0] * self.sigma[:, None]
        angles = draws[:, 1] * self.angle_sigma[:, None]
        self.rotation_noise = Rotation.from_rotvec(angles.reshape(-1, 3)).as_quat().reshape(steps, len(self.names), 4)

    def estimate(self, env, step):
        positions = np.concatenate((self.fixture_position, env.data.xpos[self.part_bodies]))
        part_rotations = np.roll(env.data.xquat[self.part_bodies], -1, axis=1)
        truth = Rotation.from_quat(np.concatenate((self.fixture_rotation, part_rotations)))
        bias = self.translation_noise[step]
        rotation_bias = Rotation.from_quat(self.rotation_noise[step])
        rotations = (rotation_bias * truth).as_quat()
        objects = tuple(
            SceneObject(
                name, shape, PoseSE3(pos, quat), cov,
                translation_drift_m=self.translation_drift.get(name, 0.0),
            )
            for (name, shape), pos, quat, cov in zip(
                self.names, positions + bias, rotations, self.covariance, strict=True,
            )
        )
        return ViabilityScene(objects, self.table)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--task-packs", type=Path)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="23,29,43")
    ap.add_argument("--profiles", default="nominal,public")
    ap.add_argument("--groups")
    ap.add_argument("--reaches", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--frames-only", action="store_true")
    ap.add_argument(
        "--audit-braking", action="store_true", help="Label each visited state with a dynamic brake replay"
    )
    ap.add_argument("--brake-records", type=Path, help="Store aligned plant paths and pair labels in an NPZ")
    ap.add_argument("--audit-plant", action="store_true", help="Compare the rigid-tool prediction with hold replays")
    ap.add_argument("--audit-stride", type=int, default=1, help="Sample a hold replay every N control ticks")
    ap.add_argument("--pace-control", action="store_true", help="Release servoJ control ticks on a 2 ms wall clock")
    ap.add_argument("--spin-release", action="store_true", help="Reserve a CPU for precise paced releases")
    ap.add_argument("--cpu-pair", nargs=2, type=int, metavar=("CONTROL", "REFRESH"), help="Pin the paced loop and refresh worker to separate Linux CPUs")
    ap.add_argument("--reference-ticks", type=int, default=1, help="Uniform-rate ticks of reference displacement per chart")
    ap.add_argument("--plant-program", action="store_true", help="Exercise the conditional plant QP in simulation")
    ap.add_argument("--servoj", action="store_true", help="Exercise the plant program with the 2 ms servoJ model")
    ap.add_argument("--refresh-ticks", type=int, help="Use a cached servoJ plant chart for this many ticks")
    ap.add_argument(
        "--gripper-closure", type=float, default=0.0, help="Stress aperture, from 0 open to 1 closed"
    )
    ap.add_argument("--moving-kick-mps", type=float, help="Override the friction-based moving-part stress kick")
    args = ap.parse_args()
    if args.servoj and not args.plant_program:
        ap.error("--servoj requires --plant-program")
    if args.refresh_ticks is not None and not (args.servoj and args.refresh_ticks > 0):
        ap.error("--refresh-ticks requires --servoj and a positive interval")
    if args.audit_stride < 1:
        ap.error("--audit-stride must be positive")
    audit_braking = args.audit_braking or args.audit_plant or args.brake_records is not None
    if args.pace_control and (args.refresh_ticks is None or audit_braking):
        ap.error("--pace-control requires cached servoJ and a separate run from the offline brake audit")
    if args.spin_release and not args.pace_control:
        ap.error("--spin-release requires --pace-control")
    control_cpu = refresh_cpu = None
    if args.cpu_pair is not None:
        allowed = os.sched_getaffinity(0)
        if not args.pace_control or len(set(args.cpu_pair)) != 2 or not set(args.cpu_pair) <= allowed:
            ap.error("--cpu-pair requires paced control and two distinct allowed CPUs")
        control_cpu, refresh_cpu = args.cpu_pair
        os.sched_setaffinity(0, {control_cpu})
    if args.reference_ticks < 1 or (args.reference_ticks != 1 and args.refresh_ticks is None):
        ap.error("--reference-ticks requires a positive displacement budget and cached servoJ")
    if args.moving_kick_mps is not None and not (np.isfinite(args.moving_kick_mps) and args.moving_kick_mps > 0):
        ap.error("moving-part kick must be positive and finite")
    if not 0 <= args.gripper_closure <= 1:
        ap.error("gripper closure must be between zero and one")
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_PACK_DIR"] = str(args.pack_dir.resolve())
    sys.path.insert(0, str(args.pack_dir / "engine"))
    from rc_engine import arm_limits
    from rc_engine.schema import JointDelta
    from rc_engine.tasks import variation
    from rc_engine.tasks.tabletop import SUBSTEPS, TabletopEnv

    pack_sha = (args.pack_dir / "PUBLISHED_FROM").read_text().strip()
    check_hooks = (
        getattr(TabletopEnv, "_check_box", None),
        getattr(getattr(arm_limits, "SafetyBox", None), "speed", None),
        getattr(getattr(arm_limits, "SafetyBox", None), "check", None),
    )
    if not all(callable(check) for check in check_hooks) or not all(
        hasattr(arm_limits, name) for name in ("JOINT_RANGES", "SAFETY_PLANES", "STOP_SPEED")
    ):
        ap.error(f"engine {pack_sha} does not expose the required substep SafetyBox and flange checks")
    if args.task_packs:
        variation.load_eval_profile(args.task_packs)
    profiles = args.profiles.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    selected = set(args.groups.split(",")) if args.groups else None

    class MeasuredCell(TabletopEnv):
        def _check_box(self, data):
            super()._check_box(data)
            self.record_box_sample(data)

        def record_box_sample(self, data):
            self.box_samples += 1
            self.flange_speed = max(self.flange_speed, self._box.speed(data))
            torque = data.qfrc_actuator[:6]
            ratio = np.maximum(torque * self.inv_torque_max, torque * self.inv_torque_min).max()
            self.torque_peak_ratio = max(self.torque_peak_ratio, float(ratio))
            self.torque_saturations += int(ratio >= 1 - np.finfo(float).eps)
            geoms = data.contact.geom[:data.ncon]
            robots = self._robot_geom[geoms]
            relevant = (data.contact.dist[:data.ncon] < 0) & robots.any(axis=1)
            for (a, b), (arm_a, arm_b) in zip(geoms[relevant], robots[relevant], strict=True):
                if arm_a and arm_b:
                    if self.tool_geom[a] and self.tool_geom[b]:
                        self.contacts.add("tool_internal")
                    else:
                        self.contacts.add("self")
                elif arm_a != arm_b:
                    other = b if arm_a else a
                    if other == self.table_geom_id:
                        self.contacts.add("table")
                    elif self.model.geom_bodyid[other] == self.fixture_body_id:
                        self.contacts.add("fixture")
                    else:
                        self.contacts.add("part")

    cell_limits = engine_limits()
    limits = cell_limits
    rng = np.random.default_rng(seeds[0])
    kin = UR12eDQKinematics.official_cell()
    env = MeasuredCell(args.task)
    driver = controller = None
    try:
        env.tool_geom = np.array([
            env.model.body(body).name.startswith("gripper/") for body in env.model.geom_bodyid
        ])
        report = {"mujoco": mujoco.__version__, "pack": pack_sha, "frames": frame_audit(env, kin, rng)}
        if args.frames_only:
            print(json.dumps(report, indent=2))
            return
        env.render = False
        if args.plant_program:
            from eval_control_plant import CachedPlantRateExperiment, PlantRateExperiment
            from brain.control.mujoco_driver import MujocoURDriver
            from brain.control.ur_servo import ServoJ

            servoj = ServoJ.cell_model() if args.servoj else None
            controller = (
                CachedPlantRateExperiment(
                    kin, servoj=servoj, refresh_ticks=args.refresh_ticks, reference_ticks=args.reference_ticks,
                    refresh_cpu=refresh_cpu,
                )
                if args.refresh_ticks is not None else PlantRateExperiment(kin, servoj=servoj)
            )
            limits = controller.limits
        else:
            servoj = None
            controller = VPPController(kinematics=kin)
        if args.audit_plant:
            from brain.control.plant_prediction import PlantPredictor
            from brain.control.rigid_dynamics import RigidToolInertia

            plant = PlantPredictor(cell_limits, RigidToolInertia(), servoj=servoj)
        report["control_period_s"] = limits.dt
        report["servo"] = "servoj-2ms" if args.servoj else "a4979fc"
        report["refresh_ticks"] = args.refresh_ticks
        report["reference_ticks"] = args.reference_ticks
        if args.pace_control:
            report["release_wait"] = "spin" if args.spin_release else "sleep"
            report["cpu_pair"] = args.cpu_pair
        metrics = {}
        records = []
        for profile in profiles:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                for group, index, goal, amplitude in goals(kin, ROOT, rng, args.reaches):
                    if selected is not None and group not in selected:
                        continue
                    if driver is not None:
                        driver.close()
                        driver = None
                    obs = env.reset(seed, {"profile": profile})
                    env.tool_geom = np.array([
                        env.model.body(body).name.startswith("gripper/") for body in env.model.geom_bodyid
                    ])
                    if not env.enforce_safety_stop:
                        raise RuntimeError("the engine did not enable enforced protective stops")
                    initial = CELL_HOME_Q.copy()
                    if group == "stretched-coherent":
                        initial[1:4] = [-1.2, -0.60, -1.37]
                        env.data.qpos[:6] = env.data.ctrl[:6] = initial
                        env.data.qvel[:6] = 0.0
                        env.target = env.q_cmd = initial.copy()
                        mujoco.mj_forward(env.model, env.data)
                        obs = env._obs()
                    if servoj is not None:
                        driver = MujocoURDriver(env.model, env.data, env.part_body, servoj, kinematics=kin)
                    moving_name = None
                    moving_displacement = 0.0
                    kick = 0.0
                    if group == "moving-part":
                        part = env.task.parts[0]
                        moving_name = part.name
                        start_part = env.part_pose(moving_name)[0].copy()
                        table_mu = env.model.geom("table").friction[0]
                        deceleration = table_mu * np.linalg.norm(env.model.opt.gravity)
                        # Choose an initial slide with one footprint of travel
                        # under ideal Coulomb friction. Measure the true travel.
                        kick = args.moving_kick_mps or np.sqrt(2 * deceleration * part.part.footprint)
                        env.data.qvel[env.part_dof[moving_name] + 1] = kick
                    controller.reset(initial)
                    estimator = SceneObservation(rng, env)
                    if moving_name is not None:
                        estimator.admit_sliding_part(env, moving_name, cell_limits.dt)
                    estimator.prepare_noise(args.steps)
                    if profile != "nominal" and group == "fixture":
                        pose = env.fixture_pose
                        goal = PoseSE3(np.r_[pose.x, pose.y, goal.pos[2]], goal.quat_xyzw)
                    goal_rotation = Rotation.from_quat(goal.quat_xyzw)

                    solver_ms, wall_ms, refresh_ms, response_ms = [], [], [], []
                    timing = {name: [] for name in (
                        "observation", "wake_lateness", "arrival_lateness", "handoff", "plant_and_read", "metrics",
                        "cycle_completion", "active_cpu", "active_off_cpu",
                    )}
                    filter_error = servo_position_error = servo_velocity_error = 0.0
                    counts = Counter()
                    audits = Counter()
                    audit_peak = reference_stop_peak = 0.0
                    audit_peak_excess = 0.0
                    brake_joint_excess = np.zeros(6)
                    reference_stop_labels = Counter()
                    audit = DynamicBrakeAudit(env, limits, servoj=servoj) if audit_braking else None
                    env.flange_speed = 0.0
                    env.torque_peak_ratio = 0.0
                    env.torque_saturations = 0
                    env.box_samples = 0
                    env.inv_torque_min, env.inv_torque_max = 1 / env.model.actuator_forcerange[:6].T
                    env.table_geom_id = env.model.geom("table").id
                    env.fixture_body_id = env.model.body("fixture").id
                    stop = admission = None
                    startup_ms = None
                    first_release = None
                    plant_state = None if driver is None else driver.read()
                    for step in range(args.steps):
                        if args.pace_control:
                            observation_start = time.perf_counter()
                            observation_cpu_start = time.thread_time()
                        state = plant_state if driver is not None else RobotState(
                            obs.joint_pos,
                            obs.joint_vel,
                            kin.fk_ee(obs.joint_pos),
                            1 - obs.gripper,
                            step * limits.dt,
                        )
                        angular_error = (goal_rotation * Rotation.from_quat(state.ee_pose.quat_xyzw).inv()).as_rotvec()
                        twist = TwistCommand(
                            amplitude * (goal.pos - state.ee_pose.pos) / limits.servo_lookahead_s,
                            amplitude * angular_error / limits.servo_lookahead_s,
                            args.gripper_closure,
                            group,
                        )
                        scene = estimator.estimate(env, step)
                        if args.pace_control:
                            observation_end = time.perf_counter()
                            observation_cpu = time.thread_time() - observation_cpu_start
                        try:
                            if args.refresh_ticks is not None and step == 0:
                                startup_start = time.perf_counter()
                                controller.refresh(state, scene)
                                startup_ms = (time.perf_counter() - startup_start) * 1000
                            if args.pace_control:
                                if first_release is None:
                                    first_release = time.perf_counter()
                                release = first_release + step * limits.dt
                                if args.spin_release:
                                    while time.perf_counter() < release:
                                        pass
                                else:
                                    pause = release - time.perf_counter()
                                    if pause > 0:
                                        time.sleep(pause)
                            start = time.perf_counter()
                            if args.pace_control:
                                command_cpu_start = time.thread_time()
                            cmd = controller.step(state, twist, scene=scene)
                        except (CommandKernelError, SceneSupportError) as exc:
                            admission = str(exc)
                            break
                        finished = time.perf_counter()
                        wall_ms.append((finished - start) * 1000)
                        if args.pace_control:
                            response_ms.append((finished - release) * 1000)
                            timing["observation"].append((observation_end - observation_start) * 1000)
                            timing["arrival_lateness"].append(max(0, observation_end - release) * 1000 if step else 0.0)
                            timing["wake_lateness"].append(max(0, start - max(release, observation_end)) * 1000)
                            timing["handoff"].append(controller.handoff_ms)
                        if audit is not None and step % args.audit_stride == 0:
                            previous_rate = (
                                np.zeros(6) if args.plant_program else cmd.q_dot_cmd - limits.dt * cmd.q_ddot_cmd
                            )
                            label = audit.label(previous_rate, controller.slew, cmd.gripper_norm)
                            audits.update(dynamic_counts(label, cmd.brake_sca_margin, cmd.brake_env_margin))
                            audit_peak = max(audit_peak, label.flange_peak)
                            brake_joint_excess = np.maximum.reduce((
                                brake_joint_excess, controller.q_min - label.joint_min,
                                label.joint_max - controller.q_max,
                            ))
                            if args.brake_records is not None:
                                pairs, context = scene_contexts(scene, frozenset())
                                records.append((f"{profile}/{seed}/{group}/{index}", step, context, pairs, label))
                            direct_stop = label if args.plant_program else audit.label(
                                np.zeros(6), controller.slew, cmd.gripper_norm
                            )
                            reference_stop_peak = max(reference_stop_peak, direct_stop.flange_peak)
                            if direct_stop.stop_reason is not None:
                                reference_stop_labels[direct_stop.stop_reason] += 1
                            if args.audit_plant:
                                prediction = plant.predict(
                                    state.q, state.q_dot, cmd.servo.filtered_target, env.target,
                                    np.zeros(6), controller.test_torque if args.plant_program else np.zeros(6),
                                )
                                output = prediction.position
                                samples = np.minimum(np.arange(len(direct_stop.plant_path) - 1), plant.horizon)
                                bound = output.witness_error[samples]
                                center = output.affine[samples, :, 0]
                                excess = np.abs(direct_stop.plant_path[1:] - center) - bound
                                maximum = float(excess.max())
                                audits["rigid_tube_position_misses"] += int(maximum > np.sqrt(np.finfo(float).eps))
                                rate = np.diff(direct_stop.plant_path, axis=0) / limits.physics_dt
                                velocity = prediction.velocity
                                audits["rigid_tube_velocity_misses"] += int(np.any(
                                    np.abs(rate - velocity.affine[samples, :, 0])
                                    > velocity.witness_error[samples] + np.sqrt(np.finfo(float).eps)
                                ))
                                audit_peak_excess = max(audit_peak_excess, maximum)
                                if direct_stop.stop_reason == "joint:J3":
                                    predicted_j3 = np.max(center[:, 2] + bound[:, 2])
                                    audits["rigid_tube_recognized_J3"] += int(predicted_j3 > controller.q_max[2])
                        solver_ms.append(cmd.safety.qp_ms)
                        env.contacts = set()
                        sample_count = env.box_samples if driver is None else driver.box_checks
                        plant_start = time.perf_counter()
                        if driver is None:
                            outcome = env.step(JointDelta(tuple(limits.dt * cmd.q_dot_cmd), 1 - cmd.gripper_norm))
                            obs = outcome.obs
                            counts.update(outcome.limits["speed_scaled"])
                            stop = outcome.limits.get("protective_stop")
                            expected_samples = SUBSTEPS
                            measured_q = obs.joint_pos
                        else:
                            plant_state = driver.servoj(cmd.q_cmd, gripper_closure=cmd.gripper_norm)
                            plant_end = time.perf_counter()
                            measured_q = plant_state.q
                            env.target = env.q_cmd = driver.reference.copy() if driver.stop is None else cmd.q_cmd.copy()
                            env.record_box_sample(env.data)
                            stop = None if driver.stop is None else {
                                "limit": driver.stop.limit, "value": driver.stop.value, "time_s": driver.stop.time_s,
                            }
                            expected_samples = 1
                        samples = (env.box_samples if driver is None else driver.box_checks) - sample_count
                        if samples < expected_samples:
                            raise RuntimeError(
                                f"SafetyBox called {samples} times in a {expected_samples}-substep tick"
                            )
                        if moving_name is not None:
                            pos = env.part_pose(moving_name)[0]
                            moving_displacement = max(moving_displacement, float(np.linalg.norm(pos - start_part)))
                        applied_reference_error = float(np.max(np.abs(env.target - cmd.q_cmd)))
                        filter_error = max(
                            filter_error, float(np.max(np.abs(env.q_cmd - cmd.next_filtered_target)))
                        )
                        if max(applied_reference_error, filter_error) > np.sqrt(np.finfo(float).eps):
                            raise RuntimeError(
                                "engine modified the reference or the exact filter reconstruction diverged"
                            )
                        servo_position_error = max(
                            servo_position_error, float(np.max(np.abs(cmd.servo.tracking_error)))
                        )
                        servo_velocity_error = max(
                            servo_velocity_error, float(np.max(np.abs(cmd.servo.tracking_error_rate)))
                        )
                        counts.update("contact_" + label for label in env.contacts)
                        counts["joint_command"] += int(
                            np.any(cmd.q_cmd < kin.q_min) or np.any(cmd.q_cmd > kin.q_max)
                        )
                        counts["joint_measured"] += int(
                            np.any(measured_q < kin.q_min) or np.any(measured_q > kin.q_max)
                        )
                        if not args.plant_program:
                            counts["acceleration"] += int(
                                np.any(np.abs(cmd.q_ddot_cmd) > UR12E_Q_DDOT_MAX + np.sqrt(np.finfo(float).eps))
                            )
                        counts["qp_residual"] += int(
                            cmd.max_constraint_residual > np.sqrt(np.finfo(float).eps)
                        )
                        if args.pace_control:
                            cycle_end = time.perf_counter()
                            active_cpu = observation_cpu + (time.thread_time() - command_cpu_start)
                            active_wall = observation_end - observation_start + cycle_end - start
                            timing["plant_and_read"].append((plant_end - plant_start) * 1000)
                            timing["metrics"].append((cycle_end - plant_end) * 1000)
                            timing["cycle_completion"].append((cycle_end - release) * 1000)
                            timing["active_cpu"].append(active_cpu * 1000)
                            timing["active_off_cpu"].append(max(0.0, active_wall - active_cpu) * 1000)
                        if stop:
                            break

                    if driver is not None:
                        obs = env._obs()
                    p, a = errors(
                        goal,
                        obs.ee_pos + kin.base_pos,
                        Rotation.from_quat(np.roll(obs.ee_quat, -1)).as_matrix(),
                    )
                    if args.refresh_ticks is not None:
                        refresh_ms = controller.refresh_times[1:]
                    row = {
                        "index": index,
                        "seed": seed,
                        "profile": profile,
                        "ticks": len(solver_ms),
                        "terminal_mm": p * 1e3,
                        "terminal_rad": a,
                        "flange_peak_mps": env.flange_speed,
                        "torque_peak_ratio": env.torque_peak_ratio,
                        "torque_saturations": env.torque_saturations,
                        "filter_error_rad": filter_error,
                        "servo_position_error_rad": servo_position_error,
                        "servo_velocity_error_rad_s": servo_velocity_error,
                        "counts": dict(counts),
                        "dynamic_labels": dict(audits),
                        "dynamic_flange_peak_mps": audit_peak,
                        "dynamic_joint_excess_rad": brake_joint_excess.tolist(),
                        "max_rigid_tube_position_excess_rad": audit_peak_excess if args.audit_plant else None,
                        "reference_stop_violations": dict(reference_stop_labels),
                        "reference_stop_flange_peak_mps": reference_stop_peak,
                        "moving_displacement_m": moving_displacement,
                        "moving_kick_mps": kick,
                        "moving_posterior_bound_m": estimator.translation_drift.get(moving_name, 0.0),
                        "stop": stop,
                        "inadmissible": admission,
                        "startup_ms": startup_ms,
                        "late_refreshes": controller.late_refreshes if args.refresh_ticks is not None else 0,
                        "rejected_refreshes": controller.rejected_refreshes if args.refresh_ticks is not None else 0,
                    }
                    print(group, row, file=sys.stderr, flush=True)
                    agg = metrics.setdefault(group, {"runs": [], "qp": [], "wall": [], "refresh": [], "response": []})
                    agg["runs"].append(row)
                    agg["qp"].extend(solver_ms)
                    agg["wall"].extend(wall_ms)
                    agg["refresh"].extend(refresh_ms)
                    agg["response"].extend(response_ms)
                    if args.pace_control:
                        for phase, values in timing.items():
                            agg.setdefault(phase, []).extend(values)

        report["rollouts"] = {}
        if selected is not None and selected - metrics.keys():
            ap.error(f"unknown rollout groups: {', '.join(sorted(selected - metrics.keys()))}")
        if args.brake_records is not None:
            brake_policy = SERVOJ_BRAKE_POLICY if args.servoj else ("hold-reference" if args.plant_program else "slew")
            save_brake_records(args.brake_records, records, pack_sha, brake_policy)
        if audit_braking:
            report["dynamic_audit"] = {
                "near_threshold_logit_band": NEAR_THRESHOLD_LOGIT,
                "target_gripper_closure": args.gripper_closure,
                "audit_stride": args.audit_stride,
            }
        for group, data in metrics.items():
            rows = data["runs"]
            counts = Counter()
            audit_counts = Counter()
            reference_stops = Counter()
            for row in rows:
                counts.update(row["counts"])
                audit_counts.update(row["dynamic_labels"])
                reference_stops.update(row["reference_stop_violations"])
            report["rollouts"][group] = {
                "episodes": len(rows),
                "ticks": len(data["qp"]),
                "median_terminal_mm": float(np.median([r["terminal_mm"] for r in rows])),
                "max_terminal_mm": max(r["terminal_mm"] for r in rows),
                "max_terminal_rad": max(r["terminal_rad"] for r in rows),
                "max_flange_mps": max((r["flange_peak_mps"] for r in rows if r["ticks"]), default=None),
                "max_torque_peak_ratio": max(r["torque_peak_ratio"] for r in rows),
                "actuator_saturation_samples": sum(r["torque_saturations"] for r in rows),
                "max_filter_error_rad": max(r["filter_error_rad"] for r in rows),
                "max_servo_position_error_rad": max(r["servo_position_error_rad"] for r in rows),
                "max_servo_velocity_error_rad_s": max(r["servo_velocity_error_rad_s"] for r in rows),
                "protective_stops": [r["stop"] for r in rows if r["stop"]],
                "inadmissible": [r["inadmissible"] for r in rows if r["inadmissible"]],
                "constraint_counts": dict(counts),
                "dynamic_labels": dict(audit_counts),
                "reference_stop_violations": dict(reference_stops),
                "reference_stop_flange_peak_mps": max(r["reference_stop_flange_peak_mps"] for r in rows)
                if audit_braking else None,
                "max_moving_displacement_m": max(r["moving_displacement_m"] for r in rows),
                "max_moving_kick_mps": max(r["moving_kick_mps"] for r in rows),
                "max_moving_posterior_bound_m": max(r["moving_posterior_bound_m"] for r in rows),
                "dynamic_flange_peak_mps": max(r["dynamic_flange_peak_mps"] for r in rows)
                if audit_braking
                else None,
                "dynamic_joint_excess_rad": np.max([r["dynamic_joint_excess_rad"] for r in rows], axis=0).tolist()
                if audit_braking
                else None,
                "max_rigid_tube_position_excess_rad": max(r["max_rigid_tube_position_excess_rad"] for r in rows)
                if args.audit_plant
                else None,
                "qp_ms_p50_p95_p99_max": percentiles(data["qp"]) if data["qp"] else None,
                "controller_ms_p50_p95_p99_max": percentiles(data["wall"]) if data["wall"] else None,
                "refresh_ms_p50_p95_p99_max": percentiles(data["refresh"]) if data["refresh"] else None,
                "max_startup_ms": max((r["startup_ms"] for r in rows if r["startup_ms"] is not None), default=None),
                "late_refreshes": sum(r["late_refreshes"] for r in rows),
                "rejected_refreshes": sum(r["rejected_refreshes"] for r in rows),
                "chart_handoffs": len(data["refresh"]) - sum(r["rejected_refreshes"] for r in rows),
                "fast_deadline_misses": sum(ms > limits.dt * 1000 for ms in data["wall"]),
                "paced_response_ms_p50_p95_p99_max": percentiles(data["response"]) if data["response"] else None,
                "paced_deadline_misses": sum(ms > limits.dt * 1000 for ms in data["response"])
                if data["response"] else None,
                "paced_cycle_deadline_misses": sum(ms > limits.dt * 1000 for ms in data["cycle_completion"])
                if data.get("cycle_completion") else None,
                "paced_phase_ms_p50_p95_p99_max": {
                    phase: percentiles(data[phase]) for phase in (
                        "observation", "wake_lateness", "arrival_lateness", "handoff", "plant_and_read", "metrics",
                        "cycle_completion", "active_cpu", "active_off_cpu",
                    ) if phase in data and data[phase]
                },
                "missed_cycle_ms_p50_p95_p99_max": {
                    phase: percentiles(samples)
                    for phase in ("active_cpu", "active_off_cpu", "arrival_lateness", "wake_lateness",
                                  "observation", "wall", "handoff", "plant_and_read", "metrics")
                    if (samples := [
                        ms for ms, cycle in zip(data.get(phase, ()), data.get("cycle_completion", ()), strict=True)
                        if cycle > limits.dt * 1000
                    ])
                } if data.get("cycle_completion") else {},
            }
        for label, key in (("qp", "qp_ms_p50_p95_p99_max"), ("wall", "controller_ms_p50_p95_p99_max")):
            values = [ms for data in metrics.values() for ms in data[label]]
            report[key] = percentiles(values) if values else None
        print(json.dumps(report, indent=2))
    finally:
        if args.refresh_ticks is not None and controller is not None:
            controller.close()
        if driver is not None:
            driver.close()
        env.close()


if __name__ == "__main__":
    main()
