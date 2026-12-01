"""Paced a4979fc servoJ rollout with the production controller and packet drops."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_Q_DOT_MAX, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
from brain.control.mujoco_driver import MujocoURDriver
from brain.control.payload_bounds import rigid_payload_bounds
from brain.control.vpp_controller import CommandKernelError, VPPController
from brain.types import PoseSE3, TwistCommand


def observe_scene(env):
    # Synthetic estimator means, with the same feature units as round 3.
    pose_cov = np.diag(np.repeat([0.004**2, np.deg2rad(2)**2], 3))
    fixture = env.fixture_pose
    objects = [SceneObject(
        "fixture", "fixture", PoseSE3(np.array([fixture.x, fixture.y, 0.]), np.roll(fixture.quat(), -1)), pose_cov
    )]
    for part in env.task.parts:
        body = env.part_body[part.name]
        p, quat = env.data.xpos[body].copy(), env.data.xquat[body].copy()
        objects.append(SceneObject(part.name, part.part.shape, PoseSE3(p, np.roll(quat, -1)), pose_cov,
                                   catalogue_id=part.part.part_id))
    plane = TablePlane(np.array([0., 0., 1.]), 0., np.diag([0., 0., 0., .003**2]))
    return ViabilityScene(tuple(objects), plane)


def run(args):
    os.environ["RC_PACK_DIR"] = str(args.pack)
    engine_limits()
    from rc_engine.tasks.tabletop import TabletopEnv

    if args.cpu_pair:
        os.sched_setaffinity(0, {args.cpu_pair[0]})
    env = TabletopEnv(args.task)
    env.render = False
    kin = UR12eDQKinematics.official_cell()
    objects = [SimpleNamespace(id=shape, type_id=shape) for shape in ("bolt", "nut", "washer")]
    hypotheses = [SimpleNamespace(object_id=o.id, T_hand_object=np.eye(4), pose_covariance=np.zeros((6, 6)),
                                  probability=1.) for o in objects]
    wrench_budget = rigid_payload_bounds(SimpleNamespace(objects=objects, held_parts=hypotheses), kin.tcp_offset,
                                          np.linalg.norm(env.model.opt.gravity)).gravity
    controller = VPPController(kin, refresh_cpu=None if not args.cpu_pair else args.cpu_pair[1],
                               disturbance_torque=wrench_budget)
    try:
        env.reset(args.seed, {"profile": args.profile})
        q0 = CELL_HOME_Q + np.deg2rad(args.start_offset_deg)
        env.data.qpos[:6] = env.data.ctrl[:6] = q0
        env.data.qvel[:6] = 0
        mujoco.mj_forward(env.model, env.data)
        driver = MujocoURDriver(env.model, env.data, env.part_body, controller.servo, kinematics=controller.kin)
        state = driver.read()
        scene = observe_scene(env)
        goal = q0 + np.deg2rad(args.delta_deg)
        dt = controller.limits.dt

        def intent(measurement):
            desired = np.clip((goal - measurement.q) / controller.servo.lookahead_s,
                              -UR12E_Q_DOT_MAX, UR12E_Q_DOT_MAX)
            twist = controller.kin.jacobian(measurement.q) @ desired
            return TwistCommand(twist[:3], twist[3:], measurement.gripper_norm, "paced target")

        cmd = intent(state)
        controller.refresh(state, scene, twist_cmd=cmd)
        start_time = state.timestamp
        release = time.perf_counter()
        compute_ms, qp_ms, cycle_ms = [], [], []
        faults = Counter()
        flange = torque = 0.
        qdot_peak = np.zeros(6)
        trace = []
        reached = None
        for i in range(round(args.seconds / dt)):
            target_time = release + i * dt
            while time.perf_counter() < target_time:
                pass
            start = time.perf_counter()
            try:
                command = controller.step(state, cmd, scene=scene)
            except CommandKernelError as error:
                faults[str(error)] += 1
                break
            command_time = time.perf_counter()
            injected = bool(args.drop_every and (i + 1) % args.drop_every == 0)
            late_command = command_time > target_time + dt
            drop = injected or late_command
            state = driver.servoj(command.q_cmd, gripper_closure=command.gripper_norm, drop=drop)
            flange = max(flange, driver.box.speed(env.data))
            torque = max(torque, float(np.max(np.abs(state.tau) / env.model.actuator_forcerange[:6, 1])))
            qdot_peak = np.maximum(qdot_peak, np.abs(state.q_dot))
            cmd = intent(state)
            finished = time.perf_counter()
            compute_ms.append((command_time - start) * 1000)
            cycle_ms.append((finished - target_time) * 1000)
            qp_ms.append(command.safety.qp_ms)
            faults["injected_drops"] += int(injected)
            faults["late_commands"] += int(late_command)
            if reached is None and np.max(np.abs(np.rad2deg(goal - state.q))) <= args.goal_tol_deg:
                reached = state.timestamp - start_time
            if i % round(controller.servo.lookahead_s / dt) == 0:
                trace.append([state.timestamp, np.rad2deg(state.q - q0).tolist(),
                              controller._margins.tolist(), controller.chart.reference_width.tolist(),
                              {"rate": command.q_dot_cmd.tolist(), "rows": controller.row_count,
                               "lag": (state.servo_reference - state.q).tolist(),
                               "force": controller.chart.force.tolist(), "bound": command.flange_bound_mps}])
            if driver.stop:
                faults[driver.stop.limit] += 1
                break
        summary = {
            "seconds": state.timestamp - start_time, "goal_deg": args.delta_deg, "travel_deg": np.rad2deg(state.q - q0).tolist(),
            "terminal_mm": 1000 * np.linalg.norm(controller.kin.fk_ee(goal).pos - state.ee_pose.pos),
            "peak_joint_rad_s": qdot_peak.tolist(), "peak_flange_mps": flange, "peak_torque_ratio": torque,
            "ticks": len(cycle_ms), "late_cycles": sum(t > 1000 * dt for t in cycle_ms),
            "within_goal_s": reached, "goal_tolerance_deg": args.goal_tol_deg,
            "dropped_ticks": controller.dropped_ticks, "refreshes": controller.handoffs,
            "late_refreshes": controller.late_refreshes, "rejected_refreshes": controller.rejected_refreshes,
            "refresh_rejections": dict(controller.refresh_rejections),
            "faults": dict(faults), "trace": trace,
        }
        for name, values in (("qp", qp_ms), ("compute", compute_ms), ("cycle", cycle_ms),
                             ("refresh", controller.refresh_times)):
            summary[f"{name}_ms_p50_p95_p99_max"] = np.percentile(values, [50, 95, 99, 100]).tolist() if values else []
        return summary
    finally:
        controller.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--delta-deg", nargs=6, type=float, default=[90., 0., 0., 0., 0., 0.])
    parser.add_argument("--start-offset-deg", nargs=6, type=float, default=[0.]*6)
    parser.add_argument("--goal-tol-deg", type=float, default=1.)
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--seed", type=int, default=631)
    parser.add_argument("--task", default="bolt_to_tray")
    parser.add_argument("--profile", default="public")
    parser.add_argument("--cpu-pair", nargs=2, type=int)
    parser.add_argument("--drop-every", type=int, default=0)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
