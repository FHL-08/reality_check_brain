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

from brain.control.dq_kinematics import CELL_HOME_Q, UR12E_Q_DDOT_MAX, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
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
        self.sigma = rng.uniform(0.002, 0.006, len(self.names))
        self.angle_sigma = rng.uniform(np.deg2rad(1), np.deg2rad(3), len(self.names))
        self.bias = rng.normal(size=(len(self.names), 3)) * self.sigma[:, None]
        self.rotation_bias = Rotation.from_rotvec(
            rng.normal(size=(len(self.names), 3)) * self.angle_sigma[:, None]
        )
        table_sd = rng.uniform(0.0005, 0.006)
        self.table = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0, np.diag([0.0, 0.0, 0.0, table_sd**2]))

    def estimate(self, env):
        fixture = env.fixture_pose
        poses = [
            (
                np.array([fixture.x, fixture.y, 0.0]),
                Rotation.from_quat(np.roll(fixture.quat(), -1)).as_matrix(),
            )
        ]
        poses.extend(env.part_pose(name) for name, _ in self.names[1:])
        objects = []
        for i, ((name, shape), (pos, R)) in enumerate(zip(self.names, poses, strict=True)):
            rotation = self.rotation_bias[i] * Rotation.from_matrix(R)
            covariance = np.diag(
                np.r_[np.repeat(self.sigma[i] ** 2, 3), np.repeat(self.angle_sigma[i] ** 2, 3)]
            )
            objects.append(
                SceneObject(name, shape, PoseSE3(pos + self.bias[i], rotation.as_quat()), covariance)
            )
        return ViabilityScene(tuple(objects), self.table)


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
    args = ap.parse_args()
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
            self.box_samples += 1
            self.flange_speed = max(self.flange_speed, self._box.speed(data))
            for contact in data.contact:
                if contact.dist >= 0:
                    continue
                a, b = contact.geom
                arm_a, arm_b = self._robot_geom[[a, b]]
                if arm_a and arm_b:
                    self.contacts.add("self")
                elif arm_a != arm_b:
                    other = b if arm_a else a
                    if other == self.model.geom("table").id:
                        self.contacts.add("table")
                    elif self.model.geom_bodyid[other] == self.model.body("fixture").id:
                        self.contacts.add("fixture")
                    else:
                        self.contacts.add("part")

    limits = engine_limits()
    rng = np.random.default_rng(seeds[0])
    kin = UR12eDQKinematics.official_cell()
    env = MeasuredCell(args.task)
    try:
        report = {"mujoco": mujoco.__version__, "pack": pack_sha, "frames": frame_audit(env, kin, rng)}
        if args.frames_only:
            print(json.dumps(report, indent=2))
            return
        env.render = False
        controller = VPPController(kinematics=kin)
        metrics = {}
        for profile in profiles:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                for group, index, goal, amplitude in goals(kin, ROOT, rng, args.reaches):
                    if selected is not None and group not in selected:
                        continue
                    obs = env.reset(seed, {"profile": profile})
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
                    if group == "moving-part":
                        part = next(iter(env.part_dof))
                        env.data.qvel[env.part_dof[part] + 1] = 0.12
                    controller.reset(initial)
                    estimator = SceneObservation(rng, env)
                    if profile != "nominal" and group == "fixture":
                        pose = env.fixture_pose
                        goal = PoseSE3(np.r_[pose.x, pose.y, goal.pos[2]], goal.quat_xyzw)

                    solver_ms, wall_ms = [], []
                    counts = Counter()
                    env.flange_speed = 0.0
                    env.box_samples = 0
                    stop = admission = None
                    for step in range(args.steps):
                        state = RobotState(
                            obs.joint_pos,
                            obs.joint_vel,
                            kin.fk_ee(obs.joint_pos),
                            1 - obs.gripper,
                            step * limits.dt,
                        )
                        angular_error = Rotation.from_matrix(
                            goal.rot_matrix() @ state.ee_pose.rot_matrix().T
                        ).as_rotvec()
                        twist = TwistCommand(
                            amplitude * (goal.pos - state.ee_pose.pos) / limits.servo_lookahead_s,
                            amplitude * angular_error / limits.servo_lookahead_s,
                            0.0,
                            group,
                        )
                        scene = estimator.estimate(env)
                        start = time.perf_counter()
                        try:
                            cmd = controller.step(state, twist, scene=scene)
                        except CommandKernelError as exc:
                            admission = str(exc)
                            break
                        wall_ms.append((time.perf_counter() - start) * 1000)
                        solver_ms.append(cmd.safety.qp_ms)
                        env.contacts = set()
                        sample_count = env.box_samples
                        outcome = env.step(JointDelta(tuple(limits.dt * cmd.q_dot_cmd), 1 - cmd.gripper_norm))
                        samples = env.box_samples - sample_count
                        if samples < SUBSTEPS:
                            raise RuntimeError(
                                f"SafetyBox called {samples} times in a {SUBSTEPS}-substep tick"
                            )
                        obs = outcome.obs
                        counts.update(outcome.limits["speed_scaled"])
                        counts.update("contact_" + label for label in env.contacts)
                        counts["joint_command"] += int(
                            np.any(cmd.q_cmd < kin.q_min) or np.any(cmd.q_cmd > kin.q_max)
                        )
                        counts["joint_measured"] += int(
                            np.any(obs.joint_pos < kin.q_min) or np.any(obs.joint_pos > kin.q_max)
                        )
                        counts["acceleration"] += int(
                            np.any(np.abs(cmd.q_ddot_cmd) > UR12E_Q_DDOT_MAX + np.sqrt(np.finfo(float).eps))
                        )
                        counts["qp_residual"] += int(
                            cmd.max_constraint_residual > np.sqrt(np.finfo(float).eps)
                        )
                        stop = outcome.limits.get("protective_stop")
                        if stop:
                            break

                    p, a = errors(
                        goal,
                        obs.ee_pos + kin.base_pos,
                        Rotation.from_quat(np.roll(obs.ee_quat, -1)).as_matrix(),
                    )
                    row = {
                        "index": index,
                        "seed": seed,
                        "profile": profile,
                        "ticks": len(solver_ms),
                        "terminal_mm": p * 1e3,
                        "terminal_rad": a,
                        "flange_peak_mps": env.flange_speed,
                        "counts": dict(counts),
                        "stop": stop,
                        "inadmissible": admission,
                    }
                    print(group, row, file=sys.stderr, flush=True)
                    agg = metrics.setdefault(group, {"runs": [], "qp": [], "wall": []})
                    agg["runs"].append(row)
                    agg["qp"].extend(solver_ms)
                    agg["wall"].extend(wall_ms)

        report["rollouts"] = {}
        for group, data in metrics.items():
            rows = data["runs"]
            counts = Counter()
            for row in rows:
                counts.update(row["counts"])
            report["rollouts"][group] = {
                "episodes": len(rows),
                "ticks": len(data["qp"]),
                "median_terminal_mm": float(np.median([r["terminal_mm"] for r in rows])),
                "max_terminal_mm": max(r["terminal_mm"] for r in rows),
                "max_terminal_rad": max(r["terminal_rad"] for r in rows),
                "max_flange_mps": max((r["flange_peak_mps"] for r in rows if r["ticks"]), default=None),
                "protective_stops": [r["stop"] for r in rows if r["stop"]],
                "inadmissible": [r["inadmissible"] for r in rows if r["inadmissible"]],
                "constraint_counts": dict(counts),
                "qp_ms_p50_p95_p99_max": percentiles(data["qp"]) if data["qp"] else None,
                "controller_ms_p50_p95_p99_max": percentiles(data["wall"]) if data["wall"] else None,
            }
        for label, key in (("qp", "qp_ms_p50_p95_p99_max"), ("wall", "controller_ms_p50_p95_p99_max")):
            values = [ms for data in metrics.values() for ms in data[label]]
            report[key] = percentiles(values) if values else None
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
