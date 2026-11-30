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

from brain.control.cell_clearance import CellClearance
from brain.control.dq_kinematics import CELL_HOME_Q, UR12eDQKinematics
from brain.control.vpp_controller import (
    CONTROL_DT,
    FLANGE_SPEED_LIMIT,
    JOINT_STEP_CAP,
    SERVO_LOOKAHEAD,
    VPPController,
)
from brain.types import PoseSE3, RobotState, TwistCommand


def errors(pose, pos, rotation):
    return (
        float(np.linalg.norm(pose.pos - pos)),
        float(Rotation.from_matrix(pose.rot_matrix() @ rotation.T).magnitude()),
    )


def frame_audit(env, kin, rng, samples=128):
    """Audit direct MuJoCo poses and independent analytical site Jacobians."""
    model = env.model
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in kin.joint_names]
    qpos = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    tcp = model.site("gripperframe").id
    maxima = {}
    jacobian_max = 0.0
    positions = np.vstack((CELL_HOME_Q, rng.uniform(kin.q_min, kin.q_max, size=(samples - 1, 6))))
    for q in positions:
        data.qpos[qpos] = q
        mujoco.mj_forward(model, data)
        frames, _, _ = kin.fk_chain(q)
        named = {
            name: (PoseSE3.from_pos_rot(*frames[name]), data.body(name))
            for name in frames
            if name != "gripper_link"
        }
        tool = kin.official_tool_frames(q)
        named.update(
            {
                "tool0": (kin.fk_tool0(q), data.body("tool0")),
                "flange": (tool["flange"], data.body("flange")),
                "gripper/base_mount": (tool["gripper/base_mount"], data.body("gripper/base_mount")),
                "gripperframe": (kin.fk_ee(q), data.site(tcp)),
                "wrist_mount_puck_collision": (
                    tool["wrist_mount_puck_collision"],
                    data.geom("wrist_mount_puck_collision"),
                ),
                "wrist_camera_collision": (
                    tool["wrist_camera_collision"],
                    data.geom("wrist_camera_collision"),
                ),
                "wrist": (tool["wrist"], data.camera("wrist")),
            }
        )
        for name, (expected, actual) in named.items():
            error = errors(expected, actual.xpos, actual.xmat.reshape(3, 3))
            maxima[name] = np.maximum(maxima.get(name, np.zeros(2)), error).tolist()
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, tcp)
        jacobian_max = max(jacobian_max, float(np.abs(kin.jacobian(q) - np.vstack((jp, jr))[:, dofs]).max()))
    return {"samples": samples, "max_m_rad": maxima, "max_abs_jacobian_error": jacobian_max}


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


def percentiles(values):
    return np.percentile(values, [50, 95, 99, 100]).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--reaches", type=int, default=12)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--frames-only", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["RC_SAFETY_STOP"] = "enforce"
    sys.path.insert(0, str(args.pack_dir / "engine"))
    from rc_engine import cell
    from rc_engine.embodiment import GRIPPER_ACTUATOR, PHYSICS_DT, robot_spec
    from rc_engine.schema import JointDelta
    from rc_engine.tasks.fixture import FIXTURE_SPEC, NOMINAL_POSE
    from rc_engine.tasks.tabletop import TabletopEnv

    class MeasuredCell(TabletopEnv):
        def _check_box(self, data):
            super()._check_box(data)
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
                        if "fixture" not in self.first_contacts:
                            self.first_contacts["fixture"] = {
                                "step": self.step_count + 1,
                                "geom_pair": [
                                    self.model.geom(i).name or self.model.body(self.model.geom_bodyid[i]).name
                                    for i in (a, b)
                                ],
                                "penetration_m": float(-contact.dist),
                            }
                    else:
                        self.contacts.add("other")

    rng = np.random.default_rng(args.seed)
    kin = UR12eDQKinematics.official_cell()
    env = MeasuredCell(args.task)
    try:
        report = {
            "mujoco": mujoco.__version__,
            "pack": (args.pack_dir / "PUBLISHED_FROM").read_text().strip(),
            "frames": frame_audit(env, kin, rng),
        }
        if args.frames_only:
            print(json.dumps(report, indent=2))
            return

        env.render = False
        # Calibrated CAD model, independent of the live episode and its parts.
        spec = robot_spec()
        table = cell.TABLE
        half_height = table["thickness"] / 2
        spec.body("base_link").pos = kin.base_pos
        spec.worldbody.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[*table["centre_xy"], -half_height],
            quat=np.roll(Rotation.from_euler("z", table["yaw_deg"], degrees=True).as_quat(), 1),
            size=[table["size"][0] / 2, table["size"][1] / 2, half_height],
        )
        fixture_body = spec.worldbody.add_body(
            name="fixture",
            pos=[NOMINAL_POSE.x, NOMINAL_POSE.y, 0.0],
            quat=NOMINAL_POSE.quat(),
        )
        # Enclose the block and tray shelves; insertion through those envelopes
        # requires explicitly exempting the matching planned contact pairs.
        block = FIXTURE_SPEC["block"]
        hx, hy = np.asarray(FIXTURE_SPEC["footprint"]) / 2
        for name, bounds in (
            ("fixture_block", (block["x"], block["y"], (0, block["top_z"]))),
            ("fixture_tray", ((-hx, block["x"][0]), (-hy, hy), (0, FIXTURE_SPEC["tray"]["wall_top_z"]))),
        ):
            low, high = np.asarray(bounds).T / 1000
            fixture_body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(low + high) / 2,
                size=(high - low) / 2,
            )
        calibration = spec.compile()
        open_gripper = mujoco.MjData(calibration)
        open_gripper.qpos[:6] = CELL_HOME_Q
        open_gripper.ctrl[:6] = CELL_HOME_Q
        open_gripper.ctrl[calibration.actuator(GRIPPER_ACTUATOR).id] = 0.0
        # Match the official cell's 40 substep reset settling at open aperture.
        for _ in range(40):
            mujoco.mj_step(calibration, open_gripper)
        tool_q = {
            calibration.joint(i).name: open_gripper.qpos[calibration.jnt_qposadr[i]]
            for i in range(6, calibration.njnt)
        }
        pad_compliance_m = max(
            calibration.geom(name).solimp[2] for name in ("gripper/right_pad1", "gripper/left_pad1")
        )
        guard = CellClearance(
            calibration,
            kin.joint_names,
            robot_root="base_link",
            query_distance_m=FLANGE_SPEED_LIMIT * (CONTROL_DT + SERVO_LOOKAHEAD),
            fixed_joint_positions=tool_q,
            calibration_error_m=pad_compliance_m + PHYSICS_DT * FLANGE_SPEED_LIMIT,
        )
        controller = VPPController(kinematics=kin, cell_clearance=guard)
        metrics = {}
        for group, index, goal, amplitude in goals(kin, ROOT, rng, args.reaches):
            obs = env.reset(args.seed, {"profile": "nominal"})
            controller.reset(CELL_HOME_Q)
            solver_ms, wall_ms = [], []
            counts = Counter()
            env.flange_speed = 0.0
            env.first_contacts = {}
            stop = None
            peak_slack = 0.0
            sca_peak = float("inf")
            for step in range(args.steps):
                state = RobotState(
                    obs.joint_pos, obs.joint_vel, kin.fk_ee(obs.joint_pos), 1 - obs.gripper, step * CONTROL_DT
                )
                angular_error = Rotation.from_matrix(
                    goal.rot_matrix() @ state.ee_pose.rot_matrix().T
                ).as_rotvec()
                twist = TwistCommand(
                    amplitude * (goal.pos - state.ee_pose.pos) / SERVO_LOOKAHEAD,
                    amplitude * angular_error / SERVO_LOOKAHEAD,
                    0.0,
                    group,
                )
                start = time.perf_counter()
                cmd = controller.step(state, twist)
                wall_ms.append((time.perf_counter() - start) * 1000)
                delta = CONTROL_DT * cmd.q_dot_cmd
                env.contacts = set()
                outcome = env.step(JointDelta(tuple(delta), 1 - cmd.gripper_norm))
                obs = outcome.obs
                counts.update(outcome.limits["speed_scaled"])
                counts.update("contact_" + label for label in env.contacts)
                counts["joint_command"] += int(np.any(cmd.q_cmd < kin.q_min) or np.any(cmd.q_cmd > kin.q_max))
                counts["joint_measured"] += int(
                    np.any(obs.joint_pos < kin.q_min) or np.any(obs.joint_pos > kin.q_max)
                )
                counts["acceleration"] += int(
                    np.any(
                        np.abs(cmd.q_ddot_cmd)
                        > JOINT_STEP_CAP / CONTROL_DT / SERVO_LOOKAHEAD + np.sqrt(np.finfo(float).eps)
                    )
                )
                counts["qp_residual"] += int(cmd.max_constraint_residual > np.sqrt(np.finfo(float).eps))
                counts["viability_slack"] += int(cmd.safety.slack > np.sqrt(np.finfo(float).eps))
                counts["sca_active"] += int(cmd.safety.sca_active)
                solver_ms.append(cmd.safety.qp_ms)
                peak_slack = max(peak_slack, cmd.safety.slack)
                sca_peak = min(sca_peak, cmd.predicted_sca_margin)
                stop = outcome.limits.get("protective_stop")
                if stop:
                    break
            p, a = errors(
                goal, obs.ee_pos + kin.base_pos, Rotation.from_quat(np.roll(obs.ee_quat, -1)).as_matrix()
            )
            row = {
                "index": index,
                "steps": len(solver_ms),
                "terminal_m": p,
                "terminal_rad": a,
                "flange_peak_mps": env.flange_speed,
                "qp_ms": percentiles(solver_ms),
                "controller_ms": percentiles(wall_ms),
                "counts": dict(counts),
                "stop": stop,
                "first_contacts": env.first_contacts,
                "max_slack": peak_slack,
                "min_predicted_sca_margin": sca_peak,
            }
            print(group, row, file=sys.stderr, flush=True)
            aggregate = metrics.setdefault(group, {"runs": [], "qp": [], "wall": []})
            aggregate["runs"].append(row)
            aggregate["qp"].extend(solver_ms)
            aggregate["wall"].extend(wall_ms)
        report["rollouts"] = {}
        for group, data in metrics.items():
            rows = data["runs"]
            counts = Counter()
            for row in rows:
                counts.update(row["counts"])
            report["rollouts"][group] = {
                "episodes": len(rows),
                "ticks": len(data["qp"]),
                "median_terminal_mm": float(np.median([r["terminal_m"] for r in rows]) * 1e3),
                "max_terminal_mm": max(r["terminal_m"] for r in rows) * 1e3,
                "max_terminal_rad": max(r["terminal_rad"] for r in rows),
                "max_flange_mps": max(r["flange_peak_mps"] for r in rows),
                "protective_stops": [r["stop"] for r in rows if r["stop"]],
                "constraint_counts": dict(counts),
                "qp_ms_p50_p95_p99_max": percentiles(data["qp"]),
                "controller_ms_p50_p95_p99_max": percentiles(data["wall"]),
                "first_fixture_contacts": [
                    r["first_contacts"]["fixture"] for r in rows if "fixture" in r["first_contacts"]
                ],
            }
        report["qp_ms_p50_p95_p99_max"] = percentiles([ms for data in metrics.values() for ms in data["qp"]])
        report["controller_ms_p50_p95_p99_max"] = percentiles(
            [ms for data in metrics.values() for ms in data["wall"]]
        )
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
