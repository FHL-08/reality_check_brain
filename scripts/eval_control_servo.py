"""Compare the final engine's substep speed with its frozen, unsaturated PD model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX, UR12eDQKinematics


def frozen_pd_step(mass, kp, kv, dt, alpha, q, v, filtered, reference, u, substeps):
    """Constant-mass implicit velocity Euler, with the engine's target filter and feed-forward."""
    targets = []
    velocities = []
    r_next = reference + substeps * dt * u
    lhs = mass + dt * np.diag(kv)
    for _ in range(substeps):
        filtered = filtered + alpha * (r_next - filtered)
        v = np.linalg.solve(lhs, mass @ v + dt * (kp * (filtered - q) + kv * u))
        q = q + dt * v
        targets.append(filtered)
        velocities.append(v)
    return q, v, targets[-1], np.asarray(velocities)


def frozen_affine_trajectory(mass, bias, kp, kv, dt, alpha, q, v, filtered, reference, substeps, ticks):
    """Columns [constant, d/du_1, ...] under one action and a held reference."""
    size = len(q)
    eye = np.eye(size)
    zero = np.zeros_like(eye)
    q = np.column_stack((q, zero))
    v = np.column_stack((v, zero))
    f = np.column_stack((filtered, zero))
    final_reference = np.column_stack((reference, substeps * dt * eye))
    command = np.column_stack((np.zeros(size), eye))
    b = np.column_stack((bias, zero))
    mat = mass + dt * np.diag(kv)
    positions, velocities, efforts, filters = [], [], [], []
    for sample in range(substeps * ticks):
        rate = command if sample < substeps else np.zeros_like(command)
        f += alpha * (final_reference - f)
        efforts.append(kp[:, None] * (f - q) + kv[:, None] * (rate - v))
        v = np.linalg.solve(mat, mass @ v + dt * (kp[:, None] * (f - q) + kv[:, None] * rate - b))
        q = q + dt * v
        positions.append(q)
        velocities.append(v)
        filters.append(f.copy())
    return tuple(np.asarray(x) for x in (positions, velocities, efforts, filters))


def audit_affine(env, seed, profile, dt, substeps, physics_dt, lookahead, kp, kv, labels, JointDelta):
    report = {}
    scratch = mujoco.MjData(env.model)
    mass = np.empty((env.model.nv, env.model.nv))
    force_cap = env.model.actuator_forcerange[:6, 1]
    for name, joint in labels:
        env.reset(seed, {"profile": profile})
        axis = np.eye(6)[joint]
        cases = {"stop": (axis, np.zeros(6)), "reversal": (axis, -axis)}
        for case, rates in cases.items():
            env.reset(seed, {"profile": profile})
            extrema = []
            for rate in rates:
                mujoco.mj_copyData(scratch, env.model, env.data)
                mujoco.mj_forward(env.model, scratch)
                mujoco.mj_fullM(env.model, scratch, mass)
                M = mass[:6, :6]
                bias = scratch.qfrc_bias[:6] - scratch.qfrc_passive[:6]
                q, v = scratch.qpos[:6], scratch.qvel[:6]
                p, z, tau, _ = frozen_affine_trajectory(
                    M, bias, kp, kv, physics_dt, physics_dt / lookahead,
                    q, v, env.q_cmd, env.target, substeps, 12,
                )
                coeff = np.r_[1.0, rate]
                env.trace = []
                env.servo_observation = []
                result = env.step(JointDelta(tuple(dt * rate), 1.0))
                measured = np.asarray(env.servo_observation)[:substeps]
                expected_p, expected_v, expected_tau = p[:substeps] @ coeff, z[:substeps] @ coeff, tau[:substeps] @ coeff
                extrema.append({
                    "q_err_rad": float(np.max(np.abs(expected_p - measured[:, :6]))),
                    "v_err_rad_s": float(np.max(np.abs(expected_v - measured[:, 6:12]))),
                    "predicted_peak_effort_fraction": (np.max(np.abs(expected_tau), axis=0) / force_cap).tolist(),
                    "measured_peak_effort_fraction": (np.max(np.abs(measured[:, 12:]), axis=0) / force_cap).tolist(),
                    "off_diagonal_mass_max": float(np.max(np.abs(M - np.diag(np.diag(M))))),
                    "flange_peak_mps": max(env.trace),
                    "protective_stop": result.limits.get("protective_stop"),
                })
                if result.limits.get("protective_stop"):
                    break
            report[f"{name}/{case}"] = extrema
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=("nominal", "public", "eval"), default="nominal")
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_PACK_DIR"] = str(args.pack_dir.resolve())
    sys.path.insert(0, str(args.pack_dir / "engine"))
    from rc_engine import arm_limits
    from rc_engine.embodiment import ARM_KP, ARM_KV, HOME_Q, PHYSICS_DT, SERVOJ_LOOKAHEAD
    from rc_engine.schema import JointDelta
    from rc_engine.tasks.tabletop import CONTROL_DT, SUBSTEPS, TabletopEnv

    if not hasattr(arm_limits, "SafetyBox") or not callable(getattr(TabletopEnv, "_check_box", None)):
        parser.error("the selected engine must implement the substep SafetyBox check")

    class ServoCell(TabletopEnv):
        def _check_box(self, data):
            super()._check_box(data)
            self.trace.append(self._box.speed(data))
            self.servo_observation.append(np.r_[data.qpos[:6], data.qvel[:6], data.qfrc_actuator[:6]])

    env = ServoCell("bolt_to_tray")
    try:
        env.render = False
        env.reset(args.seed, {"profile": args.profile})
        if not env.enforce_safety_stop:
            raise RuntimeError("protective stop enforcement is required")
        kin = UR12eDQKinematics.official_cell()
        ref = np.asarray(HOME_Q, float)
        kp, kv = np.asarray(ARM_KP), np.asarray(ARM_KV)
        mass = np.empty((env.model.nv, env.model.nv))
        mujoco.mj_fullM(env.model, env.data, mass)
        M = mass[:6, :6]
        q = env.data.qpos[:6].copy()
        v = env.data.qvel[:6].copy()
        filtered = ref.copy()
        run = []
        # This increment and the subsequent return to zero both satisfy the
        # braking acceleration change limit of every moving joint.
        speed = CONTROL_DT * UR12E_Q_DDOT_MAX.min()
        for u in (np.array([0, speed, speed, speed, 0, 0]), np.zeros(6)):
            env.trace = []
            env.servo_observation = []
            result = env.step(JointDelta(tuple(CONTROL_DT * u), 1.0))
            if len(env.trace) < SUBSTEPS:
                raise RuntimeError("servo did not invoke its substep checker")
            actual = np.asarray(env.trace[:SUBSTEPS])
            J = kin.jacobian(q, tcp_offset=np.zeros(3))[:3]
            q, v, filtered, prediction = frozen_pd_step(
                M, kp, kv, PHYSICS_DT, PHYSICS_DT / SERVOJ_LOOKAHEAD, q, v, filtered, ref, u, SUBSTEPS
            )
            ref = ref + CONTROL_DT * u
            run.append(
                {
                    "commanded_mps": float(np.linalg.norm(J @ u)),
                    "predicted_peak_mps": float(np.linalg.norm(prediction @ J.T, axis=1).max()),
                    "peak_mps": float(actual.max()),
                    "mean_mps": float(actual.mean()),
                    "stop": result.limits.get("protective_stop"),
                }
            )
        print(
            json.dumps(
                {
                    "pack": (args.pack_dir / "PUBLISHED_FROM").read_text().strip(),
                    "steps": run,
                    "affine": audit_affine(
                        env, args.seed, args.profile, CONTROL_DT, SUBSTEPS, PHYSICS_DT,
                        SERVOJ_LOOKAHEAD, kp, kv, (("J1", 0), ("J2", 1), ("J3", 2)), JointDelta,
                    ),
                }, indent=2
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
