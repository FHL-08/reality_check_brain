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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=("nominal", "public", "eval"), default="nominal")
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    os.environ["RC_SAFETY_STOP"] = "enforce"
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
                {"pack": (args.pack_dir / "PUBLISHED_FROM").read_text().strip(), "steps": run}, indent=2
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
