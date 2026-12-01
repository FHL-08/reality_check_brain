"""Evaluation only -- never read by the planner or the executor.

- `record_snapshots`: true simulator state (every object's pose in the robot base frame, the arm
  joints, the executor's own holding belief) every SNAPSHOT_PERIOD seconds of simulated time,
  read through the sim interface's `truth()` (the simulator's state, not the perception stand-in).
- `geometric_success`: ONE success criterion for every simulator. The recorded part poses are
  written into the a4979fc engine's model of the same task and seed (robot parked at its reset
  pose, every part at rest) and the engine's own goal geometry is evaluated there
  (`TabletopEnv.evaluate`: goal poses and seats, wrong seats, decoys, order from the first snapshot
  each goal held). On top: the goal parts are at rest across the last two snapshots and the
  gripper is not holding at the end. The same code scores MuJoCo and Isaac rollouts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from brain.symskill.kinematics import mat_to_quat_xyzw

SNAPSHOT_PERIOD = 1.0  # s of simulated time between recorded true states


def snapshot(sim, ex) -> dict:
    objs = {}
    for o in sim.truth().objects:
        T = o.pose.to_matrix() if hasattr(o.pose, "to_matrix") else np.asarray(o.pose)
        objs[o.id] = [round(float(v), 6) for v in (*T[:3, 3], *mat_to_quat_xyzw(T[:3, :3]))]
    return {"t": round(float(sim.time()), 3), "objects": objs, "q": [round(float(v), 5) for v in sim.q()],
            "holding": bool(ex.holding())}


def record_snapshots(sim, ex, period: float = SNAPSHOT_PERIOD) -> list:
    """Snapshots appended while the executor runs (wraps the interface's send); call
    `snapshot(sim, ex)` once more after the run for the final state."""
    snaps, nxt = [snapshot(sim, ex)], [sim.time() + period]
    send = sim._send

    def _send(delta, g):
        send(delta, g)
        if sim.time() + 1e-9 >= nxt[0]:
            nxt[0] = sim.time() + period
            snaps.append(snapshot(sim, ex))

    sim._send = _send
    return snaps


def geometric_success(spec_path: str | Path, seed: int, snaps: list) -> dict:
    """The engine's goal geometry on recorded true states (module docstring)."""
    import mujoco  # noqa: PLC0415

    from brain.symskill import cell  # noqa: PLC0415

    cell.import_engine()
    from rc_engine.cell import BASE_Z  # noqa: PLC0415
    from rc_engine.tasks.tabletop import REST_SPEED, TabletopEnv  # noqa: PLC0415

    env = TabletopEnv(cell.load_task_spec(Path(spec_path)))
    env.render = False
    env.reset(int(seed), {"profile": "public"})
    try:
        def put(snap):
            for name, v in snap["objects"].items():
                if name in env.part_qpos:
                    x, y, z, qx, qy, qz, qw = v
                    env._set_part(env.data, name, np.array([x, y, z + BASE_Z]), np.array([qw, qx, qy, qz]))
            mujoco.mj_forward(env.model, env.data)

        first = [-1] * len(env.task.goals)
        for k, snap in enumerate(snaps):
            put(snap)
            for i, g in enumerate(env.task.goals):
                if first[i] < 0 and env._goal_ok(g):
                    first[i] = k + 1
        put(snaps[-1])
        env._first_met = first
        ev = env.evaluate()
        moved = 0.0
        if len(snaps) >= 2:
            a, b = snaps[-2], snaps[-1]
            dt = max(b["t"] - a["t"], 1e-9)
            moved = max((np.linalg.norm(np.subtract(b["objects"][g.part][:3], a["objects"][g.part][:3])) / dt
                         for g in env.task.goals if g.part in a["objects"] and g.part in b["objects"]), default=0.0)
        at_rest = moved <= REST_SPEED
        released = not snaps[-1]["holding"]
        return {"success": bool(ev.success_now and at_rest and released), "goals_met": int(ev.goals_met),
                "goals": len(ev.goals), "violations": list(ev.violations), "at_rest": bool(at_rest),
                "released": bool(released), "first_met_snapshot": first}
    finally:
        env.close()
