"""MuJoCo side of the Isaac tracking diagnostic (scripts/modal_symskill_isaac.py --diag): the same
scenarios through the executor with per-period tracking error, the skill trace, and every 5th
period the TCP height over the table, the gripper opening, the task parts' heights and the
gripper's contacts.

    PYTHONPATH=. uv run python scripts/symskill_trace_mujoco.py --tasks a,b --out out/symskill_stats/mujoco_diag.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["RC_SAFETY_STOP"] = "enforce"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np

from brain.symskill import cell, ur_ik

cell.import_engine()
import mujoco
from brain.symskill.executor import Executor
from rc_engine.tasks.tabletop import TabletopEnv
from symskill_eval_scenarios import local_spec

from brain.symskill.cell import table_top_z_base
from brain.symskill.invention import Library
from brain.symskill.sim_interface import EngineAdapter

GRIPPER_WORDS = ("pad", "follower", "driver", "coupler", "spring", "base_mount")


def gripper_contacts(env) -> list:
    m, d = env.model, env.data
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or "world"
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or "world"
        if any(w in b1 for w in GRIPPER_WORDS) != any(w in b2 for w in GRIPPER_WORDS):
            out.add(" | ".join(sorted((b1, b2))))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--scenarios", default=str(REPO / "out/symskill_stats/isaac_scenarios.json"))
    ap.add_argument("--out", default=str(REPO / "out/symskill_stats/mujoco_diag.json"))
    ap.add_argument("--budget-s", type=float, default=30.0)
    a = ap.parse_args()
    lib = Library.load(str(REPO / "out/symskill_library/library.pkl"))
    sc = {s["task_id"]: s for s in json.loads(Path(a.scenarios).read_text())}
    out = {}
    for tid in a.tasks.split(","):
        s = sc[tid]
        env = TabletopEnv(cell.load_task_spec(local_spec(s["spec"])))
        env.render = False
        env.reset(s["seed"], {"profile": "public"})
        sim = EngineAdapter(env)
        err, ticks = [], []
        send = sim._send
        names = list(s["parts"])
        zt = table_top_z_base()

        def logged(delta, g, send=send, sim=sim, env=env, err=err, ticks=ticks, names=names, zt=zt):
            send(delta, g)
            err.append(float(np.abs(sim.q_meas - sim.target()).max()))
            if len(err) % 5 == 1:
                objs = {o.id: o for o in sim.scene().objects}
                ticks.append(
                    [
                        round(sim.time(), 2),
                        round(float(ur_ik.fk_tcp(sim.q_meas)[2, 3]) - zt, 4),
                        round(sim.gripper(), 3),
                    ]
                    + [round(float(objs[n].pose.to_matrix()[2, 3]) - zt, 4) for n in names]
                    + [gripper_contacts(env)]
                )

        sim._send = logged
        ex = Executor(sim, lib, budget_s=a.budget_s)
        ex.trace = []
        log = ex.run(frozenset((x[0], tuple(x[1])) for x in s["goal"]))
        e = np.array(err or [0.0])
        out[f"{tid}_mujoco"] = {
            "goal_reached": log.goal_reached,
            "success": log.success,
            "failure": log.failure,
            "actions": log.actions,
            "protective_stop": log.protective_stop,
            "track_err_rad": {
                "median": float(np.median(e)),
                "p95": float(np.percentile(e, 95)),
                "max": float(e.max()),
            },
            "trace": ex.trace[::10],
            "parts": names,
            "ticks": ticks,
        }
        print(
            tid,
            log.goal_reached,
            log.success,
            log.failure,
            [(x["op"], x.get("result"), x.get("effects_ok")) for x in log.actions],
            flush=True,
        )
        env.close()
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
