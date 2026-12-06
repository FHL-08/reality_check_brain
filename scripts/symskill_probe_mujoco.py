"""Per-tick MuJoCo probe for learned-skill convergence failures.

Records the controlled-frame state, exact field-commanded flow progress, measured TCP progress,
TCP-to-scene clearances, gripper contacts and contact forces, servo-limit decisions, protective-stop
peaks, and commanded-vs-measured gripper openings for scenarios from isaac_scenarios.json.

    PYTHONPATH=. uv run python scripts/symskill_probe_mujoco.py --tasks b3_two_nuts_to_pockets \
        --out out/symskill_stats/mujoco_probe_b3.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import cache
from pathlib import Path

os.environ["RC_SAFETY_STOP"] = "enforce"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from brain.symskill import cell, ur_ik

cell.import_engine()
from brain.symskill.executor import Executor
from rc_engine.tasks.tabletop import TabletopEnv
from symskill_eval_scenarios import local_spec

from brain.symskill.cell import table_top_z_base
from brain.symskill.invention import Library, log_so3
from brain.symskill.segmentation import _mesh_samples
from brain.symskill.sim_interface import EngineAdapter


@cache
def _mesh_tree(mesh_id: str) -> cKDTree:
    return cKDTree(_mesh_samples(mesh_id))


def _surface_gap(mesh_id: str, T_obj: np.ndarray, point: np.ndarray) -> float:
    """Distance from a base-frame point to the nearest dense surface sample, in metres."""
    p_obj = T_obj[:3, :3].T @ (point - T_obj[:3, 3])
    return float(_mesh_tree(mesh_id).query(p_obj)[0])


def tcp_clearances(sim) -> dict:
    tcp = ur_ik.fk_tcp(sim.q())[:3, 3]
    out = {"table_vertical": float(tcp[2] - table_top_z_base())}
    from brain.symskill.scene import object_poses

    for name, (mid, T, _cov) in object_poses(sim.scene()).items():
        out[name] = _surface_gap(mid if mid != "fixture" else "fixture", T, tcp)
    return out


def _body_name(model, geom: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or "world"


def contact_events(env) -> tuple[list, dict]:
    """Gripper/non-gripper contact pairs and normal-force summaries by the non-gripper object."""
    m, d = env.model, env.data
    pairs = set()
    forces: dict[str, dict] = {}
    f = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = _body_name(m, int(c.geom1)), _body_name(m, int(c.geom2))
        g1, g2 = b1.startswith("gripper/"), b2.startswith("gripper/")
        if g1 == g2:
            continue
        other_geom = int(c.geom2 if g1 else c.geom1)
        other_body = _body_name(m, other_geom)
        if other_geom in env._geom_part:
            other = env._geom_part[other_geom]
        elif other_body == "world":
            other = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other_geom) or "world"
        else:
            other = other_body
        gripper_body = b1 if g1 else b2
        pairs.add(" | ".join((gripper_body, other)))
        mujoco.mj_contactForce(m, d, i, f)
        normal = abs(float(f[0]))
        rec = forces.setdefault(other, {"max_normal_n": 0.0, "normal_n": 0.0, "contacts": 0})
        rec["max_normal_n"] = max(rec["max_normal_n"], normal)
        rec["normal_n"] += normal
        rec["contacts"] += 1
    return sorted(pairs), forces


def probe_one(scenario: dict, lib, budget_s: float) -> dict:
    env = TabletopEnv(cell.load_task_spec(local_spec(scenario["spec"])))
    env.render = False
    env.reset(scenario["seed"], {"profile": "public"})
    sim = EngineAdapter(env)
    ex = Executor(sim, lib, budget_s=budget_s)
    records = []
    active = {"op": None, "action": None}
    by_skill = {id(op.skill): op for op in lib.operators}
    by_retreat = {id(op.retreat): op for op in lib.operators if op.retreat is not None}

    orig_pick, orig_place = ex.do_pick, ex.do_place

    def do_pick(act, scene):
        active.update(op=act.op.name, action=str(act), operator_kind="pick")
        return orig_pick(act, scene)

    def do_place(act, scene, g_hold):
        active.update(op=act.op.name, action=str(act), operator_kind="place")
        return orig_place(act, scene, g_hold)

    ex.do_pick, ex.do_place = do_pick, do_place
    orig_advance = sim.advance

    def advance(tick):
        q0 = sim.q()
        tcp0 = ur_ik.fk_tcp(q0)
        t0 = sim.time()
        X0 = tick.X.copy()
        v, w = tick.skill.velocity(X0[:3, 3], X0[:3, :3])
        x1, R1 = tick.skill.flow(X0[:3, 3], X0[:3, :3], sim.PERIOD)
        cmd_lin = float(np.linalg.norm(x1 - X0[:3, 3]))
        cmd_ang = float(np.linalg.norm(log_so3(R1 @ X0[:3, :3].T)))
        moved = orig_advance(tick)
        q1 = sim.q()
        tcp1 = ur_ik.fk_tcp(q1)
        pairs, forces = contact_events(env)
        op = by_skill.get(id(tick.skill))
        phase = "main" if op is not None else "retreat"
        if op is None:
            op = by_retreat.get(id(tick.skill))
        records.append(
            {
                "t": round(t0, 3),
                "op": active["op"],
                "action": active["action"],
                "skill_op": None if op is None else op.name,
                "phase": phase,
                "x_skill": np.round(X0[:3, 3], 6).tolist(),
                "lyapunov": tick.skill.lyapunov(X0[:3, 3]),
                "field_v": np.round(v, 6).tolist(),
                "field_w": np.round(w, 6).tolist(),
                "cmd_lin_m": cmd_lin,
                "cmd_ang_rad": cmd_ang,
                "actual_tcp_m": float(np.linalg.norm(tcp1[:3, 3] - tcp0[:3, 3])),
                "actual_tcp_rad": float(np.linalg.norm(log_so3(tcp1[:3, :3] @ tcp0[:3, :3].T))),
                "clearance": tcp_clearances(sim),
                "contacts": pairs,
                "contact_forces": forces,
                "step_diag": dict(sim.step_diag),
                "advance_moved": bool(moved),
                "gripper_cmd_tick": float(tick.gripper),
                "gripper_cmd_sent": float(sim.g_cmd),
                "gripper_measured": float(sim.gripper()),
                "protective_peaks": dict(sim.peaks),
            }
        )
        return moved

    sim.advance = advance
    goal = frozenset((x[0], tuple(x[1])) for x in scenario["goal"])
    log = ex.run(goal)
    out = {
        "task_id": scenario["task_id"],
        "seed": scenario["seed"],
        "goal_reached": log.goal_reached,
        "success": log.success,
        "failure": log.failure,
        "protective_stop": log.protective_stop,
        "actions": log.actions,
        "ticks": records,
        "seconds": log.seconds,
    }
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--scenarios", default=str(REPO / "out/symskill_stats/isaac_scenarios.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=15.0)
    ap.add_argument("--lib", default=str(REPO / "out/symskill_library/library.pkl"))
    ap.add_argument(
        "--no-support-prior",
        action="store_true",
        help="counterfactual: score predicates without the support-count prior",
    )
    a = ap.parse_args()
    lib = Library.load(a.lib)
    if a.no_support_prior:
        import brain.symskill.learn as learn_mod

        def noprior(cands, f, meas_cov):
            if not cands:
                return None
            lls = [-0.5 * (p.maha2(f, meas_cov) + p.logdet(meas_cov)) for p in cands]
            best = cands[int(np.argmax(lls))]
            if best.maha2(f, meas_cov) <= best.gate():
                return best.name
            d = float(np.linalg.norm((f - best.mean)[best.dims]))
            others = [float(np.linalg.norm((q.mean - best.mean)[best.dims])) for q in cands if q is not best]
            if others and d < 0.5 * min(others):
                return best.name
            return None

        learn_mod._nearest_unambiguous = noprior
    scenarios = {s["task_id"]: s for s in json.loads(Path(a.scenarios).read_text())}
    out = {}
    for tid in a.tasks.split(","):
        r = probe_one(scenarios[tid], lib, a.budget_s)
        out[tid] = r
        print(
            tid,
            r["success"],
            r["goal_reached"],
            r["failure"],
            [(x["op"], x.get("result"), x.get("effects_ok")) for x in r["actions"]],
            flush=True,
        )
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
