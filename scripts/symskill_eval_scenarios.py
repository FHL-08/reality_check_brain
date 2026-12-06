"""Run the MuJoCo side of the Isaac cross-validation: the same (spec, seed) scenarios as
out/symskill_stats/isaac_scenarios.json through scripts/symskill_eval.run_one, locally.
--isaac-actuation runs the counterfactual engine with the Isaac twin's arm actuation; --split
runs a whole split (task_split.py) locally instead of the scenarios.

    PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --out out/symskill_stats/mujoco_paired.jsonl \
        [--shard 0/2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from symskill_eval import run_one

PACK = (REPO / "out" / "contestant_pack_latest" / "reality-check-practice").resolve()
TASKS = REPO / "out" / "symskill_evals" / "evals" / "tasks"


def local_spec(remote: str) -> Path:
    """Inverse of modal_symskill_eval._remote_spec (local paths pass through)."""
    for prefix, root in (("/work/pack/", PACK), ("/work/tasks/", TASKS)):
        if remote.startswith(prefix):
            return root / remote[len(prefix) :]
    return Path(remote)


def make_scenario(spec: Path, seed: int, lib) -> dict:
    """The engine's reset of (spec, seed) as a cross-simulator scenario: fixture pose, every part on
    the table -- task parts AND clutter -- in the robot base frame, the goal atoms. Skipped when a
    part class appears twice (the Isaac twin has one body per kit class)."""
    import numpy as np

    from brain.symskill import cell

    cell.import_engine()
    from brain.symskill.executor import goal_atoms
    from rc_engine.cell import BASE_Z
    from rc_engine.tasks.tabletop import CONTROL_DT, TabletopEnv

    env = TabletopEnv(cell.load_task_spec(spec))
    env.render = False
    env.reset(seed, {"profile": "public"})
    try:
        parts = {}
        for name in [tp.name for tp in env.task.parts] + list(env.active_clutter):
            mid = env._parts[name].part.part_id
            if mid in {m for m, _, _ in parts.values()}:
                return {"spec": str(spec), "seed": seed, "skip": f"two {mid} parts (one twin body per class)"}
            b = env.part_body[name]
            parts[name] = (
                mid,
                (np.array(env.data.xpos[b]) - [0, 0, BASE_Z]).tolist(),
                np.array(env.data.xquat[b]).tolist(),
            )
        goal, missing = goal_atoms(env.task_def.scenes[env.variant], seed, lib)
        fp = env.fixture_pose
        return {
            "spec": str(spec),
            "seed": seed,
            "task_id": env.task.task_id,
            "budget_s": float(env.spec.episode_length) * float(CONTROL_DT),
            "fixture_xy_yaw": [fp.x, fp.y, fp.yaw],
            "parts": parts,
            "goal": [[a[0], list(a[1])] for a in sorted(goal)],
            "goal_unmapped_parts": missing,
        }
    finally:
        env.close()


# The Isaac twin's arm drives (sim/env/official_cell_env.py: _spawn_robot/_configure_robot_drives):
# PD stiffness/damping/max force per joint and no gravity compensation.
ISAAC_KP = (4000.0, 4000.0, 4000.0, 900.0, 900.0, 900.0)
ISAAC_KD = (200.0, 200.0, 200.0, 35.0, 35.0, 35.0)
ISAAC_FMAX = (330.0, 330.0, 330.0, 54.0, 54.0, 54.0)


def isaac_actuation(env, gravcomp: bool = False) -> None:
    """Counterfactual: the engine's robot with the Isaac twin's arm PD drive -- its gains, a joint
    position target with no velocity feedforward (the engine's servo adds Kv/Kp * qd_des) -- and,
    unless gravcomp, every body's gravity compensation off (the engine sets gravcomp=1 on arm and
    gripper)."""
    import mujoco
    import numpy as np
    from rc_engine.tasks import tabletop

    tabletop._ARM_KV = np.zeros(6)  # the twin drives position targets with zero target velocity
    m = env.model
    if not gravcomp:
        m.body_gravcomp[:] = 0.0
    for k, j in enumerate(
        (
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        )
    ):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        a = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid)
        m.actuator_gainprm[a, 0] = ISAAC_KP[k]
        m.actuator_biasprm[a, 1] = -ISAAC_KP[k]
        m.actuator_biasprm[a, 2] = -ISAAC_KD[k]
        m.actuator_forcerange[a] = (-ISAAC_FMAX[k], ISAAC_FMAX[k])
    # settle the arm under its new actuation before the episode clock starts (as the twin's
    # scenario setup does), so the switch itself is not a fall at step 1
    env._settle(round(2.0 / m.opt.timestep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(REPO / "out/symskill_stats/isaac_scenarios.json"))
    ap.add_argument(
        "--split", default="", help="heldout|train: run that split's specs instead of the scenarios"
    )
    ap.add_argument("--seeds", default="1000-1002", help="with --split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--lib", default=str(REPO / "out/symskill_library/library.pkl"))
    ap.add_argument(
        "--isaac-actuation", action="store_true", help="counterfactual: the twin's drives, no gravcomp"
    )
    ap.add_argument(
        "--keep-gravcomp", action="store_true", help="with --isaac-actuation: keep the engine's gravcomp"
    )
    ap.add_argument(
        "--safety",
        default="enforce",
        choices=("enforce", "measure"),
        help="engine protective stops: enforce (held-out) or measure (matched to the Isaac twin)",
    )
    ap.add_argument(
        "--make-scenarios", default="", help="seeds, e.g. 1000-1002: write held-out scenarios to --out"
    )
    a = ap.parse_args()
    if a.make_scenarios:
        from brain.symskill.task_split import heldout_specs

        from brain.symskill.invention import Library

        lib = Library.load(a.lib)
        lo, _, hi = a.make_scenarios.partition("-")
        k, n = map(int, a.shard.split("/"))
        jobs = [(sp, sd) for sp in heldout_specs() for sd in range(int(lo), int(hi or lo) + 1)][k::n]
        res = [make_scenario(sp, sd, lib) for sp, sd in jobs]
        ok = [r for r in res if "skip" not in r]
        Path(a.out).write_text(json.dumps(ok, indent=0))
        print(f"{len(ok)} scenarios ({len(res) - len(ok)} skipped) -> {a.out}")
        raise SystemExit(0)
    if a.split:
        from brain.symskill.task_split import heldout_specs, train_specs

        lo, _, hi = a.seeds.partition("-")
        specs = heldout_specs() if a.split == "heldout" else train_specs()
        jobs = [(str(sp), sd, str(sp)) for sp in specs for sd in range(int(lo), int(hi or lo) + 1)]
    else:
        jobs = [
            (str(local_spec(s["spec"])), s["seed"], s["spec"])
            for s in json.loads(Path(a.scenarios).read_text())
        ]
    k, n = map(int, a.shard.split("/"))
    hook = (lambda env: isaac_actuation(env, a.keep_gravcomp)) if a.isaac_actuation else None
    with open(a.out, "w") as f:
        for spec, seed, spec_id in jobs[k::n]:
            r = run_one(spec, seed, a.lib, hook, a.safety)
            r["spec"] = spec_id  # the scenario's spec id, for pairing
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            print(
                r["task_id"], r["seed"], r.get("success"), r.get("goal_reached"), r.get("failure"), flush=True
            )
