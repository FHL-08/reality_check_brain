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

from symskill_eval import run_one  # noqa: E402

PACK = (REPO / "out" / "contestant_pack_latest" / "reality-check-practice").resolve()
TASKS = REPO / "out" / "symskill_evals" / "evals" / "tasks"


def local_spec(remote: str) -> Path:
    """Inverse of modal_symskill_eval._remote_spec."""
    for prefix, root in (("/work/pack/", PACK), ("/work/tasks/", TASKS)):
        if remote.startswith(prefix):
            return root / remote[len(prefix):]
    raise ValueError(remote)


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
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from rc_engine.tasks import tabletop  # noqa: PLC0415

    tabletop._ARM_KV = np.zeros(6)  # the twin drives position targets with zero target velocity
    m = env.model
    if not gravcomp:
        m.body_gravcomp[:] = 0.0
    for k, j in enumerate(("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint",
                           "wrist_2_joint", "wrist_3_joint")):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        a = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid)
        m.actuator_gainprm[a, 0] = ISAAC_KP[k]
        m.actuator_biasprm[a, 1] = -ISAAC_KP[k]
        m.actuator_biasprm[a, 2] = -ISAAC_KD[k]
        m.actuator_forcerange[a] = (-ISAAC_FMAX[k], ISAAC_FMAX[k])
    # settle the arm under its new actuation before the episode clock starts (as the twin's
    # scenario setup does), so the switch itself is not a fall at step 1
    env._settle(int(round(2.0 / m.opt.timestep)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(REPO / "out/symskill_stats/isaac_scenarios.json"))
    ap.add_argument("--split", default="", help="heldout|train: run that split's specs instead of the scenarios")
    ap.add_argument("--seeds", default="1000-1002", help="with --split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--lib", default=str(REPO / "out/symskill_library/library.pkl"))
    ap.add_argument("--isaac-actuation", action="store_true", help="counterfactual: the twin's drives, no gravcomp")
    ap.add_argument("--keep-gravcomp", action="store_true", help="with --isaac-actuation: keep the engine's gravcomp")
    a = ap.parse_args()
    if a.split:
        from brain.symskill.task_split import heldout_specs, train_specs  # noqa: PLC0415

        lo, _, hi = a.seeds.partition("-")
        specs = heldout_specs() if a.split == "heldout" else train_specs()
        jobs = [(str(sp), sd, str(sp)) for sp in specs for sd in range(int(lo), int(hi or lo) + 1)]
    else:
        jobs = [(str(local_spec(s["spec"])), s["seed"], s["spec"]) for s in json.loads(Path(a.scenarios).read_text())]
    k, n = map(int, a.shard.split("/"))
    hook = (lambda env: isaac_actuation(env, a.keep_gravcomp)) if a.isaac_actuation else None
    with open(a.out, "w") as f:
        for spec, seed, spec_id in jobs[k::n]:
            r = run_one(spec, seed, a.lib, hook)
            r["spec"] = spec_id  # the scenario's spec id, for pairing
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            print(r["task_id"], r["seed"], r.get("success"), r.get("goal_reached"), r.get("failure"), flush=True)
