"""Cross-validate the learned SymSkill library in the Isaac Sim 6.2 PhysX twin (Modal GPU).

Each scenario is the MuJoCo engine's reset of a task spec + seed (fixture pose, part poses,
goal atoms from the nominal goal scene) -- written by scripts/modal_symskill_eval.py --scenarios.
The Isaac container places the same parts on the same fixture pose, then runs the SAME Executor
(planner + learned LPV-DS skills) through brain/symskill/isaac_cell.IsaacCell.

    uv run --with modal python -m modal run scripts/modal_symskill_isaac.py::main \
        --scenarios out/symskill_stats/isaac_scenarios.json --out out/symskill_stats/isaac_eval.jsonl
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK = (REPO / "out" / "contestant_pack_latest" / "reality-check-practice").resolve()

# Same base chain as sim/modal_app.py's isaac_image (so Modal reuses its cached layers).
isaac_image = (
    modal.Image.from_registry("nvcr.io/nvidia/isaac-sim:6.2.0", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "curl", "ca-certificates", "vulkan-tools")
    .run_commands(
        "/isaac-sim/python.sh -m pip install --no-cache-dir "
        "'trimesh>=4.4' 'pillow>=10.0' 'scipy>=1.13' 'xacro>=2.0' 'pyyaml>=6.0' 'safetensors>=0.4' "
        "'opencv-python-headless>=4.9' 'osqp>=0.6.7' 'clarabel>=0.9' 'cvxpy>=1.6' 'scikit-learn>=1.5' "
        "'onnxruntime>=1.19' 'httpx>=0.27' 'fastapi>=0.115' 'uvicorn[standard]>=0.32' 'websockets>=13.0'",
    )
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all", "NVIDIA_VISIBLE_DEVICES": "all", "OMNI_KIT_ACCEPT_EULA": "YES",
        "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "N", "PYTHONUNBUFFERED": "1", "XDG_CACHE_HOME": "/vol/cache/xdg",
        "SIMREADY_HARDWARE_DIR": "/cache/simready_hardware",
    })
    .run_commands("/isaac-sim/python.sh -m pip install --no-cache-dir 'mujoco==4.0.1'")
    .env({"RC_PACK_DIR": "/workspace/pack", "RC_TASK_PACKS_DIR": "/workspace/tasks/packs"})
    .add_local_dir(REPO / "sim", remote_path="/workspace/sim", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "brain", remote_path="/workspace/brain", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "assets" / "official", remote_path="/workspace/baked_official")
    .add_local_dir(PACK / "engine", remote_path="/workspace/pack/engine", ignore=["**/__pycache__"])
    .add_local_file(PACK / "PUBLISHED_FROM", remote_path="/workspace/pack/PUBLISHED_FROM")
    .add_local_dir(REPO / "out" / "symskill_evals" / "evals" / "tasks", remote_path="/workspace/tasks")
    .add_local_file(REPO / "out" / "symskill_library" / "library.pkl", remote_path="/workspace/library.pkl")
)
cache_vol = modal.Volume.from_name("rcb-isaac-cache", create_if_missing=True)
assets_vol = modal.Volume.from_name("rcb-assets", create_if_missing=True)
app = modal.App("symskill-isaac")

RUNNER = r'''
import json, sys, time, traceback
sys.path.insert(0, "/workspace")
from isaacsim import SimulationApp
sim_app = SimulationApp({"headless": True})
import numpy as np
from sim.env.official_cell_env import OfficialCellIsaacEnv
from brain.symskill.invention import Library
from brain.symskill.executor import Executor
from brain.symskill.isaac_cell import IsaacAdapter, setup_scenario
from brain.symskill.cell import table_top_z_base
scenarios = json.load(open(sys.argv[1]))
lib = Library.load("/workspace/library.pkl")
ienv = OfficialCellIsaacEnv(task_id="bolt_to_tray", seed=0)
out = open(sys.argv[2], "w")
for sc in scenarios:
    t0 = time.time()
    rec = {"spec": sc["spec"], "seed": sc["seed"], "task_id": sc["task_id"]}
    try:
        name_map = setup_scenario(ienv, sc)
        sim = IsaacAdapter(ienv, name_map, budget_s=sc["budget_s"], plane_z=table_top_z_base())
        rec["home_track_err_rad"] = float(np.abs(sim.q_meas - sim.target()).max())  # after setup: the arm holds its target
        ex = Executor(sim, lib)
        goal = frozenset((a[0], tuple(a[1])) for a in sc["goal"])
        log = ex.run(goal)
        rec.update(goal_reached=log.goal_reached, seconds=log.seconds, actions=log.actions, failure=log.failure)
    except Exception as exc:
        rec.update(goal_reached=False, failure=f"crash: {type(exc).__name__}: {exc}", tb=traceback.format_exc()[-800:])
    rec["wall_s"] = round(time.time() - t0, 1)
    out.write(json.dumps(rec, default=str) + "\n"); out.flush()
sim_app.close()
'''


@app.function(image=isaac_image, gpu=["L40S", "L4", "A10G"], cpu=8.0, memory=32768, timeout=3600,
              volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol})
def run_batch(scenarios: list[dict]) -> list[dict]:
    import subprocess

    Path("/tmp/r").mkdir(exist_ok=True)
    Path("/tmp/r/scen.json").write_text(json.dumps(scenarios))
    Path("/tmp/r/runner.py").write_text(RUNNER)
    proc = subprocess.run(["/isaac-sim/python.sh", "/tmp/r/runner.py", "/tmp/r/scen.json", "/tmp/r/out.jsonl"],
                          cwd="/workspace", capture_output=True, text=True)
    cache_vol.commit()
    res = [json.loads(l) for l in Path("/tmp/r/out.jsonl").read_text().splitlines()] if Path("/tmp/r/out.jsonl").exists() else []
    if not res:
        return [{"failure": "isaac runner produced nothing", "stderr": proc.stderr[-3000:], "stdout": proc.stdout[-2000:]}]
    return res


@app.local_entrypoint()
def main(scenarios: str = "out/symskill_stats/isaac_scenarios.json", out: str = "out/symskill_stats/isaac_eval.jsonl",
         per_container: int = 6):
    sc = json.loads((REPO / scenarios).read_text())
    batches = [sc[i:i + per_container] for i in range(0, len(sc), per_container)] or [[]]
    print(f"{len(sc)} scenarios in {len(batches)} Isaac containers", flush=True)
    t0 = time.time()
    with open(REPO / out, "w") as f:
        for res in run_batch.map(batches, order_outputs=False):
            for r in res:
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                print(r.get("task_id"), r.get("seed"), r.get("goal_reached"), r.get("failure"),
                      (r.get("stderr") or "")[-600:], flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


# Diagnostic: how well does the twin's arm track joint targets (gravity sag of the PD drives, with
# and without the robot's own gravity compensation), and the executor's per-tick skill trace on
# a few scenarios in both settings.
#   uv run --with modal python -m modal run scripts/modal_symskill_isaac.py::diag --tasks a,b
DIAG = r'''
import json, sys
sys.path.insert(0, "/workspace")
from isaacsim import SimulationApp
sim_app = SimulationApp({"headless": True})
import numpy as np
from pxr import PhysxSchema, UsdPhysics
from isaacsim.core.prims import SingleRigidPrim
from sim.env.official_cell_env import OfficialCellIsaacEnv, HOME_Q
from brain.symskill import ur_ik
from brain.symskill.invention import Library
from brain.symskill.executor import Executor
from brain.symskill.isaac_cell import IsaacAdapter, setup_scenario
from brain.symskill.cell import table_top_z_base
scenarios = json.load(open(sys.argv[1]))
lib = Library.load("/workspace/library.pkl")
ienv = OfficialCellIsaacEnv(task_id="bolt_to_tray", seed=0)
links = [p for p in ienv.stage.Traverse() if str(p.GetPath()).startswith("/World/UR12e") and p.HasAPI(UsdPhysics.RigidBodyAPI)]
w3 = SingleRigidPrim(prim_path=next(str(p.GetPath()) for p in links if p.GetName() == "wrist_3_link")); w3.initialize()
out = {"links": [str(p.GetPath()) for p in links]}

def arm_q():
    qa = ienv.robot.get_joint_positions()
    return np.array([qa[i] for i in ienv.arm_dof_indices], dtype=np.float64)

def robot_gravity(on):
    for p in links:
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(not on)

def hold_at(q_goal, ticks=60):
    ienv.q_target = np.array(q_goal, dtype=np.float64); ienv.gripper_target = 1.0
    ienv._apply_targets(teleport=True)
    for _ in range(ticks):
        ienv._apply_targets(teleport=False)
        for _ in range(ienv.substeps):
            ienv.world.step(render=False)
    q = arm_q(); p, _ = w3.get_world_pose()
    return {"sag_rad": (q - q_goal).round(5).tolist(),
            "tcp_offset_mm": (1000 * (ur_ik.fk_tcp(q)[:3, 3] - ur_ik.fk_tcp(q_goal)[:3, 3])).round(2).tolist(),
            "fk_tool0_minus_wrist3_prim_mm": (1000 * (ur_ik.fk_tool0(q)[:3, 3] - (np.asarray(p, dtype=np.float64) - [0, 0, ienv.base_z]))).round(2).tolist()}

T_low = np.eye(4); T_low[:3, :3] = np.diag([1.0, -1.0, -1.0]); T_low[:3, 3] = [0.6, -0.2, table_top_z_base() + 0.05]
q_low = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_low), HOME_Q)[0]
for on in (True, False):
    robot_gravity(on)
    tag = "gravity" if on else "compensated"
    out[f"hold_home_{tag}"] = hold_at(HOME_Q)
    out[f"hold_low_{tag}"] = hold_at(q_low)

for sc in scenarios:
    for on in (True, False):
        name_map = setup_scenario(ienv, sc)  # compensated, as in the evaluation
        robot_gravity(on)
        hold_at(ienv.q_target.copy(), ticks=40)
        sim = IsaacAdapter(ienv, name_map, budget_s=float(sys.argv[3]), plane_z=table_top_z_base())
        err = []
        send = sim._send
        def logged(delta, g, send=send, sim=sim, err=err):
            send(delta, g)
            err.append(float(np.abs(sim.q_meas - sim.target()).max()))
        sim._send = logged
        ex = Executor(sim, lib)
        ex.trace = []
        log = ex.run(frozenset((a[0], tuple(a[1])) for a in sc["goal"]))
        e = np.array(err or [0.0])
        out[f"{sc['task_id']}_{'gravity' if on else 'compensated'}"] = {
            "goal_reached": log.goal_reached, "failure": log.failure, "actions": log.actions,
            "track_err_rad": {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(e.max())},
            "trace": ex.trace[::10]}
json.dump(out, open(sys.argv[2], "w"), default=str)
sim_app.close()
'''


@app.function(image=isaac_image, gpu=["L40S", "L4", "A10G"], cpu=8.0, memory=32768, timeout=3600,
              volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol})
def run_diag(scenarios: list[dict], budget_s: float) -> dict:
    import subprocess

    Path("/tmp/r").mkdir(exist_ok=True)
    Path("/tmp/r/scen.json").write_text(json.dumps(scenarios))
    Path("/tmp/r/diag.py").write_text(DIAG)
    proc = subprocess.run(["/isaac-sim/python.sh", "/tmp/r/diag.py", "/tmp/r/scen.json", "/tmp/r/diag.json", str(budget_s)],
                          cwd="/workspace", capture_output=True, text=True)
    cache_vol.commit()
    if not Path("/tmp/r/diag.json").exists():
        return {"failure": "diag produced nothing", "stderr": proc.stderr[-4000:], "stdout": proc.stdout[-3000:]}
    return json.loads(Path("/tmp/r/diag.json").read_text())


@app.local_entrypoint()
def diag(tasks: str, scenarios: str = "out/symskill_stats/isaac_scenarios.json",
         out: str = "out/symskill_stats/isaac_diag.json", budget_s: float = 30.0):
    want = tasks.split(",")
    sc = [s for s in json.loads((REPO / scenarios).read_text()) if s["task_id"] in want]
    res = run_diag.remote(sc, budget_s)
    (REPO / out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k.startswith("hold") or k in ("failure", "stderr")}, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "track_err_rad" in v:
            print(k, v["goal_reached"], v["failure"], [(a["op"], a.get("result"), a.get("effects_ok")) for a in v["actions"]],
                  v["track_err_rad"])
