"""Build the shared scene specification and capture the MuJoCo comparison.

All simulator state reads in this file are evaluation labels, not estimator inputs.
Meshes are the CC-BY-4.0 projectsim/simready-hardware conversions, attribution in
assets/official/fasteners/VENDORED.md. No mesh is redistributed by this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("wrist", "left", "right")


def transform(pos, quat):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    out[:3, 3] = pos
    return out


def main():
    import mujoco
    from rc_engine.embodiment import HOME_Q
    from rc_engine.tasks.tabletop import FIXTURE_BODY, TASKS, TableTask, TabletopEnv

    cli = argparse.ArgumentParser()
    cli.add_argument("--seeds", default="0,1")
    cli.add_argument("--poses", default=3, type=int)
    cli.add_argument("--out", type=Path, default=ROOT / "out/perception_mujoco")
    args = cli.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    pack = ROOT / "out/unified_evals/assets/predicted/packs/tier_a/a1_washer_over_hole.json"
    tasks = {k: TASKS[k] for k in ("bolt_to_tray", "bolt_and_nut_to_fixture")}
    tasks[pack.stem] = TableTask.from_json(json.loads(pack.read_text()), default_visibility="hidden")
    scene_specs = []
    for task, definition in tasks.items():
        for seed in map(int, args.seeds.split(",")):
            env = TabletopEnv(definition)
            try:
                env.reset(seed=seed)
                m, d = env.model, env.data
                names = sorted({p.name for p in env.task.parts} | set(env.active_clutter))
                bodies = [env.part_body[n] for n in names]
                ids = [env._parts[n].part.part_id for n in names]
                poses = [transform(d.xpos[b], d.xquat[b]) for b in bodies]
                # Render exactly the same physical state in both twins. Do not rely on equal RNG streams.
                row = {
                    "task": task,
                    "seed": seed,
                    "ids": ids,
                    "names": names,
                    "part_poses": np.array(poses).tolist(),
                    "fixture": transform(d.body(FIXTURE_BODY).xpos, d.body(FIXTURE_BODY).xquat).tolist(),
                    "camera": {},
                    "configurations": [],
                }
                rng = np.random.default_rng(seed)
                with mujoco.Renderer(m, height=360, width=640) as r:
                    for i in range(args.poses if task == "bolt_to_tray" else 1):
                        if i:
                            d.qpos[:6] = np.array(HOME_Q) + rng.uniform(-0.2, 0.2, 6)
                            mujoco.mj_forward(m, d)
                        q = d.qpos[:6].copy()
                        row["configurations"].append(q.tolist())
                        for view in VIEWS:
                            cid = m.camera(view).id
                            f = 180 / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
                            K = np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1]])
                            T = np.eye(4)
                            T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
                            T[:3, 3] = d.cam_xpos[cid]
                            if not i:
                                row["camera"][view] = {"K": K.tolist(), "T_wc": T.tolist()}
                            r.update_scene(d, camera=view)
                            rgb = r.render().copy()
                            r.enable_depth_rendering()
                            r.update_scene(d, camera=view)
                            depth = r.render().copy()
                            r.disable_depth_rendering()
                            r.enable_segmentation_rendering()
                            r.update_scene(d, camera=view)
                            seg = r.render().copy()
                            r.disable_segmentation_rendering()
                            geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                            labels = np.zeros((360, 640), np.int16)
                            for k, body in enumerate(bodies, 1):
                                labels[
                                    geom & np.isin(seg[:, :, 0], np.flatnonzero(m.geom_bodyid == body))
                                ] = k
                            table = geom & (seg[:, :, 0] == m.geom("table").id)
                            np.savez_compressed(
                                out / f"{task}_{seed}_{i}_{view}.npz",
                                rgb=rgb,
                                z=depth,
                                labels=labels,
                                table=table,
                                T_wc=T,
                                K=K,
                                ids=ids,
                                T_wo=poses,
                                q=q,
                                view=view,
                                seed=seed,
                                task=task,
                                pose_index=i,
                            )
                scene_specs.append(row)
            finally:
                env.close()
    (out / "scenes.json").write_text(json.dumps(scene_specs))


if __name__ == "__main__":
    main()
