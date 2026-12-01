"""MuJoCo scenes with a bolt held between the pads while the arm moves between three asynchronous
exposures (left, right, wrist). Simulator state is evaluation truth only.

uv run --frozen python -m scripts.perception_held_capture --seeds 200-223 --out out/perception_held
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from brain.perception.arm_reference import ArmReference
from scripts.modal_perception_capture import transform

ROOT = Path(__file__).resolve().parents[1]
# Exposure order and times: the wrist image is newest, so it defines the reference hand frame.
ORDER = (("left", 0.0), ("right", 0.05), ("wrist", 0.10))
GRIPPER = [f"gripper/{s}_{j}_joint" for s in ("left", "right") for j in ("driver", "spring_link", "coupler", "follower")]


def plan(rng, ref, opening, home):
    """Three nearby arm configurations of a downward carry: approach axis within 25 deg of
    vertical as at HOME, hand inside both side views, above the table and clear of the fixture.
    Sampled around HOME for simulation only, not commands."""
    from brain.perception.online_calibration import project_points
    cell = json.loads((ROOT / "assets/official/cell/cell.json").read_text())
    fixture = np.array(cell["fixture"]["nominal"]["xy"])
    K = ref.camera("left")[0]
    while True:
        start = home + rng.uniform(-.9, .9, 6) * np.r_[1, 1, 1, 1, 1, 0]
        step = rng.uniform(-.04, .04, 6)
        ok = True
        for k in range(len(ORDER)):
            ref.set_joints(start + k * step, opening)
            hand = ref.data.site("gripperframe").xpos.copy()
            down = -ref.data.site("gripperframe").xmat.reshape(3, 3)[2, 2]
            ok &= .12 < hand[2] < .45 and np.linalg.norm(hand[:2] - fixture) > .2 and down > np.cos(np.deg2rad(25))
            for v in ("left", "right"):
                uv, front = project_points(hand[None], ref.nominal[v], K)
                ok &= bool(front[0] and 60 < uv[0, 0] < 580 and 60 < uv[0, 1] < 300)
        if ok:
            return start, step


def seeds(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    import mujoco
    from rc_engine.embodiment import HOME_Q
    from rc_engine.tasks.tabletop import TASKS, TabletopEnv

    cli = argparse.ArgumentParser()
    cli.add_argument("--seeds", default="200-223")
    cli.add_argument("--out", type=Path, default=ROOT / "out/perception_held")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ref = ArmReference()
    specs = []
    try:
        for seed in seeds(args.seeds):
            rng = np.random.default_rng(seed)
            env = TabletopEnv(TASKS["bolt_to_tray"])
            try:
                env.reset(seed=seed)
                m, d = env.model, env.data
                names = sorted({p.name for p in env.task.parts} | set(env.active_clutter))
                if "bolt" not in names:
                    continue  # this task variant spawned a washer instead of the bolt
                bodies = [env.part_body[n] for n in names]
                ids = [env._parts[n].part.part_id for n in names]
                held = names.index("bolt")
                spec = json.loads((ROOT / "assets/official/fasteners/manifest.json").read_text())
                part = next(p for p in spec["parts"] if Path(p["file"]).stem == ids[held])
                # Close the pads onto the shank: the aperture equals the nominal shank diameter.
                ref.set_joints(np.array(HOME_Q), 1.)
                opening = brentq(lambda s: (ref.set_joints(np.array(HOME_Q), s), ref.aperture)[1] - part["diameter"], 0., 1.)
                start, step = plan(rng, ref, opening, np.array(HOME_Q))
                roll = Rotation.from_euler("x", rng.uniform(-np.pi, np.pi)).as_matrix()
                T_hand = np.eye(4)
                T_hand[:3, :3] = roll
                frames = []
                for k, (view, t) in enumerate(ORDER):
                    q = start + k * step
                    ref.set_joints(q, opening)
                    site = ref.data.site("gripperframe")
                    H = np.eye(4); H[:3, :3] = site.xmat.reshape(3, 3); H[:3, 3] = site.xpos
                    pads = [ref.data.geom(f"gripper/{s}_pad1").xpos for s in ("left", "right")]
                    T_hand[:3, 3] = np.linalg.solve(H, np.r_[(pads[0] + pads[1]) / 2, 1])[:3]
                    d.qpos[:6] = q
                    for j in GRIPPER:
                        d.qpos[m.joint(j).qposadr[0]] = ref.data.qpos[ref.model.joint(j).qposadr[0]]
                    P = H @ T_hand
                    adr = m.joint("part_bolt_free").qposadr[0]
                    d.qpos[adr:adr + 3] = P[:3, 3]
                    d.qpos[adr + 3:adr + 7] = np.roll(Rotation.from_matrix(P[:3, :3]).as_quat(), 1)
                    mujoco.mj_forward(m, d)
                    frames.append((view, t, q.copy(), [transform(d.xpos[b], d.xquat[b]) for b in bodies]))
                # Calibration window of the same cell at HOME (pose index 1), as at runtime the side
                # cameras are calibrated before the held motion is measured.
                ref.set_joints(np.array(HOME_Q), opening)
                site = ref.data.site("gripperframe")
                H = np.eye(4); H[:3, :3] = site.xmat.reshape(3, 3); H[:3, 3] = site.xpos
                d.qpos[:6] = HOME_Q
                for j in GRIPPER:
                    d.qpos[m.joint(j).qposadr[0]] = ref.data.qpos[ref.model.joint(j).qposadr[0]]
                home = [transform(d.xpos[b], d.xquat[b]) for b in bodies]
                home[held] = H @ T_hand
                calib = [(view, -1.0, np.array(HOME_Q), home) for view, _ in ORDER]
                with mujoco.Renderer(m, height=360, width=640) as r:
                    for index, (view, t, q, poses) in [*((0, f) for f in frames), *((1, f) for f in calib)]:
                        d.qpos[:6] = q
                        P = poses[held]
                        d.qpos[adr:adr + 3] = P[:3, 3]
                        d.qpos[adr + 3:adr + 7] = np.roll(Rotation.from_matrix(P[:3, :3]).as_quat(), 1)
                        mujoco.mj_forward(m, d)
                        cid = m.camera(view).id
                        f = 180 / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
                        K = np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1]])
                        T = np.eye(4)
                        T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
                        T[:3, 3] = d.cam_xpos[cid]
                        r.update_scene(d, camera=view); rgb = r.render().copy()
                        r.enable_segmentation_rendering(); r.update_scene(d, camera=view)
                        seg = r.render().copy(); r.disable_segmentation_rendering()
                        geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                        labels = np.zeros((360, 640), np.int16)
                        for k, body in enumerate(bodies, 1):
                            labels[geom & np.isin(seg[:, :, 0], np.flatnonzero(m.geom_bodyid == body))] = k
                        table = geom & (seg[:, :, 0] == m.geom("table").id)
                        np.savez_compressed(args.out / f"bolt_to_tray_{seed}_{index}_{view}.npz", rgb=rgb, labels=labels,
                                            table=table, T_wc=T, K=K, ids=ids, T_wo=poses, q=q, view=view, seed=seed,
                                            task="held_bolt", pose_index=index, opening=opening, timestamp=t,
                                            held_index=held, T_hand_object=T_hand)
                specs.append(dict(seed=seed, ids=ids, held=held, opening=opening))
            finally:
                env.close()
    finally:
        ref.close()
    (args.out / "scenes.json").write_text(json.dumps(specs))


if __name__ == "__main__":
    main()
