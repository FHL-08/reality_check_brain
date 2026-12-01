"""Measured real and simulated RGB frame iterators for calibration capture."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from brain.perception.online_calibration import VIEWS

ROOT = Path(__file__).resolve().parents[1]
STATE_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "gripper_opening",
]


def _measured_state_layout(root):
    info = json.loads((root / "meta/info.json").read_text())
    names = info.get("features", {}).get("observation.state", {}).get("names")
    if names != STATE_NAMES:
        raise ValueError("real observation.state ordering is absent or not six UR joints followed by gripper_opening")
    return info


def real_frames(episodes, poses):
    import pyarrow.parquet as pq

    root = ROOT / "out/real_dataset"
    info = _measured_state_layout(root)
    fps = info["fps"]
    meta = pq.read_table(root / "meta/episodes").to_pylist()
    data = pq.read_table(root / "data", columns=["episode_index", "frame_index", "observation.state"])
    rows = {(r["episode_index"], r["frame_index"]): r["observation.state"] for r in data.to_pylist()}
    for ep in episodes:
        entry = next(e for e in meta if e["episode_index"] == ep)
        for i in np.linspace(0, entry["length"] - 1, poses, dtype=int):
            images = {}
            for view in VIEWS:
                prefix = f"videos/observation.images.{view}"
                file = (
                    root
                    / prefix
                    / f"chunk-{entry[prefix + '/chunk_index']:03d}"
                    / f"file-{entry[prefix + '/file_index']:03d}.mp4"
                )
                idx = round(entry[prefix + "/from_timestamp"] * fps) + int(i)
                vid = cv2.VideoCapture(str(file))
                try:
                    if not vid.set(cv2.CAP_PROP_POS_FRAMES, idx):
                        raise ValueError(f"failed seek {file}:{idx}")
                    ok, image = vid.read()
                    if not ok:
                        raise ValueError(f"failed decode {file}:{idx}")
                    images[view] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                finally:
                    vid.release()
            state = np.asarray(rows[ep, int(i)], dtype=float)
            if state.shape != (7,) or not np.isfinite(state).all() or not 0 <= state[6] <= 1:
                raise ValueError("real observation.state must contain finite joints and normalized gripper opening")
            yield ep, int(i), state, images


def _driver_opening(model, data):
    joint = model.joint("gripper/right_driver_joint")
    adr = int(model.jnt_qposadr[joint.id])
    closed, open_ = (float(x) for x in model.jnt_range[joint.id])
    if not np.isfinite([closed, open_]).all() or open_ <= closed:
        raise ValueError("gripper driver joint range cannot define normalized opening")
    opening = (float(data.qpos[adr]) - closed) / (open_ - closed)
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError("physical capture gripper driver outside normalized opening range")
    return float(opening)


def simulated_frames(seeds, poses, isaac_dir, truth_by_seed):
    import mujoco
    from rc_engine.embodiment import HOME_Q
    from rc_engine.tasks.tabletop import TASKS, TabletopEnv

    for seed in seeds:
        if isaac_dir:
            for i in range(poses):
                images = {}
                for v in VIEWS:
                    with np.load(isaac_dir / f"bolt_to_tray_{seed}_{i}_{v}.npz") as f:
                        images[v] = f["rgb"]
                        q = np.asarray(f["q"], dtype=float)
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise ValueError("Isaac capture must contain finite (6,) measured arm joints")
                # These frozen captures leave OfficialCellIsaacEnv.gripper_target at its documented open value.
                yield seed, i, q, 1.0, images
            continue
        rng = np.random.default_rng(seed)
        env = TabletopEnv(TASKS["bolt_to_tray"])
        try:
            env.reset(seed=seed)
            env.model.cam_pos[:] = env._camera_defaults[0]
            env.model.cam_quat[:] = env._camera_defaults[1]
            env.model.cam_fovy[:] = env._camera_defaults[2]
            physical, height = truth_by_seed[seed]
            for v, T in physical.items():
                cid = env.model.camera(v).id
                env.model.cam_pos[cid] = T[:3, 3]
                env.model.cam_quat[cid] = np.roll(
                    Rotation.from_matrix(T[:3, :3] @ np.diag([1, -1, -1])).as_quat(), 1
                )
            env.model.geom_pos[env.model.geom("table").id, 2] += height
            env.data.mocap_pos[env.fixture_mocap, 2] += height
            for body in env.part_body.values():
                joint = env.model.body_jntadr[body]
                if joint < 0 or env.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError("expected free part body")
                env.data.qpos[env.model.jnt_qposadr[joint] + 2] += height
            for i in range(poses):
                q = np.array(HOME_Q) + (rng.uniform(-0.2, 0.2, 6) if i else 0)
                env.data.qpos[:6] = q
                mujoco.mj_forward(env.model, env.data)
                opening = _driver_opening(env.model, env.data)
                yield seed, i, q, opening, {v: env._grab(env.data, v, (640, 360)).copy() for v in VIEWS}
        finally:
            env.close()
