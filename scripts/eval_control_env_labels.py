"""Generate pairwise contact labels from posterior scene draws in the final MuJoCo cell."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.control.braking import brake
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES


def _group(name: str) -> int:
    if name.startswith("gripper/"):
        return 4
    if "wrist" in name or name in ("tool0", "flange"):
        return 3
    if name == "forearm_link":
        return 2
    if name == "upper_arm_link":
        return 1
    return 0


def label_scene_block(block):
    index, count, seed, active_model = block
    from rc_engine import cell
    from rc_engine.embodiment import HOME_Q, PHYSICS_DT, robot_spec
    from rc_engine.tasks.fixture import FIXTURE_BODY, NOMINAL_POSE, add_fixture
    from rc_engine.tasks.tabletop import KIT, Spawn, TaskPart, _add_part

    limits = engine_limits()
    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]
    table = cell.TABLE
    table_body = spec.worldbody.add_body(name="table", mocap=True)
    half_z = table["thickness"] / 2
    table_body.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*table["centre_xy"], -half_z],
        quat=np.roll(Rotation.from_euler("z", table["yaw_deg"], degrees=True).as_quat(), 1),
        size=[*np.array(table["size"]) / 2, half_z],
    )
    add_fixture(spec)
    selected = [
        max((p for p in KIT.values() if p.shape == shape), key=lambda p: p.footprint)
        for shape in SCENE_TYPES[2:]
    ]
    parts = [TaskPart(part.shape, part, Spawn((0.6, 0.0))) for part in selected]
    for part in parts:
        _add_part(spec, part)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME_Q
    data.ctrl[:6] = HOME_Q
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    for _ in range(40):
        mujoco.mj_step(model, data)
    body_id = [model.body(name).id for name in ("table", FIXTURE_BODY, *(part.body for part in parts))]
    mocap = model.body_mocapid[body_id[:2]]
    part_qpos = np.array([model.joint(part.body + "_free").qposadr[0] for part in parts])
    part_center_z = np.empty(len(parts))
    # The feature is the body origin; labelled part placements use an engine
    # rest-height estimate from the compiled colliders rather than mesh size in inference.
    for j, body in enumerate(body_id[2:]):
        geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
        part_center_z[j] = np.max(model.geom_aabb[geoms, 5] - model.geom_aabb[geoms, 2])
    robot_root = model.body("base_link").id
    robot = model.body_rootid[model.geom_bodyid] == robot_root
    group = np.array(
        [_group(model.body(b).name) if rob else -1 for b, rob in zip(model.geom_bodyid, robot, strict=True)]
    )
    object_ids = np.full(model.ngeom, -1, dtype=int)
    for j, body in enumerate(body_id):
        object_ids[model.geom_bodyid == body] = j
    objects = len(SCENE_TYPES)
    groups = len(ARM_CONTACT_GROUPS)

    q = np.clip(
        rng.normal(HOME_Q, [0.85, 0.95, 0.8, 1.35, 1.0, 1.3], size=(count, 6)),
        limits.joint_min,
        limits.joint_max,
    )
    v = rng.uniform(-1.0, 1.0, q.shape) * limits.joint_step_cap / limits.dt
    table_height = rng.uniform(-0.02, 0.02, count)
    table_sigma = rng.uniform(0.0005, 0.006, count)
    table_actual = table_height + rng.normal(0, table_sigma)
    # Draw a detected scene mean, then an independent noisy realization of it.
    nominal = np.zeros((count, objects - 1, 3))
    nominal[:, 0, :2] = np.array([NOMINAL_POSE.x, NOMINAL_POSE.y]) + rng.uniform(-0.06, 0.06, (count, 2))
    nominal[:, 1:, :2] = rng.uniform([0.24, -0.42], [1.0, 0.42], (count, objects - 2, 2))
    nominal[:, :, 2] = table_height[:, None] + np.r_[0.0, part_center_z]
    jitter = rng.uniform(0.002, 0.015, (count, objects - 1))
    actual = nominal + rng.normal(size=nominal.shape) * jitter[:, :, None]
    yaw = rng.uniform(-np.pi, np.pi, (count, objects - 1))
    yaw[:, 0] = NOMINAL_POSE.yaw + rng.uniform(-np.pi / 5, np.pi / 5, count)
    angular_sigma = rng.uniform(np.deg2rad(1), np.deg2rad(12), (count, objects - 1))
    observed_rot = Rotation.from_euler("z", yaw.reshape(-1, 1)).as_matrix().reshape(count, objects - 1, 3, 3)
    perturbed = Rotation.from_rotvec(
        (rng.normal(size=nominal.shape) * angular_sigma[:, :, None]).reshape(-1, 3)
    )
    actual_quat = np.roll(
        (perturbed * Rotation.from_matrix(observed_rot.reshape(-1, 3, 3))).as_quat(), 1, axis=-1
    )
    actual_quat = actual_quat.reshape(count, objects - 1, 4)
    # Moving-part stress distribution with independent horizontal twist.
    moving = rng.uniform(-0.12, 0.12, (count, objects - 2, 2))
    scene = np.zeros((count, objects, 30), dtype=np.float32)
    scene[:, 0, 2] = 1.0
    scene[:, 0, 3] = table_height
    scene[:, 0, 18] = table_sigma
    scene[:, 1:, :3] = nominal
    scene[:, 1:, 3:9] = observed_rot[:, :, :, :2].transpose(0, 1, 3, 2).reshape(count, objects - 1, 6)
    diagonal = np.flatnonzero(np.triu_indices(6)[0] == np.triu_indices(6)[1]) + 9
    scene[:, 1:, diagonal[:3]] = jitter[:, :, None]
    scene[:, 1:, diagonal[3:]] = angular_sigma[:, :, None]
    if active_model is not None:
        # Query the current boundary on independently drawn scene means.
        # The actual posterior realization and its labels remain unseen here.
        import torch

        state = torch.load(active_model, weights_only=True, map_location="cpu")
        layers = {name: value.numpy() for name, value in state["state"].items()}
        proposal = np.clip(
            q[:, None] + rng.normal(0.0, 0.24, (count, 8, 6)),
            limits.joint_min,
            limits.joint_max,
        )
        features = np.concatenate((np.sin(proposal), np.cos(proposal)), axis=-1)
        angle_features = features @ layers["first.weight"][:, :12].T + layers["first.bias"]
        context = np.concatenate(
            (
                np.broadcast_to(np.eye(groups)[None, None], (count, objects, groups, groups)),
                np.broadcast_to(np.eye(objects)[None, :, None], (count, objects, groups, objects)),
                np.broadcast_to(scene[:, :, None], (count, objects, groups, 30)),
            ),
            axis=-1,
        )
        scene_features = context.reshape(count, objects * groups, -1) @ layers["first.weight"][:, 12:].T
        score = np.tanh(angle_features[:, :, None] + scene_features[:, None]) @ layers["last.weight"].T
        closest = np.abs((score[..., 0].min(axis=-1) + layers["last.bias"][0]) - state["threshold"])
        q = proposal[np.arange(count), closest.argmin(axis=-1)]
    contact = np.zeros((count, objects, groups), dtype=bool)
    elapsed = 0.0

    def touch(i, angles, elapsed):
        data.qpos[:6] = angles
        data.qpos[part_qpos] = actual[i, 1:, 0] + elapsed * moving[i, :, 0]
        data.qpos[part_qpos + 1] = actual[i, 1:, 1] + elapsed * moving[i, :, 1]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        for c in data.contact:
            if c.dist < 0:
                a, b = c.geom
                if robot[b]:
                    a, b = b, a
                if robot[a] and object_ids[b] >= 0:
                    contact[i, object_ids[b], group[a]] = True

    slew = limits.dt * UR12E_Q_DDOT_MAX
    substeps = round(limits.dt / PHYSICS_DT)
    for i, (angles, rate) in enumerate(zip(q, v, strict=True)):
        elapsed = 0.0
        data.mocap_pos[mocap[0], 2] = table_actual[i]
        data.mocap_pos[mocap[1]] = actual[i, 0]
        data.mocap_quat[mocap[1]] = actual_quat[i, 0]
        for j, adr in enumerate(part_qpos):
            data.qpos[adr + 2 : adr + 3] = actual[i, j + 1, 2]
            data.qpos[adr + 3 : adr + 7] = actual_quat[i, j + 1]
        touch(i, angles, elapsed)
        while True:
            rate = brake(rate, slew)
            if not np.any(rate):
                break
            for _ in range(substeps):
                elapsed += PHYSICS_DT
                angles = angles + PHYSICS_DT * rate
                touch(i, angles, elapsed)
    return q.astype("f"), v.astype("f"), scene, contact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--active-model", type=Path)
    args = parser.parse_args()
    os.environ["RC_PACK_DIR"] = str(args.pack_dir.resolve())
    engine_limits()
    block_size = 1024
    specs = [
        (i, min(block_size, args.samples - j), args.seed, args.active_model)
        for i, j in enumerate(range(0, args.samples, block_size))
    ]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for block in pool.map(label_scene_block, specs):
            records.append(block)
            if len(records) % 16 == 0:
                print(f"{len(records)}/{len(specs)} scene blocks", file=sys.stderr, flush=True)
    q, v, scene, collision = (np.concatenate(t) for t in zip(*records, strict=True))
    np.savez_compressed(
        args.output,
        q=q,
        qdot=v,
        scene=scene,
        collision=collision,
        seed=args.seed,
        pack=(args.pack_dir / "PUBLISHED_FROM").read_text().strip(),
    )
    print(f"{len(q)} scenes, {collision.any(axis=(1, 2)).sum()} collision scenes")


if __name__ == "__main__":
    main()
