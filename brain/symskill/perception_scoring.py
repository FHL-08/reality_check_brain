"""Scorer-only comparison of perceived instances and bindings against simulator truth.

This module is evaluation infrastructure, not runtime control. It is the only symskill layer that
may join perceived opaque instance IDs to truth instance names. Runtime planner/control code must
not import it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def _parts(scene):
    return [o for o in scene.objects if o.id != "fixture"]


def score_initial_discovery(sim, position_tolerance: float = 0.05, existence_threshold: float = 0.5):
    """Score the first completed camera scene against the initial truth scene.

    Returns `(metrics, truth_scene)`. The truth scene is retained only so binding correctness can be
    scored against the same pre-manipulation state.
    """
    perceived_scene = sim.scene()
    truth_scene = sim.truth()
    truth = _parts(truth_scene)
    perceived = [
        o
        for o in _parts(perceived_scene)
        if float(getattr(o, "existence_probability", 1.0)) >= existence_threshold
    ]
    cost = np.full((len(perceived), len(truth)), 1000.0)
    for i, perc in enumerate(perceived):
        Tp = perc.pose.to_matrix()
        for j, tru in enumerate(truth):
            Tt = tru.pose.to_matrix()
            if perc.type_id == tru.type_id:
                cost[i, j] = float(np.linalg.norm(Tp[:3, 3] - Tt[:3, 3]))
    rows, cols = linear_sum_assignment(cost) if len(perceived) and len(truth) else ([], [])
    matches = []
    for i, j in zip(rows, cols, strict=True):
        if cost[i, j] <= position_tolerance:
            matches.append(
                {
                    "truth_id": truth[j].id,
                    "perceived_id": perceived[i].id,
                    "class": truth[j].type_id,
                    "position_error_m": float(cost[i, j]),
                }
            )
    matched_truth = {m["truth_id"] for m in matches}
    matched_perceived = {m["perceived_id"] for m in matches}
    metrics = {
        "truth_count": len(truth),
        "perceived_count": len(perceived),
        "matched_count": len(matches),
        "recall": len(matches) / len(truth) if truth else 1.0,
        "precision": len(matches) / len(perceived) if perceived else (1.0 if not truth else 0.0),
        "position_tolerance_m": float(position_tolerance),
        "existence_threshold": float(existence_threshold),
        "matches": matches,
        "missed_truth_ids": [o.id for o in truth if o.id not in matched_truth],
        "false_positive_ids": [o.id for o in perceived if o.id not in matched_perceived],
        "perceived_instances": [
            {
                "perceived_id": o.id,
                "class": o.type_id,
                "existence": float(getattr(o, "existence_probability", 1.0)),
                "position": o.pose.to_matrix()[:3, 3].tolist(),
                "class_distribution": dict(getattr(o, "class_distribution", {}) or {}),
            }
            for o in perceived
        ],
    }
    return metrics, truth_scene


def score_binding_correctness(bindings, truth_scene, task, position_tolerance: float = 0.05) -> dict:
    """Score first binding per public goal against the truth instance named by the scorer-side goal."""
    truth_by_id = {o.id: o for o in _parts(truth_scene)}
    first = {}
    for binding in bindings or []:
        index = int(binding.get("goal_index", -1))
        if index not in first:
            first[index] = binding
    rows = []
    correct = 0
    for index, goal in enumerate(task.goals):
        binding = first.get(index)
        truth = truth_by_id.get(goal.part)
        row = {
            "goal_index": index,
            "truth_part": goal.part,
            "seat": goal.seat,
            "bound_object_id": None if binding is None else binding.get("object_id"),
            "correct": False,
            "position_error_m": math.inf,
        }
        if binding is not None and truth is not None and binding.get("object_pose") is not None:
            perceived_pose = np.asarray(binding["object_pose"], dtype=np.float64)
            truth_pose = truth.pose.to_matrix()
            error = float(np.linalg.norm(perceived_pose[:3, 3] - truth_pose[:3, 3]))
            row["position_error_m"] = error
            row["correct"] = bool(
                error <= position_tolerance and binding.get("target_class") == truth.type_id
            )
        correct += int(row["correct"])
        rows.append(row)
    total = len(rows)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 1.0,
        "position_tolerance_m": float(position_tolerance),
        "goals": rows,
    }


def _env_camera_pose(env, view: str) -> np.ndarray:
    cid = env.model.camera(view).id
    out = np.eye(4)
    out[:3, :3] = env.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    out[:3, 3] = env.data.cam_xpos[cid]
    return out


def _set_env_camera_pose(env, view: str, pose: np.ndarray) -> None:
    import mujoco

    cid = env.model.camera(view).id
    env.model.cam_pos[cid] = pose[:3, 3]
    rot_mujoco = pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot_mujoco.reshape(9))
    env.model.cam_quat[cid] = quat
    mujoco.mj_forward(env.model, env.data)
    err = float(np.max(np.abs(_env_camera_pose(env, view) - pose)))
    if err > 1e-8:
        raise RuntimeError(f"camera write/read mismatch for {view}: {err}")


def perturb_cameras_and_table(env, seed: int) -> dict:
    """Scorer-only scene perturbation: left/right cameras (±3 cm, 1-3 deg) and table (±2 cm, ±1 deg).

    Moves the tabletop, fixture, and all free tabletop parts rigidly together, and updates the
    scorer's cached `env.seats` to match the perturbed fixture pose. Runtime code never reads the
    returned ground-truth extrinsics or plane.
    """
    from dataclasses import replace

    import mujoco
    from scipy.spatial.transform import Rotation

    from brain.perception.online_calibration import retract

    rng = np.random.default_rng(int(seed) * 9973 + 31)
    true_cameras = {}
    camera_deltas = {}
    for view in ("left", "right"):
        base = _env_camera_pose(env, view)
        translation = rng.uniform(-0.03, 0.03, 3)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle_deg = float(rng.uniform(1.0, 3.0))
        rotation = axis * np.deg2rad(angle_deg)
        perturbed = retract(base, np.r_[translation, rotation])
        _set_env_camera_pose(env, view, perturbed)
        true_cameras[view] = perturbed
        camera_deltas[view] = {
            "translation_mm": float(np.linalg.norm(translation) * 1000.0),
            "rotation_deg": angle_deg,
        }

    centre = np.array([0.621, 0.0361, 0.0], dtype=float)
    axis = rng.normal(size=2)
    axis /= np.linalg.norm(axis)
    tilt_deg = float(rng.uniform(-1.0, 1.0))
    rotation = Rotation.from_rotvec(np.r_[axis, 0.0] * np.deg2rad(tilt_deg)).as_matrix()
    dz = float(rng.uniform(-0.02, 0.02))
    translation = np.array([0.0, 0.0, dz], dtype=float)

    def moved_pose(position, quat_wxyz):
        out_position = rotation @ (np.asarray(position, dtype=float) - centre) + centre + translation
        old = Rotation.from_quat(np.roll(np.asarray(quat_wxyz, dtype=float), -1)).as_matrix()
        out_quat = Rotation.from_matrix(rotation @ old).as_quat()
        return out_position, np.roll(out_quat, 1)

    for index in range(env.model.ngeom):
        name = env.model.geom(index).name
        if name == "table" or name.startswith("table_leg"):
            env.model.geom_pos[index], env.model.geom_quat[index] = moved_pose(
                env.model.geom_pos[index], env.model.geom_quat[index]
            )

    fixture = env.fixture_mocap
    env.data.mocap_pos[fixture], env.data.mocap_quat[fixture] = moved_pose(
        env.data.mocap_pos[fixture], env.data.mocap_quat[fixture]
    )
    for part in env.task.parts + tuple(getattr(env, "clutter", ())):
        try:
            body = env.model.body(f"part_{part.name}").id
        except KeyError:
            continue
        joint = env.model.body_jntadr[body]
        if joint >= 0:
            qadr = env.model.jnt_qposadr[joint]
            env.data.qpos[qadr : qadr + 3], env.data.qpos[qadr + 3 : qadr + 7] = moved_pose(
                env.data.qpos[qadr : qadr + 3], env.data.qpos[qadr + 3 : qadr + 7]
            )
    mujoco.mj_forward(env.model, env.data)

    # Keep the engine's scorer seats synchronized with the rigidly perturbed fixture pose.
    if hasattr(env, "seats") and isinstance(env.seats, dict):
        updated_seats = {}
        for sid, seat in env.seats.items():
            p_floor = (
                rotation @ (np.array([seat.xy[0], seat.xy[1], seat.floor_z]) - centre) + centre + translation
            )
            p_top = (
                rotation @ (np.array([seat.xy[0], seat.xy[1], seat.top_z]) - centre) + centre + translation
            )
            new_pose = replace(
                seat.pose, x=float(env.data.mocap_pos[fixture][0]), y=float(env.data.mocap_pos[fixture][1])
            )
            updated_seats[sid] = replace(
                seat,
                xy=(float(p_floor[0]), float(p_floor[1])),
                floor_z=float(p_floor[2]),
                top_z=float(p_top[2]),
                pose=new_pose,
            )
        env.seats = updated_seats

    normal = rotation @ np.array([0.0, 0.0, 1.0])
    point = centre + translation
    a, b = float(-normal[0] / normal[2]), float(-normal[1] / normal[2])
    height = float((normal @ point) / normal[2])
    return {
        "true_cameras": true_cameras,
        "true_plane": np.array([a, b, height], dtype=float),
        "camera_deltas": camera_deltas,
        "table_delta": {"dz_mm": dz * 1000.0, "tilt_deg": abs(tilt_deg)},
    }


def score_camera_localization(sim, env, true_plane: np.ndarray | None = None) -> dict:
    """Scorer-only evaluation of estimated side-camera extrinsics and table plane vs MuJoCo truth."""
    from scipy.spatial.transform import Rotation

    localizer = getattr(getattr(sim, "provider", None), "localizer", None)
    if localizer is None or not localizer.initialized:
        return {"initialized": False}
    poses = localizer.poses()
    plane_est, _plane_cov = localizer.plane()
    plane_truth = np.zeros(3, dtype=float) if true_plane is None else np.asarray(true_plane, dtype=float)
    cameras = {}
    for view in ("left", "right"):
        est = poses[view]
        truth = _env_camera_pose(env, view)
        t_err_mm = float(np.linalg.norm(est.pose[:3, 3] - truth[:3, 3]) * 1000.0)
        r_err_deg = float(np.rad2deg(Rotation.from_matrix(est.pose[:3, :3] @ truth[:3, :3].T).magnitude()))
        cameras[view] = {
            "translation_error_mm": t_err_mm,
            "rotation_error_deg": r_err_deg,
            "nees": float(est.mahalanobis(truth)),
            "converged": bool(est.converged),
        }
    centre = np.array([0.621, 0.0361])
    z_est = float(plane_est[0] * centre[0] + plane_est[1] * centre[1] + plane_est[2])
    z_true = float(plane_truth[0] * centre[0] + plane_truth[1] * centre[1] + plane_truth[2])
    n_est = np.array([-plane_est[0], -plane_est[1], 1.0])
    n_est /= np.linalg.norm(n_est)
    n_true = np.array([-plane_truth[0], -plane_truth[1], 1.0])
    n_true /= np.linalg.norm(n_true)
    tilt_err_deg = float(np.rad2deg(np.arccos(np.clip(float(n_est @ n_true), -1.0, 1.0))))
    return {
        "initialized": True,
        "frames_seen": int(localizer.frames_seen),
        "localization_seconds": float(getattr(sim, "localization_seconds", 0.0)),
        "cameras": cameras,
        "plane": {
            "height_error_mm": abs(z_est - z_true) * 1000.0,
            "tilt_error_deg": tilt_err_deg,
        },
    }
