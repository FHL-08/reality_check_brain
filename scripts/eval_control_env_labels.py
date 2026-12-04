"""Generate pairwise contact labels from posterior scene draws in the final MuJoCo cell."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_control_dynamic import ServoBrakeReplay, ServoJBrakeReplay, arm_contact_group

from brain.control.braking import brake
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.engine_limits import engine_limits
from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
from brain.control.ur_servo import SERVOJ_BRAKE_POLICY, ServoJ

SLIDE_MPS = 0.12  # Synthetic scenario velocity support, in metres per second per axis.


def _ranked_parts(kit, rank, copies):
    families = [
        sorted((p for p in kit.values() if p.shape == shape), key=lambda p: p.footprint, reverse=True)
        for shape in SCENE_TYPES[2:]
    ]
    return [family[(rank + copy) % len(family)] for copy in range(copies) for family in families]


def _geometry(part, density):
    mass, _, _ = part.mass_properties(density)
    return [mass, part.footprint, part.across_flats, part.outer_diameter, part.length,
            part.thickness, part.head_height, part.diameter, part.hole]


@lru_cache
def _catalogue_scale():
    engine_limits()
    from rc_engine.tasks.tabletop import KIT, PART_DENSITY

    maxima = np.asarray([_geometry(p, PART_DENSITY) for p in KIT.values()], dtype=np.float32).max(axis=0)
    return np.where(maxima > 0, maxima, 1)


@lru_cache
def catalogue_geometry(rank, copies):
    """Immutable cell catalogue dimensions for the object order in a label shard."""
    engine_limits()
    from rc_engine.tasks.tabletop import KIT, PART_DENSITY

    geometry = np.asarray([_geometry(p, PART_DENSITY) for p in _ranked_parts(KIT, rank, copies)], dtype=np.float32)
    return np.pad(geometry / _catalogue_scale(), ((2, 0), (0, 0)))


def draw_grasp_posterior(rng, transform):
    """Draw one noisy rigid-grasp estimate and its posterior covariance."""
    translation_sigma = rng.uniform(0.002, 0.006, 3)
    rotation_sigma = np.deg2rad(rng.uniform(1.0, 3.0, 3))
    covariance = np.diag(np.r_[translation_sigma, rotation_sigma] ** 2)
    error = np.eye(4)
    error[:3, 3] = rng.normal(0, translation_sigma)
    error[:3, :3] = Rotation.from_rotvec(rng.normal(0, rotation_sigma)).as_matrix()
    return error @ np.asarray(transform), covariance


def draw_grasp_training_posterior(rng, transform):
    """Draw posterior samples, stratified to the certified ellipsoid boundary.

    Most draws use the perception posterior directly. A deterministic minority
    visits axis-aligned points of the posterior ellipsoid whose complement has
    POSTERIOR_TRANSITION_TAIL mass. Those boundary labels keep the frozen box
    support from being only a finite-sample central quantile.
    """
    estimate, covariance = draw_grasp_posterior(rng, transform)
    if rng.uniform() >= 0.3:
        return estimate, covariance
    from brain.control.env_viability import posterior_radius

    sigma = np.sqrt(np.diag(covariance))
    direction = np.zeros(6)
    direction[rng.integers(6)] = rng.choice([-1.0, 1.0])
    noise = direction * sigma * posterior_radius(6)
    error = np.eye(4)
    error[:3, 3] = noise[:3]
    error[:3, :3] = Rotation.from_rotvec(noise[3:]).as_matrix()
    return error @ np.asarray(transform), covariance


def payload_features(transform, dimensions, *, normalized, types=None):
    from brain.control.part_symmetry import canonical_rotation

    transform = np.asarray(transform).copy()
    if types is not None:
        for i, part_id in enumerate(types):
            shape = str(part_id).split("_", 1)[0]
            transform[i, :3, :3] = canonical_rotation(transform[i, :3, :3], shape)
    pose = np.column_stack(
        (transform[:, :3, 3], transform[:, :3, :2].transpose(0, 2, 1).reshape(len(transform), 6))
    )
    dims = dimensions / _catalogue_scale() if normalized else dimensions
    return np.column_stack((pose, dims)).astype(np.float32)


def environment_arrays(records, *, geometry=False, canonical_symmetry=False):
    """Use the same input and contact-role order during fit and audit."""
    from brain.control.part_symmetry import canonicalize_encoded_scene

    scene = canonicalize_encoded_scene(records["scene"]) if canonical_symmetry else np.asarray(records["scene"])
    hits = records["collision"]
    dims = records.get("scene_geometry")
    if dims is None and geometry:
        dims = np.broadcast_to(catalogue_geometry(int(records["kit_rank"]), int(records["copies_per_type"])),
                               (*scene.shape[:2], 9))
    features = [scene] if dims is None else [scene, dims]
    if "payload_collision" in records:
        carried = payload_features(records["payload_pose"], records["payload_geometry"], normalized=dims is not None, types=records.get("payload_type") if canonical_symmetry else None)
        features.append(np.broadcast_to(carried[:, None], (*scene.shape[:2], carried.shape[-1])))
        hits = np.concatenate((hits, records["payload_collision"][..., None]), axis=-1)
    return np.concatenate(features, axis=-1) if len(features) > 1 else scene, hits


def saved_scene(scene_features, object_types, drift=0.0):
    """Decode the pose and covariance used for physical scene sampling."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from brain.control.env_viability import SCENE_TYPES, SceneObject, TablePlane, ViabilityScene
    from brain.types import PoseSE3

    def covariance(encoded, size):
        row, col = np.triu_indices(size)
        cov = np.zeros((size, size))
        cov[row, col] = cov[col, row] = encoded * np.abs(encoded)
        return cov

    table, *objects = scene_features
    # Undo the sign conversion from survey offset to signed plane height.
    sign = np.array([1, 1, 1, -1])
    plane = TablePlane(table[:3], -table[3], covariance(table[9:19], 4) * np.outer(sign, sign))
    estimates = []
    for i, (kind, obj) in enumerate(zip(object_types[1:], objects, strict=True), 1):
        x, y = obj[3:9].reshape(2, 3)
        rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
        estimates.append(SceneObject(str(i), SCENE_TYPES[kind], PoseSE3(obj[:3], rotation.as_quat()),
                                     covariance(obj[9:30], 6), drift if kind > 1 else 0.0))
    return ViabilityScene(tuple(estimates), plane)


def _rotation_matrix(quat_wxyz) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _support_points(model, body_id):
    """Local collision-geometry support samples used to place stable poses on the table."""
    points = []
    for geom in np.flatnonzero(model.geom_bodyid == body_id):
        if model.geom_contype[geom] == 0 or model.geom_conaffinity[geom] == 0:
            continue
        pos = np.asarray(model.geom_pos[geom], float)
        rot = _rotation_matrix(model.geom_quat[geom])
        typ, size = int(model.geom_type[geom]), np.asarray(model.geom_size[geom], float)
        if typ == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            local = np.asarray(model.mesh_vert[start:start + count], float)
        elif typ == int(mujoco.mjtGeom.mjGEOM_BOX):
            sx, sy, sz = size
            local = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        elif typ == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            radius, half = size[:2]
            angles = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
            ring = np.c_[radius * np.cos(angles), radius * np.sin(angles)]
            local = np.concatenate((np.column_stack((ring, np.full(len(ring), -half))), np.column_stack((ring, np.full(len(ring), half))), [[0, 0, -half], [0, 0, half]]))
        else:
            sx, sy, sz = size
            local = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        points.append(pos + local @ rot.T)
    if not points:
        raise ValueError(f"collision support geometry missing for body {body_id}")
    return np.concatenate(points)


def _stable_base_rotation(shape, pose_class, yaw, rng):
    base = Rotation.from_euler("z", float(yaw))
    if shape == "nut" and pose_class == "on_edge":
        return (Rotation.from_euler("z", float(yaw) - np.pi / 2)
                * Rotation.from_euler("x", -np.pi / 2)
                * Rotation.from_euler("z", np.pi / 6)).as_matrix()
    if shape == "bolt" and pose_class == "standing":
        return (base * Rotation.from_euler("y", np.pi / 2)).as_matrix()
    if shape == "bolt" and pose_class == "leaning":
        tilt = np.pi / 2 + np.deg2rad(rng.uniform(15.0, 25.0))
        return (base * Rotation.from_euler("y", tilt)).as_matrix()
    return base.as_matrix()


def label_scene_block(
    block, *, hard_boundaries=False, servoj=False, posterior_orientations=False, boundary_role="", replay_trial=None,
    visit=None, initial_q=None, task_orientations=False, tabletop_workspace=False,
):
    index, count, seed, active_model, dynamic, closure, kit_rank, hold_reference, copies, held = block
    if replay_trial is not None and (hard_boundaries or not 0 <= replay_trial < count):
        raise ValueError("a single-trial replay requires a valid index in a random shard")
    kind, _, link = boundary_role.partition("/")
    valid_links = (*ARM_CONTACT_GROUPS, "payload") if held else ARM_CONTACT_GROUPS
    if boundary_role and (not hard_boundaries or kind not in SCENE_TYPES or link not in valid_links):
        raise ValueError("boundary role must name a scene type and link present in the hard-boundary sampler")
    if visit is not None and not (dynamic and hold_reference and servoj):
        raise ValueError("closed-loop visits require the dynamic servoJ hold")
    from rc_engine import cell
    from rc_engine.embodiment import (
        GRIPPER_ACTUATOR,
        GRIPPER_JOINT,
        GRIPPERFRAME,
        GRIPPERFRAME_POS,
        GRIPPERFRAME_QUAT,
        HOME_Q,
        PHYSICS_DT,
        robot_spec,
    )
    from rc_engine.tasks.fixture import FIXTURE_BODY, FIXTURE_SPEC, FixturePose, NOMINAL_POSE, add_fixture, seats_for
    from rc_engine.tasks.tabletop import (
        KIT, LEAN_OVER_DEG, PART_DENSITY, Spawn, TaskPart, _add_part, lean_face, lean_pose, tip_over_angle,
    )

    limits = engine_limits()
    spec = robot_spec()
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    if held:
        catalogue = sorted(KIT.values(), key=lambda part: part.part_id)
        carried = catalogue[index % len(catalogue)]
        pilot = spec.compile()
        data = mujoco.MjData(pilot)
        data.qpos[:6] = HOME_Q
        data.ctrl[:6] = HOME_Q
        pilot_grip = pilot.actuator(GRIPPER_ACTUATOR).id
        pilot_open, pilot_closed = pilot.actuator_ctrlrange[pilot_grip]
        data.ctrl[pilot_grip] = pilot_open + closure * (pilot_closed - pilot_open)
        for _ in range(100):
            mujoco.mj_step(pilot, data)
        palm = data.site(GRIPPERFRAME)
        left = data.geom("gripper/left_pad1")
        right = data.geom("gripper/right_pad1")
        pad_centre = 0.5 * (left.xpos + right.xpos)
        translation = palm.xmat.reshape(3, 3).T @ (pad_centre - palm.xpos)
        pad_half = float(pilot.geom("gripper/left_pad1").size[1])
        translation[2] += rng.uniform(-min(pad_half, carried.lying_radius), pad_half + carried.lying_radius)
        rotation = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
        transform = np.eye(4)
        transform[:3, :3] = rotation.as_matrix()
        transform[:3, 3] = translation
        assembly = mujoco.MjSpec()
        part_task = TaskPart("payload", carried, Spawn((0.0, 0.0)))
        _add_part(assembly, part_task)
        assembly.delete(assembly.joint(f"{part_task.body}_free"))
        body = assembly.body(part_task.body)
        body.pos, body.quat = translation, np.roll(rotation.as_quat(), 1)
        frame = spec.body("gripper/base_mount").add_frame(
            name="payload_mount", pos=GRIPPERFRAME_POS, quat=GRIPPERFRAME_QUAT,
        )
        spec.attach(assembly, prefix="payload/", frame=frame)
        held_name = f"payload/{part_task.body}"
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
    parts = []
    for i, part in enumerate(_ranked_parts(KIT, kit_rank, copies)):
        copy = i // (len(SCENE_TYPES) - 2)
        name = part.shape if copies == 1 else f"{part.shape}_{copy}"
        parts.append(TaskPart(name, part, Spawn((0.6, 0.0))))
    for part in parts:
        _add_part(spec, part)
    model = spec.compile()
    support_samples = [_support_points(model, model.body(part.body).id) for part in parts] if task_orientations else None
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME_Q
    data.ctrl[:6] = HOME_Q
    grip_act = model.actuator(GRIPPER_ACTUATOR).id
    grip_open, grip_closed = model.actuator_ctrlrange[grip_act]
    data.ctrl[grip_act] = grip_open + closure * (grip_closed - grip_open)
    replay = ServoJBrakeReplay(model, ServoJ.cell_model()) if servoj else ServoBrakeReplay(model, limits)
    for _ in range(replay.settle_ticks * replay.substeps if dynamic else 40):
        mujoco.mj_step(model, data)
    body_id = [model.body(name).id for name in ("table", FIXTURE_BODY, *(part.body for part in parts))]
    mocap = model.body_mocapid[body_id[:2]]
    part_qpos = np.array([model.joint(part.body + "_free").qposadr[0] for part in parts])
    part_dof = np.array([model.joint(part.body + "_free").dofadr[0] for part in parts])
    gripper_qpos = data.qpos[6:part_qpos[0]].copy()
    grip_joint = model.joint(GRIPPER_JOINT)
    closed_q, open_q = grip_joint.range
    part_center_z = np.empty(len(parts))
    # The feature is the body origin; labelled part placements use an engine
    # rest-height estimate from the compiled colliders rather than mesh size in inference.
    for j, body in enumerate(body_id[2:]):
        geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
        part_center_z[j] = np.max(model.geom_aabb[geoms, 5] - model.geom_aabb[geoms, 2])
    robot_root = model.body("base_link").id
    robot = model.body_rootid[model.geom_bodyid] == robot_root
    tool = np.array([model.body(b).name.startswith("gripper/") for b in model.geom_bodyid])
    payload_geom = model.geom_bodyid == model.body(held_name).id if held else np.zeros(model.ngeom, dtype=bool)
    group = np.array(
        [
            ARM_CONTACT_GROUPS.index(arm_contact_group(model.body(b).name)) if rob else -1
            for b, rob in zip(model.geom_bodyid, robot, strict=True)
        ]
    )
    object_ids = np.full(model.ngeom, -1, dtype=int)
    for j, body in enumerate(body_id):
        object_ids[model.geom_bodyid == body] = j
    objects = len(parts) + 2
    object_types = np.r_[0, 1, np.tile(np.arange(2, len(SCENE_TYPES)), copies)]
    groups = len(ARM_CONTACT_GROUPS)
    group[payload_geom] = groups  # The payload has its own contact roles.

    if tabletop_workspace:
        from brain.control.dq_kinematics import UR12eDQKinematics

        kin = UR12eDQKinematics.official_cell()
        hq = np.asarray(HOME_Q, dtype=float)
        mean = hq + np.array([0.0, -0.35, 0.0, 0.25, 0.0, 0.0])
        std = np.array([0.55, 0.50, 0.50, 0.60, 0.35, 1.30])
        tx, ty = float(table["centre_xy"][0]), float(table["centre_xy"][1])
        hx, hy = 0.5 * float(table["size"][0]), 0.5 * float(table["size"][1])
        x_lo, x_hi = max(0.24, tx - hx), min(0.96, tx + hx)
        y_lo, y_hi = max(-0.46, ty - hy), min(0.46, ty + hy)
        accepted = []
        while len(accepted) < count:
            cand = np.clip(rng.normal(mean, std, size=(count * 4, 6)), limits.joint_min, limits.joint_max)
            for qi in cand:
                pose = kin.fk_ee(qi)
                p = pose.pos
                if x_lo <= p[0] <= x_hi and y_lo <= p[1] <= y_hi and 0.06 <= p[2] <= 0.50 and pose.rot_matrix()[2, 2] < -0.5:
                    accepted.append(qi)
                    if len(accepted) >= count:
                        break
        q = np.asarray(accepted, dtype=float)
        full_v = limits.joint_step_cap / limits.dt
        tier = rng.choice((0.2, 0.6, full_v), size=(count, 1), p=(0.25, 0.50, 0.25))
        v = rng.uniform(-1.0, 1.0, q.shape) * tier
    else:
        q = np.clip(
            rng.normal(HOME_Q, [0.85, 0.95, 0.8, 1.35, 1.0, 1.3], size=(count, 6)),
            limits.joint_min,
            limits.joint_max,
        )
        v = rng.uniform(-1.0, 1.0, q.shape) * limits.joint_step_cap / limits.dt
    if initial_q is not None:
        initial_q = np.asarray(initial_q, dtype=float)
        if initial_q.shape != (6,):
            raise ValueError("initial_q requires six joint coordinates")
        q[0] = np.clip(initial_q, limits.joint_min, limits.joint_max)
    table_height = rng.uniform(-0.02, 0.02, count)
    table_sigma = rng.uniform(0.0005, 0.006, count)
    table_actual = table_height + rng.normal(0, table_sigma)
    # Draw a detected scene mean, then an independent noisy realization of it.
    nominal = np.zeros((count, objects - 1, 3))
    nominal[:, 0, :2] = np.array([NOMINAL_POSE.x, NOMINAL_POSE.y]) + rng.uniform(-0.06, 0.06, (count, 2))
    nominal[:, 1:, :2] = rng.uniform([0.24, -0.42], [1.0, 0.42], (count, objects - 2, 2))
    nominal[:, :, 2] = table_height[:, None] + np.r_[0.0, part_center_z]
    jitter = rng.uniform(0.002, 0.006 if visit is not None else 0.015, (count, objects - 1))
    translation_draw = rng.normal(size=nominal.shape)
    yaw = rng.uniform(-np.pi, np.pi, (count, objects - 1))
    yaw[:, 0] = NOMINAL_POSE.yaw + rng.uniform(-np.pi / 5, np.pi / 5, count)
    angular_sigma = rng.uniform(np.deg2rad(1), np.deg2rad(3 if visit is not None else 12), (count, objects - 1))
    observed_rot = Rotation.from_euler("z", yaw.reshape(-1, 1)).as_matrix().reshape(count, objects - 1, 3, 3)
    pose_classes = np.full((count, len(parts)), "lying", dtype=object)
    if task_orientations:
        pose_classes = np.empty((count, len(parts)), dtype=object)
        for j, part in enumerate(parts):
            if part.part.shape == "nut":
                pose_classes[:, j] = rng.choice(("lying", "on_edge"), size=count, p=(0.5, 0.5))
            elif part.part.shape == "bolt":
                pose_classes[:, j] = rng.choice(("lying", "standing", "leaning"), size=count)
            else:
                pose_classes[:, j] = "lying"
        rest_height = np.empty((count, len(parts)))
        seated = np.zeros((count, len(parts)), dtype=bool)
        for i in range(count):
            fixture = FixturePose(float(nominal[i, 0, 0]), float(nominal[i, 0, 1]), float(yaw[i, 0]))
            seats = seats_for(FIXTURE_SPEC, fixture)
            used_seats = set()
            for j, part in enumerate(parts):
                pose_class = pose_classes[i, j]
                seat = None
                if pose_class != "leaning" and rng.random() < 0.35:
                    key = ""
                    if part.part.shape == "bolt" and pose_class == "standing":
                        size = part.part.part_id.split("_m", 1)[1].split("x", 1)[0]
                        key = f"bore_m{size}"
                    elif part.part.shape == "nut" and pose_class == "lying":
                        size = part.part.part_id.rsplit("_m", 1)[1]
                        key = f"hex_m{size}"
                    if key in seats and key not in used_seats:
                        seat = seats[key]
                    elif "tray" not in used_seats:
                        seat = seats["tray"]
                if seat is not None:
                    seated[i, j] = True
                    used_seats.add(seat.seat_id)
                    if seat.kind == "tray":
                        margin = 0.5 * part.part.footprint + 0.004
                        local = np.array([
                            rng.uniform(-seat.half[0] + margin, seat.half[0] - margin),
                            rng.uniform(-seat.half[1] + margin, seat.half[1] - margin),
                        ])
                        xy = seat.world(local)
                    else:
                        xy = np.asarray(seat.xy) + rng.uniform(-0.0007, 0.0007, 2)
                    if seat.kind == "hole_vertical":
                        observed_rot[i, j + 1] = (Rotation.from_euler("z", yaw[i, j + 1])
                                                  * Rotation.from_euler("y", -np.pi / 2)).as_matrix()
                        rest_height[i, j] = seat.floor_z + 0.5 * (part.part.length + part.part.head_height)
                    else:
                        if seat.kind == "hex_pocket":
                            seat_yaw = seat.flat_normal_yaw + rng.integers(0, 6) * np.pi / 3
                        else:
                            seat_yaw = yaw[i, j + 1]
                        observed_rot[i, j + 1] = Rotation.from_euler("z", seat_yaw).as_matrix()
                        low = (observed_rot[i, j + 1] @ support_samples[j].T)[2].min()
                        rest_height[i, j] = seat.floor_z - float(low)
                    nominal[i, j + 1, :2] = xy
                    nominal[i, j + 1, 2] = table_height[i] + rest_height[i, j]
                elif part.part.shape == "bolt" and pose_class == "leaning":
                    x0, x1 = lean_face(FIXTURE_SPEC, fixture)[2]
                    margin = part.part.across_flats / np.sqrt(3.0) + 0.01
                    u = rng.uniform(x0 + margin, x1 - margin)
                    over = rng.uniform(*LEAN_OVER_DEG)
                    pos, quat = lean_pose(
                        part.part, fixture, FIXTURE_SPEC, u,
                        tip_over_angle(part.part) + np.deg2rad(over),
                    )
                    nominal[i, j + 1] = pos + np.array([0.0, 0.0, table_height[i]])
                    observed_rot[i, j + 1] = _rotation_matrix(quat)
                    rest_height[i, j] = float(pos[2])
                else:
                    observed_rot[i, j + 1] = _stable_base_rotation(part.part.shape, pose_class, yaw[i, j + 1], rng)
                    low = (observed_rot[i, j + 1] @ support_samples[j].T)[2].min()
                    rest_height[i, j] = -float(low)
        nominal[:, 1:, 2][~seated] = table_height[:, None].repeat(len(parts), axis=1)[~seated] + rest_height[~seated]
    std = np.repeat(np.stack((jitter, angular_sigma), axis=-1), 3, axis=-1)
    if dynamic:
        # Sample a full SPD pose covariance with prescribed marginal scales.
        correlation_factors = rng.normal(size=(*jitter.shape, 6, 6))
        correlation_factors /= np.linalg.norm(correlation_factors, axis=-1, keepdims=True)
        factor = std[..., None] * correlation_factors
        uncertainty = factor @ rng.normal(size=(*jitter.shape, 6, 1))
        covariance = factor @ factor.swapaxes(-1, -2)
        slope_limit = np.arctan(0.02 / np.linalg.norm(np.asarray(table["size"]) / 2))
        tilt = np.column_stack((rng.uniform(-slope_limit, slope_limit, (count, 2)), np.zeros(count)))
        if posterior_orientations:
            # The observed mean can lean with the supporting surface and with
            # sensor error. The existing independent draw then realizes that posterior.
            estimate_error = (factor @ rng.normal(size=(*jitter.shape, 6, 1)))[..., 3:, 0]
            estimate_rotation = Rotation.from_rotvec(estimate_error.reshape(-1, 3))
            surface_rotation = Rotation.from_rotvec(np.repeat(tilt, objects - 1, axis=0))
            yaw_rotation = Rotation.from_matrix(observed_rot.reshape(-1, 3, 3))
            observed_rot = (estimate_rotation * surface_rotation * yaw_rotation).as_matrix().reshape(observed_rot.shape)
    else:
        standard_draw = np.concatenate((translation_draw, rng.normal(size=nominal.shape)), axis=-1)
        uncertainty = (standard_draw * std)[..., None]
        covariance = std[..., None] ** 2 * np.eye(6)
        tilt = np.zeros((count, 3))
    uncertainty = uncertainty[..., 0]
    actual = nominal + uncertainty[..., :3]
    perturbed = Rotation.from_rotvec(uncertainty[..., 3:].reshape(-1, 3))
    actual_quat = np.roll(
        (perturbed * Rotation.from_matrix(observed_rot.reshape(-1, 3, 3))).as_quat(), 1, axis=-1
    )
    actual_quat = actual_quat.reshape(count, objects - 1, 4)
    # Moving-part stress distribution with independent horizontal twist.
    moving = rng.uniform(-SLIDE_MPS, SLIDE_MPS, (count, objects - 2, 2))
    scene = np.zeros((count, objects, 30), dtype=np.float32)
    table_rot = Rotation.from_rotvec(tilt)
    table_normal = table_rot.apply([0, 0, 1])
    # The model receives a normal and signed plane height. Sampled object
    # poses follow the corresponding surface height at their own XY.
    if dynamic:
        height_shift = (
            np.einsum("ni,npi->np", table_normal[:, :2], nominal[:, :, :2]) / table_normal[:, 2, None]
        )
        nominal[:, :, 2] -= height_shift
        actual[:, :, 2] -= height_shift
    scene[:, 0, :3] = table_normal
    scene[:, 0, 3] = table_height * table_normal[:, 2]
    scene[:, 0, 18] = table_sigma * table_normal[:, 2]
    scene[:, 1:, :3] = nominal
    scene[:, 1:, 3:9] = observed_rot[:, :, :, :2].transpose(0, 1, 3, 2).reshape(count, objects - 1, 6)
    upper = covariance[..., *np.triu_indices(6)]
    scene[:, 1:, 9:] = np.sign(upper) * np.sqrt(np.abs(upper))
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
                np.broadcast_to(
                    np.eye(len(SCENE_TYPES))[object_types][None, :, None],
                    (count, objects, groups, len(SCENE_TYPES)),
                ),
                np.broadcast_to(scene[:, :, None], (count, objects, groups, 30)),
            ),
            axis=-1,
        )
        features = context.reshape(count, objects * groups, -1)
        scene_features = features @ layers["first.weight"][:, 12 : 12 + features.shape[-1]].T
        if layers["first.weight"].shape[1] == 13 + features.shape[-1]:
            opening = (gripper_qpos[grip_joint.qposadr[0] - 6] - closed_q) / (open_q - closed_q)
            angle_features += np.clip(opening, 0, 1) * layers["first.weight"][:, -1]
        score = np.tanh(angle_features[:, :, None] + scene_features[:, None]) @ layers["last.weight"].T
        closest = np.abs((score[..., 0].min(axis=-1) + layers["last.bias"][0]) - state["threshold"])
        q = proposal[np.arange(count), closest.argmin(axis=-1)]
    contact = np.zeros((count, objects, groups), dtype=bool)
    contact_depth = np.zeros(contact.shape, dtype=np.float32)
    payload_contact = np.zeros((count, objects), dtype=bool)
    payload_depth = np.zeros(payload_contact.shape, dtype=np.float32)
    self_collision = np.zeros(count, dtype=bool)
    self_depth = np.zeros(count, dtype=np.float32)

    def locate_boundary(i, initial):
        """Sample on both sides of a real contact surface before dynamic labelling."""
        focus = index % 3
        selected = 0
        member = groups - 1
        if boundary_role:
            candidates = np.flatnonzero(object_types == SCENE_TYPES.index(kind))
            selected = candidates[i % len(candidates)]
            member = groups if link == "payload" else ARM_CONTACT_GROUPS.index(link)
        elif held:
            selected = (i + index) % objects
            member = groups
        elif focus == 2:
            selected = 2 + (i % len(parts))
            member = (i // len(parts) + index) % groups
        if selected >= 2:
            geom_ids = np.flatnonzero((group == member) & (model.geom_contype != 0))
            if len(geom_ids):
                mujoco.mj_kinematics(model, data)
                low = geom_ids[np.argmin(data.geom_xpos[geom_ids, 2] - model.geom_rbound[geom_ids])]
                part = parts[selected - 2].part
                # Place the part around the chosen link footprint, within the table.
                xy = data.geom_xpos[low, :2] + rng.uniform(-1, 1, 2) * (
                    model.geom_rbound[low] + part.footprint
                )
                table_xy = np.asarray(table["centre_xy"])
                table_yaw = Rotation.from_euler("z", table["yaw_deg"], degrees=True).as_matrix()[:2, :2]
                half_size = np.maximum(0, np.asarray(table["size"]) / 2 - part.footprint)
                local_xy = np.clip(table_yaw.T @ (xy - table_xy), -half_size, half_size)
                move_xy = table_xy + table_yaw @ local_xy - nominal[i, selected - 1, :2]
                move_z = -(table_normal[i, :2] @ move_xy) / table_normal[i, 2]
                move = np.r_[move_xy, move_z]
                nominal[i, selected - 1] += move
                actual[i, selected - 1] += move
                scene[i, selected, :3] = nominal[i, selected - 1]
                data.qpos[part_qpos[selected - 2] : part_qpos[selected - 2] + 3] = actual[i, selected - 1]

        def hits(angles):
            data.qpos[:6] = angles
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            for c in data.contact:
                if c.dist >= 0:
                    continue
                a, b = c.geom
                if robot[b]:
                    a, b = b, a
                if focus == 0 and not (held or boundary_role):
                    if robot[a] and robot[b] and not (tool[a] and tool[b]):
                        return True
                elif group[a] == member and object_ids[b] == selected:
                    return True
            return False

        # Search endpoints from the same bounded joint domain. The
        # selected pair, not the learned score, determines the surface.
        lower = np.asarray(HOME_Q)
        endpoints = np.vstack((initial, rng.uniform(limits.joint_min, limits.joint_max, (len(initial), 6))))
        upper = next((candidate for candidate in endpoints if hits(candidate)), None)
        if upper is None or hits(lower):
            return initial
        resolution = limits.physics_dt * limits.joint_step_cap / limits.dt
        while np.max(np.abs(upper - lower)) > resolution:
            centre = (upper + lower) / 2
            if hits(centre):
                upper = centre
            else:
                lower = centre
        return np.clip(
            (upper + lower) / 2 + rng.uniform(-1, 1) * (upper - lower), limits.joint_min, limits.joint_max
        )

    def touch(i, angles, elapsed):
        data.qpos[:6] = angles
        data.qpos[part_qpos] = actual[i, 1:, 0] + elapsed * moving[i, :, 0]
        data.qpos[part_qpos + 1] = actual[i, 1:, 1] + elapsed * moving[i, :, 1]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        label_contacts(i)

    def label_contacts(i):
        for c in data.contact:
            if c.dist < 0:
                a, b = c.geom
                if robot[b]:
                    a, b = b, a
                if robot[a] and object_ids[b] >= 0:
                    if payload_geom[a]:
                        payload_contact[i, object_ids[b]] = True
                        payload_depth[i, object_ids[b]] = max(payload_depth[i, object_ids[b]], -c.dist)
                    else:
                        pair = (i, object_ids[b], group[a])
                        contact[pair] = True
                        contact_depth[pair] = max(contact_depth[pair], -c.dist)
                internal = (tool[a] or payload_geom[a]) and (tool[b] or payload_geom[b])
                if robot[a] and robot[b] and not internal:
                    self_collision[i] = True
                    self_depth[i] = max(self_depth[i], -c.dist)

    slew = limits.dt * UR12E_Q_DDOT_MAX
    substeps = replay.substeps
    braking_ticks = 0 if hold_reference else int(np.ceil(limits.joint_step_cap / limits.dt / slew.min()))
    horizon = (braking_ticks + replay.settle_ticks) * substeps + 1
    if dynamic:
        paths = np.empty((count, horizon, 6), dtype=np.float32)
        openings = np.empty((count, horizon), dtype=np.float32)
        table_quats = np.roll(table_rot.as_quat(), 1, axis=1)
    if held:
        aperture_m = np.empty_like(openings)
        pad_l, pad_r = (model.geom(f"gripper/{side}_pad1").id for side in ("left", "right"))
        pad_thickness = model.geom_size[[pad_l, pad_r], 2].sum()
    if visit is not None:
        visit.start(model, data, {p.name: int(b) for p, b in zip(parts, body_id[2:], strict=True)},
                    None if not held else (carried, transform, held_name))
        live_contact = np.zeros((count, 2), dtype=bool)
    visited = np.ones(count, dtype=bool)
    for i, (angles, rate) in enumerate(zip(q, v, strict=True)):
        if replay_trial is not None and i != replay_trial:
            continue
        if dynamic:
            mujoco.mj_resetData(model, data)
            data.qpos[:6] = angles
            data.qvel[:6] = rate if visit is None else 0.
            data.qpos[6:part_qpos[0]] = gripper_qpos
            data.ctrl[grip_act] = grip_open + closure * (grip_closed - grip_open)
            # The scene-level pre-settle is for the arm, not the slower gripper
            # actuator. Finish that actuator transient before the episode starts;
            # otherwise the constant closure command itself is unmodelled motion
            # outside the aperture support admitted by the controller.
            data.ctrl[:6] = angles
            for _ in range(replay.settle_ticks):
                mujoco.mj_step(model, data)
            data.qvel[:] = 0.0
            data.qpos[:6] = angles
            data.ctrl[:6] = angles
            data.mocap_quat[mocap[0]] = table_quats[i]
        data.mocap_pos[mocap[0], 2] = table_actual[i]
        data.mocap_pos[mocap[1]] = actual[i, 0]
        data.mocap_quat[mocap[1]] = actual_quat[i, 0]
        for j, adr in enumerate(part_qpos):
            data.qpos[adr : adr + 3] = actual[i, j + 1]
            data.qpos[adr + 3 : adr + 7] = actual_quat[i, j + 1]
        if dynamic:
            boundary_target = None
            if hard_boundaries:
                boundary_target = locate_boundary(i, angles)
                if visit is None:
                    angles = boundary_target
                else:
                    # Approach the contact surface from the cell's HOME, using
                    # the same sampling distribution before opening any labels.
                    angles = HOME_Q + rng.random() * (boundary_target - HOME_Q)
                q[i] = data.qpos[:6] = angles
            for dof, velocity in zip(part_dof, moving[i], strict=True):
                data.qvel[dof : dof + 2] = velocity
            reference = angles
            if visit is not None:
                episode_ticks = getattr(visit, "episode_ticks", (1, visit.refresh_ticks))
                def live_status(i=i):
                    label_contacts(i)
                    environment = bool(contact[i].any() or (held and payload_contact[i].any()))
                    return environment, bool(self_collision[i])

                reference = visit.run(
                    data, scene[i], rng.integers(episode_ticks[0], episode_ticks[1] + 1), closure, kit_rank,
                    copies, rate, boundary_target, live_status,
                    int(rng.integers(40, 601)), int(rng.integers(0, 2**31 - 1)),
                )
                if reference is None:
                    visited[i] = False
                    continue
                live_contact[i] = contact[i].any() or payload_contact[i].any(), self_collision[i]
                q[i], v[i] = data.qpos[:6], data.qvel[:6]
                if not getattr(visit, "powered_hold", True):
                    paths[i, :] = q[i]
                    opening = np.clip((data.qpos[grip_joint.qposadr[0]] - closed_q) / (open_q - closed_q), 0, 1)
                    openings[i, :] = opening
                    if held:
                        normal = -data.geom_xmat[pad_l].reshape(3, 3)[:, 2]
                        separation = normal @ (data.geom_xpos[pad_r] - data.geom_xpos[pad_l])
                        aperture_m[i, :] = max(0.0, separation - pad_thickness)
                    continue
                contact[i] = payload_contact[i] = self_collision[i] = False
                contact_depth[i] = payload_depth[i] = self_depth[i] = 0.
            sample = 0

            def observe(plant, qpos, _terminal, i=i):
                nonlocal sample
                paths[i, sample] = qpos[:6]
                openings[i, sample] = np.clip((qpos[grip_joint.qposadr[0]] - closed_q) / (open_q - closed_q), 0, 1)
                if held:
                    normal = -data.geom_xmat[pad_l].reshape(3, 3)[:, 2]
                    separation = normal @ (data.geom_xpos[pad_r] - data.geom_xpos[pad_l])
                    aperture_m[i, sample] = max(0.0, separation - pad_thickness)
                sample += 1
                label_contacts(i)
                if visit is not None:
                    visit.observe_hold_tick(plant)

            if servoj:
                replay.replay(data, reference, observe)
            else:
                replay.replay(data, angles, angles, np.zeros_like(rate) if hold_reference else rate, slew, observe)
            paths[i, sample:] = paths[i, sample - 1]
            openings[i, sample:] = openings[i, sample - 1]
            if visit is not None:
                hits = np.concatenate((contact[i], payload_contact[i, :, None]), axis=-1) if held else contact[i]
                aperture = aperture_m[i] if held else openings[i]
                visit.observe(paths[i], aperture, hits, self_collision[i])
            if held:
                aperture_m[i, sample:] = aperture_m[i, sample - 1]
            continue
        elapsed = 0.0
        touch(i, angles, elapsed)
        while True:
            rate = brake(rate, slew)
            if not np.any(rate):
                break
            for _ in range(substeps):
                elapsed += PHYSICS_DT
                angles = angles + PHYSICS_DT * rate
                touch(i, angles, elapsed)
    result = {
        "q": q.astype("f"), "qdot": v.astype("f"), "scene": scene,
        "collision": contact, "contact_depth_m": contact_depth,
    }
    if dynamic:
        result.update(path=paths, opening=openings, self_collision=self_collision, self_depth_m=self_depth)
    if held:
        result.update(
            aperture_m=aperture_m,
            payload_collision=payload_contact,
            payload_depth_m=payload_depth,
            payload_pose=(np.stack([draw_grasp_training_posterior(rng, transform)[0] for _ in range(count)])
                          if posterior_orientations else np.repeat(transform[None], count, axis=0)),
            payload_geometry=np.tile(_geometry(carried, PART_DENSITY), (count, 1)),
            payload_type=np.repeat(carried.part_id, count),
        )
    if visit is not None:
        result["live_contact"] = live_contact
        return {name: values[visited] for name, values in result.items()}
    return result if replay_trial is None else {name: data[replay_trial:replay_trial + 1] for name, data in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--block-offset", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--active-model", type=Path)
    parser.add_argument("--dynamic", action="store_true", help="Label the actual filter and PD brake replay")
    parser.add_argument("--hold-reference", action="store_true", help="Label braking with a constant reference")
    parser.add_argument("--servoj", action="store_true", help="Label the 500 Hz servoJ hold")
    parser.add_argument("--closure", type=float, default=0, help="Initial settled closure fraction in dynamic labels")
    parser.add_argument("--kit-rank", type=int, default=0, help="Part size rank from largest to smallest")
    parser.add_argument("--copies-per-type", type=int, default=1)
    parser.add_argument("--held-part", action="store_true", help="Rigidly attach a catalogue part at the hand")
    parser.add_argument("--hard-boundaries", action="store_true", help="Sample around real contact surfaces")
    parser.add_argument("--posterior-orientations", action="store_true", help="Sample tilted orientation estimates")
    parser.add_argument("--task-orientations", action="store_true", help="Sample stable bolt/nut/washer pose classes")
    parser.add_argument("--tabletop-workspace", action="store_true", help="Focus q/v sampling on downward tabletop manipulation workspace")
    args = parser.parse_args()
    if args.servoj and not (args.hold_reference and args.dynamic):
        parser.error("--servoj requires --dynamic and --hold-reference")
    if (args.hold_reference or args.held_part or args.hard_boundaries or args.posterior_orientations) and not args.dynamic:
        parser.error("--hold-reference, --held-part, --hard-boundaries and --posterior-orientations require --dynamic")
    if args.held_part and args.hard_boundaries:
        parser.error("the boundary sampler currently targets the unladen arm")
    if not 0 <= args.closure <= 1 or args.kit_rank < 0 or args.copies_per_type < 1:
        parser.error("closure must be in [0, 1], kit rank nonnegative and copies positive")
    os.environ["RC_PACK_DIR"] = str(args.pack_dir.resolve())
    engine_limits()
    from rc_engine.tasks.tabletop import KIT

    if args.kit_rank >= max(sum(p.shape == kind for p in KIT.values()) for kind in SCENE_TYPES[2:]):
        parser.error("kit rank exceeds the largest catalogue family")
    block_size = 256 if args.dynamic else 1024
    specs = [
        (
            i + args.block_offset, min(block_size, args.samples - j), args.seed, args.active_model, args.dynamic,
            args.closure, args.kit_rank, args.hold_reference, args.copies_per_type, args.held_part,
        )
        for i, j in enumerate(range(0, args.samples, block_size))
    ]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        from functools import partial

        label = partial(
            label_scene_block, hard_boundaries=args.hard_boundaries, servoj=args.servoj,
            posterior_orientations=args.posterior_orientations,
            task_orientations=args.task_orientations,
            tabletop_workspace=args.tabletop_workspace,
        )
        for block in pool.map(label, specs):
            records.append(block)
            if len(records) % 4 == 0 or len(records) == len(specs):
                print(f"{len(records)}/{len(specs)} scene blocks", file=sys.stderr, flush=True)
    combined = {key: np.concatenate([block[key] for block in records]) for key in records[0]}
    np.savez_compressed(
        args.output,
        **combined,
        seed=args.seed,
        pack=(args.pack_dir / "PUBLISHED_FROM").read_text().strip(),
        label_source="dynamic" if args.dynamic else "kinematic",
        brake_policy=SERVOJ_BRAKE_POLICY if args.servoj else ("hold-reference" if args.hold_reference else "slew"),
        closure=args.closure,
        kit_rank=args.kit_rank,
        copies_per_type=args.copies_per_type,
        sampling="contact-boundary" if args.hard_boundaries else "random",
        posterior_orientations=args.posterior_orientations,
        task_orientations=args.task_orientations,
    )
    print(f"{len(combined['q'])} scenes, {combined['collision'].any(axis=(1, 2)).sum()} collision scenes")


if __name__ == "__main__":
    main()
