"""Exact perceived-scene MuJoCo collision geometry and chance-constrained QP rows.

Builds a standalone robot + gripper + perceived-scene MuJoCo model strictly from
static CAD (rc_engine.embodiment, rc_engine.tasks.fixture, rc_engine.tasks.tabletop)
and updates only the perceived poses, covariances, and measured gripper aperture.
Never accesses any live simulator model or data.

Every robot-scene pair uses ONE unified row form:

    d(q) - m_pose(q) - m_servo(q, u) >= -p_allow(pair)

where:
- d(q) is the exact signed distance from MuJoCo mj_geomDistance;
- m_pose(q) is the pose-uncertainty + drift + aperture margin at chance level
  CHANCE_COLLISION_EPS = 1e-3 (union-bounded over scene objects);
- m_servo(q, u) is the exact kinematic first-order + quadratic Hessian servo
  tracking and action-epigraph margin;
- p_allow(pair) is 0 for every unintended pair, and the compliance-bounded
  penetration F_allow * (g^T K_{q,max}^{-1} g) derived from the contact force
  limit and servo stiffness when the plan declares intended contact for that pair.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Set as AbstractSet
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, norm

from brain.control.engine_limits import engine_limits
from brain.control.env_viability import (
    ARM_CONTACT_GROUPS,
    ContactPair,
    SceneSupportError,
    ViabilityScene,
    _covariance_features,
    _table_input_covariance,
)
from brain.control.hard_barrier import BrakingChart

CHANCE_COLLISION_EPS = 1e-3
_WASHER_SEGMENTS = 12
_CYL_ALONG_X = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
_MAX_IJ = np.maximum(np.arange(6)[:, None], np.arange(6)[None, :])
_GRIPPER_STROKE_M = 0.14


class _BatchRecords:
    """Vectorized per-posture collision records with sequence view for diagnostics/tests."""

    __slots__ = ("margins", "grads", "Hs", "labels", "dists", "m_poses", "p_allows")

    def __init__(
        self,
        margins: np.ndarray,
        grads: np.ndarray,
        Hs: np.ndarray,
        labels: list[str],
        dists: np.ndarray,
        m_poses: np.ndarray,
        p_allows: np.ndarray,
    ):
        self.margins = margins
        self.grads = grads
        self.Hs = Hs
        self.labels = labels
        self.dists = dists
        self.m_poses = m_poses
        self.p_allows = p_allows

    def __len__(self) -> int:
        return int(len(self.margins))

    def __bool__(self) -> bool:
        return bool(len(self.margins))

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        return (
            float(self.margins[idx]),
            self.grads[idx],
            self.Hs[idx],
            self.labels[idx],
            float(self.dists[idx]),
            float(self.m_poses[idx]),
            float(self.p_allows[idx]),
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


_EMPTY_BATCH = _BatchRecords(
    np.zeros((0,), dtype=np.float64),
    np.zeros((0, 6), dtype=np.float64),
    np.zeros((0, 6, 6), dtype=np.float64),
    [],
    np.zeros((0,), dtype=np.float64),
    np.zeros((0,), dtype=np.float64),
    np.zeros((0,), dtype=np.float64),
)


def arm_contact_group(body_name: str) -> str:
    """Map a robot/payload body name to its contact group identifier."""
    if body_name == "held_payload":
        return "payload"
    if body_name.startswith("gripper/"):
        return "gripper"
    if "wrist" in body_name or body_name in ("tool0", "flange"):
        return "wrist"
    if body_name == "forearm_link":
        return "forearm"
    if body_name == "upper_arm_link":
        return "upper_arm"
    return "shoulder"


def _body_joint_count(model: mujoco.MjModel, body_id: int) -> int:
    """Number of UR12e arm joints (0..6) in the kinematic chain of body_id."""
    arm_body_joints = {
        "base_link": 0,
        "shoulder_link": 1,
        "upper_arm_link": 2,
        "forearm_link": 3,
        "wrist_1_link": 4,
        "wrist_2_link": 5,
        "wrist_3_link": 6,
    }
    cur = int(body_id)
    while cur > 0:
        name = model.body(cur).name
        if name in arm_body_joints:
            return arm_body_joints[name]
        cur = int(model.body_parentid[cur])
    return 0


def _table_plane_mocap_pose(
    normal: np.ndarray,
    offset: float,
    centre_xy: np.ndarray,
    table_yaw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert plane (n . x + offset = 0) to mocap pos and wxyz quat for perceived_table."""
    n = np.asarray(normal, dtype=np.float64)
    norm_n = float(np.linalg.norm(n))
    if norm_n <= 1e-9 or abs(float(n[2])) <= 1e-6:
        raise SceneSupportError("table plane requires a valid non-vertical unit normal")
    n = n / norm_n
    d = float(offset) / norm_n
    if n[2] < 0.0:
        n = -n
        d = -d
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    cz = -(n[0] * cx + n[1] * cy + d) / n[2]
    pos = np.array([cx, cy, cz], dtype=np.float64)
    x0 = np.array([math.cos(table_yaw), math.sin(table_yaw), 0.0], dtype=np.float64)
    x_axis = x0 - float(np.dot(x0, n)) * n
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(n, x_axis)
    rot = np.column_stack([x_axis, y_axis, n])
    quat_wxyz = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
    return pos, quat_wxyz


def _rot_to_wxyz(rot: np.ndarray) -> np.ndarray:
    return np.roll(Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).as_quat(), 1)


def _add_part_colliders(spec: mujoco.MjSpec, body, prefix: str, cat_id: str) -> None:
    """Attach exact CAD convex colliders for a catalogue part onto a MuJoCo body."""
    engine_limits()
    from rc_engine.tasks.tabletop import KIT, _FASTENERS, _hex_prism, _yaw_quat

    if cat_id not in KIT:
        raise SceneSupportError(f"unknown catalogue part {cat_id!r} for perceived-scene geometry")
    part = KIT[cat_id]
    for index, col in enumerate(part.colliders):
        kwargs: dict[str, object] = dict(
            name=f"{prefix}_hit_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=list(col.pos),
            size=[col.radius, col.half],
            contype=1,
            conaffinity=1,
            density=0.0,
        )
        if part.shape == "nut":
            mesh_path = part.hull_path or part.mesh_path or _FASTENERS / f"{part.part_id}.obj"
            if not mesh_path.is_file():
                raise FileNotFoundError(f"part collision mesh not found: {mesh_path}")
            hull_name = f"hull_{prefix}_{index}"
            spec.add_mesh(name=hull_name, file=str(mesh_path), scale=[1.0, 1.0, 1.0])
            kwargs.update(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=hull_name)
        elif part.shape == "bolt" and col.along == "x" and abs(col.pos[0] - part.head_local_x) < 1e-6:
            hex_name = f"hexhead_{prefix}_{index}"
            spec.add_mesh(name=hex_name, uservert=_hex_prism(part.across_flats, col.pos[0], col.half))
            kwargs.update(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=hex_name, pos=[0.0, 0.0, 0.0])
            body.add_geom(**kwargs)  # type: ignore[arg-type]
            continue
        elif part.shape == "washer":
            r_in, r_out = 0.5 * part.hole, 0.5 * part.outer_diameter
            rc = 0.5 * (r_in + r_out)
            for k in range(_WASHER_SEGMENTS):
                a = 2.0 * math.pi * k / _WASHER_SEGMENTS
                wkw = dict(
                    name=f"{prefix}_hit_{index}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[col.pos[0] + rc * math.cos(a), col.pos[1] + rc * math.sin(a), col.pos[2]],
                    quat=list(_yaw_quat(a)),
                    size=[0.5 * (r_out - r_in), math.tan(math.pi / _WASHER_SEGMENTS) * r_out, col.half],
                    contype=1,
                    conaffinity=1,
                    density=0.0,
                )
                body.add_geom(**wkw)  # type: ignore[arg-type]
            continue
        if col.along == "x":
            kwargs["quat"] = list(_CYL_ALONG_X)
        body.add_geom(**kwargs)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def _gripper_articulation_table() -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Precompute articulated Robotiq 2F-140 joint positions across opening in [0, 1].

    Uses only the static embodiment CAD (robot_spec) settled under its coupler
    equality constraints. Returns (openings, joint_names, qpos_table[N, K]).
    """
    engine_limits()
    from rc_engine import cell as engine_cell
    from rc_engine.embodiment import GRIPPER_ACTUATOR, HOME_Q, robot_spec

    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, float(engine_cell.BASE_Z)]
    model = spec.compile()
    data = mujoco.MjData(model)
    act_id = int(model.actuator(GRIPPER_ACTUATOR).id)
    ctrl_lo, ctrl_hi = (float(v) for v in model.actuator_ctrlrange[act_id])
    g_joints = [
        (model.joint(j).name, int(model.jnt_qposadr[j]))
        for j in range(int(model.njnt))
        if model.joint(j).name.startswith("gripper/")
    ]
    names = tuple(nm for nm, _ in g_joints)
    adrs = [adr for _, adr in g_joints]

    openings = np.linspace(0.0, 1.0, 33, dtype=np.float64)
    table = np.zeros((len(openings), len(adrs)), dtype=np.float64)
    # Settle sequentially from open (1.0) down to closed (0.0) with arm locked at HOME_Q.
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = HOME_Q
    data.ctrl[:6] = HOME_Q
    for idx in range(len(openings) - 1, -1, -1):
        op = float(openings[idx])
        # opening=1 -> fully open (ctrl=ctrl_lo=0), opening=0 -> fully closed (ctrl=ctrl_hi=255)
        data.ctrl[act_id] = ctrl_lo + (1.0 - op) * (ctrl_hi - ctrl_lo)
        for _ in range(80):
            data.qpos[:6] = HOME_Q
            data.qvel[:6] = 0.0
            mujoco.mj_step(model, data)
        table[idx] = [float(data.qpos[a]) for a in adrs]
    return openings, names, table


def _interpolate_gripper_qpos(opening: float) -> tuple[tuple[str, ...], np.ndarray]:
    openings, names, table = _gripper_articulation_table()
    op = float(np.clip(opening, 0.0, 1.0))
    pos = op * (len(openings) - 1)
    lo = int(math.floor(pos))
    hi = min(len(openings) - 1, lo + 1)
    frac = pos - lo
    return names, (1.0 - frac) * table[lo] + frac * table[hi]


@dataclass
class _CompiledSceneModel:
    model: mujoco.MjModel
    data: mujoco.MjData
    groups: tuple[str, ...]
    rob_geoms: np.ndarray          # (Nr,) int32 geom ids
    rob_groups: np.ndarray         # (Nr,) int32 group indices
    rob_joint_counts: np.ndarray   # (Nr,) int32 UR12e chain lengths 1..6
    rob_rbounds: np.ndarray        # (Nr,) float64
    rob_is_finger: np.ndarray      # (Nr,) bool
    rob_is_sphere: np.ndarray      # (Nr,) bool
    rob_group_indices: tuple[np.ndarray, ...]  # per group: indices into rob_geoms
    table_mocap: int
    table_geom: int
    table_centre_xy: np.ndarray
    table_yaw: float
    obj_mocaps: tuple[int, ...]          # for slots 1..M (non-table objects)
    obj_geoms: tuple[np.ndarray, ...]    # slot 0 = table, 1..M = objects
    obj_rbounds: tuple[np.ndarray, ...]  # slot 0 = table, 1..M = objects
    obj_outer_r: np.ndarray              # (1+M,) float64 bounding sphere around body origin
    gripper_qadr: np.ndarray             # (Kg,) int32 qpos addresses matching articulation table
    site_id: int
    site_pos: np.ndarray
    site_rot: np.ndarray
    payload_body_id: int | None
    rob_joint_mask: np.ndarray     # (Nr, 6) float64: 1.0 where j < rob_joint_counts[r]
    rob_rgeom: np.ndarray          # (Nr,) float64: 0.0 for sphere else rob_rbounds
    mount_body_id: int
    rob_finger_slot: np.ndarray    # (Nr,) int32: -1 for non-finger else 0..Nf-1
    finger_rgeom: np.ndarray       # (Nf,) float64
    finger_pos_mount: np.ndarray   # (33, Nf, 3) float64 finger geom centers in mount frame
    finger_rot_mount: np.ndarray   # (33, Nf, 3, 3) float64 finger geom orientations in mount frame
    last_bound_id: int = -1
    last_opening: float = -1.0


@lru_cache(maxsize=32)
def _compile_scene_model(
    slot_kinds: tuple[str, ...],
    held_catalogue_id: str | None,
) -> _CompiledSceneModel:
    """Compile a standalone robot + gripper + perceived-scene MuJoCo model from static CAD.

    slot_kinds lists the non-table scene objects in deterministic slot order:
    "fixture" for the cell fixture, or a KIT catalogue_id (e.g., "nut_m36").
    """
    engine_limits()
    from rc_engine import cell as engine_cell
    from rc_engine.embodiment import GRIPPERFRAME, HOME_Q, robot_spec
    from rc_engine.tasks.fixture import add_fixture

    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, float(engine_cell.BASE_Z)]

    # Perceived table mocap body (same geometry as Track C's _perceived_scene_query_model)
    tab = engine_cell.TABLE
    hz = 0.5 * float(tab["thickness"])
    table_body = spec.worldbody.add_body(name="perceived_table", mocap=True)
    table_body.add_geom(
        name="perceived_table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * float(tab["size"][0]), 0.5 * float(tab["size"][1]), hz],
        pos=[0.0, 0.0, -hz],
        contype=1,
        conaffinity=1,
    )

    slot_body_names = ["perceived_table"]
    fixture_added = False
    for slot_i, kind in enumerate(slot_kinds):
        if kind == "fixture":
            if fixture_added:
                raise SceneSupportError("perceived-scene geometry supports at most one fixture")
            add_fixture(spec)
            slot_body_names.append("fixture")
            fixture_added = True
        else:
            bname = f"perceived_obj_{slot_i}"
            body = spec.worldbody.add_body(name=bname, mocap=True)
            _add_part_colliders(spec, body, bname, kind)
            slot_body_names.append(bname)

    if held_catalogue_id is not None:
        mount = spec.body("gripper/base_mount")
        pbody = mount.add_body(name="held_payload", pos=[0.0, 0.0, 0.1])
        _add_part_colliders(spec, pbody, "held_payload", held_catalogue_id)

    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME_Q
    mujoco.mj_kinematics(model, data)

    groups = (*ARM_CONTACT_GROUPS, "payload") if held_catalogue_id is not None else ARM_CONTACT_GROUPS
    base_id = int(model.body("base_link").id)

    rob_geoms_l, rob_groups_l, rob_jcnt_l, rob_rb_l, rob_finger_l, rob_sphere_l = [], [], [], [], [], []
    for g in range(int(model.ngeom)):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        bid = int(model.geom_bodyid[g])
        if int(model.body_rootid[bid]) == base_id:
            bname = model.body(bid).name
            grp = arm_contact_group(bname)
            if grp not in groups:
                continue
            rob_geoms_l.append(g)
            rob_groups_l.append(groups.index(grp))
            rob_jcnt_l.append(_body_joint_count(model, bid))
            rob_rb_l.append(float(model.geom_rbound[g]))
            is_finger = bname.startswith("gripper/") and bname not in ("gripper/base_mount", "gripper/base")
            rob_finger_l.append(is_finger)
            rob_sphere_l.append(int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE))

    rob_geoms = np.asarray(rob_geoms_l, dtype=np.int32)
    rob_groups = np.asarray(rob_groups_l, dtype=np.int32)
    rob_joint_counts = np.asarray(rob_jcnt_l, dtype=np.int32)
    rob_rbounds = np.asarray(rob_rb_l, dtype=np.float64)
    rob_is_finger = np.asarray(rob_finger_l, dtype=bool)
    rob_is_sphere = np.asarray(rob_sphere_l, dtype=bool)
    rob_group_indices = tuple(
        np.flatnonzero(rob_groups == gi).astype(np.int32) for gi in range(len(groups))
    )

    obj_mocaps = []
    obj_geoms = []
    obj_rbounds = []
    obj_outer_r = []
    for slot_idx, bname in enumerate(slot_body_names):
        bid = int(model.body(bname).id)
        if slot_idx > 0:
            obj_mocaps.append(int(model.body_mocapid[bid]))
        gids = np.array(
            [
                g for g in range(int(model.ngeom))
                if int(model.geom_bodyid[g]) == bid
                and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)
            ],
            dtype=np.int32,
        )
        rbs = model.geom_rbound[gids].astype(np.float64)
        obj_geoms.append(gids)
        obj_rbounds.append(rbs)
        if len(gids):
            bpos = data.xpos[bid]
            outer = float(np.max(np.linalg.norm(data.geom_xpos[gids] - bpos, axis=1) + rbs))
        else:
            outer = 0.0
        obj_outer_r.append(outer)

    _, g_names, _ = _gripper_articulation_table()
    gripper_qadr = np.array([int(model.jnt_qposadr[model.joint(nm).id]) for nm in g_names], dtype=np.int32)

    sid = int(model.site(GRIPPERFRAME).id)
    site_pos = np.asarray(model.site_pos[sid], dtype=np.float64).copy()
    sq = np.asarray(model.site_quat[sid], dtype=np.float64)  # wxyz
    site_rot = Rotation.from_quat([sq[1], sq[2], sq[3], sq[0]]).as_matrix()
    payload_bid = int(model.body("held_payload").id) if held_catalogue_id is not None else None
    rob_joint_mask = (np.arange(6, dtype=np.int32)[None, :] < rob_joint_counts[:, None]).astype(np.float64)
    rob_rgeom = np.where(rob_is_sphere, 0.0, rob_rbounds)

    # Precompute exact 4-bar finger geom kinematics across the 33-point opening grid
    # in gripper/base_mount frame for directional (non-isotropic) aperture sweep bounds.
    mount_bid = int(model.body("gripper/base_mount").id)
    finger_indices = np.flatnonzero(rob_is_finger).astype(np.int32)
    rob_finger_slot = np.full(len(rob_geoms), -1, dtype=np.int32)
    rob_finger_slot[finger_indices] = np.arange(len(finger_indices), dtype=np.int32)
    finger_rgeom = rob_rgeom[finger_indices].copy()
    g_openings, _, g_table = _gripper_articulation_table()
    n_grid = len(g_openings)
    n_fing = len(finger_indices)
    finger_pos_mount = np.zeros((n_grid, n_fing, 3), dtype=np.float64)
    finger_rot_mount = np.zeros((n_grid, n_fing, 3, 3), dtype=np.float64)
    data.qpos[:6] = HOME_Q
    for k_g in range(n_grid):
        data.qpos[gripper_qadr] = g_table[k_g]
        mujoco.mj_kinematics(model, data)
        mp = data.xpos[mount_bid]
        mR = data.xmat[mount_bid].reshape(3, 3)
        for fi, r_loc in enumerate(finger_indices):
            gid = int(rob_geoms[r_loc])
            finger_pos_mount[k_g, fi] = mR.T @ (data.geom_xpos[gid] - mp)
            finger_rot_mount[k_g, fi] = mR.T @ data.geom_xmat[gid].reshape(3, 3)

    return _CompiledSceneModel(
        model=model,
        data=data,
        groups=groups,
        rob_geoms=rob_geoms,
        rob_groups=rob_groups,
        rob_joint_counts=rob_joint_counts,
        rob_rbounds=rob_rbounds,
        rob_is_finger=rob_is_finger,
        rob_is_sphere=rob_is_sphere,
        rob_group_indices=rob_group_indices,
        table_mocap=int(model.body_mocapid[model.body("perceived_table").id]),
        table_geom=int(model.geom("perceived_table_top").id),
        table_centre_xy=np.asarray(tab["centre_xy"], dtype=np.float64),
        table_yaw=math.radians(float(tab["yaw_deg"])),
        obj_mocaps=tuple(obj_mocaps),
        obj_geoms=tuple(obj_geoms),
        obj_rbounds=tuple(obj_rbounds),
        obj_outer_r=np.asarray(obj_outer_r, dtype=np.float64),
        gripper_qadr=gripper_qadr,
        site_id=sid,
        site_pos=site_pos,
        site_rot=site_rot,
        payload_body_id=payload_bid,
        rob_joint_mask=rob_joint_mask,
        rob_rgeom=rob_rgeom,
        mount_body_id=mount_bid,
        rob_finger_slot=rob_finger_slot,
        finger_rgeom=finger_rgeom,
        finger_pos_mount=finger_pos_mount,
        finger_rot_mount=finger_rot_mount,
    )


def default_contact_force_limit() -> float:
    """Engine protective-stop TCP force limit (N), used as default intended-contact force bound."""
    engine_limits()
    from rc_engine.arm_limits import TCP_FORCE_LIMIT

    return float(TCP_FORCE_LIMIT)


def _mahalanobis_exceeded(delta: np.ndarray, cov: np.ndarray, threshold_sq: float) -> bool:
    cov = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(cov)
    scale = max(1.0, float(np.max(np.abs(vals))))
    tol = 1e-12 * scale
    proj = vecs.T @ delta
    # Any displacement along a zero-variance direction violates support immediately.
    if np.any((vals <= tol) & (np.abs(proj) > 1e-7)):
        return True
    active = vals > tol
    if not np.any(active):
        return False
    dist_sq = float(np.sum((proj[active] ** 2) / vals[active]))
    return dist_sq > threshold_sq


class BoundSceneGeometry:
    """Perceived-scene collision geometry bound to a specific ViabilityScene snapshot.

    Evaluates exact signed-distance QP rows in ONE unified form for every
    robot-scene pair:
        d(q) - m_pose(q) + p_allow(pair) - m_servo(q, u) >= 0
    """

    def __init__(
        self,
        compiled: _CompiledSceneModel,
        names: tuple[str, ...],
        slot_kinds: tuple[str, ...],
        table_normal: np.ndarray,
        table_offset: float,
        table_cov: np.ndarray,
        obj_positions: tuple[np.ndarray, ...],
        obj_rotations: tuple[np.ndarray, ...],
        obj_covariances: tuple[np.ndarray, ...],
        obj_drifts: tuple[float, ...],
        obj_ang_vars: np.ndarray,
        held_fingerprint: tuple | None,
        held_cov: np.ndarray | None,
        held_ang_var: float,
        opening: float,
        aperture_radius_m: float,
        pair_force_limits: np.ndarray,
    ):
        self.compiled = compiled
        self.names = names
        self.groups = compiled.groups
        self.slot_kinds = slot_kinds
        self.table_normal = table_normal
        self.table_offset = float(table_offset)
        self.table_cov = table_cov
        self.obj_positions = obj_positions
        self.obj_rotations = obj_rotations
        self.obj_covariances = obj_covariances
        self.obj_drifts = obj_drifts
        self.obj_ang_vars = obj_ang_vars
        self.held_fingerprint = held_fingerprint
        self.held_cov = held_cov
        self.held_ang_var = float(held_ang_var)
        self.opening = float(opening)
        self.aperture_radius_m = float(aperture_radius_m)
        # (n_groups, n_objects) array of allowed contact force limits (N); 0.0 for unintended pairs.
        self.pair_force_limits = np.asarray(pair_force_limits, dtype=np.float64)
        # Union-bound Gaussian quantile across all scene objects at chance level CHANCE_COLLISION_EPS.
        n_objects = len(names)
        self.chance_z = float(norm.isf(CHANCE_COLLISION_EPS / max(1, n_objects)))
        self._support_chi2_4 = float(chi2.isf(1e-4, 4))
        self._support_chi2_6 = float(chi2.isf(1e-4, 6))
        # Cache static scene geom world positions after applying mocap poses.
        self._apply_scene_poses()
        self._obj_geom_xpos = tuple(
            self.compiled.data.geom_xpos[gids].copy() for gids in self.compiled.obj_geoms
        )
        self._obj_body_pos = np.vstack(
            [self.compiled.data.xpos[int(self.compiled.model.body("perceived_table").id)]]
            + [self.obj_positions[i] for i in range(len(self.obj_positions))]
        )
        self._last_query_ms = 0.0
        # Exact per-(robot_geom, object) pose-uncertainty upper bound for sound culling.
        n_rob = len(compiled.rob_geoms)
        n_obj = len(names)
        payload_gi = self.groups.index("payload") if "payload" in self.groups else -1
        is_payload = (compiled.rob_groups == payload_gi) if payload_gi >= 0 else np.zeros(n_rob, dtype=bool)
        if held_cov is not None and held_fingerprint is not None and np.any(is_payload):
            h_p_std = math.sqrt(max(0.0, float(np.linalg.eigvalsh(held_cov[:3, :3])[-1])))
            h_outer = float(np.linalg.norm(np.asarray(held_fingerprint[2], dtype=np.float64)[:3, 3])) + float(
                np.max(compiled.rob_rbounds[is_payload])
            )
            h_std = h_p_std + h_outer * math.sqrt(self.held_ang_var)
            h_rot_rem = 0.5 * h_outer * (self.chance_z ** 2) * self.held_ang_var
        else:
            h_std = 0.0
            h_rot_rem = 0.0

        t_n_std = math.sqrt(max(0.0, float(np.linalg.eigvalsh(table_cov[:3, :3])[-1])))
        t_o_std = math.sqrt(max(0.0, float(table_cov[3, 3])))
        t_std = 2.0 * t_n_std + t_o_std

        base_pad = np.zeros((n_rob, n_obj), dtype=np.float64)
        base_pad[:, 0] = self.chance_z * t_std + 1e-3
        if np.any(is_payload):
            base_pad[is_payload, 0] = self.chance_z * math.hypot(t_std, h_std) + h_rot_rem + 1e-3
        for i, cov in enumerate(obj_covariances):
            oi = i + 1
            p_std = math.sqrt(max(0.0, float(np.linalg.eigvalsh(cov[:3, :3])[-1])))
            r_std = float(compiled.obj_outer_r[oi]) * math.sqrt(float(obj_ang_vars[i]))
            rot_rem = 0.5 * float(compiled.obj_outer_r[oi]) * (self.chance_z ** 2) * float(obj_ang_vars[i])
            s_std = p_std + r_std
            base_pad[:, oi] = self.chance_z * s_std + rot_rem + obj_drifts[i] + 1e-3
            if np.any(is_payload):
                base_pad[is_payload, oi] = (
                    self.chance_z * math.hypot(s_std, h_std) + rot_rem + h_rot_rem + obj_drifts[i] + 1e-3
                )
        self._pair_base_pad = base_pad
        self._obj_pos_arr = (
            np.asarray(obj_positions, dtype=np.float64)
            if obj_positions else np.zeros((0, 3), dtype=np.float64)
        )
        self._obj_cov_arr = (
            np.asarray(obj_covariances, dtype=np.float64)
            if obj_covariances else np.zeros((0, 6, 6), dtype=np.float64)
        )
        self._obj_drift_arr = np.asarray(obj_drifts, dtype=np.float64)
        self._pair_labels = tuple(tuple(f"{g}:{n}" for n in self.names) for g in self.groups)
        self._finger_sweep_key: tuple | None = None
        self._finger_dp_sweep = np.zeros((len(compiled.finger_rgeom), 1, 3), dtype=np.float64)
        self._finger_rot_sweep = np.zeros((len(compiled.finger_rgeom), 1), dtype=np.float64)
        self._finger_grid_cushion = 0.0
        self._pair_pose_pad = base_pad.copy()
        self._refresh_finger_sweep()

    def _refresh_finger_sweep(self) -> None:
        """Cache exact directional 4-bar finger sweep in gripper/base_mount frame over
        [opening - aperture_radius_m/0.14, opening + aperture_radius_m/0.14]."""
        c = self.compiled
        n_fing = len(c.finger_rgeom)
        if not n_fing:
            self._pair_pose_pad = self._pair_base_pad.copy()
            return
        if self.aperture_radius_m <= 1e-9:
            key = (round(self.opening, 4), -1, -1)
            if self._finger_sweep_key == key:
                return
            self._finger_dp_sweep = np.zeros((n_fing, 1, 3), dtype=np.float64)
            self._finger_rot_sweep = np.zeros((n_fing, 1), dtype=np.float64)
            self._finger_grid_cushion = 0.0
            self._pair_pose_pad = self._pair_base_pad.copy()
            self._finger_sweep_key = key
            return

        n_grid = len(c.finger_pos_mount)
        half_open = self.aperture_radius_m / _GRIPPER_STROKE_M
        open_lo = max(0.0, self.opening - half_open)
        open_hi = min(1.0, self.opening + half_open)
        k_lo = max(0, int(math.floor(open_lo * (n_grid - 1))))
        k_hi = min(n_grid - 1, int(math.ceil(open_hi * (n_grid - 1))))
        key = (round(self.opening, 4), k_lo, k_hi)
        if self._finger_sweep_key == key:
            return

        # Compute exact finger poses in mount frame at self.opening
        _, g_qpos = _interpolate_gripper_qpos(self.opening)
        c.data.qpos[c.gripper_qadr] = g_qpos
        mujoco.mj_kinematics(c.model, c.data)
        c.last_opening = self.opening
        mp = c.data.xpos[c.mount_body_id]
        mR = c.data.xmat[c.mount_body_id].reshape(3, 3)
        finger_gids = c.rob_geoms[c.rob_is_finger]
        p_mid = (c.data.geom_xpos[finger_gids] - mp[None, :]) @ mR
        R_mid = np.einsum("ij,fjk->fik", mR.T, c.data.geom_xmat[finger_gids].reshape(-1, 3, 3))

        pos_slice = c.finger_pos_mount[k_lo : k_hi + 1]  # (K, Nf, 3)
        rot_slice = c.finger_rot_mount[k_lo : k_hi + 1]  # (K, Nf, 3, 3)
        dp = np.transpose(pos_slice - p_mid[None, :, :], (1, 0, 2)).copy()  # (Nf, K, 3)
        trace = np.einsum("kfij,fij->kf", rot_slice, R_mid)
        thetas = np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0)).T       # (Nf, K)
        rot_s = thetas * c.finger_rgeom[:, None]
        cushion = 0.0005  # 0.5 mm cushion for 4-bar curvature between 1/32 grid points
        cull_pad = np.max(np.linalg.norm(dp, axis=2) + rot_s, axis=1) + cushion

        self._finger_dp_sweep = dp
        self._finger_rot_sweep = rot_s
        self._finger_grid_cushion = cushion
        pad = self._pair_base_pad.copy()
        pad[c.rob_is_finger] += cull_pad[:, None]
        self._pair_pose_pad = pad
        self._finger_sweep_key = key

    def _apply_scene_poses(self, *, force: bool = True) -> None:
        c = self.compiled
        if not force and c.last_bound_id == id(self):
            if abs(self.opening - c.last_opening) > 1e-3:
                _, g_qpos = _interpolate_gripper_qpos(self.opening)
                c.data.qpos[c.gripper_qadr] = g_qpos
                c.last_opening = self.opening
            return
        tpos, tquat = _table_plane_mocap_pose(
            self.table_normal, self.table_offset, c.table_centre_xy, c.table_yaw,
        )
        c.data.mocap_pos[c.table_mocap] = tpos
        c.data.mocap_quat[c.table_mocap] = tquat
        for i, mocap_id in enumerate(c.obj_mocaps):
            c.data.mocap_pos[mocap_id] = self.obj_positions[i]
            c.data.mocap_quat[mocap_id] = _rot_to_wxyz(self.obj_rotations[i])
        if c.payload_body_id is not None and self.held_fingerprint is not None:
            T_hand_obj = np.asarray(self.held_fingerprint[2], dtype=np.float64)
            # T_mount_obj = T_mount_site @ T_hand_obj
            p_mount = c.site_pos + c.site_rot @ T_hand_obj[:3, 3]
            R_mount = c.site_rot @ T_hand_obj[:3, :3]
            c.model.body_pos[c.payload_body_id] = p_mount
            c.model.body_quat[c.payload_body_id] = _rot_to_wxyz(R_mount)
        _, g_qpos = _interpolate_gripper_qpos(self.opening)
        c.data.qpos[c.gripper_qadr] = g_qpos
        mujoco.mj_kinematics(c.model, c.data)
        c.last_bound_id = id(self)
        c.last_opening = self.opening

    def update_aperture(self, opening: float, aperture_radius_m: float) -> None:
        """Update live perceived gripper opening and directional 4-bar sweep in-place."""
        opening = float(np.clip(opening, 0.0, 1.0))
        aperture_radius_m = max(0.0, float(aperture_radius_m))
        self.opening = opening
        self.aperture_radius_m = aperture_radius_m
        self._refresh_finger_sweep()
        c = self.compiled
        if c.last_bound_id == id(self) and abs(opening - c.last_opening) > 1e-3:
            _, g_qpos = _interpolate_gripper_qpos(opening)
            c.data.qpos[c.gripper_qadr] = g_qpos
            c.last_opening = opening

    def update_pair_force_limits(
        self,
        allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
        pair_force_limits: Mapping[ContactPair, float] | None = None,
    ) -> None:
        """Update only the per-pair force/penetration intent parameter in-place (no mode switch)."""
        default_f = default_contact_force_limit()
        mat = np.zeros((len(self.groups), len(self.names)), dtype=np.float64)
        for gi, group in enumerate(self.groups):
            for oi, obj_name in enumerate(self.names):
                pair = frozenset((group, obj_name))
                if pair_force_limits is not None and pair in pair_force_limits:
                    f_val = float(pair_force_limits[pair])
                    if f_val < 0.0 or not np.isfinite(f_val):
                        raise ValueError(f"contact force limit for {pair} must be finite and nonnegative")
                    mat[gi, oi] = f_val
                elif pair in allowed_contact_pairs:
                    mat[gi, oi] = default_f
        self.pair_force_limits = mat

    def check_scene_poses(self, scene: ViabilityScene, active_objects: tuple) -> None:
        """Verify perceived poses remain inside the admitted posterior ellipsoid."""
        # Table plane check
        t_normal = np.asarray(scene.table.normal, dtype=np.float64)
        t_norm = float(np.linalg.norm(t_normal))
        if not np.isclose(t_norm, 1.0):
            raise SceneSupportError("table plane requires a unit normal")
        delta_table = np.r_[t_normal - self.table_normal, float(scene.table.offset) - self.table_offset]
        if _mahalanobis_exceeded(delta_table, self.table_cov, 2.0 * self._support_chi2_4):
            raise SceneSupportError("table plane left the admitted posterior support")
        for i, obj in enumerate(active_objects):
            dp = np.asarray(obj.pose.pos, dtype=np.float64) - self.obj_positions[i]
            R_cur = np.asarray(obj.pose.rot_matrix(), dtype=np.float64)
            drot = Rotation.from_matrix(R_cur @ self.obj_rotations[i].T).as_rotvec()
            # Subtract passive translation drift allowance radially before Mahalanobis test.
            dp_norm = float(np.linalg.norm(dp))
            drift = self.obj_drifts[i]
            if dp_norm > 0.0 and drift > 0.0:
                dp_eff = dp * max(0.0, dp_norm - drift) / dp_norm
            else:
                dp_eff = dp
            delta = np.r_[dp_eff, drot]
            if _mahalanobis_exceeded(delta, self.obj_covariances[i], 2.0 * self._support_chi2_6):
                raise SceneSupportError(
                    f"pose estimate left the admitted posterior support: object={obj.id} "
                    f"pos_delta={dp_norm:.4f}m rot_delta={float(np.linalg.norm(drot)):.4f}rad"
                )

    def evaluate_postures(
        self,
        q_rows: np.ndarray,
        max_q_width: np.ndarray,
        stiffness_max: np.ndarray,
    ) -> dict:
        """Evaluate exact signed distances, gradients, and kinematic Hessian bounds
        at each unique posture in q_rows.

        Returns cached vectorized geometry records that depend ONLY on chart.q
        (independent of trial_width inside trust-region halving).
        """
        import time

        t0 = time.perf_counter()
        c = self.compiled
        model = c.model
        data = c.data
        self._apply_scene_poses(force=False)

        unique_q, inverse = np.unique(np.asarray(q_rows, dtype=np.float64), axis=0, return_inverse=True)
        n_unique = len(unique_q)
        inv_k = 1.0 / np.asarray(stiffness_max, dtype=np.float64)
        fromto = np.zeros(6, dtype=np.float64)
        payload_gi = self.groups.index("payload") if "payload" in self.groups else -1

        # Per-unique-posture elementwise max joint-box half-width.
        w_arr = np.asarray(max_q_width, dtype=np.float64)
        max_w_per_u = np.zeros((n_unique, 6), dtype=np.float64)
        np.maximum.at(max_w_per_u, inverse, w_arr)

        # Forward kinematics for all unique postures once, to obtain exact posture-specific
        # Taylor bounds q_bound[u, r] and exact Hausdorff displacement bounds disp_from_0[u, r].
        n_rob = len(c.rob_geoms)
        n_obj = len(self.names)
        xr_all = np.empty((n_unique, n_rob, 3), dtype=np.float64)
        xanchor_all = np.empty((n_unique, 6, 3), dtype=np.float64)
        xaxis_all = np.empty((n_unique, 6, 3), dtype=np.float64)
        mount_rot_all = np.empty((n_unique, 3, 3), dtype=np.float64)
        hand_pos_all = np.empty((n_unique, 3), dtype=np.float64) if payload_gi >= 0 else None
        hand_rot_all = np.empty((n_unique, 3, 3), dtype=np.float64) if payload_gi >= 0 else None

        # Evaluate u = 1..U-1 first so data ends at u = 0 ready for the u = 0 distance pass.
        for u_i in (*range(1, n_unique), 0):
            data.qpos[:6] = unique_q[u_i]
            mujoco.mj_kinematics(model, data)
            xr_all[u_i] = data.geom_xpos[c.rob_geoms]
            xanchor_all[u_i] = data.xanchor[:6]
            xaxis_all[u_i] = data.xaxis[:6]
            mount_rot_all[u_i] = data.xmat[c.mount_body_id].reshape(3, 3)
            if payload_gi >= 0:
                hand_pos_all[u_i] = data.site_xpos[c.site_id]
                hand_rot_all[u_i] = data.site_xmat[c.site_id].reshape(3, 3)

        # Exact posture-specific upper bound on (|grad| @ W + 0.5 * W^T H W) per (u, r_loc).
        # Uses exact identity sum_{i,j<k} w_i w_j a_{max(i,j)} = sum_{m<k} a_m * (w_m^2 + 2 w_m sum_{i<m} w_i).
        levers_all = (
            np.linalg.norm(xr_all[:, :, None, :] - xanchor_all[:, None, :, :], axis=3)
            + c.rob_rbounds[None, :, None]
        ) * c.rob_joint_mask[None, :, :]
        lin_b = np.einsum("urj,uj->ur", levers_all, max_w_per_u)
        w_prefix = np.zeros_like(max_w_per_u)
        w_prefix[:, 1:] = np.cumsum(max_w_per_u[:, :-1], axis=1)
        w_quad_weights = max_w_per_u * (max_w_per_u + 2.0 * w_prefix)  # (U, 6)
        w_chain_l1 = max_w_per_u @ c.rob_joint_mask.T
        quad_b = 0.5 * (
            np.einsum("urm,um->ur", levers_all, w_quad_weights)
            + c.rob_rgeom[None, :] * (w_chain_l1 ** 2)
        )
        q_bound = lin_b + quad_b  # (U, Nr)

        # Exact Hausdorff displacement of each robot geom from posture u=0 to posture u.
        dq_from_0 = np.abs(unique_q - unique_q[0:1])
        disp_from_0 = (
            np.linalg.norm(xr_all - xr_all[0:1], axis=2)
            + (dq_from_0 @ c.rob_joint_mask.T) * c.rob_rgeom[None, :]
        )  # (U, Nr)

        hits_per_u: list[list[tuple[int, int, int, float, np.ndarray, np.ndarray]]] = [[] for _ in range(n_unique)]

        # Pass 1 (u = 0, already loaded in data): exact sphere broadphase + triangle-inequality
        # pruning across all u = 0..U-1. Any pair with d_0 - disp_from_0[u] >= d_cut_u[u] is
        # provably outside cutoff at posture u without another mj_geomDistance call.
        followups: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_unique)]
        xr0 = xr_all[0]
        for obj_idx in range(n_obj):
            gids_s = c.obj_geoms[obj_idx]
            if not len(gids_s):
                continue
            d_cut_u = self._pair_pose_pad[None, :, obj_idx] + q_bound  # (U, Nr)
            d_cut_0 = np.max(d_cut_u + disp_from_0, axis=0)            # (Nr,)

            if obj_idx == 0:
                lb_r = xr0 @ self.table_normal + self.table_offset - c.rob_rbounds
                cand_r = np.flatnonzero(lb_r < d_cut_0)
                cand_pairs = [(int(a), 0) for a in cand_r]
            else:
                body_pos = self._obj_body_pos[obj_idx]
                outer_r = float(c.obj_outer_r[obj_idx])
                lb_body = np.linalg.norm(xr0 - body_pos, axis=1) - c.rob_rbounds - outer_r
                close_r = np.flatnonzero(lb_body < d_cut_0)
                if not len(close_r):
                    continue
                xs = self._obj_geom_xpos[obj_idx]
                rbs = c.obj_rbounds[obj_idx]
                dmat = (
                    np.linalg.norm(xr0[close_r, None, :] - xs[None, :, :], axis=2)
                    - c.rob_rbounds[close_r, None]
                    - rbs[None, :]
                )
                ri_loc, si_loc = np.nonzero(dmat < d_cut_0[close_r, None])
                cand_pairs = [(int(close_r[a]), int(b)) for a, b in zip(ri_loc, si_loc)]

            for r_loc, s_loc in cand_pairs:
                g_r = int(c.rob_geoms[r_loc])
                g_s = int(gids_s[s_loc])
                cut0 = float(d_cut_0[r_loc])
                d0 = float(mujoco.mj_geomDistance(model, data, g_r, g_s, cut0, fromto))
                if not np.isfinite(d0):
                    gi = int(c.rob_groups[r_loc])
                    raise RuntimeError(
                        f"mj_geomDistance returned non-finite distance for pair "
                        f"{self.groups[gi]}:{self.names[obj_idx]} (geoms {g_r},{g_s})"
                    )
                if d0 >= cut0 - 1e-12:
                    continue
                if d0 < float(d_cut_u[0, r_loc]) - 1e-12:
                    hits_per_u[0].append((obj_idx, r_loc, s_loc, d0, fromto[:3].copy(), fromto[3:6].copy()))
                if n_unique > 1:
                    need_u = np.flatnonzero(d0 - disp_from_0[1:, r_loc] < d_cut_u[1:, r_loc] - 1e-12)
                    for u_off in need_u:
                        u_i = int(u_off) + 1
                        followups[u_i].append((obj_idx, r_loc, s_loc, float(d_cut_u[u_i, r_loc])))

        # Pass 2 (u = 1..U-1): evaluate ONLY surviving pairs that passed exact u=0 pruning.
        for u_i in range(1, n_unique):
            pairs_u = followups[u_i]
            if not pairs_u:
                continue
            data.qpos[:6] = unique_q[u_i]
            mujoco.mj_kinematics(model, data)
            for obj_idx, r_loc, s_loc, cut_u in pairs_u:
                g_r = int(c.rob_geoms[r_loc])
                g_s = int(c.obj_geoms[obj_idx][s_loc])
                dist = float(mujoco.mj_geomDistance(model, data, g_r, g_s, cut_u, fromto))
                if not np.isfinite(dist):
                    gi = int(c.rob_groups[r_loc])
                    raise RuntimeError(
                        f"mj_geomDistance returned non-finite distance for pair "
                        f"{self.groups[gi]}:{self.names[obj_idx]} (geoms {g_r},{g_s})"
                    )
                if dist < cut_u - 1e-12:
                    hits_per_u[u_i].append((obj_idx, r_loc, s_loc, dist, fromto[:3].copy(), fromto[3:6].copy()))

        # Vectorized gradient, Hessian, pose-margin, directional finger-sweep, and p_allow per u_i.
        records_per_u: list[_BatchRecords] = []
        min_margin_per_u = np.full(n_unique, np.inf, dtype=np.float64)
        worst_pair_per_u: list[str] = [""] * n_unique
        z = self.chance_z
        z2 = z * z
        pair_labels = self._pair_labels

        for u_i in range(n_unique):
            hits = hits_per_u[u_i]
            if not hits:
                records_per_u.append(_EMPTY_BATCH)
                continue
            m_cnt = len(hits)
            obj_idxs = np.fromiter((h[0] for h in hits), dtype=np.int32, count=m_cnt)
            r_locs = np.fromiter((h[1] for h in hits), dtype=np.int32, count=m_cnt)
            s_locs = np.fromiter((h[2] for h in hits), dtype=np.int32, count=m_cnt)
            dists = np.fromiter((h[3] for h in hits), dtype=np.float64, count=m_cnt)
            p_r = np.array([h[4] for h in hits], dtype=np.float64)
            p_s = np.array([h[5] for h in hits], dtype=np.float64)
            gis = c.rob_groups[r_locs]

            diff = p_r - p_s
            diff_norm = np.linalg.norm(diff, axis=1)
            n_vecs = np.empty((m_cnt, 3), dtype=np.float64)
            good = diff_norm > 1e-12
            if np.any(good):
                sign = np.where(dists[good] >= 0.0, 1.0, -1.0)
                n_vecs[good] = (diff[good] / diff_norm[good, None]) * sign[:, None]
            if not np.all(good):
                for idx in np.flatnonzero(~good):
                    oi_d = int(obj_idxs[idx])
                    if oi_d == 0:
                        n_vecs[idx] = self.table_normal
                    else:
                        cdiff = xr_all[u_i, int(r_locs[idx])] - self._obj_geom_xpos[oi_d][int(s_locs[idx])]
                        cn = float(np.linalg.norm(cdiff))
                        n_vecs[idx] = (cdiff / cn) if cn > 1e-12 else np.array([0.0, 0.0, 1.0])

            r_vecs = p_r[:, None, :] - xanchor_all[u_i][None, :, :]
            levers = np.linalg.norm(r_vecs, axis=2)
            mask = c.rob_joint_mask[r_locs]
            grads = np.einsum("mjk,mk->mj", np.cross(xaxis_all[u_i][None, :, :], r_vecs), n_vecs) * mask
            pair_mask = mask[:, :, None] * mask[:, None, :]
            Hs = (levers[:, _MAX_IJ] + c.rob_rgeom[r_locs, None, None]) * pair_mask

            var_s = np.zeros(m_cnt, dtype=np.float64)
            rot_rem_s = np.zeros(m_cnt, dtype=np.float64)
            drift_s = np.zeros(m_cnt, dtype=np.float64)
            t_mask = obj_idxs == 0
            if np.any(t_mask):
                pr_t = p_r[t_mask]
                v_t = np.column_stack((pr_t, np.ones(len(pr_t), dtype=np.float64)))
                var_s[t_mask] = np.maximum(0.0, np.einsum("ni,ij,nj->n", v_t, self.table_cov, v_t))
            o_mask = ~t_mask
            if np.any(o_mask):
                oi_arr = obj_idxs[o_mask] - 1
                n_o = n_vecs[o_mask]
                r_s = p_s[o_mask] - self._obj_pos_arr[oi_arr]
                v_s = np.hstack((n_o, np.cross(r_s, n_o)))
                var_s[o_mask] = np.maximum(0.0, np.einsum("ni,nij,nj->n", v_s, self._obj_cov_arr[oi_arr], v_s))
                rot_rem_s[o_mask] = 0.5 * np.linalg.norm(r_s, axis=1) * z2 * self.obj_ang_vars[oi_arr]
                drift_s[o_mask] = self._obj_drift_arr[oi_arr]

            var_h = np.zeros(m_cnt, dtype=np.float64)
            rot_rem_h = np.zeros(m_cnt, dtype=np.float64)
            if payload_gi >= 0 and self.held_cov is not None:
                p_mask = gis == payload_gi
                if np.any(p_mask):
                    h_rot = hand_rot_all[u_i]
                    n_h = n_vecs[p_mask] @ h_rot
                    r_h = (p_r[p_mask] - hand_pos_all[u_i][None, :]) @ h_rot
                    v_h = np.hstack((n_h, np.cross(r_h, n_h)))
                    var_h[p_mask] = np.maximum(0.0, np.einsum("ni,ij,nj->n", v_h, self.held_cov, v_h))
                    rot_rem_h[p_mask] = 0.5 * np.linalg.norm(r_h, axis=1) * z2 * self.held_ang_var

            ap_pad = np.zeros(m_cnt, dtype=np.float64)
            if self.aperture_radius_m > 1e-9:
                f_slots = c.rob_finger_slot[r_locs]
                f_mask = f_slots >= 0
                if np.any(f_mask):
                    slots = f_slots[f_mask]
                    n_mount = n_vecs[f_mask] @ mount_rot_all[u_i]
                    inward = (
                        -np.einsum("fkc,fc->fk", self._finger_dp_sweep[slots], n_mount)
                        + self._finger_rot_sweep[slots]
                    )
                    ap_pad[f_mask] = np.maximum(0.0, np.max(inward, axis=1)) + self._finger_grid_cushion

            m_poses = z * np.sqrt(var_s + var_h) + rot_rem_s + rot_rem_h + drift_s + ap_pad
            # ONE unified row form: p_allow = F_allow * (g^T K_{q,max}^{-1} g)
            # (identically 0.0 for all unintended pairs where F_allow == 0.0).
            f_allows = self.pair_force_limits[gis, obj_idxs]
            p_allows = f_allows * ((grads * grads) @ inv_k)
            margins = dists - m_poses + p_allows
            labels = [pair_labels[int(gi)][int(oi)] for gi, oi in zip(gis, obj_idxs)]

            min_idx = int(np.argmin(margins))
            min_margin_per_u[u_i] = float(margins[min_idx])
            worst_pair_per_u[u_i] = labels[min_idx]
            records_per_u.append(_BatchRecords(margins, grads, Hs, labels, dists, m_poses, p_allows))

        self._last_query_ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "inverse": inverse,
            "records_per_u": records_per_u,
            "min_margin_per_u": min_margin_per_u,
            "worst_pair_per_u": worst_pair_per_u,
            "query_ms": self._last_query_ms,
        }

    def qp_rows(
        self,
        eval_cache: dict,
        chart: BrakingChart,
        anchor: np.ndarray,
        fixed_error: np.ndarray,
        speed_residual_slope: np.ndarray | None = None,
        one_tick_reach: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, dict | None]:
        """Build linear QP rows A x <= b for x = [u, t] using the ONE unified row form:
            d(q) - m_pose(q) + p_allow(pair) - m_servo(q, u) >= 0.

        Returns (A, b, min_env_margin, worst_witness_info).
        """
        inverse = eval_cache["inverse"]
        records_per_u = eval_cache["records_per_u"]
        fixed = np.asarray(fixed_error, dtype=np.float64)
        ss = None if speed_residual_slope is None else np.asarray(speed_residual_slope, dtype=np.float64)
        reach = None if one_tick_reach is None else np.asarray(one_tick_reach, dtype=np.float64)
        width = np.asarray(chart.width, dtype=np.float64)
        max_du = float(np.max(width))

        a_blocks = []
        b_blocks = []
        min_margin = float("inf")
        worst_res = -float("inf")
        worst_info = None

        for seg_i, u_i in enumerate(inverse):
            batch: _BatchRecords = records_per_u[int(u_i)]
            if not batch:
                continue
            margins = batch.margins
            grads = batch.grads
            Hs = batch.Hs
            scale = chart.q_slope[seg_i]
            radius = chart.q_radius[seg_i]
            max_slope = scale + radius
            disp = max_slope * width
            fix_s = fixed[seg_i]

            abs_g = np.abs(grads)
            normal = grads * scale[None, :]
            h_disp = np.einsum("mij,j->mi", Hs, disp)
            h_fix = np.einsum("mij,j->mi", Hs, fix_s)
            penalty = abs_g * radius[None, :] + (0.5 * h_disp + h_fix) * max_slope[None, :]

            fl = abs_g @ fix_s
            fq = 0.5 * (h_fix @ fix_s)
            deduction = fl + fq

            if ss is not None:
                ss_s = ss[seg_i]
                h_ss = np.einsum("mij,j->mi", Hs, ss_s)
                ss_lin = abs_g @ ss_s
                ss_quad = h_ss @ (fix_s + 0.5 * ss_s * max_du)
                ss_cross = h_ss @ disp
                penalty = penalty + (ss_lin + ss_quad + ss_cross)[:, None]

            if reach is not None:
                h_reach = np.einsum("mij,j->mi", Hs, reach)
                deduction = deduction + (abs_g @ reach) + 0.5 * (h_reach @ reach)

            witness_margins = margins - deduction
            min_idx = int(np.argmin(witness_margins))
            wm_min = float(witness_margins[min_idx])
            if wm_min < min_margin:
                min_margin = wm_min
            w_res = -wm_min
            if w_res > worst_res:
                worst_res = w_res
                worst_info = {
                    "pair": batch.labels[min_idx],
                    "seg": seg_i,
                    "n_seg": len(chart.q),
                    "margin": float(margins[min_idx]),
                    "dist": float(batch.dists[min_idx]),
                    "m_pose": float(batch.m_poses[min_idx]),
                    "p_allow": float(batch.p_allows[min_idx]),
                    "fl": float(fl[min_idx]),
                    "fq": float(fq[min_idx]),
                    "max_pos_err": float(np.max(fix_s)),
                }

            # Prune rows that cannot be violated anywhere in the trust box
            active = margins < ((np.abs(normal) + penalty) @ width) + deduction
            if np.any(active):
                n_act = normal[active]
                p_act = penalty[active]
                a_blocks.append(np.hstack((-n_act, p_act)))
                b_blocks.append(margins[active] - deduction[active] - (n_act @ anchor))

        if not a_blocks:
            return np.zeros((0, 12), dtype=np.float64), np.zeros((0,), dtype=np.float64), min_margin, worst_info
        return np.vstack(a_blocks), np.concatenate(b_blocks), min_margin, worst_info


def bind_perceived_scene_geometry(
    scene: ViabilityScene,
    active_objects: tuple,
    held: tuple | None,
    opening: float,
    aperture_radius_m: float,
    allowed_contact_pairs: AbstractSet[ContactPair] = frozenset(),
    pair_force_limits: Mapping[ContactPair, float] | None = None,
) -> BoundSceneGeometry:
    """Bind perceived scene objects, poses, covariances, and per-pair contact intent."""
    if scene.world_frame != "survey_world_z_up_nominal_table":
        raise SceneSupportError("perceived-scene geometry requires the survey world frame")
    table_normal = np.asarray(scene.table.normal, dtype=np.float64)
    if table_normal.shape != (3,) or not np.isclose(np.linalg.norm(table_normal), 1.0):
        raise SceneSupportError("table requires a unit plane normal")
    table_cov = np.asarray(scene.table.covariance, dtype=np.float64).copy()
    _covariance_features(_table_input_covariance(scene.table), 4)

    names = ["table"]
    slot_kinds = []
    obj_positions = []
    obj_rotations = []
    obj_covariances = []
    obj_drifts = []
    obj_ang_vars = []
    for obj in active_objects:
        names.append(obj.id)
        if obj.type_id == "fixture":
            slot_kinds.append("fixture")
        else:
            cat = getattr(obj, "catalogue_id", None) or obj.type_id
            slot_kinds.append(cat)
        obj_positions.append(np.asarray(obj.pose.pos, dtype=np.float64).copy())
        obj_rotations.append(np.asarray(obj.pose.rot_matrix(), dtype=np.float64).copy())
        cov = np.asarray(obj.pose_covariance, dtype=np.float64).copy()
        _covariance_features(cov, 6)
        obj_covariances.append(cov)
        obj_drifts.append(float(getattr(obj, "translation_drift_m", 0.0)))
        obj_ang_vars.append(max(0.0, float(np.linalg.eigvalsh(cov[3:, 3:])[-1])))

    held_cat = None
    held_fingerprint = None
    held_cov = None
    held_ang_var = 0.0
    if held is not None:
        held_cat, h = held
        h_pose = np.asarray(h.T_hand_object, dtype=np.float64).copy()
        held_cov = np.asarray(h.pose_covariance, dtype=np.float64).copy()
        _covariance_features(held_cov, 6)
        held_ang_var = max(0.0, float(np.linalg.eigvalsh(held_cov[3:, 3:])[-1]))
        held_fingerprint = (held_cat, h.object_id, h_pose, held_cov.copy())

    compiled = _compile_scene_model(tuple(slot_kinds), held_cat)
    dummy_mat = np.zeros((len(compiled.groups), len(names)), dtype=np.float64)
    bound = BoundSceneGeometry(
        compiled=compiled,
        names=tuple(names),
        slot_kinds=tuple(slot_kinds),
        table_normal=table_normal.copy(),
        table_offset=float(scene.table.offset),
        table_cov=table_cov,
        obj_positions=tuple(obj_positions),
        obj_rotations=tuple(obj_rotations),
        obj_covariances=tuple(obj_covariances),
        obj_drifts=tuple(obj_drifts),
        obj_ang_vars=np.asarray(obj_ang_vars, dtype=np.float64),
        held_fingerprint=held_fingerprint,
        held_cov=held_cov,
        held_ang_var=held_ang_var,
        opening=opening,
        aperture_radius_m=aperture_radius_m,
        pair_force_limits=dummy_mat,
    )
    bound.update_pair_force_limits(allowed_contact_pairs, pair_force_limits)
    return bound
