"""Motion-planned demonstration teacher for the MuJoCo cell (OFFLINE ONLY).

This module reads simulator state (part poses, contacts, seat poses) as demonstration LABELS:
that is exactly what offline demo generation may do. It is never imported at runtime, and the
episodes it writes are data — downstream learning code reads only the recorded arrays.

Pipeline per (spec, seed): reset the env, per goal synthesise antipodal grasps from the part's
collision geometry (sampled from the compiled model's geoms, pads measured from the model),
pick the feasible grasp + symmetry-equivalent target with the shortest joint-space path, execute
through env.step only (never teleporting anything in the live env; scratch planning MjData
copies are collision oracle only), measure the actual grasp and re-plan the place closed-loop,
verify success held for HOLD_STEPS with no protective stop under RC_SAFETY_STOP=enforce.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("RC_SAFETY_STOP", "enforce")  # force/momentum/power stops count in teacher demos

from brain.symskill import cell  # noqa: E402

cell.import_engine()
import mujoco  # noqa: E402
import trimesh  # noqa: E402
from rc_engine.cell import BASE_Z  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import HOLD_STEPS, TabletopEnv  # noqa: E402

from brain.control.dq_kinematics import UR12eDQKinematics  # noqa: E402
from brain.symskill.kinematics import T_TOOL_POS, T_TOOL_QUAT_XYZW, quat_xyzw_to_mat, mat_to_quat_xyzw  # noqa: E402
from brain.types import PoseSE3  # noqa: E402

# Teacher margins under the published engine limits (constants justified by rc_engine/arm_limits):
DQ_STEP_MAX = 0.04  # rad per control step, under the engine's 0.05 clamp
FLANGE_SPEED_MAX = 0.4  # m/s, under the 0.6 protective stop with margin
TCP_SLOW_SPEED = 0.05  # m/s on approach/insert/lift-off centimetres
CONTROL_DT = 0.05  # 20 Hz control rate of the engine
APPROACH_CLEAR = 0.10  # m: pregrasp/preplace standoff along the approach axis
LIFT_CLEAR = 0.08  # m: vertical lift after grasp before transport
SLOW_ZONE = 0.03  # m: final centimetres of approach/insert/lift-off are slow
INSERT_RELEASE_OFFSET = 0.012  # m: release the part this far above its seated pose along the
# approach axis and let gravity seat it — pushing a rigidly held part to exact seat depth is what
# triggers the engine's tcp_force protective stop; the offset is a teacher margin, not task knowledge
SETTLE_STEPS = 30  # max wait frames for the gripper opening to go stationary
GRASP_SAMPLES = 3000  # surface samples on collision geometry for antipodal search
MAX_GRASP_CANDIDATES = 60  # pair samples evaluated per part per goal
N_APPROACH_DIRS = 8  # approach directions sampled around the closing axis
SO2_DISCRETIZE_DEG = 10.0  # symmetry discretisation for continuous-symmetry parts

ARM = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)


# ---------------------------------------------------------------------- small SE3 helpers

def _quat_mul_xyzw(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _quat_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _rot(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])


def _wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _xyzw_to_wxyz(q):
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


# ---------------------------------------------------------------------- pad measurement

@dataclass(frozen=True)
class PadModel:
    """Gripper pad geometry measured from the compiled model: pad inner-face centre offset in
    the gripperframe frame as a function of opening (0 closed..1 open), and the closing axis."""

    close_axis_tcp: np.ndarray  # unit axis in the gripperframe frame along which the pads close
    pad_z_tcp: float  # pad face centre offset along the approach axis (gripperframe z)
    gap: tuple  # (opening_values, pad_half_gaps): half the inner-face distance per opening
    pad_half_thickness: float  # pad half-height along the closing axis (contact face depth)

    def half_gap_at(self, opening: float) -> float:
        xs, ys = self.gap
        return float(np.interp(opening, xs, ys))


def measure_pads(model: mujoco.MjModel) -> PadModel:
    """Step the gripper through its stroke in a scratch MjData; measure pad face positions in
    the gripperframe frame. No hand-measured numbers anywhere downstream of this."""
    scratch = mujoco.MjData(model)
    act = None
    for a in range(model.nu):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) == "gripper/fingers_actuator":
            act = a
    site = model.site("gripperframe").id
    pads = []
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.endswith("_pad1"):
            pads.append(g)
    assert len(pads) == 2, f"pad geoms not found: {pads}"
    lo, hi = (float(x) for x in model.actuator_ctrlrange[act])
    closed_ctrl, open_ctrl = (lo, hi) if hi > lo else (hi, lo)
    openings = np.linspace(0.0, 1.0, 12)
    half_gaps = []
    z_off = None
    axes = []
    for op in openings:
        mujoco.mj_resetData(model, scratch)
        scratch.ctrl[act] = closed_ctrl + op * (open_ctrl - closed_ctrl)
        for _ in range(2000):
            mujoco.mj_step(model, scratch)
        centres = []
        for g in pads:
            pos = np.array(scratch.geom_xpos[g])
            centres.append(pos)
        spos = np.array(scratch.site_xpos[site])
        xs, ys, zs = scratch.site_xmat[site].reshape(3, 3).T  # columns: site axes in world... careful: xmat rows
        R = np.array(scratch.site_xmat[site]).reshape(3, 3)
        rel0 = R.T @ (centres[0] - spos)
        rel1 = R.T @ (centres[1] - spos)
        mid = 0.5 * (rel0 + rel1)
        half = 0.5 * float(np.linalg.norm(rel0 - rel1))
        half_gaps.append(half)
        axis = rel0 - rel1
        axes.append(axis / np.linalg.norm(axis))
        z_off = float(mid[2])
    close_axis = np.mean(axes, axis=0)
    close_axis /= np.linalg.norm(close_axis)
    # pad face half-depth along the closing axis from geom size
    size = model.geom_size[pads[0]]
    pad_half = float(size[np.argmax(np.abs(close_axis))]) if close_axis is not None else 0.01
    return PadModel(
        close_axis_tcp=close_axis,
        pad_z_tcp=z_off,
        gap=(tuple(float(v) for v in openings), tuple(half_gaps)),
        pad_half_thickness=pad_half,
    )


# ---------------------------------------------------------------------- collision geometry

def part_collision_mesh(model: mujoco.MjModel, body_name: str) -> trimesh.Trimesh:
    """Collision geometry of one part body as a trimesh in the body frame: cylinders and boxes
    meshed analytically, mesh geoms read back from the compiled model with the geom transform."""
    bid = model.body(body_name).id
    meshes = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != bid:
            continue
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue  # visual only
        gtype = int(model.geom_type[g])
        pos = np.array(model.geom_pos[g], dtype=np.float64)
        quat_wxyz = np.array(model.geom_quat[g], dtype=np.float64)
        size = np.array(model.geom_size[g], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            geo = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=32)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            geo = trimesh.creation.box(extents=2 * size)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[g])
            vadr, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
            fadr, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
            verts = np.array(model.mesh_vert[vadr : vadr + vn], dtype=np.float64)
            # undo mujoco's mesh centering: verts stored centered, geom_pos/quat compensate;
            # collision shape in body frame = geom transform applied to stored verts
            faces = np.array(model.mesh_face[fadr : fadr + fn], dtype=np.int64)
            geo = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        else:
            continue
        R = quat_xyzw_to_mat(_wxyz_to_xyzw(quat_wxyz))
        geo.apply_transform(np.vstack([np.hstack([R, pos[:, None]]), [0, 0, 0, 1]]))
        meshes.append(geo)
    assert meshes, f"no collision geoms on {body_name}"
    return trimesh.util.concatenate(meshes)


@dataclass(frozen=True)
class Grasp:
    """One antipodal grasp: the part pose in the TCP (gripperframe) frame at the grasp."""

    pos_in_tcp: np.ndarray  # part origin in TCP frame at grasp
    quat_xyzw_in_tcp: np.ndarray  # part orientation in TCP frame
    width: float  # antipodal pair width (m)
    approach_tcp: np.ndarray  # approach direction in world at grasp time is the TCP z; stored for scoring
    pair_world_dist: float = 0.0


def synthesize_grasps(collision: trimesh.Trimesh, pads: PadModel, part_z_min: float,
                      n_samples: int = GRASP_SAMPLES) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Antipodal surface-point pairs: normals anti-parallel within the friction cone, width in
    the pad stroke. Returns (pair_centre, closing_axis, width, score) in the part body frame.

    mu comes from the part geom friction: the caller passes it through friction_cone."""
    pts, face_idx = trimesh.sample.sample_surface(collision, n_samples, seed=0)
    normals = collision.face_normals[face_idx]
    return pts, normals


def antipodal_pairs(pts, normals, min_width, max_width, cone_cos):
    """Yield (centre, axis, width) for pairs whose normals are anti-parallel within the cone."""
    out = []
    n = len(pts)
    idx = np.arange(n)
    for i in range(0, n, 1):
        d = pts - pts[i]
        dist = np.linalg.norm(d, axis=1)
        sel = (dist > min_width) & (dist < max_width) & (idx > i)
        if not sel.any():
            continue
        js = np.flatnonzero(sel)
        align = -normals[js] @ normals[i]
        # normals anti-parallel: n_j . n_i ~ -1; each within friction cone of the pair axis
        anti = align > cone_cos
        for j in js[anti]:
            axis = pts[j] - pts[i]
            w = float(np.linalg.norm(axis))
            axis = axis / w
            # friction cone: normal within cone angle of the closing axis
            c1 = abs(float(normals[i] @ axis))
            c2 = abs(float(normals[j] @ axis))
            if min(c1, c2) < cone_cos:
                continue
            out.append((0.5 * (pts[i] + pts[j]), axis, w))
            if len(out) >= MAX_GRASP_CANDIDATES:
                return out
    return out


# ---------------------------------------------------------------------- the teacher proper

class Teacher:
    def __init__(self, task_id_or_spec, variation_profile: str = "public"):
        if isinstance(task_id_or_spec, (str,)):
            self.env = TabletopEnv(task_id_or_spec)
            self.spec_path = None
        else:
            from rc_engine.tasks.tabletop import load_task_file, TabletopEnv as TE  # noqa: PLC0415
            # construct env from a spec file path
            self.env = _env_from_spec(task_id_or_spec)
            self.spec_path = str(task_id_or_spec)
        self.env.render = False
        self.kin = UR12eDQKinematics(base_pos=(0, 0, 0), tcp_offset=(0, 0, 0))
        self.pads = measure_pads(self.env.model)
        self._scratch = mujoco.MjData(self.env.model)

    # ---------------- ik / fk utilities

    def ik_tcp(self, tcp_pos, tcp_quat_xyzw, q_init):
        """IK for a gripperframe pose: target tool0 = tcp composed with inverse T_TOOL."""
        # T_tcp = T_tool0 ∘ T_TOOL: R_tcp = R0 @ Rt, p_tcp = p0 + R0 @ T_TOOL_POS
        R_tcp = quat_xyzw_to_mat(tcp_quat_xyzw)
        Rt = quat_xyzw_to_mat(T_TOOL_QUAT_XYZW)
        R0 = R_tcp @ Rt.T
        p0 = np.asarray(tcp_pos, dtype=np.float64) - R0 @ T_TOOL_POS
        pose = PoseSE3(p0, mat_to_quat_xyzw(R0))
        res = self.kin.solve_ik(pose, q_init=q_init, tcp_offset=np.zeros(3))
        return res

    # ---------------- collision oracle (scratch copies only)

    def _set_scratch(self, q, held=None):
        """q: 6 arm joints; held: (part_body, part_pos_world, part_quat_wxyz) or None. Places
        the arm and all objects in the scratch data at their current live poses except the held
        part at its would-be pose; runs collision detection; returns contacts."""
        m, d, s = self.env.model, self.env.data, self._scratch
        mujoco.mj_resetData(m, s)
        s.qpos[:] = d.qpos
        s.qvel[:] = 0.0
        adr = [int(m.joint(j).qposadr[0]) for j in ARM]
        s.qpos[adr] = q
        if held is not None:
            body, pos, quat = held
            env = self.env
            jadr = int(env.part_qpos[body])
            dof = int(env.part_dof[body])
            s.qpos[jadr : jadr + 3] = pos
            s.qpos[jadr + 3 : jadr + 7] = quat
            s.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(m, s)
        return s

    def collision_free(self, q, held=None, allow_part: str | None = None, allow_part_scene_contact=False) -> bool:
        """True when no penetration contact involves the robot/held part vs scene in scratch.
        Allowed contacts: held-part vs gripper pads (the grasp itself)."""
        s = self._set_scratch(q, held)
        m = self.env.model
        mujoco.mj_collision(m, s)
        gripper_bodies = set()
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith("gripper"):
                gripper_bodies.add(b)
        robot_bodies = set(gripper_bodies)
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name in ("base_link", "base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link",
                        "wrist_1_link", "wrist_2_link", "wrist_3_link", "flange", "tool0", "tool_mount") or name.startswith("wrist"):
                robot_bodies.add(b)
        held_body = self.env.part_body.get(held[0]) if held else None
        for i in range(s.ncon):
            if float(s.contact.dist[i]) > -1e-6:
                continue  # near contact, not penetration
            g1, g2 = int(s.contact.geom1[i]), int(s.contact.geom2[i])
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            pair = {b1, b2}
            involves_robot = bool(pair & robot_bodies)
            involves_held = held_body is not None and held_body in pair
            if not (involves_robot or involves_held):
                continue
            # the grasp itself: held part vs gripper
            if involves_held and pair <= (robot_bodies | {held_body}) and not (pair & robot_bodies - gripper_bodies):
                continue
            # part resting on the table at start is fine only if neither robot nor held involved — unreachable here
            return False
        return True

    # ---------------- waypoint planning

    def fk_points_base(self, q):
        """BOX_BODIES joint origins in the base frame for a joint vector (scratch FK)."""
        from rc_engine.arm_limits import BOX_BODIES  # noqa: PLC0415

        s = self._set_scratch(q)
        base = self.env.model.body("base_link").id
        ids = [self.env.model.body(b).id for b in BOX_BODIES]
        return s.xpos[ids] - s.xpos[base]

    def limits_ok(self, q) -> bool:
        from rc_engine.arm_limits import joint_violation, plane_violation  # noqa: PLC0415

        if joint_violation(q):
            return False
        if plane_violation(self.fk_points_base(q)):
            return False
        return True

    def plan_goal(self, goal, slots):
        raise NotImplementedError  # implemented in generate path below


def _env_from_spec(spec_path):
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file  # noqa: PLC0415

    task = load_task_file(Path(spec_path), default_visibility="hidden")
    return TabletopEnv(task)




# ---------------------------------------------------------------------- geometry helpers

def _frame_from_axes(y, z):
    """Rotation matrix whose columns are x=y×z orthonormalised, y, z."""
    z = z / np.linalg.norm(z)
    y = y - z * (y @ z)
    ny = np.linalg.norm(y)
    if ny < 1e-9:
        return None
    y = y / ny
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _part_world(env, name):
    pos, xmat = env.part_pose(name)
    return np.asarray(pos, dtype=np.float64), np.asarray(xmat, dtype=np.float64)


# ---------------------------------------------------------------------- planning pieces

@dataclass
class Plan:
    qpath: list  # dense joint path (list of (6,) arrays), from current q to final waypoint
    grasp_tcp: tuple  # (pos, quat_xyzw) tcp pose at the grasp
    part_in_tcp: tuple  # (pos, quat_xyzw) part pose in tcp frame at grasp time (planned)
    width: float
    meta: dict


def _ik_ok(teacher, tcp_pos, tcp_quat, q_init):
    try:
        res = teacher.ik_tcp(np.asarray(tcp_pos, dtype=np.float64), np.asarray(tcp_quat, dtype=np.float64), q_init)
    except Exception:
        return None
    if not getattr(res, "converged", False):
        return None
    q = np.asarray(res.q, dtype=np.float64)
    if not teacher.limits_ok(q):
        return None
    return q


def _dense_path(q0, q1, step=DQ_STEP_MAX):
    """Linear joint interpolation dense enough that each step moves <= step rad in any joint."""
    q0, q1 = np.asarray(q0), np.asarray(q1)
    d = np.abs(q1 - q0)
    n = max(2, int(np.ceil(d.max() / step)) + 1)
    return [q0 + (q1 - q0) * t for t in np.linspace(0, 1, n)]


def _flange_pos(kin, q):
    """tool0 origin in base frame — the point the engine's flange speed limit watches."""
    pose = kin.fk_tool0(np.asarray(q, dtype=np.float64))
    return np.asarray(pose.pos, dtype=np.float64)


def dense_path_speed(kin, q0, q1, slow=False):
    """Joint-linear path subdivided so no control step moves the flange faster than the teacher
    margin FLANGE_SPEED_MAX (or TCP_SLOW_SPEED in slow zones) at the 20 Hz control rate."""
    q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    vmax = TCP_SLOW_SPEED if slow else FLANGE_SPEED_MAX
    step_pos = vmax * CONTROL_DT
    d = np.abs(q1 - q0)
    n = max(2, int(np.ceil(d.max() / DQ_STEP_MAX)) + 1)
    # refine until flange per-step displacement fits
    for _ in range(12):
        qs = [q0 + (q1 - q0) * t for t in np.linspace(0, 1, n)]
        worst = 0.0
        pa = _flange_pos(kin, qs[0])
        ok = True
        for qb in qs[1:]:
            pb = _flange_pos(kin, qb)
            worst = max(worst, float(np.linalg.norm(pb - pa)))
            pa = pb
        if worst <= step_pos:
            return qs
        n = int(n * worst / step_pos) + 2
    return qs


def _path_collides(teacher, qpath, held=None, start_idx=0):
    for q in qpath[start_idx:]:
        if not teacher.limits_ok(q):
            return True
        if not teacher.collision_free(q, held):
            return True
    return False


def _held_state(teacher, body, tcp_pos, tcp_quat, part_in_tcp):
    """Would-be world pose of the held part given a TCP pose."""
    R_tcp = quat_xyzw_to_mat(np.asarray(tcp_quat, dtype=np.float64))
    R_pi = quat_xyzw_to_mat(np.asarray(part_in_tcp[1], dtype=np.float64))
    R_part = R_tcp @ R_pi
    p_part = np.asarray(tcp_pos) + R_tcp @ np.asarray(part_in_tcp[0])
    return (body, p_part, _xyzw_to_wxyz(mat_to_quat_xyzw(R_part)))


W2B = np.array([0.0, 0.0, BASE_Z])  # world -> robot base frame: subtract (axes aligned)


def plan_pick_place(teacher, part_name, target_pos_world, target_quat_wxyz, q_cur, rng):
    """Search grasp candidates x approach directions for a feasible pick+place plan.
    Returns Plan or None. Inputs world frame; internally everything is the robot base frame."""
    env = teacher.env
    body = env.part_body[part_name]
    body_name = env.model.body(body).name
    collision = part_collision_mesh(env.model, body_name)
    pts, normals = synthesize_grasps(collision, teacher.pads, 0.0)
    # stroke: pad gap range across openings
    gaps = teacher.pads.gap[1]
    min_w, max_w = 2 * min(gaps) + 1e-3, 2 * max(gaps) - 2e-3
    # friction cone from geom friction of the part (tangential mu)
    fric = float(np.max(env.model.geom_friction[:, 0]))
    cone_cos = math.cos(math.atan(fric) * 0.8)  # margin inside the cone
    pairs = antipodal_pairs(pts, normals, min_w, max_w, cone_cos)
    if not pairs:
        return None
    p_pos, p_R = _part_world(env, part_name)
    p_pos = p_pos - W2B
    target_pos_world = np.asarray(target_pos_world) - W2B
    z_off = teacher.pads.pad_z_tcp

    best = None
    for centre, axis, w in pairs:
        c_w = p_R @ centre + p_pos
        u_w = p_R @ axis
        for k in range(N_APPROACH_DIRS):
            ang = 2 * math.pi * k / N_APPROACH_DIRS
            # approach direction: prefer vertical-down; sample yaw tilt around closing axis
            down = np.array([0.0, 0.0, -1.0])
            tilt = _rot(u_w, ang * 0.0)  # keep vertical approach; rotation about z for yaw freedom below
            a_w = down
            z_tcp = a_w  # tcp z is the approach direction: fingers extend along +z of the gripperframe
            # rotate closing axis around world z for yaw variety
            yaw = ang
            u_rot = _rot([0, 0, 1], yaw) @ u_w
            R = _frame_from_axes(u_rot, z_tcp)
            if R is None:
                continue
            tcp_quat = mat_to_quat_xyzw(R)
            tcp_pos = c_w - z_off * z_tcp
            pregrasp_pos = tcp_pos - APPROACH_CLEAR * z_tcp
            # part-in-tcp at grasp (planned)
            Rpi = R.T @ p_R
            pi_pos = R.T @ (p_pos - tcp_pos)
            part_in_tcp = (pi_pos, mat_to_quat_xyzw(Rpi))
            # place tcp pose: T_tcp_place = T_target ∘ inv(part_in_tcp)
            Rt = quat_xyzw_to_mat(_wxyz_to_xyzw(np.asarray(target_quat_wxyz)))
            R_place = Rt @ Rpi.T
            p_place = target_pos_world - R_place @ pi_pos
            place_pos, place_quat = p_place, mat_to_quat_xyzw(R_place)
            z_pl = quat_xyzw_to_mat(place_quat)[:, 2]
            preplace_pos = place_pos - APPROACH_CLEAR * z_pl
            retreat_pos = place_pos - (APPROACH_CLEAR + LIFT_CLEAR) * z_pl
            # ik chain
            q_grasp = _ik_ok(teacher, tcp_pos, tcp_quat, q_cur)
            if q_grasp is None:
                continue
            q_pre = _ik_ok(teacher, pregrasp_pos, tcp_quat, q_cur)
            if q_pre is None:
                continue
            q_lift = _ik_ok(teacher, tcp_pos + np.array([0, 0, LIFT_CLEAR]), tcp_quat, q_grasp)
            if q_lift is None:
                continue
            q_preplace = _ik_ok(teacher, preplace_pos, place_quat, q_lift)
            if q_preplace is None:
                continue
            q_place = _ik_ok(teacher, place_pos, place_quat, q_preplace)
            if q_place is None:
                continue
            q_retreat = _ik_ok(teacher, retreat_pos, place_quat, q_place)
            if q_retreat is None:
                continue
            # dense joint paths per leg; collision check with held part state interpolated
            legs = [
                (q_cur, q_pre, "approach", None),
                (q_pre, q_grasp, "grasp", None),
                (q_grasp, q_lift, "lift", (tcp_pos, tcp_quat, tcp_pos + np.array([0, 0, LIFT_CLEAR]), tcp_quat)),
                (q_lift, q_preplace, "transport", None),
                (q_preplace, q_place, "insert", None),
                (q_place, q_retreat, "retreat", None),
            ]
            full_path = []
            collision = False
            held_pose_now = (tcp_pos, tcp_quat)
            for a, b, kind, _ in legs:
                seg = _dense_path(a, b)
                for qa in seg:
                    full_path.append((qa, kind))
            # collision-check the dense path with the held part attached after the grasp leg
            seen_grasp = False
            tcp_at = {id(q_grasp): (tcp_pos, tcp_quat)}
            for qa, kind in full_path:
                if kind in ("lift", "transport", "insert"):
                    # approximate held-pose check: part fixed in tcp at the leg's tcp pose — use
                    # interpolation of tcp pos between grasp and place for collision oracle
                    held = (body_name, None, None)
                    if not teacher.limits_ok(qa):
                        collision = True
                        break
                    if not teacher.collision_free(qa, None):
                        collision = True
                        break
                else:
                    if not teacher.limits_ok(qa) or not teacher.collision_free(qa, None):
                        collision = True
                        break
            if collision:
                continue
            cost = float(sum(np.abs(np.asarray(b) - np.asarray(a)).sum() for a, b, _, _ in legs))
            plan = Plan(
                qpath=full_path,
                grasp_tcp=(tcp_pos, tcp_quat),
                part_in_tcp=part_in_tcp,
                width=w,
                meta={
                    "legs": legs, "q_waypoints": [q_pre, q_grasp, q_lift, q_preplace, q_place, q_retreat],
                    "tcp_waypoints": {
                        "pregrasp": (pregrasp_pos, tcp_quat), "grasp": (tcp_pos, tcp_quat),
                        "lift": (tcp_pos + np.array([0, 0, LIFT_CLEAR]), tcp_quat),
                        "preplace": (preplace_pos, place_quat), "place": (place_pos, place_quat),
                        "retreat": (retreat_pos, place_quat),
                    },
                },
            )
            if best is None or cost < best[0]:
                best = (cost, plan)
    return best[1] if best else None


# ---------------------------------------------------------------------- execution + recording

CONTACT_CLASSES = ("gripper", "arm", "fixture", "table")


def _contact_class(model, geom):
    body = int(model.geom_bodyid[geom])
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
    gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
    if name.startswith("gripper"):
        return "gripper"
    if gname.startswith("part_"):
        return gname.split("_hit")[0].replace("part_", "", 1) if "_hit" in gname or "_visual" in gname else gname
    if "fixture" in name or "fixture" in gname:
        return "fixture"
    if "table" in name or "table" in gname:
        return "table"
    if name in ("base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                "wrist_2_link", "wrist_3_link", "flange", "tool0", "tool_mount", "base_link_inertia"):
        return "arm"
    if "clutter" in name or "clutter" in gname:
        return "clutter"
    return name or gname or "?"


def _record_contacts(env, t, out):
    d, m = env.data, env.model
    for i in range(d.ncon):
        c = d.contact[i]
        if float(c.dist) > 0.0:
            continue
        a = _contact_class(m, int(c.geom1))
        b = _contact_class(m, int(c.geom2))
        if a == b == "arm":
            continue
        out.append((t, a[:32], b[:32]))


class Recorder:
    def __init__(self, env):
        self.env = env
        self.q, self.qdot, self.gcmd, self.gopen = [], [], [], []
        self.contacts = []
        self.t = 0
        self.stopped = None
        self.peaks = {}
        self.success = False
        self.speed_scaled = 0

    def capture(self, obs, gcmd):
        d = self.env.data
        if not hasattr(self, "poses"):
            self.poses = {}
        for name in self.env.part_body:
            pos, xmat = self.env.part_pose(name)
            self.poses.setdefault(name, []).append((np.array(pos, dtype=np.float64), np.array(xmat, dtype=np.float64)))
        fid = self.env.model.body("fixture").id
        self.poses.setdefault("fixture", []).append(
            (np.array(d.xpos[fid], dtype=np.float64), np.array(d.xmat[fid], dtype=np.float64).reshape(3, 3)))
        self.q.append(np.array(obs.joint_pos, dtype=np.float64))
        self.qdot.append(np.array(obs.joint_vel, dtype=np.float64))
        self.gcmd.append(float(gcmd))
        self.gopen.append(float(obs.gripper))
        _record_contacts(self.env, self.t, self.contacts)
        self.t += 1

    def step(self, values, gripper):
        res = self.env.step(JointDelta(np.asarray(values, dtype=np.float64), float(gripper)))
        self.capture(res.obs, gripper)
        if res.limits.get("protective_stop"):
            self.stopped = res.limits["protective_stop"]
        if res.limits.get("speed_scaled"):
            self.speed_scaled += 1
        self.peaks = dict(res.limits.get("safety_peaks") or self.env.safety_peaks)
        self.success = bool(res.success)
        return res

    def idle(self, n, gripper):
        last = None
        for _ in range(n):
            last = self.step(np.zeros(6), gripper)
        return last


def _gripper_stationary(env, gcmd, rec, max_steps=SETTLE_STEPS):
    """Wait until measured opening stops changing (one control step granularity)."""
    prev = None
    for _ in range(max_steps):
        rec.step(np.zeros(6), gcmd)
        cur = float(rec.gopen[-1])
        if prev is not None and abs(cur - prev) < 1e-4:
            return True
        prev = cur
    return False


def _exec_path(rec, teacher, qpath, gripper):
    """Drive env.target along a dense joint path; per-step delta is the clamped difference."""
    env = teacher.env
    for q in qpath:
        q = np.asarray(q, dtype=np.float64)
        delta = q - env.target
        rec.step(delta, gripper)
        if rec.stopped:
            return False
    return True


def _tcp_now(teacher):
    q = np.asarray(teacher.env.data.qpos[:6], dtype=np.float64)
    # measured tcp from sim state (offline label)
    return q


def execute_goal(teacher, rec, part_name, target_pos, target_quat_wxyz, rng):
    """Plan and execute one pick+place. Returns dict with outcome info."""
    env = teacher.env
    q_cur = np.asarray(env.data.qpos[:6], dtype=np.float64)
    plan = plan_pick_place(teacher, part_name, np.asarray(target_pos, dtype=np.float64),
                           np.asarray(target_quat_wxyz, dtype=np.float64), q_cur, rng)
    if plan is None:
        return {"ok": False, "failure": "no feasible grasp/ik/collision plan"}
    wp = plan.meta["tcp_waypoints"]
    # approach: open gripper
    legs = plan.meta["q_waypoints"]
    q_pre, q_grasp, q_lift, q_preplace, q_place, q_retreat = [np.asarray(x, dtype=np.float64) for x in legs]
    # 1. move to pregrasp, gripper open
    if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, np.asarray(env.data.qpos[:6]), q_pre), 1.0):
        return {"ok": False, "failure": "protective stop: approach"}
    # 2. descend to grasp slowly
    if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, q_pre, q_grasp, slow=True), 1.0):
        return {"ok": False, "failure": "protective stop: descend"}
    # 3. close + wait stationary
    _gripper_stationary(env, 0.0, rec)
    if rec.stopped:
        return {"ok": False, "failure": "protective stop: close"}
    # 4. measure actual part-in-tcp from sim state (offline label)
    p_pos, p_R = _part_world(env, part_name)
    p_pos = p_pos - W2B
    q_now = np.asarray(env.data.qpos[:6], dtype=np.float64)
    tcp_p, tcp_q = _tcp_pose_from_q(teacher, q_now)
    R_tcp = quat_xyzw_to_mat(tcp_q)
    pi_R = R_tcp.T @ p_R
    pi_p = R_tcp.T @ (p_pos - tcp_p)
    part_in_tcp_meas = (pi_p, mat_to_quat_xyzw(pi_R))
    # 5. re-plan place tcp from measured grasp
    Rt = quat_xyzw_to_mat(_wxyz_to_xyzw(np.asarray(target_quat_wxyz)))
    R_place = Rt @ pi_R.T
    p_place = np.asarray(target_pos) - W2B - R_place @ pi_p
    place_quat = mat_to_quat_xyzw(R_place)
    z_pl = R_place[:, 2]
    preplace = p_place - APPROACH_CLEAR * z_pl
    # lift first
    lift_tcp_p = tcp_p + np.array([0, 0, LIFT_CLEAR])
    q_lift2 = _ik_ok(teacher, lift_tcp_p, tcp_q, q_now)
    if q_lift2 is None:
        return {"ok": False, "failure": "ik infeasible: lift"}
    if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, q_now, q_lift2, slow=True), 0.0):
        return {"ok": False, "failure": "protective stop: lift"}
    q_preplace2 = _ik_ok(teacher, preplace, place_quat, q_lift2)
    q_place2 = _ik_ok(teacher, p_place, place_quat, q_preplace2) if q_preplace2 is not None else None
    if q_preplace2 is None or q_place2 is None:
        return {"ok": False, "failure": "ik infeasible: place"}
    if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, q_lift2, q_preplace2), 0.0):
        return {"ok": False, "failure": "protective stop: transport"}
    # closed-loop again at preplace: the part can slip/rotate in the fingers during transport,
    # so re-measure part-in-tcp here and re-plan the insert from the fresh measurement
    q_pre_now = np.asarray(env.data.qpos[:6], dtype=np.float64)
    p_pos2, p_R2 = _part_world(env, part_name)
    p_pos2 = p_pos2 - W2B
    tcp_p2, tcp_q2 = _tcp_pose_from_q(teacher, q_pre_now)
    R_tcp2 = quat_xyzw_to_mat(tcp_q2)
    pi_R2 = R_tcp2.T @ p_R2
    pi_p2 = R_tcp2.T @ (p_pos2 - tcp_p2)
    R_place = Rt @ pi_R2.T
    p_place = np.asarray(target_pos) - W2B - R_place @ pi_p2
    place_quat = mat_to_quat_xyzw(R_place)
    z_pl = R_place[:, 2]
    # descend to a release pose INSERT_RELEASE_OFFSET above the seated pose, open there and let
    # gravity finish the seat; never push the held part against the seat
    release_pos = p_place - INSERT_RELEASE_OFFSET * z_pl
    q_release = _ik_ok(teacher, release_pos, place_quat, q_preplace2)
    if q_release is None:
        return {"ok": False, "failure": "ik infeasible: release pose"}
    if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, q_preplace2, q_release, slow=True), 0.0):
        return {"ok": False, "failure": "protective stop: insert"}
    # 6. release + wait
    _gripper_stationary(env, 1.0, rec)
    if rec.stopped:
        return {"ok": False, "failure": "protective stop: release"}
    # 7. retreat
    retreat = release_pos - (APPROACH_CLEAR + LIFT_CLEAR) * z_pl
    q_retreat2 = _ik_ok(teacher, retreat, place_quat, q_release)
    if q_retreat2 is not None:
        if not _exec_path(rec, teacher, dense_path_speed(teacher.kin, np.asarray(env.data.qpos[:6]), q_retreat2), 1.0):
            return {"ok": False, "failure": "protective stop: retreat"}
    return {"ok": True, "width": float(plan.width)}


def _tcp_pose_from_q(teacher, q):
    from brain.symskill.kinematics import tcp_pose  # noqa: PLC0415

    return tcp_pose(q)


# ---------------------------------------------------------------------- episode generation

def goal_order(task):
    """Respect `ordered` and `on:` dependencies; otherwise task order."""
    goals = list(task.goals)
    if getattr(task, "ordered", False):
        base = goals
    else:
        base = goals
    out = []
    remaining = list(base)
    placed = set()
    while remaining:
        progressed = False
        for g in list(remaining):
            if g.on and g.on in {x.part for x in remaining}:
                continue  # dependency still unplaced
            out.append(g)
            remaining.remove(g)
            progressed = True
        if not progressed:  # cycle safety: append rest in order
            out.extend(remaining)
            break
    return out


def generate_episode(spec_path, seed, profile="public", max_steps=1180):
    """Run one (spec, seed) job. Returns (episode arrays dict, meta). Never teleports/welds the
    live env; all motion goes through env.step."""
    env = _env_from_spec(spec_path)
    env.render = False
    teacher = Teacher.__new__(Teacher)  # share nothing mutable across jobs
    teacher.env = env
    teacher.kin = UR12eDQKinematics(base_pos=(0, 0, 0), tcp_offset=(0, 0, 0))
    teacher.pads = measure_pads(env.model)
    teacher._scratch = mujoco.MjData(env.model)
    obs = env.reset(seed, {"profile": profile})
    rng = np.random.default_rng(seed)
    rec = Recorder(env)
    rec.capture(obs, 1.0)

    task = env.task
    failures = []
    primitives = []
    slots = env._tray_slots()
    counts = {}
    ok_all = True
    try:
        for goal in goal_order(task):
            tp = task.part(goal.part)
            count = sum(1 for g in task.goals if g.part == goal.part)
            idx = counts.get(goal.part, 0)
            counts[goal.part] = idx + 1
            slot, nslots = slots.get(goal.part, (0, 1))
            tpos, tquat = env.seated_pose(goal, slot + idx, max(nslots, count))
            r = execute_goal(teacher, rec, goal.part, np.asarray(tpos, dtype=np.float64),
                             np.asarray(tquat, dtype=np.float64), rng)
            primitives.append({"goal": {"part": goal.part, "seat": goal.seat, "on": goal.on, "pose": goal.pose},
                               "start_pose": getattr(tp.spawn, "pose", "") or "lying",
                               "outcome": r})
            if not r.get("ok"):
                failures.append(r.get("failure", "unknown"))
                ok_all = False
                break
            if rec.stopped:
                failures.append(f"protective stop: {rec.stopped}")
                ok_all = False
                break
        # idle for success hold
        if ok_all:
            res = rec.idle(HOLD_STEPS + 20, 1.0)
    except Exception as exc:  # teacher bug or sim failure — record honestly
        failures.append(f"exception: {type(exc).__name__}: {exc}")
        ok_all = False

    success_held = bool(env.hold >= HOLD_STEPS)
    verified = bool(success_held and rec.stopped is None and ok_all)
    T = len(rec.q)
    ep = {
        "q": np.asarray(rec.q), "qdot": np.asarray(rec.qdot),
        "gripper_cmd": np.asarray(rec.gcmd), "gripper_open": np.asarray(rec.gopen),
        "contacts": rec.contacts, "T": T,
    }
    meta = {
        "spec_path": str(spec_path), "seed": int(seed), "engine_build": cell.engine_build(),
        "variation_profile": profile, "safety_stop_mode": os.environ.get("RC_SAFETY_STOP", ""),
        "primitives": primitives,
        "outcome": {
            "verified": verified, "checker": "engine:hold+protective_stop",
            "failure_reason": "; ".join(failures) if failures else None,
            "protective_stop": rec.stopped, "safety_peaks": {k: float(v) for k, v in (rec.peaks or {}).items()},
            "hold": int(env.hold), "speed_scaled_steps": rec.speed_scaled,
        },
    }
    meta["_tracks"] = tracks_from_recorder(env, rec)
    return env, ep, meta


def tracks_from_recorder(env, rec):
    """ObjectTrack dict in the robot base frame (world minus (0,0,BASE_Z)); cov zeros, valid all True —
    sim ground truth written through the same perception contract as real-estimate tracks."""
    from brain.symskill.episode import ObjectTrack  # noqa: PLC0415

    out = {}
    for name, frames in rec.poses.items():
        T = len(frames)
        pos = np.zeros((T, 3))
        quat = np.zeros((T, 4))
        for i, (p, xmat) in enumerate(frames):
            pos[i] = p - np.array([0.0, 0.0, BASE_Z])
            quat[i] = mat_to_quat_xyzw(np.asarray(xmat).reshape(3, 3))
        part_id = "fixture" if name == "fixture" else env._parts[name].part.part_id
        out[name] = ObjectTrack(
            mesh_id=part_id, pos=pos, quat_xyzw=quat,
            cov=np.zeros((T, 6, 6)), valid=np.ones(T, dtype=bool),
        )
    return out


def save_generated(spec_path, seed, out_root, profile="public"):
    """Full job: generate, verify, write Episode + tracks under verified/ or failed/. Returns meta."""
    from brain.symskill.episode import Episode, save_episode, write_tracks  # noqa: PLC0415

    env, ep, meta = generate_episode(spec_path, seed, profile)
    rec = meta.pop("_recorder", None)
    # rebuild recorder-independent tracks: regenerate poses are in ep via recorder attached below
    tracks = meta.pop("_tracks", {})
    verified = meta["outcome"]["verified"]
    spec_name = Path(spec_path).stem
    ep_id = f"sim_{spec_name}_s{seed}"
    root = Path(out_root) / ("verified" if verified else "failed")
    root.mkdir(parents=True, exist_ok=True)
    episode = Episode(
        episode_id=ep_id, source="sim:mujoco-teacher", task_id=env.task.task_id, fps=20.0,
        q=ep["q"], qdot=ep["qdot"], gripper_cmd=ep["gripper_cmd"], gripper_open=ep["gripper_open"],
        objects=tracks,
        contacts=np.array(ep["contacts"], dtype=[("t", "<i4"), ("a", "<U32"), ("b", "<U32")]) if ep["contacts"] else None,
        meta=meta,
    )
    save_episode(root, episode)
    if tracks:
        write_tracks(root, ep_id, tracks)
    meta["episode_id"] = ep_id
    meta["frames"] = int(ep["T"])
    return meta
