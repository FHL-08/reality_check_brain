"""Motion-planned demonstration teacher for the MuJoCo cell (OFFLINE ONLY).

GROUND-TRUTH USE, stated exactly. This module reads simulator state as demonstration labels and
for nothing else: part and fixture poses (`env.part_pose`, mocap), seat targets
(`env.seated_pose`), the compiled collision geometry, contact lists in a scratch MjData copy used
as a collision oracle, and the engine's own success/protective-stop verdict. It is never
imported at runtime; downstream learning reads only the recorded arrays and the
perception-contract tracks file.

Physics: every motion goes through `env.step(JointDelta)` under RC_SAFETY_STOP=enforce. Nothing
is teleported, welded or kinematically attached in the live env; a part moves only because the
pads squeeze it. A protective stop or a missed engine success makes the episode a failure, which
is kept (under failed/) as data about the generator.

Per goal: synthesise antipodal pad grasps on the part's collision surface (sampled from the
compiled colliders, union-boundary only), seat targets modulo the part's measured mesh symmetry,
choose the feasible grasp x target with the cheapest joint path (analytic IK + scratch collision
checks with a clearance margin), execute closed-loop (re-measure the part in the hand after
lift-off and re-plan the release), release above the seat by the smallest collision-free offset
and let gravity seat the part. A goal whose part ends up elsewhere is re-planned from the new
state (at most MAX_ATTEMPTS per goal).
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

os.environ["RC_SAFETY_STOP"] = "enforce"  # teacher demos must survive the protective stops

from brain.symskill import cell  # noqa: E402

cell.import_engine()
import mujoco  # noqa: E402
import trimesh  # noqa: E402
from rc_engine.arm_limits import BOX_BODIES, J1_RANGE, J3_RANGE, SAFETY_PLANES, STOP_SPEED  # noqa: E402
from rc_engine.cell import BASE_Z  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file  # noqa: E402

from brain.symskill import ur_ik  # noqa: E402
from brain.symskill.kinematics import mat_to_quat_xyzw  # noqa: E402
from brain.symskill.symmetry import analyze_mesh  # noqa: E402

# ---------------------------------------------------------------- teacher constants
# Physical margins under the robot's published limits (rc_engine/arm_limits.py, UR12e joint
# speeds); the teacher has no control period: it plans timed trajectories (Trajectory) that the sim
# interface (sim_interface.EngineAdapter) samples at its own rate and per-step limit.
JOINT_SPEED_FRACTION = 2.0 / 3.0  # of the UR12e joint speed limits
FLANGE_SPEED_TRANSIT = 0.25  # m/s, under the 0.6 m/s flange stop
TCP_SPEED_SLOW = 0.03  # m/s on the final centimetres of approach, descent and release
ACCEL_TIME = 0.4  # s to ramp speed up/down (keeps power and momentum peaks low)
SETTLE_TIME = 2.0  # s at most waiting for the arm or the gripper to come to rest
GRIP_DWELL = 0.15  # s holding the gripper command after its opening stopped changing
GRIP_STILL_RATE = 0.01  # 1/s: opening (0..1) changing slower than this has stopped
EPISODE_SETTLE = 0.5  # s after a goal before judging its seat
SUCCESS_WAIT = 2.0  # s at most waiting for the engine's success hold at the end
PLANE_MARGIN = 0.01  # m inside the safety planes
CLEAR_TRANSIT = 0.006  # m clearance robot/held part vs scene while moving freely
CLEAR_NEAR = 0.0015  # m clearance on approach/descent segments next to the target
CLEAR_GRASP = 0.0004  # m pad/gripper clearance to the table and scene at the grasp itself
PEN_TOL = 0.0005  # m penetration counted as a collision where touching is expected
PRESHAPE_GAP = 0.012  # m extra pad opening each side before closing on a part
APPROACH_BACKOFF = 0.07  # m pregrasp standoff along the approach axis
LIFT = 0.05  # m vertical lift-off after closing
PREPLACE_HEIGHTS = (0.07, 0.12, 0.18)  # m above the release pose, lowest feasible wins
# m above the seated pose; the smallest collision-free one wins (a part gripped far from its
# seated end is released higher, still engaged in the seat it drops into)
RELEASE_OFFSETS = (0.003, 0.008, 0.014, 0.022, 0.032, 0.045, 0.06, 0.075, 0.09)
EDGE_RES = 0.02  # rad between collision checks along a joint-space edge
ENDPOINT_RADIUS = 0.12  # rad around a transit endpoint where CLEAR_NEAR applies
RRT_STEP = 0.2  # rad, RRT-Connect extension length
RRT_BOX = 1.2  # rad sampling margin around the start/goal box
RRT_ITERS = 1500
SHORTCUT_ITERS = 80
MAX_PLANS = 6  # ranked grasp+place plans kept per goal (first with a transit is executed)
CART_STEP = 0.002  # m per Cartesian interpolation sample
SURFACE_SAMPLES = 2500
APPROACH_TILTS_DEG = (0.0, 30.0, 60.0, 90.0)
APPROACH_AZIMUTHS = 8
CLOSING_ANGLES = 12
SLAB_STEP = 0.008  # m between pad positions along the part
# contact patch centre this far from the pad tip (m): thin parts (washers) can only be pinched at
# the very tip of the pads, thick ones deeper
PAD_CONTACT_FROM_TIP = (0.001, 0.0025, 0.005, 0.009, 0.015, 0.025, 0.04)
FRICTION_CONE_DEG = 35.0  # pad friction 0.7 -> atan(0.7) = 35 deg
MAX_PLAN_CANDIDATES = 600  # ranked grasp candidates examined per goal
SO2_STEP_DEG = 30.0
MAX_ATTEMPTS = 3
CONTACT_FORCE_STOP = 25.0  # N: stop a descent when the held part pushes on the scene

W2B = np.array([0.0, 0.0, BASE_Z])  # world = base + W2B
TABLE_Z = -BASE_Z  # table top in the robot base frame


# ---------------------------------------------------------------- small SE3 helpers

def _wxyz_to_mat(q) -> np.ndarray:
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def _mat_to_wxyz(R) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def _rot(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _T(R, p) -> np.ndarray:
    return ur_ik.pose(np.asarray(p, dtype=np.float64), np.asarray(R, dtype=np.float64))


def _slerp_R(R0, R1, s):
    """Rotation interpolation by quaternion slerp (stable at any angle, including pi)."""
    q0, q1 = _mat_to_wxyz(R0), _mat_to_wxyz(R1)
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return _wxyz_to_mat(q / np.linalg.norm(q))


# ---------------------------------------------------------------- gripper measurement

@dataclass(frozen=True)
class GripperGeometry:
    """Pad geometry of the 2F-140 measured from the compiled model, in the TCP (gripperframe)
    frame: approach = +z, closing axis = +-y. Pads sweep along +z while closing (linkage)."""

    openings: np.ndarray  # measured opening (0 closed .. 1 open), increasing
    inner: np.ndarray  # pad inner-face |y| per opening
    z_lo: np.ndarray  # pad extent along the approach per opening
    z_hi: np.ndarray
    half_width: float  # pad half extent along TCP x
    qpos: np.ndarray  # (n_openings, n_gripper_qpos) steady-state linkage configuration
    qadr: np.ndarray  # gripper joint qpos addresses

    def opening_for_gap(self, half_gap: float) -> float:
        return float(np.interp(half_gap, self.inner, self.openings))

    def at(self, opening: float):
        o = float(np.clip(opening, self.openings[0], self.openings[-1]))
        return (float(np.interp(o, self.openings, self.z_lo)), float(np.interp(o, self.openings, self.z_hi)))

    def linkage(self, opening: float) -> np.ndarray:
        o = float(np.clip(opening, self.openings[0], self.openings[-1]))
        return np.array([np.interp(o, self.openings, self.qpos[:, k]) for k in range(self.qpos.shape[1])])


def measure_gripper(env: TabletopEnv) -> GripperGeometry:
    m = env.model
    s = mujoco.MjData(m)
    site = m.site("gripperframe").id
    pads = [m.geom("gripper/right_pad1").id, m.geom("gripper/left_pad1").id]
    qadr = np.array([int(m.jnt_qposadr[j]) for j in range(m.njnt)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("gripper/")])
    rows = []
    for cmd in np.linspace(0.0, 1.0, 21):
        mujoco.mj_resetData(m, s)
        s.qpos[:6] = env.target
        s.ctrl[:6] = env.target
        s.ctrl[env.grip_act] = env.grip_closed_ctrl + cmd * (env.grip_open_ctrl - env.grip_closed_ctrl)
        for _ in range(1500):
            mujoco.mj_step(m, s)
        R, p = s.site_xmat[site].reshape(3, 3), s.site_xpos[site]
        ys, zl, zh = [], [], []
        for g in pads:
            Rg, c, h = s.geom_xmat[g].reshape(3, 3), s.geom_xpos[g], m.geom_size[g]
            corners = np.array([c + Rg @ (np.array(sg) * h) for sg in
                                [(a, b, d) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]])
            loc = (corners - p) @ R
            ys.append(np.abs(loc[:, 1]).min())
            zl.append(loc[:, 2].min())
            zh.append(loc[:, 2].max())
        meas = (s.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q)
        rows.append((float(meas), float(np.mean(ys)), float(np.min(zl)), float(np.max(zh)), s.qpos[qadr].copy()))
    rows.sort(key=lambda r: r[0])
    half_w = float(m.geom_size[pads[0]][0])
    return GripperGeometry(
        openings=np.array([r[0] for r in rows]), inner=np.array([r[1] for r in rows]),
        z_lo=np.array([r[2] for r in rows]), z_hi=np.array([r[3] for r in rows]),
        half_width=half_w, qpos=np.array([r[4] for r in rows]), qadr=qadr)


# ---------------------------------------------------------------- collision surface of a part

def _geom_mesh(m, g) -> trimesh.Trimesh | None:
    gtype = int(m.geom_type[g])
    size = np.array(m.geom_size[g], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        geo = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=48)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        geo = trimesh.creation.box(extents=2 * size)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        verts = np.array(m.mesh_vert[va:va + vn], dtype=np.float64)
        geo = trimesh.convex.convex_hull(verts)  # MuJoCo collides with the convex hull of a mesh
    else:
        return None
    geo.apply_transform(_T(_wxyz_to_mat(m.geom_quat[g]), m.geom_pos[g]))
    return geo


def _inside(geo: trimesh.Trimesh, pts: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Strictly-inside test for a convex collider mesh (halfspace intersection)."""
    n = geo.face_normals
    d = np.einsum("ij,ij->i", n, geo.triangles[:, 0])
    return np.all(pts @ n.T - d < -tol, axis=1)


@dataclass(frozen=True)
class PartSurface:
    points: np.ndarray  # (N,3) outer collision surface samples, body frame
    normals: np.ndarray  # (N,3) outward normals
    com: np.ndarray  # body-frame centre of mass


def part_surface(m, body_id: int) -> PartSurface:
    geos = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != body_id or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        geo = _geom_mesh(m, g)
        if geo is not None:
            geos.append(geo)
    areas = np.array([geo.area for geo in geos])
    pts_all, nrm_all = [], []
    for k, geo in enumerate(geos):
        n = max(50, int(SURFACE_SAMPLES * areas[k] / areas.sum()))
        pts, fi = trimesh.sample.sample_surface(geo, n, seed=k)
        nrm = geo.face_normals[fi]
        keep = np.ones(len(pts), dtype=bool)
        for j, other in enumerate(geos):
            if j != k:
                keep &= ~_inside(other, pts)
        pts_all.append(pts[keep])
        nrm_all.append(nrm[keep])
    return PartSurface(np.concatenate(pts_all), np.concatenate(nrm_all), np.array(m.body_ipos[body_id], dtype=np.float64))


# ---------------------------------------------------------------- planning scene (scratch copy)

class PlanScene:
    """Collision oracle on a scratch MjData of a margin-inflated model copy. Reads the live state
    (offline label) on `sync`; never writes the live env."""

    def __init__(self, env: TabletopEnv, grip: GripperGeometry):
        self.env = env
        self.grip = grip
        self.m = copy.copy(env.model)
        m = self.m
        self.robot = np.asarray(env._robot_geom, dtype=bool)
        self.part_of = np.full(m.ngeom, -1, dtype=np.int64)
        self.part_names = list(env.part_body)
        for g, name in env._geom_part.items():
            self.part_of[g] = self.part_names.index(name)
        m.geom_margin[:] = 0.0
        m.geom_margin[self.robot] = CLEAR_TRANSIT
        m.geom_margin[self.part_of >= 0] = CLEAR_TRANSIT
        self.d = mujoco.MjData(m)
        self.arm_adr = np.array([int(m.joint(j).qposadr[0]) for j in
                                 ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")])
        self.box_ids = np.array([m.body(b).id for b in BOX_BODIES])
        self.base_id = m.body("base_link").id
        self.sync()

    def sync(self):
        live = self.env.data
        self.qpos0 = np.array(live.qpos)
        self.d.mocap_pos[:] = live.mocap_pos
        self.d.mocap_quat[:] = live.mocap_quat

    def _set(self, q, opening, held=None):
        d = self.d
        d.qpos[:] = self.qpos0  # the synced world; only arm, gripper and held part differ
        d.qpos[self.arm_adr] = q
        d.qpos[self.grip.qadr] = self.grip.linkage(opening)
        if held is not None:
            name, T_world = held
            adr = self.env.part_qpos[name]
            d.qpos[adr:adr + 3] = T_world[:3, 3] + W2B
            d.qpos[adr + 3:adr + 7] = _mat_to_wxyz(T_world[:3, :3])
        mujoco.mj_kinematics(self.m, d)

    def limits_ok(self, q) -> bool:
        if not (J1_RANGE[0] <= q[0] <= J1_RANGE[1] and J3_RANGE[0] <= q[2] <= J3_RANGE[1]):
            return False
        if np.any(np.abs(q) > 2 * math.pi):
            return False
        return True

    def free(self, q, opening, held=None, clearance=CLEAR_TRANSIT, held_touch_ok=False,
             ignore_part: str | None = None, held_clearance: float | None = None) -> bool:
        """True when the arm at q with the gripper at `opening` (and the held part, given as
        (name, T_base)) keeps `clearance` from the scene and every joint origin stays inside the
        safety planes. held_touch_ok: the held part may touch the scene (it is still resting)."""
        if not self.limits_ok(q):
            return False
        self._set(q, opening, held)
        d, m = self.d, self.m
        pts = d.xpos[self.box_ids] - d.xpos[self.base_id]
        for _name, (axis, bound, sign) in SAFETY_PLANES.items():
            if np.min(sign * (pts[:, axis] - bound)) < PLANE_MARGIN:
                return False
        mujoco.mj_collision(m, d)
        ok = True
        n = int(d.ncon)
        if n:
            geoms = np.asarray(d.contact.geom[:n])
            dist = np.asarray(d.contact.dist[:n])
            hp = self.part_names.index(held[0]) if held is not None else -2
            ip = self.part_names.index(ignore_part) if ignore_part is not None else -2
            for (g1, g2), dd in zip(geoms, dist):
                r1, r2 = self.robot[g1], self.robot[g2]
                p1, p2 = self.part_of[g1], self.part_of[g2]
                if r1 and r2:
                    continue
                if ip >= 0 and (p1 == ip or p2 == ip):
                    continue
                if (r1 and p2 == hp) or (r2 and p1 == hp):
                    continue  # the grasp itself
                involves_held = hp >= 0 and (p1 == hp or p2 == hp)
                if not (r1 or r2 or involves_held):
                    continue
                if involves_held and not (r1 or r2):
                    if held_touch_ok:
                        continue
                    if held_clearance is not None:
                        if dd < held_clearance:
                            ok = False
                            break
                        continue
                if dd < clearance:
                    ok = False
                    break
        return ok


# ---------------------------------------------------------------- grasp candidates

@dataclass(frozen=True)
class Grasp:
    T_tcp_part: np.ndarray  # part body pose in the TCP frame
    width: float  # m between pad faces at contact
    preshape: float  # commanded opening before closing
    contact_opening: float
    score: float
    approach_tilt: float  # rad from vertical


def grasp_candidates(surface: PartSurface, T_base_part: np.ndarray, grip: GripperGeometry) -> list[Grasp]:
    R_p, p_p = T_base_part[:3, :3], T_base_part[:3, 3]
    P = surface.points @ R_p.T + p_p
    Nw = surface.normals @ R_p.T
    com = R_p @ surface.com + p_p
    cone = math.cos(math.radians(FRICTION_CONE_DEG))
    max_half = float(grip.inner.max()) - 0.004
    hw = grip.half_width - 0.002
    out = []
    down = np.array([0.0, 0.0, -1.0])
    approaches = [(down, 0.0)]
    for tilt in APPROACH_TILTS_DEG[1:]:
        for k in range(APPROACH_AZIMUTHS):
            az = 2 * math.pi * k / APPROACH_AZIMUTHS
            a = np.array([math.sin(math.radians(tilt)) * math.cos(az), math.sin(math.radians(tilt)) * math.sin(az),
                          -math.cos(math.radians(tilt))])
            approaches.append((a, math.radians(tilt)))
    for a, tilt in approaches:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(a, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        for k in range(CLOSING_ANGLES):
            ang = math.pi * k / CLOSING_ANGLES
            y = math.cos(ang) * e1 + math.sin(ang) * e2
            x = np.cross(y, a)
            R = np.column_stack([x, y, a])
            u, v, w = P @ x, P @ y, P @ a
            ny = Nw @ y
            lo, hi = u.min() + hw, u.max() - hw
            xs = [0.5 * (u.min() + u.max())] if hi <= lo else list(np.arange(lo, hi + 1e-9, SLAB_STEP))
            for x0 in xs:
                sl = np.abs(u - x0) <= hw
                if sl.sum() < 20:
                    continue
                vs = v[sl]
                vmax, vmin = vs.max(), vs.min()
                width = vmax - vmin
                if width / 2 > max_half or width < 0.004:
                    continue
                # contact patches: samples within 1.5 mm of each pad face that face that pad
                # (flat faces meeting the rim carry no pad force and are left out)
                top = sl & (v > vmax - 0.0015) & (ny > 0.2)
                bot = sl & (v < vmin + 0.0015) & (ny < -0.2)
                if top.sum() < 3 or bot.sum() < 3:
                    continue
                if np.mean(ny[top]) < cone or np.mean(-ny[bot]) < cone:
                    continue
                o_c = grip.opening_for_gap(width / 2)
                o_pre = grip.opening_for_gap(min(width / 2 + PRESHAPE_GAP, float(grip.inner.max())))
                zl, zh = grip.at(o_c)
                d_contact = float(np.concatenate([w[top], w[bot]]).mean())
                yc = 0.5 * (vmax + vmin)
                for from_tip in PAD_CONTACT_FROM_TIP:
                    if from_tip > zh - zl:
                        continue
                    t = d_contact - (zh - from_tip)
                    p_tcp = x0 * x + yc * y + t * a
                    T_tcp = _T(R, p_tcp)
                    T_tcp_part = np.linalg.inv(T_tcp) @ T_base_part
                    torque_arm = float(np.linalg.norm(np.cross(y, com - (x0 * x + yc * y + d_contact * a))))
                    score = tilt + 8.0 * torque_arm + 3.0 * abs(from_tip - 0.02)
                    out.append(Grasp(T_tcp_part, float(width), o_pre, o_c, score, tilt))
    # interleave approach-tilt classes (each sorted by score) so a capped search still sees side
    # and tilted grasps when top-down ones cannot reach the seat
    buckets: dict[float, list[Grasp]] = {}
    for g in out:
        buckets.setdefault(round(g.approach_tilt, 3), []).append(g)
    for b in buckets.values():
        b.sort(key=lambda g: g.score)
    merged = []
    for i in range(max((len(b) for b in buckets.values()), default=0)):
        for key in sorted(buckets):
            if i < len(buckets[key]):
                merged.append(buckets[key][i])
    return merged


def stable_rest_rotations(points: np.ndarray, com: np.ndarray) -> list[np.ndarray]:
    """Rotations (body -> base) resting the part on each convex-hull face plane that holds the
    projection of its centre of mass (a statically stable rest on a flat table), one per
    distinct face normal, largest supporting area first."""
    hull = trimesh.convex.convex_hull(points)
    groups: dict[tuple, list[int]] = {}
    for i, n in enumerate(hull.face_normals):
        groups.setdefault(tuple(np.round(n, 2)), []).append(i)
    rests = []
    for key, faces in groups.items():
        n = hull.face_normals[faces[0]]
        tri = hull.triangles[faces]
        c = com - n * float((com - tri[0, 0]) @ n)  # COM projected onto the face plane
        inside = False
        for a, b, d in tri:
            v0, v1, v2 = d - a, b - a, c - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-14:
                continue
            v = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
            if v >= -1e-9 and w >= -1e-9 and v + w <= 1 + 1e-9:
                inside = True
                break
        if not inside:
            continue
        # rotation taking the outward face normal n to -z (face down on the table)
        z = -np.asarray(n)
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(ref, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.vstack([x, y, z])  # rows: body vectors mapped to base x, y, z
        rests.append((float(hull.area_faces[faces].sum()), R))
    rests.sort(key=lambda r: -r[0])
    return [R for _, R in rests]


# ---------------------------------------------------------------- symmetric seat targets

def symmetry_rotations(mesh_id: str) -> list[np.ndarray]:
    """Body-frame rotations mapping the part onto itself (measured mesh symmetry)."""
    sym = analyze_mesh(cell.contact_mesh_path(mesh_id))
    axis = sym.axis / np.linalg.norm(sym.axis)
    n = int(round(360.0 / SO2_STEP_DEG)) if sym.order is None else int(sym.order)
    base = [_rot(axis, 2 * math.pi * k / n) for k in range(max(n, 1))]
    if sym.flip:
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(axis, ref)
        F = _rot(perp, math.pi)
        base += [B @ F for B in base]
    return base


# ---------------------------------------------------------------- trajectories

def _flange(q):
    return ur_ik.fk_tool0(q)[:3, 3]


def time_parameterize(path: list[np.ndarray], v_lin: float):
    """A timed trajectory along a dense joint path: trapezoidal speed profile (ACCEL_TIME ramps)
    under the joint speed limits (JOINT_SPEED_FRACTION of the UR12e's) and the Cartesian speed
    v_lin of both flange and TCP. Times in seconds; no sampling rate."""
    from brain.control.dq_kinematics import UR12E_Q_DOT_MAX  # noqa: PLC0415

    from brain.symskill.sim_interface import Trajectory  # noqa: PLC0415

    Q = np.asarray(path, dtype=np.float64)
    if len(Q) < 2:
        return Trajectory(np.array([0.0, 1e-3]), np.vstack([Q[-1], Q[-1]]))
    joint = np.max(np.abs(np.diff(Q, axis=0)) / (JOINT_SPEED_FRACTION * UR12E_Q_DOT_MAX), axis=1)
    cart = np.array([max(np.linalg.norm(_flange(Q[i + 1]) - _flange(Q[i])),
                         np.linalg.norm(ur_ik.fk_tcp(Q[i + 1])[:3, 3] - ur_ik.fk_tcp(Q[i])[:3, 3]))
                     for i in range(len(Q) - 1)]) / v_lin
    cruise = np.maximum(joint, cart)  # seconds per interval at full speed
    c = np.concatenate([[0.0], np.cumsum(cruise)])
    C = float(c[-1])
    if C <= 1e-9:
        return Trajectory(np.array([0.0, 1e-3]), np.vstack([Q[-1], Q[-1]]))
    # trapezoid in path-time: ramps of length r at both ends (shortened for short paths)
    r = min(ACCEL_TIME, C)
    T = C + r

    def t_of(cc):  # time at which cruise-progress cc is reached
        if cc <= r / 2:
            return math.sqrt(2 * r * cc)
        if cc >= C - r / 2:
            return T - math.sqrt(max(2 * r * (C - cc), 0.0))
        return cc + r / 2

    return Trajectory(np.array([t_of(x) for x in c]), Q)


@dataclass
class Leg:
    kind: str  # teacher phase label (evaluation-only metadata)
    path: list  # dense joint path
    gripper: float  # gripper command while moving
    v_lin: float
    held: str | None = None


class PlanFailure(Exception):
    pass


class Planner:
    def __init__(self, scene: PlanScene):
        self.scene = scene

    # ---- IK helpers
    def ik(self, T_tcp, q_ref) -> list[np.ndarray]:
        sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp), q_ref)
        return [q for q in sols if self.scene.limits_ok(q)]

    def cartesian(self, q0, T1, opening, held_part=None, T_tcp_part=None, clearance=CLEAR_NEAR,
                  held_touch_ok=False, ignore_part=None, held_clearance=None):
        """Straight TCP line from FK(q0) to T1 by IK continuation; None if infeasible."""
        T0 = ur_ik.fk_tcp(q0)
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        dR = T0[:3, :3].T @ T1[:3, :3]
        ang = math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(dR) - 1.0))))
        n = max(2, int(math.ceil(max(dist / CART_STEP, ang / math.radians(1.0)))) + 1)
        path = [np.asarray(q0, dtype=np.float64)]
        for i in range(1, n):
            s = i / (n - 1)
            T = _T(_slerp_R(T0[:3, :3], T1[:3, :3], s), (1 - s) * T0[:3, 3] + s * T1[:3, 3])
            sols = self.ik(T, path[-1])
            if not sols or np.abs(sols[0] - path[-1]).max() > 0.15:
                return None
            q = sols[0]
            held = (held_part, T @ T_tcp_part) if held_part is not None else None
            if (i % 3 == 0 or i == n - 1) and not self.scene.free(q, opening, held, clearance, held_touch_ok,
                                                                 ignore_part, held_clearance):
                return None
            path.append(q)
        return path

    def _free_q(self, q, opening, held_part, T_tcp_part, clearance) -> bool:
        held = (held_part, ur_ik.fk_tcp(q) @ T_tcp_part) if held_part is not None else None
        return self.scene.free(q, opening, held, clearance)

    def edge_free(self, q0, q1, opening, held_part=None, T_tcp_part=None, near=()) -> bool:
        """Every EDGE_RES sample of the joint segment keeps CLEAR_TRANSIT, or CLEAR_NEAR within
        ENDPOINT_RADIUS of a transit endpoint in `near` (pregrasp/preplace poses sit close to
        the table or seat by construction)."""
        n = max(2, int(math.ceil(np.abs(q1 - q0).max() / EDGE_RES)) + 1)
        for s in np.linspace(0.0, 1.0, n)[1:]:
            q = q0 + (q1 - q0) * s
            close = any(np.abs(q - e).max() < ENDPOINT_RADIUS for e in near)
            if not self._free_q(q, opening, held_part, T_tcp_part, CLEAR_NEAR if close else CLEAR_TRANSIT):
                return False
        return True

    def transit(self, q0, q1, opening, held_part=None, T_tcp_part=None, rng=None):
        """Collision-free joint path q0 -> q1 by RRT-Connect (a straight connection is tried
        first, as RRT-Connect's greedy connect does), shortened by random shortcutting.

        The start may sit in contact with a part the gripper just left (clearance is relaxed
        for the first edge only by checking from q0 exclusive); everything else keeps
        CLEAR_TRANSIT."""
        q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
        rng = rng or np.random.default_rng(0)
        free_edge = lambda a, b: self.edge_free(a, b, opening, held_part, T_tcp_part, (q0, q1))  # noqa: E731
        if free_edge(q0, q1):
            return [q0, q1]
        lo = np.minimum(q0, q1) - RRT_BOX
        hi = np.maximum(q0, q1) + RRT_BOX
        lo[0], hi[0] = max(lo[0], J1_RANGE[0]), min(hi[0], J1_RANGE[1])
        lo[2], hi[2] = max(lo[2], J3_RANGE[0]), min(hi[2], J3_RANGE[1])
        trees = [([q0], [-1]), ([q1], [-1])]

        def extend(tree, target):
            nodes, parents = tree
            k = int(np.argmin([np.abs(n - target).max() for n in nodes]))
            d = target - nodes[k]
            step = np.abs(d).max()
            q_new = target if step <= RRT_STEP else nodes[k] + d * (RRT_STEP / step)
            if not free_edge(nodes[k], q_new):
                return None
            nodes.append(q_new)
            parents.append(k)
            return len(nodes) - 1

        def trace(tree, i):
            nodes, parents = tree
            out = []
            while i >= 0:
                out.append(nodes[i])
                i = parents[i]
            return out

        for it in range(RRT_ITERS):
            a, b = trees[it % 2], trees[(it + 1) % 2]
            q_rand = rng.uniform(lo, hi)
            i_new = extend(a, q_rand)
            if i_new is None:
                continue
            target = a[0][i_new]
            while True:  # greedy connect of the other tree
                j = extend(b, target)
                if j is None:
                    break
                if np.abs(b[0][j] - target).max() < 1e-9:
                    pa, pb = trace(a, i_new), trace(b, j)
                    path = pa[::-1] + pb[1:] if it % 2 == 0 else pb[::-1] + pa[1:]
                    return self._shortcut(path, free_edge, rng)
        return None

    @staticmethod
    def _shortcut(path, free_edge, rng):
        path = list(path)
        for _ in range(SHORTCUT_ITERS):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i < 2:
                continue
            if free_edge(path[i], path[j]):
                path = path[: i + 1] + path[j:]
        return path


# ---------------------------------------------------------------- the teacher

@dataclass
class GoalPlan:
    grasp: Grasp
    target_T: np.ndarray  # part target pose (base frame) chosen modulo symmetry
    release_offset: float
    q_pregrasp: np.ndarray
    approach: list
    cost: float


def _part_T(env, name) -> np.ndarray:
    pos, R = env.part_pose(name)
    return _T(R, np.asarray(pos) - W2B)


def _arm_q(env) -> np.ndarray:
    return np.array(env.data.qpos[:6], dtype=np.float64)


class Teacher:
    def __init__(self, env: TabletopEnv, sim=None):
        self.env = env
        self.sim = sim  # sim_interface adapter executing the teacher's timed trajectories
        self.grip = measure_gripper(env)
        self.scene = PlanScene(env, self.grip)
        self.planner = Planner(self.scene)
        self._surf: dict[str, PartSurface] = {}
        self._sym: dict[str, list] = {}

    def surface(self, name) -> PartSurface:
        if name not in self._surf:
            self._surf[name] = part_surface(self.env.model, self.env.part_body[name])
        return self._surf[name]

    def sym(self, name) -> list:
        mid = self.env._parts[name].part.part_id
        if mid not in self._sym:
            self._sym[mid] = symmetry_rotations(mid)
        return self._sym[mid]

    # ---- seat targets
    def targets(self, goal, slot, nslots, R_held=None) -> list[np.ndarray]:
        """Seat targets modulo the part's mesh symmetry. Tray containment is pose-free, so a
        tray goal (without a required pose) also accepts either end first and the part in the
        orientation it is held in (R_held: no reorientation), resting just above the floor."""
        pos, quat = self.env.seated_pose(goal, slot, nslots)
        T = _T(_wxyz_to_mat(quat), np.asarray(pos) - W2B)
        seat = self.env.seats.get(goal.seat) if goal.seat else None
        pose_free = seat is not None and seat.kind == "tray" and goal.pose != "standing"
        out = []
        if pose_free and R_held is not None:
            pts = self.surface(goal.part).points
            for k in range(4):
                R = _rot([0, 0, 1], k * math.pi / 2) @ R_held
                z = seat.floor_z - BASE_Z - float((pts @ R.T)[:, 2].min()) + 0.002
                out.append(_T(R, np.array([T[0, 3], T[1, 3], z])))
        for yaw in ([0.0, math.pi] if pose_free else [0.0]):
            Ry = _rot([0, 0, 1], yaw)
            for S in self.sym(goal.part):
                out.append(_T(Ry @ T[:3, :3] @ S, T[:3, 3]))
        return out

    def lay_down_targets(self, name, R_held=None) -> list[np.ndarray]:
        """Stable resting poses of the part on the table (convex-hull stable poses, trimesh),
        other than the one it is in now, at free spots around its current place. Used to
        re-grasp a part whose current posture admits no seat plan."""
        T_now = _part_T(self.env, name)
        pts = self.surface(name).points
        up_now = T_now[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        out = []
        for R in stable_rest_rotations(pts, self.surface(name).com):
            if float(up_now @ (R.T @ np.array([0.0, 0.0, 1.0]))) > math.cos(math.radians(30)):
                continue  # the posture the part is already in
            for dx, dy in ((0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06)):
                for k in range(4):
                    Rk = _rot([0, 0, 1], k * math.pi / 2) @ R
                    z = TABLE_Z - float((pts @ Rk.T)[:, 2].min()) + 0.002
                    out.append(_T(Rk, np.array([T_now[0, 3] + dx, T_now[1, 3] + dy, z])))
        return out

    # ---- planning one goal
    def plan_goal(self, name, targets_fn, q_now) -> list[GoalPlan]:
        env, sc, pl = self.env, self.scene, self.planner
        sc.sync()
        T_part = _part_T(env, name)
        cands = grasp_candidates(self.surface(name), T_part, self.grip)[:MAX_PLAN_CANDIDATES]
        targets = targets_fn(T_part[:3, :3])
        plans: list[GoalPlan] = []
        tried = 0
        why: dict[str, int] = {}

        def reject(reason):
            why[reason] = why.get(reason, 0) + 1

        for g in cands:
            T_grasp = T_part @ np.linalg.inv(g.T_tcp_part)
            sols = pl.ik(T_grasp, q_now)[:2]
            if not sols:
                reject("grasp_ik")
            for q_g in sols:
                if not sc.free(q_g, g.preshape, None, CLEAR_GRASP):
                    reject("grasp_collision")
                    continue
                # pregrasp standoff along -approach, straight-line approach to the grasp
                T_pre = T_grasp.copy()
                T_pre[:3, 3] -= APPROACH_BACKOFF * T_grasp[:3, 2]
                pre = pl.ik(T_pre, q_g)
                if not pre or not sc.free(pre[0], g.preshape, None, CLEAR_NEAR):
                    reject("pregrasp")
                    continue
                approach = pl.cartesian(pre[0], T_grasp, g.preshape, clearance=CLEAR_GRASP)
                if approach is None:
                    reject("approach_line")
                    continue
                # lift-off with the part (it may touch the table at the start)
                T_lift = T_grasp.copy()
                T_lift[2, 3] += LIFT
                lift = pl.cartesian(approach[-1], T_lift, g.contact_opening, name, g.T_tcp_part,
                                    clearance=CLEAR_GRASP, held_touch_ok=True)
                if lift is None:
                    reject("lift")
                    continue
                tried += 1
                place = self._place(g, targets, lift[-1], name)
                if place is None:
                    reject("place")
                    continue
                target_T, offset, q_rel, place_cost = place
                cost = float(np.abs(approach[-1] - q_now).sum()) + place_cost + 2.0 * g.score
                plans.append(GoalPlan(g, target_T, offset, pre[0], approach, cost))
                break
            if len(plans) >= MAX_PLANS:
                break
        if not plans:
            raise PlanFailure(f"no feasible grasp+place ({len(cands)} grasp candidates, {tried} liftable, "
                              f"rejections {why})")
        return sorted(plans, key=lambda p: p.cost)

    def _place(self, g: Grasp, targets, q_lift, name):
        """Best (target, release offset, q_release, cost) for a grasp, or None."""
        sc, pl = self.scene, self.planner
        best = None
        for T_t in targets:
            for h in RELEASE_OFFSETS:
                T_rel_part = T_t.copy()
                T_rel_part[2, 3] += h
                T_tcp = T_rel_part @ np.linalg.inv(g.T_tcp_part)
                sols = pl.ik(T_tcp, q_lift)
                if not sols:
                    continue
                # the held part may graze its seat (a shank in a bore or a washer's bore);
                # the gripper keeps its clearance
                free = [q for q in sols[:2] if sc.free(q, g.contact_opening, (name, T_rel_part), CLEAR_NEAR,
                                                        held_clearance=0.0)]
                if not free:
                    continue
                q = free[0]
                cost = float(np.abs(q - q_lift).sum()) + 20.0 * h
                if best is None or cost < best[3]:
                    best = (T_t, h, q, cost)
                break
        return best

    # ---- execution (through the sim interface; no step counting here)
    def _check(self, rec, phase):
        if self.sim.stop is not None:
            raise ExecFailure(f"protective stop during {phase}: {self.sim.stop}")

    def exec_path(self, rec, path, gripper, v_lin, phase, held=None, force_stop=False):
        rec.phase_now = phase
        pushing = (lambda: _held_push(self.env, held) > CONTACT_FORCE_STOP) if (force_stop and held) else None
        ok = self.sim.play(time_parameterize(path, v_lin), gripper, on_tick=pushing)
        self._check(rec, phase)
        return ok

    def settle_arm(self, rec, gripper, phase, tol=0.003, seconds=SETTLE_TIME):
        rec.phase_now = phase
        self.sim.hold(gripper, seconds, until=lambda: np.abs(_arm_q(self.env) - self.sim.target()).max() < tol)
        self._check(rec, phase)

    def actuate(self, rec, cmd, phase):
        rec.phase_now = phase
        last = [None]

        def still():  # opening rate below GRIP_STILL_RATE between two samples of the interface clock
            cur = (self.sim.time(), rec.gopen[-1])
            prev, last[0] = last[0], cur
            return prev is not None and cur[0] > prev[0] and abs(cur[1] - prev[1]) < GRIP_STILL_RATE * (cur[0] - prev[0])

        self.sim.hold(cmd, SETTLE_TIME, until=still)
        self.sim.hold(cmd, GRIP_DWELL)
        self._check(rec, phase)

    def retreat(self, rec, name, opening):
        """Back the open gripper away from a just-released part: along -approach, else straight
        up; then up to a transit height. Touching the released part is tolerated, pushing it
        (penetration) is not."""
        pl = self.planner
        self.scene.sync()
        T_now = ur_ik.fk_tcp(self.sim.target())
        for direction in (-T_now[:3, 2], np.array([0.0, 0.0, 1.0])):
            T_back = T_now.copy()
            T_back[:3, 3] += 0.05 * direction
            back = pl.cartesian(self.sim.target(), T_back, opening, clearance=-PEN_TOL, ignore_part=name)
            if back is not None:
                self.exec_path(rec, back, opening, TCP_SPEED_SLOW * 2, "retreat")
                break
        T_up = ur_ik.fk_tcp(self.sim.target())
        T_up[2, 3] = max(T_up[2, 3] + 0.03, TABLE_Z + 0.2)
        up = pl.cartesian(self.sim.target(), T_up, opening, clearance=-PEN_TOL, ignore_part=name)
        if up is not None:
            self.exec_path(rec, up, opening, FLANGE_SPEED_TRANSIT, "retreat")

    def do_goal(self, rec, name, targets_fn) -> dict:
        """Pick `name` and release it at one of targets_fn(R_held) (part poses, base frame)."""
        env, pl = self.env, self.planner
        q_now = _arm_q(env)
        to_pre = None
        for plan in self.plan_goal(name, targets_fn, q_now):
            g = plan.grasp
            to_pre = pl.transit(self.sim.target(), plan.q_pregrasp, max(g.preshape, rec.gcmd[-1]))
            if to_pre is not None:
                break
        if to_pre is None:
            raise PlanFailure("no transit to any planned pregrasp")
        self.exec_path(rec, to_pre, max(g.preshape, rec.gcmd[-1]), FLANGE_SPEED_TRANSIT, "transit_empty")
        self.actuate(rec, g.preshape, "preshape")
        self.exec_path(rec, plan.approach, g.preshape, TCP_SPEED_SLOW * 2, "approach")
        self.settle_arm(rec, g.preshape, "approach")
        self.actuate(rec, 0.0, "close")
        held_open = float(rec.gopen[-1])  # pads stopped by the part: the linkage pose while holding
        # measured grasp (offline label): the part pose in the TCP frame now
        T_tcp = ur_ik.fk_tcp(_arm_q(env))
        T_tcp_part = np.linalg.inv(T_tcp) @ _part_T(env, name)
        T_lift = ur_ik.fk_tcp(self.sim.target())
        T_lift[2, 3] += LIFT
        lift = pl.cartesian(self.sim.target(), T_lift, held_open, name, T_tcp_part, CLEAR_GRASP, held_touch_ok=True)
        if lift is None:
            raise PlanFailure("lift infeasible after closing")
        self.exec_path(rec, lift, 0.0, TCP_SPEED_SLOW * 2, "lift", held=name)
        self.settle_arm(rec, 0.0, "lift")
        if not _in_hand(env, name):
            raise ExecFailure("part not in hand after lift")
        # closed loop: re-measure the grasp and re-plan the release from it
        self.scene.sync()
        T_tcp = ur_ik.fk_tcp(_arm_q(env))
        T_tcp_part = np.linalg.inv(T_tcp) @ _part_T(env, name)
        g2 = Grasp(T_tcp_part, g.width, g.preshape, held_open, g.score, g.approach_tilt)
        place = self._place(g2, [plan.target_T] + targets_fn(_part_T(env, name)[:3, :3]), self.sim.target(), name)
        if place is None:
            raise PlanFailure("no release pose for the measured grasp")
        T_t, h, q_rel, _ = place
        T_rel = T_t.copy()
        T_rel[2, 3] += h
        T_tcp_rel = T_rel @ np.linalg.inv(T_tcp_part)
        descent = to_place = None
        self.scene.sync()
        for h_pre in PREPLACE_HEIGHTS:
            T_tcp_pre = T_tcp_rel.copy()
            T_tcp_pre[2, 3] += h_pre
            for q_pre in pl.ik(T_tcp_pre, q_rel)[:2]:
                descent = pl.cartesian(q_pre, T_tcp_rel, held_open, name, T_tcp_part, CLEAR_NEAR,
                                       held_clearance=0.0)
                if descent is None:
                    continue
                to_place = pl.transit(self.sim.target(), q_pre, held_open, name, T_tcp_part)
                if to_place is not None:
                    break
            if to_place is not None and descent is not None:
                break
        if to_place is None or descent is None:
            raise PlanFailure("no preplace with a free descent and transit")
        self.exec_path(rec, to_place, 0.0, FLANGE_SPEED_TRANSIT, "transit_held", held=name)
        self.settle_arm(rec, 0.0, "transit_held")
        self.exec_path(rec, descent, 0.0, TCP_SPEED_SLOW, "descend", held=name, force_stop=True)
        self.settle_arm(rec, 0.0, "descend", seconds=EPISODE_SETTLE)
        self.actuate(rec, g.preshape, "release")
        self.retreat(rec, name, g.preshape)
        return {"grasp_width": g.width, "approach_tilt_deg": math.degrees(g.approach_tilt),
                "release_offset": h, "preshape": g.preshape}


class ExecFailure(Exception):
    pass


def _held_push(env, name) -> float:
    """Net contact force (N) between a held part and anything that is not the robot."""
    d, m = env.data, env.model
    b = env.part_body[name]
    f = np.zeros(6)
    tot = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        on1, on2 = m.geom_bodyid[g1] == b, m.geom_bodyid[g2] == b
        if on1 == on2 or env._robot_geom[g1] or env._robot_geom[g2]:
            continue
        mujoco.mj_contactForce(m, d, i, f)
        tot += np.asarray(c.frame).reshape(3, 3).T @ f[:3]
    return float(np.linalg.norm(tot))


def _in_hand(env, name) -> bool:
    """Both pads touch the part (offline label from the contact list)."""
    d, m = env.data, env.model
    b = env.part_body[name]
    pads = {m.geom("gripper/right_pad1").id, m.geom("gripper/left_pad1").id}
    touched = set()
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        if g1 in pads and m.geom_bodyid[g2] == b:
            touched.add(g1)
        if g2 in pads and m.geom_bodyid[g1] == b:
            touched.add(g2)
    return len(touched) == 2


# ---------------------------------------------------------------- recording

def _contact_class(model, geom, env):
    if env._robot_geom[geom]:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or ""
        return "gripper" if name.startswith("gripper") else "arm"
    if geom in env._geom_part:
        return env._geom_part[geom]
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or ""
    return "fixture" if "fixture" in bname else "table"


class Recorder:
    """Per-control-step record of proprioception, object poses (labels) and contacts."""

    def __init__(self, env: TabletopEnv):
        self.env = env
        self.q, self.qdot, self.gcmd, self.gopen, self.phase = [], [], [], [], []
        self.contacts: list[tuple[int, str, str]] = []
        self.poses: dict[str, list] = {}
        self.stopped = None
        self.peaks: dict = {}
        self.speed_scaled = 0
        self.success = False
        self.t = 0
        self.phase_now = "start"

    def capture(self, obs, gcmd, phase):
        env, d = self.env, self.env.data
        names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
        for name in names:
            pos, R = env.part_pose(name)
            self.poses.setdefault(name, []).append((np.asarray(pos) - W2B, np.asarray(R)))
        fid = env.model.body("fixture").id
        self.poses.setdefault("fixture", []).append((np.array(d.xpos[fid]) - W2B, np.array(d.xmat[fid]).reshape(3, 3)))
        self.q.append(np.array(obs.joint_pos, dtype=np.float64))
        self.qdot.append(np.array(obs.joint_vel, dtype=np.float64))
        self.gcmd.append(float(gcmd))
        self.gopen.append(float(obs.gripper))
        self.phase.append(phase)
        seen = set()
        for i in range(d.ncon):
            c = d.contact[i]
            a = _contact_class(env.model, int(c.geom1), env)
            b = _contact_class(env.model, int(c.geom2), env)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            self.contacts.append((self.t, a[:32], b[:32]))
        self.t += 1

    def on_step(self, res, gripper):
        """Per-step hook of the sim interface: record the step and the engine's verdicts."""
        self.capture(res.obs, gripper, self.phase_now)
        lim = res.limits or {}
        if lim.get("protective_stop"):
            self.stopped = lim["protective_stop"]
        if any(int(v) for v in (lim.get("speed_scaled") or {}).values()):
            self.speed_scaled += 1
        self.peaks = dict(lim.get("safety_peaks") or {})
        self.success = bool(res.success)


# ---------------------------------------------------------------- episode generation

def goal_order(task):
    """Goals in task order, a goal `on` another goal's part after that goal."""
    remaining, out = list(task.goals), []
    while remaining:
        progressed = False
        for g in list(remaining):
            if g.on and any(x.part == g.on for x in remaining if x is not g):
                continue
            out.append(g)
            remaining.remove(g)
            progressed = True
        if not progressed:
            raise ValueError(f"cyclic goal dependencies in {task.task_id}")
    return out


def primitive_key(env, goal, start_pose: str) -> str:
    part = env._parts[goal.part].part
    if goal.seat:
        seat_kind = env.seats[goal.seat].kind
    else:
        seat_kind = "on_standing_bolt"
    extra = ("+standing" if goal.pose == "standing" else "") + ("+on_washer" if goal.on and goal.seat else "")
    return f"{part.shape}:{start_pose}->{seat_kind}{extra}"


def env_from_spec(spec_path) -> TabletopEnv:
    cell.check_task_spec_allowed(Path(spec_path))
    task = load_task_file(Path(spec_path), default_visibility="hidden")
    env = TabletopEnv(task)
    env.render = False
    return env


def generate_episode(spec_path, seed: int, profile: str = "public"):
    env = env_from_spec(spec_path)
    obs = env.reset(seed, {"profile": profile})
    from brain.symskill.sim_interface import EngineAdapter  # noqa: PLC0415

    rec = Recorder(env)
    rec.capture(obs, 1.0, "start")
    sim = EngineAdapter(env, on_step=rec.on_step)
    teacher = Teacher(env, sim)
    start_pose = {tp.name: _start_pose_name(env, tp.name) for tp in env.task.parts}
    primitives, failures = [], []
    slots = env._tray_slots()
    counts: dict[str, int] = {}
    try:
        for goal in goal_order(env.task):
            slot, nslots = slots.get(goal.part, (0, 1))
            key = primitive_key(env, goal, start_pose.get(goal.part, "lying"))
            entry = {"goal": {"part": goal.part, "seat": goal.seat, "on": goal.on, "pose": goal.pose},
                     "part_id": env._parts[goal.part].part.part_id, "primitive": key,
                     "t_start": rec.t, "attempts": []}
            done = False
            reoriented = False
            seat_targets = lambda R, g=goal, sl=slot, ns=nslots: teacher.targets(g, sl, ns, R_held=R)  # noqa: E731
            for attempt in range(MAX_ATTEMPTS):
                try:
                    info = teacher.do_goal(rec, goal.part, seat_targets)
                    rec.phase_now = "settle"
                    sim.hold(rec.gcmd[-1], EPISODE_SETTLE)
                    ok = bool(env._goal_ok(goal))
                    entry["attempts"].append({"ok": ok, **info})
                    if ok:
                        done = True
                        break
                except (PlanFailure, ExecFailure) as exc:
                    entry["attempts"].append({"ok": False, "failure": f"{type(exc).__name__}: {exc}"})
                    if rec.stopped:
                        break
                    if isinstance(exc, PlanFailure) and str(exc).startswith("no feasible grasp+place"):
                        if reoriented:
                            break
                        # no seat plan from this posture: lay the part down in another stable
                        # pose (a re-grasp), then plan the seat again from there
                        reoriented = True
                        t0, before = rec.t, _start_pose_name(env, goal.part)
                        try:
                            info = teacher.do_goal(rec, goal.part,
                                                   lambda R, n=goal.part: teacher.lay_down_targets(n, R))
                            rec.phase_now = "settle"
                            sim.hold(rec.gcmd[-1], EPISODE_SETTLE)
                            primitives.append({"goal": {"part": goal.part, "seat": "", "on": "", "pose": "lay_down"},
                                               "part_id": env._parts[goal.part].part.part_id,
                                               "primitive": f"{env._parts[goal.part].part.shape}:{before}->table",
                                               "t_start": t0, "t_end": rec.t, "ok": True,
                                               "attempts": [{"ok": True, **info}]})
                        except (PlanFailure, ExecFailure) as exc2:
                            entry["attempts"].append({"ok": False, "failure": f"lay_down {type(exc2).__name__}: {exc2}"})
                            break
            entry["t_end"] = rec.t
            entry["ok"] = done
            primitives.append(entry)
            counts[goal.part] = counts.get(goal.part, 0) + 1
            if not done:
                failures.append(f"{key}: {entry['attempts'][-1].get('failure', 'part not seated')}")
                break
        if not failures:
            rec.phase_now = "hold"
            sim.hold(rec.gcmd[-1], SUCCESS_WAIT, until=lambda: rec.success)
    except Exception as exc:  # simulator failure: recorded honestly as generator data
        failures.append(f"exception: {type(exc).__name__}: {exc}")
    verified = bool(rec.success and rec.stopped is None and not failures)
    meta = {
        "spec_path": str(spec_path), "seed": int(seed), "engine_build": cell.engine_build(),
        "sample_period_s": float(sim.PERIOD),  # one recorded frame per sim-interface period
        "variation_profile": profile, "safety_stop_mode": os.environ.get("RC_SAFETY_STOP", ""),
        "fixture_pose": {"x": env.fixture_pose.x, "y": env.fixture_pose.y, "yaw": env.fixture_pose.yaw},
        "start_poses": start_pose,
        "primitives": primitives,
        "teacher_phases_note": "evaluation-only labels; learning never reads them",
        "outcome": {"verified": verified, "checker": "engine:success(hold)+protective_stop(enforce)",
                    "failure_reason": "; ".join(failures) if failures else None,
                    "protective_stop": rec.stopped, "safety_peaks": rec.peaks,
                    "hold": int(env.hold), "speed_scaled_steps": rec.speed_scaled},
    }
    return env, rec, meta


def _start_pose_name(env, name) -> str:
    """The start posture drawn for a part this episode (engine variation)."""
    tp = env.task.part(name)
    poses = tp.spawn.poses
    if len(poses) == 1:
        return poses[0][0]
    # classify the settled start pose geometrically (same tests the engine uses)
    pos, R = env.part_pose(name)
    part = tp.part
    if part.shape == "bolt":
        ax = R[:, 0]
        if abs(ax[2]) < math.sin(math.radians(15)):
            return "lying"
        return "standing" if math.acos(min(1.0, -ax[2])) < math.radians(10) else "leaning"
    if part.shape == "nut":
        return "lying" if abs(R[2, 2]) > math.cos(math.radians(15)) else "on_edge"
    return "lying"


def tracks_from_recorder(env, rec):
    """Perception-contract tracks (robot base frame): sim ground truth with cov = 0."""
    from brain.symskill.episode import ObjectTrack  # noqa: PLC0415

    out = {}
    for name, frames in rec.poses.items():
        T = len(frames)
        pos = np.array([f[0] for f in frames])
        quat = np.array([mat_to_quat_xyzw(f[1]) for f in frames])
        mesh_id = "fixture" if name == "fixture" else env._parts[name].part.part_id
        out[name] = ObjectTrack(mesh_id=mesh_id, pos=pos, quat_xyzw=quat, cov=np.zeros((T, 6, 6)),
                                valid=np.ones(T, dtype=bool))
    return out


def save_generated(spec_path, seed, out_root, profile="public") -> dict:
    """Generate one (spec, seed) job and write it under verified/ or failed/. Returns meta."""
    from brain.symskill.episode import Episode, save_episode  # noqa: PLC0415

    env, rec, meta = generate_episode(spec_path, seed, profile)
    verified = meta["outcome"]["verified"]
    ep_id = f"sim_{Path(spec_path).parent.name}_{Path(spec_path).stem}_s{seed}"
    root = Path(out_root) / ("verified" if verified else "failed")
    meta["teacher_phases"] = rec.phase
    contacts = (np.array(rec.contacts, dtype=[("t", "<i4"), ("a", "<U32"), ("b", "<U32")])
                if rec.contacts else None)
    episode = Episode(
        episode_id=ep_id, source="sim:mujoco-teacher", task_id=env.task.task_id, fps=1.0 / meta["sample_period_s"],
        q=np.asarray(rec.q), qdot=np.asarray(rec.qdot), gripper_cmd=np.asarray(rec.gcmd),
        gripper_open=np.asarray(rec.gopen), objects=tracks_from_recorder(env, rec), contacts=contacts, meta=meta)
    save_episode(episode, root)
    meta = dict(meta)
    meta.pop("teacher_phases")
    meta["episode_id"] = ep_id
    meta["frames"] = len(rec.q)
    return meta
