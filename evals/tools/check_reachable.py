#!/usr/bin/env python3
"""Check that every variant-suite task is reachable inside the UR12e safety limits (contestants/SAFETY.md).

For every task, seed and profile (eval moves the fixture up to 6 cm / 35 deg), and for each goal part:

- grasp: the tool pointing straight down, the 2F-140 pad centre at the part's start (bolts at the shank
  centre, nuts and washers at their centre), and a pre-grasp 15 cm above it;
- place: the pad centre where the part sits seated (`TabletopEnv.seated_pose`; a bolt in a hole held by its
  head, a nut flat in its pocket, a tray drop 3 cm above its slot), and a pre-place 15 cm above it;
- transfer: the straight Cartesian line pre-grasp -> pre-place at the higher of the two heights.

Each pose is solved by damped least squares on the engine's own MuJoCo model (site `gripperframe`), on the
HOME branch (elbow bent as at HOME, wrist 2 as at HOME), with J1/J3 held inside `arm_limits.JOINT_RANGES`.
The tool's yaw is free: wrist 3 is the tool axis, so yaw moves no joint origin and no limit. Reported per
pose: IK found (yes/no), safety-box margin of the joint origins `arm_limits.BOX_BODIES` (cm) and J1/J3
margins (deg). A row is flagged when a pose has no in-limit solution, or comes within FLAG_PLANE_M of a box
plane or FLAG_JOINT_DEG of J1/J3: those reps protective-stop whatever the policy does, or need another
approach. For a flagged pose the best tilted approach (TILTS_DEG x 8 azimuths) is also reported.
Also checked: the open 2F-140 gap against each part's widest grasp width.

CPU only, one process:
    uv run --no-project --python 3.11 --with mujoco==4.0.1 --with numpy==2.4.6 --with pillow==13.0.0 \
        python evals/tools/check_reachable.py [--tasks gp_,hv_01] [--seeds 0,1] [--json rows.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError:  # the pure helpers (flag_reason, grasp_width) are tested without it
    np = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "evals" / "tasks" / "packs" / "tier_v1"  # one pack folder; run_evals.py --verify-only runs every pack
DEFAULT_PACK = Path(os.environ.get("RC_PACK", str(REPO_ROOT / "contestant_pack" / "reality-check-practice"))).expanduser()

CLEARANCE_M = 0.15     # pre-grasp / pre-place / transfer height above the pad point
TRAY_DROP_M = 0.03     # release height above the seated pose in the tray
PAD_FLOOR_M = 0.03     # pad centre stays this far above the table (the fingertips reach it)
LINE_STEP_M = 0.01     # transfer line sample spacing
FLAG_PLANE_M = 0.02
FLAG_JOINT_DEG = 2.0
TILTS_DEG = (15.0, 30.0)
POS_TOL_M, AXIS_TOL = 1e-3, 1e-2


def flag_reason(ik_ok: bool, plane_m: float | None, joint_deg: float | None) -> str:
    """'' when a pose is comfortably legal, else why it is flagged."""
    if not ik_ok:
        return "no IK in limits"
    if plane_m < FLAG_PLANE_M:
        return f"box {plane_m * 100:.1f} cm"
    if joint_deg < FLAG_JOINT_DEG:
        return f"joint {joint_deg:.1f} deg"
    return ""


def grasp_width(part) -> float:
    """Widest jaw opening a top-down grasp of `part` needs (m): bolt head across corners, nut across corners,
    washer outer diameter."""
    if part.shape == "washer":
        return float(part.outer_diameter)
    return float(part.across_flats) * 2.0 / math.sqrt(3.0)


class Reach:
    """IK and limit margins on one engine model (a scratch MjData; the env's data is never touched)."""

    def __init__(self, model) -> None:
        import mujoco
        from rc_engine.arm_limits import BOX_BODIES, JOINT_RANGES, SAFETY_PLANES
        from rc_engine.embodiment import ARM_JOINTS, GRIPPERFRAME, HOME_Q

        self.mj, self.m, self.d = mujoco, model, mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dofs = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.site = model.site(GRIPPERFRAME).id
        self.bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.body_names = BOX_BODIES
        self.base = model.body("base_link").id
        self.planes, self.ranges = SAFETY_PLANES, JOINT_RANGES
        self.home = np.array(HOME_Q, dtype=float)
        self.lo = np.full(6, -2 * math.pi)
        self.hi = np.full(6, 2 * math.pi)
        for _, (i, (lo, hi)) in JOINT_RANGES.items():
            self.lo[i], self.hi[i] = lo, hi
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.fk(self.home)
        self.base_pos = self.d.xpos[self.base].copy()
        r = self.d.site_xmat[self.site].reshape(3, 3)
        pads = [g for g in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                .endswith(("left_pad1", "right_pad1"))]
        mujoco.mj_forward(model, self.d)
        local = [r.T @ (self.d.geom_xpos[g] - self.d.site_xpos[self.site]) for g in pads]
        self.pad_z = float(np.mean([p[2] for p in local]))  # pad centre along the approach axis
        self.home_az = self._azimuth(self.d.site_xpos[self.site] - self.base_pos)

    @staticmethod
    def _azimuth(p) -> float:
        return math.atan2(float(p[1]), float(p[0]))

    def fk(self, q) -> None:
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)

    def margins(self, q) -> tuple[float, str, float, str]:
        """(box margin m, its plane:body, J1/J3 margin deg, its joint) at joint vector q."""
        self.fk(q)
        pts = self.d.xpos[self.bodies] - self.base_pos
        plane, where = math.inf, ""
        for name, (axis, bound, sign) in self.planes.items():
            v = sign * (pts[:, axis] - bound)
            k = int(v.argmin())
            if v[k] < plane:
                plane, where = float(v[k]), f"{name}:{self.body_names[k]}"
        joint, jname = math.inf, ""
        for name, (i, (lo, hi)) in self.ranges.items():
            v = math.degrees(min(q[i] - lo, hi - q[i]))
            if v < joint:
                joint, jname = v, name
        return plane, where, joint, jname

    def ik(self, pad_base, axis_world, seed=None) -> tuple[np.ndarray, bool]:
        """Joint vector putting the pad centre at base-frame `pad_base` with the approach along `axis_world`."""
        mj, m, d = self.mj, self.m, self.d
        target = self.base_pos + np.asarray(pad_base) - self.pad_z * axis_world
        if seed is None:  # HOME, panned toward the target: stays on the HOME branch
            seed = self.home.copy()
            seed[0] += self._azimuth(pad_base) - self.home_az
        q = np.clip(np.array(seed, dtype=float), self.lo, self.hi)
        lam = 0.05
        for _ in range(300):
            self.fk(q)
            p = d.site_xpos[self.site]
            z = d.site_xmat[self.site].reshape(3, 3)[:, 2]
            e = np.concatenate([target - p, np.cross(z, axis_world)])
            if np.linalg.norm(e[:3]) < POS_TOL_M and np.linalg.norm(e[3:]) < AXIS_TOL:
                break
            mj.mj_jacSite(m, d, self._jp, self._jr, self.site)
            j = np.vstack([self._jp[:, self.dofs], self._jr[:, self.dofs]])
            dq = j.T @ np.linalg.solve(j @ j.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        self.fk(q)
        ok = (np.linalg.norm(target - d.site_xpos[self.site]) < POS_TOL_M
              and np.linalg.norm(np.cross(d.site_xmat[self.site].reshape(3, 3)[:, 2], axis_world)) < AXIS_TOL
              and np.sign(q[4]) == np.sign(self.home[4]))  # wrist 2 not flipped
        return q, bool(ok)

    def pose(self, pad_base, axis=(0.0, 0.0, -1.0), seed=None) -> dict:
        q, ok = self.ik(pad_base, np.asarray(axis, dtype=float), seed)
        plane, where, joint, jname = self.margins(q)
        if not ok:
            plane, joint = min(plane, 0.0), min(joint, 0.0)
        return {"ok": ok, "plane_m": plane, "plane": where, "joint_deg": joint, "joint": jname, "q": q}

    def best_tilt(self, pad_base) -> dict | None:
        """The tilted approach (tool axis TILTS_DEG off vertical, 8 azimuths) with the largest margin."""
        best = None
        for tilt in TILTS_DEG:
            for k in range(8):
                a, t = k * math.pi / 4, math.radians(tilt)
                axis = (math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t))
                r = self.pose(pad_base, axis)
                score = min(r["plane_m"] / FLAG_PLANE_M, r["joint_deg"] / FLAG_JOINT_DEG) if r["ok"] else -1
                if best is None or score > best["score"]:
                    best = {**r, "score": score, "tilt_deg": tilt, "azimuth_deg": round(math.degrees(a))}
        return best


def _pad_point(env, name: str, z_floor: float, bolt_head: bool = False):
    """Base-frame pad target for part `name` as it stands in env.data."""
    tp = env.task.part(name)
    if tp.part.shape == "bolt":
        p = env.bolt_points(name)["head" if bolt_head else "centre"]
    else:
        p = env.data.xpos[env.part_body[name]].copy()
    p = p.copy()
    p[2] = max(p[2], z_floor)
    return p


def check_one(env, reach: Reach, seed: int, profile: str) -> list[dict]:
    import mujoco

    env.reset(seed, options={"profile": profile})
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    base = reach.base_pos
    table_z = float(min(s.floor_z for s in env.seats.values() if s.kind == "tray"))  # tray floor ~ table
    z_floor = table_z + PAD_FLOOR_M
    starts = {g.part: _pad_point(env, g.part, z_floor) - base for g in env.task.goals}
    slots = env._tray_slots()
    goals = list(env.task.goals)
    if not env.task.ordered:
        goals = sorted(goals, key=lambda g: bool(g.on))
    places = {}
    for g in goals:  # seat in goal order, so an `on` washer reads its bolt where it stands seated
        pos, quat = env.seated_pose(g, *slots.get(g.part, (0, 1)), data=d)
        env._set_part(d, g.part, pos, quat)
        mujoco.mj_kinematics(m, d)
        held = g.seat and env.seats[g.seat].kind == "hole_vertical" and env.task.part(g.part).part.shape == "bolt"
        p = _pad_point(env, g.part, z_floor, bolt_head=bool(held)) - base
        if g.seat == "tray":
            p[2] += TRAY_DROP_M
        places[g.part] = p
    gap = reach.open_gap
    rows = []
    for g in env.task.goals:
        a, b = starts[g.part], places[g.part]
        up = np.array([0.0, 0.0, CLEARANCE_M])
        poses = {"grasp": reach.pose(a), "pregrasp": reach.pose(a + up),
                 "place": reach.pose(b), "preplace": reach.pose(b + up)}
        h = max(a[2], b[2]) + CLEARANCE_M
        p0, p1 = np.array([a[0], a[1], h]), np.array([b[0], b[1], h])
        n = max(2, int(np.linalg.norm(p1 - p0) / LINE_STEP_M) + 1)
        line, q = None, poses["pregrasp"]["q"]
        for s in np.linspace(0.0, 1.0, n):
            r = reach.pose(p0 + s * (p1 - p0), seed=q)
            q = r["q"]
            if line is None or (not r["ok"], -r["plane_m"]) > (not line["ok"], -line["plane_m"]):
                line = r
        poses["line"] = line
        part = env.task.part(g.part).part
        width = grasp_width(part)
        row = {"task_id": env.task.task_id, "seed": seed, "profile": profile, "variant": env.variant,
               "part": g.part, "seat": g.seat or f"on:{g.on}", "start_xy_cm": [round(v * 100, 1) for v in a[:2]],
               "seat_xy_cm": [round(v * 100, 1) for v in b[:2]], "grip_width_mm": round(width * 1000, 1),
               "open_gap_mm": round(gap * 1000, 1), "grip_ok": width < gap}
        for k, r in poses.items():
            row[k] = {"ok": r["ok"], "plane_cm": round(r["plane_m"] * 100, 1), "plane": r["plane"],
                      "joint_deg": round(r["joint_deg"], 1), "joint": r["joint"],
                      "flag": flag_reason(r["ok"], r["plane_m"], r["joint_deg"])}
            if row[k]["flag"] and k != "line":
                t = reach.best_tilt(a if k.endswith("grasp") else b) if k in ("grasp", "place") else None
                if t is not None:
                    row[k]["best_tilt"] = {"tilt_deg": t["tilt_deg"], "azimuth_deg": t["azimuth_deg"],
                                           "ok": t["ok"], "plane_cm": round(t["plane_m"] * 100, 1),
                                           "joint_deg": round(t["joint_deg"], 1)}
        worst = min(poses.items(), key=lambda kv: (kv[1]["ok"], min(kv[1]["plane_m"] / FLAG_PLANE_M,
                                                                     kv[1]["joint_deg"] / FLAG_JOINT_DEG)))
        row["worst_pose"] = worst[0]
        row["flagged"] = any(row[k]["flag"] for k in poses) or not row["grip_ok"]
        rows.append(row)
    return rows


def _open_gap(env) -> float:
    """Inner gap between the 2F-140 pads with the gripper open, as the env resets it (m)."""
    import mujoco

    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    ids = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
           .endswith(("left_pad1", "right_pad1"))]
    left, right = ids
    thick = float(min(m.geom_size[left]))  # pad1 boxes: the smallest half-size is the pad thickness
    return float(np.linalg.norm(d.geom_xpos[left] - d.geom_xpos[right])) - 2 * thick


def self_check(env) -> list[str]:
    """Probes that must go each way: our margins match the engine's SafetyBox, a solved in-limit pose passes
    the engine's own check, and targets past the front / right planes or out of reach are flagged."""
    import mujoco
    from rc_engine.arm_limits import SafetyBox, box_margin

    reach, box, d = Reach(env.model), SafetyBox(env.model), env.data
    errors = []

    def engine_check(q):
        d.qpos[box.qadr] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(env.model, d)
        return box.check(d), box_margin(box.points(d))

    plane, _, _, _ = reach.margins(reach.home)
    if abs(plane - engine_check(reach.home)[1]) > 1e-9:
        errors.append(f"HOME box margin {plane} != engine {engine_check(reach.home)[1]}")
    cases = [((0.70, -0.20, -0.157), "", None), ((0.99, -0.20, -0.157), "box", "plane:front"),
             ((0.70, -0.62, -0.10), "box", "plane:right"), ((1.40, 0.0, 0.0), "no IK", None)]
    for pad, want, stop in cases:
        r = reach.pose(np.array(pad))
        got = flag_reason(r["ok"], r["plane_m"], r["joint_deg"])
        if not got.startswith(want) or bool(got) != bool(want):
            errors.append(f"pad {pad}: flag {got!r}, want {want or 'none'!r}")
        if want != "no IK":
            hit, margin = engine_check(r["q"])
            if (hit[0] if hit else None) != stop or abs(margin - r["plane_m"]) > 1e-9:
                errors.append(f"pad {pad}: engine says {hit} margin {margin:.4f}, ours {r['plane_m']:.4f}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", default=str(PACK_DIR))
    ap.add_argument("--tasks", default="", help="comma-separated task_id prefixes (default: all, plus public)")
    ap.add_argument("--seeds", default="0,1", help="seeds; variant tasks also get one seed per variant")
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--json", default="", help="write per-row results here")
    ap.add_argument("--self-check", action="store_true", help="run the red/green probes on one task and exit")
    args = ap.parse_args()

    sys.path.insert(0, str(DEFAULT_PACK / "engine"))
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog
    from rc_engine.tasks.tabletop import PUBLIC_IDS, TabletopEnv

    catalog = Catalog()
    for tid in PUBLIC_IDS:
        catalog.add(tid, lambda i=tid: TabletopEnv(i))
    if args.self_check:
        env = catalog.make(PUBLIC_IDS[0])
        env.render = False
        env.reset(0)
        errors = self_check(env)
        print("\n".join(errors) or "SELF-CHECK OK")
        return 1 if errors else 0
    ids = list(PUBLIC_IDS) + load_packs(args.pack, catalog)
    prefixes = [p for p in args.tasks.split(",") if p]
    ids = [t for t in ids if not prefixes or any(t.startswith(p) for p in prefixes)]
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for tid in ids:
        env = catalog.make(tid)
        env.render = False
        env.reset(0)
        reach = Reach(env.model)
        reach.open_gap = _open_gap(env)
        n_var = len(env.task_def.scenes)
        task_seeds = sorted(set(seeds) | set(range(n_var))) if n_var > 1 else seeds
        for p in args.profiles.split(","):
            for s in task_seeds:
                for r in check_one(env, reach, s, p):
                    rows.append(r)
                    w = r[r["worst_pose"]]
                    print(f"{'FLAG' if r['flagged'] else 'ok  '} {tid:34s} {p:6s} s{s} {r['part']:10s}"
                          f"->{r['seat']:9s} worst={r['worst_pose']:8s} ik={'y' if w['ok'] else 'n'}"
                          f" box={w['plane_cm']:5.1f}cm ({w['plane']}) {w['joint']}={w['joint_deg']:5.1f}deg"
                          f" line={'y' if r['line']['ok'] else 'n'}/{r['line']['plane_cm']:.1f}cm"
                          f" grip={r['grip_width_mm']:.0f}/{r['open_gap_mm']:.0f}mm", flush=True)
        del env
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    flagged = [r for r in rows if r["flagged"]]
    print(f"SUMMARY rows={len(rows)} flagged={len(flagged)} "
          f"cases={len({(r['task_id'], r['seed'], r['profile']) for r in flagged})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
