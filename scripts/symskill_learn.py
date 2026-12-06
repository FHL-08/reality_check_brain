"""Co-invent predicates, operators and LPV-DS skills from sim + real episodes.

    PYTHONPATH=. uv run python scripts/symskill_learn.py [--limit N] [--workers 2]

Reads out/symskill_episodes/sim/verified and out/symskill_episodes/real (episode + tracks files,
the same format for both), writes out/symskill_library/library.pkl and a JSON report
out/symskill_stats/invention.json. Episodes are streamed: each worker loads one episode, extracts
what learning needs (events, boundary relation records, trajectories) and drops it.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from brain.symskill import learn as L
from brain.symskill.cell import table_top_z_base
from brain.symskill.episode import load_episode
from brain.symskill.invention import (
    Library,
    chordal_mean,
    class_model,
    inv,
    mixture_clusters,
)
from brain.symskill.lpv_ds import SE3LPVDS
from brain.symskill.segmentation import GripperModel

EPI = REPO / "out" / "symskill_episodes"
OUT = REPO / "out" / "symskill_library"
STATS = REPO / "out" / "symskill_stats"
MAX_SKILL_DEMOS = 60  # trajectories per operator handed to the LPV-DS fit (subsampled evenly)

_GM = None


def _init(gm):
    global _GM
    _GM = gm


def _gripper_arrays(path):
    ep = load_episode(path)
    return ep.gripper_open.copy(), ep.gripper_cmd.copy(), ep.fps, ep.episode_id, ep.source


def extract(path) -> dict | None:
    ep = load_episode(path)
    events = L.episode_events(ep, _GM)
    x = {
        "episode_id": ep.episode_id,
        "source": L._source(ep),
        "fps": float(ep.fps),
        "events": events,
        "records": {},
        "grasps": [],
        "classes": {n: t.mesh_id for n, t in ep.objects.items()},
        "traj": [],
        "seg_eval": None,
    }
    held_at = {ev.t_m: ev.o_int for ev in events}
    for t in sorted({t for ev in events for t in (ev.t_a, ev.t_m, ev.t_s)}):
        x["records"][t] = L.relation_records(ep, t, skip={held_at[t]} if t in held_at else set())
    tcp_p, tcp_q = ep.tcp
    for ev in events:
        mesh, T_tcp_obj, cov = L.grasp_record(ep, ev)
        x["grasps"].append((mesh, T_tcp_obj, cov))
        ts = range(ev.t_a, ev.t_e + 1)
        tr = ep.objects[ev.o_int]
        x["traj"].append(
            {
                "tcp": np.array([L.T_of(tcp_p[t], tcp_q[t]) for t in ts]),
                "obj": np.array([L.T_of(tr.pos[t], tr.quat_xyzw[t]) for t in ts]),
                "refs": {n: L.T_of(o.pos[ev.t_r], o.quat_xyzw[ev.t_r]) for n, o in ep.objects.items()},
                "cmd": ep.gripper_cmd[ev.t_a :].copy(),  # to the episode end: the release command follows t_r
            }
        )
    phases = ep.meta.get("teacher_phases")
    if phases:  # evaluation only: detected events vs the teacher's own phase labels
        close = [i for i in range(1, len(phases)) if phases[i] == "close" and phases[i - 1] != "close"]
        rel = [i for i in range(1, len(phases)) if phases[i] == "release" and phases[i - 1] != "release"]
        x["seg_eval"] = {
            "teacher_close": close,
            "teacher_release": rel,
            "detected_grasp": [ev.t_g for ev in events],
            "detected_release": [ev.t_r for ev in events],
        }
    return x


def _canonical_S(cm, R_rel, R0):
    Rc = cm.canonical_R(R_rel, R0)
    return R_rel.T @ Rc  # body-frame symmetry element


def _sym_T(cm, S):
    T = np.eye(4)
    T[:3, :3] = S
    T[:3, 3] = cm.center - S @ cm.center
    return T


def _timed(poses, fps):
    """(timestamps in seconds, poses): demonstrations are fitted from timestamps, not a step."""
    return np.arange(len(poses)) / fps, np.array(poses)


def skill_trajectories(op, insts, xs_by_id, lib_R0, R0g, plane_z, settle):
    """Demonstrations of one operator in its reference frame (see brain/symskill/skills.py for
    the identical runtime frames)."""
    from brain.symskill import skills

    main, aux, cmds, axes = [], [], [], []
    for ins in insts:
        x = xs_by_id[ins.episode_id]
        k = x["events"].index(ins.ev)
        tj = x["traj"][k]
        ev = ins.ev
        mesh = x["classes"][ev.o_int]
        cm = class_model(mesh)
        o = lambda t, _t_a=ev.t_a: t - _t_a
        if ins.kind == "pick":
            T_obj = tj["obj"][0]
            T_g = tj["tcp"][o(ev.t_g)]
            S = _canonical_S(cm, (inv(T_g) @ T_obj)[:3, :3], R0g[cm.family])
            F = skills.approach_frame(T_obj, cm, S)
            main.append(_timed([inv(F) @ T for T in tj["tcp"][: o(ev.t_g) + 1]], x["fps"]))
            Fl = skills.displacement_frame(T_g)
            aux.append(
                _timed([skills.displacement(Fl, T) for T in tj["tcp"][o(ev.t_g) : o(ev.t_m) + 1]], x["fps"])
            )
            axes.append(T_g[:3, 2])
            n_app = o(ev.t_g)
            cmds.append(
                {
                    "preshape": float(np.median(tj["cmd"][max(0, n_app - settle) : max(n_app, 1)])),
                    "close": float(np.median(tj["cmd"][o(ev.t_g) : o(ev.t_g) + settle + 1])),
                }
            )
        else:
            ref = ins.ref_end
            T_obj_end = tj["obj"][o(ev.t_r)]
            if ref == L.TABLE:
                F = skills.plane_frame(tj["obj"][o(ev.t_m)], plane_z)
                S = np.eye(3)
            else:
                F = tj["refs"][ref]
                key = (cm.family, x["classes"][ref])
                S = (
                    _canonical_S(cm, (inv(F) @ T_obj_end)[:3, :3], lib_R0[key])
                    if key in lib_R0
                    else np.eye(3)
                )
            TS = _sym_T(cm, S)
            main.append(_timed([inv(F) @ T @ TS for T in tj["obj"][o(ev.t_m) : o(ev.t_r) + 1]], x["fps"]))
            axes.append(tj["tcp"][o(ev.t_r)][:3, 2])
            Fr = skills.displacement_frame(tj["tcp"][o(ev.t_r)])
            aux.append(
                _timed([skills.displacement(Fr, T) for T in tj["tcp"][o(ev.t_r) : o(ev.t_e) + 1]], x["fps"])
            )
            cmds.append({"release": float(np.median(tj["cmd"][o(ev.t_r) + 1 : o(ev.t_r) + settle + 1]))})
    return main, aux, cmds, axes


def _endpoint_mode_labels(op, group, main_t, xs_by_id):
    """BIC density modes of final skill-frame poses. Positions are metres; rotation matrices are
    scaled by the part's reach so both blocks have the same physical units. Modes smaller than the
    predicate support are folded into their nearest accepted mode; they cannot certify a field."""
    if len(group) < 2 * L.MIN_SUPPORT:
        return np.zeros(len(group), dtype=int)
    Z = []
    for ins, (_ts, poses) in zip(group, main_t, strict=False):
        x = xs_by_id[ins.episode_id]
        cm = class_model(x["classes"][ins.ev.o_int])
        Z.append(np.r_[poses[-1][:3, 3], cm.L * poses[-1][:3, :3].ravel()])
    Z = np.asarray(Z)
    lab = mixture_clusters(Z)
    valid = sorted(set(lab) - {-1})
    if len(valid) <= 1:
        return np.zeros(len(group), dtype=int)
    means = {k: Z[lab == k].mean(axis=0) for k in valid}
    remap = {k: i for i, k in enumerate(valid)}
    out = np.empty(len(group), dtype=int)
    for i, z in enumerate(Z):
        k = int(lab[i])
        if k == -1:
            k = min(valid, key=lambda q: float(np.linalg.norm(z - means[q])))
        out[i] = remap[k]
    return out


def _fit_skills(job):
    name, main_t, aux_t = job
    main_t = [d for d in main_t if len(d[0]) >= 3]
    aux_t = [d for d in aux_t if len(d[0]) >= 3]
    try:
        skill = SE3LPVDS.fit(main_t)
    except (RuntimeError, ValueError) as exc:
        return name, (None, None, str(exc))
    try:  # a place whose demos never moved away after release has no retreat skill
        # lift/retreat displacements are position-only: their rotation belongs to the transport
        # that follows, which owns reorientation in the reference frame
        retreat = SE3LPVDS.fit(aux_t, orientation=False) if aux_t else None
    except (RuntimeError, ValueError):
        retreat = None
    return name, (skill, retreat, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(OUT / "library.pkl"))
    ap.add_argument("--reuse-extract", action="store_true", help="reuse out/symskill_library/extract.pkl")
    args = ap.parse_args()
    cache = OUT / ("extract.pkl" if not args.limit else f"extract_{args.limit}.pkl")
    t0 = time.time()
    sim = sorted((EPI / "sim" / "verified").glob("*.npz"))
    sim = [p for p in sim if not p.name.endswith(".tracks.npz")]
    real = sorted(p for p in (EPI / "real").glob("*.npz") if not p.name.endswith(".tracks.npz"))
    if args.limit:
        sim = sim[: args.limit]
    paths = sim + real
    print(f"{len(sim)} sim + {len(real)} real episodes", flush=True)

    if args.reuse_extract and cache.is_file():
        with open(cache, "rb") as f:
            gm, xs = pickle.load(f)
        print(f"reused extraction {cache}", flush=True)
    else:
        with Pool(args.workers) as pool:
            arrs = pool.map(_gripper_arrays, paths, chunksize=8)

        class _G:  # minimal episode view for GripperModel.fit
            def __init__(self, o, c, fps):
                self.gripper_open, self.gripper_cmd, self.fps = o, c, fps

        gm = GripperModel.fit([_G(o, c, f) for o, c, f, _, _ in arrs])
        del arrs
        with Pool(args.workers, initializer=_init, initargs=(gm,)) as pool:
            xs = [x for x in pool.imap(extract, paths, chunksize=4) if x is not None]
        OUT.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump((gm, xs), f)
    print("gripper model:\n" + gm.describe(), flush=True)
    print(f"extracted {sum(len(x['events']) for x in xs)} events in {time.time() - t0:.0f}s", flush=True)

    plane_z = table_top_z_base()
    records = [r for x in xs for recs in x["records"].values() for r in recs]
    R0 = L.canonical_frames(records)
    rels = L.invent_relations(records, R0, plane_z)
    # grasp modes: canonical frame per family, then mixture
    grecs = [(x["source"], g[0], g[1], g[2]) for x in xs for g in x["grasps"]]
    R0g = {}
    for fam in sorted({class_model(g[1]).family for g in grecs}):
        Rs = [g[2][:3, :3] for g in grecs if class_model(g[1]).family == fam]
        cm0 = class_model(next(g[1] for g in grecs if class_model(g[1]).family == fam))
        R = Rs[0]
        for _ in range(4):
            R = chordal_mean([cm0.canonical_R(Rr, R) for Rr in Rs])
        R0g[fam] = R
    grasps = L.invent_grasps(grecs, R0g)
    insts = [i for x in xs for i in L.instances_of(x, rels, grasps, R0, plane_z)]
    ops = L.induce_operators(insts)
    xs_by_id = {x["episode_id"]: x for x in xs}
    by_key: dict = {}
    for ins in insts:
        dele = ins.before - ins.after
        core_dele = frozenset(a for a in dele if "?o" in a[1] or "?r" in a[1])
        by_key.setdefault((ins.kind, ins.after - ins.before, core_dele), []).append(ins)
    expanded = []
    for op in ops:
        group = by_key[op.key]
        main_t, aux_t, cmds, axes = skill_trajectories(
            op, group, xs_by_id, R0, R0g, plane_z, gm.settle_frames
        )
        modes = _endpoint_mode_labels(op, group, main_t, xs_by_id)
        for mode in sorted(set(modes)):
            idx = np.flatnonzero(modes == mode)
            sub = copy.copy(op)
            sub.n = len(idx)
            sub.sources = dict(Counter(group[i].source for i in idx))
            expanded.append(
                (
                    sub,
                    [group[i] for i in idx],
                    [main_t[i] for i in idx],
                    [aux_t[i] for i in idx],
                    [cmds[i] for i in idx],
                    [axes[i] for i in idx],
                )
            )
    ops = []
    jobs = []
    for j, (op, group_in, main_t_in, aux_t_in, cmds_in, axes_in) in enumerate(expanded):
        op.name = f"{'pick' if op.kind == 'pick' else 'place'}{j}"
        if len(group_in) > MAX_SKILL_DEMOS:
            keep = np.linspace(0, len(group_in) - 1, MAX_SKILL_DEMOS).astype(int)
            group = [group_in[i] for i in keep]
            main_t = [main_t_in[i] for i in keep]
            aux_t = [aux_t_in[i] for i in keep]
            cmds = [cmds_in[i] for i in keep]
            axes = [axes_in[i] for i in keep]
        else:
            group, main_t, aux_t, cmds, axes = group_in, main_t_in, aux_t_in, cmds_in, axes_in
        op.gripper = {k: float(np.nanmedian([c[k] for c in cmds])) for k in cmds[0]}
        a = np.mean(axes, axis=0)
        op.approach = a / np.linalg.norm(a)
        ops.append(op)
        jobs.append((op.name, main_t, aux_t))
    # spawn, not fork: the parent has BLAS/OpenMP threads by now and forked children can deadlock
    with get_context("spawn").Pool(args.workers) as pool:
        fitted = dict(pool.map(_fit_skills, jobs, chunksize=1))
    for op in ops:
        op.skill, op.retreat, err = fitted[op.name]
        if err:
            print(f"  {op.name} ({op.n} inst): skill fit failed: {err}", flush=True)
    lib = Library(
        gripper_model=gm,
        relations=rels,
        grasps=grasps,
        operators=[o for o in ops if o.skill is not None],
        R0={**dict(R0.items()), **{("grasp", f): v for f, v in R0g.items()}},
    )
    problems = L.validate_operators(lib.operators)
    if problems:  # never publish a library with an operator the planner could choose but not execute
        raise SystemExit("library not published, invalid operators:\n  " + "\n  ".join(problems))
    report = summarize(lib, xs, insts, ops)
    lib.stats = report
    lib.save(args.out)
    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / "invention.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["summary"], indent=1), flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


def _fmt_atom(a):
    return f"{a[0]}({', '.join(a[1])})"


def summarize(lib, xs, insts, ops) -> dict:
    seg = {"grasp_err": [], "release_err": [], "missed": 0, "extra": 0}
    for x in xs:
        e = x["seg_eval"]
        if not e:
            continue
        for key_t, key_d, name in (
            ("teacher_close", "detected_grasp", "grasp_err"),
            ("teacher_release", "detected_release", "release_err"),
        ):
            tt, dd = e[key_t], e[key_d]
            seg["missed"] += max(0, len(tt) - len(dd))
            seg["extra"] += max(0, len(dd) - len(tt))
            for t in tt:
                if dd:
                    seg[name].append(min(dd, key=lambda d: abs(d - t)) - t)
    segs = {
        k: (float(np.median(v)) if v else None, float(np.percentile(np.abs(v), 95)) if v else None)
        for k, v in seg.items()
        if isinstance(v, list)
    }
    rel = [
        {
            "name": p.name,
            "family": p.family,
            "ref": p.ref_class,
            "classes": sorted(p.classes),
            "n": p.n,
            "sources": p.sources,
            "mean": np.round(p.mean, 4).tolist(),
            "std": np.round(np.sqrt(np.diag(p.cov)), 4).tolist(),
        }
        for p in lib.relations
    ]
    gr = [
        {
            "name": p.name,
            "family": p.family,
            "classes": sorted(p.classes),
            "n": p.n,
            "mean": np.round(p.mean, 4).tolist(),
        }
        for p in lib.grasps
    ]
    opsj = [
        {
            "name": o.name,
            "params": {v: sorted(c) for v, c in o.param_classes.items()},
            "pre": sorted(_fmt_atom(a) for a in o.pre),
            "add": sorted(_fmt_atom(a) for a in o.add),
            "del": sorted(_fmt_atom(a) for a in o.delete),
            "n": o.n,
            "sources": o.sources,
            "skill": None
            if o.skill is None
            else {
                "certificate": o.skill.certificate,
                "K": len(o.skill.w),
                "end_spread": o.skill.end_spread,
                "fit_rmse": o.skill.fit_rmse,
            },
            "gripper": o.gripper,
        }
        for o in lib.operators
    ]
    return {
        "summary": {
            "episodes": len(xs),
            "events": sum(len(x["events"]) for x in xs),
            "relations": len(lib.relations),
            "grasp_modes": len(lib.grasps),
            "operators": len(lib.operators),
            "operators_unfit": len(ops) - len(lib.operators),
            "instances": len(insts),
            "segmentation_vs_teacher_frames(median, p95 abs)": segs,
            "missed_events": seg["missed"],
            "extra_events": seg["extra"],
        },
        "relations": rel,
        "grasps": gr,
        "operators": opsj,
    }


if __name__ == "__main__":
    main()
