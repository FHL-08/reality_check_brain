"""Co-invention pipeline: episodes -> invented predicates, operators and LPV-DS skills.

Reads only Episode arrays and perception-contract tracks (sim ground truth and real estimates go
through the same contract and the same code; `source` is carried for reporting only).
See invention.py for the method and its constants.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from brain.symskill.cell import table_top_z_base
from brain.symskill.invention import (
    CONSENSUS,
    TABLE,
    GraspPredicate,
    Operator,
    RelPredicate,
    T_of,
    active_dims,
    chordal_mean,
    class_model,
    feature_jacobian_cov,
    inv,
    mixture_clusters,
    rel_feature,
)
from brain.symskill.segmentation import GripperModel, segment, support
from brain.symskill.skills import FRAME_ARGS

FIXTURE = "fixture"
NUMERICAL_ZERO_VAR = 1e-20  # m^2 (std 0.1 nm): float round-off, not a physical spread


@dataclass
class Event:
    episode_id: str
    o_int: str
    t_a: int  # approach start (retreat apex of the previous event, or 0)
    t_g: int  # grasp (holding starts)
    t_m: int  # lift-off: the part has left its start support (pick done, transport starts)
    t_r: int  # release
    t_e: int  # retreat apex (gripper away from the released part)
    t_s: int = -1  # settled: the place's after-state (>= t_e and >= two gripper-settle times after release)


def _apex(z: np.ndarray, a: int, b: int) -> int:
    b = max(a, min(b, len(z) - 1))
    return int(a + np.argmax(z[a : b + 1]))


def _gap(ep, o_int: str, ref: str, t: int) -> float:
    """Surface gap (m) between o_int and its support `ref` (an object or the table plane) at t."""
    from scipy.spatial import cKDTree

    from brain.symskill.segmentation import _posed_samples

    tr = ep.objects[o_int]
    own = _posed_samples(tr.mesh_id, tr.pos[t], tr.quat_xyzw[t])
    if ref == TABLE:
        return float(own[:, 2].min() - table_top_z_base())
    o = ep.objects[ref]
    return float(cKDTree(_posed_samples(o.mesh_id, o.pos[t], o.quat_xyzw[t])).query(own)[0].min())


def _lift_off(ep, o_int: str, t_g: int, t_r: int) -> int:
    """First frame after the grasp at which the part has left its start support by more than the
    geometric resolution of the surface sampling that measured the gap; the transport apex if it
    never does. The resolution is derived from mesh area and sample count, not a servo constant."""
    from brain.symskill.segmentation import surface_sample_resolution

    ref = support(ep, o_int, max(t_g - 1, 0))
    g0 = _gap(ep, o_int, ref, max(t_g - 1, 0))
    res = surface_sample_resolution(ep.objects[o_int].mesh_id)
    if ref != TABLE:
        res += surface_sample_resolution(ep.objects[ref].mesh_id)
    for t in range(t_g, t_r + 1):
        if _gap(ep, o_int, ref, t) - g0 > res:
            return t
    return _apex(ep.tcp[0][:, 2], t_g, t_r)


def episode_events(ep, gm: GripperModel) -> list[Event]:
    segs = segment(ep, gm)
    motions = [s for s in segs if s.kind == "motion" and s.o_int is not None and s.t1 - s.t0 >= 2]
    z = ep.tcp[0][:, 2]
    out, prev_r = [], None
    for k, s in enumerate(motions):
        nxt = motions[k + 1].t0 if k + 1 < len(motions) else ep.T - 1
        t_a = 0 if prev_r is None else _apex(z, prev_r, s.t0)
        t_e = _apex(z, s.t1, nxt)
        t_s = max(t_e, min(s.t1 + 2 * gm.settle_frames, nxt))
        out.append(
            Event(ep.episode_id, s.o_int, t_a, s.t0, _lift_off(ep, s.o_int, s.t0, s.t1), s.t1, t_e, t_s)
        )
        prev_r = s.t1
    return out


def _pose(ep, name, t) -> np.ndarray:
    tr = ep.objects[name]
    return T_of(tr.pos[t], tr.quat_xyzw[t])


def _tcp(ep, t) -> np.ndarray:
    p, q = ep.tcp
    return T_of(p[t], q[t])


@dataclass
class RelRecord:
    episode_id: str
    source: str
    t: int
    obj: str
    mesh_id: str
    family: str
    ref: str
    ref_class: str
    T_ref: np.ndarray | None
    T_obj: np.ndarray
    cov: np.ndarray  # 6x6 combined pose covariance (object + reference)


def _source(ep) -> str:
    return ep.source.split(":")[0]


def relation_records(ep, t: int, skip: set) -> list[RelRecord]:
    """The support relation of every tracked part at frame t (the fixture is a reference only)."""
    out = []
    for name, tr in ep.objects.items():
        if name in skip or tr.mesh_id == FIXTURE or not tr.valid[t]:
            continue
        ref = support(ep, name, t)
        if ref is None:
            continue
        cm = class_model(tr.mesh_id)
        if ref == TABLE:
            T_ref, ref_class, cov = None, TABLE, tr.cov[t]
        else:
            T_ref, ref_class = _pose(ep, ref, t), ep.objects[ref].mesh_id
            cov = tr.cov[t] + ep.objects[ref].cov[t]
        out.append(
            RelRecord(
                ep.episode_id,
                _source(ep),
                t,
                name,
                tr.mesh_id,
                cm.family,
                ref,
                ref_class,
                T_ref,
                _pose(ep, name, t),
                cov,
            )
        )
    return out


def canonical_frames(records: list[RelRecord]) -> dict:
    """R0 per (family, ref_class): iterated chordal mean of symmetry-canonicalised relative
    rotations (object references only)."""
    R0 = {}
    groups: dict[tuple, list[RelRecord]] = {}
    for r in records:
        if r.T_ref is not None:
            groups.setdefault((r.family, r.ref_class), []).append(r)
    for key, group in groups.items():
        cm0 = class_model(group[0].mesh_id)
        rels = [(inv(r.T_ref) @ r.T_obj)[:3, :3] for r in group]
        R = rels[0]
        for _ in range(4):
            R = chordal_mean([cm0.canonical_R(Rr, R) for Rr in rels])
        R0[key] = R
    return R0


def featurize(r: RelRecord, R0: dict, plane_z: float) -> tuple[np.ndarray, np.ndarray]:
    cm = class_model(r.mesh_id)
    f = rel_feature(cm, r.T_ref, r.T_obj, R0.get((r.family, r.ref_class)), plane_z)
    return f, feature_jacobian_cov(r.cov, len(f), cm.L)


def _clusters_to_predicates(groups_X: dict, make) -> list:
    """Density clusters per group -> Gaussian summaries. `groups_X[key] = (features,
    measurement covariances)`; measurement noise enters the mixture and is deconvolved from the
    latent predicate covariance. The covariance floor is the median positive within-cluster
    variance pooled over every cluster of every group: the typical spread of a demonstrated
    relation (exactly repeated rests would otherwise give zero-width predicates)."""
    found = []
    for key, (X, MC) in sorted(groups_X.items()):
        dims = active_dims(X)
        if len(X) < len(dims) + 2:
            continue  # too few observations for a covariance: no predicate
        mdim = np.asarray(MC)[:, dims][:, :, dims] if MC is not None else None
        lab = mixture_clusters(X[:, dims], mdim)
        for k in sorted(set(lab) - {-1}):
            found.append((key, dims, np.flatnonzero(lab == k)))
    var = [np.var(groups_X[key][0][np.ix_(idx, dims)], axis=0) for key, dims, idx in found]
    pos = np.concatenate([*var, np.zeros(0)])
    pos = pos[pos > NUMERICAL_ZERO_VAR]
    floor = float(np.median(pos)) if len(pos) else NUMERICAL_ZERO_VAR
    out = []
    for key, dims, idx in found:
        X, MC = groups_X[key]
        cov = np.zeros((X.shape[1], X.shape[1]))
        obs = np.atleast_2d(np.cov(X[np.ix_(idx, dims)].T, bias=True))
        noise = np.mean([MC[i][np.ix_(dims, dims)] for i in idx], axis=0) if MC is not None else 0.0
        latent = obs - noise  # physical spread, with measurement covariance deconvolved
        val, vec = np.linalg.eigh(0.5 * (latent + latent.T))
        latent = vec @ np.diag(np.maximum(val, 0.0)) @ vec.T
        cov[np.ix_(dims, dims)] = latent + floor * np.eye(len(dims))
        out.append(make(key, idx, X[idx].mean(axis=0), cov, dims))
    return out


def invent_relations(records, R0, plane_z) -> list[RelPredicate]:
    groups: dict[tuple, list] = {}
    for r in records:
        groups.setdefault((r.family, r.ref_class), []).append(r)
    feats = {
        k: (
            np.array([featurize(r, R0, plane_z)[0] for r in g]),
            np.array([featurize(r, R0, plane_z)[1] for r in g]),
        )
        for k, g in groups.items()
    }

    def make(key, idx, mean, cov, dims):
        g = groups[key]
        return RelPredicate(
            name="",
            family=key[0],
            ref_class=key[1],
            classes=frozenset(g[i].mesh_id for i in idx),
            mean=mean,
            cov=cov,
            R0=R0.get(key),
            n=len(idx),
            sources=dict(Counter(g[i].source for i in idx)),
            dims=dims,
        )

    preds = _clusters_to_predicates(feats, make)
    preds.sort(key=lambda p: (p.family, p.ref_class, -p.n))
    for i, p in enumerate(preds):
        p.name = f"R{i}"
    return preds


def _nearest_unambiguous(cands: list, f: np.ndarray, meas_cov) -> str | None:
    """The maximum-likelihood predicate among `cands` (same family and reference), accepted when
    the feature is inside its chi-square gate or, failing that, inside its Voronoi cell with margin:
    closer to its mean than half the distance from that mean to the nearest other predicate mean
    of the group (on its active entries). Tight sim-demonstrated clusters must still recognise the
    robot's own, slightly different outcomes; distinct seats stay distinct."""
    if not cands:
        return None
    lls = [math.log(p.n) - 0.5 * (p.maha2(f, meas_cov) + p.logdet(meas_cov)) for p in cands]
    best = cands[int(np.argmax(lls))]
    if best.maha2(f, meas_cov) <= best.gate():
        return best.name
    d = float(np.linalg.norm((f - best.mean)[best.dims]))
    others = [float(np.linalg.norm((q.mean - best.mean)[best.dims])) for q in cands if q is not best]
    if others and d < 0.5 * min(others):
        return best.name
    return None


def classify_relation(lib_rel: list[RelPredicate], family, ref_class, mesh_id, f, meas_cov) -> str | None:
    """The invented relation of a feature (see _nearest_unambiguous). A relation applies to every
    class of the symmetry family it was invented for: geometry, not the class label, decides."""
    return _nearest_unambiguous(
        [p for p in lib_rel if p.family == family and p.ref_class == ref_class], f, meas_cov
    )


# ---------------------------------------------------------------- grasps


def grasp_record(ep, ev: Event):
    tr = ep.objects[ev.o_int]
    return tr.mesh_id, inv(_tcp(ep, ev.t_m)) @ _pose(ep, ev.o_int, ev.t_m), tr.cov[ev.t_m]


def invent_grasps(grecs: list, R0g: dict) -> list[GraspPredicate]:
    groups: dict[str, list] = {}
    for g in grecs:
        groups.setdefault(class_model(g[1]).family, []).append(g)
    feats = {
        f: (
            np.array([rel_feature(class_model(g[1]), np.eye(4), g[2], R0g[f]) for g in grp]),
            np.array(
                [
                    feature_jacobian_cov(g[3], 6, class_model(g[1]).L) if len(g) > 3 else np.zeros((6, 6))
                    for g in grp
                ]
            ),
        )
        for f, grp in groups.items()
    }

    def make(fam, idx, mean, cov, dims):
        g = groups[fam]
        return GraspPredicate(
            name="",
            family=fam,
            classes=frozenset(g[i][1] for i in idx),
            mean=mean,
            cov=cov,
            R0=R0g[fam],
            n=len(idx),
            sources=dict(Counter(g[i][0] for i in idx)),
            dims=dims,
        )

    out = _clusters_to_predicates(feats, make)
    out.sort(key=lambda p: (p.family, -p.n))
    for i, p in enumerate(out):
        p.name = f"H{i}"
    return out


def classify_grasp(grasps, mesh_id, T_tcp_obj, meas_cov=None) -> str | None:
    cm = class_model(mesh_id)
    cands = [p for p in grasps if p.family == cm.family]
    if not cands:
        return None
    f = rel_feature(cm, np.eye(4), T_tcp_obj, cands[0].R0)
    mc = np.zeros((6, 6)) if meas_cov is None else feature_jacobian_cov(meas_cov, 6, cm.L)
    return _nearest_unambiguous(cands, f, mc)


# ---------------------------------------------------------------- abstract states


def state_from_records(records, rels, R0, plane_z, held: str | None = None, held_grasp: str | None = None):
    """Atoms from one frame's relation records: one support relation per resting part, the grasp
    mode of the held part, F0 (hand free) when nothing is held. Returns (atoms, supports)."""
    atoms, sup = set(), {}
    for r in records:
        if r.obj == held:
            continue
        if r.T_ref is not None and (r.family, r.ref_class) not in R0:
            sup[r.obj] = r.ref
            continue  # a pair never observed in the demonstrations: no invented relation applies
        f, c = featurize(r, R0, plane_z)
        name = classify_relation(rels, r.family, r.ref_class, r.mesh_id, f, c)
        sup[r.obj] = r.ref
        if name is not None:
            atoms.add((name, (r.obj, r.ref)))
    if held is None:
        atoms.add(("F0", ()))
    elif held_grasp is not None:
        atoms.add((held_grasp, (held,)))
    return frozenset(atoms), sup


def lift(atoms, binding: dict) -> frozenset:
    """Atoms whose arguments are all bound, rewritten over the operator variables."""
    out = set()
    for name, args in atoms:
        if all(a in binding for a in args):
            out.add((name, tuple(binding[a] for a in args)))
    return frozenset(out)


@dataclass
class Instance:
    kind: str
    episode_id: str
    source: str
    binding: dict  # instance -> variable
    classes: dict  # variable -> mesh class
    before: frozenset  # lifted
    after: frozenset
    ev: Event
    ref_end: str | None


def _binding(classes: dict, o, ref, sup) -> tuple[dict, dict]:
    """Operator variables: ?o the manipulated part, ?r its reference, ?s the reference's own
    support when the reference is itself a part (classes: instance -> mesh class)."""
    b = {o: "?o"}
    cls = {"?o": classes[o]}
    if ref is not None:
        b[ref] = "?r"
        cls["?r"] = classes.get(ref, TABLE)
        s = sup.get(ref)
        if ref != TABLE and s is not None and s not in b:
            b[s] = "?s"
            cls["?s"] = classes.get(s, TABLE)
    return b, cls


def instances_of(x: dict, rels, grasps, R0, plane_z) -> list[Instance]:
    """Pick and place instances of one extracted episode (see scripts/symskill_learn.extract)."""
    out = []
    for k, ev in enumerate(x["events"]):
        mesh, T_tcp_obj, cov = x["grasps"][k]
        g = classify_grasp(grasps, mesh, T_tcp_obj, cov)
        if g is None:
            continue  # the held part fits no grasp mode: the transition has no symbolic explanation
        S_a, sup_a = state_from_records(x["records"][ev.t_a], rels, R0, plane_z)
        S_m, _sup_m = state_from_records(x["records"][ev.t_m], rels, R0, plane_z, held=ev.o_int, held_grasp=g)
        S_e, sup_e = state_from_records(x["records"][ev.t_s], rels, R0, plane_z)
        r_start, r_end = sup_a.get(ev.o_int), sup_e.get(ev.o_int)
        if r_start is not None:  # no identified reference: the event cannot ground an operator
            b, cls = _binding(x["classes"], ev.o_int, r_start, sup_a)
            out.append(
                Instance(
                    "pick", x["episode_id"], x["source"], b, cls, lift(S_a, b), lift(S_m, b), ev, r_start
                )
            )
        if r_end is not None:
            b, cls = _binding(x["classes"], ev.o_int, r_end, sup_e)
            out.append(
                Instance("place", x["episode_id"], x["source"], b, cls, lift(S_m, b), lift(S_e, b), ev, r_end)
            )
    return out


def induce_operators(instances: list[Instance]) -> list[Operator]:
    groups: dict[tuple, list[Instance]] = {}
    for ins in instances:
        add = ins.after - ins.before
        if not add:
            continue  # nothing changed symbolically: not an operator instance
        # Equivalent transitions are pooled by what they achieve plus their core object/reference
        # deletion. Context involving other objects is incidental; the manipulated part's support
        # and grasp are not -- without them the operator would lose the physical situation its
        # skill was demonstrated in. Exact whole-state equality otherwise fragments one transition
        # into dozens of one- or two-instance operators.
        dele = ins.before - ins.after
        core_dele = frozenset(a for a in dele if "?o" in a[1] or "?r" in a[1])
        groups.setdefault((ins.kind, add, core_dele), []).append(ins)
    ops = []
    for (kind, add, _core), group in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        n = len(group)
        cnt = Counter(a for g in group for a in g.before)
        cntdel = Counter(a for g in group for a in g.before - g.after)
        dele = frozenset(a for a, c in cntdel.items() if c / n > CONSENSUS)
        pre = frozenset(a for a, c in cnt.items() if c / n > CONSENSUS) | dele
        # parameters: every variable of the atoms, plus the skill frame's arguments (skills.FRAME_ARGS)
        params = tuple(sorted({v for a in pre | add | dele for v in a[1]} | set(FRAME_ARGS[kind])))
        pclasses = {v: frozenset(g.classes[v] for g in group if v in g.classes) for v in params}
        ops.append(
            Operator(
                name="",
                kind=kind,
                params=params,
                param_classes=pclasses,
                pre=pre,
                add=add,
                delete=dele,
                n=n,
                sources=dict(Counter(g.source for g in group)),
                key=(kind, add, _core),
            )
        )
    for i, op in enumerate(ops):
        op.name = f"{'pick' if op.kind == 'pick' else 'place'}{i}"
    return ops


def validate_operators(ops: list[Operator]) -> list[str]:
    """Problems that would stop an operator from being planned or executed (empty = publishable):
    every operator must ground on objects of its demonstrated classes, bind its skill frame's
    arguments (skills.FRAME_ARGS), carry a certified skill and gripper commands for its kind."""
    from brain.symskill.lpv_ds import certify
    from brain.symskill.planner import ground

    out = []
    for op in ops:
        missing = [v for v in FRAME_ARGS[op.kind] if v not in op.params]
        if missing:
            out.append(f"{op.name}: skill frame arguments {missing} are not parameters")
        objects = {TABLE: TABLE}  # one table; one object per other parameter, of a demonstrated class
        for v in op.params:
            cls = sorted(op.param_classes.get(v, ()))
            if not cls:
                out.append(f"{op.name}: parameter {v} has no demonstrated class")
            elif cls[0] != TABLE:
                objects[f"{v[1:]}_{cls[0]}"] = cls[0]
        acts = ground([op], objects)
        if not acts:
            out.append(f"{op.name}: does not ground on objects of its own classes")
        elif any(v not in acts[0].args for v in FRAME_ARGS[op.kind]):
            out.append(f"{op.name}: grounded action lacks skill frame arguments")
        if op.skill is None or not certify(op.skill)["ok"]:
            out.append(f"{op.name}: no certified skill")
        if (op.kind == "pick" and "close" not in op.gripper) or (
            op.kind == "place" and "release" not in op.gripper
        ):
            out.append(f"{op.name}: no learned gripper command")
    return out
