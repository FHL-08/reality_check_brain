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
    Library,
    Operator,
    RelPredicate,
    _bic_gmm,
    _resolution_floor,
    chordal_mean,
    class_model,
    feature_jacobian_cov,
    inv,
    rel_feature,
    T_of,
)
from brain.symskill.segmentation import GripperModel, segment, support

FIXTURE = "fixture"


@dataclass
class Event:
    episode_id: str
    o_int: str
    t_a: int  # approach start (retreat apex of the previous event, or 0)
    t_g: int  # grasp (holding starts)
    t_m: int  # transport apex (object carried, off every support)
    t_r: int  # release
    t_e: int  # retreat apex (part released and at rest, gripper away)


def _apex(z: np.ndarray, a: int, b: int) -> int:
    b = max(a, min(b, len(z) - 1))
    return int(a + np.argmax(z[a:b + 1]))


def episode_events(ep, gm: GripperModel) -> list[Event]:
    segs = segment(ep, gm)
    motions = [s for s in segs if s.kind == "motion" and s.o_int is not None and s.t1 - s.t0 >= 2]
    z = ep.tcp[0][:, 2]
    out, prev_r = [], None
    for k, s in enumerate(motions):
        nxt = motions[k + 1].t0 if k + 1 < len(motions) else ep.T - 1
        t_a = 0 if prev_r is None else _apex(z, prev_r, s.t0)
        out.append(Event(ep.episode_id, s.o_int, t_a, s.t0, _apex(z, s.t0, s.t1), s.t1, _apex(z, s.t1, nxt)))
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
        out.append(RelRecord(ep.episode_id, _source(ep), t, name, tr.mesh_id, cm.family, ref, ref_class,
                             T_ref, _pose(ep, name, t), cov))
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
    return f, feature_jacobian_cov(r.cov, len(f))


def invent_relations(records, R0, plane_z) -> list[RelPredicate]:
    preds: list[RelPredicate] = []
    groups: dict[tuple, list] = {}
    for r in records:
        groups.setdefault((r.family, r.ref_class), []).append(r)
    for (family, ref_class), group in sorted(groups.items()):
        X = np.array([featurize(r, R0, plane_z)[0] for r in group])
        floor = _resolution_floor(X)
        gmm = _bic_gmm(X)
        lab = gmm.predict(X)
        for k in range(gmm.n_components):
            idx = np.flatnonzero(lab == k)
            if len(idx) == 0:
                continue
            preds.append(RelPredicate(
                name="", family=family, ref_class=ref_class,
                classes=frozenset(group[i].mesh_id for i in idx),
                mean=X[idx].mean(axis=0),
                cov=(np.cov(X[idx].T) if len(idx) > X.shape[1] else gmm.covariances_[k]) + floor * np.eye(X.shape[1]),
                R0=R0.get((family, ref_class)), n=len(idx),
                sources=dict(Counter(group[i].source for i in idx))))
    preds.sort(key=lambda p: (p.family, p.ref_class, -p.n))
    for i, p in enumerate(preds):
        p.name = f"R{i}"
    return preds


def classify_relation(lib_rel: list[RelPredicate], family, ref_class, mesh_id, f, meas_cov) -> str | None:
    """Most likely invented relation for a feature (Gaussian likelihood x support), within the
    chi-square gate; predicates observed for a single class apply to that class only."""
    best, best_ll = None, -np.inf
    for p in lib_rel:
        if p.family != family or p.ref_class != ref_class:
            continue
        if mesh_id not in p.classes and len(p.classes) < 2:
            continue
        m2 = p.maha2(f, meas_cov)
        if m2 > p.gate():
            continue
        S = p.cov + meas_cov
        ll = math.log(p.n) - 0.5 * (m2 + np.linalg.slogdet(S)[1])
        if ll > best_ll:
            best, best_ll = p.name, ll
    return best


# ---------------------------------------------------------------- grasps

def grasp_record(ep, ev: Event):
    tr = ep.objects[ev.o_int]
    return tr.mesh_id, inv(_tcp(ep, ev.t_m)) @ _pose(ep, ev.o_int, ev.t_m), tr.cov[ev.t_m]


def invent_grasps(grecs: list, R0g: dict) -> list[GraspPredicate]:
    out = []
    groups: dict[str, list] = {}
    for g in grecs:
        groups.setdefault(class_model(g[1]).family, []).append(g)
    for fam, group in sorted(groups.items()):
        X = np.array([rel_feature(class_model(g[1]), np.eye(4), g[2], R0g[fam]) for g in group])
        floor = _resolution_floor(X)
        gmm = _bic_gmm(X)
        lab = gmm.predict(X)
        for k in range(gmm.n_components):
            idx = np.flatnonzero(lab == k)
            if len(idx) == 0:
                continue
            out.append(GraspPredicate(
                name="", family=fam, classes=frozenset(group[i][1] for i in idx), mean=X[idx].mean(axis=0),
                cov=(np.cov(X[idx].T) if len(idx) > X.shape[1] else gmm.covariances_[k]) + floor * np.eye(6),
                R0=R0g[fam], n=len(idx), sources=dict(Counter(group[i][0] for i in idx))))
    out.sort(key=lambda p: (p.family, -p.n))
    for i, p in enumerate(out):
        p.name = f"H{i}"
    return out


def classify_grasp(grasps, mesh_id, T_tcp_obj, meas_cov=None) -> str | None:
    cm = class_model(mesh_id)
    best, best_ll = None, -np.inf
    for p in grasps:
        if p.family != cm.family or (mesh_id not in p.classes and len(p.classes) < 2):
            continue
        f = rel_feature(cm, np.eye(4), T_tcp_obj, p.R0)
        mc = np.zeros((6, 6)) if meas_cov is None else feature_jacobian_cov(meas_cov, 6)
        m2 = p.maha2(f, mc)
        if m2 > p.gate():
            continue
        ll = math.log(p.n) - 0.5 * (m2 + np.linalg.slogdet(p.cov + mc)[1])
        if ll > best_ll:
            best, best_ll = p.name, ll
    return best


# ---------------------------------------------------------------- abstract states

def abstract_state(ep, t, rels, R0, plane_z, held: str | None = None, held_grasp: str | None = None):
    """Atoms at frame t: one support relation per resting part, the grasp mode of the held part,
    F0 (hand free) when nothing is held. Returns (atoms, supports)."""
    atoms, sup = set(), {}
    for r in relation_records(ep, t, skip={held} if held else set()):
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


def _binding(ep, o, ref, sup) -> tuple[dict, dict]:
    b = {o: "?o"}
    cls = {"?o": ep.objects[o].mesh_id}
    if ref is not None:
        b[ref] = "?r"
        cls["?r"] = TABLE if ref == TABLE else ep.objects[ref].mesh_id
        s = sup.get(ref)
        if ref not in (TABLE,) and s is not None and s not in b:
            b[s] = "?s"
            cls["?s"] = TABLE if s == TABLE else ep.objects[s].mesh_id
    return b, cls


def instances_of(ep, events, rels, grasps, R0, plane_z) -> list[Instance]:
    out = []
    for ev in events:
        mesh, T_tcp_obj, cov = grasp_record(ep, ev)
        g = classify_grasp(grasps, mesh, T_tcp_obj, cov)
        S_a, sup_a = abstract_state(ep, ev.t_a, rels, R0, plane_z)
        S_m, sup_m = abstract_state(ep, ev.t_m, rels, R0, plane_z, held=ev.o_int, held_grasp=g)
        S_e, sup_e = abstract_state(ep, ev.t_e, rels, R0, plane_z)
        r_start, r_end = sup_a.get(ev.o_int), sup_e.get(ev.o_int)
        b, cls = _binding(ep, ev.o_int, r_start, sup_a)
        out.append(Instance("pick", ep.episode_id, _source(ep), b, cls, lift(S_a, b), lift(S_m, b), ev, r_start))
        b, cls = _binding(ep, ev.o_int, r_end, sup_e)
        out.append(Instance("place", ep.episode_id, _source(ep), b, cls, lift(S_m, b), lift(S_e, b), ev, r_end))
    return out


def induce_operators(instances: list[Instance]) -> list[Operator]:
    groups: dict[tuple, list[Instance]] = {}
    for ins in instances:
        add = ins.after - ins.before
        dele = ins.before - ins.after
        if not add:
            continue  # nothing changed symbolically: not an operator instance
        groups.setdefault((ins.kind, add, dele), []).append(ins)
    ops = []
    for (kind, add, dele), group in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        n = len(group)
        cnt = Counter(a for g in group for a in g.before)
        pre = frozenset(a for a, c in cnt.items() if c / n > CONSENSUS) | dele
        params = tuple(sorted({v for a in pre | add | dele for v in a[1]}))
        pclasses = {v: frozenset(g.classes[v] for g in group if v in g.classes) for v in params}
        ops.append(Operator(name="", kind=kind, params=params, param_classes=pclasses, pre=pre, add=add,
                            delete=dele, n=n, sources=dict(Counter(g.source for g in group)),
                            key=(kind, add, dele)))
    for i, op in enumerate(ops):
        op.name = f"{'pick' if op.kind == 'pick' else 'place'}{i}"
    return ops
