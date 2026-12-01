"""Symbol and skill co-invention from demonstrations (SymSkill, arXiv:2510.01661, Sec. IV-V).

Nothing in this module names a relation, an operator or a seat. The only inputs are episodes
(proprioception + perception-contract object tracks, identical for sim and real) and physical
data (part meshes). Everything symbolic is invented:

1. Segmentation at gripper events (segmentation.GripperModel/segment): approach -> grasp ->
   transport -> release -> retreat. The retreat/approach split is the TCP height apex between a
   release and the next grasp (geometry, no constant).
2. Reference objects: at every boundary the manipulated object o_int is related to the object
   that supports it (segmentation.support: the nearest supporting surface below its centroid,
   among every tracked object and the table plane) -- the spatial-proximity reference of the
   paper, computed from geometry only.
3. Predicates: relative poses (reference -> o_int) at every boundary, expressed as
   symmetry-canonical features (the symmetry group of each mesh is measured from the mesh:
   symmetry.analyze_mesh), pooled per (o_int symmetry family, reference class) and clustered
   with a Gaussian mixture whose size is chosen by BIC. Each component is one invented
   predicate R<k>(?o, ?r) with a mean, a covariance and the set of classes it was observed for.
   Grasp modes are invented the same way from the object pose in the TCP frame at grasp time
   (predicates H<k>(?o)); the gripper's free state is the free component of the segmentation
   GMM (predicate F0()).
4. Operators: every demonstrated pick (approach start -> object in transit) and place (object in
   transit -> after release) becomes one instance; instances are grouped by the predicates they
   change, and pre/add/delete lists are the atoms over the operator's parameters that hold (or
   change) in a strict majority of the group's instances (consensus).
5. Skills: one Lyapunov-certified SE(3) LPV-DS per operator in its reference frame
   (lpv_ds.SE3LPVDS): picks in the object frame (TCP -> grasp mode), places in the reference
   frame (object -> predicate pose), retreats in the release frame.

Numerical constants of the method (not task tuning): CHI2_GATE (membership quantile),
BIC_MAX_K (search bound), CONSENSUS (strict majority).
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from brain.symskill.kinematics import quat_xyzw_to_mat

CHI2_GATE = 0.99  # predicate membership: squared Mahalanobis distance within the 99% chi-square quantile
BIC_MAX_K = 16  # largest mixture size searched by BIC
MIN_SUPPORT = 3  # a predicate needs at least this many supporting observations
CONSENSUS = 0.5  # an atom enters an operator when it holds in more than half of its instances
TABLE = "table"


# ---------------------------------------------------------------- SE(3) helpers

def T_of(pos, quat_xyzw) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_mat(np.asarray(quat_xyzw, dtype=np.float64))
    T[:3, 3] = pos
    return T


def inv(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def log_so3(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if math.pi - th < 1e-6:
        # axis from the symmetric part at theta = pi
        B = 0.5 * (R + np.eye(3))
        k = int(np.argmax(np.diag(B)))
        a = B[:, k] / math.sqrt(max(B[k, k], 1e-12))
        return th * a / np.linalg.norm(a)
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    a = w / th
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rot_axis(a, ang) -> np.ndarray:
    return exp_so3(np.asarray(a, dtype=np.float64) / np.linalg.norm(a) * ang)


def chordal_mean(Rs: list[np.ndarray]) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


# ---------------------------------------------------------------- object classes (mesh data)

@dataclass(frozen=True)
class ClassModel:
    mesh_id: str
    family: str  # symmetry signature measured from the mesh, e.g. "SO2", "C6+flip", "C1"
    center: np.ndarray  # symmetry centre (body frame)
    axis: np.ndarray  # symmetry axis (body frame)
    order: int | None  # None = continuous (SO2)
    flip: bool
    L: float  # characteristic length: bounding radius about the centre (m)

    def canonical_R(self, R: np.ndarray, R0: np.ndarray) -> np.ndarray:
        """The symmetric equivalent R·S of R closest to R0 (S in the body symmetry group)."""
        cands = [R]
        if self.flip:
            ref = np.array([1.0, 0.0, 0.0]) if abs(self.axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            perp = np.cross(self.axis, ref)
            cands.append(R @ rot_axis(perp, math.pi))
        best, best_ang = R, np.inf
        a = self.axis
        Ka = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        for C in cands:
            if self.order is None:
                M = R0.T @ C
                A = np.trace(M) - a @ M @ a
                B = np.trace(M @ Ka)
                phis = [math.atan2(B, A)]
            else:
                phis = [2 * math.pi * k / self.order for k in range(self.order)]
            for phi in phis:
                Rc = C @ rot_axis(a, phi)
                ang = float(np.linalg.norm(log_so3(R0.T @ Rc)))
                if ang < best_ang:
                    best, best_ang = Rc, ang
        return best

    def canonical_up(self, up_body: np.ndarray) -> np.ndarray:
        """Symmetry-invariant embedding of a body-frame direction (used for plane references)."""
        u = up_body / np.linalg.norm(up_body)
        a = self.axis
        par = float(u @ a)
        if self.flip:
            par = abs(par)
        perp = u - (u @ a) * a
        r = float(np.linalg.norm(perp))
        if self.order is None:
            return np.array([par, r])
        if self.order == 1:
            return np.array([par, *(perp)])
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(a, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        phi = math.atan2(perp @ e2, perp @ e1) * self.order
        if self.flip:
            # A perpendicular half-turn reflects the azimuth (phi -> 2 alpha - phi). cos(n phi)
            # is invariant for every dihedral flip axis alpha = k pi/n; sin(n phi) changes sign,
            # so carrying it would distinguish two images of the same physical pose.
            return np.array([par, r * math.cos(phi)])
        return np.array([par, r * math.cos(phi), r * math.sin(phi)])


@lru_cache(maxsize=None)
def class_model(mesh_id: str) -> ClassModel:
    from brain.symskill.cell import contact_mesh_path, load_mesh  # noqa: PLC0415
    from brain.symskill.symmetry import analyze_mesh  # noqa: PLC0415

    sym = analyze_mesh(contact_mesh_path(mesh_id))
    verts = np.asarray(load_mesh(mesh_id).vertices)
    L = float(np.linalg.norm(verts - sym.center, axis=1).max())
    fam = "SO2" if sym.order is None else f"C{sym.order}"
    if sym.flip:
        fam += "+flip"
    axis = np.asarray(sym.axis, dtype=np.float64) / np.linalg.norm(sym.axis)
    return ClassModel(mesh_id, fam, np.asarray(sym.center, dtype=np.float64), axis, sym.order, bool(sym.flip), L)


# ---------------------------------------------------------------- relative-pose features

def rel_feature(cm: ClassModel, T_ref: np.ndarray | None, T_obj: np.ndarray, R0: np.ndarray | None,
                plane_z: float | None = None) -> np.ndarray:
    """Symmetry-canonical feature of an object pose relative to a reference (metres).

    Object reference: [centre position in the reference frame (3), L * log(R0^T R_canonical) (3)].
    Plane reference (T_ref None, plane height plane_z): [centre height above the plane,
    L * symmetry-invariant embedding of the plane normal in the body frame] -- the plane is
    symmetric under translations and yaw, so those carry no information."""
    c_world = T_obj[:3, :3] @ cm.center + T_obj[:3, 3]
    if T_ref is None:
        up_body = T_obj[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        return np.concatenate([[c_world[2] - plane_z], cm.L * cm.canonical_up(up_body)])
    T_rel = inv(T_ref) @ T_obj
    p = T_rel[:3, :3] @ cm.center + T_rel[:3, 3]
    Rc = cm.canonical_R(T_rel[:3, :3], R0)
    return np.concatenate([p, cm.L * log_so3(R0.T @ Rc)])


def feature_jacobian_cov(cov6: np.ndarray, feat_dim: int, length_scale: float = 1.0) -> np.ndarray:
    """Measurement covariance of a feature from a 6x6 pose covariance [dp, dtheta] (first-order:
    position block maps to the position/height entries; the rotation block is scaled into the
    orientation entries by their own magnitude). Zero for noiseless (sim) tracks."""
    out = np.zeros((feat_dim, feat_dim))
    ls2 = float(length_scale) ** 2  # features carry L * rotation, so their covariance carries L^2
    if feat_dim == 6:
        out[:3, :3] = cov6[:3, :3]
        out[3:, 3:] = cov6[3:, 3:] * ls2
    else:
        out[0, 0] = cov6[2, 2]
        rot_var = float(np.trace(cov6[3:, 3:])) / 3.0
        out[1:, 1:] = rot_var * ls2 * np.eye(feat_dim - 1)
    return out


# ---------------------------------------------------------------- predicates

def _sub(p, meas_cov):
    i = p.dims
    S = p.cov[np.ix_(i, i)]
    if meas_cov is not None:
        S = S + np.asarray(meas_cov)[np.ix_(i, i)]
    return i, S


def _maha2(p, f, meas_cov) -> float:
    i, S = _sub(p, meas_cov)
    d = np.asarray(f)[i] - p.mean[i]
    return float(d @ np.linalg.solve(S, d))


def _logdet(p, meas_cov) -> float:
    return float(np.linalg.slogdet(_sub(p, meas_cov)[1])[1])


def active_dims(X: np.ndarray) -> np.ndarray:
    """Feature entries that vary across the group (relative to the largest spread): entries that
    are structurally constant, e.g. rotation about a continuous symmetry axis, carry no
    information and are left out."""
    sd = X.std(axis=0)
    return np.flatnonzero(sd > 1e-9 * max(float(sd.max()), 1e-12))


@dataclass
class RelPredicate:
    name: str
    family: str  # o_int symmetry family
    ref_class: str  # reference mesh class or "table"
    classes: frozenset  # o_int classes observed in it
    mean: np.ndarray
    cov: np.ndarray
    R0: np.ndarray | None  # canonical frame of the orientation entries (object refs)
    n: int
    sources: dict  # provenance counts of supporting samples (e.g. {"sim": 120, "real": 4})
    dims: np.ndarray = None  # feature entries that vary in the data (structurally constant ones dropped)

    def maha2(self, f: np.ndarray, meas_cov: np.ndarray | None = None) -> float:
        return _maha2(self, f, meas_cov)

    def logdet(self, meas_cov=None) -> float:
        return _logdet(self, meas_cov)

    def gate(self) -> float:
        return float(chi2.ppf(CHI2_GATE, len(self.dims)))


@dataclass
class GraspPredicate:
    name: str
    family: str
    classes: frozenset
    mean: np.ndarray  # feature of the object pose in the TCP frame
    cov: np.ndarray
    R0: np.ndarray
    n: int
    sources: dict
    dims: np.ndarray = None

    def maha2(self, f, meas_cov=None) -> float:
        return _maha2(self, f, meas_cov)

    def logdet(self, meas_cov=None) -> float:
        return _logdet(self, meas_cov)

    def gate(self) -> float:
        return float(chi2.ppf(CHI2_GATE, len(self.dims)))


def _gaussian_logpdf_noise(X, mu, cov, S):
    """log N(x_i; mu, cov + S_i): the likelihood of noisy observations of one latent component."""
    d = X.shape[1]
    out = np.empty(len(X))
    for i, x in enumerate(X):
        C = cov + (S[i] if S is not None else 0.0)
        sign, ld = np.linalg.slogdet(C)
        if sign <= 0:
            return np.full(len(X), -np.inf)
        z = x - mu
        out[i] = -0.5 * (z @ np.linalg.solve(C, z) + ld + d * math.log(2 * math.pi))
    return out


def _het_gmm(X, S, k: int, seed: int = 0):
    """EM for a mixture observed through heteroscedastic measurement noise.

    Model: x_i | z_i=k ~ N(mu_k, C_k + S_i). The latent component covariance C_k is the
    covariance of the physical relation; the measured spread C_k + S_i is what the data show.
    This is the same convolution used at classification time, so uncertain (real) tracks widen
    their component instead of becoming spuriously precise evidence."""
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415

    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    S = np.zeros((n, d, d)) if S is None else np.asarray(S, dtype=np.float64)
    init = GaussianMixture(k, covariance_type="full", reg_covar=1e-9, n_init=2, random_state=seed).fit(X)
    mu, C, w = init.means_.copy(), init.covariances_.copy(), init.weights_.copy()
    ll_old, resp = -np.inf, None
    floor = 1e-10 * np.eye(d)
    for _it in range(100):
        lp = np.empty((n, k))
        for j in range(k):
            lp[:, j] = math.log(max(w[j], 1e-300)) + _gaussian_logpdf_noise(X, mu[j], C[j] + floor, S)
        lp -= lp.max(axis=1, keepdims=True)
        resp = np.exp(lp)
        resp /= resp.sum(axis=1, keepdims=True)
        nk = resp.sum(axis=0) + 1e-12
        w = nk / n
        ll = float(np.log(resp + 1e-300).sum())  # responsibility-weighted bound; BIC uses observed ll below
        for j in range(k):
            mu[j] = resp[:, j] @ X / nk[j]
            Y = X - mu[j]
            obs = (resp[:, j, None, None] * np.einsum("ni,nj->nij", Y, Y)).sum(axis=0) / nk[j]
            noise = (resp[:, j, None, None] * S).sum(axis=0) / nk[j]
            Cj = obs - noise  # deconvolve measurement noise: latent physical spread
            val, vec = np.linalg.eigh(0.5 * (Cj + Cj.T))
            C[j] = vec @ np.diag(np.maximum(val, 1e-10)) @ vec.T
        # observed-data log-likelihood (not the EM bound) for convergence and BIC
        obs_ll = np.empty((n, k))
        for j in range(k):
            obs_ll[:, j] = math.log(max(w[j], 1e-300)) + _gaussian_logpdf_noise(X, mu[j], C[j] + floor, S)
        ll = float(np.logaddexp.reduce(obs_ll, axis=1).sum()) if hasattr(np, "logaddexp") else ll_old
        m = obs_ll.max(axis=1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(obs_ll - m).sum(axis=1))).sum())
        if ll - ll_old < 1e-7 * max(1.0, abs(ll)):
            break
        ll_old = ll
    df = (k - 1) + k * d + k * d * (d + 1) / 2
    bic = -2 * ll_old + df * math.log(n)
    lab = resp.argmax(axis=1)
    return lab, bic, (w, mu, C)


def mixture_clusters(X: np.ndarray, meas_covs: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Predicate clusters: labels of a full-covariance Gaussian mixture whose size is chosen by
    BIC (1..BIC_MAX_K, stopping after three consecutive BIC rises). `meas_covs[i]` is the
    covariance of observation i; it enters both assignment and component covariance (never
    silently discarded), so noisy tracks cannot masquerade as tight physical evidence.
    Components with fewer than MIN_SUPPORT members are not predicates (label -1)."""
    X = np.asarray(X, dtype=np.float64)
    noiseless = meas_covs is None or not np.any(np.asarray(meas_covs) != 0.0)
    best, best_bic, rises, prev = None, np.inf, 0, np.inf
    for k in range(1, min(BIC_MAX_K, len(X)) + 1):
        if noiseless:
            from sklearn.mixture import GaussianMixture  # noqa: PLC0415

            g = GaussianMixture(k, covariance_type="full", reg_covar=1e-10, n_init=3, random_state=seed).fit(X)
            lab, b = g.predict(X), g.bic(X)
        else:
            lab, b, _model = _het_gmm(X, meas_covs, k, seed)
        if b < best_bic:
            best, best_bic = lab, b
        rises = rises + 1 if b > prev else 0
        prev = b
        if rises >= 3:
            break
    lab = np.array(best, copy=True)
    for k in sorted(set(lab)):
        if np.sum(lab == k) < MIN_SUPPORT:
            lab[lab == k] = -1
    return lab


def nn_spacings(X: np.ndarray) -> np.ndarray:
    """Positive nearest-neighbour distances within one feature group."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    if len(X) < 2:
        return np.zeros(0)
    d, _ = cKDTree(X).query(X, k=2)
    nn = d[:, 1]
    return nn[nn > 0]


def resolution_floor(groups: list[np.ndarray]) -> float:
    """Variance floor for every predicate: the squared median nearest-neighbour spacing pooled
    over all feature groups -- the finest distinction the demonstrations resolve. Groups of
    exactly repeated rests (a nut flat on the table) would otherwise give zero-width predicates."""
    nn = np.concatenate([nn_spacings(X) for X in groups] + [np.zeros(0)])
    return float(np.median(nn) ** 2) if len(nn) else 0.0


@dataclass
class Sample:
    """One relational observation at a segment boundary."""

    episode_id: str
    source: str  # provenance (sim/real); reported, never branched on
    family: str
    mesh_id: str
    ref_class: str
    feature: np.ndarray
    meas_cov: np.ndarray
    T_ref: np.ndarray | None
    T_obj: np.ndarray


def invent_relations(samples: list[Sample]) -> list[RelPredicate]:
    preds: list[RelPredicate] = []
    groups: dict[tuple, list[Sample]] = {}
    for s in samples:
        groups.setdefault((s.family, s.ref_class), []).append(s)
    for (family, ref_class), group in sorted(groups.items()):
        X = np.array([s.feature for s in group])
        floor = _resolution_floor(X)
        gmm = _bic_gmm(X)
        lab = gmm.predict(X)
        R0 = getattr(group[0], "_R0", None)
        for k in range(gmm.n_components):
            idx = np.flatnonzero(lab == k)
            if len(idx) == 0:
                continue
            cov = gmm.covariances_[k] + floor * np.eye(X.shape[1])
            srcs: dict[str, int] = {}
            for i in idx:
                srcs[group[i].source] = srcs.get(group[i].source, 0) + 1
            preds.append(RelPredicate(
                name="", family=family, ref_class=ref_class,
                classes=frozenset(group[i].mesh_id for i in idx), mean=gmm.means_[k], cov=cov,
                R0=R0, n=len(idx), sources=srcs))
    for i, p in enumerate(sorted(preds, key=lambda p: (p.family, p.ref_class, -p.n))):
        p.name = f"R{i}"
    return sorted(preds, key=lambda p: p.name)


# ---------------------------------------------------------------- library

@dataclass
class Operator:
    name: str
    kind: str  # "pick" | "place" (which gripper event the operator ends with)
    params: tuple  # parameter variables, e.g. ("?o", "?r", "?s")
    param_classes: dict  # variable -> frozenset of mesh classes observed (or {"table"})
    pre: frozenset  # atoms over variables: (predicate_name, (vars...))
    add: frozenset
    delete: frozenset
    n: int
    sources: dict
    skill: object = None  # lpv_ds.SE3LPVDS
    retreat: object = None  # lpv_ds.SE3LPVDS (place operators)
    gripper: dict = field(default_factory=dict)  # learned gripper commands (preshape/close/release)
    approach: np.ndarray | None = None  # demonstrated world-frame TCP approach axis at the skill's end (unit)
    key: tuple = ()  # (pred changed...) identity used to group instances


@dataclass
class Library:
    gripper_model: object  # segmentation.GripperModel
    relations: list[RelPredicate]
    grasps: list[GraspPredicate]
    operators: list[Operator]
    R0: dict  # (family, ref_class) -> canonical rotation; ("grasp", family) -> canonical rotation
    stats: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: str | Path) -> "Library":
        with open(path, "rb") as f:
            return pickle.load(f)

    def relation(self, name) -> RelPredicate:
        return next(p for p in self.relations if p.name == name)
