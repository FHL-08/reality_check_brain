"""Round 5: fit the measurement model from raw scene records, then score the SERIALIZED scenes.

Groups are seeds; a seed contributes every task scene it has. Truth stays in this file.
  detection    MuJoCo 2-7 frames      retained-peak likelihood with the observed truncation level
  shape        MuJoCo 8-13            local error scales, hierarchical shrinkage estimated from data
  calibration  RTX 14-37 and 44-58    existence, tail scale, axis sets, field (39 groups)
  rtx          RTX 0, 38-43, 59-110   holdout (59 groups)
  mujoco       MuJoCo 0-1, 38-43      holdout across renderers
  held         MuJoCo held bolt       holdout for the hand posterior across asynchronous exposures

uv run --frozen python -m scripts.perception_round5_eval detection OUT   # local, before capture
uv run --frozen modal run -m scripts.modal_perception_round5 --out OUT   # raw records
uv run --frozen python -m scripts.perception_round5_eval fit OUT         # measurement + scores
uv run --frozen python -m scripts.perception_round5_eval install OUT
"""

from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit, logit, logsumexp, softmax
from scipy.stats import beta, chi2

from brain.perception.exposure import stored_intrinsics
from brain.perception.joint_pose import JointPose, detection_features
from brain.perception.keypoint_observations import PARTS, heatmap_pixels
from brain.perception.multicam_fusion import field_features, publish, published_objects
from brain.perception.online_calibration import VIEWS, project_points
from brain.perception.pose_distribution import (axis_components, directed, axis_score, calibrate_object, hierarchy, install,
                                                mixture_logpdf, mixture_sample, quotient_error, reliability_features,
                                                scaled, symmetry, tangent_basis)
from scipy.spatial.transform import Rotation
from brain.perception.scene_contract import Exposure
from brain.perception.visibility import design, knots

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "shape": [("pose_training", range(8, 14))],
    "calibration": [("rtx", [*range(14, 38), *range(44, 59)])],
    "rtx": [("isaac", [0]), ("rtx", [*range(38, 44), *range(59, 111)])],
    "mujoco": [("mujoco", [0, 1]), ("pose_holdout", range(38, 44))],
    "held": [("held", range(200, 261))],
}
LEVEL = .95


def scenes():
    out = []
    for split, sources in SPLITS.items():
        for source, seeds in sources:
            for path in sorted((ROOT/f"out/perception_{source}").glob("*_0_left.npz")):
                if int(path.stem.rsplit("_", 3)[1]) in seeds:
                    out.append((split, path))
    return out


def logistic(X, y, signs=None):
    """Maximum-likelihood logistic regression; `signs` (0, +1, -1 per column) bounds slopes."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    def loss(b):
        t = X@b
        return np.logaddexp(0, t).sum() - t@y, X.T@(expit(t) - y)
    bounds = None if signs is None else [(None, None) if s == 0 else ((0, None) if s > 0 else (None, 0)) for s in signs]
    sol = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x.tolist()


# ---------------------------------------------------------------- detection likelihood (local)
def fit_detection(scene):
    """P(a visible part owns a local maximum) and the logit height of its best maximum."""
    X, has, Xh, height = [], [], [], []
    for p in sorted((ROOT/"out/perception_pose_training").glob("*_0_*.npz")):
        with np.load(p) as f:
            if int(f["seed"]) not in range(2, 8):
                continue
            K, T, labels = stored_intrinsics(f), f["T_wc"], f["labels"]
            hm, reg = scene.kp.maps(f["rgb"])
            prob = hm[:len(PARTS)].max(0)
            y, x = np.nonzero(prob == cv2.dilate(prob, np.ones((3, 3), np.uint8)))
            ij = np.rint(heatmap_pixels(x, y, reg[:2, y, x].T)).astype(int)
            ok = ((ij >= 0) & (ij < [640, 360])).all(1)
            owner = np.zeros(len(ij), int); owner[ok] = labels[ij[ok, 1], ij[ok, 0]]
            for j, (name, P) in enumerate(zip(f["ids"], f["T_wo"], strict=True), 1):
                if not (labels == j).any():
                    continue
                size = np.ptp(scene.objects.cad[name][0], axis=0).max()
                uv, _ = project_points(P[None, :3, 3], T, K)
                z = ((P[:3, 3] - T[:3, 3])@T[:3, :3])[2]
                radius = np.array([.5*np.sqrt(K[0, 0]*K[1, 1])*size/z])
                low, high = np.maximum(uv - radius, 0), np.minimum(uv + radius, [640, 360])
                fraction = np.maximum(high - low, 0).prod(1)/np.maximum((2*radius)**2, 1)
                feat = detection_features(radius, fraction)[0]
                mine = prob[y, x][owner == j]
                X.append(feat); has.append(len(mine) > 0)
                if len(mine):
                    Xh.append(feat); height.append(logit(np.clip(mine.max(), 1e-7, 1-1e-7)))
    Xh, height = np.array(Xh), np.array(height)
    coef, rss, *_ = np.linalg.lstsq(Xh, height, rcond=None)
    sigma = float(np.sqrt(np.sum((height - Xh@coef)**2)/(len(height) - Xh.shape[1])))
    # Visible parts are almost always fully in frame, so in-frame fraction separates the few
    # partial views and drives an unregularised logistic to infinity; it stays in the height model.
    return dict(peak=logistic(np.array(X)[:, :2], has), height=coef.tolist(), height_sigma=sigma,
                counts=dict(visible=len(has), with_peak=int(sum(has))))


# ---------------------------------------------------------------- capture (remote)
def truth_field(estimator, record, arrays, names, poses, rasters, held):
    """Cell labels: 0 occupied by a table-resting truth CAD footprint, 1 observed bare table, 2 unknown."""
    ny, nx = record["grid"]["shape"]; step = np.asarray(record["grid"]["step"]); yaw = record["grid"]["yaw"]
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    xyz = np.asarray(arrays["xyz"])
    owner = -np.ones(ny*nx, int)
    for i, (n, P) in enumerate(zip(names, poses, strict=True)):
        if i == held:
            continue  # carried above the table: off-plane, not a table cell
        verts = estimator.cad[n][0]@P[:3, :3].T + P[:3, 3]
        ij = ((verts[:, :2] - xyz[0, :2])@axes.T)/step
        mask = np.zeros((ny, nx), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(16*ij).astype(np.int32)), 1, shift=4)
        owner[(mask.ravel() > 0) & (owner < 0)] = i
    visible = np.zeros(len(xyz), bool)
    for K, cam, table, labels in rasters:
        uv, front = project_points(xyz, cam, K)
        ij = np.rint(uv).astype(int); inside = front & ((ij >= 0) & (ij < [640, 360])).all(1)
        visible[inside] |= table[ij[inside, 1], ij[inside, 0]].astype(bool) & (labels[ij[inside, 1], ij[inside, 0]] == 0)
    return np.where(owner >= 0, 0, np.where(visible, 1, 2)), owner


def capture(scene, path, root, split):
    frames, obs, rasters, data = [], [], [], {}
    for v in VIEWS:
        with np.load(path.with_name(path.name.removesuffix("left.npz") + v + ".npz")) as f:
            data[v] = {k: f[k] for k in f.files if k not in ("rgb", "z")}
            frame = Exposure(v, f["rgb"], stored_intrinsics(f), f["q"],
                             float(f["opening"]) if "opening" in f else 1., float(f["timestamp"]) if "timestamp" in f else 0.)
            o, _ = scene.observe(path.stem, frame)
            frames.append(frame); obs.append(o)
            rasters.append((frame.K, f["T_wc"], f["table"], f["labels"]))
    window = path.with_name(path.name.replace("_0_left", "_1_left"))
    if "held_index" in data["left"]:
        # Held scenes: the side cameras are calibrated on the same cell's HOME window first.
        obs = []
        for v in VIEWS:
            with np.load(window.with_name(window.name.removesuffix("left.npz") + v + ".npz")) as f:
                obs.append(scene.observe(path.stem + ":calibration", Exposure(
                    v, f["rgb"], stored_intrinsics(f), f["q"], float(f["opening"]), float(f["timestamp"])))[0])
    cal = scene.calibrate(obs, scene.ref.nominal, np.zeros(3))
    record, arrays = scene.raw_scene(frames, cal, path.stem)
    ref = data[record["reference"]]
    names, poses = ref["ids"].tolist(), ref["T_wo"]
    held = int(ref["held_index"]) if "held_index" in ref else None
    labels, owner = truth_field(scene.objects, record, arrays, names, poses, rasters, held)
    truth = dict(seed=int(ref["seed"]), scene=path.stem, split=split, names=names, poses=poses.tolist(),
                 views=[int(sum(bool((data[v]["labels"] == i+1).any()) for v in VIEWS)) for i in range(len(names))],
                 held=held, T_hand_object=ref["T_hand_object"].tolist() if held is not None else None,
                 diameters={k: float(np.ptp(v, axis=0).max()) for k, (v, _) in scene.objects.cad.items()})
    folder = root/split; folder.mkdir(parents=True, exist_ok=True)
    (folder/f"{path.stem}.json").write_text(json.dumps(dict(record=record, truth=truth), allow_nan=False))
    np.savez_compressed(folder/f"{path.stem}.npz", labels=labels, owner=owner, **arrays)
    return record


# ---------------------------------------------------------------- matching and statistics
def rows(root, split):
    out = []
    for p in sorted((root/split).glob("*.json")):
        row = json.loads(p.read_text())
        with np.load(p.with_suffix(".npz")) as f:
            row["arrays"] = {k: f[k] for k in f.files}
        out.append(row)
    return out


def pairs(parts, truth, names=None):
    """One-to-one within 25 mm (evaluation only); exact also requires the class."""
    if not parts or not len(truth):
        return {}
    D = np.linalg.norm(np.array([o["T_world_object"] for o in parts])[:, None, :3, 3] - truth[None, :, :3, 3], axis=-1)
    ok = D <= .025
    if names is not None:
        ok &= np.array([o["class"] for o in parts])[:, None] == np.array(names)[None]
    a, b = linear_sum_assignment(np.where(ok, D, 1. + D.max()))
    return {int(i): int(j) for i, j in zip(a, b, strict=True) if ok[i, j]}


def best_mode(modes, truth, kind):
    lp = [np.log(max(m["weight"], 1e-300)) + mode_logpdf_one(m, kind, truth) for m in modes]
    return int(np.argmax(lp))


def mode_logpdf_one(m, kind, truth):
    from brain.perception.pose_distribution import mode_logpdf
    return float(mode_logpdf(m, kind, np.asarray(truth)[None])[0])


def block_ratios(m, truth, kind):
    """Squared Mahalanobis per translation and rotation block over its chi-square median."""
    P = np.asarray(m["pose"]); B = tangent_basis(P, kind)
    C = B.T@np.asarray(m["covariance"])@B
    e = quotient_error(P, truth, kind)
    d = e@B
    out = []
    for sl in (slice(0, 3), slice(3, None)):
        out.append(float(d[sl]@np.linalg.solve(C[sl, sl], d[sl])/chi2.median(len(d[sl]))))
    return out


def conformal(values):
    """Finite-sample 95% split-conformal radius over independent group maxima, or None."""
    n = len(values)
    rank = math.ceil(LEVEL*(n + 1))
    return float(np.sort(values)[rank - 1]) if rank <= n else None


def hpd_level(modes, kind, truth, rng, n=1000, scale=1.):
    """Mass of the region denser than truth under the (scaled) mixture: uniform if calibrated."""
    normals, uniforms = rng.normal(size=(n, 6)), rng.uniform(size=n)
    s = scaled(modes, scale)
    draws = mixture_sample(modes, kind, normals, uniforms, scale)
    return float(np.mean(mixture_logpdf(s, kind, draws) >= mixture_logpdf(s, kind, np.asarray(truth)[None])[0])), draws


BLOCKS = ("translation", "rotation")


def block_logpdf(modes, kind, poses, block):
    """Marginal log density of one block in the mixture's own chart: translation in metres, rotation
    in Cayley coordinates (aliases summed, Lebesgue measure on the chart). Each is an exact Gaussian
    mixture, so its HPD level shrinks monotonically as that block's local covariance grows; the Haar
    density on SO(3) does not (a wide Cayley Gaussian piles mass at 180 degrees)."""
    poses = np.asarray(poses); out = []
    for m in modes:
        P = np.asarray(m["pose"]); B = tangent_basis(P, kind)
        C = B.T@np.asarray(m["covariance"])@B
        if block == "translation":
            d = (poses[:, :3, 3] - P[:3, 3])[:, None, :]; S = C[:3, :3]
        else:
            if kind == "washer":
                a, r = P[:3, 2], []
                for b in (poses[:, :3, 2], -poses[:, :3, 2]):  # the washer's axis has no sign
                    cross = np.cross(a, b); s = np.linalg.norm(cross, axis=1)
                    cross = np.where((s > 1e-12)[:, None], cross, P[:3, 0]); s = np.maximum(s, 1e-12)
                    r.append(cross*(np.arctan2(s, b@a)/s)[:, None])
                r = np.stack(r, axis=1)
            else:
                R = poses[:, None, :3, :3]@symmetry(kind)@P[:3, :3].T
                r = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(len(poses), -1, 3)
            angle = np.linalg.norm(r, axis=-1)
            d = (r*(np.tan(angle/2)/np.maximum(angle/2, 1e-30))[..., None])@B[3:, 3:]; S = C[3:, 3:]
        L = np.linalg.cholesky(S)
        q = np.square(np.linalg.solve(L, d.reshape(-1, len(L)).T).T).sum(1).reshape(d.shape[:2])
        out.append(np.log(max(m["weight"], 1e-300)) + logsumexp(-q/2, axis=1)
                   - np.log(np.diag(L)).sum() - len(L)*np.log(2*np.pi)/2)
    return logsumexp(out, axis=0)


def block_levels(modes, kind, truth, normals, uniforms, scale=1.):
    """HPD level of truth in each block's marginal (1000 common draws), and the draws."""
    s = scaled(modes, scale)
    draws = mixture_sample(modes, kind, normals, uniforms, scale)
    t = np.asarray(truth)[None]
    return [float(np.mean(block_logpdf(s, kind, draws, b) >= block_logpdf(s, kind, t, b)[0])) for b in BLOCKS], draws


def tail_score(modes, kind, truth, seed):
    """Per block, the smallest local-covariance multiplier that puts truth inside that block's
    marginal 95% HPD region. The two blocks are searched independently."""
    rng = np.random.default_rng(seed)
    normals, uniforms = rng.normal(size=(1000, 6)), rng.uniform(size=1000)
    out = []
    for j in range(len(BLOCKS)):
        def level(log_k):
            return block_levels(modes, kind, truth, normals, uniforms, math.exp(log_k))[0][j]
        # First crossing from below. At extreme multipliers rotation draws pile up near a half turn,
        # where the Cayley chart and the quotient aliases make the level rise again, so the bracket
        # is found by stepping up one e-fold at a time, never by probing the upper end first.
        lo, top = -12., 12.
        if level(lo) <= LEVEL:
            out.append(math.exp(lo)); continue
        hi = lo + 1.
        while hi <= top and level(hi) > LEVEL:
            lo, hi = hi, hi + 1.
        if hi > top:
            out.append(math.exp(top)); continue
        for _ in range(30):
            mid = (lo + hi)/2
            lo, hi = (lo, mid) if level(mid) <= LEVEL else (mid, hi)
        out.append(math.exp(hi))
    return out


def matched(rs, exact=True):
    for r in rs:
        objs = r["record"]["objects"]; T = np.array(r["truth"]["poses"])
        held = r["truth"]["held"]
        for j, i in pairs(objs, T, r["truth"]["names"] if exact else None).items():
            if i != held:
                yield r, objs[j], T[i]


# ---------------------------------------------------------------- staged fits
def fit_scales(rs):
    """Hierarchical log-scale means with between-cell variance estimated by moments (no fixed
    pseudo-observations). Washer rotation is 2-D, bolt and nut 3-D; ratios are per dimension."""
    samples = []
    for r, o, t in matched(rs):
        kind = o["object_type"]; m = o["pose_modes"][best_mode(o["pose_modes"], t, kind)]
        samples.append((hierarchy(kind, len(o["views"]), m["label"]), np.log(np.maximum(block_ratios(m, t, kind), 1e-12))))
    out = {}
    for depth in range(4):
        cells = defaultdict(list)
        for keys, z in samples:
            cells[keys[depth]].append(z)
        parent = {k: (out[keys[depth-1]] if depth else None) for keys, _ in samples for k in [keys[depth]]}
        means = {k: np.mean(v, axis=0) for k, v in cells.items()}
        if depth == 0:
            out.update(means); continue
        within = [np.square(np.array(v) - means[k]) for k, v in cells.items() if len(v) > 1]
        dof = sum(len(v) - 1 for v in cells.values() if len(v) > 1)
        sigma2 = np.sum([w.sum(0) for w in within], axis=0)/max(dof, 1)
        tau2 = np.maximum(0, np.mean([np.square(means[k] - parent[k]) - sigma2/len(v) for k, v in cells.items()], axis=0))
        for k, v in cells.items():
            spread = tau2 + sigma2/len(v)
            weight = np.divide(tau2, spread, out=np.zeros_like(spread), where=spread > 0)
            out[k] = parent[k] + weight*(means[k] - parent[k])
    return {k: np.exp(v).tolist() for k, v in out.items()}


def fit_existence(rs):
    X, y = [], []
    for r in rs:
        objs = r["record"]["objects"]
        hit = set(pairs(objs, np.array(r["truth"]["poses"])))
        for j, o in enumerate(objs):
            X.append(reliability_features(o["raw_existence"], len(o["views"]))); y.append(j in hit)
    return logistic(X, y)


def fit_tail(rs, model):
    """Collision-tail multipliers (translation, rotation) per cell: 95% split-conformal over seed
    maxima of each block's score, so one scene's worst object sets its group value."""
    groups = defaultdict(dict)
    for r, o, t in matched(rs):
        part = dict(o, pose_modes=deepcopy(o["pose_modes"]))
        # Placeholder sets only satisfy the strict model check; they do not enter the tail score.
        calibrate_object(part, dict(model, tail={"all": [1., 1.]}, axis_sets={"grasp": {"all": 0.}, "insertion": {"all": 0.}}))
        s = tail_score(part["pose_modes"], o["object_type"], t, zlib.crc32(f'{r["truth"]["scene"]}:{o["class"]}'.encode()))
        for k in hierarchy(o["object_type"], len(o["views"]), "")[:3]:
            seed = r["truth"]["seed"]
            groups[k][seed] = np.maximum(groups[k].get(seed, 0.), s)
    tail = {}
    for k, g in groups.items():
        v = [conformal([x[j] for x in g.values()]) for j in range(len(BLOCKS))]
        if None not in v:
            tail[k] = v
    return tail, {k: len(g) for k, g in groups.items()}, {k: {str(s): list(map(float, x)) for s, x in g.items()} for k, g in groups.items()}


def truth_axis(kind, t):
    return np.asarray(t)[:3, 0 if kind == "bolt" else 2]


def fit_axis_sets(rs, model):
    groups = {task: defaultdict(dict) for task in ("grasp", "insertion")}
    for r, o, t in matched(rs):
        part = calibrate_object(deepcopy(o), dict(model, axis_sets={"grasp": {"all": 0.}, "insertion": {"all": 0.}}))
        comps = axis_components(part)
        for task in groups:
            s = float(axis_score(comps, truth_axis(o["object_type"], t), task == "insertion" and directed(o["object_type"]))[0])
            for k in hierarchy(o["object_type"], len(o["views"]), "")[:3]:
                g = groups[task][k]; g[r["truth"]["seed"]] = max(g.get(r["truth"]["seed"], -np.inf), s)
    return {task: {k: v for k, g in by.items() if (v := conformal(list(g.values()))) is not None}
            for task, by in groups.items()}


def fit_field(estimator, rs, model):
    labels = np.concatenate([r["arrays"]["labels"] for r in rs])
    prior = float(np.mean(labels == 0))
    F = []
    for r in rs:
        objs, _, _ = published_objects(estimator, r["record"], model)
        F.append(field_features(estimator, r["record"], r["arrays"], objs, prior))
    f = {k: np.concatenate([x[k] for x in F]) for k in F[0]}
    knot = knots(f)
    occ, free, seen, signs = design(f, knot)
    # Two sign-constrained maximum-likelihood fits of the nested model. Free: bare surface versus
    # everything else (occupied cells included) on cells some view sees whole. Occupied: occupied
    # versus unknown on every cell that is not bare surface.
    rest = labels != 1
    return dict(prior=prior, knots=knot, free=logistic(free[seen], labels[seen] == 1, signs["free"]),
                occupied=logistic(occ[rest], labels[rest] == 0, signs["occupied"]),
                counts=dict(cells=int(len(labels)), occupied=int((labels == 0).sum()), seen=int(seen.sum()),
                            occupied_seen=int((seen & (labels == 0)).sum())))


def fit_model(root):
    estimator = JointPose(ROOT/"assets/official")
    model = install(dict(detection=json.loads((root/"detection.json").read_text())))
    shape, cal = rows(root, "shape"), rows(root, "calibration")
    model["scales"] = fit_scales(shape)
    model["existence"] = fit_existence(cal)
    model["tail"], tail_groups, tail_scores = fit_tail(cal, model)
    model["axis_sets"] = fit_axis_sets(cal, model)
    if "all" not in model["tail"] or any("all" not in v for v in model["axis_sets"].values()):
        raise ValueError("fewer than 19 calibration groups: no finite 95% radius for the pooled cell")
    model["field"] = fit_field(estimator, cal, model)
    model["training"] = dict(detection_seeds=[2, 7], shape_seeds=[8, 13], calibration=SPLITS["calibration"][0][1].__repr__(),
                             tail_groups=tail_groups, tail_seed_scores=tail_scores, tail_blocks=list(BLOCKS),
                             rule="95% split-conformal over seed-group maxima per block; cells need 19 groups")
    return model


# ---------------------------------------------------------------- serialized scoring
def equivalent_half_angle(axis_set, rng=np.random.default_rng(5), n=4000):
    """Cone half-angle with the solid angle of the published set (per hemisphere when unoriented)."""
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    comps = [(np.asarray(c["axis"]), c["sigma"], c["weight"]) for c in axis_set["components"]]
    inside = axis_score(comps, d, axis_set["directed"]) <= axis_set["threshold"]
    omega = 4*np.pi*inside.mean()/(1 if axis_set["directed"] else 2)
    return float(np.rad2deg(np.arccos(1 - omega/(2*np.pi))))


def lower_bound(k, n):
    """One-sided 95% Clopper-Pearson lower bound."""
    return float(beta.ppf(.05, k, n - k + 1)) if k else 0.


def score(estimator, rs, model):
    rng = np.random.default_rng(207)
    pose = defaultdict(list); exist = []; counts = defaultdict(lambda: np.zeros(3, int))
    false_free = defaultdict(list); cells = []; held_rows = []; seeds = set()
    for r in rs:
        truth = r["truth"]; seeds.add(truth["seed"])
        scene = publish(estimator, r["record"], r["arrays"], model).to_dict()
        objs = [o for o in scene["objects"] if o["type_id"] != "fixture"]
        for o in objs:
            o["class"] = max(o["class_distribution"], key=o["class_distribution"].get)
        T = np.array(truth["poses"]); held = truth["held"]
        exact, loc = pairs(objs, T, truth["names"]), pairs(objs, T)
        for j, o in enumerate(objs):
            exist.append((o["existence_probability"], j in loc))
        for i, name in enumerate(truth["names"]):
            kind = name.split("_")[0]; key = f"{kind}/{truth['views'][i]}"
            counts[key][2] += i not in exact.values()
        for j, o in enumerate(objs):
            n_views = len(r["record"]["objects"][j]["views"]) if j < len(r["record"]["objects"]) else 0
            counts[f'{o["type_id"]}/{n_views}'][int(j not in exact)] += 1
            if j not in exact:
                continue
            i = exact[j]; t = T[i]; kind = o["type_id"]; modes = o["pose_modes"]
            u, draws = hpd_level(modes, kind, t, rng)
            nll = -float(mixture_logpdf(modes, kind, t[None])[0])
            width = float(np.linalg.norm(np.diff(np.quantile(draws[:, :3, 3], [.025, .975], axis=0), axis=0))*1000/np.sqrt(3))
            def dist(p, q):
                e = quotient_error(p, q, kind)
                return np.linalg.norm(np.r_[e[:3]/truth["diameters"][o["class"]], e[3:]])
            energy = float(np.mean([dist(p, t) for p in draws[:200]]) -
                           np.mean([dist(p, q) for p, q in zip(draws[:200:2], draws[1:200:2], strict=True)])/2)
            sets = o["axis_sets"]
            cover = [float(axis_score([(np.asarray(c["axis"]), c["sigma"], c["weight"]) for c in sets[k]["components"]],
                                      truth_axis(kind, t), sets[k]["directed"])[0] <= sets[k]["threshold"]) for k in ("grasp", "insertion")]
            angles = [equivalent_half_angle(sets[k]) for k in ("grasp", "insertion")]
            row = [nll, energy, float(u <= LEVEL), width, *cover, *angles, u, truth["seed"]]
            for k in ("all", kind, f"{kind}/{truth['views'][i]}"):
                pose[k].append(row)
        # Field: occupied cells, per object; the missed objects are the critical case.
        f = scene["unobserved_region"]
        p = np.stack([np.ravel(f[k]) for k in ("p_occupied", "p_free", "p_unknown")], 1)
        lab, owner = r["arrays"]["labels"], r["arrays"]["owner"]
        cells.append((p, lab))
        for i, name in enumerate(truth["names"]):
            if i == held or not (owner == i).any():
                continue
            pf = p[owner == i, 1]
            rec = (float(pf.mean()), float(pf.max()), i not in loc.values(), truth["seed"])
            for k in ("all", name.split("_")[0], f"{name.split('_')[0]}/{truth['views'][i]}"):
                false_free[k].append(rec)
        # Hand: probability placed on the true held object, and false held mass otherwise.
        hp = {h["object_id"]: h for h in scene["held_parts"]}
        if held is not None:
            j = next((j for j, i in loc.items() if i == held), None)
            o = objs[j] if j is not None else None
            h = hp.get(o["id"]) if o is not None else None
            err = None; nll = None
            if h is not None:
                Th = np.asarray(truth["T_hand_object"])
                err = quotient_error(h["T_hand_object"], Th, "bolt")
                nll = -float(mixture_logpdf(h["pose_modes"], "bolt", Th[None])[0])
            held_rows.append(dict(seed=truth["seed"], found=o is not None, p_held=h["probability"] if h else 0.,
                                  p_empty=scene["empty_hand_probability"], wrong_mass=sum(x["probability"] for x in scene["held_parts"]) - (h["probability"] if h else 0.),
                                  mm=float(np.linalg.norm(err[:3])*1000) if err is not None else None,
                                  deg=float(np.rad2deg(np.linalg.norm(err[3:]))) if err is not None else None, nll=nll))
        else:
            held_rows.append(dict(seed=truth["seed"], false_mass=float(sum(h["probability"] for h in scene["held_parts"])),
                                  p_empty=scene["empty_hand_probability"]))
    P = np.concatenate([c[0] for c in cells]); L = np.concatenate([c[1] for c in cells])
    occ = L == 0
    pr, y = np.array(exist).T if exist else (np.zeros(0), np.zeros(0))
    order = np.argsort(pr)
    bins = [dict(n=len(ix), mean=float(pr[ix].mean()), rate=float(y[ix].mean()))
            for ix in np.array_split(order, max(1, len(pr)//20)) if len(ix)]
    def summary(v):
        a = np.array(v, float)
        return dict(n=len(a), nll=a[:, 0].mean(), energy=a[:, 1].mean(), hpd95_hits=int(a[:, 2].sum()),
                    hpd95_lower_bound=lower_bound(int(a[:, 2].sum()), len(a)), width95_mm=a[:, 3].mean(),
                    grasp_hits=int(a[:, 4].sum()), insertion_hits=int(a[:, 5].sum()),
                    grasp_half_angle_deg=a[:, 6].mean(), insertion_half_angle_deg=a[:, 7].mean(),
                    pit_deciles=np.histogram(a[:, 8], bins=np.linspace(0, 1, 11))[0].tolist(), groups=len(set(a[:, 9])))
    def ff(v):
        a = np.array(v, float)
        miss = a[:, 2] > 0
        return dict(objects=len(a), mean_p_free=a[:, 0].mean(), worst_cell_p_free=a[:, 1].mean(),
                    objects_any_cell_free_over_half=int((a[:, 1] > .5).sum()), max_p_free=a[:, 1].max(),
                    missed_objects=int(miss.sum()), missed_worst_p_free=a[miss, 1].max() if miss.any() else None)
    held_true = [h for h in held_rows if "p_held" in h]
    return dict(
        groups=len(seeds), scenes=len(rs),
        pose={k: summary(v) for k, v in pose.items()},
        existence=dict(candidates=len(pr), localized=int(y.sum()), sum_p=float(pr.sum()), false_mass=float(pr[y == 0].sum()),
                       brier=float(np.mean((pr - y)**2)), reliability=bins),
        counts_match_false_miss={k: v.tolist() for k, v in counts.items() if v.any()},
        field=dict(cells=int(len(L)), occupied_cells=int(occ.sum()),
                   false_free_cell_mean=float(P[occ, 1].mean()) if occ.any() else None,
                   false_free_cells_over_half=int((P[occ, 1] > .5).sum()),
                   false_free_cell_max=float(P[occ, 1].max()) if occ.any() else None,
                   brier=float(np.square(P - np.eye(3)[L]).sum(1).mean()),
                   rate=np.bincount(L, minlength=3).__truediv__(len(L)).tolist(), mean=P.mean(0).tolist(),
                   per_object={k: ff(v) for k, v in false_free.items()}),
        hand=dict(held=dict(scenes=len(held_true), found=sum(h["found"] for h in held_true),
                            mean_p_held=float(np.mean([h["p_held"] for h in held_true])) if held_true else None,
                            mean_p_empty=float(np.mean([h["p_empty"] for h in held_true])) if held_true else None,
                            median_mm=float(np.median([h["mm"] for h in held_true if h["mm"] is not None])) if any(h["mm"] is not None for h in held_true) else None,
                            median_deg=float(np.median([h["deg"] for h in held_true if h["deg"] is not None])) if any(h["deg"] is not None for h in held_true) else None,
                            mean_nll=float(np.mean([h["nll"] for h in held_true if h["nll"] is not None])) if any(h["nll"] is not None for h in held_true) else None,
                            rows=held_true),
                  static=dict(scenes=len(held_rows) - len(held_true),
                              mean_false_held_mass=float(np.mean([h["false_mass"] for h in held_rows if "false_mass" in h])) if len(held_rows) > len(held_true) else None)))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("detection", "capture", "evidence", "fit", "install"))
    p.add_argument("root", type=Path)
    p.add_argument("--splits", default="", help="capture: comma-separated splits")
    p.add_argument("--shard", default="0/1", help="capture: i/n, this process takes every n-th scene")
    args = p.parse_args()
    if args.command == "detection":
        from brain.perception.multicam_fusion import MultiCamPerception
        target = args.root/"detection.json"
        if target.exists():
            raise FileExistsError(target)
        args.root.mkdir(parents=True, exist_ok=True)
        scene = MultiCamPerception(ROOT/"out/perception_models", ROOT/"assets/official")
        try:
            target.write_text(json.dumps(fit_detection(scene), indent=2, allow_nan=False))
        finally:
            scene.close()
    elif args.command == "capture":
        import time
        from brain.perception.multicam_fusion import MultiCamPerception
        i, n = map(int, args.shard.split("/"))
        install(dict(detection=json.loads((args.root/"detection.json").read_text())))
        wanted = set(args.splits.split(",")) if args.splits else None
        todo = [(s, q) for s, q in scenes() if (wanted is None or s in wanted)
                and not (args.root/s/f"{q.stem}.json").exists()][i::n]
        scene = MultiCamPerception(ROOT/"out/perception_models", ROOT/"assets/official")
        try:
            for split, path in todo:
                t = time.time()
                capture(scene, path, args.root, split)
                print(f"{split} {path.stem} {time.time() - t:.1f}s", flush=True)
        finally:
            scene.close()
    elif args.command == "evidence":
        # Recompute the column emptiness statistic of saved records from their own frames, the
        # recorded calibration and fixture, and the arm rendered from each frame's encoders.
        from types import SimpleNamespace
        from brain.perception.multicam_fusion import MultiCamPerception, raster_occluder
        from brain.perception.visibility import surface_evidence, table_grid
        sources = {p.name: p for _, q in scenes() for p in [q]}
        scene = MultiCamPerception(ROOT/"out/perception_models", ROOT/"assets/official")
        try:
            for split in SPLITS:
                for path in sorted((args.root/split).glob("*.json")):
                    rec = json.loads(path.read_text())["record"]
                    left = sources[path.stem + ".npz"]
                    side = {v: np.asarray(rec["cameras"][v]["T"]) for v in ("left", "right") if v in rec["cameras"]}
                    modes, frames = {}, {}
                    for v, cam in rec["cameras"].items():
                        with np.load(left.with_name(left.name.removesuffix("left.npz") + v + ".npz")) as f:
                            frames[v] = f["rgb"]
                            scene.ref.set_joints(f["q"], float(f["opening"]) if "opening" in f else 1.)
                        K, T = np.asarray(cam["K"]), np.asarray(cam["T"])
                        z, _ = scene.ref.render(v, side)
                        z = cv2.warpPerspective(z, K@np.linalg.inv(scene.ref.camera(v)[0]), (640, 360), flags=cv2.INTER_NEAREST)
                        m = SimpleNamespace(K=K, T=T, occluder=z, grad=np.empty((0, 360, 640)), heat=np.zeros((90, 160)),
                                            threshold=-np.inf if cam["threshold"] is None else cam["threshold"])
                        raster_occluder(m, scene.local, np.asarray(rec["fixture"]["T"]))
                        modes[v] = m
                    grid = table_grid(scene.objects, rec["plane"])
                    with np.load(path.with_suffix(".npz")) as f:
                        arrays = {k: f[k] for k in f.files}
                    if not np.allclose(grid["xyz"], arrays["xyz"]):
                        raise ValueError(f"grid mismatch in {path}")
                    arrays["E"] = surface_evidence(scene.objects, frames, modes, grid)["E"]
                    np.savez_compressed(path.with_suffix(".npz"), **arrays)
                    print(split, path.stem, flush=True)
        finally:
            scene.close()
    elif args.command == "fit":
        out = args.root/"bulk_score.json"
        if out.exists():
            raise FileExistsError(out)
        model = fit_model(args.root)
        estimator = JointPose(ROOT/"assets/official")
        report = {split: score(estimator, rows(args.root, split), model) for split in ("rtx", "mujoco", "held")}
        out.write_text(json.dumps(dict(model=model, report=report), indent=2, allow_nan=False, default=float))
    else:
        target = ROOT/"brain/perception/measurement.json"
        if target.exists():
            raise FileExistsError(target)
        model = json.loads((args.root/"bulk_score.json").read_text())["model"]
        target.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
