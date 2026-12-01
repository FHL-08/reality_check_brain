"""Estimate Round 3 sensor parameters. Instance rasters and CAD labels are training inputs only."""
import json
from collections import defaultdict
from dataclasses import asdict

import cv2
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from safetensors.torch import load_file

from brain.perception.arm_landmarks import ArmLandmarks, fk_points
from brain.perception.arm_reference import ArmReference
from brain.perception.contours import arm_outline, gradients, peaks, support_points
from brain.perception.keypoint_observations import Keypoints, PARTS, heatmap_pixels
from brain.perception.exposure import stored_intrinsics
from brain.perception.online_calibration import VIEWS, project_points
from scripts.modal_perception_rgb_fit import ROOT, fit_noise
import trimesh


def main():
    kp = Keypoints(ROOT / "out/perception_models/keypoint_net")
    arm = ArmLandmarks()
    arm.load_state_dict(load_file(str(ROOT / "out/perception_models/arm_surface/arm.safetensors")))
    arm.eval()
    ref = ArmReference()
    cad = {c: trimesh.load_mesh(ROOT / f"assets/official/fasteners/{c}.obj", process=False).vertices for c in PARTS}
    confusion = np.eye(len(PARTS)) + np.full((len(PARTS), len(PARTS)), .5 / len(PARTS))
    ranks, errors, candidates, detections, records = [], [], [], [], []
    bias = defaultdict(list)
    try:
        for file in sorted((ROOT / "out/perception_pose_training").glob("*.npz")):
            with np.load(file) as f:
                if int(f["seed"]) not in range(2, 8):
                    continue
                rgb, K, T, labels, view = f["rgb"], stored_intrinsics(f), f["T_wc"], f["labels"], str(f["view"])
                hm, reg = kp.maps(rgb)
                prob = hm[:len(PARTS)].max(0)
                y, x = np.nonzero(prob == cv2.dilate(prob, np.ones((3, 3), np.uint8)))
                order = np.argsort(-prob[y, x], kind="stable")
                y, x = y[order], x[order]
                uv = heatmap_pixels(x, y, reg[:2, y, x].T)
                lab = labels[tuple(np.clip(np.rint(uv).astype(int), 0, [639, 359]).T[::-1])]
                ref.set_joints(f["q"], 1.)
                depth, _ = ref.render(view, {view: T})
                pred, _ = arm.detect(rgb)
                true, front = project_points(fk_points(ref), T, K)
                in_image = front & ((true >= 0) & (true < [640,360])).all(1)
                bias[view].append(np.where(in_image[:,None], pred - true, np.nan))
                g = gradients(rgb)
                _, outline, normals = arm_outline(depth, K, T)
                shapes = []
                for j, (name, P) in enumerate(zip(f["ids"], f["T_wo"], strict=True)):
                    cls = PARTS.index(name)
                    centre, _ = project_points(P[None,:3,3], T, K)
                    support = support_points(cad[name], np.linalg.solve(T, P), K)
                    if support is None:
                        continue
                    _, contour, n = support
                    area = max(1., cv2.contourArea(cv2.convexHull(contour.astype("f"))))
                    visible = (labels == j + 1).sum()
                    ix = np.flatnonzero(lab == j + 1)
                    if len(ix):
                        i = ix[0]
                        ranks.append(int(i+1))
                        p = hm[:len(PARTS), y[i], x[i]]
                        confusion[:, cls] += p / p.sum()
                        errors.append(np.linalg.norm(uv[i] - centre))
                    detections.append((area, min(1., visible/area), bool(len(ix))))
                    shapes.append((contour,n))
                candidates.append((prob[y,x], lab))
                records.append((g, outline, normals, shapes))
    finally:
        ref.close()
    # Empirical scene cardinality sets explicit hypothesis capacity. Omitted peaks are unseen, not free.
    budget = max(len(set(labels)-{0}) for _,labels in candidates)
    radius = max(1, int(np.ceil(np.quantile(errors, .95))))
    # Model P(reported | true), not P(true | reported) under the training scene frequencies.
    cond=confusion/confusion.sum(0)
    cfg = dict(peak_budget=budget, radius=radius, confusion=(cond/cond.sum(1)[:,None]).tolist())
    # Foreground odds among retained peaks, using one positive per visible object.
    pairs = []
    for scores, labels in candidates:
        seen = set()
        for s, label in zip(scores[:budget], labels[:budget], strict=True):
            pairs.append((s, label != 0 and label not in seen))
            seen.add(label)
    def logistic(X, y):
        def obj(b):
            v = X @ b
            return np.logaddexp(0,v).sum() - v @ y + .5*(b@b), X.T @ (expit(v)-y) + b
        return minimize(obj, np.zeros(X.shape[1]), jac=True).x.tolist()
    s,y = np.asarray(pairs).T
    cfg["foreground"] = logistic(np.c_[np.ones(len(s)),logit(np.clip(s,1e-7,1-1e-7))], y)
    rng = np.random.default_rng(129)
    for key in ("arm","part"):
        residuals, scores, products = [], [], []
        for g, outline, normals, shapes in records:
            for u,n in ([(outline,normals)] if key=="arm" else shapes):
                if not len(u):
                    continue
                anchor = u + n*rng.normal(0,np.median(errors),(len(n),1))
                obs,cred = peaks(g,anchor,n,radius)
                d = ((obs-u)*n).sum(1)
                residuals.extend(d)
                scores.extend(cred)
                if len(d)>1:
                    products.append(((d.sum()**2-d@d)/(len(d)*(len(d)-1)), np.mean(d**2)))
        noise = fit_noise(np.array(scores),np.square(residuals),np.ones(len(scores),bool),2*radius+1,1)
        cfg[key+"_edge"] = asdict(noise)
        c,var = np.mean(products, axis=0)
        cfg[key+"_rho"] = float(np.clip(c/var,0,1))
    # Coordinate-wise median is robust to clutter. Shrink each bias by inlier evidence.
    for view, rows in bias.items():
        residual = np.stack(rows)
        norm = np.linalg.norm(residual,axis=2)
        noise = json.loads((ROOT/"out/perception_models/arm_surface/noise.json").read_text())
        w = np.nan_to_num(1/(1+(norm/noise["sigma_px"])**2))
        cfg.setdefault("arm_bias",{})[view] = ((np.nan_to_num(residual)*w[:,:,None]).sum(0)/(1+w.sum(0))[:,None]).tolist()
    out = ROOT/"brain/perception/observation_r3.json"
    out.write_text(json.dumps(cfg, indent=2, allow_nan=False)+"\n")
    print("peak budget",budget,"edge support",radius,"foreground observations",len(pairs))


if __name__ == "__main__":
    main()
