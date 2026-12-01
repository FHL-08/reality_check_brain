"""Why the carried bolt is missed: visibility, in-hand occlusion, scale and detector response per view,
against table-resting bolts in the MuJoCo holdout. Offline, CPU; truth used for diagnosis only.

uv run --frozen python -m scripts.perception_round6_held out/perception_calibration/round6/held_diagnosis.json
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from brain.perception.exposure import stored_intrinsics
from brain.perception.joint_pose import JointPose
from brain.perception.keypoint_observations import PARTS, Keypoints, heatmap_pixels
from brain.perception.online_calibration import project_points

ROOT = Path(__file__).resolve().parents[1]


def rows(kp, cad, frames, held):
    out = []
    for path in frames:
        with np.load(path) as f:
            rgb, K, T, labels, ids, poses = f["rgb"], stored_intrinsics(f), f["T_wc"], f["labels"], f["ids"], f["T_wo"]
            target = [int(f["held_index"])] if held else [i for i, n in enumerate(ids) if str(n).startswith("bolt")]
        hm, reg = kp.maps(rgb)
        prob = hm[:len(PARTS)].max(0)
        y, x = np.nonzero(prob == cv2.dilate(prob, np.ones((3, 3), np.uint8)))
        order = np.argsort(-prob[y, x], kind="stable")
        ij = np.rint(heatmap_pixels(x, y, reg[:2, y, x].T)).astype(int)
        ok = ((ij >= 0) & (ij < [640, 360])).all(1)
        owner = np.zeros(len(ij), int); owner[ok] = labels[ij[ok, 1], ij[ok, 0]]
        for i in target:
            verts = cad[str(ids[i])][0]@poses[i][:3, :3].T + poses[i][:3, 3]
            uv, front = project_points(verts, T, K)
            if not front.all():
                continue
            mask = np.zeros((360, 640), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
            silhouette = int(mask.sum()); visible = int((labels == i + 1).sum())
            mine = np.flatnonzero(owner[order] == i + 1)
            out.append(dict(frame=path.stem, view=path.stem.rsplit("_", 1)[1], visible_px=visible,
                            silhouette_px=silhouette, visible_fraction=visible/max(silhouette, 1),
                            heat_on_part=float(prob.ravel()[np.flatnonzero((labels == i + 1)[::4, ::4].ravel())].max())
                            if visible else 0.,
                            peak_rank=int(mine[0]) + 1 if len(mine) else None, maxima=int(len(order))))
    return out


def summary(r):
    by = {}
    for v in ("left", "right", "wrist"):
        x = [a for a in r if a["view"] == v]
        if not x:
            continue
        ranks = [a["peak_rank"] for a in x]
        by[v] = dict(n=len(x), visible_px_median=float(np.median([a["visible_px"] for a in x])),
                     visible_fraction_median=float(np.median([a["visible_fraction"] for a in x])),
                     heat_on_part_median=float(np.median([a["heat_on_part"] for a in x])),
                     owns_a_peak=sum(k is not None for k in ranks), retained_top4=sum(k is not None and k <= 4 for k in ranks))
    return by


if __name__ == "__main__":
    kp = Keypoints(ROOT/"out/perception_models/keypoint_net")
    cad = JointPose(ROOT/"assets/official").cad
    held = sorted((ROOT/"out/perception_held").glob("*_0_*.npz"))
    static = sorted(p for p in (ROOT/"out/perception_pose_holdout").glob("*_0_*.npz"))
    report = dict(held=summary(rows(kp, cad, held, True)), table_bolts_mujoco=summary(rows(kp, cad, static, False)))
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
