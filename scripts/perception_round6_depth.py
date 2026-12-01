"""Round 6: monocular depth for free-space evidence. Offline, CPU, from saved round-5 records.

errors ROOT   per-split depth error of DA3METRIC-LARGE before and after per-frame alignment
evidence ROOT add the depth blocking statistic D to each saved record (ROOT is a copy of round 5)

Depth maps come from scripts.modal_perception_depth (out/perception_calibration/round6/da3).
Alignment anchors are only what runtime knows: the arm and fixture raster rendered from the
record's calibration and encoders, and the calibrated table plane inside the surveyed footprint.
Renderer depth (`z` in the frame files) is evaluation truth only.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from brain.perception.metric_depth import align_depth, plane_depth
from brain.perception.multicam_fusion import MultiCamPerception, raster_occluder
from scipy.ndimage import map_coordinates

from brain.perception.online_calibration import project_points
from brain.perception.visibility import column, table_grid
from scripts.perception_round5_eval import ROOT, SPLITS, scenes

DEPTH = ROOT/"out/perception_calibration/round6/da3"


def depth_evidence(estimator, views, grid):
    """Per cell and view: how far in front of the cell's column points the observed surface lies,
    in units of that frame's aligned relative depth noise. Near zero or negative where every column
    point is on a clear ray (the surface seen is at or beyond it); large where something stands in
    front. Infinite unless the view sees every column point."""
    pts = column(estimator, grid); n, k, _ = pts.shape
    D = np.full((n, len(views)), np.inf)
    for j, d in enumerate(views.values()):
        if d.depth is None:
            continue  # the frame could not be aligned: it neither certifies nor blocks
        uv, front = project_points(pts.reshape(-1, 3), d.T, d.K)
        z = ((pts.reshape(-1, 3) - d.T[:3, 3])@d.T[:3, :3])[:, 2]
        inside = front & ((uv >= 0) & (uv <= [639, 359])).all(1)
        seen = map_coordinates(d.depth, [uv[:, 1], uv[:, 0]], order=1, mode="nearest")
        b = np.where(inside, (z - seen)/(d.noise*np.maximum(z, 1e-9)), np.inf).reshape(n, k)
        full = np.isfinite(b).all(1)
        D[full, j] = b[full].max(1)
    return D



def frames(scene, rec, left):
    """Per view: rgb, truth depth, labels, the runtime occluder raster and the known anchor depth."""
    side = {v: np.asarray(rec["cameras"][v]["T"]) for v in ("left", "right") if v in rec["cameras"]}
    out = {}
    for v, cam in rec["cameras"].items():
        path = left.with_name(left.name.removesuffix("left.npz") + v + ".npz")
        with np.load(path) as f:
            truth = f["z"].astype(float) if "z" in f.files else np.full((360, 640), np.nan)
            labels, table = f["labels"], f["table"]
            scene.ref.set_joints(f["q"], float(f["opening"]) if "opening" in f else 1.)
        K, T = np.asarray(cam["K"]), np.asarray(cam["T"])
        z, _ = scene.ref.render(v, side)
        z = cv2.warpPerspective(z, K@np.linalg.inv(scene.ref.camera(v)[0]), (640, 360), flags=cv2.INTER_NEAREST)
        m = SimpleNamespace(K=K, T=T, occluder=z, grad=np.empty((0, 360, 640)))
        raster_occluder(m, scene.local, np.asarray(rec["fixture"]["T"]))
        plane = plane_depth(K, T, rec["plane"], scene.objects.table_size, scene.objects.table_xy, scene.objects.table_yaw)
        known = np.where(m.occluder > 0, m.occluder, plane)
        predicted = np.load(DEPTH/f"{path.parent.name}__{path.stem}.npy").astype(float)
        out[v] = SimpleNamespace(K=K, T=T, occluder=m.occluder, known=known, predicted=predicted,
                                 truth=truth, labels=labels, table=table)
    return out


def records(root):
    sources = {q.name: q for _, q in scenes()}
    for split in ("calibration", "rtx", "mujoco", "held"):
        for path in sorted((root/split).glob("*.json")):
            yield split, path, json.loads(path.read_text())["record"], sources[path.stem + ".npz"]


def errors(root):
    scene = MultiCamPerception(ROOT/"out/perception_models", ROOT/"assets/official")
    rows = []
    try:
        for split, path, rec, left in records(root):
            if split == "calibration":
                continue
            for v, f in frames(scene, rec, left).items():
                mask = np.isfinite(f.known) & (f.known > 0)
                aligned, noise, fit = align_depth(f.predicted, f.known, mask)
                if aligned is None:
                    rows.append(dict(split=split, view=v, scene=path.stem, reversed=True, **fit)); continue
                ok = np.isfinite(f.truth) & (f.truth > 0) & (f.truth < 10)
                part = ok & (f.labels > 0); table = ok & f.table & (f.labels == 0)
                rel = lambda z, sel: np.abs(z[sel] - f.truth[sel]) / f.truth[sel]
                # Can depth see a part above the plane? Height of the part surface over the plane
                # along the ray, in units of the aligned noise.
                plane = np.where(np.isfinite(f.known) & (f.occluder <= 0), f.known, np.nan)
                lift = (plane - aligned) / (noise * plane)
                rows.append(dict(split=split, view=v, scene=path.stem, noise=noise, **fit,
                                 raw_table=float(np.median(rel(f.predicted, table))) if table.any() else None,
                                 aligned_table=float(np.median(rel(aligned, table))) if table.any() else None,
                                 raw_part=float(np.median(rel(f.predicted, part))) if part.any() else None,
                                 aligned_part=float(np.median(rel(aligned, part))) if part.any() else None,
                                 part_mm=float(np.median(np.abs(aligned[part] - f.truth[part]))*1000) if part.any() else None,
                                 part_lift=float(np.nanmedian(lift[part])) if (part & np.isfinite(lift)).any() else None))
    finally:
        scene.close()
    return rows


def evidence(root):
    scene = MultiCamPerception(ROOT/"out/perception_models", ROOT/"assets/official")
    try:
        for split, path, rec, left in records(root):
            views = frames(scene, rec, left)
            depth = {}
            for v, f in views.items():
                mask = np.isfinite(f.known) & (f.known > 0)
                aligned, noise, _ = align_depth(f.predicted, f.known, mask)
                depth[v] = SimpleNamespace(K=f.K, T=f.T, depth=aligned, noise=noise)
            grid = table_grid(scene.objects, rec["plane"])
            with np.load(path.with_suffix(".npz")) as f:
                arrays = {k: f[k] for k in f.files}
            if not np.allclose(grid["xyz"], arrays["xyz"]):
                raise ValueError(f"grid mismatch in {path}")
            arrays["D"] = depth_evidence(scene.objects, depth, grid)
            np.savez_compressed(path.with_suffix(".npz"), **arrays)
            print(split, path.stem, flush=True)
    finally:
        scene.close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("errors", "evidence"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if args.command == "errors":
        out = args.root/"depth_errors.json"
        out.write_text(json.dumps(errors(args.root), indent=1, allow_nan=False))
    else:
        evidence(args.root)
