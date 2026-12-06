"""Table-cell evidence for catalogue parts. Free requires pixels that the empty surface explains.

Occupied: a calibrated candidate's footprint, or a part no detector retained, whose posterior uses
only the detector's measured miss likelihood at that cell, view and size. Free: at least one view
sees every sample point of the cell unoccluded by the calibrated arm/fixture raster, and those
pixels match that view's own empty-table colour statistics. Everything else is unknown. Outside
the raster and above the support plane the state is unknown.
"""

import cv2
import numpy as np
from scipy.ndimage import convolve, map_coordinates, maximum_filter
from scipy.special import expit, logit

from brain.perception.online_calibration import project_points, retract
from brain.perception.pose_distribution import require

# Sub-samples per cell side: corners plus centre of a cell lie on a 3x3 grid.
SUBSAMPLE = np.stack(np.meshgrid([-0.5, 0.0, 0.5], [-0.5, 0.0, 0.5]), -1).reshape(-1, 2)
# One 8-bit quantum has standard deviation 1/sqrt(12) DN; no colour spread is smaller.
QUANTUM = 1 / np.sqrt(12)


def table_grid(estimator, plane):
    """Cells of the smallest catalogue part's diameter over the surveyed table, on the support plane."""
    size = min(np.ptp(v, axis=0).max() for v, _ in estimator.cad.values())
    nx, ny = np.ceil(estimator.table_size / size).astype(int)
    step = estimator.table_size / [nx, ny]
    yaw = estimator.table_yaw
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = (np.indices((ny, nx))[::-1].reshape(2, -1).T + 0.5) * step - estimator.table_size / 2
    xy = local @ axes + estimator.table_xy
    sub = (local[:, None, :] + SUBSAMPLE * step) @ axes + estimator.table_xy
    lift = lambda p: np.concatenate([p, (p @ plane[:2] + plane[2])[..., None]], axis=-1)
    return {
        "xyz": lift(xy),
        "points": lift(sub),
        "step": step,
        "size": float(size),
        "shape": (int(ny), int(nx)),
        "yaw": float(yaw),
        "axes": axes,
    }


def column(estimator, grid):
    """Sample points of each cell's column: the 3x3 lattice on the plane, at half and at the full
    height of the tallest catalogue part. A clear ray to a plane point does not show that the space
    above it is empty (an oblique view sees under a lying bolt), so every level must look like table."""
    up = np.array([0.0, 0.0, estimator.scene_height])
    pts = grid["points"]
    return np.concatenate([pts, pts + up / 2, pts + up], axis=1)


def surface_evidence(estimator, frames, modes, grid):
    """Raw per-cell evidence from pixels: emptiness E per view, part heat, and the miss likelihood."""
    plane = grid["points"].shape[1]
    pts = column(estimator, grid)
    n, k, _ = pts.shape
    E = np.full((n, len(modes)), np.inf)
    heat = np.zeros(n)
    miss = np.ones(n)
    for j, (v, m) in enumerate(modes.items()):
        rgb = frames[v].astype(float)
        uv, front = project_points(pts.reshape(-1, 3), m.T, m.K)
        z = ((pts.reshape(-1, 3) - m.T[:3, 3]) @ m.T[:3, :3])[:, 2]
        ij = np.rint(uv).astype(int)
        inside = front & ((ij >= 0) & (ij < [640, 360])).all(1)
        occ = np.zeros(len(z))
        occ[inside] = m.occluder[ij[inside, 1], ij[inside, 0]]
        visible = (inside & ((occ <= 0) | (occ > z))).reshape(n, k)
        colour = np.stack(
            [map_coordinates(rgb[..., c], [uv[:, 1], uv[:, 0]], order=1, mode="nearest") for c in range(3)],
            -1,
        ).reshape(n, k, 3)
        if visible[:, :plane].any():
            sample = colour[:, :plane][visible[:, :plane]]  # the table's own colour statistics
            centre = np.median(sample, axis=0)
            spread = np.maximum(1.4826 * np.median(abs(sample - centre), axis=0), QUANTUM)
            d2 = (((colour - centre) / spread) ** 2).sum(-1)
            E[visible.all(1), j] = d2[visible.all(1)].max(1)
        hu, hv = (uv[:, 0] + 0.5) / 4 - 0.5, (uv[:, 1] + 0.5) / 4 - 0.5
        h = map_coordinates(m.heat, [hv, hu], order=1, mode="constant", cval=0.0).reshape(n, k)[:, :plane]
        heat = np.maximum(heat, np.where(visible[:, :plane], h, 0.0).max(1))
        miss *= 1 - estimator.detected_probability(grid["xyz"], m, grid["size"])
    return {"E": E, "heat": heat, "miss": miss}


def samples(mode):
    """Positive-weight Gaussian cubature, also for rank-deficient quotient covariance."""
    C = np.asarray(mode["covariance"])
    w, V = np.linalg.eigh((C + C.T) / 2)
    keep = w > max(0.0, w[-1] * 1e-12)
    P = np.asarray(mode["pose"])
    if not keep.any():
        yield P, 1.0
        return
    for d in (V[:, keep] * np.sqrt(keep.sum() * w[keep])).T:
        for sign in (-1, 1):
            yield retract(P, sign * d), 0.5 / keep.sum()


def part_occupancy(estimator, grid, parts):
    """Probability that a calibrated candidate's CAD footprint covers each cell (pose cubature).
    Raster coordinates put cell centres at integers, as cv2 does for pixel centres."""
    ny, nx = grid["shape"]
    step = grid["step"]
    origin = grid["xyz"][0, :2]
    empty = np.ones(nx * ny)
    for o in parts:
        verts = estimator.cad[o["class"]][0]
        occ = np.zeros(nx * ny)
        for mode in o["pose_modes"]:
            for P, p in samples(mode):
                world = verts @ P[:3, :3].T + P[:3, 3]
                ij = ((world[:, :2] - origin) @ grid["axes"].T) / step
                mask = np.zeros((ny, nx), np.uint8)
                cv2.fillConvexPoly(
                    mask, cv2.convexHull(np.rint(np.clip(ij, -1e6, 1e6) * 16).astype(np.int32)), 1, shift=4
                )
                occ += mode["weight"] * p * o["existence_probability"] * mask.ravel()
        empty *= 1 - np.clip(occ, 0, 1)
    return 1 - empty


def features(evidence, occupied, prior, shape):
    """Occupancy features (candidates, undetected parts, heatmap) and positive empty-surface evidence.

    A cell's 3x3 sample lattice can straddle a sliver of a part whose body lies in a neighbour, so
    besides the cell's own best-view colour distance (infinite unless one view sees all nine samples)
    the features carry the largest distance and heat over the eight neighbours that are seen, and the
    count of neighbours that are not. Parts rest inside the table: the border has no outside neighbours."""
    undetected = prior * evidence["miss"] / (prior * evidence["miss"] + 1 - prior)
    best = np.min(evidence["E"], axis=1) if evidence["E"].size else np.full(len(occupied), np.inf)
    seen = np.isfinite(best)
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    nbr = maximum_filter(np.where(seen, best, 0.0).reshape(shape), footprint=ring, mode="nearest").ravel()
    unseen = convolve((~seen).reshape(shape).astype(float), ring.astype(float), mode="nearest").ravel()
    heat = np.asarray(evidence["heat"])
    heat_nbr = maximum_filter(heat.reshape(shape), footprint=ring, mode="nearest").ravel()
    return {
        "occupied": occupied,
        "undetected": undetected,
        "heat": heat,
        "emptiness": best,
        "emptiness_neighbours": nbr,
        "heat_neighbours": heat_nbr,
        "unseen_neighbours": unseen,
    }


def hinges(x, knots):
    """Non-decreasing basis; non-positive coefficients make any combination non-increasing."""
    return np.c_[x, *[np.maximum(0.0, x - k) for k in knots]]


def knots(f):
    """Hinge knots estimated from data: sextile boundaries of log(1+E) over cells some view sees whole."""
    seen = np.isfinite(f["emptiness"])
    return np.quantile(np.log1p(f["emptiness"][seen]), np.arange(1, 6) / 6).tolist()


def design(f, knot):
    """Design matrices of the two nested stages and the sign each slope may take.

    free:     P(bare surface | some view sees the whole cell), fitted on every such cell including
              the occupied ones. Every slope (own and neighbour emptiness hinges, own and neighbour
              heat, candidate footprint, unseen neighbours) is <= 0: more non-table evidence can never
              raise free mass. The detector miss likelihood is not a feature of this stage.
    occupied: P(occupied | not certified free) from the candidate footprint, the undetected-part
              posterior (detector miss likelihood), heat and own emptiness; slopes >= 0. Cells no
              view sees whole get their own intercept term."""
    seen = np.isfinite(f["emptiness"])
    e = np.log1p(np.where(seen, f["emptiness"], 0.0))
    heat = logit(np.clip(f["heat"], 1e-6, 1 - 1e-6))
    occ = np.log(np.maximum(f["occupied"], 1e-12))
    one = np.ones(len(e))
    free = np.c_[
        one,
        hinges(e, knot),
        hinges(np.log1p(f["emptiness_neighbours"]), knot),
        heat,
        logit(np.clip(f["heat_neighbours"], 1e-6, 1 - 1e-6)),
        occ,
        f["unseen_neighbours"],
    ]
    occupied = np.c_[one, occ, np.log(f["undetected"]), heat, e, (~seen).astype(float)]
    signs = {"free": [0] + [-1] * (free.shape[1] - 1), "occupied": [0, 1, 1, 1, 1, 0]}
    return occupied, free, seen, signs


def table_field(f, model):
    """Nested calibrated field. q = P(free) is exactly zero unless a view sees the whole cell, and
    then decreases with every piece of non-table evidence; occupied and unknown split the rest. A
    detector miss (the undetected-part posterior) moves mass only between occupied and unknown."""
    (field,) = require(model, "field")
    occupied, free, seen, _ = design(f, field["knots"])
    q = np.where(seen, expit(free @ field["free"]), 0.0)
    r = expit(occupied @ field["occupied"])
    return {
        "p_occupied": (1 - q) * r,
        "p_free": q,
        "p_unknown": (1 - q) * (1 - r),
        "p_undetected": f["undetected"],
    }
