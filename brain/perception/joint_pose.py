"""Shared identity and CAD pose from simultaneous image modes. No single-view metric depth."""

from __future__ import annotations

import json
import math
import multiprocessing
import multiprocessing.resource_tracker
import multiprocessing.shared_memory
import os
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.special import expit, logit, logsumexp, softmax
from scipy.stats import norm

from brain.perception.association import partition
from brain.perception.contours import gradients, peaks, support_points
from brain.perception.keypoint_observations import PARTS, heatmap_pixels
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.online_calibration import log_so3, project_points, retract, rodrigues
from brain.perception.pose_distribution import calibration, quotient_error, require


@dataclass
class Modes:
    K: np.ndarray
    T: np.ndarray
    grad: np.ndarray
    uv: np.ndarray
    classes: np.ndarray
    reg: np.ndarray
    ray: np.ndarray
    endpoints: np.ndarray
    occluder: np.ndarray | None
    threshold: float = -np.inf
    heat: np.ndarray | None = None
    shared_rotation: np.ndarray | None = None


def _stable_rest_faces(vertices: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Quasi-static resting face normals and solid-angle probabilities from CAD convex hull + COM."""
    verts = np.asarray(vertices, dtype=np.float64)
    if len(verts) < 4:
        return []
    hull = ConvexHull(verts)
    com = np.mean(verts[hull.vertices], axis=0)
    groups: list[dict] = []
    for simp, eq in zip(hull.simplices, hull.equations, strict=True):
        n = eq[:3] / max(float(np.linalg.norm(eq[:3])), 1e-12)
        d = float(eq[3])
        placed = False
        for g in groups:
            if float(np.dot(g["n"], n)) > 0.998 and abs(g["d"] - d) < 5e-4:
                g["tris"].append(simp)
                placed = True
                break
        if not placed:
            groups.append({"n": n, "d": d, "tris": [simp]})
    faces: list[tuple[np.ndarray, float]] = []
    for g in groups:
        n = g["n"]
        h_com = float(-(np.dot(n, com) + g["d"]))
        if h_com <= 1e-6:
            continue
        omega = 0.0
        v_idx: set[int] = set()
        for tri in g["tris"]:
            v_idx.update(tri.tolist())
            a, b, c = verts[tri[0]] - com, verts[tri[1]] - com, verts[tri[2]] - com
            la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
            num = abs(float(np.dot(a, np.cross(b, c))))
            den = (
                la * lb * lc
                + float(np.dot(a, b)) * lc
                + float(np.dot(b, c)) * la
                + float(np.dot(c, a)) * lb
            )
            omega += 2.0 * math.atan2(num, max(den, 1e-15))
        if omega <= 1e-4:
            continue
        p_proj = com + h_com * n
        fpts = verts[sorted(v_idx)]
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref)
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(n, u)
        pts2 = np.column_stack([(fpts - p_proj) @ u, (fpts - p_proj) @ v])
        if len(pts2) < 3:
            continue
        try:
            h2 = ConvexHull(pts2)
            margin = float(-np.max(h2.equations[:, 2]))
        except Exception:
            continue
        if margin >= -1e-4:
            faces.append((n, omega))
    total = sum(om for _, om in faces)
    return [(n, om / total) for n, om in faces] if total > 0.0 else []


def _resting_pose_log_prior(
    rest_faces: list[tuple[np.ndarray, float]], T: np.ndarray, plane: np.ndarray
) -> float:
    """Smooth log-prior density over quasi-static CAD resting faces on the perceived support plane."""
    if not rest_faces:
        return 0.0
    n_plane = np.array([-float(plane[0]), -float(plane[1]), 1.0], dtype=np.float64)
    n_plane /= max(float(np.linalg.norm(n_plane)), 1e-12)
    # Downward world direction in object body frame
    d_body = -np.asarray(T[:3, :3], dtype=np.float64).T @ n_plane
    sigma_rad = math.radians(8.0)
    inv_2sig2 = 0.5 / (sigma_rad * sigma_rad)
    # Small uniform floor over S^2 so leaning/non-resting poses remain reachable when visually supported
    eps_free = 0.02
    density = eps_free / (4.0 * math.pi)
    norm_const = 2.0 * math.pi * sigma_rad * sigma_rad
    for n_f, p_f in rest_faces:
        cos_a = float(np.clip(np.dot(d_body, n_f), -1.0, 1.0))
        ang = math.acos(cos_a)
        density += (1.0 - eps_free) * p_f * math.exp(-ang * ang * inv_2sig2) / norm_const
    return float(math.log(max(density, 1e-12)))


def _bounded_laplace_log_volume(
    C_red: np.ndarray,
    kind: str,
    plane: np.ndarray | None = None,
    resting: bool = False,
) -> float:
    """Laplace log-volume bounded by the compact symmetry-quotient / resting-face orientation prior."""
    C_sym = 0.5 * (C_red + C_red.T)
    pos_cov = C_sym[:3, :3]
    rot_cov = C_sym[3:, 3:]
    pos_eigs = np.maximum(np.linalg.eigvalsh(pos_cov), 1e-18)
    if resting and plane is not None and rot_cov.shape == (3, 3):
        # In a quasi-static resting mode on a support plane, the physical prior is tight along the
        # 2 tilt axes perpendicular to the plane normal and symmetry-bounded around the plane normal (yaw).
        n_p = np.array([-float(plane[0]), -float(plane[1]), 1.0], dtype=np.float64)
        n_p /= max(float(np.linalg.norm(n_p)), 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_p[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n_p, ref)
        t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(n_p, t1)
        R_pl = np.column_stack([t1, t2, n_p])
        C_rot_pl = R_pl.T @ rot_cov @ R_pl
        # Tilt prior cap (10 deg) and symmetry-reduced yaw cell cap
        tilt_var_cap = math.radians(10.0) ** 2
        yaw_order = 6 if kind in ("nut", "bolt") else 1
        yaw_var_cap = (math.pi / (yaw_order * math.sqrt(3.0))) ** 2
        caps = np.array([tilt_var_cap, tilt_var_cap, yaw_var_cap], dtype=np.float64)
        # Bound each principal variance in the support-plane basis via congruence scaling
        D_inv_sqrt = 1.0 / np.sqrt(caps)
        C_norm = (C_rot_pl * D_inv_sqrt[:, None]) * D_inv_sqrt[None, :]
        eigs_norm = np.clip(np.linalg.eigvalsh(0.5 * (C_norm + C_norm.T)), 1e-18, 1.0)
        log_rot = float(np.sum(np.log(eigs_norm)) + np.sum(np.log(caps)))
        return float(0.5 * (np.sum(np.log(pos_eigs)) + log_rot))

    # Free / held 3D orientation: cap at compact symmetry-quotient cell variance
    if kind == "washer":
        rot_var_cap = math.radians(10.0) ** 2 if resting else 1.0
    elif kind == "nut":
        rot_var_cap = ((8.0 * math.pi**2 / 12.0) / ((2.0 * math.pi) ** 1.5)) ** (2.0 / 3.0)
    elif kind == "bolt":
        rot_var_cap = ((8.0 * math.pi**2 / 6.0) / ((2.0 * math.pi) ** 1.5)) ** (2.0 / 3.0)
    else:
        rot_var_cap = ((8.0 * math.pi**2) / ((2.0 * math.pi) ** 1.5)) ** (2.0 / 3.0)
    rot_eigs = np.clip(np.linalg.eigvalsh(rot_cov), 1e-18, rot_var_cap)
    return float(0.5 * (np.sum(np.log(pos_eigs)) + np.sum(np.log(rot_eigs))))


@cache
def sensor_model():
    return json.loads(Path(__file__).with_name("observation_r3.json").read_text())


def pose_features(o):
    return np.r_[
        1.0,
        np.log(len(o["views"])),
        np.log1p(o["area_px"]),
        o["object_type"] == "nut",
        o["object_type"] == "washer",
    ]


def detection_features(radius, fraction):
    return np.column_stack([np.ones(len(radius)), np.log(np.maximum(1, (2 * radius) ** 2)), fraction])


def retained(features, threshold):
    """P(a visible part keeps a heatmap peak above this view's first omitted maximum).

    Fitted on MuJoCo seeds 2-7: a logistic for owning any local maximum, and a Gaussian on the
    logit height of its best maximum. The view's observed truncation level enters directly."""
    (model,) = require(calibration(), "detection")
    sigma = model["height_sigma"]
    tail = 1.0 if not np.isfinite(threshold) else norm.sf((threshold - features @ model["height"]) / sigma)
    return expit(features[:, : len(model["peak"])] @ model["peak"]) * tail


_FIT_POOL_ESTIMATOR = None
_MODE_ARRAY_FIELDS = (
    "K",
    "T",
    "grad",
    "uv",
    "classes",
    "reg",
    "ray",
    "endpoints",
    "occluder",
    "heat",
    "shared_rotation",
)


def _fit_pool_worker_init(estimator):
    """Receive the static estimator once in each persistent fit worker."""
    global _FIT_POOL_ESTIMATOR
    _FIT_POOL_ESTIMATOR = estimator


def _pack_modes_shared(modes):
    """Pack variable-sized mode arrays into one shared-memory segment for zero-copy workers."""
    layout = {}
    chunks = []
    offset = 0
    for view, mode in modes.items():
        fields = {}
        for field in _MODE_ARRAY_FIELDS:
            value = getattr(mode, field)
            if value is None:
                fields[field] = None
                continue
            arr = np.ascontiguousarray(value)
            data = arr.tobytes()
            fields[field] = (offset, arr.dtype.str, tuple(arr.shape))
            chunks.append(data)
            offset += len(data)
        layout[view] = {"threshold": float(mode.threshold), "fields": fields}
    blob = b"".join(chunks)
    shm = multiprocessing.shared_memory.SharedMemory(create=True, size=max(1, len(blob)))
    if blob:
        shm.buf[: len(blob)] = blob
    return shm, layout


def _unpack_modes_shared(shm, layout):
    modes = {}
    for view, entry in layout.items():
        values = {}
        for field, spec in entry["fields"].items():
            if spec is None:
                values[field] = None
                continue
            offset, dtype, shape = spec
            dt = np.dtype(dtype)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            values[field] = np.frombuffer(shm.buf[offset : offset + nbytes], dtype=dt).reshape(shape)
        modes[view] = Modes(
            values["K"],
            values["T"],
            values["grad"],
            values["uv"],
            values["classes"],
            values["reg"],
            values["ray"],
            values["endpoints"],
            values["occluder"],
            entry["threshold"],
            values["heat"],
            values["shared_rotation"],
        )
    return modes


def _fit_mode_shared_worker(task):
    """Fit one seed in a persistent worker using shared-memory mode arrays."""
    (
        obj_idx,
        label,
        start,
        views,
        assignment,
        shm_name,
        layout,
        plane,
        calibration_covariance,
        vertices,
        part,
        held_centre,
    ) = task
    shm = multiprocessing.shared_memory.SharedMemory(name=shm_name)
    # Parent owns unlinking. Prevent each short-lived worker resource tracker from treating the
    # intentionally shared segment as a worker-owned leak.
    multiprocessing.resource_tracker.unregister(shm._name, "shared_memory")
    try:
        modes = _unpack_modes_shared(shm, layout)
        result = (
            obj_idx,
            label,
            _FIT_POOL_ESTIMATOR._fit_mode(
                start, views, assignment, modes, plane, calibration_covariance, vertices, part, held_centre
            ),
        )
        del modes
        return result
    finally:
        shm.close()


def part_presence(classes):
    """Detector evidence that any catalogue part is present.

    Part channels are independent sigmoid heads. Class uncertainty splits mass across similar
    nuts/washers, so the maximum channel is not the foreground probability.
    """
    p = np.clip(classes, 0.0, 1.0)
    return 1.0 - np.prod(1.0 - p, axis=0)


def image_modes(frame, maps, T, occluder=None):
    hm, reg = maps
    prob = hm[: len(PARTS)].max(0)
    maxima = prob == cv2.dilate(prob, np.ones((3, 3), np.uint8))
    y, x = np.nonzero(maxima)
    # Quadrature budget for multimodal association, not a confidence cut. The first omitted
    # maximum is observed: a part is retained only if its own peak exceeds it (detected_probability).
    order = np.argsort(-prob[y, x], kind="stable")
    budget = sensor_model()["peak_budget"]
    threshold = (
        float(logit(np.clip(prob[y[order[budget]], x[order[budget]]], 1e-7, 1 - 1e-7)))
        if len(order) > budget
        else -np.inf
    )
    take = order[:budget]
    y, x = y[take], x[take]
    uv = heatmap_pixels(x, y, reg[:2, y, x].T)
    end = heatmap_pixels(x[:, None], y[:, None], 16 * reg[3:7, y, x].T.reshape(-1, 2, 2))
    ray = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(frame.K).T @ T[:3, :3].T
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    return Modes(
        frame.K,
        T,
        gradients(frame.rgb),
        uv,
        hm[: len(PARTS), y, x].T,
        reg[:, y, x].T,
        ray,
        end,
        occluder,
        threshold,
        prob,
    )


def _hat(v):
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _so3_right_jacobian(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * X + (X @ X) / 6.0
    return (
        np.eye(3)
        - ((1.0 - math.cos(theta)) / theta**2) * X
        + ((theta - math.sin(theta)) / theta**3) * (X @ X)
    )


def _so3_left_jacobian(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * X + (X @ X) / 6.0
    return (
        np.eye(3)
        + ((1.0 - math.cos(theta)) / theta**2) * X
        + ((theta - math.sin(theta)) / theta**3) * (X @ X)
    )


def _so3_left_jacobian_inverse(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * X + (X @ X) / 12.0
    return (
        np.eye(3)
        - 0.5 * X
        + (1.0 / theta**2 - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))) * (X @ X)
    )


def _projection_jacobian(world, T, K):
    q = np.asarray(world, dtype=np.float64)
    p = (q - T[:3, 3]) @ T[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    px, py, pz = map(float, p)
    Jc = np.array([[fx / pz, 0.0, -fx * px / pz**2], [0.0, fy / pz, -fy * py / pz**2]])
    return Jc @ T[:3, :3].T


def _projection_jacobians(world, T, K):
    world = np.asarray(world, dtype=np.float64)
    p = (world - T[:3, 3]) @ T[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    z = p[:, 2]
    Jc = np.zeros((len(world), 2, 3))
    Jc[:, 0, 0] = fx / z
    Jc[:, 1, 1] = fy / z
    Jc[:, 0, 2] = -fx * p[:, 0] / z**2
    Jc[:, 1, 2] = -fy * p[:, 1] / z**2
    return Jc @ T[:3, :3].T


def _hat_batch(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1] = -v[:, 2]
    out[:, 0, 2] = v[:, 1]
    out[:, 1, 0] = v[:, 2]
    out[:, 1, 2] = -v[:, 0]
    out[:, 2, 0] = -v[:, 1]
    out[:, 2, 1] = v[:, 0]
    return out


def _projection_correction_jacobians(world, T, K, correction):
    """Pixel derivative wrt one camera's world-axis retract correction."""
    world = np.asarray(world, dtype=np.float64)
    correction = np.asarray(correction, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3] + correction[:3]
    xrot = correction[3:]
    inverse_rotation = rodrigues(-xrot)
    cam = retract(T, correction)
    p = (world - t) @ cam[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    z = p[:, 2]
    Jc = np.zeros((len(world), 2, 3))
    Jc[:, 0, 0] = fx / z
    Jc[:, 1, 1] = fy / z
    Jc[:, 0, 2] = -fx * p[:, 0] / z**2
    Jc[:, 1, 2] = -fy * p[:, 1] / z**2
    dtranslation = -R.T @ inverse_rotation
    rotated_rel = (world - t) @ inverse_rotation.T
    drotation = np.matmul(R.T, _hat_batch(rotated_rel) @ _so3_left_jacobian(-xrot))
    dpose = np.concatenate((np.broadcast_to(dtranslation, (len(world), 3, 3)), drotation), axis=2)
    return Jc @ dpose


def _landmark_residual(noise, delta, score, in_front, area):
    """Robust residual, its hit probability, scale, and scale derivative in one evaluation."""
    square = np.einsum("ij,ij->i", delta, delta)
    _, peak, tail = noise.terms(score, square, area)
    hit_log = np.where(in_front, peak + tail, -np.inf)
    loss = 2 * np.maximum(0.0, np.logaddexp(0.0, peak) - np.logaddexp(0.0, hit_log))
    ratio = expit(peak) * (noise.dof + noise.dimension) / (noise.dof * noise.sigma_px**2)
    scale = np.sqrt(np.divide(loss, square, out=ratio.copy(), where=square > 1e-12))
    residual = delta * scale[:, None]
    residual[~in_front] = 0
    residual[~in_front, 0] = np.sqrt(loss[~in_front])
    active = in_front & np.isfinite(hit_log) & (loss > 0.0) & (square > 1e-12)
    dloss = (noise.dof + noise.dimension) * expit(hit_log) / (noise.dof * noise.sigma_px**2 + square)
    dscale = np.zeros_like(scale)
    numerator = np.zeros_like(scale)
    numerator[active] = (dloss[active] * square[active] - loss[active]) / (
        2.0 * scale[active] * square[active] ** 2
    )
    dscale[active] = numerator[active]
    return residual, expit(hit_log), scale, dscale


def triangulate(cameras, rays, weights=None):
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    if weights is not None:
        projectors = projectors * weights[:, None, None]
    A = projectors.sum(0)
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("parallel rays cannot localize an object")
    return np.linalg.solve(A, np.einsum("nij,nj->i", projectors, cameras))


class JointPose:
    def __init__(self, assets):
        cfg = json.loads(Path(__file__).with_name("part_noise.json").read_text())
        self.center = LandmarkNoise(**cfg["part"])
        self.sensor = sensor_model()
        self.edge = LandmarkNoise(**self.sensor["part_edge"])
        self.confusion = np.asarray(self.sensor["confusion"])
        table = json.loads((assets / "cell/cell.json").read_text())["table"]
        self.table_size = np.asarray(table["size"])
        self.table_xy = np.asarray(table["centre_xy"])
        self.table_yaw = np.deg2rad(table["yaw_deg"])
        self.cad = {}
        self.cad_size = {}
        self.cad_half_height = {}
        self.cad_rest_faces = {}
        manifest = json.loads((assets / "fasteners/manifest.json").read_text())
        for part in manifest["parts"]:
            path = assets / "fasteners" / part["file"]
            xyz = np.asarray(trimesh.load_mesh(path, process=False).vertices, dtype=np.float64)
            verts = np.ascontiguousarray(xyz[ConvexHull(xyz).vertices], dtype=np.float64)
            self.cad[path.stem] = (verts, part)
            self.cad_size[path.stem] = float(np.ptp(verts, axis=0).max())
            self.cad_half_height[path.stem] = float(
                (np.ptp(verts[:, 1]) if path.stem.startswith("bolt") else np.ptp(verts[:, 2])) / 2
            )
            self.cad_rest_faces[path.stem] = _stable_rest_faces(verts)

        self.scene_height = max(np.ptp(v, axis=0).max() for v, _ in self.cad.values())
        self.allowed_classes = None

    def _part_size(self, name: str) -> float:
        cache = getattr(self, "cad_size", None)
        if cache is not None and name in cache:
            return cache[name]
        return float(np.ptp(self.cad[name][0], axis=0).max())

    def _part_half_height(self, name: str) -> float:
        cache = getattr(self, "cad_half_height", None)
        if cache is not None and name in cache:
            return cache[name]
        verts = self.cad[name][0]
        return float((np.ptp(verts[:, 1]) if name.startswith("bolt") else np.ptp(verts[:, 2])) / 2)

    def detected_probability(self, X, m, size):
        uv, front = project_points(np.atleast_2d(X), m.T, m.K)
        z = ((np.atleast_2d(X) - m.T[:3, 3]) @ m.T[:3, :3])[:, 2]
        focal = np.sqrt(m.K[0, 0] * m.K[1, 1])
        radius = 0.5 * focal * size / np.maximum(z, np.finfo(float).eps)
        low = np.maximum(uv - radius[:, None], 0)
        high = np.minimum(uv + radius[:, None], [640, 360])
        fraction = np.maximum(high - low, 0).prod(1) / np.maximum((2 * radius) ** 2, 1)
        if m.occluder is not None:
            x, y = np.clip(np.rint(uv).astype(int), 0, [639, 359]).T
            depth = m.occluder[y, x]
            fraction *= (depth <= 0) | (z - size / 2 <= depth)
        return front * (fraction > 0) * retained(detection_features(radius, fraction), m.threshold)

    def associate(self, modes, plane, held_centre=None, calibration_covariance=None):
        """Select mutually exclusive stereo groupings. Unclaimed peaks remain Bernoulli objects."""
        views = list(modes)
        prob = {
            v: m.classes / np.maximum(m.classes.sum(1, keepdims=True), 1e-30) @ self.confusion
            for v, m in modes.items()
        }
        a, b = self.sensor["foreground"]
        presence = {v: part_presence(m.classes.T) for v, m in modes.items()}
        odds = {v: a + b * logit(np.clip(presence[v], 1e-7, 1 - 1e-7)) for v, m in modes.items()}
        candidates = {}
        singles = {}
        normal = np.r_[-np.array(plane[:2]), 1.0]
        volume = self.table_size.prod() * self.scene_height

        def log_detection(X, m, size):
            detected = float(self.detected_probability(X, m, size)[0])
            return 0.0 if detected > 0.0 else -np.inf

        for v, m in modes.items():
            for i, r in enumerate(m.ray):
                origin = m.T[:3, 3]
                name = PARTS[prob[v][i].argmax()]
                size = self._part_size(name)
                height = self._part_half_height(name)
                # Gaussian table-height prior plus finite workspace depth handles grazing rays.
                mu = np.linalg.norm(np.r_[self.table_xy, plane[2]] - origin)
                var = self.table_size.max() ** 2 / 12
                hvar = (self.scene_height**2) / 12
                slope = normal @ r
                depth = (mu / var + slope * (plane[2] + height - normal @ origin) / hvar) / (
                    1 / var + slope * slope / hvar
                )
                X = origin + r * max(height, depth)
                if held_centre is not None:
                    X = origin + r * max(height, (held_centre - origin) @ r)
                missed = sum(
                    np.log1p(-np.clip(self.detected_probability(X, modes[w], size)[0], 0, 1 - 1e-12))
                    for w in views
                    if w != v
                )
                detected = log_detection(X, m, size)
                singles[v, i] = (float(odds[v][i] + detected + missed), prob[v][i], X)

        def view_noise(X, v):
            noise = self.center
            if calibration_covariance is not None and v in ("left", "right"):
                m = modes[v]
                cols = slice(0, 6) if v == "left" else slice(6, 12)
                J = _projection_correction_jacobians(np.atleast_2d(X), m.T, m.K, np.zeros(6))[0]
                pixel_variance = float(np.trace(J @ np.asarray(calibration_covariance)[cols, cols] @ J.T) / 2)
                if np.isfinite(pixel_variance) and pixel_variance > 0.0:
                    noise = LandmarkNoise(
                        self.center.intercept,
                        self.center.logit_gain,
                        float(np.sqrt(self.center.sigma_px**2 + pixel_variance)),
                        self.center.dof,
                        self.center.dimension,
                    )
            return noise

        def evidence(X, v):
            m = modes[v]
            xy, front = project_points(X[None], m.T, m.K)
            if not front[0]:
                return np.full(len(m.uv), -np.inf)
            sq = ((xy - m.uv) ** 2).sum(1)
            noise = view_noise(X, v)
            _, _, tail = noise.terms(presence[v], sq, 1)
            detected = np.full(len(sq), -np.inf)
            det_by_size = {}
            for i in range(len(sq)):
                name = PARTS[prob[v][i].argmax()]
                size = self._part_size(name)
                d_log = det_by_size.get(size)
                if d_log is None:
                    d_log = log_detection(X, m, size)
                    det_by_size[size] = d_log
                detected[i] = d_log
            return (
                odds[v]
                + detected
                + np.log(m.grad.shape[1] * m.grad.shape[2] / (2 * np.pi * noise.sigma_px**2))
                + tail
            )

        for a, b in combinations(views, 2):
            ma, mb = modes[a], modes[b]
            for ia, ib in product(range(len(ma.uv)), range(len(mb.uv))):
                rays = np.stack((ma.ray[ia], mb.ray[ib]))
                origins = np.stack((ma.T[:3, 3], mb.T[:3, 3]))
                try:
                    X = triangulate(origins, rays)
                except ValueError:
                    continue
                if np.any(((X - origins) * rays).sum(1) <= 0):
                    continue
                used = {a: ia, b: ib}
                ev = evidence(X, a)[ia] + evidence(X, b)[ib] + np.log(prob[a][ia] * prob[b][ib] * len(PARTS))
                J = []
                for v, m in ((a, ma), (b, mb)):
                    cam = (X - m.T[:3, 3]) @ m.T[:3, :3]
                    xy = cam[:2] / cam[2]
                    sigma = view_noise(X, v).sigma_px
                    J.append(
                        ((m.K[:2, :2] @ np.column_stack([np.eye(2), -xy]) @ m.T[:3, :3].T) / cam[2]) / sigma
                    )
                J = np.vstack(J)
                sign, ld = np.linalg.slogdet(J.T @ J)
                if sign <= 0 or not np.isfinite(ev).any():
                    continue  # Degenerate stereo grouping; both peaks retain their single-view hypothesis.
                ev += 1.5 * np.log(2 * np.pi) - 0.5 * ld - np.log(volume)
                # The prior is centred on the surveyed workspace, not at infinity.
                if held_centre is None:
                    ev -= 0.5 * ((normal @ X - plane[2]) / self.scene_height) ** 2

                def store(ids, score, _X=X):
                    key = tuple(sorted(ids.items()))
                    gain = float(logsumexp(score))
                    if np.isfinite(gain) and (key not in candidates or candidates[key][0] < gain):
                        candidates[key] = (gain, softmax(score), _X)

                for v in views:
                    if v in used:
                        continue
                    likelihood = evidence(X, v)
                    # The extra view may contribute a match or a missed detection.
                    joint = likelihood[:, None] + np.log(prob[v] * len(PARTS))
                    size = self._part_size(PARTS[ev.argmax()])
                    miss = np.log1p(-np.clip(self.detected_probability(X, modes[v], size)[0], 0, 1 - 1e-12))
                    for idx, row in enumerate(joint):
                        store({**used, v: idx}, ev + row)
                    ev = ev + miss
                store(used, ev)
        candidates.update({(p,): val for p, val in singles.items()})
        marginal, chosen = partition({g: v[0] for g, v in candidates.items()}, singles)
        used = {p for g in chosen for p in g}
        # A representative's anchor defines its Bernoulli event. A group cannot count
        # twice when it joins anchors from two competing representatives.
        reps = [*chosen, *[(p,) for p in singles if p not in used]]
        anchors = {max(g, key=lambda p: singles[p][0]): g for g in reps}
        owned = {g: [] for g in reps}
        for h, w in marginal.items():
            hits = [p for p in h if p in anchors]
            if hits:
                owner = max(hits, key=lambda p: (len(set(anchors[p]) & set(h)), singles[p][0]))
                owned[anchors[owner]].append((w, candidates[h][1]))
        return [
            (
                dict(g),
                min(1.0, sum(w for w, _ in items)),
                sum(w * c for w, c in items) / sum(w for w, _ in items)
                if sum(w for w, _ in items) > 0
                else candidates[g][1],
                candidates[g][2],
            )
            for g, items in owned.items()
        ]

    def estimate(self, modes, plane, calibration_covariance, held_centre=None, allowed_classes=None):
        result = []
        associations = []
        allowed = getattr(self, "allowed_classes", None) if allowed_classes is None else allowed_classes
        for assignment, probability, probs, X in self.associate(
            modes, plane, held_centre, calibration_covariance
        ):
            if held_centre is not None and "wrist" not in assignment:
                continue
            idx = int(probs.argmax())
            name = PARTS[idx]
            if allowed is not None and name not in allowed:
                continue
            associations.append((assignment, probability, probs, X, name))
        multiview = {name for assignment, _, _, _, name in associations if len(assignment) > 1}
        flip = np.diag([-1.0, 1.0, -1.0])
        prepared = []
        for assignment, probability, probs, X, name in associations:
            # A faint one-camera duplicate of a class already triangulated in several cameras costs
            # several CAD fits but carries no decision mass. Keep faint singletons: they may be the
            # only evidence for a heavily occluded real part.
            if len(assignment) == 1 and probability < 0.05 and name in multiview:
                continue
            vertices, part = self.cad[name]
            views = list(assignment)
            centres = np.stack([modes[v].T[:3, 3] for v in views])
            kind = part["kind"]
            T = np.eye(4)
            T[:3, 3] = X
            if kind == "bolt":
                ends = []
                for n in (0, 1):
                    rays = []
                    for v, i in assignment.items():
                        m = modes[v]
                        ray = m.T[:3, :3] @ np.linalg.solve(m.K, [*m.endpoints[i, n], 1])
                        rays.append(ray / np.linalg.norm(ray))
                    if (
                        len(views) > 1
                        and np.linalg.matrix_rank(
                            np.eye(3) - np.mean(np.einsum("ni,nj->nij", rays, rays), axis=0)
                        )
                        == 3
                    ):
                        ends.append(triangulate(centres, np.stack(rays)))
                    else:
                        ends.append(centres[0] + rays[0] * np.linalg.norm(X - centres[0]))
                axis = ends[0] - ends[1]
                axis = (
                    axis / np.linalg.norm(axis)
                    if np.linalg.norm(axis) > np.finfo(float).eps
                    else np.array([1.0, 0.0, 0.0])
                )
                alt = np.eye(3)[np.argmin(abs(axis))]
                cross = np.cross(alt, axis)
                cross /= np.linalg.norm(cross)
                T[:3, :3] = np.column_stack([axis, cross, np.cross(axis, cross)])
            elif kind == "nut":
                angles = [
                    np.arctan2(modes[v].reg[i, 8], modes[v].reg[i, 7])
                    + 6 * np.arctan2(modes[v].T[1, 0], modes[v].T[0, 0])
                    for v, i in assignment.items()
                ]
                az_nut = float(np.angle(np.mean(np.exp(1j * np.array(angles)))) / 6)
                ca, sa = math.cos(az_nut), math.sin(az_nut)
                T[:3, :3] = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            seeds = [("direct", T.copy())]
            reverse = T.copy()
            reverse[:3, :3] = T[:3, :3] @ flip
            seeds.append(("flip", reverse))
            if kind == "nut":
                # The nut can rest on a hex flat instead of either broad annular face. Its horizontal
                # bore yaw is independent of the camera direction; seed the circle coarsely rather than
                # only the two/three viewing rays, which can be more than 50 degrees away.
                for yaw_index, yaw in enumerate(np.linspace(0.0, np.pi, 4, endpoint=False)):
                    cy, sy = math.cos(yaw), math.sin(yaw)
                    Rz_y = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
                    for sign in (-1, 1):
                        Ry_s = np.array([[0.0, 0.0, float(sign)], [0.0, 1.0, 0.0], [-float(sign), 0.0, 0.0]])
                        P = T.copy()
                        P[:3, :3] = Rz_y @ Ry_s
                        seeds.append((f"side_{sign:+d}_{yaw_index}", P))
            if kind == "bolt" and held_centre is None:
                # Propose CAD standing support hypotheses along the estimated table-plane normal
                # for any tabletop bolt evidence configuration (one common support proposal).
                n_pl = np.array([-float(plane[0]), -float(plane[1]), 1.0], dtype=np.float64)
                n_pl /= max(float(np.linalg.norm(n_pl)), np.finfo(float).eps)
                for sign, ulabel in ((-1.0, "upright_down"), (1.0, "upright_up")):
                    ax_u = sign * n_pl
                    alt_u = np.eye(3)[int(np.argmin(np.abs(ax_u)))]
                    cr_u = np.cross(alt_u, ax_u)
                    cr_u /= max(float(np.linalg.norm(cr_u)), np.finfo(float).eps)
                    P_u = T.copy()
                    P_u[:3, :3] = np.column_stack([ax_u, cr_u, np.cross(ax_u, cr_u)])
                    seeds.append((ulabel, P_u))
            if kind == "bolt" and len(views) == 1:
                # Projected length fixes only the magnitude of the out-of-plane tilt.
                ray = modes[views[0]].ray[assignment[views[0]]]
                distance = np.linalg.norm(X - centres[0])
                m = modes[views[0]]
                length = np.linalg.norm(np.diff(m.endpoints[assignment[views[0]]], axis=0))
                fraction = min(
                    1.0,
                    length
                    * distance
                    / (np.sqrt(m.K[0, 0] * m.K[1, 1]) * (part["length"] + 0.5 * part["head_height"])),
                )
                tilt = np.arccos(fraction)
                for sign, label in ((1, "near"), (-1, "far")):
                    R = rodrigues(sign * tilt * np.cross(T[:3, 0], ray))
                    P = T.copy()
                    P[:3, :3] = R @ T[:3, :3]
                    seeds.append((label, P))
                    Q = P.copy()
                    Q[:3, :3] = P[:3, :3] @ flip
                    seeds.append((label + "_flip", Q))
            # Select extra calibrated contour views ONCE per object (shared identically across all
            # orientation seeds so log_mass values remain strictly comparable). Only include an
            # unassigned view when the object's full CAD bounding sphere projects inside the image,
            # the centre is unoccluded, and (for wrist) the camera is actively aimed closer than
            # the side cameras (avoiding parked/off-axis home wrist frames injecting clutter).
            contour_views = list(views)
            if (
                held_centre is None
                and len(modes) > len(contour_views)
                and getattr(self, "sensor", None) is not None
            ):
                r_obj = float(np.max(np.linalg.norm(vertices, axis=1))) if len(vertices) else 0.0
                pad_px = float(self.sensor["radius"] + 1)
                side_dists = [
                    float(np.linalg.norm(X - modes[vs].T[:3, 3])) for vs in ("left", "right") if vs in modes
                ]
                min_side_dist = min(side_dists) if side_dists else float("inf")
                for v_extra, m_ex in modes.items():
                    if v_extra in contour_views:
                        continue
                    rel_c = m_ex.T[:3, :3].T @ (X - m_ex.T[:3, 3])
                    z_c = float(rel_c[2])
                    if z_c <= max(r_obj + 0.02, 0.05):
                        continue
                    dist_c = float(np.linalg.norm(rel_c))
                    # Include unassigned wrist contours only for close, centered active views.
                    if v_extra == "wrist" and (dist_c >= min_side_dist or (z_c / max(dist_c, 1e-9)) < 0.92):
                        continue
                    H_ex, W_ex = m_ex.grad.shape[1:]
                    u_c = float(m_ex.K[0, 0] * rel_c[0] / z_c + m_ex.K[0, 2])
                    v_c = float(m_ex.K[1, 1] * rel_c[1] / z_c + m_ex.K[1, 2])
                    r_px = float(max(m_ex.K[0, 0], m_ex.K[1, 1]) * r_obj / z_c)
                    if not (
                        u_c - r_px >= pad_px
                        and u_c + r_px < float(W_ex) - pad_px
                        and v_c - r_px >= pad_px
                        and v_c + r_px < float(H_ex) - pad_px
                    ):
                        continue
                    if m_ex.occluder is not None:
                        ix_c = int(np.clip(round(u_c), 0, m_ex.occluder.shape[1] - 1))
                        iy_c = int(np.clip(round(v_c), 0, m_ex.occluder.shape[0] - 1))
                        d_occ_c = float(m_ex.occluder[iy_c, ix_c])
                        if d_occ_c > 0.0 and z_c > d_occ_c + r_obj:
                            continue
                    contour_views.append(v_extra)
            prepared.append(
                (assignment, probability, probs, name, vertices, part, views, kind, seeds, contour_views)
            )

        if not prepared:
            return result

        fitted_per_obj = None
        total_seeds = sum(len(item[8]) for item in prepared)
        workers = int(os.environ.get("JOINT_POSE_FIT_WORKERS", "4"))
        if workers > 1 and total_seeds > 1:
            shm = None
            try:
                shm, layout = _pack_modes_shared(modes)
                if (
                    getattr(self, "_fit_pool", None) is None
                    or getattr(self, "_fit_pool_workers", 0) != workers
                ):
                    self.close()
                    ctx = multiprocessing.get_context("spawn")
                    self._fit_pool = ctx.Pool(
                        processes=workers, initializer=_fit_pool_worker_init, initargs=(self,)
                    )
                    self._fit_pool_workers = workers
                tasks = [
                    (
                        obj_idx,
                        label,
                        start.copy(),
                        contour_views,
                        assignment,
                        shm.name,
                        layout,
                        plane,
                        calibration_covariance,
                        vertices,
                        part,
                        held_centre,
                    )
                    for obj_idx, (
                        assignment,
                        _prob,
                        _probs,
                        _name,
                        vertices,
                        part,
                        _views,
                        _kind,
                        seeds,
                        contour_views,
                    ) in enumerate(prepared)
                    for label, start in seeds
                ]
                fitted_per_obj = [{} for _ in prepared]
                for obj_idx, label, fit in self._fit_pool.map(_fit_mode_shared_worker, tasks, chunksize=1):
                    fitted_per_obj[obj_idx][label] = fit
            except (OSError, RuntimeError, AttributeError, ValueError):
                fitted_per_obj = None
            finally:
                if shm is not None:
                    shm.close()
                    shm.unlink()

        for obj_idx, (
            assignment,
            probability,
            probs,
            name,
            vertices,
            part,
            views,
            kind,
            seeds,
            contour_views,
        ) in enumerate(prepared):
            if fitted_per_obj is not None:
                fitted_by_label = fitted_per_obj[obj_idx]
            else:
                fitted_by_label = {
                    label: self._fit_mode(
                        start,
                        contour_views,
                        assignment,
                        modes,
                        plane,
                        calibration_covariance,
                        vertices,
                        part,
                        held_centre,
                    )
                    for label, start in seeds
                }
            fitted = [fitted_by_label[label] for label, _ in seeds]
            # Starts reaching the same quotient basin (within 3 deg) are not separate observations.
            distinct = []
            for (label, _), fit in sorted(
                zip(seeds, fitted, strict=True), key=lambda item: -item[1]["log_mass"]
            ):
                if not any(
                    np.linalg.norm(quotient_error(fit["pose"], other["pose"], kind)[3:]) < 0.05
                    for other in distinct
                ):
                    distinct.append(dict(fit, label=label))
            mass = softmax([m["log_mass"] for m in distinct])
            for mode, w in zip(distinct, mass, strict=True):
                mode["weight"] = float(w)
            best = distinct[0]
            T = best["pose"]
            result.append(
                {
                    "object_type": kind,
                    "class": name,
                    "T_world_object": T,
                    "covariance": best["covariance"],
                    "shared_jacobian": best["shared_jacobian"],
                    "pose_modes": distinct,
                    "area_px": best["area_px"],
                    "converged": best["converged"],
                    "raw_existence": probability,
                    "existence_probability": probability,
                    "assignment": assignment,
                    "class_distribution": dict(zip(PARTS, probs.tolist(), strict=True)),
                    "views": views,
                    "symmetry_modes": {
                        "axis": [1, 0, 0] if kind == "bolt" else [0, 0, 1],
                        "group": {"washer": "O(2)", "nut": "D6"}.get(kind, "C6"),
                    },
                }
            )
        return result

    def close(self):
        pool = getattr(self, "_fit_pool", None)
        self._fit_pool = None
        self._fit_pool_workers = 0
        if pool is not None:
            pool.terminate()
            pool.join()

    def _fit_mode(
        self, T, views, assignment, modes, plane, calibration_covariance, vertices, part, held_centre
    ):
        kind = part["kind"]
        start = T.copy()
        radius = self.sensor["radius"]
        # RMS log-coordinate of a Haar-uniform rotation; E(theta^2)=pi^2/3+2.
        sigma = np.r_[
            np.tile(self.table_size.max() / np.sqrt(12), 3), np.tile(np.sqrt((np.pi**2 / 3 + 2) / 3), 3)
        ]
        converged = True
        previous = None
        # Calibration-derived depth standard deviation for continuous occluder visibility.
        cal_c = np.asarray(calibration_covariance, dtype=np.float64)
        cam_pos_var = (
            float(np.mean(np.diag(cal_c[:3, :3])) + np.mean(np.diag(cal_c[6:9, 6:9]))) * 0.5
            + float(max(cal_c[14, 14], 0.0))
            if cal_c.shape == (15, 15)
            else 0.0
        )
        sigma_depth = max(math.sqrt(max(cam_pos_var, 0.0)), float(np.finfo(np.float32).eps))
        # `views` already holds the equal-support contour view set selected once per object.
        contour_views = list(views)
        # Reassociate contours until their pixel locations stop moving at sensor precision.
        # A bounded evaluation budget returns an explicitly unconverged estimate on cycles.
        for _ in range(12):
            contours = {}
            vis_sum = 0.0
            vis_count = 0
            for v in contour_views:
                m = modes[v]
                support = support_points(vertices, np.linalg.solve(m.T, T), m.K)
                if support is not None:
                    local, uv, n = support
                    H_m, W_m = m.grad.shape[1:]
                    pad_px = float(radius + 1)
                    in_frame = (
                        (uv[:, 0] >= pad_px)
                        & (uv[:, 0] < float(W_m) - pad_px)
                        & (uv[:, 1] >= pad_px)
                        & (uv[:, 1] < float(H_m) - pad_px)
                    )
                    w_vis = (
                        np.where(in_frame, 1.0, 0.0)
                        if v not in assignment
                        else np.ones(len(uv), dtype=np.float64)
                    )
                    if held_centre is None and m.occluder is not None and len(uv):
                        world_s = local @ T[:3, :3].T + T[:3, 3]
                        z_s = ((world_s - m.T[:3, 3]) @ m.T[:3, :3])[:, 2]
                        ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, m.occluder.shape[1] - 1)
                        iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, m.occluder.shape[0] - 1)
                        d_occ = m.occluder[iy, ix]
                        # Continuous one-sided visibility: unoccluded points in front of or
                        # resting on a supporting surface (z_s <= d_occ) retain unit weight 1.0,
                        # while points genuinely behind a closer occluder (z_s > d_occ) decay
                        # continuously via 2 * expit((d_occ - z_s) / sigma_depth) from 1.0 to 0.
                        behind_mask = (d_occ > 0.0) & (z_s > d_occ)
                        if np.any(behind_mask):
                            w_vis[behind_mask] *= 2.0 * expit(
                                (d_occ[behind_mask] - z_s[behind_mask]) / sigma_depth
                            )
                        vis_sum += float(np.sum(w_vis))
                        vis_count += len(uv)
                    observed, score = peaks(m.grad, uv, n, radius)
                    contours[v] = (local, n, observed, score * w_vis)
            eval_cache = {}

            def evaluate(x, shared=None, want_shared=False, _T=T, _contours=contours):
                P = retract(_T, x)
                out = []
                rows = []
                shared_rows = []
                dc = np.zeros(15) if shared is None else shared
                prior_rotation = log_so3(P[:3, :3] @ start[:3, :3].T)
                delta = np.r_[P[:3, 3] - start[:3, 3], prior_rotation]
                out.append(delta / sigma)

                xrot = np.asarray(x[3:], dtype=np.float64)
                if np.linalg.norm(xrot) < 1e-12:
                    rotation_factor = np.eye(3)
                else:
                    rotation_factor = rodrigues(xrot) @ _so3_right_jacobian(xrot)
                prior_jacobian = np.diag(1.0 / sigma)
                prior_jacobian[3:, 3:] = (
                    _so3_left_jacobian_inverse(prior_rotation) @ rotation_factor / sigma[3:, None]
                )
                rows.append(prior_jacobian)
                shared_rows.append(np.zeros((6, 15)))

                def point_jacobian(local):
                    J = np.zeros((3, 6))
                    J[:, :3] = np.eye(3)
                    local = np.asarray(local, dtype=np.float64)
                    if np.any(local):
                        rotated = P[:3, :3] @ local
                        J[:, 3:] = -_hat(rotated) @ rotation_factor
                    return J

                def point_jacobians(local):
                    local = np.asarray(local, dtype=np.float64)
                    rotated = local @ P[:3, :3].T
                    count = len(local)
                    J = np.zeros((count, 3, 6))
                    J[:, :, :3] = np.eye(3)
                    hats = np.zeros((count, 3, 3))
                    hats[:, 0, 1] = -rotated[:, 2]
                    hats[:, 0, 2] = rotated[:, 1]
                    hats[:, 1, 0] = rotated[:, 2]
                    hats[:, 1, 2] = -rotated[:, 0]
                    hats[:, 2, 0] = -rotated[:, 1]
                    hats[:, 2, 1] = rotated[:, 0]
                    J[:, :, 3:] = -hats @ rotation_factor
                    return J

                def append_shared(local, view, rotation_chain=None):
                    rows_out = np.zeros((len(local), 15))
                    if view == "left":
                        cols = slice(0, 6)
                    elif view == "right":
                        cols = slice(6, 12)
                    else:
                        shared_rows.append(rows_out)
                        return
                    if rotation_chain is not None:
                        local = local @ rotation_chain
                    rows_out[:, cols] = local
                    shared_rows.append(rows_out)

                if len(views) == 1 and held_centre is None:
                    pl = plane + dc[12:15]
                    rel = vertices @ P[:3, :3].T
                    lowest = np.argmin(rel[:, 2])
                    contact = P[:3, 3] + rel[lowest]
                    # Perceived-plane contact sigma from plane/calibration height uncertainty, not largest part height.
                    plane_z_std = math.sqrt(max(float(cal_c[14, 14]), 0.0)) if cal_c.shape == (15, 15) else 0.0
                    denominator = max(plane_z_std * 2.0, 0.006)
                    out.append(np.atleast_1d((contact[2] - pl[2] - pl[:2] @ contact[:2]) / denominator))
                    Jp = point_jacobian(vertices[lowest])
                    row = np.r_[-pl[0], -pl[1], 1.0] @ Jp[:3] / denominator
                    rows.append(row[None, :])
                    plane_shared = np.zeros((1, 15))
                    if want_shared:
                        plane_shared[0, 12] = -contact[0] / denominator
                        plane_shared[0, 13] = -contact[1] / denominator
                        plane_shared[0, 14] = -1.0 / denominator
                    shared_rows.append(plane_shared)
                for v, i in assignment.items():
                    m = modes[v]
                    dcam = dc[:6] if v == "left" else dc[6:12]
                    rotation_chain = None
                    if m.shared_rotation is not None:
                        dcam = (dcam.reshape(2, 3) @ m.shared_rotation.T).ravel()
                        rotation_chain = np.zeros((6, 6))
                        rotation_chain[:3, :3] = m.shared_rotation
                        rotation_chain[3:, 3:] = m.shared_rotation
                    cam = m.T if v == "wrist" else retract(m.T, dcam)
                    confidence = m.classes[i].max()
                    world = P[None, :3, 3]
                    local = np.zeros((1, 3))
                    uv, front = project_points(world, cam, m.K)
                    delta = uv - m.uv[i]
                    rc, _hit, scale, dscale = _landmark_residual(
                        self.center, delta, np.atleast_1d(confidence), front, 640 * 360
                    )
                    out.append(rc[0].ravel())
                    Jp = _projection_jacobian(world[0], cam, m.K) @ point_jacobian(np.zeros(3))
                    weight = scale[0] * np.eye(2) + 2.0 * dscale[0] * np.outer(delta[0], delta[0])
                    rows.append((weight @ Jp) if front[0] else np.zeros((2, 6)))
                    if want_shared:
                        Jshared = _projection_correction_jacobians(world, m.T, m.K, dcam)[0]
                        center_shared = (weight @ Jshared) if front[0] else np.zeros((2, 6))
                    else:
                        center_shared = np.zeros((2, 6))
                    append_shared(center_shared, v, rotation_chain)
                    if kind == "bolt":
                        dist = np.array([part["length"] / 2, -(part["length"] + part["head_height"]) / 2])
                        local = dist[:, None] * np.eye(3)[0]
                        world = local @ P[:3, :3].T + P[:3, 3]
                        uv, front = project_points(world, cam, m.K)
                        delta = uv - m.endpoints[i]
                        rb, _hit, scales, dscales = _landmark_residual(
                            self.center, delta, np.repeat(confidence, 2), front, 640 * 360
                        )
                        out.append(rb.ravel())
                        jr = []
                        for q, l, f, sc, dsc, dd in zip(
                            world, local, front, scales, dscales, delta, strict=True
                        ):
                            Jp = _projection_jacobian(q, cam, m.K) @ point_jacobian(l)
                            weight = sc * np.eye(2) + 2.0 * dsc * np.outer(dd, dd)
                            jr.append(weight @ Jp if f else np.zeros((2, 6)))
                        rows.append(np.vstack(jr))
                        if want_shared:
                            Jcs = _projection_correction_jacobians(world, m.T, m.K, dcam)
                            js = []
                            for f, sc, dsc, dd, Jcshared in zip(
                                front, scales, dscales, delta, Jcs, strict=True
                            ):
                                weight = sc * np.eye(2) + 2.0 * dsc * np.outer(dd, dd)
                                js.append(weight @ Jcshared if f else np.zeros((2, 6)))
                            endpoint_shared = np.vstack(js)
                        else:
                            endpoint_shared = np.zeros((2 * len(front), 6))
                        append_shared(endpoint_shared, v, rotation_chain)
                for v, (local, n, obs, score) in _contours.items():
                    m = modes[v]
                    dcam = dc[:6] if v == "left" else dc[6:12]
                    rotation_chain = None
                    if m.shared_rotation is not None:
                        dcam = (dcam.reshape(2, 3) @ m.shared_rotation.T).ravel()
                        rotation_chain = np.zeros((6, 6))
                        rotation_chain[:3, :3] = m.shared_rotation
                        rotation_chain[3:, 3:] = m.shared_rotation
                    cam = m.T if v == "wrist" else retract(m.T, dcam)
                    world = local @ P[:3, :3].T + P[:3, 3]
                    uv, front = project_points(world, cam, m.K)
                    delta = ((uv - obs) * n).sum(1)[:, None]
                    r, _, scales, dscales = _landmark_residual(self.edge, delta, score, front, 2 * radius + 1)
                    divisor = np.sqrt(1 + (len(r) - 1) * self.sensor["part_rho"])
                    out.append(r.ravel() / divisor)
                    Jp = _projection_jacobians(world, cam, m.K) @ point_jacobians(local)
                    scalar = np.einsum("ni,nij->nj", n, Jp)
                    weights = (scales + 2.0 * dscales * delta[:, 0] ** 2) * front / divisor
                    rows.append(weights[:, None] * scalar)
                    if want_shared:
                        Jcs = _projection_correction_jacobians(world, m.T, m.K, dcam)
                        scalar_shared = np.einsum("ni,nij->nj", n, Jcs)
                        contour_shared = weights[:, None] * scalar_shared
                    else:
                        contour_shared = np.zeros((len(scalar), 6))
                    append_shared(contour_shared, v, rotation_chain)
                return np.concatenate(out), np.vstack(rows), np.vstack(shared_rows)

            def residual(x, shared=None, _eval_cache=eval_cache):
                value, J, _shared_jacobian = evaluate(x, shared)
                if shared is None:
                    _eval_cache[tuple(np.asarray(x, dtype=np.float64))] = (value, J)
                return value

            def jacobian(x, _eval_cache=eval_cache):
                key = tuple(np.asarray(x, dtype=np.float64))
                if key not in _eval_cache:
                    _eval_cache[key] = evaluate(x)
                return _eval_cache[key][1]

            # Compute bound, accounted for: a fit stopped here is unconverged and its covariance
            # keeps the unresolved Newton step and trust-region drift (below).
            eval_cache.clear()
            fit = least_squares(residual, np.zeros(6), jac=jacobian, max_nfev=24)
            T = retract(T, fit.x)
            pixels = np.concatenate([c[2].ravel() for c in contours.values()]) if contours else np.zeros(1)
            converged = (
                fit.success
                and previous is not None
                and previous.shape == pixels.shape
                and np.max(abs(previous - pixels)) <= self.edge.sigma_px
            )
            previous = pixels
            if converged or not fit.success:
                break
        # Local tangent, conditional information and implicit derivative wrt shared calibration.
        B = np.eye(6)
        if kind == "washer":
            B = B[:, :5].copy()
            B[3:, 3:] = T[:3, :2]
        _zero_residual, Jfull, shared_jacobian = evaluate(np.zeros(6), want_shared=True)
        J = Jfull @ B
        inv = B @ np.linalg.pinv(J)
        G = -inv @ shared_jacobian
        C = inv @ inv.T
        chi2_red = 2.0 * fit.cost / max(1, J.shape[0] - J.shape[1])
        occ_frac = (1.0 - vis_sum / vis_count) if vis_count > 0 else 0.0
        if not converged:
            # Unresolved optimization bias: local Newton correction plus the final trust-region step.
            step = inv @ residual(np.zeros(6))
            drift = B @ (B.T @ fit.x)
            C = C * (1 + chi2_red) + np.outer(step, step) + np.outer(drift, drift)
        else:
            # Continuous empirical dispersion inflation weighted by occlusion fraction (zero
            # overhead when unoccluded, smooth Birge inflation as occlusion increases).
            C = C * (1.0 + occ_frac * max(0.0, chi2_red - 1.0))
        area = []
        for v in views:
            m = modes[v]
            support = support_points(vertices, np.linalg.solve(m.T, T), m.K)
            if support is not None:
                area.append(cv2.contourArea(cv2.convexHull(support[1].astype("f"))))
        log_volume = _bounded_laplace_log_volume(
            B.T @ (inv @ inv.T) @ B, kind, plane=plane, resting=(held_centre is None)
        )
        rest_prior = 0.0
        if held_centre is None:
            part_name = Path(part["file"]).stem if isinstance(part, dict) and "file" in part else None
            rest_faces = (
                self.cad_rest_faces.get(part_name)
                if (hasattr(self, "cad_rest_faces") and part_name)
                else _stable_rest_faces(vertices)
            )
            if rest_faces:
                rest_prior = _resting_pose_log_prior(rest_faces, T, plane)
        return {
            "pose": T.tolist(),
            "covariance": (C + G @ calibration_covariance @ G.T).tolist(),
            "shared_covariance": (G @ calibration_covariance @ G.T).tolist(),
            "shared_jacobian": G.tolist(),
            "log_mass": float(-fit.cost + log_volume + rest_prior),
            "converged": bool(converged),
            "area_px": float(np.mean(area)) if area else 0.0,
        }
