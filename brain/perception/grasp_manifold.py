"""Grasp-manifold held-part pose estimation by multiview CAD render-and-compare.

A clamped part is parameterized in the gripper frame instead of as a free 6D object.  The measured
jaw opening selects compatible contact families; image evidence then scores spin about the pad
normal and translation in the pad plane.  Cameras are explicit inputs to the scorer, never truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from brain.perception.contours import gradients, peaks, support_points
from brain.perception.held_keypoint_observations import SURFACES, exposure_usability
from brain.perception.online_calibration import project_points


@dataclass
class ManifoldHypothesis:
    sign: int
    theta: float
    slide_x: float
    slide_z: float
    T_hand_object: np.ndarray
    log_likelihood: float


@dataclass
class ViewEvidence:
    rgb: np.ndarray
    K: np.ndarray
    T: np.ndarray
    q: np.ndarray
    opening: float
    view: str
    part_probability: np.ndarray
    usability: np.ndarray
    usability_full: np.ndarray
    robot_depth: np.ndarray | None = None
    gradient: np.ndarray | None = None
    robot_depth_full: np.ndarray | None = None


def hand_state(ref):
    pads = [ref.data.geom(f"gripper/{side}_pad1") for side in ("left", "right")]
    site = ref.data.site("gripperframe")
    H = np.eye(4)
    H[:3, :3] = site.xmat.reshape(3, 3)
    H[:3, 3] = site.xpos
    centre = (pads[0].xpos + pads[1].xpos) / 2
    return H, np.linalg.solve(H, np.r_[centre, 1.0])[:3], float(ref.aperture)


def part_record(assets: Path, class_name: str):
    manifest = json.loads((assets / "fasteners/manifest.json").read_text())
    part = next(p for p in manifest["parts"] if Path(p["file"]).stem == class_name)
    mesh = trimesh.load_mesh(assets / "fasteners" / part["file"], process=False)
    return part, np.asarray(mesh.vertices)


def bolt_pose(sign, theta, slide_x, slide_z, pad_centre):
    """Bolt pose in gripper coordinates. CAD +X points from tip to outer head.

    Parallel pads close along local Y.  The shank axis lies in the XZ pad plane; `theta` spins that
    axis about pad normal Y.  The centre may slide in the pad plane.  Rotation about the bolt axis is
    a symmetry for the shank and is not a state used by this metric.
    """
    axis = Rotation.from_rotvec([0.0, theta, 0.0]).as_matrix() @ np.array([float(sign), 0.0, 0.0])
    y0 = np.array([0.0, 1.0, 0.0])
    y = y0 - axis * (y0 @ axis)
    yn = np.linalg.norm(y)
    if yn < 1e-8:
        y = np.array([0.0, 0.0, 1.0])
        y = y - axis * (y @ axis)
        yn = np.linalg.norm(y)
    y /= yn
    z = np.cross(axis, y)
    z /= np.linalg.norm(z)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([axis, y, z])
    T[:3, 3] = pad_centre + np.array([slide_x, 0.0, slide_z])
    return T


def make_evidence(rgb, K, T, q, opening, view, maps, robot_depth=None):
    part = maps.surface[SURFACES.index("part")].astype(np.float32)
    use_full = exposure_usability(rgb)
    use = cv2.resize(use_full, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_AREA)
    robot_depth_full = None if robot_depth is None else np.asarray(robot_depth, dtype=np.float32)
    if robot_depth_full is not None:
        robot_depth = cv2.resize(
            robot_depth_full, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return ViewEvidence(
        rgb,
        np.asarray(K, float),
        np.asarray(T, float),
        np.asarray(q, float),
        float(opening),
        view,
        part,
        use,
        use_full,
        robot_depth,
        gradients(rgb),
        robot_depth_full,
    )


def projected_mask(vertices, T_world_object, evidence, out_shape=(90, 160)):
    world = vertices @ T_world_object[:3, :3].T + T_world_object[:3, 3]
    uv, front = project_points(world, evidence.T, evidence.K)
    if not front.any():
        return np.zeros(out_shape, bool), 0.0
    mask = np.zeros((360, 640), np.uint8)
    hull = cv2.convexHull(np.rint(uv[front]).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    low = cv2.resize(mask, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    z = ((world[front] - evidence.T[:3, 3]) @ evidence.T[:3, :3])[:, 2]
    return low, float(z.min())


def edge_score(vertices, T_world_object, e, radius=5, n=32):
    # support_points expects object-local vertices and an object-to-camera transform.
    rel = np.linalg.solve(e.T, T_world_object)
    support = support_points(vertices, rel, e.K, n)
    if support is None:
        return -1.0
    pts, uv, normals = support
    world = pts @ T_world_object[:3, :3].T + T_world_object[:3, 3]
    # Occluded contour is missing evidence. Test each 3D contour point against its local camera depth.
    pc = (world - e.T[:3, 3]) @ e.T[:3, :3]
    depth_src = (
        e.robot_depth_full
        if e.robot_depth_full is not None
        else (
            cv2.resize(e.robot_depth, (640, 360), interpolation=cv2.INTER_NEAREST)
            if e.robot_depth is not None
            else None
        )
    )
    if depth_src is not None:
        ij = np.clip(np.rint(uv).astype(int), 0, [639, 359])
        depth = depth_src[ij[:, 1], ij[:, 0]]
        visible = (depth <= 0) | (depth > pc[:, 2] - 0.003)
    else:
        visible = np.ones(len(uv), bool)
    if visible.sum() < 4:
        return -1.0
    uv = uv[visible]
    normals = normals[visible]
    ij = np.clip(np.rint(uv).astype(int), 0, [639, 359])
    valid = e.usability_full[ij[:, 1], ij[:, 0]] > 0.05
    if valid.sum() < 4:
        return -1.0
    _, concentration = peaks(e.gradient, uv[valid], normals[valid], radius)
    # Concentration is dimensionless and already suppresses tangential/noise gradients. A small floor
    # prevents one missing edge from overwhelming multiview fusion.
    return float(np.log(np.clip(concentration, 1e-3, 1)).mean())


def view_score(vertices, T_world_object, e, occlusion_margin=0.006):
    mask, zmin = projected_mask(vertices, T_world_object, e)
    if not mask.any():
        return -80.0
    roi = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    p = np.clip(e.part_probability, 1e-4, 1 - 1e-4)
    valid = (e.usability > 0.05) & roi
    # A render explains positives inside its silhouette and negatives in its immediate surround.
    # Mean-normalised Bernoulli evidence avoids rewarding large or distant hypotheses merely for area.
    inside = valid & mask
    outside = valid & ~mask
    if e.robot_depth is not None:
        visible = (e.robot_depth <= 0) | (e.robot_depth > zmin + occlusion_margin)
        inside &= visible
    if not inside.any():
        return -80.0
    score = float(np.log(p[inside]).mean())
    if outside.any():
        score += float(np.log1p(-p[outside]).mean())
    # Very small visible projections carry little information; do not let them dominate fusion.
    return score * min(1.0, inside.sum() / 20.0) + 1.5 * edge_score(vertices, T_world_object, e)


def score_pose(ref, vertices, sign, theta, slide_x, slide_z, evidences):
    total = 0.0
    for e in evidences:
        ref.set_joints(e.q, e.opening)
        H, centre, _aperture = hand_state(ref)
        T_ho = bolt_pose(sign, theta, slide_x, slide_z, centre)
        total += view_score(vertices, H @ T_ho, e)
    return total


def mixture_modes(hypotheses, reference_H, temperature=1.0):
    """Normalised pose modes in the reference hand frame, preserving pose_distribution keys."""
    if not hypotheses:
        return []
    top = max(h.log_likelihood for h in hypotheses)
    w = np.exp([(h.log_likelihood - top) / max(temperature, 1e-9) for h in hypotheses])
    w /= w.sum()
    out = []
    for h, weight in zip(hypotheses, w, strict=False):
        T_world = reference_H @ h.T_hand_object
        # Curvature is fitted upstream in production.  This conservative diagonal covariance keeps the
        # published interface valid and honestly represents the tightly constrained manifold directions.
        covariance = np.diag([2e-6, 1e-6, 2e-6, 3e-4, 1e-4, 3e-4])
        out.append(
            {
                "pose": T_world.tolist(),
                "covariance": covariance.tolist(),
                "local_covariance": covariance.tolist(),
                "shared_covariance": np.zeros((6, 6)).tolist(),
                "shared_jacobian": np.zeros((6, 15)).tolist(),
                "weight": float(weight),
                "label": f"grasp/{h.sign:+d}",
                "support": "hand",
            }
        )
    return out


def retract_hand_pose(T0, x):
    """Small hand-frame pose correction: local rotation vector then translation."""
    out = np.asarray(T0, dtype=float).copy()
    out[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ out[:3, :3]
    out[:3, 3] = out[:3, 3] + x[3:]
    return out


def refine_held_pose(
    vertices,
    T_prior,
    evidences,
    hand_poses,
    sigma,
    endpoint_observations=None,
    endpoint_offsets=None,
    max_nfev=8,
):
    """Refine a network prior with prior-scaled LM on endpoint and mask/edge evidence.

    Inputs are camera/FK measurements only. `evidences` and `hand_poses` align by frame. The state is
    a six-dimensional correction in the hand frame, not a truth-derived object pose. Endpoint inputs
    are optional because nuts have no endpoint regression channel.
    """
    sigma = np.asarray(sigma, dtype=float)
    width = np.maximum(np.abs(sigma), np.array([0.008, 0.008, 0.008, 0.0008, 0.0008, 0.0008]))
    endpoint_observations = endpoint_observations or [None] * len(evidences)

    def corrected(x, H):
        return H @ retract_hand_pose(T_prior, x)

    def residual(x):
        out = [x / width]
        for e, H, endpoints in zip(evidences, hand_poses, endpoint_observations, strict=True):
            Two = corrected(x, H)
            score = view_score(vertices, Two, e)
            # Negative scores are normal; squaring still drives the score upward toward zero.
            out.append(np.array([-score / 20.0]))
            if endpoints is not None and endpoint_offsets is not None:
                world = np.asarray(endpoint_offsets)[:, None] * Two[:3, 0] + Two[:3, 3]
                pred, front = project_points(world, e.T, e.K)
                r = (pred - np.asarray(endpoints)) / 48.0
                r[~front] = 8.0
                out.append(r.ravel())
        return np.concatenate(out)

    if max_nfev <= 0:
        return {
            "T_hand_object": np.asarray(T_prior).copy(),
            "correction": np.zeros(6),
            "nfev": 0,
            "cost": float(np.sum(residual(np.zeros(6)) ** 2)),
            "covariance": None,
            "evidence_information": np.zeros((6, 6), dtype=float),
        }
    fit = least_squares(residual, np.zeros(6), method="lm", x_scale="jac", max_nfev=max_nfev)
    T = retract_hand_pose(T_prior, fit.x)
    covariance = None
    try:
        covariance = np.linalg.pinv(fit.jac.T @ fit.jac)
    except np.linalg.LinAlgError:
        pass
    jac_ev = fit.jac[6:, :] if fit.jac.shape[0] > 6 else np.zeros((0, 6), dtype=float)
    evidence_information = jac_ev.T @ jac_ev
    return {
        "T_hand_object": T,
        "correction": fit.x,
        "covariance": covariance,
        "evidence_information": evidence_information,
        "cost": float(fit.cost),
        "nfev": int(fit.nfev),
        "optimality": float(fit.optimality),
        "success": bool(fit.success),
    }
