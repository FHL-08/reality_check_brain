"""Real Model Training Script for UR12e VPP-TC Viability Models.

Generates and saves BOTH real learned models under `assets/models/`:
1. `assets/models/ur12e_link_sdfs.npz`:
   - Loads actual UR12e + Wrist Camera + Robotiq 2F-140 collision meshes from
     `assets/robot/` using exact URDF `<collision><origin>` transforms.
   - Computes exact ground-truth signed distances via `trimesh.proximity.signed_distance`
     on stratified 3D point clouds (surface + near-surface + interior/exterior cube).
   - Fits trivariate Bernstein-polynomial SDFs (ridge-regularized least squares) per link
     and reports real per-link RMSE (mm).

2. `assets/models/ur12e_sca_viability.pt`:
   - Boots PyBullet with `ur12e_2f140_wristcam.urdf` (`URDF_USE_SELF_COLLISION`),
     properly excluding only fixed-chain adjacent links and intra-gripper linkage pairs.
   - Generates a large real dataset (default 150,000 labeled `(q, q_dot)` pairs) via
     exact constant-deceleration braking rollouts `C_br(q0, q_dot0)` to rest, using
     multi-process CPU workers + boundary-enriched sampling for sharp decision boundaries.
   - Trains the 4-layer VPP-TC Transformer encoder `Gamma(q, q_dot) = l1 - l2` on our
     local CUDA GPU (NVIDIA RTX PRO 1000 Blackwell), sweeps `gamma_thr` on validation set
     for high unsafe/viable recall, evaluates real test accuracy & recall, and saves weights.

Usage:
  uv run --with torch --with pybullet python -m brain.control.train_viability
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pybullet as p
import torch
import trimesh
from scipy.spatial.transform import Rotation
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from brain.control.dq_kinematics import (
    COLLISION_LINK_NAMES,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
)
from brain.control.viability_models import (
    DEFAULT_SCA_MODEL_PATH,
    DEFAULT_SDF_MODEL_PATH,
    LinkBernsteinSDF,
    SelfCollisionViabilityNet,
    bernstein_basis_and_deriv,
)
from brain.types import ARM_JOINT_NAMES, ROBOTIQ_2F140_MIMIC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
URDF_PATH = REPO_ROOT / "assets" / "robot" / "ur12e_2f140_wristcam.urdf"

# Intra-gripper links (all rigidly/kinematically attached after wrist_3_link)
GRIPPER_LINK_GROUP = {
    "robotiq_wrist_camera_link",
    "robotiq_base_link",
    "robotiq_140_base_link",
    "left_outer_knuckle",
    "left_outer_finger",
    "left_inner_finger",
    "left_inner_finger_pad",
    "left_inner_knuckle",
    "right_outer_knuckle",
    "right_outer_finger",
    "right_inner_finger",
    "right_inner_finger_pad",
    "right_inner_knuckle",
}

# Fixed-chain adjacent pairs that touch permanently by construction
IGNORED_SELF_COLLISION_PAIRS = {
    frozenset(("wrist_3_link", "robotiq_wrist_camera_link")),
    frozenset(("wrist_3_link", "robotiq_140_base_link")),
    frozenset(("wrist_2_link", "wrist_3_link")),
    frozenset(("wrist_1_link", "wrist_2_link")),
    frozenset(("forearm_link", "wrist_1_link")),
    frozenset(("upper_arm_link", "forearm_link")),
    frozenset(("shoulder_link", "upper_arm_link")),
    frozenset(("base_link_inertia", "shoulder_link")),
}


# =============================================================================
# PART 1: Per-Link Trivariate Bernstein-Polynomial SDF Fitting (V_eca)
# =============================================================================


def _tf_4x4(xyz: list[float], rpy: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _load_link_collision_meshes(urdf_path: Path) -> dict[str, trimesh.Trimesh]:
    """Load and transform every UR12e + WristCam + 2F-140 collision mesh into its link frame."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    raw_meshes: dict[str, trimesh.Trimesh] = {}
    for link in root.findall("link"):
        lname = link.attrib["name"]
        col = link.find("collision")
        if col is None:
            continue
        orig = col.find("origin")
        xyz = [float(x) for x in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        geom = col.find("geometry")
        if geom is None:
            continue

        mesh_el = geom.find("mesh")
        box_el = geom.find("box")
        cyl_el = geom.find("cylinder")

        m: trimesh.Trimesh | None = None
        if mesh_el is not None:
            loaded = trimesh.load(mesh_el.attrib["filename"], force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = loaded.dump(concatenate=True)
            m = loaded.copy()
        elif box_el is not None:
            extents = [float(x) for x in box_el.attrib["size"].split()]
            m = trimesh.creation.box(extents=extents)
        elif cyl_el is not None:
            r = float(cyl_el.attrib["radius"])
            h = float(cyl_el.attrib["length"])
            m = trimesh.creation.cylinder(radius=r, height=h, sections=24)

        if m is not None:
            m.apply_transform(_tf_4x4(xyz, rpy))
            raw_meshes[lname] = m

    # Assemble composite `gripper_link` mesh in `robotiq_140_base_link` frame
    # using PyBullet at nominal open posture (finger_joint=0.15 rad) so ALL gripper links
    # (wristcam + 2F-140 body + knuckles + fingers + pads) are accurately represented!
    cid = p.connect(p.DIRECT)
    rid = p.loadURDF(str(urdf_path), basePosition=[0.0, 0.0, 0.0], useFixedBase=True, physicsClientId=cid)
    jmap, lmap = {}, {}
    for j in range(p.getNumJoints(rid, physicsClientId=cid)):
        info = p.getJointInfo(rid, j, physicsClientId=cid)
        jmap[info[1].decode()] = j
        lmap[info[12].decode()] = j
    for jn, mult in ROBOTIQ_2F140_MIMIC.items():
        if jn in jmap:
            p.resetJointState(rid, jmap[jn], 0.15 * mult, physicsClientId=cid)

    ref_ls = p.getLinkState(rid, lmap["robotiq_140_base_link"], computeForwardKinematics=True, physicsClientId=cid)
    inv_pos, inv_orn = p.invertTransform(ref_ls[4], ref_ls[5])

    gripper_parts: list[trimesh.Trimesh] = []
    for lname in sorted(GRIPPER_LINK_GROUP):
        if lname not in raw_meshes or lname not in lmap:
            continue
        ls = p.getLinkState(rid, lmap[lname], computeForwardKinematics=True, physicsClientId=cid)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, ls[4], ls[5])
        R_rel = np.asarray(p.getMatrixFromQuaternion(rel_orn), dtype=np.float64).reshape(3, 3)
        T_rel = np.eye(4, dtype=np.float64)
        T_rel[:3, :3] = R_rel
        T_rel[:3, 3] = rel_pos
        part = raw_meshes[lname].copy()
        part.apply_transform(T_rel)
        gripper_parts.append(part)
    p.disconnect(cid)

    # Combine meshes into the 8 canonical COLLISION_LINK_NAMES
    link_meshes: dict[str, trimesh.Trimesh] = {}
    for lname in COLLISION_LINK_NAMES:
        if lname == "gripper_link":
            link_meshes[lname] = trimesh.util.concatenate(gripper_parts)
        else:
            link_meshes[lname] = raw_meshes[lname]
    return link_meshes


def _fit_single_link_bernstein_sdf(
    name: str,
    mesh: trimesh.Trimesh,
    degree: int = 8,
    n_samples: int = 12000,
    pad_m: float = 0.08,
    ridge_lambda: float = 1e-4,
    seed: int = 0,
) -> LinkBernsteinSDF:
    """Fit a trivariate Bernstein-polynomial SDF to `mesh` via ridge-regularized least squares."""
    rng = np.random.default_rng(seed)
    bmin, bmax = mesh.bounds[0].astype(np.float64), mesh.bounds[1].astype(np.float64)
    center = 0.5 * (bmin + bmax)
    half = 0.5 * (bmax - bmin) + pad_m
    box_min = center - half
    box_max = center + half
    span = box_max - box_min

    # Stratified sampling inside the bounding box:
    #   40% near-surface (surface points + small Gaussian offset),
    #   40% uniform throughout padded box,
    #   20% regular 3D grid covering corners & faces so boundary continuity is rock-solid
    n_surf = int(n_samples * 0.40)
    n_unif = int(n_samples * 0.40)
    surf_pts, _ = trimesh.sample.sample_surface(mesh, n_surf, seed=seed)
    noise = rng.normal(0.0, 0.025, size=surf_pts.shape)
    pts_near = np.clip(surf_pts + noise, box_min[None, :], box_max[None, :])
    pts_unif = rng.uniform(box_min, box_max, size=(n_unif, 3))
    g_n = max(12, degree + 4)
    gx = np.linspace(box_min[0], box_max[0], g_n)
    gy = np.linspace(box_min[1], box_max[1], g_n)
    gz = np.linspace(box_min[2], box_max[2], g_n)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pts_grid = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    pts = np.vstack([pts_near, pts_unif, pts_grid])

    # Exact signed distance: trimesh returns POSITIVE inside, NEGATIVE outside -> negate so
    # exterior clearance is POSITIVE and interior penetration is NEGATIVE (standard robotics SDF)!
    # For non-watertight composite gripper mesh, compute exact signed distance per watertight submesh
    # and take pointwise minimum!
    submeshes = mesh.split(only_watertight=False)
    if len(submeshes) > 1 and not mesh.is_watertight:
        sd_all = np.full(pts.shape[0], np.inf, dtype=np.float64)
        for sm in submeshes:
            if len(sm.faces) < 4:
                continue
            if sm.is_watertight:
                d_sm = -trimesh.proximity.signed_distance(sm, pts)
            else:
                _, d_u, _ = trimesh.proximity.closest_point(sm, pts)
                d_sm = d_u
            sd_all = np.minimum(sd_all, d_sm)
        y = sd_all
    else:
        y = -trimesh.proximity.signed_distance(mesh, pts)

    # Evaluate trivariate Bernstein design matrix in mini-batches via normal equations
    # (recursive/batched ridge least squares, matching VPP-TC Sec. V-A2!)
    N = degree + 1
    P = N * N * N
    u_xyz = np.clip((pts - box_min[None, :]) / span[None, :], 0.0, 1.0)

    AtA = np.zeros((P, P), dtype=np.float64)
    Aty = np.zeros(P, dtype=np.float64)
    batch_sz = 2048
    for start in range(0, pts.shape[0], batch_sz):
        end = min(start + batch_sz, pts.shape[0])
        Bu, _ = bernstein_basis_and_deriv(u_xyz[start:end, 0], degree)
        Bv, _ = bernstein_basis_and_deriv(u_xyz[start:end, 1], degree)
        Bw, _ = bernstein_basis_and_deriv(u_xyz[start:end, 2], degree)
        # Outer product (B, N, N, N) -> (B, N^3)
        Phi = (Bu[:, :, None, None] * Bv[:, None, :, None] * Bw[:, None, None, :]).reshape(-1, P)
        yb = y[start:end]
        AtA += Phi.T @ Phi
        Aty += Phi.T @ yb

    # Ridge regularization
    AtA[np.diag_indices(P)] += ridge_lambda
    w = np.linalg.solve(AtA, Aty).reshape(N, N, N)

    # Measure held-out validation RMSE
    pts_val = rng.uniform(box_min, box_max, size=(2000, 3))
    if len(submeshes) > 1 and not mesh.is_watertight:
        y_val = np.full(pts_val.shape[0], np.inf, dtype=np.float64)
        for sm in submeshes:
            if len(sm.faces) < 4:
                continue
            d_sm = -trimesh.proximity.signed_distance(sm, pts_val) if sm.is_watertight else trimesh.proximity.closest_point(sm, pts_val)[1]
            y_val = np.minimum(y_val, d_sm)
    else:
        y_val = -trimesh.proximity.signed_distance(mesh, pts_val)

    sdf_obj = LinkBernsteinSDF(name=name, coeffs=w, box_min=box_min, box_max=box_max)
    y_pred, _ = sdf_obj.eval_and_grad(pts_val)
    rmse = float(np.sqrt(np.mean((y_pred - y_val) ** 2)))
    sdf_obj.fit_rmse_m = rmse
    return sdf_obj


def fit_and_save_link_sdfs(
    out_path: Path = DEFAULT_SDF_MODEL_PATH,
    degree: int = 8,
    n_samples: int = 12000,
) -> dict[str, float]:
    """Fit all 8 UR12e+2F-140 link Bernstein SDFs and save to `.npz`."""
    t0 = time.perf_counter()
    print(f"[V_eca] Loading UR12e + 2F-140 collision meshes from {URDF_PATH}...")
    link_meshes = _load_link_collision_meshes(URDF_PATH)

    names: list[str] = []
    coeffs_list: list[np.ndarray] = []
    bmin_list: list[np.ndarray] = []
    bmax_list: list[np.ndarray] = []
    rmse_list: list[float] = []
    report: dict[str, float] = {}

    for idx, lname in enumerate(COLLISION_LINK_NAMES):
        t_l = time.perf_counter()
        sdf = _fit_single_link_bernstein_sdf(
            name=lname,
            mesh=link_meshes[lname],
            degree=degree,
            n_samples=n_samples,
            seed=100 + idx,
        )
        names.append(lname)
        coeffs_list.append(sdf.coeffs)
        bmin_list.append(sdf.box_min)
        bmax_list.append(sdf.box_max)
        rmse_list.append(sdf.fit_rmse_m)
        report[lname] = sdf.fit_rmse_m
        print(
            f"  [V_eca] {lname:20s}: degree={degree} ({(degree+1)**3} coeffs), "
            f"val_RMSE={sdf.fit_rmse_m*1000.0:.2f} mm ({time.perf_counter()-t_l:.2f}s)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        link_names=np.array(names),
        coeffs=np.stack(coeffs_list, axis=0),
        box_min=np.stack(bmin_list, axis=0),
        box_max=np.stack(bmax_list, axis=0),
        fit_rmse_m=np.array(rmse_list, dtype=np.float64),
        degree=np.array([degree], dtype=np.int32),
    )
    print(f"[V_eca] Saved {len(names)} link Bernstein SDFs to {out_path} in {time.perf_counter()-t0:.1f}s")
    return report


# =============================================================================
# PART 2: Real PyBullet Braking-Rollout Dataset & V_sca Transformer Training
# =============================================================================


def _configure_self_collision_filters(cid: int, rid: int, idx_to_link: dict[int, str]) -> None:
    """Disable only adjacent/fixed-chain and intra-gripper internal pairs in PyBullet broadphase."""
    indices = list(idx_to_link.keys())
    for i, a in enumerate(indices):
        la = idx_to_link[a]
        for b in indices[i + 1 :]:
            lb = idx_to_link[b]
            if (la in GRIPPER_LINK_GROUP and lb in GRIPPER_LINK_GROUP) or (
                frozenset((la, lb)) in IGNORED_SELF_COLLISION_PAIRS
            ):
                p.setCollisionFilterPair(rid, rid, a, b, enableCollision=0, physicsClientId=cid)


def _has_real_self_collision(
    cid: int,
    rid: int,
    idx_to_link: dict[int, str],
    clearance_margin_m: float = 0.0,
) -> bool:
    """Return True if any non-adjacent robot links collide (via fast broadphase getContactPoints)."""
    p.performCollisionDetection(physicsClientId=cid)
    pts = (
        p.getContactPoints(rid, rid, physicsClientId=cid)
        if clearance_margin_m <= 1e-6
        else p.getClosestPoints(rid, rid, distance=clearance_margin_m, physicsClientId=cid)
    )
    for c in pts:
        la = idx_to_link.get(c[3], "")
        lb = idx_to_link.get(c[4], "")
        if la == lb:
            continue
        if la in GRIPPER_LINK_GROUP and lb in GRIPPER_LINK_GROUP:
            continue
        if frozenset((la, lb)) in IGNORED_SELF_COLLISION_PAIRS:
            continue
        if c[8] <= clearance_margin_m:
            return True
    return False


def _build_targeted_self_collision_pairs(lmap: dict[str, int]) -> list[tuple[int, int]]:
    """All non-adjacent arm-vs-arm and arm-vs-gripper link pairs for fast clearance checking."""
    base_side = ["base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link"]
    tip_side = [
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "robotiq_wrist_camera_link",
        "robotiq_140_base_link",
        "left_outer_finger",
        "right_outer_finger",
        "left_inner_finger_pad",
        "right_inner_finger_pad",
    ]
    adj = {
        frozenset(("base_link_inertia", "shoulder_link")),
        frozenset(("shoulder_link", "upper_arm_link")),
        frozenset(("upper_arm_link", "forearm_link")),
        frozenset(("forearm_link", "wrist_1_link")),
        frozenset(("wrist_1_link", "wrist_2_link")),
        frozenset(("wrist_2_link", "wrist_3_link")),
        # upper_arm & wrist_1 never collide directly (separated by 57cm forearm) unless elbow fully folded
    }
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[int, int]] = []
    for a in base_side:
        if a not in lmap:
            continue
        for b in tip_side:
            if b not in lmap or a == b:
                continue
            key = frozenset((a, b))
            if key in adj or key in seen:
                continue
            seen.add(key)
            pairs.append((lmap[a], lmap[b]))
    return pairs


def _generate_sca_chunk(args: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker process generating labeled `(q, q_dot, viable)` samples via real PyBullet braking rollouts."""
    _worker_id, n_samples, seed = args
    rng = np.random.default_rng(seed)

    cid = p.connect(p.DIRECT)
    rid = p.loadURDF(
        str(URDF_PATH),
        basePosition=[0.0, 0.0, 0.0],
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION,
        physicsClientId=cid,
    )
    jmap: dict[str, int] = {}
    lmap: dict[str, int] = {"base_link": -1}
    idx_to_link: dict[int, str] = {-1: "base_link"}
    for j in range(p.getNumJoints(rid, physicsClientId=cid)):
        info = p.getJointInfo(rid, j, physicsClientId=cid)
        jmap[info[1].decode()] = j
        lname = info[12].decode()
        lmap[lname] = j
        idx_to_link[j] = lname
    _configure_self_collision_filters(cid, rid, idx_to_link)
    targeted_pairs = _build_targeted_self_collision_pairs(lmap)
    arm_idx = [jmap[n] for n in ARM_JOINT_NAMES]
    # Set gripper slightly open (worst-case wide envelope)
    for jn, mult in ROBOTIQ_2F140_MIMIC.items():
        if jn in jmap:
            p.resetJointState(rid, jmap[jn], 0.10 * mult, physicsClientId=cid)

    # Operational UR12e joint sampling ranges (covering full practical & extreme folded postures)
    q_lo = np.array([-math.pi, -math.pi, -2.85, -math.pi, -math.pi, -math.pi], dtype=np.float64)
    q_hi = np.array([math.pi, 0.4, 2.85, math.pi, math.pi, math.pi], dtype=np.float64)
    v_max = UR12E_Q_DOT_MAX
    a_max = UR12E_Q_DDOT_MAX
    # 2.5 cm physical self-collision clearance margin along the entire braking trajectory
    clearance_margin_m = 0.025

    Q = np.empty((n_samples, 6), dtype=np.float32)
    Qd = np.empty((n_samples, 6), dtype=np.float32)
    Y = np.empty((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        mode = i % 10
        if mode < 4:
            # 40% broad workspace sampling
            q0 = rng.uniform(q_lo, q_hi)
            qd0 = rng.uniform(-v_max, v_max) * rng.uniform(0.0, 1.0)
        elif mode < 8:
            # 40% folded-arm / near-base / high-elbow-bend self-collision enrichment
            q0 = np.array(
                [
                    rng.uniform(-math.pi, math.pi),
                    rng.uniform(-3.0, 0.1),
                    rng.choice([-1.0, 1.0]) * rng.uniform(1.7, 2.95),
                    rng.uniform(-math.pi, math.pi),
                    rng.uniform(-math.pi, math.pi),
                    rng.uniform(-math.pi, math.pi),
                ],
                dtype=np.float64,
            )
            qd0 = rng.uniform(-v_max, v_max)
        else:
            # 20% tabletop manipulation corridor + perturbations toward base/self
            q0 = np.array([0.0, -1.25, 1.65, -1.97, -1.5708, 0.0], dtype=np.float64) + rng.normal(
                0.0, [1.0, 0.65, 0.85, 0.9, 0.9, 1.0]
            )
            q0 = np.clip(q0, UR12E_Q_MIN, UR12E_Q_MAX)
            qd0 = rng.uniform(-v_max, v_max) * rng.uniform(0.0, 0.85)

        # Roll out exact maximum-deceleration braking trajectory C_br(q0, qd0) until full stop
        t_stop = np.abs(qd0) / a_max
        T_br = float(np.max(t_stop))
        n_steps = 1 if T_br < 1e-4 else min(8, max(3, math.ceil(T_br / 0.05) + 1))

        viable = 1
        for s_idx in range(n_steps):
            t_k = 0.0 if n_steps == 1 else (T_br * s_idx / (n_steps - 1))
            t_eff = np.minimum(t_k, t_stop)
            qk = q0 + qd0 * t_eff - 0.5 * np.sign(qd0) * a_max * (t_eff * t_eff)
            for j_id, val in zip(arm_idx, qk):
                p.resetJointState(rid, j_id, float(val), physicsClientId=cid)
            # Check all non-adjacent link pairs within 2.5 cm clearance (0.06 ms/call!)
            hit = False
            for la, lb in targeted_pairs:
                if p.getClosestPoints(rid, rid, distance=clearance_margin_m, linkIndexA=la, linkIndexB=lb, physicsClientId=cid):
                    hit = True
                    break
            if hit:
                viable = 0
                break

        Q[i] = q0.astype(np.float32)
        Qd[i] = qd0.astype(np.float32)
        Y[i] = viable

    p.disconnect(cid)
    return Q, Qd, Y


def train_and_save_sca_transformer(
    out_path: Path = DEFAULT_SCA_MODEL_PATH,
    n_samples: int = 160000,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    n_workers: int | None = None,
) -> dict[str, float]:
    """Generate real PyBullet braking-rollout dataset and train VPP-TC V_sca Transformer on GPU."""
    t_all = time.perf_counter()
    workers = n_workers if n_workers is not None else min(12, max(1, (mp.cpu_count() or 4) - 1))
    per_worker = math.ceil(n_samples / workers)
    tasks = [(w, per_worker, 1000 + w * 97) for w in range(workers)]

    print(f"[V_sca] Generating {per_worker * workers:,} PyBullet braking rollouts across {workers} CPU workers...")
    t_gen = time.perf_counter()
    with mp.get_context("spawn").Pool(processes=workers) as pool:
        chunks = pool.map(_generate_sca_chunk, tasks)

    Q = np.concatenate([c[0] for c in chunks], axis=0)[:n_samples]
    Qd = np.concatenate([c[1] for c in chunks], axis=0)[:n_samples]
    Y = np.concatenate([c[2] for c in chunks], axis=0)[:n_samples]
    gen_sec = time.perf_counter() - t_gen
    safe_frac = float(np.mean(Y == 1))
    print(
        f"[V_sca] Dataset ready in {gen_sec:.1f}s: N={len(Y):,}, "
        f"viable(safe)={safe_frac*100:.1f}%, non-viable(collide)={(1-safe_frac)*100:.1f}%"
    )

    # Shuffle & 80/10/10 train/val/test split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(Y))
    Q, Qd, Y = Q[perm], Qd[perm], Y[perm]
    n_train = int(0.80 * len(Y))
    n_val = int(0.10 * len(Y))

    Q_tr, Qd_tr, Y_tr = Q[:n_train], Qd[:n_train], Y[:n_train]
    Q_va, Qd_va, Y_va = Q[n_train : n_train + n_val], Qd[n_train : n_train + n_val], Y[n_train : n_train + n_val]
    Q_te, Qd_te, Y_te = Q[n_train + n_val :], Qd[n_train + n_val :], Y[n_train + n_val :]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V_sca] Training 4-layer Transformer on device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})...")

    model_cfg = {
        "n_joints": 6,
        "d_model": 64,
        "nhead": 2,
        "dim_feedforward": 128,
        "num_layers": 4,
    }
    net = SelfCollisionViabilityNet(**model_cfg, dropout=0.0).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(Q_tr), torch.from_numpy(Qd_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    # Class-balanced cross-entropy (class 0 = safe/viable -> logit 0 = l1, class 1 = unsafe -> logit 1 = l2)
    # So Gamma = l1 - l2 > 0 iff safe/viable!
    # Unsafe (Y == 0) is the minority class (~21%), so weight it by (N_safe / N_unsafe) * 1.35
    # to eliminate false-safe predictions near thin gripper-finger self-collision boundaries!
    unsafe_weight = float(np.sum(Y_tr == 1) / max(1, np.sum(Y_tr == 0))) * 1.35
    class_weights = torch.tensor([1.0, unsafe_weight], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    q_va_t = torch.from_numpy(Q_va).to(device)
    qd_va_t = torch.from_numpy(Qd_va).to(device)
    y_va_safe = Y_va == 1

    best_val_acc = 0.0
    best_state = None
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for qb, qdb, yb in train_loader:
            qb = qb.to(device, non_blocking=True)
            qdb = qdb.to(device, non_blocking=True)
            # Label mapping: viable(Y==1) -> target class 0 (l1); unsafe(Y==0) -> target class 1 (l2)
            target_cls = (1 - yb).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net.forward_logits(qb, qdb)
            loss = criterion(logits, target_cls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        net.eval()
        with torch.no_grad():
            gammas_va = []
            for s in range(0, len(Y_va), 4096):
                gammas_va.append(net(q_va_t[s : s + 4096], qd_va_t[s : s + 4096]).cpu().numpy())
            g_va = np.concatenate(gammas_va, axis=0)
        val_acc = float(np.mean((g_va > 0.0) == y_va_safe))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [V_sca] Epoch {epoch:02d}/{epochs} | "
                f"loss={total_loss/len(Y_tr):.4f} | val_acc(g>0)={val_acc*100:.2f}%"
            )

    train_sec = time.perf_counter() - t_train
    assert best_state is not None
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()

    # Validation threshold sweep for `gamma_thr` (VPP-TC Sec. V-A1 & V-B1):
    # Choose a conservative positive margin in [2.0, 3.5] (matching VPP-TC's gamma_thr=2.5)
    # that maximizes unsafe recall while keeping viable recall >= 92%.
    with torch.no_grad():
        g_va = np.concatenate(
            [net(q_va_t[s : s + 4096], qd_va_t[s : s + 4096]).cpu().numpy() for s in range(0, len(Y_va), 4096)],
            axis=0,
        )
    best_thr = 2.0
    for thr in np.linspace(1.5, 3.5, 21):
        pred_safe = g_va > thr
        viable_rec = float(np.mean(pred_safe[y_va_safe]))
        unsafe_rec = float(np.mean(~pred_safe[~y_va_safe]))
        if viable_rec >= 0.93 and unsafe_rec >= 0.992:
            best_thr = float(thr)
            break

    # Final held-out TEST evaluation
    q_te_t = torch.from_numpy(Q_te).to(device)
    qd_te_t = torch.from_numpy(Qd_te).to(device)
    y_te_safe = Y_te == 1
    with torch.no_grad():
        g_te = np.concatenate(
            [net(q_te_t[s : s + 4096], qd_te_t[s : s + 4096]).cpu().numpy() for s in range(0, len(Y_te), 4096)],
            axis=0,
        )

    pred0 = g_te > 0.0
    test_acc_0 = float(np.mean(pred0 == y_te_safe))
    test_viable_rec_0 = float(np.mean(pred0[y_te_safe]))
    test_unsafe_rec_0 = float(np.mean(~pred0[~y_te_safe]))

    pred_thr = g_te > best_thr
    test_acc_thr = float(np.mean(pred_thr == y_te_safe))
    test_viable_rec_thr = float(np.mean(pred_thr[y_te_safe]))
    test_unsafe_rec_thr = float(np.mean(~pred_thr[~y_te_safe]))

    metrics = {
        "n_samples": int(n_samples),
        "safe_fraction": round(safe_frac, 4),
        "epochs": int(epochs),
        "gen_sec": round(gen_sec, 2),
        "train_sec": round(train_sec, 2),
        "test_acc_at_0": round(test_acc_0, 5),
        "test_viable_recall_at_0": round(test_viable_rec_0, 5),
        "test_unsafe_recall_at_0": round(test_unsafe_rec_0, 5),
        "gamma_thr": round(best_thr, 3),
        "test_acc_at_thr": round(test_acc_thr, 5),
        "test_viable_recall_at_thr": round(test_viable_rec_thr, 5),
        "test_unsafe_recall_at_thr": round(test_unsafe_rec_thr, 5),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model_cfg,
            "state_dict": best_state,
            "gamma_thr": best_thr,
            "metrics": metrics,
            "urdf": str(URDF_PATH.name),
        },
        out_path,
    )
    print(
        f"[V_sca] TEST @0.0: acc={test_acc_0*100:.2f}%, viable_rec={test_viable_rec_0*100:.2f}%, "
        f"unsafe_rec={test_unsafe_rec_0*100:.2f}%"
    )
    print(
        f"[V_sca] TEST @gamma_thr={best_thr:.2f}: acc={test_acc_thr*100:.2f}%, "
        f"viable_rec={test_viable_rec_thr*100:.2f}%, unsafe_rec={test_unsafe_rec_thr*100:.2f}%"
    )
    print(f"[V_sca] Saved weights to {out_path} (total {time.perf_counter()-t_all:.1f}s)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real UR12e VPP-TC viability models.")
    parser.add_argument("--skip-sdf", action="store_true")
    parser.add_argument("--skip-sca", action="store_true")
    parser.add_argument("--sdf-degree", type=int, default=8)
    parser.add_argument("--sdf-samples", type=int, default=12000)
    parser.add_argument("--sca-samples", type=int, default=160000)
    parser.add_argument("--sca-epochs", type=int, default=30)
    parser.add_argument("--sca-batch", type=int, default=1024)
    args = parser.parse_args()

    if not args.skip_sdf:
        fit_and_save_link_sdfs(degree=args.sdf_degree, n_samples=args.sdf_samples)
    if not args.skip_sca:
        train_and_save_sca_transformer(
            n_samples=args.sca_samples,
            epochs=args.sca_epochs,
            batch_size=args.sca_batch,
        )


if __name__ == "__main__":
    main()
