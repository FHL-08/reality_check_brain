"""Runtime belief through the perception contract (`Scene`, `SceneObject`, `TablePlane`).

The runtime consumes the field layout of Track A's scene contract
(`brain/perception/scene_contract.py`) and nothing else. `Scene`, `SceneObject` and `TablePlane`
carry those exact fields so the sim stand-in (`sim_scene`) and camera-fed perception
(`ObservedEngineAdapter`) are interchangeable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from brain.types import PoseSE3

FIXTURE = "fixture"
TABLE = "table"


@dataclass(frozen=True)
class ClassModel:
    mesh_id: str
    family: str  # symmetry signature measured from CAD mesh, e.g. "SO2", "C6+flip", "C1"
    center: np.ndarray  # symmetry centre (body frame)
    axis: np.ndarray  # symmetry axis (body frame)
    order: int | None  # None = continuous (SO2)
    flip: bool
    L: float  # characteristic length: bounding radius about the centre (m)


@lru_cache(maxsize=64)
def class_model(mesh_id: str) -> ClassModel:
    """Measure rotational symmetry and characteristic radius from a part's CAD mesh."""
    from brain.symskill.cell import contact_mesh_path, load_mesh
    from brain.symskill.symmetry import analyze_mesh

    sym = analyze_mesh(contact_mesh_path(mesh_id))
    verts = np.asarray(load_mesh(mesh_id).vertices)
    L = float(np.linalg.norm(verts - sym.center, axis=1).max())
    fam = "SO2" if sym.order is None else f"C{sym.order}"
    if sym.flip:
        fam += "+flip"
    axis = np.asarray(sym.axis, dtype=np.float64) / np.linalg.norm(sym.axis)
    return ClassModel(
        mesh_id, fam, np.asarray(sym.center, dtype=np.float64), axis, sym.order, bool(sym.flip), L
    )


def fixture_prior() -> tuple[np.ndarray, np.ndarray]:
    """(T_base_fixture, 6x6 covariance) from the cell survey (cell.json)."""
    from brain.symskill.cell import cell_spec, table_top_z_base

    fx = cell_spec()["fixture"]
    nom, scan = fx["nominal"], fx["scan_pose"]
    yaw = math.radians(nom["yaw_deg"])
    T = np.eye(4)
    T[:3, :3] = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    T[:3, 3] = [nom["xy"][0], nom["xy"][1], table_top_z_base()]
    dxy = np.subtract(scan["xy"], nom["xy"])
    dyaw = math.radians(scan["yaw_deg"] - nom["yaw_deg"])
    cov = np.diag([dxy[0] ** 2, dxy[1] ** 2, 0.0, 0.0, 0.0, dyaw**2])
    return T, cov


@lru_cache(maxsize=1)
def perception_covariance() -> np.ndarray:
    """Measured/calibrated 6x6 pose-error covariance [dp, dtheta]."""
    p = Path(__file__).resolve().parents[1] / "perception" / "joint_covariance.json"
    v = json.loads(p.read_text())["variance"]
    return np.diag(np.asarray(v, dtype=np.float64))


@dataclass(frozen=True)
class SceneObject:
    id: str
    type_id: str
    pose: PoseSE3
    pose_covariance: np.ndarray
    class_distribution: dict
    symmetry_modes: dict
    pose_modes: tuple = ()
    existence_probability: float = 1.0


@dataclass(frozen=True)
class TablePlane:
    normal: np.ndarray
    offset: float  # plane: normal . x + offset = 0 (robot base frame)
    covariance: np.ndarray


@dataclass(frozen=True)
class Scene:
    objects: tuple
    table: TablePlane
    timestamps: dict
    cross_covariance: dict[tuple[str, str], np.ndarray] | None = None


def scene_cross_covariance(scene, first: str, second: str) -> np.ndarray | None:
    """Cross-covariance Cov(error_first, error_second), respecting stored key order."""
    cross = getattr(scene, "cross_covariance", None) or {}
    if (first, second) in cross:
        return np.asarray(cross[(first, second)], dtype=np.float64)
    if (second, first) in cross:
        return np.asarray(cross[(second, first)], dtype=np.float64).T
    return None


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def sim_scene(env) -> Scene:
    """Sim stand-in for perception: true mean poses with measured perception covariance."""
    from rc_engine.cell import BASE_Z

    objs = []
    names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
    for name in names:
        pos, R = env.part_pose(name)
        mid = env._parts[name].part.part_id
        cm = class_model(mid)
        objs.append(
            SceneObject(
                name,
                mid,
                PoseSE3.from_matrix(_T(R, np.asarray(pos) - [0, 0, BASE_Z])),
                perception_covariance(),
                {mid: 1.0},
                {"family": cm.family, "axis": cm.axis.tolist(), "order": cm.order, "flip": cm.flip},
            )
        )
    fid = env.model.body("fixture").id
    Tf = _T(np.array(env.data.xmat[fid]).reshape(3, 3), np.array(env.data.xpos[fid]) - [0, 0, BASE_Z])
    _Tfix_prior, fixture_cov = fixture_prior()
    objs.append(
        SceneObject(FIXTURE, FIXTURE, PoseSE3.from_matrix(Tf), fixture_cov, {FIXTURE: 1.0}, {"family": "C1"})
    )
    from brain.symskill.cell import table_top_z_base

    table = TablePlane(np.array([0.0, 0.0, 1.0]), -table_top_z_base(), np.zeros((4, 4)))
    return Scene(tuple(objs), table, {"step": int(env.step_count)})


def object_poses(scene) -> dict:
    """{id: (type_id, T_base_object 4x4, 6x6 covariance)} from any contract scene."""
    out = {}
    for o in scene.objects:
        T = o.pose.to_matrix() if hasattr(o.pose, "to_matrix") else np.asarray(o.pose)
        out[o.id] = (
            o.type_id,
            np.asarray(T, dtype=np.float64),
            np.asarray(o.pose_covariance, dtype=np.float64),
        )
    return out


def plane_height(scene) -> float:
    """Table height along base z from the contract plane n.x + offset = 0 (n ~ +z)."""
    n = np.asarray(scene.table.normal, dtype=np.float64)
    return float(-scene.table.offset / n[2])
