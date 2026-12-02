"""Cell geometry and asset access for SymSkill: the physical facts of the workcell as data.

Everything here is measured data loaded from the MuJoCo engine asset tree (rc_engine), never
hand-written geometry: part meshes, the fixture mesh, and the calibrated cell layout in
`assets/cell/cell.json` (table top height in the robot base frame, camera placement).

Frames: the robot base frame is the UR `base_link` (z up, origin at the base centre on the
mounting plane). The engine's MuJoCo world is the base frame raised by BASE_Z so the table top
is world z = 0. Object tracks, TCP poses and everything downstream of this module live in the
robot base frame.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return _REPO


REQUIRED_ENGINE_BUILD = "a4979fc"  # final a4979fc build; the old f864e36 pack must never be used


def pack_dir() -> Path:
    """Contestant pack root containing the rc_engine tree."""
    env = os.environ.get("RC_PACK_DIR")
    p = Path(env) if env else _REPO / "out" / "contestant_pack_latest" / "reality-check-practice"
    if not (p / "engine" / "rc_engine").is_dir():
        raise FileNotFoundError(
            f"rc_engine pack not found at {p}. Set RC_PACK_DIR or link "
            "out/contestant_pack_latest -> the practice pack parent."
        )
    build = engine_build(p)
    if not build.startswith(REQUIRED_ENGINE_BUILD):
        raise RuntimeError(
            f"engine pack at {p} is build {build!r}, not the final {REQUIRED_ENGINE_BUILD}* build "
            "(the old f864e36 pack must never be used). Repoint RC_PACK_DIR or the "
            "out/contestant_pack_latest link."
        )
    return p


def engine_build(pack: Path | None = None) -> str:
    """PUBLISHED_FROM commit of the resolved pack; episodes record this in meta."""
    pack = Path(pack) if pack is not None else (
        Path(os.environ["RC_PACK_DIR"]) if os.environ.get("RC_PACK_DIR")
        else _REPO / "out" / "contestant_pack_latest" / "reality-check-practice"
    )
    f = pack / "PUBLISHED_FROM"
    if not f.is_file():
        raise FileNotFoundError(f"no PUBLISHED_FROM in engine pack {pack}")
    return f.read_text().strip()


# Commit on main the cleaned team task suite was extracted from (manifest pinned to the
# a4979fc contest pack). Extract with:
#   git archive 40901e9 evals/tasks | tar -x -C out/symskill_evals/
TASK_SUITE_COMMIT = "40901e9"


def task_packs_dir() -> Path:
    """Task pack tree: RC_TASK_PACKS_DIR, else the cleaned team suite extracted from main commit
    40901e9 into out/symskill_evals (see TASK_SUITE_COMMIT)."""
    env = os.environ.get("RC_TASK_PACKS_DIR")
    if env:
        p = Path(env)
    else:
        p = _REPO / "out" / "symskill_evals" / "evals" / "tasks" / "packs"
    if not p.is_dir():
        raise FileNotFoundError(
            f"task packs not found at {p}. Extract the cleaned suite with:\n"
            f"  mkdir -p out/symskill_evals && git archive {TASK_SUITE_COMMIT} evals/tasks | tar -x -C out/symskill_evals/\n"
            f"or set RC_TASK_PACKS_DIR."
        )
    return p


# Task spec provenance filter. Third-party copied suites (red_team_evals) and the tier families
# derived from them are off-limits: learning must only ever see the engine's own tasks and the
# team's own packs. Anything else is rejected by name, wherever it sits.
ALLOWED_TIER_PREFIXES = ("tier_a", "tier_b", "tier_c", "tier_d", "tier_g", "tier_n", "tier_o", "tier_s", "tier_v", "tier_w")
_REJECTED_NAME_PREFIXES = ("rt_", "hx_", "x_")


def _spec_allowed(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    parts = rel.parts
    # A spec directly in the root or under an allowed tier directory passes the directory check;
    # anything under a tier_* directory outside the allowlist fails.
    for part in parts[:-1]:
        if part.startswith("tier_") and not part.startswith(ALLOWED_TIER_PREFIXES):
            return False
        if part.startswith(("rt_", "hx_", "x_")):
            return False
    name = path.name
    return not name.startswith(_REJECTED_NAME_PREFIXES)


def engine_tasks_dir() -> Path:
    return assets_dir() / "tasks"


def allowed_task_specs() -> list[Path]:
    """Every loadable task spec: the engine's own tasks plus the allowlisted team packs."""
    specs = sorted(engine_tasks_dir().glob("*.json"))
    root = task_packs_dir()
    specs += sorted(p for p in root.rglob("*.json") if _spec_allowed(p, root))
    return specs


def check_task_spec_allowed(path: Path) -> Path:
    """Raise unless `path` is an engine task spec or inside the allowlisted pack tree."""
    path = Path(path).resolve()
    eng = engine_tasks_dir().resolve()
    if eng in path.parents:
        return path
    root = task_packs_dir().resolve()
    if root in path.parents and _spec_allowed(path, root):
        return path
    raise ValueError(f"task spec {path} is outside the allowed sources")


def load_task_spec(path: Path):
    """Load one allowlisted task spec through the engine parser. Bare task names resolve within the allowed tree."""
    path = Path(path)
    if not path.exists() and len(path.parts) == 1:
        matches = [p for p in allowed_task_specs() if p.stem == path.name or p.name == path.name]
        if len(matches) == 1:
            path = matches[0]
    check_task_spec_allowed(path)
    import_engine()
    from rc_engine.tasks.tabletop import load_task_file  # noqa: PLC0415

    return load_task_file(Path(path), default_visibility="hidden")


def import_engine():
    """Put the rc_engine tree on sys.path and return the rc_engine package."""
    eng = pack_dir() / "engine"
    if str(eng) not in sys.path:
        sys.path.insert(0, str(eng))
    import rc_engine  # noqa: PLC0415

    return rc_engine


def assets_dir() -> Path:
    return pack_dir() / "engine" / "rc_engine" / "assets"


def mesh_path(mesh_id: str) -> Path:
    """Mesh file for a kit part id (e.g. 'bolt_m16x50', 'nut_m30', 'washer_m33') or 'fixture'.

    Paths point into the engine assets tree; nothing is copied into the repo.
    """
    if mesh_id == "fixture":
        p = assets_dir() / "fixture" / "fixture_body.stl"
    else:
        p = assets_dir() / "fasteners" / f"{mesh_id}.obj"
    if not p.is_file():
        raise FileNotFoundError(f"no mesh for {mesh_id!r} at {p}")
    return p


def kit_mesh_ids() -> list[str]:
    """Every kit part id in the fasteners manifest (data, not a vocabulary)."""
    import json  # noqa: PLC0415

    doc = json.loads((assets_dir() / "fasteners" / "manifest.json").read_text())
    return sorted(Path(e["file"]).stem for e in doc["parts"])


def cell_spec() -> dict:
    """The calibrated cell layout (cell.json): measured data."""
    import json  # noqa: PLC0415

    return json.loads((assets_dir() / "cell" / "cell.json").read_text())


def table_top_z_base() -> float:
    """z of the table top plane in the robot base frame (measured, negative: table below base plane)."""
    return float(cell_spec()["table_z_in_base"])


def base_z() -> float:
    """Height of the robot base plane above the table top; world = base frame + (0, 0, BASE_Z)."""
    import_engine()
    from rc_engine.cell import BASE_Z  # noqa: PLC0415

    return float(BASE_Z)


# ---------------------------------------------------------------- meshes

_MM = 0.001  # fixture STL is authored in millimetres; the engine scales it by MM in add_fixture


def contact_mesh_path(mesh_id: str) -> Path:
    """The mesh the engine actually collides with for this part: the manifest's collision_mesh
    when declared (nuts ship *_hull.obj), else the visual mesh. Fixture collides with generated
    convex pieces, not a mesh — its visual mesh is the only mesh fact available."""
    if mesh_id == "fixture":
        return mesh_path(mesh_id)
    import json  # noqa: PLC0415

    doc = json.loads((assets_dir() / "fasteners" / "manifest.json").read_text())
    for e in doc["parts"]:
        if Path(e["file"]).stem == mesh_id:
            if "collision_mesh" in e:
                return assets_dir() / "fasteners" / e["collision_mesh"]
            return assets_dir() / "fasteners" / e["file"]
    raise FileNotFoundError(f"no manifest entry for {mesh_id!r}")


def load_mesh(mesh_id: str):
    """trimesh.Trimesh of the part's VISUAL mesh in METRES and in the exact body frame that
    object tracks use (the MuJoCo freebody/mocap body frame).

    MuJoCo re-centres every mesh at its volume centroid and re-orients it to the principal
    inertia frame, compensating with geom_pos/geom_quat (verified in tests). Rather than
    replicating that processing by hand, this compiles a scratch one-geom model through the
    engine's own mujoco and reads back the processed vertices plus the compensation transform:
    vertices in body frame = geom_pos + R(geom_quat) @ mesh_vert. The fixture mesh is scaled
    mm -> m exactly as rc_engine.tasks.fixture.add_fixture does (scale [MM, MM, MM]).
    """
    return _load_mesh_cached(mesh_id)


from functools import lru_cache  # noqa: E402


@lru_cache(maxsize=None)
def _load_mesh_cached(mesh_id: str):
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import trimesh  # noqa: PLC0415

    path = mesh_path(mesh_id)
    scale = [_MM, _MM, _MM] if mesh_id == "fixture" else [1.0, 1.0, 1.0]
    spec = mujoco.MjSpec()
    spec.add_mesh(name="m", file=str(path), scale=scale)
    body = spec.worldbody.add_body(name="b")
    body.add_geom(name="g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
    model = spec.compile()
    mesh_id_mj = int(model.geom_dataid[0])
    vadr = int(model.mesh_vertadr[mesh_id_mj])
    vn = int(model.mesh_vertnum[mesh_id_mj])
    fadr = int(model.mesh_faceadr[mesh_id_mj])
    fn = int(model.mesh_facenum[mesh_id_mj])
    verts = np.array(model.mesh_vert[vadr : vadr + vn], dtype=np.float64)
    faces = np.array(model.mesh_face[fadr : fadr + fn], dtype=np.int64)
    gpos = np.array(model.geom_pos[0], dtype=np.float64)
    w, x, y, z = model.geom_quat[0]
    # rotation matrix of geom_quat (wxyz)
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    verts_body = verts @ R.T + gpos
    return trimesh.Trimesh(vertices=verts_body, faces=faces, process=False)
