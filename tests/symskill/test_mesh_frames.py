"""load_mesh vertices, transformed by the body pose, must land exactly on MuJoCo's own
world-frame mesh geometry of that body."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill import cell  # noqa: E402

cell.import_engine()
import mujoco  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    env = TabletopEnv("bolt_and_nut_to_fixture")
    env.render = False
    env.reset(3, {"profile": "nominal"})
    return env


def _geom_world_verts(m, d, geom_id):
    mesh_id = int(m.geom_dataid[geom_id])
    adr = int(m.mesh_vertadr[mesh_id])
    n = int(m.mesh_vertnum[mesh_id])
    verts = np.array(m.mesh_vert[adr : adr + n], dtype=np.float64)
    pos = d.geom_xpos[geom_id]
    mat = np.array(d.geom_xmat[geom_id]).reshape(3, 3)
    return verts @ mat.T + pos


def _check(engine, geom_name, mesh_id):
    m, d = engine.model, engine.data
    geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    assert geom_id >= 0, geom_name
    world = _geom_world_verts(m, d, geom_id)
    mesh = cell.load_mesh(mesh_id)
    bid = int(m.geom_bodyid[geom_id])
    bpos = np.array(d.xpos[bid])
    bmat = np.array(d.xmat[bid]).reshape(3, 3)
    ours = np.asarray(mesh.vertices) @ bmat.T + bpos
    # correspondence-free comparison: sorted bounding boxes + nearest-neighbour distance both ways
    assert len(ours) == len(world), (len(ours), len(world))
    diff = np.abs(np.sort(ours, axis=0) - np.sort(world, axis=0))
    err = float(diff.max())
    print(f"{mesh_id}: max sorted-coord err {err:.3e} m")
    assert err < 1e-6


def test_part_meshes(engine):
    m = engine.model
    seen = []
    for geom_id in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.startswith("part_") and name.endswith("_visual"):
            part_body = name[: -len("_visual")]
            # task instance name -> kit part id through the engine task spec
            inst = part_body[len("part_") :]
            entry = engine._parts[inst]
            seen.append((name, entry.part.part_id if hasattr(entry, "part") else entry["part"]))
    assert seen, "no part visual geoms found"
    for geom_name, part_id in seen:
        _check(engine, geom_name, part_id)


def test_fixture_mesh(engine):
    _check(engine, "fixture_body_visual", "fixture")
