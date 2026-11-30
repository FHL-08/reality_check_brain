import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill.symmetry import analyze_mesh  # noqa: E402


def test_hex_prism(tmp_path):
    mesh = trimesh.creation.cylinder(radius=0.02, height=0.02, sections=6)
    f = tmp_path / "hex.obj"
    mesh.export(f)
    sym = analyze_mesh(f)
    assert sym.order == 6, f"order {sym.order}, detail {sym.detail}"
    assert sym.flip is True


def test_cylinder_continuous(tmp_path):
    mesh = trimesh.creation.cylinder(radius=0.01, height=0.03, sections=128)
    f = tmp_path / "cyl.obj"
    mesh.export(f)
    sym = analyze_mesh(f)
    assert sym.order is None, f"order {sym.order}, detail {sym.detail}"
    assert sym.flip is True


def test_asymmetric(tmp_path):
    mesh = trimesh.creation.box(extents=[0.03, 0.02, 0.01])
    # make it genuinely asymmetric: boolean-less trick — use an icosphere scaled unevenly plus offset box union via concatenation
    box2 = trimesh.creation.box(extents=[0.008, 0.008, 0.02])
    box2.apply_translation([0.012, 0, 0.01])
    mesh = trimesh.util.concatenate([mesh, box2])
    f = tmp_path / "asym.obj"
    mesh.export(f)
    sym = analyze_mesh(f)
    assert sym.order == 1, f"order {sym.order}, detail {sym.detail}"
