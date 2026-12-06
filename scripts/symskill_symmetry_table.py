"""Mesh symmetry table for every kit part + fixture, with chamfer margins."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.symskill import cell
from brain.symskill.symmetry import analyze_mesh


def main():
    ids = sorted(cell.kit_mesh_ids()) + ["fixture"]
    rows = []
    for mesh_id in ids:
        sym = analyze_mesh(cell.contact_mesh_path(mesh_id))
        d = sym.detail or {}
        tol = d.get("tol", float("nan"))
        # margin: best (lowest) chamfer among passing tests and worst failing one, as evidence
        margins = []
        for ax in d.get("axes", []):
            for m in ax.get("margins", []):
                margins.append((m["kind"], m["chamfer"]))
        for fm in d.get("flip_margins", []):
            margins.append(("flip", fm["chamfer"]))
        rows.append((mesh_id, sym, tol, margins, d))

    print(
        f"{'mesh_id':<16} {'order':>6} {'flip':>5}  {'axis':<28} {'tol(mm)':>8}  chamfer margins (mm, kind=value/tol)"
    )
    for mesh_id, sym, tol, _margins, d in rows:
        order = "SO2" if sym.order is None else str(sym.order)
        axis = np.array2string(sym.axis, precision=3, suppress_small=True)
        best_axis = d.get("axes", [])
        # show the margins of the winning axis only, compactly
        win = None
        for ax in best_axis:
            if ax.get("order") == sym.order or (sym.order is None and ax.get("order") is None):
                win = ax
                break
        win = win or (best_axis[0] if best_axis else {"margins": []})
        parts = []
        for m in win.get("margins", []):
            parts.append(f"{m['kind']}={m['chamfer'] * 1000:.3f}{'+' if m['pass'] else '-'}")
        flips = " ".join(
            f"flip={fm['chamfer'] * 1000:.3f}{'+' if fm['pass'] else '-'}"
            for fm in d.get("flip_margins", [])[:2]
        )
        print(
            f"{mesh_id:<16} {order:>6} {sym.flip!s:>5}  {axis:<28} {tol * 1000:>8.3f}  {' '.join(parts)}  {flips}"
        )
    print("\nlegend: value in mm, '+' = passes as symmetry at tol, '-' = fails; tol = 1% bbox diagonal")


if __name__ == "__main__":
    main()
