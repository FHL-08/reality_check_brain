"""Compare saved RTX/MuJoCo poses and check that visible instance pixels project onto CAD."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def difference(a, b):
    return {
        "mm": float(1000 * np.linalg.norm(a[:3, 3] - b[:3, 3])),
        "deg": float(np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude())),
    }


def measure():
    directory = ROOT / "out/perception_isaac"
    control = ROOT / "out/perception_mujoco"
    specs = {(s["task"], s["seed"]): s for s in json.loads((control / "scenes.json").read_text())}
    rows = []
    vertices = {}
    for (task, seed), spec in specs.items():
        for i in range(len(spec["configurations"])):
            for view in ("left", "right", "wrist"):
                name = f"{task}_{seed}_{i}_{view}.npz"
                with np.load(directory / name) as rtx, np.load(control / name) as mj:
                    np.testing.assert_array_equal(rtx["ids"], mj["ids"])
                    row = {
                        "file": name,
                        "camera": difference(rtx["T_wc"], mj["T_wc"]),
                        "fixture": difference(rtx["T_world_fixture"], np.array(spec["fixture"])),
                        "K_delta_px": (rtx["K"] - mj["K"]).tolist(),
                        "max_joint_delta_rad": float(np.max(np.abs(rtx["q"] - mj["q"]))),
                        "parts": [],
                    }
                    for j, pid in enumerate(rtx["ids"]):
                        if pid not in vertices:
                            mesh = ROOT / "assets/official/fasteners" / f"{pid}.obj"
                            vertices[pid] = trimesh.load_mesh(mesh, process=False).vertices
                        part = {"id": str(pid), **difference(rtx["T_wo"][j], mj["T_wo"][j])}
                        for label, frame in (("isaac", rtx), ("mujoco", mj)):
                            # A partial/occluded mask must still lie inside the projected full CAD bounds.
                            y, x = np.nonzero(frame["labels"] == j + 1)
                            T = np.linalg.inv(frame["T_wc"]) @ frame["T_wo"][j]
                            xyz = vertices[pid] @ T[:3, :3].T + T[:3, 3]
                            if len(x) and np.all(xyz[:, 2] > 0):
                                uv = (xyz @ frame["K"].T)[:, :2] / xyz[:, 2:]
                                over = max(0, *(uv.min(0) - [x.min(), y.min()]),
                                           *([x.max(), y.max()] - uv.max(0)))
                                part[f"{label}_bbox_over_px"] = float(over)
                            part[f"{label}_px"] = len(x)
                        row["parts"].append(part)
                    rows.append(row)
    (directory / "projection_check.json").write_text(json.dumps(rows, indent=1, allow_nan=False))


if __name__ == "__main__":
    measure()
