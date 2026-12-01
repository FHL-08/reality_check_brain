"""Render paired frozen scenes using the official cell and sim.modal_app's Isaac 6.2 image."""

from __future__ import annotations

import io
import json
import subprocess
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rcb-perception-isaac")
if modal.is_local():
    from sim.modal_app import isaac_image

    image = (
        isaac_image.add_local_dir(
            ROOT / "assets/robot/ur_description", "/workspace/assets/robot/ur_description", ignore=[".git/**"]
        )
        .add_local_dir(
            ROOT / "assets/robot/ros2_robotiq_gripper",
            "/workspace/assets/robot/ros2_robotiq_gripper",
            ignore=[".git/**"],
        )
        .add_local_file(ROOT / "scripts/modal_perception_rtx.py", "/workspace/modal_perception_rtx.py")
    )
else:
    image = None


@app.function(image=image, gpu="L40S", timeout=1380, memory=32768, serialized=True)
def render(scenes: list[dict], budget_s: float = float("inf")) -> bytes:
    import time

    # Stop starting new scenes after the budget; completed scenes are returned intact.
    deadline = time.time() + budget_s
    work = Path("/tmp/perception_capture")
    work.mkdir()
    spec = work / "scenes.json"
    spec.write_text(json.dumps(scenes))
    subprocess.run(
        ["/isaac-sim/python.sh", "/workspace/modal_perception_rtx.py", str(spec), str(deadline)],
        cwd="/workspace",
        check=True,
    )
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for file in [*work.glob("*.npz"), work / "parity.json"]:
            archive.write(file, file.name)
    return data.getvalue()


def seed_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@app.local_entrypoint()
def main(seeds: str = "0", out: str = "out/perception_isaac", budget_s: float = float("inf")):
    """Seeds render in the order given. RTX seed 1 trained the detector and is never re-rendered."""
    selected = seed_list(seeds)
    if 1 in selected:
        raise ValueError("RTX seed 1 trained the keypoint detector")
    specs = {}
    for source in ("mujoco", "pose_training", "pose_conformal", "pose_holdout", "pose_extra"):
        path = ROOT / f"out/perception_{source}/scenes.json"
        if path.exists():
            for s in json.loads(path.read_text()):
                specs.setdefault(s["seed"], []).append(s)
    missing = [k for k in selected if k not in specs]
    if missing:
        raise ValueError(f"run modal_perception_capture for seeds {missing} first")
    scenes = [s for k in selected for s in specs[k]]
    dest = ROOT / out
    dest.mkdir(parents=True, exist_ok=dest == ROOT / "out/perception_isaac")
    with zipfile.ZipFile(io.BytesIO(render.remote(scenes, budget_s))) as results:
        for key in results.namelist():
            if Path(key).name != key:
                raise ValueError("unexpected archive entry")
            (dest / key).write_bytes(results.read(key))
        done = sorted({int(Path(k).stem.rsplit("_", 3)[1]) for k in results.namelist() if k.endswith(".npz")})
    print(f"rendered seeds {done}")
