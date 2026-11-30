"""Run the experimental plant QP and its independent brake replays on Modal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal
from scripts.eval_control_modal import PACK, REMOTE_PACK, ROOT, image

files = (
    "scripts/eval_control_modal.py", "scripts/eval_control_plant.py", "scripts/eval_control_cell.py", "assets/official/cell/cell.json",
    "assets/official/fixture/fixture_v3.json", "assets/models/ur12e_sca_envelope.pt",
    "assets/models/ur12e_env_envelope.pt",
)
if modal.is_local():
    image = image.add_local_file(PACK / "PUBLISHED_FROM", f"{REMOTE_PACK}/PUBLISHED_FROM")
    for name in files:
        image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")
app = modal.App("track-b-plant-replay")


@app.function(image=image, cpu=1, memory=4096, timeout=900)
def replay(seed: int, profile: str, groups: str, steps: int, closure: float, servoj: bool, refresh_ticks: int):
    result = subprocess.run(
        [
            sys.executable, "/opt/track-b/scripts/eval_control_cell.py", "--pack-dir", REMOTE_PACK,
            "--seeds", str(seed), "--profiles", profile, "--groups", groups, "--steps", str(steps),
            "--gripper-closure", str(closure), "--plant-program", "--audit-plant",
            *(["--servoj"] if servoj else []),
            *(["--refresh-ticks", str(refresh_ticks)] if refresh_ticks else []),
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return seed, json.loads(result.stdout)


@app.local_entrypoint()
def main(output: str, seeds: str = "631,937", profile: str = "public", groups: str = "stretched-coherent",
         steps: int = 60, closure: float = 0, servoj: bool = False, refresh_ticks: int = 0):
    runs = replay.starmap([
        (int(seed), profile, groups, steps, closure, servoj, refresh_ticks) for seed in seeds.split(",")
    ])
    reports = {seed: result for seed, result in runs}
    Path(output).write_text(json.dumps(reports, indent=2) + "\n")
