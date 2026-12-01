"""Run the experimental plant QP and its independent brake replays on Modal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal
from scripts.eval_control_modal import CONTAINER_LIMIT, DATA, PACK, REMOTE_PACK, ROOT, image, track_b_job, volume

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


@app.function(image=image, cpu=2, memory=4096, max_containers=CONTAINER_LIMIT, timeout=900, volumes={str(DATA): volume})
def replay(
    seed: int, profile: str, groups: str, steps: int, closure: float, servoj: bool, refresh_ticks: int,
    audit_stride: int, record_run: str, reference_ticks: int, paced: bool,
):
    record_path = DATA / "cell-traces" / record_run / f"{seed}.npz"
    if record_run:
        record_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable, "/opt/track-b/scripts/eval_control_cell.py", "--pack-dir", REMOTE_PACK,
            "--seeds", str(seed), "--profiles", profile, "--groups", groups, "--steps", str(steps),
            "--gripper-closure", str(closure), "--plant-program",
            *(["--pace-control", "--spin-release"] if paced else ["--audit-plant", "--audit-stride", str(audit_stride)]),
            "--reference-ticks", str(reference_ticks),
            *(["--servoj"] if servoj else []),
            *(["--refresh-ticks", str(refresh_ticks)] if refresh_ticks else []),
            *(["--brake-records", str(record_path)] if record_run else []),
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return seed, json.loads(result.stdout)


@app.local_entrypoint()
@track_b_job
def main(output: str, seeds: str = "631,937", profile: str = "public", groups: str = "",
         steps: int = 60, closure: float = 0, servoj: bool = False, refresh_ticks: int = 0, audit_stride: int = 1,
         record_run: str = "", reference_ticks: int = 1, paced: bool = False):
    if record_run and not record_run.replace("-", "").isalnum():
        raise ValueError("use only letters, numbers, and hyphens in the record run name")
    if paced and (not servoj or not refresh_ticks or record_run):
        raise ValueError("paced timing requires cached servoJ and a separate run from hold recording")
    if not groups:
        groups = "reach,fixture,J3,stretched-coherent,moving-part" if servoj else "stretched-coherent"
    runs = replay.starmap([
        (int(seed), profile, groups, steps, closure, servoj, refresh_ticks, audit_stride, record_run, reference_ticks, paced)
        for seed in seeds.split(",")
    ])
    reports = {seed: result for seed, result in runs}
    Path(output).write_text(json.dumps(reports, indent=2) + "\n")
