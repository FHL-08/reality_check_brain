"""Fit servoJ margin candidates to the corresponding dynamic datasets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from scripts.eval_control_modal import DATA, PACK, POPULATIONS, ROOT, control_image, volume

TRAIN_SCRIPT = "scripts/eval_control_train_envelope.py"
image = control_image("cu126")
if modal.is_local():
    for name in (TRAIN_SCRIPT, "scripts/eval_control_sca_calibration.py"):
        image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")
app = modal.App("track-b-servoj-fit")


@app.function(image=image, gpu="L4", cpu=4, memory=12288, timeout=3600, volumes={str(DATA): volume})
def fit(
    kind: str, train: str, pilot_calibration: str, validation: str, pack: str, epochs: int, hidden: int, seed: int,
):
    import numpy as np

    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    def archive(run, output):
        arrays = ("q", "qdot", "path", "opening", "scene", "collision", "self_collision")
        parts = {name: [] for name in arrays}
        seeds = set()
        orientation_protocols = set()
        for pop in POPULATIONS:
            files = sorted((DATA / run / pop).glob("*.npz"))
            if not files:
                raise ValueError(f"missing {run}/{pop} labels")
            for path in files:
                with np.load(path) as records:
                    if str(records["pack"]) != pack or str(records["brake_policy"]) != SERVOJ_BRAKE_POLICY:
                        raise ValueError(f"{path} uses a different geometry or brake protocol")
                    seeds.add(int(records["seed"]))
                    orientation_protocols.add(bool(records.get("posterior_orientations", False)))
                    for name in arrays:
                        parts[name].append(records[name])
        if len(orientation_protocols) != 1:
            raise ValueError(f"{run} mixes orientation-estimate protocols")
        np.savez(
            output, **{name: np.concatenate(parts[name]) for name in arrays}, brake_policy=SERVOJ_BRAKE_POLICY,
            posterior_orientations=orientation_protocols.pop(),
        )
        return seeds

    with TemporaryDirectory() as work:
        root = Path(work)
        output = root / f"{kind}.pt"
        train_file, cal_file, val_file = (root / f"{name}.npz" for name in ("train", "cal", "val"))
        train_seeds = archive(train, train_file)
        cal_seeds = archive(pilot_calibration, cal_file)
        val_seeds = archive(validation, val_file)
        if train_seeds & cal_seeds or train_seeds & val_seeds or cal_seeds & val_seeds:
            raise ValueError("training, pilot calibration and validation seeds must be disjoint")
        proc = subprocess.run(
            [sys.executable, f"/opt/track-b/{TRAIN_SCRIPT}", "--train", str(train_file), "--calibrate", str(cal_file),
             "--evaluate", str(val_file), "--device", "cuda", "--batch", "24", "--epochs", str(epochs),
             "--hidden", str(hidden), "--seed", str(seed), "--role-balanced", "--output", str(output),
             *(["--self-collision"] if kind == "sca" else [])],
            stdout=subprocess.PIPE, text=True, check=True,
        )
        return kind, output.read_bytes(), json.loads(proc.stdout)


@app.local_entrypoint()
def main(train: str, pilot_calibration: str, validation: str, output: str, epochs: int = 18, seed: int = 6302):
    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, train, pilot_calibration, validation, pack, epochs, hidden, seed)
            for kind, hidden in (("env", 96), ("sca", 80))]
    for kind, model, report in fit.starmap(jobs):
        (root / f"{kind}.pt").write_bytes(model)
        (root / f"{kind}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(kind, report)
