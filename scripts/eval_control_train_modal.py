"""Fit servoJ margin candidates to the corresponding dynamic datasets."""

from __future__ import annotations

import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from scripts.eval_control_modal import DATA, FIT_CONTAINER_LIMIT, PACK, POPULATIONS, ROOT, control_image, track_b_job, volume

TRAIN_SCRIPT = "scripts/eval_control_train_envelope.py"
image = control_image("cu126")
if modal.is_local():
    for name in (TRAIN_SCRIPT, "scripts/eval_control_sca_calibration.py", "scripts/eval_control_modal.py"):
        image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")
    import os as _os
    if _os.environ.get("FINE_TUNE_WEIGHTS_DIR"):
        for kind in ("env", "sca"):
            image = image.add_local_file(
                Path(_os.environ["FINE_TUNE_WEIGHTS_DIR"]) / f"{kind}.pt", f"/opt/track-b/{kind}.pt"
            )
app = modal.App("track-b-servoj-fit")


@app.function(image=image, gpu=["L4", "T4"], cpu=4, memory=12288, max_containers=FIT_CONTAINER_LIMIT, timeout=3600,
              volumes={str(DATA): volume})
def fit(
    kind: str, train: str, pilot_calibration: str, validation: str, pack: str, epochs: int, hidden: int, seed: int,
    geometry: bool, held: bool, fine_tune: str = "",
):
    import numpy as np
    import torch

    from eval_control_env_labels import catalogue_geometry

    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    def archive(runs, output):
        arrays = ("q", "qdot", "path", "opening", "scene", "collision", "self_collision")
        if held:
            arrays += ("aperture_m", "payload_collision", "payload_pose", "payload_geometry")
        parts = {name: [] for name in arrays}
        if geometry:
            parts["scene_geometry"] = []
        seeds = set()
        orientation_protocols = set()
        for run in runs:
            run_seeds = set()
            for pop in POPULATIONS:
                files = sorted((DATA / run / pop).glob("[0-9]*.npz"))
                if not files or any(path.stem != f"{i:06d}" for i, path in enumerate(files)):
                    raise ValueError(f"missing {run}/{pop} labels")
                for path in files:
                    with np.load(path) as records:
                        if (str(records["pack"]) != pack or str(records["brake_policy"]) != SERVOJ_BRAKE_POLICY
                                or ("payload_collision" in records) != held):
                            raise ValueError(f"{path} uses a different payload, geometry or brake protocol")
                        run_seeds.add(int(records["seed"]))
                        orientation_protocols.add(bool(records.get("posterior_orientations", False)))
                        for name in arrays:
                            parts[name].append(records[name])
                        if geometry:
                            dims = catalogue_geometry(int(records["kit_rank"]), int(records["copies_per_type"]))
                            parts["scene_geometry"].append(np.broadcast_to(dims, (len(parts["q"][-1]), *dims.shape)))
            if run_seeds & seeds:
                raise ValueError(f"{run} reuses a training seed")
            seeds.update(run_seeds)
        if len(orientation_protocols) != 1:
            raise ValueError(f"{runs} mix orientation-estimate protocols")
        np.savez(
            output, **{name: np.concatenate(values) for name, values in parts.items()}, brake_policy=SERVOJ_BRAKE_POLICY,
            posterior_orientations=orientation_protocols.pop(),
        )
        return seeds

    with TemporaryDirectory() as work:
        root = Path(work)
        output = root / f"{kind}.pt"
        train_file, cal_file, val_file = (root / f"{name}.npz" for name in ("train", "cal", "val"))
        train_seeds = archive(train.split(","), train_file)
        cal_seeds = archive([pilot_calibration], cal_file)
        val_seeds = archive([validation], val_file)
        if train_seeds & cal_seeds or train_seeds & val_seeds or cal_seeds & val_seeds:
            raise ValueError("training, pilot calibration and validation seeds must be disjoint")
        existing = []
        if fine_tune:
            # The seed weights ship inside the fit image at /opt/track-b.
            if not (Path("/opt/track-b") / fine_tune).exists():
                raise ValueError(f"fine-tune weights {fine_tune} are missing from the fit image")
            existing = ["--existing-model", f"/opt/track-b/{fine_tune}"]
        proc = subprocess.run(
            [sys.executable, f"/opt/track-b/{TRAIN_SCRIPT}", "--train", str(train_file), "--calibrate", str(cal_file),
             "--evaluate", str(val_file), "--device", "cuda", "--batch", "24", "--epochs", str(epochs),
             "--hidden", str(hidden), "--seed", str(seed), "--role-balanced", "--output", str(output),
             *existing, *(["--self-collision"] if kind == "sca" else [])],
            stdout=subprocess.PIPE, text=True, check=True,
        )
        weights = torch.load(output, map_location="cpu", weights_only=True)
        if weights["scene_geometry"] != geometry or weights["held_part"] != held:
            raise ValueError("fit artifact is missing its requested geometry or payload schema")
        weights["fit_seeds"] = sorted(train_seeds)
        torch.save(weights, output)
        return kind, output.read_bytes(), json.loads(proc.stdout)


@app.local_entrypoint()
@partial(track_b_job, pool="fit")
def main(train: str, pilot_calibration: str, validation: str, output: str, epochs: int = 18, seed: int = 6302,
         geometry: bool = False, held_part: bool = False, environment_only: bool = False,
         fine_tune_dir: str = ""):
    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    models = [("env", 96)] if environment_only else [("env", 96), ("sca", 80)]
    jobs = [(kind, train, pilot_calibration, validation, pack, epochs, hidden, seed, geometry, held_part,
             f"{kind}.pt" if fine_tune_dir else "")
            for kind, hidden in models]
    for kind, model, report in fit.starmap(jobs, order_outputs=False):
        (root / f"{kind}.pt").write_bytes(model)
        (root / f"{kind}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(kind, report)
