"""Generate independent MuJoCo braking holdouts in Modal CPU containers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACK = Path(os.environ["RC_PACK_DIR"])
REMOTE_PACK = "/opt/rc-pack"
DATA = Path("/track-b")
POPULATIONS = {"open": 0.0, "half": 0.5, "closed": 1.0}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1")
    .uv_pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("mujoco==4.0.1", "numpy==2.4.6", "scipy==1.17.1", "pillow==13.0.0")
    .env({
        "MUJOCO_GL": "osmesa", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "RC_PACK_DIR": REMOTE_PACK, "PYTHONPATH": "/opt/track-b:/opt/track-b/scripts",
    })
)
if modal.is_local():
    image = (
        image.add_local_dir(
            PACK / "engine" / "rc_engine", f"{REMOTE_PACK}/engine/rc_engine", ignore=["**/__pycache__"]
        )
        .add_local_dir(ROOT / "brain" / "control", "/opt/track-b/brain/control", ignore=["**/__pycache__"])
        .add_local_file(ROOT / "brain" / "__init__.py", "/opt/track-b/brain/__init__.py")
        .add_local_file(ROOT / "brain" / "types.py", "/opt/track-b/brain/types.py")
        .add_local_file(ROOT / "scripts" / "eval_control_dynamic.py", "/opt/track-b/scripts/eval_control_dynamic.py")
        .add_local_file(ROOT / "scripts" / "eval_control_env_labels.py", "/opt/track-b/scripts/eval_control_env_labels.py")
    )
app = modal.App("track-b-dynamic-holdout")
volume = modal.Volume.from_name("track-b-dynamic-labels", create_if_missing=True, version=2)


@app.function(image=image, cpu=1, memory=2048, max_containers=96, timeout=900, volumes={str(DATA): volume})
def label_shard(run: str, population: str, index: int, count: int, seed: int, pack_sha: str):
    import mujoco
    import numpy as np
    from eval_control_env_labels import label_scene_block

    from brain.control.engine_limits import engine_limits

    engine_limits()
    # KIT has 3 bolt, 6 nut and 4 washer sizes. Cycling through the largest
    # type's size count includes every size while retaining role indices.
    from rc_engine.tasks.tabletop import KIT

    ranks = max(sum(part.shape == shape for part in KIT.values()) for shape in {p.shape for p in KIT.values()})
    rank = index % ranks
    result = label_scene_block((index, count, seed, None, True, POPULATIONS[population], rank, True))
    target = DATA / run / population / f"{index:06d}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        **result,
        pack=pack_sha,
        mujoco=mujoco.__version__,
        seed=seed,
        shard=index,
        closure=POPULATIONS[population],
        kit_rank=rank,
        brake_policy="hold-reference",
        label_source="dynamic",
    )
    return (
        population, index, len(result["q"]),
        int(np.count_nonzero(result["collision"].any(axis=(1, 2)))),
        int(np.count_nonzero(result["self_collision"])),
    )


@app.local_entrypoint()
def main(run: str, samples_per_population: int = 300_000, seed: int = 419751, shard_size: int = 256):
    if not run.replace("-", "").isalnum() or min(samples_per_population, shard_size, seed) <= 0:
        raise ValueError("use a run name containing letters, numbers or hyphens, and positive counts and seed")
    totals = {name: [0, 0, 0] for name in POPULATIONS}
    pack_sha = (PACK / "PUBLISHED_FROM").read_text().strip()
    shards = (samples_per_population + shard_size - 1) // shard_size
    work = [
        (run, name, index, min(shard_size, samples_per_population - index * shard_size), seed + pop, pack_sha)
        for index in range(shards)
        for pop, name in enumerate(POPULATIONS)
    ]
    for done, (name, _, count, contact, self_contact) in enumerate(label_shard.starmap(work, order_outputs=False), 1):
        for j, value in enumerate((count, contact, self_contact)):
            totals[name][j] += value
        if done % 48 == 0:
            print(f"{done}/{len(work)} shards", file=sys.stderr, flush=True)
    print(json.dumps({"run": run, "pack": pack_sha, "counts": totals}, indent=2))
