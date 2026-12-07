"""Track C eval table on Modal: every (mode, case, seed) episode runs at once in its own GPU container.

Same jobs, files and layout as scripts/symskill_table_run.py, so health reports, key frames and the
dashboard work unchanged; only the episodes run remotely. Wall time ~ the slowest single episode.

    uv run --extra modal modal run scripts/modal_table_run.py --out /tmp/reg11 \
        --cases b3_two_nuts_to_pockets:4000,nc_f2_nut_m30_on_edge_pocket:5000
    uv run --extra modal modal run scripts/modal_table_run.py --out /tmp/table --seeds 6000-6002,7000-7002

--cases takes name or name:seed items (name alone uses --seeds). Camera-perturbed episodes are always
recorded (record_episode.py); oracle episodes run symskill_hybrid_eval.py. Code is mounted fresh on
every run (no image rebuild); only pyproject/uv.lock changes rebuild the dependency layer.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
W = "/work/repo"
IGNORE = ["**/__pycache__", "**/*.pyc"]
# Perception weights from the local HF cache (observed_scene.default_weights_root); symlinks are followed.
WEIGHTS = (
    Path.home()
    / ".cache/huggingface/hub/models--azarath-faisal--reality-check-brain-weights"
    / "snapshots/8561eea0c3a344dfbe0c4e2542c827af8ff00b45"
)
# Modal mounts do not follow directory symlinks (held_pose_net/backbone -> HF cache): stage a resolved copy.
MODELS = Path.home() / ".cache/trackc_modal/perception_models"
if modal.is_local():
    MODELS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-aL", "--delete", f"{REPO / 'out/perception_models'}/", f"{MODELS}/"], check=True
    )

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libgles2", "libosmesa6", "libglib2.0-0", "libgomp1")
    .pip_install("uv")
    .add_local_file(REPO / "pyproject.toml", f"{W}/pyproject.toml", copy=True)
    .add_local_file(REPO / "uv.lock", f"{W}/uv.lock", copy=True)
    .run_commands(f"cd {W} && uv sync --frozen --no-install-project --extra policy")
    .env(
        {
            "MUJOCO_GL": "osmesa",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": W,
            "RC_SAFETY_STOP": "enforce",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "JOINT_POSE_FIT_WORKERS": "6",
            "CHANCE_SAMPLE_WORKERS": "6",
            "RC_PACK_DIR": f"{W}/out/contestant_pack_latest/reality-check-practice",
        }
    )
    .add_local_dir(
        REPO / "out/contestant_pack_latest/reality-check-practice",
        f"{W}/out/contestant_pack_latest/reality-check-practice",
        ignore=IGNORE,
    )
    .add_local_dir(
        REPO / "out/symskill_evals/evals/tasks", f"{W}/out/symskill_evals/evals/tasks", ignore=IGNORE
    )
    .add_local_dir(MODELS, f"{W}/out/perception_models", ignore=IGNORE)
    .add_local_dir(WEIGHTS, "/root/" + str(WEIGHTS.relative_to(Path.home())))
    .add_local_dir(REPO / "assets", f"{W}/assets", ignore=IGNORE)
    .add_local_dir(REPO / "sim", f"{W}/sim", ignore=IGNORE)
    .add_local_dir(REPO / "evals", f"{W}/evals", ignore=IGNORE)
    .add_local_dir(REPO / "brain", f"{W}/brain", ignore=IGNORE)
    .add_local_dir(REPO / "scripts", f"{W}/scripts", ignore=IGNORE)
    .add_local_dir(REPO / "tools", f"{W}/tools", ignore=[*IGNORE, "**/node_modules"])
)
app = modal.App("trackc-table", image=image)


@app.function(
    gpu=["L40S", "H100", "A100"],
    cpu=6.0,
    memory=24576,
    max_containers=10,
    timeout=1020,
    retries=0,
)
def episode(
    mode: str,
    name: str,
    spec: str,
    seed: int,
    episode_seconds: float,
    extra_env: dict[str, str] | None = None,
) -> dict:
    py = f"{W}/.venv/bin/python"
    t = time.time()
    out = Path("/tmp/episodes")
    shutil.rmtree(out, ignore_errors=True)
    chk = subprocess.run(
        [
            py,
            "-c",
            (
                "import sys\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "import torch\n"
                "assert torch.cuda.is_available(), 'CUDA unavailable in Modal container'\n"
                "_ = torch.zeros(1, device='cuda')\n"
                "from brain.symskill import cell\n"
                "cell.import_engine()\n"
                "from rc_engine.tasks.tabletop import TabletopEnv\n"
                "from brain.perception.arm_reference import ArmReference\n"
                "task = cell.load_task_spec(Path(sys.argv[1]))\n"
                "env = TabletopEnv(task)\n"
                "env.render = True\n"
                "r = ArmReference()\n"
                "try:\n"
                "  obs = env.reset(int(sys.argv[2]), {'profile': 'public'})\n"
                "  for v in ('wrist', 'left', 'right'):\n"
                "    im = obs.images[v]\n"
                "    assert im.shape == (360, 640, 3) and np.isfinite(im).all() and float(im.std()) > 2.0, f'Env RGB preflight invalid for {v}: std={float(im.std()):.3f}'\n"
                "  for v in ('left', 'right', 'wrist'):\n"
                "    d, t = r.render(v, r.nominal)\n"
                "    assert d.shape == (360, 640) and t.shape == (360, 640) and np.isfinite(d).all() and float(d.max()) > 0.0, f'ArmReference EGL preflight invalid for {v}'\n"
                "  obs2 = env._obs()\n"
                "  assert float(obs2.images['wrist'].std()) > 2.0, 'Env RGB corrupted after dual EGL context'\n"
                "  conv = torch.nn.Conv2d(3, 16, 3, padding=1).cuda()\n"
                "  x = torch.from_numpy(obs2.images['wrist']).permute(2, 0, 1).unsqueeze(0).float().cuda()\n"
                "  y = conv(x)\n"
                "  assert torch.isfinite(y).all()\n"
                "  torch.cuda.synchronize()\n"
                "  obs3 = env._obs()\n"
                "  assert float(obs3.images['wrist'].std()) > 2.0, 'Env RGB corrupted after CUDA+EGL'\n"
                "finally:\n"
                "  r.close()\n"
                "  env.close()\n"
            ),
            spec,
            str(seed),
        ],
        cwd=W,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if chk.returncode != 0:
        raise RuntimeError(
            f"Modal host failed EGL depth preflight (retrying on fresh H100): {chk.stderr[-400:]}"
        )
    if mode == "camera_perturbed":
        ep_id = f"{name}_seed{seed}"
        cmd = [
            py,
            "scripts/record_episode.py",
            "--spec",
            spec,
            "--seed",
            str(seed),
            "--perturb-cameras",
            "--episode-seconds",
            str(episode_seconds),
            "--out",
            str(out),
            "--episode-id",
            ep_id,
        ]
    else:
        cmd = [
            py,
            "scripts/symskill_hybrid_eval.py",
            "--spec",
            spec,
            "--seed",
            str(seed),
            "--episode-seconds",
            str(episode_seconds),
        ]
    sub_env = os.environ.copy()
    if extra_env:
        sub_env.update(extra_env)
    p = subprocess.run(cmd, cwd=W, env=sub_env, capture_output=True, text=True, timeout=900, check=False)
    if mode == "camera_perturbed":
        rp = out / ep_id / "result.json"
        data = (
            json.loads(rp.read_text())
            if rp.exists()
            else {"success": False, "failure": f"record rc {p.returncode}"}
        )
        if "EGL render corruption" in str(data.get("failure") or ""):
            raise RuntimeError(
                f"Modal host hit EGL render corruption (retrying on fresh H100): {data.get('failure')}"
            )
    else:
        try:
            data = json.loads(p.stdout)
        except ValueError:
            data = {"success": False, "failure": f"runner rc {p.returncode} / invalid json"}
    data.update(runner_wall_s=round(time.time() - t, 1), mode=mode, case=name, seed=seed)
    buf = io.BytesIO()
    if out.exists():
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(out, arcname=".")
    return {
        "data": data,
        "log": (p.stdout if mode == "camera_perturbed" else "") + p.stderr,
        "episodes_tgz": buf.getvalue(),
    }


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@app.local_entrypoint()
def main(
    out: str,
    cases: str = "",
    seeds: str = "1000-1002",
    modes: str = "camera_perturbed",
    episode_seconds: float = 180.0,
    keyframes: bool = True,
    all_keyframes: bool = False,
    dq_cbf_qp: bool = False,
):
    sys.path.insert(0, str(REPO / "scripts"))
    from symskill_table_run import DEFAULT_CASES

    specs = dict(DEFAULT_CASES)
    for p_task in (REPO / "out/symskill_evals/evals/tasks").rglob("*.json"):
        specs.setdefault(p_task.stem, str(p_task.relative_to(REPO)))
    wanted = []
    for item in [c for c in cases.split(",") if c] or list(specs):
        name, _, s = item.partition(":")
        if name not in specs:
            raise SystemExit(f"unknown case {name!r}")
        wanted += [(name, sd) for sd in (_seeds(s) if s else _seeds(seeds))]
    outdir = Path(out).resolve()
    rec = outdir / "episodes"
    rec.mkdir(parents=True, exist_ok=True)
    extra_env = {"RC_DQ_CBF_QP": "1"} if dq_cbf_qp else None
    jobs = []
    for mode in modes.split(","):
        (outdir / mode).mkdir(exist_ok=True)
        jobs += [
            (mode, n, specs[n], sd, episode_seconds, extra_env)
            for n, sd in wanted
            if not (outdir / mode / f"{n}_{sd}.json").exists()
        ]
    print(f"{len(jobs)} episodes -> {outdir} (all in parallel)", flush=True)
    t0 = time.time()
    for i, (job, r) in enumerate(
        zip(jobs, episode.starmap(jobs, order_outputs=True, return_exceptions=True), strict=False)
    ):
        if isinstance(r, Exception):
            mode_j, name_j, _spec_j, seed_j, _ep_sec_j, _env_j = job
            stem = outdir / mode_j / f"{name_j}_{seed_j}"
            d = {
                "success": False,
                "symbolic_success": False,
                "failure": f"container_error: {r!r}",
                "runner_wall_s": round(time.time() - t0, 1),
                "mode": mode_j,
                "case": name_j,
                "seed": seed_j,
            }
            stem.with_suffix(".json").write_text(json.dumps(d, indent=1, default=str))
            stem.with_suffix(".err").write_text(repr(r))
            print(
                f"{i + 1:3d}/{len(jobs)} {mode_j:16s} {name_j:32s} {seed_j} CONTAINER_ERROR: {r!r}",
                flush=True,
            )
            continue
        d = r["data"]
        stem = outdir / d["mode"] / f"{d['case']}_{d['seed']}"
        stem.with_suffix(".json").write_text(json.dumps(d, indent=1, default=str))
        stem.with_suffix(".err").write_text(r["log"])
        if r["episodes_tgz"]:
            with tarfile.open(fileobj=io.BytesIO(r["episodes_tgz"]), mode="r:gz") as tf:
                tf.extractall(rec, filter="data")
        print(
            f"{i + 1:3d}/{len(jobs)} {d['mode']:16s} {d['case']:32s} {d['seed']} ok={d.get('success')!s:5s} "
            f"sym={d.get('symbolic_success')!s:5s} wall={d['runner_wall_s']:6.0f}s fail={d.get('failure')}",
            flush=True,
        )
    print(f"Table finished in {time.time() - t0:.0f}s", flush=True)
    h = ["uv", "run", "--with", "playwright", "python", "scripts/episode_health.py", str(rec)]
    kf_args = (["--keyframes"] + ([] if all_keyframes else ["--failed-only"])) if keyframes else []
    subprocess.run(h + kf_args, cwd=REPO, check=False)
