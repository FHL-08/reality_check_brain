"""Modal GPU runner for the UR12e + Robotiq 2F-140 + Wrist Camera Isaac Sim environment.

Default GPU: L40S (RT cores, great value for dev/rendering/dashboard).
Override with `RCB_GPU=RTX-PRO-6000` for high-throughput parallel RL.

Commands:
  # 1. Headless smoke test (builds image once, renders hero/overhead/wrist PNGs -> out/smoke/)
  uv run --with modal modal run sim/modal_app.py::smoke

  # 2. Live interactive web dashboard (opens a public HTTPS URL for your browser)
  uv run --with modal modal serve sim/modal_app.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
_GPU_ENV = os.environ.get("RCB_GPU")
GPU_TYPE: str | list[str] = _GPU_ENV if _GPU_ENV else ["L40S", "RTX-PRO-6000", "A10G", "L4"]

app = modal.App("reality-check-brain-sim")

# Persistent volumes for Kit/RTX shader caches (~15s warm boot vs ~100s cold), robot assets,
# and the shared `reality-check-isaac-cache` volume holding `projectsim/simready-hardware` (3D rooms + USD fasteners)
cache_vol = modal.Volume.from_name("rcb-isaac-cache", create_if_missing=True)
assets_vol = modal.Volume.from_name("rcb-assets", create_if_missing=True)
simready_vol = modal.Volume.from_name("reality-check-isaac-cache", create_if_missing=True)

ISAAC_PY = "/isaac-sim/python.sh"

isaac_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/isaac-sim:6.2.0",
        add_python="3.12",
    )
    .entrypoint([])
    .apt_install("git", "curl", "ca-certificates", "vulkan-tools")
    .run_commands(
        "/isaac-sim/python.sh -m pip install --no-cache-dir "
        "'trimesh>=4.4' 'pillow>=10.0' 'scipy>=1.13' 'xacro>=2.0' 'pyyaml>=6.0' 'safetensors>=0.4' "
        "'opencv-python-headless>=4.9' 'osqp>=0.6.7' 'clarabel>=0.9' 'cvxpy>=1.6' 'scikit-learn>=1.5' "
        "'onnxruntime>=1.19' 'httpx>=0.27' 'fastapi>=0.115' 'uvicorn[standard]>=0.32' 'websockets>=13.0'",
    )
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "N",
        "PYTHONUNBUFFERED": "1",
        "XDG_CACHE_HOME": "/vol/cache/xdg",
        "SIMREADY_HARDWARE_DIR": "/cache/simready_hardware",
        "RCB_VLM_ENDPOINT": "https://fhl-08--reality-check-brain-vlm-qwen3vlserver-web.us-east.modal.run",
    })
    .add_local_dir(REPO_ROOT / "sim", remote_path="/workspace/sim")
    .add_local_dir(REPO_ROOT / "brain", remote_path="/workspace/brain")
    .add_local_dir(REPO_ROOT / "assets" / "models", remote_path="/workspace/baked_models")
    .add_local_dir(REPO_ROOT / "assets" / "official", remote_path="/workspace/baked_official")
    .add_local_dir(REPO_ROOT / "assets" / "rc_cell", remote_path="/workspace/baked_rc_cell")
    .add_local_dir(REPO_ROOT / "submission", remote_path="/workspace/submission")
    .add_local_dir(
        REPO_ROOT / "contestant_pack" / "reality-check-practice" / "starter" / "rc_sdk",
        remote_path="/workspace/rc_sdk_pkg",
    )
    .add_local_dir(REPO_ROOT / "environment_images", remote_path="/workspace/environment_images")
)

vggt_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git", "libgl1", "libegl1", "libx11-6", "libglib2.0-0", "libgomp1",
        "libusb-1.0-0", "libxrender1", "libxi6", "libxcursor1", "libxrandr2", "libxinerama1",
    )
    .pip_install(
        "torch>=2.4",
        "torchvision>=0.19",
        "huggingface_hub>=0.25",
        "numpy>=1.26,<2.0",
        "pillow>=10.0",
        "opencv-python-headless>=4.9",
        "open3d>=0.18",
        "einops",
        "safetensors",
        "git+https://github.com/facebookresearch/vggt.git",
    )
    .run_commands("python -c 'import open3d, torch, torchvision, vggt; print(\"VGGT_ENV_OK\")'")
    .env({"HF_HOME": "/vol/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO_ROOT / "sim", remote_path="/workspace/sim")
    .add_local_dir(REPO_ROOT / "environment_images", remote_path="/workspace/environment_images")
)


@app.function(
    image=vggt_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=900,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
def run_vggt_gpu() -> dict:
    """Run facebook/VGGT-1B on environment_images/ (sans humans & wires) -> /workspace/assets/generated/vggt/vggt_room.ply."""
    import sys
    sys.path.insert(0, "/workspace")
    from sim.assets.vggt_reconstruct import run_vggt_reconstruction

    meta = run_vggt_reconstruction(
        env_dir=Path("/workspace/environment_images"),
        out_dir=Path("/workspace/assets/generated/vggt"),
    )
    cache_vol.commit()
    assets_vol.commit()
    return meta


gsplat_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "libgomp1", "ninja-build")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "huggingface_hub>=0.25",
        "numpy>=1.26,<2.0",
        "pillow>=10.0",
        "opencv-python-headless>=4.9",
        "einops",
        "safetensors",
        "gsplat>=1.4.0",
        "git+https://github.com/facebookresearch/vggt.git",
        extra_index_url="https://docs.gsplat.studio/whl/pt24cu124",
    )
    .env({"HF_HOME": "/vol/cache/hf", "PYTHONUNBUFFERED": "1", "TORCH_CUDA_ARCH_LIST": "8.9;9.0"})
    .add_local_dir(REPO_ROOT / "sim", remote_path="/workspace/sim")
    .add_local_dir(REPO_ROOT / "environment_images", remote_path="/workspace/environment_images")
)


@app.function(
    image=gsplat_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=900,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
def run_vggt_gsplat_gpu() -> dict:
    """Run VGGT-1B -> high-fidelity 3D Gaussian Splat (`gsplat`) -> /workspace/assets/generated/vggt/room_splat.pt."""
    import sys
    sys.path.insert(0, "/workspace")
    from sim.assets.vggt_gsplat import train_vggt_gsplat

    meta = train_vggt_gsplat(
        env_dir=Path("/workspace/environment_images"),
        out_dir=Path("/workspace/assets/generated/vggt"),
    )
    cache_vol.commit()
    assets_vol.commit()
    return meta


@app.function(
    image=isaac_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=900,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
def run_smoke_gpu() -> dict[str, bytes]:
    """Run headless GPU smoke test and return rendered PNGs + telemetry JSON."""
    out_dir = Path("/tmp/smoke_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ISAAC_PY, "-m", "sim.dashboard.server", "--smoke", "--out", str(out_dir)]
    subprocess.run(cmd, cwd="/workspace", check=True)
    cache_vol.commit()
    assets_vol.commit()

    results: dict[str, bytes] = {}
    for fname in ("hero.png", "overhead.png", "wrist.png", "telemetry.json"):
        p = out_dir / fname
        if p.exists():
            results[fname] = p.read_bytes()
    if "hero.png" not in results:
        raise RuntimeError(f"Smoke test did not produce hero.png; got {list(results)}")
    return results


@app.function(
    image=isaac_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=3600,
    scaledown_window=600,
    max_containers=1,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
@modal.web_server(port=8030, startup_timeout=300)
def dashboard():
    """Start the live interactive multi-camera Isaac Sim dashboard on port 8030."""
    subprocess.Popen(
        [ISAAC_PY, "-m", "sim.dashboard.server", "--host", "0.0.0.0", "--port", "8030", "--aa", "3"],
        cwd="/workspace",
    )


@app.function(
    image=isaac_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=3600,
    scaledown_window=600,
    max_containers=1,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
@modal.web_server(port=8030, startup_timeout=300)
def brain_studio():
    """Live zero-cheat Isaac Sim 6.2 PhysX + AutonomousPipeline Three.js Studio on port 8030."""
    subprocess.Popen(
        [
            ISAAC_PY,
            "-m",
            "sim.dashboard.isaac_brain_server",
            "--host",
            "0.0.0.0",
            "--port",
            "8030",
            "--aa",
            "3",
            "--perception-mode",
            "multicam",
        ],
        cwd="/workspace",
    )


@app.function(
    image=isaac_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=1800,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol},
)
def run_isaac_qualify_gpu(
    tasks: str = "pub_1_sort_tray,pub_2_hex_pocket",
    perception_mode: str = "multicam",
    max_sim_s: float = 26.0,
) -> dict[str, bytes]:
    """Run headless zero-cheat Isaac Sim 6.2 PhysX qualification and return report.json + RTX PNGs."""
    out_dir = Path("/tmp/isaac_qualify")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        ISAAC_PY,
        "-m",
        "sim.dashboard.isaac_brain_server",
        "--qualify",
        "--out",
        str(out_dir),
        "--perception-mode",
        perception_mode,
        "--max-sim-s",
        str(max_sim_s),
    ]
    if tasks:
        cmd.extend(["--tasks", tasks])
    subprocess.run(cmd, cwd="/workspace", check=True)
    cache_vol.commit()
    assets_vol.commit()

    results: dict[str, bytes] = {}
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            results[p.name] = p.read_bytes()
    if "report.json" not in results:
        raise RuntimeError(f"Isaac Sim qualification did not produce report.json; got {list(results)}")
    return results


@app.function(
    image=isaac_image,
    gpu=GPU_TYPE,
    cpu=8.0,
    memory=32768,
    timeout=1800,
    volumes={"/vol/cache": cache_vol, "/workspace/assets": assets_vol, "/cache": simready_vol},
)
def run_official_isaac_gpu(
    task: str = "bolt_to_tray",
    room: str | None = None,
    seed: int = 42,
    steps: int = 160,
    use_flux3_goal: bool = False,
) -> dict[str, bytes]:
    """Run the full `reality_check_learn` SimReady 3D room + USD hardware cell in NVIDIA Isaac Sim 6.2 PhysX."""
    out_dir = Path("/tmp/official_isaac")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        ISAAC_PY,
        "-m",
        "sim.dashboard.official_isaac_runner",
        "--task",
        task,
        "--seed",
        str(seed),
        "--steps",
        str(steps),
        "--out",
        str(out_dir),
    ]
    if room:
        cmd.extend(["--room", room])
    if use_flux3_goal:
        cmd.append("--use-flux3-goal")
    subprocess.run(cmd, cwd="/workspace", check=True)
    cache_vol.commit()
    assets_vol.commit()

    results: dict[str, bytes] = {}
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            results[p.name] = p.read_bytes()
    if "report.json" not in results:
        raise RuntimeError(f"Official Isaac Sim run did not produce report.json; got {list(results)}")
    return results


@app.local_entrypoint()
def official_eval(
    task: str = "bolt_to_tray",
    room: str | None = None,
    seed: int = 42,
    steps: int = 160,
    use_flux3_goal: bool = False,
):
    """Run the full `reality_check_learn` SimReady cell in NVIDIA Isaac Sim 6.2 PhysX -> `out/official_isaac/<task>_s<seed>/`."""
    out_dir = REPO_ROOT / "out" / "official_isaac" / f"{task}_{room or 'default'}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_official_isaac_gpu.remote(
        task=task,
        room=room,
        seed=seed,
        steps=steps,
        use_flux3_goal=use_flux3_goal,
    )
    for fname, data in results.items():
        (out_dir / fname).write_bytes(data)
        print(f"Saved {out_dir / fname} ({len(data):,} bytes)")
    if "report.json" in results:
        print(f"\n=== OFFICIAL ISAAC SIM 6.2 PHYSX REPORT ({task} room={room or 'default'} seed={seed}) ===")
        print(results["report.json"].decode("utf-8"))


@app.local_entrypoint()
def qualify(
    tasks: str = "pub_1_sort_tray,pub_2_hex_pocket",
    perception_mode: str = "multicam",
    max_sim_s: float = 26.0,
):
    """Run zero-cheat Isaac Sim 6.2 PhysX qualification on Modal GPU and save outputs to `out/isaac_qualify/`."""
    out_dir = REPO_ROOT / "out" / "isaac_qualify"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_isaac_qualify_gpu.remote(
        tasks=tasks,
        perception_mode=perception_mode,
        max_sim_s=max_sim_s,
    )
    for fname, data in results.items():
        (out_dir / fname).write_bytes(data)
        print(f"Saved {out_dir / fname} ({len(data):,} bytes)")
    if "report.json" in results:
        print("\n=== ISAAC SIM 6.2 PHYSX QUALIFICATION REPORT ===")
        print(results["report.json"].decode("utf-8"))


@app.local_entrypoint()
def reconstruct_splat():
    """Train high-fidelity 3D Gaussian Splat from VGGT-1B on Modal L40S."""
    meta = run_vggt_gsplat_gpu.remote()
    print("VGGT -> 3DGS complete:", meta)


@app.local_entrypoint()
def reconstruct():
    """Run VGGT 3D room reconstruction on Modal L40S and store vggt_room.ply on the shared Volume."""
    meta = run_vggt_gpu.remote()
    print("VGGT reconstruction complete:", meta)


@app.local_entrypoint()
def smoke():
    """Run the remote GPU smoke test and save rendered images locally to `out/smoke/`."""
    out_dir = REPO_ROOT / "out" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_smoke_gpu.remote()
    for fname, data in results.items():
        (out_dir / fname).write_bytes(data)
        print(f"Saved {out_dir / fname} ({len(data):,} bytes)")
