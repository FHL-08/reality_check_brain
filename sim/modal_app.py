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

# Persistent volumes for Kit/RTX shader caches (~15s warm boot vs ~100s cold) & robot assets
cache_vol = modal.Volume.from_name("rcb-isaac-cache", create_if_missing=True)
assets_vol = modal.Volume.from_name("rcb-assets", create_if_missing=True)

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
        "'trimesh>=4.4' 'pillow>=10.0' 'scipy>=1.13' 'xacro>=2.0' 'pyyaml>=6.0' 'opencv-python-headless>=4.9'",
    )
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "N",
        "PYTHONUNBUFFERED": "1",
        "XDG_CACHE_HOME": "/vol/cache/xdg",
    })
    .add_local_dir(REPO_ROOT / "sim", remote_path="/workspace/sim")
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
