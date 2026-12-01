"""DA3METRIC-LARGE optical-axis depth for every view of the round-5 calibration and holdout scenes.

One L40S container loads the network once and maps over scene chunks; it returns float16 depth
per frame plus per-frame latency and peak VRAM. Scale recovery and scoring run locally on CPU.

uv run --frozen modal run -m scripts.modal_perception_depth --out out/perception_calibration/round6/da3
"""

import io
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("calibration", "rtx", "mujoco", "held")
SOURCES = ("rtx", "isaac", "held", "pose_holdout", "mujoco")
app = modal.App("rcb-round6-depth")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libglib2.0-0")
         .uv_pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu124")
         .uv_pip_install("numpy<2.3", "opencv-python-headless==4.10.0.84", "safetensors==0.4.5",
                         "huggingface_hub==0.26.2", "einops==0.8.0", "omegaconf==2.3.0", "addict==2.4.0",
                         "imageio==2.36.0", "pillow")
         .uv_pip_install("depth-anything-3==0.1.1", extra_options="--no-deps")
         .env(dict(PYTHONPATH="/work"))
         .workdir("/work"))
if modal.is_local():
    image = (image.add_local_file(ROOT/"brain/perception/metric_depth.py", "/work/metric_depth.py")
                  .add_local_file(ROOT/"brain/perception/exposure.py", "/work/exposure.py"))
    for k in SOURCES:
        image = image.add_local_dir(ROOT/f"out/perception_{k}", f"/work/out/perception_{k}",
                                    ignore=[f"**/*_{i}_{v}.npz" for i in (1, 2) for v in ("left", "right", "wrist")] + ["**/*.json"])
def key(name):
    """Depth file name: source directory and frame stem (RTX and MuJoCo share stems)."""
    return f"{Path(name).parent.name}__{Path(name).stem}"


vol = modal.Volume.from_name("rcb-da3-weights", create_if_missing=True)


@app.cls(image=image, gpu="L40S", timeout=1500, max_containers=1, volumes={"/vol": vol})
class Depth:
    @modal.enter()
    def load(self):
        import time
        import torch
        from huggingface_hub import hf_hub_download
        from metric_depth import MODEL, REVISION, MetricDepth
        t = time.time()
        path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION, cache_dir="/vol/hf")
        vol.commit()
        self.net = MetricDepth(Path(path), "cuda")
        torch.cuda.synchronize()
        self.load_s = time.time() - t
        print(f"DA3 loaded {self.load_s:.1f}s", flush=True)

    @modal.method()
    def run(self, names):
        import time
        import numpy as np
        import torch
        from exposure import stored_intrinsics
        out = io.BytesIO(); maps = {}; timing = []
        for name in names:
            with np.load(f"/work/{name}") as f:
                rgb, K = f["rgb"], stored_intrinsics(f)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
            z = self.net.predict(rgb, K)
            torch.cuda.synchronize()
            timing.append((time.perf_counter() - t, torch.cuda.max_memory_allocated()/2**20))
            maps[key(name)] = z.astype(np.float16)
        np.savez_compressed(out, **maps)
        print(f"chunk {len(names)} frames, median {1000*np.median([a for a, _ in timing]):.0f} ms", flush=True)
        return out.getvalue(), timing, self.load_s


@app.local_entrypoint()
def main(out: str, limit: int = 0, chunk: int = 60):
    import numpy as np
    from scripts.perception_round5_eval import scenes
    root = ROOT/out
    root.mkdir(parents=True, exist_ok=True)
    names = [str(q.with_name(q.name.removesuffix("left.npz") + v + ".npz").relative_to(ROOT))
             for s, q in scenes() if s in SPLITS for v in ("left", "right", "wrist")]
    names = [n for n in names if not (root/(key(n) + ".npy")).exists()]
    if limit:
        names = names[:limit]
    print(f"{len(names)} frames", flush=True)
    timing = []
    depth = Depth()
    for blob, t, load_s in depth.run.map([names[i:i + chunk] for i in range(0, len(names), chunk)]):
        with np.load(io.BytesIO(blob)) as f:
            for k in f.files:
                np.save(root/f"{k}.npy", f[k])
        timing += t
    t = np.array(timing)
    stats = dict(frames=len(t), load_s=load_s, latency_ms_median=float(1000*np.median(t[:, 0])),
                 latency_ms_p90=float(1000*np.quantile(t[:, 0], .9)), peak_vram_mib=float(t[:, 1].max()))
    (root/f"timing_{len(t)}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
