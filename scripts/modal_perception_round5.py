"""Bounded CPU capture of the round-5 splits. Raw records only; the measurement model is fitted locally.

uv run --frozen python -m scripts.perception_round5_eval detection OUT
uv run --frozen modal run -m scripts.modal_perception_round5 --out OUT [--limit N] [--chunks K]
uv run --frozen python -m scripts.perception_round5_eval fit OUT
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import modal

ROOT=Path(__file__).resolve().parents[1]
app=modal.App("rcb-round5-measurements")
image=(modal.Image.debian_slim(python_version="3.12")
       .apt_install("libgomp1","libosmesa6","libgl1")
       .uv_pip_install("torch==2.15.0","torchvision==0.29.2",index_url="https://download.pytorch.org/whl/cpu")
       .uv_pip_install("numpy==2.5.5","timm==1.0.31","mujoco==4.0.1","scipy==1.18.1","opencv-python-headless==5.1.0.95",
                       "safetensors==0.8.0","trimesh==5.2.2","pillow")
       .env(dict(PYTHONPATH="/work:/work/engine",MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa",OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",LP_NUM_THREADS="1",CUDA_VISIBLE_DEVICES=""))
       .run_commands("python -c 'import mujoco; m=mujoco.MjModel.from_xml_string(\"<mujoco/>\"); r=mujoco.Renderer(m); r.close()'")
       .workdir("/work"))
if modal.is_local():
    for source,dest in [("brain","brain"),("assets/official","assets/official"),
                        ("contestant_pack/reality-check-practice/engine/rc_engine","engine/rc_engine"),
                        ("scripts","scripts"),*[(f"out/perception_{k}",f"out/perception_{k}") for k in
                         ("models","pose_training","pose_holdout","isaac","mujoco","rtx","held")]]:
        image=image.add_local_dir(ROOT/source,"/work/"+dest,ignore=["**/__pycache__/**","**/*_2_*.npz"])


@app.function(image=image,cpu=2,memory=6144,timeout=2400,retries=0)
def capture_chunk(items,detection):
    from brain.perception.multicam_fusion import MultiCamPerception
    from brain.perception.pose_distribution import install
    from scripts.perception_round5_eval import capture
    install(dict(detection=detection))
    t=time.time()
    scene=MultiCamPerception(Path("/work/out/perception_models"),Path("/work/assets/official"))
    print(f"scene ready {time.time()-t:.1f}s",flush=True)
    out=[]
    try:
        with TemporaryDirectory() as work:
            for split,name in items:
                t=time.time()
                capture(scene,Path("/work")/name,Path(work),split)
                stem=Path(name).stem; folder=Path(work)/split
                out.append((split,stem,(folder/f"{stem}.json").read_text(),(folder/f"{stem}.npz").read_bytes()))
                print(f"{split} {stem} {time.time()-t:.1f}s",flush=True)
    finally:
        scene.close()
    return out


@app.local_entrypoint()
def main(out:str,limit:int=0,chunks:int=6,splits:str=""):
    from scripts.perception_round5_eval import scenes
    root=ROOT/out
    detection=json.loads((root/"detection.json").read_text())
    wanted=set(splits.split(",")) if splits else None
    items=[(s,str(p.relative_to(ROOT))) for s,p in scenes() if wanted is None or s in wanted]
    done={(p.parent.name,p.stem) for p in root.glob("*/*.json")}
    items=[(s,n) for s,n in items if (s,Path(n).stem) not in done]
    if limit: items=items[:limit]
    print(f"{len(items)} scenes to capture ({len(done)} already saved)",flush=True)
    groups=[items[i::chunks] for i in range(min(chunks,len(items)))]
    n=0
    for result in capture_chunk.map(groups,kwargs=dict(detection=detection)):
        for split,stem,row,npz in result:
            (root/split).mkdir(exist_ok=True)
            (root/split/f"{stem}.json").write_text(row)
            (root/split/f"{stem}.npz").write_bytes(npz)
            n+=1
    print(f"saved {n}/{len(items)} scene rows under {root}",flush=True)
