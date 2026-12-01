"""One bounded Isaac 6.2 RTX replay of the offline held-target survey; no device access."""

import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zipfile

import modal

ROOT=Path(__file__).resolve().parents[1]
app=modal.App("rcb-surveyed-target")
image=None
if modal.is_local():
    # The dashboard image also mounts real venue photographs and submission code.
    # This survey needs only the official cell and robot geometry.
    image=(modal.Image.from_registry("nvcr.io/nvidia/isaac-sim:6.2.0",add_python="3.12")
           .entrypoint([]).uv_pip_install("uv")
           .run_commands("uv pip install --python /isaac-sim/kit/python/bin/python3 xacro trimesh pyyaml pillow scipy")
           .env(dict(ACCEPT_EULA="Y",OMNI_KIT_ACCEPT_EULA="YES",PRIVACY_CONSENT="N",PYTHONPATH="/workspace",
                     NVIDIA_DRIVER_CAPABILITIES="all"))
           .add_local_dir(ROOT/"sim","/workspace/sim",ignore=["**/__pycache__/**"])
           .add_local_dir(ROOT/"assets/official","/workspace/baked_official")
           .add_local_dir(ROOT/"assets/robot/ur_description","/workspace/assets/robot/ur_description",ignore=[".git/**"])
           .add_local_dir(ROOT/"assets/robot/ros2_robotiq_gripper","/workspace/assets/robot/ros2_robotiq_gripper",ignore=[".git/**"])
           .add_local_file(ROOT/"scripts/perception_target_rtx.py","/workspace/target_rtx.py"))


@app.function(image=image,gpu="L40S",memory=32768,timeout=1150,retries=0,max_containers=1,serialized=True)
def render(spec):
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        (work/"spec.json").write_text(json.dumps(spec))
        subprocess.run(["/isaac-sim/python.sh","/workspace/target_rtx.py",tmp],cwd="/workspace",check=True)
        archive=io.BytesIO()
        with zipfile.ZipFile(archive,"w") as z:
            for p in work.iterdir():
                if p.name!="spec.json": z.write(p,p.name)
        return archive.getvalue()


@app.local_entrypoint()
def main(out: str):
    import cv2
    import numpy as np

    from brain.perception.held_target import HOME, OFFSETS_DEG, faces
    from brain.perception.keypoint_observations import Keypoints, fixture_points
    from scripts.perception_target_capture import solve, validate

    dest=Path(out)
    dest.mkdir(parents=True,exist_ok=False)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    spec=dict(poses=(HOME+np.deg2rad(OFFSETS_DEG)).tolist(),corners={k:v.tolist() for k,v in faces().items()},
              bits={k:cv2.aruco.generateImageMarker(dictionary,k,6).tolist() for k in faces()})
    with zipfile.ZipFile(io.BytesIO(render.remote(spec))) as z:
        for key in z.namelist():
            if key!=Path(key).name: raise ValueError("unexpected archive path")
            (dest/key).write_bytes(z.read(key))
    data=json.loads((dest/"capture.json").read_text())
    kp=Keypoints(ROOT/"out/perception_models/keypoint_net")
    points=fixture_points(json.loads((ROOT/"assets/official/fixture/fixture_v3.json").read_text()))
    for placement in data["fixture_contact"]:
        for obs in placement["views"].values():
            img=cv2.imread(str(dest/obs.pop("image")))
            uv,_,_=kp(img[:,:,::-1].copy())
            obs.update(uv=uv.tolist(),xyz_fixture=points.tolist())
    (dest/"capture.json").write_text(json.dumps(data))
    fit=solve(dest)
    fit["independent"]=validate(fit,json.loads((dest/"withheld.json").read_text()))
    (dest/"score.json").write_text(json.dumps(fit,indent=2,allow_nan=False))
