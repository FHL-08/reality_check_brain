"""Real-frame pilot: one learned part hypothesis per view. No instance GT or success labels.

Run after calibration. Sends selected full RGB frames to the evaluation GPU, not the dataset.
The absence of a real instance mask precludes applying the mask-conditioned covariance.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import modal

from scripts.modal_foundationpose_spike import image, vol

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rcb-perception-real-pose")


@app.function(
    image=image.add_local_file(
        ROOT / "scripts/modal_foundationpose_spike.py", "/root/scripts/modal_foundationpose_spike.py"
    ),
    volumes={"/vol": vol},
    gpu="A100-40GB",
    timeout=900,
)
def refine(records):
    import sys

    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    sys.path[:0] = ["/work", "/opt/FoundationPose"]
    import nvdiffrast.torch as dr
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

    from brain.perception.foundation_pose_adapter import FoundationPoseAdapter

    weights = Path("/opt/FoundationPose/weights")
    if not weights.exists():
        weights.symlink_to("/vol/foundationpose_weights")
    models, rows = {}, []
    ctx, scorer, refiner = dr.RasterizeCudaContext(), ScorePredictor(), PoseRefinePredictor()
    for payload in records:
        with np.load(io.BytesIO(payload)) as f:
            pid = str(f["part"])
            if pid not in models:
                mesh = trimesh.load_mesh(f"/work/fasteners/{pid}.obj", process=False)
                models[pid] = FoundationPose(
                    model_pts=mesh.vertices,
                    model_normals=mesh.vertex_normals,
                    mesh=mesh,
                    refiner=refiner,
                    scorer=scorer,
                    glctx=ctx,
                    debug=0,
                )
            r = Rotation.create_group("I").as_matrix()
            init = np.tile(np.eye(4), (len(r), 1, 1))
            init[:, :3, :3] = r
            uv = f["uv"]
            u, v = np.rint(uv).astype(int)
            if not (0 <= u < f["rgb"].shape[1] and 0 <= v < f["rgb"].shape[0]):
                raise ValueError(f"decoded keypoint lies off image: {uv}")
            init[:, :3, 3] = np.linalg.solve(f["K"], [*uv, 1]) * f["z"][v, u]
            T, s = FoundationPoseAdapter.refine_and_score(models[pid], f["rgb"], f["z"], f["K"], init)
            rows.append(
                {
                    "episode": int(f["episode"]),
                    "frame": int(f["frame"]),
                    "view": str(f["view"]),
                    "part": pid,
                    "detector_score": float(f["prob"]),
                    "uv": uv.tolist(),
                    "score": s,
                    "T_cam_obj": T.tolist(),
                    "T_world_obj": (f["T_wc"] @ T).tolist(),
                }
            )
    return rows


@app.local_entrypoint()
def main():
    import numpy as np
    from huggingface_hub import hf_hub_download

    from brain.perception.arm_reference import ArmReference
    from brain.perception.keypoint_observations import Keypoints
    from brain.perception.metric_depth import MODEL, REVISION, MetricDepth
    from scripts.modal_perception_calibration import real_frames

    fit = json.loads((ROOT / "out/perception_calibration/real.json").read_text())["fit"]
    depth = MetricDepth(hf_hub_download(MODEL, "model.safetensors", revision=REVISION), "cpu")
    kp = Keypoints(ROOT / "out/perception_models/keypoint_net")
    ref = ArmReference()
    records = []
    try:
        for ep, i, state, images in real_frames([fit["test"]], 3):
            ref.set_joints(state[:6], float(state[6]))
            for view, rgb in images.items():
                K, fk = ref.camera(view)
                T = fk if view == "wrist" else fit["T_wc"][view]
                _, _, (pid, uv, prob) = kp(rgb)
                z = depth.predict(rgb, K) * fit["scales"][view]
                buf = io.BytesIO()
                np.savez_compressed(
                    buf, episode=ep, frame=i, view=view, part=pid, prob=prob, uv=uv, rgb=rgb, K=K, T_wc=T, z=z
                )
                records.append(buf.getvalue())
    finally:
        ref.close()
    rows = refine.remote(records)
    (ROOT / "out/foundationpose_spike/real_pose.json").write_text(json.dumps(rows, indent=1, allow_nan=False))
