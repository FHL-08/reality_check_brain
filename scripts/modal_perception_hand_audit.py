"""Audit native-JSON hand-guided demonstrations without inventing per-camera exposure times."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from brain.perception.arm_landmarks import ArmLandmarks, LANDMARKS, fk_points
from brain.perception.arm_reference import ArmReference
from brain.perception.online_calibration import project_points

ROOT = Path(__file__).resolve().parents[1]


def main():
    detector = ArmLandmarks()
    detector.load_state_dict(load_file(str(ROOT / "out/perception_models/arm_surface/arm.safetensors")))
    detector.eval()
    dataset = ROOT / "out/real_dataset"
    sources = json.loads((dataset / "conversion_provenance.json").read_text())
    rows = []
    ref = ArmReference()
    # The middle image of each triplet visibly shows a hand on the arm or gripper.
    # This annotation is for reporting only; it is not input to the detector.
    for ep, contact_index in ((0, 111), (30, 135), (50, 142)):
        source = sources[ep]
        assert source["episode_index"] == ep and source["source_kind"] == "json"
        steps = json.loads((dataset / source["source_path"]).read_text())["steps"]
        for i in (0, contact_index, len(steps)-1):
            state=steps[i]["proprio"]
            ref.set_joints(state["joint_pos"],state["gripper"])
            for v, encoded in steps[i]["images"].items():
                K,T=ref.camera(v)
                uv,front=project_points(fk_points(ref),T,K)
                inside=front&((uv>=0)&(uv<[640,360])).all(1)
                jpeg = np.frombuffer(base64.b64decode(encoded), np.uint8)
                rgb = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                with torch.inference_mode():
                    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
                    heat, miss = detector(F.interpolate(x, size=(180, 320), mode="area"))
                    p = torch.cat((heat.flatten(2), miss[..., None]), dim=2).softmax(2)[0, :, -1]
                rows.append({"episode":ep,"frame":i,"view":v,"contact_observed_in_bundle":i==contact_index,
                             "in_image_from_survey_fk":inside.tolist(),"in_image_count":int(inside.sum()),
                             "image_only_miss_probability":dict(zip(LANDMARKS,p.tolist(),strict=True))})
    ref.close()
    (ROOT/"out/perception_calibration/round3/hand_audit.json").write_text(json.dumps(rows, indent=1)+"\n")


if __name__ == "__main__":
    main()
