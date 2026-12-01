"""Learn part existence, image localization, and oriented edge noise on independent synthetic scenes."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.special import logit

from brain.perception.arm_reference import ArmReference
from brain.perception.exposure import stored_intrinsics
from brain.perception.contours import arm_outline, gradients, peaks, support_points
from brain.perception.keypoint_observations import Keypoints, PARTS
from scripts.modal_perception_rgb_fit import ROOT, fit_noise


def logistic(scores, truth):
    x=np.column_stack([np.ones(len(scores)),logit(np.clip(scores,1e-7,1-1e-7))])
    def objective(b):
        y=x@b
        return np.sum(np.logaddexp(0,y)-truth*y)
    opt=minimize(objective,[0.,1.],method="L-BFGS-B")
    if not opt.success: raise RuntimeError(opt.message)
    return opt.x.tolist()


def main():
    kp=Keypoints(ROOT/"out/perception_models/keypoint_net")
    ref=ArmReference()
    meshes={c:trimesh.load_mesh(ROOT/f"assets/official/fasteners/{c}.obj",process=False).vertices for c in PARTS}
    scores=[]; exists=[]; errors=[]; view_hit=[]; edge=[]; arm=[]
    rng = np.random.default_rng(901)
    try:
        for file in sorted((ROOT/"out/perception_pose_training").glob("*.npz")):
            with np.load(file) as f:
                # Disjoint from both error calibration (seeds >= 8) and final holdout (0, 1).
                if int(f["seed"])>=8: continue
                rgb,T,K=f["rgb"],f["T_wc"],stored_intrinsics(f)
                uv,p=kp.decode(*kp.maps(rgb))
                g=gradients(rgb)
                ref.set_joints(f["q"],1.)
                z,_=ref.render(str(f["view"]),{str(f["view"]):T})
                _,u,n=arm_outline(z,K,T)
                obs,cred=peaks(g,u+n*rng.uniform(-4,4,(len(n),1)),n,8)
                arm.extend(zip(cred,((obs-u)*n).sum(1)**2, strict=True))
                for j,c in enumerate(PARTS):
                    idx=np.flatnonzero(f["ids"]==c)
                    present=bool(len(idx))
                    visible=[i for i in idx if np.any(f["labels"]==i+1)]
                    ds=[]
                    for i in visible:
                        camera=np.linalg.solve(T,f["T_wo"][i])
                        truth=(K@camera[:3,3])[:2]/camera[2,3]
                        ds.append(np.sum((truth-uv[j])**2))
                        support=support_points(meshes[c],camera,K)
                        if support is not None:
                            _,u,n=support
                            obs,cred=peaks(g,u+n*rng.uniform(-4,4,(len(n),1)),n,8)
                            edge.extend(zip(cred,((obs-u)*n).sum(1)**2,strict=True))
                    scores.append(p[j]);exists.append(present);errors.append(min(ds,default=0));view_hit.append(bool(ds))
    finally:
        ref.close()
    def edge_fit(data):
        s,d=np.array(data).T
        return asdict(fit_noise(s,d,np.ones(len(s),bool),17,dimension=1))
    report={"sources":"MuJoCo seeds 2:7, three tasks; validation/covariance seeds 8:13; test seeds 0:1",
            "existence":logistic(scores,np.array(exists)), "base_rate":np.mean(exists),
            "part":asdict(fit_noise(np.array(scores),np.array(errors),np.array(view_hit),640*360)),
            "part_edge":edge_fit(edge),"arm_edge":edge_fit(arm)}
    (ROOT/"brain/perception/part_noise.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
