"""Estimate shared calibration model error on independent scenes and real sensor noise across episodes."""
import argparse
import json
from dataclasses import asdict

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sklearn.covariance import LedoitWolf

from brain.perception.multicam_fusion import MultiCamPerception
from brain.perception.online_calibration import VIEWS, contact_pose, fixture_factor, project_points
from brain.perception.exposure import stored_intrinsics
from brain.perception.scene_contract import Exposure
from scripts.modal_perception_rgb_eval import bag_frames
from scripts.modal_perception_rgb_fit import ROOT, fit_noise


def signature(view,K):
    return view+":"+ ",".join(f"{v:.4f}" for v in K[:2].ravel())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["systematic","sensor"])
    phase=parser.parse_args().phase
    published=json.loads((ROOT/"brain/perception/calibration_sensor.json").read_text())["profiles"]
    simulator=[p for p in published if p["source"].startswith("simulator")]
    real={}
    if phase=="sensor":
        # Real cameras start from the simulator noise, stated explicitly, and are then refitted.
        real={ep:[b for _,b in bag_frames(ep,None,5)] for ep in (60,76)}
        start=[dict(p,view=f.view,K=f.K.tolist(),source="fit start: simulator noise")
               for f in real[60][0] for p in simulator if p["view"]==f.view]
    scene=MultiCamPerception(ROOT/"out/perception_models",ROOT/"assets/official",
                             sensor_profiles=dict(profiles=simulator+(start if real else [])),
                             calibration_systematic=np.zeros((15,15)))
    try:
        if phase=="systematic":
            errors=[]
            for p in sorted((ROOT/"out/perception_pose_training").glob("*_left.npz")):
                with np.load(p) as f:
                    if int(f["seed"]) not in range(2,8): continue
                obs=[];truth={}
                for v in VIEWS:
                    with np.load(p.with_name(p.name.removesuffix("left.npz")+v+".npz")) as f:
                        frame=Exposure(v,f["rgb"],stored_intrinsics(f),f["q"],1.,0.)
                        obs.append(scene.observe(0,frame)[0])
                        truth[v]=f["T_wc"]
                fit=scene.calibrate(obs,scene.ref.nominal,[0,0,0])
                e=[]
                for v in VIEWS[:2]:
                    T=fit.side[v]; t=truth[v]
                    e.extend(T[:3,3]-t[:3,3])
                    e.extend(Rotation.from_matrix(T[:3,:3]@t[:3,:3].T).as_rotvec())
                errors.append(np.r_[e,fit.plane])
            e=np.asarray(errors)
            scale=np.sqrt(np.mean(e**2,axis=0))
            corr=LedoitWolf(assume_centered=True).fit(e/scale).covariance_
            data={"source":"MuJoCo seeds 2:7. Zero-centered second moment includes bias.",
                  "rows":len(e),"covariance":(corr*np.outer(scale,scale)).tolist()}
        else:
            observations={ep:[scene.observe(ep,f)[0] for b in bundles for f in b] for ep,bundles in real.items()}
            samples={}
            for ep,obs in observations.items():
                fit=scene.calibrate(observations[136-ep],scene.ref.nominal,[0,0,0])
                wrist=[o for o in obs if o.view=="wrist"]
                def points(z):
                    T=contact_pose(fit.plane,z)
                    return scene.local@T[:3,:3].T+T[:3,3]
                for o in obs:
                    others=[w for w in wrist if w is not o]
                    z=least_squares(lambda z: np.concatenate([fixture_factor(points(z),w.wrist,w.K,w.fixture_uv,
                                      w.fixture_score,w.shape)[0].ravel() for w in others]),scene.fixture0).x
                    key=signature(o.view,o.K)
                    for tag,world,uv,score in [("arm",o.arm_world,o.arm_uv,o.arm_score),
                                                ("fixture",points(z),o.fixture_uv,o.fixture_score)]:
                        pred,front=project_points(world,o.wrist if o.view=="wrist" else fit.side[o.view],o.K)
                        inside=front&((pred>=0)&(pred<[640,360])).all(1)
                        samples.setdefault((key,tag),[]).append((score,((pred-uv)**2).sum(1),inside))
            fitted={}
            for (key,tag),rows in samples.items():
                # Marginal maximum likelihood integrates hit/clutter labels; episode 87 is untouched.
                fitted.setdefault(key,{})[tag]=asdict(fit_noise(*map(np.concatenate,zip(*rows,strict=True)),640*360))
            K={signature(f.view,f.K):(f.view,f.K.tolist()) for f in real[60][0]}
            data=dict(profiles=[dict(view=K[k][0],K=K[k][1],source="real episodes 60 and 76",noise=noise)
                                for k,noise in fitted.items()]+simulator)
        path=ROOT/f"brain/perception/calibration_{phase}.json"
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        print(path)
    finally:
        scene.close()


if __name__=="__main__":
    main()
