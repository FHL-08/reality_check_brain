"""Fit joint measurement error on separate scenes. Holdouts never set uncertainty or association."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from brain.perception.joint_pose import pose_features
from brain.perception.online_calibration import VIEWS
from brain.perception.multicam_fusion import MultiCamPerception
from brain.perception.scene_contract import Exposure
from scripts.modal_perception_rgb_fit import ROOT


def tangent(pred, truth, part):
    t=pred[:3,3]-truth[:3,3]
    if part.startswith("washer"):
        a,b=truth[:3,2],pred[:3,2]
        axis=np.cross(a,b)
        angle=np.arctan2(np.linalg.norm(axis),a@b)
        r=axis*(angle/max(np.linalg.norm(axis),np.finfo(float).eps))
        if a@b<0 and np.linalg.norm(axis)==0: r=truth[:3,0]*np.pi
    else:
        R=Rotation.create_group("C6",axis="X" if part.startswith("bolt") else "Z")
        residual=(Rotation.from_matrix(pred[:3,:3])*(Rotation.from_matrix(truth[:3,:3])*R).inv()).as_rotvec()
        r=residual[np.argmin(np.linalg.norm(residual,axis=1))]
    return np.r_[t,r]


OUT=ROOT/"out/perception_calibration/round3"
SPLITS={"shape":("pose_training",range(8,14)), "conformal":("pose_conformal",range(14,38)),
        "fresh":("pose_holdout",range(38,44)), "isaac":("isaac",(0,1)), "mujoco":("mujoco",(0,1))}


def matches(objects,names,truth,maximum_distance=.025):
    """One-to-one class match, capped at 25 mm for recall only, never used by the estimator."""
    found=[]
    for c in sorted(set(names)):
        ii=np.flatnonzero(names==c)
        jj=[j for j,o in enumerate(objects) if o["class"]==c]
        if not jj: continue
        dist=np.linalg.norm(truth[ii,None,:3,3]-np.array([objects[j]["T_world_object"] for j in jj])[None,:,:3,3],axis=2)
        # Prioritize feasible matches; do not let a distant candidate displace a close match.
        i,j=linear_sum_assignment(np.where(dist<=maximum_distance,dist,1+dist))
        for a,b in zip(i,j,strict=True):
            if dist[a,b]>maximum_distance: continue
            o=objects[jj[b]]
            found.append(dict(index=int(ii[a]),object=jj[b],error=tangent(np.array(o["T_world_object"]),truth[ii[a]],c).tolist()))
    return found


def capture(split,chunk,chunks):
    root,seeds=SPLITS[split]
    scene=MultiCamPerception(ROOT/"out/perception_models",ROOT/"assets/official")
    try:
        for path in sorted((ROOT/f"out/perception_{root}").glob("*_0_left.npz")):
            with np.load(path) as f:
                seed=int(f["seed"])
                if seed not in seeds or seed%chunks!=chunk: continue
                truth,names=f["T_wo"],f["ids"]
            dst=OUT/f"{split}_{path.stem}.json"
            obs=[];inputs=[]
            for v in VIEWS:
                with np.load(path.with_name(path.name.removesuffix("left.npz")+v+".npz")) as f:
                    frame=Exposure(v,f["rgb"],f["K"],f["q"],1.,0.)
                    o,maps=scene.observe(seed,frame)
                    obs.append(o);inputs.append((frame,maps))
            fit=scene.calibrate(obs,scene.ref.nominal,np.zeros(3))
            modes={};pixels={}
            for frame,maps in inputs:
                modes[frame.view],pixels[frame.view]=scene.measurement_factors(frame,maps,fit)
            F,*_=scene.track_fixture(path.stem,fit,modes,pixels)
            objects=scene.fit_parts(modes,fit,F)
            found=matches(objects,names,truth)
            for o in objects:o.pop("shared_jacobian")
            row=dict(seed=seed,scene=path.stem,truth=names.tolist(),objects=objects,matches=found)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(dst)
            print(split,path.stem,len(found),len(names),len(objects),flush=True)
    finally:scene.close()


def read(split):
    rows=[json.loads(p.read_text()) for p in sorted(OUT.glob(f"{split}_*_left.json"))]
    if len(rows)!=3*len(SPLITS[split][1]):
        raise ValueError(f"incomplete {split}: {len(rows)} scene rows")
    return rows


def samples(rows):
    for row in rows:
        for m in row["matches"]:
            yield row["seed"],row["objects"][m["object"]],np.array(m["error"])


def component_scores(o,e):
    C=np.asarray(o["covariance"])
    scores={}
    for name,s in (("joint",slice(None)),("translation",slice(0,3)),("rotation",slice(3,6))):
        w="washer"==o["object_type"] and name!="translation"
        scores[name]=float(e[s]@np.linalg.pinv(C[s,s],hermitian=True)@e[s]/chi2.ppf(.95,len(e[s])-int(w)))
    return scores


def fit_model():
    X=[];y=[]
    for _,o,e in samples(read("shape")):
        X.append(pose_features(o));y.append(np.log(max(component_scores(o,e)["joint"],1e-12)))
    X=np.asarray(X);beta=np.linalg.solve(X.T@X+np.diag([0,1,1,1,1]),X.T@y)
    groups={s:0. for s in SPLITS["conformal"][1]}
    for seed,o,e in samples(read("conformal")):
        groups[seed]=max(groups[seed],component_scores(o,e)["joint"]/np.exp(beta@pose_features(o)))
    rank=int(np.ceil(.95*(len(groups)+1)))
    scale=sorted(groups.values())[rank-1]
    data=dict(coefficients=beta.tolist(),conformal=scale,rank=rank,seed_scores=groups,
              estimand="joint 95% on matched poses; one max per independent seed",shape_n=len(y))
    (ROOT/"brain/perception/pose_inflation.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def report():
    from brain.perception.joint_pose import pose_inflation
    reports={}
    for split in ("isaac","mujoco","fresh"):
        rows=read(split); groups=defaultdict(list)
        for _,o,e in samples(rows):
            scale=pose_inflation(o)
            scores=component_scores(o,e)
            sigma=np.sqrt(np.maximum(0,np.diag(o["covariance"])*scale))
            sample=[*(s<=scale for s in scores.values()),1000*np.linalg.norm(e[:3]),
                    np.rad2deg(np.linalg.norm(e[3:])),o["existence_probability"],
                    1000*np.linalg.norm(sigma[:3])/np.sqrt(3),np.rad2deg(np.linalg.norm(sigma[3:])/np.sqrt(3))]
            for label in (o["object_type"],o["class"],"all"):
                groups[label].append(sample)
        summary={}
        for kind in sorted(set(groups)|{k for row in rows for k in row["truth"]}):
            a=np.array(groups[kind])
            n=sum(sum(k.startswith(kind) or kind=="all" for k in r["truth"]) for r in rows)
            predicted=sum(sum(kind in (o["class"],o["object_type"],"all") for o in r["objects"]) for r in rows)
            summary[kind]=dict(truth=n,matched=len(a),dropped=n-len(a),predicted=predicted,
                               coverage_joint_t_r=a[:,:3].mean(0).tolist() if len(a) else None,
                               median_mm_deg_existence=np.median(a[:,3:6],axis=0).tolist() if len(a) else None,
                               median_rms_sigma_mm_deg=np.median(a[:,6:],axis=0).tolist() if len(a) else None)
        # Sensitivity: include distant wrong instances of the same class rather than censoring their tails.
        ungated=[]; localized=0; optical=[]
        for row in rows:
            root=ROOT/f"out/perception_{SPLITS[split][0]}"
            with np.load(root/(row["scene"]+".npz")) as f:
                names=f["ids"];truth=f["T_wo"]
            objects=row["objects"]
            for m in matches(objects,names,truth,maximum_distance=np.inf):
                o=objects[m["object"]]
                ungated.append(component_scores(o,np.array(m["error"]))["joint"]<=pose_inflation(o))
            if objects and len(truth):
                positions=np.array([o["T_world_object"] for o in objects])[:,:3,3]
                dist=np.linalg.norm(truth[:,None,:3,3]-positions[None],axis=2)
                i,j=linear_sum_assignment(np.where(dist<=.025,dist,1+dist))
                localized+=int(np.sum(dist[i,j]<=.025))
            for m in row["matches"]:
                v=objects[m["object"]]["views"][0]
                with np.load(root/(row["scene"].removesuffix("left")+v+".npz")) as f:
                    optical.append(abs(f["T_wc"][:3,2]@m["error"][:3])*1000)
        summary["sensitivity"]=dict(ungated_class_matched=len(ungated),ungated_joint_coverage=np.mean(ungated),
                                    localized_without_class=localized,median_first_view_depth_mm=float(np.median(optical)))
        reports[split]=summary
    (OUT/"coverage.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=[*SPLITS,"fit","report"])
    p.add_argument("--chunk",type=int,default=0)
    p.add_argument("--chunks",type=int,default=1)
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.phase=="fit":fit_model()
    elif a.phase=="report":report()
    else:capture(a.phase,a.chunk,a.chunks)
