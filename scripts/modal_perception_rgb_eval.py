"""Evaluate RGB-only bundle adjustment; scene truth is confined to perturbation and scoring."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from brain.perception.online_calibration import VIEWS, contact_pose, fixture_factor, fixture_noise, landmark_factor, project_points, retract,solve_rgb
from brain.perception.multicam_fusion import MultiCamPerception
from brain.perception.exposure import stored_intrinsics
from brain.perception.scene_contract import Exposure
from scripts.modal_perception_rgb_fit import ROOT


def error(T, truth):
    return [1000*np.linalg.norm(T[:3,3]-truth[:3,3]),
            np.degrees(Rotation.from_matrix(T[:3,:3] @ truth[:3,:3].T).magnitude())]


def bag_frames(ep, ref, poses):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from rc_engine.embodiment import ARM_JOINTS

    from brain.perception.exposure import interpolate_state

    root = ROOT / "out/real_dataset"
    src = json.loads((root / "conversion_provenance.json").read_text())[ep]
    if src["episode_index"] != ep or src["source_kind"] != "mcap":
        raise ValueError(f"episode {ep} lacks per-camera ROS header stamps")
    folder = root / src["source_path"]
    files = sorted(folder.glob("*.mcap"))
    if not files:
        raise FileNotFoundError(folder)
    cams = {f"/{v}_camera/color/image_raw/compressed": v for v in VIEWS}
    infos = {f"/{v}_camera/color/camera_info": v for v in VIEWS}
    lenses = {}
    records = defaultdict(list)
    for file in files:
        with file.open("rb") as f:
            reader = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
            for _, ch, _, msg in reader.iter_decoded_messages(topics=[*cams,*infos, "/joint_states", "/gripper/joint_states"]):
                stamp = msg.header.stamp
                t = stamp.sec + stamp.nanosec * 1e-9
                if ch.topic in infos:
                    if (msg.width,msg.height)!=(640,360) or msg.distortion_model!="rational_polynomial":
                        raise ValueError("unexpected camera resolution or lens model")
                    lens=(np.reshape(msg.k,(3,3)),np.array(msg.d))
                    v=infos[ch.topic]
                    if v in lenses and any(not np.array_equal(a,b) for a,b in zip(lens,lenses[v],strict=True)):
                        raise ValueError("camera intrinsics changed during capture")
                    lenses[v]=lens
                elif ch.topic in cams:
                    records[cams[ch.topic]].append((t, bytes(msg.data)))
                elif ch.topic == "/joint_states":
                    records["arm"].append((t, [msg.position[msg.name.index(n)] for n in ARM_JOINTS]))
                else:
                    finger = msg.position[msg.name.index("finger_joint")]
                    # ROS sensor encoding from the pinned dataset converter, not the MJCF driver stroke.
                    records["finger"].append((t, [np.clip(1-finger/.695, 0, 1)]))
    # Equal header stamps represent the same sensor exposure/state, not independent samples.
    for key, samples in records.items():
        records[key] = sorted(dict(samples).items())
    arm_t, arm = map(np.asarray, zip(*records["arm"], strict=True))
    grip_t, grip = map(np.asarray, zip(*records["finger"], strict=True))
    start, end = max(arm_t[0],grip_t[0]), min(arm_t[-1],grip_t[-1])
    for view in VIEWS:
        records[view] = [(t, b) for t, b in records[view] if start <= t <= end]
    times = {v: np.array([t for t,_ in records[v]]) for v in VIEWS}
    for i, target in enumerate(np.linspace(max(t[0] for t in times.values()), min(t[-1] for t in times.values()), poses)):
        bundle = []
        for v in VIEWS:
            t, jpeg = records[v][np.argmin(abs(times[v] - target))]
            rgb = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            K, distortion=lenses[v]
            rgb=cv2.undistort(rgb,K,distortion,None,K)
            bundle.append(Exposure(v, cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), K,
                                   interpolate_state(arm_t,arm,t), interpolate_state(grip_t,grip,t).item(), t))
        yield i, bundle


def synthetic_frames(renderer, seed, task="bolt_to_tray"):
    root = ROOT / f"out/perception_{renderer}"
    for left in sorted(root.glob(f"{task}_{seed}_*_left.npz")):
        bundle = []
        for v in VIEWS:
            with np.load(left.with_name(left.name.removesuffix("left.npz")+v+".npz")) as f:
                # Historical frozen captures use the reset (open) gripper; no per-finger log.
                bundle.append(Exposure(v, f["rgb"], stored_intrinsics(f), f["q"], 1., float(f["pose_index"])))
        yield int(bundle[0].timestamp), bundle


def residual_report(scene, result, obs):
    report = defaultdict(lambda: defaultdict(list))
    for o in obs:
        T = o.wrist if o.view=="wrist" else result.side[o.view]
        F = result.fixtures[o.episode]
        for name,world,uv,p,noise in (("arm",o.arm_world,o.arm_uv,o.arm_score,scene.arm_noise),
                                      ("fixture",scene.local@F[:3,:3].T+F[:3,3],o.fixture_uv,o.fixture_score,None)):
            xyz=(world-T[:3,3])@T[:3,:3]
            front = xyz[:,2]>0
            d=(xyz@o.K.T)[:,:2]/np.where(front,xyz[:,2],1)[:,None]-uv
            model=(o.arm_noise or noise) if name=="arm" else o.fixture_noise or fixture_noise()
            _, resp=landmark_factor(world,T,o.K,uv,p,model,o.shape)
            report[o.view][name].append([float(resp.sum()),float(np.sum(resp*np.linalg.norm(d,axis=1)))])
    return {v:{n:{"effective_hits":np.sum(a,axis=0)[0],"mean_px_given_hit":
                   np.sum(a,axis=0)[1]/max(np.sum(a,axis=0)[0],np.finfo(float).tiny)} for n,a in per.items()}
            for v,per in report.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",choices=("isaac","mujoco","mujoco_physical","real"))
    p.add_argument("--episodes",required=True)
    p.add_argument("--poses",default=5,type=int)
    args=p.parse_args()
    scene=MultiCamPerception(ROOT/"out/perception_models",ROOT/"assets/official")
    rows=[]; by_episode={}
    try:
        for ep in map(int,args.episodes.split(",")):
            obs=[]; by_episode[ep]=obs
            batches=bag_frames(ep,scene.ref,args.poses) if args.source=="real" else synthetic_frames(args.source,ep)
            truth=scene.ref.nominal
            nominal=truth
            height=0.0
            if args.source=="mujoco_physical":
                from scripts.modal_perception_calibration import simulated_frames
                rng=np.random.default_rng(ep)
                truth={}
                for v in VIEWS[:2]:
                    shift=rng.uniform(-.05,.05,3)
                    axis=rng.normal(size=3)
                    truth[v]=retract(nominal[v], np.r_[shift, axis/np.linalg.norm(axis)*np.deg2rad(rng.uniform(-5,5))])
                height=rng.uniform(-.02,.02)
                captured=simulated_frames([ep],args.poses,None,{ep:(truth,height)})
                batches=((i,[Exposure(v,images[v],scene.ref.camera(v)[0],q,opening,float(i)) for v in VIEWS])
                         for _,i,q,opening,images in captured)
            elif args.source!="real":
                root=ROOT/f"out/perception_{args.source}"
                truth={v:np.load(root/f"bolt_to_tray_{ep}_0_{v}.npz")["T_wc"] for v in VIEWS[:2]}
                rng=np.random.default_rng(ep)
                nominal={v:retract(T,np.r_[rng.uniform(-.05,.05,3),rng.normal(size=3)*np.deg2rad(2)])
                         for v,T in truth.items()}
            for i,bundle in batches:
                for f in bundle:
                    obs.append(scene.observe(ep,f)[0])
                row={"ep":ep,"i":i,"timestamps":[f.timestamp for f in bundle]}
                try:
                    fit=scene.calibrate(obs,nominal,[0,0,0])
                    row.update(side={v:T.tolist() for v,T in fit.side.items()},plane=fit.plane.tolist(),
                               side_mm_deg={v:error(T,truth[v]) for v,T in fit.side.items()},
                               condition=float(fit.singular_values[0]/fit.singular_values[-1]),
                               residuals=residual_report(scene,fit,obs),covariance=fit.covariance.tolist())
                    if args.source == "real":
                        row["scene"] = scene.measure(bundle,fit,ep).to_dict()
                        row["arm_expected_hits_this_pose"] = {
                            o.view: float(fit.responsibilities[2*j+1].sum())
                            for j,o in enumerate(obs) if j>=len(obs)-len(bundle)}
                    else:
                        row["table_height_error_mm"]=float(1000*(fit.plane[2]-height))
                        row["nees"]={}
                        for k,v in enumerate(VIEWS[:2]):
                            diff=fit.side[v]
                            e=np.r_[diff[:3,3]-truth[v][:3,3],Rotation.from_matrix(diff[:3,:3]@truth[v][:3,:3].T).as_rotvec()]
                            C=fit.covariance[6*k:6*k+6,6*k:6*k+6]
                            row["nees"][v]=float(e@np.linalg.solve(C,e))
                        if args.source=="isaac":
                            fixture=solve_rgb([replace(o,arm_uv=o.arm_uv[:0],arm_world=o.arm_world[:0],arm_score=o.arm_score[:0])
                                               for o in obs],nominal,[0,0,0],scene.local,scene.fixture0,scene.arm_noise)
                            row["fixture_only_right_mm_deg"]=error(fixture.side["right"],truth["right"])
                except (ValueError,RuntimeError) as e:
                    row["failure"]=str(e)
                rows.append(row)
                print(ep,i,row.get("side_mm_deg",row.get("failure")),flush=True)
        holdout={}
        if args.source=="real" and len(by_episode)>1:
            train,*_,test=by_episode.keys()
            fit=scene.calibrate([o for k,oo in by_episode.items() if k!=test for o in oo],scene.ref.nominal,[0,0,0])
            # Stationary side cameras and known arm geometry give held-out predictions without fitting the test fixture.
            for v in VIEWS[:2]:
                px=[];weights=[]
                for o in by_episode[test]:
                    if o.view!=v: continue
                    T=fit.side[v]; cam=(o.arm_world-T[:3,3])@T[:3,:3]
                    pred=(cam@o.K.T)[:,:2]/np.where(cam[:,2]>0,cam[:,2],1)[:,None]
                    d=np.linalg.norm(pred-o.arm_uv,axis=1)
                    _,r=landmark_factor(o.arm_world,T,o.K,o.arm_uv,o.arm_score,o.arm_noise or scene.arm_noise,o.shape)
                    px.extend(d); weights.extend(r)
                holdout[v]={"n":len(px),"expected_hits":sum(weights),"mean_px_given_hit":np.average(px,weights=weights),
                            "all_peaks_median_px":np.median(px)}
            holdout.update(test=test,train=[k for k in by_episode if k!=test],plane=fit.plane.tolist(),
                           side={v:T.tolist() for v,T in fit.side.items()})
            # Estimate this episode's unknown fixture placement from wrist pixels only.
            # Neither test-side image participates in that estimate.
            def world(z):
                T=contact_pose(fit.plane,z)
                return scene.local@T[:3,:3].T+T[:3,3]
            wrist=[o for o in by_episode[test] if o.view=="wrist"]
            target=least_squares(lambda z: np.concatenate([
                fixture_factor(world(z),o.wrist,o.K,o.fixture_uv,o.fixture_score,o.shape,o.fixture_noise)[0].ravel()
                for o in wrist]),scene.fixture0,x_scale="jac")
            if not target.success or np.linalg.matrix_rank(target.jac)<3:
                holdout["fixture_error"]="unobservable held-out wrist placement"
            else:
                for v in VIEWS[:2]:
                    errors=[]; weights=[]
                    for o in by_episode[test]:
                        if o.view!=v: continue
                        uv,_=project_points(world(target.x),fit.side[v],o.K)
                        _,p=fixture_factor(world(target.x),fit.side[v],o.K,o.fixture_uv,o.fixture_score,o.shape,o.fixture_noise)
                        errors.extend(np.linalg.norm(uv-o.fixture_uv,axis=1))
                        weights.extend(p)
                    holdout[v]["fixture"]={"all_peaks_median_px":float(np.median(errors)),
                                           "all_peaks_p90_px":float(np.percentile(errors,90)),
                                           "expected_hits":float(sum(weights)), "n":len(errors)}
        out=ROOT/"out/perception_calibration/round5"
        out.mkdir(exist_ok=True)
        (out/f"rgb_{args.source}.json").write_text(json.dumps(
            {"rows":rows,"heldout":holdout},allow_nan=False,indent=1))
    finally:
        scene.close()


if __name__=="__main__":
    main()
