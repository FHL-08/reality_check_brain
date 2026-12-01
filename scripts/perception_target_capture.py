"""Solve a rectified held-target capture directory; never connect to hardware."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from brain.perception.held_target import SIDES, detect_target, fit_contact_plane, fit_target
from brain.perception.online_calibration import contact_pose, project_points


def mount_fk(joints):
    import mujoco
    from rc_engine import cell
    from rc_engine.embodiment import robot_spec

    spec=robot_spec()
    spec.body("base_link").pos=[0,0,cell.BASE_Z]
    model=spec.compile(); data=mujoco.MjData(model)
    yaw=Rotation.from_euler("z",7*np.pi/8).as_matrix()
    poses=[]
    for q in joints:
        data.qpos[:6]=q; mujoco.mj_kinematics(model,data)
        tool=data.body("tool0")
        P=np.eye(4);P[:3,:3]=tool.xmat.reshape(3,3)@yaw;P[:3,3]=tool.xpos
        poses.append(P.tolist())
    return poses


def pixels(root, records, surveyed):
    observations=[]
    for f in records:
        path=(root/f["image"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("image path escapes capture")
        img=cv2.imread(str(path))
        if img is None or img.shape!=(360,640,3):
            raise ValueError(f"missing or unrectified image: {path}")
        found=detect_target(img[:,:,::-1],surveyed)
        if found:
            xyz,uv=map(np.concatenate,zip(*found,strict=True))
            observations.append(dict(view=f["view"],time=f["time"],K=f["K"],xyz=xyz,uv=uv,
                                     dwell=f.get("dwell")))
    return observations


def solve(root, swap=False):
    data=json.loads((root/"capture.json").read_text())
    if swap:
        # Repeat check only: fit the reserved sweep and hold out the first one.
        data["fit_images"],data["test_images"]=data["test_images"],data["fit_images"]
    survey={int(k):np.asarray(v) for k,v in data["surveyed_target_m"].items()}
    obs=pixels(root,data["fit_images"],survey)
    fk=mount_fk(data["measured_q"]) if "measured_q" in data else data["world_tool"]
    fit=fit_target(data["robot_time"],fk,obs,data["nominal_side"],data["nominal_mount"])
    fit["contact"]=fit_contact_plane(fit["side"],data["fixture_contact"])
    fit["fit_counts"]={v:sum(o["view"]==v for o in obs) for v in SIDES}
    # The capture manifest designates held-out images before fitting.
    test=pixels(root,data["test_images"],survey)
    P=np.asarray(fk)
    nt=data["robot_time"]; rot=Slerp(nt,Rotation.from_matrix(P[:,:3,:3])); pos=interp1d(nt,P[:,:3,3],axis=0)
    A=np.asarray(fit["tool_target"]); errors={v:[] for v in SIDES}
    for o in test:
        v=o["view"]; t=o["time"]+fit["offset_s"][v]
        predicted,front=project_points(rot(t).apply(o["xyz"]@A[:3,:3].T+A[:3,3])+pos(t),
                                       np.asarray(fit["side"][v]),np.asarray(o["K"]))
        if not front.all(): raise ValueError("held-out target behind camera")
        errors[v].extend(np.linalg.norm(predicted-o["uv"],axis=1))
    fit["test_counts"]={v:sum(o["view"]==v for o in test) for v in SIDES}
    fit["test_p90_px"]={v:float(np.percentile(e,90)) if len(e) else None for v,e in errors.items()}
    required=set(data.get("test_dwells",[]))
    fit["missing_test_dwells"]={v:sorted(required-{o["dwell"] for o in test if o["view"]==v}) for v in SIDES}
    fit["image_gate"]=bool(required and all(not fit["missing_test_dwells"][v] and errors[v] and
                                            fit["test_p90_px"][v]<=3 for v in SIDES))
    return fit


def validate(fit, truth):
    """Independent evidence opened only after fit. Never called by solve()."""
    plane=np.asarray(fit["contact"]["plane"])
    pts=np.asarray(truth["table_points"]); plane_error=pts[:,2]-pts[:,:2]@plane[:2]-plane[2]
    ref=np.linalg.lstsq(np.c_[pts[:,:2],np.ones(len(pts))],pts[:,2],rcond=None)[0]
    n1,n2=np.r_[-plane[:2],1.],np.r_[-ref[:2],1.]
    errors=[]
    for p in truth["fixture_checks"]:
        F=contact_pose(plane,fit["contact"]["placements"][p["placement"]])
        errors.extend(np.linalg.norm(np.asarray(p["local"])@F[:3,:3].T+F[:3,3]-p["world"],axis=1))
    result=dict(plane_rms_mm=float(np.linalg.norm(plane_error)*1000/np.sqrt(len(pts))),
                plane_deg=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(n1,n2)),n1@n2))),
                fixture_rms_mm=float(1000*np.sqrt(np.mean(np.square(errors)))),fixture_max_mm=float(1000*max(errors)))
    for name in ("side","tool_target","offset_s"):
        if name not in truth: continue
        if name=="offset_s":
            result["offset_error_ms"]={v:1000*(fit[name][v]-truth[name][v]) for v in SIDES}
        else:
            def error(p,q):
                T=np.linalg.solve(q,p)
                return [float(np.linalg.norm(T[:3,3])*1000),float(np.rad2deg(Rotation.from_matrix(T[:3,:3]).magnitude()))]
            result[name+"_mm_deg"]=({v:error(fit[name][v],truth[name][v]) for v in SIDES}
                                    if name=="side" else error(fit[name],truth[name]))
    if "covariance_origins" in fit and "side" in truth:
        C=np.array(fit["covariance"])
        result["geometry_nees"]={}
        for i,k in enumerate((*SIDES,"tool_target")):
            if k=="tool_target" and k not in truth:
                continue
            origin=np.asarray(fit["covariance_origins"][k])
            def coords(value):
                T=np.asarray(value)
                return np.r_[T[:3,3]-origin[:3,3],Rotation.from_matrix(T[:3,:3]@origin[:3,:3].T).as_rotvec()]
            err=(coords(fit[k])-coords(truth[k]) if k=="tool_target" else
                 coords(fit["side"][k])-coords(truth["side"][k]))
            sl=slice(6*i,6*i+6)
            result["geometry_nees"][k]=float(err@np.linalg.solve(C[sl,sl],err))
        result["geometry_nees_gate"]=all(n<=12.592 for n in result["geometry_nees"].values())
    result["metrology_geometry_gate"]=bool(result["plane_rms_mm"]<=2 and result["plane_deg"]<=.5 and
                                           result["fixture_rms_mm"]<=3 and result["fixture_max_mm"]<=5)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("--validate",action="store_true")
    p.add_argument("--swap",action="store_true",help="fit the reserved sweep instead (offset repeatability)")
    args=p.parse_args()
    fit=solve(args.capture,args.swap)
    if args.validate:
        fit["independent"]=validate(fit,json.loads((args.capture/"withheld.json").read_text()))
    print(json.dumps(fit,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
