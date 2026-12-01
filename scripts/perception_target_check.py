"""Single-core observability check of the exact proposed sweep; not an RTX renderer."""

import json
import numpy as np
from scipy.spatial.transform import Rotation

from brain.perception.held_target import HOME, OFFSETS_DEG, SIDES, faces, fit_contact_plane, fit_target
from brain.perception.online_calibration import contact_pose, project_points, retract
from scripts.perception_target_capture import mount_fk, validate


def check(seed=731):
    from rc_engine.cell import side_cameras
    rng=np.random.default_rng(seed)
    cams={}; Ks={}
    for v,(pos,axes,fov) in side_cameras().items():
        x,y=np.array(axes).reshape(2,3);x/=np.linalg.norm(x);y-=x*(x@y);y/=np.linalg.norm(y)
        P=np.eye(4);P[:3,:3]=np.column_stack([x,-y,-np.cross(x,y)]);P[:3,3]=pos
        cams[v]=P;f=180/np.tan(np.deg2rad(fov/2))
        Ks[v]=np.array([[f,0,319.5],[0,f,179.5],[0,0,1.]])
    mount=retract(np.eye(4),np.r_[.003,-.002,.27,.04,-.05,.1]);offset=dict(left=.031,right=-.024)
    poses=HOME+np.deg2rad(OFFSETS_DEG); qs=[]
    for a,b in zip(poses,np.roll(poses,-1,axis=0),strict=True):
        for u in np.linspace(0,1,8,endpoint=False):
            qs.append(a+(b-a)*(3*u**2-2*u**3))
    P=np.array(mount_fk(qs));times=.2*np.arange(len(P));frames=[];test=[]
    for i,T in enumerate(P[1:-1],1):
        target=T@mount
        for v in SIDES:
            xyz=[];uv=[]
            for verts in faces().values():
                pts=verts@target[:3,:3].T+target[:3,3]
                n=target[:3,:3]@verts.mean(0)
                xy,front=project_points(pts,cams[v],Ks[v])
                if (not front.all() or (n@(cams[v][:3,3]-pts.mean(0)))<=0 or
                    not ((xy>0)&(xy<[640,360])).all()):continue
                xyz.extend(verts);uv.extend(xy+rng.normal(0,.4,xy.shape))
            if xyz:
                (test if i%5==0 else frames).append(dict(view=v,time=times[i]-offset[v],xyz=xyz,uv=uv,K=Ks[v]))
    survey={v:retract(cams[v],rng.uniform(-.03,.03,6)) for v in SIDES}
    fit=fit_target(times,P,frames,survey,retract(mount,np.r_[.01,.01,-.02,.15,-.15,.08]))
    contacts=[];truth=dict(side=cams,offset_s=offset,tool_target=mount,fixture_checks=[])
    plane=[.008,-.014,.006];local=np.array([[x,y,z] for x in [-.125,.125] for y in [-.115,.115] for z in [0,.105]])
    for i,loc in enumerate(((.52,-.08,-1.4),(.66,-.06,-1.8),(.59,.10,-1.59))):
        F=contact_pose(plane,loc);pts=local@F[:3,:3].T+F[:3,3];views={}
        for v in SIDES:
            xy,_=project_points(pts,cams[v],Ks[v])
            views[v]=dict(xyz_fixture=local,uv=xy+rng.normal(0,.4,xy.shape),K=Ks[v])
        contacts.append(dict(xy_yaw_init=[.594,.009,-np.pi/2],views=views))
        truth["fixture_checks"].append(dict(placement=i,local=local,world=pts))
    xy=np.array([[x,y] for x in [.4,.6,.8] for y in [-.16,.17]])
    truth["table_points"]=np.c_[xy,xy@plane[:2]+plane[2]]
    fit["contact"]=fit_contact_plane(fit["side"],contacts)
    from scipy.spatial.transform import Slerp
    rot=Slerp(times,Rotation.from_matrix(P[:,:3,:3]))
    A=np.array(fit["tool_target"]); errors={v:[] for v in SIDES}
    for o in test:
        v=o["view"];tt=o["time"]+fit["offset_s"][v]
        xyz=rot(tt).apply(np.array(o["xyz"])@A[:3,:3].T+A[:3,3])+[np.interp(tt,times,P[:,j,3]) for j in range(3)]
        uv,_=project_points(xyz,np.array(fit["side"][v]),Ks[v]);errors[v].extend(np.linalg.norm(uv-o["uv"],axis=1))
    return dict(source="projected surveyed corners + iid 0.4 px noise, no renderer or occlusion",
                rank=fit["rank"],condition=fit["condition"],depth_span_m=fit["depth_span_m"],
                offset_s=fit["offset_s"],test_p90_px={v:float(np.percentile(e,90)) for v,e in errors.items()},
                independent=validate(fit,truth))


if __name__=="__main__":
    print(json.dumps(check(),indent=2,allow_nan=False))
