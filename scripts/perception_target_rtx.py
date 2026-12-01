"""Kit-only renderer. Only RGB and measured FK enter the fitter."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def opencv_intrinsics(K):
    """Kit reports cx=W/2, cy=H/2 in pixel-edge coordinates; rectified OpenCV K puts pixel centres
    at integers. The half-pixel conversion is exact, not fitted."""
    K=np.array(K,dtype=float)
    K[:2,2]-=.5
    return K.tolist()


def convert_legacy(src, dst):
    """Rewrite a capture rendered before the conversion: OpenCV K everywhere and keypoint fixture
    pixels moved from pixel-edge to OpenCV coordinates. Images are hard-linked, never re-rendered."""
    import os
    dst.mkdir(parents=True,exist_ok=False)
    data=json.loads((src/"capture.json").read_text())
    for record in data["fit_images"]+data["test_images"]:
        record["K"]=opencv_intrinsics(record["K"])
    for placement in data["fixture_contact"]:
        for view in placement["views"].values():
            view["K"]=opencv_intrinsics(view["K"])
            view["uv"]=(np.asarray(view["uv"])-.5).tolist()
    for f in src.iterdir():
        if f.suffix==".png" or f.name=="withheld.json":
            os.link(f,dst/f.name)
    (dst/"capture.json").write_text(json.dumps(data))


def capture(root):
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from sim.env.official_cell_env import OfficialCellIsaacEnv

    class Cell(OfficialCellIsaacEnv):
        def reset(self,*args,**kwargs): pass
        def _spawn_all_kit_parts(self): pass
        def _build_fixture(self):
            super()._build_fixture()
            root=self.stage.GetPrimAtPath("/World/Fixture")
            UsdPhysics.RigidBodyAPI(root).CreateRigidBodyEnabledAttr(False)
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        def _init_rigid_prims(self):
            fixture=UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/Fixture"))
            self.survey_fixture=fixture
            init=fixture.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            fixture.ClearXformOpOrder()
            self.survey_transform=fixture.AddTransformOp(opSuffix="survey")
            self.survey_transform.Set(init)
    c=Cell()
    spec=json.loads((root/"spec.json").read_text()); qs=np.array(spec["poses"])
    tool_path=c.cams["wrist"].prim_path.rsplit("/",1)[0]
    if not tool_path.endswith("/tool_mount"): raise ValueError("missing physical tool mount")
    mount=np.eye(4);mount[:3,3]=[.003,-.002,.270];mount[:3,:3]=Rotation.from_euler("xyz",[4,-3,7],degrees=True).as_matrix()
    clock=dict(left=.031,right=-.024)
    target=UsdGeom.Xform.Define(c.stage,tool_path+"/SurveyTarget")
    target.AddTransformOp().Set(Gf.Matrix4d(*mount.T.ravel().tolist()))
    body=UsdGeom.Cube.Define(c.stage,target.GetPath().AppendChild("Cube"))
    body.CreateSizeAttr(.084);body.CreateDisplayColorAttr([(1.,1.,1.)])
    stem=UsdGeom.Cube.Define(c.stage,target.GetPath().AppendChild("Stem"))
    stem.CreateSizeAttr(1.); stem.AddTranslateOp().Set(Gf.Vec3d(0,0,-.065))
    stem.AddScaleOp().Set(Gf.Vec3f(.025,.025,.046))
    for key,corners in spec["corners"].items():
        a,b,_,d=np.array(corners)
        n=np.mean(corners,0)/.042
        points=[]; indices=[]
        for y,x in np.argwhere(np.asarray(spec["bits"][key])==0):
            idx=len(points)
            for xx,yy in [(x,y),(x,y+1),(x+1,y+1),(x+1,y)]:
                points.append(tuple(a+xx*(b-a)/6+yy*(d-a)/6+.00005*n))
            indices.extend(range(idx,idx+4))
        mesh=UsdGeom.Mesh.Define(c.stage,target.GetPath().AppendChild("Face"+key))
        mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([4]*(len(indices)//4))
        mesh.CreateFaceVertexIndicesAttr(indices);mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([(.002,.002,.002)])
    cams={}; nominal={}; true={}; K={}
    seed=np.random.default_rng(179)
    for v in clock:
        camera=c.cams[v];p,q=camera.get_world_pose(camera_axes="ros")
        T=np.eye(4);T[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix();T[:3,3]=p
        nominal[v]=T.tolist();T[:3,3]+=seed.uniform(-.025,.025,3)
        T[:3,:3]=Rotation.from_rotvec(seed.uniform(-.025,.025,3)).as_matrix()@T[:3,:3]
        camera.set_world_pose(T[:3,3],np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1),camera_axes="ros")
        true[v]=T.tolist();K[v]=opencv_intrinsics(camera.get_intrinsics_matrix())
        ann=rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach(rep.create.render_product(camera.prim_path,(640,360)));cams[v]=ann
    nominal_mount=np.eye(4);nominal_mount[2,3]=.27
    data=dict(fit_images=[],test_images=[],test_dwells=list(range(len(qs))),measured_q=[],robot_time=[],fixture_contact=[],
              nominal_side=nominal,nominal_mount=nominal_mount.tolist(),surveyed_target_m=spec["corners"])
    c.gripper_target=.18
    steps=[]
    for sweep,order in enumerate((qs,qs[::-1])):
        for i,dst in enumerate(order):
            src=steps[-1][0] if steps else dst
            for u in np.linspace(0,1,7)[1:]:
                steps.append((src+(dst-src)*(3*u*u-2*u**3),sweep))
            steps.extend([(dst,sweep)]*2)
    for i,(q,sweep) in enumerate(steps):
        c.world.play();c.q_target=q;c._apply_targets(teleport=True);c.world.step(render=True)
        rep.orchestrator.step(rt_subframes=2,delta_time=0.,pause_timeline=False)
        ts=i*.2
        data["measured_q"].append(c.robot.get_joint_positions()[c.arm_dof_indices].tolist())
        data["robot_time"].append(ts)
        if i in (0,len(steps)-1):continue
        for v,ann in cams.items():
            filename=f"{i}_{v}.png"
            Image.fromarray(np.asarray(ann.get_data())[:,:,:3]).save(root/filename)
            data[("fit_images","test_images")[sweep]].append(dict(view=v,time=ts-clock[v],K=K[v],image=filename,
                         dwell=(i//8)%len(qs) if i%8>=6 else None))
    target.GetVisibilityAttr().Set("invisible")
    truth=dict(table_points=[[x,y,0.] for x in [.40,.60,.80] for y in [-.16,.17]],
               fixture_checks=[],side=true,tool_target=mount.tolist(),offset_s=clock)
    local=np.array([[x,y,0.] for x in [-.125,.125] for y in [-.115,.115]])
    for i,(x,y,angle) in enumerate(((.52,-.08,-80),(.66,-.06,-105),(.59,.10,-91))):
        theta=np.deg2rad(angle); R=Rotation.from_euler("z",theta)
        F=np.eye(4);F[:3,:3]=R.as_matrix();F[:3,3]=[x,y,0.]
        c.survey_transform.Set(Gf.Matrix4d(*F.T.ravel().tolist()))
        c.world.play();c.world.step(render=True);rep.orchestrator.step(rt_subframes=4,delta_time=0.)
        readback=np.array(c.survey_fixture.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        if not np.allclose(readback,F,atol=1e-5): raise ValueError("fixture replay transform stale")
        views={}
        for v,ann in cams.items():
            filename=f"contact_{i}_{v}.png"
            Image.fromarray(np.asarray(ann.get_data())[:,:,:3]).save(root/filename)
            views[v]=dict(K=K[v],image=filename)
        data["fixture_contact"].append(dict(xy_yaw_init=[.594,.009,-np.pi/2],views=views))
        truth["fixture_checks"].append(dict(placement=i,local=local.tolist(),world=(R.apply(local)+[x,y,0]).tolist()))
    (root/"capture.json").write_text(json.dumps(data));(root/"withheld.json").write_text(json.dumps(truth))


if __name__=="__main__" and sys.argv[1]=="--convert-legacy":
    convert_legacy(Path(sys.argv[2]),Path(sys.argv[3]))
elif __name__=="__main__":
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"renderer":"RayTracedLighting"})
    try: capture(Path(sys.argv[1]))
    finally: app.close()
