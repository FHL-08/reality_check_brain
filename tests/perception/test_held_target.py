import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from brain.perception.held_target import SIDES, faces, fit_contact_plane, fit_target
from brain.perception.online_calibration import contact_pose, project_points, retract


def test_joint_mount_side_and_clock_with_disjoint_contact_evidence():
    K=np.array([[465.,0,320.],[0,465.,180.],[0,0,1.]])
    times=np.linspace(-.3,8.3,861)
    def tool(t):
        T=np.eye(4)
        T[:3,3]=[.27*np.sin(2*t),.21*np.cos(3*t),.85+.18*np.sin(t)]
        T[:3,:3]=Rotation.from_euler("xyz",[.48*np.sin(t),.52*np.cos(1.5*t),.41*np.sin(2*t)]).as_matrix()
        return T
    cam={v:retract(np.eye(4),np.array([s*.08,0.,0.,0.,.02*s,0.])) for s,v in zip([-1,1],SIDES)}
    mount=retract(np.eye(4),np.array([.005,.003,.2,.05,-.1,.03]))
    xyz=np.concatenate(list(faces().values())[:2])
    observations=[]
    offsets=dict(left=.033,right=-.019)
    rng=np.random.default_rng(5); sigma=dict(left=.15,right=.3)
    for v in SIDES:
        for t in np.linspace(.12,7.88,42):
            T=tool(t)@mount
            uv,_=project_points(xyz@T[:3,:3].T+T[:3,3],cam[v],K)
            observations.append(dict(view=v,time=t-offsets[v],xyz=xyz,uv=uv+rng.normal(0,sigma[v],uv.shape),K=K))
    delta=np.array([.025,-.016,.029,-.03,.018,.023])
    result=fit_target(times,[tool(t) for t in times],observations,{v:retract(p,delta) for v,p in cam.items()},
                      retract(mount,-delta))
    assert result["rank"]==20
    C=np.array(result["covariance"])
    for i,v in enumerate(SIDES):
        # Estimated per-camera pixel noise sets the covariance, not an assumed unit pixel.
        assert result["noise_px"][v]==pytest.approx(sigma[v],rel=.1)
        np.testing.assert_allclose(result["side"][v],cam[v],atol=1e-3)
        origin=np.asarray(result["covariance_origins"][v])
        def chart(T):
            T=np.asarray(T)
            return np.r_[T[:3,3]-origin[:3,3],Rotation.from_matrix(T[:3,:3]@origin[:3,:3].T).as_rotvec()]
        e=chart(result["side"][v])-chart(cam[v])
        assert e@np.linalg.solve(C[6*i:6*i+6,6*i:6*i+6],e)<chi2.ppf(.999,6)
        assert abs(result["offset_s"][v]-offsets[v])<.001
    np.testing.assert_allclose(result["tool_target"],mount,atol=1e-3)
    with pytest.raises(ValueError):
        fit_target(times,[tool(0) for t in times],observations,cam,mount)
    with pytest.raises(ValueError,match="quadrant"):
        fit_target(times,[tool(t) for t in times],[dict(o,uv=o["uv"]*0+100) for o in observations],cam,mount)
    plane=np.array([.014,-.011,.8])
    pts=np.array([[x,y,z] for x in [-.08,.08] for y in [-.07,.07] for z in [0,.03]])
    placements=[]
    for xy in [[.12,0,0],[-.1,.11,.5],[-.1,-.11,-.5]]:
        F=contact_pose(plane,xy)
        views={v:dict(xyz_fixture=pts,uv=project_points(pts@F[:3,:3].T+F[:3,3],cam[v],K)[0],K=K) for v in SIDES}
        placements.append(dict(xy_yaw_init=xy,views=views))
    # Bring zero nominal table into the projection domain of this synthetic rig.
    for v in SIDES: cam[v]=np.array(cam[v]);cam[v][2,3]-=.8
    result=fit_contact_plane(cam,placements)
    np.testing.assert_allclose(result["plane"],plane-[0,0,.8],atol=1e-7)


def test_simulated_capture_reports_opencv_intrinsics():
    from scripts.perception_target_rtx import opencv_intrinsics
    # Kit puts the optical axis at the image centre in pixel-edge coordinates.
    K=opencv_intrinsics([[346.5,0,320.],[0,346.5,180.],[0,0,1.]])
    np.testing.assert_allclose(K,[[346.5,0,319.5],[0,346.5,179.5],[0,0,1.]])


def test_survey_covariance_matches_monte_carlo_spread():
    """The OLS sandwich with estimated per-camera noise must be neither wide nor narrow: over
    independent noise draws the mean camera NEES is near its chi-square mean of 6."""
    K=np.array([[465.,0,320.],[0,465.,180.],[0,0,1.]])
    times=np.linspace(-.3,8.3,861)
    def tool(t):
        T=np.eye(4)
        T[:3,3]=[.27*np.sin(2*t),.21*np.cos(3*t),.85+.18*np.sin(t)]
        T[:3,:3]=Rotation.from_euler("xyz",[.48*np.sin(t),.52*np.cos(1.5*t),.41*np.sin(2*t)]).as_matrix()
        return T
    cam={v:retract(np.eye(4),np.array([s*.08,0.,0.,0.,.02*s,0.])) for s,v in zip([-1,1],SIDES)}
    mount=retract(np.eye(4),np.array([.005,.003,.2,.05,-.1,.03]))
    xyz=np.concatenate(list(faces().values())[:2])
    sigma=dict(left=.15,right=.3)
    clean={v:[(t,project_points(xyz@(tool(t)@mount)[:3,:3].T+(tool(t)@mount)[:3,3],cam[v],K)[0])
              for t in np.linspace(.12,7.88,42)] for v in SIDES}
    nees={v:[] for v in SIDES}
    for seed in range(16):
        rng=np.random.default_rng(100+seed)
        obs=[dict(view=v,time=t,xyz=xyz,uv=uv+rng.normal(0,sigma[v],uv.shape),K=K) for v in SIDES for t,uv in clean[v]]
        result=fit_target(times,[tool(t) for t in times],obs,cam,mount)
        C=np.array(result["covariance"])
        for i,v in enumerate(SIDES):
            o=np.asarray(result["covariance_origins"][v])
            chart=lambda T:np.r_[np.asarray(T)[:3,3]-o[:3,3],Rotation.from_matrix(np.asarray(T)[:3,:3]@o[:3,:3].T).as_rotvec()]
            e=chart(result["side"][v])-chart(cam[v])
            nees[v].append(e@np.linalg.solve(C[6*i:6*i+6,6*i:6*i+6],e))
    for v in SIDES:
        # Mean of 16 chi2(6) draws has standard deviation 0.87; a unit-pixel covariance gives ~0.1-0.6.
        assert 3 < np.mean(nees[v]) < 12, (v, np.mean(nees[v]))
