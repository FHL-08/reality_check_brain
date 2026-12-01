"""Offline eye-to-hand bundle adjustment. Robot time = camera time + fitted offset."""

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from brain.perception.online_calibration import contact_pose, inverse_information, project_points, retract


SIDES = ("left", "right")
HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, .615173307])
# Reference configurations for simulation and operator teaching, not robot commands.
OFFSETS_DEG = np.array([
    [9,11,-36,36,-12,15], [-18,-22,-9,48,0,-45], [9,-44,9,36,-12,-45],
    [27,-33,9,12,-12,60], [27,-44,9,24,-12,45], [27,-11,-36,0,-24,60],
    [-9,-33,0,48,-24,-30], [27,-44,27,-12,-12,60], [0,-44,18,36,0,-45],
    [36,-44,0,-12,36,-45], [-36,11,-27,48,0,-15], [-18,-44,18,12,48,0],
])


def faces():
    """Right, down and outward axes of five 60 mm ArUco tags on an 84 mm cube."""
    result = {}
    for i,n in enumerate(np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1]])):
        down = np.array([0,0,-1]) if i<4 else np.array([0,-1,0])
        right = np.cross(n,down)
        result[i] = (.042*n + .030*np.array([-right-down,right-down,right+down,-right+down]))
    return result


def edge_corners(gray, quad):
    """Corners as intersections of total-least-squares lines through sub-pixel step-edge points.

    Saddle refinement pulls convex marker corners inward; AprilTag refinement reports shifted
    pixel coordinates. Bilinear samples here use OpenCV pixel centres, so no conversion follows.
    Contour vertices lie within one pixel of the true edge: search one pixel past that, and stay
    the same distance away from the neighbouring sides.
    """
    g = np.asarray(gray, float)
    centre = quad.mean(0)
    offsets = np.arange(-2., 2.01, .125)
    lines = []
    for a, b in zip(quad, np.roll(quad, -1, 0)):
        length = np.linalg.norm(b-a)
        t = (b-a)/length
        n = np.r_[t[1], -t[0]]
        n = n if n@(a-centre) > 0 else -n
        points = a + np.arange(2., length-2.)[:, None]*t
        if len(points) < 2:
            return None
        xy = points[:, None, :] + offsets[None, :, None]*n
        profile = map_coordinates(g, [xy[..., 1], xy[..., 0]], order=1, mode="nearest")
        slope = np.gradient(profile, offsets, axis=1)  # dark marker inside, white border outside
        # Peak of the edge response, refined by a parabola. An unblurred step has an exactly flat
        # peak; its centre is the edge.
        top = slope == slope.max(1, keepdims=True)
        first, last = top.argmax(1), len(offsets)-1-top[:, ::-1].argmax(1)
        k = np.clip((first+last)//2, 1, len(offsets)-2)
        r = np.arange(len(points))
        y0, y1, y2 = slope[r, k-1], slope[r, k], slope[r, k+1]
        curvature = y0 - 2*y1 + y2
        step = np.where(curvature < 0, .5*(y0-y2)/np.where(curvature < 0, curvature, -1), (first+last)/2-k)
        edge = points + (offsets[k] + step*(offsets[1]-offsets[0]))[:, None]*n
        mean = edge.mean(0)
        lines.append((mean, np.linalg.svd(edge-mean)[2][0]))
    corners = []
    for (p, u), (q, v) in zip([lines[-1], *lines[:-1]], lines):
        corners.append(p + np.linalg.solve(np.c_[u, -v], q-p)[0]*u)
    return np.array(corners)


def detect_target(rgb, surveyed):
    """Outer black corners in OpenCV pixels (centres at integers), the convention of a rectified K."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    found = [] if ids is None else [(int(i), edge_corners(gray, c.reshape(4, 2)))
                                     for i, c in zip(ids.ravel(), corners, strict=True) if int(i) in surveyed]
    found = [(i, uv) for i, uv in found if uv is not None]
    if len({i for i,_ in found}) != len(found):
        raise ValueError("ambiguous repeated target ID")
    return [(surveyed[i], uv) for i,uv in found]


def pixel_noise(residual, sizes, n_parameters):
    """Per-camera RMS pixel error, unbiased for the fitted parameters shared across cameras.

    White-noise covariance only: a systematic error common to a whole campaign is absorbed by the
    parameters and is not visible here. Independent campaigns must measure that floor.
    """
    dof = 1 - n_parameters / len(residual)
    parts = np.split(np.asarray(residual), np.cumsum(sizes)[:-1])
    return np.array([np.sqrt(p @ p / (len(p) * dof)) for p in parts])


def matrices(poses):
    poses = np.asarray(poses,dtype=float)
    if (poses.ndim!=3 or poses.shape[1:]!=(4,4) or not np.isfinite(poses).all()
        or not np.allclose(poses[:,3],[0,0,0,1]) or not np.allclose(
            poses[:,:3,:3].transpose(0,2,1)@poses[:,:3,:3],np.eye(3),atol=1e-6)
        or not np.allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=1e-6)):
        raise ValueError("expected finite proper rigid transforms")
    return poses


def fit_target(times, world_tool, observations, nominal, tool_target, *, offset_bound=.10):
    """Fit 20 unknowns without any survey-validation points or simulated truth.

    observations: records with view, time, K, xyz (target frame), uv (rectified pixels).
    Bracketing robot samples must cover the complete offset search, not just initial time.
    """
    ts = np.asarray(times,dtype=float)
    tool = matrices(world_tool)
    cameras = matrices([nominal[v] for v in SIDES])
    mount = matrices([tool_target])[0]
    if ts.shape!=(len(tool),) or len(ts)<3 or not np.isfinite(ts).all() or np.any(np.diff(ts)<=0):
        raise ValueError("invalid robot timestamps")
    if not 0 < offset_bound or not np.isfinite(offset_bound):
        raise ValueError("invalid clock search bound")
    tr = interp1d(ts,tool[:,:3,3],axis=0,bounds_error=True)
    rot = Slerp(ts, Rotation.from_matrix(tool[:,:3,:3]))
    groups = []
    for v in SIDES:
        records = [o for o in observations if o["view"]==v]
        if not records:
            raise ValueError(f"missing {v} target pixels")
        tt = np.array([o["time"] for o in records])
        if not np.isfinite(tt).all() or min(tt)-offset_bound<ts[0] or max(tt)+offset_bound>ts[-1]:
            raise ValueError("robot clock does not bracket offset search")
        K = np.asarray(records[0]["K"])
        xyz = [np.asarray(o["xyz"]) for o in records]
        xy = [np.asarray(o["uv"]) for o in records]
        if (K.shape!=(3,3) or min(K[0,0],K[1,1])<=0 or not np.isfinite(K).all()
            or not np.allclose(K[2],[0,0,1]) or any(not np.allclose(o["K"],K) for o in records)
            or any(a.ndim!=2 or a.shape[1]!=3 or b.shape!=(len(a),2) or len(a)<4
                   or not np.isfinite(a).all() or not np.isfinite(b).all() for a,b in zip(xyz,xy,strict=True))):
            raise ValueError("invalid target correspondences")
        centres=np.array([a.mean(0) for a in xy])
        if len(np.unique(centres>K[:2,2],axis=0))<4:
            raise ValueError(f"{v}: missing observed target quadrant")
        groups.append((tt,K,np.concatenate(xyz),np.concatenate(xy),np.repeat(np.arange(len(tt)),list(map(len,xyz)))))

    def predicted(x, i):
        tt,K,xyz,uv,ix=groups[i]
        T=retract(mount,x[12:18])
        Rt=rot(tt+x[18+i]).as_matrix()
        pts=np.einsum("nij,nj->ni",Rt[ix],xyz@T[:3,:3].T+T[:3,3])+tr(tt+x[18+i])[ix]
        C=retract(cameras[i],x[6*i:6*i+6])
        cam=(pts-C[:3,3])@C[:3,:3]
        return (cam@K.T)[:,:2]/np.maximum(.001,cam[:,2:]),cam[:,2]

    def residual(x):
        return np.concatenate([(predicted(x,i)[0]-g[3]).ravel() for i,g in enumerate(groups)])
    bound=np.r_[np.full(18,np.inf),offset_bound,offset_bound]
    scale=np.r_[np.tile([.1,.1,.1,1.,1.,1.],3),.1,.1]
    fit=least_squares(residual,np.zeros(20),bounds=(-bound,bound),x_scale=scale)
    if not fit.success or np.any(fit.active_mask):
        raise ValueError("target/clock solution failed or reached offset search boundary")
    sizes=[2*len(g[3]) for g in groups]
    noise=pixel_noise(fit.fun,sizes,fit.x.size)
    # The estimate is ordinary least squares; its covariance is the OLS sandwich with the per-camera
    # noise, (J'J)^-1 J' S J (J'J)^-1, not a weighted-least-squares information inverse.
    J=fit.jac*scale
    bread,s=inverse_information(J)
    cov=bread@(J.T@(J*np.repeat(noise,sizes)[:,None]**2))@bread
    condition=s[0]/s[-1]
    if condition>1e4:
        raise ValueError(f"ill-conditioned scaled target Jacobian: {condition:.3g}")
    x=fit.x
    depth_spans=[]
    errors={}
    for i,(tt,_,_,uv,ix) in enumerate(groups):
        pred,z=predicted(x,i)
        depths=np.array([z[ix==j].mean() for j in range(len(tt))])
        depth_spans.append(float(np.ptp(depths)))
        R=rot(tt+x[18+i])
        turns=(R*R[0].inv()).as_rotvec()
        if np.linalg.svd(turns,compute_uv=False)[1]/np.sqrt(len(tt))<np.deg2rad(10):
            raise ValueError("capture lacks rotations about two independent axes")
        if z.min()<=0 or depth_spans[-1]<.15:
            raise ValueError("capture lacks positive depth or 150 mm depth span")
        thirds=np.histogram(depths,bins=np.linspace(depths.min(),depths.max(),4))[0]
        if not thirds.all():
            raise ValueError(f"{SIDES[i]}: missing near, middle or far target depth")
        errors[SIDES[i]]=float(np.percentile(np.linalg.norm(pred-uv,axis=1),90))
    cov=cov*np.outer(scale,scale)
    return dict(side={v:retract(cameras[i],x[6*i:6*i+6]).tolist() for i,v in enumerate(SIDES)},
                tool_target=retract(mount,x[12:18]).tolist(),offset_s=dict(zip(SIDES,x[18:].tolist(),strict=True)),
                condition=float(condition),rank=len(s),singular_values=s.tolist(),depth_span_m=depth_spans,
                covariance=cov.tolist(),p90_px=errors,noise_px=dict(zip(SIDES,noise.tolist(),strict=True)),
                covariance_origins={**{v:cameras[i].tolist() for i,v in enumerate(SIDES)},
                                    "tool_target":mount.tolist()})


def fit_contact_plane(side, placements):
    """Table from three independent fixture placements. No stylus points accepted."""
    if len(placements)<3:
        raise ValueError("need three fixture placements")
    if any(set(p["views"])!=set(SIDES) for p in placements):
        raise ValueError("need two side images for every fixture placement")
    init=np.r_[np.zeros(3),np.concatenate([p["xy_yaw_init"] for p in placements])]
    def residual(x):
        r=[]
        for i,p in enumerate(placements):
            F=contact_pose(x[:3],x[3+3*i:6+3*i])
            for v,o in p["views"].items():
                pts=np.asarray(o["xyz_fixture"])@F[:3,:3].T+F[:3,3]
                cam=(pts-np.asarray(side[v])[:3,3])@np.asarray(side[v])[:3,:3]
                uv=(cam@np.asarray(o["K"]).T)[:,:2]/np.maximum(.001,cam[:,2:])
                r.append((uv-np.asarray(o["uv"])).ravel())
        return np.concatenate(r)
    fit=least_squares(residual,init,x_scale="jac")
    if not fit.success: raise ValueError("fixture contact fit failed")
    xy=fit.x[3:].reshape(-1,3)[:,:2]
    for i,p in enumerate(placements):
        F=contact_pose(fit.x[:3],fit.x[3+3*i:6+3*i])
        for v,o in p["views"].items():
            _,front=project_points(np.asarray(o["xyz_fixture"])@F[:3,:3].T+F[:3,3],np.asarray(side[v]),np.asarray(o["K"]))
            if not front.all(): raise ValueError("fitted fixture behind camera")
    if np.linalg.svd(xy-xy.mean(0),compute_uv=False)[-1]<.025:
        raise ValueError("fixture placements need noncollinear spatial coverage")
    C,_=inverse_information(fit.jac/pixel_noise(fit.fun,[fit.fun.size],fit.x.size)[0])
    return dict(plane=fit.x[:3].tolist(),placements=fit.x[3:].reshape(-1,3).tolist(),
                conditional_covariance=C[:3,:3].tolist())
