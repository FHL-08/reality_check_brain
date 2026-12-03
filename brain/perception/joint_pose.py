"""Shared identity and CAD pose from simultaneous image modes. No single-view metric depth."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from pathlib import Path

import cv2
import math
import multiprocessing
import multiprocessing.shared_memory
import multiprocessing.resource_tracker
import os
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit, logsumexp, softmax
from scipy.stats import norm

from brain.perception.contours import gradients, peaks, support_points
from brain.perception.association import partition
from brain.perception.keypoint_observations import PARTS, heatmap_pixels
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.online_calibration import project_points, retract
from brain.perception.pose_distribution import calibration, quotient_error, require


@dataclass
class Modes:
    K: np.ndarray
    T: np.ndarray
    grad: np.ndarray
    uv: np.ndarray
    classes: np.ndarray
    reg: np.ndarray
    ray: np.ndarray
    endpoints: np.ndarray
    occluder: np.ndarray | None
    threshold: float = -np.inf
    heat: np.ndarray | None = None
    shared_rotation: np.ndarray | None = None


@cache
def sensor_model():
    return json.loads(Path(__file__).with_name("observation_r3.json").read_text())


def pose_features(o):
    return np.r_[1.,np.log(len(o["views"])),np.log1p(o["area_px"]),
                 o["object_type"]=="nut",o["object_type"]=="washer"]


def detection_features(radius, fraction):
    return np.column_stack([np.ones(len(radius)),np.log(np.maximum(1,(2*radius)**2)),fraction])


def retained(features, threshold):
    """P(a visible part keeps a heatmap peak above this view's first omitted maximum).

    Fitted on MuJoCo seeds 2-7: a logistic for owning any local maximum, and a Gaussian on the
    logit height of its best maximum. The view's observed truncation level enters directly."""
    (model,)=require(calibration(),"detection")
    sigma=model["height_sigma"]
    tail=1. if not np.isfinite(threshold) else norm.sf((threshold-features@model["height"])/sigma)
    return expit(features[:,:len(model["peak"])]@model["peak"])*tail


_FIT_POOL_ESTIMATOR = None
_MODE_ARRAY_FIELDS = ("K", "T", "grad", "uv", "classes", "reg", "ray", "endpoints",
                      "occluder", "heat", "shared_rotation")


def _fit_pool_worker_init(estimator):
    """Receive the static estimator once in each persistent fit worker."""
    global _FIT_POOL_ESTIMATOR
    _FIT_POOL_ESTIMATOR = estimator


def _pack_modes_shared(modes):
    """Pack variable-sized mode arrays into one shared-memory segment for zero-copy workers."""
    layout = {}
    chunks = []
    offset = 0
    for view, mode in modes.items():
        fields = {}
        for field in _MODE_ARRAY_FIELDS:
            value = getattr(mode, field)
            if value is None:
                fields[field] = None
                continue
            arr = np.ascontiguousarray(value)
            data = arr.tobytes()
            fields[field] = (offset, arr.dtype.str, tuple(arr.shape))
            chunks.append(data)
            offset += len(data)
        layout[view] = {"threshold": float(mode.threshold), "fields": fields}
    blob = b"".join(chunks)
    shm = multiprocessing.shared_memory.SharedMemory(create=True, size=max(1, len(blob)))
    if blob:
        shm.buf[:len(blob)] = blob
    return shm, layout


def _unpack_modes_shared(shm, layout):
    modes = {}
    for view, entry in layout.items():
        values = {}
        for field, spec in entry["fields"].items():
            if spec is None:
                values[field] = None
                continue
            offset, dtype, shape = spec
            dt = np.dtype(dtype)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            values[field] = np.frombuffer(shm.buf[offset:offset + nbytes], dtype=dt).reshape(shape)
        modes[view] = Modes(values["K"], values["T"], values["grad"], values["uv"], values["classes"],
                            values["reg"], values["ray"], values["endpoints"], values["occluder"],
                            entry["threshold"], values["heat"], values["shared_rotation"])
    return modes


def _fit_mode_shared_worker(task):
    """Fit one seed in a persistent worker using shared-memory mode arrays."""
    label, start, views, assignment, shm_name, layout, plane, calibration_covariance, vertices, part, held_centre = task
    shm = multiprocessing.shared_memory.SharedMemory(name=shm_name)
    # Parent owns unlinking. Prevent each short-lived worker resource tracker from treating the
    # intentionally shared segment as a worker-owned leak.
    multiprocessing.resource_tracker.unregister(shm._name, "shared_memory")
    try:
        modes = _unpack_modes_shared(shm, layout)
        result = (label, _FIT_POOL_ESTIMATOR._fit_mode(start, views, assignment, modes, plane,
                                                       calibration_covariance, vertices, part, held_centre))
        del modes
        return result
    finally:
        shm.close()


def part_presence(classes):
    """Detector evidence that any catalogue part is present.

    Part channels are independent sigmoid heads. Class uncertainty splits mass across similar
    nuts/washers, so the maximum channel is not the foreground probability.
    """
    p = np.clip(classes, 0.0, 1.0)
    return 1.0 - np.prod(1.0 - p, axis=0)


def image_modes(frame, maps, T, occluder=None):
    hm, reg = maps
    prob = hm[:len(PARTS)].max(0)
    maxima = prob == cv2.dilate(prob, np.ones((3,3),np.uint8))
    y,x = np.nonzero(maxima)
    # Quadrature budget for multimodal association, not a confidence cut. The first omitted
    # maximum is observed: a part is retained only if its own peak exceeds it (detected_probability).
    order = np.argsort(-prob[y,x], kind="stable")
    budget = sensor_model()["peak_budget"]
    threshold = float(logit(np.clip(prob[y[order[budget]],x[order[budget]]],1e-7,1-1e-7))) if len(order)>budget else -np.inf
    take = order[:budget]
    y,x=y[take],x[take]
    uv=heatmap_pixels(x,y,reg[:2,y,x].T)
    end=heatmap_pixels(x[:,None],y[:,None],16*reg[3:7,y,x].T.reshape(-1,2,2))
    ray=np.column_stack([uv,np.ones(len(uv))]) @ np.linalg.inv(frame.K).T @ T[:3,:3].T
    ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    return Modes(frame.K,T,gradients(frame.rgb),uv,hm[:len(PARTS),y,x].T,reg[:,y,x].T,ray,end,occluder,
                 threshold,prob)




def _hat(v):
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _so3_right_jacobian(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * X + (X @ X) / 6.0
    return (np.eye(3) - ((1.0 - math.cos(theta)) / theta**2) * X
            + ((theta - math.sin(theta)) / theta**3) * (X @ X))


def _so3_left_jacobian(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * X + (X @ X) / 6.0
    return (np.eye(3) + ((1.0 - math.cos(theta)) / theta**2) * X
            + ((theta - math.sin(theta)) / theta**3) * (X @ X))


def _so3_left_jacobian_inverse(x):
    x = np.asarray(x, dtype=np.float64)
    theta = float(np.linalg.norm(x))
    X = _hat(x)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * X + (X @ X) / 12.0
    return (np.eye(3) - 0.5 * X
            + (1.0 / theta**2 - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))) * (X @ X))


def _projection_jacobian(world, T, K):
    q = np.asarray(world, dtype=np.float64)
    p = (q - T[:3, 3]) @ T[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    px, py, pz = map(float, p)
    Jc = np.array([[fx / pz, 0.0, -fx * px / pz**2],
                   [0.0, fy / pz, -fy * py / pz**2]])
    return Jc @ T[:3, :3].T


def _projection_jacobians(world, T, K):
    world = np.asarray(world, dtype=np.float64)
    p = (world - T[:3, 3]) @ T[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    z = p[:, 2]
    Jc = np.zeros((len(world), 2, 3))
    Jc[:, 0, 0] = fx / z
    Jc[:, 1, 1] = fy / z
    Jc[:, 0, 2] = -fx * p[:, 0] / z**2
    Jc[:, 1, 2] = -fy * p[:, 1] / z**2
    return Jc @ T[:3, :3].T


def _hat_batch(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1] = -v[:, 2];out[:, 0, 2] = v[:, 1]
    out[:, 1, 0] = v[:, 2];out[:, 1, 2] = -v[:, 0]
    out[:, 2, 0] = -v[:, 1];out[:, 2, 1] = v[:, 0]
    return out


def _projection_correction_jacobians(world, T, K, correction):
    """Pixel derivative wrt one camera's world-axis retract correction."""
    world = np.asarray(world, dtype=np.float64)
    correction = np.asarray(correction, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3] + correction[:3]
    xrot = correction[3:]
    inverse_rotation = Rotation.from_rotvec(-xrot).as_matrix()
    cam = retract(T, correction)
    p = (world - t) @ cam[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    z = p[:, 2]
    Jc = np.zeros((len(world), 2, 3))
    Jc[:, 0, 0] = fx / z
    Jc[:, 1, 1] = fy / z
    Jc[:, 0, 2] = -fx * p[:, 0] / z**2
    Jc[:, 1, 2] = -fy * p[:, 1] / z**2
    dtranslation = -R.T @ inverse_rotation
    rotated_rel = (world - t) @ inverse_rotation.T
    drotation = np.matmul(R.T, _hat_batch(rotated_rel) @ _so3_left_jacobian(-xrot))
    dpose = np.concatenate((np.broadcast_to(dtranslation, (len(world), 3, 3)), drotation), axis=2)
    return Jc @ dpose


def _landmark_residual(noise, delta, score, in_front, area):
    """Robust residual, its hit probability, scale, and scale derivative in one evaluation."""
    square = np.einsum("ij,ij->i", delta, delta)
    _, peak, tail = noise.terms(score, square, area)
    hit_log = np.where(in_front, peak + tail, -np.inf)
    loss = 2 * np.maximum(0.0, np.logaddexp(0.0, peak) - np.logaddexp(0.0, hit_log))
    ratio = expit(peak) * (noise.dof + noise.dimension) / (noise.dof * noise.sigma_px**2)
    scale = np.sqrt(np.divide(loss, square, out=ratio.copy(), where=square > 1e-12))
    residual = delta * scale[:, None]
    residual[~in_front] = 0
    residual[~in_front, 0] = np.sqrt(loss[~in_front])
    active = in_front & np.isfinite(hit_log) & (loss > 0.0) & (square > 1e-12)
    dloss = ((noise.dof + noise.dimension) * expit(hit_log)
             / (noise.dof * noise.sigma_px**2 + square))
    dscale = np.zeros_like(scale)
    numerator = np.zeros_like(scale)
    numerator[active] = ((dloss[active] * square[active] - loss[active])
                         / (2.0 * scale[active] * square[active]**2))
    dscale[active] = numerator[active]
    return residual, expit(hit_log), scale, dscale


def triangulate(cameras, rays, weights=None):
    projectors=np.eye(3)-rays[:,:,None]*rays[:,None,:]
    if weights is not None: projectors=projectors*weights[:,None,None]
    A=projectors.sum(0)
    if np.linalg.matrix_rank(A)<3:
        raise ValueError("parallel rays cannot localize an object")
    return np.linalg.solve(A,np.einsum("nij,nj->i",projectors,cameras))


class JointPose:
    def __init__(self, assets):
        cfg=json.loads(Path(__file__).with_name("part_noise.json").read_text())
        self.center=LandmarkNoise(**cfg["part"])
        self.sensor = sensor_model()
        self.edge=LandmarkNoise(**self.sensor["part_edge"])
        self.confusion=np.asarray(self.sensor["confusion"])
        table=json.loads((assets/"cell/cell.json").read_text())["table"]
        self.table_size=np.asarray(table["size"])
        self.table_xy=np.asarray(table["centre_xy"])
        self.table_yaw=np.deg2rad(table["yaw_deg"])
        self.cad={}
        manifest=json.loads((assets/"fasteners/manifest.json").read_text())
        for part in manifest["parts"]:
            path=assets/"fasteners"/part["file"]
            xyz=trimesh.load_mesh(path,process=False).vertices
            self.cad[path.stem]=(xyz[ConvexHull(xyz).vertices],part)

        self.scene_height=max(np.ptp(v,axis=0).max() for v,_ in self.cad.values())
        self.allowed_classes = None

    def detected_probability(self, X, m, size):
        uv,front=project_points(np.atleast_2d(X),m.T,m.K)
        z=((np.atleast_2d(X)-m.T[:3,3])@m.T[:3,:3])[:,2]
        focal=np.sqrt(m.K[0,0]*m.K[1,1])
        radius=.5*focal*size/np.maximum(z,np.finfo(float).eps)
        low=np.maximum(uv-radius[:,None],0)
        high=np.minimum(uv+radius[:,None],[640,360])
        fraction=np.maximum(high-low,0).prod(1)/np.maximum((2*radius)**2,1)
        if m.occluder is not None:
            x,y=np.clip(np.rint(uv).astype(int),0,[639,359]).T
            depth=m.occluder[y,x]
            fraction*=((depth<=0)|(z-size/2<=depth))
        return front*(fraction>0)*retained(detection_features(radius,fraction),m.threshold)

    def associate(self, modes, plane, held_centre=None, calibration_covariance=None):
        """Select mutually exclusive stereo groupings. Unclaimed peaks remain Bernoulli objects."""
        views=list(modes)
        prob={v:m.classes/np.maximum(m.classes.sum(1,keepdims=True),1e-30)@self.confusion for v,m in modes.items()}
        a,b=self.sensor["foreground"]
        presence={v:part_presence(m.classes.T) for v,m in modes.items()}
        odds={v:a+b*logit(np.clip(presence[v],1e-7,1-1e-7)) for v,m in modes.items()}
        candidates={}; singles={}
        normal=np.r_[-np.array(plane[:2]),1.]
        volume=self.table_size.prod()*self.scene_height
        def log_detection(X, m, size):
            detected = float(self.detected_probability(X, m, size)[0])
            return 0.0 if detected > 0.0 else -np.inf

        for v,m in modes.items():
            for i,r in enumerate(m.ray):
                origin=m.T[:3,3]; name=PARTS[prob[v][i].argmax()]
                verts=self.cad[name][0]
                size=np.ptp(verts,axis=0).max()
                height=(np.ptp(verts[:,1]) if name.startswith("bolt") else np.ptp(verts[:,2]))/2
                # Gaussian table-height prior plus finite workspace depth handles grazing rays.
                mu=np.linalg.norm(np.r_[self.table_xy,plane[2]]-origin)
                var=self.table_size.max()**2/12
                hvar=(self.scene_height**2)/12
                slope=normal@r
                depth=(mu/var+slope*(plane[2]+height-normal@origin)/hvar)/(1/var+slope*slope/hvar)
                X=origin+r*max(height,depth)
                if held_centre is not None:
                    X=origin+r*max(height,(held_centre-origin)@r)
                missed=sum(np.log1p(-np.clip(self.detected_probability(X,modes[w],size)[0],0,1-1e-12))
                           for w in views if w!=v)
                detected=log_detection(X,m,size)
                singles[v,i]=(float(odds[v][i]+detected+missed),prob[v][i],X)

        def view_noise(X, v):
            noise = self.center
            if calibration_covariance is not None and v in ("left", "right"):
                m = modes[v]
                cols = slice(0, 6) if v == "left" else slice(6, 12)
                J = _projection_correction_jacobians(np.atleast_2d(X), m.T, m.K, np.zeros(6))[0]
                pixel_variance = float(np.trace(J @ np.asarray(calibration_covariance)[cols, cols] @ J.T) / 2)
                if np.isfinite(pixel_variance) and pixel_variance > 0.0:
                    noise = LandmarkNoise(self.center.intercept, self.center.logit_gain,
                                          float(np.sqrt(self.center.sigma_px**2 + pixel_variance)),
                                          self.center.dof, self.center.dimension)
            return noise

        def evidence(X,v):
            m=modes[v]
            xy,front=project_points(X[None],m.T,m.K)
            sq=((xy-m.uv)**2).sum(1)
            noise=view_noise(X,v)
            _,_,tail=noise.terms(presence[v],sq,1)
            detected=np.full(len(sq),-np.inf)
            for i in range(len(sq)):
                name=PARTS[prob[v][i].argmax()]
                size=np.ptp(self.cad[name][0],axis=0).max()
                detected[i]=log_detection(X,m,size)
            return (odds[v]+detected+np.log(m.grad.shape[1]*m.grad.shape[2]/(2*np.pi*noise.sigma_px**2))+tail
                    if front[0] else np.full(len(sq),-np.inf))
        for a,b in combinations(views,2):
            ma,mb=modes[a],modes[b]
            for ia,ib in product(range(len(ma.uv)),range(len(mb.uv))):
                rays=np.stack((ma.ray[ia],mb.ray[ib]))
                origins=np.stack((ma.T[:3,3],mb.T[:3,3]))
                try:
                    X=triangulate(origins,rays)
                except ValueError:
                    continue
                if np.any(((X-origins)*rays).sum(1)<=0): continue
                used={a:ia,b:ib}
                ev=(evidence(X,a)[ia]+evidence(X,b)[ib]+np.log(prob[a][ia]*prob[b][ib]*len(PARTS)))
                J=[]
                for v,m in ((a,ma),(b,mb)):
                    cam=(X-m.T[:3,3])@m.T[:3,:3]
                    xy=cam[:2]/cam[2]
                    sigma=view_noise(X,v).sigma_px
                    J.append(((m.K[:2,:2] @ np.column_stack([np.eye(2),-xy]) @ m.T[:3,:3].T)/cam[2])/sigma)
                J=np.vstack(J)
                sign,ld=np.linalg.slogdet(J.T@J)
                if sign<=0 or not np.isfinite(ev).any():
                    continue  # Degenerate stereo grouping; both peaks retain their single-view hypothesis.
                ev+=1.5*np.log(2*np.pi)-.5*ld-np.log(volume)
                # The prior is centred on the surveyed workspace, not at infinity.
                if held_centre is None:
                    ev-=.5*((normal@X-plane[2]) / self.scene_height)**2
                def store(ids, score):
                    key=tuple(sorted(ids.items()))
                    gain=float(logsumexp(score))
                    if np.isfinite(gain) and (key not in candidates or candidates[key][0]<gain):
                        candidates[key]=(gain,softmax(score),X)
                for v in views:
                    if v in used: continue
                    likelihood=evidence(X,v)
                    # The extra view may contribute a match or a missed detection.
                    joint=likelihood[:,None]+np.log(prob[v]*len(PARTS))
                    size=np.ptp(self.cad[PARTS[ev.argmax()]][0],axis=0).max()
                    miss=np.log1p(-np.clip(self.detected_probability(X,modes[v],size)[0],0,1-1e-12))
                    for idx,row in enumerate(joint):
                        store({**used,v:idx},ev+row)
                    ev=ev+miss
                store(used,ev)
        candidates.update({(p,):val for p,val in singles.items()})
        marginal, chosen=partition({g:v[0] for g,v in candidates.items()}, singles)
        used={p for g in chosen for p in g}
        # A representative's anchor defines its Bernoulli event. A group cannot count
        # twice when it joins anchors from two competing representatives.
        reps=[*chosen,*[(p,) for p in singles if p not in used]]
        anchors={max(g,key=lambda p:singles[p][0]):g for g in reps}
        owned={g:[] for g in reps}
        for h,w in marginal.items():
            hits=[p for p in h if p in anchors]
            if hits:
                owner=max(hits,key=lambda p:(len(set(anchors[p])&set(h)),singles[p][0]))
                owned[anchors[owner]].append((w,candidates[h][1]))
        return [(dict(g),min(1.,sum(w for w,_ in items)),
                 sum(w*c for w,c in items)/sum(w for w,_ in items) if sum(w for w,_ in items)>0 else candidates[g][1],
                 candidates[g][2]) for g,items in owned.items()]

    def estimate(self, modes, plane, calibration_covariance, held_centre=None, allowed_classes=None):
        result=[]
        associations=[]
        for assignment,probability,probs,X in self.associate(modes, plane, held_centre, calibration_covariance):
            if held_centre is not None and "wrist" not in assignment:
                continue
            idx=int(probs.argmax()); name=PARTS[idx]
            allowed = self.allowed_classes if allowed_classes is None else allowed_classes
            if allowed is not None and name not in allowed:
                continue
            associations.append((assignment,probability,probs,X,name))
        multiview={name for assignment,_,_,_,name in associations if len(assignment)>1}
        for assignment,probability,probs,X,name in associations:
            # A faint one-camera duplicate of a class already triangulated in several cameras costs
            # several CAD fits but carries no decision mass. Keep faint singletons: they may be the
            # only evidence for a heavily occluded real part.
            if len(assignment)==1 and probability<0.05 and name in multiview:
                continue
            vertices,part=self.cad[name]
            views=list(assignment)
            centres=np.stack([modes[v].T[:3,3] for v in views])
            kind=part["kind"]
            T=np.eye(4);T[:3,3]=X
            if kind=="bolt":
                ends=[]
                for n in (0,1):
                    rays=[]
                    for v,i in assignment.items():
                        m=modes[v];ray=m.T[:3,:3] @ np.linalg.solve(m.K,[*m.endpoints[i,n],1])
                        rays.append(ray/np.linalg.norm(ray))
                    if len(views)>1 and np.linalg.matrix_rank(np.eye(3)-np.mean(np.einsum("ni,nj->nij",rays,rays),axis=0))==3:
                        ends.append(triangulate(centres,np.stack(rays)))
                    else:
                        ends.append(centres[0]+rays[0]*np.linalg.norm(X-centres[0]))
                axis=ends[0]-ends[1]
                axis=axis/np.linalg.norm(axis) if np.linalg.norm(axis)>np.finfo(float).eps else np.array([1.,0.,0.])
                alt=np.eye(3)[np.argmin(abs(axis))]
                cross=np.cross(alt,axis);cross/=np.linalg.norm(cross)
                T[:3,:3]=np.column_stack([axis,cross,np.cross(axis,cross)])
            elif kind=="nut":
                angles=[np.arctan2(modes[v].reg[i,8],modes[v].reg[i,7])+
                        6*np.arctan2(modes[v].T[1,0],modes[v].T[0,0]) for v,i in assignment.items()]
                T[:3,:3]=Rotation.from_euler("z",np.angle(np.mean(np.exp(1j*np.array(angles))))/6).as_matrix()
            seeds=[("direct",T.copy())]
            flip=Rotation.from_euler("y",np.pi).as_matrix()
            reverse=T.copy(); reverse[:3,:3]=T[:3,:3]@flip
            seeds.append(("flip",reverse))
            if kind=="nut":
                # The nut can rest on a hex flat instead of either broad annular face. Its horizontal
                # bore yaw is independent of the camera direction; seed the circle coarsely rather than
                # only the two/three viewing rays, which can be more than 50 degrees away.
                for yaw_index,yaw in enumerate(np.linspace(0.0,np.pi,4,endpoint=False)):
                    for sign in (-1,1):
                        P=T.copy()
                        P[:3,:3]=Rotation.from_euler("Z",yaw).as_matrix()@Rotation.from_euler("Y",sign*np.pi/2).as_matrix()
                        seeds.append((f"side_{sign:+d}_{yaw_index}",P))
            if kind=="bolt" and held_centre is None and len(views)==1:
                # A single-view bolt (e.g. partially occluded in the recessed tray) can stand
                # upright along the estimated table-plane normal in addition to lying flat.
                n_pl = np.array([-float(plane[0]), -float(plane[1]), 1.0], dtype=np.float64)
                n_pl /= max(float(np.linalg.norm(n_pl)), np.finfo(float).eps)
                for sign, ulabel in ((-1.0, "upright_down"), (1.0, "upright_up")):
                    ax_u = sign * n_pl
                    alt_u = np.eye(3)[int(np.argmin(np.abs(ax_u)))]
                    cr_u = np.cross(alt_u, ax_u)
                    cr_u /= max(float(np.linalg.norm(cr_u)), np.finfo(float).eps)
                    P_u = T.copy()
                    P_u[:3, :3] = np.column_stack([ax_u, cr_u, np.cross(ax_u, cr_u)])
                    seeds.append((ulabel, P_u))
            if kind=="bolt" and len(views)==1:
                # Projected length fixes only the magnitude of the out-of-plane tilt.
                ray=modes[views[0]].ray[assignment[views[0]]]
                distance=np.linalg.norm(X-centres[0])
                m=modes[views[0]]
                length=np.linalg.norm(np.diff(m.endpoints[assignment[views[0]]],axis=0))
                fraction=min(1.,length*distance/(np.sqrt(m.K[0,0]*m.K[1,1])*
                                                 (part["length"]+.5*part["head_height"])))
                tilt=np.arccos(fraction)
                for sign,label in ((1,"near"),(-1,"far")):
                    R=Rotation.from_rotvec(sign*tilt*np.cross(T[:3,0],ray)).as_matrix()
                    P=T.copy(); P[:3,:3]=R@T[:3,:3]; seeds.append((label,P))
                    Q=P.copy(); Q[:3,:3]=P[:3,:3]@flip; seeds.append((label+"_flip",Q))
            workers=int(os.environ.get("JOINT_POSE_FIT_WORKERS", "4"))
            fitted_pairs=None
            if workers > 1 and len(seeds) > 1 and hasattr(os, "fork"):
                shm = None
                try:
                    worker_count = min(workers, len(seeds))
                    if getattr(self, "_fit_pool", None) is None or getattr(self, "_fit_pool_workers", 0) != worker_count:
                        self.close()
                        ctx = multiprocessing.get_context("fork")
                        self._fit_pool = ctx.Pool(processes=worker_count, initializer=_fit_pool_worker_init,
                                                  initargs=(self,))
                        self._fit_pool_workers = worker_count
                    shm, layout = _pack_modes_shared(modes)
                    tasks = [(label, start.copy(), views, assignment, shm.name, layout, plane,
                              calibration_covariance, vertices, part, held_centre)
                             for label, start in seeds]
                    fitted_pairs = self._fit_pool.map(_fit_mode_shared_worker, tasks, chunksize=1)
                except (OSError, RuntimeError, AttributeError, ValueError):
                    fitted_pairs = None
                finally:
                    if shm is not None:
                        shm.close()
                        shm.unlink()
            if fitted_pairs is None:
                fitted_pairs=[(label,self._fit_mode(start,views,assignment,modes,plane,
                                                    calibration_covariance,vertices,part,held_centre))
                              for label,start in seeds]
            fitted_by_label={label:fit for label,fit in fitted_pairs}
            fitted=[fitted_by_label[label] for label,_ in seeds]
            # Starts reaching the same quotient basin are not separate observations.
            distinct=[]
            for (label,_),fit in sorted(zip(seeds,fitted,strict=True),key=lambda item:-item[1]["log_mass"]):
                if not any(np.linalg.norm(quotient_error(fit["pose"],other["pose"],kind)[3:]) <
                           np.sqrt(np.finfo(np.float32).eps) for other in distinct):
                    distinct.append(dict(fit,label=label))
            mass=softmax([m["log_mass"] for m in distinct])
            for mode,w in zip(distinct,mass,strict=True): mode["weight"]=float(w)
            best=distinct[0]; T=best["pose"]
            result.append({"object_type":kind,"class":name,"T_world_object":T,
                           "covariance":best["covariance"],"shared_jacobian":best["shared_jacobian"],
                           "pose_modes":distinct,"area_px":best["area_px"],"converged":best["converged"],
                           "raw_existence":probability,"existence_probability":probability,
                           "assignment":assignment,"class_distribution":dict(zip(PARTS,probs.tolist(),strict=True)),
                           "views":views,"symmetry_modes":{"axis":[1,0,0] if kind=="bolt" else [0,0,1],
                           "group":{"washer":"O(2)","nut":"D6"}.get(kind,"C6")}})
        return result

    def close(self):
        pool = getattr(self, "_fit_pool", None)
        self._fit_pool = None
        self._fit_pool_workers = 0
        if pool is not None:
            pool.terminate()
            pool.join()

    def _fit_mode(self,T,views,assignment,modes,plane,calibration_covariance,vertices,part,held_centre):
            kind=part["kind"]
            start=T.copy()
            radius=self.sensor["radius"]
            # RMS log-coordinate of a Haar-uniform rotation; E(theta^2)=pi^2/3+2.
            sigma=np.r_[np.tile(self.table_size.max()/np.sqrt(12),3),np.tile(np.sqrt((np.pi**2/3+2)/3),3)]
            converged=True
            previous=None
            # Reassociate contours until their pixel locations stop moving at sensor precision.
            # A bounded evaluation budget returns an explicitly unconverged estimate on cycles.
            for _ in range(12):
                contours={}
                occ_total = 0
                occ_masked = 0
                for v in views:
                    m=modes[v]
                    support=support_points(vertices,np.linalg.solve(m.T,T),m.K)
                    if support is not None:
                        local,uv,n=support
                        if held_centre is None and m.occluder is not None and len(uv):
                            # Measure occlusion fraction for honest Birge-ratio covariance inflation
                            # without dropping contour residuals (which would bias fit.cost toward
                            # hypotheses that hide the object behind an occluder).
                            world_s = local @ T[:3, :3].T + T[:3, 3]
                            z_s = ((world_s - m.T[:3, 3]) @ m.T[:3, :3])[:, 2]
                            ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, m.occluder.shape[1] - 1)
                            iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, m.occluder.shape[0] - 1)
                            d_occ = m.occluder[iy, ix]
                            vis = (d_occ <= 0.0) | (z_s <= d_occ + 0.005)
                            occ_total += len(uv)
                            occ_masked += int(len(uv) - np.count_nonzero(vis))
                        observed,score=peaks(m.grad,uv,n,radius)
                        contours[v]=(local,n,observed,score)
                eval_cache = {}

                def evaluate(x, shared=None, want_shared=False):
                    P=retract(T,x);out=[];rows=[];shared_rows=[]
                    dc=np.zeros(15) if shared is None else shared
                    prior_rotation=Rotation.from_matrix(P[:3,:3]@start[:3,:3].T).as_rotvec()
                    delta=np.r_[P[:3,3]-start[:3,3],prior_rotation]
                    out.append(delta/sigma)

                    xrot=np.asarray(x[3:],dtype=np.float64)
                    if np.linalg.norm(xrot)<1e-12:
                        rotation_factor=np.eye(3)
                    else:
                        rotation_factor=(Rotation.from_rotvec(xrot).as_matrix()
                                         @_so3_right_jacobian(xrot))
                    prior_jacobian=np.diag(1.0/sigma)
                    prior_jacobian[3:,3:]=(_so3_left_jacobian_inverse(prior_rotation)
                                           @rotation_factor/sigma[3:,None])
                    rows.append(prior_jacobian)
                    shared_rows.append(np.zeros((6,15)))

                    def point_jacobian(local):
                        J=np.zeros((3,6))
                        J[:,:3]=np.eye(3)
                        local=np.asarray(local,dtype=np.float64)
                        if np.any(local):
                            rotated=P[:3,:3]@local
                            J[:,3:]=-_hat(rotated)@rotation_factor
                        return J

                    def point_jacobians(local):
                        local=np.asarray(local,dtype=np.float64)
                        rotated=local@P[:3,:3].T
                        count=len(local)
                        J=np.zeros((count,3,6))
                        J[:,:, :3]=np.eye(3)
                        hats=np.zeros((count,3,3))
                        hats[:,0,1]=-rotated[:,2];hats[:,0,2]=rotated[:,1]
                        hats[:,1,0]=rotated[:,2];hats[:,1,2]=-rotated[:,0]
                        hats[:,2,0]=-rotated[:,1];hats[:,2,1]=rotated[:,0]
                        J[:,:,3:]=-hats@rotation_factor
                        return J

                    def append_shared(local, view, rotation_chain=None):
                        rows_out=np.zeros((len(local),15))
                        if view=="left":
                            cols=slice(0,6)
                        elif view=="right":
                            cols=slice(6,12)
                        else:
                            shared_rows.append(rows_out)
                            return
                        if rotation_chain is not None:
                            local=local@rotation_chain
                        rows_out[:,cols]=local
                        shared_rows.append(rows_out)

                    if len(views)==1 and held_centre is None:
                        pl=plane+dc[12:15]
                        rel=vertices@P[:3,:3].T
                        lowest=np.argmin(rel[:,2])
                        contact=P[:3,3]+rel[lowest]
                        denominator=self.scene_height/np.sqrt(12)
                        out.append(np.atleast_1d((contact[2]-pl[2]-pl[:2]@contact[:2])/denominator))
                        Jp=point_jacobian(vertices[lowest])
                        row=np.r_[-pl[0],-pl[1],1.0]@Jp[:3]/denominator
                        rows.append(row[None,:])
                        plane_shared=np.zeros((1,15))
                        if want_shared:
                            plane_shared[0,12]=-contact[0]/denominator
                            plane_shared[0,13]=-contact[1]/denominator
                            plane_shared[0,14]=-1.0/denominator
                        shared_rows.append(plane_shared)
                    for v,i in assignment.items():
                        m=modes[v]
                        dcam=dc[:6] if v=="left" else dc[6:12]
                        rotation_chain=None
                        if m.shared_rotation is not None:
                            dcam=(dcam.reshape(2,3)@m.shared_rotation.T).ravel()
                            rotation_chain=np.zeros((6,6))
                            rotation_chain[:3,:3]=m.shared_rotation
                            rotation_chain[3:,3:]=m.shared_rotation
                        cam=m.T if v=="wrist" else retract(m.T,dcam)
                        confidence=m.classes[i].max()
                        world=P[None,:3,3]
                        local=np.zeros((1,3))
                        uv,front=project_points(world,cam,m.K)
                        delta=uv-m.uv[i]
                        rc,hit,scale,dscale=_landmark_residual(self.center,delta,np.atleast_1d(confidence),front,640*360)
                        out.append(rc[0].ravel())
                        Jp=_projection_jacobian(world[0],cam,m.K)@point_jacobian(np.zeros(3))
                        weight=scale[0]*np.eye(2)+2.0*dscale[0]*np.outer(delta[0],delta[0])
                        rows.append((weight@Jp) if front[0] else np.zeros((2,6)))
                        if want_shared:
                            Jshared=_projection_correction_jacobians(world,m.T,m.K,dcam)[0]
                            center_shared=(weight@Jshared) if front[0] else np.zeros((2,6))
                        else:
                            center_shared=np.zeros((2,6))
                        append_shared(center_shared,v,rotation_chain)
                        if kind=="bolt":
                            dist=np.array([part["length"]/2,-(part["length"]+part["head_height"])/2])
                            local=dist[:,None]*np.eye(3)[0]
                            world=local@P[:3,:3].T+P[:3,3]
                            uv,front=project_points(world,cam,m.K)
                            delta=uv-m.endpoints[i]
                            rb,hit,scales,dscales=_landmark_residual(self.center,delta,np.repeat(confidence,2),front,640*360)
                            out.append(rb.ravel())
                            jr=[]
                            for q,l,f,sc,dsc,dd in zip(world,local,front,scales,dscales,delta,strict=True):
                                Jp=_projection_jacobian(q,cam,m.K)@point_jacobian(l)
                                weight=sc*np.eye(2)+2.0*dsc*np.outer(dd,dd)
                                jr.append(weight@Jp if f else np.zeros((2,6)))
                            rows.append(np.vstack(jr))
                            if want_shared:
                                Jcs=_projection_correction_jacobians(world,m.T,m.K,dcam)
                                js=[]
                                for f,sc,dsc,dd,Jcshared in zip(front,scales,dscales,delta,Jcs,strict=True):
                                    weight=sc*np.eye(2)+2.0*dsc*np.outer(dd,dd)
                                    js.append(weight@Jcshared if f else np.zeros((2,6)))
                                endpoint_shared=np.vstack(js)
                            else:
                                endpoint_shared=np.zeros((2*len(front),6))
                            append_shared(endpoint_shared,v,rotation_chain)
                        if v in contours:
                            local,n,obs,score=contours[v]
                            world=local@P[:3,:3].T+P[:3,3]
                            uv,front=project_points(world,cam,m.K)
                            delta=((uv-obs)*n).sum(1)[:,None]
                            r,_,scales,dscales=_landmark_residual(self.edge,delta,score,front,2*radius+1)
                            divisor=np.sqrt(1+(len(r)-1)*self.sensor["part_rho"])
                            out.append(r.ravel()/divisor)
                            Jp=_projection_jacobians(world,cam,m.K)@point_jacobians(local)
                            scalar=np.einsum("ni,nij->nj",n,Jp)
                            weights=(scales+2.0*dscales*delta[:,0]**2)*front/divisor
                            rows.append(weights[:,None]*scalar)
                            if want_shared:
                                Jcs=_projection_correction_jacobians(world,m.T,m.K,dcam)
                                scalar_shared=np.einsum("ni,nij->nj",n,Jcs)
                                contour_shared=weights[:,None]*scalar_shared
                            else:
                                contour_shared=np.zeros((len(scalar),6))
                            append_shared(contour_shared,v,rotation_chain)
                    return np.concatenate(out),np.vstack(rows),np.vstack(shared_rows)

                def residual(x, shared=None):
                    value,J,_shared_jacobian=evaluate(x,shared)
                    if shared is None:
                        eval_cache[tuple(np.asarray(x,dtype=np.float64))]=(value,J)
                    return value

                def jacobian(x):
                    key=tuple(np.asarray(x,dtype=np.float64))
                    if key not in eval_cache:
                        eval_cache[key]=evaluate(x)
                    return eval_cache[key][1]

                # Compute bound, accounted for: a fit stopped here is unconverged and its covariance
                # keeps the unresolved Newton step and trust-region drift (below).
                eval_cache.clear()
                fit=least_squares(residual,np.zeros(6),jac=jacobian,max_nfev=24)
                T=retract(T,fit.x)
                pixels=np.concatenate([c[2].ravel() for c in contours.values()]) if contours else np.zeros(1)
                converged=(fit.success and previous is not None and previous.shape==pixels.shape and
                           np.max(abs(previous-pixels))<=self.edge.sigma_px)
                previous=pixels
                if converged or not fit.success: break
            # Local tangent, conditional information and implicit derivative wrt shared calibration.
            B=np.eye(6)
            if kind=="washer":
                B=B[:,:5].copy()
                B[3:,3:]=T[:3,:2]
            _zero_residual,Jfull,shared_jacobian=evaluate(np.zeros(6),want_shared=True)
            J=Jfull@B
            inv=B@np.linalg.pinv(J)
            G=-inv@shared_jacobian
            C=inv@inv.T
            chi2_red = 2.0 * fit.cost / max(1, J.shape[0] - J.shape[1])
            occ_frac = (occ_masked / occ_total) if occ_total > 0 else 0.0
            if not converged:
                # Unresolved optimization bias: local Newton correction plus the final trust-region step.
                step=inv@residual(np.zeros(6))
                drift=B@(B.T@fit.x)
                C=C*(1+chi2_red)+np.outer(step,step)+np.outer(drift,drift)
            elif occ_frac > 0.15 and chi2_red > 1.0:
                # Empirical dispersion inflation under significant occlusion (e.g. tray rim hiding
                # a standing bolt head): widen covariance honestly without double-inflating unoccluded
                # fits that measurement.json already calibrated.
                C=C*chi2_red
            area=[]
            for v in views:
                m=modes[v]; support=support_points(vertices,np.linalg.solve(m.T,T),m.K)
                if support is not None:
                    area.append(cv2.contourArea(cv2.convexHull(support[1].astype("f"))))
            log_volume=.5*np.linalg.slogdet(B.T@(inv@inv.T)@B)[1]
            return dict(pose=T.tolist(),covariance=(C+G@calibration_covariance@G.T).tolist(),
                        shared_covariance=(G@calibration_covariance@G.T).tolist(),
                        shared_jacobian=G.tolist(),log_mass=float(-fit.cost+log_volume),
                        converged=bool(converged),area_px=float(np.mean(area)) if area else 0.)

    def estimate_prior_multiview(self, part_class, prior_pos, modes, plane, calibration_covariance,
                                 orientation_seeds=None):
        """Multi-view occluder-masked CAD contour posterior around a perceived spatial prior.

        Used during active wrist-camera observation when static views suffer occlusion or head/tip
        mode ambiguity: fits competing 3D orientation hypotheses directly against unoccluded image
        gradients across all visible cameras (left, right, wrist) with no simulator truth.
        """
        if part_class not in self.cad or not modes:
            return None
        vertices, part = self.cad[part_class]
        kind = part["kind"]
        n_pl = np.array([-float(plane[0]), -float(plane[1]), 1.0], dtype=np.float64)
        n_pl /= max(float(np.linalg.norm(n_pl)), np.finfo(float).eps)
        p_prior = np.asarray(prior_pos, dtype=np.float64).reshape(3)

        def _basis_from_axis(ax):
            ax = np.asarray(ax, dtype=np.float64)
            ax /= max(float(np.linalg.norm(ax)), np.finfo(float).eps)
            alt = np.array([1.0, 0.0, 0.0]) if abs(float(ax[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
            y = np.cross(alt, ax)
            y /= max(float(np.linalg.norm(y)), np.finfo(float).eps)
            return np.column_stack([ax, y, np.cross(ax, y)])

        if orientation_seeds is not None:
            seeds = [(str(lbl), np.asarray(T0, dtype=np.float64).copy()) for lbl, T0 in orientation_seeds]
        else:
            # Canonical competing hypotheses: upright head-down, upright head-up, and two
            # orthogonal lying orientations at the lying centroid height.
            half_w = 0.5 * float(np.ptp(vertices[:, 1])) if kind == "bolt" else 0.5 * float(np.ptp(vertices[:, 2]))
            half_h = 0.5 * (float(part.get("length", 0.07)) + float(part.get("head_height", 0.015)))
            p_lying = p_prior.copy()
            p_lying[2] = max(float(plane[2]) + half_w, p_prior[2] - max(0.0, half_h - half_w))
            seeds = []
            for lbl, ax_s, p_s in (
                ("upright_down", -n_pl, p_prior),
                ("upright_up", n_pl, p_prior),
            ):
                T0 = np.eye(4)
                T0[:3, :3] = _basis_from_axis(ax_s)
                T0[:3, 3] = p_s
                seeds.append((lbl, T0))
            for deg in (0.0, 90.0):
                T0 = np.eye(4)
                T0[:3, :3] = Rotation.from_euler("z", math.radians(deg)).as_matrix()
                T0[:3, 3] = p_lying
                seeds.append((f"lying_{int(deg)}", T0))

        radius = self.sensor["radius"]
        edge = self.edge
        rho = float(self.sensor["part_rho"])
        sigma = np.array([0.04, 0.04, 0.04, 0.5, 0.5, 0.5], dtype=np.float64)
        cal_cov = np.asarray(calibration_covariance, dtype=np.float64)
        if cal_cov.shape != (15, 15):
            cal_cov = np.zeros((15, 15), dtype=np.float64)

        fitted = []
        for label, T_start in seeds:
            T = T_start.copy()
            start = T_start.copy()
            contours = {}
            converged = False
            previous = None
            fit = None
            for _ in range(10):
                contours = {}
                for v, m in modes.items():
                    sup = support_points(vertices, np.linalg.solve(m.T, T), m.K)
                    if sup is None:
                        continue
                    local, uv, n = sup
                    vis = ((uv[:, 0] >= 4.0) & (uv[:, 0] < 636.0)
                           & (uv[:, 1] >= 4.0) & (uv[:, 1] < 356.0))
                    if m.occluder is not None and len(uv):
                        ws = local @ T[:3, :3].T + T[:3, 3]
                        zs = ((ws - m.T[:3, 3]) @ m.T[:3, :3])[:, 2]
                        ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, m.occluder.shape[1] - 1)
                        iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, m.occluder.shape[0] - 1)
                        d_occ = m.occluder[iy, ix]
                        vis &= (d_occ <= 0.0) | (zs <= d_occ + 0.005)
                    if int(np.count_nonzero(vis)) < 4:
                        continue
                    local, uv, n = local[vis], uv[vis], n[vis]
                    obs_c, sc_c = peaks(m.grad, uv, n, radius)
                    contours[v] = (local, n, obs_c, sc_c)
                if not contours:
                    break

                def _res(x):
                    P = retract(T, x)
                    prior_r = Rotation.from_matrix(P[:3, :3] @ start[:3, :3].T).as_rotvec()
                    out = [np.r_[P[:3, 3] - start[:3, 3], prior_r] / sigma]
                    # Physical non-penetration with the estimated table plane: a resting or tray-
                    # supported fastener cannot sink below the table surface.
                    rel_v = vertices @ P[:3, :3].T
                    v_w = rel_v + P[:3, 3]
                    z_above = v_w[:, 2] - (float(plane[2]) + float(plane[0]) * v_w[:, 0] + float(plane[1]) * v_w[:, 1])
                    min_z = float(np.min(z_above))
                    out.append(np.array([min(0.0, min_z) / 0.002], dtype=np.float64))
                    for v, (local, n, obs_c, sc_c) in contours.items():
                        m = modes[v]
                        w = local @ P[:3, :3].T + P[:3, 3]
                        uv_p, fr = project_points(w, m.T, m.K)
                        delta = ((uv_p - obs_c) * n).sum(1)[:, None]
                        r, _, _, _ = _landmark_residual(edge, delta, sc_c, fr, 2 * radius + 1)
                        out.append(r.ravel() / np.sqrt(1.0 + (len(r) - 1) * rho))
                    return np.concatenate(out)

                fit = least_squares(_res, np.zeros(6), max_nfev=35)
                T = retract(T, fit.x)
                pixels = np.concatenate([c[2].ravel() for c in contours.values()])
                converged = bool(fit.success and previous is not None and previous.shape == pixels.shape
                                 and np.max(np.abs(previous - pixels)) <= edge.sigma_px)
                previous = pixels
                if converged or not fit.success or float(np.linalg.norm(fit.x)) < 1e-4:
                    break
            if fit is None or not contours:
                continue
            J = np.asarray(fit.jac, dtype=np.float64)
            inv = np.linalg.pinv(J)
            C = inv @ inv.T
            if not converged:
                chi2_red = 2.0 * float(fit.cost) / max(1, J.shape[0] - 6)
                step = inv @ np.asarray(fit.fun, dtype=np.float64)
                C = C * (1.0 + chi2_red) + np.outer(step, step) + np.outer(fit.x, fit.x)
            # Propagate shared side-camera calibration uncertainty (approximate upper bound via camera pos/rot block).
            shared_cov = np.zeros((6, 6), dtype=np.float64)
            for v_c in ("left", "right"):
                if v_c in contours:
                    sl = slice(0, 6) if v_c == "left" else slice(6, 12)
                    shared_cov += cal_cov[sl, sl] / max(len(contours), 1) ** 2
            C_tot = C + shared_cov
            mean_score = float(np.mean([float(np.mean(c[3])) for c in contours.values()]))
            # Compare competing orientation hypotheses by contour data likelihood (-fit.cost) rather
            # than adding +0.5*logdet(C), which otherwise rewards poorly constrained lying seeds
            # with wider covariance over tightly locked upright silhouettes.
            fitted.append(dict(
                label=label,
                pose=T.tolist(),
                covariance=C_tot.tolist(),
                local_covariance=C.tolist(),
                shared_covariance=shared_cov.tolist(),
                shared_jacobian=np.zeros((6, 15)).tolist(),
                log_mass=float(-fit.cost),
                cost=float(fit.cost),
                converged=bool(converged),
                views=sorted(contours.keys()),
                mean_score=mean_score,
                area_px=0.0,
            ))
        if not fitted:
            return None
        distinct = []
        for m in sorted(fitted, key=lambda item: -item["log_mass"]):
            if not any(np.linalg.norm(quotient_error(m["pose"], other["pose"], kind)[3:]) < 0.05 for other in distinct):
                distinct.append(m)
        weights = softmax([m["log_mass"] for m in distinct])
        for m, w in zip(distinct, weights, strict=True):
            m["weight"] = float(w)
        best = distinct[0]
        T0 = np.asarray(best["pose"], dtype=np.float64)
        C_mix = np.zeros((6, 6), dtype=np.float64)
        for m in distinct:
            w = float(m["weight"])
            Cm = np.asarray(m["covariance"], dtype=np.float64)
            dm = quotient_error(np.asarray(m["pose"], dtype=np.float64), T0, kind)
            C_mix += w * (Cm + np.outer(dm, dm))
        return {
            "object_type": kind,
            "class": part_class,
            "T_world_object": T0,
            "covariance": C_mix,
            "pose_modes": distinct,
            "views": list(best["views"]),
            "converged": bool(best["converged"]),
            "mean_score": float(best["mean_score"]),
            "cost": float(best["cost"]),
            "existence_probability": float(np.clip(best["mean_score"] * 4.0, 0.2, 0.95)),
        }
