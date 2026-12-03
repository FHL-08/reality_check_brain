"""The official cell's RGB and measured-FK observation boundary. No scene labels or depth images."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import cv2
from safetensors.torch import load_file
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit, logsumexp
from scipy.spatial.transform import Rotation

from brain.perception.arm_landmarks import ArmLandmarks, fk_points
from brain.perception.arm_reference import ArmReference
from brain.perception.contours import arm_outline, gradients, peaks
from brain.perception.keypoint_observations import PARTS, Keypoints, fixture_points
from brain.perception.joint_pose import JointPose, image_modes
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.online_calibration import RGBObservation, contact_pose, fixture_factor, project_points, retract, solve_rgb
from brain.perception.pose_distribution import axis_components, calibrate_object, calibration as calibration_model
from brain.perception.visibility import features, part_occupancy, surface_evidence, table_field, table_grid
from brain.perception import scene_contract as contract
from brain.types import PoseSE3


def bolt_endpoint_offsets(part):
    """Signed head/tip offsets along bolt +X."""
    return np.array([(part["length"]+part["head_height"])/2,-(part["length"]+part["head_height"])/2])


def held_class_index(heat, allowed, class_prior=None):
    """Strongest allowed part heat inside the fixed wrist crop used by the held-pose network.

    The network never sees pixels outside that crop. Static clutter elsewhere in the wrist image
    must therefore not choose the held part's class or CAD geometry.
    """
    from brain.perception.held_keypoint_observations import STRIDE  # noqa: PLC0415
    from brain.perception.held_pose import CROP_XYWH  # noqa: PLC0415

    x0, y0, w0, h0 = CROP_XYWH
    xa = max(0, int(np.floor(x0 / STRIDE)))
    ya = max(0, int(np.floor(y0 / STRIDE)))
    xb = min(heat.shape[2], int(np.ceil((x0 + w0) / STRIDE)))
    yb = min(heat.shape[1], int(np.ceil((y0 + h0) / STRIDE)))
    crop = heat[:, ya:yb, xa:xb]
    if crop.size == 0:
        raise ValueError("held-pose crop does not intersect the keypoint heat map")
    flat = crop.reshape(len(PARTS), -1).max(1)
    if class_prior:
        # Camera heat is object-presence evidence, not reliable size evidence: nut/washer peaks in
        # the wrist crop are often within a few percent. The perceived instance posterior is the
        # class evidence; heat only breaks exact posterior ties.
        return int(max(allowed, key=lambda i: (float(class_prior.get(PARTS[i], 0.0)), float(flat[i]))))
    return int(allowed[np.argmax(flat[allowed])])


class MultiCamPerception:
    def __init__(self, weights: Path, assets: Path, *, sensor_profiles=None, calibration_systematic=None):
        self._arm_weights = weights / "arm_surface"
        self.arm = None
        self.arm_noise = None
        noise = json.loads(Path(__file__).with_name("observation_r3.json").read_text())
        self.observation_model = noise
        self.edge_noise = LandmarkNoise(**noise["arm_edge"])
        self.kp = Keypoints(weights / "keypoint_net")
        self.objects = JointPose(assets)
        self.ref = ArmReference()
        fixture_spec = json.loads((assets / "fixture/fixture_v3.json").read_text())
        self.local = fixture_points(fixture_spec)
        self.fixture_boxes = _fixture_cad_boxes(fixture_spec)
        self._uninformative_fixture = np.r_[self.objects.table_xy, 0.0]
        self._fixture = None
        self._profiles = (json.loads(Path(__file__).with_name("calibration_sensor.json").read_text())
                          if sensor_profiles is None else sensor_profiles)
        self._systematic = (np.array(json.loads(Path(__file__).with_name("calibration_systematic.json").read_text())["covariance"])
                            if calibration_systematic is None else calibration_systematic)
        self._held_net = None
        self._held_tracker = None
        self._held_tracker_class = None
        self.held_classes = None
        self.held_class_prior = None
        local_weights = Path(__file__).resolve().parents[2] / "out/perception_models"
        held_root = local_weights / "held_pose_net"
        self._held_kp = None
        if (held_root / "heads.json").exists() and (local_weights / "keypoint_net/heads.json").exists():
            from brain.perception.held_keypoint_observations import Keypoints as HeldKeypoints
            from brain.perception.held_pose import HeldPosePrior
            from brain.perception.held_tracking import HeldTracker
            self._held_net = HeldPosePrior(held_root)
            self._held_kp = HeldKeypoints(local_weights / "keypoint_net")
            self._held_tracker_type = HeldTracker

    def sensor_noise(self, frame):
        """Noise measured for this camera: real sensors from episode fits, simulator cameras from the
        simulator fits, each listed explicitly. A camera without a profile is refused."""
        for p in self._profiles["profiles"]:
            if p["view"]==frame.view and np.allclose(p["K"],frame.K,atol=1e-3):
                return {k:LandmarkNoise(**m) for k,m in p["noise"].items()}
        raise KeyError(f"no measured noise profile for the {frame.view} camera with K={frame.K.tolist()}")

    def _load_arm(self):
        if self.arm is None:
            weights = self._arm_weights
            if not (weights / "arm.safetensors").exists():
                local = Path(__file__).resolve().parents[2] / "out/perception_models/arm_surface"
                if (local / "arm.safetensors").exists():
                    weights = local
            self.arm = ArmLandmarks()
            self.arm.load_state_dict(load_file(str(weights / "arm.safetensors")))
            self.arm.eval()
            self.arm_noise = LandmarkNoise(**json.loads((weights / "noise.json").read_text()))

    def observe(self, ep, frame):
        self._load_arm()
        self.ref.set_joints(frame.q, frame.opening)
        maps = self.kp.maps(frame.rgb)
        uv, score = self.kp.decode(*maps)
        arm_uv, arm_score = self.arm.detect(frame.rgb)
        arm_uv = arm_uv - self.observation_model["arm_bias"][frame.view]
        noise=self.sensor_noise(frame)
        obs = RGBObservation(ep, frame.view, frame.K, self.ref.camera("wrist")[1], uv[15:], score[15:],
                             fk_points(self.ref), arm_uv, arm_score, frame.rgb.shape[:2], frame,
                             fixture_noise=noise.get("fixture"),arm_noise=noise.get("arm"))
        return obs, maps

    def calibrate(self, observations, nominal, plane):
        keypoints = solve_rgb(observations, nominal, plane, self.local, self._uninformative_fixture, self.arm_noise)
        updated = []
        for o in observations:
            f = o.frame
            self.ref.set_joints(f.q, f.opening)
            T = o.wrist if o.view == "wrist" else keypoints.side[o.view]
            z, _ = self.ref.render(o.view, keypoints.side)
            # CAD raster uses the reference camera's K. Project to actual sensor pixels for matching.
            ref_K = self.ref.camera(o.view)[0]
            pts, uv, normals = arm_outline(z, ref_K, T)
            homogeneous = np.column_stack((uv,np.ones(len(uv)))) @ np.linalg.solve(ref_K.T,o.K.T)
            uv = homogeneous[:,:2] / homogeneous[:,2:]
            radius = self.observation_model["radius"]
            hits, scores = peaks(gradients(f.rgb), uv, normals, radius)
            updated.append(replace(o, contour=(pts,hits,normals,scores,self.edge_noise,radius,
                                               self.observation_model["arm_rho"])))
        result=solve_rgb(updated, keypoints.side, keypoints.plane, self.local, self._uninformative_fixture, self.arm_noise)
        result.covariance += self._systematic
        return result

    def close(self):
        close_objects = getattr(self.objects, "close", None)
        if close_objects is not None:
            close_objects()
        self.ref.close()

    def clear_held_class_prior(self):
        """Disable held-part estimation until the next intentional grasp context."""
        self.held_classes = None
        self.held_class_prior = None
        self._held_tracker = None
        self._held_tracker_class = None

    def set_active_observation_prior(self, part_class, pos_world, orientation_seeds=None):
        """Register a perceived spatial prior for active multi-view contour observation."""
        if part_class not in PARTS:
            self.active_observation_prior = None
            return
        self.active_observation_prior = {
            "class": str(part_class),
            "pos": np.asarray(pos_world, dtype=float).reshape(3).copy(),
            "orientation_seeds": (
                [(str(lbl), np.asarray(T0, dtype=float).copy()) for lbl, T0 in orientation_seeds]
                if orientation_seeds is not None else None
            ),
        }
        self._table_object_cache = None

    def clear_active_observation_prior(self):
        """Clear any active multi-view contour observation prior."""
        self.active_observation_prior = None

    def set_held_class_prior(self, class_distribution):
        """Restrict held tracking using the perceived posterior of the instance being grasped.

        This is instance evidence supplied by the planner-bound scene object, not task inventory.
        Confident posterior mass chooses the tracker CAD; lower-probability classes remain allowed
        when they carry at least one fifth of the MAP probability, so uncertain evidence does not
        collapse to an overconfident class.
        """
        positive = {str(k): max(float(v), 0.0) for k, v in dict(class_distribution or {}).items()
                    if str(k) in PARTS and float(v) > 0.0}
        total = sum(positive.values())
        if total <= 0.0:
            self.held_classes = None
            self.held_class_prior = None
            return
        normalised = {k: v / total for k, v in positive.items()}
        map_probability = max(normalised.values())
        keep = {k: v for k, v in normalised.items() if v >= max(0.02, 0.2 * map_probability)}
        self.held_class_prior = dict(keep)
        self.held_classes = frozenset(keep)
        if self._held_tracker_class is not None and self._held_tracker_class not in keep:
            self._held_tracker = None
            self._held_tracker_class = None

    def network_held_candidate(self, frame, maps, hand, occluder=None):
        """Amortised held-object candidate in the world-frame form publication already owns."""
        if (frame is None or maps is None or self._held_net is None or self._held_kp is None
                or self.held_class_prior is None):
            return None
        heat = maps.heat[:len(PARTS)]
        allowed = np.arange(len(PARTS)) if self.held_classes is None else np.array(
            [i for i, n in enumerate(PARTS) if n in self.held_classes], dtype=int)
        if len(allowed) == 0:
            return None
        idx = held_class_index(heat, allowed, self.held_class_prior)
        name = PARTS[idx]
        vertices, part = self.objects.cad[name]
        kind = part["kind"]
        if kind not in ("bolt", "nut"):
            return None
        if float(frame.opening) > 0.8:
            self._held_tracker = None
            self._held_tracker_class = None
            return None
        if self._held_tracker is None or self._held_tracker_class != name:
            self._held_tracker = self._held_tracker_type(
                self._held_net, self._held_kp, self.ref, vertices, name, kind,
                bolt_endpoint_offsets(part) if kind == "bolt" else None)
            self._held_tracker_class = name
        state = self._held_tracker.update(frame.rgb, frame.q, frame.opening, occluder, keypoint_maps=maps)
        H = np.asarray(hand["H"])
        T_world = H @ state["T_hand_object"]
        # Network sigma is (rotation, translation); pose_distribution covariance is
        # (translation, rotation). Rotate hand-frame tangent covariance into world axes.
        sigma = np.asarray(state["sigma"], dtype=float)
        variance = np.r_[sigma[3:] ** 2, sigma[:3] ** 2]
        axes = np.kron(np.eye(2), H[:3, :3])
        covariance = axes @ np.diag(variance) @ axes.T
        zeros = np.zeros((6, 6))
        mode = dict(pose=T_world.tolist(), covariance=covariance.tolist(), local_covariance=covariance.tolist(),
                    shared_covariance=zeros.tolist(), shared_jacobian=np.zeros((6, 15)).tolist(),
                    weight=1.0, label="held_net")
        confidence = float(np.clip(max(state["direction_prob"], state["flip_prob"]), 0.55, 0.98))
        probs = np.zeros(len(PARTS)); probs[idx] = 1.0
        return {"object_type": kind, "class": name, "T_world_object": T_world,
                "covariance": covariance, "shared_jacobian": np.zeros((6, 15)),
                "pose_modes": [mode], "area_px": float(np.max(heat)), "converged": True,
                "raw_existence": confidence, "existence_probability": confidence,
                "assignment": {"wrist": -1}, "class_distribution": dict(zip(PARTS, probs.tolist(), strict=True)),
                "views": ["wrist"], "symmetry_modes": {"axis": [1, 0, 0] if kind == "bolt" else [0, 0, 1],
                "group": {"washer": "O(2)", "nut": "D6"}.get(kind, "C6")}}

    def measurement_factors(self,frame,maps,calibration,occluder=None):
        self.ref.set_joints(frame.q, frame.opening)
        T=self.ref.camera("wrist")[1] if frame.view=="wrist" else calibration.side[frame.view]
        if occluder is None:
            z,_=self.ref.render(frame.view,calibration.side)
            refK=self.ref.camera(frame.view)[0]
            z=cv2.warpPerspective(z,frame.K@np.linalg.inv(refK),(640,360),flags=cv2.INTER_NEAREST)
        else:
            z=np.asarray(occluder)
        uv,score=self.kp.decode(*maps)
        return image_modes(frame,maps,T,z),(uv[15:],score[15:],self.sensor_noise(frame).get("fixture"))

    def hand_state(self):
        """Hand frame, pad centre, pad half-sizes and aperture at the current encoder reading."""
        pads=[self.ref.data.geom(f"gripper/{side}_pad1") for side in ("left","right")]
        site=self.ref.data.site("gripperframe")
        H=np.eye(4); H[:3,:3]=site.xmat.reshape(3,3); H[:3,3]=site.xpos
        return dict(H=H,pad_centre=(pads[0].xpos+pads[1].xpos)/2,
                    pad_size=self.ref.model.geom("gripper/left_pad1").size.copy(),aperture=float(self.ref.aperture))

    def raw_scene(self, bundle, calibration, episode, occluders=None):
        """All image-dependent work, returned as a serialisable record plus arrays. Nothing here
        depends on the fitted pose, existence or field calibration; publish() applies those."""
        bundle=tuple(bundle)
        if len({f.view for f in bundle}) != len(bundle):
            raise ValueError("duplicate exposure for one camera")
        modes={}; pixels={}; hands={}; held_maps=None; wrist_frame=None
        batched_maps = self.kp.maps_batch([frame.rgb for frame in bundle])
        for frame, maps in zip(bundle, batched_maps, strict=True):
            modes[frame.view],pixels[frame.view]=self.measurement_factors(frame,maps,calibration,None if occluders is None else occluders.get(frame.view))
            hands[frame.view]=self.hand_state()
            if frame.view=="wrist":
                wrist_frame=frame
                if self._held_kp is not None:
                    held_maps=self._held_kp.maps(frame.rgb)
        F,Fcov,Fjac=self.track_fixture(episode,calibration,modes,pixels)
        for m in modes.values():
            raster_occluder(m,self.local,F,boxes=self.fixture_boxes)
        reference=max(bundle,key=lambda f:f.timestamp).view if bundle else None
        wrist_closed = wrist_frame is not None and float(wrist_frame.opening) <= 0.8
        # Static table objects cannot move during free-space motion. Closed jaws are the contact
        # interval: refit them every exposure, and keep remeasuring briefly after reopening until
        # released objects settle. Only open-jaw frames after that interval use the cached fit.
        cached_table = getattr(self, "_table_object_cache", None)
        cached_q = getattr(self, "_table_object_cache_q", None)
        contact_pending = bool(getattr(self, "_table_contact_pending", False))
        contact_seen = bool(getattr(self, "_table_contact_seen", False))
        settle_until = float(getattr(self, "_table_settle_until", -1.0))
        exposure_time = max((float(f.timestamp) for f in bundle), default=0.0)
        if wrist_closed:
            self._table_contact_pending = True
            self._table_contact_seen = True
            contact_seen = True
        post_contact = contact_pending and not wrist_closed
        settling = exposure_time < settle_until
        grasp_context = self.held_class_prior is not None
        wrist_moved = (
            wrist_frame is not None
            and cached_q is not None
            and float(np.linalg.norm(np.asarray(wrist_frame.q, dtype=float) - cached_q)) >= 0.12
        )
        active_prior = getattr(self, "active_observation_prior", None)
        if ((contact_seen and cached_table is not None and not wrist_closed
                and not post_contact and not settling
                and active_prior is None)
                or (grasp_context and wrist_closed and cached_table is not None)):
            # During an intentional closed grasp the table pixels are occluded and the manipulated
            # instance is represented by the held estimator. Refitting every catalogue-wide static
            # object there is both unreliable and the dominant camera-pipeline latency. Keep the
            # last open-jaw static fit; reopening or moving the wrist to a new observation viewpoint
            # explicitly triggers fresh multi-view remeasurement.
            objects = deepcopy(cached_table)
        else:
            objects = self.objects.estimate(modes,calibration.plane,calibration.covariance)
            if active_prior is not None and not wrist_closed:
                focused = self.objects.estimate_prior_multiview(
                    active_prior["class"],
                    active_prior["pos"],
                    modes,
                    calibration.plane,
                    calibration.covariance,
                    orientation_seeds=active_prior.get("orientation_seeds"),
                )
                if focused is not None and len(focused["views"]) >= 2 and focused["mean_score"] >= 0.08:
                    p_foc = np.asarray(focused["T_world_object"], dtype=float)[:3, 3]
                    cls_foc = focused["class"]
                    kind_foc = focused["object_type"]
                    probs_foc = np.zeros(len(PARTS), dtype=float)
                    probs_foc[PARTS.index(cls_foc)] = 1.0
                    focused_entry = {
                        "object_type": kind_foc,
                        "class": cls_foc,
                        "T_world_object": np.asarray(focused["T_world_object"], dtype=float),
                        "covariance": np.asarray(focused["covariance"], dtype=float),
                        "shared_jacobian": np.zeros((6, 15), dtype=float),
                        "pose_modes": focused["pose_modes"],
                        "area_px": 0.0,
                        "converged": bool(focused["converged"]),
                        "raw_existence": float(focused["existence_probability"]),
                        "existence_probability": float(focused["existence_probability"]),
                        "assignment": {v: -1 for v in focused["views"]},
                        "class_distribution": dict(zip(PARTS, probs_foc.tolist(), strict=True)),
                        "views": list(focused["views"]),
                        "symmetry_modes": {
                            "axis": [1, 0, 0] if kind_foc == "bolt" else [0, 0, 1],
                            "group": {"washer": "O(2)", "nut": "D6"}.get(kind_foc, "C6"),
                        },
                    }
                    # Replace overlapping same-class detections near the observed prior so the
                    # multi-view contour posterior is the single estimate at that location.
                    objects = [
                        obj for obj in objects
                        if not (obj.get("class") == cls_foc
                                and float(np.linalg.norm(
                                    np.asarray(obj["T_world_object"], dtype=float)[:2, 3] - p_foc[:2])) <= 0.16)
                    ]
                    objects.append(focused_entry)
            self._table_object_cache = deepcopy(objects)
            self._table_object_cache_q = (
                np.asarray(wrist_frame.q, dtype=float).copy() if wrist_frame is not None else None
            )
            if post_contact:
                self._table_contact_pending = False
                self._table_settle_until = exposure_time + 1.0
        held=[]
        if reference is not None and "wrist" in modes:
            # Held hypothesis: each exposure is propagated into the reference hand frame by encoder
            # FK, H_ref inv(H_i). A static hand gives the identity; there is one flow.
            Href=hands[reference]["H"]
            held_modes={}
            for v,m in modes.items():
                D=Href@np.linalg.inv(hands[v]["H"])
                held_modes[v]=replace(m,T=D@m.T,ray=m.ray@D[:3,:3].T,shared_rotation=D[:3,:3])
            # A nearly open gripper cannot be holding any fastener in this cell. Keep the same
            # geometric gate as the amortised held-pose network and skip the expensive multi-mode fit.
            held=(self.objects.estimate(held_modes,calibration.plane,calibration.covariance,
                                        held_centre=hands[reference]["pad_centre"],
                                        allowed_classes=self.held_classes)
                  if (wrist_frame is not None and float(wrist_frame.opening) <= 0.8
                      and self.held_class_prior is not None) else [])
            injected=self.network_held_candidate(wrist_frame,held_maps,hands[reference],None if occluders is None else occluders.get("wrist"))
            if injected is not None:
                held.append(injected)
        grid=table_grid(self.objects,calibration.plane)
        evidence=surface_evidence(self.objects,{f.view:f.rgb for f in bundle},modes,grid)
        record=dict(timestamps={f.view:f.timestamp for f in bundle},reference=reference,
                    hands={v:{k:np.asarray(x).tolist() for k,x in h.items()} for v,h in hands.items()},
                    objects=objects,held=held,fixture=dict(T=F,covariance=Fcov,jacobian=Fjac),
                    plane=np.asarray(calibration.plane).tolist(),calibration_covariance=calibration.covariance,
                    grid={k:grid[k] for k in ("step","size","shape","yaw")},
                    cameras={v:dict(K=m.K,T=m.T,threshold=m.threshold if np.isfinite(m.threshold) else None)
                             for v,m in modes.items()})
        arrays=dict(xyz=grid["xyz"],E=evidence["E"],heat=evidence["heat"],miss=evidence["miss"])
        return contract._serializable(record),arrays

    def measure(self, bundle, calibration, episode) -> contract.ViabilityScene:
        """Measure the Track B scene in survey world coordinates. Plane is n.x + offset = 0."""
        return self.publish(*self.raw_scene(bundle,calibration,episode))

    def publish(self, record, arrays, model=None):
        """Apply the validated measurement model to one raw record. Scoring uses this same path."""
        return publish(self.objects,record,arrays,model)

    def track_fixture(self,episode,cal,modes,pixels):
        cal_z = None
        if episode in cal.fixtures:
            F0 = cal.fixtures[episode]
            cal_z = np.r_[F0[:2,3], np.arctan2(F0[1,0], F0[0,0])]
        # Prior comes strictly from the camera-localisation filter's estimated fixture pose or an
        # uninformative tabletop-centred prior; never from a surveyed nominal fixture pose.
        prior_mean = cal_z if cal_z is not None else self._uninformative_fixture
        prev_z = self._fixture[1] if (self._fixture is not None and self._fixture[0]==episode) else None
        scale=np.r_[self.objects.table_size.max()/np.sqrt(12)*np.ones(2), np.pi/np.sqrt(3)]
        def residual(z,shared):
            F=contact_pose(cal.plane+shared[12:],z)
            xyz=self.local@F[:3,:3].T+F[:3,3]
            # The previous pose is an initializer only. Retrying a bundle cannot count it twice.
            anchor = prior_mean if modes else (prev_z if prev_z is not None else prior_mean)
            diff = np.array([z[0]-anchor[0], z[1]-anchor[1],
                             np.arctan2(np.sin(z[2]-anchor[2]), np.cos(z[2]-anchor[2]))])
            out=[diff/scale]
            for v,m in modes.items():
                T=m.T if v=="wrist" else retract(m.T,shared[:6] if v=="left" else shared[6:12])
                uv,s,n=pixels[v]
                out.append(fixture_factor(xyz,T,m.K,uv,s,(360,640),n)[0].ravel())
            return np.concatenate(out)
        zero=np.zeros(15)
        seeds = []
        if prev_z is not None:
            seeds.append(prev_z)
        if cal_z is not None:
            seeds.append(cal_z)
        if not seeds:
            seeds = [np.r_[self.objects.table_xy, yaw] for yaw in (0.0, 0.5*np.pi, np.pi, -0.5*np.pi)]
        fits=[least_squares(residual,z,args=(zero,),x_scale="jac") for z in seeds]
        fit=min(fits,key=lambda f:f.cost)
        z=fit.x; F=contact_pose(cal.plane,z); self._fixture=(episode,z.copy())
        def tangent(z,dc):
            T=contact_pose(cal.plane+dc[12:],z)
            return np.r_[T[:3,3]-F[:3,3],Rotation.from_matrix(T[:3,:3]@F[:3,:3].T).as_rotvec()]
        A=approx_derivative(lambda x:tangent(x,zero),z)@np.linalg.pinv(fit.jac)
        G=approx_derivative(lambda x:tangent(z,x),zero)-A@approx_derivative(lambda x:residual(z,x),zero)
        return F,A@A.T+G@cal.covariance@G.T,G

def published_objects(estimator, record, model):
    """Calibrated objects with the joint held/static/empty-hand posterior."""
    record=deepcopy(record)
    objs=[calibrate_object(o,model) for o in record["objects"]]
    for o in objs:
        for m in o["pose_modes"]:
            m["support"]="table"
    serial={}
    for o in objs:
        serial[o["class"]]=serial.get(o["class"],0)+1
        o.update(id=f"{o['class']}:{serial[o['class']]}",type_id=o["object_type"])
    held=[]; empty_hand=None
    reference=record["reference"]
    if reference is not None and "wrist" in record["cameras"]:
        hand=record["hands"][reference]
        Href=np.asarray(hand["H"]); centre=np.asarray(hand["pad_centre"]); R=Href[:3,:3]
        size=np.asarray(hand["pad_size"])
        box=R@np.diag(np.square([2*size[0],hand["aperture"]+2*size[2],2*size[1]])/12)@R.T
        log_volume=np.log(estimator.table_size.prod()*estimator.scene_height)
        static={o["assignment"]["wrist"]:o for o in objs if "wrist" in o["assignment"]}
        candidates=[]
        for h in record["held"]:
            h=calibrate_object(h,model,held=True)
            conditioned=[]
            for m in h["pose_modes"]:
                # Condition every pose mode on the measured pad volume, not only the leading one.
                P=np.asarray(m["pose"]); C=np.asarray(m["covariance"]); G=np.asarray(m["shared_jacobian"])
                S=C[:3,:3]+box; d=P[:3,3]-centre; inv=np.linalg.pinv(S)
                log_ratio=log_volume-.5*(d@inv@d+np.linalg.slogdet(2*np.pi*S)[1])
                gain=C[:,:3]@inv
                shared=np.asarray(m["shared_covariance"])
                conditioned.append((np.log(max(m["weight"],1e-300))+log_ratio,
                                    dict(m,pose=retract(P,-gain@d).tolist(),covariance=(C-gain@C[:3]).tolist(),
                                         shared_covariance=(shared-gain@shared[:3]).tolist(),
                                         shared_jacobian=(G-gain@G[:3]).tolist(),support="hand")))
            scores=np.array([c for c,_ in conditioned])
            weights=np.exp(scores-logsumexp(scores))
            modes=[dict(m,weight=float(w)) for (_,m),w in zip(conditioned,weights,strict=True)]
            p=float(h["existence_probability"]*expit(logsumexp(scores)))
            candidates.append((h,modes,p))
        # One joint posterior over the hand: empty, or exactly one candidate held.
        odds=np.array([p/max(1-p,np.finfo(float).eps) for _,_,p in candidates])
        empty_hand=float(1/(1+odds.sum()))
        for (h,modes,_),o in zip(candidates,odds,strict=True):
            p_held=float(o*empty_hand)
            obj=static.get(h["assignment"].get("wrist"))
            if obj is None:
                serial[h["class"]]=serial.get(h["class"],0)+1
                obj=dict(h,id=f"{h['class']}:{serial[h['class']]}",type_id=h["object_type"],pose_modes=[],
                         existence_probability=0.)
                objs.append(obj)
            # Table and hand alternatives of one physical object in one mixture.
            e_static=(1-p_held)*obj["existence_probability"]
            exist=p_held+e_static
            obj["pose_modes"]=([dict(m,weight=m["weight"]*e_static/exist) for m in obj["pose_modes"]]+
                               [dict(m,weight=m["weight"]*p_held/exist) for m in modes])
            obj["pose_modes"].sort(key=lambda m:-m["weight"])
            obj["existence_probability"]=float(exist)
            obj["held_probability"]=p_held
            for task in obj["axis_sets"].values():
                task["components"]=[dict(axis=a.tolist(),sigma=s,weight=w) for a,s,w in axis_components(obj)]
            top=obj["pose_modes"][0]
            obj["T_world_object"]=top["pose"]; obj["pose_covariance"]=np.asarray(top["covariance"])
            axes=np.kron(np.eye(2),R.T)
            hand_modes=[dict(m,pose=np.linalg.solve(Href,np.asarray(m["pose"])).tolist(),
                             covariance=(axes@np.asarray(m["covariance"])@axes.T).tolist()) for m in modes]
            held.append(contract.HeldPart(obj["id"],np.asarray(hand_modes[0]["pose"]),
                                          np.asarray(hand_modes[0]["covariance"]),p_held,tuple(hand_modes)))
    return objs,held,empty_hand


def field_features(estimator, record, arrays, objs, prior):
    """Per-cell occupancy and empty-surface features from published objects and raw pixel evidence."""
    grid=dict(record["grid"],xyz=np.asarray(arrays["xyz"]),step=np.asarray(record["grid"]["step"]))
    yaw=grid["yaw"]
    grid["axes"]=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    table_parts=[]
    for o in objs:
        modes=[m for m in o["pose_modes"] if m["support"]=="table"]
        total=sum(m["weight"] for m in modes)
        if total>0:
            table_parts.append(dict(o,existence_probability=o["existence_probability"]-o.get("held_probability",0.),
                                    pose_modes=[dict(m,weight=m["weight"]/total) for m in modes]))
    evidence=dict(E=np.asarray(arrays["E"]),heat=np.asarray(arrays["heat"]),miss=np.asarray(arrays["miss"]))
    return features(evidence,part_occupancy(estimator,grid,table_parts),prior,tuple(grid["shape"]))


def publish(estimator, record, arrays, model=None):
    """Apply the validated measurement model to one raw record. Scoring uses this same path."""
    model=calibration_model() if model is None else model
    objs,held,empty_hand=published_objects(estimator,record,model)
    reference=record["reference"]
    ny,nx=record["grid"]["shape"]; yaw=record["grid"]["yaw"]
    field=table_field(field_features(estimator,record,arrays,objs,model["field"]["prior"]),model)
    field={"frame":"survey_world_z_up_nominal_table","centre_xy":estimator.table_xy.tolist(),
           "yaw_rad":float(yaw),"cell_size_m":list(record["grid"]["step"]),"outside":"unknown","off_plane":"unknown",
           **{k:v.reshape(ny,nx).tolist() for k,v in field.items()}}
    fixture=record["fixture"]
    objs.append({"id":"fixture","type_id":"fixture","T_world_object":fixture["T"],"pose_covariance":fixture["covariance"],
                 "existence_probability":1.,"class_distribution":{"fixture":1.0},"symmetry_modes":{"group":"C1"}})
    # Cross-object covariance of the mixtures: mode choices are independent given the shared
    # calibration, so it is the mean calibration Jacobian of each mixture, sandwiched.
    jac={o["id"]:sum(m["weight"]*np.asarray(m["shared_jacobian"]) for m in o["pose_modes"])
         for o in objs if o["id"]!="fixture"}
    jac["fixture"]=np.asarray(fixture["jacobian"])
    coeff,J=plane_coefficients(record["plane"])
    cov=np.asarray(record["calibration_covariance"])
    jac["table"]=np.column_stack([np.zeros((4,12)),J])
    keys=list(jac)
    objects=tuple(
        contract.SceneObject(
            id=o["id"],type_id=o["type_id"],pose=PoseSE3.from_matrix(np.asarray(o["T_world_object"])),
            pose_covariance=np.asarray(o["pose_covariance"],dtype=float),class_distribution=o["class_distribution"],
            symmetry_modes=contract.Symmetry(o["symmetry_modes"]["group"],tuple(o["symmetry_modes"]["axis"])
                                             if "axis" in o["symmetry_modes"] else None),
            existence_probability=o["existence_probability"],pose_modes=tuple(o.get("pose_modes",())),
            axis_sets=o.get("axis_sets",{}))
        for o in objs)
    return contract.ViabilityScene(
        objects=objects,
        table=contract.TablePlane(normal=coeff[:3],offset=float(coeff[3]),covariance=J@cov[12:15,12:15]@J.T),
        timestamps=dict(record["timestamps"]),
        gripper_aperture_m=record["hands"][reference]["aperture"] if reference is not None else None,
        held_parts=tuple(held),empty_hand_probability=empty_hand,unobserved_region=field,
        calibration_covariance=cov,
        cross_covariance={(k,l):jac[k]@cov@jac[l].T for i,k in enumerate(keys) for l in keys[i+1:]},
    )


def _fixture_cad_boxes(spec: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decompose the stepped fixture CAD into exact axis-aligned local boxes (metres).

    Using the actual stepped CAD pieces (pocket block, tray floor, and 22 mm tray walls) rather
    than a single convex hull keeps the open tray cavity unoccluded in depth-occluder checks while
    still accurately modelling tray-rim occlusion of a bolt's recessed hex head.
    """
    sx, sy = (float(spec["footprint"][0]) / 1000.0, float(spec["footprint"][1]) / 1000.0)
    hx, hy = 0.5 * sx, 0.5 * sy
    blk = spec["block"]
    tray = spec["tray"]
    bx0, bx1 = float(blk["x"][0]) / 1000.0, float(blk["x"][1]) / 1000.0
    by0, by1 = float(blk["y"][0]) / 1000.0, float(blk["y"][1]) / 1000.0
    bz1 = float(blk["top_z"]) / 1000.0
    tx0, tx1 = float(tray["inner_x"][0]) / 1000.0, float(tray["inner_x"][1]) / 1000.0
    ty0, ty1 = float(tray["inner_y"][0]) / 1000.0, float(tray["inner_y"][1]) / 1000.0
    t_floor = float(tray["floor_z"]) / 1000.0
    t_top = float(tray["wall_top_z"]) / 1000.0
    return [
        # Pocket block (+X raised section)
        (np.array([bx0, by0, 0.0]), np.array([bx1, by1, bz1])),
        # Tray floor
        (np.array([-hx, -hy, 0.0]), np.array([tx1, hy, t_floor])),
        # Tray -X front rim wall
        (np.array([-hx, -hy, 0.0]), np.array([tx0, hy, t_top])),
        # Tray +Y side rim wall
        (np.array([-hx, ty1, 0.0]), np.array([tx1, hy, t_top])),
        # Tray -Y side rim wall
        (np.array([-hx, -hy, 0.0]), np.array([tx1, ty0, t_top])),
    ]


_BOX_FACES = (
    (0, 2, 3, 1),  # -z outward
    (4, 5, 7, 6),  # +z outward
    (0, 4, 6, 2),  # -x outward
    (1, 3, 7, 5),  # +x outward
    (0, 1, 5, 4),  # -y outward
    (2, 6, 7, 3),  # +y outward
)


def raster_occluder(m, vertices, pose, boxes=None):
    """Rasterize fixture CAD depth into m.occluder using estimated pose (never truth)."""
    H, W = m.grad.shape[1:]
    if boxes:
        Kinv = np.linalg.inv(m.K)
        R_cw = m.T[:3, :3].T
        t_w = m.T[:3, 3]
        for lo, hi in boxes:
            corners_local = np.array([
                [lo[0], lo[1], lo[2]],
                [hi[0], lo[1], lo[2]],
                [lo[0], hi[1], lo[2]],
                [hi[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [hi[0], lo[1], hi[2]],
                [lo[0], hi[1], hi[2]],
                [hi[0], hi[1], hi[2]],
            ], dtype=np.float64)
            corners_w = corners_local @ pose[:3, :3].T + pose[:3, 3]
            corners_c = (corners_w - t_w) @ R_cw.T
            if not np.all(corners_c[:, 2] > 1e-3):
                continue
            uv, front = project_points(corners_w, m.T, m.K)
            if not front.all():
                continue
            for idx in _BOX_FACES:
                pts_c = corners_c[list(idx)]
                normal_c = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0])
                norm_n = float(np.linalg.norm(normal_c))
                if norm_n < 1e-12:
                    continue
                normal_c = normal_c / norm_n
                # Outward normal faces the camera (origin in camera frame) when n · p0 < 0.
                d_plane = float(np.dot(normal_c, pts_c[0]))
                if d_plane >= 0.0:
                    continue
                poly = np.rint(uv[list(idx)]).astype(np.int32)
                x0 = max(0, int(poly[:, 0].min()))
                x1 = min(W - 1, int(poly[:, 0].max()))
                y0 = max(0, int(poly[:, 1].min()))
                y1 = min(H - 1, int(poly[:, 1].max()))
                if x1 < x0 or y1 < y0:
                    continue
                sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
                cv2.fillConvexPoly(sub, poly - np.array([x0, y0], dtype=np.int32), 1)
                ys, xs = np.nonzero(sub)
                if ys.size == 0:
                    continue
                px = xs + x0
                py = ys + y0
                # Exact planar ray-depth: z = (n · p0) / (n · K^-1 [u, v, 1])
                denom = (
                    (normal_c[0] * Kinv[0, 0] + normal_c[1] * Kinv[1, 0] + normal_c[2] * Kinv[2, 0]) * px
                    + (normal_c[0] * Kinv[0, 1] + normal_c[1] * Kinv[1, 1] + normal_c[2] * Kinv[2, 1]) * py
                    + (normal_c[0] * Kinv[0, 2] + normal_c[1] * Kinv[1, 2] + normal_c[2] * Kinv[2, 2])
                )
                valid = denom < -1e-9
                if not np.any(valid):
                    continue
                z_vals = d_plane / denom[valid]
                px_v = px[valid]
                py_v = py[valid]
                cur = m.occluder[py_v, px_v]
                upd = (z_vals > 1e-3) & ((cur <= 0.0) | (z_vals < cur))
                if np.any(upd):
                    m.occluder[py_v[upd], px_v[upd]] = z_vals[upd]
        return
    world = vertices @ pose[:3, :3].T + pose[:3, 3]
    uv, front = project_points(world, m.T, m.K)
    if front.all():
        z = ((world - m.T[:3, 3]) @ m.T[:3, :3])[:, 2].min()
        mask = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
        inside = (mask != 0) & ((m.occluder == 0) | (m.occluder > z))
        m.occluder[inside] = z


def plane_coefficients(plane):
    a,b,h=plane
    vec=np.array([-a,-b,1.])
    length=np.linalg.norm(vec); normal=vec/length
    J=np.zeros((4,3))
    J[:3,:2]=-(np.eye(3)-np.outer(normal,normal))[:,:2]/length
    J[3]=[h*a/length**3,h*b/length**3,-1/length]
    return np.r_[normal,-h/length],J
