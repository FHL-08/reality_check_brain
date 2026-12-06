"""The official cell's RGB and measured-FK observation boundary. No scene labels or depth images."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation
from scipy.special import expit, logsumexp

from brain.perception import scene_contract as contract
from brain.perception.arm_landmarks import ArmLandmarks, fk_points
from brain.perception.arm_reference import ArmReference
from brain.perception.contours import arm_outline, gradients, peaks
from brain.perception.joint_pose import JointPose, image_modes
from brain.perception.keypoint_observations import PARTS, Keypoints, fixture_points
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.online_calibration import (
    RGBObservation,
    contact_pose,
    fixture_factor,
    project_points,
    retract,
    solve_rgb,
)
from brain.perception.pose_distribution import axis_components, calibrate_object
from brain.perception.pose_distribution import calibration as calibration_model
from brain.perception.visibility import features, part_occupancy, surface_evidence, table_field, table_grid
from brain.types import PoseSE3


def bolt_endpoint_offsets(part):
    """Signed head/tip offsets along bolt +X."""
    return np.array([(part["length"] + part["head_height"]) / 2, -(part["length"] + part["head_height"]) / 2])


def held_class_index(heat, allowed, class_prior=None):
    """Strongest allowed part heat inside the fixed wrist crop used by the held-pose network.

    The network never sees pixels outside that crop. Static clutter elsewhere in the wrist image
    must therefore not choose the held part's class or CAD geometry.
    """
    from brain.perception.held_keypoint_observations import STRIDE
    from brain.perception.held_pose import CROP_XYWH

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
        self._profiles = (
            json.loads(Path(__file__).with_name("calibration_sensor.json").read_text())
            if sensor_profiles is None
            else sensor_profiles
        )
        self._systematic = (
            np.array(
                json.loads(Path(__file__).with_name("calibration_systematic.json").read_text())["covariance"]
            )
            if calibration_systematic is None
            else calibration_systematic
        )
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
            if p["view"] == frame.view and np.allclose(p["K"], frame.K, atol=1e-3):
                return {k: LandmarkNoise(**m) for k, m in p["noise"].items()}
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
        noise = self.sensor_noise(frame)
        obs = RGBObservation(
            ep,
            frame.view,
            frame.K,
            self.ref.camera("wrist")[1],
            uv[15:],
            score[15:],
            fk_points(self.ref),
            arm_uv,
            arm_score,
            frame.rgb.shape[:2],
            frame,
            fixture_noise=noise.get("fixture"),
            arm_noise=noise.get("arm"),
        )
        return obs, maps

    def calibrate(self, observations, nominal, plane):
        keypoints = solve_rgb(
            observations, nominal, plane, self.local, self._uninformative_fixture, self.arm_noise
        )
        updated = []
        for o in observations:
            f = o.frame
            self.ref.set_joints(f.q, f.opening)
            T = o.wrist if o.view == "wrist" else keypoints.side[o.view]
            z, _ = self.ref.render(o.view, keypoints.side)
            # CAD raster uses the reference camera's K. Project to actual sensor pixels for matching.
            ref_K = self.ref.camera(o.view)[0]
            pts, uv, normals = arm_outline(z, ref_K, T)
            homogeneous = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.solve(ref_K.T, o.K.T)
            uv = homogeneous[:, :2] / homogeneous[:, 2:]
            radius = self.observation_model["radius"]
            hits, scores = peaks(gradients(f.rgb), uv, normals, radius)
            updated.append(
                replace(
                    o,
                    contour=(
                        pts,
                        hits,
                        normals,
                        scores,
                        self.edge_noise,
                        radius,
                        self.observation_model["arm_rho"],
                    ),
                )
            )
        result = solve_rgb(
            updated, keypoints.side, keypoints.plane, self.local, self._uninformative_fixture, self.arm_noise
        )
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

    def set_held_class_prior(self, class_distribution):
        """Restrict held tracking using the perceived posterior of the instance being grasped.

        This is instance evidence supplied by the planner-bound scene object, not task inventory.
        Confident posterior mass chooses the tracker CAD; lower-probability classes remain allowed
        when they carry at least one fifth of the MAP probability, so uncertain evidence does not
        collapse to an overconfident class.
        """
        positive = {
            str(k): max(float(v), 0.0)
            for k, v in dict(class_distribution or {}).items()
            if str(k) in PARTS and float(v) > 0.0
        }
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
        """Legacy helper: held-net is a measurement of an existing carried track, never spawning alone."""
        if (
            frame is None
            or maps is None
            or self._held_net is None
            or self._held_kp is None
            or self.held_class_prior is None
        ):
            return
        return

    def measure_held_pose(self, part_class: str, kind: str, T_hand_prior=None, C_hand_prior=None):
        """Run the held-pose network + local CAD contour LM refinement as a measurement for one track.

        Evaluates the wrist CAD render-and-compare + endpoint + jaw-width + transition log-posterior
        from both the network prior and (when available) the propagated hand prior covariance so OOD
        grasp geometries (pitched/standing bolts, on-edge nuts) remain physically consistent across ticks.
        """
        frame = getattr(self, "_last_wrist_frame", None)
        maps = getattr(self, "_last_held_maps", None)
        if frame is None or maps is None or self._held_net is None or self._held_kp is None:
            return None
        if kind not in ("bolt", "nut") or part_class not in self.objects.cad:
            return None
        vertices, part = self.objects.cad[part_class]
        occluders = getattr(self, "_last_occluders", None)
        robot_depth = None if occluders is None else occluders.get("wrist")
        net_cache = getattr(self, "_last_held_net_cache", None)
        if not isinstance(net_cache, dict):
            net_cache = {}
            self._last_held_net_cache = net_cache
        net_key = (round(float(frame.opening), 6), kind)
        if net_key in net_cache:
            network = net_cache[net_key]
        else:
            network = self._held_net.infer(frame.rgb, float(frame.opening), kind)
            net_cache[net_key] = network

        from brain.perception.grasp_manifold import (
            hand_state as gm_hand_state,
        )
        from brain.perception.grasp_manifold import (
            make_evidence,
            refine_held_pose,
            view_score,
        )
        from brain.perception.held_keypoint_observations import ENDPOINTS, STRIDE
        from brain.perception.held_keypoint_observations import PARTS as H_PARTS
        from brain.perception.pose_distribution import quotient_error
        from brain.perception.tracker_model import (
            jaw_width_llr,
            load_tracker_model,
            pad_contact_geometry,
        )

        self.ref.set_joints(np.asarray(frame.q, dtype=float), float(frame.opening))
        K, T_cam = self.ref.camera("wrist")
        if robot_depth is None:
            robot_depth, _ = self.ref.render("wrist", {})
        evidence = make_evidence(
            frame.rgb, K, T_cam, frame.q, float(frame.opening), "wrist", maps, robot_depth
        )
        H_hand, pad_c_h, aperture = gm_hand_state(self.ref)
        pad_sz = self.ref.model.geom("gripper/left_pad1").size.copy()
        endpoints = None
        endpoint_offsets = bolt_endpoint_offsets(part) if kind == "bolt" else None
        if kind == "bolt" and endpoint_offsets is not None:
            heat = maps.heat[H_PARTS.index(part_class)]
            y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
            if float(heat[y, x]) > 0.08:
                cell = np.array([x, y], dtype=float)
                endpoints = STRIDE * (cell + maps.reg[ENDPOINTS, y, x].reshape(2, 2) * 16) + (STRIDE - 1) / 2

        T_net = np.asarray(network["T_hand_object"], dtype=float).copy()
        sigma_net = np.asarray(network["sigma"], dtype=float).copy()
        sigma_net_1s = sigma_net / 1.96
        T_pr = None
        if T_hand_prior is not None:
            T_pr = np.asarray(T_hand_prior, dtype=float).copy()
            if kind == "bolt" and float(np.dot(T_net[:3, 0], T_pr[:3, 0])) < 0.0:
                T_net[:3, :3] = T_net[:3, :3] @ np.diag([-1.0, -1.0, 1.0])

        # Unified multi-start MAP refinement over network prior and pad-constrained kinematic prior:
        # refine from T_net and (when available) T_pr using intrinsic wrist-contour 1-sigma widths
        # (never exporting tracker prior covariance as measurement covariance), then pick the best
        # visual/jaw/pad posterior with a rotational basin tie-breaker only when the two starts
        # disagree by > 35 deg (OOD grasp orientations like on-edge nuts).
        fit_net = refine_held_pose(
            vertices[::4],
            T_net,
            [evidence],
            [H_hand],
            sigma_net_1s,
            [endpoints],
            endpoint_offsets,
            max_nfev=8,
        )
        candidates_fit = [fit_net]
        C_pr_rot = None
        fit_prior = None
        if T_pr is not None:
            sigma_prior_1s = sigma_net_1s.copy()
            C_rot_floor = np.diag([math.radians(8.0) ** 2, math.radians(10.0) ** 2, math.radians(8.0) ** 2])
            if (
                C_hand_prior is not None
                and np.asarray(C_hand_prior).shape == (6, 6)
                and np.all(np.isfinite(C_hand_prior))
            ):
                C_pr_arr = np.asarray(C_hand_prior, dtype=float)
                C_pr_rot = 0.5 * (C_pr_arr[3:6, 3:6] + C_pr_arr[3:6, 3:6].T) + C_rot_floor
            else:
                C_pr_rot = C_rot_floor
            fit_prior = refine_held_pose(
                vertices[::4],
                T_pr,
                [evidence],
                [H_hand],
                sigma_prior_1s,
                [endpoints],
                endpoint_offsets,
                max_nfev=8,
            )
            candidates_fit.append(fit_prior)

        if len(candidates_fit) > 1:
            model_trk = load_tracker_model()
            dq_starts = quotient_error(fit_net["T_hand_object"], T_pr, kind)
            cross_basin = float(np.linalg.norm(dq_starts[3:6])) > math.radians(35.0)

            def _wrist_pose_ll(T_cand: np.ndarray) -> float:
                Two = H_hand @ T_cand
                vs = float(view_score(vertices[::4], Two, evidence))
                ep_ll = 0.0
                if endpoints is not None and endpoint_offsets is not None:
                    world_ep = np.asarray(endpoint_offsets)[:, None] * Two[:3, 0] + Two[:3, 3]
                    pred_ep, front_ep = project_points(world_ep, evidence.T, evidence.K)
                    r_ep = np.where(front_ep[:, None], (pred_ep - np.asarray(endpoints)) / 16.0, 4.0)
                    ep_ll = -0.5 * float(np.sum(r_ep**2))
                jaw_ll = float(
                    jaw_width_llr(
                        float(aperture),
                        pad_contact_geometry(vertices, T_cand, pad_c_h, pad_sz),
                        model_trk,
                        extra_width_sigma_m=0.003,
                    )
                )
                pad_ll = -0.5 * float(np.sum(((T_cand[:3, 3] - pad_c_h) / 0.035) ** 2))
                prior_ll = 0.0
                if cross_basin and C_pr_rot is not None:
                    dq_r = quotient_error(T_cand, T_pr, kind)[3:6]
                    prior_ll = -0.5 * float(dq_r @ np.linalg.solve(C_pr_rot, dq_r))
                return vs + ep_ll + jaw_ll + pad_ll + prior_ll

            fit = max(candidates_fit, key=lambda f_c: _wrist_pose_ll(f_c["T_hand_object"]))
        else:
            fit = fit_net

        from_prior = fit_prior is not None and fit is fit_prior
        if from_prior:
            # Export evidence-only information (excluding the tracker-prior regularization rows)
            # so weak wrist evidence never double-counts the tracker's own prediction as a tight
            # measurement. Regularize with an uninformative floor (at least sigma_net_1s) for
            # numerical invertibility.
            ev_info = fit.get("evidence_information")
            weak_1s = np.maximum(
                sigma_net_1s,
                np.array([0.25, 0.25, 0.25, 0.025, 0.025, 0.025], dtype=float),
            )
            info_floor = np.diag(1.0 / (weak_1s**2))
            if ev_info is not None and np.asarray(ev_info).shape == (6, 6) and np.all(np.isfinite(ev_info)):
                cov_out = np.linalg.pinv(0.5 * (ev_info + ev_info.T) + info_floor)
            else:
                cov_out = np.diag(weak_1s**2)
            sigma_out = 1.96 * np.sqrt(np.clip(np.diag(cov_out), 0.0, None))
        else:
            cov_fit = fit.get("covariance")
            if cov_fit is not None and np.asarray(cov_fit).shape == (6, 6):
                cov_out = np.asarray(cov_fit, dtype=float).copy()
                sigma_out = 1.96 * np.sqrt(np.clip(np.diag(cov_out), 0.0, None))
            else:
                cov_out = np.diag(sigma_net_1s**2)
                sigma_out = sigma_net.copy()
        return {
            "T_hand_object": fit["T_hand_object"],
            "rotation": fit["T_hand_object"][:3, :3],
            "translation": fit["T_hand_object"][:3, 3].copy(),
            "sigma": np.asarray(sigma_out, dtype=float).copy(),
            "covariance": cov_out,
            "from_prior": from_prior,
            "direction": network["direction"],
            "direction_prob": network["direction_prob"],
            "flip": network["flip"],
            "flip_prob": network["flip_prob"],
            "network_T": network["T_hand_object"],
            "network_sigma": network["sigma"],
        }

    def measurement_factors(self, frame, maps, calibration, occluder=None):
        self.ref.set_joints(frame.q, frame.opening)
        T = self.ref.camera("wrist")[1] if frame.view == "wrist" else calibration.side[frame.view]
        if occluder is None:
            z, _ = self.ref.render(frame.view, calibration.side)
            refK = self.ref.camera(frame.view)[0]
            z = cv2.warpPerspective(z, frame.K @ np.linalg.inv(refK), (640, 360), flags=cv2.INTER_NEAREST)
        else:
            z = np.asarray(occluder)
        uv, score = self.kp.decode(*maps)
        return image_modes(frame, maps, T, z), (uv[15:], score[15:], self.sensor_noise(frame).get("fixture"))

    def hand_state(self):
        """Hand frame, pad centre, pad half-sizes and aperture at the current encoder reading."""
        pads = [self.ref.data.geom(f"gripper/{side}_pad1") for side in ("left", "right")]
        site = self.ref.data.site("gripperframe")
        H = np.eye(4)
        H[:3, :3] = site.xmat.reshape(3, 3)
        H[:3, 3] = site.xpos
        return {
            "H": H,
            "pad_centre": (pads[0].xpos + pads[1].xpos) / 2,
            "pad_size": self.ref.model.geom("gripper/left_pad1").size.copy(),
            "aperture": float(self.ref.aperture),
        }

    def raw_scene(self, bundle, calibration, episode, occluders=None):
        """All image-dependent work, returned as a serialisable record plus arrays. Nothing here
        depends on the fitted pose, existence or field calibration; publish() applies those."""
        bundle = tuple(bundle)
        if len({f.view for f in bundle}) != len(bundle):
            raise ValueError("duplicate exposure for one camera")
        modes = {}
        pixels = {}
        hands = {}
        held_maps = None
        wrist_frame = None
        batched_maps = self.kp.maps_batch([frame.rgb for frame in bundle])
        for frame, maps in zip(bundle, batched_maps, strict=True):
            modes[frame.view], pixels[frame.view] = self.measurement_factors(
                frame, maps, calibration, None if occluders is None else occluders.get(frame.view)
            )
            hands[frame.view] = self.hand_state()
            if frame.view == "wrist":
                wrist_frame = frame
                if self._held_kp is not None:
                    held_maps = self._held_kp.maps(frame.rgb)
        F, Fcov, Fjac = self.track_fixture(episode, calibration, modes, pixels)
        for m in modes.values():
            raster_occluder(m, self.local, F, boxes=self.fixture_boxes)
        reference = max(bundle, key=lambda f: f.timestamp).view if bundle else None
        # Unified multi-view estimation on every exposure: no mode switches, no cached-table replay,
        # and no standalone held-net track spawning. The unified tracker associates all detections
        # against its static+carried predictions and queries `measure_held_pose` for carried tracks.
        objects = self.objects.estimate(modes, calibration.plane, calibration.covariance)
        held = []
        self._last_modes = modes
        self._last_held_maps = held_maps
        self._last_wrist_frame = wrist_frame
        self._last_held_net_cache = {}
        self._last_frames = {f.view: f for f in bundle}
        self._last_hands = hands
        self._last_reference = reference
        self._last_occluders = occluders
        grid = table_grid(self.objects, calibration.plane)
        evidence = surface_evidence(self.objects, {f.view: f.rgb for f in bundle}, modes, grid)
        record = {
            "timestamps": {f.view: f.timestamp for f in bundle},
            "reference": reference,
            "hands": {v: {k: np.asarray(x).tolist() for k, x in h.items()} for v, h in hands.items()},
            "objects": objects,
            "held": held,
            "fixture": {"T": F, "covariance": Fcov, "jacobian": Fjac},
            "plane": np.asarray(calibration.plane).tolist(),
            "calibration_covariance": calibration.covariance,
            "grid": {k: grid[k] for k in ("step", "size", "shape", "yaw")},
            "cameras": {
                v: {"K": m.K, "T": m.T, "threshold": m.threshold if np.isfinite(m.threshold) else None}
                for v, m in modes.items()
            },
        }
        arrays = {"xyz": grid["xyz"], "E": evidence["E"], "heat": evidence["heat"], "miss": evidence["miss"]}
        return contract._serializable(record), arrays

    def measure(self, bundle, calibration, episode) -> contract.ViabilityScene:
        """Measure the Track B scene in survey world coordinates. Plane is n.x + offset = 0."""
        return self.publish(*self.raw_scene(bundle, calibration, episode))

    def publish(self, record, arrays, model=None):
        """Apply the validated measurement model to one raw record. Scoring uses this same path."""
        return publish(self.objects, record, arrays, model)

    def track_fixture(self, episode, cal, modes, pixels):
        cal_z = None
        if episode in cal.fixtures:
            F0 = cal.fixtures[episode]
            cal_z = np.r_[F0[:2, 3], np.arctan2(F0[1, 0], F0[0, 0])]
        # Prior comes strictly from the camera-localisation filter's estimated fixture pose or an
        # uninformative tabletop-centred prior; never from a surveyed nominal fixture pose.
        prior_mean = cal_z if cal_z is not None else self._uninformative_fixture
        prev_z = self._fixture[1] if (self._fixture is not None and self._fixture[0] == episode) else None
        scale = np.r_[self.objects.table_size.max() / np.sqrt(12) * np.ones(2), np.pi / np.sqrt(3)]

        def residual(z, shared):
            F = contact_pose(cal.plane + shared[12:], z)
            xyz = self.local @ F[:3, :3].T + F[:3, 3]
            # The previous pose is an initializer only. Retrying a bundle cannot count it twice.
            anchor = prior_mean if modes else (prev_z if prev_z is not None else prior_mean)
            diff = np.array(
                [
                    z[0] - anchor[0],
                    z[1] - anchor[1],
                    np.arctan2(np.sin(z[2] - anchor[2]), np.cos(z[2] - anchor[2])),
                ]
            )
            out = [diff / scale]
            for v, m in modes.items():
                T = m.T if v == "wrist" else retract(m.T, shared[:6] if v == "left" else shared[6:12])
                uv, s, n = pixels[v]
                out.append(fixture_factor(xyz, T, m.K, uv, s, (360, 640), n)[0].ravel())
            return np.concatenate(out)

        zero = np.zeros(15)
        seeds = []
        if prev_z is not None:
            seeds.append(prev_z)
        if cal_z is not None:
            seeds.append(cal_z)
        if not seeds:
            seeds = [np.r_[self.objects.table_xy, yaw] for yaw in (0.0, 0.5 * np.pi, np.pi, -0.5 * np.pi)]
        fits = [least_squares(residual, z, args=(zero,), x_scale="jac") for z in seeds]
        fit = min(fits, key=lambda f: f.cost)
        z = fit.x
        F = contact_pose(cal.plane, z)
        self._fixture = (episode, z.copy())

        def tangent(z, dc):
            T = contact_pose(cal.plane + dc[12:], z)
            return np.r_[T[:3, 3] - F[:3, 3], Rotation.from_matrix(T[:3, :3] @ F[:3, :3].T).as_rotvec()]

        A = approx_derivative(lambda x: tangent(x, zero), z) @ np.linalg.pinv(fit.jac)
        G = approx_derivative(lambda x: tangent(z, x), zero) - A @ approx_derivative(
            lambda x: residual(z, x), zero
        )
        return F, A @ A.T + G @ cal.covariance @ G.T, G


def published_objects(estimator, record, model):
    """Calibrated objects with the joint held/static/empty-hand posterior."""
    record = deepcopy(record)
    objs = [calibrate_object(o, model) for o in record["objects"]]
    for o in objs:
        nv = len(o.get("views", ()))
        for m in o["pose_modes"]:
            m["support"] = "table"
            m["n_views"] = nv
    serial = {}
    for o in objs:
        serial[o["class"]] = serial.get(o["class"], 0) + 1
        o.update(id=f"{o['class']}:{serial[o['class']]}", type_id=o["object_type"])
    held = []
    empty_hand = None
    reference = record["reference"]
    if reference is not None and "wrist" in record["cameras"]:
        hand = record["hands"][reference]
        Href = np.asarray(hand["H"])
        centre = np.asarray(hand["pad_centre"])
        R = Href[:3, :3]
        size = np.asarray(hand["pad_size"])
        box = R @ np.diag(np.square([2 * size[0], hand["aperture"] + 2 * size[2], 2 * size[1]]) / 12) @ R.T
        log_volume = np.log(estimator.table_size.prod() * estimator.scene_height)
        static = {o["assignment"]["wrist"]: o for o in objs if "wrist" in o["assignment"]}
        candidates = []
        for h_raw in record["held"]:
            h = calibrate_object(h_raw, model, held=True)
            conditioned = []
            for m in h["pose_modes"]:
                # Condition every pose mode on the measured pad volume, not only the leading one.
                P = np.asarray(m["pose"])
                C = np.asarray(m["covariance"])
                G = np.asarray(m["shared_jacobian"])
                S = C[:3, :3] + box
                d = P[:3, 3] - centre
                inv = np.linalg.pinv(S)
                log_ratio = log_volume - 0.5 * (d @ inv @ d + np.linalg.slogdet(2 * np.pi * S)[1])
                gain = C[:, :3] @ inv
                shared = np.asarray(m["shared_covariance"])
                conditioned.append(
                    (
                        np.log(max(m["weight"], 1e-300)) + log_ratio,
                        dict(
                            m,
                            pose=retract(P, -gain @ d).tolist(),
                            covariance=(C - gain @ C[:3]).tolist(),
                            shared_covariance=(shared - gain @ shared[:3]).tolist(),
                            shared_jacobian=(G - gain @ G[:3]).tolist(),
                            support="hand",
                        ),
                    )
                )
            scores = np.array([c for c, _ in conditioned])
            weights = np.exp(scores - logsumexp(scores))
            modes = [dict(m, weight=float(w)) for (_, m), w in zip(conditioned, weights, strict=True)]
            p = float(h["existence_probability"] * expit(logsumexp(scores)))
            candidates.append((h, modes, p))
        # One joint posterior over the hand: empty, or exactly one candidate held.
        odds = np.array([p / max(1 - p, np.finfo(float).eps) for _, _, p in candidates])
        empty_hand = float(1 / (1 + odds.sum()))
        for (h, modes, _), o in zip(candidates, odds, strict=True):
            p_held = float(o * empty_hand)
            obj = static.get(h["assignment"].get("wrist"))
            if obj is None:
                serial[h["class"]] = serial.get(h["class"], 0) + 1
                obj = dict(
                    h,
                    id=f"{h['class']}:{serial[h['class']]}",
                    type_id=h["object_type"],
                    pose_modes=[],
                    existence_probability=0.0,
                )
                objs.append(obj)
            # Table and hand alternatives of one physical object in one mixture.
            e_static = (1 - p_held) * obj["existence_probability"]
            exist = p_held + e_static
            obj["pose_modes"] = [
                dict(m, weight=m["weight"] * e_static / exist) for m in obj["pose_modes"]
            ] + [dict(m, weight=m["weight"] * p_held / exist) for m in modes]
            obj["pose_modes"].sort(key=lambda m: -m["weight"])
            obj["existence_probability"] = float(exist)
            obj["held_probability"] = p_held
            for task in obj["axis_sets"].values():
                task["components"] = [
                    {"axis": a.tolist(), "sigma": s, "weight": w} for a, s, w in axis_components(obj)
                ]
            top = obj["pose_modes"][0]
            obj["T_world_object"] = top["pose"]
            obj["pose_covariance"] = np.asarray(top["covariance"])
            axes = np.kron(np.eye(2), R.T)
            hand_modes = [
                dict(
                    m,
                    pose=np.linalg.solve(Href, np.asarray(m["pose"])).tolist(),
                    covariance=(axes @ np.asarray(m["covariance"]) @ axes.T).tolist(),
                )
                for m in modes
            ]
            held.append(
                contract.HeldPart(
                    obj["id"],
                    np.asarray(hand_modes[0]["pose"]),
                    np.asarray(hand_modes[0]["covariance"]),
                    p_held,
                    tuple(hand_modes),
                )
            )
    return objs, held, empty_hand


def field_features(estimator, record, arrays, objs, prior):
    """Per-cell occupancy and empty-surface features from published objects and raw pixel evidence."""
    grid = dict(record["grid"], xyz=np.asarray(arrays["xyz"]), step=np.asarray(record["grid"]["step"]))
    yaw = grid["yaw"]
    grid["axes"] = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    table_parts = []
    for o in objs:
        modes = [m for m in o["pose_modes"] if m["support"] == "table"]
        total = sum(m["weight"] for m in modes)
        if total > 0:
            table_parts.append(
                dict(
                    o,
                    existence_probability=o["existence_probability"] - o.get("held_probability", 0.0),
                    pose_modes=[dict(m, weight=m["weight"] / total) for m in modes],
                )
            )
    evidence = {
        "E": np.asarray(arrays["E"]),
        "heat": np.asarray(arrays["heat"]),
        "miss": np.asarray(arrays["miss"]),
    }
    return features(evidence, part_occupancy(estimator, grid, table_parts), prior, tuple(grid["shape"]))


def publish(estimator, record, arrays, model=None):
    """Apply the validated measurement model to one raw record. Scoring uses this same path."""
    model = calibration_model() if model is None else model
    objs, held, empty_hand = published_objects(estimator, record, model)
    reference = record["reference"]
    ny, nx = record["grid"]["shape"]
    yaw = record["grid"]["yaw"]
    field = table_field(field_features(estimator, record, arrays, objs, model["field"]["prior"]), model)
    field = {
        "frame": "survey_world_z_up_nominal_table",
        "centre_xy": estimator.table_xy.tolist(),
        "yaw_rad": float(yaw),
        "cell_size_m": list(record["grid"]["step"]),
        "outside": "unknown",
        "off_plane": "unknown",
        **{k: v.reshape(ny, nx).tolist() for k, v in field.items()},
    }
    fixture = record["fixture"]
    objs.append(
        {
            "id": "fixture",
            "type_id": "fixture",
            "T_world_object": fixture["T"],
            "pose_covariance": fixture["covariance"],
            "existence_probability": 1.0,
            "class_distribution": {"fixture": 1.0},
            "symmetry_modes": {"group": "C1"},
        }
    )
    # Cross-object covariance of the mixtures: mode choices are independent given the shared
    # calibration, so it is the mean calibration Jacobian of each mixture, sandwiched.
    jac = {
        o["id"]: sum(m["weight"] * np.asarray(m["shared_jacobian"]) for m in o["pose_modes"])
        for o in objs
        if o["id"] != "fixture"
    }
    jac["fixture"] = np.asarray(fixture["jacobian"])
    coeff, J = plane_coefficients(record["plane"])
    cov = np.asarray(record["calibration_covariance"])
    jac["table"] = np.column_stack([np.zeros((4, 12)), J])
    keys = list(jac)
    objects = tuple(
        contract.SceneObject(
            id=o["id"],
            type_id=o["type_id"],
            pose=PoseSE3.from_matrix(np.asarray(o["T_world_object"])),
            pose_covariance=np.asarray(o["pose_covariance"], dtype=float),
            class_distribution=o["class_distribution"],
            symmetry_modes=contract.Symmetry(
                o["symmetry_modes"]["group"],
                tuple(o["symmetry_modes"]["axis"]) if "axis" in o["symmetry_modes"] else None,
            ),
            existence_probability=o["existence_probability"],
            pose_modes=tuple(o.get("pose_modes", ())),
            axis_sets=o.get("axis_sets", {}),
        )
        for o in objs
    )
    return contract.ViabilityScene(
        objects=objects,
        table=contract.TablePlane(
            normal=coeff[:3], offset=float(coeff[3]), covariance=J @ cov[12:15, 12:15] @ J.T
        ),
        timestamps=dict(record["timestamps"]),
        gripper_aperture_m=record["hands"][reference]["aperture"] if reference is not None else None,
        held_parts=tuple(held),
        empty_hand_probability=empty_hand,
        unobserved_region=field,
        calibration_covariance=cov,
        cross_covariance={(k, l): jac[k] @ cov @ jac[l].T for i, k in enumerate(keys) for l in keys[i + 1 :]},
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
    """Rasterize fixture CAD ray-depth into m.occluder using estimated pose (never truth)."""
    H, W = m.grad.shape[1:]
    if not boxes:
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.size == 0:
            return
        boxes = [(verts.min(axis=0), verts.max(axis=0))]
    Kinv = np.linalg.inv(m.K)
    R_cw = m.T[:3, :3].T
    t_w = m.T[:3, 3]
    eps = float(np.finfo(np.float64).eps)
    near_clip = float(np.finfo(np.float32).eps)
    for lo, hi in boxes:
        corners_local = np.array(
            [
                [lo[0], lo[1], lo[2]],
                [hi[0], lo[1], lo[2]],
                [lo[0], hi[1], lo[2]],
                [hi[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [hi[0], lo[1], hi[2]],
                [lo[0], hi[1], hi[2]],
                [hi[0], hi[1], hi[2]],
            ],
            dtype=np.float64,
        )
        corners_w = corners_local @ pose[:3, :3].T + pose[:3, 3]
        corners_c = (corners_w - t_w) @ R_cw.T
        if not np.all(corners_c[:, 2] > near_clip):
            continue
        uv, front = project_points(corners_w, m.T, m.K)
        if not front.all():
            continue
        for idx in _BOX_FACES:
            pts_c = corners_c[list(idx)]
            normal_c = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0])
            norm_n = float(np.linalg.norm(normal_c))
            if norm_n <= eps:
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
            valid = denom < -eps
            if not np.any(valid):
                continue
            z_vals = d_plane / denom[valid]
            px_v = px[valid]
            py_v = py[valid]
            cur = m.occluder[py_v, px_v]
            upd = (z_vals > near_clip) & ((cur <= 0.0) | (z_vals < cur))
            if np.any(upd):
                m.occluder[py_v[upd], px_v[upd]] = z_vals[upd]


def plane_coefficients(plane):
    a, b, h = plane
    vec = np.array([-a, -b, 1.0])
    length = np.linalg.norm(vec)
    normal = vec / length
    J = np.zeros((4, 3))
    J[:3, :2] = -(np.eye(3) - np.outer(normal, normal))[:, :2] / length
    J[3] = [h * a / length**3, h * b / length**3, -1 / length]
    return np.r_[normal, -h / length], J
