"""Recursive held-part tracking: network prior, measurement fusion, local LM refinement."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from brain.perception.arm_reference import ArmReference
from brain.perception.grasp_manifold import hand_state, make_evidence, refine_held_pose
from brain.perception.held_keypoint_observations import ENDPOINTS, PARTS, STRIDE, Keypoints


def fuse_pose(previous, network):
    """Fuse two hand-frame pose estimates represented by diagonal six-sigma vectors."""
    sp = np.maximum(previous["sigma"], 1e-5)
    sn = np.maximum(network["sigma"], 1e-5)
    wp, wn = 1 / sp**2, 1 / sn**2
    trans = (previous["translation"] * wp[3:] + network["translation"] * wn[3:]) / (wp[3:] + wn[3:])
    Rp, Rn = previous["rotation"], network["rotation"]
    delta = Rotation.from_matrix(Rn @ Rp.T).as_rotvec()
    if np.linalg.norm(delta) > np.pi / 4:
        # Discrete direction/flip disagreement is not a continuous small-error fusion problem.
        Rf = Rn.copy()
    else:
        vp = float(np.mean(sp[:3] ** 2))
        vn = float(np.mean(sn[:3] ** 2))
        frac = (1 / vn) / (1 / vp + 1 / vn)
        Rf = Rotation.from_rotvec(delta * frac).as_matrix() @ Rp
    sigma = 1 / np.sqrt(wp + wn)
    T = np.eye(4)
    T[:3, :3] = Rf
    T[:3, 3] = trans
    return {"T_hand_object": T, "rotation": Rf, "translation": trans, "sigma": sigma}


class HeldTracker:
    """One held object. Truth is never an input; q/opening come from encoders."""

    def __init__(
        self,
        prior_net,
        keypoints: Keypoints,
        reference: ArmReference,
        vertices,
        part_id: str,
        shape: str,
        endpoint_offsets=None,
        lm_nfev=8,
    ):
        self.net = prior_net
        self.kp = keypoints
        self.ref = reference
        self.vertices = vertices
        self.part_id = part_id
        self.shape = shape
        self.endpoint_offsets = endpoint_offsets
        self.lm_nfev = int(lm_nfev)
        self.state = None

    def observation(self, rgb, q, opening, robot_depth=None, keypoint_maps=None):
        self.ref.set_joints(np.asarray(q, dtype=float), float(opening))
        K, T = self.ref.camera("wrist")
        if robot_depth is None:
            robot_depth, _ = self.ref.render("wrist", {})
        maps = self.kp.maps(rgb) if keypoint_maps is None else keypoint_maps
        evidence = make_evidence(rgb, K, T, q, float(opening), "wrist", maps, robot_depth)
        H, _pad_centre, _aperture = hand_state(self.ref)
        endpoints = None
        endpoint_score = 0.0
        if self.shape == "bolt" and self.endpoint_offsets is not None:
            heat = maps.heat[PARTS.index(self.part_id)]
            y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
            endpoint_score = float(heat[y, x])
            if endpoint_score > 0.08:
                cell = np.array([x, y], dtype=float)
                endpoints = STRIDE * (cell + maps.reg[ENDPOINTS, y, x].reshape(2, 2) * 16) + (STRIDE - 1) / 2
        return evidence, H, endpoints, endpoint_score

    def update(self, rgb, q, opening, robot_depth=None, keypoint_maps=None):
        network = self.net.infer(rgb, float(opening), self.shape)
        prior = network if self.state is None else fuse_pose(self.state, network)
        evidence, H, endpoints, endpoint_score = self.observation(rgb, q, opening, robot_depth, keypoint_maps)
        fit = refine_held_pose(
            self.vertices[::4],
            prior["T_hand_object"],
            [evidence],
            [H],
            prior["sigma"],
            [endpoints],
            self.endpoint_offsets,
            max_nfev=self.lm_nfev,
        )
        R = fit["T_hand_object"][:3, :3]
        trans = fit["T_hand_object"][:3, 3].copy()
        # The LM step changes the mean. Its covariance is not treated as independent evidence:
        # calibration of the complete recursive runtime happens once, on disjoint sequences.
        sigma = prior["sigma"].copy()
        self.state = {
            "T_hand_object": fit["T_hand_object"],
            "rotation": R,
            "translation": trans,
            "sigma": sigma,
            "direction": network["direction"],
            "direction_prob": network["direction_prob"],
            "flip": network["flip"],
            "flip_prob": network["flip_prob"],
            "network_T": network["T_hand_object"],
            "network_sigma": network["sigma"],
            "lm": fit,
            "endpoint_score": endpoint_score,
        }
        return self.state

    def reset(self):
        self.state = None
