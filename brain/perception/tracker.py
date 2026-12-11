"""Unified Bayesian multi-object tracker with a single two-component motion model.

Every track evolves under one two-component mixture between ticks:
  - static on its support (weight `1 - held_prob`),
  - rigidly carried by the gripper flange (weight `held_prob`), propagated by encoder FK
    `T_world = H_t @ T_hand_object` with its in-hand pose estimated in the hand frame.

All detections from all cameras associate directly to the predicted tracks under this model.
Existence updates use CAD-rendered visibility against the arm/gripper/fixture occluders and
calibrated per-camera miss / false-alarm rates (fitted strictly on seeds 200-202).
The held-pose network is strictly a measurement of an existing carried track, never spawning
tracks by itself and never clamping confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit

from brain.perception.part_catalog import PART_CLASSES, part_kind
from brain.perception.pose_distribution import gaussian_covariance, quotient_error
from brain.perception.tracker_model import (
    jaw_width_llr,
    load_tracker_model,
    pad_contact_geometry,
    scene_miss_likelihood,
    stall_gap_llr,
    wrist_presence_features,
    wrist_visual_presence_llr,
)


def _psd(cov: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    w, v = np.linalg.eigh(c)
    return (v * np.maximum(w, floor)) @ v.T


def _adjoint_rotate_cov(R: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Rotate a 6x6 [translation, rotation] tangent covariance by 3x3 rotation matrix R."""
    A = np.zeros((6, 6), dtype=np.float64)
    A[:3, :3] = R
    A[3:, 3:] = R
    return _psd(A @ np.asarray(cov, dtype=np.float64) @ A.T)


def _apply_tangent(pose: np.ndarray, delta: np.ndarray) -> np.ndarray:
    out = np.asarray(pose, dtype=np.float64).copy()
    out[:3, 3] += delta[:3]
    out[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ out[:3, :3]
    return out


def _log_gaussian_3d(diff: np.ndarray, cov3: np.ndarray) -> float:
    S = 0.5 * (cov3 + cov3.T)
    w, v = np.linalg.eigh(S)
    w = np.maximum(w, 1e-8)
    S_inv = (v * (1.0 / w)) @ v.T
    logdet = float(np.sum(np.log(w)))
    d = np.asarray(diff, dtype=np.float64)
    m2 = float(d @ S_inv @ d)
    return -0.5 * (m2 + logdet + 3.0 * math.log(2.0 * math.pi))


def _class_log_likelihood(dist_a: dict[str, float], dist_b: dict[str, float]) -> float:
    """Log Bayes factor of two class posteriors coming from the same object vs independent."""
    keys = set(dist_a) | set(dist_b)
    if not keys:
        return 0.0
    n_cls = max(len(PART_CLASSES), len(keys))
    eps = 0.02 / n_cls
    inner = 0.0
    for k in keys:
        pa = (1.0 - 0.02) * max(float(dist_a.get(k, 0.0)), 0.0) + eps
        pb = (1.0 - 0.02) * max(float(dist_b.get(k, 0.0)), 0.0) + eps
        inner += pa * pb
    return math.log(max(inner * n_cls, 1e-6))


def _fuse_se3_quotient(
    prior_T: np.ndarray,
    prior_cov: np.ndarray,
    meas_T: np.ndarray,
    meas_cov: np.ndarray,
    kind: str,
    *,
    position_only: bool = False,
    max_mahalanobis2: float = 36.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """SE(3) quotient Kalman update; returns (post_T, post_cov, fused)."""
    P = _psd(prior_cov)
    R = _psd(meas_cov)
    if position_only:
        innov = np.asarray(meas_T[:3, 3], dtype=np.float64) - np.asarray(prior_T[:3, 3], dtype=np.float64)
        S = _psd(P[:3, :3] + R[:3, :3])
        try:
            m2 = float(innov @ np.linalg.solve(S, innov))
        except np.linalg.LinAlgError:
            return prior_T.copy(), P, False
        if not np.isfinite(m2) or m2 > max_mahalanobis2:
            return prior_T.copy(), P, False
        K = P[:3, :3] @ np.linalg.inv(S)
        post_T = prior_T.copy()
        post_T[:3, 3] = prior_T[:3, 3] + K @ innov
        post_P = P.copy()
        post_P[:3, :3] = _psd((np.eye(3) - K) @ P[:3, :3])
        return post_T, _psd(post_P), True

    innov = quotient_error(meas_T, prior_T, kind)
    S = _psd(P + R)
    try:
        m2 = float(innov @ np.linalg.solve(S, innov))
    except np.linalg.LinAlgError:
        return prior_T.copy(), P, False
    if not np.isfinite(m2) or m2 > max_mahalanobis2:
        return prior_T.copy(), P, False
    K = P @ np.linalg.inv(S)
    post_T = _apply_tangent(prior_T, K @ innov)
    post_P = _psd((np.eye(6) - K) @ P)
    return post_T, post_P, True


@dataclass
class Track:
    id: str
    class_distribution: dict[str, float]
    map_class: str
    existence: float
    existence_logit: float
    held_prob: float
    static_pose: np.ndarray
    static_local_cov: np.ndarray
    static_shared_cov: np.ndarray
    static_floor_cov: np.ndarray | None = None
    static_modes: list[dict] = field(default_factory=list)
    static_samples: int = 1
    class_obs_count: float = 1.0
    hand_pose: np.ndarray | None = None
    hand_local_cov: np.ndarray | None = None
    hand_sys_cov: np.ndarray | None = None
    hand_measured: bool = False
    hand_label: str = "fk_predicted"
    last_source_id: str | None = None
    matched_this_tick: bool = True
    unmatched_ticks: int = 0
    was_carried: bool = False
    confirmed: bool = False

    @property
    def static_total_cov(self) -> np.ndarray:
        return _psd(self.static_local_cov + self.static_shared_cov)

    @property
    def hand_total_cov(self) -> np.ndarray:
        if self.hand_local_cov is None:
            return np.diag([0.01**2] * 3 + [math.radians(15.0) ** 2] * 3)
        if self.hand_sys_cov is None:
            return _psd(self.hand_local_cov)
        return _psd(self.hand_local_cov + self.hand_sys_cov)


class UnifiedObjectTracker:
    """Single tracker, single two-component motion model (static vs rigidly carried by gripper)."""

    def __init__(self, model: dict | None = None):
        self._model_override = model
        self.tracks: dict[str, Track] = {}
        self._next_id: int = 1
        self._tick: int = 0
        self._prev_H: np.ndarray | None = None
        self._prev_aperture: float | None = None

    @property
    def model(self) -> dict:
        return self._model_override if self._model_override is not None else load_tracker_model()

    def _new_id(self) -> str:
        tid = f"perceived_{self._next_id:03d}"
        self._next_id += 1
        return tid

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._tick = 0
        self._prev_H = None
        self._prev_aperture = None

    def _extract_det_covariances(self, det: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = _psd(np.asarray(det["pose_covariance"], dtype=np.float64))
        modes = det.get("modes") or ()
        shared = np.zeros((6, 6), dtype=np.float64)
        local = total.copy()
        if modes:
            m0 = modes[0]
            if "shared_covariance" in m0:
                shared = _psd(np.asarray(m0["shared_covariance"], dtype=np.float64), floor=0.0)
            if "local_covariance" in m0:
                local = _psd(np.asarray(m0["local_covariance"], dtype=np.float64))
            else:
                local = _psd(total - shared)
        return total, local, shared

    @staticmethod
    def _cap_pos_cov(C: np.ndarray, max_std: float = 0.05) -> np.ndarray:
        M = 0.5 * (C + C.T)
        vals, vecs = np.linalg.eigh(M)
        vals = np.clip(vals, 1e-10, float(max_std) ** 2)
        return (vecs * vals) @ vecs.T

    def _det_pos_cov_1sigma(self, det: dict) -> np.ndarray:
        modes = det.get("modes") or ()
        if modes and "gaussian_covariance" in modes[0]:
            C = np.asarray(modes[0]["gaussian_covariance"], dtype=np.float64)[:3, :3]
        else:
            C_full = np.asarray(det["pose_covariance"], dtype=np.float64)
            kind = part_kind(det["map_class"])
            try:
                C = gaussian_covariance(C_full, kind, n_views=max(1, len(det.get("views", (1, 2)))))[:3, :3]
            except Exception:
                C = C_full[:3, :3]
        return self._cap_pos_cov(_psd(C)) + np.eye(3) * (0.004**2)

    def _track_pos_cov_1sigma(self, cov6: np.ndarray, cls_name: str, *, held: bool = False) -> np.ndarray:
        kind = part_kind(cls_name)
        try:
            C = gaussian_covariance(cov6, kind, n_views=2, held=held)[:3, :3]
        except Exception:
            C = np.asarray(cov6, dtype=np.float64)[:3, :3]
        return self._cap_pos_cov(_psd(C)) + np.eye(3) * (0.004**2)

    @staticmethod
    def _table_height(pos_w: np.ndarray, workspace_bounds: dict | None) -> float | None:
        if not workspace_bounds:
            return None
        plane_n = workspace_bounds.get("plane_normal")
        plane_d = workspace_bounds.get("plane_offset")
        if plane_n is not None and plane_d is not None:
            return float(np.dot(np.asarray(plane_n, dtype=np.float64), pos_w) + float(plane_d))
        return float(pos_w[2])

    @staticmethod
    def _in_fixture_pocket(pos_w: np.ndarray, workspace_bounds: dict | None) -> bool:
        """True when a point sits inside the perceived fixture's recessed pocket/tray volume."""
        if not workspace_bounds:
            return False
        T_fix = workspace_bounds.get("fixture_pose")
        if T_fix is None:
            return False
        T_f = np.asarray(T_fix, dtype=np.float64)
        p_loc = T_f[:3, :3].T @ (np.asarray(pos_w, dtype=np.float64) - T_f[:3, 3])
        return (
            abs(float(p_loc[0])) <= 0.135
            and abs(float(p_loc[1])) <= 0.120
            and -0.01 <= float(p_loc[2]) <= 0.155
        )

    @staticmethod
    def _in_workspace(
        pos_w: np.ndarray,
        workspace_bounds: dict | None,
        hand_pos_w: np.ndarray | None = None,
        n_views: int = 2,
        is_initial_tick: bool = False,
    ) -> bool:
        if not workspace_bounds:
            return True
        cxy = np.asarray(workspace_bounds["table_xy"], dtype=np.float64)
        size = np.asarray(workspace_bounds["table_size"], dtype=np.float64)
        yaw = float(workspace_bounds.get("table_yaw", 0.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        rel = np.asarray(pos_w[:2], dtype=np.float64) - cxy
        lx = cy * rel[0] + sy * rel[1]
        ly = -sy * rel[0] + cy * rel[1]
        margin = 0.15
        near_hand = hand_pos_w is not None and float(np.linalg.norm(pos_w - hand_pos_w)) < 0.18
        if not near_hand and (
            abs(lx) > 0.5 * float(size[0]) + margin or abs(ly) > 0.5 * float(size[1]) + margin
        ):
            return False
        plane_n = workspace_bounds.get("plane_normal")
        plane_d = workspace_bounds.get("plane_offset")
        if plane_n is not None and plane_d is not None:
            h_above = float(np.dot(np.asarray(plane_n, dtype=np.float64), pos_w) + float(plane_d))
        else:
            h_above = float(pos_w[2])
        # A solid rigid fastener cannot sit more than 2.5 cm underneath the solid table surface.
        if h_above < -0.025 or h_above > 0.75:
            return False
        # Before the arm moves (initial discovery), physical parts rest on the table or fixture
        # (<= 10 cm above table); mid-air initial triangulations far from the hand are hallucinations.
        if is_initial_tick and h_above > 0.10 and not near_hand:
            return False
        # A single-view monocular hallucination cannot float high in empty air far from the gripper.
        return not (n_views <= 1 and h_above > 0.12 and not near_hand)

    @staticmethod
    def _det_single_view(det: dict) -> str | None:
        views = tuple(det.get("views") or ())
        if len(views) == 1:
            return str(views[0])
        modes_d = det.get("modes") or ()
        if modes_d:
            vs = tuple(modes_d[0].get("views") or ())
            if len(vs) == 1:
                return str(vs[0])
        return None

    @classmethod
    def _ray_occluded_by_carried(
        cls,
        det: dict,
        modes: dict | None,
        carried_spheres: list[tuple[np.ndarray, float]],
    ) -> bool:
        """True when a single-view detection's viewing ray passes through an opaque carried object."""
        if not carried_spheres or not isinstance(modes, dict):
            return False
        v = cls._det_single_view(det)
        if v is None or v not in modes:
            return False
        m = modes[v]
        T_cam = getattr(m, "T", None)
        if T_cam is None:
            return False
        origin = np.asarray(T_cam, dtype=np.float64)[:3, 3]
        p_det = np.asarray(det["pose"], dtype=np.float64)[:3, 3]
        vec = p_det - origin
        d_det = float(np.linalg.norm(vec))
        if d_det < 1e-4:
            return False
        r_hat = vec / d_det
        for p_c, r_cad in carried_spheres:
            rel = p_c - origin
            depth_c = float(np.dot(rel, r_hat))
            if 0.02 < depth_c < d_det + r_cad:
                perp = float(np.linalg.norm(rel - depth_c * r_hat))
                if perp <= r_cad + 0.015:
                    return True
        return False

    def _jaw_grasp_llr(
        self,
        tr: Track,
        T_hand: np.ndarray,
        pad_centre_h: np.ndarray,
        pad_size: np.ndarray,
        aperture_m: float,
        extra_w_sigma: float,
        cad: dict,
        model: dict,
        *,
        measured_opening: float | None = None,
        commanded_opening: float | None = None,
    ) -> tuple[float, dict]:
        """Direct physical jaw likelihood marginalized over class posterior using stall gap when available."""
        pg = pad_contact_geometry(cad[tr.map_class][0], T_hand, pad_centre_h, pad_size)
        terms: list[tuple[float, float]] = []
        for cls_name, p_cls in tr.class_distribution.items():
            p_val = float(p_cls)
            if p_val < 0.02 or cls_name not in cad:
                continue
            pg_c = (
                pg
                if cls_name == tr.map_class
                else pad_contact_geometry(cad[cls_name][0], T_hand, pad_centre_h, pad_size)
            )
            if measured_opening is not None and commanded_opening is not None:
                llr_c, _ = stall_gap_llr(
                    measured_opening,
                    commanded_opening,
                    pg_c["cad_width_m"],
                    pg_c["min_dim_m"],
                    model,
                    extra_width_sigma_m=extra_w_sigma,
                )
            else:
                llr_c = jaw_width_llr(aperture_m, pg_c, model, extra_width_sigma_m=extra_w_sigma)
            terms.append((p_val, float(llr_c)))
        if not terms:
            if measured_opening is not None and commanded_opening is not None:
                llr_s, _ = stall_gap_llr(
                    measured_opening,
                    commanded_opening,
                    pg["cad_width_m"],
                    pg["min_dim_m"],
                    model,
                    extra_width_sigma_m=extra_w_sigma,
                )
                return llr_s, pg
            return jaw_width_llr(aperture_m, pg, model, extra_width_sigma_m=extra_w_sigma), pg
        p_sum = max(sum(p for p, _ in terms), 1e-12)
        vals = [math.log(p / p_sum) + llr for p, llr in terms]
        m_v = max(vals)
        max_abs = float(model.get("jaw_width", {}).get("max_abs_llr", 10.0))
        llr_marg = float(np.clip(m_v + math.log(sum(math.exp(v - m_v) for v in vals)), -max_abs, max_abs))
        return llr_marg, pg

    def update(
        self,
        detections: list[dict],
        *,
        hand_state: dict | None = None,
        modes: dict | None = None,
        held_maps=None,
        wrist_frame=None,
        cad_by_class: dict | None = None,
        held_measurer=None,
        workspace_bounds: dict | None = None,
    ) -> list[dict]:
        """Advance all tracks by one tick under the two-component motion model.

        All poses in `detections`, `hand_state`, and `modes` are in survey world coordinates.
        Returns a list of published track dicts (in survey world coordinates) ready for Scene export.
        """
        model = self.model
        cad = cad_by_class or {}
        is_initial_tick = self._tick == 0
        self._tick += 1

        H_t = pad_centre_w = pad_centre_h = pad_size = aperture_t = measured_opening = commanded_opening = (
            None
        )
        if hand_state is not None:
            H_t = np.asarray(hand_state["H"], dtype=np.float64)
            pad_centre_w = np.asarray(hand_state["pad_centre"], dtype=np.float64)
            pad_centre_h = np.linalg.solve(H_t, np.r_[pad_centre_w, 1.0])[:3]
            pad_size = np.asarray(hand_state["pad_size"], dtype=np.float64)
            aperture_t = float(hand_state["aperture"])
            measured_opening = (
                float(hand_state["measured_opening"])
                if hand_state.get("measured_opening") is not None
                else None
            )
            commanded_opening = (
                float(hand_state["commanded_opening"])
                if hand_state.get("commanded_opening") is not None
                else None
            )
        H_prev = self._prev_H if self._prev_H is not None else H_t

        if workspace_bounds:
            detections = [
                d
                for d in detections
                if self._in_workspace(
                    np.asarray(d["pose"], dtype=np.float64)[:3, 3],
                    workspace_bounds,
                    hand_pos_w=pad_centre_w,
                    n_views=int((d.get("modes") or ())[0].get("n_views", len(d.get("views", ())) or 2))
                    if (d.get("modes") or ())
                    else int(len(d.get("views", ())) or 2),
                    is_initial_tick=is_initial_tick,
                )
            ]

        Q_carry = np.diag([0.0005**2] * 3 + [math.radians(0.5) ** 2] * 3)
        Q_close = np.diag([0.0015**2] * 3 + [math.radians(2.0) ** 2] * 3)
        if (
            self._prev_aperture is not None
            and aperture_t is not None
            and abs(aperture_t - self._prev_aperture) > 0.003
        ):
            da = abs(aperture_t - self._prev_aperture)
            Q_carry = np.diag([max(0.0025, 0.5 * da) ** 2] * 3 + [math.radians(8.0) ** 2] * 3)

        # ---- Phase 1: Two-component prediction for every track ----
        track_ids = list(self.tracks.keys())
        preds: dict[str, dict] = {}
        for tid in track_ids:
            tr = self.tracks[tid]
            verts = cad[tr.map_class][0] if tr.map_class in cad else None
            T_stat = tr.static_pose.copy()
            # Contact-disturbance process noise: when the gripper pads are within physical contact
            # reach of a static track's CAD geometry, a nudge/tip can perturb its pose.
            if H_t is not None and verts is not None and tr.held_prob < 0.5:
                pg_stat = pad_contact_geometry(verts, np.linalg.solve(H_t, T_stat), pad_centre_h, pad_size)
                d_pad = float(pg_stat["min_dist_3d_m"])
                if d_pad < 0.045:
                    w_c = float(np.clip(1.0 - d_pad / 0.045, 0.0, 1.0))
                    Q_contact = np.diag(
                        [(0.025 * w_c) ** 2] * 3 + [(math.radians(35.0) * w_c) ** 2] * 3
                    )
                    tr.static_local_cov = _psd(tr.static_local_cov + Q_contact)
            C_stat = tr.static_total_cov
            pred = {
                "T_stat": T_stat,
                "C_stat": C_stat,
                "C_stat_pos": (
                    self._track_pos_cov_1sigma(C_stat, tr.map_class, held=False)
                    if tr.static_samples > 0
                    else self._cap_pos_cov(_psd(C_stat[:3, :3]), max_std=0.10) + np.eye(3) * (0.004**2)
                ),
                "has_carr": False,
                "T_hand": None,
                "C_hand_local": None,
                "C_hand_sys": None,
                "T_carr": None,
                "C_carr": None,
                "C_carr_pos": None,
                "pad_geom": None,
                "llr_jaw": -10.0,
                "p_prior": 0.0,
                "h_pred": 0.0,
            }
            if H_t is not None and verts is not None:
                if tr.hand_pose is not None and tr.held_prob > 0.02:
                    T_h = tr.hand_pose.copy()
                    C_hl = _psd((tr.hand_local_cov if tr.hand_local_cov is not None else Q_close) + Q_carry)
                    C_hs = (
                        tr.hand_sys_cov.copy()
                        if tr.hand_sys_cov is not None
                        else np.diag([0.001**2] * 3 + [math.radians(1.5) ** 2] * 3)
                    )
                    pred.update(
                        has_carr=True,
                        T_hand=T_h,
                        C_hand_local=C_hl,
                        C_hand_sys=C_hs,
                        pad_geom=pad_contact_geometry(verts, T_h, pad_centre_h, pad_size),
                    )
                else:
                    T_rel_prev, T_rel_curr = np.linalg.solve(H_prev, T_stat), np.linalg.solve(H_t, T_stat)
                    pg_prev, pg_curr = (
                        pad_contact_geometry(verts, T_rel_prev, pad_centre_h, pad_size),
                        pad_contact_geometry(verts, T_rel_curr, pad_centre_h, pad_size),
                    )
                    T_h, pg, R_ref = (
                        (T_rel_prev, pg_prev, H_prev[:3, :3])
                        if pg_prev["min_dist_3d_m"] < pg_curr["min_dist_3d_m"]
                        else (T_rel_curr, pg_curr, H_t[:3, :3])
                    )
                    if pg["min_dist_3d_m"] < 0.055:
                        pred.update(
                            has_carr=True,
                            T_hand=T_h,
                            C_hand_local=_psd(_adjoint_rotate_cov(R_ref.T, C_stat) + Q_close),
                            C_hand_sys=np.diag([0.001**2] * 3 + [math.radians(1.5) ** 2] * 3),
                            pad_geom=pg,
                        )
                if pred["has_carr"]:
                    C_hand_tot = _psd(pred["C_hand_local"] + pred["C_hand_sys"])
                    C_carr = _adjoint_rotate_cov(H_t[:3, :3], C_hand_tot)
                    sigma_rot = math.sqrt(max(float(np.trace(C_hand_tot[3:, 3:])) / 3.0, 0.0))
                    llr_jaw, pg_map = self._jaw_grasp_llr(
                        tr,
                        pred["T_hand"],
                        pad_centre_h,
                        pad_size,
                        aperture_t,
                        min(0.006, 0.5 * float(pred["pad_geom"]["cad_width_m"]) * sigma_rot),
                        cad,
                        model,
                        measured_opening=measured_opening,
                        commanded_opening=commanded_opening,
                    )
                    p_prior = float(
                        np.clip(tr.held_prob * 0.94 + (1.0 - tr.held_prob) * 0.10, 1e-4, 1.0 - 1e-4)
                    )
                    pred.update(
                        T_carr=H_t @ pred["T_hand"],
                        C_carr=C_carr,
                        C_carr_pos=_psd(C_carr[:3, :3]) + np.eye(3) * (0.006**2),
                        pad_geom=pg_map,
                        llr_jaw=llr_jaw,
                        p_prior=p_prior,
                        h_pred=float(expit(logit(p_prior) + llr_jaw)),
                    )

            preds[tid] = pred

        # ---- Phase 2: Unified Bayesian association of ALL camera detections to predicted tracks ----
        clutter_density = float(model["false_alarm"].get("clutter_density_m3", 0.5))
        log_clutter = math.log(max(clutter_density, 1e-4))

        matched_det_for_track: dict[str, int] = {}
        matched_track_for_det: dict[int, str] = {}
        pair_llrs: dict[tuple[int, str], tuple[float, float]] = {}

        if track_ids and detections:
            n_det = len(detections)
            n_tr = len(track_ids)
            cost = np.full((n_det, n_tr + n_det), 1e6, dtype=np.float64)
            for i in range(n_det):
                cost[i, n_tr + i] = 0.0

            det_pos_covs = [self._det_pos_cov_1sigma(d) for d in detections]
            for i, det in enumerate(detections):
                p_det = np.asarray(det["pose"], dtype=np.float64)[:3, 3]
                C_det_pos = det_pos_covs[i]
                for j, tid in enumerate(track_ids):
                    tr = self.tracks[tid]
                    pr = preds[tid]
                    ll_cls = _class_log_likelihood(det["class_distribution"], tr.class_distribution)

                    S_stat = pr["C_stat_pos"] + C_det_pos
                    llr_stat = _log_gaussian_3d(p_det - pr["T_stat"][:3, 3], S_stat) + ll_cls - log_clutter

                    llr_carr = -1e9
                    if pr["has_carr"] and pr["T_carr"] is not None:
                        S_carr = pr["C_carr_pos"] + C_det_pos
                        llr_carr = (
                            _log_gaussian_3d(p_det - pr["T_carr"][:3, 3], S_carr) + ll_cls - log_clutter
                        )

                    pair_llrs[(i, tid)] = (llr_stat, llr_carr)

                    h_p = float(np.clip(pr["h_pred"], 1e-6, 1.0 - 1e-6))
                    if pr["has_carr"]:
                        llr_mix = float(
                            np.logaddexp(math.log(1.0 - h_p) + llr_stat, math.log(h_p) + llr_carr)
                        )
                    else:
                        llr_mix = llr_stat

                    if llr_mix > 0.0:
                        cost[i, j] = -llr_mix

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if c < n_tr and cost[r, c] < 0.0:
                    tid = track_ids[c]
                    matched_det_for_track[tid] = r
                    matched_track_for_det[r] = tid

        # ---- Phase 3: Held-net measurement & Held probability posterior update ----
        wrist_mode = modes.get("wrist") if isinstance(modes, dict) else None
        held_odds: dict[str, float] = {}
        held_evidence: dict[str, dict] = {}
        # Cache held-pose outputs per (track_id, class) within the tick
        net_cache: dict[tuple[str, str], dict | None] = {}

        for tid in track_ids:
            tr = self.tracks[tid]
            pr = preds[tid]
            # Block never-confirmed 1-frame noise tracks from claiming the gripper, while allowing
            # previously confirmed table tracks that were briefly occluded during gripper descent.
            if (
                not pr["has_carr"]
                or H_t is None
                or (not tr.confirmed and tr.existence < 0.30 and tr.held_prob < 0.5)
            ):
                held_odds[tid] = 0.0
                continue

            verts = cad[tr.map_class][0] if tr.map_class in cad else None
            kind = part_kind(tr.map_class)
            net_out = None
            p_vis_wrist = 0.5
            llr_wrist = 0.0

            jaw_plausible = pr["llr_jaw"] > -6.0 and pr["pad_geom"]["min_dist_3d_m"] < 0.045
            if jaw_plausible and verts is not None:
                if held_measurer is not None and kind in ("bolt", "nut"):
                    cache_key = (tid, tr.map_class)
                    if cache_key not in net_cache:
                        net_cache[cache_key] = held_measurer(
                            tr.map_class, kind, pr["T_hand"], pr["C_hand_local"] + pr["C_hand_sys"]
                        )
                    net_out = net_cache[cache_key]

                feats = wrist_presence_features(
                    verts,
                    pr["T_hand"],
                    H_t,
                    wrist_mode,
                    held_maps,
                    pad_centre_h,
                    pad_size,
                    aperture_t,
                    net_out=net_out,
                )
                p_vis_wrist, llr_wrist = wrist_visual_presence_llr(feats, model)
                if (
                    net_out is not None
                    and float(
                        np.linalg.norm(
                            np.asarray(net_out["T_hand_object"], dtype=np.float64)[:3, 3]
                            - pr["T_hand"][:3, 3]
                        )
                    )
                    <= 0.030
                ):
                    p_vis_n, llr_n = wrist_visual_presence_llr(
                        wrist_presence_features(
                            verts,
                            net_out["T_hand_object"],
                            H_t,
                            wrist_mode,
                            held_maps,
                            pad_centre_h,
                            pad_size,
                            aperture_t,
                            net_out=net_out,
                        ),
                        model,
                    )
                    if llr_n > llr_wrist:
                        p_vis_wrist, llr_wrist = p_vis_n, llr_n

            # Co-motion & table-absence evidence from the three cameras
            llr_comotion = 0.0
            det_idx = matched_det_for_track.get(tid)
            sep_m = float(np.linalg.norm(pr["T_carr"][:3, 3] - pr["T_stat"][:3, 3]))
            if det_idx is not None:
                llr_s, llr_c = pair_llrs[(det_idx, tid)]
                llr_comotion = float(np.clip(llr_c - llr_s, -8.0, 8.0))
            elif sep_m > 0.015 and modes and verts is not None:
                p_miss_stat, _ = scene_miss_likelihood(verts, pr["T_stat"], modes, model)
                p_miss_carr, _ = scene_miss_likelihood(verts, pr["T_carr"], modes, model)
                llr_comotion = float(
                    np.clip(math.log(max(p_miss_carr, 1e-4) / max(p_miss_stat, 1e-4)), -6.0, 6.0)
                )

            # Weight by track existence so a faint 1-frame false alarm cannot outbid an established track.
            ex_prior_term = math.log(max(float(tr.existence), 1e-3))
            # Pad spatial proximity penalty (distance from track's CAD to pads in hand frame)
            pad_dist_term = -0.5 * (float(pr["pad_geom"]["min_dist_3d_m"]) / 0.012) ** 2

            total_logit = float(
                logit(pr["p_prior"])
                + pr["llr_jaw"]
                + llr_comotion
                + llr_wrist
                + ex_prior_term
                + pad_dist_term
            )
            held_odds[tid] = float(math.exp(np.clip(total_logit, -20.0, 20.0)))
            held_evidence[tid] = {
                "net_out": net_out,
                "p_vis_wrist": p_vis_wrist,
                "llr_wrist": llr_wrist,
                "llr_comotion": llr_comotion,
                "llr_jaw": pr["llr_jaw"],
            }

        # Mutual exclusion over the gripper: empty hand OR at most one carried track!
        odds_sum = sum(held_odds.values())
        empty_hand_prob = float(1.0 / (1.0 + odds_sum))
        new_held_prob = {tid: float(held_odds.get(tid, 0.0) * empty_hand_prob) for tid in track_ids}

        # Active opaque carried spheres (for projective ray-occlusion of single-view detections).
        carried_spheres: list[tuple[np.ndarray, float]] = []
        if H_t is not None:
            for tid in track_ids:
                if (
                    new_held_prob.get(tid, 0.0) >= 0.5
                    and preds[tid]["has_carr"]
                    and preds[tid]["T_carr"] is not None
                ):
                    tr_c = self.tracks[tid]
                    v_c = cad[tr_c.map_class][0] if tr_c.map_class in cad else None
                    r_c = (
                        float(np.max(np.linalg.norm(v_c, axis=1)))
                        if (v_c is not None and len(v_c))
                        else 0.030
                    )
                    carried_spheres.append((preds[tid]["T_carr"][:3, 3].copy(), r_c))

        # ---- Phase 4: Update Track State, Pose, Class Posterior, and Existence ----
        p_fa_local = float(model["false_alarm"].get("p_fa_local", 0.01))
        fa_high = float(model["false_alarm"].get("fa_high_per_tick", 0.19))
        # Calibrated birth prior for newly appearing tracks after initial discovery:
        # a single-frame unmatched detection starts tentative until confirmed on a second tick.
        birth_prior_later = float(np.clip(0.03 / max(0.03 + fa_high, 1e-3), 0.08, 0.20))

        for tid in track_ids:
            tr = self.tracks[tid]
            pr = preds[tid]
            prev_held = tr.held_prob
            h_now = new_held_prob[tid]
            tr.held_prob = h_now
            det_idx = matched_det_for_track.get(tid)
            tr.matched_this_tick = det_idx is not None
            verts = cad[tr.map_class][0] if tr.map_class in cad else None
            kind = part_kind(tr.map_class)

            if h_now >= 0.5 and pr["has_carr"] and H_t is not None:
                # ---- Carried track update (in gripper flange frame H_t) ----
                T_h = pr["T_hand"].copy()
                C_hl = pr["C_hand_local"].copy()
                C_hs = pr["C_hand_sys"].copy()
                measured = False
                label = "fk_predicted"
                hev = held_evidence.get(tid, {})
                net_out = hev.get("net_out")
                p_vis_wrist = float(hev.get("p_vis_wrist", 0.5))
                has_valid_net = net_out is not None and p_vis_wrist >= 0.35

                # 1. Fuse matched multi-view camera detection if it belongs to the carried component.
                # When held_net provides calibrated 6-DoF in-hand orientation, fuse camera position
                # only (so gripper-occluded side-view bolt/nut tilt does not corrupt wrist orientation).
                if det_idx is not None:
                    det = detections[det_idx]
                    llr_s, llr_c = pair_llrs[(det_idx, tid)]
                    if llr_c >= llr_s - 1.5:
                        T_det_h = np.linalg.solve(H_t, np.asarray(det["pose"], dtype=np.float64))
                        C_det_tot, _, _ = self._extract_det_covariances(det)
                        C_det_h = _adjoint_rotate_cov(H_t[:3, :3].T, C_det_tot)
                        T_h, C_hl, fused = _fuse_se3_quotient(
                            T_h, C_hl, T_det_h, C_det_h, kind, position_only=has_valid_net
                        )
                        if fused:
                            measured = True
                            label = "camera_carried"
                        tr.last_source_id = det.get("source_id", tr.last_source_id)

                # 2. Fuse held-net wrist measurement under unified jaw-likelihood gating and SE(3) quotient Kalman update
                if has_valid_net:
                    T_net_h = np.asarray(net_out["T_hand_object"], dtype=np.float64).copy()
                    cov_net = net_out.get("covariance")
                    if cov_net is not None and np.asarray(cov_net).shape == (6, 6):
                        perm = [3, 4, 5, 0, 1, 2]
                        C_net_full = np.asarray(cov_net, dtype=np.float64)[np.ix_(perm, perm)].copy()
                    else:
                        sigma_net = np.asarray(net_out["sigma"], dtype=np.float64)
                        C_net_full = np.diag(np.r_[(sigma_net[3:] / 1.96) ** 2, (sigma_net[:3] / 1.96) ** 2])
                    from_prior_net = bool(net_out.get("from_prior", False))
                    if from_prior_net:
                        C_net_sys, C_net_meas = None, _psd(C_net_full)
                    else:
                        C_net_sys, C_net_meas = 0.15 * C_net_full, _psd(0.85 * C_net_full)
                    if kind == "bolt" and float(np.dot(T_net_h[:3, 0], T_h[:3, 0])) < 0.0:
                        T_net_h[:3, :3] = T_net_h[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
                    pos_only = False
                    if verts is not None and aperture_t is not None:
                        llr_w_pr, _ = self._jaw_grasp_llr(
                            tr,
                            T_h,
                            pad_centre_h,
                            pad_size,
                            aperture_t,
                            0.003,
                            cad,
                            model,
                            measured_opening=measured_opening,
                            commanded_opening=commanded_opening,
                        )
                        llr_w_net, _ = self._jaw_grasp_llr(
                            tr,
                            T_net_h,
                            pad_centre_h,
                            pad_size,
                            aperture_t,
                            0.003,
                            cad,
                            model,
                            measured_opening=measured_opening,
                            commanded_opening=commanded_opening,
                        )
                        pos_only = llr_w_net < -3.0 and llr_w_pr > llr_w_net + 2.0
                    chi2_99 = 11.34 if pos_only else 16.81
                    T_h_new, C_hl_new, fused = _fuse_se3_quotient(
                        T_h, C_hl, T_net_h, C_net_meas, kind, position_only=pos_only, max_mahalanobis2=chi2_99
                    )
                    if fused:
                        T_h, C_hl = T_h_new, C_hl_new
                        if C_net_sys is not None:
                            C_hs = np.maximum(C_hs, C_net_sys) if pos_only else C_net_sys
                        measured, label = True, "held_net"

                # One-time mechanical parallel-jaw contact constraint at grasp closure for flat-faced nuts:
                # rigid parallel pads along gripperframe Local Y align X/Z rotation to the pad plane (~2 deg)
                # and center Y translation (~1.5 mm) while leaving in-plane X/Z translation and Y rotation free.
                if prev_held < 0.5 and kind == "nut":
                    I_pad = np.diag(
                        [
                            0.0,
                            1.0 / (0.0015**2),
                            0.0,
                            1.0 / (math.radians(2.0) ** 2),
                            0.0,
                            1.0 / (math.radians(2.0) ** 2),
                        ]
                    )
                    I_hl = np.linalg.pinv(_psd(C_hl))
                    C_hl = _psd(np.linalg.pinv(I_hl + I_pad))

                tr.hand_pose = T_h
                tr.hand_local_cov = _psd(C_hl)
                tr.hand_sys_cov = _psd(C_hs)
                tr.hand_measured = measured
                tr.hand_label = label
                tr.was_carried = True
                tr.unmatched_ticks = 0 if measured else tr.unmatched_ticks + 1

                # Once lifted away from the old support spot, keep static_pose synced to the current
                # carried pose so release starts at the drop site rather than teleporting back to pick!
                T_carr_now = H_t @ T_h
                if h_now >= 0.75 and float(np.linalg.norm(T_carr_now[:3, 3] - tr.static_pose[:3, 3])) > 0.025:
                    tr.static_pose = T_carr_now.copy()
                    tr.static_local_cov = np.diag([0.020**2] * 3 + [math.radians(20.0) ** 2] * 3)
                    tr.static_shared_cov = np.zeros((6, 6), dtype=np.float64)
                    tr.static_samples = 0
                    tr.static_modes = []

                obs_ex = float(detections[det_idx]["existence"]) if det_idx is not None else 0.0
                if measured:
                    ev_ex = float(np.clip(max(obs_ex, p_vis_wrist), 1e-4, 1.0 - 1e-4))
                    tr.existence_logit = float(
                        np.clip(0.65 * tr.existence_logit + 0.35 * logit(ev_ex), -12.0, 12.0)
                    )
                else:
                    tr.existence_logit = float(
                        np.clip(tr.existence_logit + 0.3 * float(hev.get("llr_wrist", 0.0)), -12.0, 12.0)
                    )
                tr.existence = float(expit(tr.existence_logit))
                if tr.existence >= 0.45:
                    tr.confirmed = True

            else:
                # ---- Static track update ----
                just_released = prev_held >= 0.5 and tr.hand_pose is not None and H_t is not None
                if just_released:
                    T_rel = H_t @ tr.hand_pose
                    C_hand_tot = _psd(
                        (tr.hand_local_cov if tr.hand_local_cov is not None else np.diag([0.015**2] * 3 + [math.radians(15.0) ** 2] * 3))
                        + (tr.hand_sys_cov if tr.hand_sys_cov is not None else np.zeros((6, 6), dtype=np.float64))
                    )
                    C_rel = _adjoint_rotate_cov(H_t[:3, :3], C_hand_tot)
                    h_above = 0.0
                    n_p = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    if (
                        workspace_bounds is not None
                        and workspace_bounds.get("plane_normal") is not None
                        and workspace_bounds.get("plane_offset") is not None
                    ):
                        n_p = np.asarray(workspace_bounds["plane_normal"], dtype=np.float64)
                        n_p = n_p / max(float(np.linalg.norm(n_p)), 1e-9)
                        h_above = float(np.dot(n_p, T_rel[:3, 3]) + float(workspace_bounds["plane_offset"]))
                        if h_above < 0.0:
                            T_rel[:3, 3] = T_rel[:3, 3] - h_above * n_p
                            h_above = 0.0
                    # Keep the measured release pose as mean (never teleport through a tray/pocket floor)
                    # and inflate covariance anisotropically along the support normal + orientation to cover
                    # physical settling (standing, tipping, or dropping onto tray/pocket/table).
                    xy_settle = max(0.025, 0.25 * min(h_above, 0.15))
                    z_settle = max(0.030, 0.55 * min(h_above, 0.15))
                    Q_pos_rel = (xy_settle**2) * (np.eye(3) - np.outer(n_p, n_p)) + (z_settle**2) * np.outer(n_p, n_p)
                    Q_rel = np.zeros((6, 6), dtype=np.float64)
                    Q_rel[:3, :3] = Q_pos_rel
                    Q_rel[3:, 3:] = np.eye(3, dtype=np.float64) * (math.radians(45.0) ** 2)
                    tr.static_pose = T_rel
                    tr.static_local_cov = _psd(C_rel + Q_rel)
                    tr.static_shared_cov = np.zeros((6, 6), dtype=np.float64)
                    tr.static_samples = 0
                    tr.static_modes = []
                if h_now < 0.05:
                    tr.hand_pose = tr.hand_local_cov = tr.hand_sys_cov = None
                    tr.hand_measured = False

                if (
                    det_idx is not None
                    and not tr.confirmed
                    and self._ray_occluded_by_carried(detections[det_idx], modes, carried_spheres)
                ):
                    matched_track_for_det.pop(det_idx, None)
                    matched_det_for_track.pop(tid, None)
                    det_idx = None
                    tr.matched_this_tick = False
                if det_idx is not None:
                    det = detections[det_idx]
                    tr.unmatched_ticks = 0
                    obs_ex = float(np.clip(det["existence"], 1e-5, 1.0 - 1e-5))
                    # Weight class updates by observation existence and cumulative evidence so a
                    # single gripper-occluded frame cannot rename an established table object.
                    self._update_class_posterior(tr, det["class_distribution"], obs_weight=obs_ex)
                    tr.last_source_id = det.get("source_id", tr.last_source_id)

                    # Existence log-odds update (confirmed match boosts tentative tracks smoothly;
                    # a shadowed low-existence match cannot penalize a confirmed track harder than
                    # the calibrated 3D solver miss floor eps_3d).
                    det_stats = model["detection"].get("stats") or {}
                    eps_3d = float(
                        np.clip(1.0 - float(det_stats.get("table_3d_det_rate", 0.866)), 0.05, 0.25)
                    )
                    obs_ex_eff = max(obs_ex, eps_3d) if tr.confirmed else obs_ex
                    if tr.existence < 0.35 and obs_ex >= 0.5:
                        tr.existence_logit = float(
                            np.clip(tr.existence_logit + 0.8 * logit(obs_ex), -12.0, 12.0)
                        )
                    else:
                        tr.existence_logit = float(
                            np.clip(0.65 * tr.existence_logit + 0.35 * logit(obs_ex_eff), -12.0, 12.0)
                        )
                    tr.existence = float(expit(tr.existence_logit))
                    if tr.existence >= 0.45:
                        tr.confirmed = True

                    z_pose = np.asarray(det["pose"], dtype=np.float64)
                    _, meas_local, meas_shared = self._extract_det_covariances(det)
                    det_modes = det.get("modes") or ()
                    n_views_det = (
                        int(det_modes[0].get("n_views", len(det.get("views", ())) or 2))
                        if det_modes
                        else int(len(det.get("views", ())) or 2)
                    )
                    # Stationary camera views carry correlated systematic ray/contour bias that does
                    # not average away across repeated static frames. Keep an honest view-systematic
                    # floor (larger for single-view detections whose depth comes from the table prior).
                    sys_frac = 0.55 if n_views_det == 1 else 0.15
                    eff_shared = _psd(meas_shared + sys_frac * meas_local, floor=0.0)
                    eff_local = _psd((1.0 - sys_frac) * meas_local)
                    kind_now = part_kind(tr.map_class)
                    if tr.static_samples == 0:
                        tr.static_pose = z_pose.copy()
                        tr.static_local_cov = eff_local.copy()
                        tr.static_shared_cov = eff_shared.copy()
                        tr.static_samples = 1
                    else:
                        post_T, post_local, fused = _fuse_se3_quotient(
                            tr.static_pose,
                            tr.static_local_cov,
                            z_pose,
                            eff_local,
                            kind_now,
                            max_mahalanobis2=30.0,
                        )
                        if fused:
                            tr.static_pose = post_T
                            tr.static_local_cov = post_local
                            tr.static_shared_cov = eff_shared.copy()
                            tr.static_samples += 1
                        else:
                            post_T_p, post_loc_p, pos_fused = _fuse_se3_quotient(
                                tr.static_pose,
                                tr.static_local_cov,
                                z_pose,
                                eff_local,
                                kind_now,
                                position_only=True,
                                max_mahalanobis2=30.0,
                            )
                            if pos_fused:
                                d_rot = quotient_error(tr.static_pose, z_pose, kind_now)[3:]
                                tr.static_pose = post_T_p
                                tr.static_local_cov = _psd(post_loc_p)
                                tr.static_local_cov[3:, 3:] = _psd(
                                    tr.static_local_cov[3:, 3:]
                                    + 0.5 * np.outer(d_rot, d_rot)
                                    + np.eye(3, dtype=np.float64) * (math.radians(10.0) ** 2)
                                )
                                tr.static_shared_cov = eff_shared.copy()
                            elif tr.static_samples < 2:
                                tr.static_pose = z_pose.copy()
                                tr.static_local_cov = eff_local.copy()
                                tr.static_shared_cov = eff_shared.copy()
                                tr.static_samples = 1
                    tr.static_modes = [dict(m) for m in (det.get("modes") or ())]
                else:
                    # ---- Unmatched static track: REAL CAD-rendered miss likelihood! ----
                    tr.unmatched_ticks += 1
                    if modes and verts is not None:
                        excl = (
                            ("left", "right")
                            if self._in_fixture_pocket(tr.static_pose[:3, 3], workspace_bounds)
                            else ()
                        )
                        p_miss, _vis = scene_miss_likelihood(
                            verts, tr.static_pose, modes, model, exclude_views=excl, held_maps=held_maps
                        )
                    else:
                        p_miss = 0.35
                    miss_llr = math.log(max(p_miss, 1e-6) / max(1.0 - p_fa_local, 1e-6))
                    tr.existence_logit = float(np.clip(tr.existence_logit + miss_llr, -15.0, 12.0))
                    tr.existence = float(expit(tr.existence_logit))

        # ---- Spawn new tracks ONLY from unmatched camera detections (NEVER from held_net!) ----
        for i, det in enumerate(detections):
            if i in matched_track_for_det:
                continue
            if self._ray_occluded_by_carried(det, modes, carried_spheres):
                continue
            p_det = np.asarray(det["pose"], dtype=np.float64)[:3, 3]
            if not self._in_workspace(p_det, workspace_bounds):
                continue
            obs_ex = float(np.clip(det["existence"], 1e-5, 1.0 - 1e-5))
            if obs_ex < 0.01:
                continue
            if is_initial_tick:
                init_logit = float(logit(obs_ex))
            else:
                # Calibrated birth prior after initial discovery: a single-frame unmatched glitch
                # starts tentative (< 0.30) and dies next tick if not re-observed.
                init_logit = float(logit(birth_prior_later) + 0.35 * logit(obs_ex))
                init_logit = min(init_logit, logit(0.25))
            init_ex = float(expit(np.clip(init_logit, -12.0, 12.0)))
            if init_ex < 0.02:
                continue
            tid = self._new_id()
            _, meas_local, meas_shared = self._extract_det_covariances(det)
            det_modes = det.get("modes") or ()
            n_views_det = (
                int(det_modes[0].get("n_views", len(det.get("views", ())) or 2))
                if det_modes
                else int(len(det.get("views", ())) or 2)
            )
            sys_frac = 0.55 if n_views_det == 1 else 0.15
            eff_shared = _psd(meas_shared + sys_frac * meas_local, floor=0.0)
            eff_local = _psd((1.0 - sys_frac) * meas_local)
            dist = {k: max(float(v), 0.0) for k, v in det["class_distribution"].items()}
            s_dist = sum(dist.values())
            if s_dist > 0.0:
                dist = {k: v / s_dist for k, v in dist.items()}
            map_cls = max(dist, key=lambda k: dist[k]) if dist else det["map_class"]
            self.tracks[tid] = Track(
                id=tid,
                class_distribution=dist,
                map_class=map_cls,
                existence=init_ex,
                existence_logit=init_logit,
                held_prob=0.0,
                static_pose=np.asarray(det["pose"], dtype=np.float64).copy(),
                static_local_cov=eff_local.copy(),
                static_shared_cov=eff_shared.copy(),
                static_modes=[dict(m) for m in (det.get("modes") or ())],
                static_samples=1,
                class_obs_count=float(obs_ex),
                last_source_id=det.get("source_id"),
                matched_this_tick=True,
                unmatched_ticks=0,
                confirmed=bool(init_ex >= 0.45),
            )

        # ---- Prune dead tracks (strictly existence-driven!) ----
        dead = [
            tid
            for tid, tr in self.tracks.items()
            if (tr.existence < 0.02 and tr.held_prob < 0.05) or tr.unmatched_ticks > 60
        ]
        for tid in dead:
            del self.tracks[tid]

        if H_t is not None:
            self._prev_H = H_t.copy()
            self._prev_aperture = float(aperture_t)

        # ---- Phase 5: Export unified tracks (dominant mixture component sets published pose) ----
        published = []
        for tid, tr in self.tracks.items():
            modes_out = []
            h_w = float(np.clip(tr.held_prob, 0.0, 1.0))
            s_w = 1.0 - h_w

            if h_w >= 0.01 and tr.hand_pose is not None and H_t is not None:
                T_carr_w = H_t @ tr.hand_pose
                C_carr_w = _adjoint_rotate_cov(H_t[:3, :3], tr.hand_total_cov)
                modes_out.append(
                    {
                        "support": "hand",
                        "weight": h_w,
                        "pose": T_carr_w.copy(),
                        "covariance": C_carr_w.copy(),
                        "local_covariance": _adjoint_rotate_cov(H_t[:3, :3], tr.hand_local_cov).copy()
                        if tr.hand_local_cov is not None
                        else C_carr_w.copy(),
                        "shared_covariance": np.zeros((6, 6), dtype=np.float64),
                        "label": tr.hand_label,
                        "tracked_prediction": not bool(tr.hand_measured),
                        "source_id": tr.last_source_id or tid,
                        "source_existence": float(tr.existence),
                        "source_held_probability": h_w,
                    }
                )

            if s_w >= 0.01:
                total_stat_cov = tr.static_total_cov
                base_meta = {
                    "support": "table",
                    "tracked_prediction": not bool(tr.matched_this_tick),
                    "source_id": tr.last_source_id or tid,
                    "source_existence": float(tr.existence),
                    "source_held_probability": h_w,
                }
                src_modes = tr.static_modes or [{"weight": 1.0, "label": "static"}]
                raw_w = [max(float(m.get("weight", 0.0)), 0.0) for m in src_modes]
                sum_rw = sum(raw_w)
                for idx_m, raw_m in enumerate(src_modes):
                    m = {
                        **raw_m,
                        **base_meta,
                        "weight": float(
                            s_w * ((raw_w[idx_m] / sum_rw) if sum_rw > 0.0 else (1.0 / len(src_modes)))
                        ),
                    }
                    if idx_m == 0:
                        m.update(
                            pose=tr.static_pose.copy(),
                            covariance=total_stat_cov.copy(),
                            local_covariance=tr.static_local_cov.copy(),
                            shared_covariance=tr.static_shared_cov.copy(),
                            fusion_samples=int(tr.static_samples),
                        )
                    modes_out.append(m)

            modes_out.sort(key=lambda m: -float(m.get("weight", 0.0)))
            top = modes_out[0]
            published.append(
                {
                    "id": tid,
                    "source_id": tr.last_source_id or tid,
                    "map_class": tr.map_class,
                    "class_distribution": dict(tr.class_distribution),
                    "pose": np.asarray(top["pose"], dtype=np.float64).copy(),
                    "pose_covariance": np.asarray(top["covariance"], dtype=np.float64).copy(),
                    "existence": float(tr.existence),
                    "held_probability": h_w,
                    "modes": modes_out,
                }
            )
        return published

    @staticmethod
    def _update_class_posterior(tr: Track, observed: dict[str, float], *, obs_weight: float = 1.0) -> None:
        """Cumulative tempered Bayesian log-pooling with bounded memory."""
        prev = tr.class_distribution
        keys = set(prev) | set(observed)
        if not keys:
            return
        w_new = float(np.clip(obs_weight, 0.05, 1.0))
        n_eff = min(float(tr.class_obs_count), 10.0)
        alpha = w_new / max(n_eff + w_new, 1e-6)
        alpha = float(np.clip(alpha, 0.06, 0.35))
        log_p = {
            k: (1.0 - alpha) * math.log(max(float(prev.get(k, 0.0)), 1e-6))
            + alpha * math.log(max(float(observed.get(k, 0.0)), 1e-6))
            for k in keys
        }
        m_log = max(log_p.values())
        ev = {k: math.exp(v - m_log) for k, v in log_p.items()}
        total = sum(ev.values())
        if total > 0.0:
            tr.class_distribution = {k: v / total for k, v in ev.items()}
            tr.map_class = max(tr.class_distribution, key=lambda k: tr.class_distribution[k])
            tr.class_obs_count = min(float(tr.class_obs_count) + w_new, 20.0)
