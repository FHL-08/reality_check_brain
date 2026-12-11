"""Nut manipulation skill primitives (flat pick, pocket seating, on-edge reorientation)."""

from __future__ import annotations

import math

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.collision import (
    BASE_Z,
    FIXTURE_SEATS_LOCAL,
    FIXTURE_TOP_Z,
    GRASP_CONTACT_COMPRESSION_M,
    PAD_RADIUS_M,
    PARTS,
    PINCH_POSE_ALLOWANCE_M,
    ROTATION_RATE_RAD_S,
    MoveResult,
    R_down_with_yaw,
    _require_table_plane,
    chance_swept_fixture_clearance,
    chance_tool_clearance,
    fixture_pose_world,
    g2f_cmd_for_gap,
    gap_for_g2f_cmd,
    mujoco_fixture_robot_penetration,
    nearest_hex_yaw,
    obb_xy_distance,
    pad_centre_local,
    pad_collision_boxes,
    part_hull_points,
    rotation_angle_between,
    rz,
    seat_tool_yaw_for_measured_nut,
    seat_world_pos,
    symmetry_medoid_rotation,
)


class NutSkillsMixin:
    """Mixin providing nut pick, reorientation, and pocket-seating primitives for HybridExecutor."""

    def pick_flat_nut(
        self,
        part: str,
        preferred_yaw: float,
        part_class: str | None = None,
        excluded_yaws: set[int] | None = None,
        allow_on_edge: bool = False,
    ) -> bool:
        poses = self.scene_parts()
        if part not in poses:
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "part unobserved"})
            return False
        obs_mid, T, cov = poses[part]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if "across_flats" not in PARTS.get(mid, {}):
            self.events.append(
                {"part": part, "primitive": "pick_flat_nut", "failure": f"non-nut class {mid}"}
            )
            return False
        self._set_held_class_prior_for_part(part)
        reference = self.capture_visible_table_reference(part)
        if reference is not None:
            T = np.asarray(reference["pose"], dtype=np.float64).copy()
            T[2, 3] -= BASE_Z
            cov = np.asarray(reference["covariance"], dtype=np.float64)
            poses = dict(poses)
            poses[part] = (mid, T, cov)
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_tbl = np.asarray(tplane[0], dtype=np.float64)
        n_tbl /= max(float(np.linalg.norm(n_tbl)), 1e-9)
        is_on_edge = abs(float(np.dot(T[:3, 2], n_tbl))) <= 0.65
        if is_on_edge and not allow_on_edge:
            self._clear_held_class_prior()
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "nut_not_flat"})
            return False
        from scipy.spatial.transform import Rotation

        T = np.asarray(T, dtype=np.float64).copy()
        if is_on_edge and getattr(getattr(self, "sim", None), "provider", None) is not None:
            # Close-range oblique wrist view refines the hole axis of small on-edge nuts before
            # aligning parallel jaws across their flat end faces (side cameras alone can be off by >30 deg).
            self.observe_bolt_axis_with_wrist(part, self._world_pos(T), mid)
            poses_ref = self.scene_parts()
            if part in poses_ref:
                _m_ref, T_ref, _cov_ref = poses_ref[part]
                T = np.asarray(T_ref, dtype=np.float64).copy()
                is_on_edge = abs(float(np.dot(T[:3, 2], n_tbl))) <= 0.65
        if not is_on_edge:
            s_z = 1.0 if float(np.dot(T[:3, 2], n_tbl)) >= 0.0 else -1.0
            R_align, _ = Rotation.align_vectors([n_tbl], [s_z * T[:3, 2]])
            T[:3, :3] = R_align.as_matrix() @ T[:3, :3]
            z_flat = self.table_z_at(T[:2, 3]) + 0.5 * float(spec["thickness"]) - BASE_Z
            if float(T[2, 3]) < z_flat + 0.035:
                T[2, 3] = z_flat
        else:
            z_min = self.table_z_at(T[:2, 3]) + 0.5 * float(spec["thickness"]) - BASE_Z
            if float(T[2, 3]) < z_min:
                T[2, 3] = z_min
        center = self._world_pos(T)
        rel_cov = self.relative_fixture_covariance(part, poses)
        candidates = []
        Tcur = ur_ik.fk_tcp(self.sim.q())
        # Parallel pads must close on opposite hex flats. Fixture-seat alignment chooses only the
        # preferred 60-degree sector; the measured nut yaw chooses the exact flat normal inside it.
        if is_on_edge:
            # Parallel pads must close across the two parallel flat end faces (along the hole axis),
            # not across the hex rim vertices which eject narrow on-edge nuts on closure.
            edge_yaw = math.atan2(float(T[1, 2]), float(T[0, 2]))
            cand_yaws = [edge_yaw, edge_yaw + math.pi]
        else:
            nut_yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
            preferred_yaw = nearest_hex_yaw(preferred_yaw, nut_yaw)
            cand_yaws = [preferred_yaw + k * math.pi / 3.0 for k in range(6)]
        grasp_bottom_z = float(center[2]) + 0.005 - PAD_RADIUS_M
        fixture_top_z = float(fpose[2, 3]) + FIXTURE_TOP_Z if fpose is not None else FIXTURE_TOP_Z
        horizontally_exposed = grasp_bottom_z <= fixture_top_z + PINCH_POSE_ALLOWANCE_M
        excluded = set(excluded_yaws or ())
        cand_log = getattr(self, "grasp_candidate_log", None)
        logged_nut_cands = [] if cand_log is not None else None
        for cand0 in cand_yaws:
            cand = (cand0 + math.pi) % (2 * math.pi) - math.pi
            cand_deg = round(math.degrees(cand))
            if any(abs(((cand_deg - ex_deg + 180) % 360) - 180) <= 5 for ex_deg in excluded):
                if logged_nut_cands is not None:
                    Rtrial_dbg = R_down_with_yaw(cand)
                    logged_nut_cands.append(
                        {
                            "yaw_rad": float(cand),
                            "yaw_deg": float(math.degrees(cand)),
                            "pitch_deg": 0.0,
                            **self._candidate_geom_record(center, Rtrial_dbg),
                            "rejected_by": "excluded_yaw",
                            "margin_m": None,
                            "collision_probability": None,
                            "tray_ok": None,
                            "rank_tuple": None,
                            "chosen": False,
                        }
                    )
                continue
            # Horizontal footprint filtering is needed only when the pad volume reaches fixture
            # height. A nut resting on a pocket lip protrudes high enough that the measured grasp is
            # above the rim; exact swept convex geometry remains the collision authority.
            chance = (
                chance_tool_clearance(center[:2], cand, fx, fyaw, rel_cov)
                if horizontally_exposed
                else {"feasible": True, "probability": 0.0, "clearance": float("inf")}
            )
            if not chance["feasible"]:
                if logged_nut_cands is not None:
                    Rtrial_dbg = R_down_with_yaw(cand)
                    logged_nut_cands.append(
                        {
                            "yaw_rad": float(cand),
                            "yaw_deg": float(math.degrees(cand)),
                            "pitch_deg": 0.0,
                            **self._candidate_geom_record(center, Rtrial_dbg),
                            "rejected_by": "chance_tool_clearance",
                            "margin_m": float(chance["clearance"]),
                            "collision_probability": float(chance["probability"]),
                            "tray_ok": None,
                            "rank_tuple": None,
                            "chosen": False,
                        }
                    )
                continue
            Rtrial = R_down_with_yaw(cand)
            e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(center + np.array([0.0, 0.0, 0.15]), Rtrial))
            rot_cost = float(np.linalg.norm(e[3:]))
            candidates.append((rot_cost, cand, float(chance["clearance"]), float(chance["probability"])))
            if logged_nut_cands is not None:
                logged_nut_cands.append(
                    {
                        "yaw_rad": float(cand),
                        "yaw_deg": float(math.degrees(cand)),
                        "pitch_deg": 0.0,
                        **self._candidate_geom_record(center, Rtrial),
                        "rejected_by": None,
                        "margin_m": (
                            float(chance["clearance"]) if math.isfinite(float(chance["clearance"])) else None
                        ),
                        "collision_probability": float(chance["probability"]),
                        "tray_ok": None,
                        "rank_tuple": [
                            rot_cost,
                            float(cand),
                            (
                                float(chance["clearance"])
                                if math.isfinite(float(chance["clearance"]))
                                else 1e9
                            ),
                            float(chance["probability"]),
                        ],
                        "chosen": False,
                    }
                )
        if not candidates:
            if cand_log is not None:
                cand_log.append(
                    {
                        "t": float(self._sim_time()),
                        "primitive": "pick_flat_nut",
                        "part": part,
                        "part_class": mid,
                        "candidates": logged_nut_cands,
                    }
                )
            self._clear_held_class_prior()
            self.events.append(
                {"part": part, "primitive": "pick_flat_nut", "failure": "no clearance-feasible grasp yaw"}
            )
            return False
        _cost, yaw, clearance, collision_probability = min(candidates)
        if cand_log is not None:
            for item in logged_nut_cands:
                if item["rejected_by"] is None and abs(item["yaw_rad"] - float(yaw)) < 1e-9:
                    item["chosen"] = True
                    break
            cand_log.append(
                {
                    "t": float(self._sim_time()),
                    "primitive": "pick_flat_nut",
                    "part": part,
                    "part_class": mid,
                    "candidates": logged_nut_cands,
                }
            )
        R = R_down_with_yaw(yaw)
        self.grasp_yaw = float(yaw)
        width = float(spec["across_flats"])
        close_width = min(width, float(spec["thickness"])) if allow_on_edge else width
        preopen = g2f_cmd_for_gap(width + 0.024)
        from brain.perception.tracker_model import close_cmd_for_contact_width

        close = close_cmd_for_contact_width(close_width)
        z0 = float(center[2])

        def _cleanup_open():
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.hold_gripper(1.0, 0.8, until=lambda: float(self.sim.gripper()) >= 0.8)

        fixture_cov_hi = poses.get("fixture", (None, None, None))[2]
        high_pt = center + np.array([0.0, 0.0, 0.14])
        hi_move = self.move_pinch_checked(
            high_pt, R, preopen, 0.004, 0.08, 0.28, uncertainty_cov=fixture_cov_hi
        )
        if not hi_move.ok and hasattr(getattr(self, "sim", None), "q"):
            now_p = self.pinch_pos_world()
            now_R = self.current_tool_rotation()
            z_clr = max(float(now_p[2]), float(high_pt[2]), 0.28)
            p_lift_clr = np.array([float(now_p[0]), float(now_p[1]), z_clr], dtype=np.float64)
            up_clr = self.move_pinch_checked(
                p_lift_clr, now_R, preopen, 0.010, 0.12, 0.24, uncertainty_cov=fixture_cov_hi
            )
            if up_clr.ok:
                hi_move = self.move_pinch_checked(
                    high_pt, R, preopen, 0.004, 0.08, 0.28, uncertainty_cov=fixture_cov_hi
                )
        if not hi_move.ok:
            _cleanup_open()
            return False
        if not allow_on_edge and getattr(getattr(self, "sim", None), "provider", None) is not None:
            poses_hi = self.scene_parts()
            if part in poses_hi and abs(float(np.dot(poses_hi[part][1][:3, 2], n_tbl))) <= 0.65:
                _cleanup_open()
                self.events.append(
                    {"part": part, "primitive": "pick_flat_nut", "failure": "nut_on_edge_at_pregrasp"}
                )
                return False
        # Choose the lowest chance-feasible pinch height above the estimated (possibly tilted) table
        # plane starting from the nut's vertical center so thin nuts (e.g. M12) are gripped across
        # their full flat engagement span using physical silicone-pad table compliance.
        pad_comp = GRASP_CONTACT_COMPRESSION_M + 0.004
        preopen_gap = gap_for_g2f_cmd(preopen)
        max_z_off = max(0.003, min(0.010, 0.5 * float(spec["thickness"])))
        z_offsets = sorted({0.0, min(0.003, max_z_off), max_z_off})
        chosen_z_off = 0.0
        for z_off in z_offsets:
            cand_pt = center + np.array([0.0, 0.0, float(z_off)])
            ch_desc = chance_swept_fixture_clearance(
                high_pt,
                R,
                cand_pt,
                R,
                fx,
                fyaw,
                preopen_gap,
                covariance=rel_cov,
                fixture_pose=fpose,
                table_plane=tplane,
                pad_table_compliance_m=pad_comp,
            )
            if ch_desc["feasible"]:
                chosen_z_off = float(z_off)
                break

        T_init_w = self.part_pose_world(T)
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _nut_target(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if is_on_edge:
                ey = math.atan2(float(Tw[1, 2]), float(Tw[0, 2]))
                cands_e = [((ey + k * math.pi + math.pi) % (2.0 * math.pi)) - math.pi for k in range(2)]
                wy = min(cands_e, key=lambda yv: abs(((yv - yaw + math.pi) % (2.0 * math.pi)) - math.pi))
                tz_n = float(self.table_z_at(Tw[:2, 3]))
                z_tgt = tz_n + 0.5 * float(spec["across_flats"])
            else:
                ny = math.atan2(float(Tw[1, 0]), float(Tw[0, 0]))
                wy = nearest_hex_yaw(yaw, ny)
                tz_n = float(self.table_z_at(Tw[:2, 3]))
                z_tgt = tz_n + min(0.008, 0.35 * float(spec["thickness"])) + chosen_z_off
            return np.array([float(Tw[0, 3]), float(Tw[1, 3]), z_tgt], dtype=np.float64), R_down_with_yaw(wy)

        r, servo_info = self.servo_descent_to_grasp(
            part,
            mid,
            T_init_w,
            _nut_target,
            preopen,
            rel_cov=rel_cov,
            pos_tol=PINCH_POSE_ALLOWANCE_M,
            ori_tol=0.05,
            bias_xy=bias_xy,
            pad_table_compliance_m=pad_comp,
        )
        R_close = np.asarray(servo_info.get("R_target", R), dtype=np.float64)
        self.grasp_yaw = float(math.atan2(float(R_close[1, 0]), float(R_close[0, 0])))
        self.events.append(
            {
                "part": part,
                "primitive": "pick_flat_nut",
                "yaw": self.grasp_yaw,
                "clearance": clearance,
                "collision_probability": collision_probability,
                "approach_err": r.pos_err,
                "approach_reason": r.reason,
                "wrist_servo_updates": servo_info.get("updates", 0),
                "wrist_servo_sigma_xy": servo_info.get("sigma_xy"),
                "wrist_servo_paused_ticks": servo_info.get("paused_ticks", 0),
            }
        )
        if not r.ok:
            _cleanup_open()
            return False

        # Anchor part-in-tool transform from the close-range wrist servo estimate (or table ref).
        T_part_close = np.asarray(servo_info.get("T_final_world", T_init_w), dtype=np.float64)
        rel_close = np.linalg.inv(self.tool_pose_world()) @ T_part_close
        self.start_grasp_tracking(part, reference={"pose": T_part_close, "covariance": cov})
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["rel"] = rel_close.copy()
        self.hold_gripper(close, 0.65)
        closed_at = self._sim_time()
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["motion_start_time"] = closed_at
            self.grasp_tracking[part]["close_cmd"] = float(close)
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            self._wait_for_observation_after(closed_at)
            ckpt = self.verify_grasp_checkpoint(part, mid, close_width, close, rel_close)
            if not ckpt["ok"]:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append(
                    {
                        "part": part,
                        "primitive": "pick_flat_nut",
                        "ok": False,
                        "co_motion_verified": False,
                        "failure": "empty_jaws_stall_gap",
                        "grasp_checkpoint": ckpt,
                        "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                    }
                )
                return False
        else:
            ckpt = None

        lifted = T_part_close[:3, 3] + np.array([0.0, 0.0, 0.18], dtype=np.float64)
        lift_move = self.move_pinch_checked(
            lifted, R_close, close, 0.006, 0.08, 0.18, part_class=mid, part_name=part, uncertainty_cov=rel_cov
        )
        if not lift_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append(
                {
                    "part": part,
                    "primitive": "pick_flat_nut",
                    "failure": "lift motion failed",
                    "lift_reason": lift_move.reason,
                    "lift_err": lift_move.pos_err,
                    "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                }
            )
            return False

        if ckpt is not None:
            ok, ckpt_lifted, rel_fin = self._finish_checkpoint_lift(
                part, mid, close_width, close, rel_close, self._sim_time()
            )
            fail_lift = None if ok else "dropped_during_lift"
            if not allow_on_edge and ok and abs(float(rel_fin[2, 2])) <= 0.75:
                self.move_pinch_checked(
                    T_part_close[:3, 3] + np.array([0.0, 0.0, 0.045], dtype=np.float64),
                    R_close,
                    close,
                    0.010,
                    0.12,
                    0.16,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                )
                ok = False
                fail_lift = "tilted_in_jaws_after_flat_pick"
            if ok and abs(float(rel_fin[2, 2])) > 0.92:
                rel_fin = np.asarray(rel_fin, dtype=np.float64).copy()
                rel_fin[:3, :3] = self._snap_flat_hex_rel_rotation(rel_fin[:3, :3])
                if part in self.grasp_tracking:
                    self.grasp_tracking[part]["rel"] = rel_fin.copy()
                if part in getattr(self, "grasp_evidence", {}):
                    self.grasp_evidence[part]["rel"] = rel_fin.copy()
            self.grasp_tracking.get(part, {})["active"] = False
            z1 = float((self.tool_pose_world() @ rel_fin)[2, 3])
            self.events.append(
                {
                    "part": part,
                    "primitive": "pick_flat_nut",
                    "z_before": z0,
                    "z_after": z1,
                    "co_motion_verified": ok,
                    "ok": ok,
                    "grasp_checkpoint": ckpt_lifted,
                    "grasp_rel_translation": rel_fin[:3, 3].tolist(),
                    "failure": fail_lift,
                }
            )
        else:
            lift_end = self._sim_time()
            self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end)
            T2 = self.scene_parts()[part][1]
            tracked_pose = self.tracked_part_pose_world(part)
            z1 = float(tracked_pose[2, 3] if tracked_pose is not None else self._world_pos(T2)[2])
            attached = self.verify_grasp_co_motion(part)
            ok = bool(z1 > z0 + 0.025 and attached)
            self.events.append(
                {
                    "part": part,
                    "primitive": "pick_flat_nut",
                    "z_before": z0,
                    "z_after": z1,
                    "co_motion_verified": attached,
                    "ok": ok,
                }
            )
        if not ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append(
                {
                    "part": part,
                    "primitive": "pick_flat_nut",
                    "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                }
            )
        return ok

    @staticmethod
    def _fuse_held_nut_translation(tr: dict, rel_samples: list[np.ndarray]) -> np.ndarray:
        """Precision-weighted fusion of in-hand nut translation in tool frame.

        Two symmetrical parallel jaws clamping a symmetric regular hex nut mechanically center
        it along the jaw-closing axis (tool X = 0). Along pad-tangent (Y) and approach (Z),
        fuse the unoccluded pre-closure geometric prior with occluded live visual estimates by
        Gaussian precision weighting instead of blindly overwriting with a single noisy frame.
        """
        meas_med = np.median([x[:3, 3] for x in rel_samples], axis=0)
        pre_rel = tr.get("pre_closure_rel")
        if not isinstance(pre_rel, np.ndarray):
            pre_rel = tr.get("rel")
        if not isinstance(pre_rel, np.ndarray):
            out = np.asarray(meas_med, dtype=np.float64).copy()
            out[0] = 0.0
            return out
        prior = np.asarray(pre_rel[:3, 3], dtype=np.float64).copy()
        prior[0] = 0.0
        n_samp = max(1, len(rel_samples))
        w_prior = np.array([1.0 / (0.001**2), 1.0 / (0.003**2), 1.0 / (0.005**2)], dtype=np.float64)
        w_meas = np.full(3, float(n_samp) / (0.012**2), dtype=np.float64)
        return (w_prior * prior + w_meas * meas_med) / (w_prior + w_meas)

    @staticmethod
    def _snap_flat_hex_rel_rotation(rel_R: np.ndarray) -> np.ndarray:
        """Project a flat parallel-jaw hex nut grasp rotation onto the k * 60 deg flat-contact manifold."""
        R_out = np.asarray(rel_R, dtype=np.float64).copy()
        if abs(float(R_out[2, 2])) > 0.92:
            yaw_rel = math.atan2(float(R_out[1, 0]), float(R_out[0, 0]))
            snap_yaw = round(yaw_rel / (math.pi / 3.0)) * (math.pi / 3.0)
            d_yaw = snap_yaw - yaw_rel
            c_y, s_y = math.cos(d_yaw), math.sin(d_yaw)
            Rz_snap = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_out = Rz_snap @ R_out
        return R_out

    def grasp_part_offset_world(self, part: str, R_tool: np.ndarray) -> np.ndarray:
        """Measured held-part centre offset from the pinch point in world coordinates."""
        tr = getattr(self, "grasp_tracking", {}).get(part, {})
        rel = tr.get("rel")
        if rel is None:
            ev = getattr(self, "grasp_evidence", {}).get(part, {})
            rel = ev.get("rel")
        if rel is None:
            return np.zeros(3)
        return np.asarray(R_tool, dtype=np.float64) @ np.asarray(rel, dtype=np.float64)[:3, 3]

    def seat_pinch_target(
        self, part: str, seat_p: np.ndarray, z_above_seat: float, R_tool: np.ndarray, full_3d: bool = False
    ) -> np.ndarray:
        """Pinch target whose measured held-part centre is over the pocket centre.

        For flat-picked nuts (`full_3d=False`) preserves horizontal XY compensation; for tilted
        reoriented grasps (`full_3d=True`) applies exact 3D offset compensation so the nut centre
        reaches `seat_p + [0, 0, z_above_seat]`.
        """
        target = np.asarray(seat_p, dtype=np.float64) + np.array([0.0, 0.0, z_above_seat])
        off = self.grasp_part_offset_world(part, R_tool)
        if full_3d:
            target -= off
        else:
            target[:2] -= off[:2]
        return target

    @staticmethod
    def _nut_seating_rotations_from_rel(
        rel_R: np.ndarray, fyaw: float, table_plane: tuple[np.ndarray, float]
    ) -> list[tuple[float, np.ndarray]]:
        """12 D6-equivalent tool rotations aligning a held nut's hole axis vertically and hex flats with the pocket."""
        n_hat, _ = _require_table_plane(table_plane)
        out: list[tuple[float, np.ndarray]] = []
        rel_RT = np.asarray(rel_R, dtype=np.float64).T
        for sign_z in (-1.0, 1.0):
            nz = sign_z * n_hat
            for k in range(6):
                yaw_f = float(fyaw) + math.pi / 2.0 + k * math.pi / 3.0
                nx0 = np.array([math.cos(yaw_f), math.sin(yaw_f), 0.0], dtype=np.float64)
                nx = nx0 - float(np.dot(nx0, n_hat)) * n_hat
                nx /= max(float(np.linalg.norm(nx)), 1e-9)
                ny = np.cross(nz, nx)
                ny /= max(float(np.linalg.norm(ny)), 1e-9)
                R_nut_w = np.column_stack([nx, ny, nz])
                R_tool_w = R_nut_w @ rel_RT
                # Tool must approach from above/oblique (never from underneath the pocket) and
                # jaw-opening axis must be roughly horizontal (no pad trapped underneath the nut).
                if float(np.dot(R_tool_w[:, 2], -n_hat)) < -0.02:
                    continue
                if abs(float(np.dot(R_tool_w[:, 0], n_hat))) > 0.42:
                    continue
                yaw_t = math.atan2(float(R_tool_w[1, 0]), float(R_tool_w[0, 0]))
                out.append((yaw_t, R_tool_w))
        return out

    def seat_release_motion(
        self,
        part: str,
        part_class: str,
        seat_p: np.ndarray,
        base_yaw: float,
        fx: np.ndarray,
        fyaw: float,
        gripper: float,
        covariance: np.ndarray | None,
        fixture_pose: np.ndarray | None = None,
        *,
        table_plane: tuple[np.ndarray, float],
        excluded_candidates: set[tuple[float, int]] | None = None,
    ) -> dict | None:
        """Choose hex-equivalent tool pose and release height by the same swept-CAD chance constraint.

        Supports both flat-picked nuts (vertical tool +Z) and reoriented on-edge hex-flat grasps
        (general 3D part-in-tool transform `rel`). Lower release is preferred only when the exact
        posterior chance predicate proves that descent feasible; otherwise the safe higher release
        remains authoritative.
        """
        _require_table_plane(table_plane)
        measured = getattr(self, "grasp_tracking", {}).get(part, {}).get("rel")
        if measured is None:
            measured = getattr(self, "grasp_evidence", {}).get(part, {}).get("rel")
        if measured is None:
            return None
        measured = np.asarray(measured, dtype=np.float64)
        part_rel = (measured[:3, :3].copy(), measured[:3, 3].copy())
        gap = gap_for_g2f_cmd(float(gripper))
        half_thickness = 0.5 * float(PARTS[part_class]["thickness"])
        tilted_grasp = abs(float(measured[2, 2])) <= 0.92
        # Derive release heights from CAD half-thickness and, for tilted/sideways grasps, the
        # vertical extent of the opened jaws so the lower pad can clear the fixture top on release.
        min_z_above = max(0.010, round(half_thickness + (0.004 if tilted_grasp else 0.0), 4))
        z_set = {
            min_z_above,
            max(min_z_above, 0.014),
            max(min_z_above, 0.018),
            max(min_z_above + 0.005, 0.022),
        }
        if tilted_grasp:
            rel_gap_est = float(PARTS[part_class]["across_flats"]) + 0.022
            z_jaw_clear = round(0.5 * rel_gap_est + PAD_RADIUS_M + 0.006, 4)
            z_set.update({max(min_z_above, 0.030), z_jaw_clear, round(z_jaw_clear + 0.010, 4)})
        z_levels = tuple(sorted(z_set))
        excluded = set(excluded_candidates or ())
        candidates = []
        if tilted_grasp:
            from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

            rot_cands = self._nut_seating_rotations_from_rel(measured[:3, :3], fyaw, table_plane)
            has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
            q_ref = self.sim.q() if has_sim else None
            rel_gap = float(PARTS[part_class]["across_flats"]) + 0.022
            rel_cmd = g2f_cmd_for_gap(rel_gap)
            for z_above in z_levels:
                for yaw, R in rot_cands:
                    yaw_deg = round(math.degrees(yaw))
                    if any(
                        abs(z_above - ez) < 5e-4 and abs(((yaw_deg - ey + 180) % 360) - 180) <= 5
                        for ez, ey in excluded
                    ):
                        continue
                    high = self.seat_pinch_target(part, seat_p, 0.15, R, full_3d=True)
                    descent = self.seat_pinch_target(part, seat_p, z_above, R, full_3d=True)
                    # Check IK-independent descent and jaw-opening chance constraints first
                    # before running the 6-segment joint-path chance checks across IK branches.
                    chance = chance_swept_fixture_clearance(
                        high,
                        R,
                        descent,
                        R,
                        fx,
                        fyaw,
                        gap,
                        part_class,
                        part_rel=part_rel,
                        covariance=covariance,
                        fixture_pose=fixture_pose,
                        table_plane=table_plane,
                    )
                    if not chance["feasible"]:
                        continue
                    ch_open = chance_swept_fixture_clearance(
                        descent,
                        R,
                        descent,
                        R,
                        fx,
                        fyaw,
                        rel_gap,
                        covariance=covariance,
                        fixture_pose=fixture_pose,
                        table_plane=table_plane,
                    )
                    if not ch_open["feasible"]:
                        continue
                    q_hi_best = None
                    q_desc = None
                    if has_sim:
                        sols = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(descent, R)), q_ref
                        )
                        for q_s in sols:
                            if not robot_limits_ok(q_s) or abs(float(q_s[2])) > 2.45:
                                continue
                            if fixture_pose is not None:
                                pen_c, _ = mujoco_fixture_robot_penetration(
                                    q_s, fixture_pose, float(gripper), table_plane=table_plane
                                )
                                pen_o, _ = mujoco_fixture_robot_penetration(
                                    q_s, fixture_pose, rel_cmd, table_plane=table_plane
                                )
                                if pen_c < 0.0 or pen_o < 0.0:
                                    continue
                            sols_h = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(high, R)), q_s
                            )
                            q_h = next(
                                (
                                    qs
                                    for qs in sols_h
                                    if robot_limits_ok(qs)
                                    and abs(float(qs[2])) <= 2.45
                                    and float(np.linalg.norm(qs - q_s)) <= 1.5
                                    and all(
                                        robot_limits_ok(q_ref + s * (qs - q_ref))
                                        for s in (0.25, 0.5, 0.75, 1.0)
                                    )
                                    and (
                                        fixture_pose is None
                                        or mujoco_fixture_robot_penetration(
                                            qs, fixture_pose, float(gripper), table_plane=table_plane
                                        )[0]
                                        == 0.0
                                    )
                                ),
                                None,
                            )
                            if q_h is None:
                                continue
                            # Ensure the joint path from current configuration q_ref to q_h is
                            # chance-feasible and free of arm/fixture/table/self penetrations.
                            if float(np.linalg.norm(q_h - q_ref)) > 0.05:
                                if fixture_pose is not None and any(
                                    mujoco_fixture_robot_penetration(
                                        q_ref + s_wp * (q_h - q_ref),
                                        fixture_pose,
                                        float(gripper),
                                        table_plane=table_plane,
                                        check_self=True,
                                    )[0]
                                    < 0.0
                                    for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
                                ):
                                    continue
                                jp = self._joint_path_chance_clearance(
                                    q_ref,
                                    q_h,
                                    float(gripper),
                                    fx,
                                    fyaw,
                                    part_class=part_class,
                                    part_rel=part_rel,
                                    covariance=covariance,
                                    fixture_pose=fixture_pose,
                                    table_plane=table_plane,
                                    n_segments=6,
                                )
                                if not jp["feasible"]:
                                    continue
                            q_desc = q_s
                            q_hi_best = q_h
                            break
                        if q_desc is None or q_hi_best is None:
                            continue
                    dq_cost = (
                        float(np.linalg.norm(q_hi_best - q_ref))
                        if (has_sim and q_hi_best is not None and q_ref is not None)
                        else self.rotation_error_to(R, high)
                    )
                    candidates.append(
                        {
                            "z_above": z_above,
                            "yaw": yaw,
                            "R": R,
                            "high": high,
                            "descent": descent,
                            "chance": chance,
                            "tilted": True,
                            "release_cmd": rel_cmd,
                            "q_high": q_hi_best,
                            "q_descent": q_desc,
                            "rotation_cost": dq_cost,
                        }
                    )
                if candidates:
                    break
        else:
            for z_above in z_levels:
                for k in range(6):
                    yaw = (base_yaw + k * math.pi / 3.0 + math.pi) % (2.0 * math.pi) - math.pi
                    yaw_deg = round(math.degrees(yaw))
                    if any(
                        abs(z_above - ez) < 5e-4 and abs(((yaw_deg - ey + 180) % 360) - 180) <= 5
                        for ez, ey in excluded
                    ):
                        continue
                    R = R_down_with_yaw(yaw)
                    high = self.seat_pinch_target(part, seat_p, 0.15, R)
                    descent = self.seat_pinch_target(part, seat_p, z_above, R)
                    chance = chance_swept_fixture_clearance(
                        high,
                        R,
                        descent,
                        R,
                        fx,
                        fyaw,
                        gap,
                        part_class,
                        part_rel=part_rel,
                        covariance=covariance,
                        fixture_pose=fixture_pose,
                        table_plane=table_plane,
                    )
                    rotation_cost = self.rotation_error_to(R, high)
                    candidates.append(
                        {
                            "z_above": z_above,
                            "yaw": yaw,
                            "R": R,
                            "high": high,
                            "descent": descent,
                            "chance": chance,
                            "tilted": False,
                            "rotation_cost": rotation_cost,
                        }
                    )
                if any(c["chance"]["feasible"] for c in candidates):
                    break
        for z_above in z_levels:
            feasible = [c for c in candidates if c["z_above"] == z_above and c["chance"]["feasible"]]
            if feasible:
                return min(
                    feasible, key=lambda c: (float(c["chance"]["probability"]), float(c["rotation_cost"]))
                )
        return None

    def observe_held_part(self, part: str, part_class: str | None = None, view_index: int = 0) -> dict:
        """Move a held part to a clear viewing pose to tighten the attachment-frame posterior."""
        poses = self.scene_parts()
        mid = (
            part_class
            if (part_class is not None and part_class in PARTS)
            else (poses[part][0] if part in poses else None)
        )
        close, p_cur, R_cur = float(self.sim.gripper()), self.pinch_pos_world(), self.current_tool_rotation()
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None:
            tr["active"], tr["motion_start_time"] = True, self._sim_time()
        rel_cov = self.relative_fixture_covariance(part, poses)
        cov_before = (
            float(np.trace(rel_cov)) if rel_cov is not None and np.asarray(rel_cov).shape == (6, 6) else None
        )
        z_target, dyaw = (
            (0.28, math.radians(35.0)),
            (0.33, math.radians(-35.0)),
            (0.28, math.radians(70.0)),
            (0.33, math.radians(-70.0)),
        )[int(view_index) % 4]
        p_view = np.array(
            [float(p_cur[0]), float(p_cur[1]), max(float(p_cur[2]), z_target)], dtype=np.float64
        )
        R_view = R_down_with_yaw(
            (math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0])) + dyaw + math.pi) % (2.0 * math.pi) - math.pi
        )
        move = self.move_pinch_checked(
            p_view,
            R_view,
            close,
            0.008,
            0.08,
            0.18,
            1.0,
            part_class=mid,
            part_name=part,
            uncertainty_cov=rel_cov,
        )
        obs_start, samples_added = self._sim_time(), 0
        if tr is not None:
            n_before = len(tr.get("samples", []))
            self.collect_grasp_observations(part, minimum_samples=2, after_time=obs_start, max_exposures=3)
            all_s = [
                x
                for x in tr.get("samples", [])
                if isinstance(x, dict) and "part_pose" in x and "tool_pose" in x
            ]
            samples_added = max(0, len(all_s) - n_before)
            if all_s and isinstance(tr.get("rel"), np.ndarray):
                rels = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in all_s[-6:]]
                tr["rel"][:3, 3] = np.median([x[:3, 3] for x in rels], axis=0)
                rot_s = [x for x in all_s[-6:] if not x.get("ood_held_nut_ori")]
                rels_rot = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in rot_s]
                if (
                    mid is not None
                    and rels_rot
                    and (fused_r := symmetry_medoid_rotation([x[:3, :3] for x in rels_rot], mid)) is not None
                ):
                    tr["rel"][:3, :3] = fused_r
                self.update_grasp_covariance(part)
        else:
            self._wait_for_observation_after(obs_start)
        rel_cov_after = self.relative_fixture_covariance(part, self.scene_parts())
        cov_after = (
            float(np.trace(rel_cov_after))
            if rel_cov_after is not None and np.asarray(rel_cov_after).shape == (6, 6)
            else None
        )
        ev = {
            "part": part,
            "primitive": "observe_held_part",
            "ok": bool(move.ok or samples_added > 0),
            "move_ok": bool(move.ok),
            "samples_added": samples_added,
            "cov_trace_before": cov_before,
            "cov_trace_after": cov_after,
        }
        self.events.append(ev)
        return ev

    def observe_table_part(self, part: str) -> dict:
        """Active observation action when static table-part uncertainty blocks a grasp."""
        poses = self.scene_parts()
        if part not in poses:
            ev = {"part": part, "primitive": "observe_table_part", "ok": False, "failure": "part unobserved"}
            self.events.append(ev)
            return ev
        _mid, T, cov_before_m = poses[part]
        center = self._world_pos(T)
        cov_before = (
            float(np.trace(cov_before_m))
            if cov_before_m is not None and np.asarray(cov_before_m).shape == (6, 6)
            else None
        )
        p_view = np.array(
            [float(center[0]), float(center[1]), max(float(center[2]) + 0.28, 0.30)], dtype=np.float64
        )
        move = self.move_pinch_checked(p_view, self.current_tool_rotation(), 1.0, 0.010, 0.12, 0.22, 1.2)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        fresh = self._wait_for_observation_after(self._sim_time() + 1e-9)
        poses_after = self.scene_parts()
        cov_after = (
            float(np.trace(np.asarray(poses_after[part][2], dtype=np.float64)))
            if part in poses_after and poses_after[part][2] is not None
            else None
        )
        ev = {
            "part": part,
            "primitive": "observe_table_part",
            "ok": bool(fresh),
            "move_ok": bool(move.ok),
            "cov_trace_before": cov_before,
            "cov_trace_after": cov_after,
        }
        self.events.append(ev)
        return ev

    def release_held_for_regrasp(self, part: str, part_class: str | None = None) -> dict:
        """Place a held part back on a clear tabletop region so replanning gets a genuinely new grasp."""
        poses = self.scene_parts()
        fx, _fyaw = self.fixture_state(poses)
        rel_cov = self.relative_fixture_covariance(part, poses)
        mid = (
            part_class
            if (part_class is not None and part_class in PARTS)
            else (poses[part][0] if part in poses else None)
        )
        close, R_cur = float(self.sim.gripper()), self.current_tool_rotation()
        drop_xy = np.array(
            [float(np.clip(fx[0], 0.52, 0.72)), -0.32 if float(fx[1]) >= 0.0 else 0.32], dtype=np.float64
        )
        tbl_z = self.table_z_at(drop_xy)
        high_drop = np.array([drop_xy[0], drop_xy[1], tbl_z + 0.18], dtype=np.float64)
        if self.move_pinch_checked(
            high_drop,
            R_cur,
            close,
            0.010,
            0.12,
            0.22,
            1.2,
            part_class=mid,
            part_name=part,
            uncertainty_cov=rel_cov,
        ).ok:
            self.move_pinch_checked(
                np.array([drop_xy[0], drop_xy[1], tbl_z + 0.055]),
                R_cur,
                close,
                0.010,
                0.12,
                0.14,
                1.0,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
        self.grasp_tracking.get(part, {})["active"] = False
        self._clear_held_class_prior()
        ready = self.open_gripper_for_regrasp(retreat_clear=False)
        self.move_pinch_checked(high_drop, R_cur, 1.0, 0.012, 0.14, 0.22, 1.2)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        self._wait_for_observation_after(self._sim_time())
        ev = {
            "part": part,
            "primitive": "release_held_for_regrasp",
            "ok": bool(ready),
            "drop_xy": drop_xy.tolist(),
        }
        self.events.append(ev)
        return ev

    def seat_nut_pocket(
        self,
        part: str,
        seat: str,
        part_class: str | None = None,
        excluded_candidates: set[tuple[float, int]] | None = None,
    ) -> bool:
        poses = self.scene_parts()
        if part not in poses and self.tracked_part_pose_world(part) is None:
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "part unobserved before seat",
                }
            )
            return False
        obs_mid = poses[part][0] if part in poses else None
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if mid is None or mid not in PARTS:
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "part class unavailable before seat",
                }
            )
            return False
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        fixture_cov_pre = poses.get("fixture", (None, None, None))[2]
        tplane = self.table_plane_world()
        rel_cov = self.relative_fixture_covariance(part, poses, part_class=mid)
        seat_p = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        # Correct the wrist rotation by the measured held-nut hex yaw. Hexagonal symmetry makes every
        # 60-degree rotation equivalent, but it does not make an arbitrary grasp alignment correct.
        preferred = fyaw + math.pi / 2.0
        base = self.grasp_yaw if self.grasp_yaw is not None else preferred
        base = min(
            (preferred + k * math.pi / 3.0 for k in range(-3, 4)),
            key=lambda y: abs((y - base + math.pi) % (2 * math.pi) - math.pi),
        )
        close = self.sim.gripper()
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None:
            tr["active"] = True
            tr["motion_start_time"] = self._sim_time()
        rel_pre = tr.get("rel") if isinstance(tr, dict) else None
        if rel_pre is None:
            rel_pre = getattr(self, "grasp_evidence", {}).get(part, {}).get("rel")
        tilted_pre = (
            rel_pre is not None
            and np.asarray(rel_pre).shape == (4, 4)
            and abs(float(np.asarray(rel_pre)[2, 2])) <= 0.92
        )
        pre_rel_key = None
        pre_q_high = None
        if tilted_pre:
            pre_rel = self.seat_release_motion(
                part,
                mid,
                seat_p,
                preferred,
                fx,
                fyaw,
                close,
                rel_cov,
                fpose,
                table_plane=tplane,
                excluded_candidates=excluded_candidates,
            )
            if pre_rel is None:
                self.events.append(
                    {
                        "part": part,
                        "primitive": "seat_nut_pocket",
                        "seat": seat,
                        "failure": "no chance-feasible seat release motion",
                    }
                )
                return False
            R = np.asarray(pre_rel["R"], dtype=np.float64)
            yaw = float(pre_rel["yaw"])
            high_target = np.asarray(pre_rel["high"], dtype=np.float64)
            pre_rel_key = (round(float(pre_rel["z_above"]), 4), round(math.degrees(yaw)))
            pre_q_high = pre_rel.get("q_high")
        else:
            tracked = self.tracked_part_pose_world(part)
            Tmeasured = tracked if tracked is not None else poses[part][1]
            Rcur_pre = self.current_tool_rotation()
            cur_yaw_pre = math.atan2(float(Rcur_pre[1, 0]), float(Rcur_pre[0, 0]))
            yaw = seat_tool_yaw_for_measured_nut(Tmeasured, fyaw, cur_yaw_pre)
            R = R_down_with_yaw(yaw)
            high_target = self.seat_pinch_target(part, seat_p, 0.15, R)
        # Separate the vertical and horizontal transport segments. A direct diagonal can graze the
        # fixture while still ascending; the chance constraint correctly rejects that nominal razor-
        # thin path. First rise at fixed xy, then cross the fixture only at corridor height.
        now_p = self.pinch_pos_world()
        vertical_target = np.array([now_p[0], now_p[1], max(float(now_p[2]), float(high_target[2]))])
        R_cur_pre = self.current_tool_rotation()
        if tilted_pre:
            vertical = (
                MoveResult(True, 0.0, 0.0, "")
                if float(now_p[2]) >= float(high_target[2]) - 0.025
                else self._move_pinch_or_ik(
                    vertical_target,
                    R_cur_pre,
                    close,
                    fpose,
                    tplane,
                    pos_tol=0.012,
                    ori_tol=0.12,
                    max_lin=0.18,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                )
            )
            if vertical.ok and pre_q_high is not None and hasattr(self.sim, "q"):
                transport = self.move_to_q_checked(
                    pre_q_high,
                    close,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                    pos_tol=0.008,
                    ori_tol=0.08,
                )
            elif vertical.ok:
                transport = self._move_pinch_or_ik(
                    high_target,
                    R,
                    close,
                    fpose,
                    tplane,
                    pos_tol=0.008,
                    ori_tol=0.08,
                    max_lin=0.24,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                    max_elbow=2.45,
                )
            else:
                transport = vertical
        else:
            vertical = self.move_pinch_checked(
                vertical_target,
                R,
                close,
                0.004,
                0.08,
                0.18,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
            transport = (
                self.move_pinch_checked(
                    high_target,
                    R,
                    close,
                    0.004,
                    0.08,
                    0.24,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                )
                if vertical.ok
                else vertical
            )
        if not transport.ok:
            ev_tr = {
                "part": part,
                "primitive": "seat_nut_pocket",
                "seat": seat,
                "failure": "seat transport failed",
                "reason": transport.reason,
                "pos_err": transport.pos_err,
                "ori_err": transport.ori_err,
            }
            if pre_rel_key is not None:
                ev_tr["failed_release_key"] = list(pre_rel_key)
            self.events.append(ev_tr)
            return False
        transport_end = self._sim_time()
        if tr is not None:
            fresh_transport = self.collect_grasp_observations(
                part, minimum_samples=1, after_time=transport_end, max_exposures=1
            )
        else:
            fresh_transport = self._wait_for_observation_after(transport_end)
        if not fresh_transport:
            # A verified closed grasp is rigidly encoder-propagated. Wrist occlusion during transport
            # is absence of refinement evidence, not evidence that the attachment vanished. Keep the
            # verified transform and covariance rather than deadlock or accept a stale table ghost.
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "transport_observation": "occluded_attachment_propagated",
                }
            )
        # Re-measure after the transport rotation. Compliant contact can shift the nut in the jaws;
        # the same feedback law corrects alignment before the contact-critical descent rather than
        # assuming the lift transform remained perfectly rigid.
        if tr is not None and isinstance(tr.get("rel"), np.ndarray):
            transport_samples = [
                x
                for x in tr.get("samples", [])
                if isinstance(x, dict)
                and "part_pose" in x
                and "tool_pose" in x
                and not x.get("ood_held_nut_ori")
                and float(x.get("exposure_time", float("-inf"))) >= transport_end - 1e-9
            ]
            rel_samples = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in transport_samples]
            if rel_samples:
                tr["rel"][:3, 3] = self._fuse_held_nut_translation(tr, rel_samples)
                fused_rotation = symmetry_medoid_rotation([x[:3, :3] for x in rel_samples], mid)
                if fused_rotation is not None:
                    tr["rel"][:3, :3] = self._snap_flat_hex_rel_rotation(fused_rotation)
            self.update_grasp_covariance(part)
        poses_now = self.scene_parts()
        # The fixture is rigidly mounted to the tabletop. Hovering directly above the pocket can
        # occlude fixture corners in side views and inflate instantaneous fixture covariance; keep
        # whichever fixture estimate (pre-transport unobstructed vs current) has lower XY+yaw variance.
        fixture_cov_now = poses_now.get("fixture", (None, None, None))[2]
        fixture_cov_use = fixture_cov_now
        if (
            fixture_cov_pre is not None
            and np.asarray(fixture_cov_pre).shape == (6, 6)
            and np.any(fixture_cov_pre)
        ):
            tr_pre = float(fixture_cov_pre[0, 0] + fixture_cov_pre[1, 1] + 0.01 * fixture_cov_pre[5, 5])
            if (
                fixture_cov_now is None
                or np.asarray(fixture_cov_now).shape != (6, 6)
                or not np.any(fixture_cov_now)
                or float(fixture_cov_now[0, 0] + fixture_cov_now[1, 1] + 0.01 * fixture_cov_now[5, 5])
                > tr_pre
            ):
                fixture_cov_use = fixture_cov_pre
        rel_cov = self.relative_fixture_covariance(
            part, poses_now, part_class=mid, fixture_cov_override=fixture_cov_use
        )
        rel_pose = tr.get("rel") if isinstance(tr, dict) else None
        Tpart_now = (
            (self.tool_pose_world() @ np.asarray(rel_pose, dtype=np.float64))
            if rel_pose is not None
            else None
        )
        if Tpart_now is None:
            Tpart_now = self.tracked_part_pose_world(part)
        if Tpart_now is None and part in poses_now:
            Tpart_now = self.part_pose_world(poses_now[part][1])
        Rcur = self.current_tool_rotation()
        current_yaw = math.atan2(float(Rcur[1, 0]), float(Rcur[0, 0]))
        base_yaw = seat_tool_yaw_for_measured_nut(Tpart_now, fyaw, current_yaw)
        if excluded_candidates:
            release_motion = self.seat_release_motion(
                part,
                mid,
                seat_p,
                base_yaw,
                fx,
                fyaw,
                close,
                rel_cov,
                fpose,
                table_plane=tplane,
                excluded_candidates=excluded_candidates,
            )
        else:
            release_motion = self.seat_release_motion(
                part, mid, seat_p, base_yaw, fx, fyaw, close, rel_cov, fpose, table_plane=tplane
            )
        if release_motion is None:
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "no chance-feasible seat release motion",
                }
            )
            return False
        yaw = float(release_motion["yaw"])
        R = np.asarray(release_motion["R"], dtype=np.float64)
        release_key = (round(float(release_motion["z_above"]), 4), round(math.degrees(yaw)))
        self.events.append(
            {
                "part": part,
                "primitive": "seat_nut_pocket",
                "seat": seat,
                "release_height": float(release_motion["z_above"]),
                "release_yaw": yaw,
                "release_collision_probability": float(release_motion["chance"]["probability"]),
            }
        )
        align_p = np.asarray(release_motion["high"], dtype=np.float64)
        align = (
            self._move_pinch_or_ik(
                align_p,
                R,
                close,
                fpose,
                tplane,
                pos_tol=0.002,
                ori_tol=0.025,
                max_lin=0.12,
                max_ang=0.8,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
            if release_motion.get("tilted")
            else self.move_pinch_checked(
                align_p,
                R,
                close,
                0.002,
                0.025,
                0.12,
                0.8,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
        )
        if not align.ok:
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "seat alignment failed",
                    "reason": align.reason,
                    "failed_release_key": list(release_key),
                    "pos_err": align.pos_err,
                    "ori_err": align.ori_err,
                }
            )
            return False
        descent_target = np.asarray(release_motion["descent"], dtype=np.float64)
        predicted_centre = descent_target + self.grasp_part_offset_world(part, R)
        centre_err = float(np.linalg.norm(predicted_centre[:2] - seat_p[:2]))
        r = self.move_pinch_checked(
            descent_target,
            R,
            close,
            0.0018,
            0.05,
            0.10,
            part_class=mid,
            part_name=part,
            uncertainty_cov=rel_cov,
            fresh_observation=True,
        )
        self.events.append(
            {
                "part": part,
                "primitive": "seat_nut_pocket",
                "seat": seat,
                "approach_err": r.pos_err,
                "reason": r.reason,
                "yaw": yaw,
                "release_height": float(release_motion["z_above"]),
                "failed_release_key": (None if r.ok else list(release_key)),
                "predicted_centre_error": centre_err,
                "predicted_centre": predicted_centre.tolist(),
                "seat_centre": seat_p.tolist(),
                "relative_covariance_diag": (None if rel_cov is None else np.diag(rel_cov).tolist()),
            }
        )
        if not r.ok:
            # Retreat smoothly above the pocket so the next replanned candidate starts unobstructed.
            self.move_pinch_checked(
                np.asarray(release_motion["high"], dtype=np.float64),
                R,
                close,
                0.008,
                0.08,
                0.18,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
            return False
        if release_motion.get("tilted"):
            rel_cmd = float(
                release_motion.get("release_cmd", g2f_cmd_for_gap(float(PARTS[mid]["across_flats"]) + 0.022))
            )
            self.hold_gripper(rel_cmd, 0.55)
            q_ret = release_motion.get("q_high")
            if q_ret is not None and hasattr(self.sim, "q"):
                retreat = self.move_to_q_checked(q_ret, rel_cmd)
                if not retreat.ok:
                    retreat = self.move_pinch_checked(
                        descent_target + np.array([0.0, 0.0, 0.14]), R, rel_cmd, 0.010, 0.10, 0.18
                    )
            else:
                retreat = self.move_pinch_checked(
                    descent_target + np.array([0.0, 0.0, 0.14]), R, rel_cmd, 0.010, 0.10, 0.18
                )
            self.hold_gripper(1.0, 0.35)
        else:
            self.hold_gripper(1.0, 0.75)
            retreat = self.move_pinch_checked(seat_p + np.array([0.0, 0.0, 0.16]), R, 1.0, 0.008, 0.10, 0.18)
        if part in getattr(self, "grasp_tracking", {}):
            self.grasp_tracking[part]["active"] = False
        if part in getattr(self, "grasp_evidence", {}):
            self.grasp_evidence[part]["verified"] = False
        self._clear_held_class_prior()
        if not retreat.ok or self.sim.done():
            self.events.append(
                {
                    "part": part,
                    "primitive": "seat_nut_pocket",
                    "seat": seat,
                    "failure": "seat retreat failed",
                    "reason": retreat.reason,
                    "pos_err": retreat.pos_err,
                    "ori_err": retreat.ori_err,
                }
            )
            return False

        # Checkpoint 2: Look into the pocket with the wrist camera and fit the CAD fresh.
        # Task success = this direct verification, never release prediction or filter history.
        seated_ok, seat_diag = self.verify_nut_seated_with_wrist(part, mid, seat)
        if (
            not seated_ok
            and seat_diag.get("best_T") is not None
            and seat_diag.get("best_tag") != "empty"
            and float(seat_diag.get("centre_error", 1.0)) <= 0.012
            and not self.sim.done()
        ):
            close_press = g2f_cmd_for_gap(0.0)
            R_press = R_down_with_yaw(yaw)
            p_cur_v = self.pinch_pos_world()
            R_cur_v = self.current_tool_rotation()
            z_clear = max(float(p_cur_v[2]), float(seat_p[2]) + 0.16, 0.28)
            p_up_v = np.array([float(p_cur_v[0]), float(p_cur_v[1]), z_clear], dtype=np.float64)
            p_above_seat = np.array([float(seat_p[0]), float(seat_p[1]), z_clear], dtype=np.float64)
            fixture_cov_p = poses_now.get("fixture", (None, None, None))[2]
            up_res = self._move_pinch_or_ik(
                p_up_v,
                R_cur_v,
                1.0,
                fpose,
                tplane,
                pos_tol=0.010,
                ori_tol=0.10,
                max_lin=0.20,
                uncertainty_cov=fixture_cov_p,
            )
            over_res = (
                self._move_pinch_or_ik(
                    p_above_seat,
                    R_press,
                    1.0,
                    fpose,
                    tplane,
                    pos_tol=0.008,
                    ori_tol=0.08,
                    max_lin=0.22,
                    uncertainty_cov=fixture_cov_p,
                )
                if up_res.ok
                else up_res
            )
            if over_res.ok:
                seat_spec_p = FIXTURE_SEATS_LOCAL[seat]
                z_nut_top_local = float(seat_spec_p["floor_z"]) + float(PARTS[mid]["thickness"])
                p_press_hi = (
                    fpose[:3, :3]
                    @ np.array([seat_spec_p["xy"][0], seat_spec_p["xy"][1], z_nut_top_local + 0.05])
                    + fpose[:3, 3]
                )
                p_press_lo = (
                    fpose[:3, :3]
                    @ np.array([seat_spec_p["xy"][0], seat_spec_p["xy"][1], z_nut_top_local + 0.006])
                    + fpose[:3, 3]
                )
                pressed = False
                self.hold_gripper(close_press, 0.45)
                try:
                    if self.move_pinch_checked(
                        p_press_hi, R_press, close_press, 0.006, 0.08, 0.16, uncertainty_cov=rel_cov
                    ).ok:
                        dn_res = self.move_pinch_checked(
                            p_press_lo, R_press, close_press, 0.003, 0.06, 0.06, uncertainty_cov=rel_cov
                        )
                        pressed = bool(dn_res.ok)
                        self.move_pinch_checked(
                            seat_p + np.array([0.0, 0.0, 0.16]), R_press, close_press, 0.008, 0.10, 0.18
                        )
                finally:
                    self.hold_gripper(1.0, 0.35)
                if pressed and not self.sim.done():
                    seated_ok, seat_diag = self.verify_nut_seated_with_wrist(part, mid, seat)
        if seated_ok:
            if not hasattr(self, "verified_seats") or self.verified_seats is None:
                self.verified_seats = {}
            self.verified_seats[(part, seat)] = {k: v for k, v in seat_diag.items() if k != "best_T"}
        self.events.append(
            {
                "part": part,
                "primitive": "seat_nut_pocket",
                "seat": seat,
                "post_release_in_seat": bool(seated_ok),
                "observed_directly": bool(seat_diag.get("observed_directly", False)),
                "failure": (None if seated_ok else seat_diag.get("failure", "not verified seated")),
                **{
                    f"seat_{k}": v
                    for k, v in seat_diag.items()
                    if k not in ("observed_directly", "failure", "best_T")
                },
            }
        )
        return bool(seated_ok)

    @staticmethod
    def _project_on_edge_nut_to_table_manifold(
        R_nut: np.ndarray, n_hat: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Project a perceived on-edge nut rotation onto the gravity-stable tabletop-flat manifold.

        A hex nut resting on its edge on the estimated tabletop plane `(n_hat, d_table)` has its
        bore axis orthogonal to `n_hat` and one of its 3 opposite hex-flat normals parallel to
        `n_hat`. Returns `(R_stable, residual_rad)` where `residual_rad` measures how far the raw
        visual orientation estimate deviates from the physical resting manifold.
        """
        R = np.asarray(R_nut, dtype=np.float64)
        nh = np.asarray(n_hat, dtype=np.float64)
        nh = nh / max(float(np.linalg.norm(nh)), 1e-9)
        a_raw = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-9)
        a_proj = a_raw - float(np.dot(a_raw, nh)) * nh
        na = float(np.linalg.norm(a_proj))
        if na < 1e-4:
            return R.copy(), math.pi / 2.0
        a_proj /= na
        best_dot = -1.0
        best_k = 0
        best_s = 1.0
        for k in range(3):
            ang = k * math.pi / 3.0
            f_w = R @ np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            d = float(np.dot(f_w, nh))
            if abs(d) > best_dot:
                best_dot = abs(d)
                best_k = k
                best_s = 1.0 if d >= 0.0 else -1.0
        u_f = best_s * nh
        v_f = np.cross(a_proj, u_f)
        v_f /= max(float(np.linalg.norm(v_f)), 1e-9)
        ang = best_k * math.pi / 3.0
        c, s = math.cos(ang), math.sin(ang)
        nx = c * u_f - s * v_f
        ny = s * u_f + c * v_f
        R_stable = np.column_stack([nx, ny, a_proj])
        tr_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(R.T @ R_stable)) - 1.0)))
        return R_stable, float(math.acos(tr_val))

    def plan_edge_nut_grasp(
        self,
        part: str,
        seat: str | None = None,
        part_class: str | None = None,
        excluded_keys: set[tuple] | None = None,
    ) -> dict | None:
        """Unified planner over on-edge nut grasp modes and post-grasp strategies.

        Evaluates BOTH opposite-hex-flats grasps (width = across_flats) and end-faces grasps
        (width = thickness), jointly with BOTH post-grasp strategies:
          (a) direct_seat: lift, rotate wrist so nut axis is vertical, seat directly into `seat`;
          (b) place_flat: lift, rotate wrist so nut axis is vertical, place flat on clear tabletop
              for a standard flat seating grasp.

        Every candidate is gated by exact IK reachability, joint limits, zero perceived-scene
        penetration, and the `CHANCE_COLLISION_EPS = 1e-3` swept-CAD chance constraint under the
        perceived pose posterior. Selects the single minimum-expected-cost feasible plan.
        """
        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        poses = self.scene_parts()
        if part not in poses:
            return None
        obs_mid, T_raw, _cov = poses[part]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if mid not in PARTS or PARTS[mid].get("kind") != "nut":
            return None
        if "fixture" not in poses:
            return None
        spec = PARTS[mid]
        af = float(spec["across_flats"])
        th = float(spec["thickness"])
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        n_table, d_table = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        rel_cov = self.relative_fixture_covariance(part, poses)
        T_nut_w = self.part_pose_world(T_raw).copy()
        p_nut = T_nut_w[:3, 3].copy()
        R_nut_raw = T_nut_w[:3, :3].copy()
        R_nut, ori_residual_rad = self._project_on_edge_nut_to_table_manifold(R_nut_raw, n_hat)
        T_nut_w[:3, :3] = R_nut
        a_w = R_nut[:, 2] / max(float(np.linalg.norm(R_nut[:, 2])), 1e-9)
        pts_local = part_hull_points(mid)
        has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
        q_cur = self.sim.q() if has_sim else None
        R_cur = self.current_tool_rotation() if has_sim else R_down_with_yaw(0.0)
        excluded = set(excluded_keys or ())
        seat_p = (
            seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
            if (seat is not None and seat in FIXTURE_SEATS_LOCAL)
            else None
        )

        # Cache lookup keyed by quantized nut pose, seat, and excluded keys so perceive() stays fast.
        cache = getattr(self, "_edge_plan_cache", None)
        if cache is None:
            cache = {}
            self._edge_plan_cache = cache
        cache_key = (
            part,
            mid,
            seat,
            round(float(p_nut[0]), 3),
            round(float(p_nut[1]), 3),
            round(float(p_nut[2]), 3),
            round(float(a_w[0]), 2),
            round(float(a_w[1]), 2),
            round(float(a_w[2]), 2),
            round(float(ori_residual_rad), 2),
            tuple(sorted(excluded)),
        )
        if cache_key in cache:
            return cache[cache_key]

        raw_picks: list[dict] = []

        # --- Family 1: Opposite hex flats (width = across_flats) ---
        pre_hf_cmd = g2f_cmd_for_gap(af + 0.024)
        cls_hf_cmd = g2f_cmd_for_gap(max(0.004, af - GRASP_CONTACT_COMPRESSION_M))
        pre_hf_gap = gap_for_g2f_cmd(pre_hf_cmd)
        cls_hf_gap = gap_for_g2f_cmd(cls_hf_cmd)
        pad_c_hf = pad_centre_local(1.0, cls_hf_gap)
        z_lo_hf, z_hi_hf = float(pad_c_hf[2]) - 0.0325, float(pad_c_hf[2]) + 0.0325
        for k in range(3):
            u_loc = np.array(
                [math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0), 0.0], dtype=np.float64
            )
            u_w = R_nut @ u_loc
            u_w /= max(float(np.linalg.norm(u_w)), 1e-9)
            if abs(float(np.dot(u_w, n_hat))) > 0.85:
                continue  # resting bottom/top flat pair
            v_w = np.cross(a_w, u_w)
            nv = float(np.linalg.norm(v_w))
            if nv < 1e-6:
                continue
            v_w /= nv
            if float(np.dot(v_w, -n_hat)) < 0.0:
                v_w = -v_w
            for sign_x in (-1.0, 1.0):
                x0 = sign_x * u_w
                for alpha_deg in (20.0, 30.0, 10.0, 35.0, 0.0):
                    for sign_a in (1.0,) if alpha_deg == 0.0 else (1.0, -1.0):
                        key = ("hex_flats", k, int(sign_x), round(alpha_deg * sign_a))
                        if key in excluded:
                            continue
                        al = math.radians(alpha_deg)
                        z_t = math.cos(al) * v_w + (sign_a * math.sin(al)) * a_w
                        z_t /= max(float(np.linalg.norm(z_t)), 1e-9)
                        if float(np.dot(z_t, -n_hat)) < 0.45:
                            continue
                        y_t = np.cross(z_t, x0)
                        ny = float(np.linalg.norm(y_t))
                        if ny < 1e-6:
                            continue
                        y_t /= ny
                        x_t = np.cross(y_t, z_t)
                        R_pick = np.column_stack([x_t, y_t, z_t])
                        # Pull back along -z_t only as much as needed so open pads clear the estimated table plane.
                        # Table plane convention is n_hat · p + d_table = 0.
                        min_h = min(
                            float(np.min(b[0]["vertices"] @ n_hat) + d_table)
                            for b in pad_collision_boxes(p_nut, R_pick, pre_hf_gap)
                        )
                        pull_back = max(0.0, (0.005 - min_h) / max(float(np.dot(-z_t, n_hat)), 1e-6))
                        p_pick = p_nut - pull_back * z_t
                        T_pick = np.eye(4)
                        T_pick[:3, :3] = R_pick
                        T_pick[:3, 3] = p_pick
                        rel_pred = np.linalg.inv(T_pick) @ T_nut_w
                        pts_tool = pts_local @ rel_pred[:3, :3].T + rel_pred[:3, 3]
                        flat_pts = pts_tool[np.abs(pts_tool[:, 0]) >= 0.45 * af]
                        if len(flat_pts) < 2:
                            continue
                        ov_z = max(
                            0.0,
                            min(float(flat_pts[:, 2].max()), z_hi_hf)
                            - max(float(flat_pts[:, 2].min()), z_lo_hf),
                        )
                        if ov_z < max(0.0045, 0.13 * af):
                            continue
                        p_pre = p_pick - 0.075 * z_t
                        p_high = p_pre + 0.10 * n_hat
                        rot_pick = rotation_angle_between(R_cur, R_pick)
                        cam_up_pen = 0.0 if float(np.dot(-x_t, n_hat)) >= 0.0 else 0.4
                        raw_picks.append(
                            {
                                "mode": "hex_flats",
                                "key": key,
                                "width": af,
                                "pre_cmd": pre_hf_cmd,
                                "close_cmd": cls_hf_cmd,
                                "pre_gap": pre_hf_gap,
                                "close_gap": cls_hf_gap,
                                "R_pick": R_pick,
                                "p_pick": p_pick,
                                "p_pre": p_pre,
                                "p_high": p_high,
                                "rel_pred": rel_pred,
                                "ov_z": ov_z,
                                "pull_back": pull_back,
                                "rot_pick": rot_pick,
                                "sort_key": (cam_up_pen, -ov_z, rot_pick),
                            }
                        )

        # --- Family 2: End faces (width = thickness) ---
        pre_ef_cmd = g2f_cmd_for_gap(th + 0.024)
        cls_ef_cmd = g2f_cmd_for_gap(max(0.004, th - GRASP_CONTACT_COMPRESSION_M))
        pre_ef_gap = gap_for_g2f_cmd(pre_ef_cmd)
        cls_ef_gap = gap_for_g2f_cmd(cls_ef_cmd)
        a_h = a_w - float(np.dot(a_w, n_hat)) * n_hat
        na_h = float(np.linalg.norm(a_h))
        if na_h > 1e-4:
            a_h /= na_h
            for sign_x in (1.0, -1.0):
                key = ("end_faces", 0, int(sign_x), 0)
                if key in excluded:
                    continue
                x_t = sign_x * a_h
                z_t = -n_hat
                y_t = np.cross(z_t, x_t)
                y_t /= max(float(np.linalg.norm(y_t)), 1e-9)
                x_t = np.cross(y_t, z_t)
                R_pick = np.column_stack([x_t, y_t, z_t])
                p_pick = p_nut + 0.003 * n_hat
                p_pre = p_pick + 0.08 * n_hat
                p_high = p_pick + 0.15 * n_hat
                T_pick = np.eye(4)
                T_pick[:3, :3] = R_pick
                T_pick[:3, 3] = p_pick
                rel_pred = np.linalg.inv(T_pick) @ T_nut_w
                rot_pick = rotation_angle_between(R_cur, R_pick)
                raw_picks.append(
                    {
                        "mode": "end_faces",
                        "key": key,
                        "width": th,
                        "pre_cmd": pre_ef_cmd,
                        "close_cmd": cls_ef_cmd,
                        "pre_gap": pre_ef_gap,
                        "close_gap": cls_ef_gap,
                        "R_pick": R_pick,
                        "p_pick": p_pick,
                        "p_pre": p_pre,
                        "p_high": p_high,
                        "rel_pred": rel_pred,
                        "ov_z": min(af, 0.0325),
                        "pull_back": 0.0,
                        "rot_pick": rot_pick,
                        "sort_key": (0.0, -min(af, 0.0325), rot_pick),
                    }
                )

        # Filter pick candidates: IK + limits + MuJoCo penetration + exact chance-constrained swept clearance.
        hf_raw = sorted([c for c in raw_picks if c["mode"] == "hex_flats"], key=lambda c: c["sort_key"])
        ef_raw = sorted([c for c in raw_picks if c["mode"] == "end_faces"], key=lambda c: c["sort_key"])
        feasible_picks: list[dict] = []
        cand_log = getattr(self, "grasp_candidate_log", None)
        edge_log_entries: list[dict] | None = [] if cand_log is not None else None

        def _record_edge(
            cand: dict, rejected_by: str | None, margin_m: float | None, prob: float | None = None
        ) -> None:
            if edge_log_entries is None:
                return
            R_p = cand["R_pick"]
            yaw_r = float(math.atan2(float(R_p[1, 0]), float(R_p[0, 0])))
            pitch_d = float(math.degrees(math.acos(max(-1.0, min(1.0, float(-R_p[2, 2]))))))
            edge_log_entries.append(
                {
                    "mode": cand["mode"],
                    "key": list(cand["key"]),
                    "yaw_rad": yaw_r,
                    "yaw_deg": float(math.degrees(yaw_r)),
                    "pitch_deg": pitch_d,
                    **self._candidate_geom_record(cand["p_pick"], R_p),
                    "rejected_by": rejected_by,
                    "margin_m": (None if margin_m is None else float(margin_m)),
                    "collision_probability": (None if prob is None else float(prob)),
                    "tray_ok": None,
                    "rank_tuple": [float(v) for v in cand["sort_key"]],
                    "chosen": False,
                }
            )

        def _pick_feasible(cand: dict) -> bool:
            R_p = cand["R_pick"]
            p_p, p_pre, p_hi = cand["p_pick"], cand["p_pre"], cand["p_high"]
            if has_sim:
                sols_p = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_p, R_p)), q_cur)
                q_p = None
                had_lim_p = False
                best_pen_p = float("-inf")
                for qs in sols_p:
                    if not robot_limits_ok(qs) or robot_limits_margin(qs) < 0.005:
                        continue
                    had_lim_p = True
                    pen, _ = mujoco_fixture_robot_penetration(qs, fpose, cand["pre_cmd"], table_plane=tplane)
                    if pen > best_pen_p:
                        best_pen_p = float(pen)
                    if pen < 0.0:
                        continue
                    q_p = qs
                    break
                if q_p is None:
                    _record_edge(
                        cand,
                        "mujoco_penetration" if had_lim_p else "ik_limits",
                        best_pen_p if had_lim_p else None,
                    )
                    return False
                sols_pre = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_pre, R_p)), q_p)
                pre_ok = False
                had_lim_pre = False
                best_pen_pre = float("-inf")
                best_desc_margin = float("inf")
                for qs in sols_pre:
                    if not robot_limits_ok(qs) or robot_limits_margin(qs) < 0.005:
                        continue
                    seg_margins = [robot_limits_margin(qs + s * (q_p - qs)) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
                    if min(seg_margins) < 0.004:
                        continue
                    had_lim_pre = True
                    pen_pre = mujoco_fixture_robot_penetration(
                        qs, fpose, cand["pre_cmd"], table_plane=tplane
                    )[0]
                    if pen_pre > best_pen_pre:
                        best_pen_pre = float(pen_pre)
                    if pen_pre == 0.0:
                        pre_ok = True
                        best_desc_margin = float(min(seg_margins))
                        break
                if not pre_ok:
                    _record_edge(
                        cand,
                        "mujoco_penetration" if had_lim_pre else "ik_limits",
                        best_pen_pre if had_lim_pre else None,
                    )
                    return False
                cand["q_pick"] = q_p
                cand["pick_margin"] = best_desc_margin
            ch_hi = chance_swept_fixture_clearance(
                p_hi,
                R_p,
                p_pre,
                R_p,
                fx,
                fyaw,
                cand["pre_gap"],
                covariance=rel_cov,
                fixture_pose=fpose,
                table_plane=tplane,
            )
            if not ch_hi["feasible"]:
                _record_edge(cand, "swept_clearance", ch_hi["clearance"], ch_hi["probability"])
                return False
            ch_desc = chance_swept_fixture_clearance(
                p_pre,
                R_p,
                p_p,
                R_p,
                fx,
                fyaw,
                cand["pre_gap"],
                covariance=rel_cov,
                fixture_pose=fpose,
                table_plane=tplane,
            )
            if not ch_desc["feasible"]:
                _record_edge(cand, "swept_clearance", ch_desc["clearance"], ch_desc["probability"])
                return False
            cand["pick_prob"] = float(max(ch_hi["probability"], ch_desc["probability"]))
            cand["pick_clearance"] = float(min(ch_hi["clearance"], ch_desc["clearance"]))
            _record_edge(cand, None, cand["pick_clearance"], cand["pick_prob"])
            return True

        hf_kept = 0
        for cand in hf_raw:
            if hf_kept >= 6:
                break
            if _pick_feasible(cand):
                feasible_picks.append(cand)
                hf_kept += 1
        ef_kept = 0
        for cand in ef_raw:
            if ef_kept >= 2:
                break
            if _pick_feasible(cand):
                feasible_picks.append(cand)
                ef_kept += 1

        if not feasible_picks:
            if cand_log is not None and edge_log_entries is not None:
                cand_log.append(
                    {
                        "t": float(self._sim_time()),
                        "primitive": "plan_edge_nut_grasp",
                        "part": part,
                        "part_class": mid,
                        "candidates": edge_log_entries,
                    }
                )
            cache[cache_key] = None
            return None

        # Find clear tabletop drop spots away from fixture and other perceived table objects.
        other_xy = [
            self._world_pos(T_o)[:2]
            for oid, (_m_o, T_o, _c_o) in poses.items()
            if oid not in ("fixture", part)
        ]
        drop_spots: list[np.ndarray] = []
        if obb_xy_distance(p_nut[:2], fx, fyaw) >= 0.14 and not any(
            float(np.linalg.norm(p_nut[:2] - oxy)) < 0.09 for oxy in other_xy
        ):
            drop_spots.append(p_nut[:2].copy())
        grid_spots: list[np.ndarray] = []
        for sx in (0.48, 0.56, 0.64):
            for sy in (-0.30, -0.22, -0.38, 0.22, 0.30):
                dxy = np.array([sx, sy], dtype=np.float64)
                if obb_xy_distance(dxy, fx, fyaw) < 0.14:
                    continue
                if any(float(np.linalg.norm(dxy - oxy)) < 0.09 for oxy in other_xy):
                    continue
                grid_spots.append(dxy)
        grid_spots.sort(key=lambda dxy: float(np.linalg.norm(dxy - p_nut[:2])))
        drop_spots.extend(grid_spots[:3])
        drop_spots = drop_spots[:4]

        plans: list[dict] = []
        REGRASP_AND_SEAT_TIME = 16.0

        for cand in feasible_picks:
            rel_pred = cand["rel_pred"]
            part_rel = (rel_pred[:3, :3].copy(), rel_pred[:3, 3].copy())
            pick_time = 4.5 + cand["rot_pick"] / ROTATION_RATE_RAD_S
            contact_pen = max(0.0, 0.014 - float(cand["ov_z"])) * 350.0
            q_seed = cand.get("q_pick", q_cur)

            # --- Strategy (a): direct_seat (hex_flats only) ---
            if cand["mode"] == "hex_flats" and seat_p is not None:
                rot_cands = self._nut_seating_rotations_from_rel(rel_pred[:3, :3], fyaw, tplane)
                rel_gap_s = af + 0.022
                rel_cmd_s = g2f_cmd_for_gap(rel_gap_s)
                min_za = max(0.010, round(0.5 * th + 0.004, 4))
                z_lvls = (min_za, max(min_za, 0.018), max(min_za + 0.006, 0.022))
                best_seat = None
                for z_ab in z_lvls:
                    for _yaw_s, R_s in rot_cands:
                        p_s_desc = seat_p + z_ab * n_hat - R_s @ rel_pred[:3, 3]
                        p_s_hi = p_s_desc + 0.15 * n_hat
                        if has_sim:
                            sols_s = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_s_desc, R_s)), q_seed
                            )
                            q_sd = next(
                                (
                                    qs
                                    for qs in sols_s
                                    if robot_limits_ok(qs)
                                    and abs(float(qs[2])) <= 2.45
                                    and mujoco_fixture_robot_penetration(
                                        qs, fpose, cand["close_cmd"], table_plane=tplane
                                    )[0]
                                    == 0.0
                                    and mujoco_fixture_robot_penetration(
                                        qs, fpose, rel_cmd_s, table_plane=tplane
                                    )[0]
                                    == 0.0
                                ),
                                None,
                            )
                            if q_sd is None:
                                continue
                            sols_sh = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_s_hi, R_s)), q_sd
                            )
                            if not any(
                                robot_limits_ok(qs)
                                and abs(float(qs[2])) <= 2.45
                                and mujoco_fixture_robot_penetration(
                                    qs, fpose, cand["close_cmd"], table_plane=tplane
                                )[0]
                                == 0.0
                                for qs in sols_sh
                            ):
                                continue
                        ch_s = chance_swept_fixture_clearance(
                            p_s_hi,
                            R_s,
                            p_s_desc,
                            R_s,
                            fx,
                            fyaw,
                            cand["close_gap"],
                            mid,
                            part_rel=part_rel,
                            covariance=rel_cov,
                            fixture_pose=fpose,
                            table_plane=tplane,
                        )
                        if not ch_s["feasible"]:
                            continue
                        ch_so = chance_swept_fixture_clearance(
                            p_s_desc,
                            R_s,
                            p_s_desc,
                            R_s,
                            fx,
                            fyaw,
                            rel_gap_s,
                            covariance=rel_cov,
                            fixture_pose=fpose,
                            table_plane=tplane,
                        )
                        if not ch_so["feasible"]:
                            continue
                        rot_reor = rotation_angle_between(cand["R_pick"], R_s)
                        p_s_prob = float(max(ch_s["probability"], ch_so["probability"]))
                        # Direct pocket entry needs tight angular alignment (<~3 deg), whereas
                        # place_flat lands into gravity's ~59 deg flat-face self-righting cone.
                        # When the perceived on-edge pose deviates strongly from the physical
                        # tabletop-resting manifold, include that orientation-ambiguity risk in
                        # direct_seat's expected cost so the planner chooses place_flat.
                        ori_risk_pen = 30.0 * max(0.0, (ori_residual_rad - 0.18) / 0.10)
                        cost_a = (
                            pick_time
                            + 2.0
                            + rot_reor / ROTATION_RATE_RAD_S
                            + 6.0
                            + contact_pen
                            + ori_risk_pen
                            + 0.05 / max(float(cand.get("pick_margin", 0.1)), 0.002)
                            + 1000.0 * (cand["pick_prob"] + p_s_prob)
                        )
                        if best_seat is None or cost_a < best_seat["expected_cost"]:
                            best_seat = {
                                **cand,
                                "strategy": "direct_seat",
                                "seat": seat,
                                "R_target": R_s,
                                "seat_z_above": z_ab,
                                "seat_prob": p_s_prob,
                                "expected_cost": float(cost_a),
                            }
                    if best_seat is not None:
                        break
                if best_seat is not None:
                    plans.append(best_seat)

            # --- Strategy (b): place_flat on clear tabletop + standard flat pick & seat ---
            rel_gap_b = (af + 0.022) if cand["mode"] == "hex_flats" else (th + 0.016)
            rel_cmd_b = g2f_cmd_for_gap(rel_gap_b)
            best_place = None
            for dxy in drop_spots:
                tbl_z = self.table_z_at(dxy)
                pl_rot_cands: list[tuple[np.ndarray, float]] = []
                if cand["mode"] == "hex_flats":
                    for sign_z in (-1.0, 1.0):
                        nz = sign_z * n_hat
                        for deg in (0, 60, 120, 180, 240, 300):
                            ang = math.radians(deg)
                            nx0 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                            nx = nx0 - float(np.dot(nx0, n_hat)) * n_hat
                            nx /= max(float(np.linalg.norm(nx)), 1e-9)
                            ny = np.cross(nz, nx)
                            ny /= max(float(np.linalg.norm(ny)), 1e-9)
                            R_pl = np.column_stack([nx, ny, nz]) @ rel_pred[:3, :3].T
                            if (
                                float(np.dot(R_pl[:, 2], -n_hat)) < 0.05
                                or abs(float(np.dot(R_pl[:, 0], n_hat))) > 0.35
                            ):
                                continue
                            pl_rot_cands.append((R_pl, 0.0))
                else:
                    # end_faces: nut hole axis is along tool_x. Pitch tool_z downward by beta (25..35 deg)
                    # with -tool_x (wrist camera) pointing upward so gripper body & camera clear the table
                    # while nut tilt (beta <= 35 deg) remains well inside the ~59 deg flat stability cone.
                    for beta_deg in (25.0, 30.0, 35.0):
                        b = math.radians(beta_deg)
                        for deg in (0, 60, 120, 180, 240, 300):
                            ang = math.radians(deg)
                            h0 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                            h = h0 - float(np.dot(h0, n_hat)) * n_hat
                            h /= max(float(np.linalg.norm(h)), 1e-9)
                            z_t = math.cos(b) * h + math.sin(b) * (-n_hat)
                            x_t = -math.sin(b) * h + math.cos(b) * (-n_hat)
                            y_t = np.cross(z_t, x_t)
                            y_t /= max(float(np.linalg.norm(y_t)), 1e-9)
                            x_t = np.cross(y_t, z_t)
                            pl_rot_cands.append((np.column_stack([x_t, y_t, z_t]), beta_deg))
                for R_pl, beta_deg in pl_rot_cands:
                    if cand["mode"] == "hex_flats":
                        pts_pl = pts_local @ (R_pl @ rel_pred[:3, :3]).T + R_pl @ rel_pred[:3, 3]
                        min_nut_dz = float(np.min(pts_pl @ n_hat))
                        min_pad_dz = min(
                            float(np.min(b[0]["vertices"] @ n_hat))
                            for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
                        )
                        base_pinch_z = max(tbl_z - min_nut_dz + 0.005, tbl_z - min_pad_dz + 0.004)
                        z_offsets = (0.0, 0.025, 0.055)
                    else:
                        min_pad_dz = min(
                            float(np.min(b[0]["vertices"] @ n_hat))
                            for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
                        )
                        base_pinch_z = tbl_z - min_pad_dz + 0.006
                        z_offsets = (0.0, 0.025)
                    p_pl = None
                    p_pl_hi = None
                    for dz_off in z_offsets:
                        cand_p_pl = np.array(
                            [float(dxy[0]), float(dxy[1]), float(base_pinch_z + dz_off)], dtype=np.float64
                        )
                        cand_p_hi = cand_p_pl + 0.14 * n_hat
                        cand_p_ret = (
                            (cand_p_pl - 0.065 * R_pl[:, 2]) if cand["mode"] == "end_faces" else cand_p_hi
                        )
                        if has_sim:
                            sols_pl = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cand_p_pl, R_pl)), q_seed
                            )
                            q_pl = next(
                                (
                                    qs
                                    for qs in sols_pl
                                    if robot_limits_ok(qs)
                                    and mujoco_fixture_robot_penetration(
                                        qs, fpose, cand["close_cmd"], table_plane=tplane
                                    )[0]
                                    == 0.0
                                    and mujoco_fixture_robot_penetration(
                                        qs, fpose, rel_cmd_b, table_plane=tplane
                                    )[0]
                                    == 0.0
                                ),
                                None,
                            )
                            if q_pl is None:
                                continue
                            if cand["mode"] == "end_faces":
                                sols_ret = ur_ik.nearest_branch(
                                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cand_p_ret, R_pl)), q_pl
                                )
                                if not any(
                                    robot_limits_ok(qs)
                                    and mujoco_fixture_robot_penetration(
                                        qs, fpose, rel_cmd_b, table_plane=tplane
                                    )[0]
                                    == 0.0
                                    for qs in sols_ret
                                ):
                                    continue
                        p_pl = cand_p_pl
                        p_pl_hi = cand_p_hi
                        break
                    if p_pl is None:
                        continue
                    ch_pl = chance_swept_fixture_clearance(
                        p_pl_hi,
                        R_pl,
                        p_pl,
                        R_pl,
                        fx,
                        fyaw,
                        cand["close_gap"],
                        mid,
                        part_rel=part_rel,
                        covariance=rel_cov,
                        fixture_pose=fpose,
                        table_plane=tplane,
                    )
                    if not ch_pl["feasible"]:
                        continue
                    rot_reor = rotation_angle_between(cand["R_pick"], R_pl)
                    cost_b = (
                        pick_time
                        + 2.0
                        + rot_reor / ROTATION_RATE_RAD_S
                        + 5.0
                        + REGRASP_AND_SEAT_TIME
                        + contact_pen
                        + 0.02 * beta_deg
                        + 0.05 / max(float(cand.get("pick_margin", 0.1)), 0.002)
                        + 1000.0 * (cand["pick_prob"] + float(ch_pl["probability"]))
                    )
                    if best_place is None or cost_b < best_place["expected_cost"]:
                        best_place = {
                            **cand,
                            "strategy": "place_flat",
                            "seat": seat,
                            "drop_xy": dxy.copy(),
                            "R_target": R_pl,
                            "p_place": p_pl,
                            "release_gap": rel_gap_b,
                            "release_cmd": rel_cmd_b,
                            "place_beta_deg": float(beta_deg),
                            "place_prob": float(ch_pl["probability"]),
                            "expected_cost": float(cost_b),
                        }
                if best_place is not None:
                    break
            if best_place is not None:
                plans.append(best_place)

        if not plans:
            if cand_log is not None and edge_log_entries is not None:
                cand_log.append(
                    {
                        "t": float(self._sim_time()),
                        "primitive": "plan_edge_nut_grasp",
                        "part": part,
                        "part_class": mid,
                        "candidates": edge_log_entries,
                    }
                )
            cache[cache_key] = None
            return None
        best = min(plans, key=lambda p: float(p["expected_cost"]))
        if cand_log is not None and edge_log_entries is not None:
            best_key = list(best["key"])
            for item in edge_log_entries:
                if item.get("key") == best_key and item["rejected_by"] is None:
                    item["chosen"] = True
                    item["expected_cost"] = float(best["expected_cost"])
                    item["strategy"] = best["strategy"]
                    break
            cand_log.append(
                {
                    "t": float(self._sim_time()),
                    "primitive": "plan_edge_nut_grasp",
                    "part": part,
                    "part_class": mid,
                    "candidates": edge_log_entries,
                }
            )
        best["evaluated_options"] = [
            {
                "mode": p["mode"],
                "strategy": p["strategy"],
                "cost": round(float(p["expected_cost"]), 2),
                "ov_z_mm": round(float(p["ov_z"]) * 1000.0, 1),
            }
            for p in sorted(plans, key=lambda x: float(x["expected_cost"]))[:6]
        ]
        best["ori_residual_deg"] = round(math.degrees(ori_residual_rad), 2)
        best["R_nut_stable"] = R_nut.copy()
        # Reference expected cost of stochastic topple (8s push / 0.72 first-push rate + 16s regrasp/seat
        # + stochastic re-association/recovery overhead ~ 9s => ~36.1s). Logged for audit comparison.
        best["topple_reference_cost"] = 36.1
        cache[cache_key] = best
        return best

    def grasp_reorient_edge_nut(
        self,
        part: str,
        seat: str | None = None,
        part_class: str | None = None,
        excluded_keys: set[tuple] | None = None,
    ) -> bool:
        """Deterministic 6-DoF grasp-and-reorient for an on-edge nut.

        Uses the unified `plan_edge_nut_grasp` planner to choose between opposite-hex-flats and
        end-faces grasps and between (a) direct pocket seating (`Holding(part, flat_nut)`) and
        (b) placing flat on clear tabletop for re-grasp (`Posture(part, flat)`).
        """
        from scipy.spatial.transform import Rotation

        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        poses = self.scene_parts()
        if part not in poses:
            self.events.append(
                {"part": part, "primitive": "grasp_reorient_edge_nut", "failure": "part unobserved"}
            )
            return False
        obs_mid = poses[part][0]
        mid = part_class if (part_class is not None and part_class in PARTS) else obs_mid
        if mid not in PARTS or PARTS[mid].get("kind") != "nut":
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "failure": f"invalid nut class {mid!r}",
                }
            )
            return False
        plan_choice = self.plan_edge_nut_grasp(part, seat=seat, part_class=mid, excluded_keys=excluded_keys)
        if plan_choice is None:
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "failure": "no clearance-feasible edge grasp",
                }
            )
            return False

        self._set_held_class_prior_for_part(part)
        self.capture_visible_table_reference(part)
        mode = plan_choice["mode"]
        strategy = plan_choice["strategy"]
        R_pick = plan_choice["R_pick"]
        p_pick = plan_choice["p_pick"]
        p_pre = plan_choice["p_pre"]
        p_high = plan_choice["p_high"]
        pre_cmd = float(plan_choice["pre_cmd"])
        from brain.perception.tracker_model import close_cmd_for_contact_width

        edge_contact_w = (
            float(PARTS[mid]["thickness"]) if mode == "end_faces" else float(PARTS[mid]["across_flats"])
        )
        close_cmd = close_cmd_for_contact_width(edge_contact_w)
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_table, _d_table = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        rel_cov = self.relative_fixture_covariance(part, poses)
        z0 = float(self._world_pos(poses[part][1])[2])

        def _cleanup_open():
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.hold_gripper(1.0, 0.8, until=lambda: float(self.sim.gripper()) >= 0.8)

        # 1. Move to high approach -> pre-grasp -> grasp pinch along finger axis.
        # Empty-handed high approach uses fixture_cov (not part_cov + fixture_cov).
        fixture_cov_edge = poses.get("fixture", (None, None, None))[2]
        m_hi = self._move_pinch_or_ik(
            p_high,
            R_pick,
            pre_cmd,
            fpose,
            tplane,
            pos_tol=0.008,
            ori_tol=0.08,
            max_lin=0.24,
            uncertainty_cov=fixture_cov_edge,
        )
        if not m_hi.ok:
            _cleanup_open()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "plan_key": list(plan_choice["key"]),
                    "failure": "edge approach high failed",
                    "reason": m_hi.reason,
                }
            )
            return False
        m_pre = self.move_pinch_checked(p_pre, R_pick, pre_cmd, 0.005, 0.06, 0.16, uncertainty_cov=rel_cov)
        if not m_pre.ok:
            _cleanup_open()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "plan_key": list(plan_choice["key"]),
                    "failure": "edge pre-grasp failed",
                    "reason": m_pre.reason,
                }
            )
            return False
        T_edge_init = self.part_pose_world(poses[part][1])
        edge_offset = np.asarray(p_pick, dtype=np.float64) - T_edge_init[:3, 3]
        yaw_init = math.atan2(float(T_edge_init[1, 0]), float(T_edge_init[0, 0]))
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _edge_target_fn(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dy = math.atan2(float(Tw[1, 0]), float(Tw[0, 0])) - yaw_init
            R_dy = rz(dy)
            return Tw[:3, 3] + R_dy @ edge_offset, R_dy @ R_pick

        m_desc, servo_info = self.servo_descent_to_grasp(
            part,
            mid,
            T_edge_init,
            _edge_target_fn,
            pre_cmd,
            rel_cov=rel_cov,
            pos_tol=PINCH_POSE_ALLOWANCE_M,
            ori_tol=0.05,
            bias_xy=bias_xy,
        )
        if not m_desc.ok:
            _cleanup_open()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "plan_key": list(plan_choice["key"]),
                    "failure": "edge descent failed",
                    "reason": m_desc.reason,
                }
            )
            return False

        # 2. Close jaws and run Checkpoint 1 (stall gap + wrist visual presence).
        T_edge_close = np.asarray(servo_info.get("T_final_world", T_edge_init), dtype=np.float64).copy()
        T_edge_close[:3, :3] = np.asarray(
            plan_choice.get("R_nut_stable", T_edge_init[:3, :3]), dtype=np.float64
        )
        self.start_grasp_tracking(part, reference={"pose": T_edge_close, "covariance": poses[part][2]})
        tr_init = self.grasp_tracking.get(part)
        if tr_init is not None and "rel" in tr_init:
            T_tool_init = self.tool_pose_world()
            R_tool_init = T_tool_init[:3, :3]
            R_nut_stab, ori_res_pre = self._project_on_edge_nut_to_table_manifold(T_edge_close[:3, :3], n_hat)
            rel_stab = np.linalg.inv(T_tool_init) @ T_edge_close
            rel_R = R_tool_init.T @ R_nut_stab
            if mode == "hex_flats":
                z_t_loc = np.array([0.0, float(rel_R[1, 2]), float(rel_R[2, 2])], dtype=np.float64)
                nz_loc = float(np.linalg.norm(z_t_loc))
                if nz_loc > 1e-6:
                    z_t_loc /= nz_loc
                    R_align_jaw, _ = Rotation.align_vectors([z_t_loc], [rel_R[:, 2]])
                    rel_R = R_align_jaw.as_matrix() @ rel_R
            rel_stab[:3, :3] = rel_R
            tr_init["rel"] = rel_stab
            tr_init["pre_closure_rel"] = rel_stab.copy()
            tr_init["pre_closure_ori_residual_rad"] = float(
                max(ori_res_pre, math.radians(float(plan_choice.get("ori_residual_deg", 0.0))))
            )
        rel_edge_close = (
            np.asarray(tr_init["rel"], dtype=np.float64)
            if tr_init is not None and "rel" in tr_init
            else plan_choice["rel_pred"]
        )
        self.hold_gripper(close_cmd, 0.65)
        closed_at = self._sim_time()
        if part in self.grasp_tracking:
            self.grasp_tracking[part]["motion_start_time"] = closed_at
            self.grasp_tracking[part]["close_cmd"] = float(close_cmd)
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if has_provider:
            self._wait_for_observation_after(closed_at)
            ckpt = self.verify_grasp_checkpoint(part, mid, edge_contact_w, close_cmd, rel_edge_close)
            if not ckpt["ok"]:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append(
                    {
                        "part": part,
                        "primitive": "grasp_reorient_edge_nut",
                        "mode": mode,
                        "strategy": strategy,
                        "plan_key": list(plan_choice["key"]),
                        "co_motion_verified": False,
                        "grasp_checkpoint": ckpt,
                        "failure": "empty_jaws_stall_gap",
                        "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                    }
                )
                return False
        p_pick_now = np.asarray(servo_info.get("p_target", p_pick), dtype=np.float64)
        p_lift = np.array(
            [float(p_pick_now[0]), float(p_pick_now[1]), max(float(p_pick_now[2]) + 0.18, 0.24)],
            dtype=np.float64,
        )
        lift_move = self.move_pinch_checked(
            p_lift,
            R_pick,
            close_cmd,
            0.008,
            0.08,
            0.18,
            part_class=mid,
            part_name=part,
            uncertainty_cov=rel_cov,
        )
        if not lift_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self._clear_held_class_prior()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "failure": "edge lift failed",
                    "reason": lift_move.reason,
                    "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                }
            )
            return False
        lift_end = self._sim_time()
        if has_provider:
            ok_l, ckpt_l, _rel_fin = self._finish_checkpoint_lift(
                part, mid, edge_contact_w, close_cmd, rel_edge_close, lift_end
            )
            if not ok_l:
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.events.append(
                    {
                        "part": part,
                        "primitive": "grasp_reorient_edge_nut",
                        "mode": mode,
                        "strategy": strategy,
                        "plan_key": list(plan_choice["key"]),
                        "co_motion_verified": False,
                        "grasp_checkpoint": ckpt_l,
                        "failure": "dropped_during_lift",
                        "regrasp_observation_ready": self.open_gripper_for_regrasp(),
                    }
                )
                return False
        else:
            if not self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end):
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                return False
            tracked_pose = self.tracked_part_pose_world(part)
            z1 = float(tracked_pose[2, 3] if tracked_pose is not None else z0)
            if not (z1 > z0 + 0.025 and self.verify_grasp_co_motion(part)):
                self.grasp_tracking.get(part, {})["active"] = False
                self._clear_held_class_prior()
                self.open_gripper_for_regrasp()
                return False

        # 3. Rotate the wrist in free space so the nut's hole axis becomes vertical, driven by the
        #    live held in-hand pose estimate (`tr["rel"]`).
        tr = self.grasp_tracking.get(part, {})
        rel_now = tr.get("rel")
        if rel_now is None:
            rel_now = self.grasp_evidence.get(part, {}).get("rel", plan_choice["rel_pred"])
        rel_now = np.asarray(rel_now, dtype=np.float64)
        p_reor = np.array([float(p_lift[0]), float(p_lift[1]), max(float(p_lift[2]), 0.28)], dtype=np.float64)
        R_cur_now = self.current_tool_rotation()
        q_now = self.sim.q() if hasattr(self.sim, "q") else None
        poses_now = self.scene_parts()
        rel_cov = self.relative_fixture_covariance(part, poses_now, part_class=mid)

        if strategy == "direct_seat" and seat is not None:
            # Choose best vertical-axis direct-seat orientation from the live in-hand `rel_now`,
            # preferring orientations that are also chance-feasible directly over `seat`.
            seat_p_live = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
            pre_s = self.seat_release_motion(
                part,
                mid,
                seat_p_live,
                fyaw + math.pi / 2.0,
                fx,
                fyaw,
                close_cmd,
                rel_cov,
                fpose,
                table_plane=tplane,
            )
            rot_cands = self._nut_seating_rotations_from_rel(rel_now[:3, :3], fyaw, tplane)
            rot_cands.sort(key=lambda yr: rotation_angle_between(R_cur_now, yr[1]))
            if pre_s is not None:
                rot_cands = [(float(pre_s["yaw"]), np.asarray(pre_s["R"], dtype=np.float64)), *rot_cands]
            R_reor = rot_cands[0][1] if rot_cands else plan_choice["R_target"]
            reor_move = MoveResult(False, float("inf"), float("inf"), "no reachable reorient q")
            part_rel_live = (rel_now[:3, :3].copy(), rel_now[:3, 3].copy())
            if q_now is not None:
                xy_cands = (
                    np.asarray(p_reor[:2], dtype=np.float64),
                    0.5
                    * (
                        np.asarray(p_reor[:2], dtype=np.float64)
                        + np.asarray(seat_p_live[:2], dtype=np.float64)
                    ),
                    np.asarray(seat_p_live[:2], dtype=np.float64),
                )
                for xy_try in xy_cands:
                    for z_try in (float(p_reor[2]), max(float(p_reor[2]) + 0.06, 0.34)):
                        p_try = np.array([float(xy_try[0]), float(xy_try[1]), z_try], dtype=np.float64)
                        for _y_r, R_cand in rot_cands or [(0.0, R_reor)]:
                            sols_r = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_try, R_cand)), q_now
                            )
                            q_r = None
                            for qs in sols_r:
                                if not robot_limits_ok(qs) or abs(float(qs[2])) > 2.45:
                                    continue
                                if not all(
                                    robot_limits_ok(q_now + s * (qs - q_now)) for s in (0.25, 0.5, 0.75, 1.0)
                                ):
                                    continue
                                if fpose is not None and any(
                                    mujoco_fixture_robot_penetration(
                                        q_now + s_wp * (qs - q_now),
                                        fpose,
                                        close_cmd,
                                        table_plane=tplane,
                                        check_self=True,
                                    )[0]
                                    < 0.0
                                    for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
                                ):
                                    continue
                                jp_r = self._joint_path_chance_clearance(
                                    q_now,
                                    qs,
                                    close_cmd,
                                    fx,
                                    fyaw,
                                    part_class=mid,
                                    part_rel=part_rel_live,
                                    covariance=rel_cov,
                                    fixture_pose=fpose,
                                    table_plane=tplane,
                                    n_segments=6,
                                )
                                if jp_r["feasible"]:
                                    q_r = qs
                                    break
                            if q_r is None:
                                continue
                            reor_move = self.move_to_q_checked(
                                q_r, close_cmd, part_class=mid, part_name=part, uncertainty_cov=rel_cov
                            )
                            if reor_move.ok:
                                R_reor = R_cand
                                break
                        if reor_move.ok:
                            break
                    if reor_move.ok:
                        break
            else:
                reor_move = self.move_pinch_checked(
                    p_reor,
                    R_reor,
                    close_cmd,
                    0.008,
                    0.08,
                    0.18,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                )
            reor_end = self._sim_time()
            if not reor_move.ok:
                # Never leave an un-reoriented nut held when direct_seat reorientation fails.
                self.grasp_tracking.get(part, {})["active"] = False
                self.grasp_evidence.pop(part, None)
                self._clear_held_class_prior()
                self.open_gripper_for_regrasp()
            elif tr is not None:
                self.collect_grasp_observations(part, minimum_samples=1, after_time=reor_end, max_exposures=1)
                reor_samples = [
                    x
                    for x in tr.get("samples", [])
                    if isinstance(x, dict)
                    and "part_pose" in x
                    and "tool_pose" in x
                    and not x.get("ood_held_nut_ori")
                    and float(x.get("exposure_time", float("-inf"))) >= reor_end - 1e-9
                ]
                if reor_samples and isinstance(tr.get("rel"), np.ndarray):
                    rels_r = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in reor_samples]
                    tr["rel"][:3, 3] = self._fuse_held_nut_translation(tr, rels_r)
                    fused_r = symmetry_medoid_rotation([x[:3, :3] for x in rels_r], mid)
                    if fused_r is not None:
                        tr["rel"][:3, :3] = self._snap_flat_hex_rel_rotation(fused_r)
                    if part in self.grasp_evidence:
                        self.grasp_evidence[part]["rel"] = tr["rel"].copy()
                    self.update_grasp_covariance(part)
            self.grasp_yaw = float(math.atan2(float(R_reor[1, 0]), float(R_reor[0, 0])))
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "seat": seat,
                    "ok": bool(reor_move.ok),
                    "plan_key": list(plan_choice["key"]),
                    "expected_cost": float(plan_choice["expected_cost"]),
                    "topple_reference_cost": float(plan_choice.get("topple_reference_cost", 36.1)),
                    "evaluated_options": plan_choice.get("evaluated_options", []),
                    "co_motion_verified": True,
                    "reorient_ok": bool(reor_move.ok),
                    "reorient_reason": reor_move.reason,
                }
            )
            return bool(reor_move.ok)

        # --- Strategy (b): place_flat on clear tabletop ---
        drop_xy = np.asarray(plan_choice["drop_xy"], dtype=np.float64)
        R_pl = np.asarray(plan_choice["R_target"], dtype=np.float64)
        if mode == "hex_flats":
            # Recompute R_pl from live measured `rel_now` so in-hand slip is corrected before placing flat.
            R_nut_des = R_pl @ plan_choice["rel_pred"][:3, :3]
            nz_des = n_hat if float(np.dot(R_nut_des[:, 2], n_hat)) >= 0.0 else -n_hat
            nx_des = R_nut_des[:, 0] - float(np.dot(R_nut_des[:, 0], n_hat)) * n_hat
            nx_des /= max(float(np.linalg.norm(nx_des)), 1e-9)
            ny_des = np.cross(nz_des, nx_des)
            ny_des /= max(float(np.linalg.norm(ny_des)), 1e-9)
            R_pl = np.column_stack([nx_des, ny_des, nz_des]) @ rel_now[:3, :3].T
        rel_gap_b = float(plan_choice["release_gap"])
        rel_cmd_b = float(plan_choice["release_cmd"])
        tbl_z = self.table_z_at(drop_xy)
        if mode == "hex_flats":
            pts_pl = part_hull_points(mid) @ (R_pl @ rel_now[:3, :3]).T + R_pl @ rel_now[:3, 3]
            min_nut_dz = float(np.min(pts_pl @ n_hat))
            min_pad_dz = min(
                float(np.min(b[0]["vertices"] @ n_hat))
                for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
            )
            pinch_z = max(tbl_z - min_nut_dz + 0.005, tbl_z - min_pad_dz + 0.004)
        else:
            min_pad_dz = min(
                float(np.min(b[0]["vertices"] @ n_hat))
                for b in pad_collision_boxes(np.zeros(3), R_pl, rel_gap_b)
            )
            pinch_z = tbl_z - min_pad_dz + 0.006
        p_pl = np.array([float(drop_xy[0]), float(drop_xy[1]), float(pinch_z)], dtype=np.float64)
        p_pl_hi = p_pl + 0.14 * n_hat

        # Reorient in joint space to high above drop_xy, then descend cleanly and release flat.
        pl_hi_move = MoveResult(False, float("inf"), float("inf"), "no reachable place_flat high q")
        if q_now is not None:
            sols_ph = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_pl_hi, R_pl)), q_now)
            q_ph = next(
                (
                    qs
                    for qs in sols_ph
                    if robot_limits_ok(qs)
                    and (
                        fpose is None
                        or mujoco_fixture_robot_penetration(qs, fpose, close_cmd, table_plane=tplane)[0]
                        == 0.0
                    )
                ),
                None,
            )
            if q_ph is not None:
                pl_hi_move = self.move_to_q_checked(
                    q_ph, close_cmd, part_class=mid, part_name=part, uncertainty_cov=rel_cov
                )
        if not pl_hi_move.ok:
            pl_hi_move = self.move_pinch_checked(
                p_pl_hi,
                R_pl,
                close_cmd,
                0.010,
                0.10,
                0.18,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
            )
        if not pl_hi_move.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self.grasp_evidence.pop(part, None)
            self._clear_held_class_prior()
            self.open_gripper_for_regrasp()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "failure": "place_flat high move failed",
                    "reason": pl_hi_move.reason,
                }
            )
            return False
        pl_desc = self.move_pinch_checked(
            p_pl, R_pl, close_cmd, 0.006, 0.08, 0.12, part_class=mid, part_name=part, uncertainty_cov=rel_cov
        )
        if not pl_desc.ok:
            self.grasp_tracking.get(part, {})["active"] = False
            self.grasp_evidence.pop(part, None)
            self._clear_held_class_prior()
            self.open_gripper_for_regrasp()
            self.events.append(
                {
                    "part": part,
                    "primitive": "grasp_reorient_edge_nut",
                    "mode": mode,
                    "strategy": strategy,
                    "failure": "place_flat descent failed",
                    "reason": pl_desc.reason,
                }
            )
            return False
        self.grasp_tracking.get(part, {})["active"] = False
        self.grasp_evidence.pop(part, None)
        self._clear_held_class_prior()
        z_ret_flat = float(self.table_z_at(drop_xy)) + 0.18
        if mode == "end_faces":
            # Partial open so lower pad clears table, slide lower pad horizontally out from under
            # the flat nut, then open fully and lift clear of side-camera sightlines.
            self.hold_gripper(rel_cmd_b, 0.45)
            p_slide = p_pl - 0.065 * R_pl[:, 2]
            self.move_pinch_checked(p_slide, R_pl, rel_cmd_b, 0.010, 0.10, 0.14)
            self.hold_gripper(1.0, 0.45)
            p_ret_ef = p_slide + 0.18 * n_hat
            p_ret_ef[2] = max(float(p_ret_ef[2]), z_ret_flat)
            self.move_pinch_checked(p_ret_ef, R_pl, 1.0, 0.012, 0.12, 0.20)
        else:
            self.hold_gripper(1.0, 0.55)
            p_ret_hf = np.asarray(p_pl_hi, dtype=np.float64).copy()
            p_ret_hf[2] = max(float(p_ret_hf[2]), z_ret_flat)
            self.move_pinch_checked(p_ret_hf, R_pl, 1.0, 0.012, 0.12, 0.20)
        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        settled_at = self._sim_time()
        fresh = self._wait_for_observation_after(settled_at + 1e-9)
        poses_after = self.scene_parts()
        post = self.nut_posture(poses_after[part][1]) if (fresh and part in poses_after) else "unobserved"
        if post == "unobserved":
            # Nut moved to drop_xy; check if newly associated track at drop_xy is flat.
            matches = [
                (float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)), pid, T_c)
                for pid, (m_c, T_c, _c_c) in poses_after.items()
                if m_c == mid and float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)) <= 0.10
            ]
            if matches:
                post = self.nut_posture(min(matches)[2])
            elif provider is not None:
                p_obs_flat = np.array(
                    [float(drop_xy[0]), float(drop_xy[1]), float(self.table_z_at(drop_xy)) + 0.015],
                    dtype=np.float64,
                )
                self.observe_bolt_axis_with_wrist(part, p_obs_flat, mid)
                fresh = True
                poses_after = self.scene_parts()
                if part in poses_after:
                    post = self.nut_posture(poses_after[part][1])
                else:
                    matches = [
                        (float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)), pid, T_c)
                        for pid, (m_c, T_c, _c_c) in poses_after.items()
                        if m_c == mid and float(np.linalg.norm(self._world_pos(T_c)[:2] - drop_xy)) <= 0.10
                    ]
                    if matches:
                        post = self.nut_posture(min(matches)[2])
        self.events.append(
            {
                "part": part,
                "primitive": "grasp_reorient_edge_nut",
                "mode": mode,
                "strategy": strategy,
                "seat": seat,
                "posture_after": post,
                "expected_cost": float(plan_choice["expected_cost"]),
                "topple_reference_cost": float(plan_choice.get("topple_reference_cost", 36.1)),
                "evaluated_options": plan_choice.get("evaluated_options", []),
                "drop_xy": drop_xy.tolist(),
                "ok": bool(fresh and post == "flat"),
            }
        )
        return bool(fresh and post == "flat")
