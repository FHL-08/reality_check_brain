"""Bolt manipulation skill primitives (flat head pick, active upright verification, tray standing)."""

from __future__ import annotations

import math

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.collision import (
    BASE_Z,
    FIXTURE_SEATS_LOCAL,
    GRASP_CONTACT_COMPRESSION_M,
    PAD_HALF_WIDTH_Y,
    PARTS,
    ROTATION_RATE_RAD_S,
    UPRIGHT_TILT_RAD,
    MoveResult,
    R_down_with_yaw,
    _halton_normal_samples,
    bolt_head_sink_m,
    chance_swept_fixture_clearance,
    chance_tool_clearance,
    fixture_pose_world,
    g2f_cmd_for_gap,
    gap_for_g2f_cmd,
    mujoco_fixture_robot_penetration,
    part_hull_points,
    rz,
    seat_world_pos,
    swept_fixture_clearance,
    symmetry_medoid_rotation,
)
from brain.symskill.scene import object_poses


class BoltSkillsMixin:
    """Mixin providing bolt pick, active axis observation, and tray-standing primitives for HybridExecutor."""

    def _resolve_bolt_class_posterior(self, part: str, poses: dict | None = None) -> tuple[str | None, float]:
        """Combine live perceived class posterior with carried bound-instance class prior.

        Returns `(map_bolt_class, p_bolt)` without silently indexing non-bolt CAD fields when
        class identity flickers across incompatible fastener kinds (e.g. after staging).
        """
        poses = self.scene_parts() if poses is None else poses
        dist: dict[str, float] = {}
        scene = (
            self.sim.scene()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
            else None
        )
        if scene is not None:
            obj = next((o for o in scene.objects if o.id == part), None)
            if obj is not None and getattr(obj, "class_distribution", None):
                dist = {
                    str(k): max(float(v), 0.0) for k, v in obj.class_distribution.items() if str(k) in PARTS
                }
        if not dist and part in poses and poses[part][0] in PARTS:
            dist = {str(poses[part][0]): 1.0}
        bound_cls = getattr(self, "_bound_classes", {}).get(part)
        # Multiply live likelihood by the carried bound-instance class prior when both exist.
        if bound_cls in PARTS and dist:
            eps_prior = 1e-3
            posterior = {cls: prob * (1.0 if cls == bound_cls else eps_prior) for cls, prob in dist.items()}
            if sum(posterior.values()) > 0.0:
                dist = posterior
        elif bound_cls in PARTS and not dist:
            dist = {str(bound_cls): 1.0}
        total = sum(dist.values())
        if total <= 0.0:
            return None, 0.0
        norm_dist = {k: v / total for k, v in dist.items()}
        bolt_probs = {k: v for k, v in norm_dist.items() if PARTS[k].get("kind") == "bolt"}
        p_bolt = float(sum(bolt_probs.values()))
        if not bolt_probs or p_bolt < 0.5:
            return None, p_bolt
        map_bolt = max(bolt_probs, key=lambda k: bolt_probs[k])
        return map_bolt, p_bolt

    def _bolt_grasp_geometry(self, Tw: np.ndarray, mid: str) -> dict:
        """Unified 3D bolt pinch point, jaw width, approach yaw, and candidate pitches for lying or standing bolts."""
        spec = PARTS[mid]
        n_t, _ = self.table_plane_world()
        n_hat = n_t / max(float(np.linalg.norm(n_t)), 1e-9)
        ax = Tw[:3, 0] / max(float(np.linalg.norm(Tw[:3, 0])), 1e-9)
        s_n = float(np.dot(ax, n_hat))
        L = float(spec["length"])
        hh = float(spec["head_height"])
        af = float(spec["across_flats"])
        diam = float(spec["diameter"])
        ax_flat = ax - s_n * n_hat
        n_flat = float(np.linalg.norm(ax_flat))
        table_z_g = self.table_z_at(Tw[:2, 3])
        z_above_g = float(Tw[2, 3]) - float(table_z_g)
        standing_height_possible = z_above_g >= 0.65 * 0.5 * (L + hh)
        standing_by_height = z_above_g >= 0.85 * 0.5 * (L + hh) and abs(s_n) > 0.75
        if standing_height_possible and (abs(s_n) > 0.905 or standing_by_height):
            table_z = table_z_g
            z_top = table_z + L + hh
            ax_xy = (ax_flat / n_flat) if n_flat > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            ax_xy = np.array([float(ax_xy[0]), float(ax_xy[1]), 0.0], dtype=np.float64)
            ax_xy /= max(float(np.linalg.norm(ax_xy)), 1e-9)
            base_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0])) + math.pi / 2.0
            if s_n < 0.0:
                # Standing head-down: bolt rests on flat hex head, so true shaft centerline is aligned
                # with n_hat above Tw[:2, 3] (avoid projecting along noisy 15-20 deg side-camera tilt).
                # Grasp the upper shaft (~15 mm below tip) so 2F-85 silicone pads clear the tabletop
                # at pitch=0 even on short M16x50 bolts (L=50 mm, hh=10 mm).
                pinch = np.array(
                    [float(Tw[0, 3]), float(Tw[1, 3]), max(z_top - 0.015, table_z + hh + 0.015)],
                    dtype=np.float64,
                )
                return {
                    "posture": "standing_head_down",
                    "pinch": pinch,
                    "yaw": base_yaw,
                    "width": diam,
                    "axis_xy": ax_xy,
                    "pitches": (0.0, 20.0, 30.0),
                    "high_dz": max(0.14, z_top + 0.10 - float(pinch[2])),
                }
            # Standing head-up (on table or partially seated in a fixture bore): pinch the actual
            # 3D hex-head center along n_hat with vertical + pitched approaches.
            head_z = float((Tw[:3, 3] + ax * (0.5 * L))[2])
            pinch = np.array(
                [float(Tw[0, 3]), float(Tw[1, 3]), max(head_z, table_z + 0.5 * hh)],
                dtype=np.float64,
            )
            return {
                "posture": "standing_head_up",
                "pinch": pinch,
                "yaw": base_yaw,
                "width": af,
                "axis_xy": ax_xy,
                "pitches": (0.0, 20.0, 30.0),
                "high_dz": 0.14,
            }
        ax_use = ax
        if not standing_height_possible and abs(s_n) > 0.7 and n_flat > 1e-3:
            ax_use = ax_flat / n_flat
        head = Tw[:3, 3] + ax_use * (0.5 * L)
        min_head_z = self.table_z_at(head[:2]) + 0.5 * af
        if float(head[2]) < min_head_z or (z_above_g <= 0.5 * af + 0.010 and abs(s_n) < 0.35):
            # A bolt lying flat on the tabletop rests its hex head directly on the table at
            # equator height table_z + 0.5 * af; clamping upward axis noise prevents pinching
            # the upper 30 deg hex bevel above the equator and extruding the bolt out of the jaws.
            head = np.array([float(head[0]), float(head[1]), float(min_head_z)], dtype=np.float64)
        ax_xy = np.array([float(ax[0]), float(ax[1]), 0.0], dtype=np.float64)
        n_xy = float(np.linalg.norm(ax_xy))
        ax_xy = ax_xy / n_xy if n_xy > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        shaft_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0]))
        return {
            "posture": "lying",
            "pinch": head,
            "yaw": shaft_yaw + math.pi / 2.0,
            "width": af,
            "axis_xy": ax_xy,
            "pitches": (0.0, 20.0, 30.0, 35.0, 45.0, -30.0),
            "high_dz": 0.14,
        }

    def flat_bolt_head_target(self, part: str) -> tuple[np.ndarray, float, float]:
        """(pinch target, finger-opening yaw, grip width) from unified 3D bolt posture geometry."""
        poses = self.scene_parts()
        obs_mid, T, _cov = poses[part]
        mid, p_bolt = self._resolve_bolt_class_posterior(part, poses)
        if mid is None:
            raise ValueError(
                f"unresolved bolt class posterior for {part!r} (obs={obs_mid!r}, p_bolt={p_bolt:.3f})"
            )
        g = self._bolt_grasp_geometry(self.part_pose_world(T), mid)
        return g["pinch"], float(g["yaw"]), float(g["width"])

    def pick_flat_bolt_head(
        self,
        part: str,
        rebind_fn=None,
        *,
        target_upright: str = "head_down",
        target_seat: str = "tray",
    ) -> dict:
        """Vertical-slice bolt pick approach with wrist visual servoing and stall-gap verification."""
        if rebind_fn is not None and part not in self.scene_parts():
            rb = rebind_fn()
            if rb is not None:
                part = rb
        self._set_held_class_prior_for_part(part)
        # Active head/tip disambiguation driven by expected task loss: compute P(head_forward)
        # across the full pose mixture and take a wrist observation iff expected mis-grasp loss
        # exceeds the viewing cost.
        if getattr(getattr(self, "sim", None), "provider", None) is not None:
            poses_pre = self.scene_parts()
            if part in poses_pre:
                mid_pre, _p_bolt = self._resolve_bolt_class_posterior(part, poses_pre)
                if mid_pre is not None:
                    T_w_pre = self.part_pose_world(poses_pre[part][1])
                    ev_pre = self._bolt_axis_event_probabilities(part, T_w_pre[:3, 0])
                    c_wrong_pick = 25.0
                    c_view = 5.0
                    if (1.0 - ev_pre["p_head_forward"]) * c_wrong_pick > c_view:
                        cov_pre = poses_pre[part][2]
                        rot_cov_pre = (
                            np.asarray(cov_pre, dtype=np.float64)[3:6, 3:6]
                            if cov_pre is not None and np.asarray(cov_pre).shape == (6, 6)
                            else None
                        )
                        self.observe_bolt_axis_with_wrist(
                            part,
                            T_w_pre[:3, 3],
                            mid_pre,
                            expected_axis=T_w_pre[:3, 0],
                            prior_rot_cov=rot_cov_pre,
                        )
                        reassoc = self._associate_bolt_track(part, T_w_pre[:3, 3], mid_pre)
                        if reassoc is not None:
                            if reassoc != part and part in getattr(self, "_bound_classes", {}):
                                self._bound_classes[reassoc] = self._bound_classes[part]
                            part = reassoc
        self.capture_visible_table_reference(part)
        try:
            head, preferred_yaw, width = self.flat_bolt_head_target(part)
        except (KeyError, ValueError) as exc:
            out = {
                "part": part,
                "primitive": "pick_flat_bolt_head",
                "ok": False,
                "failure": f"unresolved bolt class posterior: {exc}",
            }
            self.events.append(out)
            return out
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)

        def pitched_bolt_rotation(cand_yaw: float, axis_xy: np.ndarray, pitch_deg: float) -> np.ndarray:
            R0 = R_down_with_yaw(cand_yaw)
            if abs(pitch_deg) <= 1e-6:
                return R0
            x = R0[:, 0].copy()
            th = math.radians(pitch_deg)
            z = math.cos(th) * np.array([0.0, 0.0, -1.0]) + math.sin(th) * axis_xy
            z /= max(float(np.linalg.norm(z)), 1e-9)
            y = np.cross(z, x)
            y /= max(float(np.linalg.norm(y)), 1e-9)
            x = np.cross(y, z)
            return np.column_stack([x, y, z])

        def predict_upright_tray_feasible(
            head_pos: np.ndarray, R_pick: np.ndarray, T_bolt_w: np.ndarray, mid_bolt: str, close_cmd: float
        ) -> bool:
            if "fixture" not in poses or getattr(self, "sim", None) is None or not hasattr(self.sim, "q"):
                return True
            from scipy.spatial.transform import Rotation

            from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

            q_ref = self.sim.q()
            fpose_p = fixture_pose_world(poses)
            tplane_p = self.table_plane_world()
            axis_b = T_bolt_w[:3, 0] / max(float(np.linalg.norm(T_bolt_w[:3, 0])), 1e-9)
            n_t, _ = tplane_p
            n_hat = n_t / max(float(np.linalg.norm(n_t)), 1e-9)
            des = n_hat if target_upright == "head_up" else -n_hat
            down_vec = -n_hat
            s_n_b = float(np.dot(axis_b, n_hat))
            if abs(s_n_b) > 0.94:
                axis_eval = -n_hat if s_n_b < 0.0 else n_hat
                ref_e = (
                    np.array([1.0, 0.0, 0.0]) if abs(float(axis_eval[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
                )
                y_eval = np.cross(axis_eval, ref_e)
                y_eval /= max(float(np.linalg.norm(y_eval)), 1e-9)
            else:
                # Project lying/slightly pitched shaft onto the estimated table plane so single-view
                # pitch noise cannot falsely certify pitch=0 (which drives wrist_1 into the table).
                axis_flat = axis_b - s_n_b * n_hat
                n_af = float(np.linalg.norm(axis_flat))
                axis_eval = (axis_flat / n_af) if n_af > 1e-3 else axis_b
                y_eval = np.cross(n_hat, axis_eval)
                ny_eval = float(np.linalg.norm(y_eval))
                y_eval = (y_eval / ny_eval) if ny_eval > 1e-6 else T_bolt_w[:3, 1]
            z_eval = np.cross(axis_eval, y_eval)
            T_bolt_eval = np.eye(4)
            T_bolt_eval[:3, :3] = np.column_stack([axis_eval, y_eval, z_eval])
            T_bolt_eval[:3, 3] = T_bolt_w[:3, 3]
            T_pick = np.eye(4)
            T_pick[:3, :3] = R_pick
            T_pick[:3, 3] = head_pos
            rel_pred = np.linalg.inv(T_pick) @ T_bolt_eval
            corr, _ = Rotation.align_vectors([des], [axis_eval])
            R_al = corr.as_matrix() @ R_pick
            # Require tool +Z to angle at least 15 deg downward after standing (dot(tool_z, -n_table) >= 0.25)
            # so wrist_1 clears a perturbed/tilted table even if the bolt shifts slightly in the jaws.
            if float(np.dot(R_al[:, 2], down_vec)) < 0.25:
                return False
            bd = self._upright_pad_yaw_delta(R_al, fyaw)
            spec_b = PARTS[mid_bolt]
            if target_upright == "head_up" and target_seat in FIXTURE_SEATS_LOCAL:
                seat_b = FIXTURE_SEATS_LOCAL[target_seat]
                under_head_x = 0.5 * (float(spec_b["length"]) - float(spec_b["head_height"]))
                target_pos = (
                    fpose_p
                    @ np.array([seat_b["xy"][0], seat_b["xy"][1], float(seat_b["top_z"]) - under_head_x, 1.0])
                )[:3]
                h_checks = (0.025, 0.055, float(spec_b["length"]) + 0.025)
            else:
                tray = FIXTURE_SEATS_LOCAL["tray"]
                centre_h = 0.5 * (float(spec_b["length"]) + float(spec_b["head_height"]))
                target_pos = (
                    fpose_p @ np.array([tray["xy"][0], tray["xy"][1], float(tray["floor_z"]) + centre_h, 1.0])
                )[:3]
                h_checks = (0.009, 0.018, 0.032)
            for deg in (0, 90, 180, 270):
                rzd = Rotation.from_euler("z", bd + math.radians(deg)).as_matrix()
                Tpt = np.eye(4)
                Tpt[:3, :3] = rzd @ corr.as_matrix() @ T_bolt_eval[:3, :3]
                Tpt[:3, 3] = target_pos
                Ttt = Tpt @ np.linalg.inv(rel_pred)
                cp_t, cR_t = Ttt[:3, 3], Ttt[:3, :3]
                for h_t in h_checks:
                    sols = ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(cp_t + np.array([0.0, 0.0, h_t]), cR_t)),
                        q_ref,
                    )
                    for q_t in sols:
                        if not robot_limits_ok(q_t):
                            continue
                        pen, _ = mujoco_fixture_robot_penetration(
                            q_t, fpose_p, close_cmd, table_plane=tplane_p
                        )
                        if pen == 0.0:
                            return True
            return False

        def bolt_grasp_candidates(head_xy, base_yaw, width_m: float, fixed_pitch: float | None = None):
            # A downward gripper can close only across the horizontal perpendicular to the shaft.
            # Rotating that opening by 60 degrees is not a bolt-head symmetry: hex rotation about
            # the shaft is fixed by the measured part pose. Only the sign of the same axis is free.
            # Pitching tool +Z slightly toward the bolt head (+axis_xy) around the horizontal
            # finger-opening axis ensures that after rotating the bolt head-down (+axis -> -Z),
            # tool +Z still angles downward so wrist_1 clears the tabletop and fixture walls.
            from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

            fixture_cov = poses["fixture"][2]
            poses_now = self.scene_parts()
            if part not in poses_now:
                return []
            mid_b, _p_bolt_b = self._resolve_bolt_class_posterior(part, poses_now)
            if mid_b is None or mid_b not in PARTS:
                return []
            _, T_raw, _ = poses_now[part]
            T_w = self.part_pose_world(T_raw)
            g_now = self._bolt_grasp_geometry(T_w, mid_b)
            axis_xy = g_now["axis_xy"]
            preopen_c = g2f_cmd_for_gap(width_m + 0.024)
            close_c = g2f_cmd_for_gap(max(0.002, width_m - 0.012))
            fpose_p = fixture_pose_world(poses_now) if "fixture" in poses_now else None
            tplane_p = self.table_plane_world()
            has_sim = getattr(self, "sim", None) is not None and hasattr(self.sim, "q")
            q_ref = self.sim.q() if has_sim else None
            if fixed_pitch is not None:
                pitches = (fixed_pitch,)
            elif target_upright == "head_up" and g_now["posture"] == "lying":
                pitches = (-30.0, -35.0, -45.0, -20.0, 0.0, 20.0, 30.0)
            else:
                pitches = g_now["pitches"]
            # Exact grasp symmetry group about the vertical approach axis n_hat:
            # - cylindrical shank aligned with n_hat -> SO(2) rotational symmetry
            # - hex head axis aligned with n_hat     -> C_6 dihedral symmetry (60 deg flats)
            # - horizontal bolt axis perp to n_hat   -> C_2 symmetry perpendicular to shank
            yaw_angles = (
                tuple(fyaw + math.radians(deg) for deg in range(0, 360, 15))
                if g_now["posture"] == "standing_head_down"
                else (
                    tuple(base_yaw + k * (math.pi / 3.0) for k in range(6))
                    if g_now["posture"] == "standing_head_up"
                    else (
                        base_yaw + math.pi,
                        base_yaw,
                        base_yaw + math.pi + math.radians(15.0),
                        base_yaw + math.pi - math.radians(15.0),
                        base_yaw + math.radians(15.0),
                        base_yaw - math.radians(15.0),
                    )
                )
            )
            from scipy.stats import norm

            sigma_z_var = 0.0
            try:
                sc_tbl = getattr(self.sim.scene(), "table", None)
                tcov = getattr(sc_tbl, "covariance", None) if sc_tbl is not None else None
                if tcov is not None and np.asarray(tcov).shape == (4, 4):
                    hp = np.array(
                        [float(head_xy[0]), float(head_xy[1]), float(head_xy[2]) - BASE_Z, 1.0],
                        dtype=np.float64,
                    )
                    sigma_z_var += max(0.0, float(hp @ np.asarray(tcov, dtype=np.float64) @ hp))
            except Exception:
                pass
            if fixture_cov is not None and np.asarray(fixture_cov).shape == (6, 6):
                sigma_z_var += max(0.0, float(np.asarray(fixture_cov, dtype=np.float64)[2, 2]))
            sigma_z = max(math.sqrt(sigma_z_var), 1e-3)

            out = []
            cand_log = getattr(self, "grasp_candidate_log", None)
            logged_bolt_cands: list[dict] | None = [] if cand_log is not None else None
            for pitch_deg in pitches:
                for cand0 in yaw_angles:
                    cand = (cand0 + math.pi) % (2 * math.pi) - math.pi
                    # When exact 3D swept-CAD + MuJoCo penetration checks run below, do not pre-reject
                    # pitched 3D grasps with the unpitched 2D horizontal footprint approximation.
                    chance = (
                        None
                        if (has_sim and fpose_p is not None)
                        else chance_tool_clearance(head_xy[:2], cand, fx, fyaw, fixture_cov)
                    )
                    if chance is not None and not chance["feasible"]:
                        if logged_bolt_cands is not None:
                            R_dbg = pitched_bolt_rotation(cand, axis_xy, float(pitch_deg))
                            logged_bolt_cands.append(
                                {
                                    "yaw_rad": float(cand),
                                    "yaw_deg": float(math.degrees(cand)),
                                    "pitch_deg": float(pitch_deg),
                                    **self._candidate_geom_record(head_xy, R_dbg),
                                    "rejected_by": "chance_tool_clearance",
                                    "margin_m": float(chance["clearance"]),
                                    "collision_probability": float(chance["probability"]),
                                    "tray_ok": None,
                                    "rank_tuple": None,
                                    "chosen": False,
                                }
                            )
                        continue
                    R_cand = pitched_bolt_rotation(cand, axis_xy, float(pitch_deg))
                    ch_desc_p = None
                    swept_margin = None
                    q_tr_chosen = None
                    q_hi_chosen = None
                    if has_sim:
                        if fpose_p is not None:
                            # Intended tabletop-contact grasp: arm/wrist/camera vs table and all
                            # pairs vs fixture use allowed=0; pads<->support-table uses physical
                            # silicone pad compliance GRASP_CONTACT_COMPRESSION_M.
                            ch_desc_p = chance_swept_fixture_clearance(
                                head_xy + np.array([0.0, 0.0, 0.05], dtype=np.float64),
                                R_cand,
                                head_xy,
                                R_cand,
                                fx,
                                fyaw,
                                gap_for_g2f_cmd(preopen_c),
                                covariance=fixture_cov,
                                fixture_pose=fpose_p,
                                table_plane=tplane_p,
                                pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
                            )
                            swept_margin = float(ch_desc_p["clearance"])
                            if not ch_desc_p["feasible"]:
                                if logged_bolt_cands is not None:
                                    logged_bolt_cands.append(
                                        {
                                            "yaw_rad": float(cand),
                                            "yaw_deg": float(math.degrees(cand)),
                                            "pitch_deg": float(pitch_deg),
                                            **self._candidate_geom_record(head_xy, R_cand),
                                            "rejected_by": "swept_clearance",
                                            "margin_m": float(ch_desc_p["clearance"]),
                                            "collision_probability": float(ch_desc_p["probability"]),
                                            "tray_ok": None,
                                            "rank_tuple": None,
                                            "chosen": False,
                                        }
                                    )
                                continue
                        sols_p = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(head_xy, R_cand)), q_ref
                        )
                        pick_ok = False
                        had_lim_b = False
                        best_pen_b = float("-inf")
                        high_cand = head_xy + np.array([0.0, 0.0, float(g_now["high_dz"])], dtype=np.float64)
                        transit_cand = np.array(
                            [float(high_cand[0]), float(high_cand[1]), max(float(high_cand[2]), 0.28)],
                            dtype=np.float64,
                        )
                        sols_hi_all = ur_ik.ik_tcp_all(self.tcp_target_for_pinch(high_cand, R_cand))
                        sols_tr_all = ur_ik.ik_tcp_all(self.tcp_target_for_pinch(transit_cand, R_cand))
                        for q_p in sols_p:
                            if not robot_limits_ok(q_p):
                                continue
                            had_lim_b = True
                            if fpose_p is not None:
                                pen_p, _ = mujoco_fixture_robot_penetration(
                                    q_p,
                                    fpose_p,
                                    preopen_c,
                                    table_plane=tplane_p,
                                    pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
                                    check_self=True,
                                )
                                if pen_p > best_pen_b:
                                    best_pen_b = float(pen_p)
                                if pen_p < 0.0:
                                    continue
                            q_hi = next(
                                (
                                    qh
                                    for qh in ur_ik.nearest_branch(sols_hi_all, q_p)
                                    if robot_limits_ok(qh)
                                    and robot_limits_ok(0.5 * (q_p + qh))
                                    and (
                                        fpose_p is None
                                        or mujoco_fixture_robot_penetration(
                                            qh,
                                            fpose_p,
                                            preopen_c,
                                            table_plane=tplane_p,
                                            check_self=True,
                                        )[0]
                                        >= 0.0
                                    )
                                ),
                                None,
                            )
                            if q_hi is None:
                                continue
                            q_tr = next(
                                (
                                    qt
                                    for qt in ur_ik.nearest_branch(sols_tr_all, q_hi)
                                    if robot_limits_ok(qt)
                                    and robot_limits_ok(0.5 * (q_ref + qt))
                                    and robot_limits_ok(0.5 * (qt + q_hi))
                                    and (
                                        fpose_p is None
                                        or (
                                            all(
                                                mujoco_fixture_robot_penetration(
                                                    q_ref + s * (qt - q_ref),
                                                    fpose_p,
                                                    preopen_c,
                                                    table_plane=tplane_p,
                                                    check_self=True,
                                                )[0]
                                                >= 0.0
                                                for s in (0.2, 0.4, 0.6, 0.8, 1.0)
                                            )
                                            and all(
                                                mujoco_fixture_robot_penetration(
                                                    qt + s * (q_hi - qt),
                                                    fpose_p,
                                                    preopen_c,
                                                    table_plane=tplane_p,
                                                    check_self=True,
                                                )[0]
                                                >= 0.0
                                                for s in (0.2, 0.4, 0.6, 0.8, 1.0)
                                            )
                                        )
                                    )
                                    and self._joint_path_chance_clearance(
                                        q_ref,
                                        qt,
                                        preopen_c,
                                        fx,
                                        fyaw,
                                        part_class=None,
                                        covariance=fixture_cov,
                                        fixture_pose=fpose_p,
                                        table_plane=tplane_p,
                                        n_segments=8,
                                    )["feasible"]
                                    and self._joint_path_chance_clearance(
                                        qt,
                                        q_hi,
                                        preopen_c,
                                        fx,
                                        fyaw,
                                        part_class=None,
                                        covariance=fixture_cov,
                                        fixture_pose=fpose_p,
                                        table_plane=tplane_p,
                                        n_segments=8,
                                    )["feasible"]
                                ),
                                None,
                            )
                            if q_tr is None:
                                continue
                            q_tr_chosen = q_tr
                            q_hi_chosen = q_hi
                            pick_ok = True
                            break
                        if not pick_ok:
                            if logged_bolt_cands is not None:
                                logged_bolt_cands.append(
                                    {
                                        "yaw_rad": float(cand),
                                        "yaw_deg": float(math.degrees(cand)),
                                        "pitch_deg": float(pitch_deg),
                                        **self._candidate_geom_record(head_xy, R_cand),
                                        "rejected_by": (
                                            "mujoco_penetration"
                                            if (had_lim_b and fpose_p is not None)
                                            else "ik_limits"
                                        ),
                                        "margin_m": (
                                            float(best_pen_b) if (had_lim_b and fpose_p is not None) else None
                                        ),
                                        "collision_probability": None,
                                        "tray_ok": None,
                                        "rank_tuple": None,
                                        "chosen": False,
                                    }
                                )
                            continue
                    tray_ok = (
                        True
                        if fixed_pitch is not None
                        else predict_upright_tray_feasible(head_xy, R_cand, T_w, mid_b, close_c)
                    )
                    p_swept = (
                        float(ch_desc_p["probability"])
                        if ch_desc_p is not None
                        else float(chance["probability"])
                    )
                    g_margin = float(swept_margin) if swept_margin is not None else float(chance["clearance"])
                    log_p_vert = float(norm.logsf(g_margin / sigma_z))
                    p_vert = float(norm.sf(g_margin / sigma_z))
                    p_col = float(1.0 - (1.0 - p_swept) * (1.0 - p_vert))
                    log_p_col = math.log(max(p_col, 1e-300)) if p_swept > 1e-12 else log_p_vert
                    out.append(
                        {
                            "tray_ok": bool(tray_ok),
                            "log_collision_probability": float(log_p_col),
                            "collision_probability": float(p_col),
                            "margin_m": float(g_margin),
                            "pitch_deg": float(pitch_deg),
                            "yaw_rad": float(cand),
                            "R": R_cand,
                            "q_tr": q_tr_chosen,
                            "q_hi": q_hi_chosen,
                        }
                    )
                    if logged_bolt_cands is not None:
                        logged_bolt_cands.append(
                            {
                                "yaw_rad": float(cand),
                                "yaw_deg": float(math.degrees(cand)),
                                "pitch_deg": float(pitch_deg),
                                **self._candidate_geom_record(head_xy, R_cand),
                                "rejected_by": None,
                                "margin_m": float(g_margin),
                                "collision_probability": float(p_col),
                                "log_collision_probability": float(log_p_col),
                                "tray_ok": bool(tray_ok),
                                "rank_tuple": [float(log_p_col)],
                                "chosen": False,
                            }
                        )
            # Tray feasibility as a constraint; choose among feasible candidates by ONE quantity:
            # the chance-constrained collision probability (lowest log collision probability).
            tray_feasible = [c for c in out if c["tray_ok"]]
            feasible_pool = tray_feasible if tray_feasible else out
            if cand_log is not None and logged_bolt_cands is not None:
                if feasible_pool:
                    winner = min(feasible_pool, key=lambda c: c["log_collision_probability"])
                    win_pitch, win_yaw = float(winner["pitch_deg"]), float(winner["yaw_rad"])
                    for item in logged_bolt_cands:
                        if (
                            item["rejected_by"] is None
                            and abs(item["pitch_deg"] - win_pitch) < 1e-6
                            and abs(item["yaw_rad"] - win_yaw) < 1e-9
                        ):
                            item["chosen"] = True
                            break
                cand_log.append(
                    {
                        "t": float(self._sim_time()),
                        "primitive": "pick_flat_bolt_head",
                        "part": part,
                        "part_class": mid_b,
                        "fixed_pitch": (None if fixed_pitch is None else float(fixed_pitch)),
                        "candidates": logged_bolt_cands,
                    }
                )
            return feasible_pool

        # Rise into the obstacle-free corridor above fixture height before planning horizontal
        # joint-space transit q_ref -> q_tr so a low starting wrist never sweeps through the fixture.
        if getattr(self, "sim", None) is not None and hasattr(self.sim, "q"):
            p_now_b = self.pinch_pos_world()
            if float(p_now_b[2]) < 0.25:
                fpose_r = fixture_pose_world(poses) if "fixture" in poses else None
                tplane_r = self.table_plane_world()
                self._move_pinch_or_ik(
                    np.array([float(p_now_b[0]), float(p_now_b[1]), 0.28], dtype=np.float64),
                    self.current_tool_rotation(),
                    1.0,
                    fpose_r,
                    tplane_r,
                    pos_tol=0.015,
                    ori_tol=0.12,
                )

        candidates = bolt_grasp_candidates(head, preferred_yaw, width)
        if not candidates:
            return {
                "part": part,
                "primitive": "pick_flat_bolt_head",
                "ok": False,
                "failure": "no clearance-feasible grasp yaw",
            }
        best_cand = min(candidates, key=lambda c: c["log_collision_probability"])
        chosen_pitch, yaw, R = float(best_cand["pitch_deg"]), float(best_cand["yaw_rad"]), best_cand["R"]
        from brain.perception.tracker_model import close_cmd_for_contact_width

        preopen = g2f_cmd_for_gap(width + 0.024)
        mid_bolt_pick, p_bolt_pick = self._resolve_bolt_class_posterior(part, poses)
        if mid_bolt_pick is None or mid_bolt_pick not in PARTS or PARTS[mid_bolt_pick].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                mid_bolt_pick = bound_c
            else:
                out = {
                    "part": part,
                    "primitive": "pick_flat_bolt_head",
                    "ok": False,
                    "failure": f"unresolved bolt class posterior ({p_bolt_pick:.3f})",
                }
                self.events.append(out)
                return out
        # Stepped-part closure: derive target aperture from the narrower adjacent cross-section
        # (shank diameter) so full clamping force and positive stall gap hold on both head and shank.
        close = close_cmd_for_contact_width(min(width, float(PARTS[mid_bolt_pick]["diameter"])))
        zmin = [10.0]
        low_xy = [0.0]
        last_low = [None]
        old_observer = self.motion_observer

        def observe():
            p = self.pinch_pos_world()
            zmin[0] = min(zmin[0], float(p[2]))
            if p[2] < 0.060:
                if last_low[0] is not None:
                    low_xy[0] += float(np.linalg.norm(p[:2] - last_low[0][:2]))
                last_low[0] = p.copy()
            else:
                last_low[0] = None

        self.motion_observer = observe
        poses_init = self.scene_parts()
        if part not in poses_init and rebind_fn is not None:
            rb = rebind_fn()
            if rb is not None:
                part = rb
                poses_init = self.scene_parts()
        if part not in poses_init:
            self.motion_observer = old_observer
            return {
                "part": part,
                "primitive": "pick_flat_bolt_head",
                "ok": False,
                "failure": "bolt unobserved",
            }
        T_bolt_init_w = self.part_pose_world(poses_init[part][1])
        bolt_z0 = float(T_bolt_init_w[2, 3])
        fixture_cov_b = poses_init.get("fixture", (None, None, None))[2]

        g_init = self._bolt_grasp_geometry(T_bolt_init_w, mid_bolt_pick)
        # Execute the verified collision-free joint-space transit to p_transit and high_pt
        # directly, avoiding Cartesian wrist singularities and IK branch switches.
        q_tr = best_cand.get("q_tr")
        q_hi = best_cand.get("q_hi")
        if q_tr is not None and q_hi is not None:
            m_tr = self.move_to_q_checked(q_tr, preopen, q_tol=0.015)
            high = (
                self.move_to_q_checked(q_hi, preopen, q_tol=0.008)
                if m_tr.ok
                else m_tr
            )
        else:
            high_pt = head + np.array([0.0, 0.0, float(g_init["high_dz"])])
            p_transit = np.array(
                [float(high_pt[0]), float(high_pt[1]), max(float(high_pt[2]), 0.28)],
                dtype=np.float64,
            )
            m_tr = self.move_pinch_checked(p_transit, R, preopen, 0.015, 0.12)
            high = (
                self.move_pinch_checked(high_pt, R, preopen, 0.004, 0.08)
                if m_tr.ok
                else m_tr
            )
        bias_xy = getattr(self, "_retry_bias_xy", {}).get(part)

        def _bolt_target(Tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Tw_c = np.asarray(Tw, dtype=np.float64).copy()
            if float(np.dot(Tw_c[:3, 0], T_bolt_init_w[:3, 0])) < 0.0:
                Tw_c[:3, :3] = Tw_c[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            g_t = self._bolt_grasp_geometry(Tw_c, mid_bolt_pick)
            if g_init["posture"] == "standing_head_down":
                cand_y = yaw
            elif g_init["posture"] == "standing_head_up":
                hex_yaws = [((g_t["yaw"] + k * (math.pi / 3.0) + math.pi) % (2 * math.pi) - math.pi) for k in range(6)]
                cand_y = min(hex_yaws, key=lambda yv: abs((yv - yaw + math.pi) % (2 * math.pi) - math.pi))
            else:
                cand_y = min(
                    ((g_t["yaw"] + math.pi) % (2 * math.pi) - math.pi, g_t["yaw"] % (2 * math.pi) - math.pi),
                    key=lambda yv: abs((yv - yaw + math.pi) % (2 * math.pi) - math.pi),
                )
            return g_t["pinch"], pitched_bolt_rotation(cand_y, g_t["axis_xy"], chosen_pitch)

        if high.ok:
            r, servo_info = self.servo_descent_to_grasp(
                part,
                mid_bolt_pick,
                T_bolt_init_w,
                _bolt_target,
                preopen,
                rel_cov=fixture_cov_b,
                pos_tol=0.0025,
                ori_tol=0.05,
                pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
                bias_xy=bias_xy,
            )
        else:
            r = MoveResult(False, float("inf"), float("inf"), "high approach failed")
            servo_info = {"servoed": False, "T_final_world": T_bolt_init_w, "R_target": R, "p_target": head}

        R_close = np.asarray(servo_info.get("R_target", R), dtype=np.float64)
        head_close = np.asarray(servo_info.get("p_target", head), dtype=np.float64)
        T_bolt_close = np.asarray(servo_info.get("T_final_world", T_bolt_init_w), dtype=np.float64)
        lift = MoveResult(False, float("inf"), float("inf"), "not attempted")
        attached = False
        ckpt_ev = None
        bolt_z_close = bolt_z0
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if r.ok:
            rel_close = (
                np.linalg.inv(self.tool_pose_world()) @ T_bolt_close
                if getattr(self, "sim", None) is not None
                else np.eye(4)
            )
            try:
                self.start_grasp_tracking(
                    part, reference={"pose": T_bolt_close, "covariance": poses_init[part][2]}
                )
                if part in self.grasp_tracking:
                    self.grasp_tracking[part]["rel"] = rel_close.copy()
            except AttributeError:
                pass
            self.hold_gripper(close, 0.55)
            closed_at = self._sim_time()
            if part in getattr(self, "grasp_tracking", {}):
                self.grasp_tracking[part]["motion_start_time"] = closed_at + 1e-6
                self.grasp_tracking[part]["closure_fresh"] = True
                self.grasp_tracking[part]["close_cmd"] = float(close)
            if has_provider:
                self._wait_for_observation_after(closed_at)
                ckpt_ev = self.verify_grasp_checkpoint(part, mid_bolt_pick, width, close, rel_close)
                if not ckpt_ev["ok"]:
                    self.motion_observer = old_observer
                    self.open_gripper_for_regrasp()
                    self._clear_held_class_prior()
                    out = {
                        "part": part,
                        "primitive": "pick_flat_bolt_head",
                        "ok": False,
                        "failure": "empty_jaws_stall_gap",
                        "grasp_checkpoint": ckpt_ev,
                        "co_motion_verified": False,
                        "close_cmd": close,
                    }
                    self.events.append(out)
                    return out
            # General contact-aware lift target: add outward fixture clearance only when the
            # grasped part starts within the fixture's clearance boundary (zero fallback loops).
            lift_target = head_close + np.array([0.0, 0.0, 0.17])
            if "fixture" in poses_init:
                fx_c, fyaw_c = self.fixture_state(poses_init)
                fpose_c = fixture_pose_world(poses_init)
                tplane_c = self.table_plane_world()
                cl0, _ = swept_fixture_clearance(
                    head_close,
                    R_close,
                    head_close,
                    R_close,
                    fx_c,
                    fyaw_c,
                    gap_for_g2f_cmd(close),
                    mid_bolt_pick,
                    part_rel=(rel_close[:3, :3], rel_close[:3, 3]),
                    fixture_pose=fpose_c,
                    table_plane=tplane_c,
                )
                if cl0 < 0.015:
                    # Outward horizontal clearance gradient via finite differences on the SDF.
                    eps_g = 0.004
                    grad_xy = np.zeros(2, dtype=np.float64)
                    for ax_i in range(2):
                        dp = np.zeros(3, dtype=np.float64)
                        dp[ax_i] = eps_g
                        cl_p, _ = swept_fixture_clearance(
                            head_close + dp,
                            R_close,
                            head_close + dp,
                            R_close,
                            fx_c,
                            fyaw_c,
                            gap_for_g2f_cmd(close),
                            mid_bolt_pick,
                            part_rel=(rel_close[:3, :3], rel_close[:3, 3]),
                            fixture_pose=fpose_c,
                            table_plane=tplane_c,
                        )
                        grad_xy[ax_i] = (cl_p - cl0) / eps_g
                    gn = float(np.linalg.norm(grad_xy))
                    if gn > 1e-6:
                        shift = min(0.04, max(0.0, 0.015 - cl0) + 0.015)
                        lift_target = lift_target + np.array(
                            [grad_xy[0] / gn * shift, grad_xy[1] / gn * shift, 0.0]
                        )
            lift = self.move_pinch_checked(
                lift_target,
                R_close,
                close,
                0.006,
                0.08,
                0.18,
                part_class=mid_bolt_pick,
                part_name=part,
                uncertainty_cov=fixture_cov_b,
            )
            if lift.ok:
                lift_end = self._sim_time()
                if has_provider:
                    attached, ckpt_ev, _rel_fin = self._finish_checkpoint_lift(
                        part, mid_bolt_pick, width, close, rel_close, lift_end
                    )
                else:
                    if not self.collect_grasp_observations(part, minimum_samples=1, after_time=lift_end):
                        lift = MoveResult(
                            False, float("inf"), float("inf"), "no fresh observation after verification lift"
                        )
                    if lift.ok:
                        try:
                            attached = self.verify_grasp_co_motion(part)
                        except AttributeError:
                            attached = False
        self.motion_observer = old_observer
        poses_after = self.scene_parts()
        tracked_after = self.tracked_part_pose_world(part)
        if tracked_after is not None:
            bolt_z1 = float(tracked_after[2, 3])
        elif part in poses_after:
            bolt_z1 = float(self._world_pos(poses_after[part][1])[2])
        else:
            bolt_z1 = bolt_z_close
        bolt_displacement = bolt_z1 - bolt_z_close
        evidence = dict(getattr(self, "grasp_evidence", {}).get(part, {}))
        evidence.pop("rel", None)
        ok = bool(r.ok and lift.ok and attached)
        out = {
            "part": part,
            "primitive": "pick_flat_bolt_head",
            "ok": ok,
            "grasp_evidence": evidence,
            "grasp_checkpoint": ckpt_ev,
            "wrist_servo_updates": servo_info.get("updates", 0),
            "wrist_servo_sigma_xy": servo_info.get("sigma_xy"),
            "approach_err": r.pos_err,
            "lift_err": lift.pos_err,
            "lift_reason": lift.reason,
            "lift_ok": bool(lift.ok and attached),
            "support_separation": self.support_separation_m(part),
            "co_motion_verified": bool(attached),
            "bolt_z_before": bolt_z0,
            "bolt_z_at_closure": bolt_z_close,
            "bolt_z_after": bolt_z1,
            "bolt_displacement": bolt_displacement,
            "min_pinch_z": zmin[0],
            "low_xy_travel": low_xy[0],
            "yaw": yaw,
            "close_cmd": close,
        }
        if not ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.open_gripper_for_regrasp()
            self._clear_held_class_prior()
        self.events.append(out)
        return out

    def bolt_pose_world_and_covariance(self, part: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Measured bolt pose and 6x6 world covariance, preferring verified held tracking when active."""
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None and tr.get("active"):
            tracked = self.tracked_part_pose_world(part)
            if tracked is not None:
                cov_tool = tr.get("attachment_covariance")
                if cov_tool is not None and np.asarray(cov_tool).shape == (6, 6):
                    cov_world = self._covariance_tool_to_world(
                        np.asarray(cov_tool, dtype=np.float64), self.current_tool_rotation()
                    )
                    return tracked, cov_world
                return tracked, None
        poses = self.scene_parts()
        if part not in poses:
            return None, None
        _mid, T, cov = poses[part]
        return self.part_pose_world(T), (None if cov is None else np.asarray(cov, dtype=np.float64))

    def bolt_axis_world(self, part: str) -> np.ndarray:
        """Measured bolt shaft axis (local +X) in tabletop world coordinates."""
        T, _cov = self.bolt_pose_world_and_covariance(part)
        if T is None:
            T = self.scene_parts()[part][1]
        axis = T[:3, 0].copy()
        return axis / max(float(np.linalg.norm(axis)), 1e-9)

    def _runtime_camera_poses_world(
        self, p_cand: np.ndarray, R_cand: np.ndarray
    ) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Runtime-known camera centres and optical forward axes in tabletop world coordinates.

        Uses only candidate wrist FK and online-localised side cameras (never truth or nominal).
        """
        cams = []
        T_tcp = self.tcp_target_for_pinch(p_cand, R_cand)
        wrist_pos = T_tcp[:3, 3] + np.array([0.0, 0.0, BASE_Z], dtype=np.float64)
        wrist_fwd = R_cand[:, 2] / max(float(np.linalg.norm(R_cand[:, 2])), 1e-9)
        cams.append(("wrist", wrist_pos, wrist_fwd))
        provider = getattr(getattr(self, "sim", None), "provider", None)
        cal = getattr(provider, "calibration", None)
        side = getattr(cal, "side", None) if cal is not None else None
        if isinstance(side, dict):
            for view in ("left", "right"):
                T_cam = side.get(view)
                if T_cam is not None and np.asarray(T_cam).shape == (4, 4):
                    T_cam = np.asarray(T_cam, dtype=np.float64)
                    cams.append((view, T_cam[:3, 3].copy(), T_cam[:3, 2].copy()))
        return cams

    def expected_axis_information_gain(
        self,
        p_cand: np.ndarray,
        R_cand: np.ndarray,
        rel: np.ndarray,
        prior_rot_cov: np.ndarray | None = None,
        part_class: str = "bolt_m24x70",
    ) -> float:
        """Expected Shannon information gain (nats) on the 2D bolt shaft-tilt tangent at (p_cand, R_cand).

        Perspective projection of a bolt of length L at distance d along unit ray u constrains
        2D shaft tilt with Fisher information I_v = (w_v * (L / (2*d))^2 / sigma_angle^2) * B^T (I - u u^T) B.
        """
        p_cand = np.asarray(p_cand, dtype=np.float64)
        R_cand = np.asarray(R_cand, dtype=np.float64)
        rel = np.asarray(rel, dtype=np.float64)
        p_bolt = p_cand + R_cand @ rel[:3, 3]
        axis = R_cand @ rel[:3, :3][:, 0]
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, ref)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(axis, e1)
        B = np.column_stack([e1, e2])  # 3x2 tangent basis perpendicular to shaft axis
        spec_ig = PARTS.get(part_class, {})
        L = float(spec_ig.get("length", spec_ig.get("across_flats", 0.036)))
        # Prior precision on 2D shaft tilt (default conservative 0.25 rad sigma if uninformative).
        if prior_rot_cov is not None and np.asarray(prior_rot_cov).shape == (3, 3):
            cov2 = B.T @ np.asarray(prior_rot_cov, dtype=np.float64) @ B
            cov2 = 0.5 * (cov2 + cov2.T) + 1e-6 * np.eye(2)
            I_prior = np.linalg.inv(cov2)
        else:
            I_prior = np.eye(2) / (0.25**2)
        I_views = np.zeros((2, 2), dtype=np.float64)
        sigma_img_rad = 0.004  # ~2.5 px angular noise at ~600 px focal length
        for view, cam_pos, cam_fwd in self._runtime_camera_poses_world(p_cand, R_cand):
            ray = p_bolt - cam_pos
            dist = float(np.linalg.norm(ray))
            if dist < 0.05:
                continue
            u = ray / dist
            cos_fov = float(np.dot(u, cam_fwd))
            if cos_fov < 0.35:
                continue
            weight = cos_fov
            # Perspective foreshortening / self-occlusion: an end-on view along the shaft axis
            # projects head and tip onto the same pixel (zero visible shaft baseline), whereas a
            # broadside view (axis perpendicular to u) exposes the full length L.
            sin2_axis = max(0.0, 1.0 - float(np.dot(axis, u)) ** 2)
            weight *= sin2_axis
            if weight <= 1e-6:
                continue
            if view != "wrist":
                # Penalize views where the trailing gripper body / arm lies between camera and bolt.
                occl = float(np.dot(-R_cand[:, 2], u))
                if occl > 0.75:
                    continue
                weight *= max(0.1, 1.0 - max(0.0, occl))
            scale = (0.5 * L) / (dist * sigma_img_rad)
            proj = B.T @ (np.eye(3) - np.outer(u, u)) @ B
            I_views += weight * (scale**2) * proj
        _, logdet_post = np.linalg.slogdet(I_prior + I_views)
        _, logdet_prior = np.linalg.slogdet(I_prior)
        return float(max(0.0, 0.5 * (logdet_post - logdet_prior)))

    def _standing_bolt_target(
        self, part: str, yaw_delta: float = 0.0, tray_local_xy: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pinch pose that places the measured held bolt centre at the engine tray-standing pose.

        The measured part-in-tool transform is preserved. yaw_delta rotates the cylindrically
        symmetric standing bolt about world Z without changing its upright axis or target centre.
        Returns (pinch, tool rotation, target centre, part-in-tool transform).
        """
        from scipy.spatial.transform import Rotation

        poses = self.scene_parts()
        Tpart, _cov = self.bolt_pose_world_and_covariance(part)
        _mid, _p_bolt_st = self._resolve_bolt_class_posterior(part, poses)
        if part in poses:
            _obs_mid, Tpart_meas, _scov = poses[part]
            if Tpart is None:
                Tpart = self.part_pose_world(Tpart_meas)
            if _mid is None:
                _mid = _obs_mid
        if _mid is None or _mid not in PARTS or PARTS[_mid].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                _mid = bound_c
            else:
                raise ValueError(f"unresolved bolt class posterior for {part!r} (p_bolt={_p_bolt_st:.3f})")
        Ttool = self.tool_pose_world()
        rel = np.linalg.inv(Ttool) @ Tpart
        Tf = fixture_pose_world(poses)
        tray = FIXTURE_SEATS_LOCAL["tray"]
        spec = PARTS[_mid]
        local_xy = (
            np.asarray(tray["xy"], dtype=np.float64)
            if tray_local_xy is None
            else np.asarray(tray_local_xy, dtype=np.float64)
        )
        centre_height = 0.5 * (float(spec["length"]) + float(spec["head_height"]))
        local_pt = np.array([local_xy[0], local_xy[1], float(tray["floor_z"]) + centre_height, 1.0])
        target_pos = (Tf @ local_pt)[:3]
        rzdelta = Rotation.from_euler("z", float(yaw_delta)).as_matrix()
        Tpt = np.eye(4)
        Tpt[:3, :3] = rzdelta @ Tpart[:3, :3]
        Tpt[:3, 3] = np.asarray(target_pos, dtype=np.float64)
        Ttarget_tool = Tpt @ np.linalg.inv(rel)
        return (
            Ttarget_tool[:3, 3].copy(),
            Ttarget_tool[:3, :3].copy(),
            np.asarray(target_pos, dtype=np.float64),
            rel,
        )

    @staticmethod
    def _upright_pad_yaw_delta(R_tool: np.ndarray, fixture_yaw: float = 0.0) -> float:
        """World-Z yaw aligning the horizontal 65 mm pad-depth axis with the tray's long axis."""
        hz = R_tool[:, 2].copy()
        hz[2] = 0.0
        n = float(np.linalg.norm(hz[:2]))
        if n < 1e-6:
            return 0.0
        hz /= n
        ang = math.atan2(float(hz[1]), float(hz[0]))
        long_yaw = float(fixture_yaw) + math.pi / 2.0
        plus = (long_yaw - ang + math.pi) % (2.0 * math.pi) - math.pi
        minus = (long_yaw + math.pi - ang + math.pi) % (2.0 * math.pi) - math.pi
        return float(plus if abs(plus) <= abs(minus) else minus)

    def upright_axis_tolerance(self, part: str) -> float:
        """Observation-precision bound for judging/correcting the measured bolt shaft axis."""
        _T, cov = self.bolt_pose_world_and_covariance(part)
        if cov is None or not np.asarray(cov).size:
            return math.radians(1.0)
        c = np.asarray(cov, dtype=np.float64)
        if getattr(getattr(self, "sim", None), "provider", None) is not None and c.shape == (6, 6):
            c = self._detail_part_covariance_1sigma(c, "bolt_m24x70")
        # Shaft tilt is changed by rotations about the two axes perpendicular to the shaft. Two
        # sigma is the measurement floor; the engine/CAD upright limit remains the outer bound.
        sigma = math.sqrt(max(float(c[3, 3]), float(c[4, 4]), 0.0))
        return min(UPRIGHT_TILT_RAD, max(math.radians(0.5), 2.0 * sigma))

    def _wrist_cam_to_tcp_cad(self) -> np.ndarray | None:
        """Exact CAD transform T_cam_tcp mapping desired wrist-camera world pose to TCP pose."""
        cached = getattr(self, "_cached_T_cam_tcp", None)
        if cached is not None:
            return cached
        provider = getattr(getattr(self, "sim", None), "provider", None)
        ref = getattr(getattr(provider, "perception", None), "ref", None)
        if ref is None:
            return None
        q0 = np.zeros(6, dtype=np.float64)
        ref.set_joints(q0, 1.0)
        _, Tcam0 = ref.camera("wrist")
        Ttcp0 = ur_ik.fk_tcp(q0).copy()
        Ttcp0[2, 3] += BASE_Z
        T_cam_tcp = np.linalg.inv(np.linalg.inv(Ttcp0) @ np.asarray(Tcam0, dtype=np.float64))
        self._cached_T_cam_tcp = T_cam_tcp
        return T_cam_tcp

    def _associate_bolt_track(
        self, part: str, expected_pos_world: np.ndarray | None, part_class: str | None
    ) -> str | None:
        """Joint Bayesian track association using class posterior and Mahalanobis pose distance."""
        poses = self.scene_parts()
        if expected_pos_world is None or part_class is None:
            return part if part in poses else None
        scene = (
            self.sim.scene()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
            else None
        )
        objs_by_id = {o.id: o for o in scene.objects} if scene is not None else {}
        p_exp = np.asarray(expected_pos_world, dtype=np.float64).reshape(3)
        # Expected placement / post-release dispersion floor derived from CAD bolt half-length.
        spec = PARTS.get(part_class, {})
        half_len = 0.5 * float(spec.get("length", 0.05) + spec.get("head_height", 0.015))
        base_var = (0.5 * half_len) ** 2
        # 99.9% chi-square gate for 2D position (chi2.ppf(0.999, df=2) = 13.8155).
        chi2_gate = 13.8155
        best_id = None
        best_loglik = -float("inf")
        for pid, (m_c, T_c, cov_c) in poses.items():
            if pid == "fixture":
                continue
            obj = objs_by_id.get(pid)
            dist = getattr(obj, "class_distribution", None) if obj is not None else None
            if dist:
                p_cls = float(dist.get(part_class, 0.0))
            else:
                p_cls = 1.0 if m_c == part_class else 0.0
            if p_cls <= 1e-6:
                continue
            p_c = self.part_pose_world(T_c)[:3, 3]
            dxy = p_c[:2] - p_exp[:2]
            cov_xy = np.eye(2, dtype=np.float64) * base_var
            if cov_c is not None and np.asarray(cov_c).shape == (6, 6):
                cov_1s = (
                    self._detail_part_covariance_1sigma(cov_c, part_class)
                    if getattr(getattr(self, "sim", None), "provider", None) is not None
                    else np.asarray(cov_c, dtype=np.float64)
                )
                cov_xy = cov_xy + np.asarray(cov_1s, dtype=np.float64)[:2, :2]
            cov_xy = 0.5 * (cov_xy + cov_xy.T)
            try:
                maha2 = float(dxy @ np.linalg.solve(cov_xy, dxy))
                _, logdet = np.linalg.slogdet(cov_xy)
            except np.linalg.LinAlgError:
                continue
            if maha2 > chi2_gate:
                continue
            loglik = math.log(p_cls) - 0.5 * (maha2 + float(logdet))
            if loglik > best_loglik:
                best_loglik = loglik
                best_id = pid
        if best_id is not None:
            return best_id
        return part if part in poses else None

    def _bolt_axis_event_probabilities(self, part: str, desired_axis: np.ndarray) -> dict:
        """Compute posterior event probabilities over the full pose mixture and covariance.

        Evaluates:
        - `p_upright`: P(angle(axis, desired_axis) <= UPRIGHT_TILT_RAD)
        - `p_head_forward`: P(dot(axis, MAP_axis) > 0)
        Never defaults to certainty when a camera provider is active and covariance is missing.
        """
        from scipy.spatial.transform import Rotation

        desired = np.asarray(desired_axis, dtype=np.float64).reshape(3)
        desired /= max(float(np.linalg.norm(desired)), 1e-9)
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        scene = (
            self.sim.scene()
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "scene")
            else None
        )
        poses = object_poses(scene) if scene is not None else self.scene_parts()
        if part not in poses:
            return {
                "observed": False,
                "p_upright": 0.0,
                "p_head_forward": 0.5,
                "map_tilt": math.pi,
                "axis_sigma": math.pi,
            }

        _mid, T_raw, cov_raw = poses[part]
        T_map = self.part_pose_world(T_raw)
        a_map = T_map[:3, 0] / max(float(np.linalg.norm(T_map[:3, 0])), 1e-9)
        map_tilt = math.acos(max(-1.0, min(1.0, float(np.dot(a_map, desired)))))

        obj = next((o for o in scene.objects if o.id == part), None) if scene is not None else None
        n_views_obj = len(getattr(obj, "views", None) or ("left", "right")) if obj is not None else 2
        raw_modes = [
            m for m in (getattr(obj, "pose_modes", None) or ()) if m.get("support", "table") == "table"
        ]
        components: list[tuple[float, np.ndarray, np.ndarray | None]] = []
        if raw_modes:
            w_tot = sum(max(float(m.get("weight", 0.0)), 0.0) for m in raw_modes)
            for m in raw_modes:
                wm = max(float(m.get("weight", 0.0)), 0.0) / max(w_tot, 1e-12)
                Tm = self.part_pose_world(np.asarray(m["pose"], dtype=np.float64))
                # Use the exact 1-sigma Gaussian covariance (removing the 99.9% conformal
                # collision-tail multiplier from measurement.json) for calibrated event integration.
                Cgm = m.get("gaussian_covariance")
                if Cgm is not None:
                    Cm_arr = np.asarray(Cgm, dtype=np.float64)
                else:
                    Cm = m.get("covariance")
                    Cm_arr = np.asarray(Cm, dtype=np.float64) if Cm is not None else None
                    if has_provider and Cm_arr is not None:
                        shared_m = m.get("shared_covariance")
                        Cm_arr = self._detail_part_covariance_1sigma(
                            Cm_arr,
                            _mid,
                            n_views=n_views_obj,
                            shared=(np.asarray(shared_m, dtype=np.float64) if shared_m is not None else None),
                        )
                components.append((wm, Tm, Cm_arr))
        else:
            Cm_arr = np.asarray(cov_raw, dtype=np.float64) if cov_raw is not None else None
            if has_provider and Cm_arr is not None:
                Cm_arr = self._detail_part_covariance_1sigma(Cm_arr, _mid, n_views=n_views_obj)
            components.append((1.0, T_map, Cm_arr))

        # Calibrated measurement.json covariances include the collision-tail multiplier (~5-6x);
        # convert back to 1-sigma only via the actual published scale when available, or integrate
        # directly with unscented sigma points on the 2D tangent plane of the bolt axis.
        p_upright = 0.0
        p_head_fwd = 0.0
        rot_var_total = 0.0
        for wm, Tm, Cm in components:
            ax_m = Tm[:3, 0] / max(float(np.linalg.norm(Tm[:3, 0])), 1e-9)
            # Least-aligned Cartesian basis (no arbitrary cutoff).
            alt = np.eye(3)[int(np.argmin(np.abs(ax_m)))]
            e1 = np.cross(ax_m, alt)
            e1 /= max(float(np.linalg.norm(e1)), 1e-9)
            e2 = np.cross(ax_m, e1)
            B = np.column_stack([e1, e2])
            if Cm is None or Cm.shape != (6, 6):
                if has_provider:
                    # Missing covariance under a camera provider is unknown uncertainty, never certainty.
                    p_upright += wm * 0.5
                    p_head_fwd += wm * 0.5
                    rot_var_total += wm * (math.pi / 2.0) ** 2
                else:
                    t_m = math.acos(max(-1.0, min(1.0, float(np.dot(ax_m, desired)))))
                    p_upright += wm * (1.0 if t_m <= UPRIGHT_TILT_RAD else 0.0)
                    p_head_fwd += wm * (1.0 if float(np.dot(ax_m, a_map)) > 0.0 else 0.0)
                continue
            C_rot = 0.5 * (Cm[3:6, 3:6] + Cm[3:6, 3:6].T)
            C_ax = B.T @ C_rot @ B
            C_ax = 0.5 * (C_ax + C_ax.T)
            eigvals, eigvecs = np.linalg.eigh(C_ax)
            eigvals = np.maximum(eigvals, 0.0)
            rot_var_total += wm * float(np.max(eigvals))
            if float(np.max(eigvals)) <= 1e-12:
                t_m = math.acos(max(-1.0, min(1.0, float(np.dot(ax_m, desired)))))
                p_upright += wm * (1.0 if t_m <= UPRIGHT_TILT_RAD else 0.0)
                p_head_fwd += wm * (1.0 if float(np.dot(ax_m, a_map)) > 0.0 else 0.0)
                continue
            # Quasi-Monte-Carlo 2D tangent-plane Gaussian integration (64 Halton normal samples).
            L2 = eigvecs * np.sqrt(eigvals)[None, :]
            z2_qmc = _halton_normal_samples(2, 64)
            up_hits = 0
            hf_hits = 0
            for z_row in z2_qmc:
                d2 = L2 @ z_row
                rotvec = B @ d2
                ax_s = Rotation.from_rotvec(rotvec).as_matrix() @ ax_m
                t_s = math.acos(max(-1.0, min(1.0, float(np.dot(ax_s, desired)))))
                if t_s <= UPRIGHT_TILT_RAD:
                    up_hits += 1
                if float(np.dot(ax_s, a_map)) > 0.0:
                    hf_hits += 1
            p_upright += wm * (float(up_hits) / float(len(z2_qmc)))
            p_head_fwd += wm * (float(hf_hits) / float(len(z2_qmc)))

        return {
            "observed": True,
            "p_upright": float(max(0.0, min(1.0, p_upright))),
            "p_head_forward": float(max(0.0, min(1.0, p_head_fwd))),
            "map_tilt": float(map_tilt),
            "axis_sigma": float(math.sqrt(max(rot_var_total, 0.0))),
        }

    def observe_bolt_axis_with_wrist(
        self,
        part: str,
        target_pos: np.ndarray,
        part_class: str,
        *,
        expected_axis: np.ndarray | None = None,
        prior_rot_cov: np.ndarray | None = None,
        elev_range: tuple[float, float] | None = None,
        az_range: tuple[float, float] | None = None,
    ) -> dict:
        """Active perception action: select the reachable, chance-feasible wrist viewpoint
        maximizing expected task-information gain minus joint-travel cost using calibrated optics."""
        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        T_cam_tcp = self._wrist_cam_to_tcp_cad()
        if T_cam_tcp is None or getattr(self, "sim", None) is None or not hasattr(self.sim, "q"):
            return {
                "part": part,
                "primitive": "observe_bolt_axis_with_wrist",
                "ok": False,
                "failure": "no camera provider",
            }
        poses = self.scene_parts()
        if "fixture" not in poses:
            return {
                "part": part,
                "primitive": "observe_bolt_axis_with_wrist",
                "ok": False,
                "failure": "fixture unobserved",
            }
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        n_table, _ = tplane
        n_hat = n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        ax_ref = (
            -n_hat
            if expected_axis is None
            else np.asarray(expected_axis, dtype=np.float64) / max(float(np.linalg.norm(expected_axis)), 1e-9)
        )
        p_target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        q_cur = self.sim.q()
        spec = PARTS.get(part_class, {})
        L = float(spec.get("length", spec.get("across_flats", 0.036)))
        head_h = float(spec.get("head_height", spec.get("thickness", 0.020)))
        bolt_half_len = 0.5 * (L + head_h)
        bolt_radius = 0.5 * float(spec.get("across_flats", spec.get("outer_diameter", 0.036)))

        # Least-aligned Cartesian basis around ax_ref (no angular threshold switch).
        ref_v = np.eye(3)[int(np.argmin(np.abs(ax_ref)))]
        e1 = np.cross(ax_ref, ref_v)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(ax_ref, e1)
        B = np.column_stack([e1, e2])
        if prior_rot_cov is not None and np.asarray(prior_rot_cov).shape == (3, 3):
            cov2 = B.T @ np.asarray(prior_rot_cov, dtype=np.float64) @ B
            cov2 = 0.5 * (cov2 + cov2.T) + float(np.finfo(np.float32).eps) * np.eye(2)
            I_prior = np.linalg.inv(cov2)
        else:
            # Haar-uniform SO(3) tangent variance per axis: (pi^2 / 3 + 2) / 3.
            haar_var = (math.pi**2 / 3.0 + 2.0) / 3.0
            I_prior = np.eye(2) / haar_var
        _, logdet_prior = np.linalg.slogdet(I_prior)

        # Calibrated intrinsics & online-localised side cameras (never nominal or truth).
        provider = getattr(self.sim, "provider", None)
        cal = getattr(provider, "calibration", None)
        side = getattr(cal, "side", None) if cal is not None else None
        side_cams = []
        if isinstance(side, dict):
            for vname in ("left", "right"):
                T_s = side.get(vname)
                if T_s is not None and np.asarray(T_s).shape == (4, 4):
                    T_s = np.asarray(T_s, dtype=np.float64)
                    side_cams.append((vname, T_s[:3, 3].copy(), T_s[:3, 2].copy()))

        # Derive optimal camera standoff & angular pixel noise from calibrated wrist camera K and edge model.
        last_scene = getattr(provider, "last_scene", None)
        cams_meta = getattr(last_scene, "cameras", None) or {}
        wrist_meta = cams_meta.get("wrist")
        if wrist_meta is not None and "K" in wrist_meta:
            K_w = np.asarray(wrist_meta["K"], dtype=np.float64)
            f_px = math.sqrt(max(float(K_w[0, 0] * K_w[1, 1]), 1.0))
            h_px = max(2.0 * float(K_w[1, 2]), 1.0)
            cos_half_fov = f_px / math.hypot(f_px, 0.5 * h_px)
        else:
            f_px = 500.0
            h_px = 360.0
            cos_half_fov = f_px / math.hypot(f_px, 0.5 * h_px)
        edge_sigma_px = (
            float(
                getattr(
                    getattr(getattr(provider, "perception", None), "objects", None), "edge", None
                ).sigma_px
            )
            if (
                getattr(getattr(getattr(provider, "perception", None), "objects", None), "edge", None)
                is not None
            )
            else 1.5
        )
        sigma_img_rad = edge_sigma_px / f_px
        # Distance where the part occupies ~35% of vertical FOV, bounded below by wrist-camera-to-tip
        # standoff + table clearance (~0.26 m) so small parts never push the gripper into the table.
        d_opt = max(0.26, 2.5 * bolt_half_len, (L + head_h) * f_px / (0.35 * h_px))
        # Minimum tray-rim elevation angle from fixture CAD (wall height over half tray width).
        tray_spec = FIXTURE_SEATS_LOCAL.get("tray", {})
        rim_h = max(0.0, float(tray_spec.get("top_z", 0.022)) - float(tray_spec.get("floor_z", 0.0)))
        tray_half_w = max(0.03, 0.5 * float(tray_spec.get("width", 0.09)))
        min_elev_rad = math.atan2(rim_h, tray_half_w) + math.radians(15.0)
        elev_lo, elev_hi = elev_range if elev_range is not None else (min_elev_rad, math.radians(70.0))
        az_lo, az_hi = az_range if az_range is not None else (0.0, 2.0 * math.pi)
        elev_grid = np.linspace(elev_lo, elev_hi, 4)
        az_grid = np.linspace(
            az_lo, az_hi, 8 if (az_hi - az_lo) > math.pi else 5, endpoint=(az_hi - az_lo) < 1.99 * math.pi
        )
        dist_grid = (0.85 * d_opt, d_opt, 1.15 * d_opt)
        # CAD fixture boxes for exact ray-box occlusion checks against the tray rim.
        fixture_boxes = getattr(getattr(provider, "perception", None), "fixture_boxes", None) or ()
        fpose_inv = np.linalg.inv(fpose)

        def _ray_clear_of_fixture(p0_w: np.ndarray, p1_w: np.ndarray) -> bool:
            if not fixture_boxes:
                return True
            p0_l = (fpose_inv[:3, :3] @ p0_w) + fpose_inv[:3, 3]
            p1_l = (fpose_inv[:3, :3] @ p1_w) + fpose_inv[:3, 3]
            d_l = p1_l - p0_l
            for lo, hi in fixture_boxes:
                tmin, tmax = 0.0, 1.0
                hit = True
                for axis_i in range(3):
                    if abs(float(d_l[axis_i])) <= 1e-12:
                        if p0_l[axis_i] < lo[axis_i] or p0_l[axis_i] > hi[axis_i]:
                            hit = False
                            break
                    else:
                        t1 = (lo[axis_i] - p0_l[axis_i]) / d_l[axis_i]
                        t2 = (hi[axis_i] - p0_l[axis_i]) / d_l[axis_i]
                        if t1 > t2:
                            t1, t2 = t2, t1
                        tmin = max(tmin, t1)
                        tmax = min(tmax, t2)
                        if tmax < tmin:
                            hit = False
                            break
                if hit and 1e-3 < tmin < 0.99:
                    return False
            return True

        # Bolt endpoint CAD points in world frame for exact ray visibility scoring.
        p_head_est = p_target + bolt_half_len * ax_ref
        p_tip_est = p_target - bolt_half_len * ax_ref
        # Minimum TCP-to-bolt clearance from CAD bolt bounding sphere + gripper pad half-length.
        min_pinch_bolt_clr = bolt_half_len + PAD_HALF_WIDTH_Y

        candidates = []
        for el in elev_grid:
            for az in az_grid:
                for dist_cam in dist_grid:
                    d_vec = np.array(
                        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
                        dtype=np.float64,
                    )
                    p_cam_w = p_target + dist_cam * d_vec
                    if p_cam_w[2] < self.table_z_at(p_cam_w[:2]) + bolt_half_len + 0.05:
                        continue
                    z_cam = -d_vec / max(float(np.linalg.norm(d_vec)), 1e-9)
                    up_w = np.eye(3)[int(np.argmin(np.abs(z_cam)))]
                    x_cam = np.cross(z_cam, up_w)
                    x_cam /= max(float(np.linalg.norm(x_cam)), 1e-9)
                    y_cam = np.cross(z_cam, x_cam)
                    T_cam_w = np.eye(4)
                    T_cam_w[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
                    T_cam_w[:3, 3] = p_cam_w
                    T_tcp_b = T_cam_w @ T_cam_tcp
                    T_tcp_b[2, 3] -= BASE_Z
                    sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp_b), q_cur)
                    q_best = None
                    cl_best = -1.0
                    open_gap_obs = gap_for_g2f_cmd(1.0)
                    for q_c in sols:
                        if not robot_limits_ok(q_c):
                            continue
                        p_pinch_c = self.pinch_pos_for_q(q_c)
                        if float(np.linalg.norm(p_pinch_c - p_target)) < min_pinch_bolt_clr:
                            continue
                        if float(np.linalg.norm(p_pinch_c - p_head_est)) < bolt_radius + PAD_HALF_WIDTH_Y:
                            continue
                        pen_c, _ = mujoco_fixture_robot_penetration(
                            q_c, fpose, 1.0, table_plane=tplane, check_self=True
                        )
                        if pen_c < 0.0:
                            continue
                        R_pinch_c = self.tool_rotation_for_q(q_c)
                        cl_c, _ = swept_fixture_clearance(
                            p_pinch_c,
                            R_pinch_c,
                            p_pinch_c,
                            R_pinch_c,
                            fx,
                            fyaw,
                            open_gap_obs,
                            fixture_pose=fpose,
                            table_plane=tplane,
                        )
                        if cl_c < 0.025:
                            continue
                        q_best = q_c
                        cl_best = float(cl_c)
                        break
                    if q_best is None:
                        continue
                    # Expected Fisher information gain using calibrated optics & CAD ray visibility.
                    I_views = np.zeros((2, 2), dtype=np.float64)
                    for _vname, cpos, cfwd in [("wrist", p_cam_w, z_cam), *side_cams]:
                        ray = p_target - cpos
                        dist = float(np.linalg.norm(ray))
                        if dist <= bolt_half_len:
                            continue
                        u = ray / dist
                        cos_fov = float(np.dot(u, cfwd))
                        if cos_fov < cos_half_fov:
                            continue
                        vis_frac = 0.5 * (
                            float(_ray_clear_of_fixture(cpos, p_head_est))
                            + float(_ray_clear_of_fixture(cpos, p_tip_est))
                        )
                        sin2_ax = max(0.0, 1.0 - float(np.dot(ax_ref, u)) ** 2)
                        w_v = cos_fov * sin2_ax * vis_frac
                        if w_v <= 1e-6:
                            continue
                        sc = (0.5 * L) / (dist * sigma_img_rad)
                        I_views += w_v * (sc**2) * (B.T @ (np.eye(3) - np.outer(u, u)) @ B)
                    _, logdet_post = np.linalg.slogdet(I_prior + I_views)
                    ig_nats = float(max(0.0, 0.5 * (logdet_post - logdet_prior)))
                    travel_s = float(np.linalg.norm(q_best - q_cur)) / ROTATION_RATE_RAD_S
                    # Objective: prefer viewpoints with >= 35 mm fixture clearance so the next
                    # manipulation move never traps at t=0.0, then maximize info value minus travel.
                    score = ig_nats - 0.5 * travel_s
                    candidates.append(
                        (
                            cl_best >= 0.035,
                            score,
                            ig_nats,
                            math.degrees(el),
                            math.degrees(az),
                            dist_cam,
                            q_best,
                        )
                    )

        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        fixture_cov = poses["fixture"][2]
        chosen = None
        for _wide_cl, _score, ig_nats, elev_deg, az_deg, dist_cam, q_cand in candidates:
            if any(
                mujoco_fixture_robot_penetration(
                    q_cur + s_wp * (q_cand - q_cur), fpose, 1.0, table_plane=tplane, check_self=True
                )[0]
                < 0.0
                for s_wp in (0.2, 0.4, 0.6, 0.8, 1.0)
            ):
                continue
            ch = self._joint_path_chance_clearance(
                q_cur,
                q_cand,
                1.0,
                fx,
                fyaw,
                covariance=fixture_cov,
                fixture_pose=fpose,
                table_plane=tplane,
                n_segments=6,
            )
            if ch["feasible"]:
                chosen = (ig_nats, elev_deg, az_deg, dist_cam, q_cand)
                break
        if chosen is None:
            ev = {
                "part": part,
                "primitive": "observe_bolt_axis_with_wrist",
                "ok": False,
                "candidate_count": len(candidates),
                "failure": "no chance-feasible observation viewpoint",
            }
            self.events.append(ev)
            return ev
        ig_nats, elev_deg, az_deg, dist_cam, q_cand = chosen
        move = self.move_to_q_checked(q_cand, 1.0, q_tol=0.015, n_segments=8)
        if not move.ok:
            ev = {
                "part": part,
                "primitive": "observe_bolt_axis_with_wrist",
                "ok": False,
                "info_gain": ig_nats,
                "elev_deg": elev_deg,
                "az_deg": az_deg,
                "dist": dist_cam,
                "failure": f"observe move failed: {move.reason}",
            }
            self.events.append(ev)
            return ev
        if provider is not None and hasattr(provider, "invalidate_table_cache"):
            provider.invalidate_table_cache()
        fresh = self._wait_for_observation_after(self._sim_time() + 1e-9)
        reassoc_after = self._associate_bolt_track(part, p_target, part_class) or part
        ev = {
            "part": part,
            "primitive": "observe_bolt_axis_with_wrist",
            "ok": bool(fresh),
            "info_gain": ig_nats,
            "elev_deg": elev_deg,
            "az_deg": az_deg,
            "dist": dist_cam,
            "after": self._bolt_axis_event_probabilities(reassoc_after, ax_ref),
        }
        self.events.append(ev)
        return ev

    def measure_bolt_upright_in_tray_with_wrist(self, target_pos: np.ndarray, mid: str) -> dict | None:
        """Evaluate bolt-in-tray CAD hypotheses (head-down, head-up, fallen, empty) directly on fresh views."""
        provider = getattr(getattr(self, "sim", None), "provider", None)
        perc = getattr(provider, "perception", None) if provider is not None else None
        wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
        hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
        poses = self.scene_parts()
        if (
            perc is None
            or wframe is None
            or hmaps is None
            or mid not in perc.objects.cad
            or "fixture" not in poses
        ):
            return None
        from scipy.spatial.transform import Rotation

        fpose_v = fixture_pose_world(poses)
        tgt_xy = np.asarray(target_pos, dtype=np.float64)[:2]
        self_pids = {
            pid
            for pid, (_m_c, T_c, _cov_c) in poses.items()
            if pid != "fixture" and float(np.linalg.norm(self.part_pose_world(T_c)[:2, 3] - tgt_xy)) < 0.04
        }
        evs, arm_masks_full = self._verification_view_evidences(
            fpose_v, provider, perc, wframe, hmaps, exclude_pids=self_pids
        )
        verts = perc.objects.cad[mid][0]
        spec = PARTS[mid]
        L = float(spec["length"])
        hh = float(spec["head_height"])
        af = float(spec["across_flats"])
        floor_z = float(FIXTURE_SEATS_LOCAL["tray"]["floor_z"])
        loc_target = (np.linalg.inv(fpose_v) @ np.r_[np.asarray(target_pos, dtype=np.float64), 1.0])[:3]
        x_lo, x_hi = -0.121 + 0.5 * af, -0.026 - 0.5 * af
        if x_lo > x_hi:
            x_lo = x_hi = -0.0735
        y_lo, y_hi = -0.111 + 0.5 * af, 0.111 - 0.5 * af
        x0 = float(np.clip(loc_target[0], x_lo, x_hi))
        y0 = float(np.clip(loc_target[1], y_lo, y_hi))

        def _pose_loc(R_loc: np.ndarray, xyz_loc: np.ndarray) -> np.ndarray:
            T_l = np.eye(4)
            T_l[:3, :3] = R_loc
            T_l[:3, 3] = xyz_loc
            return fpose_v @ T_l

        cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
        R_hd = Rotation.from_euler("y", math.pi / 2.0).as_matrix()
        z_hd = floor_z + 0.5 * (L + hh)
        xs_hd = sorted(
            {float(np.clip(x0 + dx, x_lo, x_hi)) for dx in (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)}
        )
        ys_hd = sorted(
            {float(np.clip(y0 + dy, y_lo, y_hi)) for dy in (-0.032, -0.020, -0.010, 0.0, 0.010, 0.020, 0.032)}
        )
        for x_c in xs_hd:
            for y_c in ys_hd:
                cands.append(("upright_head_down", _pose_loc(R_hd, np.array([x_c, y_c, z_hd]))))

        R_hu = Rotation.from_euler("y", -math.pi / 2.0).as_matrix()
        xs_hu = sorted({float(np.clip(x0 + dx, x_lo, x_hi)) for dx in (-0.010, 0.0, 0.010)})
        ys_hu = sorted({float(np.clip(y0 + dy, y_lo, y_hi)) for dy in (-0.015, 0.0, 0.015)})
        for x_c in xs_hu:
            for y_c in ys_hu:
                cands.append(("upright_head_up", _pose_loc(R_hu, np.array([x_c, y_c, z_hd]))))

        roi_lying: list[np.ndarray] = []
        for az_i in range(8):
            R_ly = Rotation.from_euler("z", math.radians(az_i * 45.0)).as_matrix()
            z_ly = floor_z - float(np.min((verts @ R_ly.T)[:, 2]))
            if az_i % 2 == 0:
                roi_lying.append(_pose_loc(R_ly, np.array([x0, y0, z_ly])))
            for dx in (-0.012, 0.0, 0.012):
                for dy in (-0.020, 0.0, 0.020):
                    x_c = float(np.clip(x0 + dx, -0.121, -0.026))
                    y_c = float(np.clip(y0 + dy, -0.115, 0.115))
                    cands.append(("fallen", _pose_loc(R_ly, np.array([x_c, y_c, z_ly]))))

        for tilt_deg in (28.0, 55.0):
            for az_i in range(8):
                R_ln = (
                    Rotation.from_euler("z", math.radians(az_i * 45.0)).as_matrix()
                    @ Rotation.from_euler("y", math.radians(90.0 - tilt_deg)).as_matrix()
                )
                z_ln = floor_z - float(np.min((verts @ R_ln.T)[:, 2]))
                cands.append(("fallen", _pose_loc(R_ln, np.array([x0, y0, z_ln]))))

        roi_poses = [_pose_loc(R_hd, np.array([x0, y0, z_hd])), *roi_lying]
        rois, rays_roi, visible_fn = self._build_verification_rois(verts, evs, arm_masks_full, roi_poses)

        sc_by_cat = {"upright_head_down": -1e9, "upright_head_up": -1e9, "fallen": -1e9, "empty": -1e9}
        best_sc, best_cat, best_T = float("-inf"), "empty", None
        for cat, T_c in cands:
            tot = self._score_multiview_cad(verts, T_c, evs, rois, rays_roi, visible_fn)
            sc_by_cat[cat] = max(sc_by_cat[cat], tot)
            if tot > best_sc:
                best_sc, best_cat, best_T = tot, cat, T_c

        max_cat_sc = max(sc_by_cat.values())
        w_cat = {cat: math.exp((sc_by_cat[cat] - max_cat_sc) / 0.08) for cat in sc_by_cat}
        p_up = float(w_cat["upright_head_down"] / max(sum(w_cat.values()), 1e-12))
        if best_cat != "upright_head_down":
            p_up = min(p_up, 0.49)
        return {
            "best_tag": best_cat,
            "best_T": best_T,
            "p_upright": p_up,
            "sc_hd": float(sc_by_cat["upright_head_down"]),
            "best_sc": float(best_sc),
        }

    def observe_continuous_upright(
        self,
        part: str,
        seconds: float = 2.0,
        target_pos: np.ndarray | None = None,
        part_class: str | None = None,
    ) -> dict:
        """Observe `seconds` of sustained upright, settled support under the pose & motion posterior."""
        n_table, _d_table = self.table_plane_world()
        desired = -n_table / max(float(np.linalg.norm(n_table)), 1e-9)
        active_obs_ev = None
        # Expected task-loss parameters (in seconds): false-certify fails the episode (~120 s),
        # re-standing costs ~25 s, an active wrist view costs ~5 s.
        c_false_certify = 120.0
        c_restand = 25.0
        c_view = 5.0
        p_certify_req = 1.0 - c_restand / c_false_certify  # ~0.792
        p_reject_req = 1.0 - c_view / c_restand  # 0.800

        obs_part = part
        has_provider = getattr(getattr(self, "sim", None), "provider", None) is not None
        if target_pos is not None and part_class is not None and has_provider:
            reassoc = self._associate_bolt_track(obs_part, target_pos, part_class)
            if reassoc is not None:
                obs_part = reassoc
            ev0 = self._bolt_axis_event_probabilities(obs_part, desired)
            # Take an active wrist view when the upright axis is unconfirmed or unobserved.
            if (not ev0["observed"]) or (ev0["p_upright"] < p_certify_req):
                _T_p, cov_p = self.bolt_pose_world_and_covariance(obs_part)
                rot_cov_p = (
                    cov_p[3:6, 3:6] if cov_p is not None and np.asarray(cov_p).shape == (6, 6) else None
                )
                active_obs_ev = self.observe_bolt_axis_with_wrist(
                    obs_part,
                    target_pos,
                    part_class,
                    expected_axis=desired,
                    prior_rot_cov=rot_cov_p,
                    elev_range=(math.radians(48.0), math.radians(75.0)),
                    az_range=(0.0, 2.0 * math.pi),
                )

        window_start = self._sim_time()
        max_window = max(6.0 * float(seconds), float(seconds) + 2.0)
        upright_start = None
        non_upright_start = None
        last_obs_time = None
        last_pos = None
        last_pos_cov = None
        samples = 0
        reset_count = 0
        max_speed = 0.0

        while not self.out_of_time():
            if upright_start is None and (self._sim_time() - window_start) >= max_window:
                return {
                    "ok": False,
                    "observed_seconds": 0.0,
                    "sample_count": samples,
                    "reset_count": reset_count,
                    "tilt_tolerance": UPRIGHT_TILT_RAD,
                    "max_speed": max_speed,
                    "active_observation": active_obs_ev,
                    "failure": "upright not observed within window",
                }
            poses = self.scene_parts()
            obs_time = (
                float(self.sim.observation_time())
                if hasattr(self.sim, "observation_time")
                else self._sim_time()
            )
            if last_obs_time is None or obs_time > last_obs_time:
                if target_pos is not None and part_class is not None and has_provider:
                    reassoc = self._associate_bolt_track(obs_part, target_pos, part_class)
                    if reassoc is not None and reassoc != obs_part:
                        obs_part = reassoc
                        last_pos = None
                        last_pos_cov = None
                pose_ok = obs_part in poses
                T = pos = pos_cov = p_up = tilt = None
                if pose_ok:
                    ev_s = self._bolt_axis_event_probabilities(obs_part, desired)
                    T = self.part_pose_world(poses[obs_part][1])
                    pos = T[:3, 3].copy()
                    cov = poses[obs_part][2]
                    pos_cov = (
                        np.asarray(cov, dtype=np.float64)[:3, :3]
                        if cov is not None and np.asarray(cov).shape == (6, 6)
                        else np.zeros((3, 3), dtype=np.float64)
                    )
                    p_up = ev_s["p_upright"]
                    tilt = ev_s["map_tilt"]
                if (
                    target_pos is not None
                    and part_class is not None
                    and has_provider
                    and ((not pose_ok) or p_up < p_certify_req)
                ):
                    tray_m = self.measure_bolt_upright_in_tray_with_wrist(target_pos, part_class)
                    if tray_m is not None and tray_m["best_T"] is not None:
                        T = tray_m["best_T"]
                        pos = T[:3, 3].copy()
                        pos_cov = np.diag([0.008**2, 0.012**2, 0.006**2])
                        p_up = float(tray_m["p_upright"])
                        tilt = float(math.acos(np.clip(float(np.dot(T[:3, 0], desired)), -1.0, 1.0)))
                        pose_ok = True
                if not pose_ok:
                    upright_start = None
                    non_upright_start = None
                    reset_count += 1
                else:
                    dt = max(obs_time - last_obs_time, 1e-9) if last_obs_time is not None else 0.0
                    speed = (
                        float(np.linalg.norm(pos - last_pos) / dt) if last_pos is not None and dt > 0 else 0.0
                    )
                    max_speed = max(max_speed, speed)
                    # Posterior settling test: velocity difference relative to combined position
                    # covariance Sigma_v = (Sigma_p(t) + Sigma_p(t-1)) / dt^2 plus physical resting
                    # velocity scale (chi2.ppf(0.999, df=3) = 16.266).
                    if last_pos is not None and dt > 0.0:
                        v_hat = (pos - last_pos) / dt
                        v_rest_var = (0.002**2) / 3.0
                        Sigma_v = (pos_cov + (last_pos_cov if last_pos_cov is not None else pos_cov)) / (
                            dt**2
                        )
                        Sigma_v = 0.5 * (Sigma_v + Sigma_v.T) + v_rest_var * np.eye(3)
                        v_maha2 = float(v_hat @ np.linalg.solve(Sigma_v, v_hat))
                        settled = v_maha2 <= 16.266
                    else:
                        settled = True

                    if p_up >= p_certify_req and settled:
                        non_upright_start = None
                        if upright_start is None:
                            upright_start = obs_time
                        samples += 1
                        if samples >= 2 and obs_time - upright_start >= seconds:
                            return {
                                "ok": True,
                                "observed_seconds": obs_time - upright_start,
                                "sample_count": samples,
                                "reset_count": reset_count,
                                "tilt_tolerance": UPRIGHT_TILT_RAD,
                                "final_tilt": tilt,
                                "p_upright": p_up,
                                "max_speed": max_speed,
                                "settled_pose": pos.tolist(),
                                "settled_axis": T[:3, 0].tolist(),
                                "active_observation": active_obs_ev,
                            }
                    else:
                        upright_start = None
                        reset_count += 1
                        if (1.0 - p_up) >= p_reject_req and settled:
                            if non_upright_start is None:
                                non_upright_start = obs_time
                            elif obs_time - non_upright_start >= seconds:
                                return {
                                    "ok": False,
                                    "observed_seconds": 0.0,
                                    "sample_count": samples,
                                    "reset_count": reset_count,
                                    "tilt_tolerance": UPRIGHT_TILT_RAD,
                                    "final_tilt": tilt,
                                    "p_upright": p_up,
                                    "max_speed": max_speed,
                                    "settled_pose": pos.tolist(),
                                    "settled_axis": T[:3, 0].tolist(),
                                    "active_observation": active_obs_ev,
                                    "failure": "bolt settled non-upright under pose posterior",
                                }
                        else:
                            non_upright_start = None
                    last_pos = pos
                    last_pos_cov = pos_cov
                last_obs_time = obs_time
            self.sim.hold(1.0, self.sim.PERIOD)
        return {
            "ok": False,
            "observed_seconds": 0.0,
            "sample_count": samples,
            "reset_count": reset_count,
            "tilt_tolerance": UPRIGHT_TILT_RAD,
            "max_speed": max_speed,
            "active_observation": active_obs_ev,
            "failure": "budget or protective stop before continuous observation",
        }

    def stand_bolt_in_tray(self, part: str, rebind_fn=None) -> dict:
        """Lift a lying bolt, reorient it head-down, release it in the tray, and verify standing.

        Every contact-critical pose is measured through the perception scene. The vertical axis is
        the measured bolt local +X axis; standing means that axis points downward. The tray target
        is the engine seat definition, while success is the engine's own settled goal check.
        """
        from scipy.spatial.transform import Rotation

        out = {"part": part, "primitive": "stand_bolt_in_tray", "ok": False}
        pick = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn)
        part = pick.get("part", part)
        out["part"] = part
        out["pick"] = pick
        if not pick.get("ok"):
            out["failure"] = "pick failed"
            self.events.append(out)
            return out

        close = float(pick.get("close_cmd", self.sim.gripper()))
        tr_stand = getattr(self, "grasp_tracking", {}).get(part)
        if tr_stand is not None:
            tr_stand["active"] = True
            tr_stand["motion_start_time"] = self._sim_time()
        poses = self.scene_parts()
        mid, p_bolt_s = self._resolve_bolt_class_posterior(part, poses)
        if mid is None or mid not in PARTS or PARTS[mid].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                mid = bound_c
            else:
                if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                    self.release_held_for_regrasp(part)
                out["failure"] = f"unresolved bolt class posterior ({p_bolt_s:.3f})"
                self.events.append(out)
                return out
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_table, _d_table = tplane
        desired = -n_table / max(float(np.linalg.norm(n_table)), 1e-9)

        # If fixture proximity forced a straight-down (pitch=0) pick, rotating the bolt head-down
        # leaves tool +Z nearly horizontal (dot(tool_z, -n_table) < 0.25), driving wrist_1/wrist_2
        # into the tabletop at the tray. Stage the bolt once onto clear open tabletop oriented so a
        # CAD-verified 30 deg pitched regrasp clears both the fixture and the tray descent.
        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        Tbolt_chk, _ = self.bolt_pose_world_and_covariance(part)
        axis_chk = (
            Tbolt_chk[:3, 0] / max(float(np.linalg.norm(Tbolt_chk[:3, 0])), 1e-9)
            if Tbolt_chk is not None
            else self.bolt_axis_world(part)
        )
        R_chk = self.current_tool_rotation()
        corr_chk, _ = Rotation.align_vectors([desired], [axis_chk])
        R_al_chk = corr_chk.as_matrix() @ R_chk
        if (
            float(np.dot(R_al_chk[:, 2], desired)) < 0.25
            and fpose is not None
            and hasattr(getattr(self, "sim", None), "q")
            and part in poses
        ):
            width_st = float(PARTS[mid]["across_flats"])
            preopen_st, fixture_cov_st = g2f_cmd_for_gap(width_st + 0.024), poses["fixture"][2]
            p_cur_st, q_cur_st = self.pinch_pos_world(), self.sim.q()
            other_xys = [
                self._world_pos(T_o)[:2]
                for oid, (_m_o, T_o, _c_o) in poses.items()
                if oid not in (part, "fixture")
            ]
            axis_cur_xy = np.array([axis_chk[0], axis_chk[1], 0.0], dtype=np.float64)
            axis_cur_xy = (
                axis_cur_xy / max(float(np.linalg.norm(axis_cur_xy)), 1e-6)
                if float(np.linalg.norm(axis_cur_xy)) > 1e-6
                else np.array([1.0, 0.0, 0.0])
            )
            cur_shaft_yaw, best_stage = math.atan2(float(axis_cur_xy[1]), float(axis_cur_xy[0])), None
            for sx in (0.45, 0.52, 0.58, 0.65):
                for sy in (-0.28, -0.22, -0.15, 0.0, 0.15, 0.22, 0.28):
                    sxy = np.array([sx, sy], dtype=np.float64)
                    dist_fx = float(np.linalg.norm(sxy - fx))
                    if dist_fx < 0.28:
                        continue
                    min_other = min((float(np.linalg.norm(sxy - oxy)) for oxy in other_xys), default=1.0)
                    if min_other < 0.14:
                        continue
                    hz_st = self.table_z_at(sxy) + 0.5 * width_st
                    head_st = np.array([sx, sy, hz_st], dtype=np.float64)
                    for deg in (0, 90, 180, 270):
                        ang = math.radians(deg)
                        axis_st = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                        yaw_pick = ((ang + math.pi / 2.0) + math.pi) % (2.0 * math.pi) - math.pi
                        if not (
                            chance_tool_clearance(sxy, yaw_pick, fx, fyaw, fixture_cov_st)["feasible"]
                            and chance_tool_clearance(
                                sxy, yaw_pick + math.pi / 2.0, fx, fyaw, fixture_cov_st
                            )["feasible"]
                        ):
                            continue
                        R0_st = R_down_with_yaw(yaw_pick)
                        z_st = (
                            math.cos(math.radians(30.0)) * np.array([0.0, 0.0, -1.0])
                            + math.sin(math.radians(30.0)) * axis_st
                        )
                        z_st /= max(float(np.linalg.norm(z_st)), 1e-9)
                        y_st = np.cross(z_st, R0_st[:, 0])
                        y_st /= max(float(np.linalg.norm(y_st)), 1e-9)
                        R_pick30 = np.column_stack([np.cross(y_st, z_st), y_st, z_st])
                        if not chance_swept_fixture_clearance(
                            head_st + np.array([0.0, 0.0, 0.05]),
                            R_pick30,
                            head_st,
                            R_pick30,
                            fx,
                            fyaw,
                            gap_for_g2f_cmd(preopen_st),
                            covariance=fixture_cov_st,
                            fixture_pose=fpose,
                            table_plane=tplane,
                            pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
                        )["feasible"]:
                            continue
                        if not any(
                            robot_limits_ok(qs)
                            and mujoco_fixture_robot_penetration(
                                qs,
                                fpose,
                                preopen_st,
                                table_plane=tplane,
                                pad_table_compliance_m=GRASP_CONTACT_COMPRESSION_M,
                            )[0]
                            == 0.0
                            for qs in ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(head_st, R_pick30)), q_cur_st
                            )
                        ):
                            continue
                        dyaw = (ang - cur_shaft_yaw + math.pi) % (2.0 * math.pi) - math.pi
                        R_place = rz(dyaw) @ R_chk
                        rel_st = tr_stand.get("rel") if isinstance(tr_stand, dict) else None
                        place_z, part_rel_st = hz_st + 0.008, None
                        if isinstance(rel_st, np.ndarray) and rel_st.shape == (4, 4):
                            part_rel_st = (rel_st[:3, :3].copy(), rel_st[:3, 3].copy())
                            pts_st = (
                                part_hull_points(mid) @ (R_place @ rel_st[:3, :3]).T + R_place @ rel_st[:3, 3]
                            )
                            place_z = max(place_z, self.table_z_at(sxy) - float(np.min(pts_st[:, 2])) + 0.015)
                        place_pt = np.array([sx, sy, place_z], dtype=np.float64)
                        if not chance_swept_fixture_clearance(
                            np.array([sx, sy, max(float(p_cur_st[2]), 0.28)]),
                            R_place,
                            place_pt,
                            R_place,
                            fx,
                            fyaw,
                            gap_for_g2f_cmd(close),
                            part_class=mid,
                            part_rel=part_rel_st,
                            covariance=self.relative_fixture_covariance(part, poses),
                            fixture_pose=fpose,
                            table_plane=tplane,
                        )["feasible"]:
                            continue
                        if not any(
                            robot_limits_ok(qs)
                            and mujoco_fixture_robot_penetration(qs, fpose, close, table_plane=tplane)[0]
                            == 0.0
                            for qs in ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(place_pt, R_place)), q_cur_st
                            )
                        ):
                            continue
                        score_st = (
                            dist_fx
                            + 0.25 * min(min_other, 0.30)
                            - 0.3 * float(np.linalg.norm(sxy - p_cur_st[:2]))
                            - 0.05 * abs(dyaw)
                        )
                        if best_stage is None or score_st > best_stage[0]:
                            best_stage = (score_st, place_pt, R_place, sxy)
            if best_stage is not None:
                _sc, place_pt, R_place, stage_xy = best_stage
                z_st_high = max(float(p_cur_st[2]), 0.28)
                m_hi = self.move_pinch_checked(
                    np.array([stage_xy[0], stage_xy[1], z_st_high]),
                    R_place,
                    close,
                    0.006,
                    0.08,
                    0.22,
                    part_class=mid,
                    part_name=part,
                )
                m_dn = (
                    self.move_pinch_checked(
                        place_pt, R_place, close, 0.005, 0.06, 0.14, part_class=mid, part_name=part
                    )
                    if m_hi.ok
                    else MoveResult(False, float("inf"), float("inf"), "stage high failed")
                )
                if m_dn.ok:
                    self.open_gripper_for_regrasp(retreat_clear=False)
                    self.move_pinch_checked(
                        np.array([stage_xy[0], stage_xy[1], z_st_high]),
                        R_down_with_yaw(0.0),
                        1.0,
                        0.008,
                        0.08,
                        0.24,
                    )
                    if hasattr(self, "grasp_tracking"):
                        self.grasp_tracking.pop(part, None)
                    self._clear_held_class_prior()
                    provider_st = getattr(getattr(self, "sim", None), "provider", None)
                    if provider_st is not None and hasattr(provider_st, "invalidate_table_cache"):
                        provider_st.invalidate_table_cache()
                    self._wait_for_observation_after(self._sim_time())
                    stage_pos3 = np.array(
                        [
                            float(stage_xy[0]),
                            float(stage_xy[1]),
                            float(self.table_z_at(stage_xy)) + 0.5 * width_st,
                        ]
                    )
                    reassoc_st = self._associate_bolt_track(part, stage_pos3, mid) or (
                        rebind_fn() if rebind_fn is not None else None
                    )
                    part = reassoc_st if reassoc_st is not None else part
                    self._bound_classes = getattr(self, "_bound_classes", None) or {}
                    self._bound_classes[part] = mid
                    out["stage_regrasp"] = {"staged": True, "xy": stage_xy.tolist(), "part": part}
                    if part not in self.scene_parts():
                        out["failure"] = "staged bolt unobserved"
                        self.events.append(out)
                        return out
                    pick2 = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn)
                    part, out["pick_after_stage"] = pick2.get("part", part), pick2
                    if not pick2.get("ok"):
                        out["failure"] = "pick after stage failed"
                        self.events.append(out)
                        return out
                    close = float(pick2.get("close_cmd", self.sim.gripper()))
                    tr_stand = getattr(self, "grasp_tracking", {}).get(part)
                    if tr_stand is not None:
                        tr_stand["active"], tr_stand["motion_start_time"] = True, self._sim_time()
                    poses = self.scene_parts()
                    fx, fyaw = self.fixture_state(poses)
                    fpose = fixture_pose_world(poses) if "fixture" in poses else None
                    tplane = self.table_plane_world()
                    desired = -tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)

        # Gain clearance before the large wrist reorientation.
        p = self.pinch_pos_world().copy()
        p[2] += 0.03
        raise_move = self.move_pinch_checked(
            p, self.current_tool_rotation(), close, 0.006, 0.08, 0.15, part_class=mid, part_name=part
        )
        out["raise"] = {"ok": raise_move.ok, "reason": raise_move.reason, "pos_err": raise_move.pos_err}
        if not raise_move.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "raise failed"
            self.events.append(out)
            return out

        # Closed-loop reorientation driven by measured bolt axis and expected Fisher information
        # gain on shaft tilt across wrist and online-localised side cameras. World-Z yaw and
        # clearance height are chosen jointly for IK reachability, joint limits, exact chance-
        # constrained clearance (P <= 1e-3), and maximal axis observability, with no fixed retries.
        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        reorient_moves = []
        visited_poses: list[tuple[np.ndarray, np.ndarray]] = []
        previous_tilt = float("inf")
        previous_sigma = float("inf")
        while not self.out_of_time():
            Tbolt, cov_bolt = self.bolt_pose_world_and_covariance(part)
            if Tbolt is None:
                self._wait_for_observation_after(self._sim_time())
                Tbolt, cov_bolt = self.bolt_pose_world_and_covariance(part)
                if Tbolt is None:
                    break
            axis = Tbolt[:3, 0] / max(float(np.linalg.norm(Tbolt[:3, 0])), 1e-9)
            tilt = float(math.acos(max(-1.0, min(1.0, float(np.dot(axis, desired))))))
            tilt_tolerance = self.upright_axis_tolerance(part)
            rot_cov3 = cov_bolt[3:6, 3:6] if cov_bolt is not None and cov_bolt.shape == (6, 6) else None
            axis_sigma = (
                math.sqrt(max(float(rot_cov3[0, 0]), float(rot_cov3[1, 1]), 0.0))
                if rot_cov3 is not None
                else 0.0
            )
            axis_constrained = (tilt + 2.0 * axis_sigma <= UPRIGHT_TILT_RAD) or (axis_sigma == 0.0)
            if tilt <= tilt_tolerance and axis_constrained:
                break
            p_cur = self.pinch_pos_world()
            Rcur = self.current_tool_rotation()
            q_cur = self.sim.q()
            Ttool = self.tool_pose_world()
            rel_now = np.linalg.inv(Ttool) @ Tbolt
            part_rel = (rel_now[:3, :3].copy(), rel_now[:3, 3].copy())
            rel_cov = self.relative_fixture_covariance(part, self.scene_parts())
            correction, _ = Rotation.align_vectors([desired], [axis])
            R_aligned = correction.as_matrix() @ Rcur
            z_candidates = sorted({float(p_cur[2]), max(float(p_cur[2]) + 0.03, 0.28), 0.38})
            kin_candidates = []
            need_new_view = tilt <= tilt_tolerance and not axis_constrained
            for z_c in z_candidates:
                p_cand = np.array([p_cur[0], p_cur[1], z_c], dtype=np.float64)
                for deg in range(0, 360, 45):
                    Rz = Rotation.from_euler("z", math.radians(deg)).as_matrix()
                    R_cand = Rz @ R_aligned
                    if need_new_view and any(
                        float(np.linalg.norm(p_cand - vp)) < 0.02
                        and float(np.linalg.norm(Rotation.from_matrix(R_cand @ vR.T).as_rotvec()))
                        < math.radians(15.0)
                        for vp, vR in [*visited_poses, (p_cur, Rcur)]
                    ):
                        continue
                    T_tcp = self.tcp_target_for_pinch(p_cand, R_cand)
                    sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(T_tcp), q_cur)
                    q_kin = None
                    for q_sol in sols:
                        if not all(
                            robot_limits_ok(q_cur + s * (q_sol - q_cur)) for s in (0.25, 0.5, 0.75, 1.0)
                        ):
                            continue
                        if fpose is not None:
                            pen, _ = mujoco_fixture_robot_penetration(q_sol, fpose, close, table_plane=tplane)
                            if pen < 0.0:
                                continue
                        q_kin = q_sol
                        break
                    if q_kin is None:
                        continue
                    ig = self.expected_axis_information_gain(p_cand, R_cand, rel_now, rot_cov3, mid)
                    dq = float(np.linalg.norm(q_kin - q_cur))
                    kin_candidates.append((ig - 0.15 * dq, ig, -dq, p_cand, R_cand, q_kin, deg, z_c))
            kin_candidates.sort(key=lambda x: (x[0], x[2]), reverse=True)
            chosen_view = None
            for score_c, ig_c, neg_dq_c, p_cand, R_cand, q_kin, deg, z_c in kin_candidates:
                ch_ok = self._joint_path_chance_clearance(
                    q_cur,
                    q_kin,
                    close,
                    fx,
                    fyaw,
                    part_class=mid,
                    part_rel=part_rel,
                    covariance=rel_cov,
                    fixture_pose=fpose,
                    table_plane=tplane,
                    n_segments=6,
                )
                if ch_ok["feasible"]:
                    chosen_view = (
                        score_c,
                        ig_c,
                        float(ch_ok["clearance"]),
                        neg_dq_c,
                        p_cand,
                        R_cand,
                        q_kin,
                        deg,
                        z_c,
                    )
                    break
            if chosen_view is None:
                reorient_moves.append(
                    {
                        "ok": False,
                        "reason": "no feasible information-gain reorientation pose",
                        "tilt_before": tilt,
                        "axis_sigma": axis_sigma,
                    }
                )
                break
            _score, best_ig, best_cl, _neg_dq, p_best, R_best, q_best, best_deg, best_z = chosen_view
            if need_new_view and best_ig <= 1e-4:
                break
            visited_poses.append((p_best.copy(), R_best.copy()))
            # Execute the verified chance-feasible joint trajectory directly to avoid Cartesian
            # Jacobian singularities during large wrist reorientations.
            move = self.move_to_q_checked(
                q_best,
                close,
                q_tol=0.008,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
                n_segments=8,
            )
            move_end = self._sim_time()
            # Measure the resulting shaft axis from a fresh observation (wrist/side), never by open-loop assumption.
            tr_part = getattr(self, "grasp_tracking", {}).get(part)
            if tr_part is not None and tr_part.get("active"):
                self.collect_grasp_observations(part, minimum_samples=1, after_time=move_end, max_exposures=2)
                valid_samples = [
                    x
                    for x in tr_part.get("samples", [])
                    if isinstance(x, dict)
                    and "part_pose" in x
                    and "tool_pose" in x
                    and not x.get("ood_held_nut_ori")
                ][-6:]
                if valid_samples:
                    rels = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in valid_samples]
                    tr_part["rel"][:3, 3] = np.median([x[:3, 3] for x in rels], axis=0)
                    fused_r = symmetry_medoid_rotation([x[:3, :3] for x in rels], mid)
                    if fused_r is not None:
                        tr_part["rel"][:3, :3] = fused_r
                    self.update_grasp_covariance(part)
            else:
                self._wait_for_observation_after(move_end)
            reorient_moves.append(
                {
                    "ok": move.ok,
                    "reason": move.reason,
                    "pos_err": move.pos_err,
                    "ori_err": move.ori_err,
                    "tilt_before": tilt,
                    "info_gain": best_ig,
                    "yaw_deg": best_deg,
                    "z": best_z,
                    "clearance": best_cl,
                    "axis_sigma": axis_sigma,
                }
            )
            if not move.ok:
                break
            T_after, cov_after = self.bolt_pose_world_and_covariance(part)
            axis_after = (
                T_after[:3, 0] / max(float(np.linalg.norm(T_after[:3, 0])), 1e-9)
                if T_after is not None
                else self.bolt_axis_world(part)
            )
            tilt_after = float(math.acos(max(-1.0, min(1.0, float(np.dot(axis_after, desired))))))
            sigma_after = (
                math.sqrt(max(float(cov_after[3, 3]), float(cov_after[4, 4]), 0.0))
                if cov_after is not None and np.asarray(cov_after).shape == (6, 6)
                else 0.0
            )
            if need_new_view and tilt_after <= tilt_tolerance and sigma_after >= 0.95 * previous_sigma:
                break
            if need_new_view and tilt_after > tilt_tolerance:
                # The new viewpoint revealed previously unobservable tilt; correct it before stopping.
                previous_tilt = float("inf")
            if (
                not need_new_view
                and (previous_tilt - tilt_after) < 0.25 * tilt_tolerance
                and tilt_after > tilt_tolerance
            ):
                break
            previous_tilt = min(previous_tilt, tilt_after)
            previous_sigma = min(previous_sigma, sigma_after)
        axis = self.bolt_axis_world(part)
        tilt_tolerance = self.upright_axis_tolerance(part)
        tilt_deg = math.degrees(float(math.acos(max(-1.0, min(1.0, float(np.dot(axis, desired)))))))
        out["reorientation"] = {
            "axis": axis.tolist(),
            "tilt_deg": tilt_deg,
            "moves": reorient_moves,
            "measured_vertical": bool(tilt_deg <= math.degrees(max(tilt_tolerance, UPRIGHT_TILT_RAD))),
        }
        if not out["reorientation"]["measured_vertical"]:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "vertical axis not measured"
            self.events.append(out)
            return out

        # Choose the yaw that points the long pad-depth envelope along the tray's long dimension.
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        _p0, R0, _target0, _rel0 = self._standing_bolt_target(part, 0.0)
        base_delta = self._upright_pad_yaw_delta(R0, fyaw)
        # Both directions along the tray's long axis are geometrically equivalent for the bolt
        # (180 degrees is a hex-head symmetry), but not for the trailing gripper body. Score both
        # descent corridors with the same swept CAD collision invariant instead of fixing a sign.
        yaw_choices = []
        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        tray_spec = FIXTURE_SEATS_LOCAL["tray"]
        spec = PARTS[mid]
        # Use hex circumradius (across_flats / sqrt(3)) plus clearance so bolt head corners
        # stay strictly inside the tray floor and never catch the beveled tray rim on release.
        radial_margin = float(spec["across_flats"]) / math.sqrt(3.0) + 0.006
        xlo = float(tray_spec["xy"][0]) - 0.0475 + radial_margin
        xhi = float(tray_spec["xy"][0]) + 0.0475 - radial_margin
        ylo = float(tray_spec["xy"][1]) - 0.111 + radial_margin
        yhi = float(tray_spec["xy"][1]) + 0.111 - radial_margin
        xgrid = np.linspace(xlo, xhi, 3)
        ygrid = np.linspace(ylo, yhi, 3)
        # Span from tray floor contact up to clearing the tray rim by the 27 mm CAD pad height + margin.
        # The chance-constrained planner still prefers lower heights once clearance and P<=1e-3 are met.
        release_hi = max(0.0, float(tray_spec["top_z"]) - float(tray_spec["floor_z"])) + 0.035
        height_grid = np.linspace(0.0, release_hi, 13)
        fpose_tray = fixture_pose_world(poses)
        tplane_tray = self.table_plane_world()
        q_tray_ref = self.sim.q()

        def endpoint_robot_free_sols(cp: np.ndarray, cR: np.ndarray) -> tuple[list[np.ndarray], list[dict]]:
            tcp_target = self.tcp_target_for_pinch(cp, cR)
            contacts = []
            free_sols = []
            for q in ur_ik.nearest_branch(ur_ik.ik_tcp_all(tcp_target), q_tray_ref):
                if not robot_limits_ok(q):
                    continue
                penetration, witness = mujoco_fixture_robot_penetration(
                    q, fpose_tray, close, table_plane=tplane_tray
                )
                if penetration == 0.0:
                    free_sols.append(q)
                elif witness:
                    contacts.append({"penetration": penetration, "contact": witness[0]})
            return free_sols, contacts

        def find_transport_and_descent_q(
            chigh: np.ndarray,
            cp_dest: np.ndarray,
            cR: np.ndarray,
            q_dest_sols: list[np.ndarray],
            crel: np.ndarray,
        ) -> tuple[list[np.ndarray] | None, np.ndarray | None]:
            """Find a chance-feasible joint path (1-, 2-, or 3-segment) to chigh and matching descent q_dest."""
            part_rel_c = (crel[:3, :3].copy(), crel[:3, 3].copy())
            high_sols = ur_ik.nearest_branch(
                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(chigh, cR)), q_tray_ref
            )
            z_transit = max(float(self.pinch_pos_world()[2]), float(chigh[2]) + 0.16, 0.36)
            R_cur_tray = self.current_tool_rotation()
            for qh in high_sols:
                if not robot_limits_ok(qh):
                    continue
                q_dest_match = None
                for qd in q_dest_sols:
                    if not all(robot_limits_ok(qh + s * (qd - qh)) for s in (0.25, 0.5, 0.75)):
                        continue
                    ch_desc = self._joint_path_chance_clearance(
                        qh,
                        qd,
                        close,
                        fx,
                        fyaw,
                        part_class=mid,
                        part_rel=part_rel_c,
                        covariance=rel_cov,
                        fixture_pose=fpose_tray,
                        table_plane=tplane_tray,
                        n_segments=8,
                    )
                    if ch_desc["feasible"]:
                        q_dest_match = qd
                        break
                if q_dest_sols and q_dest_match is None:
                    continue
                ch_tr = self._joint_path_chance_clearance(
                    q_tray_ref,
                    qh,
                    close,
                    fx,
                    fyaw,
                    part_class=mid,
                    part_rel=part_rel_c,
                    covariance=rel_cov,
                    fixture_pose=fpose_tray,
                    table_plane=tplane_tray,
                    n_segments=6,
                )
                if ch_tr["feasible"]:
                    return [qh], q_dest_match
                # Two-segment high-altitude transit via z_transit above chigh[:2] with final orientation cR.
                c_via = np.array([chigh[0], chigh[1], z_transit])
                via_sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, cR)), qh)
                for qv in via_sols[:3]:
                    if not robot_limits_ok(qv):
                        continue
                    ch2 = self._joint_path_chance_clearance(
                        qv,
                        qh,
                        close,
                        fx,
                        fyaw,
                        part_class=mid,
                        part_rel=part_rel_c,
                        covariance=rel_cov,
                        fixture_pose=fpose_tray,
                        table_plane=tplane_tray,
                        n_segments=6,
                    )
                    if not ch2["feasible"]:
                        continue
                    ch1 = self._joint_path_chance_clearance(
                        q_tray_ref,
                        qv,
                        close,
                        fx,
                        fyaw,
                        part_class=mid,
                        part_rel=part_rel_c,
                        covariance=rel_cov,
                        fixture_pose=fpose_tray,
                        table_plane=tplane_tray,
                        n_segments=6,
                    )
                    if ch1["feasible"]:
                        return [qv, qh], q_dest_match
                    # Three-segment transit: translate horizontally at z_transit keeping current
                    # orientation, then rotate to cR at z_transit, then descend to chigh.
                    mid_sols = ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, R_cur_tray)), q_tray_ref
                    )
                    for qm in mid_sols[:3]:
                        if not robot_limits_ok(qm):
                            continue
                        ch_a = self._joint_path_chance_clearance(
                            q_tray_ref,
                            qm,
                            close,
                            fx,
                            fyaw,
                            part_class=mid,
                            part_rel=part_rel_c,
                            covariance=rel_cov,
                            fixture_pose=fpose_tray,
                            table_plane=tplane_tray,
                            n_segments=6,
                        )
                        if not ch_a["feasible"]:
                            continue
                        ch_b = self._joint_path_chance_clearance(
                            qm,
                            qv,
                            close,
                            fx,
                            fyaw,
                            part_class=mid,
                            part_rel=part_rel_c,
                            covariance=rel_cov,
                            fixture_pose=fpose_tray,
                            table_plane=tplane_tray,
                            n_segments=6,
                        )
                        if ch_b["feasible"]:
                            return [qm, qv, qh], q_dest_match
                        # Four-segment transit: split large in-place orientation change at z_transit
                        # into two half-angle steps so wrist joints never hit mid-segment limits.
                        rotvec = Rotation.from_matrix(cR @ R_cur_tray.T).as_rotvec()
                        if float(np.linalg.norm(rotvec)) > math.radians(45.0):
                            R_half = Rotation.from_rotvec(0.5 * rotvec).as_matrix() @ R_cur_tray
                            half_sols = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(c_via, R_half)), qm
                            )
                            for q_half in half_sols[:2]:
                                if not robot_limits_ok(q_half):
                                    continue
                                ch_b1 = self._joint_path_chance_clearance(
                                    qm,
                                    q_half,
                                    close,
                                    fx,
                                    fyaw,
                                    part_class=mid,
                                    part_rel=part_rel_c,
                                    covariance=rel_cov,
                                    fixture_pose=fpose_tray,
                                    table_plane=tplane_tray,
                                    n_segments=6,
                                )
                                if not ch_b1["feasible"]:
                                    continue
                                ch_b2 = self._joint_path_chance_clearance(
                                    q_half,
                                    qv,
                                    close,
                                    fx,
                                    fyaw,
                                    part_class=mid,
                                    part_rel=part_rel_c,
                                    covariance=rel_cov,
                                    fixture_pose=fpose_tray,
                                    table_plane=tplane_tray,
                                    n_segments=6,
                                )
                                if ch_b2["feasible"]:
                                    return [qm, q_half, qv, qh], q_dest_match
            return None, None

        rel_cov = self.relative_fixture_covariance(part, poses)
        closed_gap_plan = gap_for_g2f_cmd(close)
        release_gap_plan = min(gap_for_g2f_cmd(1.0), float(spec["across_flats"]) + 0.008)
        fixture_cov_plan = poses.get("fixture", (None, None, None))[2]
        for local_xy in np.array([(x, y) for x in xgrid for y in ygrid]):
            for extra_deg in range(0, 360, 30):
                cand_delta = base_delta + math.radians(extra_deg)
                cp, cR, ctarget, crel = self._standing_bolt_target(part, cand_delta, local_xy)
                robot_free_heights = []
                free_sols_by_h: dict[float, list[np.ndarray]] = {}
                robot_contacts = []
                for height in height_grid:
                    h_f = float(height)
                    sols_h, contacts = endpoint_robot_free_sols(cp + np.array([0.0, 0.0, h_f]), cR)
                    if sols_h:
                        robot_free_heights.append(h_f)
                        free_sols_by_h[h_f] = sols_h
                    elif contacts and not robot_contacts:
                        robot_contacts = contacts[:2]
                if not robot_free_heights:
                    continue
                min_robot_free_height = min(robot_free_heights)
                eval_robot_free_height = max(robot_free_heights)
                cp_eval = cp + np.array([0.0, 0.0, eval_robot_free_height])
                chigh = cp_eval.copy()
                chigh[2] += 0.15
                high_sols_k = [
                    q
                    for q in ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(chigh, cR)), q_tray_ref
                    )
                    if robot_limits_ok(q)
                ]
                if not high_sols_k:
                    continue
                kin_descent_ok = any(
                    all(robot_limits_ok(qh + s * (qd - qh)) for s in (0.25, 0.5, 0.75))
                    for qh in high_sols_k
                    for qd in free_sols_by_h[eval_robot_free_height]
                )
                # Fast nominal swept clearance first (exact necessary condition for P <= 1e-3);
                # full Monte Carlo chance checks then run only on the top ranked candidates below.
                nom_desc_cl, _ = swept_fixture_clearance(
                    chigh,
                    cR,
                    cp_eval,
                    cR,
                    fx,
                    fyaw,
                    closed_gap_plan,
                    mid,
                    part_rel=(crel[:3, :3].copy(), crel[:3, 3].copy()),
                    fixture_pose=fpose_tray,
                    table_plane=tplane_tray,
                )
                nom_open_cl, _ = swept_fixture_clearance(
                    cp_eval,
                    cR,
                    cp_eval,
                    cR,
                    fx,
                    fyaw,
                    closed_gap_plan,
                    gap1_m=release_gap_plan,
                    fixture_pose=fpose_tray,
                    table_plane=tplane_tray,
                )
                nom_both_ok = bool(nom_desc_cl >= -0.0002 and nom_open_cl >= -0.0002)
                nom_min_cl = min(float(nom_desc_cl), float(nom_open_cl))
                witness = {
                    "nominal_descent_clearance": float(nom_desc_cl),
                    "nominal_open_clearance": float(nom_open_cl),
                }
                turn_cost = abs((cand_delta + math.pi) % (2.0 * math.pi) - math.pi)
                robot_dir_world = -np.asarray(fx, dtype=np.float64)
                robot_dir_world /= max(float(np.linalg.norm(robot_dir_world)), 1e-9)
                robot_dir_local = rz(fyaw)[:2, :2].T @ robot_dir_world
                robot_score = float(np.dot(local_xy, robot_dir_local))
                tray_center_dist = float(
                    np.linalg.norm(local_xy - np.asarray(tray_spec["xy"], dtype=np.float64))
                )
                witness["robot_free_heights"] = robot_free_heights
                witness["robot_endpoint_contacts"] = robot_contacts
                yaw_choices.append(
                    (
                        kin_descent_ok,
                        True,
                        nom_both_ok,
                        -round(min_robot_free_height, 3),
                        nom_min_cl,
                        -tray_center_dist,
                        -turn_cost,
                        robot_score,
                        cand_delta,
                        cp,
                        cR,
                        ctarget,
                        crel,
                        witness,
                        local_xy.copy(),
                        free_sols_by_h,
                    )
                )
        if not yaw_choices:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "no reachable chance-feasible tray release pose"
            out["release_search"] = {
                "x_grid": xgrid.tolist(),
                "y_grid": ygrid.tolist(),
                "radial_margin": radial_margin,
            }
            self.events.append(out)
            return out
        yaw_choices.sort(key=lambda x: x[:8], reverse=True)
        chosen_yaw_entry = yaw_choices[0]
        found_tray_entry = False
        for entry in yaw_choices[:24]:
            _cp_e, _cR_e, _crel_e, _w_e, _fsols = entry[9], entry[10], entry[12], entry[13], entry[15]
            for h_e in sorted(_w_e["robot_free_heights"]):
                cp_e = _cp_e + np.array([0.0, 0.0, h_e])
                chigh_e = cp_e + np.array([0.0, 0.0, 0.15])
                ch_e = chance_swept_fixture_clearance(
                    chigh_e,
                    _cR_e,
                    cp_e,
                    _cR_e,
                    fx,
                    fyaw,
                    closed_gap_plan,
                    mid,
                    part_rel=(_crel_e[:3, :3].copy(), _crel_e[:3, 3].copy()),
                    covariance=rel_cov,
                    fixture_pose=fpose_tray,
                    table_plane=tplane_tray,
                )
                op_e = chance_swept_fixture_clearance(
                    cp_e,
                    _cR_e,
                    cp_e,
                    _cR_e,
                    fx,
                    fyaw,
                    closed_gap_plan,
                    covariance=fixture_cov_plan,
                    gap1_m=release_gap_plan,
                    fixture_pose=fpose_tray,
                    table_plane=tplane_tray,
                )
                if not (ch_e["feasible"] and op_e["feasible"]):
                    continue
                q_tr_e, _ = find_transport_and_descent_q(chigh_e, cp_e, _cR_e, _fsols[h_e], _crel_e)
                if q_tr_e is not None:
                    chosen_yaw_entry = entry
                    found_tray_entry = True
                    break
            if found_tray_entry:
                break
        (
            _transport_ok,
            _robot_free,
            _feasible,
            _neg_robot_height,
            _neg_probability,
            _clearance_score,
            _neg_turn,
            _robot_score,
            yaw_delta,
            pdest,
            Rdest,
            target_pos,
            rel,
            descent_witness,
            tray_local_xy,
            _chosen_fsols,
        ) = chosen_yaw_entry
        clearance = _clearance_score
        # The parallel pads are 27 mm tall in the vertical-release orientation. Release height is
        # therefore part of collision geometry, not a fixed task constant.
        release_offset = 0.0
        release_clearance = clearance
        release_witness = descent_witness

        def offset_chance(offset: float) -> dict:
            cp = pdest + np.array([0.0, 0.0, offset])
            chigh = cp.copy()
            chigh[2] += 0.15
            closed_gap_h = gap_for_g2f_cmd(close)
            release_gap_h = min(gap_for_g2f_cmd(1.0), float(spec["across_flats"]) + 0.008)
            fixture_cov_h = poses.get("fixture", (None, None, None))[2]
            chance = chance_swept_fixture_clearance(
                chigh,
                Rdest,
                cp,
                Rdest,
                fx,
                fyaw,
                closed_gap_h,
                mid,
                part_rel=(rel[:3, :3].copy(), rel[:3, 3].copy()),
                covariance=rel_cov,
                fixture_pose=fpose_tray,
                table_plane=tplane_tray,
            )
            open_ch = chance_swept_fixture_clearance(
                cp,
                Rdest,
                cp,
                Rdest,
                fx,
                fyaw,
                closed_gap_h,
                covariance=fixture_cov_h,
                gap1_m=release_gap_h,
                fixture_pose=fpose_tray,
                table_plane=tplane_tray,
            )
            sols_h, robot_contacts = endpoint_robot_free_sols(cp, Rdest)
            chance["robot_endpoint_free"] = bool(sols_h)
            chance["sols_h"] = sols_h
            chance["cp"] = cp
            chance["chigh"] = chigh
            chance["open_feasible"] = bool(open_ch["feasible"])
            chance["open_probability"] = float(open_ch["probability"])
            chance["open_clearance"] = float(open_ch["clearance"])
            chance["robot_endpoint_contacts"] = robot_contacts[:3]
            return chance

        # Release height is a planner decision under the same chance predicate. Do not choose the
        # lowest barely feasible height: that is a zero-margin contact plan by construction. Score a
        # continuous-height grid by feasibility, collision probability, then exact swept clearance.
        # A small lower-height term breaks exact ties toward less drop without overriding clearance.
        height_candidates = []
        evaluations = 0
        for height in height_grid:
            c = offset_chance(float(height))
            evaluations += 1
            both_ok = bool(c["feasible"] and c["open_feasible"])
            max_p = max(float(c["probability"]), float(c["open_probability"]))
            min_c = min(float(c["clearance"]), float(c["open_clearance"]))
            safe_margin = min(min_c, 0.006) if both_ok else min_c
            height_candidates.append(
                (
                    bool(c["robot_endpoint_free"]),
                    both_ok,
                    round(safe_margin, 4),
                    (-float(height) if both_ok else -max_p),
                    -max_p,
                    float(height),
                    c,
                )
            )
        height_candidates.sort(key=lambda x: x[:5], reverse=True)
        chosen_tuple = height_candidates[0]
        q_tr_path_chosen = None
        q_dest_chosen = None
        for cand_h in height_candidates:
            c_h = cand_h[6]
            if not c_h.get("sols_h"):
                continue
            q_tr_h, q_desc_h = find_transport_and_descent_q(
                c_h["chigh"], c_h["cp"], Rdest, c_h["sols_h"], rel
            )
            if q_tr_h is not None:
                chosen_tuple = cand_h
                q_tr_path_chosen = q_tr_h
                q_dest_chosen = q_desc_h
                break
        release_offset = float(chosen_tuple[5])
        chosen = chosen_tuple[6]
        release_clearance = float(chosen["clearance"])
        release_witness = {"collision_probability": chosen["probability"], "chance_eps": chosen["eps"]}
        offset_trials = {"continuous_bracket": [0.0, release_hi], "evaluations": evaluations}
        pdest = pdest + np.array([0.0, 0.0, release_offset])
        high = pdest.copy()
        high[2] += 0.15
        release_witness["robot_endpoint_free"] = chosen.get("robot_endpoint_free")
        release_witness["robot_endpoint_contacts"] = chosen.get("robot_endpoint_contacts", [])
        cov_diag = (
            np.diag(rel_cov).tolist() if rel_cov is not None and np.asarray(rel_cov).shape == (6, 6) else None
        )
        out["descent_precheck"] = {
            "clearance": release_clearance,
            "witness": release_witness,
            "candidate_count": len(yaw_choices),
            "tray_local_xy": np.asarray(tray_local_xy).tolist(),
            "release_offset": release_offset,
            "offset_trials": offset_trials,
            "covariance_diag": cov_diag,
        }
        if q_tr_path_chosen:
            highmove = MoveResult(True, 0.0, 0.0)
            for q_seg in q_tr_path_chosen:
                highmove = self.move_to_q_checked(
                    q_seg,
                    close,
                    q_tol=0.012,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov,
                    n_segments=8,
                )
                if not highmove.ok:
                    break
        else:
            highmove = self.move_pinch_checked(
                high, Rdest, close, 0.005, 0.06, 0.24, 1.2, part_class=mid, part_name=part
            )
        out["transport"] = {
            "ok": highmove.ok,
            "reason": highmove.reason,
            "pos_err": highmove.pos_err,
            "yaw_delta_deg": math.degrees(yaw_delta),
        }
        if not highmove.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "transport failed"
            self.events.append(out)
            return out

        if q_dest_chosen is not None:
            descend = self.move_to_q_checked(
                q_dest_chosen,
                close,
                q_tol=0.006,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
                n_segments=8,
            )
        else:
            descend = self.move_pinch_checked(
                pdest, Rdest, close, 0.0025, 0.035, 0.08, 0.6, part_class=mid, part_name=part
            )
        if not descend.ok and descend.reason == "candidate path collision":
            # Perception/tracking can shift by 1-4 mm during transport; retry higher checked release heights
            # from the live pose before aborting. Every retry runs full chance-constrained move_to_q_checked.
            q_live = self.sim.q()
            for dz_retry in (0.005, 0.010, 0.015):
                if release_offset + dz_retry > release_hi + 0.015 + 1e-6:
                    break
                p_try = pdest + np.array([0.0, 0.0, dz_retry], dtype=np.float64)
                for q_try in ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_try, Rdest)), q_live
                ):
                    if not robot_limits_ok(q_try):
                        continue
                    retry_res = self.move_to_q_checked(
                        q_try,
                        close,
                        q_tol=0.006,
                        part_class=mid,
                        part_name=part,
                        uncertainty_cov=rel_cov,
                        n_segments=8,
                    )
                    if retry_res.ok:
                        descend = retry_res
                        pdest = p_try
                        release_offset += dz_retry
                        break
                if descend.ok:
                    break
        out["descent"] = {
            "ok": descend.ok,
            "reason": descend.reason,
            "pos_err": descend.pos_err,
            "target_pinch": pdest.tolist(),
            "target_part": target_pos.tolist(),
            "target_rotation": Rdest.tolist(),
            "actual_pinch": self.pinch_pos_world().tolist(),
            "actual_q": self.sim.q().tolist(),
        }
        if not descend.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "descent failed"
            self.events.append(out)
            return out

        Tbefore, _ = self.bolt_pose_world_and_covariance(part)
        pose_before = (
            Tbefore[:3, 3].copy()
            if Tbefore is not None
            else self.part_pose_world(self.scene_parts()[part][1])[:3, 3].copy()
        )
        release_pose = self.pinch_pos_world().copy()
        release_R = self.current_tool_rotation().copy()
        full_open_gap = gap_for_g2f_cmd(1.0)
        closed_gap = gap_for_g2f_cmd(close)
        # Release requires clearing the hex head, not opening the jaws to their full 127 mm stroke.
        # Full opening is much wider than the tray corridor and was the measured collision source.
        release_gap = min(full_open_gap, float(spec["across_flats"]) + 0.008)
        release_cmd = g2f_cmd_for_gap(release_gap)
        fixture_cov = poses.get("fixture", (None, None, None))[2]
        open_chance = chance_swept_fixture_clearance(
            release_pose,
            release_R,
            release_pose,
            release_R,
            fx,
            fyaw,
            closed_gap,
            covariance=fixture_cov,
            gap1_m=release_gap,
            fixture_pose=fpose_tray,
            table_plane=tplane_tray,
        )
        retreat_candidates = []
        Rfix = rz(fyaw)[:2, :2]
        tool_back = -release_R[:, 2] / max(float(np.linalg.norm(release_R[:, 2])), 1e-9)
        up_back = tool_back + np.array([0.0, 0.0, 0.7])
        retreat_dirs = [
            ("tool_back", tool_back),
            ("tool_up_back", up_back / max(float(np.linalg.norm(up_back)), 1e-9)),
        ]
        for label, local in (
            ("tray_long_positive", [0.0, 1.0]),
            ("tray_long_negative", [0.0, -1.0]),
            ("tray_short_positive", [1.0, 0.0]),
            ("tray_short_negative", [-1.0, 0.0]),
        ):
            dxy = Rfix @ np.asarray(local, dtype=np.float64)
            d_up = np.array([dxy[0], dxy[1], 0.55])
            retreat_dirs.extend(
                [
                    (label, np.array([dxy[0], dxy[1], 0.0])),
                    (f"{label}_up", d_up / max(float(np.linalg.norm(d_up)), 1e-9)),
                ]
            )
        for label, direction in retreat_dirs:
            if float(np.dot(direction, release_R[:, 2])) > math.sin(math.radians(15.0)) or abs(
                float(np.dot(direction, release_R[:, 0]))
            ) > math.sin(math.radians(20.0)):
                continue
            target = release_pose + 0.14 * direction
            chance = chance_swept_fixture_clearance(
                release_pose,
                release_R,
                target,
                release_R,
                fx,
                fyaw,
                release_gap,
                covariance=fixture_cov,
                fixture_pose=fpose_tray,
                table_plane=tplane_tray,
            )
            clearance, witness = swept_fixture_clearance(
                release_pose,
                release_R,
                target,
                release_R,
                fx,
                fyaw,
                release_gap,
                fixture_pose=fpose_tray,
                table_plane=tplane_tray,
            )
            retreat_candidates.append(
                {
                    "label": label,
                    "direction": direction,
                    "target": target,
                    "chance": chance,
                    "clearance": float(clearance),
                    "witness": witness,
                    "score": (
                        bool(chance["feasible"]),
                        1 if label in ("tool_back", "tool_up_back") else 0,
                        -float(chance["probability"]),
                        float(clearance),
                    ),
                }
            )
        chosen_retreat = max(retreat_candidates, key=lambda c: c["score"])
        out["release_plan"] = {
            "strategy": "place_open_lateral_retreat",
            "release_gap": release_gap,
            "release_cmd": release_cmd,
            "open_collision_probability": open_chance["probability"],
            "open_feasible": bool(open_chance["feasible"]),
            "candidates": [
                {
                    "label": c["label"],
                    "feasible": bool(c["chance"]["feasible"]),
                    "collision_probability": c["chance"]["probability"],
                    "clearance": c["clearance"],
                }
                for c in retreat_candidates
            ],
            "chosen": chosen_retreat["label"],
            "collision_probability": chosen_retreat["chance"]["probability"],
            "clearance": chosen_retreat["clearance"],
        }
        if not open_chance["feasible"] or not chosen_retreat["chance"]["feasible"]:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "release collision chance exceeds tolerance"
            self.events.append(out)
            return out
        self.hold_gripper(release_cmd, 0.7)
        if part in getattr(self, "grasp_tracking", {}):
            self.grasp_tracking[part]["active"] = False
        self._clear_held_class_prior()
        poses_rel = self.scene_parts()
        pose_after = (
            self.part_pose_world(poses_rel[part][1])[:3, 3].copy()
            if part in poses_rel
            else pose_before.copy()
        )
        retreat = self.move_pinch_checked(chosen_retreat["target"], release_R, release_cmd, 0.008, 0.08, 0.16)
        if not retreat.ok and q_tr_path_chosen:
            retreat = self.move_to_q_checked(q_tr_path_chosen[-1], release_cmd, q_tol=0.015, n_segments=8)
            if retreat.ok:
                self.hold_gripper(1.0, 0.15)
        elif retreat.ok:
            lift_p = self.pinch_pos_world() + np.array([0.0, 0.0, 0.12])
            lift = self.move_pinch_checked(lift_p, self.current_tool_rotation(), 1.0, 0.008, 0.08, 0.16)
            retreat = MoveResult(
                bool(lift.ok), lift.pos_err, lift.ori_err, lift.reason if not lift.ok else retreat.reason
            )
        self._wait_for_observation_after(self._sim_time())
        standing_observation = self.observe_continuous_upright(
            part, seconds=2.0, target_pos=target_pos, part_class=mid
        )
        poses_fin = self.scene_parts()
        obs_fin_part = part
        if (
            obs_fin_part not in poses_fin
            or float(np.linalg.norm(self.part_pose_world(poses_fin[obs_fin_part][1])[:2, 3] - target_pos[:2]))
            > 0.15
        ):
            fin_matches = [
                (float(np.linalg.norm(self.part_pose_world(T_c)[:2, 3] - target_pos[:2])), pid)
                for pid, (m_c, T_c, _c) in poses_fin.items()
                if m_c == mid
                and float(np.linalg.norm(self.part_pose_world(T_c)[:2, 3] - target_pos[:2])) <= 0.15
            ]
            if fin_matches:
                obs_fin_part = min(fin_matches)[1]
        if standing_observation.get("settled_pose") is not None and (
            obs_fin_part not in poses_fin or standing_observation.get("ok")
        ):
            final_pose = np.asarray(standing_observation["settled_pose"], dtype=np.float64)
            final_axis = np.asarray(standing_observation["settled_axis"], dtype=np.float64)
        else:
            final_pose = (
                self.part_pose_world(poses_fin[obs_fin_part][1])[:3, 3].copy()
                if obs_fin_part in poses_fin
                else pose_after.copy()
            )
            final_axis = self.bolt_axis_world(obs_fin_part) if obs_fin_part in poses_fin else desired.copy()
        out.update(
            {
                "release": {"pose_before": pose_before.tolist(), "pose_after": pose_after.tolist()},
                "retreat": {"ok": retreat.ok, "reason": retreat.reason},
                "settled_pose": final_pose.tolist(),
                "settled_axis": final_axis.tolist(),
                "settled_tilt_deg": math.degrees(
                    float(math.acos(max(-1.0, min(1.0, float(np.dot(final_axis, desired))))))
                ),
                "standing_observation": standing_observation,
                "protective_stop": self.sim.stop,
                "co_motion_verified": bool(pick.get("co_motion_verified")),
                "settle_hold_s": float(standing_observation.get("observed_seconds", 0.0)),
                "ok": bool(standing_observation.get("ok") and self.sim.stop is None),
            }
        )
        if not out["ok"]:
            out["failure"] = "continuous upright observation failed"
        self.events.append(out)
        return out

    def insert_bolt_into_hole(
        self,
        part: str,
        seat: str,
        *,
        on_washer: bool = False,
        washer_thickness: float = 0.0,
        rebind_fn=None,
    ) -> dict:
        """Pick a bolt, reorient it head-up, align concentrically over a fixture bore, insert, and verify."""
        from scipy.spatial.transform import Rotation

        from brain.symskill.sim_interface import robot_limits_margin, robot_limits_ok

        out = {"part": part, "seat": seat, "primitive": "insert_bolt_into_hole", "ok": False}
        pick = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn, target_upright="head_up", target_seat=seat)
        part = pick.get("part", part)
        out["part"] = part
        out["pick"] = pick
        if not pick.get("ok"):
            out["failure"] = "pick failed"
            self.events.append(out)
            return out

        close = float(pick.get("close_cmd", self.sim.gripper()))
        tr = getattr(self, "grasp_tracking", {}).get(part)
        if tr is not None:
            tr["active"] = True
            tr["motion_start_time"] = self._sim_time()
        poses = self.scene_parts()
        mid, p_bolt = self._resolve_bolt_class_posterior(part, poses)
        if mid is None or mid not in PARTS or PARTS[mid].get("kind") != "bolt":
            bound_c = getattr(self, "_bound_classes", {}).get(part)
            if bound_c in PARTS and PARTS[bound_c].get("kind") == "bolt":
                mid = bound_c
            else:
                if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                    self.release_held_for_regrasp(part)
                out["failure"] = f"unresolved bolt class posterior ({p_bolt:.3f})"
                self.events.append(out)
                return out

        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        desired = n_hat  # Head UP (+x_bolt -> +n_table), shank pointing down into bore
        down_vec = -n_hat

        # If picked with pitch=0 or standing_head_down (holding shank tip) so head-up alignment tilts
        # tool +Z upward or jaws sit on the shank instead of the hex head, stage the bolt flat on
        # clear open tabletop (tilted 75 deg so heavy-head bolts never right themselves) and re-pick.
        Tbolt_chk, _ = self.bolt_pose_world_and_covariance(part)
        axis_chk = (
            Tbolt_chk[:3, 0] / max(float(np.linalg.norm(Tbolt_chk[:3, 0])), 1e-9)
            if Tbolt_chk is not None
            else self.bolt_axis_world(part)
        )
        R_chk = self.current_tool_rotation()
        corr_chk, _ = Rotation.align_vectors([desired], [axis_chk])
        R_al_chk = corr_chk.as_matrix() @ R_chk
        # Check if pinch point is on the shank side (negative bolt-local x) rather than near the hex head
        holding_shank = False
        if Tbolt_chk is not None:
            pinch_in_bolt = Tbolt_chk[:3, :3].T @ (self.pinch_pos_world() - Tbolt_chk[:3, 3])
            holding_shank = float(pinch_in_bolt[0]) < 0.0
        needs_stage = float(np.dot(R_al_chk[:, 2], down_vec)) < 0.25 or holding_shank
        if needs_stage and fpose is not None and hasattr(getattr(self, "sim", None), "q"):
            # Rise into the obstacle-free overhead corridor before planning horizontal + tilted
            # staging transit so low-altitude fixture/table clearance never vetoes q_cur_st -> q_hi_st.
            p_cur_st = self.pinch_pos_world()
            if float(p_cur_st[2]) < 0.28:
                p_corridor = np.array([p_cur_st[0], p_cur_st[1], 0.30], dtype=np.float64)
                self.move_pinch_checked(
                    p_corridor,
                    R_chk,
                    close,
                    0.008,
                    0.08,
                    0.18,
                    part_class=mid,
                    part_name=part,
                )
                p_cur_st = self.pinch_pos_world()
                R_chk = self.current_tool_rotation()
            q_cur_st = self.sim.q()
            other_xys = [
                self._world_pos(T_o)[:2]
                for oid, (_m_o, T_o, _c_o) in poses.items()
                if oid not in (part, "fixture")
            ]
            tr_st = getattr(self, "grasp_tracking", {}).get(part)
            rel_st = tr_st.get("rel") if isinstance(tr_st, dict) else None
            part_rel_st = (
                (rel_st[:3, :3], rel_st[:3, 3])
                if isinstance(rel_st, np.ndarray) and rel_st.shape == (4, 4)
                else None
            )
            fixture_cov_st = poses["fixture"][2] if "fixture" in poses else None
            rel_cov_st = self.relative_fixture_covariance(part, poses)
            g_plan_st = max(float(close), float(self.sim.gripper()))
            z_st_hi = max(float(p_cur_st[2]), 0.28)
            best_stage = None
            for sx in (0.38, 0.45, 0.52, 0.58, 0.65, 0.70):
                for sy in (-0.30, -0.24, -0.18, -0.12, 0.0, 0.12, 0.18, 0.24, 0.30):
                    sxy = np.array([sx, sy], dtype=np.float64)
                    dist_fx_st = float(np.linalg.norm(sxy - fx))
                    if dist_fx_st < 0.30:
                        continue
                    min_other = min((float(np.linalg.norm(sxy - oxy)) for oxy in other_xys), default=1.0)
                    if min_other < 0.14:
                        continue
                    # Ensure open tabletop clearance for the subsequent -30 deg pitched head-up re-pick.
                    if not (
                        chance_tool_clearance(sxy, 0.0, fx, fyaw, fixture_cov_st)["feasible"]
                        and chance_tool_clearance(sxy, math.pi / 2.0, fx, fyaw, fixture_cov_st)["feasible"]
                    ):
                        continue
                    for az_deg in (0.0, 90.0, 180.0, 270.0):
                        az = math.radians(az_deg)
                        if abs(float(np.dot(axis_chk, n_hat))) > 0.6:
                            # Tilt 60 deg from vertical (>2x any bolt's topple angle) preserving the
                            # current vertical sign so the wrist never flips upside down.
                            th_lay = math.radians(60.0)
                            vert_sign = 1.0 if float(np.dot(axis_chk, down_vec)) >= 0.0 else -1.0
                            horiz_dir = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
                            tilted_axis = math.cos(th_lay) * (vert_sign * down_vec) + math.sin(th_lay) * horiz_dir
                            tilted_axis /= max(float(np.linalg.norm(tilted_axis)), 1e-9)
                            c_lay, _ = Rotation.align_vectors([tilted_axis], [axis_chk])
                            R_try = c_lay.as_matrix() @ R_chk
                            if float(np.dot(R_try[:, 2], down_vec)) < 0.20:
                                continue
                            R_cand_st = R_try
                        else:
                            # Rotate horizontal bolt around table normal so wrist/elbow clear fixture.
                            R_cand_st = Rotation.from_rotvec(az * n_hat).as_matrix() @ R_chk
                        z_lo = float(self.table_z_at(sxy)) + 0.5 * float(PARTS[mid]["length"]) + 0.048
                        if isinstance(rel_st, np.ndarray) and rel_st.shape == (4, 4):
                            pts_st = (
                                part_hull_points(mid) @ (R_cand_st @ rel_st[:3, :3]).T
                                + R_cand_st @ rel_st[:3, 3]
                            )
                            z_lo = max(
                                z_lo, float(self.table_z_at(sxy)) - float(np.min(pts_st[:, 2])) + 0.048
                            )
                        p_hi = np.array([sx, sy, z_st_hi], dtype=np.float64)
                        p_lo = np.array([sx, sy, z_lo], dtype=np.float64)
                        if (
                            swept_fixture_clearance(
                                p_hi,
                                R_cand_st,
                                p_lo,
                                R_cand_st,
                                fx,
                                fyaw,
                                gap_for_g2f_cmd(g_plan_st),
                                mid,
                                part_rel=part_rel_st,
                                fixture_pose=fpose,
                                table_plane=tplane,
                            )[0]
                            < 0.010
                        ):
                            continue
                        sols_hi = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_hi, R_cand_st)), q_cur_st
                        )
                        q_hi_st = next(
                            (
                                qh
                                for qh in sols_hi
                                if robot_limits_ok(qh)
                                and all(
                                    mujoco_fixture_robot_penetration(
                                        q_cur_st + s * (qh - q_cur_st),
                                        fpose,
                                        g_plan_st,
                                        table_plane=tplane,
                                        check_self=True,
                                    )[0]
                                    >= 0.0
                                    for s in (0.2, 0.4, 0.6, 0.8, 1.0)
                                )
                                and self._joint_path_chance_clearance(
                                    q_cur_st,
                                    qh,
                                    g_plan_st,
                                    fx,
                                    fyaw,
                                    part_class=mid,
                                    part_rel=part_rel_st,
                                    covariance=rel_cov_st,
                                    fixture_pose=fpose,
                                    table_plane=tplane,
                                    n_segments=8,
                                )["feasible"]
                            ),
                            None,
                        )
                        if q_hi_st is None:
                            continue
                        sols_st = ur_ik.nearest_branch(
                            ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_lo, R_cand_st)), q_hi_st
                        )
                        q_st = next(
                            (
                                q
                                for q in sols_st
                                if robot_limits_ok(q)
                                and all(
                                    mujoco_fixture_robot_penetration(
                                        q_hi_st + s * (q - q_hi_st),
                                        fpose,
                                        g_plan_st,
                                        table_plane=tplane,
                                        check_self=True,
                                    )[0]
                                    >= 0.0
                                    for s in (0.2, 0.4, 0.6, 0.8, 1.0)
                                )
                                and self._joint_path_chance_clearance(
                                    q_hi_st,
                                    q,
                                    g_plan_st,
                                    fx,
                                    fyaw,
                                    part_class=mid,
                                    part_rel=part_rel_st,
                                    covariance=rel_cov_st,
                                    fixture_pose=fpose,
                                    table_plane=tplane,
                                    n_segments=8,
                                )["feasible"]
                            ),
                            None,
                        )
                        if q_st is None:
                            continue
                        sc = (
                            float(np.linalg.norm(sxy - fx))
                            - 0.3 * float(np.linalg.norm(sxy - p_cur_st[:2]))
                            - 0.1 * float(np.linalg.norm(q_st - q_cur_st))
                        )
                        if best_stage is None or sc > best_stage[0]:
                            best_stage = (sc, sxy, q_hi_st, q_st)
            staged_ok = False
            if best_stage is not None:
                _sc, stage_xy, q_hi_st, q_lo_st = best_stage
                m_hi = self.move_to_q_checked(
                    q_hi_st,
                    close,
                    q_tol=0.015,
                    part_class=mid,
                    part_name=part,
                    uncertainty_cov=rel_cov_st,
                )
                m_dn = (
                    self.move_to_q_checked(
                        q_lo_st,
                        close,
                        q_tol=0.012,
                        part_class=mid,
                        part_name=part,
                        uncertainty_cov=rel_cov_st,
                    )
                    if m_hi.ok
                    else MoveResult(False, float("inf"), float("inf"), "stage high failed")
                )
                if m_dn.ok:
                    staged_ok = True
                    self.open_gripper_for_regrasp(retreat_clear=True)
                    if hasattr(self, "grasp_tracking"):
                        self.grasp_tracking.pop(part, None)
                    self._clear_held_class_prior()
                    self.hold_gripper(1.0, 1.0)
                    self._wait_for_observation_after(self._sim_time())
                    stage_pos3 = np.array(
                        [stage_xy[0], stage_xy[1], float(self.table_z_at(stage_xy)) + 0.02], dtype=np.float64
                    )
                    reassoc = self._associate_bolt_track(part, stage_pos3, mid) or (
                        rebind_fn() if rebind_fn is not None else None
                    )
                    part = reassoc if reassoc is not None else part
                    self._bound_classes = getattr(self, "_bound_classes", None) or {}
                    self._bound_classes[part] = mid
                    pick2 = self.pick_flat_bolt_head(
                        part, rebind_fn=rebind_fn, target_upright="head_up", target_seat=seat
                    )
                    part = pick2.get("part", part)
                    out["pick_after_stage"] = pick2
                    if not pick2.get("ok"):
                        out["failure"] = "pick after stage failed"
                        self.events.append(out)
                        return out
                    close = float(pick2.get("close_cmd", self.sim.gripper()))
                    poses = self.scene_parts()
                    fx, fyaw = self.fixture_state(poses)
                    fpose = fixture_pose_world(poses) if "fixture" in poses else None
                    tplane = self.table_plane_world()
                    n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
                    desired = n_hat
            if not staged_ok:
                if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                    self.release_held_for_regrasp(part, part_class=mid)
                out["failure"] = "stage flat for head-up regrasp failed"
                self.events.append(out)
                return out

        # Gain clearance before large wrist reorientation when still low; skip if already lifted clear.
        p_raise = self.pinch_pos_world().copy()
        if float(p_raise[2]) < 0.18:
            p_raise[2] += 0.03
            raise_move = self.move_pinch_checked(
                p_raise,
                self.current_tool_rotation(),
                close,
                0.006,
                0.08,
                0.15,
                part_class=mid,
                part_name=part,
            )
        else:
            raise_move = MoveResult(True, 0.0, 0.0)
        out["raise"] = {"ok": raise_move.ok, "reason": raise_move.reason}
        if not raise_move.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "raise failed"
            self.events.append(out)
            return out

        # Closed-loop reorientation to head-up (+x_bolt -> +n_table).
        for _reorient_iter in range(3):
            if self.out_of_time():
                break
            Tbolt, _cov_bolt = self.bolt_pose_world_and_covariance(part)
            if Tbolt is None:
                self._wait_for_observation_after(self._sim_time())
                Tbolt, _cov_bolt = self.bolt_pose_world_and_covariance(part)
                if Tbolt is None:
                    break
            axis = Tbolt[:3, 0] / max(float(np.linalg.norm(Tbolt[:3, 0])), 1e-9)
            tilt = float(math.acos(max(-1.0, min(1.0, float(np.dot(axis, desired))))))
            if tilt <= min(self.upright_axis_tolerance(part), math.radians(5.0)):
                break
            p_cur = self.pinch_pos_world()
            Rcur = self.current_tool_rotation()
            q_cur = self.sim.q()
            Ttool = self.tool_pose_world()
            rel_now = np.linalg.inv(Ttool) @ Tbolt
            part_rel = (rel_now[:3, :3].copy(), rel_now[:3, 3].copy())
            rel_cov = self.relative_fixture_covariance(part, self.scene_parts())
            corr, _ = Rotation.align_vectors([desired], [axis])
            R_aligned = corr.as_matrix() @ Rcur
            z_cands = sorted({max(float(p_cur[2]), 0.30), 0.38})
            best_q = None
            for z_c in z_cands:
                p_cand = np.array([p_cur[0], p_cur[1], z_c], dtype=np.float64)
                for deg in range(0, 360, 45):
                    R_cand = Rotation.from_euler("z", math.radians(deg)).as_matrix() @ R_aligned
                    sols = ur_ik.nearest_branch(
                        ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_cand, R_cand)), q_cur
                    )
                    for q_sol in sols:
                        if not all(
                            robot_limits_ok(q_cur + s * (q_sol - q_cur)) for s in (0.25, 0.5, 0.75, 1.0)
                        ):
                            continue
                        if (
                            fpose is not None
                            and mujoco_fixture_robot_penetration(q_sol, fpose, close, table_plane=tplane)[0]
                            < 0.0
                        ):
                            continue
                        ch = self._joint_path_chance_clearance(
                            q_cur,
                            q_sol,
                            close,
                            fx,
                            fyaw,
                            part_class=mid,
                            part_rel=part_rel,
                            covariance=rel_cov,
                            fixture_pose=fpose,
                            table_plane=tplane,
                            n_segments=6,
                        )
                        if not ch["feasible"]:
                            continue
                        dq = float(np.linalg.norm(q_sol - q_cur))
                        if best_q is None or dq < best_q[0]:
                            best_q = (dq, q_sol)
                            break
            if best_q is None:
                break
            self.move_to_q_checked(
                best_q[1],
                close,
                q_tol=0.008,
                part_class=mid,
                part_name=part,
                uncertainty_cov=rel_cov,
                n_segments=8,
            )
            move_end = self._sim_time()
            tr_part = getattr(self, "grasp_tracking", {}).get(part)
            if tr_part is not None and tr_part.get("active"):
                self.collect_grasp_observations(part, minimum_samples=1, after_time=move_end, max_exposures=2)
                valid_samples = [
                    x
                    for x in tr_part.get("samples", [])
                    if isinstance(x, dict)
                    and "part_pose" in x
                    and "tool_pose" in x
                    and not x.get("ood_held_nut_ori")
                ][-6:]
                if valid_samples:
                    rels = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in valid_samples]
                    tr_part["rel"][:3, 3] = np.median([x[:3, 3] for x in rels], axis=0)
                    fused_r = symmetry_medoid_rotation([x[:3, :3] for x in rels], mid)
                    if fused_r is not None:
                        tr_part["rel"][:3, :3] = fused_r
                    self.update_grasp_covariance(part)
            else:
                self._wait_for_observation_after(move_end)

        # Fuse fresh upright held-bolt observations before computing concentric bore alignment
        # so any pick/reorient slip in the jaws is measured rather than carried into bore entry.
        tr_pre_ins = getattr(self, "grasp_tracking", {}).get(part)
        if (
            tr_pre_ins is not None
            and tr_pre_ins.get("active")
            and getattr(getattr(self, "sim", None), "provider", None) is not None
        ):
            reorient_done_t = self._sim_time()
            self.collect_grasp_observations(
                part, minimum_samples=2, after_time=reorient_done_t, max_exposures=2
            )
            all_valid_ins = [
                x
                for x in tr_pre_ins.get("samples", [])
                if isinstance(x, dict)
                and "part_pose" in x
                and "tool_pose" in x
                and not x.get("ood_held_nut_ori")
            ]
            fresh_ins = [
                x for x in all_valid_ins if float(x.get("exposure_time", -1.0)) >= reorient_done_t - 0.1
            ]
            valid_ins = fresh_ins[-6:] if fresh_ins else all_valid_ins[-6:]
            if valid_ins:
                rels_ins = [np.linalg.inv(x["tool_pose"]) @ x["part_pose"] for x in valid_ins]
                tr_pre_ins["rel"][:3, 3] = np.median([x[:3, 3] for x in rels_ins], axis=0)
                fused_r_ins = symmetry_medoid_rotation([x[:3, :3] for x in rels_ins], mid)
                if fused_r_ins is not None:
                    tr_pre_ins["rel"][:3, :3] = fused_r_ins
                self.update_grasp_covariance(part)

        # Proprioceptive grasp-continuity invariant: if the jaws closed all the way to close_cmd
        # during raise, the part slipped out and flying empty jaws down into the bore would only
        # disturb already-placed parts on the fixture.
        if (
            getattr(self, "sim", None) is not None
            and hasattr(self.sim, "gripper")
            and gap_for_g2f_cmd(float(self.sim.gripper())) < gap_for_g2f_cmd(float(close)) + 0.002
        ):
            self.grasp_tracking.get(part, {})["active"] = False
            self.open_gripper_for_regrasp()
            out["failure"] = "dropped during raise"
            self.events.append(out)
            return out

        # Compute bore target and plan concentric insertion trajectory.
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        spec_b = PARTS[mid]
        L = float(spec_b["length"])
        hh = float(spec_b["head_height"])
        under_head_x = 0.5 * (L - hh)
        rest_offset = float(washer_thickness) if on_washer else -bolt_head_sink_m(mid, seat)
        bore_top = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        centre_seated = bore_top + n_hat * (rest_offset - under_head_x)

        Tbolt, _ = self.bolt_pose_world_and_covariance(part)
        if Tbolt is None:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "held bolt pose unavailable before insertion"
            self.events.append(out)
            return out

        Ttool = self.tool_pose_world()
        rel_ins = np.linalg.inv(Ttool) @ Tbolt
        axis_now = Tbolt[:3, 0] / max(float(np.linalg.norm(Tbolt[:3, 0])), 1e-9)
        corr_ins, _ = Rotation.align_vectors([n_hat], [axis_now])
        R_part_base = corr_ins.as_matrix() @ Tbolt[:3, :3]
        R_al_base = corr_ins.as_matrix() @ Ttool[:3, :3]
        base_yaw = self._upright_pad_yaw_delta(R_al_base, fyaw)

        dz_above = L + 0.045 + max(0.0, -rest_offset)
        max_rel = max(0.012, L - 0.015)
        dz_rel_cands = [
            d for d in (0.001, 0.003, 0.005, 0.012, 0.020, 0.030, 0.042, 0.052, 0.064, 0.076) if d <= max_rel
        ]
        if not dz_rel_cands:
            dz_rel_cands = [0.005]
        dz_mouth = max(0.018, L - 0.015)
        q_cur = self.sim.q()
        g_plan = max(float(close), float(self.sim.gripper()))
        rel_cov = self.relative_fixture_covariance(part, poses)
        part_rel_ins = (rel_ins[:3, :3], rel_ins[:3, 3])
        chosen_plan = None
        for dz_rel in dz_rel_cands:
            for deg in (0, 90, 180, 270, 45, 135, 225, 315):
                Rz_d = Rotation.from_euler("z", base_yaw + math.radians(deg)).as_matrix()
                R_part_t = Rz_d @ R_part_base
                T_part_seated = np.eye(4)
                T_part_seated[:3, :3] = R_part_t
                T_part_seated[:3, 3] = centre_seated
                T_tool_seated = T_part_seated @ np.linalg.inv(rel_ins)
                R_t = T_tool_seated[:3, :3]
                p_above = T_tool_seated[:3, 3] + n_hat * dz_above
                p_mouth = T_tool_seated[:3, 3] + n_hat * dz_mouth
                p_rel = T_tool_seated[:3, 3] + n_hat * dz_rel
                sols_ab = ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_above, R_t)), q_cur
                )
                q_ab = next(
                    (
                        q
                        for q in sols_ab
                        if all(robot_limits_ok(q_cur + (k / 20.0) * (q - q_cur)) for k in range(1, 21))
                        and (
                            fpose is None
                            or all(
                                mujoco_fixture_robot_penetration(
                                    q_cur + s * (q - q_cur),
                                    fpose,
                                    g_plan,
                                    table_plane=tplane,
                                    check_self=True,
                                )[0]
                                == 0.0
                                for s in (0.2, 0.4, 0.6, 0.8, 1.0)
                            )
                        )
                    ),
                    None,
                )
                if q_ab is None:
                    continue
                if not self._joint_path_chance_clearance(
                    q_cur,
                    q_ab,
                    g_plan,
                    fx,
                    fyaw,
                    part_class=mid,
                    part_rel=part_rel_ins,
                    covariance=rel_cov,
                    fixture_pose=fpose,
                    table_plane=tplane,
                    n_segments=8,
                )["feasible"]:
                    continue
                if any(
                    swept_fixture_clearance(
                        self.pinch_pos_for_q(q_cur + (k / 12.0) * (q_ab - q_cur)),
                        self.tool_rotation_for_q(q_cur + (k / 12.0) * (q_ab - q_cur)),
                        self.pinch_pos_for_q(q_cur + ((k + 1) / 12.0) * (q_ab - q_cur)),
                        self.tool_rotation_for_q(q_cur + ((k + 1) / 12.0) * (q_ab - q_cur)),
                        fx,
                        fyaw,
                        gap_for_g2f_cmd(g_plan),
                        mid,
                        part_rel=part_rel_ins,
                        fixture_pose=fpose,
                        table_plane=tplane,
                    )[0]
                    < 0.005
                    for k in range(12)
                ):
                    continue
                sols_rl = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_rel, R_t)), q_ab)
                q_rl = next(
                    (
                        q
                        for q in sols_rl
                        if robot_limits_ok(q)
                        and (
                            fpose is None
                            or mujoco_fixture_robot_penetration(
                                q, fpose, g_plan, table_plane=tplane, check_self=True
                            )[0]
                            == 0.0
                        )
                    ),
                    None,
                )
                if q_rl is None:
                    continue
                if not self._joint_path_chance_clearance(
                    q_ab,
                    q_rl,
                    g_plan,
                    fx,
                    fyaw,
                    part_class=None,
                    covariance=poses.get("fixture", (None, None, None))[2],
                    fixture_pose=fpose,
                    table_plane=tplane,
                    n_segments=8,
                )["feasible"]:
                    continue
                if (
                    swept_fixture_clearance(
                        p_above,
                        R_t,
                        p_rel,
                        R_t,
                        fx,
                        fyaw,
                        gap_for_g2f_cmd(g_plan),
                        None,
                        fixture_pose=fpose,
                        table_plane=tplane,
                    )[0]
                    < 0.002
                ):
                    continue
                min_margin = min(
                    robot_limits_margin(q_cur + (k / 20.0) * (q_ab - q_cur)) for k in range(1, 21)
                )
                min_margin = min(min_margin, robot_limits_margin(q_rl))
                dq_cost = (
                    float(np.linalg.norm(q_ab - q_cur))
                    + float(np.linalg.norm(q_rl - q_ab))
                    + 0.05 / max(min_margin, 0.002)
                )
                if chosen_plan is None or dq_cost < chosen_plan[0]:
                    chosen_plan = (dq_cost, p_above, p_mouth, p_rel, R_t, q_ab, q_rl, dz_rel)
            if chosen_plan is not None:
                break

        if chosen_plan is None:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "no feasible bore insertion pose"
            self.events.append(out)
            return out

        _cost, p_above, p_mouth, p_rel, R_t, q_ab, q_rl, dz_rel = chosen_plan
        rel_cov = self.relative_fixture_covariance(part, poses)
        # 1. Transit high above bore mouth along the verified collision-free joint-space path.
        m_above = self.move_to_q_checked(
            q_ab,
            close,
            q_tol=0.010,
            part_class=mid,
            part_name=part,
            uncertainty_cov=rel_cov,
        )
        if not m_above.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = f"transit above bore failed: {m_above.reason}"
            self.events.append(out)
            return out

        # Closed-loop horizontal bore-centering trim from a fresh observation at p_above:
        # measures actual in-hand slip relative to the current tool pose (decoupled from
        # m_above's joint-tolerance residual) before descending into the bore mouth.
        if getattr(self, "sim", None) is not None and hasattr(self, "_wait_for_observation_after"):
            self._wait_for_observation_after(self._sim_time())
            Tbolt_ab, _ = self.bolt_pose_world_and_covariance(part)
            if Tbolt_ab is not None:
                p_bolt_expected = (self.tool_pose_world() @ rel_ins)[:3, 3]
                err_vec = Tbolt_ab[:3, 3] - p_bolt_expected
                err_h = err_vec - float(np.dot(err_vec, n_hat)) * n_hat
                err_norm = float(np.linalg.norm(err_h))
                if 0.0015 < err_norm <= 0.020:
                    p_above_c = p_above - err_h
                    p_mouth_c = p_mouth - err_h
                    p_rel_c = p_rel - err_h
                    if (
                        swept_fixture_clearance(
                            p_above_c,
                            R_t,
                            p_rel_c,
                            R_t,
                            fx,
                            fyaw,
                            gap_for_g2f_cmd(g_plan),
                            None,
                            fixture_pose=fpose,
                            table_plane=tplane,
                        )[0]
                        >= 0.002
                    ):
                        m_trim = self.move_pinch_checked(
                            p_above_c,
                            R_t,
                            close,
                            0.0015,
                            0.03,
                            0.10,
                            part_class=None,
                            sweep_margin=-0.002,
                        )
                        if m_trim.ok:
                            p_above = p_above_c
                            p_mouth = p_mouth_c
                            p_rel = p_rel_c
                            sols_rl_c = ur_ik.nearest_branch(
                                ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_rel, R_t)), self.sim.q()
                            )
                            if sols_rl_c and robot_limits_ok(sols_rl_c[0]):
                                q_rl = sols_rl_c[0]

        # 2. Slow concentric vertical descent into bore mouth then to release height.
        # Horizontal transit above the fixture checked full held-part swept clearance; during
        # straight concentric in-bore insertion the shank intentionally enters the 2 mm-clearance
        # bore while robot/gripper clearance against the fixture remains strictly enforced.
        xy_shift = np.zeros(3, dtype=np.float64)
        if dz_mouth > dz_rel + 0.005:
            m_mouth = self.move_pinch_checked(
                p_mouth,
                R_t,
                close,
                0.0015,
                0.03,
                0.08,
                part_class=None,
                sweep_margin=-0.002,
            )
            if not m_mouth.ok and m_mouth.reason == "progress stall":
                # Compliant concentric chamfer search over the 2-sigma posterior uncertainty disk
                # (3 mm cardinals + 5 mm diagonals) when the shank tip catches on the bore/washer lip.
                for ox, oy in (
                    (0.003, 0.0),
                    (-0.003, 0.0),
                    (0.0, 0.003),
                    (0.0, -0.003),
                    (0.0035, 0.0035),
                    (-0.0035, 0.0035),
                    (0.0035, -0.0035),
                    (-0.0035, -0.0035),
                ):
                    cand_shift = np.array([ox, oy, 0.0], dtype=np.float64)
                    self.move_pinch_checked(
                        p_above + cand_shift,
                        R_t,
                        close,
                        0.002,
                        0.03,
                        0.12,
                        part_class=None,
                        sweep_margin=-0.002,
                    )
                    m_try = self.move_pinch_checked(
                        p_mouth + cand_shift,
                        R_t,
                        close,
                        0.0015,
                        0.03,
                        0.06,
                        part_class=None,
                        sweep_margin=-0.002,
                    )
                    if m_try.ok:
                        m_mouth = m_try
                        xy_shift = cand_shift
                        break
            if not m_mouth.ok:
                sols_m = ur_ik.nearest_branch(
                    ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_mouth + xy_shift, R_t)), self.sim.q()
                )
                if sols_m:
                    m_mouth = self.move_to_q_checked(
                        sols_m[0], close, q_tol=0.004, part_class=None, sweep_margin=-0.003
                    )
        else:
            m_mouth = MoveResult(True, 0.0, 0.0)
        # Return to the nominal bore axis once the shank has cleared the mouth chamfer so a
        # lateral chamfer search offset does not pin the seated bolt against the bore wall.
        m_rel = self.move_pinch_checked(
            p_rel,
            R_t,
            close,
            0.0015,
            0.03,
            0.05,
            part_class=None,
            sweep_margin=-0.002,
        )
        if not m_rel.ok:
            m_rel = self.move_to_q_checked(q_rl, close, q_tol=0.005, part_class=None, sweep_margin=-0.003)
        if not m_mouth.ok and not m_rel.ok:
            if getattr(self, "sim", None) is not None and hasattr(self.sim, "hold"):
                self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = f"in-bore descent failed: mouth={m_mouth.reason}, rel={m_rel.reason}"
            self.events.append(out)
            return out

        # 3. Release and retreat straight up
        self.hold_gripper(1.0, 0.8)
        if hasattr(self, "grasp_tracking"):
            self.grasp_tracking.pop(part, None)
        if hasattr(self, "grasp_evidence"):
            self.grasp_evidence.pop(part, None)
        self._clear_held_class_prior()
        p_ret = self.pinch_pos_world() + n_hat * 0.10
        self._move_pinch_or_ik(p_ret, R_t, 1.0, fpose, tplane, pos_tol=0.010, ori_tol=0.10, max_lin=0.22)
        self.hold_gripper(1.0, 0.5)

        # 4. Camera-fed verification of bolt seated in bore (direct pose check + multi-view CAD head check)
        verified, best_obs = self.verify_bolt_in_hole_with_wrist(
            part, mid, seat, on_washer=on_washer, washer_thickness=washer_thickness
        )
        if verified:
            self.verified_seats[(part, seat)] = True
        out.update(
            {
                "dz_rel": dz_rel,
                "mouth_ok": bool(m_mouth.ok),
                "release_move_ok": bool(m_rel.ok),
                "verified_obs": best_obs,
                "protective_stop": self.sim.stop,
                "ok": bool(verified and self.sim.stop is None),
            }
        )
        if not out["ok"]:
            out["failure"] = "bolt not verified in bore"
        self.events.append(out)
        return out

    def verify_bolt_in_hole_with_wrist(
        self,
        part: str,
        mid: str,
        seat: str,
        *,
        on_washer: bool = False,
        washer_thickness: float = 0.0,
    ) -> tuple[bool, dict]:
        """Verify a bolt is seated head-up in a fixture bore via direct pose or multi-view wrist CAD head fit."""
        from scipy.spatial.transform import Rotation

        poses = self.scene_parts()
        if "fixture" not in poses:
            return False, {"failure": "fixture unobserved"}
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses)
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        spec_b = PARTS[mid]
        L = float(spec_b["length"])
        hh = float(spec_b["head_height"])
        under_head_x = 0.5 * (L - hh)
        rest_offset = float(washer_thickness) if on_washer else -bolt_head_sink_m(mid, seat)
        bore_top = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        seat_info = FIXTURE_SEATS_LOCAL[seat]
        expected_under_head_z = float(bore_top[2]) + rest_offset
        look_pos = bore_top + n_hat * (rest_offset + 0.5 * hh)

        provider = getattr(getattr(self, "sim", None), "provider", None)
        if provider is not None:
            view_ev = self.observe_bolt_axis_with_wrist(
                f"verify_{seat}",
                look_pos,
                mid,
                elev_range=(math.radians(35.0), math.radians(60.0)),
                az_range=(0.0, 2.0 * math.pi),
            )
            if not view_ev.get("ok"):
                self.observe_bolt_axis_with_wrist(f"verify_{seat}", look_pos, mid, expected_axis=n_hat)
            self._wait_for_observation_after(self._sim_time())

        # 1. Check direct perceived bolt pose first (fast path when tracker sees the bolt clearly)
        poses_after = self.scene_parts()
        axis_tol = max(0.008, 0.5 * (float(seat_info["diameter"]) - float(spec_b["diameter"])) + 0.006)
        for pid, (m_c, T_c, _cov_c) in poses_after.items():
            if pid == "fixture":
                continue
            if PARTS.get(m_c, {}).get("kind") != "bolt" and pid != part:
                continue
            Tw_c = self.part_pose_world(T_c)
            ax_c = Tw_c[:3, 0] / max(float(np.linalg.norm(Tw_c[:3, 0])), 1e-9)
            uh_c = Tw_c[:3, 3] + ax_c * under_head_x
            xy_err = float(np.linalg.norm(uh_c[:2] - bore_top[:2]))
            z_err = abs(float(uh_c[2]) - expected_under_head_z)
            tilt_c = float(math.acos(max(-1.0, min(1.0, float(np.dot(ax_c, n_hat))))))
            if xy_err <= axis_tol and z_err <= 0.015 and tilt_c <= UPRIGHT_TILT_RAD + math.radians(8.0):
                return True, {
                    "mode": "direct_pose",
                    "pid": pid,
                    "xy_err": xy_err,
                    "z_err": z_err,
                    "tilt_deg": math.degrees(tilt_c),
                }

        if provider is None:
            return False, {"mode": "direct_pose", "failure": "bolt not in bore"}

        # 2. Multi-view CAD head verification: when the shank is buried inside the solid fixture block,
        # score the visible hex head (x >= under_head_x - 3 mm) against empty bore and lying-on-top alternatives.
        perc = getattr(provider, "perception", None)
        wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
        hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
        if perc is None or wframe is None or hmaps is None or mid not in perc.objects.cad:
            return False, {"mode": "wrist_cad", "failure": "no wrist verification exposure"}

        poses_v = self.scene_parts()
        fpose_v = fixture_pose_world(poses_v) if "fixture" in poses_v else fpose
        evs, arm_masks_full = self._verification_view_evidences(
            fpose_v, provider, perc, wframe, hmaps, exclude_pids={part}
        )
        verts_full = np.asarray(perc.objects.cad[mid][0], dtype=np.float64)
        head_mask = verts_full[:, 0] >= (under_head_x - 0.003)
        verts_head = verts_full[head_mask] if int(np.sum(head_mask)) >= 12 else verts_full

        # Nominal head-up bolt pose in fixture frame: local +X -> fixture +Z (Ry(-pi/2))
        R_head_up = Rotation.from_euler("y", -math.pi / 2.0).as_matrix()
        z_centre_loc = float(seat_info["top_z"]) + rest_offset - under_head_x
        T_seated = fpose_v.copy()
        T_seated[:3, :3] = fpose_v[:3, :3] @ R_head_up
        T_seated[:3, 3] = (
            fpose_v[:3, :3] @ np.array([seat_info["xy"][0], seat_info["xy"][1], z_centre_loc])
            + fpose_v[:3, 3]
        )

        cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
        for dyaw_deg in (0.0, 20.0, 40.0):
            R_dy = Rotation.from_euler("z", math.radians(dyaw_deg)).as_matrix()
            for dx in (-0.003, 0.0, 0.003):
                for dy in (-0.003, 0.0, 0.003):
                    if math.hypot(dx, dy) > 0.0035:
                        continue
                    T_c = T_seated.copy()
                    T_c[:3, :3] = fpose_v[:3, :3] @ R_dy @ R_head_up
                    T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, 0.0])
                    cands.append(("seated", T_c))
        # High-stuck and lying-on-top alternatives (prevent false accept when bolt falls sideways on rim/washer)
        for dz_hi in (0.025, 0.045):
            T_hi = T_seated.copy()
            T_hi[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([0.0, 0.0, dz_hi])
            cands.append(("stuck_high", T_hi))
        z_lying_loc = float(seat_info["top_z"]) + max(0.0, rest_offset) + 0.5 * float(spec_b["across_flats"])
        for lyaw_deg in (0.0, 45.0, 90.0, 135.0):
            R_ly = Rotation.from_euler("z", math.radians(lyaw_deg)).as_matrix()
            for dx_ly, dy_ly in ((0.0, 0.0), (0.020, 0.0), (-0.020, 0.0), (0.0, 0.020), (0.0, -0.020)):
                T_ly = np.eye(4, dtype=np.float64)
                T_ly[:3, :3] = fpose_v[:3, :3] @ R_ly
                T_ly[:3, 3] = (
                    fpose_v[:3, :3]
                    @ np.array([seat_info["xy"][0] + dx_ly, seat_info["xy"][1] + dy_ly, z_lying_loc])
                    + fpose_v[:3, 3]
                )
                cands.append(("lying_top", T_ly))

        roi_poses = [T_seated, *[T_c for tag, T_c in cands if tag == "lying_top"]]
        rois, rays_roi, visible_fn_full = self._build_verification_rois(
            verts_full, evs, arm_masks_full, roi_poses, bore_radius=0.0
        )
        _, _, visible_fn_head = self._build_verification_rois(
            verts_head, evs, arm_masks_full, [T_seated], bore_radius=0.0
        )
        ev_w = evs["wrist"]
        head_roi_frac = 0.0
        if rois["wrist"].any():
            vis_s = visible_fn_head(T_seated, ev_w, rois["wrist"], rays_roi["wrist"])
            p_in_seat = float(ev_w.part_probability[rois["wrist"]][vis_s].mean()) if np.any(vis_s) else 0.0
            head_roi_frac = float(np.sum(vis_s)) / max(float(np.sum(rois["wrist"])), 1.0)
        else:
            p_in_seat = 0.0

        d_w = max(float(np.linalg.norm(ev_w.T[:3, 3] - look_pos)), 0.1)
        scale_w = float(ev_w.K[0, 0]) / d_w
        view_weights: dict[str, float] = {"wrist": 1.0}
        for v_s in ("left", "right"):
            if v_s in evs:
                d_s = max(float(np.linalg.norm(evs[v_s].T[:3, 3] - look_pos)), 0.1)
                view_weights[v_s] = min(1.0, (float(evs[v_s].K[0, 0]) / d_s) / scale_w)

        best_sc, best_tag = float("-inf"), "empty"
        best_seated, best_other = float("-inf"), float("-inf")
        for tag, T_c in cands:
            is_lying = tag == "lying_top"
            cand_verts = verts_full if is_lying else verts_head
            cand_vis_fn = visible_fn_full if is_lying else visible_fn_head
            tot = self._score_multiview_cad(
                cand_verts,
                T_c,
                evs,
                rois,
                rays_roi,
                cand_vis_fn,
                side_weight=view_weights,
                edge_weight=0.15,
            )
            if tag == "seated":
                best_seated = max(best_seated, tot)
            else:
                best_other = max(best_other, tot)
            if tot > best_sc:
                best_sc, best_tag = tot, tag

        # Scale required ROI-mean log-likelihood margin with the seated head's pixel fraction inside
        # the multi-pose ROI so small fasteners (e.g. M16) are not penalized for smaller projected area.
        req_margin = min(0.50, max(0.12, 3.0 * head_roi_frac))
        ok = bool(best_tag == "seated" and p_in_seat >= 0.25 and (best_seated - best_other) >= req_margin)
        return ok, {
            "mode": "wrist_cad",
            "best_tag": best_tag,
            "p_in_seat": round(p_in_seat, 3),
            "best_seated": round(best_seated, 2),
            "best_other": round(best_other, 2),
        }

    def place_bolt_in_tray(self, part: str, rebind_fn=None) -> dict:
        """Pick a bolt and place it cleanly inside the fixture tray (any lying/resting pose)."""
        out = {"part": part, "seat": "tray", "primitive": "place_bolt_in_tray", "ok": False}
        pick = self.pick_flat_bolt_head(part, rebind_fn=rebind_fn)
        part = pick.get("part", part)
        out["part"] = part
        out["pick"] = pick
        if not pick.get("ok"):
            out["failure"] = "pick failed"
            self.events.append(out)
            return out
        close = float(pick.get("close_cmd", self.sim.gripper()))
        poses = self.scene_parts()
        mid, _ = self._resolve_bolt_class_posterior(part, poses)
        if mid is None:
            mid = getattr(self, "_bound_classes", {}).get(part, "bolt_m24x70")
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        res = self.release_held_part_in_tray(
            part,
            mid,
            close,
            fx,
            fyaw,
            fpose,
            tplane,
            release_hold_s=0.8,
        )
        if res.ok:
            self.verified_seats[(part, "tray")] = True
            out["ok"] = True
        else:
            out["failure"] = f"tray placement failed: {res.reason}"
        self.events.append(out)
        return out
