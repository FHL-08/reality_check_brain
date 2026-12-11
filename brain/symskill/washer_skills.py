"""Washer manipulation skill primitives (flat pick, bore seating, tray placement, standing-bolt threading)."""

from __future__ import annotations

import math

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.collision import (
    FIXTURE_SEATS_LOCAL,
    GRASP_CONTACT_COMPRESSION_M,
    PARTS,
    UPRIGHT_TILT_RAD,
    R_down_with_yaw,
    chance_swept_fixture_clearance,
    fixture_pose_world,
    g2f_cmd_for_gap,
    gap_for_g2f_cmd,
    mujoco_fixture_robot_penetration,
    seat_world_pos,
)


class WasherSkillsMixin:
    """Mixin providing flat washer pick and placement primitives for HybridExecutor."""

    def _resolve_washer_class(self, part: str, poses: dict, part_class: str | None = None) -> str:
        if part_class in PARTS and PARTS[part_class].get("kind") == "washer":
            return part_class
        bound = getattr(self, "_bound_classes", {}).get(part)
        if bound in PARTS and PARTS[bound].get("kind") == "washer":
            return bound
        if part in poses and PARTS.get(poses[part][0], {}).get("kind") == "washer":
            return str(poses[part][0])
        return "washer_m33"

    def pick_flat_washer(
        self,
        part: str,
        preferred_yaw: float | None = None,
        *,
        part_class: str | None = None,
    ) -> dict:
        """Pick a flat washer across its outer diameter with compliant table descent and grasp verification."""
        from brain.symskill.sim_interface import robot_limits_ok

        out = {"part": part, "primitive": "pick_flat_washer", "ok": False}
        poses = self.scene_parts()
        if part not in poses:
            out["failure"] = "washer unobserved"
            self.events.append(out)
            return out

        self._set_held_class_prior_for_part(part)
        self.capture_visible_table_reference(part)
        mid = self._resolve_washer_class(part, poses, part_class)
        spec = PARTS[mid]
        od = float(spec["outer_diameter"])
        thickness = float(spec["thickness"])
        preopen = g2f_cmd_for_gap(od + 0.024)
        # Scale over-closure strictly below disc thickness (0.85 * t): opposing rim pinch forces
        # invert the restoring torque once penetration exceeds the rim thickness t, rolling thin
        # rigid discs (e.g. M12 2.5 mm, M20 3.0 mm) out of the jaws during transit.
        squeeze = min(0.010, max(0.0015, 0.85 * thickness))
        close_cmd = g2f_cmd_for_gap(max(0.2 * od, od - squeeze))

        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        Tw = self.part_pose_world(poses[part][1])
        centre = Tw[:3, 3].copy()
        table_z = float(self.table_z_at(centre[:2]))
        grasp_z = (
            float(centre[2])
            if float(centre[2]) > table_z + 0.015
            else table_z + min(0.0015, 0.5 * thickness)
        )
        p_grasp = np.array([float(centre[0]), float(centre[1]), grasp_z], dtype=np.float64)
        p_hover = p_grasp + np.array([0.0, 0.0, 0.075], dtype=np.float64)
        p_high = np.array([float(centre[0]), float(centre[1]), max(table_z + 0.24, 0.26)], dtype=np.float64)

        base_yaw = (fyaw + math.pi / 2.0) if preferred_yaw is None else float(preferred_yaw)
        fixture_cov = poses["fixture"][2] if "fixture" in poses else None
        pad_comp = GRASP_CONTACT_COMPRESSION_M + 0.004
        q_cur = self.sim.q()

        best_cand = None
        for deg in range(0, 360, 15):
            yaw = ((base_yaw + math.radians(deg)) + math.pi) % (2.0 * math.pi) - math.pi
            R_pick = R_down_with_yaw(yaw)
            ch = chance_swept_fixture_clearance(
                p_hover,
                R_pick,
                p_grasp,
                R_pick,
                fx,
                fyaw,
                gap_for_g2f_cmd(preopen),
                covariance=fixture_cov,
                fixture_pose=fpose,
                table_plane=tplane,
                pad_table_compliance_m=pad_comp,
            )
            if not ch["feasible"]:
                continue
            sols = ur_ik.nearest_branch(ur_ik.ik_tcp_all(self.tcp_target_for_pinch(p_grasp, R_pick)), q_cur)
            q_grasp = next(
                (
                    q
                    for q in sols
                    if robot_limits_ok(q)
                    and (
                        fpose is None
                        or mujoco_fixture_robot_penetration(
                            q, fpose, preopen, table_plane=tplane, pad_table_compliance_m=pad_comp
                        )[0]
                        == 0.0
                    )
                ),
                None,
            )
            if q_grasp is None:
                continue
            dq = float(np.linalg.norm(q_grasp - q_cur))
            if best_cand is None or dq < best_cand[0]:
                best_cand = (dq, yaw, R_pick)

        if best_cand is None:
            out["failure"] = "no feasible washer grasp yaw"
            self.events.append(out)
            return out

        _dq, chosen_yaw, R_pick = best_cand
        # 1. Lift clear above fixture if low, then move to high approach with pre-opened jaws
        p_now = self.pinch_pos_world()
        if float(p_now[2]) < 0.22:
            self._move_pinch_or_ik(
                np.array([float(p_now[0]), float(p_now[1]), 0.26], dtype=np.float64),
                self.current_tool_rotation(),
                preopen,
                fpose,
                tplane,
            )
        m_hi = self._move_pinch_or_ik(p_high, R_pick, preopen, fpose, tplane)
        if not m_hi.ok:
            out["failure"] = f"high approach failed: {m_hi.reason}"
            self.events.append(out)
            return out

        # 2. Descend to hover
        m_hov = self.move_pinch_checked(
            p_hover, R_pick, preopen, 0.005, 0.06, 0.18, pad_table_compliance_m=pad_comp
        )
        if not m_hov.ok:
            out["failure"] = f"hover descent failed: {m_hov.reason}"
            self.events.append(out)
            return out

        # 3. Visual-servo descent onto the thin washer when camera-fed, else direct checked descent
        if getattr(getattr(self, "sim", None), "provider", None) is not None and hasattr(
            self, "servo_descent_to_grasp"
        ):

            def _washer_target(T_est: np.ndarray):
                c_s = np.asarray(T_est, dtype=np.float64)[:3, 3]
                tz_s = float(self.table_z_at(c_s[:2]))
                p_s = np.array(
                    [float(c_s[0]), float(c_s[1]), tz_s + min(0.0015, 0.5 * thickness)],
                    dtype=np.float64,
                )
                return p_s, R_pick

            m_dn, _servo_info = self.servo_descent_to_grasp(
                part,
                mid,
                Tw,
                _washer_target,
                preopen,
                pos_tol=0.003,
                ori_tol=0.05,
                pad_table_compliance_m=pad_comp,
            )
        else:
            m_dn = self.move_pinch_checked(
                p_grasp, R_pick, preopen, 0.003, 0.04, 0.08, pad_table_compliance_m=pad_comp
            )
        if not m_dn.ok:
            out["failure"] = f"grasp descent failed: {m_dn.reason}"
            self.events.append(out)
            return out

        # 4. Close jaws across washer OD and record rigid attachment.
        # After closed-loop visual servoing centers the jaws on the circular washer, the washer center
        # lies on the pinch XY axis; clamp pre-close XY offset tightly to avoid biasing bore placement.
        self.hold_gripper(close_cmd, 0.6)
        Ttool_close = self.tool_pose_world()
        poses_close = self.scene_parts()
        Tw_close = self.part_pose_world(poses_close[part][1]) if part in poses_close else Tw
        rel_close = np.linalg.inv(Ttool_close) @ Tw_close
        # Symmetric parallel-jaw closure after visual-servo centering self-centers a circular
        # washer on the pinch XY axis; zeroing horizontal offset prevents pre-close perception
        # noise from biasing concentric bore placement.
        rel_close[:2, 3] = 0.0
        if hasattr(self, "init_grasp_tracking"):
            self.init_grasp_tracking(part, mid, rel_close)

        # 5. Lift clear of table and verify grasp
        p_lift = self.pinch_pos_world() + np.array([0.0, 0.0, 0.11], dtype=np.float64)
        m_lift = self.move_pinch_checked(
            p_lift,
            R_pick,
            close_cmd,
            0.006,
            0.06,
            0.14,
            part_class=mid,
            part_name=part,
            pad_table_compliance_m=pad_comp,
        )
        lift_end = self._sim_time()
        gap_now = gap_for_g2f_cmd(float(self.sim.gripper()))
        cmd_gap = gap_for_g2f_cmd(close_cmd)
        # Real washer grasp stalls jaws measurably above unloaded 2F-140 settle (cmd_gap - 0.49 mm);
        # thin discs clamped at 0.85*t stall ~0.15-0.35 mm above unloaded settle.
        stalled_on_part = (gap_now >= cmd_gap - 0.00035) and (
            (od - GRASP_CONTACT_COMPRESSION_M - 0.008) <= gap_now <= (od + 0.012)
        )
        if (
            hasattr(self, "_finish_checkpoint_lift")
            and getattr(getattr(self, "sim", None), "provider", None) is not None
        ):
            ckpt_ok, ckpt, rel_fin = self._finish_checkpoint_lift(
                part, mid, od, close_cmd, rel_close, lift_end
            )
            rel_fin = np.asarray(rel_fin, dtype=np.float64).copy()
            rel_fin[:2, 3] = 0.0
            if part in getattr(self, "grasp_tracking", {}):
                self.grasp_tracking[part]["rel"] = rel_fin.copy()
            if part in getattr(self, "grasp_evidence", {}):
                self.grasp_evidence[part]["rel"] = rel_fin.copy()
            grasp_ok = bool(ckpt_ok or (stalled_on_part and m_lift.ok))
            if grasp_ok and not ckpt_ok:
                self.grasp_evidence[part] = {
                    "verified": True,
                    "rel": rel_fin.copy(),
                    "aperture_part_width": od,
                    "aperture_slack": 0.014,
                    "measured_aperture_gap": gap_now,
                    "aperture_consistent": True,
                    "grasp_checkpoint": ckpt,
                }
        else:
            grasp_ok = bool(stalled_on_part and m_lift.ok)
            if grasp_ok:
                self.grasp_evidence[part] = {
                    "verified": True,
                    "rel": rel_close.copy(),
                    "aperture_part_width": od,
                    "aperture_slack": 0.014,
                    "measured_aperture_gap": gap_now,
                    "aperture_consistent": True,
                }

        if not grasp_ok:
            self.open_gripper_for_regrasp(retreat_clear=True)
            if hasattr(self, "grasp_tracking"):
                self.grasp_tracking.pop(part, None)
            if hasattr(self, "grasp_evidence"):
                self.grasp_evidence.pop(part, None)
            self._clear_held_class_prior()
            out["failure"] = f"washer grasp verification failed (gap={gap_now:.4f}, od={od:.4f})"
            self.events.append(out)
            return out

        out.update(
            {
                "ok": True,
                "close_cmd": close_cmd,
                "yaw": chosen_yaw,
                "gap": gap_now,
                "part_class": mid,
            }
        )
        self.events.append(out)
        return out

    def _live_held_washer_offset(
        self,
        part: str,
        mid: str,
        poses: dict,
        n_hat: np.ndarray,
        fallback: np.ndarray,
    ) -> np.ndarray:
        """Closed-loop horizontal offset of a held flat washer from the pinch centre."""
        if part not in poses:
            return fallback
        Tw_now = self.part_pose_world(poses[part][1])
        live_off = Tw_now[:3, 3] - self.pinch_pos_world()
        live_off_h = live_off - float(np.dot(live_off, n_hat)) * n_hat
        if float(np.linalg.norm(live_off_h)) <= 0.5 * float(PARTS[mid]["outer_diameter"]):
            # Precision-weighted fusion between mechanically centered visual-servoed grasp prior
            # (sigma = 1.5 mm) and occluded side-camera held-washer observation (sigma = 10 mm).
            w_p = 1.0 / (0.0015**2)
            w_m = 1.0 / (0.010**2)
            return (w_p * np.asarray(fallback, dtype=np.float64) + w_m * live_off_h) / (w_p + w_m)
        return fallback

    def place_washer_over_bore(
        self,
        part: str,
        seat: str,
        *,
        part_class: str | None = None,
    ) -> dict:
        """Pick (if needed) and seat a flat washer concentrically over a fixture bore, then verify with wrist."""
        out = {"part": part, "seat": seat, "primitive": "place_washer_over_bore", "ok": False}
        poses = self.scene_parts()
        mid = self._resolve_washer_class(part, poses, part_class)
        if not self.grasp_evidence.get(part, {}).get("verified"):
            pick = self.pick_flat_washer(part, part_class=mid)
            out["pick"] = pick
            if not pick.get("ok"):
                out["failure"] = f"pick failed: {pick.get('failure')}"
                self.events.append(out)
                return out
            close_cmd = float(pick["close_cmd"])
        else:
            close_cmd = float(self.sim.gripper())

        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)
        spec = PARTS[mid]
        thickness = float(spec["thickness"])
        bore_top = seat_world_pos(fx, fyaw, seat, fixture_pose=fpose)
        R_cur = self.current_tool_rotation()
        R_place = R_down_with_yaw(math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0])))
        part_offset = self.grasp_part_offset_world(part, R_place)
        # Flat-picked washers sit at the pinch Z plane; keep only horizontal XY offset so depth noise
        # never shifts release height into or far above the seat.
        part_offset = part_offset - float(np.dot(part_offset, n_hat)) * n_hat

        # Washer centre sits flat on bore top face; release 4 mm above to prevent drop bounce while clearing fixture top.
        p_seat_centre = bore_top + n_hat * (0.5 * thickness + 0.004)
        p_place = p_seat_centre - part_offset
        p_above = p_place + n_hat * 0.085
        p_transit = np.array([p_above[0], p_above[1], max(float(p_above[2]), 0.24)], dtype=np.float64)

        m_tr = self._move_pinch_or_ik(
            p_transit, R_place, close_cmd, fpose, tplane, part_class=mid, part_name=part
        )
        m_ab = (
            self._move_pinch_or_ik(
                p_above,
                R_place,
                close_cmd,
                fpose,
                tplane,
                pos_tol=0.002,
                ori_tol=0.03,
                part_class=mid,
                part_name=part,
            )
            if m_tr.ok
            else m_tr
        )
        if m_ab.ok:
            # Close-range overhead wrist observation directly above the bore refines both
            # fixture bore_top and live held-washer offset before concentric descent.
            self._wait_for_observation_after(self._sim_time())
            poses_ab = self.scene_parts()
            part_offset = self._live_held_washer_offset(part, mid, poses_ab, n_hat, part_offset)
            if "fixture" in poses_ab:
                fx_ab, fyaw_ab = self.fixture_state(poses_ab)
                fpose_ab = fixture_pose_world(poses_ab)
                bore_top = seat_world_pos(fx_ab, fyaw_ab, seat, fixture_pose=fpose_ab)
                fpose = fpose_ab
                fx, fyaw = fx_ab, fyaw_ab
            p_seat_centre = bore_top + n_hat * (0.5 * thickness + 0.004)
            p_place = p_seat_centre - part_offset
        m_dn = (
            self.move_pinch_checked(
                p_place,
                R_place,
                close_cmd,
                0.0015,
                0.03,
                0.06,
                part_class=None,
                sweep_margin=-0.004,
            )
            if m_ab.ok
            else m_ab
        )
        if not m_dn.ok:
            self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = f"bore placement descent failed: {m_dn.reason}"
            self.events.append(out)
            return out

        # Gentle release and vertical retreat
        self.hold_gripper(1.0, 0.7)
        if hasattr(self, "grasp_tracking"):
            self.grasp_tracking.pop(part, None)
        if hasattr(self, "grasp_evidence"):
            self.grasp_evidence.pop(part, None)
        self._clear_held_class_prior()
        self._move_pinch_or_ik(p_above, R_place, 1.0, fpose, tplane)
        self.hold_gripper(1.0, 0.4)

        # Camera-fed verification of washer over bore
        self.observe_bolt_axis_with_wrist(
            part, bore_top + n_hat * (0.5 * thickness), mid, expected_axis=n_hat
        )
        self._wait_for_observation_after(self._sim_time())
        poses_after = self.scene_parts()
        verified = False
        best_obs = None
        for pid, (m_c, T_c, _cov_c) in poses_after.items():
            if pid == "fixture":
                continue
            if PARTS.get(m_c, {}).get("kind") != "washer" and pid != part:
                continue
            Tw_c = self.part_pose_world(T_c)
            xy_err = float(np.linalg.norm(Tw_c[:2, 3] - bore_top[:2]))
            z_err = abs(float(Tw_c[2, 3]) - (float(bore_top[2]) + 0.5 * thickness))
            tilt_c = float(math.acos(min(1.0, max(-1.0, abs(float(np.dot(Tw_c[:3, 2], n_hat)))))))
            if xy_err <= 0.007 and z_err <= 0.006 and tilt_c <= UPRIGHT_TILT_RAD + math.radians(6.0):
                verified = True
                best_obs = {
                    "mode": "direct_pose",
                    "pid": pid,
                    "xy_err": xy_err,
                    "z_err": z_err,
                    "tilt_deg": math.degrees(tilt_c),
                }
                break

        provider = getattr(getattr(self, "sim", None), "provider", None)
        if not verified and provider is not None and fpose is not None:
            perc = getattr(provider, "perception", None)
            wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
            hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
            if perc is not None and wframe is not None and hmaps is not None and mid in perc.objects.cad:
                poses_v = self.scene_parts()
                fpose_v = fixture_pose_world(poses_v) if "fixture" in poses_v else fpose
                evs, arm_masks_full = self._verification_view_evidences(
                    fpose_v, provider, perc, wframe, hmaps, exclude_pids={part}
                )
                verts = np.asarray(perc.objects.cad[mid][0], dtype=np.float64)
                seat_spec = FIXTURE_SEATS_LOCAL[seat]
                T_seated = fpose_v.copy()
                T_seated[:3, 3] = (
                    fpose_v[:3, :3]
                    @ np.array(
                        [seat_spec["xy"][0], seat_spec["xy"][1], float(seat_spec["top_z"]) + 0.5 * thickness]
                    )
                    + fpose_v[:3, 3]
                )
                cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
                for dx in (-0.004, 0.0, 0.004):
                    for dy in (-0.004, 0.0, 0.004):
                        if math.hypot(dx, dy) > 0.005:
                            continue
                        T_c = T_seated.copy()
                        T_c[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([dx, dy, 0.0])
                        cands.append(("seated", T_c))
                for ox, oy in ((0.012, 0.0), (-0.012, 0.0), (0.0, 0.012), (0.0, -0.012)):
                    T_off = T_seated.copy()
                    T_off[:3, 3] = T_seated[:3, 3] + fpose_v[:3, :3] @ np.array([ox, oy, 0.0])
                    cands.append(("offcenter", T_off))
                hole_r = 0.425 * float(spec.get("hole", 0.0))
                rois, rays_roi, visible_fn = self._build_verification_rois(
                    verts, evs, arm_masks_full, [T_seated], bore_radius=hole_r
                )
                ev_w = evs["wrist"]
                p_in_seat = (
                    float(
                        ev_w.part_probability[rois["wrist"]][
                            visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"])
                        ].mean()
                    )
                    if rois["wrist"].any()
                    and np.any(visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"]))
                    else 0.0
                )
                d_w = max(float(np.linalg.norm(ev_w.T[:3, 3] - T_seated[:3, 3])), 0.1)
                scale_w = float(ev_w.K[0, 0]) / d_w
                vw: dict[str, float] = {"wrist": 1.0}
                for v_s in ("left", "right"):
                    if v_s in evs:
                        d_s = max(float(np.linalg.norm(evs[v_s].T[:3, 3] - T_seated[:3, 3])), 0.1)
                        vw[v_s] = min(1.0, (float(evs[v_s].K[0, 0]) / d_s) / scale_w)
                b_sc, b_tag, b_seated, b_other = float("-inf"), "empty", float("-inf"), float("-inf")
                for tag, T_c in cands:
                    tot = self._score_multiview_cad(
                        verts, T_c, evs, rois, rays_roi, visible_fn, side_weight=vw, edge_weight=0.15
                    )
                    if tag == "seated":
                        b_seated = max(b_seated, tot)
                    else:
                        b_other = max(b_other, tot)
                    if tot > b_sc:
                        b_sc, b_tag = tot, tag
                if b_tag == "seated" and p_in_seat >= 0.25 and b_seated > b_other:
                    verified = True
                    best_obs = {
                        "mode": "wrist_cad",
                        "p_in_seat": round(p_in_seat, 3),
                        "best_seated": round(b_seated, 2),
                        "best_other": round(b_other, 2),
                    }

        if verified:
            self.verified_seats[(part, seat)] = True
        out.update(
            {
                "verified_obs": best_obs,
                "protective_stop": self.sim.stop,
                "ok": bool(verified and self.sim.stop is None),
            }
        )
        if not out["ok"]:
            out["failure"] = "washer not verified over bore"
        self.events.append(out)
        return out

    def place_washer_in_tray(
        self,
        part: str,
        *,
        part_class: str | None = None,
    ) -> dict:
        """Pick (if needed) and place a washer cleanly inside the fixture tray."""
        out = {"part": part, "seat": "tray", "primitive": "place_washer_in_tray", "ok": False}
        poses = self.scene_parts()
        mid = self._resolve_washer_class(part, poses, part_class)
        if not self.grasp_evidence.get(part, {}).get("verified"):
            pick = self.pick_flat_washer(part, part_class=mid)
            out["pick"] = pick
            if not pick.get("ok"):
                out["failure"] = f"pick failed: {pick.get('failure')}"
                self.events.append(out)
                return out
            close_cmd = float(pick["close_cmd"])
        else:
            close_cmd = float(self.sim.gripper())

        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        m_dn = self.release_held_part_in_tray(
            part,
            mid,
            close_cmd,
            fx,
            fyaw,
            fpose,
            tplane,
            descent_max_lin=0.10,
            retract_hold_s=0.5,
        )

        if m_dn.ok and self.sim.stop is None:
            self.verified_seats[(part, "tray")] = True
            out["ok"] = True
        else:
            out["failure"] = f"tray placement failed: {m_dn.reason}"
        self.events.append(out)
        return out

    def place_washer_on_standing_bolt(
        self,
        part: str,
        base_bolt: str,
        *,
        part_class: str | None = None,
    ) -> dict:
        """Pick a washer and thread it concentrically over a standing head-down bolt without disturbing the bolt."""
        out = {
            "part": part,
            "base_bolt": base_bolt,
            "primitive": "place_washer_on_standing_bolt",
            "ok": False,
        }
        poses = self.scene_parts()
        if base_bolt not in poses:
            out["failure"] = "base standing bolt unobserved"
            self.events.append(out)
            return out

        mid = self._resolve_washer_class(part, poses, part_class)
        bolt_cls = str(poses[base_bolt][0])
        if bolt_cls not in PARTS or PARTS[bolt_cls].get("kind") != "bolt":
            bolt_cls = "bolt_m30x100"

        # 1. Pick washer first while leaving standing bolt undisturbed
        if not self.grasp_evidence.get(part, {}).get("verified"):
            pick = self.pick_flat_washer(part, part_class=mid)
            out["pick"] = pick
            if not pick.get("ok"):
                out["failure"] = f"pick failed: {pick.get('failure')}"
                self.events.append(out)
                return out
            close_cmd = float(pick["close_cmd"])
        else:
            close_cmd = float(self.sim.gripper())

        # 2. Measure standing bolt shank tip and bearing face from live perception
        poses = self.scene_parts()
        if base_bolt not in poses:
            self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = "base standing bolt lost after pick"
            self.events.append(out)
            return out
        fpose = fixture_pose_world(poses) if "fixture" in poses else None
        tplane = self.table_plane_world()
        n_hat = tplane[0] / max(float(np.linalg.norm(tplane[0])), 1e-9)

        Tw_bolt = self.part_pose_world(poses[base_bolt][1])
        # A standing bolt resting on its flat hex head is physically aligned with the table normal n_hat.
        # Projecting along the raw side-camera bolt axis amplifies 10-15 deg orientation noise into
        # >10 mm XY error at the shank tip; use n_hat through the perceived bolt centre instead.
        bspec = PARTS[bolt_cls]
        L = float(bspec["length"])
        hh = float(bspec["head_height"])
        bolt_xy = Tw_bolt[:2, 3]
        table_z_b = float(self.table_z_at(bolt_xy))
        bolt_base = np.array([float(bolt_xy[0]), float(bolt_xy[1]), table_z_b], dtype=np.float64)
        tip_world = bolt_base + n_hat * (L + hh)
        under_head_world = bolt_base + n_hat * hh

        R_cur = self.current_tool_rotation()
        R_place = R_down_with_yaw(math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0])))
        part_offset = self.grasp_part_offset_world(part, R_place)
        # Flat-picked washers sit at the pinch Z plane; keep only horizontal XY offset so depth noise
        # never lifts p_release above the standing bolt tip.
        part_offset = part_offset - float(np.dot(part_offset, n_hat)) * n_hat
        thickness = float(PARTS[mid]["thickness"])

        # Thread the washer 10 mm PAST the shank tip before opening jaws (gripper jaws at washer OD
        # stay >=15 mm clear of the bolt shank, while capturing the shank inside the washer bore).
        p_above = tip_world + n_hat * 0.085 - part_offset
        p_engage = tip_world + n_hat * (0.5 * thickness + 0.008) - part_offset
        p_release = tip_world - n_hat * 0.012 - part_offset

        m_ab = self._move_pinch_or_ik(
            p_above,
            R_place,
            close_cmd,
            fpose,
            tplane,
            pos_tol=0.002,
            ori_tol=0.03,
            part_class=mid,
            part_name=part,
        )
        if m_ab.ok:
            # Close-range overhead wrist observation directly above the standing bolt refines
            # both bolt_xy and live held-washer offset before concentric threading descent.
            self._wait_for_observation_after(self._sim_time())
            poses_ab = self.scene_parts()
            part_offset = self._live_held_washer_offset(part, mid, poses_ab, n_hat, part_offset)
            if base_bolt in poses_ab:
                Tw_bolt_ab = self.part_pose_world(poses_ab[base_bolt][1])
                bolt_xy = Tw_bolt_ab[:2, 3]
                table_z_b = float(self.table_z_at(bolt_xy))
                bolt_base = np.array([float(bolt_xy[0]), float(bolt_xy[1]), table_z_b], dtype=np.float64)
                tip_world = bolt_base + n_hat * (L + hh)
                under_head_world = bolt_base + n_hat * hh
            p_engage = tip_world + n_hat * (0.5 * thickness + 0.008) - part_offset
            p_release = tip_world - n_hat * 0.012 - part_offset
        m_eng = (
            self._move_pinch_or_ik(
                p_engage,
                R_place,
                close_cmd,
                fpose,
                tplane,
                pos_tol=0.0015,
                ori_tol=0.03,
                max_lin=0.08,
                part_class=mid,
                part_name=part,
            )
            if m_ab.ok
            else m_ab
        )
        m_dn = (
            self._move_pinch_or_ik(
                p_release,
                R_place,
                close_cmd,
                fpose,
                tplane,
                pos_tol=0.002,
                ori_tol=0.03,
                max_lin=0.04,
                part_class=None,
            )
            if m_eng.ok
            else m_eng
        )
        # Only run chamfer wiggle if gripper stalled ABOVE the bolt tip (never lift an already-threaded washer back off!)
        cur_pinch_z = float(self.pinch_pos_world()[2])
        already_threaded = cur_pinch_z <= float(tip_world[2] - part_offset[2]) - 0.004
        if not m_dn.ok and m_eng.ok and not already_threaded:
            # Compliant 4-point +/-4 mm chamfer search around shank tip before falling back
            for dx_c, dy_c in ((0.004, 0.0), (-0.004, 0.0), (0.0, 0.004), (0.0, -0.004)):
                d_xy = np.array([dx_c, dy_c, 0.0], dtype=np.float64)
                self._move_pinch_or_ik(
                    p_engage + d_xy,
                    R_place,
                    close_cmd,
                    fpose,
                    tplane,
                    pos_tol=0.004,
                    ori_tol=0.05,
                    max_lin=0.06,
                    part_class=None,
                )
                m_try = self._move_pinch_or_ik(
                    p_release + d_xy,
                    R_place,
                    close_cmd,
                    fpose,
                    tplane,
                    pos_tol=0.005,
                    ori_tol=0.05,
                    max_lin=0.04,
                    part_class=None,
                )
                if (
                    m_try.ok
                    or float(self.pinch_pos_world()[2]) <= float(tip_world[2] - part_offset[2]) - 0.004
                ):
                    m_dn = m_try if m_try.ok else m_eng
                    break
        if not m_dn.ok and m_eng.ok and already_threaded:
            m_dn = m_eng
        if not m_dn.ok:
            self.release_held_for_regrasp(part, part_class=mid)
            out["failure"] = f"bolt-threading descent failed: {m_dn.reason}"
            self.events.append(out)
            return out

        # Release cleanly and wait for washer to slide down shank onto head bearing face
        self.hold_gripper(1.0, 0.9)
        if hasattr(self, "grasp_tracking"):
            self.grasp_tracking.pop(part, None)
        if hasattr(self, "grasp_evidence"):
            self.grasp_evidence.pop(part, None)
        self._clear_held_class_prior()
        self._move_pinch_or_ik(p_above + n_hat * 0.05, R_place, 1.0, fpose, tplane)
        self.hold_gripper(1.0, 0.6)

        # Two-stage general NBV unocclusion (static arm retreat -> oblique wrist NBV)
        # under full-scene {arm, fixture, standing bolt} occluders + goal-view comparison.
        T_seated_goal = np.eye(4, dtype=np.float64)
        T_seated_goal[:3, 3] = under_head_world + n_hat * (0.5 * thickness)
        unocc_res = self.unocclude_and_inspect(
            part,
            mid,
            T_seated_goal,
            exclude_pids={part},
            goal_desc=f"{mid} threaded and seated flat on the standing bolt",
        )
        other_meshes = unocc_res.get("other_part_meshes", [])
        self._wait_for_observation_after(self._sim_time())
        poses_after = self.scene_parts()
        verified = False
        best_obs = None
        for pid, (m_c, T_c, _cov_c) in poses_after.items():
            if pid == "fixture":
                continue
            if PARTS.get(m_c, {}).get("kind") != "washer" and pid != part:
                continue
            Tw_c = self.part_pose_world(T_c)
            xy_err = float(np.linalg.norm(Tw_c[:2, 3] - under_head_world[:2]))
            z_err = abs(float(Tw_c[2, 3]) - (float(under_head_world[2]) + 0.5 * thickness))
            tilt_c = float(math.acos(min(1.0, max(-1.0, abs(float(np.dot(Tw_c[:3, 2], n_hat)))))))
            if xy_err <= 0.015 and z_err <= 0.012 and tilt_c <= UPRIGHT_TILT_RAD + math.radians(8.0):
                verified = True
                best_obs = {
                    "mode": "direct_pose",
                    "pid": pid,
                    "xy_err": xy_err,
                    "z_err": z_err,
                    "tilt_deg": math.degrees(tilt_c),
                    "unocclusion": {k: v for k, v in unocc_res.items() if k != "other_part_meshes"},
                }
                break

        # Reject immediately only if perception *confidently* observes the washer perched high
        # on the shank tip (physically in contact with the bolt axis below/at tip height,
        # never a stale airborne track floating above the bolt or away from its axis).
        washer_seen_high = False
        od_w = float(PARTS.get(mid, {}).get("od", 0.05))
        for pid, (m_c, T_c, cov_c) in poses_after.items():
            if pid == "fixture":
                continue
            if PARTS.get(m_c, {}).get("kind") != "washer" and pid != part:
                continue
            cov_arr = np.asarray(cov_c, dtype=np.float64) if cov_c is not None else None
            pos_sd = (
                math.sqrt(max(float(np.trace(cov_arr[:3, :3])), 0.0))
                if cov_arr is not None and cov_arr.shape == (6, 6)
                else 0.0
            )
            if pos_sd > 0.035:
                continue
            Tw_c = self.part_pose_world(T_c)
            xy_c = float(np.linalg.norm(Tw_c[:2, 3] - under_head_world[:2]))
            z_c = float(Tw_c[2, 3])
            if (
                xy_c <= 0.5 * od_w + 0.015
                and float(under_head_world[2]) + 0.045 < z_c <= float(tip_world[2]) + 0.025
            ):
                washer_seen_high = True
                break

        provider = getattr(getattr(self, "sim", None), "provider", None)
        if not verified and not washer_seen_high and provider is not None:
            perc = getattr(provider, "perception", None)
            wframe = getattr(perc, "_last_wrist_frame", None) if perc is not None else None
            hmaps = getattr(perc, "_last_held_maps", None) if perc is not None else None
            if perc is not None and wframe is not None and hmaps is not None and mid in perc.objects.cad:
                poses_v = self.scene_parts()
                fpose_v = fixture_pose_world(poses_v) if "fixture" in poses_v else fpose
                evs, arm_masks_full = self._verification_view_evidences(
                    fpose_v,
                    provider,
                    perc,
                    wframe,
                    hmaps,
                    other_part_meshes=other_meshes,
                )
                verts = np.asarray(perc.objects.cad[mid][0], dtype=np.float64)
                T_seated = T_seated_goal.copy()
                cands: list[tuple[str, np.ndarray | None]] = [("empty", None)]
                for dx in (-0.004, 0.0, 0.004):
                    for dy in (-0.004, 0.0, 0.004):
                        if math.hypot(dx, dy) > 0.005:
                            continue
                        T_c = T_seated.copy()
                        T_c[:3, 3] = T_seated[:3, 3] + np.array([dx, dy, 0.0])
                        cands.append(("seated", T_c))
                        # Competing perched-on-tip hypothesis so a washer balanced on the shank tip
                        # cannot score as seated from overhead/oblique views.
                        T_tip = T_seated.copy()
                        T_tip[:3, 3] = tip_world + n_hat * (0.5 * thickness) + np.array([dx, dy, 0.0])
                        cands.append(("perched", T_tip))
                hole_r = 0.425 * float(PARTS[mid].get("hole", 0.0))
                T_tip_center = T_seated.copy()
                T_tip_center[:3, 3] = tip_world + n_hat * (0.5 * thickness)
                rois, rays_roi, visible_fn = self._build_verification_rois(
                    verts, evs, arm_masks_full, [T_seated, T_tip_center], bore_radius=hole_r
                )
                ev_w = evs["wrist"]
                p_in_seat = (
                    float(
                        ev_w.part_probability[rois["wrist"]][
                            visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"])
                        ].mean()
                    )
                    if rois["wrist"].any()
                    and np.any(visible_fn(T_seated, ev_w, rois["wrist"], rays_roi["wrist"]))
                    else 0.0
                )
                d_w = max(float(np.linalg.norm(ev_w.T[:3, 3] - T_seated[:3, 3])), 0.1)
                scale_w = float(ev_w.K[0, 0]) / d_w
                vw: dict[str, float] = {"wrist": 1.0}
                for v_s in ("left", "right"):
                    if v_s in evs:
                        d_s = max(float(np.linalg.norm(evs[v_s].T[:3, 3] - T_seated[:3, 3])), 0.1)
                        vw[v_s] = min(1.0, (float(evs[v_s].K[0, 0]) / d_s) / scale_w)
                b_sc, b_tag, b_seated, b_other = float("-inf"), "empty", float("-inf"), float("-inf")
                for tag, T_c in cands:
                    tot = self._score_multiview_cad(
                        verts, T_c, evs, rois, rays_roi, visible_fn, side_weight=vw, edge_weight=0.15
                    )
                    if tag == "seated":
                        b_seated = max(b_seated, tot)
                    else:
                        b_other = max(b_other, tot)
                    if tot > b_sc:
                        b_sc, b_tag = tot, tag
                goal_match = unocc_res.get("goal_match") or {}
                goal_score = float(goal_match.get("score", 0.0)) if goal_match.get("ok") else 0.0
                vlm_check = unocc_res.get("vlm_check") or {}
                vlm_ok = bool(vlm_check.get("completed")) and float(vlm_check.get("confidence", 0.0)) >= 0.70
                cad_ok = b_tag == "seated" and p_in_seat >= 0.55 and b_seated > b_other + 0.50
                goal_view_ok = (
                    not washer_seen_high
                    and bool(goal_match.get("ok"))
                    and goal_score >= 0.72
                    and b_seated > b_other
                    and p_in_seat >= 0.20
                )
                # Never allow VLM alone to override negative geometric/CAD evidence (prevents
                # false accepts when a bare bolt head mimics a seated washer in RGB crops).
                vlm_corroborated = vlm_ok and (b_seated > b_other - 0.25 and p_in_seat >= 0.25)
                if cad_ok or goal_view_ok or vlm_corroborated:
                    verified = True
                    best_obs = {
                        "mode": "wrist_cad"
                        if cad_ok
                        else ("vlm_corroborated" if vlm_corroborated else "goal_view_features"),
                        "p_in_seat": round(p_in_seat, 3),
                        "best_seated": round(b_seated, 2),
                        "best_other": round(b_other, 2),
                        "goal_score": round(goal_score, 3),
                        "unocclusion": {k: v for k, v in unocc_res.items() if k != "other_part_meshes"},
                    }

        if verified:
            self.verified_seats[(part, f"on:{base_bolt}")] = True
        out.update(
            {
                "verified_obs": best_obs,
                "protective_stop": self.sim.stop,
                "ok": bool(verified and self.sim.stop is None),
            }
        )
        if not out["ok"]:
            out["failure"] = "washer not verified on standing bolt"
        self.events.append(out)
        return out
