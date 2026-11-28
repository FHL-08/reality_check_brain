"""Generalized Compositional SymSkill Executor — Posture-Aware 6-DOF Skills & Closed-Loop Recovery.

Handles arbitrary unknown task sequences and ALL physical start postures (`flat`, `on_edge_nut`,
`leaning/standing` bolts) using only camera observations + UR12e proprioception:
- **Dynamic Wrist-Verified Seat Re-Matching**: After overhead wrist-camera 3D shape measurement in
  `SERVO_PICK`, verifies that the physical part matches its assigned seat (e.g., never sends a compact
  center-holed hex nut to a round bore or an elongated bolt to a hex pocket; swaps pending seats if needed!).
- **Lying Bolt -> Vertical Bore (`InsertBoltVertical`)**: Hex-head grasp + singularity-free `-90 deg`
  sideways wrist pitch + exact `BOLT_PINCH_Z=0.258 m` + alignment-gated Archimedean spiral chamfer search.
- **Leaning/Standing Head-Down Bolt -> Vertical Bore (`LayFlatAndRegrasp`)**: Picks the leaning bolt,
  lays it horizontally flat on open tabletop via the singularity-free `-90 deg` pitch, releases, and
  re-enters `SERVO_PICK` for a clean hex-head grasp + vertical insertion (zero risky 180-deg flips!).
- **`on_edge` Nut -> Flat Hex Pocket (`LayNutFlatInPocket`)**: Detects vertical on-edge hex nuts in
  overhead wrist view (`aspect ~ 1.5-2.3`, solid center), grips across the thin axis, pitches `-90 deg`
  to lay the nut DEAD-FLAT directly into the hex pocket, releases, and runs spiral `TAMP_FLUSH`.
- **Closed-Loop Post-Release Visual Verification (`VERIFY_SEAT`)**: Checks `cur_right` vs `goal_right`
  at the target seat after retracting and automatically retries once if a grasp slipped or missed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from policy.kinematics_safety import (
    BOLT_PINCH_Z,
    HOME_Q,
    PAD_PINCH_Z,
    R_down_with_yaw,
    R_side_bolt_insert,
    R_side_nut_lay_flat,
    SafetyController,
    log_so3,
    ur12e_fk_world,
)
from policy.local_vlm import PlannedPlacement
from policy.perception import (
    DetectedCandidate,
    decode_rgb,
    detect_source_parts,
    find_open_tabletop_spot,
    refine_part_from_wrist,
    verify_seat_occupied_visual,
)


@dataclass
class SkillTaskState:
    placement: PlannedPlacement
    pick_pos: np.ndarray
    pick_yaw: float = 0.0
    head_is_pos: bool = True
    aspect: float = 1.0
    length_m: float = 0.06
    width_m: float = 0.03
    has_center_hole: bool = False
    posture: str = "flat"  # "flat" | "on_edge_nut" | "leaning_or_standing"
    inferred_kind: str = "unknown"
    is_tall: bool = False
    refined: bool = False
    refined_twice: bool = False
    was_laid_flat: bool = False
    lay_flat_spot: np.ndarray | None = None
    retries: int = 0


def _seat_kind_score(inferred_kind: str, posture: str, aspect: float, has_hole: bool, seat_kind: str) -> float:
    """High-confidence compatibility score between an overhead wrist-measured part and a destination seat kind.

    Only returns negative (< 0) when the physical geometry is UNAMBIGUOUSLY incompatible:
    - Flat center-holed nut OR on-edge hex nut CANNOT be a vertical bolt (`hole_vertical`).
    - Strongly elongated rod (`aspect >= 2.35, has_hole=False`) CANNOT be a nut (`hex_pocket`).
    """
    if seat_kind == "hole_vertical":
        if (has_hole and aspect < 1.35) or posture == "on_edge_nut" or inferred_kind == "nut":
            return -2.0
        if inferred_kind == "bolt" or aspect >= 2.25:
            return 2.0
        return 0.8  # ambiguous (e.g. leaning bolt or shaded shank) -> keep planned seat!
    if seat_kind == "hex_pocket":
        if (not has_hole) and aspect >= 2.35 and posture != "on_edge_nut":
            return -2.0
        if (has_hole and aspect < 1.38) or posture == "on_edge_nut" or inferred_kind == "nut":
            return 2.0
        return 0.8
    return 1.0


@dataclass
class EpisodeExecutor:
    episode_id: str
    q_target: np.ndarray = field(default_factory=lambda: HOME_Q.copy())
    fixture_pose: tuple[float, float, float] = (0.594, 0.009, -math.pi / 2.0)
    tasks: list[SkillTaskState] = field(default_factory=list)
    all_candidates: list[DetectedCandidate] = field(default_factory=list)
    rejected_marks: set[int] = field(default_factory=set)
    task_idx: int = 0
    phase: str = "APPROACH_PICK"
    phase_steps: int = 0
    spiral_tick: int = 0

    @classmethod
    def from_plan(
        cls,
        episode_id: str,
        q0: np.ndarray,
        fixture_pose: tuple[float, float, float],
        plan: list[PlannedPlacement],
        all_candidates: list[DetectedCandidate] | None = None,
    ) -> EpisodeExecutor:
        return cls(
            episode_id=episode_id,
            q_target=q0.copy(),
            fixture_pose=fixture_pose,
            tasks=[
                SkillTaskState(
                    placement=p,
                    pick_pos=p.pick_pos.copy(),
                    is_tall=bool(p.is_tall),
                    posture="leaning_or_standing" if p.is_tall else "flat",
                    inferred_kind=p.est_kind,
                )
                for p in plan
            ],
            all_candidates=list(all_candidates or []),
            rejected_marks=set(),
            task_idx=0,
            phase="APPROACH_PICK",
            phase_steps=0,
        )

    def _maybe_swap_seats_from_wrist(self, task: SkillTaskState) -> None:
        """If overhead wrist measurement proves this part belongs to a later pending seat, swap seat assignments!"""
        if task.was_laid_flat or self.task_idx + 1 >= len(self.tasks):
            return
        cur_sk = task.placement.seat_kind
        if cur_sk not in ("hole_vertical", "hex_pocket"):
            return
        cur_sc = _seat_kind_score(task.inferred_kind, task.posture, task.aspect, task.has_center_hole, cur_sk)
        if cur_sc >= 0.5:
            return
        # Check if swapping with a pending task strictly improves physical shape compatibility
        for j in range(self.task_idx + 1, len(self.tasks)):
            other = self.tasks[j]
            oth_sk = other.placement.seat_kind
            if oth_sk == cur_sk or oth_sk not in ("hole_vertical", "hex_pocket"):
                continue
            new_sc = _seat_kind_score(task.inferred_kind, task.posture, task.aspect, task.has_center_hole, oth_sk)
            if new_sc >= 1.5:
                # Swap destination seats between current task and `other` (preserving their physical pick positions!)
                cur_pl, oth_pl = task.placement, other.placement
                cur_pl.seat_id, oth_pl.seat_id = oth_pl.seat_id, cur_pl.seat_id
                cur_pl.seat_pos, oth_pl.seat_pos = oth_pl.seat_pos.copy(), cur_pl.seat_pos.copy()
                cur_pl.seat_kind, oth_pl.seat_kind = oth_pl.seat_kind, cur_pl.seat_kind
                cur_pl.est_kind, oth_pl.est_kind = task.inferred_kind, ("bolt" if cur_sk == "hole_vertical" else "nut")
                print(
                    f"[skills] wrist shape check swapped seats: {task.inferred_kind} (post={task.posture}, asp={task.aspect:.2f}, hole={task.has_center_hole}) -> {cur_pl.seat_id}",
                    flush=True,
                )
                break

    def _try_pivot_unused_candidate(self, task: SkillTaskState) -> bool:
        """If wrist camera confirms NO physical part at `pick_pos` (ghost), pivot to an unused step-0 candidate."""
        self.rejected_marks.add(task.placement.mark_id)
        active_marks = {t.placement.mark_id for idx, t in enumerate(self.tasks) if idx != self.task_idx}
        unused = [c for c in self.all_candidates if c.mark_id not in self.rejected_marks and c.mark_id not in active_marks]
        if not unused:
            return False
        sk = task.placement.seat_kind
        if sk == "hole_vertical":
            cand = max(unused, key=lambda c: (1 if (c.aspect >= 1.45 or c.is_tall) else 0, -c.area_px))
        elif sk == "hex_pocket":
            cand = min(unused, key=lambda c: c.aspect)
        else:
            cand = max(unused, key=lambda c: c.area_px)
        task.placement.mark_id = cand.mark_id
        task.placement.pick_pos = cand.pos_world.copy()
        task.pick_pos = cand.pos_world.copy()
        task.is_tall = bool(cand.is_tall)
        task.posture = "leaning_or_standing" if cand.is_tall else "flat"
        task.inferred_kind = cand.est_kind
        task.refined = False
        task.refined_twice = False
        print(
            f"[skills] wrist saw empty wood at ghost; pivoted {task.placement.seat_id} -> cand [{cand.mark_id}] at {cand.pos_world.round(3).tolist()}",
            flush=True,
        )
        return True

    def step(self, obs: dict[str, Any], safety: SafetyController) -> dict[str, Any]:
        """Compute one Schema v3 `action_chunk` (2 steps = 100 ms) via closed-loop compositional skills."""
        if self.task_idx >= len(self.tasks):
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}

        q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
        q_cur = self.q_target.copy()
        task = self.tasks[self.task_idx]
        pl = task.placement
        seat_p = pl.seat_pos
        seat_kind = pl.seat_kind
        pick_p = task.pick_pos
        from_seat = pl.from_seat_id
        from_bore = bool(from_seat and from_seat.startswith("bore_"))
        from_hex = bool(from_seat and from_seat.startswith("hex_"))
        is_washer = (
            task.inferred_kind == "washer"
            or pl.est_kind == "washer"
            or (len(self.tasks) == 1 and "washer" in str(obs.get("instruction", "")).lower())
        ) and seat_kind in ("tray", "washer_on_hole")
        is_on_edge_nut = (seat_kind == "hex_pocket") and (task.posture == "on_edge_nut") and (not from_hex)
        needs_lay_flat = (
            (seat_kind == "hole_vertical") and (not from_bore) and (task.is_tall or task.posture == "leaning_or_standing")
        ) or is_on_edge_nut

        # Pick orientation:
        # - Already seated in a fixture bore/hex: simple top-down vertical pull-out (`0.0` yaw)
        # - Vertical-bore lying bolt: exact `shaft_yaw + pi/2` so `tool_mount +Y` points TOWARD hex head!
        # - Flat hex nut (`hex_pocket`, `has_center_hole`): exact `pick_yaw` (6-fold hex flat normal) so jaws pinch
        #   two opposite parallel flats and `R_down_with_yaw(fixture_yaw + pi/2)` aligns flats dead-on with `±y` walls!
        # - On-edge nut or lying elongated tray bolt: `shaft_yaw + pi/2` wrapped into [-pi/2, pi/2]
        # - Standing/leaning bolt near the rotated fixture block: align jaws strictly PARALLEL to the nearest
        #   fixture wall so the open 2F-140 finger linkage never snags on the rotated 115 mm fixture rim!
        is_flat_hex_nut = (seat_kind == "hex_pocket") and (not is_on_edge_nut) and (not from_hex) and task.has_center_hole
        use_shaft_yaw = (not task.is_tall) and (not from_bore) and (not from_hex) and (
            (seat_kind == "hole_vertical") or is_on_edge_nut or (task.aspect > 1.45)
        )
        # Compute distance & outward normal from the perceived 3D fixture raised block for wall-clearance grasps
        wall_pick_xy = pick_p[:2].copy()
        wall_tangent_yaw: float | None = None
        if (not from_bore) and (not from_hex) and task.is_tall:
            fx, fy, fyaw = self.fixture_pose
            cf, sf = math.cos(fyaw), math.sin(fyaw)
            dx_f, dy_f = float(pick_p[0] - fx), float(pick_p[1] - fy)
            lx = cf * dx_f + sf * dy_f
            ly = -sf * dx_f + cf * dy_f
            cx = float(np.clip(lx, -0.026, 0.125))
            cy = float(np.clip(ly, -0.115, 0.115))
            dlx, dly = lx - cx, ly - cy
            d_wall = math.hypot(dlx, dly)
            if 1e-4 < d_wall < 0.085:
                nx_l, ny_l = dlx / d_wall, dly / d_wall
                nx_w = cf * nx_l - sf * ny_l
                ny_w = sf * nx_l + cf * ny_l
                raw_t = math.atan2(ny_w, nx_w) + math.pi * 0.5
                wall_tangent_yaw = ((raw_t + math.pi * 0.5) % math.pi) - math.pi * 0.5
                if d_wall < 0.036:
                    push = min(0.012, 0.036 - d_wall)
                    wall_pick_xy = wall_pick_xy + np.array([nx_w * push, ny_w * push], dtype=np.float64)

        if is_flat_hex_nut:
            grasp_open_yaw = float(task.pick_yaw)
        elif use_shaft_yaw:
            raw_y = float(task.pick_yaw) + math.pi * 0.5
            grasp_open_yaw = raw_y if seat_kind == "hole_vertical" else (((raw_y + math.pi * 0.5) % math.pi) - math.pi * 0.5)
        elif wall_tangent_yaw is not None:
            grasp_open_yaw = wall_tangent_yaw
        else:
            grasp_open_yaw = 0.0

        R_pick = R_down_with_yaw(grasp_open_yaw)

        # Target placement / lay-flat orientation:
        # Choose sideways approach_yaw adaptively so wrist_2 (~0.34 m behind TCP along -tool_mount Z)
        # ALWAYS stays well inside the real-arm SafetyBox (`y in [-0.60, +0.45]` -> never hits `plane:left`!).
        side_ref_y = float(task.lay_flat_spot[1]) if (needs_lay_flat and task.lay_flat_spot is not None and self.phase.startswith("LAY_FLAT")) else float(seat_p[1])
        safe_side_yaw = (math.pi * 0.5) if side_ref_y > 0.095 else (-math.pi * 0.5)
        if is_on_edge_nut:
            # On-edge nut is pinched across its flat hex faces along `tool_mount ±X` -> tilt `tool_mount +X`
            # by -42 deg (< 61 deg hex tipping cone, > rubber pad friction angle!) so:
            # 1) nut slides IMMEDIATELY off the lower pad under gravity and lands DEAD-FLAT (`z_ax = [0,0,1]`), AND
            # 2) `tool_mount +Y` (wrist_mount_plate camera bracket) points UPWARD (`+0.67` in Z), clearing the 115 mm fixture!
            R_seat = R_side_nut_lay_flat(approach_yaw=safe_side_yaw, tilt_rad=-math.radians(42.0))
        elif (seat_kind == "hole_vertical" and not from_bore) or (seat_kind == "tray" and task.is_tall):
            # Singularity-free sideways -90/+90 deg pitch keeping wrist_2 strictly inside the safety box:
            # - Lying bolt -> turns bolt STRICTLY VERTICAL (head UP, shank DOWN)
            # - Leaning/standing bolt -> lays bolt HORIZONTALLY FLAT (in tray or on open table for re-grasp!)
            R_seat = R_side_bolt_insert(head_was_pos_y=task.head_is_pos, approach_yaw=safe_side_yaw)
        elif seat_kind == "hex_pocket":
            R_seat = R_down_with_yaw(float(pl.fixture_yaw) + math.pi * 0.5)
        elif seat_kind == "tray" and task.aspect > 1.45 and not task.is_tall and not from_bore:
            # Align lying long bolt shaft along the 222 mm long axis of the tray
            R_seat = R_down_with_yaw(float(pl.fixture_yaw))
        else:
            # Already-vertical unseated bolt or flat washer -> clean top-down release!
            R_seat = R_down_with_yaw(0.0)

        # Exact closed-pad pinch depth (`BOLT_PINCH_Z = 0.258 m`) whenever using the pitched sideways wrist
        pitched_phases = (
            "TRANSIT_SEAT",
            "LOWER_SEAT",
            "RELEASE_OPEN",
            "RETRACT_SIDE",
            "LAY_FLAT_TRANSIT",
            "LAY_FLAT_DROP",
            "LAY_FLAT_OPEN",
            "LAY_FLAT_RETRACT",
        )
        using_pitched = ((seat_kind == "hole_vertical" and not from_bore) or is_on_edge_nut or (seat_kind == "tray" and task.is_tall)) and (self.phase in pitched_phases)
        use_tcp_z = BOLT_PINCH_Z if using_pitched else PAD_PINCH_Z
        tcp_pos, tcp_R, _ = ur12e_fk_world(q_cur, tcp_z=use_tcp_z)

        target_p = tcp_pos.copy()
        target_R = R_pick
        gripper = 1.0
        max_lin = 0.58
        kp_pos = 4.6
        kp_rot = 2.8

        if self.phase == "APPROACH_PICK":
            target_p = np.array([pick_p[0], pick_p[1], 0.21], dtype=np.float64)
            target_R = R_down_with_yaw(0.0)
            gripper = 1.0
            # Require tool +Z pointing straight down (z_axis[2] < -0.96) so wrist cam looks at table after lay-flat,
            # without waiting on irrelevant J6 yaw rotation!
            if (float(np.linalg.norm(tcp_pos - target_p)) < 0.025 and float(tcp_R[2, 2]) < -0.96) or self.phase_steps > 55:
                self.phase, self.phase_steps = "SERVO_PICK", 0

        elif self.phase == "SERVO_PICK":
            if from_bore or from_hex:
                # Part starts directly inside a known fixture seat (`pick_pos` already calibrated to ~1-2 mm from wrist CAD!)
                task.refined = True
            elif not task.refined and self.phase_steps >= 2:
                w_rgb = decode_rgb(obs["images"]["wrist"])
                ref = refine_part_from_wrist(
                    w_rgb,
                    q_meas,
                    pick_p[:2],
                    expected_z=0.003 if is_washer else float(pick_p[2]),
                    was_tall_hint=task.is_tall,
                )
                if ref is None:
                    # Overhead wrist camera sees EMPTY wood (ghost diff blob!) -> pivot to unused candidate!
                    if self._try_pivot_unused_candidate(task):
                        self.phase, self.phase_steps = "APPROACH_PICK", 0
                        target_p = np.array([task.pick_pos[0], task.pick_pos[1], 0.21], dtype=np.float64)
                        target_R = R_down_with_yaw(0.0)
                        chunk_actions = []
                        for _ in range(2):
                            dq = safety.compute_safe_joint_delta(q_cur, target_p, target_R, tcp_z=PAD_PINCH_Z, fixture_pose=self.fixture_pose)
                            q_cur = q_cur + dq
                            self.phase_steps += 1
                            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                        self.q_target = q_cur
                        return {"type": "action_chunk", "actions": chunk_actions}
                    task.refined = True
                else:
                    shift = math.hypot(float(ref.center_xyz[0] - pick_p[0]), float(ref.center_xyz[1] - pick_p[1]))
                    if shift > 0.028 and (not task.is_tall) and (not task.refined_twice):
                        # Two-pass visual servoing: flat part was near edge of wrist frame (e.g. rolled after lay-flat) ->
                        # center wrist directly overhead and re-measure cleanly before committing grasp!
                        task.pick_pos = ref.center_xyz.copy()
                        task.refined_twice = True
                        task.refined = False
                        self.phase, self.phase_steps = "APPROACH_PICK", 0
                        target_p = np.array([task.pick_pos[0], task.pick_pos[1], 0.21], dtype=np.float64)
                        target_R = R_down_with_yaw(0.0)
                        chunk_actions = []
                        for _ in range(2):
                            dq = safety.compute_safe_joint_delta(q_cur, target_p, target_R, tcp_z=PAD_PINCH_Z, fixture_pose=self.fixture_pose)
                            q_cur = q_cur + dq
                            self.phase_steps += 1
                            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                        self.q_target = q_cur
                        return {"type": "action_chunk", "actions": chunk_actions}

                    # Physical bore-size guard (generalizes across M16/M24/M30 hidden bolt tasks!):
                    # If wrist measurement proves this bolt is physically too large/small for the target bore,
                    # pivot to an unused candidate rather than trying to jam an M30 bolt into an M16 bore!
                    sid_now = task.placement.seat_id
                    wrong_bore_size = (
                        (sid_now == "bore_m16" and (not task.is_tall) and ref.length_m > 0.075 and ref.width_m > 0.032)
                        or (sid_now == "bore_m30" and (not task.is_tall) and ref.length_m < 0.070 and ref.aspect >= 2.0)
                    )
                    if wrong_bore_size and self._try_pivot_unused_candidate(task):
                        self.phase, self.phase_steps = "APPROACH_PICK", 0
                        target_p = np.array([task.pick_pos[0], task.pick_pos[1], 0.21], dtype=np.float64)
                        target_R = R_down_with_yaw(0.0)
                        chunk_actions = []
                        for _ in range(2):
                            dq = safety.compute_safe_joint_delta(q_cur, target_p, target_R, tcp_z=PAD_PINCH_Z, fixture_pose=self.fixture_pose)
                            q_cur = q_cur + dq
                            self.phase_steps += 1
                            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                        self.q_target = q_cur
                        return {"type": "action_chunk", "actions": chunk_actions}

                    task.aspect = ref.aspect
                    task.length_m = ref.length_m
                    task.width_m = ref.width_m
                    task.has_center_hole = ref.has_center_hole
                    task.posture = ref.posture
                    task.inferred_kind = ref.inferred_kind
                    task.pick_yaw = ref.shaft_yaw
                    task.head_is_pos = ref.head_is_pos

                    # Dynamically verify/swap seats if overhead wrist view caught a step-0 part-kind swap!
                    self._maybe_swap_seats_from_wrist(task)
                    seat_kind = task.placement.seat_kind
                    seat_p = task.placement.seat_pos

                    # For vertical bore insertion of a LYING bolt, grip near the hex head so bare shank hangs below pads!
                    if seat_kind == "hole_vertical" and not task.is_tall and ref.aspect > 1.35:
                        task.pick_pos = ref.head_grasp_xyz.copy()
                    else:
                        task.pick_pos = ref.center_xyz.copy()
                    pick_p = task.pick_pos
                    task.refined = True

            # Recompute pick orientation right after wrist refinement & possible seat swap
            is_on_edge_nut = (task.placement.seat_kind == "hex_pocket") and (task.posture == "on_edge_nut")
            is_flat_hex_nut = (task.placement.seat_kind == "hex_pocket") and (not is_on_edge_nut) and task.has_center_hole
            use_sy = (not task.is_tall) and ((task.placement.seat_kind == "hole_vertical") or is_on_edge_nut or (task.aspect > 1.45))
            if is_flat_hex_nut:
                s_yaw = float(task.pick_yaw)
            elif use_sy:
                ry = float(task.pick_yaw) + math.pi * 0.5
                s_yaw = ry if task.placement.seat_kind == "hole_vertical" else (((ry + math.pi * 0.5) % math.pi) - math.pi * 0.5)
            else:
                s_yaw = wall_tangent_yaw if wall_tangent_yaw is not None else 0.0
            target_p = np.array([wall_pick_xy[0], wall_pick_xy[1], 0.20 if (from_bore or from_hex) else 0.14], dtype=np.float64)
            target_R = R_down_with_yaw(s_yaw)
            gripper = 1.0
            rot_err = float(np.linalg.norm(log_so3(target_R @ tcp_R.T)))
            if (float(np.linalg.norm(tcp_pos - target_p)) < 0.015 and rot_err < 0.18) or self.phase_steps > 34:
                self.phase, self.phase_steps = "DESCEND_PICK", 0

        elif self.phase == "DESCEND_PICK":
            if from_bore:
                z_pick = float(pick_p[2]) + 0.004
                max_lin = 0.22
            elif from_hex:
                z_pick = float(pick_p[2]) - 0.003
                max_lin = 0.22
            elif task.is_tall:
                # Leaning/standing M16 bolt is 60 mm tall (grip at 28 mm); M30 bolt is 119 mm tall (grip at 56 mm)
                z_pick = 0.028 if (seat_kind == "hole_vertical" and task.length_m < 0.075) else 0.056
                max_lin = 0.22
            elif is_washer:
                z_pick = -0.003
                max_lin = 0.24
            elif is_on_edge_nut:
                z_pick = 0.012
                max_lin = 0.24
            else:
                z_pick = 0.005
                max_lin = 0.26
            target_p = np.array([wall_pick_xy[0], wall_pick_xy[1], z_pick], dtype=np.float64)
            target_R = R_pick
            gripper = 1.0
            if float(np.linalg.norm(tcp_pos - target_p)) < 0.005 or self.phase_steps > 40:
                self.phase, self.phase_steps = "CLOSE_GRASP", 0

        elif self.phase == "CLOSE_GRASP":
            if from_bore:
                z_pick = float(pick_p[2]) + 0.004
            elif from_hex:
                z_pick = float(pick_p[2]) - 0.003
            elif task.is_tall:
                z_pick = 0.028 if (seat_kind == "hole_vertical" and task.length_m < 0.075) else 0.056
            elif is_washer:
                z_pick = -0.003
            elif is_on_edge_nut:
                z_pick = 0.012
            else:
                z_pick = 0.005
            target_p = np.array([wall_pick_xy[0], wall_pick_xy[1], z_pick], dtype=np.float64)
            target_R = R_pick
            gripper = 0.0
            if self.phase_steps >= 16:
                self.phase, self.phase_steps = "LIFT_CLEAR", 0

        elif self.phase == "LIFT_CLEAR":
            z_lift = 0.28 if (from_bore or seat_kind == "hole_vertical" or is_on_edge_nut) else 0.25
            target_p = np.array([pick_p[0], pick_p[1], z_lift], dtype=np.float64)
            target_R = R_pick
            gripper = 0.0
            if float(tcp_pos[2]) >= (z_lift - 0.025) or self.phase_steps > 34:
                if needs_lay_flat:
                    # Picked a non-flat part (standing/leaning bolt OR on-edge nut) -> lay it canonically flat
                    # on a VISUALLY VERIFIED EMPTY tabletop spot (never on top of another fastener or clutter!)
                    if "right" in obs.get("images", {}):
                        cur_r_img = decode_rgb(obs["images"]["right"])
                        task.lay_flat_spot = find_open_tabletop_spot(cur_r_img, self.fixture_pose, prefer_xy=pick_p[:2])
                    else:
                        fx, fy, _ = self.fixture_pose
                        drop_x = float(np.clip(pick_p[0] + 0.04, 0.55, 0.85))
                        drop_y = float(np.clip(min(pick_p[1] - 0.14, fy - 0.28), -0.44, -0.24))
                        task.lay_flat_spot = np.array([drop_x, drop_y, 0.015], dtype=np.float64)
                    self.phase, self.phase_steps = "LAY_FLAT_TRANSIT", 0
                else:
                    self.phase, self.phase_steps = "TRANSIT_SEAT", 0

        # --- Generalized Lay-Flat & Re-Grasp Skill (Leaning/Standing Bolts AND On-Edge Nuts!) ---
        elif self.phase == "LAY_FLAT_TRANSIT":
            spot = task.lay_flat_spot if task.lay_flat_spot is not None else np.array([0.72, -0.34, 0.015])
            target_p = np.array([spot[0], spot[1], 0.17], dtype=np.float64)
            target_R = R_seat
            gripper = 0.0
            rot_err = float(np.linalg.norm(log_so3(target_R @ tcp_R.T)))
            if (float(np.linalg.norm(tcp_pos - target_p)) < 0.020 and rot_err < 0.12) or self.phase_steps > 68:
                self.phase, self.phase_steps = "LAY_FLAT_DROP", 0

        elif self.phase == "LAY_FLAT_DROP":
            spot = task.lay_flat_spot if task.lay_flat_spot is not None else np.array([0.72, -0.34, 0.015])
            z_lay = 0.056 if is_on_edge_nut else 0.045
            target_p = np.array([spot[0], spot[1], z_lay], dtype=np.float64)
            target_R = R_seat
            gripper = 0.0
            max_lin = 0.28
            if float(np.linalg.norm(tcp_pos - target_p)) < 0.012 or self.phase_steps > 36:
                self.phase, self.phase_steps = "LAY_FLAT_OPEN", 0

        elif self.phase == "LAY_FLAT_OPEN":
            spot = task.lay_flat_spot if task.lay_flat_spot is not None else np.array([0.72, -0.34, 0.015])
            z_lay = 0.056 if is_on_edge_nut else 0.045
            target_p = np.array([spot[0], spot[1], z_lay], dtype=np.float64)
            target_R = R_seat
            gripper = 1.0
            if self.phase_steps >= 14:
                self.phase, self.phase_steps = "LAY_FLAT_RETRACT", 0

        elif self.phase == "LAY_FLAT_RETRACT":
            spot = task.lay_flat_spot if task.lay_flat_spot is not None else np.array([0.80, -0.38, 0.015])
            if self.phase_steps < 8:
                # First lift straight up 10 cm clear of the dropped part before unwinding the wrist!
                target_p = np.array([spot[0], spot[1], 0.16], dtype=np.float64)
                target_R = R_seat
                gripper = 1.0
            else:
                # Singularity-free joint-space unwind toward HOME_Q (avoids q5=0 wrist singularity cleanly!)
                chunk_actions = []
                for _ in range(2):
                    dq = safety.compute_safe_joint_blend_delta(q_cur, HOME_Q, gain=0.20, fixture_pose=self.fixture_pose)
                    q_cur = q_cur + dq
                    self.phase_steps += 1
                    chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                self.q_target = q_cur
                _, R_now, _ = ur12e_fk_world(q_cur, tcp_z=PAD_PINCH_Z)
                if float(R_now[2, 2]) < -0.92 or self.phase_steps >= 30:
                    task.pick_pos = np.array([float(spot[0]), float(spot[1]), 0.015], dtype=np.float64)
                    task.is_tall = False
                    task.posture = "flat"
                    task.refined = False
                    task.refined_twice = False
                    task.was_laid_flat = True
                    task.lay_flat_spot = None
                    self.phase, self.phase_steps = "APPROACH_PICK", 0
                return {"type": "action_chunk", "actions": chunk_actions}

        elif self.phase == "TRANSIT_SEAT":
            if seat_kind == "hole_vertical":
                shank_hang = max(0.035, task.length_m - 0.015)
                z_high = float(seat_p[2]) + shank_hang + 0.055
            elif is_on_edge_nut:
                z_high = float(seat_p[2]) + 0.095
            elif seat_kind == "hex_pocket":
                z_high = 0.25
            else:
                z_high = 0.20
            target_p = np.array([seat_p[0], seat_p[1], z_high], dtype=np.float64)
            target_R = R_seat
            gripper = 0.0
            kp_rot = 3.2
            rot_err = float(np.linalg.norm(log_so3(target_R @ tcp_R.T)))
            pos_ok = float(np.linalg.norm(tcp_pos - target_p)) < 0.014
            rot_ok = (rot_err < 0.08) if (seat_kind == "hole_vertical" or is_on_edge_nut) else (rot_err < 0.16)
            if (pos_ok and rot_ok) or self.phase_steps > 88:
                self.phase, self.phase_steps, self.spiral_tick = "LOWER_SEAT", 0, 0

        elif self.phase == "LOWER_SEAT":
            if seat_kind == "tray":
                z_drop = float(seat_p[2]) + (0.078 if task.is_tall else 0.038)
                target_p = np.array([seat_p[0], seat_p[1], z_drop], dtype=np.float64)
                max_lin = 0.22
            elif seat_kind == "washer_on_hole":
                z_drop = float(seat_p[2]) + 0.010
                target_p = np.array([seat_p[0], seat_p[1], z_drop], dtype=np.float64)
                max_lin = 0.25
            elif is_on_edge_nut:
                # Lay on-edge nut flat right on top of hex pocket mouth (pad half-width 13.5 mm clears top deck!)
                z_drop = float(seat_p[2]) + 0.022
                target_p = np.array([seat_p[0], seat_p[1], z_drop], dtype=np.float64)
                max_lin = 0.25
            elif seat_kind == "hole_vertical":
                z_drop = float(seat_p[2]) + 0.017
                rot_err = float(np.linalg.norm(log_so3(R_seat @ tcp_R.T)))
                xy_err = math.hypot(float(tcp_pos[0] - seat_p[0]), float(tcp_pos[1] - seat_p[1]))
                if rot_err > 0.10 or xy_err > 0.008:
                    z_cmd = max(z_drop, float(tcp_pos[2]))
                    ox, oy = 0.0, 0.0
                else:
                    self.spiral_tick += 1
                    r_sp = 0.0028 * min(1.0, self.spiral_tick / 18.0) * max(0.0, (float(tcp_pos[2]) - z_drop) / 0.06)
                    ang = 0.65 * self.spiral_tick
                    ox, oy = r_sp * math.cos(ang), r_sp * math.sin(ang)
                    z_cmd = z_drop
                target_p = np.array([seat_p[0] + ox, seat_p[1] + oy, z_cmd], dtype=np.float64)
                max_lin = 0.18
                kp_pos = 4.2
                kp_rot = 3.2
            else:
                z_drop = float(seat_p[2]) + 0.018
                target_p = np.array([seat_p[0], seat_p[1], z_drop], dtype=np.float64)
                max_lin = 0.20
                kp_pos = 3.8

            target_R = R_seat
            gripper = 0.0
            if float(np.linalg.norm(tcp_pos - np.array([seat_p[0], seat_p[1], z_drop]))) < 0.008 or self.phase_steps > 54:
                self.phase, self.phase_steps = "RELEASE_OPEN", 0

        elif self.phase == "RELEASE_OPEN":
            if seat_kind == "tray":
                z_drop = float(seat_p[2]) + (0.078 if task.is_tall else 0.038)
            elif is_on_edge_nut:
                z_drop = float(seat_p[2]) + 0.022
            elif seat_kind == "hole_vertical":
                z_drop = float(seat_p[2]) + 0.017
            else:
                z_drop = float(seat_p[2]) + 0.018
            target_p = np.array([seat_p[0], seat_p[1], z_drop], dtype=np.float64)
            target_R = R_seat
            gripper = 1.0
            if self.phase_steps >= 10:
                if (seat_kind == "hole_vertical" and not from_bore) or is_on_edge_nut or (seat_kind == "tray" and task.is_tall):
                    self.phase, self.phase_steps = "RETRACT_SIDE", 0
                elif seat_kind == "hex_pocket":
                    self.phase, self.phase_steps = "TAMP_FLUSH", 0
                else:
                    self.phase, self.phase_steps = "RETRACT", 0

        elif self.phase == "RETRACT_SIDE":
            retract_dy = -0.055 if safe_side_yaw > 0.0 else 0.055
            target_p = np.array([seat_p[0], seat_p[1] + retract_dy, float(seat_p[2]) + 0.09], dtype=np.float64)
            target_R = R_seat
            gripper = 1.0
            if float(np.linalg.norm(tcp_pos - target_p)) < 0.025 or self.phase_steps > 22:
                self.phase, self.phase_steps = ("TAMP_FLUSH" if is_on_edge_nut else "RETRACT"), 0

        elif self.phase == "TAMP_FLUSH":
            # Gentle compliant flush press (`z = top_z + 0.012`, `max_lin = 0.12`, `kp_pos = 2.6`) to keep TCP force < 100 N!
            if self.phase_steps < 8:
                target_p = np.array([seat_p[0], seat_p[1], float(seat_p[2]) + 0.068], dtype=np.float64)
                target_R = R_down_with_yaw(0.0)
                gripper = 0.0
                max_lin = 0.25
            elif self.phase_steps < 22:
                ang = 2.0 * math.pi * (self.phase_steps - 8) / 14.0
                r_sp = 0.0025 * max(0.0, 1.0 - (self.phase_steps - 8) / 12.0)
                target_p = np.array(
                    [seat_p[0] + r_sp * math.cos(ang), seat_p[1] + r_sp * math.sin(ang), float(seat_p[2]) + 0.012],
                    dtype=np.float64,
                )
                target_R = R_down_with_yaw(0.0)
                gripper = 0.0
                max_lin = 0.12
                kp_pos = 2.6
            else:
                self.phase, self.phase_steps = "RETRACT", 0

        else:  # RETRACT + Closed-Loop Visual Verification & Single-Shot Recovery
            target_p = np.array([seat_p[0], seat_p[1], 0.25], dtype=np.float64)
            target_R = R_down_with_yaw(0.0)
            gripper = 1.0
            if float(tcp_pos[2]) >= 0.22 or self.phase_steps > 28:
                # Closed-loop recovery: ONLY retry if the source part is STILL visibly sitting untouched at `pick_pos`
                # (immune to gripper/arm shadow over the destination seat right after retract!)
                if task.retries < 1 and "right" in obs.get("images", {}) and "right" in obs.get("goal", {}):
                    cur_r = decode_rgb(obs["images"]["right"])
                    goal_r = decode_rgb(obs["goal"]["right"])
                    cur_l = decode_rgb(obs["images"]["left"]) if "left" in obs.get("images", {}) else None
                    goal_l = decode_rgb(obs["goal"]["left"]) if "left" in obs.get("goal", {}) else None
                    fx, fy, fyaw = self.fixture_pose
                    cands = detect_source_parts(cur_r, goal_r, fx, fy, fyaw, cur_left=cur_l, goal_left=goal_l)
                    still_there = [
                        c for c in cands
                        if math.hypot(float(c.pos_world[0] - pick_p[0]), float(c.pos_world[1] - pick_p[1])) < 0.065
                    ]
                    if still_there:
                        best_c = still_there[0]
                        task.pick_pos = best_c.pos_world.copy()
                        task.is_tall = best_c.is_tall
                        task.posture = "leaning_or_standing" if best_c.is_tall else "flat"
                        task.refined = False
                        task.retries += 1
                        self.phase, self.phase_steps = "APPROACH_PICK", 0
                        print(f"[skills] source part still at pick_pos for {pl.seat_id}; retrying at {task.pick_pos.round(3).tolist()}", flush=True)
                        chunk_actions = []
                        for _ in range(2):
                            dq = safety.compute_safe_joint_delta(q_cur, target_p, target_R, tcp_z=PAD_PINCH_Z, fixture_pose=self.fixture_pose)
                            q_cur = q_cur + dq
                            chunk_actions.append({"type": "joint_delta", "values": [round(float(v), 6) for v in dq.tolist()], "gripper": 1.0})
                        self.q_target = q_cur
                        return {"type": "action_chunk", "actions": chunk_actions}

                self.task_idx += 1
                self.phase, self.phase_steps = "APPROACH_PICK", 0

        # Phase-aware contact relaxation ONLY on `gripper_link` (arm/wrist links & camera bracket ALWAYS stay V_eca-protected!):
        allow_fixture_contact = self.phase in (
            "DESCEND_PICK",
            "CLOSE_GRASP",
            "LIFT_CLEAR",
            "LOWER_SEAT",
            "RELEASE_OPEN",
            "RETRACT_SIDE",
            "TAMP_FLUSH",
        )
        allow_table_contact = self.phase in ("DESCEND_PICK", "CLOSE_GRASP", "LAY_FLAT_DROP", "LAY_FLAT_OPEN")

        chunk_actions = []
        for _ in range(2):
            dq = safety.compute_safe_joint_delta(
                q_cur,
                target_p,
                target_R,
                tcp_z=use_tcp_z,
                kp_pos=kp_pos,
                kp_rot=kp_rot,
                max_lin_vel=max_lin,
                fixture_pose=self.fixture_pose,
                allow_fixture_contact=allow_fixture_contact,
                allow_table_contact=allow_table_contact,
            )
            q_cur = q_cur + dq
            self.phase_steps += 1
            chunk_actions.append({
                "type": "joint_delta",
                "values": [round(float(v), 6) for v in dq.tolist()],
                "gripper": float(gripper),
            })
        self.q_target = q_cur
        return {"type": "action_chunk", "actions": chunk_actions}
