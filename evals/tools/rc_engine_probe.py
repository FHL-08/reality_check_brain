"""Per-stage ground truth for the fastener tasks: how far did each goal part get?

Run in place of `python -m rc_engine` (same arguments). It patches `TabletopEnv.reset/step` to read MuJoCo
state after every control step, and `EpisodeManager.step` to add `info.stage_probe` to the /step response.
The probe only reads: observations, state hashes and scores are unchanged (tests/test_stage_funnel.py), and
the runner never forwards `info` to the policy. In process: `probe = Probe(env)` after `env.reset`, then
`probe.after_step()` after each `env.step`, `probe.summary()` at the end.

This file ships alone into the engine's environment (Modal bundle): it imports only numpy, mujoco, rc_engine.

Stages, per goal part (first control step each became true):
 1 approached   a finger pad within APPROACH_DIST of the part's surface while no other part is grasped
                (or touching it)
 2 contacted    a finger geom touches the part
 3 grasped      left and right finger both touch it and it slips less than GRASP_SLIP per step in the TCP
                frame, for GRASP_STEPS steps in a row
 4 lifted       grasped and more than LIFT_CLEARANCE above where it rested at reset
 5 transported  within TRANSPORT_XY (xy) of its goal seat, having moved more than the engine's progress dead zone
 6 at_pose      the engine's geometric goal test (GoalState.pose_ok)
 7 released     at_pose with no robot contact
 8 held         the engine's per-goal `met` (pose, released, at rest, no wrong seat) for HOLD_STEPS steps in a row
Stages record the first time only; `grasps`, `at_pose_losses`, `end_at_pose` and `end_met` say what came after.
`knocked_out` means the part was at its pose and is not at the last step (a flicker that recovers is not one).

Fixture contact, per rep (FixtureTracker): every robot geom touching a fixture collider, by link group (pads,
fingers, gripper body, wrist camera, flange/wrist links, forearm, upper arm/shoulder). A pad or finger touching the
fixture within FIXTURE_AT_SEAT (xy) of a goal seat's mouth while that seat's part has been transported is "at seat"
(placing), not a collision. A part the robot is touching that touches the fixture is "held part" (expected when
seating). Only collisions set `fixture_contact`, `fixture_contact_links`, the `fixture_force_n` peak and the
`fixture_contact` event; `fixture` keeps all three step counts.
"""
from __future__ import annotations

import functools
import math
import sys
from typing import Any

try:
    import numpy as np
except ImportError:  # stage_funnel.py reads STAGES and the tracker without the simulator's packages
    np = None

STAGES = ("approached", "contacted", "grasped", "lifted", "transported", "at_pose", "released", "held")
APPROACH_DIST = 0.05  # m, pad surface to part surface
GRASP_SLIP = 0.004  # m per control step, part motion in the TCP frame
GRASP_STEPS = 3  # control steps of two-finger contact before it counts as a grasp
GRASP_LOST_STEPS = 2  # control steps without two-finger contact before a grasp counts as lost
LIFT_CLEARANCE = 0.02  # m above the part's rest height at reset
DROP_FALL = 0.02  # m the part falls within DROP_WINDOW steps of a lost grasp: dropped; less: set_down (a regrasp)
DROP_WINDOW = 10
TRANSPORT_XY = 0.05  # m, xy distance to the goal seat (the tray: to its inner rectangle)
FIXTURE_AT_SEAT = 0.015  # m, xy from a goal seat's mouth edge (inside the tray rectangle counts as 0)
# Fallbacks for the engine's own values, used only by the tracker's defaults (Probe passes the engine's).
HOLD_STEPS = 6
MOVED_MIN = 0.01
MOUTH_REST = 0.002  # m, tabletop._MOUTH_REST: a part on a hole's mouth counts as in the hole


def decoy_seated(env: Any) -> list[dict[str, Any]]:
    """Every (decoy part, hole or pocket) pair where the part is down in the seat, judged by its underside (a bolt
    by its tip). Our test, not the engine's: `_occupies` judges a nut or washer by its centre, which a nut seated
    in a pocket never brings below top - 2 mm and a washer on a seated washer never brings below the mouth, so the
    decoy rule cannot fire there (engine probe 28 Nov: b2, c4, gp_04, gp_05, h4, hv_17-19, hv_28, jm_01)."""
    stack: dict[str, float] = {}  # seat -> thickness of the met goal washers in it: a washer on them is in the hole
    for state in env.last_eval.goals:
        part = env._parts[state.goal.part].part
        if state.met and part.shape == "washer":
            stack[state.goal.seat] = stack.get(state.goal.seat, 0.0) + part.thickness
    out = []
    for dcy in (*env.task.decoys, *env._clutter_decoys):
        part = env._parts[dcy.part].part
        pos = np.asarray(env.part_pose(dcy.part)[0], dtype=float)
        low = (np.asarray(env.bolt_points(dcy.part)["tip"], dtype=float) if part.shape == "bolt"
               else pos - np.array([0.0, 0.0, (part.thickness or 0.0) / 2]))
        for seat in env.seats.values():
            r = float(np.linalg.norm(low[:2] - np.asarray(seat.xy, dtype=float)))
            if seat.kind == "hex_pocket":
                hit = r <= seat.apothem and low[2] < seat.top_z
            elif seat.kind == "hole_vertical":
                hit = r <= seat.radius + seat.chamfer and low[2] < seat.top_z + MOUTH_REST + stack.get(seat.seat_id, 0.0)
            else:  # the tray: the engine's own rule already works there
                continue
            if hit:
                out.append({"part": dcy.part, "seat": seat.seat_id, "in_not_in": seat.seat_id in dcy.not_in,
                            "r_mm": round(r * 1000, 1), "low_z_mm": round(float(low[2]) * 1000, 1),
                            "top_z_mm": round(seat.top_z * 1000, 1)})
    return out


class StageTracker:
    """Pure stage logic over per-step facts; no simulator. `update` takes, per part:
    dist, left, right, slip (None on the first step), rise, moved, pos; and for goal parts also
    goal_xy, pose_ok, released, met, wrong_seat."""

    def __init__(self, goal_parts: list[str], other_parts: list[str] = (), hold_steps: int = HOLD_STEPS,
                 moved_min: float = MOVED_MIN) -> None:
        self.goal_parts, self.hold_steps, self.moved_min = list(goal_parts), hold_steps, moved_min
        self.first: dict[str, dict[str, int]] = {p: {} for p in (*goal_parts, *other_parts)}
        self.min_dist: dict[str, float] = {}
        self._run = dict.fromkeys(self.first, 0)  # steps of two-finger contact without slip
        self._miss = dict.fromkeys(self.first, 0)
        self._grasped = dict.fromkeys(self.first, False)
        self._lifted = dict.fromkeys(self.first, False)
        self._met_run = dict.fromkeys(self.first, 0)
        self._pose_was = dict.fromkeys(self.first, False)
        self._met_was = dict.fromkeys(self.first, False)
        self._pose_lost: dict[str, list[int]] = {p: [] for p in self.first}  # steps at_pose went from true to false
        self._offset: dict[str, dict[str, float]] = {}  # the last read of each goal part's offset from its seated pose
        self._grasps = dict.fromkeys(self.first, 0)
        self._held_z: dict[str, float] = {}
        self._loss: dict[str, dict[str, Any]] = {}  # a grasp lost while lifted, away from the seat: drop or set-down?
        self._seen: set[tuple] = set()
        self.events: list[dict[str, Any]] = []
        self.peaks: dict[str, float] = {}

    def _mark(self, part: str, stage: str, step: int) -> None:
        self.first[part].setdefault(stage, step)

    def _event(self, once: tuple, **event: Any) -> None:
        if once not in self._seen:
            self._seen.add(once)
            self.events.append(event)

    def update(self, step: int, facts: dict[str, dict[str, Any]], episode: dict[str, Any] | None = None) -> None:
        holding = {p for p, held in self._grasped.items() if held}  # as of the previous step
        for part, f in facts.items():
            goal = part in self.goal_parts
            both = bool(f["left"] and f["right"])
            self.min_dist[part] = min(self.min_dist.get(part, float("inf")), float(f["dist"]))
            if f["left"] or f["right"]:
                self._mark(part, "contacted", step)
            # Carrying another part over this one is not an approach (Learn 83fb206, fixture seed 1: the nut
            # in hand passed 4.1 cm above the bolt the policy never went for).
            if f["left"] or f["right"] or (f["dist"] <= APPROACH_DIST and not holding - {part}):
                self._mark(part, "approached", step)
            self._run[part] = self._run[part] + 1 if both and f["slip"] is not None and f["slip"] <= GRASP_SLIP else 0
            self._miss[part] = 0 if both else self._miss[part] + 1
            if both:
                self._held_z[part] = float(f["pos"][2])  # falls are measured from the last two-finger contact
            near = goal and f["goal_xy"] <= TRANSPORT_XY
            if self._run[part] >= GRASP_STEPS:
                if not self._grasped[part] and not goal:
                    first = not any("grasped" in s for s in self.first.values())
                    self._event(("wrong_part", part), type="wrong_part_grasped", part=part, step=step, first=first)
                self._grasps[part] += not self._grasped[part]
                self._grasped[part] = True
                self._mark(part, "grasped", step)
            elif self._grasped[part] and self._miss[part] >= GRASP_LOST_STEPS:
                self._grasped[part] = False
                if self._lifted[part] and not near:  # let go near the seat is a release, judged by at_pose
                    self._loss[part] = {"type": "set_down", "part": part, "step": step, "fall": 0.0,
                                        "pos": [round(float(v), 4) for v in f["pos"]],
                                        **({"goal_xy": round(float(f["goal_xy"]), 4)} if goal else {})}
                    self.events.append(self._loss[part])
            loss = self._loss.get(part)
            if loss is not None:  # the event is filled in place while its window is open
                loss["fall"] = round(max(loss["fall"], self._held_z[part] - float(f["pos"][2])), 4)
                if loss["fall"] > DROP_FALL:
                    loss["type"] = "dropped"
                if step - loss["step"] >= DROP_WINDOW or self._grasped[part]:
                    del self._loss[part]
            self._lifted[part] = self._grasped[part] and f["rise"] > LIFT_CLEARANCE
            if self._lifted[part]:
                self._mark(part, "lifted", step)
            if not goal:
                continue
            if near and f["moved"] > self.moved_min:
                self._mark(part, "transported", step)
            if f["pose_ok"]:
                self._mark(part, "at_pose", step)
                if f["released"]:
                    self._mark(part, "released", step)
            elif self._pose_was[part]:  # often a one-step flicker as the gripper lets go: judged at the end (summary)
                self._pose_lost[part].append(step)
            self._pose_was[part], self._met_was[part] = bool(f["pose_ok"]), bool(f["met"])
            if f.get("offset"):
                self._offset[part] = f["offset"]
            self._met_run[part] = self._met_run[part] + 1 if f["met"] else 0
            if self._met_run[part] >= self.hold_steps:
                self._mark(part, "held", step)
            if f["wrong_seat"] and f["released"]:
                self._event(("wrong_seat", part), type="wrong_seat", part=part, seat=f["wrong_seat"], step=step)
        ep = episode or {}
        for text in ep.get("violations", ()):
            kind = "decoy_or_clutter_in_goal_seat" if text.startswith("decoy") else "order_violation"
            self._event((kind, text), type=kind, detail=text, step=step)
        if ep.get("protective_stop"):
            self._event(("stop",), type="protective_stop", **ep["protective_stop"])
        for key, value in (ep.get("peaks") or {}).items():
            self.peaks[key] = max(self.peaks.get(key, 0.0), float(value))

    def summary(self) -> dict[str, Any]:
        stages, events = {}, [dict(e) for e in self.events]
        for part in self.goal_parts:
            steps = self.first[part]
            index = max((STAGES.index(s) + 1 for s in steps), default=0)
            stages[part] = {"furthest": STAGES[index - 1] if index else "none", "index": index,
                            "steps": {s: steps[s] for s in STAGES if s in steps},
                            "min_gripper_dist": round(self.min_dist.get(part, float("inf")), 4),
                            "grasps": self._grasps[part], "at_pose_losses": len(self._pose_lost[part]),
                            "end_at_pose": self._pose_was[part], "end_met": self._met_was[part],
                            "final_offset": self._offset.get(part)}
            if "at_pose" in steps and not self._pose_was[part]:  # was seated, is not at the last step read
                events.append({"type": "knocked_out", "part": part, "step": self._pose_lost[part][-1],
                               "after_release": "released" in steps})
        return {"stages": stages, "events": events, "peaks": {k: round(v, 3) for k, v in self.peaks.items()}}


def link_group(body: str, geom: str) -> str:
    """Robot link group of one robot collider (UR + Robotiq body names in the engine's scene)."""
    if "pad" in geom:
        return "pads"
    if body.startswith("gripper/"):
        return "fingers" if any(k in body for k in ("follower", "driver", "coupler", "spring")) else "gripper body"
    if "camera" in geom:
        return "wrist camera"
    if body == "tool0" or body.startswith("wrist_"):
        return "flange/wrist links"
    return "forearm" if body.startswith("forearm") else "upper arm/shoulder"


class FixtureTracker:
    """Robot-fixture contact over one rep; no simulator. `update(step, contacts, phase)` takes this step's contacts
    as {"who": link group or "held part", "force": normal force N, "at_seat": bool} and the probe's phase text."""

    def __init__(self) -> None:
        self.steps = dict.fromkeys(("collision", "at_seat", "held_part"), 0)
        self.links: dict[str, int] = {}  # link group -> collision steps
        self.force = {"collision": 0.0, "at_seat": 0.0, "held_part": 0.0}
        self.first: dict[str, Any] | None = None

    def update(self, step: int, contacts: list[dict], phase: str | None = None) -> None:
        kinds = {"collision": [c for c in contacts if c["who"] != "held part" and not c["at_seat"]],
                 "at_seat": [c for c in contacts if c["who"] != "held part" and c["at_seat"]],
                 "held_part": [c for c in contacts if c["who"] == "held part"]}
        for kind, cs in kinds.items():
            if cs:
                self.steps[kind] += 1
                self.force[kind] = max(self.force[kind], *(float(c["force"]) for c in cs))
        hit = sorted({c["who"] for c in kinds["collision"]})
        for who in hit:
            self.links[who] = self.links.get(who, 0) + 1
        if hit and self.first is None:
            self.first = {"type": "fixture_contact", "step": step, "links": hit, "phase": phase,
                          "force_n": round(max(float(c["force"]) for c in kinds["collision"]), 1)}

    def summary(self) -> dict[str, Any]:
        first = self.first or {}
        return {"fixture_contact": self.first is not None, "fixture_contact_links": sorted(self.links),
                "fixture_contact_first_step": first.get("step"), "fixture_contact_phase": first.get("phase"),
                "fixture": {"collision_steps": self.steps["collision"], "at_seat_steps": self.steps["at_seat"],
                            "held_part_steps": self.steps["held_part"], "link_steps": dict(sorted(self.links.items())),
                            "force_n": {k: round(v, 1) for k, v in self.force.items()}},
                "events": [dict(self.first)] if self.first else [],
                "fixture_force_n": round(self.force["collision"], 1)}


class Probe:
    """Reads one TabletopEnv after reset and after every step. Never writes to the env or its MjData."""

    def __init__(self, env: Any) -> None:
        import mujoco  # noqa: PLC0415 - the tracker above must import without it
        from rc_engine.score import PROGRESS_DEADZONE_M  # noqa: PLC0415
        from rc_engine.tasks import tabletop  # noqa: PLC0415

        self._mj, self.env, self.error = mujoco, env, None
        self._dt = tabletop.CONTROL_DT
        m = env.model
        self.goals = {g.part: (i, g) for i, g in enumerate(env.task.goals)}
        self.parts = [tp.name for tp in env.task.parts] + list(env.active_clutter)
        self.tracker = StageTracker(list(self.goals), [p for p in self.parts if p not in self.goals],
                                    tabletop.HOLD_STEPS, PROGRESS_DEADZONE_M)
        hits = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self.part_geoms = {p: [g for g in hits if m.geom_bodyid[g] == env.part_body[p]] for p in self.parts}
        self._geom_part = {g: p for p, gs in self.part_geoms.items() for g in gs}
        self._side = {}  # finger geom -> "left" | "right"
        for g in hits:
            body = m.body(m.geom_bodyid[g]).name
            for side in ("left", "right"):
                if body.startswith(f"gripper/{side}_"):
                    self._side[g] = side
        self.pads = [g for g in self._side if "pad" in m.geom(g).name] or list(self._side)
        self._start = {p: env.part_pose(p)[0] for p in self.parts}
        self._rel: dict[str, np.ndarray] = {}
        self._tip = env.data.site_xpos[env.tip].copy()
        fixture_body = m.body("fixture").id
        self._fixture = {g for g in hits if m.geom_bodyid[g] == fixture_body}
        robot = [g for g in hits if env._robot_geom[g]]
        self._link = {g: link_group(m.body(m.geom_bodyid[g]).name, m.geom(g).name) for g in robot}
        self.fixture = FixtureTracker()
        self._force6 = np.zeros(6)
        self.decoys: list[dict[str, Any]] = []

    def _goal_xy(self, part: str, pos: np.ndarray) -> float:
        _i, goal = self.goals[part]
        seat = self.env.seats.get(goal.seat)
        if seat is not None and seat.kind == "tray":
            local = np.asarray(seat.local(pos))[:2]
            return float(np.linalg.norm(local - np.clip(local, -np.array(seat.half), np.array(seat.half))))
        slot, count = self.env._tray_slots().get(part, (0, 1))
        return float(np.linalg.norm(pos[:2] - self.env.seated_pose(goal, slot, count)[0][:2]))

    def _offset(self, part: str, pos: np.ndarray, quat: np.ndarray) -> dict[str, float]:
        """Where a goal part is against its seated pose: dx, dy in the seat's frame (axes along the fixture's),
        height error, and tilt of its axis, all at the step read."""
        _i, goal = self.goals[part]
        slot, count = self.env._tray_slots().get(part, (0, 1))
        target, target_quat = self.env.seated_pose(goal, slot, count)
        seat = self.env.seats.get(goal.seat)
        if seat is not None and hasattr(seat, "pose"):
            c, s = math.cos(seat.pose.yaw), math.sin(seat.pose.yaw)
        else:
            c, s = 1.0, 0.0
        dx, dy = float(pos[0] - target[0]), float(pos[1] - target[1])

        def axis(q: np.ndarray) -> np.ndarray:  # the body z axis, from a quaternion (w, x, y, z) or a rotation matrix
            q = np.asarray(q, dtype=float)
            if q.size == 9:
                return q.reshape(3, 3)[:, 2]
            w, x, y, z = q.reshape(-1)[:4]
            return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

        cos = float(np.clip(abs(axis(quat) @ axis(target_quat)), 0.0, 1.0))
        return {"dx_mm": round(1000 * (c * dx + s * dy), 2), "dy_mm": round(1000 * (-s * dx + c * dy), 2),
                "dz_mm": round(1000 * float(pos[2] - target[2]), 2), "tilt_deg": round(math.degrees(math.acos(cos)), 2)}

    def after_step(self) -> None:
        try:
            self._read()
        except Exception as exc:  # noqa: BLE001 - a probe fault must never fail the scored episode
            self.error = self.error or f"step {self.env.step_count}: {exc!r}"

    def _read(self) -> None:
        env, mj = self.env, self._mj
        m, d = env.model, env.data
        touch: dict[str, set[str]] = {p: set() for p in self.parts}
        for c in d.contact[:d.ncon]:
            for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if a in self._side and b in self._geom_part:
                    touch[self._geom_part[b]].add(self._side[a])
        tip, rot = d.site_xpos[env.tip].copy(), d.site_xmat[env.tip].reshape(3, 3)
        robot_touch = env._contact_parts()
        ev = env.last_eval
        facts = {}
        for p in self.parts:
            pos, quat = env.part_pose(p)[:2]
            rel = rot.T @ (pos - tip)
            dist = min(mj.mj_geomDistance(m, d, pad, g, 1.0, None) for pad in self.pads for g in self.part_geoms[p])
            f = {"dist": max(float(dist), 0.0), "left": "left" in touch[p], "right": "right" in touch[p],
                 "slip": float(np.linalg.norm(rel - self._rel[p])) if p in self._rel else None,
                 "rise": float(pos[2] - self._start[p][2]),
                 "moved": float(np.linalg.norm(pos[:2] - self._start[p][:2])), "pos": pos}
            self._rel[p] = rel
            if p in self.goals:
                state = ev.goals[self.goals[p][0]]
                f.update(goal_xy=self._goal_xy(p, pos), pose_ok=state.pose_ok, released=p not in robot_touch,
                         met=state.met, wrong_seat=state.wrong_seat, offset=self._offset(p, pos, quat))
            facts[p] = f
        peaks = {"tcp_speed_m_s": float(np.linalg.norm(tip - self._tip)) / self._dt,
                 "tcp_force_n": float(env.safety_peaks.get("tcp_force_n", 0.0))}
        self._tip = tip
        self.tracker.update(env.step_count, facts, {"violations": ev.violations, "peaks": peaks,
                                                    "protective_stop": env.protective_stop})
        self.fixture.update(env.step_count, self._fixture_contacts(robot_touch), self._phase(robot_touch))
        self.decoys = decoy_seated(env)

    def _phase(self, robot_touch: set[str]) -> str:
        """The probe's view of what the arm is doing (the policy's own phase is not visible to the engine)."""
        first = self.tracker.first
        part = next((p for p in self.goals if p in robot_touch), None) or max(self.goals, key=lambda p: len(first[p]))
        done = [s for s in STAGES if s in first[part]]
        return f"{part} {done[-1] if done else 'before approach'}" + (" (touching)" if part in robot_touch else "")

    def _at_seat(self, pos: np.ndarray) -> bool:
        """Contact point within FIXTURE_AT_SEAT of the mouth of a goal seat whose part has been transported."""
        for part, (_i, goal) in self.goals.items():
            seat = self.env.seats.get(goal.seat)
            if seat is None or "transported" not in self.tracker.first[part]:
                continue
            if seat.kind == "tray":
                if seat.in_tray(pos, margin=-FIXTURE_AT_SEAT):
                    return True
            elif np.linalg.norm(np.asarray(pos[:2]) - np.asarray(seat.xy)) - max(seat.radius, seat.apothem) <= FIXTURE_AT_SEAT:
                return True
        return False

    def _fixture_contacts(self, robot_touch: set[str]) -> list[dict]:
        m, d, out = self.env.model, self.env.data, []
        for i, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in self._fixture else g1 if g2 in self._fixture else None
            if other is None:
                continue
            if other in self._link:
                who = self._link[other]
            elif self._geom_part.get(other) in robot_touch:
                who = "held part"
            else:
                continue  # a part resting on the fixture, untouched by the robot
            self._mj.mj_contactForce(m, d, i, self._force6)
            out.append({"who": who, "force": abs(float(self._force6[0])),
                        "at_seat": who in ("pads", "fingers") and self._at_seat(c.pos)})
        return out

    def summary(self) -> dict[str, Any]:
        out = self.tracker.summary()
        fx = self.fixture.summary()
        out["events"] += fx.pop("events")
        out["peaks"]["fixture_force_n"] = fx.pop("fixture_force_n")
        out.update(fx)
        out["decoy_seated"] = self.decoys
        if self.error:
            out["events"].append({"type": "probe_error", "detail": self.error})
        return out


def _dump_truth(env: Any) -> None:
    """With RC_STEP0_DUMP set, write the simulator truth at reset (every part and the fixture) to
    `$RC_STEP0_DUMP/truth-latest.json`; the runner files it beside the step-0 observation."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    folder = os.environ.get("RC_STEP0_DUMP")
    if not folder:
        return
    parts = []
    for tp in env.task.parts:
        pos, quat = env.part_pose(tp.name)[:2]
        part = tp.part
        parts.append({"name": tp.name, "part_id": part.part_id, "kind": part.shape, "pos_m": [float(v) for v in pos],
                      "quat_or_rot": [float(v) for v in np.asarray(quat).reshape(-1)],
                      "across_flats_m": part.across_flats, "thickness_m": part.thickness, "hole_m": part.hole,
                      "outer_diameter_m": part.outer_diameter, "diameter_m": part.diameter, "length_m": part.length,
                      "head_height_m": part.head_height, "is_goal_part": tp.name in {g.part for g in env.task.goals}})
    for name in env.active_clutter:
        pos, quat = env.part_pose(name)[:2]
        parts.append({"name": name, "kind": "clutter", "pos_m": [float(v) for v in pos],
                      "quat_or_rot": [float(v) for v in np.asarray(quat).reshape(-1)]})
    fixture = env.fixture_pose
    truth = {"task_id": getattr(env.task, "task_id", None), "parts": parts,
             "fixture": {k: (float(v) if isinstance(v, (int, float)) else [float(x) for x in v])
                         for k, v in vars(fixture).items()} if hasattr(fixture, "__dict__") else repr(fixture),
             "seats": {name: {"kind": seat.kind, "xy_m": [float(v) for v in seat.xy]} for name, seat in env.seats.items()},
             "goals": [{"part": g.part, "seat": g.seat, "on": getattr(g, "on", None), "pose": getattr(g, "pose", None)}
                       for g in env.task.goals]}
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, "truth-latest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=1, default=repr)
    os.replace(tmp, os.path.join(folder, "truth-latest.json"))


def install() -> None:
    """Patch the engine classes in this process. Idempotent."""
    from rc_engine.episode import EpisodeManager  # noqa: PLC0415
    from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

    if getattr(TabletopEnv, "_stage_probe_installed", False):
        return
    reset0, step0, manager_step0 = TabletopEnv.reset, TabletopEnv.step, EpisodeManager.step

    @functools.wraps(reset0)  # EpisodeManager.reset inspects the signature for `options` (eval profile, room)
    def reset(self, *args, **kwargs):
        obs = reset0(self, *args, **kwargs)
        try:
            self._stage_probe = Probe(self)
            _dump_truth(self)
        except Exception as exc:  # noqa: BLE001 - never fail the episode
            self._stage_probe = None
            print(f"[stage_probe] disabled for this episode: {exc!r}", flush=True)
        return obs

    def step(self, action):
        result = step0(self, action)
        if getattr(self, "_stage_probe", None) is not None:
            self._stage_probe.after_step()
        return result

    def manager_step(self, body):
        env = self.env
        payload = manager_step0(self, body)
        probe = getattr(env, "_stage_probe", None)
        if probe is None or "info" not in payload:
            return payload
        return {**payload, "info": {**payload["info"], "stage_probe": probe.summary()}}

    TabletopEnv.reset, TabletopEnv.step, EpisodeManager.step = reset, step, manager_step
    TabletopEnv._stage_probe_installed = True


if __name__ == "__main__":
    sys.path.pop(0)  # this script's folder: keep our scripts out of the engine's imports
    install()
    from rc_engine.__main__ import main

    main()
