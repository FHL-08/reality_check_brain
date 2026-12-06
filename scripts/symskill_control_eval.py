"""Closed-loop Track C oracle planner through Track B's 500 Hz servoJ viability controller."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACK_C = Path(
    os.environ.get(
        "TRACK_C_ROOT",
        "/home/j30695fl/.t3/worktrees/reality_check_brain/t3-0bbe3549-0ee56ee9d0fd6063",
    )
)
sys.path.insert(0, str(ROOT))
# Track C supplies its newer planner dependencies; this repo supplies daqp.
for _site in (ROOT / ".venv" / "lib").glob("python*/site-packages"):
    sys.path.append(str(_site))


def import_track_c_symskill():
    """Import Track C's symskill and perception modules read-only."""
    import brain

    for sub in ("symskill", "perception"):
        name = f"brain.{sub}"
        pkg = ModuleType(name)
        pkg.__path__ = [str(TRACK_C / "brain" / sub)]
        sys.modules[name] = pkg
        setattr(brain, sub, pkg)


def oracle_covariance():
    """Smallest in-support posterior width used by the production audit contract.

    The scene mean remains exact oracle truth. Strictly zero object covariance is
    outside the frozen network's training support, so the adapter uses the lower
    edge of that support rather than pretending the network was calibrated there.
    """
    sigma = np.r_[np.full(3, 0.002), np.deg2rad(np.full(3, 1.0))]
    return np.diag(sigma**2)


def oracle_table_covariance():
    """Lower-edge table plane-height uncertainty; exact zero is outside support."""
    return np.diag([0.0, 0.0, 0.0, 0.00051**2])


def type_shape(env, obj):
    if obj.type_id == "fixture":
        return "fixture"
    try:
        return env._parts[obj.id].part.shape
    except Exception:
        if obj.type_id.startswith("nut"):
            return "nut"
        if obj.type_id.startswith("washer"):
            return "washer"
        return "bolt"


def passive_drift(model):
    from rc_engine import cell

    gravity = float(np.linalg.norm(model.opt.gravity))
    slope = np.arctan(np.sqrt(2) * 0.02 / np.linalg.norm(np.asarray(cell.TABLE["size"]) / 2))
    friction = model.geom("table").friction[0]
    return float(0.12**2 / (gravity * (friction * np.cos(slope) - np.sin(slope))))


class ControlledOracleAdapter:
    """Track C ServoAdapter interface, executed by Track B servoJ certification."""

    def __init__(self, env, record):
        import_track_c_symskill()
        from brain.control.mujoco_driver import MujocoURDriver
        from brain.control.ur_servo import ServoJ
        from brain.control.vpp_controller import VPPController
        from rc_engine.arm_limits import JOINT_STEP_CLAMP
        from rc_engine.tasks.tabletop import CONTROL_DT

        from brain.control.dq_kinematics import UR12E_Q_DOT_MAX, UR12eDQKinematics
        from brain.symskill.sim_interface import ServoAdapter

        self._base = ServoAdapter.__init__
        self._base(self)
        self.env = env
        self.PERIOD = float(CONTROL_DT)
        self.CLAMP = float(JOINT_STEP_CLAMP)
        steps = env.max_steps if getattr(env, "max_steps", None) is not None else env.spec.episode_length
        self.budget_s = float(steps) * self.PERIOD
        self.q_meas = np.array(env.data.qpos[:6], dtype=np.float64)
        self.g_meas = 1.0
        self.g_cmd = 1.0
        self.peaks = {}
        self.record = record
        self.high_target = np.array(env.target, dtype=np.float64)
        self.held_id = None
        self.held_transform = None
        self.refusal = None
        self.refusals = []
        self.support_events = []
        self.alpha = []
        self.modification = []
        self.qp_ms = []
        self.env_query_ms = []
        self.tick_ms = []
        self.min_sca = []
        self.min_env = []
        self.intent_rate = []
        self.command_rate = []
        self.reference_gap = []
        self.target_tracking = []
        self.command_gap = []
        self.planner_delta = []
        self.covariance = oracle_covariance()
        self.drift = passive_drift(env.model)
        self.kin = UR12eDQKinematics.official_cell()
        self.servo = ServoJ.cell_model()
        self.controller = VPPController(self.kin, servoj=self.servo)
        self.driver = MujocoURDriver(env.model, env.data, env.part_body, self.servo, kinematics=self.kin)
        self.ticks_per_period = round(self.PERIOD / self.driver.dt)
        if not np.isclose(self.ticks_per_period * self.driver.dt, self.PERIOD):
            raise ValueError("Track C control period must be an exact number of servoJ ticks")
        self.qdot_max = UR12E_Q_DOT_MAX
        self.allowed_pairs = frozenset()
        self.support_pairs = frozenset()
        self._active_pairs = None
        self.contact_peaks = {"force_n": 0.0, "penetration_m": 0.0}
        self.unintended_contacts = 0

    # The class cannot statically subclass C ServoAdapter before the import hook,
    # so delegate its shared API after construction.
    def __getattr__(self, name):
        from brain.symskill.sim_interface import ServoAdapter

        attr = getattr(ServoAdapter, name, None)
        if attr is not None and hasattr(attr, "__get__"):
            return attr.__get__(self, type(self))
        raise AttributeError(name)

    def done(self):
        return self.stop is not None or self.refusal is not None

    def target(self):
        return self.driver.reference.copy()

    def time(self):
        return self.env.step_count * self.PERIOD

    def observation_time(self):
        return self.time()

    def observation_failure_count(self):
        return 0

    def wait_for_observation_after(self, exposure_time):
        deadline = self.time() + 1.0
        while not self.done() and self.time() <= deadline:
            if self.observation_time() >= float(exposure_time):
                return True
            self.hold(self.g_cmd, self.PERIOD)
        return self.observation_time() >= float(exposure_time)

    def truth(self):
        from brain.symskill.scene import sim_scene

        return sim_scene(self.env)

    def scene(self):
        scene = self.truth()
        return replace(
            scene, objects=tuple(replace(obj, pose_covariance=np.zeros((6, 6))) for obj in scene.objects)
        )

    def close(self):
        self.controller.close()
        self.driver.close()

    def _pad_aperture(self):
        left, right = self.driver.pads
        d = self.env.data
        normal = -d.geom_xmat[left].reshape(3, 3)[:, 2]
        return float(max(0.0, normal @ (d.geom_xpos[right] - d.geom_xpos[left]) - self.driver.pad_thickness))

    def _contact_part(self):
        d = self.env.data
        if not d.ncon or self._pad_aperture() < 0.015:
            return None
        pads = set(map(int, self.driver.pads))
        touches = {}
        for i in range(int(d.ncon)):
            g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
            for pad, other in ((g1, g2), (g2, g1)):
                if pad in pads and other in self.env._geom_part:
                    touches.setdefault(self.env._geom_part[other], set()).add(pad)
        both = [name for name, hit in touches.items() if len(hit) == 2]
        return sorted(both)[0] if both else None

    def _update_grasp(self):
        closing = self.g_cmd < 0.6
        if self.held_id is None and closing:
            candidate = self._contact_part()
            if candidate is not None:
                self.held_id = candidate
                self.held_transform = self._grasp_transform(candidate)
                self.controller._scene = None
                self.record["grasp_events"].append({"time": self.time(), "event": "grasp", "part": candidate})
        elif self.held_id is not None and not closing:
            self.record["grasp_events"].append(
                {"time": self.time(), "event": "release", "part": self.held_id}
            )
            self.held_id = None
            self.held_transform = None
            self.controller._scene = None

    def _grasp_transform(self, part):
        from rc_engine.embodiment import GRIPPERFRAME

        d = self.env.data
        site = d.site(GRIPPERFRAME)
        hand = np.eye(4)
        hand[:3, :3] = np.asarray(site.xmat).reshape(3, 3)
        hand[:3, 3] = np.asarray(site.xpos)
        pos, rot = self.env.part_pose(part)
        obj = np.eye(4)
        obj[:3, :3] = np.asarray(rot)
        obj[:3, 3] = np.asarray(pos)
        return np.linalg.inv(hand) @ obj

    def _viability_scene(self):
        from brain.control.env_viability import SceneObject, TablePlane, ViabilityScene
        from rc_engine.cell import BASE_Z

        from brain.types import PoseSE3

        c_scene = self.scene()
        objects = []
        for obj in c_scene.objects:
            pose = obj.pose.to_matrix()
            pose[:3, 3] += np.array([0.0, 0.0, BASE_Z])
            is_fixture = obj.type_id == "fixture"
            objects.append(
                SceneObject(
                    obj.id,
                    type_shape(self.env, obj),
                    PoseSE3.from_matrix(pose),
                    self.covariance.copy(),
                    0.0 if is_fixture else self.drift,
                    None if is_fixture else obj.type_id,
                )
            )
        plane_offset = float(c_scene.table.offset - c_scene.table.normal[2] * BASE_Z)
        table = TablePlane(
            np.asarray(c_scene.table.normal, dtype=np.float64),
            plane_offset,
            oracle_table_covariance(),
        )
        held = ()
        if self.held_id is not None:
            held = (
                SimpleNamespace(
                    object_id=self.held_id,
                    T_hand_object=self.held_transform.copy(),
                    pose_covariance=self.covariance.copy(),
                    probability=1.0,
                ),
            )
        return ViabilityScene(tuple(objects), table, held_parts=held)

    def _current_pairs(self):
        held_pairs = (
            frozenset((frozenset(("gripper", self.held_id)),)) if self.held_id is not None else frozenset()
        )
        pairs = frozenset(self.allowed_pairs) | frozenset(self.support_pairs) | held_pairs
        if pairs != self._active_pairs:
            self._active_pairs = pairs
            self.record.setdefault("pair_transitions", []).append(
                {"time": round(self.time(), 4), "pairs": sorted("+".join(sorted(pair)) for pair in pairs)}
            )
        return pairs

    def declare_support_contact(self, *link_object_pairs):
        """Primitive-scoped intended-contact declaration for contacting links only."""
        normalized = frozenset(
            frozenset(item) if isinstance(item, tuple) else frozenset(("gripper", item))
            for item in link_object_pairs
        )

        class _Declaration:
            def __enter__(inner):
                self._declared_pairs = self.support_pairs
                self.support_pairs = normalized
                self.record.setdefault("contact_declarations", []).append(
                    {
                        "time": round(self.time(), 4),
                        "event": "enter",
                        "pairs": sorted("+".join(sorted(p)) for p in normalized),
                    }
                )
                return self

            def __exit__(inner, exc_type, exc, tb):
                self.record.setdefault("contact_declarations", []).append(
                    {
                        "time": round(self.time(), 4),
                        "event": "exit",
                        "pairs": sorted("+".join(sorted(p)) for p in normalized),
                    }
                )
                self.support_pairs = getattr(self, "_declared_pairs", frozenset())
                return False

        return _Declaration()

    def _geom_arm_group(self, gid):
        if self.held_id is not None and self.env._geom_part.get(gid) == self.held_id:
            return "payload"
        body_name = self.env.model.body(self.env.model.geom_bodyid[gid]).name
        if "gripper" in body_name:
            return "gripper"
        if "wrist" in body_name:
            return "wrist"
        if "forearm" in body_name:
            return "forearm"
        if "upper_arm" in body_name:
            return "upper_arm"
        if "shoulder" in body_name:
            return "shoulder"
        return None

    def _geom_env_object(self, gid):
        body_name = self.env.model.body(self.env.model.geom_bodyid[gid]).name
        if "table" in body_name:
            return "table"
        if "fixture" in body_name:
            return "fixture"
        if gid in self.env._geom_part:
            return self.env._geom_part[gid]
        return None

    def _enforce_contact_bounds(self):
        """Force/penetration enforcement on declared contacts; zero unintended contacts."""
        import mujoco
        from rc_engine.arm_limits import TCP_FORCE_LIMIT

        d = self.env.data
        if not d.ncon:
            return
        active = self._current_pairs()
        # MuJoCo's default contact compliance width is 1 mm (solimp[2]); allow
        # up to 2x compliance depth under normal grasp/support load and enforce
        # the engine's TCP_FORCE_LIMIT on declared contacts.
        max_depth_m = 0.002
        worst_force = 0.0
        worst_depth = 0.0
        violation = None
        force = np.zeros(6)
        for index in range(int(d.ncon)):
            contact = d.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            for link_g, env_g in ((g1, g2), (g2, g1)):
                group = self._geom_arm_group(link_g)
                if group is None:
                    continue
                support = self._geom_env_object(env_g)
                if support is None:
                    continue
                if group == "payload" and support == self.held_id:
                    continue
                pair = frozenset((group, support))
                if pair not in active:
                    self.unintended_contacts += 1
                    if violation is None:
                        violation = f"undeclared {group}:{support} contact"
                    continue
                mujoco.mj_contactForce(self.env.model, d, index, force)
                force_norm = float(np.linalg.norm(force[:3]))
                depth = float(max(0.0, -contact.dist))
                worst_force = max(worst_force, force_norm)
                worst_depth = max(worst_depth, depth)
                if force_norm > TCP_FORCE_LIMIT:
                    violation = (
                        f"{group}:{support} contact force {force_norm:.3g}N exceeds {TCP_FORCE_LIMIT}N"
                    )
                elif depth > max_depth_m:
                    violation = f"{group}:{support} penetration {depth:.6g}m exceeds {max_depth_m}m"
        self.contact_peaks["force_n"] = max(self.contact_peaks["force_n"], worst_force)
        self.contact_peaks["penetration_m"] = max(self.contact_peaks["penetration_m"], worst_depth)
        if violation and self.refusal is None:
            event = {"time": round(self.time(), 4), "kind": "contact", "error": violation}
            self.refusals.append(event)
            self.refusal = event

    def _env_margin_report(self, q, limit=8):
        bound = self.controller._scene
        if bound is None:
            return []
        stiff_max = (
            self.controller.identification.current.stiffness_high
            * self.controller.identification.nominal_stiffness
        )
        ev = bound.geometry.evaluate_postures(
            np.asarray(q, dtype=np.float64)[None], np.zeros((1, 6)), stiff_max
        )
        recs = sorted(ev["records_per_u"][0], key=lambda item: item[0])[:limit]
        return [
            {
                "pair": r[3],
                "margin": float(r[0]),
                "dist": float(r[4]),
                "m_pose": float(r[5]),
                "p_allow": float(r[6]),
            }
            for r in recs
        ]

    def _support_violations(self, scene):
        """Exact perceived-scene geometry has no learned scene-feature bounding box."""
        return []

    def _desired_rate(self, q_ref, remaining_s):
        return np.clip((self.high_target - q_ref) / max(0.01, remaining_s), -self.qdot_max, self.qdot_max)

    def _intent(self, q, q_ref, closure, remaining_s):
        from brain.types import TwistCommand

        desired = self._desired_rate(q_ref, remaining_s)
        twist = self.kin.jacobian(q) @ desired
        return TwistCommand(twist[:3], twist[3:], closure, "track-c oracle hybrid"), desired

    def _controller_failure(self, kind, exc):
        event = {
            "time": round(self.time(), 4),
            "kind": kind,
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}",
        }
        if kind == "admission":
            self.refusals.append(event)
        else:
            self.support_events.append(event)
        if self.refusal is None:
            self.refusal = event

    def _send(self, delta, g):
        from rc_engine.arm_limits import SAFETY_LIMITS, over_limit

        if self.done():
            return
        delta = np.asarray(delta, dtype=np.float64)
        self.high_target = np.clip(
            self.target() + delta,
            self.env.ctrl_range[:6, 0],
            self.env.ctrl_range[:6, 1],
        )
        self.g_cmd = float(g)
        closure = float(np.clip(1.0 - float(g), 0.0, 1.0))  # C: 1 open; Track B driver: 1 closed
        samples = np.zeros(len(SAFETY_LIMITS))
        ticks_done = 0
        try:
            for tick in range(self.ticks_per_period):
                state = self.driver.read()
                self._update_grasp()
                scene = self._viability_scene()
                pairs = self._current_pairs()
                self._enforce_contact_bounds()
                if self.refusal is not None:
                    break
                remaining_s = (self.ticks_per_period - tick) * self.driver.dt
                cmd, desired = self._intent(state.q, state.servo_reference, closure, remaining_s)
                self.reference_gap.append(float(np.max(np.abs(self.high_target - state.servo_reference))))
                self.target_tracking.append(float(np.max(np.abs(self.high_target - state.q))))
                self.planner_delta.append(float(np.max(np.abs(delta))))
                if self.controller._scene is None:
                    if not self.record.get("support_scan_done"):
                        self.record["support_scan_done"] = True
                        self.record["support_scan"] = self._support_violations(scene)
                    try:
                        self.controller.refresh(state, scene, pairs, twist_cmd=cmd)
                        self.record["admissions"] += 1
                    except Exception as exc:
                        self._controller_failure("admission", exc)
                        break
                try:
                    command = self.controller.step(state, cmd, scene=scene, allowed_contact_pairs=pairs)
                except Exception as exc:
                    from brain.control.env_viability import SceneSupportError

                    if isinstance(exc, SceneSupportError):
                        try:
                            self.controller.refresh(state, scene, pairs, twist_cmd=cmd)
                            self.record["admissions"] += 1
                            command = self.controller.step(
                                state, cmd, scene=scene, allowed_contact_pairs=pairs
                            )
                        except Exception as re_exc:
                            self.record["env_margin_report"] = self._env_margin_report(state.q)
                            self._controller_failure("admission", re_exc)
                            break
                    else:
                        self.record["env_margin_report"] = self._env_margin_report(state.q)
                        debug = getattr(self.controller, "qp_failure_debug", None)
                        debug_path = os.environ.get("RC_QP_DEBUG_NPZ")
                        if debug is not None and debug_path:
                            np.savez(debug_path, **debug)
                        self._controller_failure("support", exc)
                        break
                denom = float(desired @ desired)
                if denom > 1e-12:
                    alpha = float(np.clip((command.q_dot_cmd @ desired) / denom, -1.0, 1.0))
                    modification = float(np.linalg.norm(command.q_dot_cmd - desired) / np.sqrt(denom))
                else:
                    alpha = 1.0 if float(np.max(np.abs(command.q_dot_cmd))) < 1e-9 else 0.0
                    modification = float(np.linalg.norm(command.q_dot_cmd))
                self.alpha.append(alpha)
                self.modification.append(modification)
                self.qp_ms.append(float(command.safety.qp_ms))
                self.env_query_ms.append(float(self.controller.last_env_query_ms))
                self.tick_ms.append(float(self.controller.handoff_ms))
                self.min_sca.append(float(command.brake_sca_margin))
                if command.brake_env_margin is not None:
                    self.min_env.append(float(command.brake_env_margin))
                self.intent_rate.append(float(np.max(np.abs(desired))))
                self.command_rate.append(float(np.max(np.abs(command.q_dot_cmd))))
                self.command_gap.append(float(np.max(np.abs(command.q_cmd - self.high_target))))
                state = self.driver.servoj(command.q_cmd, gripper_closure=command.gripper_norm)
                samples += np.asarray(self.driver.meter.measure(self.env.data), dtype=float)
                self.env._check_box(self.env.data)
                ticks_done += 1
                if self.driver.stop is not None and self.env.protective_stop is None:
                    self.env.protective_stop = {
                        "limit": self.driver.stop.limit,
                        "value": round(float(self.driver.stop.value), 3),
                        "step": self.env.step_count + 1,
                    }
                    break
        finally:
            # Preserve the engine's scoring contract even when a refusal ends the period early.
            if ticks_done:
                means = dict(zip(SAFETY_LIMITS, samples / ticks_done, strict=False))
                for key, value in means.items():
                    if value > self.env.safety_peaks[key]:
                        self.env.safety_peaks[key] = float(value)
                if (
                    self.env.enforce_safety_stop
                    and self.env.protective_stop is None
                    and (over := over_limit(means))
                ):
                    self.env.protective_stop = {
                        "limit": over[0],
                        "value": round(over[1], 1),
                        "step": self.env.step_count + 1,
                    }
            self.env.target = self.driver.reference.copy()
            self.env.q_cmd = self.driver.reference.copy()
            self.env._refresh_scene_kinematics()
            self.env._check_box(self.env.data)
            self.env.step_count += 1
            obs = self.env._obs()
            for i, goal in enumerate(self.env.task.goals):
                if self.env._first_met[i] < 0 and self.env._goal_ok(goal):
                    self.env._first_met[i] = self.env.step_count
            ev = self.env.evaluate()
            self.env.last_eval = ev
            self.env.hold = self.env.hold + 1 if ev.success_now else 0
            if self.env.hold == 1:
                self.env.hold_quality, self.env.hold_quality_limit = 1.0, None
            if self.env.hold and ev.quality < self.env.hold_quality:
                self.env.hold_quality, self.env.hold_quality_limit = ev.quality, ev.quality_limit
            success = (
                self.env.hold >= self.env.spec.hold_steps
                if hasattr(self.env.spec, "hold_steps")
                else self.env.hold >= 5
            )
            # The engine constant is authoritative; use it when available.
            try:
                from rc_engine.tasks.tabletop import HOLD_STEPS

                success = self.env.hold >= HOLD_STEPS and self.env.protective_stop is None
            except Exception:
                success = bool(success and self.env.protective_stop is None)
            result = self.env._result(obs, bool(success), ev)
            if self.env.protective_stop is not None:
                result.done = True
                if result.limits is not None:
                    result.limits["protective_stop"] = dict(self.env.protective_stop)
            self.q_meas = np.array(result.obs.joint_pos, dtype=np.float64)
            self.g_meas = float(result.obs.gripper)
            if self.env.protective_stop is not None and self.stop is None:
                self.stop = dict(self.env.protective_stop)
            self.peaks = dict(self.env.safety_peaks)
            self.success = bool(result.success) or self.success


def summarize(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return None
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "p10": float(np.quantile(arr, 0.1)),
        "p50": float(np.quantile(arr, 0.5)),
        "p90": float(np.quantile(arr, 0.9)),
        "max": float(arr.max()),
    }


def _wrap_declared_contacts(driver, sim):
    """Attach explicit link-specific intended-contact declarations read-only."""
    specs = {
        "topple_edge_nut": (("gripper", "table"), ("gripper", "part")),
        "pick_flat_nut": (("gripper", "table"), ("gripper", "part"), ("payload", "table")),
        "seat_nut_pocket": (
            ("gripper", "fixture"),
            ("gripper", "part"),
            ("payload", "fixture"),
            ("gripper", "table"),
        ),
        "stand_bolt_in_tray": (("gripper", "fixture"), ("gripper", "part"), ("payload", "fixture")),
    }
    for name, supports in specs.items():
        original = getattr(driver, name, None)
        if original is None:
            continue

        def wrapped(*args, _original=original, _supports=supports, **kwargs):
            pairs = tuple((link, args[0] if obj == "part" and args else obj) for link, obj in _supports)
            with sim.declare_support_contact(*pairs):
                return _original(*args, **kwargs)

        setattr(driver, name, wrapped)


def run_case(spec, seed=1000, episode_seconds=None):
    import_track_c_symskill()
    t0 = time.time()
    old_safety = os.environ.get("RC_SAFETY_STOP")
    os.environ["RC_SAFETY_STOP"] = "enforce"
    env = None
    sim = None
    out = {"spec": spec, "seed": int(seed), "architecture": "track_c_oracle_plus_track_b_vpp_servoj"}
    try:
        from brain.symskill import cell

        cell.import_engine()
        from rc_engine.tasks.tabletop import TabletopEnv

        from brain.symskill.hybrid import HybridSymbolicExecutor

        task = cell.load_task_spec(Path(spec))
        env = TabletopEnv(task)
        env.render = False
        if episode_seconds is not None:
            env.max_steps = round(float(episode_seconds) * 20.0)
        env.reset(int(seed), {"profile": "public"})
        goals = {g.part: g.seat for g in env.task.goals if g.seat.startswith("hex_")}
        standing_goals = [
            g for g in env.task.goals if g.seat == "tray" and getattr(g, "pose", None) == "standing"
        ]
        record = {"admissions": 0, "grasp_events": []}
        sim = ControlledOracleAdapter(env, record)
        try:
            if standing_goals:
                ex = HybridSymbolicExecutor(sim, {}, ordered=env.task.ordered)
                _wrap_declared_contacts(ex.driver, sim)
                standing = ex.driver.stand_bolt_in_tray(standing_goals[0].part)
                if standing.get("ok") and not sim.done():
                    ex.driver.hold_gripper(1.0, 1.0)
                result = {
                    "success": bool(standing.get("ok")),
                    "atoms": set(),
                    "failure": standing.get("failure"),
                    "events": ex.driver.events,
                }
            else:
                ex = HybridSymbolicExecutor(sim, goals, ordered=env.task.ordered)
                _wrap_declared_contacts(ex.driver, sim)
                result = ex.run()
                if result["success"] and not sim.done():
                    ex.driver.hold_gripper(1.0, 1.0)
            out.update(
                success=bool(sim.success),
                symbolic_success=bool(result["success"]),
                seconds=round(sim.time() - ex.driver.t0, 2),
                total_seconds=round(sim.time(), 2),
                protective_stop=sim.stop,
                refusal=sim.refusal,
                refusals=sim.refusals,
                support_events=sim.support_events[:12],
                support_scan=record.get("support_scan", []),
                admissions=record["admissions"],
                grasp_events=record["grasp_events"],
                pair_transitions=record.get("pair_transitions", []),
                contact_declarations=record.get("contact_declarations", []),
                failure=result["failure"],
                actions=ex.actions,
                events=result["events"],
                final_atoms=sorted(map(str, result["atoms"])),
                alpha=summarize(sim.alpha),
                modification=summarize(sim.modification),
                intervention_fraction=float(np.mean(np.asarray(sim.modification) > 1e-3))
                if sim.modification
                else 0.0,
                alpha_below_099=float(np.mean(np.asarray(sim.alpha) < 0.99)) if sim.alpha else 0.0,
                qp_ms=summarize(sim.qp_ms),
                env_query_ms=summarize(sim.env_query_ms),
                tick_ms=summarize(sim.tick_ms),
                min_sca=summarize(sim.min_sca),
                min_env=summarize(sim.min_env),
                intent_rate=summarize(sim.intent_rate),
                command_rate=summarize(sim.command_rate),
                reference_gap=summarize(sim.reference_gap),
                target_tracking=summarize(sim.target_tracking),
                command_gap=summarize(sim.command_gap),
                planner_delta=summarize(sim.planner_delta),
                env_margin_report=sim.record.get("env_margin_report"),
                unintended_contacts=sim.unintended_contacts,
                contact_peaks=sim.contact_peaks,
                safety_peaks=sim.peaks,
            )
        except Exception as exc:
            out.update(
                success=False,
                failure=f"crash: {type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(limit=8),
                refusal=sim.refusal,
                refusals=sim.refusals,
                support_events=sim.support_events[:12],
                support_scan=record.get("support_scan", []),
                alpha=summarize(sim.alpha),
                modification=summarize(sim.modification),
            )
    except Exception as exc:
        out.update(
            success=False,
            failure=f"setup crash: {type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(limit=8),
        )
    finally:
        try:
            if sim is not None:
                sim.close()
            if env is not None:
                env.close()
        finally:
            if old_safety is None:
                os.environ.pop("RC_SAFETY_STOP", None)
            else:
                os.environ["RC_SAFETY_STOP"] = old_safety
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def _one(job):
    return run_case(*job)


CASES = {
    "hv_05_nut_m36_pocket": "tier_v1/hv_05_nut_m36_pocket.json",
    "w_07_n36_on_edge_pocket": "tier_w2/w_07_n36_on_edge_pocket.json",
    "b3_two_nuts_to_pockets": "tier_b/b3_two_nuts_to_pockets.json",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episode-seconds", type=float)
    args = parser.parse_args()
    spec_root = TRACK_C / "out" / "symskill_evals" / "evals" / "tasks" / "packs"
    names = [args.case] if args.case else sorted(CASES)
    jobs = [(str(spec_root / CASES[name]), args.seed, args.episode_seconds) for name in names]
    if len(jobs) == 1 or args.workers == 1:
        results = [_one(job) for job in jobs]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
            futures = {pool.submit(_one, job): job for job in jobs}
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(key=lambda row: row["spec"])
    payload = {"seed": args.seed, "results": results}
    text = json.dumps(payload, indent=1, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
