"""Sample one powered-hold replay from each independent servoJ episode."""

from __future__ import annotations

import json
import os
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import modal
import numpy as np
import torch

from scripts.eval_control_modal import (
    CONTAINER_LIMIT, DATA, PACK, POPULATIONS, REMOTE_PACK, ROOT, _saved_scene, app, image, score_shard,
    track_b_job, volume,
)

if modal.is_local():
    image = image.add_local_file(PACK / "PUBLISHED_FROM", f"{REMOTE_PACK}/PUBLISHED_FROM")
    for name in ("scripts/eval_control_modal.py", "scripts/eval_control_plant.py", "assets/models/ur12e_sca_envelope.pt",
                 "assets/models/ur12e_env_envelope.pt"):
        image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")

class ClosedLoopVisits:
    """Use the paced solver and its hard hold rows for one certified refresh interval."""

    refresh_ticks = 16

    def __init__(self, cuts, held):
        from eval_control_plant import CachedPlantRateExperiment

        from brain.control.learned_envelope import MarginEnvelope, MarginNet
        from brain.control.ur_servo import SERVOJ_BRAKE_POLICY, ServoJ

        self.servo = ServoJ.cell_model()
        self.control = CachedPlantRateExperiment(None, servoj=self.servo, refresh_ticks=self.refresh_ticks, reference_ticks=2)
        self.held = held
        self.models = {}
        self.artifacts = {}
        weights_dir = Path("/opt/track-b")
        for kind in ("env", "sca"):
            artifact = torch.load(weights_dir / f"{kind}.pt", weights_only=True, map_location="cpu")
            if artifact.get("brake_policy") != SERVOJ_BRAKE_POLICY or artifact.get("held_part", False) != held:
                raise ValueError("closed-loop audit uses a different brake or payload schema from the weights")
            if kind == "env" and not artifact["scene_geometry"]:
                raise ValueError("closed-loop audit requires catalogue-conditioned environment weights")
            state = artifact["state"]
            hidden, width = state["first.weight"].shape
            model = MarginNet(width - 12, hidden)
            model.load_state_dict(state)
            self.models[kind] = MarginEnvelope(model, 0.)
            self.artifacts[kind] = artifact["training_support"]
        self.cuts = cuts
        self.admission = Counter()
        self.band = Counter()
        self.flange_peak = 0.
        self.attempts = 0

    def start(self, model, data, part_bodies, carried):
        from eval_control_env_labels import _geometry, payload_features

        from brain.control.mujoco_driver import MujocoURDriver
        from brain.control.payload_bounds import rigid_payload_bounds
        from brain.control.rigid_dynamics import RigidToolInertia
        from rc_engine.tasks.tabletop import PART_DENSITY

        self.driver = MujocoURDriver(
            model, data, part_bodies, self.servo, kinematics=self.control.kin,
            rigid_payload_body=None if carried is None else carried[2],
        )
        self.carried_features = np.empty(0)
        if carried is not None:
            part, pose, _ = carried
            self.carried_features = payload_features(
                pose[None], np.asarray([_geometry(part, PART_DENSITY)]), normalized=True
            )[0]
            obj = SimpleNamespace(id="payload", type_id=part.part_id)
            item = SimpleNamespace(object_id=obj.id, T_hand_object=pose, pose_covariance=np.zeros((6, 6)), probability=1.)
            # The synthetic payload has an exact catalogue ID and rigid hand
            # pose. Use its nominal mass in A and bound its gravity as torque.
            # This model is compiled from the scene input, not from plant state.
            self.control.predictor.tool = RigidToolInertia(rigid_payload=(obj.type_id, pose))
            self.control.test_torque += rigid_payload_bounds(
                SimpleNamespace(objects=[obj], held_parts=[item]), self.control.kin.tcp_offset,
                np.linalg.norm(model.opt.gravity),
            ).gravity
            self.pads = tuple(model.geom(f"gripper/{side}_pad1").id for side in ("left", "right"))
            self.pad_thickness = model.geom_size[list(self.pads), 2].sum()

    def run(self, data, scene, ticks, closure, rank, copies, rate, boundary_target, label_live):
        import mujoco
        from eval_control_env_labels import SLIDE_MPS, catalogue_geometry
        from eval_control_plant import _NUMERIC_TOL, prepare_servoj_chart

        from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES, _pose_radius
        from brain.control.learned_envelope import MarginJets, interval_margin
        from brain.control.vpp_controller import CommandKernelError
        from brain.types import TwistCommand

        self.attempts += 1
        groups = len(ARM_CONTACT_GROUPS) + int(self.held)
        kinds = len(SCENE_TYPES)
        object_types = [0, 1] + list(range(2, kinds)) * copies
        scene = np.column_stack((scene, catalogue_geometry(rank, copies),
                                 np.broadcast_to(self.carried_features, (len(scene), self.carried_features.size))))
        lower, upper = self.artifacts["env"]["scene"]
        if (interval_margin(torch.from_numpy(scene), lower[object_types], upper[object_types]) < 0).any():
            self.admission["scene_support"] += 1
            return None
        model = self.driver.model
        # In this synthetic population a passive slide starts within the labeller's velocity support.
        # Bound displacement on the most tilted sampled tabletop using its sliding friction.
        from rc_engine import cell

        gravity = np.linalg.norm(model.opt.gravity)
        slope = np.arctan(np.sqrt(2) * 0.02 / np.linalg.norm(np.asarray(cell.TABLE["size"]) / 2))
        friction = model.geom("table").friction[0]
        drift = SLIDE_MPS**2 / (gravity * (friction * np.cos(slope) - np.sin(slope)))
        support = _saved_scene(scene, object_types, drift=drift)
        pose_start = 12 + groups + kinds
        pose_weights = self.models["env"].net.first.weight.detach().numpy()[:, pose_start:pose_start + 9]
        radii = np.repeat(_pose_radius(pose_weights, support), groups, axis=0)
        features = np.column_stack((np.tile(np.eye(groups), (len(scene), 1)),
                                     np.repeat(np.eye(kinds)[object_types], groups, axis=0),
                                     np.repeat(scene, groups, axis=0)))
        roles = np.repeat(object_types, groups) * groups + np.tile(np.arange(groups), len(scene))
        self.compiled = {}
        aperture_bounds = []
        for name, context, radius, thresholds in (
            ("env", features, radii, np.asarray(self.cuts["role"])[roles]),
            ("sca", np.empty((1, 0)), 0., np.asarray(self.cuts["sca"])),
        ):
            minimum, maximum = (float(x.item()) for x in self.artifacts[name]["aperture"])
            aperture_bounds.append((minimum, maximum))
            weights = self.models[name].net.first.weight.detach().numpy()[:, -1]
            context = np.column_stack((context, np.full(len(context), (minimum + maximum) / 2)))
            self.compiled[name] = (context, radius + np.abs(weights) * (maximum - minimum) / 2, thresholds)
        self.aperture_min = max(bounds[0] for bounds in aperture_bounds)
        self.aperture_max = min(bounds[1] for bounds in aperture_bounds)

        def learned(q, width):
            jets = []
            for kind in ("sca", "env"):
                context, radius, thresholds = self.compiled[kind]
                values = self.models[kind].jets(np.repeat(q, len(context), 0), context,
                                                np.repeat(width, len(context), 0), radius)
                jets.append(MarginJets(values.values - thresholds, values.gradients, values.hessians))
            return jets

        mujoco.mj_forward(model, data)
        if self.driver.box.check(data):
            self.admission["initial_box"] += 1
            return None
        ctl = self.control
        encoder = self.driver.read()
        if not self.aperture_min <= self._aperture(data, encoder) <= self.aperture_max:
            self.admission["aperture_support"] += 1
            return None
        reference = encoder.q.copy()
        ctl.reset(reference)
        proposed, _ = prepare_servoj_chart(
            ctl, encoder.q, encoder.q_dot, reference, ctl.reference_width, None, self.refresh_ticks,
            ctl._scale, ctl._ridge, learned,
        )
        if isinstance(proposed, CommandKernelError):
            self.admission["inertia_chart"] += 1
            return None
        if not ctl._admit(proposed, encoder, reference, frozenset()):
            self.admission["hold_witness"] += 1
            _, sca_margin, env_margin, box_margin, _ = proposed
            self.admission["negative_sca_at_centre"] += int(sca_margin < 0)
            self.admission["negative_env_at_centre"] += int(env_margin < 0)
            self.admission["negative_box_at_centre"] += int(box_margin < 0)
            return None
        self.driver.stop = None
        self.driver.reference = reference
        # Boundary trials command toward a physical contact surface found
        # before scoring the hold. Ordinary intents come from the scene seed.
        if boundary_target is not None:
            offset = boundary_target - encoder.q
            rate = offset / max(ctl.limits.dt, np.max(np.abs(offset) / ctl.rate_cap))
        twist = ctl.kin.jacobian(encoder.q) @ rate
        intent = TwistCommand(twist[:3], twist[3:], closure, "closed-loop audit")
        label_live()
        for _ in range(ticks):
            command = ctl._solve_chart(encoder, intent)
            encoder = self.driver.servoj(command.q_cmd, gripper_closure=closure)
            if self.driver.stop or not ctl.chart.contains_measurement(encoder.q, encoder.q_dot, _NUMERIC_TOL * ctl.limits.dt):
                chart = ctl.chart
                error = np.abs(np.r_[encoder.q - chart.reference, ctl.limits.dt * encoder.q_dot] - chart.x)
                excess = (error - chart.error[chart.elapsed]).tolist()
                contacts = {}
                for c in data.contact:
                    if c.dist < 0:
                        pair = tuple(self.driver.model.body(self.driver.model.geom_bodyid[g]).name for g in c.geom)
                        contacts[pair] = max(contacts.get(pair, 0.), -float(c.dist))
                raise RuntimeError(
                    f"visit {self.attempts}, tick {chart.elapsed}, stop={self.driver.stop}, "
                    f"tube excess={excess}, contact depths={contacts}, starting q={reference.tolist()}"
                )
            if not self.aperture_min <= self._aperture(data, encoder) <= self.aperture_max:
                raise RuntimeError("admitted closed-loop aperture left its calibrated interval")
            self.flange_peak = max(self.flange_peak, self.driver.box.speed(data))
            label_live()
        return self.driver.reference

    def _aperture(self, data, encoder):
        if self.held:
            left, right = self.pads
            normal = -data.geom_xmat[left].reshape(3, 3)[:, 2]
            return max(0., normal @ (data.geom_xpos[right] - data.geom_xpos[left]) - self.pad_thickness)
        return float(np.clip(1 - encoder.gripper_norm, 0., 1.))

    def observe(self, path, aperture, env_hit, sca_hit):
        from eval_control_dynamic import NEAR_THRESHOLD_LOGIT
        from brain.control.learned_envelope import joint_score_band

        # Saved arrays use float32. Account only for its representation error.
        tolerance = np.finfo(path.dtype).eps
        if ((aperture < self.aperture_min - tolerance) | (aperture > self.aperture_max + tolerance)).any():
            raise RuntimeError("dynamic hold aperture left its calibrated interval")
        if ((path < self.control.q_min - tolerance) | (path > self.control.q_max + tolerance)).any():
            raise RuntimeError("dynamic hold crossed a protective joint limit")
        joints = np.column_stack((np.sin(path), np.cos(path)))
        margins = []
        for kind, hit in (("env", env_hit.any()), ("sca", sca_hit)):
            context, radius, thresholds = self.compiled[kind]
            first, last = self.models[kind].net.first, self.models[kind].net.last
            w = first.weight.detach().numpy()
            out = last.weight.detach().numpy()[0]
            base = joints @ w[:, :12].T + first.bias.detach().numpy()
            bias = context @ w[:, 12:].T - np.sign(out) * radius
            margin = float((np.tanh(base[:, None] + bias) @ out + last.bias.item() - thresholds).min())
            margins.append(margin)
            if 0 < margin <= NEAR_THRESHOLD_LOGIT:
                self.band[kind] += 1
                self.band[f"{kind}_contacts"] += int(hit)
        if joint_score_band(*margins, NEAR_THRESHOLD_LOGIT) == "positive":
            self.band["joint_band"] += 1
            self.band["joint_band_contacts"] += int(env_hit.any() or sca_hit)

    def observe_hold_tick(self, data):
        from rc_engine.arm_limits import SAFETY_LIMITS, over_limit

        from brain.control.dq_kinematics import UR12E_Q_DOT_MAX

        self.flange_peak = max(self.flange_peak, self.driver.box.speed(data))
        hit = self.driver.box.check(data) or over_limit(
            dict(zip(SAFETY_LIMITS, self.driver.meter.measure(data), strict=True))
        )
        if hit:
            raise RuntimeError(f"admitted servoJ hold tripped {hit[0]} at {hit[1]:g}")
        if np.any(np.abs(data.qvel[self.driver.dofs]) > UR12E_Q_DOT_MAX):
            raise RuntimeError("admitted servoJ hold exceeded an encoder joint-speed limit")


@app.function(image=image, max_containers=CONTAINER_LIMIT, cpu=1, memory=2048, timeout=900, volumes={str(DATA): volume})
def episode_shard(population: str, index: int, count: int, base_seed: int, cuts: dict, held: bool, boundary: bool):
    from eval_control_env_labels import label_scene_block

    from brain.control.engine_limits import engine_limits
    from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES

    engine_limits()
    seed = base_seed + list(POPULATIONS).index(population)
    copies = 2 if held else 1
    visits = ClosedLoopVisits(cuts, held)
    rank = index % 6
    if held:
        from rc_engine.tasks.tabletop import KIT
        held_variant = len(KIT)
        rank = (index // held_variant + index) % 6
    try:
        data = label_scene_block(
            (index, count, seed, None, True, POPULATIONS[population], rank, True, copies, held),
            servoj=True, posterior_orientations=True, visit=visits, hard_boundaries=boundary,
            boundary_role="nut/forearm" if boundary and not held else "",
        )
    except RuntimeError as exc:
        raise RuntimeError(f"{population}/{index}, count={count}, seed={seed}: {exc}") from exc
    finally:
        visits.control.close()
    contacts = data["collision"]
    if held:
        contacts = np.concatenate((contacts, data["payload_collision"][..., None]), axis=-1)
    roles = (*ARM_CONTACT_GROUPS, "payload") if held else ARM_CONTACT_GROUPS
    kinds = [0, 1] + list(range(2, len(SCENE_TYPES))) * copies
    role_counts = {
        f"{kind}/{role}": int(contacts[:, np.asarray(kinds) == i, j].any(axis=1).sum())
        for i, kind in enumerate(SCENE_TYPES) for j, role in enumerate(roles)
    }
    environment = contacts.any(axis=(1, 2))
    live_environment, live_sca = data["live_contact"].sum(axis=0)
    catalogue = Counter({f"loose-rank-{rank}": len(contacts)})
    if held:
        catalogue.update(data["payload_type"].tolist())
    return population, {"attempts": count, "visits": len(contacts), "environment": int(environment.sum()),
                        "sca": int(data["self_collision"].sum()), "roles": role_counts,
                        "any_contact": int((environment | data["self_collision"]).sum()),
                        "live_environment": int(live_environment), "live_sca": int(live_sca),
                        "flange_peak_mps": visits.flange_peak,
                        "band": dict(visits.band), "admission": dict(visits.admission), "catalogue": dict(catalogue)}


@app.local_entrypoint()
@track_b_job
def calibrate(run: str, output: str, held_part: bool = False, shards: int = 12):
    """Freeze per-role cuts using only small prefixes of existing label sets."""
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    rows = [(run, pop, index, None, pack, SERVOJ_BRAKE_POLICY) for pop in POPULATIONS for index in range(shards)]
    role, contact_role, sca, counts, calibration_seeds = None, None, -np.inf, Counter(), set()
    for population, count, item in score_shard.starmap(rows, order_outputs=False):
        if item["held"] != held_part or item["copies"] != (2 if held_part else 1):
            raise ValueError("calibration data do not match the payload and repeat-object configuration")
        role = np.asarray(item["role"]) if role is None else np.maximum(role, item["role"])
        contact_role = (np.asarray(item["contact_role"]) if contact_role is None
                        else np.maximum(contact_role, item["contact_role"]))
        sca = max(sca, item["sca"])
        counts[population] += count
        calibration_seeds.add(item["seed"])
    if held_part:
        # A role without an observed contact uses the pooled contact cut.
        # The frozen holdout still measures that role individually.
        pooled_contact_cut = contact_role.max()
        if not np.isfinite(pooled_contact_cut):
            raise ValueError("held calibration requires at least one contact")
        role = np.where(np.isfinite(contact_role), contact_role, pooled_contact_cut)
    hashes = _weight_hashes()
    Path(output).write_text(json.dumps({"cuts": {"role": role.tolist(), "sca": sca}, "pack": pack,
                                       "model_sha256": hashes, "calibration": dict(counts), "held_part": held_part,
                                       "calibration_seeds": sorted(calibration_seeds)}, indent=2))


def _weight_hashes():
    hashes = {}
    for kind in ("env", "sca"):
        with Path(os.environ[f"TRACK_B_{kind.upper()}_MODEL"]).open("rb") as weight:
            hashes[kind] = file_digest(weight, "sha256").hexdigest()
    return hashes


def _upper(misses, n, alpha=.05):
    """Upper confidence bound for independent episodes with possibly unequal risks."""
    from scipy.optimize import brentq
    from scipy.special import rel_entr

    if n == 0:
        return None
    if misses == n:
        return 1.
    if misses == 0:
        return float(-np.expm1(np.log(alpha) / n))
    rate = misses / n
    return float(brentq(lambda p: rel_entr(rate, p) + rel_entr(1 - rate, 1 - p) + np.log(alpha) / n, rate, 1.))


@app.local_entrypoint()
@track_b_job
def run(calibration: str, output: str, seed: int, held_part: bool = False, attempts: int = 3000,
        shard_size: int = 64, boundary: bool = False):
    calibration = json.loads(Path(calibration).read_text())
    if calibration["model_sha256"] != _weight_hashes() or calibration["held_part"] != held_part:
        raise ValueError("closed-loop run requires the frozen calibrated weights")
    if calibration["pack"] != (PACK / "PUBLISHED_FROM").read_text().strip():
        raise ValueError("closed-loop run requires the calibrated cell revision")
    forbidden = set(calibration["calibration_seeds"])
    for kind in ("ENV", "SCA"):
        weight = torch.load(os.environ[f"TRACK_B_{kind}_MODEL"], weights_only=True, map_location="cpu")
        forbidden.update(weight["fit_seeds"])
    visit_seeds = {seed + i for i in range(len(POPULATIONS))}
    if visit_seeds & forbidden:
        raise ValueError("closed-loop run reuses calibration or training seeds")
    if not 0 < attempts <= 30_000 or not 0 < shard_size <= attempts:
        raise ValueError("set a bounded development sample size")
    stats = {pop: dict(counts=Counter(), roles=Counter(), band=Counter(), admission=Counter(), catalogue=Counter(),
                       flange_peak_mps=0.) for pop in POPULATIONS}
    work = [(pop, index, min(shard_size, attempts - offset), seed, calibration["cuts"], held_part, boundary)
            for index, offset in enumerate(range(0, attempts, shard_size)) for pop in POPULATIONS]
    for done, (pop, shard) in enumerate(episode_shard.starmap(work, order_outputs=False), 1):
        table = stats[pop]
        for key in ("roles", "band", "admission", "catalogue"):
            table[key].update(shard.pop(key))
        table["flange_peak_mps"] = max(table["flange_peak_mps"], shard.pop("flange_peak_mps"))
        table["counts"].update(shard)
        if done % CONTAINER_LIMIT == 0:
            print(f"{done}/{len(work)} episode shards", flush=True)
    simultaneous = []
    for table in stats.values():
        n = table["counts"]["visits"]
        table["upper_95"] = {role: _upper(misses, n) for role, misses in table["roles"].items()}
        table["upper_95"].update({key: _upper(table["counts"][key], n)
                                  for key in ("environment", "sca", "any_contact")})
        table["band_upper_95"] = {key: _upper(table["band"][f"{key}_contacts"], table["band"][key])
                                  for key in ("env", "sca", "joint_band")}
        # The maximum of the pointwise upper bounds covers the largest true
        # population risk at 95%. Within each population every role collision
        # is a subset of the observed union event.
        simultaneous.append(table["upper_95"]["any_contact"])
    Path(output).write_text(json.dumps({"seed": seed, "held_part": held_part, "boundary": boundary, "populations": stats,
                                       "pack": calibration["pack"], "model_sha256": calibration["model_sha256"],
                                       "common_simultaneous_upper_95": max(simultaneous)
                                       if None not in simultaneous else None}, indent=2))
