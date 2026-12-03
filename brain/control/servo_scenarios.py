"""Scenario-calibrated servo tracking and torque margins.

The certificate data are statistical, not a worst-case proof: closed-loop
MuJoCo servo scenarios sample the certified parameter box, and the calibrated
margin is an order-statistic envelope of those samples.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np

from brain.control.braking import brake
from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX
from brain.control.servo_uncertainty import ServoUncertaintySet
from brain.control.ur_servo import UR_SERVO_DT

MARGIN_PATH = Path(__file__).with_name("models") / "servo_scenario_margins.npz"
SPEED_EDGES = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
ACCEL_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0])
PROFILE_TICKS = 750
DECAY_TICKS = 128
TAIL_TICKS = 192
TAIL_LEVELS = np.array([0.1, 0.4, 0.8, 1.6, 2.1])
TAIL_SETTLE_TICKS = 150
EXCESS_RATE_EDGES = np.array([0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 2.2])
ERROR_VELOCITY_TIME = 0.1
MAX_PAYLOAD_MASS = 0.065


def required_order_statistic_samples(epsilon=1e-3, beta=0.05) -> int:
    """N for the maximum of N iid samples as a distribution-free 1-eps quantile."""
    if not 0 < epsilon < 1 or not 0 < beta < 1:
        raise ValueError("epsilon and beta must lie in (0, 1)")
    return int(np.ceil(np.log(beta) / np.log1p(-epsilon)))


@dataclass(frozen=True)
class ScenarioMargins:
    sample_count: int
    epsilon: float
    beta: float
    position_base: np.ndarray
    position_speed: np.ndarray
    position_accel: np.ndarray
    velocity_base: np.ndarray
    velocity_speed: np.ndarray
    velocity_accel: np.ndarray
    torque_base: np.ndarray
    torque_speed: np.ndarray
    torque_accel: np.ndarray
    position_table: np.ndarray
    velocity_table: np.ndarray
    torque_table: np.ndarray
    growth_table: np.ndarray
    tail_excess: np.ndarray
    rate_excess: np.ndarray
    position_decay: np.ndarray
    velocity_decay: np.ndarray
    delay_ticks: int
    stiffness_low: np.ndarray
    stiffness_high: np.ndarray
    damping_low: np.ndarray
    damping_high: np.ndarray

    def covers(self, uncertainty: ServoUncertaintySet) -> bool:
        return bool(
            np.all(self.stiffness_low <= uncertainty.stiffness_low)
            and np.all(self.stiffness_high >= uncertainty.stiffness_high)
            and np.all(self.damping_low <= uncertainty.damping_low)
            and np.all(self.damping_high >= uncertainty.damping_high)
            and self.delay_ticks >= uncertainty.delay_ticks
        )

    @staticmethod
    def _lookup(base, speed_coeff, accel_coeff, speed, accel):
        return base + speed_coeff * np.asarray(speed) + accel_coeff * np.asarray(accel)

    @staticmethod
    def _table_lookup(table, speed, accel):
        speed, accel = np.broadcast_arrays(np.asarray(speed, dtype=float), np.asarray(accel, dtype=float))
        si = np.clip(np.searchsorted(SPEED_EDGES, speed, side="right") - 1, 0, len(SPEED_EDGES) - 1)
        ai = np.clip(np.searchsorted(ACCEL_EDGES, accel, side="right") - 1, 0, len(ACCEL_EDGES) - 1)
        if speed.shape and speed.shape[-1] == 6:
            joints = np.arange(6)
            return table[si, ai, joints]
        return table[si, ai]

    def position(self, speed, accel):
        return self._table_lookup(self.position_table, speed, accel)

    def velocity(self, speed, accel):
        return self._table_lookup(self.velocity_table, speed, accel)

    def torque(self, speed, accel):
        return self._lookup(self.torque_base, self.torque_speed, self.torque_accel, speed, accel)

    def growth(self, speed, accel):
        return self._table_lookup(self.growth_table, speed, accel)

    def rate_excess_at(self, rate) -> np.ndarray:
        """Excess error envelope per joint at instantaneous braking rate(s)."""
        rate = np.asarray(rate, dtype=float)
        bi = np.clip(np.searchsorted(EXCESS_RATE_EDGES, np.abs(rate), side="right") - 1, 0, len(EXCESS_RATE_EDGES) - 1)
        return self.rate_excess[bi]

    def tail_excess_profile(self, initial_speed: float) -> np.ndarray:
        """Along-tail excess error envelope (TAIL_TICKS, 6) for braking whose
        maximum initial joint rate is initial_speed. Levels are ceiling-binned:
        a faster braking tail always uses the next higher measured level."""
        index = int(np.searchsorted(TAIL_LEVELS, float(initial_speed), side="left"))
        index = min(index, len(TAIL_LEVELS) - 1)
        return self.tail_excess[index]

    def save(self, path=MARGIN_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path=MARGIN_PATH) -> "ScenarioMargins":
        data = np.load(path)
        fields = {name: data[name] for name in data.files}
        if "rate_excess" not in fields:
            fields["rate_excess"] = np.zeros((len(EXCESS_RATE_EDGES), 6))
        return cls(**fields)

    def validate(self, minimum_samples=None) -> None:
        need = required_order_statistic_samples(self.epsilon, self.beta) if minimum_samples is None else int(minimum_samples)
        if self.sample_count < need:
            raise ValueError(f"scenario margin sample count {self.sample_count} below required {need}")
        for name in (
            "position_base", "position_speed", "position_accel",
            "velocity_base", "velocity_speed", "velocity_accel",
            "torque_base", "torque_speed", "torque_accel",
        ):
            value = np.asarray(getattr(self, name))
            if value.shape != (6,) or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError(f"scenario margin {name} requires six finite nonnegative coefficients")
        table_shape = (len(SPEED_EDGES), len(ACCEL_EDGES), 6)
        for name in ("position_table", "velocity_table", "torque_table", "growth_table"):
            value = np.asarray(getattr(self, name))
            if value.shape != table_shape or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError(f"scenario margin {name} requires a nonnegative {table_shape} table")
        tail = np.asarray(self.tail_excess)
        tail_shape = (len(TAIL_LEVELS), TAIL_TICKS, 6)
        if tail.shape != tail_shape or not np.isfinite(tail).all() or np.any(tail < 0):
            raise ValueError(f"scenario margin tail_excess requires a nonnegative {tail_shape} table")
        rex = np.asarray(self.rate_excess)
        rex_shape = (len(EXCESS_RATE_EDGES), 6)
        if rex.shape != rex_shape or not np.isfinite(rex).all() or np.any(rex < 0):
            raise ValueError(f"scenario margin rate_excess requires a nonnegative {rex_shape} table")
        for name in ("position_decay", "velocity_decay"):
            value = np.asarray(getattr(self, name))
            if value.shape != (DECAY_TICKS, 6) or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError(f"scenario margin {name} requires a nonnegative {(DECAY_TICKS, 6)} table")


def _target_profile(rng, ticks=PROFILE_TICKS):
    """Bounded trapezoidal command profiles with rest, braking and reversal.

    The controller's braking family is piecewise-constant acceleration in each
    joint. Random sinusoids are not representative: they create speed-dependent
    memory that an instantaneous speed/acceleration lookup cannot attribute.
    """
    from brain.control.dq_kinematics import UR12E_Q_DDOT_MAX, UR12E_Q_DOT_MAX
    from rc_engine.embodiment import HOME_Q

    home = np.asarray(HOME_Q, dtype=float)
    velocity = np.zeros((ticks, 6))
    acceleration = np.zeros_like(velocity)
    active_count = int(rng.integers(2, 5))
    active_joints = set(rng.choice(6, size=active_count, replace=False).tolist())
    for joint in range(6):
        tick = 0
        direction = -1.0 if rng.uniform() < 0.5 else 1.0
        if joint not in active_joints:
            continue
        while tick < ticks - 80:
            peak = float(np.exp(rng.uniform(np.log(0.025), np.log(0.25 * UR12E_Q_DOT_MAX[joint]))))
            accel = float(rng.uniform(0.10, 0.50) * UR12E_Q_DDOT_MAX[joint])
            ramp = max(1, int(np.ceil(peak / (accel * UR_SERVO_DT))))
            coast = int(rng.integers(5, 60))
            length = 2 * ramp + coast
            if tick + length + 40 >= ticks:
                break
            actual_accel = peak / (ramp * UR_SERVO_DT)
            first = slice(tick, tick + ramp)
            acceleration[first, joint] = direction * actual_accel
            velocity[first, joint] = direction * actual_accel * (np.arange(1, ramp + 1) * UR_SERVO_DT)
            coast_slice = slice(tick + ramp, tick + ramp + coast)
            velocity[coast_slice, joint] = direction * peak
            down = slice(tick + ramp + coast, tick + length)
            acceleration[down, joint] = -direction * actual_accel
            velocity[down, joint] = direction * np.maximum(
                0.0, peak - actual_accel * (np.arange(1, ramp + 1) * UR_SERVO_DT)
            )
            tick += length
            # Sometimes the next triangle begins immediately, producing a true
            # reversal through zero speed; sometimes the axis rests first.
            tick += int(rng.integers(0, 35))
            direction = -direction
    target = np.repeat(home[None, :], ticks, axis=0)
    target[1:] += np.cumsum(velocity[1:], axis=0) * UR_SERVO_DT
    rates = velocity.copy()
    rates[0] = 0.0
    acceleration[0] = 0.0
    return target, rates, acceleration


def _bin_index(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 1)


_WORKER_CELL = None


def _scenario_worker_init():
    """Compile the scenario cell once per pool worker."""
    global _WORKER_CELL
    import mujoco

    from brain.control.engine_limits import engine_limits
    engine_limits()
    from rc_engine.embodiment import HOME_Q, robot_spec
    from brain.control.ur_servo import ServoJ

    spec = robot_spec()
    spec.body("base_link").pos = [0.0, 0.0, 0.187]
    model = spec.compile()
    servo = ServoJ.cell_model()
    joints = np.array([model.joint(name).id for name in (
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    )])
    qadr = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    transmissions = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    actuators = np.array([
        np.flatnonzero(transmissions & (model.actuator_trnid[:, 0] == joint)).item() for joint in joints
    ])
    servo.configure_actuators(model, actuators)
    mount = model.body("gripper/base_mount").id
    _WORKER_CELL = {
        "mujoco": mujoco,
        "model": model,
        "joints": joints,
        "qadr": qadr,
        "dofs": dofs,
        "actuators": actuators,
        "mount": mount,
        "base_gain": model.actuator_gainprm[actuators].copy(),
        "base_bias": model.actuator_biasprm[actuators].copy(),
        "base_mass": float(model.body_mass[mount]),
        "base_inertia": model.body_inertia[mount].copy(),
        "home": HOME_Q,
    }


def _simulate_one(args):
    stiffness_ratio, damping_ratio, delay, payload_ratio, profile_seed = args
    if _WORKER_CELL is None:
        _scenario_worker_init()
    cell = _WORKER_CELL
    mujoco = cell["mujoco"]
    model = cell["model"]
    data = mujoco.MjData(model)
    joints = cell["joints"]
    qadr = cell["qadr"]
    dofs = cell["dofs"]
    actuators = cell["actuators"]
    stiffness_scale = np.asarray(stiffness_ratio)
    damping_scale = np.asarray(damping_ratio)
    model.actuator_gainprm[actuators] = cell["base_gain"]
    model.actuator_biasprm[actuators] = cell["base_bias"]
    model.actuator_gainprm[actuators, 0] *= stiffness_scale
    model.actuator_biasprm[actuators, 1] *= stiffness_scale
    model.actuator_biasprm[actuators, 2] *= damping_scale
    mount = cell["mount"]
    extra = payload_ratio * MAX_PAYLOAD_MASS
    model.body_mass[mount] = cell["base_mass"] + extra
    model.body_inertia[mount] = cell["base_inertia"] + extra * 1e-4

    HOME_Q = cell["home"]
    data.qpos[qadr] = HOME_Q
    data.ctrl[actuators] = HOME_Q
    for _ in range(100):
        mujoco.mj_step(model, data)

    rng = np.random.default_rng(profile_seed)
    targets, rates, command_accelerations = _target_profile(rng)
    target = np.asarray(HOME_Q, dtype=float).copy()
    queue = [target.copy() for _ in range(delay)]
    ns, na = len(SPEED_EDGES), len(ACCEL_EDGES)
    pos = np.zeros((ns, na, 6))
    vel = np.zeros_like(pos)
    torque = np.zeros_like(pos)
    growth = np.zeros_like(pos)
    counts = np.zeros((ns, na), dtype=np.int32)
    previous_error = np.abs(np.asarray(HOME_Q, dtype=float) - data.qpos[qadr])
    for target, rate, command_accel in zip(targets, rates, command_accelerations, strict=True):
        queue.append(target.copy())
        applied = queue.pop(0) if delay else target.copy()
        data.ctrl[actuators] = applied
        mujoco.mj_step(model, data)
        q = data.qpos[qadr]
        qdot = data.qvel[dofs]
        tau = np.abs(data.actuator_force[actuators])
        accel = np.abs(command_accel)
        speed = np.abs(rate)
        error = np.abs(applied - q)
        velocity_error = np.abs(qdot - rate)
        for joint in range(6):
            si = _bin_index(speed[joint], SPEED_EDGES)
            ai = _bin_index(accel[joint], ACCEL_EDGES)
            pos[si, ai, joint] = max(pos[si, ai, joint], error[joint])
            vel[si, ai, joint] = max(vel[si, ai, joint], velocity_error[joint])
            torque[si, ai, joint] = max(torque[si, ai, joint], tau[joint])
            growth[si, ai, joint] = max(growth[si, ai, joint], error[joint] - previous_error[joint], 0.0)
            counts[si, ai] += 1
        previous_error = error.copy()

    # Dedicated homogeneous probes. Fixed finite perturbations avoid division
    # noise and include coupling/parameter effects; statistical linearity is
    # conservative for the small measured errors admitted by the controller.
    position_decay = np.zeros((DECAY_TICKS, 6))
    velocity_decay = np.zeros_like(position_decay)
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    for mode in ("position", "velocity"):
        probe = mujoco.MjData(model)
        probe.qpos[qadr] = HOME_Q
        probe.ctrl[actuators] = HOME_Q
        amplitude = 0.02 if mode == "position" else 0.2
        if mode == "position":
            probe.qpos[qadr] += signs * amplitude
        else:
            probe.qvel[dofs] += signs * amplitude
        output = position_decay if mode == "position" else velocity_decay
        for tick in range(DECAY_TICKS):
            probe.ctrl[actuators] = HOME_Q
            mujoco.mj_step(model, probe)
            output[tick] = np.abs(HOME_Q - probe.qpos[qadr]) / amplitude

    # Direct along-braking-tail error envelopes. Every level excites all joints
    # simultaneously with mixed signs, so the measured excess includes the
    # cross-joint coupling that per-tick increment compounding overestimates.
    # The excess is the part not explained by homogeneous decay of the initial
    # tracking error: what remains is genuinely new error created along braking.
    slew = UR_SERVO_DT * UR12E_Q_DDOT_MAX
    tail_excess = np.zeros((len(TAIL_LEVELS), TAIL_TICKS, 6))
    rate_excess = np.zeros((len(EXCESS_RATE_EDGES), 6))
    braking_rates_seen = {}
    for level_index, level in enumerate(TAIL_LEVELS):
        tail = mujoco.MjData(model)
        tail.qpos[qadr] = HOME_Q
        tail.ctrl[actuators] = HOME_Q
        for _ in range(100):
            mujoco.mj_step(model, tail)
        signs = np.where(rng.random(6) < 0.5, -1.0, 1.0)
        rate = signs * level
        # References stay inside the joint range exactly as the controller's
        # own clamped commands do; unclamped braking references would drive the
        # arm into its physical end stops and measure limit-contact forces as
        # tracking error.
        range_lo = np.array([model.joint(jnt).range[0] for jnt in joints]) + 0.02
        range_hi = np.array([model.joint(jnt).range[1] for jnt in joints]) - 0.02
        target = np.asarray(HOME_Q, dtype=float).copy()
        queue = [target.copy() for _ in range(delay)]
        for _ in range(TAIL_SETTLE_TICKS):
            target = np.clip(target + UR_SERVO_DT * rate, range_lo, range_hi)
            queue.append(target.copy())
            applied = queue.pop(0) if delay else target.copy()
            tail.ctrl[actuators] = applied
            mujoco.mj_step(model, tail)
        braking_rate = rate.copy()
        errors = np.zeros((TAIL_TICKS, 6))
        rates_seen = np.zeros((TAIL_TICKS, 6))
        verr0 = np.zeros(6)
        for tick in range(TAIL_TICKS):
            braking_rate = brake(braking_rate, slew)
            rates_seen[tick] = braking_rate
            target = np.clip(target + UR_SERVO_DT * braking_rate, range_lo, range_hi)
            queue.append(target.copy())
            applied = queue.pop(0) if delay else target.copy()
            tail.ctrl[actuators] = applied
            mujoco.mj_step(model, tail)
            errors[tick] = np.abs(applied - tail.qpos[qadr])
            if tick == 0:
                verr0 = np.abs(tail.qvel[dofs] - braking_rate)
        braking_rates_seen[level_index] = rates_seen
        err0 = errors[0]
        decay_index = np.minimum(np.arange(TAIL_TICKS), DECAY_TICKS - 1)
        decayed = (
            position_decay[decay_index] * err0[None, :]
            + velocity_decay[decay_index] * verr0[None, :]
        )
        excess = np.maximum(errors - decayed, 0.0)
        # The first tick carries no excess by construction.
        excess[0] = 0.0
        tail_excess[level_index] = excess
        # Rate-conditioned view: the error a braking tail carries through a
        # state depends on the state's own braking rate far more than on the
        # tail's entry speed. Binning by instantaneous rate lets slow rest
        # admissions use slow evidence while fast braking keeps its honest
        # saturation-era magnitudes. Row rates in the certificate are exactly
        # instantaneous braking rates, so this is the indexing the runtime
        # needs; the per-level table stays as offline evidence.
        for tick in range(TAIL_TICKS):
            for joint in range(6):
                rate_mag = abs(braking_rates_seen[level_index][tick][joint])
                bi = _bin_index(rate_mag, EXCESS_RATE_EDGES)
                rate_excess[bi, joint] = max(rate_excess[bi, joint], excess[tick, joint])
    return pos, vel, torque, counts, growth, position_decay, velocity_decay, tail_excess, rate_excess


def _parameter_draws(uncertainty, uniform_count, seed, include_vertices=True):
    rng = np.random.default_rng(seed)
    draws = []
    for index in range(uniform_count):
        k = rng.uniform(uncertainty.stiffness_low, uncertainty.stiffness_high)
        d = rng.uniform(uncertainty.damping_low, uncertainty.damping_high)
        delay = int(rng.integers(0, uncertainty.delay_ticks + 1))
        payload = float(rng.uniform())
        draws.append((k, d, delay, payload, seed + 1009 * index))
    if include_vertices:
        # The continuous box vertices plus both delay/payload endpoints. This is
        # expensive offline evidence, but it is never a runtime cost.
        for bits in itertools.product((0, 1), repeat=12):
            k = np.where(bits[:6], uncertainty.stiffness_high, uncertainty.stiffness_low)
            d = np.where(bits[6:], uncertainty.damping_high, uncertainty.damping_low)
            for delay in (0, uncertainty.delay_ticks):
                for payload in (0.0, 1.0):
                    draws.append((k.copy(), d.copy(), int(delay), payload, seed + 500_000 + len(draws)))
    return draws


def _fit_envelope(bin_values, counts):
    """Fit the tightest positive affine envelope covering scenario-maximum bins."""
    from scipy.optimize import linprog

    values = np.where((counts > 0)[..., None], bin_values, 0.0)
    speed_upper = np.r_[SPEED_EDGES[1:], 4.0][:, None]
    accel_upper = np.r_[ACCEL_EDGES[1:], 20.0][None, :]
    active = counts > 0
    speed_rows = np.broadcast_to(speed_upper[..., None], values.shape)
    accel_rows = np.broadcast_to(accel_upper[..., None], values.shape)
    out_base = np.zeros(6)
    out_speed = np.zeros(6)
    out_accel = np.zeros(6)
    for joint in range(6):
        rows = active.reshape(-1)
        b = values[..., joint].reshape(-1)[rows]
        if len(b) == 0 or float(b.max()) == 0.0:
            continue
        a_s = speed_rows[..., joint].reshape(-1)[rows]
        a_a = accel_rows[..., joint].reshape(-1)[rows]
        # Variables are [base, speed coefficient, acceleration coefficient].
        # The objective prices the coefficients at representative command levels;
        # feasibility is the certificate condition, not least-squares fit quality.
        A = -np.column_stack((np.ones_like(a_s), a_s, a_a))
        result = linprog(
            np.array([1.0, 0.5, 2.0]), A_ub=A, b_ub=-b,
            bounds=[(0.0, None), (0.0, None), (0.0, None)], method="highs",
        )
        if not result.success:
            raise RuntimeError(f"scenario affine envelope LP failed for joint {joint}: {result.message}")
        out_base[joint], out_speed[joint], out_accel[joint] = result.x
    return out_base, out_speed, out_accel


def calibrate_scenario_margins(
    uncertainty=None,
    *,
    epsilon=1e-3,
    beta=0.05,
    uniform_samples=None,
    seed=20261202,
    workers=4,
    include_vertices=True,
    output=MARGIN_PATH,
) -> ScenarioMargins:
    """Run the MuJoCo scenario library and write its small affine envelope."""
    uncertainty = ServoUncertaintySet.wide_assumption() if uncertainty is None else uncertainty
    need = required_order_statistic_samples(epsilon, beta)
    uniform_samples = need if uniform_samples is None else int(uniform_samples)
    if uniform_samples < 1:
        raise ValueError("scenario calibration requires at least one uniform sample")
    workers = max(1, min(4, int(workers), cpu_count()))
    draws = _parameter_draws(uncertainty, uniform_samples, seed, include_vertices)
    ns, na = len(SPEED_EDGES), len(ACCEL_EDGES)
    pos = np.zeros((ns, na, 6))
    vel = np.zeros_like(pos)
    torque = np.zeros_like(pos)
    growth = np.zeros_like(pos)
    position_decay = np.zeros((DECAY_TICKS, 6))
    velocity_decay = np.zeros_like(position_decay)
    tail_excess = np.zeros((len(TAIL_LEVELS), TAIL_TICKS, 6))
    rate_excess = np.zeros((len(EXCESS_RATE_EDGES), 6))
    counts = np.zeros((ns, na), dtype=np.int64)
    with Pool(workers, initializer=_scenario_worker_init) as pool:
        for p, v, t, c, g, dp, dv, tx, rx in pool.imap_unordered(_simulate_one, draws, chunksize=8):
            pos = np.maximum(pos, p)
            vel = np.maximum(vel, v)
            torque = np.maximum(torque, t)
            growth = np.maximum(growth, g)
            position_decay = np.maximum(position_decay, dp)
            velocity_decay = np.maximum(velocity_decay, dv)
            tail_excess = np.maximum(tail_excess, tx)
            rate_excess = np.maximum(rate_excess, rx)
            counts += c
    pb, ps, pa = _fit_envelope(pos, counts)
    vb, vs, va = _fit_envelope(vel, counts)
    tb, ts, ta = _fit_envelope(torque, counts)
    # The affine torque fit has no physical reason to vanish at rest: gravity
    # and payload wrench are configuration-dependent static torques. Use the
    # low-speed/low-acceleration scenario evidence as a floor for the intercept.
    tb = np.maximum(tb, torque[:2, :2].max(axis=(0, 1)))

    def filled(table):
        # Empty bins inherit the largest lower-speed/lower-acceleration evidence.
        # This monotone fill avoids treating missing evidence as zero error.
        return np.maximum.accumulate(np.maximum.accumulate(table, axis=0), axis=1)

    margins = ScenarioMargins(
        sample_count=int(uniform_samples), epsilon=float(epsilon), beta=float(beta),
        position_base=pb, position_speed=ps, position_accel=pa,
        velocity_base=vb, velocity_speed=vs, velocity_accel=va,
        torque_base=tb, torque_speed=ts, torque_accel=ta,
        position_table=filled(pos), velocity_table=filled(vel), torque_table=filled(torque),
        growth_table=filled(growth), tail_excess=tail_excess,
        rate_excess=np.maximum.accumulate(rate_excess, axis=0), position_decay=position_decay,
        velocity_decay=velocity_decay,
        delay_ticks=uncertainty.delay_ticks,
        stiffness_low=uncertainty.stiffness_low.copy(), stiffness_high=uncertainty.stiffness_high.copy(),
        damping_low=uncertainty.damping_low.copy(), damping_high=uncertainty.damping_high.copy(),
    )
    margins.validate(minimum_samples=1)
    if output is not None:
        margins.save(output)
    return margins


def load_or_calibrate(uncertainty, *, background=False):
    """Load a compatible margin artifact; recalibrate only when none exists."""
    try:
        margins = ScenarioMargins.load()
        margins.validate()
        if margins.covers(uncertainty):
            return margins
    except (FileNotFoundError, ValueError, KeyError):
        pass
    # First-use generation is deliberately synchronous: without the statistical
    # margin there is no certificate at all. Later Θ shrinks use a background
    # recalibration owner in the controller and keep the wider artifact active.
    return calibrate_scenario_margins(uncertainty, workers=min(4, cpu_count()))
