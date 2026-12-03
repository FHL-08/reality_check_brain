"""Slow bounded-error set-membership identification of servo ratios."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from brain.control.servo_uncertainty import ServoUncertaintySet
from brain.control.ur_servo import UR_SERVO_DT


def _identification_ready():
    # The forked worker inherits the control thread's core pinning. LP work
    # must not compete for the isolated control cores, so widen its affinity.
    try:
        import os
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)))
    except (AttributeError, OSError):
        pass
    return True


# Attributes the worker LP actually reads. Everything else on the owner —
# above all the unboundedly growing _seen_ticks set and the executor handles —
# must never cross the serialization boundary: pickling cost grows with tick
# count and the GIL stalls the control thread at completion cadence.
_SLIM_ATTRS = (
    "nominal_stiffness", "nominal_damping", "prior", "torque_noise",
    "friction_torque", "model_error_torque", "encoder_position_error",
    "encoder_velocity_error", "reference_error", "drift_ratio_per_s",
    "jump_ratio", "torque_limit", "max_strips_per_joint",
)


def _slim_identification(owner):
    slim = object.__new__(ServoIdentification)
    slim.strips = [dict(joint) for joint in owner.strips]
    slim.current = owner.current
    slim.current_time = owner.current_time
    slim.inconsistencies = 0
    slim.jump_count = owner.jump_count
    slim.updates = 0
    for name in _SLIM_ATTRS:
        setattr(slim, name, getattr(owner, name))
    return slim


def _identification_update_worker(clone, now):
    return clone.update_and_result(now)


def _identification_dispatch(owner, now, jump_count):
    if owner.jump_count != jump_count:
        return False, owner.current
    slim = _slim_identification(owner)
    return owner._update_worker.submit(_identification_update_worker, slim, now).result()


@dataclass
class ServoIdentification:
    """Intersect bounded-error measurement strips for each joint.

    Regression model: tau = K (r - q) - D qdot + error. Every strip uses the
    synchronised pre-step actuator state. The error width is explicit and
    includes torque readout, friction/model error, encoder quantisation and
    regressor error. This is set-membership, not repeated least-squares
    confidence intersection. Widths are therefore pessimistic under correlated
    bounded error by design.
    """

    nominal_stiffness: np.ndarray
    nominal_damping: np.ndarray
    prior: ServoUncertaintySet = field(default_factory=ServoUncertaintySet.wide_assumption)
    torque_noise: float = 0.05
    friction_torque: float = 0.0
    model_error_torque: float = 0.0
    encoder_position_error: float = 1e-5
    encoder_velocity_error: float = 1e-4
    reference_error: float = 0.0
    drift_ratio_per_s: float = 0.001
    jump_ratio: float = 0.01
    min_new_samples: int = 500
    torque_limit: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.nominal_stiffness = np.asarray(self.nominal_stiffness, dtype=float).copy()
        self.nominal_damping = np.asarray(self.nominal_damping, dtype=float).copy()
        if self.nominal_stiffness.shape != (6,) or self.nominal_damping.shape != (6,):
            raise ValueError("servo identification requires six joints")
        widths = (
            self.torque_noise, self.friction_torque, self.model_error_torque,
            self.encoder_position_error, self.encoder_velocity_error,
            self.reference_error, self.drift_ratio_per_s, self.jump_ratio,
        )
        if any(not np.isfinite(value) or value < 0 for value in widths):
            raise ValueError("identification error widths must be finite and nonnegative")
        if self.torque_noise <= 0:
            raise ValueError("torque noise width must be positive")
        if self.torque_limit is None:
            self.torque_limit = np.full(6, np.inf)
        else:
            self.torque_limit = np.asarray(self.torque_limit, dtype=float).copy()
            if self.torque_limit.shape != (6,) or np.any(self.torque_limit <= 0):
                raise ValueError("torque limits require six positive coefficients")
        self.current = self.prior
        self.strips = [{} for _ in range(6)]
        self.samples = 0
        self.pending = 0
        self.updates = 0
        self.inconsistencies = 0
        self.jump_count = 0
        self.last_residual_max = 0.0
        self._seen_ticks = set()
        self._synthetic_tick = 0
        self.evidence_time = 0.0
        self.current_time = 0.0
        self.max_strips_per_joint = 32
        self._dispatch_worker = ThreadPoolExecutor(max_workers=1)
        self._update_worker = ProcessPoolExecutor(max_workers=1, mp_context=get_context("fork"))
        # Start the worker outside the control loop; first use must not be a tick spike.
        self._update_worker.submit(_identification_ready).result()
        self._update_future = None
        self._update_jump_count = 0

    def _strip_width(self, joint: int) -> float:
        stiffness = self.prior.stiffness_high[joint] * self.nominal_stiffness[joint]
        damping = self.prior.damping_high[joint] * self.nominal_damping[joint]
        return (
            self.torque_noise + self.friction_torque + self.model_error_torque
            + stiffness * (self.encoder_position_error + self.reference_error)
            + damping * self.encoder_velocity_error
        )

    def observe(self, q, velocity, reference, torque, *, timestamp=None) -> bool:
        """Add one deduplicated actuator strip; return whether it was new."""
        q = np.asarray(q, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        reference = np.asarray(reference, dtype=float)
        torque = np.asarray(torque, dtype=float)
        if timestamp is None:
            tick = self._synthetic_tick
            time_s = tick * UR_SERVO_DT
            self._synthetic_tick += 1
        else:
            time_s = float(timestamp)
            tick = round(time_s / UR_SERVO_DT)
        last = getattr(self, "_last_timestamp", None)
        if last is not None and time_s < last - UR_SERVO_DT:
            # A backward clock jump is a new power-on segment (episode power
            # cycle). Tick identities restart with the clock.
            self._seen_ticks.clear()
        self._last_timestamp = time_s
        if tick in self._seen_ticks:
            return False
        self._seen_ticks.add(tick)
        x = np.column_stack((reference - q, -velocity))
        unsaturated = np.abs(torque) < 0.999 * self.torque_limit
        inconsistent = self._check_consistency(x, torque, unsaturated, time_s)
        if inconsistent:
            # A bounded jump may have occurred. Stale strips are evidence
            # about an old plant, so discard them instead of intersecting
            # them back into the new set.
            self.jump_count += 1
            self.strips = [{} for _ in range(6)]
            self.current = ServoUncertaintySet(
                self.prior.stiffness_low, self.prior.stiffness_high,
                self.prior.damping_low, self.prior.damping_high,
                self.prior.delay_ticks, min(0.999, self.prior.inflation + 0.5),
                self.drift_ratio_per_s, self.jump_ratio,
            )
            self.pending = 0
            self.current_time = time_s
        for joint in range(6):
            if unsaturated[joint]:
                width = self._strip_width(joint)
                # Set-membership shrinkage needs regressor-direction diversity.
                # Recency-only retention collapses to near-duplicate strips in
                # smooth tracking, leaving the LP unconstrained. Quantize the
                # regressor direction and keep one strip per bin; dropping all
                # other evidence only widens Θ, so this stays sound.
                x1, x2 = float(x[joint, 0]), float(x[joint, 1])
                angle = np.arctan2(x2, x1)
                magnitude = np.hypot(x1, x2)
                direction_bin = int((angle + np.pi) / (2 * np.pi) * 24) % 24
                scale_bin = int(np.clip(np.floor(np.log10(max(magnitude, 1e-12)) + 6), 0, 11))
                key = direction_bin * 12 + scale_bin
                if key not in self.strips[joint] or self.strips[joint][key][-1] < time_s:
                    self.strips[joint][key] = (x1, x2, float(torque[joint]), width, time_s)
        self.samples += 1
        self.pending += 1
        self.evidence_time = max(self.evidence_time, time_s)
        if self.pending >= self.min_new_samples:
            self._schedule_update(time_s)
        self._poll_update()
        return True

    def _schedule_update(self, now: float) -> None:
        if self._update_future is not None:
            return
        self.pending = 0
        self._update_jump_count = self.jump_count
        self._update_future = self._dispatch_worker.submit(
            _identification_dispatch, self, now, self._update_jump_count
        )

    def update_and_result(self, now=None):
        changed = self.update(now)
        return changed, self.current

    def _poll_update(self) -> None:
        if self._update_future is None or not self._update_future.done():
            return
        future = self._update_future
        self._update_future = None
        try:
            changed, candidate = future.result()
        except Exception:
            return
        # Stale pre-jump evidence must never constrain the post-jump plant.
        if not changed or self.jump_count != self._update_jump_count:
            return
        try:
            intersected = ServoUncertaintySet(
                np.maximum(self.current.stiffness_low, candidate.stiffness_low),
                np.minimum(self.current.stiffness_high, candidate.stiffness_high),
                np.maximum(self.current.damping_low, candidate.damping_low),
                np.minimum(self.current.damping_high, candidate.damping_high),
                min(self.current.delay_ticks, candidate.delay_ticks),
                max(self.current.inflation, candidate.inflation),
                self.drift_ratio_per_s, self.jump_ratio,
            )
        except ValueError:
            return
        if (
            np.any(intersected.stiffness_low > self.current.stiffness_low)
            or np.any(intersected.stiffness_high < self.current.stiffness_high)
            or np.any(intersected.damping_low > self.current.damping_low)
            or np.any(intersected.damping_high < self.current.damping_high)
        ):
            self.current = intersected
            newest = max((strip[-1] for joint in self.strips for strip in joint.values()), default=self.current_time)
            self.current_time = newest
            self.updates += 1

    def flush(self, timeout: float = 30.0) -> bool:
        """Block until any in-flight identification update is applied.

        Async identification is the control-loop contract; synchronous callers
        (tests, offline analysis) use flush to wait for the result."""
        import time as _time
        deadline = _time.monotonic() + timeout
        while self._update_future is not None:
            self._poll_update()
            if self._update_future is None:
                break
            if _time.monotonic() > deadline:
                return False
            _time.sleep(0.005)
        self._poll_update()
        return True

    def close(self) -> None:
        self._dispatch_worker.shutdown(wait=False, cancel_futures=True)
        self._update_worker.shutdown(wait=False, cancel_futures=True)

    def _prediction_interval(self, x, parameters=None):
        parameters = self.current if parameters is None else parameters
        kl = parameters.stiffness_low * self.nominal_stiffness
        kh = parameters.stiffness_high * self.nominal_stiffness
        dl = parameters.damping_low * self.nominal_damping
        dh = parameters.damping_high * self.nominal_damping
        low = np.where(x[:, 0] >= 0, kl * x[:, 0], kh * x[:, 0])
        high = np.where(x[:, 0] >= 0, kh * x[:, 0], kl * x[:, 0])
        low += np.where(x[:, 1] >= 0, dl * x[:, 1], dh * x[:, 1])
        high += np.where(x[:, 1] >= 0, dh * x[:, 1], dl * x[:, 1])
        return low, high

    def _check_consistency(self, x, torque, unsaturated, time_s) -> bool:
        low, high = self._prediction_interval(x, self.current_at(time_s))
        residual = np.zeros(6)
        for joint in range(6):
            if unsaturated[joint]:
                noise = self._strip_width(joint)
                tolerance = 32 * np.finfo(float).eps * max(
                    1.0, noise, abs(torque[joint]), abs(low[joint]), abs(high[joint])
                )
                residual[joint] = max(low[joint] - torque[joint], torque[joint] - high[joint], 0.0) - noise - tolerance
        self.last_residual_max = max(self.last_residual_max, float(residual.max(initial=0.0)))
        if np.any(residual > 0):
            self.inconsistencies += 1
            return True
        return False

    def _drift_width(self, joint: int, x1: float, x2: float, age: float) -> float:
        return age * self.drift_ratio_per_s * (
            abs(x1) * self.nominal_stiffness[joint] + abs(x2) * self.nominal_damping[joint]
        )

    def _joint_box(self, joint: int, now: float):
        rows, rhs = [], []
        for x1, x2, y, width, stamp in self.strips[joint].values():
            total = width + self._drift_width(joint, x1, x2, max(0.0, now - stamp))
            rows.append([x1, x2])
            rhs.append(y + total)
            rows.append([-x1, -x2])
            rhs.append(-y + total)
        if not rows:
            return None
        nominal = np.array([self.nominal_stiffness[joint], self.nominal_damping[joint]])
        base = self.current_at(now)
        lower_ratio = np.array([base.stiffness_low[joint], base.damping_low[joint]])
        upper_ratio = np.array([base.stiffness_high[joint], base.damping_high[joint]])
        bounds = list(zip(lower_ratio * nominal, upper_ratio * nominal, strict=True))
        lo = np.empty(2)
        hi = np.empty(2)
        for coordinate in range(2):
            objective = np.zeros(2)
            objective[coordinate] = 1.0
            minimum = linprog(objective, A_ub=np.asarray(rows), b_ub=np.asarray(rhs), bounds=bounds, method="highs")
            maximum = linprog(-objective, A_ub=np.asarray(rows), b_ub=np.asarray(rhs), bounds=bounds, method="highs")
            if minimum.status != 0 or maximum.status != 0:
                return None
            lo[coordinate] = minimum.fun
            hi[coordinate] = -maximum.fun
        outward = 32 * np.finfo(float).eps * (1 + np.maximum(np.abs(lo), np.abs(hi)))
        return (lo - outward) / nominal, (hi + outward) / nominal

    def current_at(self, timestamp: float) -> ServoUncertaintySet:
        """Bounded-drift and bounded-jump reachable parameter box at an actuator time."""
        age = max(0.0, float(timestamp) - self.current_time)
        drift = self.drift_ratio_per_s * age
        if age > 0:
            # A bounded jump may occur after the newest measurement before it
            # can be observed. Detection must not be required for reachability.
            drift += self.jump_ratio
        return ServoUncertaintySet(
            np.maximum(self.prior.stiffness_low, self.current.stiffness_low - drift),
            np.minimum(self.prior.stiffness_high, self.current.stiffness_high + drift),
            np.maximum(self.prior.damping_low, self.current.damping_low - drift),
            np.minimum(self.prior.damping_high, self.current.damping_high + drift),
            self.current.delay_ticks, self.current.inflation,
            self.drift_ratio_per_s, self.jump_ratio,
        )

    def update(self, now=None) -> bool:
        """Intersect all retained strips and shrink Θ_t only when nonempty."""
        now = float("inf") if now is None else float(now)
        # inf would make stale drift infinite; use the newest strip as now.
        newest = max((strip[-1] for joint in self.strips for strip in joint.values()), default=0.0)
        now = newest if not np.isfinite(now) else now
        stiffness_low = self.current.stiffness_low.copy()
        stiffness_high = self.current.stiffness_high.copy()
        damping_low = self.current.damping_low.copy()
        damping_high = self.current.damping_high.copy()
        for joint in range(6):
            box = self._joint_box(joint, now)
            if box is None:
                continue
            low, high = box
            stiffness_low[joint] = max(stiffness_low[joint], low[0])
            stiffness_high[joint] = min(stiffness_high[joint], high[0])
            damping_low[joint] = max(damping_low[joint], low[1])
            damping_high[joint] = min(damping_high[joint], high[1])
        try:
            candidate = ServoUncertaintySet(
                stiffness_low, stiffness_high, damping_low, damping_high,
                self.current.delay_ticks, self.current.inflation,
                self.drift_ratio_per_s, self.jump_ratio,
            )
        except ValueError:
            self.inconsistencies += 1
            self.jump_count += 1
            self.strips = [{} for _ in range(6)]
            self.current = ServoUncertaintySet(
                self.prior.stiffness_low, self.prior.stiffness_high,
                self.prior.damping_low, self.prior.damping_high,
                self.prior.delay_ticks, min(0.999, self.prior.inflation + 0.5),
                self.drift_ratio_per_s, self.jump_ratio,
            )
            return False
        if (
            np.any(candidate.stiffness_low > self.current.stiffness_low)
            or np.any(candidate.stiffness_high < self.current.stiffness_high)
            or np.any(candidate.damping_low > self.current.damping_low)
            or np.any(candidate.damping_high < self.current.damping_high)
        ):
            self.current = candidate
            self.current_time = now
            self.updates += 1
            return True
        return False
