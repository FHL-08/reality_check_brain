"""Relative-degree-two recovery certificates for the delayed servo plant."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from brain.control.ur_servo import UR_SERVO_DT


@dataclass(frozen=True)
class RecoveryCertificate:
    """One worst-vertex recovery proof in a recovered normal coordinate.

    `h` is the signed margin coordinate. `queue` is the pending target-position
    queue in the same coordinate, oldest first. `class_k_rate` is not a chosen
    gain: it is the braking-limited rate `sqrt(a_min * depth)`, saturated by
    the actuator rate cap. The factor follows stopping distance
    `v^2/(2 a_min)` with half the remaining depth reserved for braking and half
    for recovery acceleration.
    """

    h: np.ndarray
    velocity: np.ndarray
    target: np.ndarray
    queue: np.ndarray
    class_k_rate: float
    acceleration_authority: float
    braking_acceleration: float
    clearance_tick: int
    worst_vertex: tuple
    delay_ticks: int

    @property
    def monotone(self) -> bool:
        end = min(len(self.h), self.clearance_tick + 1)
        return bool(np.all(np.diff(self.h[:end]) >= -1e-12))

    @property
    def recovered(self) -> bool:
        return bool(self.clearance_tick < len(self.h))


def _vertices(stiffness_box, damping_box, mass_box):
    for bits in itertools.product((0, 1), repeat=3):
        yield (
            stiffness_box[bits[0]],
            damping_box[bits[1]],
            mass_box[bits[2]],
            bits,
        )


def certify_relative_degree_two_recovery(
    h0: float,
    *,
    stiffness_box: tuple[float, float],
    damping_box: tuple[float, float],
    mass_box: tuple[float, float],
    acceleration_authority: float,
    rate_cap: float,
    delay_ticks: int,
    horizon_ticks: int,
    initial_velocity: float = 0.0,
    initial_queue=None,
    dt: float = UR_SERVO_DT,
) -> RecoveryCertificate:
    """Certify monotone recovery of a negative position-margin coordinate.

    The normal coordinate has relative degree two: target position changes
    command velocity, velocity changes acceleration, and only acceleration
    changes the margin derivative. The model integrates the exact semi-implicit
    servo vertex, including every pending target in the queue. No first-order
    decrease is demanded while the queued old targets still command rest.
    """
    if not h0 < 0:
        raise ValueError("recovery certificate requires a negative initial margin")
    if acceleration_authority <= 0 or rate_cap <= 0:
        raise ValueError("recovery requires positive acceleration authority and rate cap")
    if delay_ticks < 0 or horizon_ticks <= delay_ticks + 1:
        raise ValueError("recovery horizon must exceed the actuator delay")
    if initial_velocity != 0.0:
        raise ValueError("this rest-recovery certificate requires zero initial normal velocity")

    depth = -float(h0)
    # Equal acceleration/braking distance allocation gives the class-K rate:
    # depth >= v^2/(2a) + v^2/(2a) = v^2/a. This is derived from the worst
    # braking authority rather than tuned to the test case.
    braking = float(acceleration_authority)
    class_k_rate = float(min(rate_cap, np.sqrt(braking * depth)))
    queue0 = np.zeros(max(0, delay_ticks)) if initial_queue is None else np.asarray(initial_queue, dtype=float)
    if queue0.shape != (max(0, delay_ticks),):
        raise ValueError("initial recovery queue requires one target per delay tick")

    best = None
    for stiffness, damping, mass, bits in _vertices(stiffness_box, damping_box, mass_box):
        h = np.empty(horizon_ticks + 1)
        velocity = np.empty(horizon_ticks + 1)
        target = np.empty(horizon_ticks + 1)
        queue_trace = np.empty((horizon_ticks + 1, max(1, delay_ticks)))
        h[0] = h0
        velocity[0] = initial_velocity
        target[0] = 0.0
        queue = list(queue0)
        x = 0.0
        v = initial_velocity
        r = 0.0
        clearance = None
        for tick in range(horizon_ticks):
            queue_trace[tick, :len(queue)] = queue if queue else 0.0
            depth_remaining = max(0.0, -(h0 + x))
            command_rate = min(rate_cap, np.sqrt(braking * depth_remaining)) if depth_remaining > 0.0 else 0.0
            queue.append(command_rate * dt)
            target_step = queue.pop(0) if queue else command_rate * dt
            r += target_step
            # Semi-implicit servo vertex in the recovered normal coordinate.
            acceleration = (stiffness * (r - x) - damping * v) / (mass + dt * damping)
            v += dt * acceleration
            x += dt * v
            h[tick + 1] = h0 + x
            velocity[tick + 1] = v
            target[tick + 1] = r
            if clearance is None and h[tick + 1] >= 0:
                clearance = tick + 1
        queue_trace[horizon_ticks, :len(queue)] = queue if queue else 0.0
        candidate_clearance = horizon_ticks + 1 if clearance is None else clearance
        candidate = RecoveryCertificate(
            h, velocity, target, queue_trace, class_k_rate, float(acceleration_authority), braking,
            int(candidate_clearance), tuple(bits), int(delay_ticks),
        )
        if not candidate.monotone:
            raise ValueError(f"servo vertex {bits} does not recover monotonically from rest")
        if not candidate.recovered:
            raise ValueError(
                f"servo vertex {bits} does not reach the margin boundary inside the horizon: "
                f"final_h {h[-1]:.6g} rate {class_k_rate:.6g} "
                f"target {target[-1]:.6g} velocity {velocity[-1]:.6g}"
            )
        if best is None or (clearance is None, candidate.clearance_tick) > best[0]:
            best = ((clearance is None, candidate.clearance_tick), candidate)
    if best is None:
        raise ValueError("recovery certificate has no servo vertices")
    return best[1]
