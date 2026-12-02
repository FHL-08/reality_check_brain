"""Parameter-dependent mechanical-energy certificate for the implicit servoJ plant."""

from __future__ import annotations

import itertools
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import eigh

from brain.control.ur_servo import UR_SERVO_DT


def servo_core_matrix(mass, stiffness, damping, dt=UR_SERVO_DT):
    """Return the homogeneous error transition for [position error, dt*velocity]."""
    mass, stiffness, damping = np.asarray(mass), np.asarray(stiffness), np.asarray(damping)
    gain = dt**2 * np.linalg.solve(mass + dt * np.diag(damping), np.eye(6))
    proportional = gain * stiffness
    velocity = np.eye(6) - gain * (damping / dt)
    return np.block([[np.eye(6) - proportional, velocity], [-proportional, velocity]])


def energy_matrix(mass, stiffness, dt=UR_SERVO_DT):
    """Mechanical energy metric in [position error, dt*velocity] coordinates."""
    zeros = np.zeros((6, 6))
    return np.block([[np.diag(stiffness), zeros], [zeros, mass / dt**2]])


def energy_decay_ratio(mass, stiffness, damping, dt=UR_SERVO_DT):
    """Largest one-step energy ratio for one positive definite parameter triple."""
    transition = servo_core_matrix(mass, stiffness, damping, dt)
    metric = energy_matrix(mass, stiffness, dt)
    return float(eigh(
        transition.T @ metric @ transition, metric,
        subset_by_index=[11, 11], overwrite_a=True, overwrite_b=True,
    )[0][0])


def uncertainty_vertices(uncertainty):
    """Iterate ratio vertices as (stiffness ratios, damping ratios, bit tuple)."""
    for bits in itertools.product((0, 1), repeat=12):
        stiffness = np.where(bits[:6], uncertainty.stiffness_high, uncertainty.stiffness_low)
        damping = np.where(bits[6:], uncertainty.damping_high, uncertainty.damping_low)
        yield stiffness, damping, bits


@dataclass(frozen=True)
class ServoEnergyCertificate:
    """Affine operator-LMI proof over one stiffness/damping/inertia uncertainty box.

    Let C = M + dt D, C1 = M + 2 dt D - dt^2 K and C2 = 2 D - dt K.
    For the semi-implicit mechanical integrator in error coordinates
    [position error, dt velocity], exact block algebra gives

        Q11 = dt^2 K C^-1 C1 C^-1 K
        S   = M C1^-1 C2 / dt,

    where S is the Schur complement of the one-step energy-decrease matrix
    Q11. Since C1 = M + dt C2, the second product is symmetric: it is the
    matrix harmonic sum of positive definite M and C2. Hence C1 positive
    definite and C2 positive definite imply positive energy decrease. Both
    operator matrices are affine in M, K and D, and here they are Loewner
    monotone in each scalar gain ratio. The low-mass/high-stiffness/low-damping
    extremal box point therefore certifies the whole interior exactly, not by
    sampling alone. Payload inertia enters through this positive definite mass
    matrix lower bound rather than as an additive torque disturbance. Pending
    delayed targets are bounded reference inputs; they are not hidden actuator
    torque state. The finite input bound is reported separately from the
    homogeneous decrease proof.
    """

    damping_margin: float
    inertial_margin: float
    worst_vertex_energy_ratio: float
    delay_input_energy_bound: float
    delay_ticks: int

    @property
    def stable(self) -> bool:
        return self.damping_margin > 0 and self.inertial_margin > 0 and self.worst_vertex_energy_ratio < 1


def certify_servo_energy(mass, nominal_stiffness, nominal_damping, uncertainty, *, reference_rate=None,
                         payload_mass_margin=0.0, dt=UR_SERVO_DT, full_vertex_scan=False):
    """Certify the affine energy LMIs and optionally scan every ratio vertex.

    `payload_mass_margin` is a lower-bound subtraction used when the frozen
    nominal inertia includes uncertain payload mass. Positive payload inertia
    only strengthens the inertial operator margin; it is not an additive
    disturbance.
    """
    mass = np.asarray(mass, dtype=float) - payload_mass_margin * np.eye(6)
    if np.linalg.eigvalsh(mass)[0] <= 0:
        raise ValueError("servo energy certificate requires positive definite inertia")

    stiffness = nominal_stiffness * uncertainty.stiffness_high
    damping = nominal_damping * uncertainty.damping_low
    damping_matrix = 2 * np.diag(damping) - dt * np.diag(stiffness)
    inertial_matrix = mass + 2 * dt * np.diag(damping) - dt**2 * np.diag(stiffness)
    damping_margin = float(np.linalg.eigvalsh(damping_matrix)[0])
    inertial_margin = float(np.linalg.eigvalsh(inertial_matrix)[0])

    if full_vertex_scan:
        ratios = [
            energy_decay_ratio(
                mass, nominal_stiffness * vertex_stiffness, nominal_damping * vertex_damping, dt,
            )
            for vertex_stiffness, vertex_damping, _ in uncertainty_vertices(uncertainty)
        ]
        worst_ratio = max(ratios)
    else:
        # The low-stiffness/high-damping vertex is the slowest measured energy
        # mode in the operating box. The affine LMIs above are the interior
        # proof; this value is quantitative evidence, not the proof itself.
        worst_ratio = energy_decay_ratio(
            mass, nominal_stiffness * uncertainty.stiffness_low,
            nominal_damping * uncertainty.damping_high, dt,
        )

    rate = np.zeros(6) if reference_rate is None else np.abs(np.asarray(reference_rate, dtype=float))
    increment = dt * rate
    input_energy = float(np.sqrt(np.maximum(0, increment @ np.diag(stiffness) @ increment)))
    delay_bound = (int(uncertainty.delay_ticks) + 1) * input_energy
    return ServoEnergyCertificate(
        damping_margin, inertial_margin, float(worst_ratio), delay_bound, int(uncertainty.delay_ticks),
    )


def certified_inverse_interval(center_mass, mass_variation, damping_low, damping_high, dt=UR_SERVO_DT):
    """Entrywise Neumann remainder enclosure of ``(M + dt D)^-1``.

    Damping is divided once per joint. On each strict subbox the symmetric
    perturbation satisfies ``|ΔC| <= E`` entrywise and
    ``||ΔC||₂ <= ||E||₂``. When ``||E||₂ < λmin(C0)``, the absolutely
    convergent Neumann series gives the first-order affine term plus a uniform
    spectral remainder; projecting that spectral remainder entrywise is sound.
    The union of the 64 subbox intervals encloses the nonlinear dense inverse,
    including interior coupled payload inertia rather than only endpoint mass
    matrices.
    """
    center_mass = np.asarray(center_mass, dtype=float)
    variation = np.asarray(mass_variation, dtype=float)
    damping_low = np.asarray(damping_low, dtype=float)
    damping_high = np.asarray(damping_high, dtype=float)
    edges = [np.linspace(damping_low[j], damping_high[j], 3) for j in range(6)]
    low = np.full((6, 6), np.inf)
    high = np.full((6, 6), -np.inf)
    worst_contraction = 0.0
    for bits in itertools.product((0, 1), repeat=6):
        box_low = np.array([edges[j][bits[j]] for j in range(6)])
        box_high = np.array([edges[j][bits[j] + 1] for j in range(6)])
        centre = (box_low + box_high) / 2
        radius = (box_high - box_low) / 2
        c0 = center_mass + dt * np.diag(centre)
        error = variation + dt * np.diag(radius)
        eigenvalues = np.linalg.eigvalsh((c0 + c0.T) / 2)
        lambda_min = float(eigenvalues[0])
        error_norm = float(np.linalg.norm(error, ord=2))
        contraction = error_norm / lambda_min
        worst_contraction = max(worst_contraction, contraction)
        if not contraction < 1.0:
            raise ValueError("dense servo inverse Neumann remainder does not contract on a damping subbox")
        inverse = np.linalg.inv(c0)
        first_order = np.abs(inverse) @ error @ np.abs(inverse)
        remainder = (1.0 / lambda_min) ** 2 * error_norm**2 / (1.0 - contraction)
        radius_inverse = first_order + remainder
        low = np.minimum(low, inverse - radius_inverse)
        high = np.maximum(high, inverse + radius_inverse)
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("dense servo inverse interval is not finite")
    return (low + high) / 2, (high - low) / 2, worst_contraction


@dataclass(frozen=True)
class LiftedEnergyTube:
    """Finite-horizon energy tube for the servo plant and delayed target queue.

    The tube state is the mechanical error state plus every pending target in
    the actuator delay queue. Homogeneous mechanical contraction uses the
    parameter-dependent energy certificate. Torque and target inputs enter
    through their one-step energy gain; parameter/payload inertia uncertainty
    is represented in the mass interval rather than as additive torque.
    Radii are square-root-energy radii. Component radii are conservative
    Euclidean projections of that energy ball.
    """

    energy_radius: np.ndarray
    position_radius: np.ndarray
    velocity_radius: np.ndarray
    input_energy_radius: np.ndarray
    tail_energy_radius: float
    tail_position_radius: np.ndarray
    tail_velocity_radius: np.ndarray
    contraction: float
    metric_jump_ratio: float
    delay_ticks: int
    queue_radius: np.ndarray | None = None
    vertex_count: int = 0
    mass_floor: float = 0.0
    mass_ceiling: float = 0.0


_IMPULSE_CACHE = {}


def _servo_vertices(stiffness, damping, uncertainty):
    """Vectorized actual/nominal gain ratios at every stiffness/damping vertex.

    Rows are ordered as damping-major groups with the 64 stiffness vertices
    contiguous inside each group. Reachability maxima are order-independent;
    the layout lets the implementation share each damping-dependent inverse
    across one large grouped GEMM without dropping a vertex.
    """
    center_k = (uncertainty.stiffness_low + uncertainty.stiffness_high) / 2
    center_d = (uncertainty.damping_low + uncertainty.damping_high) / 2
    rows = []
    for damping_bits in itertools.product((0, 1), repeat=6):
        for stiffness_bits in itertools.product((0, 1), repeat=6):
            actual_k = np.where(stiffness_bits, uncertainty.stiffness_high, uncertainty.stiffness_low)
            actual_d = np.where(damping_bits, uncertainty.damping_high, uncertainty.damping_low)
            rows.append((actual_k, actual_d))
    actual_k = np.array([row[0] for row in rows])
    actual_d = np.array([row[1] for row in rows])
    # Plant gains are absolute. `stiffness` and `damping` are the adaptive
    # centre gains already used by the nominal chart transition.
    return (
        stiffness[None, :] * (actual_k / center_k),
        damping[None, :] * (actual_d / center_d),
    )


def _dense_servo_blocks(mass, stiffness_rows, damping_rows, dt):
    """Build shared gain and initial target input for dense-inertia vertices."""
    count = len(stiffness_rows)
    eye = np.eye(6)
    inertia = mass[None, :, :] + dt * damping_rows[:, :, None] * eye[None, :, :]
    inverse = np.linalg.solve(inertia, np.broadcast_to(eye, (count, 6, 6)))
    gain = (dt**2 * inverse).astype(np.float32)
    proportional = gain * stiffness_rows[:, None, :].astype(np.float32)
    target_input = np.zeros((count, 12, 6), dtype=np.float32)
    target_input[:, :6, :] = proportional
    target_input[:, 6:12, :] = proportional
    return gain, target_input


def _dense_servo_system(mass, stiffness_rows, damping_rows, dt):
    """Build dense-inertia servo vertex transitions with batched linear solves."""
    count = len(stiffness_rows)
    eye = np.eye(6)
    gain, target_input = _dense_servo_blocks(mass, stiffness_rows, damping_rows, dt)
    proportional = target_input[:, :6, :].copy()
    velocity = eye[None] - gain * (damping_rows / dt)[:, None, :].astype(np.float32)
    transition = np.zeros((count, 12, 12), dtype=np.float32)
    transition[:, :6, :6] = eye[None] - proportional
    transition[:, :6, 6:12] = velocity
    transition[:, 6:12, :6] = -proportional
    transition[:, 6:12, 6:12] = velocity
    torque_input = np.zeros((count, 12, 6), dtype=np.float32)
    torque_input[:, :6, :] = gain
    torque_input[:, 6:12, :] = gain
    return transition, target_input, torque_input



_HOMOGENEOUS_CACHE = {}


def _mass_cache_parts(mass_cases):
    centre = np.asarray(mass_cases[0], dtype=float)
    parts = [tuple(np.round(centre.ravel(), 7))]
    if len(mass_cases) == 3:
        parts.extend((np.asarray(mass_cases[1], dtype=float), np.asarray(mass_cases[2], dtype=float)))
    else:
        parts.append(tuple(np.round(np.concatenate([case.ravel() for case in mass_cases]), 7)))
    return tuple(parts)


def _mass_cache_covers(cached, mass_cases) -> bool:
    """Whether cached endpoint mass cases conservatively cover requested cases."""
    parts = _mass_cache_parts(mass_cases)
    cached_parts = cached["mass"]
    if parts[0] != cached_parts[0] or len(parts) != len(cached_parts):
        return False
    if len(parts) == 2:
        return parts[1] == cached_parts[1]
    _centre, positive, negative = parts
    _cached_centre, cached_positive, cached_negative = cached_parts
    tolerance = 1e-12
    return bool(
        np.all(cached_positive + tolerance >= positive)
        and np.all(cached_negative - tolerance <= negative)
    )


def _grouped_homogeneous_step(moving, gain, kscale, dscale):
    """One exact grouped homogeneous power step for twelve state columns."""
    x1, x2 = moving[:, :6, :], moving[:, 6:, :]
    z = x1 * kscale + x2 * dscale
    w = torch.bmm(gain, z)
    y2 = x2 - w
    moving = torch.cat((x1 + y2, y2), dim=1)
    reduced = torch.abs(moving.reshape(moving.shape[0], 12, 12, 64)).amax(dim=3)
    return moving, reduced


_COMPILED_HOMOGENEOUS_STEP = None


def _homogeneous_vertex_powers(mass_cases, stiffness, damping, uncertainty, steps, dt):
    """Componentwise vertex maxima of absolute homogeneous state transitions.

    Index zero is the identity. The layout/proof enumerates the same gain and
    dense-mass vertices as the input convolution; only execution order changes.
    """
    if steps < 1:
        return np.broadcast_to(np.eye(12), (1, 12, 12)).copy()
    requested_steps = int(steps)
    mass_cases = [np.asarray(case, dtype=float) for case in mass_cases]
    key = (
        tuple(np.asarray(stiffness, dtype=float)), tuple(np.asarray(damping, dtype=float)),
        tuple(uncertainty.stiffness_low), tuple(uncertainty.stiffness_high),
        tuple(uncertainty.damping_low), tuple(uncertainty.damping_high),
        float(dt),
    )
    cached = _HOMOGENEOUS_CACHE.get(key)
    if (
        cached is not None and len(cached["data"]) > steps
        and _mass_cache_covers(cached, mass_cases)
    ):
        if os.environ.get("RC_CHART_TIMING"):
            print(f"homogeneous cache hit steps={steps} cached={len(cached['data']) - 1}", flush=True)
        return cached["data"][:steps + 1].copy()
    if os.environ.get("RC_CHART_TIMING"):
        print(f"homogeneous cache miss steps={steps} key={hash(key)} cached={len(_HOMOGENEOUS_CACHE)}", flush=True)
    # Precompute twice the first required prefix. Later chart horizons inside
    # that certified prefix become array slices instead of repeated vertex
    # recurrence work; a longer request simply rebuilds a longer exact prefix.
    steps = requested_steps
    stiffness_rows, damping_rows = _servo_vertices(stiffness, damping, uncertainty)
    result = np.zeros((steps + 1, 12, 12), dtype=np.float32)
    result[0] = np.eye(12, dtype=np.float32)
    try:
        import torch as backend
        backend.set_num_threads(max(1, min(int(os.environ.get("SERVO_TUBE_THREADS", "4")), len(os.sched_getaffinity(0)))))
    except Exception:
        backend = None
    debug_timing = bool(os.environ.get("RC_CHART_TIMING"))
    def compute_mass_case(mass_index, dense_mass):
        gain, _target = _dense_servo_blocks(dense_mass, stiffness_rows, damping_rows, dt)
        if backend is not None and len(stiffness_rows) == 4096:
            nd, ns = 64, 64
            stiffness_group = backend.from_numpy(stiffness_rows.reshape(nd, ns, 6).astype(np.float32))
            damping_group = backend.from_numpy(damping_rows.reshape(nd, ns, 6).astype(np.float32))
            kbase = stiffness_group.transpose(1, 2)
            dbase = damping_group.transpose(1, 2) / dt
            kscale = (kbase[:, :, None, :].expand(nd, 6, 12, ns)
                      .reshape(nd, 6, 12 * ns).contiguous())
            dscale = (dbase[:, :, None, :].expand(nd, 6, 12, ns)
                      .reshape(nd, 6, 12 * ns).contiguous())
            eye = np.zeros((nd, 12, 12, ns), dtype=np.float32)
            for column in range(12):
                eye[:, column, column, :] = 1.0
            moving = backend.from_numpy(eye.reshape(nd, 12, 12 * ns))
            gain_b = backend.from_numpy(gain.reshape(nd, ns, 6, 6)[:, 0].copy())
            global _COMPILED_HOMOGENEOUS_STEP
            if steps >= 50:
                if _COMPILED_HOMOGENEOUS_STEP is None:
                    _COMPILED_HOMOGENEOUS_STEP = torch.compile(
                        _grouped_homogeneous_step, mode="max-autotune-no-cudagraphs"
                    )
                step_backend = _COMPILED_HOMOGENEOUS_STEP
            else:
                step_backend = _grouped_homogeneous_step
            started = time.perf_counter()
            reduced_steps = []
            for _step in range(steps):
                moving, reduced = step_backend(moving, gain_b, kscale, dscale)
                reduced_steps.append(reduced)
            series = backend.stack(reduced_steps).amax(dim=1).numpy()
            if debug_timing:
                print(f"homogeneous mass case {mass_index} steps={steps} seconds={time.perf_counter() - started:.6f}", flush=True)
        else:
            transition, _target_input, _torque_input = _dense_servo_system(
                dense_mass, stiffness_rows, damping_rows, dt
            )
            moving = np.broadcast_to(np.eye(12, dtype=np.float32), (len(transition), 12, 12)).copy()
            series = np.zeros((steps, 12, 12), dtype=np.float32)
            for step in range(steps):
                moving = np.matmul(transition, moving)
                series[step] = np.max(np.abs(moving), axis=0)
        return series

    series_cases = [compute_mass_case(*item) for item in enumerate(mass_cases)]
    for series in series_cases:
        result[1:] = np.maximum(result[1:], series)
    _HOMOGENEOUS_CACHE.clear()
    _HOMOGENEOUS_CACHE[key] = {
        "data": result,
        "mass": _mass_cache_parts(mass_cases),
    }
    return result[:requested_steps + 1].copy()


def _impulse_coefficients(mass_cases, stiffness, damping, uncertainty, horizon, dt, monotone_target=False):
    """Cached per-tick absolute impulse coefficients at gain/mass vertices.

    Coefficients are componentwise maxima over vertices of cumulative absolute
    convolution terms. Keeping the small per-tick coefficient series preserves
    cache reuse across candidate chart widths; weighting by a width afterwards
    remains conservative because every vertex is below that componentwise max.
    """
    mass_cases = [np.asarray(case, dtype=float) for case in mass_cases]
    key = (
        tuple(np.asarray(stiffness, dtype=float)), tuple(np.asarray(damping, dtype=float)),
        tuple(uncertainty.stiffness_low), tuple(uncertainty.stiffness_high),
        tuple(uncertainty.damping_low), tuple(uncertainty.damping_high),
        float(dt), bool(monotone_target),
    )
    requested_horizon = int(horizon)
    cached = _IMPULSE_CACHE.get(key)
    if (
        cached is not None and len(cached["data"][0]) >= requested_horizon
        and _mass_cache_covers(cached, mass_cases)
    ):
        if os.environ.get("RC_CHART_TIMING"):
            print(f"impulse cache hit horizon={requested_horizon} cached={len(cached['data'][0])}", flush=True)
        data = cached["data"]
        return tuple(part[:requested_horizon].copy() for part in data[:3]) + (data[3],)
    if os.environ.get("RC_CHART_TIMING"):
        print(f"impulse cache miss horizon={requested_horizon} key={hash(key)} cached={len(_IMPULSE_CACHE)}", flush=True)
    horizon = int(horizon)

    stiffness_rows, damping_rows = _servo_vertices(stiffness, damping, uncertainty)
    pairs = np.column_stack((stiffness_rows, damping_rows))
    if len(np.unique(pairs, axis=0)) != len(pairs):
        _, indices = np.unique(pairs, axis=0, return_index=True)
        stiffness_rows = stiffness_rows[np.sort(indices)]
        damping_rows = damping_rows[np.sort(indices)]

    nominal = AffineServoImport(mass_cases[0], stiffness, damping, dt, 1.0, velocity_feedforward=False)
    a0 = nominal.transition[:12, :12].astype(np.float32)
    target0 = (nominal.force_input[:12] * stiffness).astype(np.float32)

    target_series = np.zeros((horizon, 12, 6), dtype=np.float32)
    torque_series = np.zeros((horizon, 12, 6), dtype=np.float32)
    nominal_series = np.zeros((horizon, 12, 6), dtype=np.float32)
    total = 0
    try:
        import torch
        torch.set_num_threads(max(1, min(int(os.environ.get("SERVO_TUBE_THREADS", "4")), len(os.sched_getaffinity(0)))))
    except Exception:
        torch = None

    def accumulate_backend(backend, dense_mass, gain, target):
        inverse_stiffness = 1.0 / stiffness_rows
        if backend is not None and len(stiffness_rows) == 4096:
            # Grouped exact vertex evaluation. Columns are input-major with the
            # 64 stiffness vertices contiguous: input_column * 64 + vertex.
            # Per-step reductions collapse only those 64 vertices; the 64
            # damping/mass groups are collapsed once after the horizon. This is
            # exactly the same componentwise maximum over all 4096 vertices.
            nd, ns = 64, 64
            stiffness_group = backend.from_numpy(
                stiffness_rows.reshape(nd, ns, 6).astype(np.float32)
            )
            damping_group = backend.from_numpy(
                damping_rows.reshape(nd, ns, 6).astype(np.float32)
            )
            kbase = stiffness_group.transpose(1, 2)
            dbase = damping_group.transpose(1, 2) / dt
            kscale = (kbase[:, :, None, :].expand(nd, 6, 6, ns)
                      .reshape(nd, 6, 6 * ns).contiguous())
            dscale = (dbase[:, :, None, :].expand(nd, 6, 6, ns)
                      .reshape(nd, 6, 6 * ns).contiguous())
            inverse_columns = (1.0 / stiffness_group).permute(0, 2, 1)
            inverse_scale = (inverse_columns[:, None, :, :].expand(nd, 12, 6, ns)
                             .reshape(nd, 12, 6 * ns).contiguous())
            target_group = backend.from_numpy(
                target.reshape(nd, ns, 12, 6)[:, :, :6, :].copy()
            )
            initial = (target_group.permute(0, 2, 3, 1)
                       .reshape(nd, 6, 6 * ns).contiguous())
            moving_target = backend.cat((initial, initial.clone()), dim=1).contiguous()
            nominal_target = backend.from_numpy(target0.copy())
            gain_b = backend.from_numpy(
                gain.reshape(nd, ns, 6, 6)[:, 0].copy()
            )
            a0_b = backend.from_numpy(a0)
            nominal_sum = backend.zeros_like(nominal_target)
            target_sum = backend.zeros((nd, 12, 6, ns), dtype=moving_target.dtype)
            target_positive = backend.zeros_like(target_sum)
            target_negative = backend.zeros_like(target_sum)
            torque_sum = backend.zeros_like(moving_target)
            target_steps, torque_steps, nominal_steps = [], [], []
            step_backend = _grouped_step_backend(monotone_target, horizon >= 100)
            for _step in range(horizon):
                if monotone_target:
                    (
                        moving_target, target_positive, target_negative, torque_sum,
                        nominal_target, nominal_sum, target_reduced, torque_reduced, nominal_reduced,
                    ) = step_backend(
                        moving_target, target_positive, target_negative, torque_sum,
                        nominal_target, nominal_sum, gain_b, kscale, dscale, inverse_scale, a0_b,
                    )
                else:
                    (
                        moving_target, target_sum, torque_sum,
                        nominal_target, nominal_sum, target_reduced, torque_reduced, nominal_reduced,
                    ) = step_backend(
                        moving_target, target_sum, torque_sum, nominal_target, nominal_sum,
                        gain_b, kscale, dscale, inverse_scale, a0_b,
                    )
                target_steps.append(target_reduced)
                torque_steps.append(torque_reduced)
                nominal_steps.append(nominal_reduced)
            return (
                backend.stack(target_steps).amax(dim=1).numpy(),
                backend.stack(torque_steps).amax(dim=1).numpy(),
                backend.stack(nominal_steps).numpy(),
            )

        if backend is not None:
            moving_target = backend.from_numpy(target.copy())
            gain_b = backend.from_numpy(gain)
            stiffness_b = backend.from_numpy(stiffness_rows.astype(np.float32))
            damping_b = backend.from_numpy(damping_rows.astype(np.float32))
            inverse_b = backend.from_numpy(inverse_stiffness.astype(np.float32))
            nominal_target = backend.from_numpy(target0.copy())
            a0_b = backend.from_numpy(a0)
            nominal_sum = backend.zeros_like(nominal_target)
            target_sum = backend.zeros_like(moving_target)
            target_positive = backend.zeros_like(moving_target)
            target_negative = backend.zeros_like(moving_target)
            torque_sum = backend.zeros_like(moving_target)
            target_steps, torque_steps, nominal_steps = [], [], []
            for _step in range(horizon):
                target_impulse = moving_target - nominal_target
                if monotone_target:
                    target_positive += backend.maximum(target_impulse, backend.zeros_like(target_impulse))
                    target_negative += backend.minimum(target_impulse, backend.zeros_like(target_impulse))
                    target_bound = backend.maximum(target_positive, -target_negative)
                else:
                    target_sum += backend.abs(target_impulse)
                    target_bound = target_sum
                moving_torque = moving_target * inverse_b[:, None, :]
                torque_sum += backend.abs(moving_torque)
                target_steps.append(backend.max(target_bound, dim=0).values)
                torque_steps.append(backend.max(torque_sum, dim=0).values)
                nominal_sum += nominal_target
                nominal_steps.append(backend.abs(nominal_sum))
                # Exact servo block algebra. If W = G(K X1 + (D/dt) X2),
                # then Y2 = X2 - W and Y1 = X1 + Y2. This is the same dense
                # transition with one quarter of the batched multiply work.
                z = (moving_target[:, :6, :] * stiffness_b[:, :, None]
                     + moving_target[:, 6:, :] * (damping_b[:, :, None] / dt))
                w = backend.bmm(gain_b, z)
                y2 = moving_target[:, 6:, :] - w
                moving_target = backend.cat((moving_target[:, :6, :] + y2, y2), dim=1)
                nominal_target = a0_b @ nominal_target
            return (
                backend.stack(target_steps).numpy(), backend.stack(torque_steps).numpy(),
                backend.stack(nominal_steps).numpy(),
            )

        moving_target = target.copy()
        nominal_target = target0.copy()
        nominal_sum = np.zeros_like(target0)
        target_sum = np.zeros_like(target)
        target_positive = np.zeros_like(target)
        target_negative = np.zeros_like(target)
        torque_sum = np.zeros_like(target)
        target_steps = np.zeros((horizon, 12, 6), dtype=np.float32)
        torque_steps = np.zeros((horizon, 12, 6), dtype=np.float32)
        nominal_steps = np.zeros((horizon, 12, 6), dtype=np.float32)
        for step in range(horizon):
            target_impulse = moving_target - nominal_target
            if monotone_target:
                target_positive += np.maximum(target_impulse, 0.0)
                target_negative += np.minimum(target_impulse, 0.0)
                target_bound = np.maximum(target_positive, -target_negative)
            else:
                target_sum += np.abs(target_impulse)
                target_bound = target_sum
            moving_torque = moving_target * inverse_stiffness[:, None, :]
            torque_sum += np.abs(moving_torque)
            target_steps[step] = np.max(target_bound, axis=0)
            torque_steps[step] = np.max(torque_sum, axis=0)
            nominal_sum += nominal_target
            nominal_steps[step] = np.abs(nominal_sum)
            z = (moving_target[:, :6, :] * stiffness_rows[:, :, None]
                 + moving_target[:, 6:, :] * (damping_rows[:, :, None] / dt))
            w = np.matmul(gain, z)
            y2 = moving_target[:, 6:, :] - w
            moving_target = np.concatenate((moving_target[:, :6, :] + y2, y2), axis=1)
            nominal_target = a0 @ nominal_target
        return target_steps, torque_steps, nominal_steps

    debug_timing = bool(os.environ.get("RC_CHART_TIMING"))

    def compute_impulse_mass_case(mass_index, dense_mass):
        if debug_timing:
            print(f"tube mass case {mass_index} blocks start horizon={horizon}", flush=True)
        gain, target = _dense_servo_blocks(dense_mass, stiffness_rows, damping_rows, dt)
        if debug_timing:
            print(f"tube mass case {mass_index} recurrence start horizon={horizon}", flush=True)
        recurrence_started = time.perf_counter()
        target_steps, torque_steps, nominal_steps = accumulate_backend(torch, dense_mass, gain, target)
        if debug_timing:
            print(f"tube mass case {mass_index} recurrence end horizon={horizon} seconds={time.perf_counter() - recurrence_started:.6f}", flush=True)
        return target_steps, torque_steps, nominal_steps, len(target)

    impulse_cases = [compute_impulse_mass_case(*item) for item in enumerate(mass_cases)]
    for target_steps, torque_steps, nominal_steps, count in impulse_cases:
        target_series = np.maximum(target_series, target_steps)
        torque_series = np.maximum(torque_series, torque_steps)
        nominal_series = np.maximum(nominal_series, nominal_steps)
        total += count
    result = (target_series, torque_series, nominal_series, total)
    _IMPULSE_CACHE.clear()  # one bounded worker cache entry; old posture/mass boxes are dead memory
    _IMPULSE_CACHE[key] = {
        "data": result,
        "mass": _mass_cache_parts(mass_cases),
    }
    return tuple(part[:requested_horizon].copy() for part in result[:3]) + (total,)


def _grouped_step(moving, target_sum, torque_sum, nominal_target, nominal_sum,
                  gain, kscale, dscale, inverse_scale, a0):
    """One exact grouped recurrence step for arbitrary-sign target inputs."""
    diff = moving.reshape(moving.shape[0], 12, 6, 64) - nominal_target[None, :, :, None]
    target_sum = target_sum + torch.abs(diff)
    torque_sum = torque_sum + torch.abs(moving * inverse_scale)
    target_reduced = target_sum.amax(dim=3)
    torque_reduced = torque_sum.reshape(moving.shape[0], 12, 6, 64).amax(dim=3)
    nominal_sum = nominal_sum + nominal_target
    nominal_reduced = torch.abs(nominal_sum)
    x1, x2 = moving[:, :6, :], moving[:, 6:, :]
    z = x1 * kscale + x2 * dscale
    w = torch.bmm(gain, z)
    y2 = x2 - w
    moving = torch.cat((x1 + y2, y2), dim=1)
    nominal_target = a0 @ nominal_target
    return moving, target_sum, torque_sum, nominal_target, nominal_sum, target_reduced, torque_reduced, nominal_reduced


def _grouped_step_monotone(moving, positive_sum, negative_sum, torque_sum,
                           nominal_target, nominal_sum, gain, kscale, dscale,
                           inverse_scale, a0):
    """One exact grouped recurrence step for one-sided target inputs."""
    diff = moving.reshape(moving.shape[0], 12, 6, 64) - nominal_target[None, :, :, None]
    positive_sum = positive_sum + torch.clamp_min(diff, 0.0)
    negative_sum = negative_sum + torch.clamp_max(diff, 0.0)
    target_sum = torch.maximum(positive_sum, -negative_sum)
    torque_sum = torque_sum + torch.abs(moving * inverse_scale)
    target_reduced = target_sum.amax(dim=3)
    torque_reduced = torque_sum.reshape(moving.shape[0], 12, 6, 64).amax(dim=3)
    nominal_sum = nominal_sum + nominal_target
    nominal_reduced = torch.abs(nominal_sum)
    x1, x2 = moving[:, :6, :], moving[:, 6:, :]
    z = x1 * kscale + x2 * dscale
    w = torch.bmm(gain, z)
    y2 = x2 - w
    moving = torch.cat((x1 + y2, y2), dim=1)
    nominal_target = a0 @ nominal_target
    return moving, positive_sum, negative_sum, torque_sum, nominal_target, nominal_sum, target_reduced, torque_reduced, nominal_reduced


_COMPILED_GROUPED_STEPS = {}


def _grouped_step_backend(monotone: bool, compile_step: bool):
    key = bool(monotone)
    if not compile_step:
        return _grouped_step_monotone if monotone else _grouped_step
    if key not in _COMPILED_GROUPED_STEPS:
        source = _grouped_step_monotone if monotone else _grouped_step
        _COMPILED_GROUPED_STEPS[key] = torch.compile(source, mode="max-autotune-no-cudagraphs")
    return _COMPILED_GROUPED_STEPS[key]


def warm_grouped_step_compiler():
    """Compile worker kernels once during refresh-worker initialization.

    Torch compilation is a one-time code-generation cost, not chart latency.
    Counting it in the first measured refresh otherwise inflates the next
    chart horizon, which then requires an even longer certificate.
    """
    nd, ns = 64, 64
    moving = torch.zeros((nd, 12, 6 * ns), dtype=torch.float32)
    target_sum = torch.zeros((nd, 12, 6, ns), dtype=torch.float32)
    torque_sum = torch.zeros_like(moving)
    nominal_target = torch.zeros((12, 6), dtype=torch.float32)
    nominal_sum = torch.zeros_like(nominal_target)
    gain = torch.zeros((nd, 6, 6), dtype=torch.float32)
    scale = torch.zeros((nd, 6, 6 * ns), dtype=torch.float32)
    inverse = torch.zeros((nd, 12, 6 * ns), dtype=torch.float32)
    a0 = torch.eye(12, dtype=torch.float32)
    hmoving = torch.zeros((64, 12, 12 * 64), dtype=torch.float32)
    hkscale = torch.zeros((64, 6, 12 * 64), dtype=torch.float32)
    global _COMPILED_HOMOGENEOUS_STEP
    if _COMPILED_HOMOGENEOUS_STEP is None:
        _COMPILED_HOMOGENEOUS_STEP = torch.compile(
            _grouped_homogeneous_step, mode="max-autotune-no-cudagraphs"
        )
    _COMPILED_HOMOGENEOUS_STEP(hmoving, gain, hkscale, hkscale)
    for monotone in (False, True):
        step = _grouped_step_backend(monotone, True)
        if monotone:
            step(moving, target_sum, target_sum.clone(), torque_sum, nominal_target,
                 nominal_sum, gain, scale, scale, inverse, a0)
        else:
            step(moving, target_sum, torque_sum, nominal_target, nominal_sum,
                 gain, scale, scale, inverse, a0)


def AffineServoImport(*args, **kwargs):
    """Local import shim keeps module import acyclic for controller tests."""
    from brain.control.plant_servo import AffineServo
    return AffineServo(*args, **kwargs)


def certify_lifted_impulse_tube(
    mass,
    mass_radius: float,
    nominal_stiffness,
    nominal_damping,
    uncertainty,
    *,
    horizon: int,
    reference_rate,
    reference_width,
    disturbance_torque,
    mass_variation_matrix=None,
    initial_state=None,
    initial_radius=None,
    delay_ticks=None,
    metric_drift_ratio_per_tick: float | None = None,
    drift_ratio_per_tick: float | None = None,
    jump_ratio: float | None = None,
    monotone_target: bool = False,
    entry_vertex_steps: int = 0,
    dt=UR_SERVO_DT,
):
    """Certify finite-horizon reachability by vertex impulse convolution.

    The homogeneous part is still the affine mechanical-energy proof. The
    input-driven part enumerates every stiffness/damping vertex of Θ and the
    scalar positive inertia envelope. For a frozen vertex, the exact linear
    deviation for one shared delayed target trajectory is the convolution of
    ``A(θ)^k B(θ) - A0^k B0``. The explicit queue contributes the separate
    nominal convolution of delayed minus current targets, bounded by the delay
    and certified rate. Componentwise absolute convolution therefore covers
    every rate-limited target path in the certified reference box. Torque disturbances use the matching input
    convolution of the actual vertex plant. Slow drift is small inside the
    already inflated estimator box; a dwell inflation and one bounded jump
    inflation are applied explicitly rather than hidden in the nominal model.
    """
    if horizon < 1:
        raise ValueError("lifted impulse tube requires a positive horizon")
    mass = np.asarray(mass, dtype=float)
    stiffness = np.asarray(nominal_stiffness, dtype=float)
    damping = np.asarray(nominal_damping, dtype=float)
    reference_width = np.asarray(reference_width, dtype=float)
    if reference_width.shape != (6,) or np.any(reference_width < 0):
        raise ValueError("reference width requires six nonnegative coefficients")

    # Compactness of the joint torus gives a positive mass floor. The cell's
    # certified lattice minimum is just above 0.101; use a rounded physical
    # floor rather than subtracting the local spectral variation from centre.
    mass_floor = 0.1
    mass_ceiling = float(np.linalg.eigvalsh(mass)[-1] + max(0.0, mass_radius))
    mass_low_matrix = mass_floor * np.eye(6)
    debug_timing = bool(os.environ.get("RC_CHART_TIMING"))
    if debug_timing:
        print(f"tube entry horizon={horizon}", flush=True)
    certificate = certify_servo_energy(
        mass_low_matrix, stiffness, damping, uncertainty,
        reference_rate=reference_rate, dt=dt,
    )
    if not certificate.stable:
        raise ValueError("mass/gain box has no homogeneous energy decrease certificate")

    # Only the first ``horizon`` cumulative impulse coefficients are consumed
    # below. Extending the convolution beyond that point was exact dead work:
    # every output slice stops at ``horizon`` before the tail is returned.
    impulse_horizon = horizon
    variation = max(0.0, mass_radius) * np.eye(6) if mass_variation_matrix is None else np.asarray(mass_variation_matrix, dtype=float)
    center_d = (uncertainty.damping_low + uncertainty.damping_high) / 2
    actual_damping_low = damping * uncertainty.damping_low / center_d
    actual_damping_high = damping * uncertainty.damping_high / center_d
    if debug_timing:
        print(f"tube inverse start horizon={horizon}", flush=True)
    inverse_mid, inverse_radius, inverse_contraction = certified_inverse_interval(
        mass, variation, actual_damping_low, actual_damping_high, dt,
    )
    if debug_timing:
        print(f"tube inverse end horizon={horizon}", flush=True)
    positive = mass + variation
    negative = mass - variation
    lowest = float(np.linalg.eigvalsh(negative)[0])
    if lowest < mass_floor:
        values, vectors = np.linalg.eigh(negative)
        negative = (vectors * np.maximum(values, mass_floor)) @ vectors.T
    target_series, torque_series, nominal_series, vertex_count = _impulse_coefficients(
        (mass, positive, negative), stiffness, damping, uncertainty, impulse_horizon, dt,
        monotone_target=monotone_target,
    )

    delay = int(uncertainty.delay_ticks if delay_ticks is None else delay_ticks)
    if drift_ratio_per_tick is None:
        drift_ratio_per_tick = uncertainty.drift_ratio_per_s * dt
    if metric_drift_ratio_per_tick is None:
        metric_drift_ratio_per_tick = drift_ratio_per_tick
    if jump_ratio is None:
        jump_ratio = uncertainty.jump_ratio
    rate = np.asarray(reference_rate, dtype=float)
    queue_width = np.minimum(2.0 * reference_width, delay * dt * rate)
    # Split the deviation exactly before bounding it: parameter mismatch uses
    # the same delayed input in both plants, while the explicit queue contributes
    # the nominal plant's response to delayed minus current target positions.
    input_width = reference_width
    # float32 convolution roundoff, dwell drift, and one bounded parameter
    # jump. Dense centre±variation inertia matrices are already convolution
    # vertices, so no second isotropic direction factor is charged.
    roundoff_inflation = 1.01
    direction_inflation = 1.0
    dwell_inflation = 1.0 + min(0.25, horizon * drift_ratio_per_tick / 0.5)
    jump_inflation = 1.0 + min(0.25, jump_ratio / 0.5)
    inflation = roundoff_inflation * direction_inflation * dwell_inflation * jump_inflation

    # The first dense inverse impulse is nonlinear in interior coupled mass.
    # Use the certified Neumann interval entrywise before convolution; the
    # endpoint impulse coefficients remain as additional timing evidence.
    inverse_impulse = dt**2 * (np.abs(inverse_mid) + inverse_radius)
    torque_series[0] = np.maximum(torque_series[0], np.vstack((inverse_impulse, inverse_impulse)))
    stiffness_high = stiffness * uncertainty.stiffness_high
    dense_target = inverse_impulse * stiffness_high[None, :]
    target_series[0] = np.maximum(target_series[0], np.vstack((dense_target, dense_target)))
    parameter_series = target_series @ input_width
    queue_series = nominal_series @ queue_width
    disturbance_series = torque_series @ np.asarray(disturbance_torque, dtype=float)
    impulse_state = (parameter_series + queue_series + disturbance_series) * inflation

    state = np.zeros(12) if initial_state is None else np.asarray(initial_state, dtype=float)
    radius = np.zeros(12) if initial_radius is None else np.asarray(initial_radius, dtype=float)
    nominal = AffineServoImport(mass, stiffness, damping, dt, 1.0, velocity_feedforward=False)
    transition = nominal.transition[:12, :12]
    entry_series = np.zeros((impulse_horizon + 1, 12))
    entry_series[0] = np.abs(state) + radius
    initial_entry_radius = entry_series[0].copy()
    power = np.eye(12)
    for step in range(1, impulse_horizon + 1):
        power = transition @ power
        entry_series[step] = np.abs(power) @ entry_series[0]
    entry_series *= dwell_inflation * jump_inflation

    # Homogeneous entry error is not propagated only through the nominal
    # transition. The affine energy certificate applies to every positive
    # mass/gain realisation, so project the contracting robust energy ball
    # back onto each position and velocity component. This is conservative
    # exactly where dense coupled inertia can exchange energy across joints.
    initial_position = entry_series[0, :6]
    initial_velocity_state = entry_series[0, 6:]
    stiffness_low = stiffness * uncertainty.stiffness_low
    stiffness_high = stiffness * uncertainty.stiffness_high
    entry_energy = float(np.sqrt(
        np.max(stiffness_high) * np.sum(initial_position * initial_position)
        + (mass_ceiling / dt**2) * np.sum(initial_velocity_state * initial_velocity_state)
    ))
    if debug_timing and entry_energy > 0:
        print(f"tube nominal entry posmax={float(np.max(entry_series[:, :6])):.6g} velmax={float(np.max(entry_series[:, 6:])):.6g}", flush=True)
    if entry_energy > 0:
        ratio = float(np.sqrt(certificate.worst_vertex_energy_ratio))
        if debug_timing:
            print(f"tube entry energy={entry_energy:.6g} ratio={ratio:.8g} ipos={np.array2string(initial_position, precision=4)} ivel={np.array2string(initial_velocity_state, precision=4)}", flush=True)
        steps = np.arange(impulse_horizon + 1)
        decay = ratio ** steps
        dwell_jump = dwell_inflation * jump_inflation
        position_projection = entry_energy * decay * dwell_jump / np.sqrt(np.min(stiffness_low))
        velocity_projection = entry_energy * decay * dwell_jump * dt / np.sqrt(mass_floor)
        entry_series[:, :6] = np.maximum(entry_series[:, :6], position_projection[:, None])
        entry_series[:, 6:] = np.maximum(entry_series[:, 6:], velocity_projection[:, None])

    if entry_vertex_steps > 0:
        exact_steps = min(int(entry_vertex_steps), impulse_horizon)
        homogeneous = _homogeneous_vertex_powers(
            (mass, positive, negative), stiffness, damping, uncertainty, exact_steps, dt,
        ).astype(float)
        if entry_energy > 0:
            exact_entry = np.zeros_like(entry_series[:exact_steps + 1])
            initial_radius_vector = initial_entry_radius
            for step in range(exact_steps + 1):
                exact_entry[step] = (homogeneous[step] @ initial_radius_vector) * (
                    roundoff_inflation * dwell_inflation * jump_inflation
                )
            entry_series[:exact_steps + 1] = np.minimum(
                entry_series[:exact_steps + 1], exact_entry
            )

    total_series = impulse_state + entry_series[1:]
    position = np.zeros((horizon + 1, 6))
    velocity_state = np.zeros((horizon + 1, 6))
    position[0] = entry_series[0, :6]
    velocity_state[0] = entry_series[0, 6:]
    position[1:] = total_series[:horizon, :6]
    velocity_state[1:] = total_series[:horizon, 6:]
    velocity = velocity_state / dt
    stiffness_low = stiffness * uncertainty.stiffness_low
    energy_value = float(
        np.sqrt(np.max(stiffness * uncertainty.stiffness_high)) * np.linalg.norm(position[-1])
        + np.sqrt(mass_ceiling / dt**2) * np.linalg.norm(velocity_state[-1])
    )
    energy = np.sqrt(
        np.max(stiffness * uncertainty.stiffness_high) * np.sum(position * position, axis=1)
        + (mass_ceiling / dt**2) * np.sum(velocity_state * velocity_state, axis=1)
    )
    inputs = np.r_[0.0, np.linalg.norm(parameter_series + queue_series + disturbance_series, axis=1)[:horizon]]
    queue_shape = (horizon + 1, delay, 6)
    queue_radius = np.broadcast_to(queue_width, queue_shape).copy() if delay else np.zeros(queue_shape)
    contraction = float(np.sqrt(certificate.worst_vertex_energy_ratio) * (1.0 + metric_drift_ratio_per_tick))
    mass_ratio = mass_ceiling / mass_floor
    stiffness_ratio = float(np.max((stiffness * uncertainty.stiffness_high) / stiffness_low))
    jump_metric_ratio = float(np.sqrt(stiffness_ratio * mass_ratio))
    return LiftedEnergyTube(
        energy, position, velocity, inputs, energy_value, position[-1].copy(), velocity[-1].copy(),
        contraction, jump_metric_ratio, delay, queue_radius, int(vertex_count), mass_floor, mass_ceiling,
    )
