"""Parameter-dependent mechanical-energy certificate for the implicit servoJ plant."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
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
