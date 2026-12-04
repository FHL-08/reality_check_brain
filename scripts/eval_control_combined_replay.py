"""Small local combined replay for the production servoJ certificate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brain.control.engine_limits import engine_limits


def run_case(name, count, seed, stiffness, damping, delay, min_ticks=240, max_ticks=600, share_controller=False):
    engine_limits()
    from scripts.eval_control_development import ProductionVisits
    from scripts.eval_control_env_labels import label_scene_block
    from scripts.eval_control_modal import POPULATIONS

    def _nominal_grasp(_rng, transform):
        return np.asarray(transform).copy(), np.zeros((6, 6))

    ProductionVisits._draw_grasp = staticmethod(_nominal_grasp)
    ProductionVisits.episode_ticks = (min_ticks, max_ticks)
    visits = ProductionVisits(
        True, drop_every=0, servo_stiffness_scale=np.full(6, stiffness),
        servo_damping_scale=np.full(6, damping), actuator_delay_ticks=delay,
    )
    visits.probe_rejected_hold = True
    visits.share_controller = share_controller
    # Correctness evidence isolates the controller certificate: idealized every-tick
    # control without wall-clock scheduling noise. Deadline behavior is measured
    # separately by the pinned RT probe.
    visits.real_time = False
    try:
        data = label_scene_block(
            (0, count, seed, None, True, POPULATIONS["half"], 0, True, 2, True),
            servoj=True, posterior_orientations=True, visit=visits,
            hard_boundaries=True, boundary_role="",
        )
    finally:
        visits.close()
    contacts = np.asarray(data["collision"], dtype=bool)
    payload = np.asarray(data["payload_collision"], dtype=bool)
    episodes = []
    for record in visits.records:
        episodes.append({
            key: record.get(key) for key in (
                "admitted", "ticks", "termination", "protective_stop", "moving_reject_reason",
                "entry_speed_radps", "travel_rad", "torque_peak_ratio", "receiver_repeats",
                "catchup_repeats", "deadline_drops", "late_commands", "handoffs",
                "rejected_refreshes", "late_refreshes", "servo_uncertainty", "rejection_probe",
                "initial_q", "initial_reference", "lead_ticks", "identification_ticks", "lead_failure_tick",
                "aperture_trace", "aperture_admitted", "closure_command", "admission_rows", "jets_decomposition",
                "moving_witness_excess_max", "moving_witness_violations", "moving_margins",
            )
        })
    return {
        "case": name,
        "plant": {"stiffness": stiffness, "damping": damping, "delay_ticks": delay},
        "attempts": len(visits.records),
        "admitted": sum(bool(row["admitted"]) for row in visits.records),
        "admission": dict(visits.admission),
        "terminations": dict(visits.terminations),
        "labelled_environment_contact_episodes": int(contacts.any(axis=(1, 2)).sum()),
        "labelled_payload_contact_episodes": int(payload.any(axis=1).sum()),
        "labelled_self_collision_episodes": int(np.asarray(data["self_collision"]).sum()),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=62091)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    result = {
        "scope": "local combined production replay; frozen collision margins active; half-closed held payload; contact-boundary sampler",
        "cases": [
            run_case("nominal-held-boundary", args.count, args.seed, 1.0, 1.0, 0, share_controller=args.share),
            run_case("soft-underdamped-delay-held-boundary", args.count, args.seed + 1000, 0.5, 0.5, 2, share_controller=args.share),
        ],
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({case["case"]: {
        "attempts": case["attempts"], "admitted": case["admitted"],
        "admission": case["admission"], "terminations": case["terminations"],
        "environment": case["labelled_environment_contact_episodes"],
        "payload": case["labelled_payload_contact_episodes"],
        "self_collision": case["labelled_self_collision_episodes"],
    } for case in result["cases"]}, indent=2))


if __name__ == "__main__":
    main()
