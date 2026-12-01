"""Local pinned 100k-tick production timing probe."""

import json

import numpy as np

from brain.control.engine_limits import engine_limits
from scripts.eval_control_development import ProductionVisits, _histogram_stats
from scripts.eval_control_env_labels import label_scene_block
from scripts.eval_control_modal import POPULATIONS

engine_limits()


def _nominal_grasp(_rng, transform):
    return np.asarray(transform).copy(), np.zeros((6, 6))


def main():
    completed = False
    ProductionVisits._draw_grasp = staticmethod(_nominal_grasp)
    for seed in range(73000, 73008):
        ProductionVisits.episode_ticks = (100000, 100000)
        visits = ProductionVisits(True, drop_every=0, control_cpu=8, refresh_cpu=10)
        try:
            label_scene_block(
                (0, 1, seed, None, True, POPULATIONS["half"], 0, True, 2, True),
                servoj=True, posterior_orientations=True, visit=visits,
                hard_boundaries=True, boundary_role="",
            )
        finally:
            visits.close()
        admitted = [r for r in visits.records if r["admitted"]]
        if not admitted:
            continue
        r = admitted[0]
        out = {
            "seed": seed,
            "ticks": r["ticks"],
            "control_attempts": r["control_attempts"],
            "late_commands": r["late_commands"],
            "deadline_drops": r["deadline_drops"],
            "catchup_repeats": r["catchup_repeats"],
            "max_repeat_burst": r.get("max_repeat_burst"),
            "receiver_repeats": r["receiver_repeats"],
            "termination": r["termination"],
            "protective_stop": r["protective_stop"],
            "late_refreshes": r["late_refreshes"],
            "rejected_refreshes": r["rejected_refreshes"],
            "handoffs": r["handoffs"],
            "timing_maxima_ms": dict(visits.maxima),
            "histogram_percentiles_ms": {
                name: _histogram_stats(hist, visits.maxima[name]) for name, hist in visits.histograms.items()
            },
            "refresh_ms": r["refresh_ms"],
            "servo_uncertainty": r.get("servo_uncertainty"),
            "mean_ticks_per_control_attempt": r["ticks"] / max(1, r["control_attempts"]),
        }
        with open("/tmp/rc_round6/load_timing_current.json", "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))
        completed = True
        break
    if not completed:
        raise SystemExit("no admission in load-timing seeds")


if __name__ == "__main__":
    main()
