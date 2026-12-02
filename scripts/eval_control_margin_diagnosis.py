"""Decompose frozen Γ_env margins on saved contact-boundary servoJ replays."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from brain.control.servo_safety import ServoSafety
from scripts.eval_control_env_labels import _ranked_parts, environment_arrays, saved_scene


def _jets(model, q, context, width, radius):
    return model.jets(q, context, width, radius)


def diagnose(records: Path, output: Path | None = None, chart_width: float = 0.0015) -> dict:
    with np.load(records) as data:
        q_path = np.asarray(data["path"], dtype=float)
        opening = np.asarray(data["opening"], dtype=float)
        scene_features, _hits = environment_arrays(data)
        contact = np.asarray(data["collision"], dtype=bool)
        object_types = np.array([0, 1, *range(2, len(contact[0, :, 0]))])
        law = ServoSafety(Path("brain/control/models/unladen/env.pt"), Path("brain/control/models/unladen/sca.pt"))
        from brain.control.engine_limits import engine_limits

        engine_limits()
        from rc_engine.tasks.tabletop import KIT

        parts = _ranked_parts(KIT, int(data["kit_rank"]), int(data["copies_per_type"]))
        groups = contact.shape[2]
        rows = []
        width = np.full(6, chart_width)
        for trial in range(len(q_path)):
            scene = saved_scene(scene_features[trial], object_types)
            part_iter = iter(parts)
            scene = replace(scene, objects=tuple(
                obj if obj.type_id == "fixture" else replace(obj, catalogue_id=next(part_iter).part_id)
                for obj in scene.objects
            ))
            measured = float(opening[trial, 0])
            lo, hi = (float(v.item()) for v in law.support["env"]["aperture"])
            aperture_radius = min(0.01, measured - lo, hi - measured)
            bound = law.bind(scene, frozenset(), None, measured, aperture_radius)
            _kind, context, total_radius, _uncertainty, role_cut = next(item for item in bound.context if item[0] == "env")
            model = law.models["env"]
            aperture_weight = np.abs(model.net.first.weight.detach().numpy()[:, -1]) * aperture_radius
            pose_radius = total_radius - aperture_weight
            first = model.net.first.weight.detach().numpy()
            first_bias = model.net.first.bias.detach().numpy()
            out_w = model.net.last.weight.detach().numpy().ravel()
            output_bias = float(model.net.last.bias.item())
            joint = q_path[trial]
            joint_hidden = (
                np.sin(joint) @ first[:, :6].T + np.cos(joint) @ first[:, 6:12].T + first_bias
            )
            context_hidden = context @ first[:, 12:].T

            def forward(hidden, weight=out_w, bias=output_bias):
                return (np.tanh(hidden) @ weight + bias).min(axis=0)

            hidden = joint_hidden[:, None, :] + context_hidden[None, :, :]
            raw = forward(hidden)
            pose_hidden = hidden - np.sign(out_w) * pose_radius[None, :, :]
            pose = forward(pose_hidden)
            full_hidden = hidden - np.sign(out_w) * total_radius[None, :, :]
            full = forward(full_hidden)
            jets = _jets(model, q_path[trial, :1].repeat(len(context), axis=0), context,
                         np.tile(width, (len(context), 1)), total_radius)
            remainder = 0.5 * np.einsum("i,nij,j->n", width, jets.hessians, width)
            final = full - role_cut - remainder
            selected = int(np.argmin(final))
            flat_contact = contact[trial].reshape(-1)
            for pair in range(len(final)):
                rows.append({
                    "trial": trial,
                    "object": pair // groups,
                    "role": pair % groups,
                    "contact": bool(contact[trial].any()),
                    "selected_pair_contact": bool(flat_contact[pair]),
                    "boundary_minimizer": pair == selected,
                    "raw": float(raw[pair]),
                    "pose_deduction": float(raw[pair] - pose[pair]),
                    "aperture_deduction": float(pose[pair] - full[pair]),
                    "after_pose_aperture": float(full[pair]),
                    "role_cut": float(role_cut[pair]),
                    "aperture_radius": float(aperture_radius),
                    "chart_remainder": float(remainder[pair]),
                    "final": float(final[pair]),
                    "self_collision": bool(data["self_collision"][trial]),
                })
    clean = [row["final"] for row in rows if not row["selected_pair_contact"]]
    contact = [row["final"] for row in rows if row["selected_pair_contact"]]
    result = {
        "records": str(records),
        "trials": len(rows),
        "chart_width": chart_width,
        "rows": rows,
        "selected_pair_contacts": len(contact),
        "clean_final_min_max": [min(clean, default=None), max(clean, default=None)],
        "contact_final_min_max": [min(contact, default=None), max(contact, default=None)],
        "component_medians": {
            name: float(np.median([row[name] for row in rows]))
            for name in ("raw", "pose_deduction", "aperture_deduction", "role_cut", "chart_remainder", "final")
        },
    }
    if output is not None:
        output.write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chart-width", type=float, default=0.0015)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.records, args.output, args.chart_width), indent=2))


if __name__ == "__main__":
    main()
