"""Scorer-only comparison of perceived instances and bindings against simulator truth.

This module is evaluation infrastructure, not runtime control. It is the only symskill layer that
may join perceived opaque instance IDs to truth instance names. Runtime planner/control code must
not import it.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def _parts(scene):
    return [o for o in scene.objects if o.id != "fixture"]


def score_initial_discovery(sim, position_tolerance: float = 0.05, existence_threshold: float = 0.5):
    """Score the first completed camera scene against the initial truth scene.

    Returns `(metrics, truth_scene)`. The truth scene is retained only so binding correctness can be
    scored against the same pre-manipulation state.
    """
    perceived_scene = sim.scene()
    truth_scene = sim.truth()
    truth = _parts(truth_scene)
    perceived = [o for o in _parts(perceived_scene)
                 if float(getattr(o, "existence_probability", 1.0)) >= existence_threshold]
    cost = np.full((len(perceived), len(truth)), 1000.0)
    for i, perc in enumerate(perceived):
        Tp = perc.pose.to_matrix()
        for j, tru in enumerate(truth):
            Tt = tru.pose.to_matrix()
            if perc.type_id == tru.type_id:
                cost[i, j] = float(np.linalg.norm(Tp[:3, 3] - Tt[:3, 3]))
    rows, cols = linear_sum_assignment(cost) if len(perceived) and len(truth) else ([], [])
    matches = []
    for i, j in zip(rows, cols, strict=True):
        if cost[i, j] <= position_tolerance:
            matches.append({
                "truth_id": truth[j].id, "perceived_id": perceived[i].id,
                "class": truth[j].type_id, "position_error_m": float(cost[i, j]),
            })
    matched_truth = {m["truth_id"] for m in matches}
    matched_perceived = {m["perceived_id"] for m in matches}
    metrics = {
        "truth_count": len(truth),
        "perceived_count": len(perceived),
        "matched_count": len(matches),
        "recall": len(matches) / len(truth) if truth else 1.0,
        "precision": len(matches) / len(perceived) if perceived else (1.0 if not truth else 0.0),
        "position_tolerance_m": float(position_tolerance),
        "existence_threshold": float(existence_threshold),
        "matches": matches,
        "missed_truth_ids": [o.id for o in truth if o.id not in matched_truth],
        "false_positive_ids": [o.id for o in perceived if o.id not in matched_perceived],
        "perceived_instances": [{
            "perceived_id": o.id, "class": o.type_id,
            "existence": float(getattr(o, "existence_probability", 1.0)),
            "position": o.pose.to_matrix()[:3, 3].tolist(),
            "class_distribution": dict(getattr(o, "class_distribution", {}) or {}),
        } for o in perceived],
    }
    return metrics, truth_scene


def score_binding_correctness(bindings, truth_scene, task, position_tolerance: float = 0.05) -> dict:
    """Score first binding per public goal against the truth instance named by the scorer-side goal."""
    truth_by_id = {o.id: o for o in _parts(truth_scene)}
    first = {}
    for binding in bindings or []:
        index = int(binding.get("goal_index", -1))
        if index not in first:
            first[index] = binding
    rows = []
    correct = 0
    for index, goal in enumerate(task.goals):
        binding = first.get(index)
        truth = truth_by_id.get(goal.part)
        row = {"goal_index": index, "truth_part": goal.part, "seat": goal.seat,
               "bound_object_id": None if binding is None else binding.get("object_id"),
               "correct": False, "position_error_m": math.inf}
        if binding is not None and truth is not None and binding.get("object_pose") is not None:
            perceived_pose = np.asarray(binding["object_pose"], dtype=np.float64)
            truth_pose = truth.pose.to_matrix()
            error = float(np.linalg.norm(perceived_pose[:3, 3] - truth_pose[:3, 3]))
            row["position_error_m"] = error
            row["correct"] = bool(error <= position_tolerance
                                  and binding.get("target_class") == truth.type_id)
        correct += int(row["correct"])
        rows.append(row)
    total = len(rows)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 1.0,
            "position_tolerance_m": float(position_tolerance), "goals": rows}
