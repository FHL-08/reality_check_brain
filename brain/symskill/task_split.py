"""TRAIN/HELDOUT split of the allowed task specs — data, not a vocabulary.

TRAIN: engine bolt_to_tray.json; tier_s1..s9; tier_a (a1..a4); tier_d1 (jm_01..jm_04);
tier_b/b1_large_bolt_to_fixture, tier_b/b2_nut_size_to_pocket; tier_c/c3_hard_pose_m30_bolt,
tier_c/c4_on_edge_nut_m36. HELDOUT: every other allowed spec — demos are never generated on it.
Train seeds start at 0; held-out evaluation uses seeds >= 1000.
"""
from __future__ import annotations

import re
from pathlib import Path

from brain.symskill.cell import allowed_task_specs

_TRAIN_TIER_RE = re.compile(r"^tier_s[1-9]$")


def split() -> tuple[list[Path], list[Path]]:
    train, heldout = [], []
    for spec in allowed_task_specs():
        tier = spec.parent.name
        name = spec.name
        is_train = False
        if tier == "tasks":  # engine's own tasks dir
            is_train = name == "bolt_to_tray.json"
        elif _TRAIN_TIER_RE.match(tier):
            is_train = True
        elif tier == "tier_a" and re.match(r"^a[1-4]", name):
            is_train = True
        elif tier == "tier_d1" and re.match(r"^jm_0[1-4]", name):
            is_train = True
        elif tier == "tier_b" and name in ("b1_large_bolt_to_fixture.json", "b2_nut_size_to_pocket.json"):
            is_train = True
        elif tier == "tier_c" and name in ("c3_hard_pose_m30_bolt.json", "c4_on_edge_nut_m36.json"):
            is_train = True
        (train if is_train else heldout).append(spec)
    return sorted(train), sorted(heldout)


def train_specs() -> list[Path]:
    return split()[0]


def heldout_specs() -> list[Path]:
    return split()[1]
