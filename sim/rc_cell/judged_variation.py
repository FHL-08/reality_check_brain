"""Judged-engine-faithful scene variation + task layouts for the official RC Isaac cell.

Mirrors the organisers' MuJoCo engine (`engine/rc_engine/tasks/variation.py`,
`assets/variation/public.json`, `assets/tasks/*.json`) so demos collected in Isaac Sim
cover the same per-episode distribution the hidden benchmark draws:

  - room: uniform over the 3 SimReady rooms (`real_cell` has no USD asset; reported gap)
  - key light azimuth ±35° about the nominal heading, elevation 55-78°, intensity 0.85-1.15x,
    kelvin 4800-6800, ambient 0.9-1.1x
  - table_tint ±0.06, fixture_shade ±0.06, part_shade ±0.04 (multiplicative)
  - side cameras ±0.015 m pos / ±1.5° rot jitter (wrist is bolted to the arm: no jitter)
  - fixture pose ±0.04 m xy / ±15° yaw about nominal
  - sky (dome HDRI) rotated by 0-3 quarter turns
  - task parts spawn per the public task JSONs (regions, jitter, pose variants, spawn_swap)
  - clutter: 0-2 non-touching kit fasteners from each task's clutter pool

Stream streams use the same PCG64([seed, 0x7661, stream_id]) scheme as the engine so a
collection seed is reproducible. Parts keep SimReady USD geometry but every fastener is
re-bound to uniform grey PLA (`PART_GREY_255`) like the judged printed kit.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sim.rc_cell.rc_isaac_cell import (
    RC_CELL_DIR,
    fixture_local_to_world,
    load_rc_cell_spec,
    rc_seat_world_poses,
    _set_xform,
    _yaw_quat_wxyz,
)
from sim.rc_cell.simready_assets import (
    SIMREADY_FASTENER_MAP,
    lying_bolt_quat_wxyz,
    resolve_fastener_usd,
    spawn_simready_fastener,
    upright_bolt_quat_wxyz,
)

# Streams mirror engine/rc_engine/tasks/variation.py:_STREAMS
_STREAMS = {"instruction": 1, "visual": 2, "fixture": 3, "clutter": 4, "pose": 6, "room": 7}

# assets/variation/public.json
LIGHT_AZIMUTH_JIT_DEG = 35.0
NOMINAL_LIGHT_AZIMUTH = math.degrees(math.atan2(0.15, -0.35))  # ~156.8 deg, same formula as engine
LIGHT_ELEVATION_DEG = (55.0, 78.0)
LIGHT_INTENSITY = (0.85, 1.15)
LIGHT_KELVIN = (4800.0, 6800.0)
AMBIENT_SCALE = (0.9, 1.1)
TABLE_TINT = 0.06
FIXTURE_SHADE = 0.06
PART_SHADE = 0.04
CAMERA_POS_JIT_M = 0.015
CAMERA_ROT_JIT_DEG = 1.5
FIXTURE_XY_JIT_M = 0.04
FIXTURE_YAW_JIT_DEG = 15.0
CLUTTER_MAX = 2

ROOM_DRAW: tuple[str, ...] = ("workshop", "office", "industrial_bay")  # real_cell has no USD (documented gap)

# Uniform grey PLA, matching the judged printed kit (engine fasteners: rgba ~0.60)
PART_GREY_255 = (153, 153, 153)

FIXTURE_NOMINAL_XY = (0.594, 0.009)
FIXTURE_NOMINAL_YAW = math.radians(-90.0)
LEAN_OVER_DEG = (3.0, 8.0)

# Pack a4979fc: spawn pads keep parts inside the safety box's front/right planes
# (engine tasks/tabletop.py SPAWN_X/SPAWN_Y with REFERENCE_ORIGIN (0.66, 0.15)).
_LAYOUT_SHIFT = (FIXTURE_NOMINAL_XY[0] - 0.66, FIXTURE_NOMINAL_XY[1] - 0.15)
SPAWN_X = (0.40 + _LAYOUT_SHIFT[0], 0.95)
SPAWN_Y = (max(-0.60, -0.42 + _LAYOUT_SHIFT[1]), 0.42 + _LAYOUT_SHIFT[1])


def _clamp_spawn_xy(x: float, y: float, margin: float = 0.02) -> tuple[float, float]:
    return (
        min(max(float(x), SPAWN_X[0] + margin), SPAWN_X[1] - margin),
        min(max(float(y), SPAWN_Y[0] + margin), SPAWN_Y[1] - margin),
    )


def _stream(seed: int, name: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 0x7661, _STREAMS[name]])))


def kelvin_rgb(kelvin: float) -> np.ndarray:
    """Black-body RGB (Tanner Helland), normalised to white at 6500 K — same fit as the engine."""

    def raw(k: float) -> np.ndarray:
        t = k / 100.0
        r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
        g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
        b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
        return np.clip(np.array([r, g, b]), 0.0, 255.0)

    return raw(kelvin) / raw(6500.0)


# ---------------------------------------------------------------------------
# Public task definitions (ports of engine/rc_engine/assets/tasks/*.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpawnSpec:
    xy: tuple[float, float]
    jitter: tuple[float, float]
    yaw_deg: float
    yaw_jitter_deg: float
    pose: dict[str, int] = field(default_factory=lambda: {"lying": 1})


@dataclass(frozen=True)
class TaskPartDef:
    name: str
    kit_part: str  # SIMREADY_FASTENER_MAP category (same stems as the judged kit)
    spawn: SpawnSpec


@dataclass(frozen=True)
class GoalDef:
    part: str
    seat: str | None = None  # None => rests `on` another part (washer on a standing bolt)
    pose: str | None = None  # "standing": bolt on its head in a tray seat
    on: str | None = None    # part this one rests on / threads through


@dataclass(frozen=True)
class PublicTaskDef:
    task_id: str
    instruction: str
    parts: tuple[TaskPartDef, ...]
    goals: tuple[GoalDef, ...]
    decoy_parts: tuple[str, ...] = ()  # part names that must stay out of seats
    clutter_pool: tuple[str, ...] = ()
    spawn_swap: bool = False
    ordered: bool = False
    instructions: tuple = ()           # phrasing pool; str or {"text","when"}
    variant_of_seed: dict[int, "PublicTaskDef"] | None = None

    def for_seed(self, seed: int) -> "PublicTaskDef":
        if self.variant_of_seed:
            return self.variant_of_seed[int(seed) % len(self.variant_of_seed)]
        return self


_BOLT_TO_TRAY_BOLT = PublicTaskDef(
    task_id="bolt_to_tray",
    instruction="Pick up the bolt and place it in the tray.",
    instructions=(
        "Pick up the bolt and place it in the tray.",
        "Put the bolt in the tray.",
        "Drop the bolt into the tray.",
        "Move the bolt to the tray.",
        "Place the bolt in the tray.",
        "Pick up the bolt and put it in the tray.",
        "Set the bolt down in the tray.",
        "Carry the bolt over to the tray.",
    ),
    parts=(
        TaskPartDef(
            "bolt",
            "bolt_m30x100",
            SpawnSpec((0.72, -0.22), (0.06, 0.06), 0.0, 180.0, {"lying": 2, "leaning": 1, "standing": 1}),
        ),
    ),
    goals=(GoalDef("bolt", "tray"),),
    clutter_pool=("nut_m12", "nut_m16", "nut_m20", "nut_m24"),
)
_BOLT_TO_TRAY_WASHER = PublicTaskDef(
    task_id="bolt_to_tray",
    instruction="Pick up the washer and place it in the tray.",
    instructions=(
        "Pick up the washer and place it in the tray.",
        "Put the washer in the tray.",
        "Move the washer to the tray.",
        "Place the washer in the tray.",
        "Pick up the washer and put it in the tray.",
        "Drop the washer into the tray.",
        "Set the washer down in the tray.",
        "Carry the washer over to the tray.",
    ),
    parts=(
        TaskPartDef(
            "washer",
            "washer_m33",
            SpawnSpec((0.72, -0.22), (0.06, 0.06), 0.0, 30.0, {"lying": 1}),
        ),
    ),
    goals=(GoalDef("washer", "tray"),),
    clutter_pool=("nut_m12", "nut_m16", "nut_m20", "nut_m24"),
)
BOLT_TO_TRAY = PublicTaskDef(
    task_id="bolt_to_tray",
    instruction="Pick up the bolt and place it in the tray.",
    parts=_BOLT_TO_TRAY_BOLT.parts,
    goals=_BOLT_TO_TRAY_BOLT.goals,
    clutter_pool=_BOLT_TO_TRAY_BOLT.clutter_pool,
    variant_of_seed={0: _BOLT_TO_TRAY_BOLT, 1: _BOLT_TO_TRAY_WASHER},
)

BOLT_AND_NUT_TO_FIXTURE = PublicTaskDef(
    task_id="bolt_and_nut_to_fixture",
    instruction="Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
    instructions=(
        "Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
        "Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
        "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.",
        "Insert the smaller bolt into its hole and seat the nut in its hex pocket.",
        "Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size.",
        "Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.",
        {"text": "Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size.", "when": ["nearest:small_bolt:tray"]},
        "Insert the shorter bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
        "Seat the nut in its hex pocket and the smaller bolt in its hole.",
    ),
    parts=(
        TaskPartDef(
            "small_bolt",
            "bolt_m16x50",
            SpawnSpec((0.70, -0.15), (0.045, 0.028), 0.0, 30.0, {"lying": 7, "leaning": 3}),
        ),
        TaskPartDef(
            "large_bolt",
            "bolt_m24x70",
            SpawnSpec((0.70, -0.34), (0.045, 0.028), 0.0, 30.0, {"lying": 1}),
        ),
        TaskPartDef(
            "nut",
            "nut_m30",
            SpawnSpec((0.87, -0.07), (0.03, 0.04), 0.0, 30.0, {"lying": 7, "on_edge": 3}),
        ),
    ),
    goals=(GoalDef("small_bolt", "bore_m16"), GoalDef("nut", "hex_m30")),
    decoy_parts=("large_bolt",),
    clutter_pool=("washer_m12", "washer_m16", "washer_m20"),
    spawn_swap=True,
)

# ---------------------------------------------------------------------------
# Hidden-task-space coverage (synthetic ids; placements the hidden tasks can draw)
# ---------------------------------------------------------------------------

def _insert_task(tid: str, bolt_name: str, kit: str, seat: str, decoy: TaskPartDef) -> PublicTaskDef:
    size = SIMREADY_FASTENER_MAP[kit]["iso_size"]
    return PublicTaskDef(
        task_id=tid,
        instruction=f"Insert the bolt into the hole that matches its size.",
        instructions=(
            "Insert the bolt into the hole that matches its size.",
            "Put the bolt into its matching hole.",
            "Seat the bolt in the hole it fits.",
            "Pick up the bolt and insert it into its matching hole.",
            "Drop the bolt into the hole that matches its size.",
            {"text": "Insert the bolt nearer the tray into the hole that matches its size.", "when": [f"nearest:{bolt_name}:tray"]},
        ),
        parts=(
            TaskPartDef(bolt_name, kit, SpawnSpec((0.70, -0.16), (0.05, 0.03), 0.0, 45.0, {"lying": 7, "leaning": 3})),
            decoy,
        ),
        goals=(GoalDef(bolt_name, seat),),
        decoy_parts=(decoy.name,),
        clutter_pool=("washer_m12", "washer_m16"),
        spawn_swap=True,
    )

BOLT_M16_TO_BORE = _insert_task(
    "bolt_m16_to_bore", "bolt", "bolt_m16x50", "bore_m16",
    TaskPartDef("decoy_bolt", "bolt_m24x70", SpawnSpec((0.70, -0.34), (0.045, 0.028), 0.0, 30.0, {"lying": 1})),
)
BOLT_M24_TO_BORE = _insert_task(
    "bolt_m24_to_bore", "bolt", "bolt_m24x70", "bore_m24",
    TaskPartDef("decoy_bolt", "bolt_m16x50", SpawnSpec((0.70, -0.34), (0.045, 0.028), 0.0, 30.0, {"lying": 1})),
)
BOLT_M30_TO_BORE = _insert_task(
    "bolt_m30_to_bore", "bolt", "bolt_m30x100", "bore_m30",
    TaskPartDef("decoy_bolt", "bolt_m24x70", SpawnSpec((0.70, -0.34), (0.045, 0.028), 0.0, 30.0, {"lying": 1})),
)


def _hex_task(tid: str, kit: str, seat: str) -> PublicTaskDef:
    return PublicTaskDef(
        task_id=tid,
        instruction="Seat the nut in the hex pocket that matches its size.",
        instructions=(
            "Seat the nut in the hex pocket that matches its size.",
            "Put the nut in its matching hex pocket.",
            "Pick up the nut and seat it in its hex pocket.",
            "Place the nut in the hexagonal pocket it fits.",
            "Set the nut down in its matching hex pocket.",
        ),
        parts=(
            TaskPartDef("nut", kit, SpawnSpec((0.80, -0.10), (0.04, 0.04), 0.0, 60.0, {"lying": 7, "on_edge": 3})),
            TaskPartDef("decoy_nut", "nut_m24" if kit != "nut_m24" else "nut_m36",
                        SpawnSpec((0.70, -0.32), (0.045, 0.028), 0.0, 45.0, {"lying": 1})),
        ),
        goals=(GoalDef("nut", seat),),
        decoy_parts=("decoy_nut",),
        clutter_pool=("washer_m12", "washer_m16"),
    )

NUT_M24_TO_HEX = _hex_task("nut_m24_to_hex", "nut_m24", "hex_m24")
NUT_M30_TO_HEX = _hex_task("nut_m30_to_hex", "nut_m30", "hex_m30")
NUT_M36_TO_HEX = _hex_task("nut_m36_to_hex", "nut_m36", "hex_m36")

WASHER_TO_HOLE = PublicTaskDef(
    task_id="washer_to_hole",
    instruction="Place the washer flat over the hole that matches its size.",
    instructions=(
        "Place the washer flat over the hole that matches its size.",
        "Put the washer over its matching hole.",
        "Lay the washer flat on top of the hole it fits.",
        "Pick up the washer and place it over its matching hole.",
        "Set the washer over the hole that matches its size.",
    ),
    parts=(
        TaskPartDef("washer", "washer_m33", SpawnSpec((0.74, -0.20), (0.05, 0.04), 0.0, 45.0, {"lying": 1})),
        TaskPartDef("decoy_nut", "nut_m30", SpawnSpec((0.70, -0.36), (0.045, 0.028), 0.0, 45.0, {"lying": 1})),
    ),
    goals=(GoalDef("washer", "bore_m30"),),
    decoy_parts=("decoy_nut",),
    clutter_pool=("washer_m12",),
)

WASHER_ON_BOLT = PublicTaskDef(
    task_id="washer_on_bolt",
    instruction="Slide the washer over the standing bolt.",
    instructions=(
        "Slide the washer over the standing bolt.",
        "Put the washer onto the standing bolt.",
        "Place the washer over the bolt that is standing upright.",
        "Pick up the washer and lower it over the standing bolt.",
        "Drop the washer over the standing bolt.",
    ),
    parts=(
        TaskPartDef("bolt", "bolt_m16x50", SpawnSpec((0.70, -0.15), (0.04, 0.03), 0.0, 45.0, {"standing": 1})),
        TaskPartDef("washer", "washer_m33", SpawnSpec((0.84, -0.10), (0.04, 0.04), 0.0, 60.0, {"lying": 1})),
    ),
    goals=(GoalDef("washer", None, None, "bolt"),),
    clutter_pool=("washer_m12", "nut_m24"),
)

BOLT_THROUGH_WASHER = PublicTaskDef(
    task_id="bolt_through_washer",
    instruction="Place the washer over the hole, then insert the bolt through the washer into the hole.",
    instructions=(
        "Place the washer over the hole, then insert the bolt through the washer into the hole.",
        "Set the washer on the hole and put the bolt through the washer into the hole.",
        "Lay the washer over its hole and insert the bolt through it.",
        "Put the washer over the hole and then insert the bolt through the washer.",
        "Insert the bolt into the hole through the washer that lies over it.",
    ),
    parts=(
        TaskPartDef("bolt", "bolt_m16x50", SpawnSpec((0.70, -0.15), (0.045, 0.028), 0.0, 30.0, {"lying": 7, "leaning": 3})),
        TaskPartDef("washer", "washer_m16", SpawnSpec((0.70, -0.34), (0.045, 0.028), 0.0, 45.0, {"lying": 1})),
    ),
    goals=(GoalDef("washer", "bore_m16"), GoalDef("bolt", "bore_m16", None, "washer")),
    ordered=True,
    clutter_pool=("washer_m12", "nut_m24"),
)

BOLT_STANDING_IN_TRAY = PublicTaskDef(
    task_id="bolt_standing_in_tray",
    instruction="Stand the bolt on its head inside the tray.",
    instructions=(
        "Stand the bolt on its head inside the tray.",
        "Put the bolt standing upright in the tray.",
        "Set the bolt on its head in the tray.",
        "Place the bolt head-down standing in the tray.",
        "Leave the bolt standing on its head in the tray.",
    ),
    parts=(
        TaskPartDef("bolt", "bolt_m16x50", SpawnSpec((0.72, -0.22), (0.06, 0.06), 0.0, 180.0, {"lying": 3, "leaning": 1})),
    ),
    goals=(GoalDef("bolt", "tray", "standing"),),
    clutter_pool=("nut_m12", "washer_m16"),
)

BOLT_AND_WASHER_TO_TRAY = PublicTaskDef(
    task_id="bolt_and_washer_to_tray",
    instruction="Move the bolt and the washer into the tray.",
    instructions=(
        "Move the bolt and the washer into the tray.",
        "Put the bolt and the washer in the tray.",
        "Place both the bolt and the washer into the tray.",
        "Drop the washer and the bolt into the tray.",
        "Carry the washer and the bolt over to the tray.",
    ),
    parts=(
        TaskPartDef("bolt", "bolt_m24x70", SpawnSpec((0.70, -0.15), (0.045, 0.03), 0.0, 60.0, {"lying": 3, "leaning": 1})),
        TaskPartDef("washer", "washer_m33", SpawnSpec((0.86, -0.08), (0.04, 0.04), 0.0, 60.0, {"lying": 1})),
    ),
    goals=(GoalDef("bolt", "tray"), GoalDef("washer", "tray")),
    clutter_pool=("nut_m12", "nut_m24"),
)

PUBLIC_TASKS: dict[str, PublicTaskDef] = {
    "bolt_to_tray": BOLT_TO_TRAY,
    "bolt_and_nut_to_fixture": BOLT_AND_NUT_TO_FIXTURE,
    "bolt_m16_to_bore": BOLT_M16_TO_BORE,
    "bolt_m24_to_bore": BOLT_M24_TO_BORE,
    "bolt_m30_to_bore": BOLT_M30_TO_BORE,
    "nut_m24_to_hex": NUT_M24_TO_HEX,
    "nut_m30_to_hex": NUT_M30_TO_HEX,
    "nut_m36_to_hex": NUT_M36_TO_HEX,
    "washer_to_hole": WASHER_TO_HOLE,
    "washer_on_bolt": WASHER_ON_BOLT,
    "bolt_through_washer": BOLT_THROUGH_WASHER,
    "bolt_standing_in_tray": BOLT_STANDING_IN_TRAY,
    "bolt_and_washer_to_tray": BOLT_AND_WASHER_TO_TRAY,
}


# ---------------------------------------------------------------------------
# Per-episode draw dataclass
# ---------------------------------------------------------------------------


@dataclass
class EpisodeDraw:
    seed: int
    room: str
    light_dir: np.ndarray
    light_rgb: np.ndarray
    ambient_scale: float
    table_tint: np.ndarray
    fixture_shade: np.ndarray
    part_shade: np.ndarray
    cam_offset: dict[str, tuple[np.ndarray, np.ndarray]]
    sky_turns: int
    fixture_xy: tuple[float, float]
    fixture_yaw: float
    task: PublicTaskDef
    instruction: str
    spawns: list[dict[str, Any]]  # [{name, kit_part, pose, xy, yaw_rad, item_name}]
    clutter: list[dict[str, Any]]


_NEAREST_MARGIN = 0.03


def _check_instr_condition(cond: str, scene: dict[str, tuple[str, tuple[float, float]]],
                           tray_xy: tuple[float, float]) -> bool:
    """Mirror of variation.check_conditions: 'nearest:<part>:<tray|robot>'."""
    kind, name, *rest = cond.split(":")
    if name not in scene or kind != "nearest":
        return False
    pshape, xy = scene[name]
    ref = tray_xy if (rest and rest[0] == "tray") else (0.0, 0.0)
    mine = math.hypot(xy[0] - ref[0], xy[1] - ref[1])
    for n, (oshape, oxy) in scene.items():
        if n != name and oshape == pshape and math.hypot(oxy[0] - ref[0], oxy[1] - ref[1]) < mine + _NEAREST_MARGIN:
            return False
    return True


def _choose_instruction(seed: int, task: PublicTaskDef, spawns: list[dict[str, Any]],
                        fixture_xy: tuple[float, float], fixture_yaw: float) -> str:
    pool = task.instructions or (task.instruction,)
    spec = load_rc_cell_spec()[1]
    tray = spec["tray"]
    tx = 0.5 * (float(tray["inner_x"][0]) + float(tray["inner_x"][1]))
    ty = 0.5 * (float(tray["inner_y"][0]) + float(tray["inner_y"][1]))
    tray_xy = fixture_local_to_world((tx, ty, 0.0), fixture_xy, fixture_yaw)[:2]
    scene = {
        s["name"]: (SIMREADY_FASTENER_MAP[s["kit_part"]]["kind"], (float(s["xy"][0]), float(s["xy"][1])))
        for s in spawns
    }
    rng = _stream(seed, "instruction")
    for i in rng.permutation(len(pool)):
        entry = pool[int(i)]
        text, when = (entry, ()) if isinstance(entry, str) else (entry["text"], tuple(entry.get("when", ())))
        if all(_check_instr_condition(c, scene, tray_xy) for c in when):
            return str(text)
    first = pool[0]
    return str(first if isinstance(first, str) else first["text"])


def draw_episode(seed: int, task_id: str) -> EpisodeDraw:
    """Draw one judged 'public' episode for `task_id` at `seed`."""
    task = PUBLIC_TASKS[task_id].for_seed(seed)

    rng_vis = _stream(seed, "visual")
    az = math.radians(NOMINAL_LIGHT_AZIMUTH + float(rng_vis.uniform(-LIGHT_AZIMUTH_JIT_DEG, LIGHT_AZIMUTH_JIT_DEG)))
    el = math.radians(float(rng_vis.uniform(*LIGHT_ELEVATION_DEG)))
    light_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)])
    light_rgb = float(rng_vis.uniform(*LIGHT_INTENSITY)) * kelvin_rgb(float(rng_vis.uniform(*LIGHT_KELVIN)))
    ambient = float(rng_vis.uniform(*AMBIENT_SCALE))
    table_tint = 1.0 + rng_vis.uniform(-TABLE_TINT, TABLE_TINT, 3)
    fixture_shade = (1.0 + float(rng_vis.uniform(-FIXTURE_SHADE, FIXTURE_SHADE))) + rng_vis.uniform(
        -FIXTURE_SHADE / 3, FIXTURE_SHADE / 3, 3
    )
    part_shade = (1.0 + float(rng_vis.uniform(-PART_SHADE, PART_SHADE))) + rng_vis.uniform(
        -PART_SHADE / 3, PART_SHADE / 3, 3
    )
    cam_offset = {
        cam: (
            rng_vis.uniform(-CAMERA_POS_JIT_M, CAMERA_POS_JIT_M, 3),
            np.radians(rng_vis.uniform(-CAMERA_ROT_JIT_DEG, CAMERA_ROT_JIT_DEG, 3)),
        )
        for cam in ("left", "right")
    }
    sky_turns = int(rng_vis.integers(0, 4))

    room = ROOM_DRAW[int(_stream(seed, "room").integers(0, len(ROOM_DRAW)))]

    rng_fix = _stream(seed, "fixture")
    dx, dy = rng_fix.uniform(-FIXTURE_XY_JIT_M, FIXTURE_XY_JIT_M, 2)
    fixture_xy = (FIXTURE_NOMINAL_XY[0] + float(dx), FIXTURE_NOMINAL_XY[1] + float(dy))
    fixture_yaw = FIXTURE_NOMINAL_YAW + math.radians(float(rng_fix.uniform(-FIXTURE_YAW_JIT_DEG, FIXTURE_YAW_JIT_DEG)))

    rng_pose = _stream(seed, "pose")
    parts = list(task.parts)
    if task.spawn_swap and len(parts) >= 2 and int(seed) % 2 == 1:
        a, b = parts[0], parts[1]
        parts[0] = TaskPartDef(a.name, a.kit_part, b.spawn)
        parts[1] = TaskPartDef(b.name, b.kit_part, a.spawn)

    spawns: list[dict[str, Any]] = []
    for i, p in enumerate(parts):
        sx = p.spawn.xy[0] + float(rng_pose.uniform(-p.spawn.jitter[0], p.spawn.jitter[0]))
        sy = p.spawn.xy[1] + float(rng_pose.uniform(-p.spawn.jitter[1], p.spawn.jitter[1]))
        sx, sy = _clamp_spawn_xy(sx, sy)
        yaw_deg = p.spawn.yaw_deg + float(rng_pose.uniform(-p.spawn.yaw_jitter_deg, p.spawn.yaw_jitter_deg))
        kinds = list(p.spawn.pose.keys())
        weights = np.array([p.spawn.pose[k] for k in kinds], dtype=np.float64)
        pose = kinds[int(rng_pose.choice(len(kinds), p=weights / weights.sum()))]
        lean_deg = float(rng_pose.uniform(*LEAN_OVER_DEG)) if pose == "leaning" else 0.0
        spawns.append(
            {
                "name": p.name,
                "kit_part": p.kit_part,
                "pose": pose,
                "xy": (sx, sy),
                "yaw_deg": yaw_deg,
                "lean_deg": lean_deg,
                "item_name": f"{p.kit_part}_{i:02d}",
            }
        )

    clutter: list[dict[str, Any]] = []
    if task.clutter_pool:
        rng_cl = _stream(seed, "clutter")
        n_cl = int(rng_cl.integers(0, CLUTTER_MAX + 1))
        # Clutter lands on the parts' side of the fixture (-y), clear of the parts
        placed = [(s["xy"][0], s["xy"][1]) for s in spawns]
        tries = 0
        while len(clutter) < n_cl and tries < 40:
            tries += 1
            cx = float(rng_cl.uniform(0.42, 0.95))
            cy = float(rng_cl.uniform(-0.42, -0.10))
            cx, cy = _clamp_spawn_xy(cx, cy)
            if any(math.hypot(cx - px, cy - py) < 0.09 for px, py in placed):
                continue
            placed.append((cx, cy))
            kit = task.clutter_pool[int(rng_cl.integers(0, len(task.clutter_pool)))]
            clutter.append(
                {
                    "name": f"clutter{len(clutter)}",
                    "kit_part": kit,
                    "pose": "lying",
                    "xy": (cx, cy),
                    "yaw_deg": float(rng_cl.uniform(0.0, 180.0)),
                    "lean_deg": 0.0,
                    "item_name": f"{kit}_cl{len(clutter)}",
                }
            )

    return EpisodeDraw(
        seed=int(seed),
        room=room,
        light_dir=light_dir,
        light_rgb=light_rgb,
        ambient_scale=ambient,
        table_tint=table_tint,
        fixture_shade=fixture_shade,
        part_shade=part_shade,
        cam_offset=cam_offset,
        sky_turns=sky_turns,
        fixture_xy=fixture_xy,
        fixture_yaw=fixture_yaw,
        task=task,
        instruction=_choose_instruction(seed, task, spawns, fixture_xy, fixture_yaw),
        spawns=spawns,
        clutter=clutter,
    )


# ---------------------------------------------------------------------------
# Isaac scene application
# ---------------------------------------------------------------------------


def spawn_pose_transform(
    spec: dict[str, Any],
    fixture_xy: tuple[float, float],
    fixture_yaw_rad: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """World (pos, quat_wxyz) for a spawned part, matching the engine's START_POSES."""
    kit = spec["kit_part"]
    kind = SIMREADY_FASTENER_MAP[kit]["kind"]
    pose = spec["pose"]
    x, y = spec["xy"]
    yaw = math.radians(float(spec["yaw_deg"]))
    rhh = float(SIMREADY_FASTENER_MAP[kit]["resting_half_height_m"])

    if kind == "bolt":
        head_h = float(SIMREADY_FASTENER_MAP[kit]["head_height_m"])
        if pose == "standing":
            # SimReady bolt: head occupies z<0 under the origin, shank +Z — upright quat IS head-down.
            return (x, y, head_h + 0.002), upright_bolt_quat_wxyz(yaw)
        if pose == "leaning":
            # On its head tilted past tip-over so the shank top leans toward the fixture's -y face.
            # Block -y face is at world y = fy - 0.123 (local +x -> world -y, block local x up to 123 mm).
            from scipy.spatial.transform import Rotation

            face_y = fixture_xy[1] - 0.123
            tilt = math.radians(24.0) + math.radians(float(spec["lean_deg"]))
            hy = face_y - 0.010 - math.sin(tilt) * head_h
            lx = fixture_xy[0] - 0.02 + (x - 0.72)
            rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", -tilt)
            qx, qy, qz, qw = rot.as_quat()
            return (lx, hy, head_h * math.cos(tilt) + 0.004), (float(qw), float(qx), float(qy), float(qz))
        # lying
        q = lying_bolt_quat_wxyz(yaw)
        return (x, y, rhh + 0.002), q
    if kind == "nut" and pose == "on_edge":
        # Nut on one side flat: axis horizontal along spawn yaw (rotate 90 deg about X then yaw about Z)
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_euler("ZX", [yaw, math.pi / 2.0])
        qx, qy, qz, qw = rot.as_quat()
        flats = float(SIMREADY_FASTENER_MAP[kit].get("flats_m", 0.036))
        return (x, y, flats / 2.0 + 0.002), (float(qw), float(qx), float(qy), float(qz))
    # nut/washer lying flat
    return (x, y, rhh + 0.002), _yaw_quat_wxyz(yaw)


def bind_grey_pla(stage: Any, prim_path: str, shade_rgb: np.ndarray | None = None) -> None:
    """Force a uniform matte grey PLA look over a referenced SimReady fastener prim (stronger than the
    package's own material variants)."""
    from pxr import UsdGeom, UsdShade

    from sim.materials import bind_material, preview_material

    shade = np.ones(3) if shade_rgb is None else np.asarray(shade_rgb, dtype=np.float64)
    rgb = tuple(int(np.clip(c, 0.0, 1.6) * v) for c, v in zip(shade, PART_GREY_255))
    mat_path = "/World/Looks/GreyPLA"
    mat = preview_material(stage, mat_path, rgb, roughness=0.55, metallic=0.0, specular=0.25)
    target = stage.GetPrimAtPath(prim_path)
    UsdShade.MaterialBindingAPI.Apply(target).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def clear_prims_under(stage: Any, root_path: str) -> None:
    prim = stage.GetPrimAtPath(root_path)
    if prim and prim.IsValid():
        stage.RemovePrim(root_path)


def apply_episode_draw(
    stage: Any,
    scene: dict[str, Any],
    draw: EpisodeDraw,
    *,
    simready_root: Path | None,
) -> dict[str, Any]:
    """Re-randomise a built official RC scene in place for one episode.

    Returns updated scene info (new seats/items/fixture pose). Caller must have built the scene via
    `build_official_rc_isaac_scene`; task parts are spawned under /World/Items/Episode (removed on the
    next call).
    """
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    from sim.materials import preview_material

    # 1. Room switch (remove + re-mount the drawn room)
    from sim.rc_cell.rc_isaac_cell import _mount_rc_simready_room

    room_path = _mount_rc_simready_room(stage, draw.room, simready_root)

    # 2. Lighting: key direction/intensity/kelvin + ambient via dome
    key = stage.GetPrimAtPath("/World/Lights/KeyLight")
    if key and key.IsValid():
        dl = UsdLux.DistantLight(key)
        dl.CreateIntensityAttr(2200.0 * float(np.mean(draw.light_rgb)) / 1.0)
        rgb = (draw.light_rgb / max(float(draw.light_rgb.max()), 1e-6)).tolist()
        dl.CreateColorAttr(Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2])))
        # DistantLight emits along its local -Z; align -Z to the drawn light direction.
        from scipy.spatial.transform import Rotation

        d = np.asarray(draw.light_dir, dtype=np.float64)
        d = d / np.linalg.norm(d)
        R, _ = Rotation.align_vectors([d], [[0.0, 0.0, -1.0]])
        qx, qy, qz, qw = R.as_quat()
        xf = UsdGeom.Xformable(key)
        xf.ClearXformOpOrder()
        xf.AddOrientOp().Set(Gf.Quatf(float(qw), Gf.Vec3f(float(qx), float(qy), float(qz))))
    dome = stage.GetPrimAtPath("/World/Lights/SkyDome")
    if dome and dome.IsValid():
        dl = UsdLux.DomeLight(dome)
        dl.CreateIntensityAttr(1400.0 * draw.ambient_scale)
        xf = UsdGeom.Xformable(dome)
        xf.ClearXformOpOrder()
        xf.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, 90.0 * draw.sky_turns))

    # 3. Tint draws: table top texture brightness (UsdUVTexture.scale), fixture shade, uniform part shade
    from pxr import Sdf

    tex_shader = stage.GetPrimAtPath("/World/Looks/TableTopWood/DiffuseTex")
    if tex_shader and tex_shader.IsValid():
        sh = UsdShade.Shader(tex_shader)
        tint = np.clip(draw.table_tint, 0.0, 2.0).tolist()
        sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
        )
    fix_prim = stage.GetPrimAtPath("/World/Looks/FixtureCyan/Shader")
    if fix_prim and fix_prim.IsValid():
        sh = UsdShade.Shader(fix_prim)
        inp = sh.GetInput("diffuse_color_constant")
        if inp:
            if not hasattr(apply_episode_draw, "_fix_nominal"):
                apply_episode_draw._fix_nominal = np.array(list(inp.Get() or [0.0, 0.82, 0.87]), dtype=np.float64)
            new = np.clip(apply_episode_draw._fix_nominal * draw.fixture_shade, 0.0, 1.5)
            inp.Set(Gf.Vec3f(float(new[0]), float(new[1]), float(new[2])))

    # 4. Fixture pose draw (shift fixture xform + recompute seats)
    fix_prim = stage.GetPrimAtPath("/World/Items/Competition/FixturePlate")
    if fix_prim and fix_prim.IsValid():
        _set_xform(fix_prim, (draw.fixture_xy[0], draw.fixture_xy[1], 0.0), _yaw_quat_wxyz(draw.fixture_yaw))
    _, fixture_spec = load_rc_cell_spec()
    seats = rc_seat_world_poses(fixture_spec, draw.fixture_xy, draw.fixture_yaw)

    # 5. Side camera jitter (wrist rides the arm: untouched)
    cell, _ = load_rc_cell_spec()
    for key, prim_name in (("left", "LeftCam"), ("right", "RightCam")):
        cam_prim = stage.GetPrimAtPath(f"/World/Cameras/{prim_name}")
        if not cam_prim or not cam_prim.IsValid():
            continue
        cc = cell["cameras"][key]
        dpos, drot = draw.cam_offset[key]
        pos_w = [
            float(cc["pos"][0]) + float(dpos[0]),
            float(cc["pos"][1]) + float(dpos[1]),
            float(cc["pos"][2]) + float(scene["base_z"]) + float(dpos[2]),
        ]
        from scipy.spatial.transform import Rotation

        from sim.rc_cell.rc_isaac_cell import _xyaxes_to_quat_wxyz

        q0 = _xyaxes_to_quat_wxyz(cc["xyaxes"])
        dR = Rotation.from_rotvec(drot)
        qj = (dR * Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]])).as_quat()
        _set_xform(cam_prim, pos_w, (float(qj[3]), float(qj[0]), float(qj[1]), float(qj[2])))

    # 6. Clear previous episode parts, spawn this episode's task parts + clutter in grey PLA
    clear_prims_under(stage, "/World/Items/Episode")
    items: dict[str, str] = {}
    for spec in [*draw.spawns, *draw.clutter]:
        kit = spec["kit_part"]
        usd = resolve_fastener_usd(kit, simready_root=simready_root)
        if usd is None:
            continue
        pos, quat = spawn_pose_transform(spec, draw.fixture_xy, draw.fixture_yaw)
        p_path = f"/World/Items/Episode/{spec['item_name']}"
        spawn_simready_fastener(stage, p_path, usd, pos, quat, mass_kg=float(SIMREADY_FASTENER_MAP[kit]["mass_kg"]))
        bind_grey_pla(stage, p_path, draw.part_shade)
        items[spec["item_name"]] = p_path

    # 7. Deactivate the smoke-scene's fixed parts (rendering + physics) so episodes only carry
    # the task's judged part set; fixture_plate and toolbox stay.
    for name, ppath in scene.get("items", {}).items():
        if name == "fixture_plate":
            continue
        prim = stage.GetPrimAtPath(ppath)
        if prim and prim.IsValid() and prim.IsActive():
            prim.SetActive(False)

    scene = dict(scene)
    scene["items"] = {**{k: v for k, v in scene.get("items", {}).items() if k == "fixture_plate"}, **items}
    scene["seats"] = seats
    scene["fixture_xy"] = draw.fixture_xy
    scene["fixture_yaw_rad"] = draw.fixture_yaw
    scene["room_path"] = room_path
    scene["room_name"] = draw.room
    return scene
