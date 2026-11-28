"""Per-run Competition Domain Randomizer and Finished-Scene Goal Image Renderer.

Randomizes every variable specified by the official UR12e + Robotiq 2F-140 fastener-seating challenge:
- Part positions (scattered across the tabletop clear of the randomized fixture footprint)
- Part & fixture materials/colors (metals + matte 3D-printed PLA/PETG colors)
- Mat/tabletop surface color & room lighting palette
- Fixture 6D pose (shifted across reachable workspace + rotated up to ±35 deg)
- Overhead camera pose jitter (±8 cm translation, ±6 deg roll/pitch/yaw)

Also provides `render_goal_scene(...)`, which renders a genuine RGB picture of the finished scene
with target fasteners physically seated in the fixture's tray, cylindrical holes, and hex pockets
(zero ground-truth labels leaked to the VLM or perception modules).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import pybullet as p
except ImportError:  # Optional inside Isaac Sim 6.2 containers
    p = None  # type: ignore[assignment]

from brain.types import (
    FIXTURE_EXTENTS,
    FIXTURE_SLOTS,
    PoseSE3,
    exp_so3,
)

# Realistic metal + 3D-printed matte PLA/PETG materials (key -> RGBA in [0, 1])
METAL_MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "steel_zinc": (0.76, 0.79, 0.83, 1.0),
    "steel_dark": (0.20, 0.22, 0.26, 1.0),
    "brass": (0.85, 0.67, 0.22, 1.0),
    "aluminum": (0.80, 0.83, 0.87, 1.0),
}

PLA_MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "pla_orange": (0.91, 0.41, 0.12, 1.0),
    "pla_blue": (0.16, 0.42, 0.82, 1.0),
    "pla_white": (0.93, 0.93, 0.91, 1.0),
    "pla_grey": (0.50, 0.52, 0.55, 1.0),
    "pla_yellow": (0.92, 0.78, 0.14, 1.0),
    "pla_teal": (0.14, 0.65, 0.64, 1.0),
    "pla_red": (0.82, 0.18, 0.18, 1.0),
    "pla_black": (0.16, 0.17, 0.19, 1.0),
}

ALL_MATERIAL_RGBA: dict[str, tuple[float, float, float, float]] = {
    **METAL_MATERIALS,
    **PLA_MATERIALS,
}

# Tabletop / mat surfaces for lighting & background invariance
MAT_PALETTE: list[tuple[str, tuple[float, float, float, float]]] = [
    ("emerald_felt", (0.063, 0.439, 0.220, 1.0)),
    ("slate_lab", (0.26, 0.28, 0.31, 1.0)),
    ("birch_wood", (0.68, 0.54, 0.38, 1.0)),
    ("matte_charcoal", (0.15, 0.16, 0.18, 1.0)),
    ("navy_mat", (0.12, 0.20, 0.36, 1.0)),
]

ROOM_PALETTES: list[dict[str, str]] = [
    {"name": "makerspace_day", "bg": "#c8ced6", "wall": "#dcdfe3", "key": "#fffdf8", "hemi": "#f6f9ff"},
    {"name": "warm_workshop", "bg": "#d1c7ba", "wall": "#e0d6c8", "key": "#ffeed6", "hemi": "#fff4e6"},
    {"name": "cool_cleanroom", "bg": "#cad5e2", "wall": "#dde6f0", "key": "#f0f7ff", "hemi": "#e3f0ff"},
    {"name": "dim_factory", "bg": "#8f98a6", "wall": "#b4bcc7", "key": "#fff3e0", "hemi": "#c8d4e6"},
]


@dataclass
class DomainRandConfig:
    """Complete per-run randomization specification across physics, appearance, lighting, and cameras."""

    seed: int = 0
    fixture_pos_xy: tuple[float, float] = (0.10, 0.16)
    fixture_yaw: float = 0.0
    fixture_material: str = "aluminum"
    fixture_rgba: tuple[float, float, float, float] = (0.80, 0.83, 0.87, 1.0)
    part_materials: dict[str, tuple[str, tuple[float, float, float, float]]] = field(default_factory=dict)
    mat_name: str = "emerald_felt"
    mat_rgba: tuple[float, float, float, float] = (0.063, 0.439, 0.220, 1.0)
    light_direction: tuple[float, float, float] = (0.4, -0.6, 1.5)
    light_color: tuple[float, float, float] = (1.0, 0.99, 0.96)
    ambient_scale: float = 1.0
    room_palette: dict[str, str] = field(default_factory=lambda: dict(ROOM_PALETTES[0]))
    overhead_cam_pos_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    overhead_cam_rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    include_pla: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "fixture_pos_xy": [round(float(v), 4) for v in self.fixture_pos_xy],
            "fixture_yaw_deg": round(math.degrees(float(self.fixture_yaw)), 2),
            "fixture_material": self.fixture_material,
            "fixture_rgba": [round(float(v), 3) for v in self.fixture_rgba],
            "mat_name": self.mat_name,
            "mat_rgba": [round(float(v), 3) for v in self.mat_rgba],
            "room_palette": dict(self.room_palette),
            "light_direction": [round(float(v), 3) for v in self.light_direction],
            "light_color": [round(float(v), 3) for v in self.light_color],
            "ambient_scale": round(float(self.ambient_scale), 3),
            "overhead_cam_pos_delta": [round(float(v), 4) for v in self.overhead_cam_pos_delta],
            "overhead_cam_rpy_delta_deg": [round(float(v), 2) for v in self.overhead_cam_rpy_delta_deg],
            "part_materials": {
                k: {"material": m, "rgba": [round(float(c), 3) for c in rgba]}
                for k, (m, rgba) in self.part_materials.items()
            },
        }


@dataclass(frozen=True)
class CompetitionTaskSpec:
    """Declarative specification of a public or unseen hidden competition task."""

    task_id: str
    instruction: str
    slot_assignments: tuple[tuple[str, str], ...]  # ((body_name, slot_name), ...)
    is_hidden: bool = False
    avoid_objects: tuple[str, ...] = ()


# 4 Public Competition Tasks + 4 Unseen Hidden Competition Tasks
PUBLIC_COMPETITION_TASKS: tuple[CompetitionTaskSpec, ...] = (
    CompetitionTaskSpec(
        task_id="pub_1_sort_tray",
        instruction="Sort the M6 bolt and M8 brass nut into the fixture's sorting tray.",
        slot_assignments=(("bolt_m6_0", "tray"), ("nut_m8_0", "tray")),
        is_hidden=False,
    ),
    CompetitionTaskSpec(
        task_id="pub_2_hex_pocket",
        instruction="Pick up the M8 hex nut and seat it flush inside the M8 hex pocket.",
        slot_assignments=(("nut_m8_0", "hex_m8"),),
        is_hidden=False,
    ),
    CompetitionTaskSpec(
        task_id="pub_3_bolt_holes",
        instruction="Seat the M6 bolt in the M6 hole and the M8 bolt in the M8 hole.",
        slot_assignments=(("bolt_m6_0", "hole_m6"), ("bolt_m8_0", "hole_m8")),
        is_hidden=False,
    ),
    CompetitionTaskSpec(
        task_id="pub_4_combo_seat",
        instruction="Seat the M8 washer in the M8 hole, the M6 nut in the M6 hex pocket, and put the M10 washer in the tray.",
        slot_assignments=(("washer_m8_0", "hole_m8"), ("nut_m6_0", "hex_m6"), ("washer_m10_0", "tray")),
        is_hidden=False,
    ),
)

HIDDEN_COMPETITION_TASKS: tuple[CompetitionTaskSpec, ...] = (
    CompetitionTaskSpec(
        task_id="hid_1_m10_hex_and_hole",
        instruction="Seat the M10 hex nut in the M10 hex pocket and the M10 bolt in the M10 hole.",
        slot_assignments=(("nut_m10_0", "hex_m10"), ("bolt_m10_0", "hole_m10")),
        is_hidden=True,
    ),
    CompetitionTaskSpec(
        task_id="hid_2_multi_tray_sort",
        instruction="Clear the M6 washer, M8 washer, and M6 nut into the sorting tray.",
        slot_assignments=(("washer_m6_0", "tray"), ("washer_m8_0", "tray"), ("nut_m6_0", "tray")),
        is_hidden=True,
    ),
    CompetitionTaskSpec(
        task_id="hid_3_all_hex_pockets",
        instruction="Seat one M6 nut, one M8 nut, and one M10 nut into their matching hex pockets.",
        slot_assignments=(("nut_m6_0", "hex_m6"), ("nut_m8_0", "hex_m8"), ("nut_m10_0", "hex_m10")),
        is_hidden=True,
    ),
    CompetitionTaskSpec(
        task_id="hid_4_mixed_precision",
        instruction="Seat the M6 bolt in the M6 hole, seat the M8 nut in the M8 hex pocket, and place the M10 bolt in the tray.",
        slot_assignments=(("bolt_m6_0", "hole_m6"), ("nut_m8_0", "hex_m8"), ("bolt_m10_0", "tray")),
        is_hidden=True,
    ),
)


def perturb_overhead_extrinsics(
    base_extrinsics: PoseSE3,
    pos_delta_xyz: Sequence[float],
    rpy_delta_deg: Sequence[float],
) -> PoseSE3:
    """Apply metric translation + small-angle RPY perturbation to an overhead camera extrinsic."""
    dp = np.asarray(pos_delta_xyz, dtype=np.float64).reshape(3)
    rpy_rad = np.radians(np.asarray(rpy_delta_deg, dtype=np.float64).reshape(3))
    R_pert = (
        exp_so3(np.array([0.0, 0.0, rpy_rad[2]]))
        @ exp_so3(np.array([0.0, rpy_rad[1], 0.0]))
        @ exp_so3(np.array([rpy_rad[0], 0.0, 0.0]))
    )
    return PoseSE3.from_pos_rot(base_extrinsics.pos + dp, R_pert @ base_extrinsics.rot_matrix())


def sample_domain_randomization(
    seed: int,
    *,
    allow_pla: bool = True,
    perturb_camera: bool = True,
    perturb_fixture: bool = True,
    perturb_lighting: bool = True,
    body_names: Sequence[str] | None = None,
) -> DomainRandConfig:
    """Sample a reproducible full domain-randomization config for one competition run."""
    rng = np.random.default_rng(int(seed))

    # 1. Fixture 6D pose inside reachable mat area (keeping >= 11cm inside mat edges)
    if perturb_fixture:
        fx = float(rng.uniform(-0.04, 0.14))
        fy = float(rng.uniform(-0.24, 0.24))
        fyaw = float(rng.uniform(-math.radians(32.0), math.radians(32.0)))
    else:
        fx, fy, fyaw = 0.09, 0.15, 0.0

    # 2. Fixture & fastener materials (mixing real metals and matte 3D-printed PLA/PETG!)
    pla_keys = list(PLA_MATERIALS.keys())
    metal_keys = list(METAL_MATERIALS.keys())
    if allow_pla and float(rng.random()) < 0.65:
        fix_mat = str(rng.choice(["pla_grey", "pla_white", "pla_blue", "pla_orange", "pla_black"]))
        fix_rgba = PLA_MATERIALS[fix_mat]
    else:
        fix_mat = "aluminum"
        fix_rgba = METAL_MATERIALS["aluminum"]

    part_materials: dict[str, tuple[str, tuple[float, float, float, float]]] = {}
    default_fasteners = [
        f"{kind}_{sz}_{i}"
        for kind in ("bolt", "nut", "washer")
        for sz in ("m6", "m8", "m10")
        for i in range(2)
    ]
    for name in (body_names if body_names is not None else default_fasteners):
        if not name.startswith(("bolt_", "nut_", "washer_")):
            continue
        if allow_pla and float(rng.random()) < 0.60:
            mk = str(rng.choice(pla_keys))
            rgba = PLA_MATERIALS[mk]
        else:
            mk = str(rng.choice(metal_keys))
            rgba = METAL_MATERIALS[mk]
        # Slight per-part albedo jitter (±5%) for realism
        jitter = rng.uniform(-0.04, 0.04, size=3)
        rgba_j = (
            float(np.clip(rgba[0] + jitter[0], 0.05, 0.98)),
            float(np.clip(rgba[1] + jitter[1], 0.05, 0.98)),
            float(np.clip(rgba[2] + jitter[2], 0.05, 0.98)),
            1.0,
        )
        part_materials[name] = (mk, rgba_j)

    # 3. Tabletop surface + lighting + room palette
    if perturb_lighting:
        mat_name, mat_rgba = MAT_PALETTE[int(rng.integers(0, len(MAT_PALETTE)))]
        room_pal = dict(ROOM_PALETTES[int(rng.integers(0, len(ROOM_PALETTES)))])
        light_dir = (
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(1.1, 2.2)),
        )
        temp = float(rng.uniform(-0.10, 0.10))
        light_col = (
            float(np.clip(1.0 + temp, 0.82, 1.0)),
            float(np.clip(0.98 - abs(temp) * 0.2, 0.85, 1.0)),
            float(np.clip(1.0 - temp, 0.82, 1.0)),
        )
        ambient = float(rng.uniform(0.75, 1.25))
    else:
        mat_name, mat_rgba = MAT_PALETTE[0]
        room_pal = dict(ROOM_PALETTES[0])
        light_dir = (0.4, -0.6, 1.5)
        light_col = (1.0, 0.99, 0.96)
        ambient = 1.0

    # 4. Overhead camera pose jitter (±8 cm, ±6 deg)
    if perturb_camera:
        cam_dp = (
            float(rng.uniform(-0.08, 0.08)),
            float(rng.uniform(-0.08, 0.08)),
            float(rng.uniform(-0.06, 0.08)),
        )
        cam_drpy = (
            float(rng.uniform(-5.5, 5.5)),
            float(rng.uniform(-5.5, 5.5)),
            float(rng.uniform(-6.0, 6.0)),
        )
    else:
        cam_dp = (0.0, 0.0, 0.0)
        cam_drpy = (0.0, 0.0, 0.0)

    return DomainRandConfig(
        seed=int(seed),
        fixture_pos_xy=(fx, fy),
        fixture_yaw=fyaw,
        fixture_material=fix_mat,
        fixture_rgba=fix_rgba,
        part_materials=part_materials,
        mat_name=mat_name,
        mat_rgba=mat_rgba,
        light_direction=light_dir,
        light_color=light_col,
        ambient_scale=ambient,
        room_palette=room_pal,
        overhead_cam_pos_delta=cam_dp,
        overhead_cam_rpy_delta_deg=cam_drpy,
        include_pla=allow_pla,
    )


def apply_domain_randomization(
    twin: Any,
    rand_cfg: DomainRandConfig,
    *,
    cam_sim: Any | None = None,
    rig: Any | None = None,
    reset_sim: bool = True,
) -> DomainRandConfig:
    """Apply `DomainRandConfig` to `LocalPhysicsTwin` and optionally `PyBulletCameraSim` + `MultiCameraRig`."""
    lock = getattr(twin, "sim_lock", None)
    if reset_sim:
        twin.reset(seed=rand_cfg.seed)

    mat_z = float(twin.cfg.table.mat_thickness) + 0.001
    fix_z = mat_z + FIXTURE_EXTENTS[2] * 0.5
    fx, fy = rand_cfg.fixture_pos_xy
    fyaw = float(rand_cfg.fixture_yaw)

    def _apply_to_twin() -> None:
        # 1. Move fixture plate to randomized 6D pose
        fix_meta = next((b for b in twin.bodies if b.kind == "fixture"), None)
        if fix_meta is not None:
            fix_meta.material_key = rand_cfg.fixture_material
            quat = p.getQuaternionFromEuler([0.0, 0.0, fyaw])
            p.resetBasePositionAndOrientation(fix_meta.body_id, [fx, fy, fix_z], quat, physicsClientId=twin.cid)
            p.resetBaseVelocity(fix_meta.body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=twin.cid)

        # 2. Ensure no loose scatter body overlaps the randomized fixture footprint & apply randomized materials
        rng = np.random.default_rng(rand_cfg.seed + 7919)
        t = twin.cfg.table
        hx = t.mat_size_x * 0.5 - 0.055
        hy = t.mat_size_y * 0.5 - 0.065
        c_f, s_f = math.cos(-fyaw), math.sin(-fyaw)

        for b in twin.bodies:
            if b.name in rand_cfg.part_materials:
                b.material_key = rand_cfg.part_materials[b.name][0]
            if b.kind in ("fixture", "aruco"):
                continue
            pos, orn = p.getBasePositionAndOrientation(b.body_id, physicsClientId=twin.cid)
            dx, dy = float(pos[0]) - fx, float(pos[1]) - fy
            lx = c_f * dx - s_f * dy
            ly = s_f * dx + c_f * dy
            # Check generous margin around 180 x 110 mm fixture footprint
            if abs(lx) < (FIXTURE_EXTENTS[0] * 0.5 + b.radius_m + 0.022) and abs(ly) < (
                FIXTURE_EXTENTS[1] * 0.5 + b.radius_m + 0.022
            ):
                for _ in range(60):
                    nx = float(rng.uniform(-hx, hx))
                    ny = float(rng.uniform(-hy, hy))
                    ndx, ndy = nx - fx, ny - fy
                    nlx = c_f * ndx - s_f * ndy
                    nly = s_f * ndx + c_f * ndy
                    if abs(nlx) >= (FIXTURE_EXTENTS[0] * 0.5 + b.radius_m + 0.028) or abs(nly) >= (
                        FIXTURE_EXTENTS[1] * 0.5 + b.radius_m + 0.028
                    ):
                        nz = mat_z + b.height_m * 0.5 + 0.004
                        p.resetBasePositionAndOrientation(b.body_id, [nx, ny, nz], orn, physicsClientId=twin.cid)
                        p.resetBaseVelocity(b.body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=twin.cid)
                        break

        # Settle briefly
        for _ in range(20):
            p.stepSimulation(physicsClientId=twin.cid)

    def _apply_to_isaac_env() -> None:
        fix_meta = next((b for b in twin.bodies if b.kind == "fixture"), None)
        if fix_meta is not None:
            if hasattr(twin, "set_body_material"):
                twin.set_body_material(fix_meta.name, rand_cfg.fixture_material)
            else:
                fix_meta.material_key = rand_cfg.fixture_material
            # USD mesh origin is at min_z=0 (bottom of fixture plate rests on mat_z)
            twin._set_body_pose(fix_meta.prim_path, (fx, fy, mat_z), fyaw)

        rng = np.random.default_rng(rand_cfg.seed + 7919)
        t = twin.cfg.table
        hx = t.mat_size_x * 0.5 - 0.055
        hy = t.mat_size_y * 0.5 - 0.065
        c_f, s_f = math.cos(-fyaw), math.sin(-fyaw)

        for b in twin.bodies:
            if b.name in rand_cfg.part_materials:
                mat_key = rand_cfg.part_materials[b.name][0]
                if hasattr(twin, "set_body_material"):
                    twin.set_body_material(b.name, mat_key)
                else:
                    b.material_key = mat_key
            if b.kind in ("fixture", "aruco"):
                continue
            pos, _ = twin.get_prim_world_pose_xyzw(b.prim_path)
            dx, dy = float(pos[0]) - fx, float(pos[1]) - fy
            lx = c_f * dx - s_f * dy
            ly = s_f * dx + c_f * dy
            if abs(lx) < (FIXTURE_EXTENTS[0] * 0.5 + b.radius_m + 0.022) and abs(ly) < (
                FIXTURE_EXTENTS[1] * 0.5 + b.radius_m + 0.022
            ):
                for _ in range(60):
                    nx = float(rng.uniform(-hx, hx))
                    ny = float(rng.uniform(-hy, hy))
                    ndx, ndy = nx - fx, ny - fy
                    nlx = c_f * ndx - s_f * ndy
                    nly = s_f * ndx + c_f * ndy
                    if abs(nlx) >= (FIXTURE_EXTENTS[0] * 0.5 + b.radius_m + 0.028) or abs(nly) >= (
                        FIXTURE_EXTENTS[1] * 0.5 + b.radius_m + 0.028
                    ):
                        nz = mat_z + 0.004
                        twin._set_body_pose(b.prim_path, (nx, ny, nz), float(rng.uniform(-math.pi, math.pi)))
                        break

        for _ in range(15):
            twin.world.step(render=False)
        twin.world.step(render=True)

    is_isaac = str(getattr(twin, "physics_engine", "")).startswith("isaac_sim")
    apply_fn = _apply_to_isaac_env if is_isaac else _apply_to_twin
    if lock is not None:
        with lock:
            apply_fn()
    else:
        apply_fn()

    # Record active randomization on twin for studio manifest/state packets
    twin.active_randomization = rand_cfg

    # 3. Apply perturbed overhead camera pose to rig (if provided)
    if rig is not None:
        from brain.perception.calibration import MultiCameraRig

        side_res_cur = (
            (rig.left_intrinsics.width, rig.left_intrinsics.height)
            if getattr(rig, "left_intrinsics", None) is not None
            else (160, 120)
        )
        base_rig = MultiCameraRig.default_ur12e_rig(
            cfg=twin.cfg,
            overhead_res=(rig.overhead_intrinsics.width, rig.overhead_intrinsics.height),
            wrist_res=(rig.wrist_intrinsics.width, rig.wrist_intrinsics.height),
            side_res=side_res_cur,
            apriltags_allowed=rig.apriltags_allowed,
        )
        rig.overhead_extrinsics = perturb_overhead_extrinsics(
            base_rig.overhead_extrinsics,
            rand_cfg.overhead_cam_pos_delta,
            rand_cfg.overhead_cam_rpy_delta_deg,
        )
        if base_rig.left_extrinsics is not None:
            rig.left_extrinsics = perturb_overhead_extrinsics(
                base_rig.left_extrinsics,
                tuple(0.6 * float(v) for v in rand_cfg.overhead_cam_pos_delta),
                tuple(0.6 * float(v) for v in rand_cfg.overhead_cam_rpy_delta_deg),
            )
        if base_rig.right_extrinsics is not None:
            rig.right_extrinsics = perturb_overhead_extrinsics(
                base_rig.right_extrinsics,
                tuple(-0.6 * float(v) for v in rand_cfg.overhead_cam_pos_delta),
                tuple(-0.6 * float(v) for v in rand_cfg.overhead_cam_rpy_delta_deg),
            )

    # 4. Apply randomized visual RGBA + lighting + mat color + rig to PyBulletCameraSim (if provided)
    if cam_sim is not None:
        if rig is not None and hasattr(cam_sim, "set_rig"):
            cam_sim.set_rig(rig)
        apply_visual_randomization_to_cam_sim(cam_sim, twin, rand_cfg)

    return rand_cfg


def apply_visual_randomization_to_cam_sim(
    cam_sim: Any,
    twin: Any,
    rand_cfg: DomainRandConfig,
) -> None:
    """Sync `cam_sim` visual appearance (PLA/metal colors, mat color, lighting) to match `rand_cfg`."""
    cam_sim.sync_from_twin(twin)
    if hasattr(cam_sim, "set_mat_color"):
        cam_sim.set_mat_color(rand_cfg.mat_rgba)
    else:
        mat_bid = getattr(cam_sim, "_mat_body_id", None)
        if mat_bid is not None:
            try:
                p.changeVisualShape(mat_bid, -1, rgbaColor=list(rand_cfg.mat_rgba), physicsClientId=cam_sim.cid)
            except Exception:
                pass

    if hasattr(cam_sim, "set_object_color"):
        cam_sim.set_object_color("fixture_plate", rand_cfg.fixture_rgba)
        for bname, (_, rgba) in rand_cfg.part_materials.items():
            cam_sim.set_object_color(bname, rgba)
    else:
        vis_bodies = getattr(cam_sim, "_visual_bodies", {})
        if "fixture_plate" in vis_bodies:
            rec = vis_bodies["fixture_plate"]
            try:
                p.changeVisualShape(
                    rec.render_body_id, -1, rgbaColor=list(rand_cfg.fixture_rgba), physicsClientId=cam_sim.cid
                )
            except Exception:
                pass
        for bname, (_, rgba) in rand_cfg.part_materials.items():
            rec = vis_bodies.get(bname)
            if rec is not None:
                try:
                    p.changeVisualShape(rec.render_body_id, -1, rgbaColor=list(rgba), physicsClientId=cam_sim.cid)
                except Exception:
                    pass

    if hasattr(cam_sim, "set_lighting"):
        cam_sim.set_lighting(
            direction=rand_cfg.light_direction,
            color=rand_cfg.light_color,
            ambient=float(np.clip(0.68 * rand_cfg.ambient_scale, 0.35, 0.95)),
        )
    else:
        cam_sim.light_direction = list(rand_cfg.light_direction)
        cam_sim.light_color = list(rand_cfg.light_color)


def compute_seated_object_pose(
    fixture_pose: PoseSE3,
    obj_name: str,
    slot_name: str,
    tray_index: int = 0,
) -> PoseSE3:
    """Compute exact physical seated 6D pose of `obj_name` inside `FIXTURE_SLOTS[slot_name]`.

    - `hole_*`:
        * Bolts sit vertically with shank extending down into the 12 mm cylindrical bore and hex head
          resting flush on the top deck (`local_z = +0.009 m`). Note `make_hex_bolt` rests horizontally
          along +X, so rotating `-pi/2` around Y points the threaded shank straight down (`-Z`)!
        * Washers rest flat & concentric on the top deck around the hole (`local_z = +0.010 m`).
    - `hex_*`:
        * Hex nuts sit recessed inside the 6-sided hex pocket with exact $C_6$ flat alignment (`local_yaw`).
    - `tray`:
        * Fasteners rest flat on the recessed tray floor (`local_z = -0.001 + h/2`), spaced cleanly
          when multiple items are assigned to `tray`.
    """
    slot = FIXTURE_SLOTS[slot_name]
    lx, ly, lz = slot.local_pos
    yaw = slot.local_yaw

    if slot.kind == "tray":
        # Arrange up to 6 items cleanly inside the 72x86mm tray floor
        offsets = [
            (-0.014, -0.020),
            (0.014, 0.018),
            (-0.014, 0.020),
            (0.014, -0.020),
            (0.000, 0.000),
            (0.000, -0.028),
        ]
        ox, oy = offsets[tray_index % len(offsets)]
        z_half = 0.006 if obj_name.startswith("bolt_") else (0.0035 if obj_name.startswith("nut_") else 0.0015)
        local_pose = PoseSE3(
            pos=np.array([lx + ox, ly + oy, lz + z_half], dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64),
        )
        return fixture_pose.compose(local_pose)

    if slot.kind == "hex_pocket":
        # Hex nut rests flush on the pocket floor with hex flats aligned (`local_yaw = 0.0`)
        nut_h = 0.0052 if "m6" in obj_name else (0.0068 if "m8" in obj_name else 0.0084)
        local_pose = PoseSE3(
            pos=np.array([lx, ly, lz + nut_h * 0.5], dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64),
        )
        return fixture_pose.compose(local_pose)

    # slot.kind == "hole"
    top_z = FIXTURE_EXTENTS[2] * 0.5  # +0.009 m in fixture CoM frame
    if obj_name.startswith("washer_"):
        local_pose = PoseSE3(
            pos=np.array([lx, ly, top_z + 0.0012], dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64),
        )
        return fixture_pose.compose(local_pose)

    if obj_name.startswith("bolt_"):
        # Stand bolt upright with threaded shank seated inside the hole, hex head on top deck
        R_upright = exp_so3(np.array([0.0, math.pi * 0.5, 0.0]))  # +X shank -> -Z downward into hole
        local_pose = PoseSE3.from_pos_rot(
            pos=np.array([lx, ly, top_z + 0.003], dtype=np.float64),
            rot=R_upright,
        )
        return fixture_pose.compose(local_pose)

    # Generic fallback centered at top of hole
    local_pose = PoseSE3(
        pos=np.array([lx, ly, top_z + 0.004], dtype=np.float64),
        quat_xyzw=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64),
    )
    return fixture_pose.compose(local_pose)


def render_goal_scene(
    twin: Any,
    task_spec: CompetitionTaskSpec,
    *,
    rand_cfg: DomainRandConfig | None = None,
    rig: Any | None = None,
    overhead_res: tuple[int, int] = (320, 240),
) -> np.ndarray:
    """Render a genuine RGB picture `(H, W, 3) uint8` of the finished competition scene.

    Uses Isaac Sim RTX natively when `twin` is `TabletopSimEnv`, or an isolated headless
    `PyBulletCameraSim` for local PyBullet tests (zero ground-truth labels leaked).
    """
    if str(getattr(twin, "physics_engine", "")).startswith("isaac_sim") and hasattr(twin, "render_goal_scene_rgb"):
        return twin.render_goal_scene_rgb(task_spec, rand_cfg=rand_cfg)

    from brain.perception.calibration import MultiCameraRig
    from brain.perception.camera_sim import PyBulletCameraSim

    if rig is None:
        use_rig = MultiCameraRig.default_ur12e_rig(
            cfg=twin.cfg,
            overhead_res=overhead_res,
            wrist_res=(160, 120),
            apriltags_allowed=False,
        )
        if rand_cfg is not None:
            use_rig.overhead_extrinsics = perturb_overhead_extrinsics(
                use_rig.overhead_extrinsics,
                rand_cfg.overhead_cam_pos_delta,
                rand_cfg.overhead_cam_rpy_delta_deg,
            )
    else:
        use_rig = rig

    with PyBulletCameraSim(rig=use_rig, cfg=twin.cfg) as goal_cam:
        if rand_cfg is not None:
            apply_visual_randomization_to_cam_sim(goal_cam, twin, rand_cfg)
        else:
            goal_cam.sync_from_twin(twin)

        # Read fixture world pose from `twin`
        fix_meta = next((b for b in twin.bodies if b.kind == "fixture"), None)
        if fix_meta is None:
            return goal_cam.render_overhead(hide_robot=True).rgb
        lock = getattr(twin, "sim_lock", None)
        if lock is not None:
            with lock:
                fpos, forn = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
        else:
            fpos, forn = p.getBasePositionAndOrientation(fix_meta.body_id, physicsClientId=twin.cid)
        fixture_pose = PoseSE3(pos=fpos, quat_xyzw=forn)

        # Reposition ONLY the target fasteners into their exact seated slot poses in the isolated goal renderer
        vis_bodies = getattr(goal_cam, "_visual_bodies", {})
        tray_count = 0
        for obj_name, slot_name in task_spec.slot_assignments:
            if slot_name not in FIXTURE_SLOTS:
                continue
            rec = vis_bodies.get(obj_name)
            if rec is None:
                continue
            seated = compute_seated_object_pose(fixture_pose, obj_name, slot_name, tray_index=tray_count)
            if slot_name == "tray":
                tray_count += 1
            # Account for OBJ visual Z shift relative to Bullet CoM
            shift_w = seated.rot_matrix() @ np.array([0.0, 0.0, rec.mesh_z_shift], dtype=np.float64)
            p.resetBasePositionAndOrientation(
                rec.render_body_id,
                (seated.pos + shift_w).tolist(),
                seated.quat_xyzw.tolist(),
                physicsClientId=goal_cam.cid,
            )

        frame = goal_cam.render_overhead(hide_robot=True)
        return frame.rgb.copy()


__all__ = [
    "ALL_MATERIAL_RGBA",
    "HIDDEN_COMPETITION_TASKS",
    "MAT_PALETTE",
    "METAL_MATERIALS",
    "PLA_MATERIALS",
    "PUBLIC_COMPETITION_TASKS",
    "ROOM_PALETTES",
    "CompetitionTaskSpec",
    "DomainRandConfig",
    "apply_domain_randomization",
    "apply_visual_randomization_to_cam_sim",
    "compute_seated_object_pose",
    "perturb_overhead_extrinsics",
    "render_goal_scene",
    "sample_domain_randomization",
]
