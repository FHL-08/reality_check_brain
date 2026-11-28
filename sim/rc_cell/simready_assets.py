"""SimReady Hardware USD asset registry and Isaac Sim PhysX loader (`projectsim/simready-hardware`).

Loads official SimReady USD fasteners (ISO 4017 hex bolts, ISO 4032 hex nuts, ISO 7089 / DIN 125-A
washers across stainless_steel, brass, aluminum, and nylon), real SimReady indoor scenes
(workshop, carpeted_office_furnished, industrial_bay_walkaround), and the toolbox prop into
NVIDIA Isaac Sim 6.2 with native PhysX collision variants enabled.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SIMREADY_REPO_ID = "projectsim/simready-hardware"

# Default search roots (Modal persistent cache first, then local repo assets)
DEFAULT_SIMREADY_ROOTS: tuple[Path, ...] = (
    Path("/cache/simready_hardware"),
    REPO / "assets" / "simready_hardware",
)

SIMREADY_MATERIALS: tuple[str, ...] = (
    "stainless_steel",
    "brass",
    "aluminum",
    "nylon",
)

# Canonical mapping from internal fastener categories to real chunky SimReady ISO hardware.
# Matches the official Reality Check competition fastener kit (M16x50, M24x70, M30x100 bolts;
# M24, M30, M36 nuts; M33 washer; plus M12-M20 clutter) from `projectsim/simready-hardware`.
SIMREADY_FASTENER_MAP: dict[str, dict[str, Any]] = {
    # Legacy category aliases upgraded to official competition kit sizes (M16/M24 bolts, M24/M30 nuts, M16/M33 washers)
    "bolt_m6": {
        "stem": "bolt_iso4017_m16x2_l50",
        "iso_size": "M16",
        "kind": "bolt",
        "default_material": "aluminum",
        "diameter_m": 0.016,
        "shank_length_m": 0.050,
        "head_flats_m": 0.024,
        "head_height_m": 0.010,
        "total_height_m": 0.060,
        "resting_half_height_m": 0.014,
        "mass_kg": 0.0092,
    },
    "bolt_m8": {
        "stem": "bolt_iso4017_m24x3_l70",
        "iso_size": "M24",
        "kind": "bolt",
        "default_material": "aluminum",
        "diameter_m": 0.024,
        "shank_length_m": 0.070,
        "head_flats_m": 0.036,
        "head_height_m": 0.015,
        "total_height_m": 0.085,
        "resting_half_height_m": 0.0208,
        "mass_kg": 0.0297,
    },
    "nut_m6": {
        "stem": "nut_iso4032_m24x3",
        "iso_size": "M24",
        "kind": "nut",
        "default_material": "aluminum",
        "diameter_m": 0.024,
        "flats_m": 0.036,
        "height_m": 0.0215,
        "resting_half_height_m": 0.01075,
        "mass_kg": 0.0106,
    },
    "nut_m8": {
        "stem": "nut_iso4032_m30x3p5",
        "iso_size": "M30",
        "kind": "nut",
        "default_material": "aluminum",
        "diameter_m": 0.030,
        "flats_m": 0.046,
        "height_m": 0.0256,
        "resting_half_height_m": 0.0128,
        "mass_kg": 0.0210,
    },
    "washer_m6": {
        "stem": "washer_iso7089_m16",
        "iso_size": "M16",
        "kind": "washer",
        "default_material": "aluminum",
        "diameter_m": 0.016,
        "outside_m": 0.030,
        "height_m": 0.0030,
        "resting_half_height_m": 0.0015,
        "mass_kg": 0.0010,
    },
    "washer_m8": {
        "stem": "washer_din125a_m33",
        "iso_size": "M33",
        "kind": "washer",
        "default_material": "aluminum",
        "diameter_m": 0.034,
        "outside_m": 0.060,
        "height_m": 0.0050,
        "resting_half_height_m": 0.0025,
        "mass_kg": 0.0065,
    },
    # Official Reality Check competition kit IDs (exact match to rc_engine/assets/fasteners/VENDORED.md)
    "bolt_m16x50": {
        "stem": "bolt_iso4017_m16x2_l50",
        "iso_size": "M16",
        "kind": "bolt",
        "default_material": "aluminum",
        "diameter_m": 0.016,
        "shank_length_m": 0.050,
        "head_flats_m": 0.024,
        "head_height_m": 0.010,
        "total_height_m": 0.060,
        "resting_half_height_m": 0.014,
        "mass_kg": 0.0092,
    },
    "bolt_m24x70": {
        "stem": "bolt_iso4017_m24x3_l70",
        "iso_size": "M24",
        "kind": "bolt",
        "default_material": "aluminum",
        "diameter_m": 0.024,
        "shank_length_m": 0.070,
        "head_flats_m": 0.036,
        "head_height_m": 0.015,
        "total_height_m": 0.085,
        "resting_half_height_m": 0.0208,
        "mass_kg": 0.0297,
    },
    "bolt_m30x100": {
        "stem": "bolt_iso4017_m30x3p5_l100",
        "iso_size": "M30",
        "kind": "bolt",
        "default_material": "aluminum",
        "diameter_m": 0.030,
        "shank_length_m": 0.100,
        "head_flats_m": 0.046,
        "head_height_m": 0.0187,
        "total_height_m": 0.1187,
        "resting_half_height_m": 0.0266,
        "mass_kg": 0.0645,
    },
    "nut_m24": {
        "stem": "nut_iso4032_m24x3",
        "iso_size": "M24",
        "kind": "nut",
        "default_material": "aluminum",
        "diameter_m": 0.024,
        "flats_m": 0.036,
        "height_m": 0.0215,
        "resting_half_height_m": 0.01075,
        "mass_kg": 0.0106,
    },
    "nut_m30": {
        "stem": "nut_iso4032_m30x3p5",
        "iso_size": "M30",
        "kind": "nut",
        "default_material": "aluminum",
        "diameter_m": 0.030,
        "flats_m": 0.046,
        "height_m": 0.0256,
        "resting_half_height_m": 0.0128,
        "mass_kg": 0.0210,
    },
    "nut_m36": {
        "stem": "nut_iso4032_m36x4",
        "iso_size": "M36",
        "kind": "nut",
        "default_material": "aluminum",
        "diameter_m": 0.036,
        "flats_m": 0.055,
        "height_m": 0.0310,
        "resting_half_height_m": 0.0155,
        "mass_kg": 0.0362,
    },
    "washer_m33": {
        "stem": "washer_din125a_m33",
        "iso_size": "M33",
        "kind": "washer",
        "default_material": "aluminum",
        "diameter_m": 0.034,
        "outside_m": 0.060,
        "height_m": 0.0050,
        "resting_half_height_m": 0.0025,
        "mass_kg": 0.0065,
    },
}

# Direct M12/M16 aliases pointing to matching specs
SIMREADY_FASTENER_MAP["bolt_m12"] = SIMREADY_FASTENER_MAP["bolt_m16x50"]
SIMREADY_FASTENER_MAP["bolt_m16"] = SIMREADY_FASTENER_MAP["bolt_m16x50"]
SIMREADY_FASTENER_MAP["nut_m12"] = SIMREADY_FASTENER_MAP["nut_m24"]
SIMREADY_FASTENER_MAP["nut_m16"] = SIMREADY_FASTENER_MAP["nut_m24"]
SIMREADY_FASTENER_MAP["washer_m12"] = SIMREADY_FASTENER_MAP["washer_m6"]
SIMREADY_FASTENER_MAP["washer_m16"] = SIMREADY_FASTENER_MAP["washer_m6"]

SIMREADY_ROOMS: dict[str, dict[str, Any]] = {
    "workshop": {
        "rel_usd": "scenes/workshop/workshop.usda",
        # Offset so the workshop room surrounds our UR12e pedestal/workbench cleanly with floor at z=-0.82
        "offset_xyz": (0.8, -0.9, -0.82),
        "yaw_deg": 0.0,
    },
    "office": {
        "rel_usd": "scenes/carpeted_office_furnished/CarpetedOfficeFurnished.usdc",
        "offset_xyz": (0.5, 0.0, -0.82),
        "yaw_deg": 0.0,
    },
    "industrial_bay": {
        "rel_usd": "scenes/industrial_bay_walkaround/IndustrialBayWalkaround.usdc",
        "offset_xyz": (0.6, 0.0, -0.82),
        "yaw_deg": 0.0,
    },
}

SIMREADY_PROPS: dict[str, str] = {
    "toolbox_yellow": "props/toolbox_yellow/toolbox_yellow.usd",
}


def find_simready_root(explicit: str | Path | None = None) -> Path | None:
    """Locate the cached `projectsim/simready-hardware` directory if available."""
    cands: list[Path] = []
    if explicit is not None:
        cands.append(Path(explicit))
    env_dir = os.environ.get("SIMREADY_HARDWARE_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir))
    cands.extend(DEFAULT_SIMREADY_ROOTS)
    for root in cands:
        if (root / "catalog.json").is_file() and (root / "packages").is_dir():
            return root
    return None


def resolve_fastener_usd(
    category: str,
    *,
    material: str | None = None,
    simready_root: str | Path | None = None,
) -> Path | None:
    """Resolve the standalone SimReady `.usd` path for a fastener category + material."""
    root = find_simready_root(simready_root)
    if root is None:
        return None
    spec = SIMREADY_FASTENER_MAP.get(category)
    if spec is None:
        return None
    mat = material if material in SIMREADY_MATERIALS else str(spec["default_material"])
    stem = str(spec["stem"])
    pkg_name = f"{stem}_{mat}"
    usd_path = root / "packages" / pkg_name / "simready_usd" / f"{pkg_name}.usd"
    if usd_path.is_file():
        return usd_path
    # Fallback to master .usda if individual package missing
    master_path = root / "masters" / f"{stem}.usda"
    return master_path if master_path.is_file() else None


def resolve_room_usd(room_name: str, simready_root: str | Path | None = None) -> Path | None:
    root = find_simready_root(simready_root)
    if root is None:
        return None
    info = SIMREADY_ROOMS.get(room_name)
    if not info:
        return None
    p = root / str(info["rel_usd"])
    return p if p.is_file() else None


def download_simready_hardware(
    dest_dir: str | Path,
    *,
    include_scenes: bool = True,
    include_all_fasteners: bool = False,
    token: str | None = None,
) -> Path:
    """Download `projectsim/simready-hardware` from Hugging Face Hub into `dest_dir`.

    When `include_all_fasteners=False` (default), downloads `catalog.json`, `masters/`,
    all M10/M12/M14/M16/M20 fastener packages (all 4 materials), `props/toolbox_yellow/`,
    and the 3 SimReady Isaac Sim room scenes (~fast, <1 min on Modal).
    """
    from huggingface_hub import snapshot_download

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    allow_patterns: list[str] | None = None
    if not include_all_fasteners:
        allow_patterns = [
            "README.md",
            "catalog.json",
            "masters/*",
            "packages/*_m10*/*",
            "packages/*_m10*/**/*",
            "packages/*_m12*/*",
            "packages/*_m12*/**/*",
            "packages/*_m14*/*",
            "packages/*_m14*/**/*",
            "packages/*_m16*/*",
            "packages/*_m16*/**/*",
            "packages/*_m20*/*",
            "packages/*_m20*/**/*",
            "packages/*_m24*/*",
            "packages/*_m24*/**/*",
            "packages/*_m30*/*",
            "packages/*_m30*/**/*",
            "packages/*_m33*/*",
            "packages/*_m33*/**/*",
            "packages/*_m36*/*",
            "packages/*_m36*/**/*",
            "props/*",
            "props/**/*",
        ]
        if include_scenes:
            allow_patterns.extend(["scenes/*", "scenes/**/*"])

    snapshot_download(
        repo_id=SIMREADY_REPO_ID,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=allow_patterns,
        ignore_patterns=["**/.thumbs/**"],
        token=token,
    )
    return dest


def enable_simready_physx_variants(prim: Any) -> list[str]:
    """Activate the official SimReady PhysX collision variant on a referenced fastener prim."""
    activated: list[str] = []
    try:
        vsets = prim.GetVariantSets()
        for vname in vsets.GetNames():
            vset = vsets.GetVariantSet(vname)
            choices = list(vset.GetVariantNames())
            low = vname.lower()
            if "physx" in low:
                for target in ("Enabled", "enabled", "On", "on", "PhysX"):
                    if target in choices:
                        vset.SetVariantSelection(target)
                        activated.append(f"{vname}={target}")
                        break
            elif low == "physics":
                for target in ("PhysX", "physx", "Enabled"):
                    if target in choices:
                        vset.SetVariantSelection(target)
                        activated.append(f"{vname}={target}")
                        break
    except Exception:
        pass
    return activated


def lying_bolt_quat_wxyz(yaw_rad: float) -> tuple[float, float, float, float]:
    """Return WXYZ quaternion that rotates an upright Z-axis SimReady bolt to lie flat on the table at `yaw_rad`."""
    from scipy.spatial.transform import Rotation

    # Rotate +90 deg around Y (lays shank along +X, hex head on -X), then rotate by yaw around world Z
    rot = Rotation.from_euler("ZY", [float(yaw_rad), math.pi / 2.0])
    qx, qy, qz, qw = rot.as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def upright_bolt_quat_wxyz(yaw_rad: float = 0.0) -> tuple[float, float, float, float]:
    """Return WXYZ quaternion for a SimReady bolt seated upright vertically inside a round hole."""
    return (math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0))


def spawn_simready_fastener(
    stage: Any,
    prim_path: str,
    usd_path: Path,
    pos: tuple[float, float, float],
    quat_wxyz: tuple[float, float, float, float],
    *,
    mass_kg: float | None = None,
    linear_damping: float = 0.30,
    angular_damping: float = 0.30,
) -> Any:
    """Reference a real SimReady USD fastener into `stage` with native PhysX colliders enabled."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    xform = UsdGeom.Xform.Define(stage, prim_path)
    prim = xform.GetPrim()
    prim.GetReferences().AddReference(str(usd_path.resolve()))
    enable_simready_physx_variants(prim)

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    w, x, y, z = map(float, quat_wxyz)
    xf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))

    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(prim)
    if mass_kg is not None:
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass_kg))
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    prb.CreateLinearDampingAttr(float(linear_damping))
    prb.CreateAngularDampingAttr(float(angular_damping))
    return prim


def mount_simready_room(
    stage: Any,
    room_name: str = "workshop",
    *,
    simready_root: str | Path | None = None,
    prim_path: str = "/World/SimReadyRoom",
) -> str | None:
    """Mount one of the 3 official `projectsim/simready-hardware` Isaac Sim USD rooms around our cell."""
    from pxr import Gf, UsdGeom

    usd_path = resolve_room_usd(room_name, simready_root=simready_root)
    if usd_path is None:
        return None
    info = SIMREADY_ROOMS[room_name]
    existing = stage.GetPrimAtPath(prim_path)
    if existing and existing.IsValid():
        stage.RemovePrim(prim_path)

    xform = UsdGeom.Xform.Define(stage, prim_path)
    prim = xform.GetPrim()
    prim.GetReferences().AddReference(str(usd_path.resolve()))

    ox, oy, oz = info["offset_xyz"]
    yaw = math.radians(float(info.get("yaw_deg", 0.0)))
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(ox), float(oy), float(oz)))
    xf.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
    return prim_path


def load_catalog_summary(simready_root: str | Path | None = None) -> dict[str, Any]:
    root = find_simready_root(simready_root)
    if root is None:
        return {"available": False, "root": None, "num_assets": 0}
    cat = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    return {
        "available": True,
        "root": str(root),
        "num_assets": len(cat),
        "rooms": [k for k in SIMREADY_ROOMS if resolve_room_usd(k, root) is not None],
    }
