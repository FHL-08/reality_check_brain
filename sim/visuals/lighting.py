"""Photorealistic NVIDIA Omniverse RTX lighting rig + procedural makerspace HDRI DomeLight.

Grounded in NVIDIA Isaac Sim RTX rendering best practices:
- Equirectangular makerspace environment map on `UsdLux.DomeLight` (overhead LED strip panels,
  cool window bay, warm concrete/wood bounce) so metallic bolts, brass nuts, washers, aluminum
  fixtures, and the UR12e chassis reflect realistic environment highlights.
- RTX Global Illumination (`indirectDiffuse`), Ray-Traced Reflections, and Ambient Occlusion.
- ACES Filmic tonemapping + DLAA (`aa_op=4`) for crisp small-part edges or DLSS (`aa_op=3`) for live streaming.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from sim.config import GENERATED_DIR


@dataclass(frozen=True)
class LightingPreset:
    dome_intensity: float = 320.0
    dome_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    key_intensity: float = 280.0
    key_angle_deg: float = 22.0
    key_rgb: tuple[float, float, float] = (1.0, 0.99, 0.96)
    strip_intensity: float = 11000.0
    strip_rgb: tuple[float, float, float] = (0.99, 0.99, 0.97)
    window_intensity: float = 7000.0
    window_rgb: tuple[float, float, float] = (0.88, 0.95, 1.0)
    fill_intensity: float = 2400.0
    fill_rgb: tuple[float, float, float] = (1.0, 0.97, 0.92)
    aa_op: int = 4  # 4 = DLAA (native res), 3 = DLSS Quality (faster for streaming)


def generate_makerspace_envmap(out_dir: Path | None = None) -> Path:
    """Generate a 1024x512 equirectangular makerspace lighting environment map for `DomeLight`."""
    tex_dir = (out_dir or GENERATED_DIR) / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    out_path = tex_dir / "makerspace_envmap.png"

    w, h = 1024, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w  # [0, 1] azimuth
    v = yy / h  # 0 = zenith (ceiling), 0.5 = horizon, 1 = nadir (floor)

    img = np.zeros((h, w, 3), dtype=np.float32)
    # Upper hemisphere: industrial grey ceiling; lower hemisphere: warm concrete/plywood bounce
    ceil_col = np.array([0.34, 0.36, 0.39], dtype=np.float32)
    wall_col = np.array([0.62, 0.63, 0.65], dtype=np.float32)
    floor_col = np.array([0.46, 0.44, 0.40], dtype=np.float32)

    t_upper = np.clip(v / 0.5, 0.0, 1.0)[:, :, None]
    t_lower = np.clip((v - 0.5) / 0.5, 0.0, 1.0)[:, :, None]
    img = np.where(v[:, :, None] < 0.5, ceil_col * (1 - t_upper) + wall_col * t_upper, wall_col * (1 - t_lower) + floor_col * t_lower)

    # Bright overhead fluorescent ceiling strip panels (gives crisp metallic glint on bolts/washers!)
    for u0, u1 in [(0.08, 0.24), (0.34, 0.50), (0.60, 0.76), (0.84, 0.96)]:
        strip = (v > 0.08) & (v < 0.22) & (u > u0) & (u < u1)
        img[strip] = np.array([1.0, 1.0, 0.98], dtype=np.float32)

    # Cool daylight window bay along one wall (u in [0.42, 0.58], horizon band)
    win = (v > 0.34) & (v < 0.52) & (u > 0.42) & (u < 0.58)
    img[win] = np.array([0.82, 0.90, 1.0], dtype=np.float32)

    Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(out_path)
    return out_path


def configure_rtx_render_settings(aa_op: int = 4) -> None:
    """Apply NVIDIA Omniverse RTX photorealistic render settings (ACES Filmic + GI + Reflections + AO)."""
    import carb

    st = carb.settings.get_settings()
    st.set("/rtx/post/tonemap/op", 1)  # ACES Filmic
    st.set("/rtx/post/histogram/enabled", False)
    st.set("/rtx/post/aa/op", int(aa_op))
    # Global illumination, ray-traced reflections, contact shadows
    st.set("/rtx/indirectDiffuse/enabled", True)
    st.set("/rtx/ambientOcclusion/enabled", True)
    st.set("/rtx/directLighting/sampledLighting/enabled", True)
    st.set("/rtx/reflections/enabled", True)
    st.set("/rtx/reflections/maxRoughness", 0.65)
    st.set("/rtx/translucency/enabled", True)


def spawn_makerspace_lighting(stage, preset: LightingPreset | None = None) -> None:
    """Create the makerspace light rig + equirectangular environment DomeLight under `/World/Lighting`."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    preset = preset or LightingPreset()
    UsdGeom.Xform.Define(stage, "/World/Lighting")

    # 1. Textured DomeLight (gives realistic environment reflections on steel/brass/aluminum fasteners)
    env_tex = generate_makerspace_envmap()
    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/HallDome")
    dome.CreateIntensityAttr(preset.dome_intensity)
    dome.CreateColorAttr(Gf.Vec3f(*preset.dome_rgb))
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(env_tex)))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    # 2. Soft overhead key distant light
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/OverheadKey")
    key.CreateIntensityAttr(preset.key_intensity)
    key.CreateAngleAttr(preset.key_angle_deg)
    key.CreateColorAttr(Gf.Vec3f(*preset.key_rgb))
    xf = UsdGeom.Xformable(key.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddRotateXYZOp().Set(Gf.Vec3f(14.0, -18.0, 0.0))

    # 3. Six overhead fluorescent LED ceiling panel RectLights spanning the enclosed makerspace
    # Placed at z=2.30m (strictly below the ceiling housings at z=2.38m and roof at z=2.75m)
    panel_coords = [
        ("CeilPanel_0", (-1.6, -1.6, 2.30)),
        ("CeilPanel_1", (-1.6, 0.0, 2.30)),
        ("CeilPanel_2", (-1.6, 1.6, 2.30)),
        ("CeilPanel_3", (0.2, -1.6, 2.30)),
        ("CeilPanel_4", (0.2, 0.0, 2.30)),
        ("CeilPanel_5", (0.2, 1.6, 2.30)),
    ]
    for name, pos in panel_coords:
        rect = UsdLux.RectLight.Define(stage, f"/World/Lighting/{name}")
        rect.CreateWidthAttr(1.90)
        rect.CreateHeightAttr(0.32)
        rect.CreateIntensityAttr(preset.strip_intensity)
        rect.CreateColorAttr(Gf.Vec3f(*preset.strip_rgb))
        rxf = UsdGeom.Xformable(rect.GetPrim())
        rxf.ClearXformOpOrder()
        rxf.AddTranslateOp().Set(Gf.Vec3d(*pos))

    # 4. Cool daylight area light pouring through the -X glass window bay into the lab
    win = UsdLux.RectLight.Define(stage, "/World/Lighting/WindowDaylight")
    win.CreateWidthAttr(2.0)
    win.CreateHeightAttr(3.8)
    win.CreateIntensityAttr(preset.window_intensity)
    win.CreateColorAttr(Gf.Vec3f(*preset.window_rgb))
    wxf = UsdGeom.Xformable(win.GetPrim())
    wxf.ClearXformOpOrder()
    wxf.AddTranslateOp().Set(Gf.Vec3d(-3.55, 0.0, 1.05))
    wxf.AddRotateYOp().Set(-90.0)  # Local -Z points toward +X (into the room)

    # 5. Soft indoor bounce SphereLights on the camera/+X sides so the UR12e and pedestal stay crisp
    for name, pos in [
        ("BounceFill_0", (1.8, -1.5, 1.35)),
        ("BounceFill_1", (1.8, 1.5, 1.35)),
    ]:
        side = UsdLux.SphereLight.Define(stage, f"/World/Lighting/{name}")
        side.CreateRadiusAttr(0.75)
        side.CreateIntensityAttr(preset.fill_intensity)
        side.CreateColorAttr(Gf.Vec3f(*preset.fill_rgb))
        sxf = UsdGeom.Xformable(side.GetPrim())
        sxf.ClearXformOpOrder()
        sxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
