"""Makerspace RTX lighting rig and render settings (adapted from dlsj/sim/twin/lighting/rig.py).

Key photorealism settings:
  - /rtx/sceneDb/ambientLightIntensity = 0.0 (removes flat unshadowed washout, preserves contact shadows)
  - /rtx/post/aa/op = 4 (native-resolution DLAA instead of 2/3-res DLSS so small M6/M8 fasteners stay sharp)
  - Occluded DomeLight + overhead linear LED RectLights (matching the makerspace ceiling strips)
"""
from __future__ import annotations

import numpy as np


def apply_rtx_settings(render_cfg: dict):
    import carb.settings

    settings = carb.settings.get_settings()
    settings.set("/rtx/post/aa/op", int(render_cfg.get("aa_op", 4)))
    settings.set("/rtx/sceneDb/ambientLightIntensity", float(render_cfg.get("ambient_light_intensity", 0.0)))
    settings.set("/rtx/directLighting/sampledLighting/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/indirectDiffuse/enabled", True)


def build_lighting_rig(stage, light_cfg: dict, rng: np.random.Generator | None = None, dr_scale: float = 0.0):
    from pxr import Gf, UsdGeom, UsdLux

    def _jitter(val: float, frac: float = 0.20) -> float:
        if rng is None or dr_scale <= 0.0:
            return float(val)
        return float(val * (1.0 + rng.uniform(-frac, frac) * dr_scale))

    # 1. Occluded dome light (ambient room bounce)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(_jitter(light_cfg["dome_intensity"], 0.25))
    dome.CreateColorAttr(Gf.Vec3f(*light_cfg["dome_rgb"]))

    # 2. Overhead linear LED ceiling strips (USD RectLights shining straight down -Z)
    for i, tube in enumerate(light_cfg["ceiling_tubes"]):
        rl = UsdLux.RectLight.Define(stage, f"/World/Lights/CeilingTube_{i}")
        rl.CreateWidthAttr(float(tube["size"][0]))
        rl.CreateHeightAttr(float(tube["size"][1]))
        rl.CreateIntensityAttr(_jitter(tube["intensity"], 0.20))
        rl.CreateColorAttr(Gf.Vec3f(*tube["rgb"]))
        xf = UsdGeom.Xformable(rl.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, tube["pos"])))

    # 3. Warm side fill lamp (SphereLight)
    sf = light_cfg.get("side_fill")
    if sf:
        sl = UsdLux.SphereLight.Define(stage, "/World/Lights/SideFill")
        sl.CreateRadiusAttr(float(sf["radius"]))
        sl.CreateIntensityAttr(_jitter(sf["intensity"], 0.25))
        sl.CreateColorAttr(Gf.Vec3f(*sf["rgb"]))
        xf = UsdGeom.Xformable(sl.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, sf["pos"])))
