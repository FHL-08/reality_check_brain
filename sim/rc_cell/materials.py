"""Native Isaac Sim OmniPBR material builders for photorealistic RTX rendering.

Uses OmniPBR.mdl (native RTX shader) for all diffuse/textured/metallic/normal-mapped
materials and OmniSurfaceLite/emissive OmniPBR for unlit backdrops, avoiding
UsdPreviewSurface texture-slot collisions in Isaac Sim 6.2.
"""
from __future__ import annotations

import numpy as np


def srgb_to_linear(rgb255) -> tuple[float, float, float]:
    c = np.clip(np.asarray(rgb255, dtype=float) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in lin)


def preview_material(
    stage,
    path: str,
    rgb255=(255, 255, 255),
    roughness: float = 0.5,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.05,
    specular: float = 0.5,
    texture: str | None = None,
    normal_texture: str | None = None,
    emissive: bool = False,
    wrap: str = "clamp",
    uv_scale: tuple[float, float] = (1.0, 1.0),
):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

    col = srgb_to_linear(rgb255)

    if emissive:
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(800.0)
        if texture:
            sh.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
            sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        else:
            sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
    else:
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
        if texture:
            sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        if normal_texture:
            sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_texture)))
            sh.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(0.75)

    if uv_scale != (1.0, 1.0):
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*map(float, uv_scale)))

    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    mat.CreateDisplacementOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    mat.CreateVolumeOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def bind_material(prim, material, stronger: bool = True):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material,
        UsdShade.Tokens.strongerThanDescendants if stronger else UsdShade.Tokens.weakerThanDescendants,
    )
