"""USD PreviewSurface PBR material factory for felt mat, plywood, metals, chips, and playing cards."""
from __future__ import annotations

from pathlib import Path


def create_pbr_material(
    stage,
    prim_path: str,
    diffuse_rgb: tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.5,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.1,
    albedo_tex: str | Path | None = None,
    normal_tex: str | Path | None = None,
):
    """Define and return a UsdShade.Material with UsdPreviewSurface (+ optional albedo/normal maps)."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, prim_path)
    shader = UsdShade.Shader.Define(stage, f"{prim_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))

    st_reader = None
    if albedo_tex is not None or normal_tex is not None:
        st_reader = UsdShade.Shader.Define(stage, f"{prim_path}/STReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    if albedo_tex is not None:
        tex = UsdShade.Shader.Define(stage, f"{prim_path}/AlbedoTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(albedo_tex))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_rgb))

    if normal_tex is not None:
        ntex = UsdShade.Shader.Define(stage, f"{prim_path}/NormalTex")
        ntex.CreateIdAttr("UsdUVTexture")
        ntex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(normal_tex))
        ntex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        ntex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(ntex.ConnectableAPI(), "rgb")

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def build_material_library(stage, poker_manifest: dict) -> dict[str, object]:
    """Build the full PBR material library under `/World/Looks`."""
    from pxr import UsdGeom

    UsdGeom.Scope.Define(stage, "/World/Looks")
    mats = {}

    # Surfaces
    mats["felt_mat"] = create_pbr_material(
        stage, "/World/Looks/FeltMat",
        roughness=0.92, metallic=0.0,
        albedo_tex=poker_manifest["mat_albedo"],
        normal_tex=poker_manifest["mat_normal"],
    )
    mats["plywood"] = create_pbr_material(
        stage, "/World/Looks/Plywood",
        roughness=0.62, metallic=0.0, clearcoat=0.35, clearcoat_roughness=0.18,
        albedo_tex=poker_manifest["wood_albedo"],
        normal_tex=poker_manifest["wood_normal"],
    )
    mats["steel_edge"] = create_pbr_material(
        stage, "/World/Looks/SteelEdge",
        diffuse_rgb=(0.74, 0.76, 0.78), roughness=0.32, metallic=0.88,
    )
    mats["pedestal"] = create_pbr_material(
        stage, "/World/Looks/Pedestal",
        diffuse_rgb=(0.14, 0.16, 0.19), roughness=0.55, metallic=0.45,
    )
    mats["floor"] = create_pbr_material(
        stage, "/World/Looks/ConcreteFloor",
        diffuse_rgb=(0.48, 0.48, 0.47), roughness=0.88, metallic=0.0,
    )

    # Metallic fasteners & machined fixture
    mats["steel_zinc"] = create_pbr_material(
        stage, "/World/Looks/SteelZinc",
        diffuse_rgb=(0.78, 0.80, 0.83), roughness=0.22, metallic=0.94,
    )
    mats["steel_dark"] = create_pbr_material(
        stage, "/World/Looks/SteelDark",
        diffuse_rgb=(0.20, 0.21, 0.23), roughness=0.30, metallic=0.85,
    )
    mats["brass"] = create_pbr_material(
        stage, "/World/Looks/Brass",
        diffuse_rgb=(0.86, 0.69, 0.30), roughness=0.24, metallic=0.92,
    )
    mats["aluminum"] = create_pbr_material(
        stage, "/World/Looks/AluminumFixture",
        diffuse_rgb=(0.76, 0.78, 0.80), roughness=0.28, metallic=0.90,
    )

    # Matte 3D-printed PLA / PETG materials (competition domain randomization & real-hardware parity)
    pla_palette = {
        "pla_orange": (0.91, 0.41, 0.12),
        "pla_blue": (0.16, 0.42, 0.82),
        "pla_white": (0.93, 0.93, 0.91),
        "pla_grey": (0.50, 0.52, 0.55),
        "pla_yellow": (0.92, 0.78, 0.14),
        "pla_teal": (0.14, 0.65, 0.64),
        "pla_red": (0.82, 0.18, 0.18),
        "pla_green": (0.18, 0.64, 0.34),
        "pla_black": (0.16, 0.17, 0.19),
    }
    for pname, rgb in pla_palette.items():
        camel = "".join(tok.capitalize() for tok in pname.split("_"))
        mats[pname] = create_pbr_material(
            stage, f"/World/Looks/{camel}",
            diffuse_rgb=rgb, roughness=0.58, metallic=0.0, clearcoat=0.05, clearcoat_roughness=0.35,
        )

    # Poker chips & deck (textured casino edge spots + red lattice deck back)
    chip_tex = poker_manifest.get("chip_textures", {})
    mats["chip_red"] = create_pbr_material(
        stage, "/World/Looks/ChipRed",
        diffuse_rgb=(0.68, 0.11, 0.13), roughness=0.34, clearcoat=0.35, clearcoat_roughness=0.15,
        albedo_tex=chip_tex.get("chip_red"),
    )
    mats["chip_blue"] = create_pbr_material(
        stage, "/World/Looks/ChipBlue",
        diffuse_rgb=(0.12, 0.20, 0.56), roughness=0.34, clearcoat=0.35, clearcoat_roughness=0.15,
        albedo_tex=chip_tex.get("chip_blue"),
    )
    mats["chip_white"] = create_pbr_material(
        stage, "/World/Looks/ChipWhite",
        diffuse_rgb=(0.90, 0.90, 0.88), roughness=0.32, clearcoat=0.35, clearcoat_roughness=0.15,
        albedo_tex=chip_tex.get("chip_white"),
    )
    mats["card_deck"] = create_pbr_material(
        stage, "/World/Looks/CardDeck",
        diffuse_rgb=(0.76, 0.10, 0.12), roughness=0.32, clearcoat=0.40, clearcoat_roughness=0.12,
        albedo_tex=poker_manifest.get("deck_texture"),
    )

    # 3D ArUco marker paper cards
    for i, tex_path in enumerate(poker_manifest.get("aruco_textures", [])):
        mats[f"aruco_{i}"] = create_pbr_material(
            stage, f"/World/Looks/Aruco_{i}",
            roughness=0.72, metallic=0.0,
            albedo_tex=tex_path,
        )

    # Individual card face materials
    for i, tex_path in enumerate(poker_manifest["card_textures"]):
        mats[f"card_{i}"] = create_pbr_material(
            stage, f"/World/Looks/Card_{i}",
            roughness=0.30, clearcoat=0.45, clearcoat_roughness=0.10,
            albedo_tex=tex_path,
        )

    # Unlit 360-degree makerspace hall panorama cylinder (like dlsj's HallVisual)
    if poker_manifest.get("hall_cylinder"):
        from pxr import Gf, Sdf, UsdShade

        hmat = UsdShade.Material.Define(stage, "/World/Looks/HallCylinder")
        hsh = UsdShade.Shader.Define(stage, "/World/Looks/HallCylinder/Shader")
        hsh.CreateIdAttr("UsdPreviewSurface")
        hsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        hsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        st = UsdShade.Shader.Define(stage, "/World/Looks/HallCylinder/STReader")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        htex = UsdShade.Shader.Define(stage, "/World/Looks/HallCylinder/Tex")
        htex.CreateIdAttr("UsdUVTexture")
        htex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(poker_manifest["hall_cylinder"]))
        htex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        htex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        hsh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(htex.ConnectableAPI(), "rgb")
        hmat.CreateSurfaceOutput().ConnectToSource(hsh.ConnectableAPI(), "surface")
        mats["hall_cylinder"] = hmat

    return mats
