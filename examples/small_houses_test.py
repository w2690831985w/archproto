"""单栋小房子综合测试脚本：验证大门纹理/造型、双侧封口阳台、外廊/骑楼连廊。

运行方式:
    python examples/small_houses_test.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell


def rect_fp(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def _render_scene_snapshot(scene: trimesh.Scene, out_png: Path, title: str, views=None):
    if views is None:
        views = [(18, -68, "Front-Right 3/4"), (14, -112, "Front-Left 3/4")]
    fig = plt.figure(figsize=(10, 4.8), dpi=130)

    meshes = []
    bmins, bmaxs = [], []
    for node_name in scene.graph.nodes_geometry:
        T, gname = scene.graph[node_name]
        geom = scene.geometry[gname]
        verts = trimesh.transformations.transform_points(geom.vertices, T)
        faces = geom.faces
        col = (0.72, 0.72, 0.72, 1.0)
        mat = getattr(geom.visual, "material", None)
        if mat is not None:
            tex = getattr(mat, "baseColorTexture", None)
            if tex is not None:
                arr = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
                mean_rgb = arr.reshape(-1, 3).mean(axis=0)
                col = (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), 1.0)
            elif getattr(mat, "baseColorFactor", None) is not None:
                f = np.asarray(mat.baseColorFactor, dtype=np.float32)
                if f.max() > 1.5:
                    f = f / 255.0
                col = (float(f[0]), float(f[1]), float(f[2]), 1.0)
        meshes.append((verts, faces, col))
        bmins.append(verts.min(axis=0))
        bmaxs.append(verts.max(axis=0))

    bmin = np.min(bmins, axis=0)
    bmax = np.max(bmaxs, axis=0)
    mid = 0.5 * (bmin + bmax)
    span = max(float(np.max(bmax - bmin)), 1.0) * 0.58

    for idx, (elev, azim, sub) in enumerate(views, start=1):
        ax = fig.add_subplot(1, len(views), idx, projection="3d")
        er, ar = np.radians(elev), np.radians(azim)
        cam_dir = np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)], dtype=np.float32)
        light = np.array([-0.45, -0.75, 0.65], dtype=np.float32)
        light /= np.linalg.norm(light)
        all_tris, all_cols = [], []
        for verts, faces, col in meshes:
            tris = verts[faces]
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nl = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
            fn = fn / nl
            shade = np.clip(0.58 + 0.42 * (fn @ light), 0.35, 1.05)
            fcols = np.clip(np.array(col[:3])[None, :] * shade[:, None], 0.0, 1.0)
            rgba = np.column_stack([fcols, np.full(len(fcols), col[3])])
            all_tris.append(tris)
            all_cols.append(rgba)
        T = np.vstack(all_tris)
        C = np.vstack(all_cols)
        depths = T.mean(axis=1) @ cam_dir
        order = np.argsort(depths)
        ax.add_collection3d(Poly3DCollection(T[order], facecolors=C[order], edgecolors="none"))
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(max(0.0, mid[2] - span * 0.72), mid[2] + span * 0.85)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(sub, fontsize=9)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    work_dir = repo_root / ".archproto_work"
    out_dir = repo_root.parent / "small_houses_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Rebuild assets so updated doors & balconies overwrite cached GLBs
    asset_lib = AssetLibrary(work_dir / "assets", work_dir / "staging")
    asset_lib.init_or_sync(force_rebuild=True)
    mat_lib = MaterialLibrary(work_dir / "materials")
    mat_lib.init_library()
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    # Also render direct SDK preview PNGs for updated doors & balconies
    specs = [
        {
            "id": "house_01_brick_door",
            "title": "House 1: Brick Cottage + Wooden Double Door (door_classic_arch_01)",
            "fp": rect_fp(0.0, 0.0, 10.5, 8.0),
            "height": 7.0,
            "grammar": {
                "building_id": "house_01_brick_door",
                "building_type": "residential",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "红砖小洋房，木质双开入户门",
                "material_spec": {
                    "wall_pattern": "brick", "wall_mat_id": "mat_brick_red",
                    "base_color_hex": "#CC7456", "secondary_color_hex": "#A45A42",
                    "accent_color_hex": "#E8DFD0", "glass_tint_hex": "#7EA8C0",
                    "pattern_scale": 1.0, "mottle_strength": 0.22, "metallic": 0.06, "roughness_base": 0.78,
                },
                "trims": {
                    "entrance_door": "door_classic_arch_01",
                    "pilaster": "pilaster_stone_column_01",
                    "belt_course": "belt_cornice_classic_01",
                    "corner": "corner_stone_classic_01",
                    "filler": "wall_filler_solid_01",
                    "roof_edge": "roof_cornice_classic_01",
                },
                "tiers": [
                    {"tier_name": "ground", "fixed_height_m": 3.8, "height_ratio": 0.55, "inset_m": 0.0, "floor_height_m": 3.8,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["bay_brick_classic_01"], "side_rhythm": ["bay_residential_std_01"]},
                    {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.45, "inset_m": 0.0, "floor_height_m": 3.2,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"]},
                ],
            },
            "layout": {
                "layout_concept": "双坡红陶瓦屋顶",
                "roof_type": "pitched_gable", "roof_color_hex": "#9A4A36", "roof_mat_id": "mat_roof_terracotta",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
        {
            "id": "house_02_balcony_fixed",
            "title": "House 2: 3F Townhouse + Symmetric Capped Balconies (No Side Wall)",
            "fp": rect_fp(16.0, 0.0, 11.0, 8.5),
            "height": 10.2,
            "grammar": {
                "building_id": "house_02_balcony_fixed",
                "building_type": "residential",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "三层现代阳台小楼，双侧玻璃护栏封口",
                "material_spec": {
                    "wall_pattern": "stone_blocks", "wall_mat_id": "mat_stone_limestone",
                    "base_color_hex": "#EAE4D8", "secondary_color_hex": "#D2C8B8",
                    "accent_color_hex": "#4A4E54", "glass_tint_hex": "#86BCD8",
                    "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.10, "roughness_base": 0.68,
                },
                "trims": {
                    "entrance_door": "door_grand_canopy_01",
                    "pilaster": "pilaster_metal_fin_01",
                    "belt_course": "belt_ledge_modern_01",
                    "corner": "corner_metal_dark_01",
                    "filler": "wall_filler_solid_01",
                    "roof_edge": "roof_parapet_modern_01",
                },
                "tiers": [
                    {"tier_name": "ground", "fixed_height_m": 3.8, "height_ratio": 0.38, "inset_m": 0.0, "floor_height_m": 3.8,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"]},
                    {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.62, "inset_m": 0.0, "floor_height_m": 3.2,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_minimal_balcony_01"], "side_rhythm": ["bay_residential_std_01"]},
                ],
            },
            "layout": {
                "layout_concept": "退台露台屋顶",
                "roof_type": "villa_open_terrace", "roof_color_hex": "#5C6670", "roof_mat_id": "auto",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
        {
            "id": "house_03_arcade_corridor",
            "title": "House 3: Front Arcade Colonnade (Ground 2.6m) + Upper Corridor (2.0m)",
            "fp": rect_fp(33.0, 0.0, 12.5, 9.0),
            "height": 7.6,
            "grammar": {
                "building_id": "house_03_arcade_corridor",
                "building_type": "public",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "底层骑楼连廊 + 二层外廊小楼",
                "material_spec": {
                    "wall_pattern": "concrete", "wall_mat_id": "mat_concrete_smooth",
                    "base_color_hex": "#E4E0D8", "secondary_color_hex": "#C8C2B8",
                    "accent_color_hex": "#565B63", "glass_tint_hex": "#82B4D0",
                    "pattern_scale": 1.0, "mottle_strength": 0.16, "metallic": 0.12, "roughness_base": 0.70,
                },
                "trims": {
                    "entrance_door": "door_grand_canopy_01",
                    "pilaster": "pilaster_metal_fin_01",
                    "belt_course": "belt_ledge_modern_01",
                    "corner": "corner_metal_dark_01",
                    "filler": "wall_filler_solid_01",
                    "roof_edge": "roof_parapet_modern_01",
                },
                "tiers": [
                    {"tier_name": "arcade_1f", "fixed_height_m": 4.2, "height_ratio": 0.55, "inset_m": 0.0, "floor_height_m": 4.2,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["bay_brick_classic_01"], "side_rhythm": ["bay_residential_std_01"],
                     "corridor_depth_m": 2.6, "corridor_sides": ["S"], "corridor_column_spacing_m": 3.2,
                     "corridor_railing": False, "corridor_open_ends": True},
                    {"tier_name": "gallery_2f", "fixed_height_m": 0.0, "height_ratio": 0.45, "inset_m": 0.0, "floor_height_m": 3.4,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_sunshade_public_01"], "side_rhythm": ["bay_ribbed_side_wall_01"],
                     "corridor_depth_m": 2.0, "corridor_sides": ["S"], "corridor_column_spacing_m": 3.2,
                     "corridor_railing": True, "corridor_open_ends": True},
                ],
            },
            "layout": {
                "layout_concept": "平屋顶",
                "roof_type": "flat_modern", "roof_color_hex": "#5C6670", "roof_mat_id": "auto",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
        {
            "id": "house_04_wrap_gallery",
            "title": "House 4: Wrap-Around L-Shaped Corridor (S+E) + Hipped Slate Roof",
            "fp": rect_fp(51.5, 0.0, 12.0, 9.5),
            "height": 7.4,
            "grammar": {
                "building_id": "house_04_wrap_gallery",
                "building_type": "residential",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "双面转角环廊小院（南+东开敞外廊）",
                "material_spec": {
                    "wall_pattern": "stone_blocks", "wall_mat_id": "mat_stone_limestone",
                    "base_color_hex": "#DFD5C3", "secondary_color_hex": "#BFB29C",
                    "accent_color_hex": "#7D4E35", "glass_tint_hex": "#7FA8BE",
                    "pattern_scale": 1.0, "mottle_strength": 0.18, "metallic": 0.06, "roughness_base": 0.74,
                },
                "trims": {
                    "entrance_door": "door_classic_arch_01",
                    "pilaster": "pilaster_stone_column_01",
                    "belt_course": "belt_cornice_classic_01",
                    "corner": "corner_stone_classic_01",
                    "filler": "wall_filler_solid_01",
                    "roof_edge": "roof_cornice_classic_01",
                },
                "tiers": [
                    {"tier_name": "gallery_base", "fixed_height_m": 4.0, "height_ratio": 0.54, "inset_m": 0.0, "floor_height_m": 4.0,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"],
                     "corridor_depth_m": 2.3, "corridor_sides": ["S", "E"], "corridor_column_spacing_m": 3.0,
                     "corridor_railing": False, "corridor_open_ends": True},
                    {"tier_name": "gallery_top", "fixed_height_m": 0.0, "height_ratio": 0.46, "inset_m": 0.0, "floor_height_m": 3.4,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"],
                     "corridor_depth_m": 1.9, "corridor_sides": ["S", "E"], "corridor_column_spacing_m": 3.0,
                     "corridor_railing": True, "corridor_open_ends": True},
                ],
            },
            "layout": {
                "layout_concept": "四坡青瓦屋顶",
                "roof_type": "hipped_classic", "roof_color_hex": "#4A5460", "roof_mat_id": "mat_roof_slate",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
    ]

    master_scene = trimesh.Scene()
    for sp in specs:
        g = DynGrammar.model_validate(sp["grammar"])
        layout = FunctionalLayoutPlan.model_validate(sp["layout"])
        # Export individual house GLB + preview PNG
        ind_scene = trimesh.Scene()
        shell_ind = assemble_building_shell(ind_scene, sp["id"], sp["fp"], sp["height"], g, asset_lib, mat_lib, seed=42, layout=layout)
        apply_functional_layout(ind_scene, sp["id"], sp["fp"], sp["height"], g, layout, mat_lib, shell_meta=shell_ind)
        glb_path = out_dir / f"{sp['id']}.glb"
        ind_scene.export(glb_path)
        png_path = out_dir / f"{sp['id']}.png"
        _render_scene_snapshot(ind_scene, png_path, sp["title"])

        # Add to combined showcase scene
        shell_m = assemble_building_shell(master_scene, sp["id"], sp["fp"], sp["height"], g, asset_lib, mat_lib, seed=42, layout=layout)
        apply_functional_layout(master_scene, sp["id"], sp["fp"], sp["height"], g, layout, mat_lib, shell_meta=shell_m)
        audit = shell_m["audit"]
        print(
            f"[OK] {sp['id']}: door_mat={audit['materials']['door_mat_id']}, "
            f"corridor_edges={audit['corridor_edges_cnt']}, glb={glb_path.name}"
        )

    combined_glb = out_dir / "small_houses_showcase.glb"
    master_scene.export(combined_glb)
    _render_scene_snapshot(
        master_scene,
        out_dir / "small_houses_showcase.png",
        "4 Small Houses Showcase (Doors, Capped Balconies, Arcade & Wrap Corridor)",
        views=[(18, -76, "Overview Front-Right"), (12, -104, "Overview Front-Left")],
    )
    print(f"[DONE] Combined GLB: {combined_glb}")
    print(f"[DONE] Preview PNGs saved under: {out_dir}")


if __name__ == "__main__":
    sys.exit(main() or 0)
