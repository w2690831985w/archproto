"""两栋带内部楼层与隔间布局的测试建筑脚本：
- 楼梯间（楼板开洞 + 双跑楼梯 + 扶手 + 门框）
- 电梯（电梯井 + 金属门框 + 双开电梯门 + 首层轿厢）
- 房间隔间（隔墙 + 敞开洞口 + 门框，无家具）
- 高透明度玻璃（BLEND, alpha=0.18，可透视看到内部）

运行方式:
    python examples/interior_buildings_test.py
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
from archproto.geometry.exporter import export_tile_dual_lod


def rect_fp(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def _render_transparent_preview(scene: trimesh.Scene, out_png: Path, title: str, views=None):
    if views is None:
        views = [(20, -64, "3/4 Transparent Exterior"), (58, -82, "High Cutaway Overview")]
    fig = plt.figure(figsize=(11, 5.0), dpi=130)

    meshes = []
    bmins, bmaxs = [], []
    for node_name in scene.graph.nodes_geometry:
        T, gname = scene.graph[node_name]
        geom = scene.geometry[gname]
        # Skip roof/ceiling in high cutaway? Keep exterior walls + transparent glass; hide only int_ceiling for second view
        verts = trimesh.transformations.transform_points(geom.vertices, T)
        faces = geom.faces
        col = (0.76, 0.76, 0.76, 1.0)
        mat = getattr(geom.visual, "material", None)
        is_glass = False
        if mat is not None:
            alpha_mode = getattr(mat, "alphaMode", None)
            factor = getattr(mat, "baseColorFactor", None)
            if factor is not None:
                f = np.asarray(factor, dtype=np.float32)
                if f.max() > 1.5:
                    f = f / 255.0
                if alpha_mode == "BLEND" or f[3] < 0.9:
                    is_glass = True
                    col = (0.55, 0.78, 0.92, float(min(0.22, f[3])))
                else:
                    col = (float(f[0]), float(f[1]), float(f[2]), 1.0)
            tex = getattr(mat, "baseColorTexture", None)
            if tex is not None and not is_glass:
                arr = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
                rgb = arr.reshape(-1, 3).mean(axis=0)
                col = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
        meshes.append((gname, verts, faces, col, is_glass))
        bmins.append(verts.min(axis=0))
        bmaxs.append(verts.max(axis=0))

    bmin, bmax = np.min(bmins, axis=0), np.max(bmaxs, axis=0)
    mid = 0.5 * (bmin + bmax)
    span = max(float(np.max(bmax - bmin)), 1.0) * 0.56

    for idx, (elev, azim, sub) in enumerate(views, start=1):
        ax = fig.add_subplot(1, len(views), idx, projection="3d")
        er, ar = np.radians(elev), np.radians(azim)
        cam_dir = np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)], dtype=np.float32)
        light = np.array([-0.4, -0.7, 0.7], dtype=np.float32)
        light /= np.linalg.norm(light)
        op_tris, op_cols, tr_tris, tr_cols = [], [], [], []
        for gname, verts, faces, col, is_glass in meshes:
            # In high cutaway view, hide top ceiling/parapet slab slightly to inspect interior clearly
            if idx == 2 and ("int_ceiling" in gname or ("int_slab" in gname and verts[:, 2].max() > bmax[2] - 4.0)):
                continue
            tris = verts[faces]
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9)
            shade = np.clip(0.62 + 0.38 * (fn @ light), 0.40, 1.05)
            fcols = np.clip(np.array(col[:3])[None, :] * shade[:, None], 0.0, 1.0)
            rgba = np.column_stack([fcols, np.full(len(fcols), col[3])])
            if is_glass:
                tr_tris.append(tris)
                tr_cols.append(rgba)
            else:
                op_tris.append(tris)
                op_cols.append(rgba)

        if op_tris:
            T_op, C_op = np.vstack(op_tris), np.vstack(op_cols)
            ord_op = np.argsort(T_op.mean(axis=1) @ cam_dir)
            ax.add_collection3d(Poly3DCollection(T_op[ord_op], facecolors=C_op[ord_op], edgecolors=(0.15, 0.15, 0.15, 0.08), linewidths=0.2))
        if tr_tris:
            T_tr, C_tr = np.vstack(tr_tris), np.vstack(tr_cols)
            ord_tr = np.argsort(T_tr.mean(axis=1) @ cam_dir)
            ax.add_collection3d(Poly3DCollection(T_tr[ord_tr], facecolors=C_tr[ord_tr], edgecolors="none"))

        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(max(0.0, mid[2] - span * 0.72), mid[2] + span * 0.78)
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


def _render_floorplan_2d(scene: trimesh.Scene, out_png: Path, z_slice: float, title: str):
    """Render clean 2D horizontal cross-section of interior walls, stairwell, elevator & door frames."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=130)
    cmap = {
        "int_room_wall": "#D8D0C4",
        "int_room_div": "#D8D0C4",
        "int_room_dframe": "#5C3D28",
        "int_stair_wall": "#8D95A0",
        "int_stair_dframe": "#5C3D28",
        "int_stair_win_frame": "#2B3038",
        "int_stair_win_glass": "#8CC4E4",
        "int_stair_step": "#6E7782",
        "int_stair_land": "#6E7782",
        "int_elev_wall": "#6F7884",
        "int_elev_dframe": "#2B3038",
        "int_elev_door": "#9FAAB8",
    }
    for node_name in scene.graph.nodes_geometry:
        T, gname = scene.graph[node_name]
        matched = next((k for k in cmap if k in gname), None)
        if not matched:
            continue
        pts = trimesh.transformations.transform_points(scene.geometry[gname].vertices, T)
        if pts[:, 2].min() <= z_slice <= pts[:, 2].max():
            x0, x1 = pts[:, 0].min(), pts[:, 0].max()
            y0, y1 = pts[:, 1].min(), pts[:, 1].max()
            rect = plt.Rectangle((x0, y0), max(0.05, x1 - x0), max(0.05, y1 - y0), facecolor=cmap[matched], edgecolor="#222222", linewidth=0.6)
            ax.add_patch(rect)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    work_dir = repo_root / ".archproto_work"
    out_dir = repo_root.parent / "interior_test_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    asset_lib = AssetLibrary(work_dir / "assets", work_dir / "staging")
    asset_lib.init_or_sync(force_rebuild=False)
    mat_lib = MaterialLibrary(work_dir / "materials")
    mat_lib.init_library()
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    specs = [
        {
            "id": "bldg_01_glass_office_3f",
            "title": "Building 1: 3F Glass Office (Double-Loaded Corridor + Stairwell + Elevator + Rooms)",
            "fp": rect_fp(0.0, 0.0, 16.0, 11.0),
            "height": 11.4,
            "slice_z": 1.4,
            "grammar": {
                "building_id": "bldg_01_glass_office_3f",
                "building_type": "public",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "三层透明玻璃幕墙办公楼（双面内廊+楼梯间+电梯+带门框房间）",
                "material_spec": {
                    "wall_pattern": "metal_panel", "wall_mat_id": "mat_metal_panel",
                    "base_color_hex": "#DCE2E8", "secondary_color_hex": "#B8C2CC",
                    "accent_color_hex": "#45505C", "glass_tint_hex": "#9CCCE6",
                    "pattern_scale": 1.0, "mottle_strength": 0.12, "metallic": 0.22, "roughness_base": 0.38,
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
                    {"tier_name": "podium", "fixed_height_m": 4.2, "height_ratio": 0.36, "inset_m": 0.0, "floor_height_m": 4.2,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["ground_lobby_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
                    {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.64, "inset_m": 0.0, "floor_height_m": 3.6,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_modern_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
                ],
            },
            "layout": {
                "layout_concept": "平屋顶",
                "roof_type": "flat_modern", "roof_color_hex": "#5C6670", "roof_mat_id": "auto",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
        {
            "id": "bldg_02_arcade_house_2f",
            "title": "Building 2: 2F Glass-Front Small Building (Corridor + Stairwell + Elevator + Rooms)",
            "fp": rect_fp(22.0, 0.0, 13.0, 9.5),
            "height": 7.6,
            "slice_z": 1.4,
            "grammar": {
                "building_id": "bldg_02_arcade_house_2f",
                "building_type": "public",
                "climate_zone": "hot_summer_cold_winter",
                "design_concept": "两层透明玻璃小楼（南向退进外廊+楼梯间+电梯+带门框隔间）",
                "material_spec": {
                    "wall_pattern": "stone_blocks", "wall_mat_id": "mat_stone_limestone",
                    "base_color_hex": "#E4DDD0", "secondary_color_hex": "#C8BFA8",
                    "accent_color_hex": "#525860", "glass_tint_hex": "#9CCCE6",
                    "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.10, "roughness_base": 0.68,
                },
                "trims": {
                    "entrance_door": "door_classic_arch_01",
                    "pilaster": "pilaster_stone_column_01",
                    "belt_course": "belt_ledge_modern_01",
                    "corner": "corner_stone_classic_01",
                    "filler": "wall_filler_solid_01",
                    "roof_edge": "roof_parapet_modern_01",
                },
                "tiers": [
                    {"tier_name": "floor1", "fixed_height_m": 4.0, "height_ratio": 0.52, "inset_m": 0.0, "floor_height_m": 4.0,
                     "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                     "main_rhythm": ["bay_panoramic_wide_01"], "side_rhythm": ["bay_modern_glass_01"],
                     "corridor_depth_m": 1.8, "corridor_sides": ["S"], "corridor_column_spacing_m": 3.4,
                     "corridor_railing": False, "corridor_open_ends": True},
                    {"tier_name": "floor2", "fixed_height_m": 0.0, "height_ratio": 0.48, "inset_m": 0.0, "floor_height_m": 3.6,
                     "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                     "main_rhythm": ["bay_panoramic_wide_01"], "side_rhythm": ["bay_modern_glass_01"],
                     "corridor_depth_m": 1.8, "corridor_sides": ["S"], "corridor_column_spacing_m": 3.4,
                     "corridor_railing": True, "corridor_open_ends": True},
                ],
            },
            "layout": {
                "layout_concept": "平屋顶",
                "roof_type": "flat_modern", "roof_color_hex": "#5C6670", "roof_mat_id": "auto",
                "extra_entrances": [], "facade_attachments": [], "rooftop_features": [],
            },
        },
    ]

    master_scene = trimesh.Scene()
    for sp in specs:
        g = DynGrammar.model_validate(sp["grammar"])
        layout = FunctionalLayoutPlan.model_validate(sp["layout"])
        ind_scene = trimesh.Scene()
        sh = assemble_building_shell(
            ind_scene, sp["id"], sp["fp"], sp["height"], g, asset_lib, mat_lib,
            seed=42, layout=layout, build_interior=True, include_elevator=True, glass_alpha=0.13,
        )
        apply_functional_layout(ind_scene, sp["id"], sp["fp"], sp["height"], g, layout, mat_lib, shell_meta=sh)
        _render_transparent_preview(ind_scene, out_dir / f"{sp['id']}.png", sp["title"])
        _render_floorplan_2d(ind_scene, out_dir / f"{sp['id']}_floorplan_1f.png", sp["slice_z"], f"{sp['id']} - 1F Interior Plan (z={sp['slice_z']}m)")
        xs = [p[0] for p in sp["fp"]]
        ys = [p[1] for p in sp["fp"]]
        export_tile_dual_lod(
            ind_scene,
            out_dir / f"{sp['id']}.glb",
            out_dir / f"{sp['id']}_lite.glb",
            [min(xs), min(ys), max(xs), max(ys)],
            mat_lib, add_ground=True, use_gltfpack=False,
        )

        sh_m = assemble_building_shell(
            master_scene, sp["id"], sp["fp"], sp["height"], g, asset_lib, mat_lib,
            seed=42, layout=layout, build_interior=True, include_elevator=True, glass_alpha=0.13,
        )
        apply_functional_layout(master_scene, sp["id"], sp["fp"], sp["height"], g, layout, mat_lib, shell_meta=sh_m)
        print(f"[OK] {sp['id']}: interior={sh_m['audit']['interior']}")

    combined = out_dir / "interior_buildings_showcase.glb"
    export_tile_dual_lod(
        master_scene, combined, out_dir / "interior_buildings_showcase_lite.glb",
        [0.0, 0.0, 35.0, 11.0], mat_lib, add_ground=True, use_gltfpack=False,
    )
    print(f"[DONE] Combined GLB: {combined}")
    print(f"[DONE] Previews under: {out_dir}")


if __name__ == "__main__":
    sys.exit(main() or 0)
