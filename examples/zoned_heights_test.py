"""分区域不同高度建筑综合测试脚本（两种控制输入全覆盖）：

1. 输入方式一（底面矢量图中画区域，精细控制）：
   - 通过 GeoJSON 矢量底图（同 bldg_id 多区域 + height_zones_gis 独立分区图层）驱动 ArchDistrictPipeline
   - 案例 1: L 型建筑两段不同高度（南横段 12m + 西竖段 24m）
   - 案例 2: 两个四分之一重叠矩形（16x12m，低矩形 12m + 高矩形 26m，重叠区 48m² 由高矩形主导）
   - 案例 3: 四折锯齿折线型建筑（4 段矢量分区：10.5m / 24m / 14.5m / 20m）
   - 案例 4: U 型合院双塔（中间连桥 10.5m + 左塔 22m + 右塔 28m，上层自动分裂为双塔）

2. 输入方式二（结构化提示词指定简单图形划分区域）：
   - 通过自然语言结构化提示词（parse_height_zoning_prompt）与结构化 HeightZoningPlan 驱动
   - 案例 5: L 型底面 + 提示词 "L型两段，长段24米，短段12米"
   - 案例 6: 提示词 "三折折线型建筑，宽10米，各段高12m、26m、16m"
   - 案例 7: 结构化 HeightZoningPlan 4 折阶梯折线（11m / 18m / 27m / 14m，分区域配不同外墙色）
   - 案例 8: 提示词 "两个四分之一重叠矩形，16x12m，低区11米，高区25米"

运行方式:
    conda run -n archproto python examples/zoned_heights_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
import yaml
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.geometry import Polygon

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.config import ArchProtoConfig
from archproto.district.pipeline import ArchDistrictPipeline
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell
from archproto.geometry.height_zones import (
    HeightZoningPlan,
    parse_height_zoning_prompt,
    resolve_height_zones,
)
from archproto.llm.heuristic import HeuristicBackend


def _rect(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def _render_scene_snapshot(scene: trimesh.Scene, out_png: Path, title: str, views=None):
    if views is None:
        views = [(24, -62, "Front-Right 3/4"), (22, -122, "Front-Left 3/4")]
    fig = plt.figure(figsize=(11.5, 5.2), dpi=135)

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
    span = max(float(np.max(bmax - bmin)), 1.0) * 0.56

    for idx, (elev, azim, sub) in enumerate(views, start=1):
        ax = fig.add_subplot(1, len(views), idx, projection="3d")
        er, ar = np.radians(elev), np.radians(azim)
        cam_dir = np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)], dtype=np.float32)
        light = np.array([-0.42, -0.72, 0.68], dtype=np.float32)
        light /= np.linalg.norm(light)
        all_tris, all_cols = [], []
        for verts, faces, col in meshes:
            tris = verts[faces]
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nl = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
            fn = fn / nl
            shade = np.clip(0.56 + 0.44 * (fn @ light), 0.34, 1.05)
            fcols = np.clip(np.array(col[:3])[None, :] * shade[:, None], 0.0, 1.0)
            rgba = np.column_stack([fcols, np.full(len(fcols), col[3])])
            all_tris.append(tris)
            all_cols.append(rgba)
        T_all = np.vstack(all_tris)
        C_all = np.vstack(all_cols)
        depths = T_all.mean(axis=1) @ cam_dir
        order = np.argsort(depths)
        ax.add_collection3d(Poly3DCollection(T_all[order], facecolors=C_all[order], edgecolors="none"))
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(max(0.0, mid[2] - span * 0.55), mid[2] + span * 0.85)
        ax.set_box_aspect([1, 1, 0.72])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(sub, fontsize=9.5)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def run_vector_input_showcase(out_dir: Path, work_dir: Path) -> None:
    """输入方式一：在底面矢量图（GeoJSON）中直接画分区域，驱动片区管线导出。"""
    print("\n" + "=" * 72)
    print("📐 [Mode 1] 底面矢量图画区域输入测试 (GeoJSON + district.yaml)")
    print("=" * 72)

    vec_in = out_dir / "mode1_vector_input"
    vec_in.mkdir(parents=True, exist_ok=True)

    rows = [
        # 1. L型两段不同高度（南段 12m，西段 24m）
        {"bldg_id": "VEC_01_L_SHAPE", "zone_id": "south_wing", "height": 12.0, "landuse": "C2", "zone_color": "#DCE2E8",
         "geometry": Polygon(_rect(0, 0, 24, 10))},
        {"bldg_id": "VEC_01_L_SHAPE", "zone_id": "west_tower", "height": 24.0, "landuse": "C2", "zone_color": "#C6D3E0",
         "geometry": Polygon(_rect(0, 0, 10, 22))},

        # 2. 两个四分之一重叠矩形（16x12m，重叠 8x6=48m² = 1/4，低矩形 12m，高矩形 26m）
        {"bldg_id": "VEC_02_OVERLAP_QUARTER", "zone_id": "rect_low", "height": 12.0, "landuse": "R2", "zone_color": "#E8DFD0",
         "geometry": Polygon(_rect(36, 0, 16, 12))},
        {"bldg_id": "VEC_02_OVERLAP_QUARTER", "zone_id": "rect_high", "height": 26.0, "landuse": "R2", "zone_color": "#D4C5B0",
         "geometry": Polygon(_rect(44, 6, 16, 12))},

        # 3. 四折锯齿折线型（4 段不同高度：10.5m / 24m / 14.5m / 20m）
        {"bldg_id": "VEC_03_ZIGZAG_4BEND", "zone_id": "seg_1", "height": 10.5, "landuse": "C2", "zone_color": "#DFD5C3",
         "geometry": Polygon(_rect(74, 0, 16, 9))},
        {"bldg_id": "VEC_03_ZIGZAG_4BEND", "zone_id": "seg_2", "height": 24.0, "landuse": "C2", "zone_color": "#CC7456",
         "geometry": Polygon(_rect(81, 0, 9, 18))},
        {"bldg_id": "VEC_03_ZIGZAG_4BEND", "zone_id": "seg_3", "height": 14.5, "landuse": "C2", "zone_color": "#DFD5C3",
         "geometry": Polygon(_rect(81, 9, 18, 9))},
        {"bldg_id": "VEC_03_ZIGZAG_4BEND", "zone_id": "seg_4", "height": 20.0, "landuse": "C2", "zone_color": "#B8664B",
         "geometry": Polygon(_rect(90, 9, 9, 18))},

        # 4. U 型合院双塔（中间连桥 10.5m，左塔 22m，右塔 28m）
        {"bldg_id": "VEC_04_U_TWIN_TOWERS", "zone_id": "left_tower", "base_z": 0.0, "height": 22.0, "zone_kind": "solid", "landuse": "C2", "zone_color": "#DCE2E8",
         "geometry": Polygon(_rect(114, 0, 10, 22))},
        {"bldg_id": "VEC_04_U_TWIN_TOWERS", "zone_id": "mid_bridge", "base_z": 0.0, "height": 10.5, "zone_kind": "solid", "landuse": "C2", "zone_color": "#E4E0D8",
         "geometry": Polygon(_rect(124, 0, 14, 10))},
        {"bldg_id": "VEC_04_U_TWIN_TOWERS", "zone_id": "right_tower", "base_z": 0.0, "height": 28.0, "zone_kind": "solid", "landuse": "C2", "zone_color": "#BFD0E0",
         "geometry": Polygon(_rect(138, 0, 10, 22))},

        # 5. 高科技双塔悬空连廊（矢量 base_z=14.0, height=20.0 悬空架起，且高科技楼机房内置）
        {"bldg_id": "VEC_05_SKYBRIDGE_TWINS", "zone_id": "tower_w", "base_z": 0.0, "height": 28.0, "zone_kind": "solid", "landuse": "C2", "zone_color": "#D4DEE8",
         "geometry": Polygon(_rect(162, 0, 11, 20))},
        {"bldg_id": "VEC_05_SKYBRIDGE_TWINS", "zone_id": "tower_e", "base_z": 0.0, "height": 24.0, "zone_kind": "solid", "landuse": "C2", "zone_color": "#C6D4E2",
         "geometry": Polygon(_rect(187, 0, 11, 20))},
        {"bldg_id": "VEC_05_SKYBRIDGE_TWINS", "zone_id": "skybridge", "base_z": 14.0, "height": 20.0, "zone_kind": "skybridge", "landuse": "C2", "zone_color": "#9CC0D8",
         "geometry": Polygon(_rect(172.5, 6, 15, 8))},
    ]

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:32650")
    gis_path = vec_in / "zoned_buildings.geojson"
    gdf.to_file(gis_path, driver="GeoJSON")

    district_cfg = {
        "spec_version": "1.0",
        "project": {"name": "mode1_vector_zoned_demo", "climate_zone": "hot_summer_cold_winter", "plan_granularity": "hybrid"},
        "inputs": {"buildings_gis": str(gis_path), "origin_mode": "keep"},
        "archetypes": {
            "modern_cbd": {"building_type": "public", "style_preset": "sunny_modern_cbd", "variants": 1},
            "warm_resid": {"building_type": "residential", "style_preset": "residential_villa", "variants": 1},
            "brick_culture": {"building_type": "public", "style_preset": "warm_sunlit_brick", "variants": 1},
        },
        "rules": [
            {"match": {"landuse": "R2"}, "archetype": "warm_resid"},
            {"match": {"default": True}, "archetype": "modern_cbd"},
        ],
        "overrides": {
            "VEC_03_ZIGZAG_4BEND": {"archetype": "brick_culture"},
        },
        "export": {
            "out_dir": str(out_dir / "mode1_vector_exported"),
            "split_strategy": "by_count",
            "max_buildings_per_glb": 10,
            "add_ground": True,
            "run_acceptance": True,
            "export_both_variants": True,
            "glass_alpha": 0.13,
            "place_furniture": True,
        },
    }
    yaml_path = vec_in / "district.yaml"
    yaml_path.write_text(yaml.safe_dump(district_cfg, allow_unicode=True), encoding="utf-8")

    cfg = ArchProtoConfig(work_dir=work_dir, max_workers_cpu=1)
    pipe = ArchDistrictPipeline(cfg)
    res = pipe.run(yaml_path, llm_mode="cpu_only", workers=1)

    for a in res["audits"]:
        print(
            f"   [OK] {a['building_id']:24s} | source={a['zoning_source']:16s} | "
            f"zones={a['height_zones_count']} | levels={a['height_levels_m']} | stepped_roof={a['stepped_roofs_area_m2']}m²"
        )

    # 渲染矢量输入 4 栋总览图（从导出的 HQ GLB 载入）
    hq_glb = Path(res["out_dir"]) / res["manifest"]["tiles"][0]["glb_hq"]
    sc = trimesh.load(hq_glb)
    # glTF Y-up -> Z-up for matplotlib snapshot
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    sc.apply_transform(rot)
    _render_scene_snapshot(
        sc,
        out_dir / "mode1_vector_showcase.png",
        "Input Mode 1 (Vector Basemap Drawn Regions): L-Shape | 1/4-Overlap Rects | 4-Bend Zigzag | U-Twin Towers",
        views=[(26, -68, "Overview Front-Right"), (24, -118, "Overview Front-Left")],
    )
    print(f"   📸 Saved: {out_dir / 'mode1_vector_showcase.png'}")


def run_prompt_input_showcase(out_dir: Path, work_dir: Path) -> None:
    """输入方式二：结构化提示词指定简单图形划分区域（L型两段、折线型每折、四分之一重叠矩形）。"""
    print("\n" + "=" * 72)
    print("💬 [Mode 2] 结构化提示词分区域控制测试 (Structured Prompt & HeightZoningPlan)")
    print("=" * 72)

    al = AssetLibrary(work_dir / "assets", work_dir / "staging")
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(work_dir / "materials")
    ml.init_library()
    DynGrammar = build_dynamic_grammar_cls(al, ml)
    backend = HeuristicBackend()

    # 准备 4 个结构化提示词案例
    prompt_cases = [
        {
            "id": "PROMPT_01_L_TWO_WINGS",
            "title": "Prompt 1: L-Shape Decomposed (Long 24m / Short 12m)",
            "btype": "public",
            "style": "warm_limestone_culture",
            "prompt": "L型两段，长段24米，短段12米",
            "footprint_xy": [(0, 0), (26, 0), (26, 10), (10, 10), (10, 20), (0, 20)],
            "plan_override": None,
            "offset_xy": (0.0, 0.0),
        },
        {
            "id": "PROMPT_02_POLYLINE_3BEND",
            "title": "Prompt 2: 3-Bend Polyline (Width 10m: 12m / 26m / 16m)",
            "btype": "public",
            "style": "sunny_modern_cbd",
            "prompt": "三折折线型建筑，宽10米，各段高12m、26m、16m",
            "footprint_xy": None,
            "plan_override": None,
            "offset_xy": (36.0, 0.0),
        },
        {
            "id": "PROMPT_03_POLYLINE_4BEND_SPEC",
            "title": "Prompt 3: 4-Bend Polyline Spec (11m / 18m / 27m / 14m)",
            "btype": "public",
            "style": "warm_sunlit_brick",
            "prompt": "四折阶梯折线型文化综合体",
            "footprint_xy": None,
            "plan_override": HeightZoningPlan(
                mode="polyline",
                polyline_points=[[0, 0], [14, 0], [14, 15], [28, 15], [28, 3]],
                polyline_width_m=8.5,
                heights=[11.0, 18.0, 27.0, 14.0],
                zone_colors=["#E4D5C0", "#D4886A", "#B85C42", "#DFD0BC"],
            ),
            "offset_xy": (86.0, 0.0),
        },
        {
            "id": "PROMPT_04_OVERLAP_QUARTER",
            "title": "Prompt 4: Two 1/4-Overlapping Rects (16x12m: 11m & 25m)",
            "btype": "residential",
            "style": "residential_villa",
            "prompt": "两个四分之一重叠矩形，16x12m，低区11米，高区25米",
            "footprint_xy": None,
            "plan_override": None,
            "offset_xy": (132.0, 0.0),
        },
        {
            "id": "PROMPT_05_SKYBRIDGE_TWINS",
            "title": "Prompt 5: High-Tech Twin Towers + Elevated Skybridge (14m..20m, Internal MEP)",
            "btype": "public",
            "style": "sunny_modern_cbd",
            "prompt": "高科技双塔悬空连廊，左塔28米，右塔24米，连廊14米到20米",
            "footprint_xy": None,
            "plan_override": None,
            "offset_xy": (172.0, 0.0),
        },
    ]

    combined_scene = trimesh.Scene()
    summary_records = []

    for pc in prompt_cases:
        plan = pc["plan_override"] or parse_height_zoning_prompt(pc["prompt"], footprint_xy=pc["footprint_xy"])
        assert plan is not None, f"Failed to parse prompt: {pc['prompt']}"
        zones, union_fp = resolve_height_zones(plan, footprint_xy=pc["footprint_xy"])

        # 应用展示排布偏移
        ox, oy = pc["offset_xy"]
        if abs(ox) > 1e-6 or abs(oy) > 1e-6:
            shifted_zones = []
            for z in zones:
                zd = z.model_dump()
                zd["polygon"] = [[p[0] + ox, p[1] + oy] for p in zd["polygon"]]
                shifted_zones.append(zd)
            union_fp_shifted = [[p[0] + ox, p[1] + oy] for p in union_fp]
        else:
            shifted_zones = [z.model_dump() for z in zones]
            union_fp_shifted = union_fp

        max_h = max(z.height_m for z in zones)
        g_d, l_d = backend.build_plan_dict({
            "id": pc["id"], "building_type": pc["btype"], "height": max_h,
            "style_preset": pc["style"], "prompt": pc["prompt"],
        })
        g = DynGrammar.model_validate(g_d)
        l = FunctionalLayoutPlan.model_validate(l_d)

        # 单栋独立场景导出 + 渲染
        ind_scene = trimesh.Scene()
        meta_i = assemble_building_shell(
            ind_scene, pc["id"], union_fp, max_h, g, al, ml, seed=42, layout=l, height_zones=zones
        )
        audit_i = apply_functional_layout(ind_scene, pc["id"], union_fp, max_h, g, l, ml, shell_meta=meta_i)
        ind_glb = out_dir / f"{pc['id'].lower()}.glb"
        ind_scene.export(ind_glb)
        ind_png = out_dir / f"{pc['id'].lower()}.png"
        _render_scene_snapshot(ind_scene, ind_png, pc["title"])

        # 合入总览场景
        meta_c = assemble_building_shell(
            combined_scene, pc["id"], union_fp_shifted, max_h, g, al, ml, seed=42, layout=l, height_zones=shifted_zones
        )
        apply_functional_layout(combined_scene, pc["id"], union_fp_shifted, max_h, g, l, ml, shell_meta=meta_c)

        summary_records.append({
            "id": pc["id"],
            "prompt": pc["prompt"],
            "mode": plan.mode,
            "levels_m": audit_i["height_levels_m"],
            "zones_count": audit_i["height_zones_count"],
            "stepped_roofs_area_m2": audit_i["stepped_roofs_area_m2"],
        })
        print(
            f"   [OK] {pc['id']:28s} | mode={plan.mode:17s} | "
            f"levels={audit_i['height_levels_m']} | stepped_roof={audit_i['stepped_roofs_area_m2']}m² | glb={ind_glb.name}"
        )

    combined_glb = out_dir / "mode2_prompt_showcase.glb"
    combined_scene.export(combined_glb)
    _render_scene_snapshot(
        combined_scene,
        out_dir / "mode2_prompt_showcase.png",
        "Input Mode 2 (Structured Prompt / Spec): L-Shape | 3-Bend Polyline | 4-Bend Polyline | 1/4-Overlap Rects",
        views=[(26, -68, "Overview Front-Right"), (24, -118, "Overview Front-Left")],
    )
    (out_dir / "mode2_summary.json").write_text(json.dumps(summary_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"   📸 Saved: {out_dir / 'mode2_prompt_showcase.png'}")
    print(f"   📦 Saved: {combined_glb}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    work_dir = repo_root / ".archproto_work"
    out_dir = repo_root.parent / "zoned_heights_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_vector_input_showcase(out_dir, work_dir)
    run_prompt_input_showcase(out_dir, work_dir)
    print(f"\n✅ 全部两种控制输入共 8 栋分区域高度建筑测试完成！输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
