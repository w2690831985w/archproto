"""测试 4 栋更高、不同类型的建筑（完整 ArchDistrictPipeline -> Blender 直立 Y-up Dual-LOD GLB，含透明玻璃与内部楼梯间/电梯/房间）：
1. 12层 CBD 现代玻璃幕墙办公塔楼 (46.8m, public, sunny_modern_cbd)
2. 10层 高层居住公寓楼 (33.0m, residential, warm_limestone_culture)
3. 8层  红砖历史商业/文化建筑 (30.4m, public, warm_sunlit_brick)
4. 6层  现代多层洁净研发厂房 (26.4m, industrial, clean_industrial)

运行方式:
    python examples/run_taller_buildings_pipeline_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import trimesh
import yaml
from shapely.geometry import Polygon

from archproto.config import ArchProtoConfig
from archproto.district import ArchDistrictPipeline


def main():
    out_root = Path(r"D:\archpcg\taller_interior_out")
    inp_dir = out_root / "input"
    inp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(r"D:\archpcg\archproto\.archproto_work")

    # 4 taller buildings of distinct typologies laid out cleanly in a row (EPSG:32650)
    ox, oy = 352100.0, 3456200.0
    rows = [
        {
            "building_id": "tall_01_cbd_office_12f",
            "height": 46.8,
            "floors": 12,
            "landuse": "C2",
            "building_type": "public",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_metal_panel"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox, oy), (ox + 22.0, oy), (ox + 22.0, oy + 16.0), (ox, oy + 16.0),
            ]),
        },
        {
            "building_id": "tall_02_res_tower_10f",
            "height": 33.0,
            "floors": 10,
            "landuse": "R2",
            "building_type": "residential",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_stone_limestone"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox + 32.0, oy), (ox + 50.0, oy), (ox + 50.0, oy + 12.5), (ox + 32.0, oy + 12.5),
            ]),
        },
        {
            "building_id": "tall_03_brick_culture_8f",
            "height": 30.4,
            "floors": 8,
            "landuse": "B1",
            "building_type": "public",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_brick_red"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox + 60.0, oy), (ox + 80.0, oy), (ox + 80.0, oy + 14.0), (ox + 60.0, oy + 14.0),
            ]),
        },
        {
            "building_id": "tall_04_industrial_rd_6f",
            "height": 26.4,
            "floors": 6,
            "landuse": "M1",
            "building_type": "industrial",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_concrete_ribbed"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox + 90.0, oy), (ox + 116.0, oy), (ox + 116.0, oy + 15.0), (ox + 90.0, oy + 15.0),
            ]),
        },
    ]
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:32650")
    fp_path = inp_dir / "buildings.geojson"
    gdf.to_file(fp_path, driver="GeoJSON")

    cfg_dict = {
        "spec_version": "1.0",
        "project": {
            "name": "taller_four_types",
            "climate_zone": "hot_summer_cold_winter",
            "plan_granularity": "hybrid",
        },
        "inputs": {
            "buildings_gis": "./buildings.geojson",
            "origin_mode": "auto",
        },
        "archetypes": {
            "cbd_office": {
                "building_type": "public",
                "style_preset": "sunny_modern_cbd",
                "variants": 1,
                "prompt": "12层阳光现代CBD玻璃幕墙办公塔楼，银灰铝板裙房，屋顶核心筒与冷却塔",
                "need_new": "",
            },
            "res_tower": {
                "building_type": "residential",
                "style_preset": "warm_limestone_culture",
                "variants": 1,
                "prompt": "10层高层节能住宅楼，暖米色石材立面，双侧封口阳台与外墙空调百叶",
                "need_new": "",
            },
            "brick_culture": {
                "building_type": "public",
                "style_preset": "warm_sunlit_brick",
                "variants": 1,
                "prompt": "8层红砖历史商业文化建筑，石材线脚与双开实木大门，临街退台与屋顶设备",
                "need_new": "",
            },
            "industrial_rd": {
                "building_type": "industrial",
                "style_preset": "clean_industrial",
                "variants": 1,
                "prompt": "6层现代洁净多层研发厂房，竖向肌理混凝土，装卸大门、室外钢梯与屋顶采光天窗",
                "need_new": "",
            },
        },
        "rules": [
            {"match": {"landuse": ["C2"]}, "archetype": "cbd_office"},
            {"match": {"landuse": ["R2"]}, "archetype": "res_tower"},
            {"match": {"landuse": ["B1"]}, "archetype": "brick_culture"},
            {"match": {"landuse": ["M1"]}, "archetype": "industrial_rd"},
            {"match": {"default": True}, "archetype": "cbd_office"},
        ],
        "export": {
            "out_dir": str(out_root / "exported"),
            "split_strategy": "single",
            "add_ground": True,
            "dedup_textures": True,
            "run_acceptance": True,
            "export_both_variants": True,
            "include_elevator": True,
            "place_furniture": True,
            "glass_alpha": 0.13,
        },
    }
    yaml_path = inp_dir / "district.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg_dict, allow_unicode=True, sort_keys=False), encoding="utf-8")

    pipe_cfg = ArchProtoConfig(work_dir=work_dir)
    pipe = ArchDistrictPipeline(pipe_cfg)
    pipe.run(yaml_path, llm_mode="heuristic", use_cache=False, workers=1)

    hq_glb = out_root / "exported" / "tiles_hq" / "tile_0_0.glb"
    lite_glb = out_root / "exported" / "tiles_lite" / "tile_0_0.glb"
    int_hq_glb = out_root / "exported" / "tiles_interior_hq" / "tile_0_0.glb"
    int_lite_glb = out_root / "exported" / "tiles_interior_lite" / "tile_0_0.glb"
    assert hq_glb.exists() and lite_glb.exists(), "Exterior-only GLBs missing!"
    assert int_hq_glb.exists() and int_lite_glb.exists(), "Interior GLBs missing!"

    sc_ext = trimesh.load(hq_glb)
    sc_int = trimesh.load(int_hq_glb)
    ext = sc_int.bounds[1] - sc_int.bounds[0]
    ext_blend = sum(1 for g in sc_ext.geometry.values() if getattr(getattr(g.visual, "material", None), "alphaMode", None) == "BLEND")
    int_blend = sum(1 for g in sc_int.geometry.values() if getattr(getattr(g.visual, "material", None), "alphaMode", None) == "BLEND")
    print(f"[OK] Exterior-only HQ: {hq_glb} ({hq_glb.stat().st_size / 1024:.1f} KB) | Lite: ({lite_glb.stat().st_size / 1024:.1f} KB) | BLEND={ext_blend}")
    print(f"[OK] With-interior HQ: {int_hq_glb} ({int_hq_glb.stat().st_size / 1024:.1f} KB) | Lite: ({int_lite_glb.stat().st_size / 1024:.1f} KB) | BLEND={int_blend}")
    print(f"[OK] Interior HQ bounds extent (X, Y_up, Z): ({ext[0]:.2f}, {ext[1]:.2f}, {ext[2]:.2f}) m")
    assert ext_blend == 0, f"Exterior-only version should have opaque glass (BLEND=0), got {ext_blend}"
    assert int_blend >= 3, f"Interior version should have transparent glass (BLEND>=3), got {int_blend}"
    assert ext[1] >= 46.0, f"Expected tall CBD tower Y-height >= 46m, got Y={ext[1]:.2f}m"
    assert ext[0] >= 110.0, f"Expected X span >= 110m for 4 buildings in a row, got X={ext[0]:.2f}m"
    print("[DONE] Both exterior-only & with-interior Y-up Dual-LOD GLBs exported cleanly!")


if __name__ == "__main__":
    sys.exit(main() or 0)
