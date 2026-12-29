"""完整流程端到端测试：绘制 2 栋房屋底面 (GeoJSON) + 生成 district.yaml -> 跑完整 ArchDistrictPipeline -> 产出 Blender 直立 (Y-up) Dual-LOD GLB。

运行方式:
    python examples/run_interior_pipeline_test.py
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
    out_root = Path(r"D:\archpcg\interior_pipeline_out")
    inp_dir = out_root / "input"
    inp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(r"D:\archpcg\archproto\.archproto_work")

    # 1. Draw 2 building footprints in EPSG:32650 (metric projected CRS)
    ox, oy = 352100.0, 3456200.0
    rows = [
        {
            "building_id": "pipe_office_3f",
            "height": 11.4,
            "floors": 3,
            "landuse": "C2",
            "building_type": "public",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_metal_panel"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox, oy), (ox + 16.0, oy), (ox + 16.0, oy + 11.0), (ox, oy + 11.0),
            ]),
        },
        {
            "building_id": "pipe_small_2f",
            "height": 7.6,
            "floors": 2,
            "landuse": "B1",
            "building_type": "public",
            "entrance_side": "S",
            "roof_type": "flat_modern",
            "design_attrs": json.dumps({"facade_material": "mat_stone_limestone"}, ensure_ascii=False),
            "geometry": Polygon([
                (ox + 22.0, oy), (ox + 35.0, oy), (ox + 35.0, oy + 9.5), (ox + 22.0, oy + 9.5),
            ]),
        },
    ]
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:32650")
    fp_path = inp_dir / "buildings.geojson"
    gdf.to_file(fp_path, driver="GeoJSON")

    # 2. Write standard ArchProto V6 district.yaml with interior mode & 13% glass opacity (87% transparent)
    cfg_dict = {
        "spec_version": "1.0",
        "project": {
            "name": "interior_two_buildings",
            "climate_zone": "hot_summer_cold_winter",
            "plan_granularity": "hybrid",
        },
        "inputs": {
            "buildings_gis": "./buildings.geojson",
            "origin_mode": "auto",
        },
        "archetypes": {
            "glass_office": {
                "building_type": "public",
                "style_preset": "sunny_modern_cbd",
                "variants": 1,
                "prompt": "三层透明玻璃幕墙办公楼，内部含封闭楼梯间、电梯与带门框房间",
                "need_new": "",
            },
            "stone_small": {
                "building_type": "public",
                "style_preset": "warm_limestone_culture",
                "variants": 1,
                "prompt": "两层石材玻璃小楼，内部含封闭楼梯间、电梯与带门框房间",
                "need_new": "",
            },
        },
        "rules": [
            {"match": {"landuse": ["C2"]}, "archetype": "glass_office"},
            {"match": {"landuse": ["B1"]}, "archetype": "stone_small"},
            {"match": {"default": True}, "archetype": "glass_office"},
        ],
        "export": {
            "out_dir": str(out_root / "exported"),
            "split_strategy": "single",
            "add_ground": True,
            "dedup_textures": True,
            "run_acceptance": True,
            "build_interior": True,
            "include_elevator": True,
            "glass_alpha": 0.13,
        },
    }
    yaml_path = inp_dir / "district.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg_dict, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 3. Run full ArchDistrictPipeline (heuristic offline mode)
    pipe_cfg = ArchProtoConfig(work_dir=work_dir)
    pipe = ArchDistrictPipeline(pipe_cfg)
    manifest = pipe.run(yaml_path, llm_mode="heuristic", use_cache=False, workers=1)

    # 4. Verify exported GLB is Y-up (standing upright in Blender!)
    hq_glb = out_root / "exported" / "tiles_hq" / "tile_0_0.glb"
    lite_glb = out_root / "exported" / "tiles_lite" / "tile_0_0.glb"
    sc = trimesh.load(hq_glb)
    ext = sc.bounds[1] - sc.bounds[0]  # (X, Y_up, Z) in glTF Y-up
    print(f"[OK] Pipeline HQ GLB: {hq_glb} ({hq_glb.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Pipeline Lite GLB: {lite_glb} ({lite_glb.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Pipeline HQ bounds extent (X, Y_up, Z): ({ext[0]:.2f}, {ext[1]:.2f}, {ext[2]:.2f}) m")
    assert 10.5 <= ext[1] <= 24.0, f"Expected upright Y-height ~11-22m, got Y={ext[1]:.2f}m"
    assert ext[0] > 30.0, f"Expected X span > 30m for 2 side-by-side buildings, got X={ext[0]:.2f}m"
    print(f"[DONE] Full pipeline passed (manifest keys={list(manifest.keys())}) & GLB is upright Y-up for Blender!")


if __name__ == "__main__":
    sys.exit(main() or 0)
