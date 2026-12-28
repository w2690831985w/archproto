from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import geopandas as gpd
import numpy as np
import yaml
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient


def _make_footprint(cx: float, cy: float, w: float, d: float, shape: str = "rect") -> Polygon:
    hw, hd = w * 0.5, d * 0.5
    if shape == "l_shape":
        pts = [
            (cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy - hd + d * 0.48),
            (cx - hw + w * 0.52, cy - hd + d * 0.48), (cx - hw + w * 0.52, cy + hd), (cx - hw, cy + hd),
        ]
    elif shape == "octagon":
        c = min(w, d) * 0.22
        pts = [
            (cx - hw + c, cy - hd), (cx + hw - c, cy - hd), (cx + hw, cy - hd + c), (cx + hw, cy + hd - c),
            (cx + hw - c, cy + hd), (cx - hw + c, cy + hd), (cx - hw, cy + hd - c), (cx - hw, cy - hd + c),
        ]
    elif shape == "trapezoid":
        s = w * 0.12
        pts = [(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw - s, cy + hd), (cx - hw + s, cy + hd)]
    else:
        pts = [(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]
    return orient(Polygon(pts), 1.0)


def generate_demo_district(out_dir: Path | str, scale: int = 1) -> Dict[str, str]:
    """生成标准多风貌分区测试片区（scale=1 为 60 栋，scale=2 为 120 栋）。"""
    demo_dir = Path(out_dir).resolve()
    demo_dir.mkdir(parents=True, exist_ok=True)
    scale = max(1, int(scale))

    OX, OY = 352100.0, 3456200.0
    rng = np.random.default_rng(2026)

    zones_spec = [
        ("HISTORIC_CORE", 0.0, 0.0, 5, 3 * scale, 34.0, 34.0, ["C2", "B1"], (12.0, 22.0), (14.0, 21.0), (12.0, 17.0), ["rect", "l_shape", "trapezoid"]),
        ("CBD_CORE", 195.0, 0.0, 5, 3 * scale, 40.0, 40.0, ["C2", "B1"], (46.0, 96.0), (20.0, 28.0), (18.0, 25.0), ["rect", "octagon", "l_shape"]),
        ("RES_NORTH", 0.0, 125.0 * scale + 10.0, 6, 3 * scale, 30.0, 34.0, ["R2", "R21"], (11.0, 36.0), (16.0, 21.0), (11.0, 14.5), ["rect", "rect", "l_shape"]),
        ("TECH_PARK", 200.0, 130.0 * scale + 10.0, 4, 3 * scale, 46.0, 38.0, ["M1", "M2"], (14.0, 22.0), (24.0, 33.0), (16.0, 21.0), ["rect", "rect", "l_shape"]),
    ]

    bldg_rows, zone_rows = [], []
    b_idx = 0
    for zc, x0, y0, cols, rows, dx, dy, lu_pool, hr, wr, dr, shapes in zones_spec:
        z_polys = []
        for r in range(rows):
            for c in range(cols):
                b_idx += 1
                cx = OX + x0 + c * dx + float(rng.uniform(-1.8, 1.8))
                cy = OY + y0 + r * dy + float(rng.uniform(-1.8, 1.8))
                w = round(float(rng.uniform(*wr)), 1)
                d = round(float(rng.uniform(*dr)), 1)
                sh = str(rng.choice(shapes))
                h = round(float(rng.uniform(*hr)), 1)
                lu = str(rng.choice(lu_pool))

                bldg_id = f"B_{b_idx:04d}"
                if zc == "HISTORIC_CORE" and r == 0 and c == 0:
                    bldg_id, h, sh = "B001_Museum", 28.0, "l_shape"
                elif zc == "CBD_CORE" and r == 0 and c == 2:
                    bldg_id, h, sh = "B002_CBD_Landmark", 88.0, "octagon"

                poly = _make_footprint(cx, cy, w, d, sh)
                z_polys.append(poly)

                entrance_side, roof_type, design_attrs = "", "", ""
                if zc == "HISTORIC_CORE" and r == 0 and c == 1:
                    entrance_side, roof_type = "E", "hipped_classic"
                elif zc == "HISTORIC_CORE" and r == 1 and c == 2:
                    entrance_side = "W"
                    design_attrs = json.dumps({"facade_material": "mat_stone_limestone", "wall_color_hex": "#DFD5C3"}, ensure_ascii=False)
                elif zc == "CBD_CORE" and r == 0 and c == 0:
                    entrance_side = "N"
                    design_attrs = json.dumps({"podium_floors": 2, "facade_material": "mat_metal_panel"}, ensure_ascii=False)
                elif zc == "CBD_CORE" and r == 1 and c == 1:
                    entrance_side = "E"
                elif zc == "RES_NORTH" and r == 0 and c in (0, 1):
                    h, roof_type, entrance_side = 14.0, "pitched_dormer", "S"
                elif zc == "RES_NORTH" and r == 0 and c == 2:
                    h, roof_type = 10.5, "villa_open_terrace"
                elif zc == "RES_NORTH" and r == 1 and c == 0:
                    entrance_side = "W"
                    design_attrs = json.dumps({"facade_material": "mat_brick_red"}, ensure_ascii=False)
                elif zc == "TECH_PARK" and r == 0 and c == 0:
                    entrance_side = "E"

                bldg_rows.append({
                    "bldg_id": bldg_id, "height": h, "landuse": lu, "group": "",
                    "entrance_side": entrance_side, "roof_type": roof_type, "design_attrs": design_attrs,
                    "prompt": "", "need_new": "", "seed": 1000 + b_idx, "geometry": poly,
                })

        xs = [p.bounds[0] for p in z_polys] + [p.bounds[2] for p in z_polys]
        ys = [p.bounds[1] for p in z_polys] + [p.bounds[3] for p in z_polys]
        zone_rows.append({"zone_code": zc, "zone_name": zc, "geometry": box(min(xs) - 12.0, min(ys) - 12.0, max(xs) + 12.0, max(ys) + 12.0)})

    gdf_bldg = gpd.GeoDataFrame(bldg_rows, crs="EPSG:32650")
    gdf_zones = gpd.GeoDataFrame(zone_rows, crs="EPSG:32650")

    bldg_gpkg = demo_dir / "buildings.gpkg"
    bldg_shp = demo_dir / "buildings.shp"
    zones_shp = demo_dir / "style_zones.shp"
    gdf_bldg.to_file(bldg_gpkg, driver="GPKG")
    gdf_bldg.rename(columns={"entrance_side": "ent_side", "design_attrs": "des_attrs"}).to_file(bldg_shp, encoding="utf-8")
    gdf_zones.to_file(zones_shp, encoding="utf-8")

    district_cfg = {
        "spec_version": "1.0",
        "project": {
            "name": "riverside_district_demo",
            "climate_zone": "hot_summer_cold_winter",
            "plan_granularity": "hybrid",
        },
        "inputs": {
            "buildings_gis": "./buildings.gpkg",
            "zones_gis": "./style_zones.shp",
            "origin_mode": "auto",
        },
        "archetypes": {
            "cbd_tower": {
                "building_type": "public", "style_preset": "sunny_modern_cbd", "variants": 2,
                "micro_variation": {"color_luma_jitter": 0.04, "shuffle_pilaster": True},
                "prompt": "阳光现代CBD办公塔楼，高透玻璃幕墙配银灰金属竖棱，花岗岩稳重裙房，屋顶核心筒与冷却塔",
                "need_new": "",
            },
            "historic_retail": {
                "building_type": "public", "style_preset": "warm_sunlit_brick", "variants": 2,
                "fixed_attrs": {"roof_type": "pitched_gable"},
                "micro_variation": {"color_luma_jitter": 0.05, "shuffle_pilaster": True},
                "prompt": "温暖红砖历史商业街区建筑，浅色石材线脚与底商橱窗，临街挂竖向招牌与遮阳雨棚",
                "need_new": "",
            },
            "modern_apt": {
                "building_type": "residential", "style_preset": "warm_limestone_culture", "variants": 2,
                "micro_variation": {"color_luma_jitter": 0.04, "shuffle_pilaster": False},
                "prompt": "现代节能板式住宅，暖米色石材墙面，南向外挑阳台，北向与东西向严控窗墙比与外墙空调百叶机位",
                "need_new": "",
            },
            "clean_plant": {
                "building_type": "industrial", "style_preset": "clean_industrial", "variants": 1,
                "micro_variation": {"color_luma_jitter": 0.03, "shuffle_pilaster": False},
                "prompt": "现代洁净工业厂房，浅灰肌理混凝土与金属框，配装卸消防通道大门、室外疏散钢梯与屋顶采光天窗",
                "need_new": "",
            },
        },
        "rules": [
            {"match": {"zone_code": "HISTORIC_CORE", "expr": "height <= 24"}, "archetype": "historic_retail"},
            {"match": {"landuse": ["C2", "B1"], "expr": "height >= 45"}, "archetype": "cbd_tower"},
            {"match": {"landuse": ["R2", "R21"]}, "archetype": "modern_apt"},
            {"match": {"landuse": ["M1", "M2"]}, "archetype": "clean_plant"},
            {"match": {"default": True}, "archetype": "modern_apt"},
        ],
        "overrides": {
            "B001_Museum": {
                "archetype": "historic_retail", "force_unique_llm": True,
                "fixed_attrs": {"entrance_side": "S", "roof_type": "flat_modern"},
                "prompt": "新哥特石材当代艺术博物馆，哥特尖拱窗配暖米色大石块，侧街展厅入口、高层悬挑观景盒与地标塔尖",
                "need_new": "为新哥特式文化建筑定制带尖顶镂空拱券与3列窗棂的哥特尖拱窗开间",
            },
            "B002_CBD_Landmark": {
                "archetype": "cbd_tower", "force_unique_llm": True,
                "fixed_attrs": {"entrance_side": "S"},
                "prompt": "阳光现代CBD地标科技总部写字楼，银灰X形外骨骼幕墙配悬挑观景盒与屋顶冷却塔阵列",
                "need_new": "为现代地标写字楼定制一款精致外凸X形交叉钢梁外骨骼幕墙开间",
            },
        },
        "export": {
            "out_dir": "./outputs/riverside_district_demo",
            "split_strategy": "by_grid",
            "grid_size_m": 150.0,
            "max_buildings_per_glb": 25,
            "add_ground": True,
            "dedup_textures": True,
            "run_acceptance": True,
        },
    }

    yaml_path = demo_dir / "district.yaml"
    yaml_path.write_text(yaml.safe_dump(district_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {
        "district_yaml": str(yaml_path),
        "buildings_gpkg": str(bldg_gpkg),
        "buildings_shp": str(bldg_shp),
        "zones_shp": str(zones_shp),
        "building_count": str(len(gdf_bldg)),
    }