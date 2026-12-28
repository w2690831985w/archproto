from __future__ import annotations

from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

BuildingType = Literal["residential", "public", "industrial"]
ClimateZone = Literal[
    "severe_cold", "cold", "hot_summer_cold_winter", "hot_summer_warm_winter", "temperate_a"
]
GarageSubtype = Literal["auto", "single_car", "double_car", "loading_fire"]
CompassDir = Literal["S", "E", "N", "W", "longest", "shortest"]

WWR_LIMITS: Dict[str, Any] = {
    "residential": {
        "severe_cold": {"N": 0.25, "E": 0.30, "W": 0.30, "S": 0.45},
        "cold": {"N": 0.30, "E": 0.35, "W": 0.35, "S": 0.50},
        "hot_summer_cold_winter": {"N": 0.40, "E": 0.35, "W": 0.35, "S": 0.45},
        "hot_summer_warm_winter": {"N": 0.40, "E": 0.30, "W": 0.30, "S": 0.40},
        "temperate_a": {"N": 0.40, "E": 0.35, "W": 0.35, "S": 0.50},
    },
    "public": {"default": 0.70, "sunshade_max": 0.80},
    "industrial": {"default": 0.50, "roof_skylight_max": 0.15},
}

STYLE_PRESETS: Dict[str, str] = {
    "sunny_modern_cbd": "【风格预设：阳光现代CBD】浅银灰/暖白外墙(#D8DEE4~#ECEAE4)，清澈浅蓝玻璃(#88B8D8~#A6CEE3)，优先 bay_sunshade_public_01 / bay_modern_glass_01，低斑驳(0.10-0.20)，外墙金属度<=0.30。",
    "warm_sunlit_brick": "【风格预设：阳光历史红砖街区】温暖红砖(#C87054~#D48466)配暖白石材线脚(#E8E0D0)，暖灰蓝玻璃(#7DA2B8)，适度斑驳(0.30-0.45)，严禁发黑。",
    "daylight_neo_chinese": "【风格预设：日光雅致新中式】月白/浅暖灰墙面(#E4E0D8~#C8C6C0)配柚木/朱红点缀(#8C4A32)，搭配中式飞檐与花格窗，斑驳(0.20-0.35)。",
    "warm_limestone_culture": "【风格预设：暖阳石材文化公建】明亮米黄/浅砂岩大石块(#DFD5C3~#CFC3AE)配浅青铜线条(#7A6E5D)，斑驳(0.25-0.40)。",
    "cyber_dark": "【风格预设：暗黑赛博未来】仅在此预设下允许深钛灰墙面(#3A424D)配霓虹青色玻璃(#38BDF8)与强金属竖棱。",
    "residential_villa": "【风格预设：阳光现代低层别墅】米白/浅暖灰石材外墙(#E8E2D6~#DCD6C8)配深灰细框与温润木色，斑驳(0.12-0.22)。",
    "clean_industrial": "【风格预设：现代明净工业厂房】浅工业灰/银白压型金属与混凝土(#D0D5DC~#B8C0C8)配深钢灰结构框(#3A424C)，总窗墙比<=0.50。",
}


def get_compass_dir(out_n: Sequence[float]) -> str:
    nx, ny = float(out_n[0]), float(out_n[1])
    if abs(ny) >= abs(nx):
        return "N" if ny >= 0 else "S"
    return "E" if nx >= 0 else "W"


def get_wwr_limit(building_type: str, climate_zone: str, compass_dir: str) -> float:
    if building_type == "residential":
        zone_map = WWR_LIMITS["residential"].get(
            climate_zone, WWR_LIMITS["residential"]["hot_summer_cold_winter"]
        )
        return float(zone_map.get(compass_dir, 0.35))
    if building_type == "industrial":
        return float(WWR_LIMITS["industrial"]["default"])
    return float(WWR_LIMITS["public"]["default"])


def adapt_rhythm_for_wwr(
    rhythm_ids: Sequence[str],
    compass_dir: str,
    building_type: str,
    climate_zone: str,
    catalog_map: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], float, float, bool, bool]:
    limit = get_wwr_limit(building_type, climate_zone, compass_dir)
    ids = list(rhythm_ids)
    calc_wwr = lambda arr: float(np.mean([catalog_map[m].get("window_ratio", 0.50) for m in arr]))
    orig_wwr = calc_wwr(ids)
    needs_sunshade = False
    was_adjusted = False

    if building_type == "public":
        if orig_wwr > 0.70:
            needs_sunshade = True
            if orig_wwr > WWR_LIMITS["public"]["sunshade_max"]:
                sub_mod = "bay_sunshade_public_01" if "bay_sunshade_public_01" in catalog_map else "bay_ribbed_side_wall_01"
                while calc_wwr(ids) > 0.78 and len(ids) < 4:
                    ids.append(sub_mod)
                    was_adjusted = True
                if calc_wwr(ids) > 0.78:
                    ids = [sub_mod]
                    was_adjusted = True
        return ids, round(calc_wwr(ids), 3), limit, needs_sunshade, was_adjusted

    if orig_wwr <= limit + 1e-4:
        return ids, round(orig_wwr, 3), limit, False, False

    low_pool = [m for m in ("bay_residential_std_01", "bay_narrow_ribbed_01", "bay_north_compact_01") if m in catalog_map]
    if building_type == "industrial":
        low_pool = [m for m in ("bay_ribbed_side_wall_01", "bay_narrow_ribbed_01", "bay_residential_std_01") if m in catalog_map]

    if len(ids) >= 1 and low_pool:
        lead = ids[0]
        for filler in low_pool:
            for k in (1, 2):
                cand = [lead] + [filler] * k
                if calc_wwr(cand) <= limit + 1e-4:
                    return cand, round(calc_wwr(cand), 3), limit, (compass_dir in ("E", "W")), True

    for m1 in low_pool:
        if catalog_map[m1]["window_ratio"] <= limit + 1e-4:
            return [m1], round(catalog_map[m1]["window_ratio"], 3), limit, False, True
        for m2 in low_pool:
            cand = [m1, m2]
            if calc_wwr(cand) <= limit + 1e-4:
                return cand, round(calc_wwr(cand), 3), limit, False, True

    best_low = min(low_pool, key=lambda m: catalog_map[m]["window_ratio"]) if low_pool else "wall_filler_solid_01"
    cand = [best_low, "wall_filler_solid_01"]
    return cand, round(calc_wwr(cand), 3), limit, False, True


def infer_building_type(case_dict: Dict[str, Any]) -> str:
    if case_dict.get("building_type") in ("residential", "public", "industrial"):
        return str(case_dict["building_type"])
    txt = (
        str(case_dict.get("id", ""))
        + " "
        + str(case_dict.get("prompt", ""))
        + " "
        + str(case_dict.get("style_preset", ""))
    ).lower()
    if any(k in txt for k in ("厂房", "工业", "仓储", "industrial", "factory", "plant", "warehouse")):
        return "industrial"
    if any(k in txt for k in ("住宅", "洋房", "别墅", "公寓", "villa", "residence", "townhouse", "residential", "apt")):
        return "residential"
    return "public"


def extract_footprint_stats(footprint_xy: Sequence[Sequence[float]], height: float) -> Dict[str, Any]:
    poly = Polygon(footprint_xy)
    coords = list(poly.exterior.coords)
    edges = [float(np.linalg.norm(np.array(coords[i + 1]) - np.array(coords[i]))) for i in range(len(coords) - 1)]
    mrr = poly.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)
    mrr_edges = [float(np.linalg.norm(np.array(mc[i + 1]) - np.array(mc[i]))) for i in range(4)]
    return {
        "area_m2": round(float(poly.area), 1),
        "approx_width_m": round(min(mrr_edges), 1),
        "approx_length_m": round(max(mrr_edges), 1),
        "vertex_count": len(edges),
        "min_edge_m": round(min(edges), 2),
        "max_edge_m": round(max(edges), 2),
        "total_height_m": height,
    }


def compute_building_program_metrics(
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    tiers_list: Sequence[Dict[str, Any]],
    building_type: str,
    climate_zone: str,
    hvac_intensity: str = "auto",
    solar_coverage: str = "auto",
    ac_density: str = "auto",
) -> Dict[str, Any]:
    """按体量、总建面(GFA)与气候区精算符合建筑常识的机电与设施目标配额。"""
    base_poly = orient(Polygon(footprint_xy), sign=1.0)
    fp_area = float(base_poly.area)
    mrr = base_poly.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)[:-1]
    e0 = float(np.linalg.norm(np.array(mc[1]) - np.array(mc[0])))
    e1 = float(np.linalg.norm(np.array(mc[2]) - np.array(mc[1])))
    approx_w, approx_l = min(e0, e1), max(e0, e1)

    if tiers_list:
        fixed_total = sum(float(t["fixed_height_m"]) for t in tiers_list if float(t["fixed_height_m"]) > 0.1)
        ratio_sum = sum(float(t["height_ratio"]) for t in tiers_list if float(t["fixed_height_m"]) <= 0.1)
        if ratio_sum <= 1e-3:
            s_fix, rem_h = total_height / max(fixed_total, 1e-3), 0.0
        else:
            s_fix = (total_height * 0.7) / fixed_total if fixed_total >= total_height * 0.85 else 1.0
            rem_h = max(0.0, total_height - fixed_total * s_fix)
        t_heights = [
            (float(t["fixed_height_m"]) * s_fix) if float(t["fixed_height_m"]) > 0.1
            else (rem_h * (float(t["height_ratio"]) / ratio_sum))
            for t in tiers_list
        ]
        est_gfa, total_floors, std_floor_area, top_area = 0.0, 0, fp_area, fp_area
        for idx, (t, th) in enumerate(zip(tiers_list, t_heights)):
            if th < 2.2:
                continue
            ins = float(t["inset_m"])
            tp = base_poly.buffer(-ins, join_style=2) if abs(ins) >= 0.05 else base_poly
            if tp.is_empty:
                tp = base_poly
            elif tp.geom_type == "MultiPolygon":
                tp = max(tp.geoms, key=lambda g: g.area)
            nf = max(1, int(round(th / max(2.8, float(t["floor_height_m"])))))
            est_gfa += float(tp.area) * nf
            total_floors += nf
            if idx == len(tiers_list) - 1:
                top_area = float(tp.area)
                std_floor_area = float(tp.area)
    else:
        avg_fh = 3.2 if building_type == "residential" else (4.8 if building_type == "industrial" else 4.0)
        total_floors = max(1, int(round(total_height / avg_fh)))
        est_gfa = fp_area * total_floors
        std_floor_area, top_area = fp_area, fp_area

    cf = {
        "hot_summer_warm_winter": 1.20, "hot_summer_cold_winter": 1.05,
        "temperate_a": 0.90, "cold": 0.90, "severe_cold": 0.80,
    }.get(climate_zone, 1.0)
    eff_gfa = est_gfa * cf
    hvac_mult = {"light": 0.80, "medium": 1.0, "heavy": 1.25}.get(hvac_intensity, 1.0)
    if building_type == "residential":
        target_hvac_units, target_hvac_grid = 0, (0, 0)
    else:
        area_per_unit = 2200.0 if building_type == "industrial" else 1550.0
        target_hvac_units = max(3, min(24, int(round((eff_gfa / area_per_unit) * hvac_mult))))
        if total_height >= 100.0 or eff_gfa >= 40000:
            target_hvac_units = max(target_hvac_units, 16)
        elif total_height >= 60.0 or eff_gfa >= 15000:
            target_hvac_units = max(target_hvac_units, 8)
        elif total_height >= 30.0 or eff_gfa >= 6000:
            target_hvac_units = max(target_hvac_units, 6)
        elif eff_gfa >= 2800:
            target_hvac_units = max(target_hvac_units, 4)

        best_rc, best_err = (1, min(6, target_hvac_units)), 999.0
        for r in range(1, 5):
            for c in range(2, 7):
                n = r * c
                err = abs(n - target_hvac_units) + 0.15 * abs(c - r * 1.4)
                if n >= max(3, target_hvac_units - 1) and err < best_err:
                    best_err, best_rc = err, (r, c)
        target_hvac_grid = best_rc

    ac_mult = {"low": 0.80, "standard": 1.0, "high": 1.25}.get(ac_density, 1.0)
    if building_type == "residential" and total_height >= 6.0:
        target_ac_per_floor = max(2, min(10, int(round((std_floor_area / 62.0) * ac_mult))))
    else:
        target_ac_per_floor = 0

    if total_height > 90.0:
        pent_dims = (9.6, 6.4, 4.8)
    elif total_height > 50.0:
        pent_dims = (7.6, 5.4, 4.2)
    elif total_height > 22.0:
        pent_dims = (6.0, 4.4, 3.6)
    else:
        pent_dims = (4.2, 3.4, 2.9)

    sol_mult = {"compact": 0.65, "standard": 1.0, "extensive": 1.35}.get(solar_coverage, 1.0)
    target_solar_groups = max(3, min(18, int(round((top_area / 45.0) * sol_mult))))

    return {
        "footprint_area_m2": round(fp_area, 1),
        "std_floor_area_m2": round(std_floor_area, 1),
        "roof_area_m2": round(top_area, 1),
        "approx_width_m": round(approx_w, 1),
        "approx_length_m": round(approx_l, 1),
        "est_floors": total_floors,
        "est_gfa_m2": round(est_gfa, 1),
        "target_hvac_units": target_hvac_units,
        "target_hvac_grid": target_hvac_grid,
        "target_ac_per_floor": target_ac_per_floor,
        "target_penthouse_dims": pent_dims,
        "target_solar_groups": target_solar_groups,
    }