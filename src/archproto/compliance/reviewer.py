from __future__ import annotations

import time
from typing import Any, Dict, Optional, Sequence, Tuple

from pydantic import BaseModel
from shapely.geometry import Polygon

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.rules import (
    STYLE_PRESETS,
    compute_building_program_metrics,
    extract_footprint_stats,
    infer_building_type,
)
from archproto.compliance.schemas import (
    FunctionalLayoutPlan,
    apply_explicit_fixed_attrs,
    build_dynamic_plan_bundle_cls,
    build_static_bundle_system_prompt,
)
from archproto.llm.base import LLMBackend
from archproto.llm.heuristic import HeuristicBackend


def enforce_engineering_compliance(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    building_type: Optional[str] = None,
    climate_zone: Optional[str] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan, Dict[str, Any]]:
    DynCls = type(grammar)
    g_dict = grammar.model_dump()
    l_dict = layout.model_dump()
    fixes = []

    btype = building_type or g_dict.get("building_type", "public")
    czone = climate_zone or g_dict.get("climate_zone", "hot_summer_cold_winter")
    g_dict["building_type"] = btype
    g_dict["climate_zone"] = czone

    base_poly = Polygon(footprint_xy)
    is_high_rise = (total_height > 27.0) if btype == "residential" else (total_height > 24.0)

    tiers = g_dict["tiers"]
    if is_high_rise and len(tiers) >= 2:
        podium_inset = float(tiers[0]["inset_m"])
        for t in tiers[1:]:
            depth_diff = float(t["inset_m"]) - podium_inset
            if depth_diff > 4.0:
                old_in = t["inset_m"]
                t["inset_m"] = round(podium_inset + 4.0, 2)
                fixes.append(f"[GB 50016 7.2.1] 高层裙房进深 {depth_diff:.2f}m>4.0m -> {t['tier_name']} inset {old_in}m→{t['inset_m']}m")

    tower_inset = float(tiers[-1]["inset_m"]) if tiers else 0.0
    tower_poly = base_poly.buffer(-tower_inset, join_style=2) if abs(tower_inset) >= 0.05 else base_poly
    if tower_poly.is_empty:
        tower_poly = base_poly
    elif tower_poly.geom_type == "MultiPolygon":
        tower_poly = max(tower_poly.geoms, key=lambda p: p.area)
    std_floor_area = float(tower_poly.area)

    rfeats = list(l_dict.get("rooftop_features", []))
    heli_allowed = (btype == "public") and (total_height > 100.0) and (std_floor_area > 2000.0)
    if "helipad_deck" in rfeats and not heli_allowed:
        rfeats = [f for f in rfeats if f != "helipad_deck"]
        if not rfeats and l_dict.get("roof_type") == "flat_modern":
            rfeats = ["penthouse_core"]
        l_dict["rooftop_features"] = rfeats
        fixes.append(f"[GB 50016 7.4.1] 不满足停机坪准入(H={total_height:.1f}m, 塔楼面积={std_floor_area:.0f}m², 类型={btype}) -> 已剔除 helipad_deck")

    has_loading_gate = any(
        ent["entrance_type"] == "garage_loading_gate"
        and (ent.get("garage_subtype", "auto") == "loading_fire" or (ent.get("garage_subtype", "auto") == "auto" and btype == "industrial"))
        for ent in l_dict.get("extra_entrances", [])
    )
    if has_loading_gate and tiers and float(tiers[0]["floor_height_m"]) < 4.2:
        old_fh = tiers[0]["floor_height_m"]
        tiers[0]["floor_height_m"] = 4.3
        if 0.1 < float(tiers[0]["fixed_height_m"]) < 4.3:
            tiers[0]["fixed_height_m"] = 4.3
        fixes.append(f"[JGJ 100 / GB 50016] 装卸/消防车库门净高须>=4.0m -> 首层层高 {old_fh}m→4.3m")

    atts = list(l_dict.get("facade_attachments", []))
    if btype == "residential" and total_height >= 6.0 and not any(a["attachment_type"] == "ac_louver_unit" for a in atts):
        if len(atts) < 5:
            atts.append({"attachment_type": "ac_louver_unit", "edge_dir": "N", "along_ratio": 0.50, "height_ratio": 0.55})
            l_dict["facade_attachments"] = atts
            fixes.append("[GB 50352 / GB 55015] 居住建筑自动增设外墙空调百叶机位（底标高>=2.50m，多面实墙垛挂装）")

    if total_height > 100.0:
        fixes.append(f"[GB 55037 7.1.15] 高度 {total_height:.1f}m>100m -> 自动按 <=50m 间隔插入避难层百叶腰带")

    return DynCls.model_validate(g_dict), FunctionalLayoutPlan.model_validate(l_dict), {
        "building_id": g_dict["building_id"],
        "building_type": btype,
        "climate_zone": czone,
        "total_height_m": total_height,
        "std_floor_area_m2": round(std_floor_area, 1),
        "is_high_rise": is_high_rise,
        "helipad_allowed": heli_allowed,
        "pre_fixes": fixes,
    }


def should_omit_rooftop_penthouse(
    total_height: float,
    g_dict: Dict[str, Any],
    fixed_attrs: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """判断该建筑是否无需在屋顶突出放置电梯/配电间（penthouse_core）：
    1. 显式 fixed_attrs.rooftop_penthouse 可强制开启或关闭；
    2. 低层建筑（H < 10.5m，通常 ≤ 2 层）无需出屋面电梯机房；
    3. 高科技/现代幕墙建筑（metal_panel / 高金属度 / 科技赛博提示词）默认采用内置设备层与无机房电梯。
    """
    fa = fixed_attrs or {}
    if fa.get("rooftop_penthouse") is True:
        return False, ""
    if fa.get("rooftop_penthouse") is False or fa.get("internal_penthouse") is True:
        return True, "显式指定机房内置"
    if total_height < 10.5:
        return True, f"低层建筑(H={total_height:.1f}m≤2层)无需出屋面机房"

    ms = g_dict.get("material_spec", {}) or {}
    concept = str(g_dict.get("design_concept", "")).lower()
    is_hightech_mat = (ms.get("wall_pattern") == "metal_panel") or (float(ms.get("metallic", 0.0)) >= 0.22)
    is_hightech_kw = any(k in concept for k in ("科技", "高科技", "赛博", "未来", "无机房", "cyber", "high-tech", "hightech", "sleek", "mrl"))
    if is_hightech_mat or is_hightech_kw:
        return True, "高科技/现代幕墙建筑采用内置设备层与无机房电梯"
    return False, ""


def enforce_design_plausibility(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    building_type: Optional[str] = None,
    climate_zone: Optional[str] = None,
    fixed_attrs: Optional[Dict[str, Any]] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan, Dict[str, Any]]:
    DynCls = type(grammar)
    g_dict = grammar.model_dump()
    l_dict = layout.model_dump()
    p_fixes = []

    btype = building_type or g_dict.get("building_type", "public")
    czone = climate_zone or g_dict.get("climate_zone", "hot_summer_cold_winter")
    tiers = g_dict["tiers"]

    for idx, t in enumerate(tiers):
        fh = float(t["floor_height_m"])
        if btype == "residential":
            lo, hi = (3.0, 4.5) if idx == 0 else (2.8, 3.6)
        elif btype == "industrial":
            lo, hi = (4.2, 6.5) if idx == 0 else (3.8, 6.0)
        else:
            lo, hi = (4.0, 6.5) if idx == 0 else (3.3, 5.2)
        if fh < lo or fh > hi:
            new_fh = round(max(lo, min(hi, fh)), 2)
            t["floor_height_m"] = new_fh
            if 0.1 < float(t["fixed_height_m"]) < new_fh:
                t["fixed_height_m"] = new_fh
            p_fixes.append(f"[层高常理] {t['tier_name']} 层高 {fh:.2f}m 超出 {btype} 合理区间[{lo},{hi}]m -> {new_fh}m")

    if len(tiers) >= 2:
        podium_in = float(tiers[0]["inset_m"])
        for idx in range(1, len(tiers)):
            if float(tiers[idx]["inset_m"]) < podium_in - 0.5:
                old_in = tiers[idx]["inset_m"]
                tiers[idx]["inset_m"] = round(podium_in, 2)
                p_fixes.append(f"[体量收分] {tiers[idx]['tier_name']} inset={old_in}m 较首层({podium_in}m)倒挂 -> 收齐至 {tiers[idx]['inset_m']}m")
        for idx in range(2, len(tiers)):
            prev_in, cur_in = float(tiers[idx - 1]["inset_m"]), float(tiers[idx]["inset_m"])
            if cur_in < prev_in - 0.6:
                if cur_in >= podium_in - 0.05:
                    old_prev = tiers[idx - 1]["inset_m"]
                    tiers[idx - 1]["inset_m"] = round(cur_in, 2)
                    p_fixes.append(f"[体量收分] 平滑中段异常收腰: {tiers[idx - 1]['tier_name']} inset {old_prev}m→{cur_in}m")
                else:
                    tiers[idx]["inset_m"] = round(prev_in, 2)
                    p_fixes.append(f"[体量收分] {tiers[idx]['tier_name']} inset {cur_in}m→{prev_in}m")

    for idx, t in enumerate(tiers):
        for rk in ("main_rhythm", "side_rhythm"):
            new_r, changed = [], False
            for m in t[rk]:
                if btype in ("public", "industrial") and "balcony" in m:
                    m = "bay_sunshade_public_01" if btype == "public" else "bay_ribbed_side_wall_01"
                    changed = True
                elif btype == "residential" and idx > 0 and m.startswith("ground_"):
                    m = "bay_residential_std_01"
                    changed = True
                new_r.append(m)
            if changed:
                t[rk] = new_r
                p_fixes.append(f"[构件语义] {t['tier_name']}.{rk} 自动替换跨建筑类型错配开间")

    rtype = l_dict.get("roof_type", "flat_modern")
    if (total_height > 27.0 or btype == "industrial") and rtype != "flat_modern":
        l_dict["roof_type"] = "flat_modern"
        p_fixes.append(f"[屋顶常理] H={total_height:.1f}m/{btype} 不宜采用 {rtype} -> 修正为 flat_modern")
    elif total_height > 15.0 and rtype == "villa_open_terrace":
        l_dict["roof_type"] = "flat_modern"
        p_fixes.append(f"[屋顶常理] H={total_height:.1f}m > 15m 不宜采用别墅露台 -> 修正为 flat_modern")

    prog = compute_building_program_metrics(
        footprint_xy, total_height, tiers, btype, czone,
        hvac_intensity=l_dict.get("hvac_intensity", "auto"),
        solar_coverage=l_dict.get("solar_coverage", "auto"),
        ac_density=l_dict.get("ac_density", "auto"),
    )

    atts = list(l_dict.get("facade_attachments", []))
    clean_atts, has_ac = [], False
    for a in atts:
        at = a["attachment_type"]
        if btype == "residential" and at == "vertical_signboard":
            p_fixes.append("[立面常理] 居住建筑剔除商业竖招牌 vertical_signboard")
            continue
        if btype == "residential" and total_height <= 13.0 and at == "exterior_staircase":
            p_fixes.append("[立面常理] 低层独栋别墅剔除工业风室外钢梯 exterior_staircase")
            continue
        if btype in ("public", "industrial") and at == "ac_louver_unit":
            p_fixes.append(f"[立面常理] {btype} 采用集中空调，剔除家用外墙空调机位 ac_louver_unit")
            continue
        if at == "ac_louver_unit":
            if has_ac:
                continue
            has_ac = True
        clean_atts.append(a)
    if btype == "residential" and total_height >= 6.0 and not has_ac:
        clean_atts = clean_atts[:4]
        clean_atts.append({"attachment_type": "ac_louver_unit", "edge_dir": "N", "along_ratio": 0.50, "height_ratio": 0.55})
        p_fixes.append(f"[空调配比] 居住建筑启用多面实墙垛空调阵列（目标 {prog['target_ac_per_floor']}列/层）")
    l_dict["facade_attachments"] = clean_atts[:5]

    rfeats = []
    for rf in l_dict.get("rooftop_features", []):
        if rf not in rfeats:
            rfeats.append(rf)
    if l_dict.get("roof_type", "flat_modern") == "flat_modern":
        filtered_rf = []
        for rf in rfeats:
            if btype == "industrial" and rf in ("garden_pergola", "landmark_spire"):
                p_fixes.append(f"[屋顶常理] 工业厂房剔除不合常理设施 {rf}")
                continue
            if total_height < 24.0 and rf == "landmark_spire":
                p_fixes.append(f"[屋顶常理] 低层建筑(H={total_height:.1f}m)剔除违和塔尖 landmark_spire")
                continue
            if btype == "residential" and rf == "hvac_cooling" and prog["est_gfa_m2"] < 15000:
                p_fixes.append("[屋顶常理] 中小住宅采用户式空调，剔除大型冷却塔 hvac_cooling")
                continue
            filtered_rf.append(rf)

        omit_ph, omit_ph_reason = should_omit_rooftop_penthouse(total_height, g_dict, fixed_attrs=fixed_attrs)
        if omit_ph:
            if "penthouse_core" in filtered_rf:
                filtered_rf = [rf for rf in filtered_rf if rf != "penthouse_core"]
                p_fixes.append(f"[屋顶常理] {omit_ph_reason} -> 已移除出屋面机房 penthouse_core")
        elif total_height >= 12.0 and "penthouse_core" not in filtered_rf:
            if len(filtered_rf) < 5:
                filtered_rf.append("penthouse_core")
            else:
                filtered_rf[-1] = "penthouse_core"
            p_fixes.append(f"[机电完备] H={total_height:.1f}m 平屋顶补齐电梯/楼梯机房 penthouse_core")

        if (btype == "industrial" or (btype == "public" and (prog["est_gfa_m2"] >= 2000 or total_height >= 20.0))) and "hvac_cooling" not in filtered_rf:
            if len(filtered_rf) < 5:
                filtered_rf.append("hvac_cooling")
            else:
                for drop_k in ("garden_pergola", "landmark_spire", "solar_array"):
                    if drop_k in filtered_rf:
                        filtered_rf[filtered_rf.index(drop_k)] = "hvac_cooling"
                        break
            p_fixes.append(f"[暖通配比] {btype}(GFA≈{prog['est_gfa_m2']:.0f}m²) 补齐屋顶散热机组阵列（目标 {prog['target_hvac_units']}台）")

        if btype == "industrial" and "roof_skylight" not in filtered_rf and len(filtered_rf) < 5:
            filtered_rf.append("roof_skylight")
            p_fixes.append("[工业采光] 工业厂房增设合规屋顶采光天窗带（<=15%）")

        l_dict["rooftop_features"] = filtered_rf[:5]

    ents = list(l_dict.get("extra_entrances", []))
    if btype == "industrial" and not any(e["entrance_type"] == "garage_loading_gate" for e in ents):
        if len(ents) < 3:
            ents.append({"entrance_type": "garage_loading_gate", "edge_dir": "E", "along_ratio": 0.50, "garage_subtype": "loading_fire"})
            p_fixes.append("[交通组织] 工业厂房补齐 4.4m×4.1m 装卸兼消防通道大门")
    elif btype == "public" and prog["footprint_area_m2"] >= 600.0 and len(ents) == 0:
        ents.append({"entrance_type": "garage_loading_gate", "edge_dir": "N", "along_ratio": 0.50, "garage_subtype": "double_car"})
        p_fixes.append("[交通组织] 大型公建(基底>=600m²)补齐北侧后勤/地下车库出入口")
    l_dict["extra_entrances"] = ents[:3]

    omit_ph_ctx, omit_ph_reason_ctx = should_omit_rooftop_penthouse(total_height, g_dict, fixed_attrs=fixed_attrs)
    plausibility_ctx = dict(prog)
    plausibility_ctx.update({
        "building_id": g_dict["building_id"], "building_type": btype,
        "climate_zone": czone, "total_height_m": total_height,
        "plausibility_fixes": p_fixes,
        "penthouse_omitted": omit_ph_ctx,
        "penthouse_omitted_reason": omit_ph_reason_ctx,
    })
    return DynCls.model_validate(g_dict), FunctionalLayoutPlan.model_validate(l_dict), plausibility_ctx


def run_dual_review_pipeline(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    building_type: Optional[str] = None,
    climate_zone: Optional[str] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan, Dict[str, Any], Dict[str, Any]]:
    g1, l1, cctx1 = enforce_engineering_compliance(grammar, layout, footprint_xy, total_height, building_type, climate_zone)
    g2, l2, pctx = enforce_design_plausibility(g1, l1, footprint_xy, total_height, building_type, climate_zone)
    g3, l3, cctx2 = enforce_engineering_compliance(g2, l2, footprint_xy, total_height, building_type, climate_zone)
    merged = list(cctx1["pre_fixes"])
    for fx in cctx2["pre_fixes"]:
        if fx not in merged:
            merged.append(fx)
    cctx2["pre_fixes"] = merged
    return g3, l3, cctx2, pctx


def run_dual_review_pipeline_v6(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    building_type: Optional[str] = None,
    climate_zone: Optional[str] = None,
    fixed_attrs: Optional[Dict[str, Any]] = None,
    mat_catalog_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan, Dict[str, Any], Dict[str, Any]]:
    g0, l0, _ = apply_explicit_fixed_attrs(grammar, layout, fixed_attrs, total_height, mat_catalog_map)
    g1, l1, cctx = enforce_engineering_compliance(g0, l0, footprint_xy, total_height, building_type, climate_zone)
    g1, l1, pctx = enforce_design_plausibility(g1, l1, footprint_xy, total_height, building_type, climate_zone, fixed_attrs=fixed_attrs)
    g2, l2, exp_meta = apply_explicit_fixed_attrs(g1, l1, fixed_attrs, total_height, mat_catalog_map)
    for w in exp_meta["warnings"]:
        if w not in cctx["pre_fixes"]:
            cctx["pre_fixes"].append(w)
    cctx["explicit_meta"] = exp_meta
    return g2, l2, cctx, pctx


def plan_building_bundle(
    case: Dict[str, Any],
    backend: LLMBackend,
    asset_lib: AssetLibrary,
    mat_lib: MaterialLibrary,
    new_mod_id: Optional[str] = None,
    fixed_attrs: Optional[Dict[str, Any]] = None,
    variant_idx: int = 0,
) -> Tuple[BaseModel, FunctionalLayoutPlan, float]:
    """通过统一 LLMBackend 执行 V6 合并 Schema 单次规划（内置 Heuristic 安全回退）。"""
    t0 = time.time()
    BundleCls = build_dynamic_plan_bundle_cls(asset_lib, mat_lib)
    btype = infer_building_type(case)
    czone = case.get("climate_zone", "hot_summer_cold_winter")
    style_preset = case.get("style_preset", "sunny_modern_cbd")

    if isinstance(backend, HeuristicBackend):
        bundle = backend.generate_structured("", case, BundleCls)
        return bundle.grammar, bundle.layout, round(time.time() - t0, 3)

    stats = extract_footprint_stats(case["footprint"], case["height"])
    prog_hint = compute_building_program_metrics(case["footprint"], case["height"], [], btype, czone)
    plausibility_hints = {
        "est_floors": prog_hint["est_floors"],
        "est_gfa_m2": prog_hint["est_gfa_m2"],
        "recommended_floor_height_m": {
            "residential": "首层3.2-4.2m, 标准层2.9-3.4m",
            "public": "首层4.5-6.0m, 标准层3.6-4.5m",
            "industrial": "4.2-6.0m",
        }[btype],
        "recommended_hvac_units": prog_hint["target_hvac_units"],
        "recommended_ac_per_floor": prog_hint["target_ac_per_floor"],
        "helipad_allowed": bool(btype == "public" and case["height"] > 100.0 and stats["area_m2"] > 2000.0),
        "forbidden_attachments": ["vertical_signboard"] if btype == "residential" else ["ac_louver_unit"],
        "must_include_rooftop_if_flat": (
            ["penthouse_core", "hvac_cooling", "roof_skylight"] if btype == "industrial"
            else (["penthouse_core", "hvac_cooling"] if (btype == "public" and (case["height"] >= 20 or prog_hint["est_gfa_m2"] >= 2000))
                  else (["penthouse_core"] if case["height"] >= 12 else []))
        ),
    }

    user_payload: Dict[str, Any] = {
        "id": case["id"],
        "building_type": btype,
        "climate_zone": czone,
        "style_preset_guideline": STYLE_PRESETS.get(style_preset, STYLE_PRESETS["sunny_modern_cbd"]),
        "brief": case["prompt"],
        "stats": stats,
        "plausibility_hints": plausibility_hints,
    }
    if fixed_attrs:
        user_payload["fixed_attrs_must_follow"] = fixed_attrs
    if new_mod_id:
        user_payload["must_use_new_module"] = new_mod_id
    if variant_idx > 0:
        user_payload["variant_note"] = f"设计基因变体#{variant_idx + 1}：保持同一风貌前提下，微调开间组合、体量收分或材质明暗层次。"

    sys_prompt = build_static_bundle_system_prompt(asset_lib, mat_lib)
    temp = min(0.45, 0.18 + 0.08 * variant_idx)
    try:
        bundle = backend.generate_structured(
            system_prompt=sys_prompt,
            user_payload=user_payload,
            schema_cls=BundleCls,
            temperature=temp,
            max_tokens=2800,
            retries=2,
        )
        return bundle.grammar, bundle.layout, round(time.time() - t0, 2)
    except Exception:
        fb = HeuristicBackend().generate_structured("", case, BundleCls)
        return fb.grammar, fb.layout, round(time.time() - t0, 2)