from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def evaluate_plausibility_audit(
    audit: Dict[str, Any], pctx: Dict[str, Any], tiers_meta: Sequence[Dict[str, Any]], layout: Any
) -> Dict[str, Any]:
    btype = audit.get("building_type", "public")
    h = float(audit.get("height_m", 0.0))
    roof_kind = getattr(layout, "roof_type", "flat_modern")
    checks = []

    def add_chk(name: str, status: str, detail: str, pen: int = 0) -> None:
        checks.append({"name": name, "status": status, "detail": detail, "penalty": pen})

    if btype == "residential" and h >= 6.0:
        tgt_ac = int(pctx.get("target_ac_per_floor", 2))
        act_cols = int(audit.get("ac_columns_placed", 0))
        tot_ac = int(audit.get("ac_units_placed", 0))
        dirs = "/".join(audit.get("ac_dirs_used", [])) or "无"
        if act_cols >= max(2, math.ceil(tgt_ac * 0.70)):
            add_chk("空调机位配比", "PASS", f"{act_cols}列/层(目标{tgt_ac}), 共{tot_ac}台 [{dirs}]")
        elif act_cols >= 2:
            add_chk("空调机位配比", "WARN", f"{act_cols}列/层 略低于目标{tgt_ac} (共{tot_ac}台 [{dirs}])", 8)
        else:
            add_chk("空调机位配比", "FAIL", f"仅{act_cols}列/层(目标{tgt_ac})，明显不足", 20)
    else:
        add_chk("空调机位配比", "PASS", f"{btype}集中暖通(外墙散机=0)")

    if roof_kind == "flat_modern" and "hvac_cooling" in layout.rooftop_features:
        tgt_hv = int(pctx.get("target_hvac_units", 4))
        act_hv = int(audit.get("hvac_units_placed", 0))
        desc = "+".join(audit.get("hvac_farms_desc", [])) or "0台"
        scr = "含隔声百叶屏障" if audit.get("hvac_has_screen") else "开放式阵列"
        if act_hv >= max(3, math.ceil(tgt_hv * 0.65)):
            add_chk("屋顶散热阵列", "PASS", f"{act_hv}台(目标{tgt_hv}, 排阵={desc}, {scr})")
        elif act_hv >= 3:
            add_chk("屋顶散热阵列", "WARN", f"受屋顶空间约束实装{act_hv}台(目标{tgt_hv}, {desc})", 8)
        else:
            add_chk("屋顶散热阵列", "FAIL", f"实装仅{act_hv}台，与GFA≈{pctx.get('est_gfa_m2', 0):.0f}m²严重不匹配", 20)
    else:
        add_chk("屋顶散热阵列", "PASS", f"{roof_kind}无需集中冷却塔")

    if roof_kind == "flat_modern" and "penthouse_core" in layout.rooftop_features and h >= 10.5:
        pd = audit.get("penthouse_dims")
        if pd is not None:
            add_chk("出屋面核心筒", "PASS", f"{pd[0]}×{pd[1]}×{pd[2]}m")
        else:
            add_chk("出屋面核心筒", "WARN", "屋顶过于狭窄未能放置核心筒", 10)
    else:
        reason = pctx.get("penthouse_omitted_reason") or f"{roof_kind}/低层无需独立大机房"
        add_chk("出屋面核心筒", "PASS", reason)

    if roof_kind == "flat_modern":
        occ_r = float(audit.get("roof_occ_ratio", 0.0))
        if not layout.rooftop_features:
            add_chk("屋顶空间占用", "PASS", "洁净屋面(低层/设备内置)")
        elif 0.05 <= occ_r <= 0.72:
            add_chk("屋顶空间占用", "PASS", f"主轴对齐占用率={occ_r * 100:.1f}%")
        elif occ_r > 0.72:
            add_chk("屋顶空间占用", "WARN", f"屋顶偏拥挤({occ_r * 100:.1f}%)", 6)
        else:
            add_chk("屋顶空间占用", "WARN", f"屋顶偏空旷({occ_r * 100:.1f}%)", 5)
    else:
        add_chk("屋顶空间占用", "PASS", f"特色屋顶({roof_kind})")

    if btype == "industrial" and roof_kind == "flat_modern":
        sr = float(audit.get("roof_skylight_ratio", 0.0))
        add_chk("工业屋顶采光", "PASS" if sr <= 0.15 else "FAIL", f"采光天窗占比={sr * 100:.1f}%(≤15%)", 0 if sr <= 0.15 else 15)
    elif "solar_array" in layout.rooftop_features and roof_kind == "flat_modern":
        sg = int(audit.get("solar_groups_placed", 0))
        add_chk("光伏矩阵规模", "PASS" if sg >= 3 else "WARN", f"实装{sg}组光伏方阵", 0 if sg >= 3 else 5)

    fhs = [round(t["actual_fh"], 2) for t in tiers_meta]
    insets = [round(t["inset_m"], 2) for t in tiers_meta]
    mono_ok = all(insets[i] >= insets[i - 1] - 0.65 for i in range(1, len(insets)))
    add_chk("层高与体量收分", "PASS" if mono_ok else "WARN", f"层高={fhs}m, 退台={insets}m", 0 if mono_ok else 8)

    score = max(0, 100 - sum(c["penalty"] for c in checks))
    audit["plausibility"] = {
        "score": score,
        "est_gfa_m2": pctx.get("est_gfa_m2", 0.0),
        "roof_area_m2": pctx.get("roof_area_m2", 0.0),
        "checks": checks,
        "pre_fixes": list(pctx.get("plausibility_fixes", [])),
    }
    return audit


def evaluate_compliance_score(audit: Dict[str, Any]) -> Dict[str, Any]:
    btype = audit.get("building_type", "public")
    h = float(audit.get("height_m", 0.0))
    deductions: List[Dict[str, Any]] = []
    passed: List[str] = []

    def deduct(rule: str, item: str, pen: int, detail: str) -> None:
        deductions.append({"rule": rule, "item": item, "penalty": int(pen), "detail": detail})

    wwr_bad = []
    for d, val_str in audit.get("wwr_by_dir", {}).items():
        m = re.match(r"([0-9.]+)\(≤([0-9.]+)\)", str(val_str))
        if m:
            actual_v, lim_v = float(m.group(1)), float(m.group(2))
            max_allow = 0.80 if (btype == "public" and audit.get("sunshade_triggered_edges", 0) > 0) else lim_v
            if actual_v > max_allow + 0.015:
                wwr_bad.append(f"{d}向={actual_v:.2f}>上限{max_allow:.2f}")
    if wwr_bad:
        deduct("GB 55015", "窗墙面积比超限", 15, "; ".join(wwr_bad))
    else:
        passed.append("分朝向WWR达标")

    if h >= 10.0:
        fr_cnt = int(audit.get("fire_rescue_windows_cnt", 0))
        min_expected = max(1, int((h - 6.5) // 4.5))
        if fr_cnt == 0:
            deduct("GB 50016 7.2.5", "缺失消防救援口", 20, f"H={h:.1f}m(≥3层) 实装救援口=0个")
        elif fr_cnt < min_expected:
            deduct("GB 50016 7.2.5", "消防救援口数量偏少", 8, f"H={h:.1f}m 实装{fr_cnt}个 < 建议下限{min_expected}个")
        else:
            passed.append(f"消防救援口({fr_cnt}处)")

    stairs = audit.get("stair_metrics", [])
    if stairs:
        st_bad = []
        for idx, sm in enumerate(stairs, 1):
            if float(sm.get("max_riser", 0)) > 0.1755:
                st_bad.append(f"梯{idx}踏步高{sm['max_riser']}m>0.175m")
            if float(sm.get("min_tread", 1)) < 0.259:
                st_bad.append(f"梯{idx}踏面宽{sm['min_tread']}m<0.26m")
            if float(sm.get("handrail_h", 0)) < 1.095:
                st_bad.append(f"梯{idx}扶手高{sm['handrail_h']}m<1.10m")
            if float(sm.get("lane_w", 0)) < 0.795:
                st_bad.append(f"梯{idx}净宽{sm['lane_w']}m<0.80m")
        if st_bad:
            deduct("GB 55037 / GB 50352", "室外楼梯几何尺寸违规", 15, "; ".join(st_bad))
        if int(audit.get("stair_2m_fire_zones", 0)) < len(stairs):
            deduct("GB 50016 6.4.5", "室外楼梯2m防火实墙缺失", 20, f"楼梯{len(stairs)}部，仅注册{audit.get('stair_2m_fire_zones', 0)}处2m禁开窗区")
        else:
            passed.append(f"室外梯尺寸+2m防火实墙({len(stairs)}部)")

    aprons = audit.get("entrance_aprons", [])
    if not aprons:
        deduct("GB 55019", "缺失合规入口台阶/坡道", 12, "未检测到已装配的主/次入口台阶与无障碍坡道")
    else:
        ap_bad = []
        for idx, ap in enumerate(aprons, 1):
            if ap.get("n_steps", 0) > 0:
                if float(ap.get("riser", 0)) > 0.155:
                    ap_bad.append(f"入口{idx}踏步高{ap['riser']}m>0.15m")
                if float(ap.get("tread", 1)) < 0.295:
                    ap_bad.append(f"入口{idx}踏面宽{ap['tread']}m<0.30m")
                if float(ap.get("step_w", 0)) > 4.0 and int(ap.get("divider_handrails", 0)) < 1:
                    ap_bad.append(f"入口{idx}宽{ap['step_w']}m>4.0m但缺中间分隔扶手")
            if not ap.get("ok", False):
                ap_bad.append(f"入口{idx}无障碍坡道未通过")
        if ap_bad:
            deduct("GB 55019 / GB 55037 7.1.4", "入口台阶/无障碍不达标", 10, "; ".join(ap_bad))
        else:
            passed.append(f"入口台阶与无障碍坡道({len(aprons)}处)")

    if h > 100.0:
        refs = sorted(float(z) for z in audit.get("refuge_floors_z", []))
        if not refs:
            deduct("GB 55037 7.1.15", "超高层缺失避难层", 25, f"H={h:.1f}m>100m 未插入任何避难层")
        else:
            gaps = [refs[0]] + [refs[i] - refs[i - 1] for i in range(1, len(refs))] + [h - refs[-1]]
            max_gap = max(gaps)
            if max_gap > 50.5:
                deduct("GB 55037 7.1.15", "避难层间距超50m", 15, f"避难层标高={refs}m, 最大间隔{max_gap:.1f}m>50m")
            else:
                passed.append(f"超高层避难层(标高={refs}m, 最大间隔{max_gap:.1f}m≤50m)")

    if audit.get("helipad_placed", False):
        if not (btype == "public" and h > 100.0):
            deduct("GB 50016 7.4.1", "停机坪违规越界设置", 20, f"类型={btype}, H={h:.1f}m")
        elif int(audit.get("helipad_exits_cnt", 0)) < 2:
            deduct("GB 50016 7.4.2", "停机坪屋面出口不足", 15, f"仅{audit.get('helipad_exits_cnt', 0)}个出口")
        else:
            passed.append(f"停机坪准入+≥5m净距+{audit['helipad_exits_cnt']}出口")

    if btype == "industrial":
        sr = float(audit.get("roof_skylight_ratio", 0.0))
        if sr > 0.15 + 1e-4:
            deduct("GB 55015 3.1.7", "工业屋顶透光面积超15%", 15, f"实测透光比={sr * 100:.1f}% > 15%")
        else:
            passed.append(f"工业屋顶透光率({sr * 100:.1f}%≤15%)")

    if btype == "residential" and h >= 6.0 and int(audit.get("ac_units_placed", 0)) == 0:
        deduct("GB 50352 / GB 55015", "居住建筑缺少外墙空调机位", 10, "H>=6m 住宅未装配任何合规空调机位")

    final_score = max(0, 100 - sum(d["penalty"] for d in deductions))
    raw_fixed_items = []
    for fx in audit.get("pre_fixes", []):
        if "自动按 <=50m 间隔插入避难层" in fx:
            continue
        raw_fixed_items.append((10, fx))
    if int(audit.get("garage_rerouted_from_rescue", 0)) > 0:
        cnt_r = int(audit["garage_rerouted_from_rescue"])
        raw_fixed_items.append((10 * cnt_r, f"[GB 50016 7.2.2] 高层主扑救面车库门自动改道 ({cnt_r}处)"))

    raw_ref_score = max(0, final_score - min(45, sum(p for p, _ in raw_fixed_items)))
    return {
        "final_score": final_score,
        "raw_ref_score": raw_ref_score,
        "deductions": deductions,
        "passed": passed,
        "raw_fixed_items": raw_fixed_items,
    }


def evaluate_plausibility_breakdown(audit: Dict[str, Any]) -> Dict[str, Any]:
    pl = audit.get("plausibility", {})
    checks = pl.get("checks", [])
    deductions = []
    for c in checks:
        pen = int(c.get("penalty", 0))
        if pen > 0 or c.get("status") in ("WARN", "FAIL"):
            deductions.append({"item": c["name"], "status": c["status"], "penalty": pen, "detail": c["detail"]})
    final_score = int(pl.get("score", max(0, 100 - sum(d["penalty"] for d in deductions))))
    raw_fixed_items = [(6, fx) for fx in pl.get("pre_fixes", [])]
    raw_ref_score = max(0, final_score - min(45, sum(p for p, _ in raw_fixed_items)))
    return {
        "final_score": final_score,
        "raw_ref_score": raw_ref_score,
        "deductions": deductions,
        "raw_fixed_items": raw_fixed_items,
        "est_gfa_m2": pl.get("est_gfa_m2", 0.0),
    }


def run_full_acceptance_review(
    audit_batches: Sequence[Tuple[str, Sequence[Dict[str, Any]]]],
    pass_compliance: int = 90,
    pass_plausibility: int = 85,
    mode_label: str = "ArchProto V6",
    save_json_path: Optional[Path | str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    all_records = []
    deduction_counter: Counter[str] = Counter()

    for batch_name, audits in audit_batches:
        for a in audits:
            comp = evaluate_compliance_score(a)
            plau = evaluate_plausibility_breakdown(a)
            total_sc = round(comp["final_score"] * 0.55 + plau["final_score"] * 0.45, 1)
            is_pass = (comp["final_score"] >= pass_compliance) and (plau["final_score"] >= pass_plausibility)
            verdict = "PASS" if is_pass else ("WARN" if total_sc >= 80 else "FAIL")
            for d in comp["deductions"]:
                deduction_counter[f"[合规] {d['item']}"] += 1
            for d in plau["deductions"]:
                deduction_counter[f"[合理性] {d['item']}"] += 1
            if verbose and not is_pass:
                print(f"  ⚠️ {a['building_id']}: 合规={comp['final_score']} / 合理性={plau['final_score']} | Compliance={comp['final_score']} / Plausibility={plau['final_score']}")

            all_records.append({
                "batch": batch_name,
                "building_id": a["building_id"],
                "building_type": a["building_type"],
                "zone_code": a.get("zone_code", ""),
                "archetype": a.get("archetype", ""),
                "height_m": a["height_m"],
                "est_gfa_m2": plau["est_gfa_m2"],
                "verdict": verdict,
                "passed": is_pass,
                "total_score": total_sc,
                "compliance_final": comp["final_score"],
                "compliance_raw_ref": comp["raw_ref_score"],
                "compliance_deductions": comp["deductions"],
                "plausibility_final": plau["final_score"],
                "plausibility_raw_ref": plau["raw_ref_score"],
                "plausibility_deductions": plau["deductions"],
                "auto_healed_items": [fx for _, fx in comp["raw_fixed_items"] + plau["raw_fixed_items"]],
            })

    n_tot = len(all_records)
    n_pass = sum(1 for r in all_records if r["passed"])
    avg_c = sum(r["compliance_final"] for r in all_records) / max(1, n_tot)
    avg_p = sum(r["plausibility_final"] for r in all_records) / max(1, n_tot)
    avg_t = sum(r["total_score"] for r in all_records) / max(1, n_tot)
    all_ded_cnt = sum(len(r["compliance_deductions"]) + len(r["plausibility_deductions"]) for r in all_records)

    report = {
        "mode": mode_label,
        "summary": {
            "total_buildings": n_tot,
            "passed_buildings": n_pass,
            "pass_rate_pct": round(n_pass / max(1, n_tot) * 100.0, 1),
            "avg_total_score": round(avg_t, 2),
            "avg_compliance_score": round(avg_c, 2),
            "avg_plausibility_score": round(avg_p, 2),
            "residual_deduction_count": all_ded_cnt,
            "top_deductions": dict(deduction_counter.most_common(10)),
        },
        "buildings": all_records,
    }
    if save_json_path:
        out_p = Path(save_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report