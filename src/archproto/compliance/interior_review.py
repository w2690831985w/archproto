from __future__ import annotations

from typing import Any, Dict, List


def review_interior_layout(
    stats: Dict[str, Any],
    total_height: float,
    total_floors: int,
    building_type: str = "public",
) -> Dict[str, Any]:
    """Simplified Chinese building code & geometric quality review for interior layouts.

    Checks:
    1. Partition walls do not butt into exterior window centers (wall_window_conflicts == 0)
    2. Stairwell 4-sided enclosure + exterior daylight/ventilation window area
       (GB 50016 §6.4.2 / GB 55037 §7.1.8: >= 1.0 m² top / >= 2.0 m² per 5 floors)
    3. Elevator presence for buildings >= 7 floors or > 21m (GB 50096 / GB 50352)
    4. Corridor & doorway clear widths (corridor >= 1.2m / 1.4m double-loaded; room door >= 0.9m)
    """
    score = 100.0
    issues: List[str] = []
    checks: Dict[str, bool] = {}

    # 1. Wall-to-window alignment (墙侧面不对着窗子)
    conflicts = int(stats.get("wall_window_conflicts", 0))
    snapped_walls = int(stats.get("walls_snapped_to_piers", 0))
    checks["no_wall_hitting_window"] = (conflicts == 0)
    if conflicts > 0:
        pen = min(30.0, conflicts * 6.0)
        score -= pen
        issues.append(f"有 {conflicts} 道室内隔墙端头接近/正对立面窗洞中心（已尝试吸附，仍需人工复核）")

    # 2. Stairwell enclosure & exterior window area
    stair_enclosed = bool(stats.get("stair_enclosed", False))
    checks["stair_4sided_enclosed"] = stair_enclosed
    if not stair_enclosed:
        score -= 20.0
        issues.append("楼梯间未形成四面封闭围护（不符合 GB 50016 §6.4.2 / GB 55037 §7.1.8 封闭楼梯间要求）")

    win_area_per_fl = float(stats.get("stair_win_area_m2_per_floor", 0.0))
    win_cnt = int(stats.get("stair_windows_built", 0))
    win_5fl_area = win_area_per_fl * min(5, max(1, total_floors))
    win_ok = (win_cnt >= max(1, total_floors)) and (win_area_per_fl >= 1.0 or win_5fl_area >= 2.0)
    checks["stair_exterior_window_gb"] = win_ok
    if not win_ok:
        score -= 10.0
        issues.append(
            f"楼梯间外墙采光通风窗面积偏小或缺失（当前 {win_cnt} 扇，单层 {win_area_per_fl:.2f}㎡，建议≥1.0㎡且每5层≥2.0㎡）"
        )

    # 3. Elevator requirement for >= 7 floors or > 21m
    elev_required = (total_floors >= 7) or (total_height > 21.0)
    elev_stops = int(stats.get("elevator_stops", 0))
    elev_ok = (not elev_required) or (elev_stops >= total_floors)
    checks["elevator_code_ok"] = elev_ok
    if not elev_ok:
        score -= 15.0
        issues.append(f"建筑 {total_floors} 层 / {total_height:.1f}m 应设电梯且贯通停站（当前停站 {elev_stops}/{total_floors}）")

    # 4. Corridor width & room doorway width
    corr_w = float(stats.get("corridor_width_m", 0.0))
    double_loaded = bool(stats.get("double_loaded", False))
    min_corr = 1.40 if double_loaded else 1.20
    corr_ok = (corr_w >= min_corr - 0.02)
    checks["corridor_width_ok"] = corr_ok
    if not corr_ok:
        score -= 10.0
        issues.append(f"内走廊净宽不足（当前 {corr_w:.2f}m，要求 ≥ {min_corr:.2f}m）")

    door_w = float(stats.get("room_door_width_m", 0.0))
    door_ok = (door_w >= 0.90 - 0.02) or (int(stats.get("rooms_built", 0)) == 0)
    checks["door_width_ok"] = door_ok
    if not door_ok:
        score -= 10.0
        issues.append(f"房间门洞净宽不足（当前 {door_w:.2f}m，建议 ≥ 0.90m）")

    # 5. Stair flights cover every floor transition
    exp_flights = max(0, (total_floors - 1) * 2)
    got_flights = int(stats.get("stair_flights_built", 0))
    flights_ok = got_flights >= exp_flights
    checks["stair_continuity_ok"] = flights_ok
    if not flights_ok:
        score -= 15.0
        issues.append(f"楼梯梯段未贯通全部楼层（当前 {got_flights}/{exp_flights} 跑）")

    final_score = max(0.0, round(score, 1))
    return {
        "interior_score": final_score,
        "passed": len(issues) == 0,
        "checks": checks,
        "issues": issues,
        "wall_window_conflicts": conflicts,
        "walls_snapped_to_piers": snapped_walls,
        "core_position": stats.get("core_position", "west_end"),
        "elevator_position": stats.get("elevator_position", "beside_stair"),
        "corridor_style": stats.get("corridor_style", "double_loaded"),
    }
