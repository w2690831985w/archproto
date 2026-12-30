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
    2. Main entrance lobby is NOT blocked by stairwell or elevator shaft
    3. Stairwell count meets floor-area guidance (req_stairs, e.g. >= 2 for >= 200 m²)
    4. Elevator count meets floor-area & height guidance (GB 50096 / GB 50352)
    5. Stairwell 4-sided enclosure + exterior daylight/ventilation window area
       (GB 50016 §6.4.2 / GB 55037 §7.1.8: >= 1.0 m² top / >= 2.0 m² per 5 floors)
    6. Corridor & doorway clear widths + vertical stair continuity
    """
    score = 100.0
    issues: List[str] = []
    checks: Dict[str, bool] = {}

    # 1. Wall-to-window alignment
    conflicts = int(stats.get("wall_window_conflicts", 0))
    snapped_walls = int(stats.get("walls_snapped_to_piers", 0))
    checks["no_wall_hitting_window"] = (conflicts == 0)
    if conflicts > 0:
        score -= min(25.0, conflicts * 6.0)
        issues.append(f"有 {conflicts} 道室内隔墙端头接近/正对立面窗洞中心（已尝试吸附，仍需人工复核）")

    # 2. Main entrance lobby NOT blocked
    ent_blocked = bool(stats.get("main_entrance_blocked", False))
    checks["main_entrance_clear"] = (not ent_blocked)
    if ent_blocked:
        score -= 25.0
        issues.append("楼梯间或电梯井侵入正门大厅净空区，严重阻挡主入口通行！")

    # 3. Stairwell count sized by floor area
    req_stairs = int(stats.get("req_stairs", 1))
    stairs_cnt = int(stats.get("stairs_count", 1 if stats.get("stair_flights_built", 0) > 0 else 0))
    stairs_cnt_ok = stairs_cnt >= req_stairs
    checks["stair_count_code_ok"] = stairs_cnt_ok
    if not stairs_cnt_ok:
        score -= 15.0
        issues.append(f"疏散楼梯间数量不足（当前 {stairs_cnt} 部，按面积 {stats.get('floor_area_m2', 0)}㎡ 要求 ≥ {req_stairs} 部）")

    # 4. Stairwell 4-sided enclosure & exterior window
    stair_enclosed = bool(stats.get("stair_enclosed", False))
    checks["stair_4sided_enclosed"] = stair_enclosed
    if not stair_enclosed:
        score -= 20.0
        issues.append("楼梯间未形成四面封闭围护（不符合 GB 50016 §6.4.2 / GB 55037 §7.1.8 封闭楼梯间要求）")

    win_area_per_fl = float(stats.get("stair_win_area_m2_per_floor", 0.0))
    win_cnt = int(stats.get("stair_windows_built", 0))
    exp_wins = int(stats.get("expected_stair_windows") or (max(1, total_floors) * max(1, stairs_cnt)))
    win_ok = (win_cnt >= exp_wins) and (win_area_per_fl >= 1.0 or (win_area_per_fl * min(5, max(1, total_floors))) >= 2.0)
    checks["stair_exterior_window_gb"] = win_ok
    if not win_ok:
        score -= 10.0
        issues.append(
            f"楼梯间外墙采光通风窗面积偏小或缺失（当前 {win_cnt}/{exp_wins} 扇，单扇 {win_area_per_fl:.2f}㎡，建议≥1.0㎡）"
        )

    # 5. Elevator count & stops
    req_elevs = int(stats.get("req_elevators", 1 if (total_floors >= 7 or total_height > 21.0) else 0))
    elev_cnt = int(stats.get("elevators_count", 1 if stats.get("elevator_stops", 0) > 0 else 0))
    elev_stops = int(stats.get("elevator_stops", 0))
    elev_ok = (elev_cnt >= req_elevs) and (req_elevs == 0 or elev_stops >= total_floors)
    checks["elevator_code_ok"] = elev_ok
    if not elev_ok:
        score -= 15.0
        issues.append(f"电梯数量或停站不足（当前 {elev_cnt} 部 / 停站 {elev_stops}/{total_floors}，按面积与高度要求 ≥ {req_elevs} 部）")

    # 6. Corridor width & room doorway width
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

    # 7. Stair flights continuity across all stairwells
    exp_flights = int(stats["expected_stair_flights"]) if "expected_stair_flights" in stats else max(0, (total_floors - 1) * 2 * max(1, stairs_cnt))
    got_flights = int(stats.get("stair_flights_built", 0))
    flights_ok = got_flights >= exp_flights
    checks["stair_continuity_ok"] = flights_ok
    if not flights_ok:
        score -= 15.0
        issues.append(f"楼梯梯段未贯通全部楼层（当前 {got_flights}/{exp_flights} 跑）")

    # 8. No empty rooms when furniture placement is enabled
    empty_rooms = int(stats.get("empty_rooms", 0))
    checks["no_empty_rooms"] = (empty_rooms == 0)
    if empty_rooms > 0:
        score -= min(15.0, empty_rooms * 3.0)
        issues.append(f"存在 {empty_rooms} 间未布置物品的空房间")

    final_score = max(0.0, round(score, 1))
    return {
        "interior_score": final_score,
        "passed": len(issues) == 0,
        "checks": checks,
        "issues": issues,
        "floor_area_m2": stats.get("floor_area_m2", 0.0),
        "stairs_count": stairs_cnt,
        "req_stairs": req_stairs,
        "elevators_count": elev_cnt,
        "req_elevators": req_elevs,
        "main_entrance_blocked": ent_blocked,
        "wall_window_conflicts": conflicts,
        "walls_snapped_to_piers": snapped_walls,
        "core_position": stats.get("core_position", "west_end"),
        "elevator_position": stats.get("elevator_position", "beside_stair"),
        "corridor_style": stats.get("corridor_style", "double_loaded"),
    }
