from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archproto.assets.materials import recompute_world_box_uv
from archproto.geometry.furniture import choose_room_type, make_furniture_materials, populate_room_furniture


def _obb_frame(poly: Polygon) -> Tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    p = orient(poly, sign=1.0)
    mrr = p.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)[:-1]
    e0 = np.array(mc[1], dtype=float) - np.array(mc[0], dtype=float)
    e1 = np.array(mc[2], dtype=float) - np.array(mc[1], dtype=float)
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if l0 >= l1:
        u_dir, v_dir, L_u, W_v = e0 / max(l0, 1e-9), e1 / max(l1, 1e-9), l0, l1
    else:
        u_dir, v_dir, L_u, W_v = e1 / max(l1, 1e-9), -e0 / max(l0, 1e-9), l1, l0
    if u_dir[0] * v_dir[1] - u_dir[1] * v_dir[0] < 0:
        v_dir = -v_dir
    yaw = math.atan2(u_dir[1], u_dir[0])
    c = mrr.centroid
    return u_dir, v_dir, yaw, L_u, W_v, np.array([float(c.x), float(c.y)], dtype=float)


def _rect_poly_local(
    u0: float, u1: float, v0: float, v1: float,
    origin: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray,
) -> Polygon:
    pts = [
        origin + u_dir * u0 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v1,
        origin + u_dir * u0 + v_dir * v1,
    ]
    return orient(Polygon([(float(p[0]), float(p[1])) for p in pts]), sign=1.0)


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 0.0) -> bool:
    au0, au1, av0, av1 = a
    bu0, bu1, bv0, bv1 = b
    return not (au1 + pad <= bu0 or au0 - pad >= bu1 or av1 + pad <= bv0 or av0 - pad >= bv1)


def _find_box_inside_poly(
    pref_u0: float,
    pref_v0: float,
    bw: float,
    bd: float,
    safe_poly: Polygon,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    hu: float,
    hv: float,
    avoid_boxes: Sequence[Tuple[float, float, float, float]] = (),
    pad: float = 0.12,
) -> Optional[Tuple[float, float, float, float]]:
    """Return (u0, u1, v0, v1) strictly inside safe_poly and clear of avoid_boxes,
    preferring (pref_u0, pref_v0) if valid.
    """
    def _ok(u0: float, v0: float) -> bool:
        box = (u0, u0 + bw, v0, v0 + bd)
        if any(_rects_overlap(box, ab, pad=pad) for ab in avoid_boxes):
            return False
        poly = _rect_poly_local(u0, u0 + bw, v0, v0 + bd, origin, u_dir, v_dir)
        return safe_poly.contains(poly)

    if _ok(pref_u0, pref_v0):
        return (pref_u0, pref_u0 + bw, pref_v0, pref_v0 + bd)

    u_lo, u_hi = -hu + 0.15, hu - 0.15 - bw
    v_lo, v_hi = -hv + 0.15, hv - 0.15 - bd
    if u_lo > u_hi or v_lo > v_hi:
        return None
    us = np.linspace(u_lo, u_hi, max(5, int((u_hi - u_lo) / 0.8) + 1))
    vs = np.linspace(v_lo, v_hi, max(5, int((v_hi - v_lo) / 0.8) + 1))
    cands = sorted(
        ((float(u), float(v)) for u in us for v in vs),
        key=lambda p: math.hypot(p[0] - pref_u0, p[1] - pref_v0),
    )
    for u0, v0 in cands:
        if _ok(u0, v0):
            return (round(u0, 3), round(u0 + bw, 3), round(v0, 3), round(v0 + bd, 3))
    return None


def _extract_exterior_u_piers(
    tiers_meta: Sequence[Dict[str, Any]],
    origin: np.ndarray,
    u_dir: np.ndarray,
) -> List[float]:
    """Collect exterior facade solid_piers / bay_seams projected onto local U axis across tiers."""
    ref_tier = tiers_meta[-1]
    piers: List[float] = []
    for e in ref_tier.get("edges", []):
        if abs(float(np.dot(e["edir"], u_dir))) < 0.85:
            continue
        p0, edir = e["p0"], e["edir"]
        for s in list(e.get("solid_piers", [])) + list(e.get("bay_seams", [])):
            wp = p0 + edir * float(s)
            piers.append(round(float(np.dot(wp - origin, u_dir)), 3))
    piers.sort()
    dedup: List[float] = []
    for u in piers:
        if not dedup or abs(u - dedup[-1]) >= 0.25:
            dedup.append(u)
    return dedup


def _snap_u_to_pier(
    val_u: float,
    pier_us: Sequence[float],
    lo_ok: float,
    hi_ok: float,
    tol: float = 1.65,
) -> Tuple[float, bool, bool]:
    """Snap a single U coordinate to nearest exterior pier/seam.
    Returns (chosen_u, was_snapped, has_conflict).
    """
    val = max(lo_ok, min(hi_ok, val_u))
    if not pier_us:
        return round(val, 3), False, False
    cands = [p for p in pier_us if lo_ok <= p <= hi_ok and abs(p - val) <= tol]
    if cands:
        best = min(cands, key=lambda p: abs(p - val))
        return round(best, 3), True, False
    nearest = min(abs(p - val) for p in pier_us)
    return round(val, 3), False, (nearest > 0.45)


def _compute_room_splits_snapped(
    u0: float,
    u1: float,
    target_rw: float,
    pier_us: Sequence[float],
    snap_to_piers: bool = True,
    min_rw: float = 2.4,
) -> Tuple[List[float], int, int]:
    span = u1 - u0
    if span < min_rw * 1.8:
        return [], 0, 0
    n_rooms = max(1, min(6, int(round(span / max(2.6, target_rw)))))
    if n_rooms <= 1:
        return [], 0, 0

    ideals = [u0 + span * (k / n_rooms) for k in range(1, n_rooms)]
    splits: List[float] = []
    snapped_cnt, conflict_cnt = 0, 0
    for id_u in ideals:
        lo_ok = (splits[-1] if splits else u0) + min_rw
        hi_ok = u1 - min_rw
        if lo_ok > hi_ok:
            continue
        if snap_to_piers:
            chosen, was_snapped, is_conflict = _snap_u_to_pier(id_u, pier_us, lo_ok, hi_ok, tol=1.75)
            snapped_cnt += int(was_snapped)
            conflict_cnt += int(is_conflict)
        else:
            chosen = round(max(lo_ok, min(hi_ok, id_u)), 3)
        splits.append(chosen)
    return splits, snapped_cnt, conflict_cnt


def _extract_main_entrance_clear_box(
    tiers_meta: Sequence[Dict[str, Any]],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    hv: float,
) -> Tuple[float, float, float, float]:
    """Return local (u0, u1, v0, v1) mandatory lobby clearance box behind main entrance door."""
    t0 = tiers_meta[0]
    main_edge = next((e for e in t0.get("edges", []) if e.get("is_main")), None)
    if main_edge is None:
        return (-2.3, 2.3, -hv, -hv + 3.4)
    mid_w = main_edge["p0"] + main_edge["edir"] * (main_edge["elen"] * 0.5)
    in_n = -main_edge["out_n"]
    # Project door center & inward direction into local (u, v)
    cu = float(np.dot(mid_w - origin, u_dir))
    cv = float(np.dot(mid_w - origin, v_dir))
    in_u = float(np.dot(in_n, u_dir))
    in_v = float(np.dot(in_n, v_dir))
    clear_w = 4.6
    clear_d = 3.4
    if abs(in_v) >= abs(in_u):
        va, vb = cv, cv + math.copysign(clear_d, in_v)
        return (cu - clear_w * 0.5, cu + clear_w * 0.5, min(va, vb), max(va, vb))
    ua, ub = cu, cu + math.copysign(clear_d, in_u)
    return (min(ua, ub), max(ua, ub), cv - clear_w * 0.5, cv + clear_w * 0.5)


def compute_area_based_core_counts(
    floor_area_m2: float,
    total_floors: int,
    total_height: float,
    L_u: float,
    building_type: str = "public",
    include_elevator: bool = True,
) -> Tuple[int, int]:
    """Size stairwell and elevator counts according to floor area & GB 50016 / GB 50352 guidance.
    - Stairwells: >= 2 for floor area >= 200 m² (or public/high-rise >= 15m with length >= 12m).
    - Elevators: 0 if disabled; >= 1 for >= 4F or >12m; 2 for >= 220 m² & >= 7F (or >21m);
                 3 for >= 320 m² & >= 40m (public/office).
    """
    if (floor_area_m2 >= 200.0 or total_height > 21.0 or total_floors >= 7) and L_u >= 12.0:
        req_stairs = 2
    else:
        req_stairs = 1

    if not include_elevator:
        return req_stairs, 0

    if total_floors >= 7 or total_height > 21.0:
        if building_type == "public" and floor_area_m2 >= 320.0 and total_height >= 40.0:
            req_elevs = 3
        elif floor_area_m2 >= 220.0:
            req_elevs = 2
        else:
            req_elevs = 1
    elif total_floors >= 4 or total_height > 12.0:
        req_elevs = 1
    else:
        req_elevs = 1 if floor_area_m2 >= 90.0 else 0

    return req_stairs, req_elevs


def build_building_interior(
    master_scene: trimesh.Scene,
    building_id: str,
    tiers_meta: Sequence[Dict[str, Any]],
    mat_bundle: Optional[Dict[str, Any]] = None,
    include_elevator: bool = True,
    slab_thickness: float = 0.22,
    wall_thickness: float = 0.14,
    glass_alpha: float = 0.17,
    interior_plan: Optional[Any] = None,
    building_type: str = "public",
    place_furniture: bool = False,
    zoned_volumes: Optional[Sequence[Dict[str, Any]]] = None,
    skip_slabs: bool = False,
    skip_top_ceiling: bool = False,
    allow_cores: bool = True,
    _out_holes: Optional[List[Tuple[Polygon, float]]] = None,
) -> Dict[str, Any]:
    """Build code-compliant architectural interior layouts:
    - Floor-area-based sizing of staircases (1 or 2 opposite-end) & elevator bank (0..3 cabs)
    - Mandatory main entrance lobby clearance (NO stairwell/elevator ever blocks the front door!)
    - 4-sided enclosed stairwells per GB 50016 §6.4.2 / GB 55037 §7.1.8 (with exterior window)
    - Partition walls snapped to exterior facade piers/seams (avoiding hitting window centers)
    - Full zoned-height compatibility when zoned_volumes is provided (unified floor slabs + per-volume rooms/cores)
    """
    if zoned_volumes and len(zoned_volumes) >= 2:
        return _build_zoned_building_interior(
            master_scene, building_id, tiers_meta, zoned_volumes,
            mat_bundle=mat_bundle, include_elevator=include_elevator,
            slab_thickness=slab_thickness, wall_thickness=wall_thickness,
            glass_alpha=glass_alpha, interior_plan=interior_plan,
            building_type=building_type, place_furniture=place_furniture,
        )
    core_pos = str(getattr(interior_plan, "core_position", "west_end") or "west_end")
    corr_style = str(getattr(interior_plan, "corridor_style", "auto") or "auto")
    elev_pos = str(getattr(interior_plan, "elevator_position", "beside_stair") or "beside_stair")
    target_rw = float(getattr(interior_plan, "target_room_width_m", 3.8) or 3.8)
    want_stair_win = bool(getattr(interior_plan, "stair_window_on_exterior", True))
    snap_piers = bool(getattr(interior_plan, "auto_snap_walls_to_piers", True))

    if not include_elevator:
        elev_pos = "none"

    stats: Dict[str, Any] = {
        "floors_built": 0,
        "slabs_built": 0,
        "stair_flights_built": 0,
        "stair_windows_built": 0,
        "stair_win_area_m2_per_floor": 0.0,
        "stair_enclosed": True,
        "floor_area_m2": 0.0,
        "req_stairs": 1,
        "stairs_count": 0,
        "req_elevators": 0,
        "elevators_count": 0,
        "elevator_stops": 0,
        "main_entrance_blocked": False,
        "rooms_built": 0,
        "door_frames_built": 0,
        "walls_snapped_to_piers": 0,
        "wall_window_conflicts": 0,
        "core_position": core_pos,
        "elevator_position": elev_pos,
        "corridor_style": corr_style,
        "corridor_width_m": 0.0,
        "room_door_width_m": 1.0,
        "double_loaded": False,
        "furniture_items": 0,
        "empty_rooms": 0,
        "ac_units_interior": 0,
        "room_types": {},
    }
    if not tiers_meta:
        return stats

    furn_mats = make_furniture_materials() if place_furniture else {}

    # Interior neutral PBR materials
    m_slab = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.84, 0.82, 0.78, 1.0], metallicFactor=0.0, roughnessFactor=0.82)
    m_part = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.93, 0.91, 0.87, 1.0], metallicFactor=0.0, roughnessFactor=0.88)
    m_shaft = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.66, 0.68, 0.72, 1.0], metallicFactor=0.05, roughnessFactor=0.80)
    m_frame = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.30, 0.22, 0.16, 1.0], metallicFactor=0.08, roughnessFactor=0.52)
    m_elev_frame = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.24, 0.26, 0.30, 1.0], metallicFactor=0.55, roughnessFactor=0.36)
    m_elev_door = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.68, 0.72, 0.76, 1.0], metallicFactor=0.65, roughnessFactor=0.28)
    m_stair = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.58, 0.60, 0.64, 1.0], metallicFactor=0.10, roughnessFactor=0.68)
    m_rail = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.20, 0.22, 0.26, 1.0], metallicFactor=0.60, roughnessFactor=0.32)
    ga = max(0.05, min(1.0, float(glass_alpha)))
    m_st_glass = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.60, 0.80, 0.94, ga], metallicFactor=0.10, roughnessFactor=0.06,
        alphaMode="BLEND", doubleSided=True,
    )

    cnt = [0]
    active_safe_poly: List[Optional[Polygon]] = [None]

    def add_mesh(m: trimesh.Trimesh, mat: trimesh.visual.material.Material, tag: str = "int") -> None:
        uvs = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=2.0)
        m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
        cnt[0] += 1
        k = f"{building_id}_{tag}_{cnt[0]}"
        master_scene.geometry[k] = m
        master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

    def add_local_box(
        ext: Sequence[float], local_center: Sequence[float], origin: np.ndarray, yaw: float, z0: float,
        mat: trimesh.visual.material.Material, tag: str = "int", rot_y_deg: float = 0.0,
    ) -> None:
        sp = active_safe_poly[0]
        bm = trimesh.creation.box(extents=[float(x) for x in ext])
        if abs(rot_y_deg) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y_deg), [0, 1, 0]))
        bm.apply_translation([float(c) for c in local_center])
        if abs(yaw) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
        bm.apply_translation([float(origin[0]), float(origin[1]), float(z0)])
        if sp is not None:
            pts2 = bm.vertices[:, :2]
            # Fast bounding check: every corner vertex must stay inside the safe interior polygon
            from shapely.geometry import MultiPoint
            if not sp.contains(MultiPoint(pts2).convex_hull):
                return
        add_mesh(bm, mat, tag=tag)

    def add_wall_with_door_u(
        u0: float, u1: float, v_center: float, z0: float, clear_h: float,
        door_u: float, door_w: float, door_h: float,
        origin: np.ndarray, yaw: float, wall_mat: Any, frame_mat: Any,
        wt: float = wall_thickness, tag_prefix: str = "int_room",
    ) -> None:
        span = u1 - u0
        if span <= 0.2:
            return
        dh = min(door_h, max(1.6, clear_h - 0.18))
        dw = min(door_w, max(0.75, span - 0.30))
        du_min = max(u0 + 0.12, min(u1 - 0.12 - dw, door_u - dw * 0.5))
        du_max = du_min + dw
        if du_min - u0 > 0.08:
            add_local_box([du_min - u0, wt, clear_h], [0.5 * (u0 + du_min), v_center, clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if u1 - du_max > 0.08:
            add_local_box([u1 - du_max, wt, clear_h], [0.5 * (du_max + u1), v_center, clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if clear_h - dh > 0.08:
            add_local_box([dw, wt, clear_h - dh], [0.5 * (du_min + du_max), v_center, dh + 0.5 * (clear_h - dh)], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        jf_t, jf_d = 0.08, wt + 0.06
        add_local_box([jf_t, jf_d, dh], [du_min + jf_t * 0.5, v_center, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_t, jf_d, dh], [du_max - jf_t * 0.5, v_center, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([dw, jf_d, jf_t], [0.5 * (du_min + du_max), v_center, dh - jf_t * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        stats["door_frames_built"] += 1

    def add_wall_with_door_v(
        v0: float, v1: float, u_center: float, z0: float, clear_h: float,
        door_v: float, door_w: float, door_h: float,
        origin: np.ndarray, yaw: float, wall_mat: Any, frame_mat: Any,
        wt: float = wall_thickness, tag_prefix: str = "int_core",
    ) -> None:
        span = v1 - v0
        if span <= 0.2:
            return
        dh = min(door_h, max(1.6, clear_h - 0.18))
        dw = min(door_w, max(0.75, span - 0.30))
        dv_min = max(v0 + 0.12, min(v1 - 0.12 - dw, door_v - dw * 0.5))
        dv_max = dv_min + dw
        if dv_min - v0 > 0.08:
            add_local_box([wt, dv_min - v0, clear_h], [u_center, 0.5 * (v0 + dv_min), clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if v1 - dv_max > 0.08:
            add_local_box([wt, v1 - dv_max, clear_h], [u_center, 0.5 * (dv_max + v1), clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if clear_h - dh > 0.08:
            add_local_box([wt, dw, clear_h - dh], [u_center, 0.5 * (dv_min + dv_max), dh + 0.5 * (clear_h - dh)], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        jf_t, jf_d = 0.08, wt + 0.06
        add_local_box([jf_d, jf_t, dh], [u_center, dv_min + jf_t * 0.5, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_d, jf_t, dh], [u_center, dv_max - jf_t * 0.5, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_d, dw, jf_t], [u_center, 0.5 * (dv_min + dv_max), dh - jf_t * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        stats["door_frames_built"] += 1

    # Reference interior frame from top tier (smallest core_poly)
    ref_core = tiers_meta[-1].get("core_poly", tiers_meta[-1]["poly"])
    inner_ref = ref_core.buffer(-0.30, join_style=2)
    if inner_ref.is_empty:
        inner_ref = ref_core
    if inner_ref.geom_type == "MultiPolygon":
        inner_ref = max(inner_ref.geoms, key=lambda g: g.area)
    u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(inner_ref)
    hu, hv = L_u * 0.5, W_v * 0.5
    total_floors_count = sum(tm["n_floors"] for tm in tiers_meta)
    total_height = float(tiers_meta[-1]["z1"])
    floor_area = round(float(inner_ref.area), 1)

    pier_us = _extract_exterior_u_piers(tiers_meta, origin, u_dir)
    ent_clear = _extract_main_entrance_clear_box(tiers_meta, origin, u_dir, v_dir, hv)

    # Size stairwells & elevators from floor area + height (GB 50016 / GB 50352)
    if allow_cores:
        req_stairs, req_elevs = compute_area_based_core_counts(
            floor_area, total_floors_count, total_height, L_u,
            building_type=building_type, include_elevator=(elev_pos != "none"),
        )
    else:
        req_stairs, req_elevs = 0, 0
    stats["floor_area_m2"] = floor_area
    stats["req_stairs"] = req_stairs
    stats["req_elevators"] = req_elevs

    # Build stairwell box list: list of (st_u0, st_u1, st_v0, st_v1)
    stair_len = min(4.0, max(3.0, L_u * 0.22))
    stair_w = min(2.6, max(2.1, W_v * 0.28))
    stair_boxes: List[Tuple[float, float, float, float]] = []
    # Build elevator shaft box list: list of (el_u0, el_u1, el_v0, el_v1, door_side)
    elev_boxes: List[Tuple[float, float, float, float, str]] = []
    el_shaft_w = 1.95
    el_shaft_d = 1.95

    st_v1 = hv - 0.15
    st_v0 = st_v1 - stair_w

    if not allow_cores:
        # Attached lower wing of a zoned-height building: dedicate full floorplate to corridor & rooms
        north_wings = [(-hu + 0.28, hu - 0.28)]
        south_wings = []
        if _rects_overlap((-hu + 0.28, hu - 0.28, -hv + 0.15, 0.0), ent_clear, pad=0.0):
            eu_l, eu_r = ent_clear[0], ent_clear[1]
            if (eu_l - 0.25) - (-hu + 0.28) >= 2.4:
                south_wings.append((-hu + 0.28, eu_l - 0.25))
            if (hu - 0.28) - (eu_r + 0.25) >= 2.4:
                south_wings.append((eu_r + 0.25, hu - 0.28))
        else:
            south_wings = [(-hu + 0.28, hu - 0.28)]
    elif req_stairs >= 2:
        # Opposite-end dual evacuation stairwells along North exterior wall (never block South main entrance!)
        s1_u0 = -hu + 0.15
        s1_u1 = s1_u0 + stair_len
        s2_u1 = hu - 0.15
        s2_u0 = s2_u1 - stair_len
        stair_boxes.append((s1_u0, s1_u1, st_v0, st_v1))
        stair_boxes.append((s2_u0, s2_u1, st_v0, st_v1))
        stats["core_position"] = "dual_ends"
        # Place elevator bank cleanly along North exterior wall in the middle (facing South corridor / lobby!)
        if req_elevs > 0:
            bank_total_u = req_elevs * el_shaft_w
            mid_avail_u0 = s1_u1 + 0.55
            mid_avail_u1 = s2_u0 - 0.55
            if mid_avail_u1 - mid_avail_u0 < bank_total_u:
                # Compact bank beside West stair
                bank_total_u = max(1.6, min(bank_total_u, mid_avail_u1 - mid_avail_u0))
                el_u_step = bank_total_u / req_elevs
            else:
                el_u_step = el_shaft_w
            bank_u0 = -0.5 * bank_total_u
            el_v1 = hv - 0.15
            el_v0 = el_v1 - el_shaft_d
            for k in range(req_elevs):
                eu0 = bank_u0 + k * el_u_step
                eu1 = eu0 + el_u_step
                elev_boxes.append((eu0, eu1, el_v0, el_v1, "-V"))
        # Room wings: north side splits around central elevator bank; south side runs freely between outer margins
        north_wings: List[Tuple[float, float]] = []
        if elev_boxes:
            b_u0 = elev_boxes[0][0]
            b_u1 = elev_boxes[-1][1]
            if b_u0 - (s1_u1 + 0.35) >= 2.2:
                north_wings.append((s1_u1 + 0.35, b_u0 - 0.25))
            if (s2_u0 - 0.35) - b_u1 >= 2.2:
                north_wings.append((b_u1 + 0.25, s2_u0 - 0.35))
        else:
            if s2_u0 - s1_u1 >= 2.8:
                north_wings.append((s1_u1 + 0.35, s2_u0 - 0.35))
        # South facade rooms keep clear of main entrance foyer in center!
        south_wings: List[Tuple[float, float]] = []
        eu_l, eu_r = ent_clear[0], ent_clear[1]
        if (eu_l - 0.25) - (-hu + 0.28) >= 2.6:
            south_wings.append((-hu + 0.28, eu_l - 0.25))
        if (hu - 0.28) - (eu_r + 0.25) >= 2.6:
            south_wings.append((eu_r + 0.25, hu - 0.28))
    else:
        # Single stairwell layout (respects core_position, NEVER blocks main entrance!)
        if core_pos == "east_end":
            su1, su0 = hu - 0.15, hu - 0.15 - stair_len
            stair_boxes.append((su0, su1, st_v0, st_v1))
            if req_elevs > 0:
                for k in range(req_elevs):
                    ev1 = st_v0 - 0.35 - k * el_shaft_d
                    ev0 = ev1 - el_shaft_d
                    eu1 = hu - 0.15
                    eu0 = eu1 - el_shaft_w
                    cand = (eu0, eu1, ev0, ev1)
                    if not _rects_overlap(cand, ent_clear, pad=0.15) and ev0 >= -hv + 0.15:
                        elev_boxes.append((eu0, eu1, ev0, ev1, "-U"))
            north_wings = [(-hu + 0.28, su0 - 0.35)]
            south_wings = [(-hu + 0.28, min(ent_clear[0] - 0.25, su0 - 0.35))]
        elif core_pos == "north_center" and L_u >= 11.0:
            bank_u = req_elevs * el_shaft_w
            total_cw = stair_len + (bank_u + 0.25 if req_elevs > 0 else 0.0)
            su0 = -total_cw * 0.5
            su1 = su0 + stair_len
            stair_boxes.append((su0, su1, st_v0, st_v1))
            if req_elevs > 0:
                for k in range(req_elevs):
                    eu0 = su1 + 0.25 + k * el_shaft_w
                    eu1 = eu0 + el_shaft_w
                    elev_boxes.append((eu0, eu1, hv - 0.15 - el_shaft_d, hv - 0.15, "-V"))
            north_wings = [(-hu + 0.28, su0 - 0.30), ((elev_boxes[-1][1] if elev_boxes else su1) + 0.30, hu - 0.28)]
            south_wings = []
        else:
            # Default: west_end
            su0, su1 = -hu + 0.15, -hu + 0.15 + stair_len
            stair_boxes.append((su0, su1, st_v0, st_v1))
            if req_elevs > 0:
                for k in range(req_elevs):
                    ev1 = st_v0 - 0.35 - k * el_shaft_d
                    ev0 = ev1 - el_shaft_d
                    eu0 = -hu + 0.15
                    eu1 = eu0 + el_shaft_w
                    cand = (eu0, eu1, ev0, ev1)
                    if not _rects_overlap(cand, ent_clear, pad=0.15) and ev0 >= -hv + 0.15:
                        elev_boxes.append((eu0, eu1, ev0, ev1, "+U"))
            north_wings = [(su1 + 0.35, hu - 0.28)]
            south_wings = [(max(su1 + 0.35, ent_clear[1] + 0.25), hu - 0.28)]

    # Relocate any stairwell or elevator box that falls outside non-rectangular footprints (L-shape, trapezoid, octagon)
    inner_safe = inner_ref.buffer(-0.18, join_style=2)
    if inner_safe.is_empty:
        inner_safe = inner_ref
    if inner_safe.geom_type == "MultiPolygon":
        inner_safe = max(inner_safe.geoms, key=lambda g: g.area)

    valid_stair_boxes: List[Tuple[float, float, float, float]] = []
    for sb in stair_boxes:
        fitted = _find_box_inside_poly(
            sb[0], sb[2], sb[1] - sb[0], sb[3] - sb[2],
            inner_safe, origin, u_dir, v_dir, hu, hv,
            avoid_boxes=[ent_clear] + valid_stair_boxes, pad=0.15,
        )
        if fitted is not None:
            valid_stair_boxes.append(fitted)
    stair_boxes = valid_stair_boxes

    valid_elev_boxes: List[Tuple[float, float, float, float, str]] = []
    avoid_for_elev = [ent_clear] + list(stair_boxes)
    for eb in elev_boxes:
        fitted = _find_box_inside_poly(
            eb[0], eb[2], eb[1] - eb[0], eb[3] - eb[2],
            inner_safe, origin, u_dir, v_dir, hu, hv,
            avoid_boxes=avoid_for_elev + [x[:4] for x in valid_elev_boxes], pad=0.05,
        )
        if fitted is not None:
            valid_elev_boxes.append((fitted[0], fitted[1], fitted[2], fitted[3], eb[4]))
    elev_boxes = valid_elev_boxes

    # Verify main entrance clearance strictly
    for sb in stair_boxes:
        if _rects_overlap(sb, ent_clear, pad=0.0):
            stats["main_entrance_blocked"] = True
    for eb in elev_boxes:
        if _rects_overlap(eb[:4], ent_clear, pad=0.0):
            stats["main_entrance_blocked"] = True

    stats["stairs_count"] = len(stair_boxes)
    stats["elevators_count"] = len(elev_boxes)

    # Corridor style & bounds
    if corr_style == "double_loaded":
        double_loaded = W_v >= 7.2
    elif corr_style in ("single_loaded_south", "single_loaded_north"):
        double_loaded = False
    else:
        double_loaded = W_v >= 7.6
        corr_style = "double_loaded" if double_loaded else "single_loaded_south"

    corr_w = min(2.1, max(1.55, W_v * 0.20))
    if double_loaded:
        corr_v0, corr_v1 = -corr_w * 0.5, corr_w * 0.5
    elif corr_style == "single_loaded_north":
        corr_v0, corr_v1 = hv - 0.15 - corr_w, hv - 0.15
    else:
        corr_v0, corr_v1 = -hv + 0.15, -hv + 0.15 + corr_w

    stats["corridor_style"] = corr_style
    stats["corridor_width_m"] = round(corr_w, 2)
    stats["double_loaded"] = double_loaded

    # Snap wing boundaries AND internal room dividers to exterior solid piers/seams!
    def _build_snapped_wings(raw_wings: Sequence[Tuple[float, float]]) -> List[Tuple[float, float, List[float]]]:
        out: List[Tuple[float, float, List[float]]] = []
        for wu0, wu1 in raw_wings:
            if wu1 - wu0 < 2.6:
                continue
            sp, sc, cc = _compute_room_splits_snapped(wu0, wu1, target_rw, pier_us, snap_to_piers=snap_piers)
            out.append((wu0, wu1, sp))
            stats["walls_snapped_to_piers"] += sc
            stats["wall_window_conflicts"] += cc
        return out

    north_snapped = _build_snapped_wings(north_wings)
    south_snapped = _build_snapped_wings(south_wings) if double_loaded else []
    # On upper floors (no ground-floor entrance door!), use the FULL south facade efficiently!
    south_snapped_upper = _build_snapped_wings([(-hu + 0.28, hu - 0.28)]) if double_loaded else []

    # Build hole polygons for upper-floor slab cutouts
    stair_holes = [_rect_poly_local(b[0], b[1], b[2], b[3], origin, u_dir, v_dir) for b in stair_boxes]
    elev_holes = [_rect_poly_local(b[0], b[1], b[2], b[3], origin, u_dir, v_dir) for b in elev_boxes]
    if _out_holes is not None:
        for hpoly in stair_holes + elev_holes:
            _out_holes.append((hpoly, total_height))

    global_f = 0
    for tm in tiers_meta:
        cp_raw = tm.get("core_poly", tm["poly"])
        t_inner = cp_raw.buffer(-0.22, join_style=2)
        if t_inner.is_empty:
            t_inner = cp_raw
        if t_inner.geom_type == "MultiPolygon":
            t_inner = max(t_inner.geoms, key=lambda g: g.area)
        fh = tm["actual_fh"]

        t_safe = t_inner.buffer(-0.10, join_style=2)
        if t_safe.is_empty:
            t_safe = t_inner
        if t_safe.geom_type == "MultiPolygon":
            t_safe = max(t_safe.geoms, key=lambda g: g.area)
        active_safe_poly[0] = t_safe.buffer(0.08, join_style=2)

        for f in range(tm["n_floors"]):
            zf = tm["z0"] + f * fh
            z_floor_top = zf + slab_thickness * 0.5 if global_f > 0 else zf + 0.18
            z_wall0 = z_floor_top
            wall_h = max(1.9, (zf + fh - slab_thickness * 0.5) - z_wall0)

            # 1. Floor slab with real cutouts for ALL stairwells & ALL elevators
            if not skip_slabs:
                slab_poly = t_inner
                if global_f > 0:
                    for sh in stair_holes:
                        slab_poly = slab_poly.difference(sh)
                    for eh in elev_holes:
                        slab_poly = slab_poly.difference(eh)
                if slab_poly.geom_type == "MultiPolygon":
                    slab_poly = max(slab_poly.geoms, key=lambda g: g.area)
                slab_h = 0.18 if global_f == 0 else slab_thickness
                slab_m = trimesh.creation.extrude_polygon(orient(slab_poly, sign=1.0), height=slab_h)
                slab_m.apply_translation([0, 0, zf if global_f == 0 else zf - slab_thickness * 0.5])
                add_mesh(slab_m, m_slab, tag="int_slab")
                stats["slabs_built"] += 1

            # 2. All 4-sided enclosed stairwells (GB 50016 §6.4.2 / GB 55037 §7.1.8)
            for st_u0, st_u1, sv0, sv1 in stair_boxes:
                sl_len = st_u1 - st_u0
                sl_w = sv1 - sv0
                st_mid_u = 0.5 * (st_u0 + st_u1)
                st_mid_v = 0.5 * (sv0 + sv1)
                add_local_box([wall_thickness, sl_w, wall_h], [st_u0, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                add_local_box([wall_thickness, sl_w, wall_h], [st_u1, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

                if want_stair_win:
                    win_w = min(1.40, max(0.95, sl_len - 1.10))
                    win_sill = 0.95
                    win_h = min(1.50, max(1.05, wall_h - win_sill - 0.35))
                    wu0, wu1 = st_mid_u - win_w * 0.5, st_mid_u + win_w * 0.5
                    if wu0 - st_u0 > 0.08:
                        add_local_box([wu0 - st_u0, wall_thickness, wall_h], [0.5 * (st_u0 + wu0), sv1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    if st_u1 - wu1 > 0.08:
                        add_local_box([st_u1 - wu1, wall_thickness, wall_h], [0.5 * (wu1 + st_u1), sv1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    add_local_box([win_w, wall_thickness, win_sill], [st_mid_u, sv1, win_sill * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    if wall_h - (win_sill + win_h) > 0.08:
                        hh_w = wall_h - (win_sill + win_h)
                        add_local_box([win_w, wall_thickness, hh_w], [st_mid_u, sv1, win_sill + win_h + hh_w * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    wft = 0.07
                    add_local_box([win_w, wall_thickness + 0.05, wft], [st_mid_u, sv1, win_sill + wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([win_w, wall_thickness + 0.05, wft], [st_mid_u, sv1, win_sill + win_h - wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([wft, wall_thickness + 0.05, win_h], [wu0 + wft * 0.5, sv1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([wft, wall_thickness + 0.05, win_h], [wu1 - wft * 0.5, sv1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([win_w - 2 * wft, 0.04, win_h - 2 * wft], [st_mid_u, sv1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_st_glass, tag="int_stair_win_glass")
                    stats["stair_windows_built"] += 1
                    stats["stair_win_area_m2_per_floor"] = round(win_w * win_h, 2)
                else:
                    add_local_box([sl_len, wall_thickness, wall_h], [st_mid_u, sv1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

                add_wall_with_door_u(
                    st_u0, st_u1, sv0, z_wall0, wall_h,
                    door_u=st_mid_u, door_w=1.05, door_h=2.15,
                    origin=origin, yaw=yaw, wall_mat=m_shaft, frame_mat=m_frame, tag_prefix="int_stair",
                )

                if global_f < total_floors_count - 1:
                    half_rh = fh * 0.5
                    land_len = 0.95
                    run_len = max(1.6, sl_len - land_len - 0.30)
                    lane_w = max(0.75, (sl_w - 0.32) * 0.5)
                    v_go = sv0 + 0.14 + lane_w * 0.5
                    v_ret = sv1 - 0.14 - lane_w * 0.5
                    n_steps = max(7, int(math.ceil(half_rh / 0.18)))
                    step_dx = run_len / n_steps
                    u_run_start = st_u1 - 0.16
                    u_land_c = st_u0 + 0.16 + land_len * 0.5
                    add_local_box([land_len, sl_w - 0.20, 0.14], [u_land_c, st_mid_v, half_rh - 0.07], origin, yaw, z_wall0, m_stair, tag="int_stair_land")
                    for s in range(n_steps):
                        t = (s + 0.5) / n_steps
                        add_local_box([step_dx * 1.05, lane_w, 0.08], [u_run_start - run_len * t, v_go, half_rh * ((s + 1) / n_steps) - 0.06], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                        add_local_box([step_dx * 1.05, lane_w, 0.08], [(u_run_start - run_len) + run_len * t, v_ret, half_rh + half_rh * ((s + 1) / n_steps) - 0.06], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                    diag = math.hypot(run_len, half_rh)
                    ang = math.degrees(math.atan2(half_rh, run_len))
                    add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 0.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=ang)
                    add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 1.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=-ang)
                    stats["stair_flights_built"] += 2

            # 3. Elevator bank shafts + framed sliding doors
            if elev_boxes:
                for el_u0, el_u1, el_v0, el_v1, elev_door_side in elev_boxes:
                    el_mid_u, el_mid_v = 0.5 * (el_u0 + el_u1), 0.5 * (el_v0 + el_v1)
                    el_w_v, el_len_u = el_v1 - el_v0, el_u1 - el_u0
                    if elev_door_side == "-V":
                        ed_w, ed_h = min(1.15, el_len_u - 0.36), min(2.20, wall_h - 0.20)
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u0, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u1, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_u(el_u0, el_u1, el_v0, z_wall0, wall_h, el_mid_u, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([leaf_w, 0.06, ed_h - 0.10], [el_mid_u + sgn * (leaf_w * 0.5 + 0.015), el_v0 + 0.05, (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                    elif elev_door_side == "-U":
                        ed_w, ed_h = min(1.15, el_w_v - 0.36), min(2.20, wall_h - 0.20)
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u1, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_v(el_v0, el_v1, el_u0, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u0 + 0.05, el_mid_v + sgn * (leaf_w * 0.5 + 0.015), (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                    else:
                        ed_w, ed_h = min(1.15, el_w_v - 0.36), min(2.20, wall_h - 0.20)
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u0, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_v(el_v0, el_v1, el_u1, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u1 - 0.05, el_mid_v + sgn * (leaf_w * 0.5 + 0.015), (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")

                    if global_f == 0:
                        cab_h = min(2.35, wall_h - 0.15)
                        add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.12], [el_mid_u, el_mid_v, 0.06], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                        add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.10], [el_mid_u, el_mid_v, cab_h], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                stats["elevator_stops"] += 1

            # 4. Rooms flanking corridor (floor-wide room type cycling so no empty/homogeneous floors!)
            use_south = south_snapped if global_f == 0 else south_snapped_upper
            total_rooms_fl = sum(len(sp) + 1 for _, _, sp in north_snapped) + (
                sum(len(sp) + 1 for _, _, sp in use_south) if double_loaded else 0
            )
            fl_room_seq = [0]

            def _place_wing_rooms(wings_list: Sequence[Tuple[float, float, List[float]]], sv0: float, sv1: float, v_corr_wall: float, side_label: str) -> None:
                if (sv1 - sv0) < 1.6:
                    return
                for wu0, wu1, splits in wings_list:
                    bounds = [wu0] + list(splits) + [wu1]
                    n_rm = len(bounds) - 1
                    for r_idx in range(n_rm):
                        ru0, ru1 = bounds[r_idx], bounds[r_idx + 1]
                        # Ensure the room footprint fits strictly inside non-rectangular building polygons
                        use_ru0, use_ru1, use_sv0, use_sv1 = ru0, ru1, sv0, sv1
                        r_poly = _rect_poly_local(use_ru0, use_ru1, use_sv0, use_sv1, origin, u_dir, v_dir)
                        if not t_safe.contains(r_poly):
                            # Try shrinking depth inward from outer wall toward corridor
                            fitted_room = False
                            for frac in (0.85, 0.72, 0.58):
                                if abs(sv1 - v_corr_wall) > abs(sv0 - v_corr_wall):
                                    cand_v0, cand_v1 = sv0, sv0 + (sv1 - sv0) * frac
                                else:
                                    cand_v0, cand_v1 = sv1 - (sv1 - sv0) * frac, sv1
                                if (cand_v1 - cand_v0) < 1.8:
                                    break
                                if t_safe.contains(_rect_poly_local(use_ru0, use_ru1, cand_v0, cand_v1, origin, u_dir, v_dir)):
                                    use_sv0, use_sv1 = cand_v0, cand_v1
                                    fitted_room = True
                                    break
                            if not fitted_room:
                                continue
                        # Also skip any room overlapping a relocated stairwell or elevator shaft
                        r_box = (use_ru0, use_ru1, use_sv0, use_sv1)
                        if any(_rects_overlap(r_box, sb, pad=0.10) for sb in stair_boxes) or any(_rects_overlap(r_box, eb[:4], pad=0.10) for eb in elev_boxes):
                            continue
                        add_wall_with_door_u(
                            use_ru0, use_ru1, v_corr_wall, z_wall0, wall_h,
                            door_u=0.5 * (use_ru0 + use_ru1), door_w=1.0, door_h=2.15,
                            origin=origin, yaw=yaw, wall_mat=m_part, frame_mat=m_frame, tag_prefix="int_room",
                        )
                        if r_idx < n_rm - 1:
                            # Hold divider back from the outer window wall (no blocking glass panes)
                            ext_gap = 0.55
                            if abs(use_sv1 - v_corr_wall) > abs(use_sv0 - v_corr_wall):
                                dv0, dv1 = use_sv0, max(use_sv0 + 0.6, use_sv1 - ext_gap)
                            else:
                                dv0, dv1 = min(use_sv1 - 0.6, use_sv0 + ext_gap), use_sv1
                            add_local_box([wall_thickness, dv1 - dv0, wall_h], [use_ru1, 0.5 * (dv0 + dv1), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")
                        rtype = choose_room_type(building_type, fl_room_seq[0], side_label, total_rooms_fl)
                        fl_room_seq[0] += 1
                        stats["room_types"][rtype] = stats["room_types"].get(rtype, 0) + 1
                        if place_furniture:
                            fc = populate_room_furniture(
                                rtype, use_ru0, use_ru1, use_sv0, use_sv1, v_corr_wall, z_wall0, wall_h,
                                origin, yaw, add_local_box, furn_mats,
                            )
                            stats["furniture_items"] += fc["furniture_items"]
                            stats["ac_units_interior"] += fc["ac_units"]
                            if fc["furniture_items"] == 0:
                                stats["empty_rooms"] += 1
                        stats["rooms_built"] += 1
                    # Only place wing end dividers if they are INTERIOR (not redundant against outer side windows!)
                    ext_gap = 0.55
                    if abs(sv1 - v_corr_wall) > abs(sv0 - v_corr_wall):
                        dv0_e, dv1_e = sv0, max(sv0 + 0.6, sv1 - ext_gap)
                    else:
                        dv0_e, dv1_e = min(sv1 - 0.6, sv0 + ext_gap), sv1
                    if wu0 > -hu + 1.2:
                        add_local_box([wall_thickness, dv1_e - dv0_e, wall_h], [wu0, 0.5 * (dv0_e + dv1_e), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")
                    if wu1 < hu - 1.2:
                        add_local_box([wall_thickness, dv1_e - dv0_e, wall_h], [wu1, 0.5 * (dv0_e + dv1_e), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")

            if double_loaded:
                _place_wing_rooms(north_snapped, corr_v1, hv - 0.28, corr_v1, "north")
                _place_wing_rooms(use_south, -hv + 0.28, corr_v0, corr_v0, "south")
            elif corr_style == "single_loaded_north":
                _place_wing_rooms(north_snapped, -hv + 0.28, corr_v0, corr_v0, "south")
            else:
                _place_wing_rooms(north_snapped, corr_v1, hv - 0.28, corr_v1, "north")

            stats["floors_built"] += 1
            global_f += 1

    # Top ceiling/roof slab
    if not skip_top_ceiling:
        top_tm = tiers_meta[-1]
        top_cp = top_tm.get("core_poly", top_tm["poly"]).buffer(-0.20, join_style=2)
        if top_cp.is_empty:
            top_cp = top_tm["poly"]
        if top_cp.geom_type == "MultiPolygon":
            top_cp = max(top_cp.geoms, key=lambda g: g.area)
        ceil_m = trimesh.creation.extrude_polygon(orient(top_cp, sign=1.0), height=slab_thickness)
        ceil_m.apply_translation([0, 0, top_tm["z1"] - slab_thickness])
        add_mesh(ceil_m, m_slab, tag="int_ceiling")
        stats["slabs_built"] += 1

    return stats


def _build_zoned_building_interior(
    master_scene: trimesh.Scene,
    building_id: str,
    tiers_meta: Sequence[Dict[str, Any]],
    zoned_volumes: Sequence[Dict[str, Any]],
    mat_bundle: Optional[Dict[str, Any]] = None,
    include_elevator: bool = True,
    slab_thickness: float = 0.22,
    wall_thickness: float = 0.14,
    glass_alpha: float = 0.17,
    interior_plan: Optional[Any] = None,
    building_type: str = "public",
    place_furniture: bool = False,
) -> Dict[str, Any]:
    """分区域不同高度建筑专用室内装配：
    1. 对每个互不重叠的等高子体量分别布局核心筒/走廊/房间/家具（高塔与独立次塔配核心筒，低区退台翼满铺房间）；
    2. 按建筑实际水平切片统一浇筑连续无缝楼板，并精准抠除所有子体量的楼梯井与电梯井洞口；
    3. 跳过单栈顶板（由 assembler.py 的 add_roof_slab 为每个退台与顶层统一封顶）。
    """
    m_slab = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.84, 0.82, 0.78, 1.0], metallicFactor=0.0, roughnessFactor=0.82)
    all_holes: List[Tuple[Polygon, float]] = []

    agg: Dict[str, Any] = {
        "floors_built": 0,
        "slabs_built": 0,
        "stair_flights_built": 0,
        "stair_windows_built": 0,
        "stair_win_area_m2_per_floor": 0.0,
        "stair_enclosed": True,
        "floor_area_m2": round(float(tiers_meta[0]["poly"].area), 1) if tiers_meta else 0.0,
        "req_stairs": 0,
        "stairs_count": 0,
        "req_elevators": 0,
        "elevators_count": 0,
        "elevator_stops": 0,
        "main_entrance_blocked": False,
        "rooms_built": 0,
        "door_frames_built": 0,
        "walls_snapped_to_piers": 0,
        "wall_window_conflicts": 0,
        "core_position": "zoned_multi_volume",
        "elevator_position": str(getattr(interior_plan, "elevator_position", "beside_stair") or "beside_stair") if include_elevator else "none",
        "corridor_style": "auto",
        "corridor_width_m": 0.0,
        "room_door_width_m": 1.0,
        "double_loaded": False,
        "furniture_items": 0,
        "empty_rooms": 0,
        "ac_units_interior": 0,
        "room_types": {},
        "zoned_sub_volumes_built": 0,
        "zoned_sub_volume_rooms": {},
        "expected_stair_windows": 0,
        "expected_stair_flights": 0,
    }

    # 1. 逐子体量构建室内核心筒、走廊、隔间与家具（跳过各自独立楼板，统一由 Step 2 连续铺板）
    for vol in zoned_volumes:
        # 悬空连廊作为开敞玻璃空中通道，保留由 Step 2 统一浇筑的连续通透楼板，不切分为封闭隔间
        if vol.get("is_skybridge", False):
            agg["zoned_sub_volumes_built"] += 1
            agg["zoned_sub_volume_rooms"][vol["zone_id"]] = 0
            continue
        v_poly: Polygon = vol["poly"]
        v_base_z = float(vol.get("base_z_m", 0.0))
        v_h = float(vol["height_m"])
        # 收集所有与该子体量空间重叠的楼层标高，保证隔墙与整栋楼板严丝合缝
        floor_map: Dict[float, Tuple[float, Dict[str, Any]]] = {}
        for tm in tiers_meta:
            if tm["z0"] >= v_h - 0.5 or tm["z1"] <= v_base_z + 0.5:
                continue
            if tm["poly"].intersection(v_poly).area < 2.0:
                continue
            fh = float(tm["actual_fh"])
            for f_i in range(tm["n_floors"]):
                zf = round(tm["z0"] + f_i * fh, 3)
                if zf >= v_base_z - 0.25 and zf + 0.5 < v_h and zf not in floor_map:
                    floor_map[zf] = (fh, tm)

        if not floor_map:
            continue

        # 构造子体量专属的 sub_tiers_meta
        sub_tiers: List[Dict[str, Any]] = []
        for s_idx, (zf, (fh, parent_tm)) in enumerate(sorted(floor_map.items())):
            inter_core = v_poly.intersection(parent_tm.get("core_poly", parent_tm["poly"]))
            if inter_core.is_empty:
                inter_core = v_poly
            if inter_core.geom_type == "MultiPolygon":
                inter_core = max(inter_core.geoms, key=lambda g: g.area)
            # 筛选落在该子体量外边界上的父外墙边（用于隔墙对齐窗间柱 & 主入口识别）
            v_bnd = v_poly.boundary.buffer(0.35)
            rel_edges = [
                e for e in parent_tm.get("edges", [])
                if e.get("is_main") or v_bnd.contains(Polygon([e["p0"], e["p1"], e["p1"] + 0.01]).centroid)
            ]
            sub_tiers.append({
                "tier_idx": s_idx,
                "z0": zf,
                "z1": round(zf + fh, 3),
                "inset_m": 0.0,
                "poly": orient(v_poly, sign=1.0),
                "core_poly": orient(inter_core, sign=1.0),
                "n_floors": 1,
                "actual_fh": fh,
                "floor_zs": [zf, round(zf + fh, 3)],
                "edges": rel_edges or parent_tm.get("edges", []),
            })

        sub_stats = build_building_interior(
            master_scene,
            f"{building_id}_z{vol['vol_idx']}",
            sub_tiers,
            mat_bundle=mat_bundle,
            include_elevator=include_elevator and bool(vol["needs_core"]),
            slab_thickness=slab_thickness,
            wall_thickness=wall_thickness,
            glass_alpha=glass_alpha,
            interior_plan=interior_plan,
            building_type=building_type,
            place_furniture=place_furniture,
            zoned_volumes=None,
            skip_slabs=True,
            skip_top_ceiling=True,
            allow_cores=bool(vol["needs_core"]),
            _out_holes=all_holes,
        )

        agg["zoned_sub_volumes_built"] += 1
        agg["zoned_sub_volume_rooms"][vol["zone_id"]] = sub_stats["rooms_built"]
        sub_fl_n = int(sub_stats.get("floors_built", 0))
        sub_st_n = int(sub_stats.get("stairs_count", 0))
        if sub_st_n > 0:
            agg["expected_stair_windows"] += max(1, sub_fl_n) * sub_st_n
            agg["expected_stair_flights"] += max(0, sub_fl_n - 1) * 2 * sub_st_n
        for k in (
            "stair_flights_built", "stair_windows_built", "req_stairs", "stairs_count",
            "req_elevators", "elevators_count", "elevator_stops", "rooms_built",
            "door_frames_built", "walls_snapped_to_piers", "wall_window_conflicts",
            "furniture_items", "empty_rooms", "ac_units_interior",
        ):
            agg[k] += int(sub_stats.get(k, 0))
        if sub_stats.get("stair_win_area_m2_per_floor", 0.0) > agg["stair_win_area_m2_per_floor"]:
            agg["stair_win_area_m2_per_floor"] = sub_stats["stair_win_area_m2_per_floor"]
        if sub_stats.get("corridor_width_m", 0.0) > agg["corridor_width_m"]:
            agg["corridor_width_m"] = sub_stats["corridor_width_m"]
        if sub_stats.get("double_loaded"):
            agg["double_loaded"] = True
        if sub_stats.get("main_entrance_blocked"):
            agg["main_entrance_blocked"] = True
        for rt, rc in sub_stats.get("room_types", {}).items():
            agg["room_types"][rt] = agg["room_types"].get(rt, 0) + rc

    # 2. 按整栋水平切片统一浇筑无缝楼板（自动抠除所有核心筒洞口）
    slab_cnt = 0
    unique_floor_zs = set()
    for tm in tiers_meta:
        cp_raw = tm.get("core_poly", tm["poly"])
        t_inner = cp_raw.buffer(-0.22, join_style=2)
        if t_inner.is_empty:
            t_inner = cp_raw
        if t_inner.geom_type == "MultiPolygon":
            t_inner = max(t_inner.geoms, key=lambda g: g.area)
        fh = float(tm["actual_fh"])
        for f in range(tm["n_floors"]):
            zf = round(tm["z0"] + f * fh, 3)
            unique_floor_zs.add(zf)
            slab_poly = t_inner
            if zf > 0.1:
                for hpoly, hz_max in all_holes:
                    if zf < hz_max - 0.2 and slab_poly.intersects(hpoly):
                        slab_poly = slab_poly.difference(hpoly)
            if slab_poly.is_empty:
                continue
            polys_out = [slab_poly] if slab_poly.geom_type == "Polygon" else (
                list(slab_poly.geoms) if slab_poly.geom_type == "MultiPolygon" else []
            )
            slab_h = 0.18 if zf < 0.1 else slab_thickness
            for sp in polys_out:
                if sp.area < 1.0:
                    continue
                sm = trimesh.creation.extrude_polygon(orient(sp, sign=1.0), height=slab_h)
                sm.apply_translation([0, 0, zf if zf < 0.1 else zf - slab_thickness * 0.5])
                uvs = recompute_world_box_uv(sm, 1.0, 1.0, 1.0, uv_scale=2.0)
                sm.visual = trimesh.visual.TextureVisuals(uv=uvs, material=m_slab)
                slab_cnt += 1
                k = f"{building_id}_zint_slab_{slab_cnt}"
                master_scene.geometry[k] = sm
                master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

    agg["floors_built"] = len(unique_floor_zs)
    agg["slabs_built"] = slab_cnt
    return agg
