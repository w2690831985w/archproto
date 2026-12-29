from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archproto.assets.materials import recompute_world_box_uv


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


def _extract_exterior_u_piers(
    tiers_meta: Sequence[Dict[str, Any]],
    origin: np.ndarray,
    u_dir: np.ndarray,
) -> List[float]:
    """Collect exterior facade solid_piers / bay_seams projected onto the building's local U axis."""
    piers: List[float] = []
    ref_tier = tiers_meta[-1]
    for e in ref_tier.get("edges", []):
        # Long edges roughly parallel to U axis
        if abs(float(np.dot(e["edir"], u_dir))) < 0.85:
            continue
        p0, edir = e["p0"], e["edir"]
        for s in list(e.get("solid_piers", [])) + list(e.get("bay_seams", [])):
            wp = p0 + edir * float(s)
            u_val = float(np.dot(wp - origin, u_dir))
            piers.append(round(u_val, 3))
    # Deduplicate nearby piers (< 0.25m)
    piers.sort()
    dedup: List[float] = []
    for u in piers:
        if not dedup or abs(u - dedup[-1]) >= 0.25:
            dedup.append(u)
    return dedup


def _compute_room_splits_snapped(
    u0: float,
    u1: float,
    target_rw: float,
    pier_us: Sequence[float],
    snap_to_piers: bool = True,
    min_rw: float = 2.2,
    tol: float = 1.6,
) -> Tuple[List[float], int, int]:
    """Return internal divider positions in (u0, u1), snapped to exterior piers/seams.
    Returns (split_positions, snapped_count, conflict_count).
    """
    span = u1 - u0
    if span < min_rw * 1.8:
        return [], 0, 0
    n_rooms = max(1, min(6, int(round(span / max(2.4, target_rw)))))
    if n_rooms <= 1:
        return [], 0, 0

    ideals = [u0 + span * (k / n_rooms) for k in range(1, n_rooms)]
    splits: List[float] = []
    snapped_cnt = 0
    conflict_cnt = 0

    for id_u in ideals:
        lo_ok = (splits[-1] if splits else u0) + min_rw
        hi_ok = u1 - min_rw
        if lo_ok > hi_ok:
            continue
        chosen = max(lo_ok, min(hi_ok, id_u))
        if snap_to_piers and pier_us:
            cands = [p for p in pier_us if lo_ok <= p <= hi_ok and abs(p - id_u) <= tol]
            if cands:
                chosen = min(cands, key=lambda p: abs(p - id_u))
                snapped_cnt += 1
            else:
                # Check if even the un-snapped ideal hits near any pier
                nearest_dist = min(abs(p - chosen) for p in pier_us)
                if nearest_dist > 0.45:
                    conflict_cnt += 1
        splits.append(round(chosen, 3))
    return splits, snapped_cnt, conflict_cnt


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
) -> Dict[str, Any]:
    """Build architectural interior layouts (NO furniture):
    - Floor slabs with real stairwell & elevator shaft cutouts
    - 4-sided enclosed stairwell per GB 50016 §6.4.2 / GB 55037 §7.1.8 (with exterior window)
    - Flexible core placement: west_end / east_end / center_core / north_center
    - Partition walls snapped to exterior facade piers/seams (avoiding hitting window centers)
    """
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
        "elevator_stops": 0,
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
    }
    if not tiers_meta:
        return stats

    # Clean, bright interior PBR materials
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
        bm = trimesh.creation.box(extents=[float(x) for x in ext])
        if abs(rot_y_deg) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y_deg), [0, 1, 0]))
        bm.apply_translation([float(c) for c in local_center])
        if abs(yaw) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
        bm.apply_translation([float(origin[0]), float(origin[1]), float(z0)])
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

    # Reference interior frame from top tier (smallest core_poly) so stairwell/elevator align vertically
    ref_core = tiers_meta[-1].get("core_poly", tiers_meta[-1]["poly"])
    inner_ref = ref_core.buffer(-0.28, join_style=2)
    if inner_ref.is_empty:
        inner_ref = ref_core
    if inner_ref.geom_type == "MultiPolygon":
        inner_ref = max(inner_ref.geoms, key=lambda g: g.area)
    u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(inner_ref)
    hu, hv = L_u * 0.5, W_v * 0.5

    # Extract exterior pier/seam coordinates along U axis so walls avoid hitting windows
    pier_us = _extract_exterior_u_piers(tiers_meta, origin, u_dir)

    # Core sizing
    stair_len = min(4.2, max(3.0, L_u * 0.25))
    stair_w = min(2.6, max(2.1, W_v * 0.30))
    has_elev = (elev_pos != "none") and (L_u >= 7.5 and W_v >= 5.5)
    elev_len = 2.0 if has_elev else 0.0
    elev_w = 2.0 if has_elev else 0.0

    # Flexible core placement
    room_wings: List[Tuple[float, float]] = []
    if core_pos == "east_end":
        st_u1 = hu - 0.15
        st_u0 = st_u1 - stair_len
        st_v1 = hv - 0.15
        st_v0 = st_v1 - stair_w
        el_u1 = st_u1
        el_u0 = el_u1 - elev_len
        el_v0 = -hv + 0.15 if elev_pos == "opposite_stair" else max(-hv + 0.15, st_v0 - 0.45 - elev_w)
        el_v1 = el_v0 + elev_w
        room_wings.append((-hu + 0.28, min(st_u0, el_u0 if has_elev else st_u0) - 0.45))
        elev_door_side = "-U"
    elif core_pos == "center_core" and L_u >= 14.0:
        # Central stairwell & elevator core splitting building into left & right room wings
        st_u0 = -stair_len * 0.5
        st_u1 = stair_len * 0.5
        st_v1 = hv - 0.15
        st_v0 = st_v1 - stair_w
        el_u0 = -elev_len * 0.5
        el_u1 = elev_len * 0.5
        el_v0 = -hv + 0.15 if elev_pos == "opposite_stair" else max(-hv + 0.15, st_v0 - 0.45 - elev_w)
        el_v1 = el_v0 + elev_w
        room_wings.append((-hu + 0.28, st_u0 - 0.45))
        room_wings.append((st_u1 + 0.45, hu - 0.28))
        elev_door_side = "+U"
    elif core_pos == "north_center" and L_u >= 12.0:
        # Stairwell & elevator tucked side-by-side along North exterior wall
        total_cw = stair_len + (elev_len + 0.20 if has_elev else 0.0)
        st_u0 = -total_cw * 0.5
        st_u1 = st_u0 + stair_len
        st_v1 = hv - 0.15
        st_v0 = st_v1 - stair_w
        el_u0 = st_u1 + 0.20
        el_u1 = el_u0 + elev_len
        el_v1 = hv - 0.15
        el_v0 = el_v1 - elev_w
        room_wings.append((-hu + 0.28, st_u0 - 0.35))
        room_wings.append((el_u1 + 0.35 if has_elev else st_u1 + 0.35, hu - 0.28))
        elev_door_side = "-V"
    else:
        # Default: west_end
        core_pos = "west_end"
        st_u0 = -hu + 0.15
        st_u1 = st_u0 + stair_len
        st_v1 = hv - 0.15
        st_v0 = st_v1 - stair_w
        el_u0 = -hu + 0.15
        el_u1 = el_u0 + elev_len
        el_v0 = -hv + 0.15 if elev_pos == "opposite_stair" else max(-hv + 0.15, st_v0 - 0.45 - elev_w)
        el_v1 = el_v0 + elev_w
        room_wings.append((max(st_u1, el_u1 if has_elev else st_u1) + 0.45, hu - 0.28))
        elev_door_side = "+U"

    stats["core_position"] = core_pos
    stair_hole = _rect_poly_local(st_u0, st_u1, st_v0, st_v1, origin, u_dir, v_dir)
    elev_hole = _rect_poly_local(el_u0, el_u1, el_v0, el_v1, origin, u_dir, v_dir) if has_elev else None

    # Corridor style
    if corr_style == "double_loaded":
        double_loaded = W_v >= 7.2
    elif corr_style in ("single_loaded_south", "single_loaded_north"):
        double_loaded = False
    else:
        double_loaded = W_v >= 7.6
        corr_style = "double_loaded" if double_loaded else "single_loaded_south"

    corr_w = min(2.0, max(1.5, W_v * 0.20))
    if double_loaded:
        corr_v0, corr_v1 = -corr_w * 0.5, corr_w * 0.5
    elif corr_style == "single_loaded_north":
        corr_v0, corr_v1 = hv - 0.15 - corr_w, hv - 0.15
    else:
        corr_v0, corr_v1 = -hv + 0.15, -hv + 0.15 + corr_w

    stats["corridor_style"] = corr_style
    stats["corridor_width_m"] = round(corr_w, 2)
    stats["double_loaded"] = double_loaded

    # Precompute snapped room splits per wing (aligned vertically across all floors!)
    wing_splits: List[Tuple[float, float, List[float]]] = []
    for wu0, wu1 in room_wings:
        if wu1 - wu0 < 2.2:
            continue
        sp, sc, cc = _compute_room_splits_snapped(wu0, wu1, target_rw, pier_us, snap_to_piers=snap_piers)
        wing_splits.append((wu0, wu1, sp))
        stats["walls_snapped_to_piers"] += sc
        stats["wall_window_conflicts"] += cc

    total_floors_count = sum(tm["n_floors"] for tm in tiers_meta)
    global_f = 0

    for tm in tiers_meta:
        cp_raw = tm.get("core_poly", tm["poly"])
        t_inner = cp_raw.buffer(-0.22, join_style=2)
        if t_inner.is_empty:
            t_inner = cp_raw
        if t_inner.geom_type == "MultiPolygon":
            t_inner = max(t_inner.geoms, key=lambda g: g.area)
        fh = tm["actual_fh"]

        for f in range(tm["n_floors"]):
            zf = tm["z0"] + f * fh
            z_floor_top = zf + slab_thickness * 0.5 if global_f > 0 else zf + 0.18
            z_wall0 = z_floor_top
            wall_h = max(1.9, (zf + fh - slab_thickness * 0.5) - z_wall0)

            # 1. Floor slab with real shaft cutouts
            slab_poly = t_inner
            if global_f > 0:
                slab_poly = slab_poly.difference(stair_hole)
                if elev_hole is not None:
                    slab_poly = slab_poly.difference(elev_hole)
            if slab_poly.geom_type == "MultiPolygon":
                slab_poly = max(slab_poly.geoms, key=lambda g: g.area)
            slab_h = 0.18 if global_f == 0 else slab_thickness
            slab_m = trimesh.creation.extrude_polygon(orient(slab_poly, sign=1.0), height=slab_h)
            slab_m.apply_translation([0, 0, zf if global_f == 0 else zf - slab_thickness * 0.5])
            add_mesh(slab_m, m_slab, tag="int_slab")
            stats["slabs_built"] += 1

            # 2. 4-sided enclosed stairwell (GB 50016 §6.4.2 / GB 55037 §7.1.8)
            st_mid_u = 0.5 * (st_u0 + st_u1)
            st_mid_v = 0.5 * (st_v0 + st_v1)
            add_local_box([wall_thickness, stair_w, wall_h], [st_u0, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
            add_local_box([wall_thickness, stair_w, wall_h], [st_u1, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

            if want_stair_win:
                win_w = min(1.40, max(0.95, stair_len - 1.10))
                win_sill = 0.95
                win_h = min(1.50, max(1.05, wall_h - win_sill - 0.35))
                wu0, wu1 = st_mid_u - win_w * 0.5, st_mid_u + win_w * 0.5
                if wu0 - st_u0 > 0.08:
                    add_local_box([wu0 - st_u0, wall_thickness, wall_h], [0.5 * (st_u0 + wu0), st_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                if st_u1 - wu1 > 0.08:
                    add_local_box([st_u1 - wu1, wall_thickness, wall_h], [0.5 * (wu1 + st_u1), st_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                add_local_box([win_w, wall_thickness, win_sill], [st_mid_u, st_v1, win_sill * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                if wall_h - (win_sill + win_h) > 0.08:
                    hh_w = wall_h - (win_sill + win_h)
                    add_local_box([win_w, wall_thickness, hh_w], [st_mid_u, st_v1, win_sill + win_h + hh_w * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                wft = 0.07
                add_local_box([win_w, wall_thickness + 0.05, wft], [st_mid_u, st_v1, win_sill + wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                add_local_box([win_w, wall_thickness + 0.05, wft], [st_mid_u, st_v1, win_sill + win_h - wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                add_local_box([wft, wall_thickness + 0.05, win_h], [wu0 + wft * 0.5, st_v1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                add_local_box([wft, wall_thickness + 0.05, win_h], [wu1 - wft * 0.5, st_v1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                add_local_box([win_w - 2 * wft, 0.04, win_h - 2 * wft], [st_mid_u, st_v1, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_st_glass, tag="int_stair_win_glass")
                stats["stair_windows_built"] += 1
                stats["stair_win_area_m2_per_floor"] = round(win_w * win_h, 2)
            else:
                add_local_box([stair_len, wall_thickness, wall_h], [st_mid_u, st_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

            add_wall_with_door_u(
                st_u0, st_u1, st_v0, z_wall0, wall_h,
                door_u=st_u1 - 0.65, door_w=1.0, door_h=2.15,
                origin=origin, yaw=yaw, wall_mat=m_shaft, frame_mat=m_frame, tag_prefix="int_stair",
            )

            # Real double-run staircase flights
            if global_f < total_floors_count - 1:
                half_rh = fh * 0.5
                land_len = 0.95
                run_len = max(1.6, stair_len - land_len - 0.30)
                lane_w = max(0.75, (stair_w - 0.32) * 0.5)
                v_go = st_v0 + 0.14 + lane_w * 0.5
                v_ret = st_v1 - 0.14 - lane_w * 0.5
                n_steps = max(7, int(math.ceil(half_rh / 0.18)))
                step_dx = run_len / n_steps
                u_run_start = st_u1 - 0.16
                u_land_c = st_u0 + 0.16 + land_len * 0.5
                add_local_box([land_len, stair_w - 0.20, 0.14], [u_land_c, st_mid_v, half_rh - 0.07], origin, yaw, z_wall0, m_stair, tag="int_stair_land")
                for s in range(n_steps):
                    t = (s + 0.5) / n_steps
                    sx = u_run_start - run_len * t
                    sz = half_rh * ((s + 1) / n_steps) - 0.06
                    add_local_box([step_dx * 1.05, lane_w, 0.08], [sx, v_go, sz], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                for s in range(n_steps):
                    t = (s + 0.5) / n_steps
                    sx = (u_run_start - run_len) + run_len * t
                    sz = half_rh + half_rh * ((s + 1) / n_steps) - 0.06
                    add_local_box([step_dx * 1.05, lane_w, 0.08], [sx, v_ret, sz], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                diag = math.hypot(run_len, half_rh)
                ang = math.degrees(math.atan2(half_rh, run_len))
                add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 0.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=ang)
                add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 1.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=-ang)
                stats["stair_flights_built"] += 2

            # 3. Elevator shaft walls + framed sliding doors
            if has_elev and elev_hole is not None:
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
                        lu = el_mid_u + sgn * (leaf_w * 0.5 + 0.015)
                        add_local_box([leaf_w, 0.06, ed_h - 0.10], [lu, el_v0 + 0.05, (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                elif elev_door_side == "-U":
                    ed_w, ed_h = min(1.15, el_w_v - 0.36), min(2.20, wall_h - 0.20)
                    add_local_box([wall_thickness, el_w_v, wall_h], [el_u1, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_wall_with_door_v(el_v0, el_v1, el_u0, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                    leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                    for sgn in (-1.0, 1.0):
                        lv = el_mid_v + sgn * (leaf_w * 0.5 + 0.015)
                        add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u0 + 0.05, lv, (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                else:
                    ed_w, ed_h = min(1.15, el_w_v - 0.36), min(2.20, wall_h - 0.20)
                    add_local_box([wall_thickness, el_w_v, wall_h], [el_u0, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, el_v1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    add_wall_with_door_v(el_v0, el_v1, el_u1, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                    leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                    for sgn in (-1.0, 1.0):
                        lv = el_mid_v + sgn * (leaf_w * 0.5 + 0.015)
                        add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u1 - 0.05, lv, (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")

                if global_f == 0:
                    cab_h = min(2.35, wall_h - 0.15)
                    add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.12], [el_mid_u, el_mid_v, 0.06], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                    add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.10], [el_mid_u, el_mid_v, cab_h], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                stats["elevator_stops"] += 1

            # 4. Rooms flanking the corridor, with dividers snapped to exterior solid piers/seams (NO furniture!)
            if double_loaded:
                sides = [("north", corr_v1, hv - 0.26), ("south", -hv + 0.26, corr_v0)]
            elif corr_style == "single_loaded_north":
                sides = [("south", -hv + 0.26, corr_v0)]
            else:
                sides = [("north", corr_v1, hv - 0.26)]

            for wu0, wu1, splits in wing_splits:
                bounds = [wu0] + list(splits) + [wu1]
                for side_name, sv0, sv1 in sides:
                    if (sv1 - sv0) < 1.6:
                        continue
                    v_corr_wall = corr_v1 if side_name == "north" else corr_v0
                    for r_idx in range(len(bounds) - 1):
                        ru0, ru1 = bounds[r_idx], bounds[r_idx + 1]
                        add_wall_with_door_u(
                            ru0, ru1, v_corr_wall, z_wall0, wall_h,
                            door_u=0.5 * (ru0 + ru1), door_w=1.0, door_h=2.15,
                            origin=origin, yaw=yaw, wall_mat=m_part, frame_mat=m_frame, tag_prefix="int_room",
                        )
                        if r_idx < len(bounds) - 2:
                            add_local_box([wall_thickness, sv1 - sv0, wall_h], [ru1, 0.5 * (sv0 + sv1), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")
                        stats["rooms_built"] += 1
                    # Wing end dividers facing core/lobby
                    add_local_box([wall_thickness, sv1 - sv0, wall_h], [wu0, 0.5 * (sv0 + sv1), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")
                    add_local_box([wall_thickness, sv1 - sv0, wall_h], [wu1, 0.5 * (sv0 + sv1), wall_h * 0.5], origin, yaw, z_wall0, m_part, tag="int_room_div")

            stats["floors_built"] += 1
            global_f += 1

    # Top ceiling/roof slab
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
