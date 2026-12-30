from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary, darken_hex, hex_to_rgb01, recompute_world_box_uv
from archproto.compliance.acceptance import evaluate_plausibility_audit
from archproto.compliance.rules import adapt_rhythm_for_wwr, compute_building_program_metrics, get_compass_dir
from archproto.compliance.schemas import FunctionalLayoutPlan
from archproto.geometry.roofs import (
    build_compliant_entrance_apron,
    build_ergonomic_staircase,
    build_extra_door_meshes,
    build_hipped_roof_assembly,
    build_pitched_roof_assembly,
    build_villa_open_terrace,
    compute_stair_spec,
    resolve_garage_dims,
)
from archproto.geometry.interior import build_building_interior
from archproto.compliance.interior_review import review_interior_layout
from archproto.geometry.height_zones import HeightZoneSpec, compute_height_slices
from archproto.geometry.spatial import (
    RoofLayoutPlanner2D,
    SpatialOccupancy3D,
    calc_bay_count,
    check_3d_wall_fit,
    compute_segment_seams,
    compute_tier_heights,
    extract_1d_intervals_on_edge,
    infer_edge_tags,
    make_outward_box_2d,
    rank_edges_by_dir,
    safe_buffer_polygon,
    split_wall_around_slots,
)


def assemble_building_shell(
    master_scene: trimesh.Scene,
    building_id: str,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    grammar: Any,
    asset_lib: AssetLibrary,
    mat_lib: MaterialLibrary,
    seed: int = 42,
    layout: Optional[FunctionalLayoutPlan] = None,
    compliance_ctx: Optional[Dict[str, Any]] = None,
    preferred_entrance_side: Optional[str | int] = None,
    build_interior: bool = False,
    include_elevator: bool = True,
    glass_alpha: float = 1.0,
    place_furniture: bool = False,
    height_zones: Optional[Sequence[HeightZoneSpec | Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    parsed_zones: List[HeightZoneSpec] = []
    if height_zones:
        for z in height_zones:
            parsed_zones.append(z if isinstance(z, HeightZoneSpec) else HeightZoneSpec.model_validate(z))
    use_zoned = bool(parsed_zones) and (
        len(parsed_zones) >= 2 and (
            (max(z.height_m for z in parsed_zones) - min(z.height_m for z in parsed_zones) > 0.25)
            or any(z.base_z_m > 0.5 for z in parsed_zones)
        )
    )
    slice_plan = compute_height_slices(parsed_zones) if use_zoned else None
    if slice_plan is not None:
        total_height = float(slice_plan["max_height"])

    base_poly = orient(Polygon(footprint_xy), sign=1.0)
    mspec, trims = grammar.material_spec, grammar.trims
    catalog_map = asset_lib.catalog_map
    btype = getattr(grammar, "building_type", "public")
    czone = getattr(grammar, "climate_zone", "hot_summer_cold_winter")
    is_high_rise = (total_height > 27.0) if btype == "residential" else (total_height > 24.0)

    audit: Dict[str, Any] = {
        "building_id": building_id, "building_type": btype, "climate_zone": czone,
        "height_m": round(total_height, 1), "is_high_rise": is_high_rise,
        "pre_fixes": list((compliance_ctx or {}).get("pre_fixes", [])),
        "wwr_by_dir": {}, "wwr_adjusted_edges": 0, "sunshade_triggered_edges": 0,
        "refuge_floors_z": [], "low_sill_rails_added": 0, "balcony_high_upgraded": 0,
        "fire_rescue_windows_cnt": 0, "stair_2m_fire_zones": 0, "stair_metrics": [],
        "entrance_aprons": [], "garage_gates": [], "garage_rerouted_from_rescue": 0,
        "ac_units_placed": 0, "helipad_placed": False, "helipad_exits_cnt": 0,
        "roof_skylight_ratio": 0.0, "requested_entrance_side": preferred_entrance_side,
        "corridor_edges_cnt": 0, "corridor_tiers": [],
        "is_zoned_height": use_zoned,
        "height_zones_count": slice_plan["zone_count"] if slice_plan else 1,
        "height_levels_m": slice_plan["levels"] if slice_plan else [round(total_height, 2)],
        "stepped_roofs_count": sum(1 for r in slice_plan["roofs"] if not r["is_top"]) if slice_plan else 0,
        "stepped_roofs_area_m2": round(sum(r["area_m2"] for r in slice_plan["roofs"] if not r["is_top"]), 2) if slice_plan else 0.0,
        "skybridges_count": int(slice_plan.get("skybridges_count", 0)) if slice_plan else 0,
        "soffits_area_m2": float(slice_plan.get("soffits_area_m2", 0.0)) if slice_plan else 0.0,
    }

    eff_glass_alpha = float(glass_alpha)
    if build_interior and eff_glass_alpha >= 0.99:
        eff_glass_alpha = 0.17
    mat_bundle = mat_lib.build_building_mat_bundle(grammar, seed=seed, glass_alpha=eff_glass_alpha)
    audit["materials"] = mat_bundle["meta"]
    accent_mat, accent_uv = mat_bundle["accent"]
    glass_mat, glass_uv = mat_bundle["glass"]
    door_mat, door_uv = mat_bundle["door"]
    dark_mat, dark_uv = mat_bundle["metal_dark"]

    tier_primary_mats = {"wall": mat_bundle["wall"], "podium": mat_bundle["podium"]}
    for ti, t_obj in enumerate(grammar.tiers):
        tm_id = getattr(t_obj, "tier_mat_id", "auto")
        tm_hex = getattr(t_obj, "tier_color_hex", "")
        if (tm_id and tm_id != "auto") or tm_hex:
            use_id = tm_id if (tm_id and tm_id != "auto") else mat_bundle["meta"]["wall_mat_id"]
            use_hex = tm_hex or mspec.base_color_hex
            t_mat, t_uv, _ = mat_lib.resolve_pbr_material(
                use_id, base_hex=use_hex, sec_hex=darken_hex(use_hex, 0.80),
                pattern_scale=mspec.pattern_scale, mottle=mspec.mottle_strength,
                weathering=float(getattr(mspec, "weathering_strength", 0.25)),
                metallic=mspec.metallic, roughness=mspec.roughness_base,
                tint_strength=float(getattr(mspec, "tint_strength", 0.38)),
                size=512, seed=seed + 20 + ti, cap_metal=True,
            )
            tier_primary_mats[f"tier_{ti}"] = (t_mat, t_uv)

    active_mat_key = ["wall"]
    raw_mod_cache: Dict[str, Any] = {}
    scaled_mod_cache: Dict[tuple, List[str]] = {}

    def get_mod_keys(mod_id: str, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> List[str]:
        mkey = active_mat_key[0]
        qsx, qsy, qsz = round(float(sx), 2), round(float(sy), 2), round(float(sz), 2)
        ckey = (mod_id, mkey, qsx, qsy, qsz)
        if ckey in scaled_mod_cache:
            return scaled_mod_cache[ckey]
        if mod_id not in raw_mod_cache:
            raw_mod_cache[mod_id] = trimesh.load(asset_lib.get_glb_path(mod_id))
        sc = raw_mod_cache[mod_id]
        p_mat, p_uv = tier_primary_mats[mkey]
        keys = []
        need_reuv = (abs(qsx - 1.0) > 0.08) or (abs(qsy - 1.0) > 0.08) or (abs(qsz - 1.0) > 0.08)
        for pname, geom in sc.geometry.items():
            if pname.startswith("primary"):
                gkey = f"{building_id}_{mkey}_{mod_id}_{pname}_{qsx}_{qsy}_{qsz}" if need_reuv else f"{building_id}_{mkey}_{mod_id}_{pname}"
                if gkey not in master_scene.geometry:
                    g = geom.copy()
                    uv = recompute_world_box_uv(g, qsx, qsy, qsz, uv_scale=p_uv)
                    g.visual = trimesh.visual.TextureVisuals(uv=uv, material=p_mat)
                    master_scene.geometry[gkey] = g
                keys.append(gkey)
            elif pname.startswith("door"):
                gkey = f"{building_id}_{mod_id}_{pname}_{qsx}_{qsy}_{qsz}" if need_reuv else f"{building_id}_{mod_id}_{pname}"
                if gkey not in master_scene.geometry:
                    g = geom.copy()
                    uv = recompute_world_box_uv(g, qsx, qsy, qsz, uv_scale=door_uv)
                    g.visual = trimesh.visual.TextureVisuals(uv=uv, material=door_mat)
                    master_scene.geometry[gkey] = g
                keys.append(gkey)
            elif pname.startswith("metal_dark"):
                gkey = f"{building_id}_{mod_id}_{pname}_{qsx}_{qsy}_{qsz}" if need_reuv else f"{building_id}_{mod_id}_{pname}"
                if gkey not in master_scene.geometry:
                    g = geom.copy()
                    uv = recompute_world_box_uv(g, qsx, qsy, qsz, uv_scale=dark_uv)
                    g.visual = trimesh.visual.TextureVisuals(uv=uv, material=dark_mat)
                    master_scene.geometry[gkey] = g
                keys.append(gkey)
            else:
                is_acc = pname.startswith("accent")
                gkey = f"{building_id}_{mod_id}_{pname}_{qsx}_{qsy}_{qsz}" if need_reuv else f"{building_id}_{mod_id}_{pname}"
                if gkey not in master_scene.geometry:
                    g = geom.copy()
                    uv = recompute_world_box_uv(g, qsx, qsy, qsz, uv_scale=accent_uv if is_acc else glass_uv)
                    g.visual = trimesh.visual.TextureVisuals(uv=uv, material=accent_mat if is_acc else glass_mat)
                    master_scene.geometry[gkey] = g
                keys.append(gkey)
        scaled_mod_cache[ckey] = keys
        return keys

    inst_counter = [0]
    def place(mod_id: str, pos_xyz: Sequence[float], yaw_rad: float, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> None:
        M = trimesh.transformations.translation_matrix(pos_xyz) @ trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1]) @ np.diag([sx, sy, sz, 1.0])
        for gkey in get_mod_keys(mod_id, sx, sy, sz):
            inst_counter[0] += 1
            master_scene.graph.update(frame_to=f"{building_id}_n{inst_counter[0]}", matrix=M, geometry=gkey)

    aux_mesh_cnt = [0]
    def add_aux_mesh(m: trimesh.Trimesh, rgba: Any, met: float = 0.1, rough: float = 0.6, pos: Optional[Sequence[float]] = None, yaw: float = 0.0) -> None:
        if abs(yaw) > 1e-5:
            m.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
        if pos is not None:
            m.apply_translation(pos)
        sem_mat, sem_uv = MaterialLibrary.match_semantic_material(rgba, mat_bundle)
        if sem_mat is None and rgba is not None and np.linalg.norm(np.array(rgba[:3]) - hex_to_rgb01(mspec.accent_color_hex)) < 0.05:
            sem_mat, sem_uv = mat_bundle["accent"]
        if sem_mat is None and rgba is not None and np.linalg.norm(np.array(rgba[:3]) - hex_to_rgb01(mspec.glass_tint_hex)) < 0.05:
            sem_mat, sem_uv = mat_bundle["glass"]
        uv = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=sem_uv)
        mat = sem_mat if sem_mat is not None else trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, metallicFactor=met, roughnessFactor=rough)
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        aux_mesh_cnt[0] += 1
        k = f"{building_id}_aux_{aux_mesh_cnt[0]}"
        master_scene.geometry[k] = m
        master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

    c_dark, c_conc, c_steel = [0.22, 0.24, 0.28, 1.0], [0.80, 0.79, 0.76, 1.0], [0.58, 0.61, 0.65, 1.0]
    c_glass = list(hex_to_rgb01(mspec.glass_tint_hex)) + [1.0]
    c_accent = list(hex_to_rgb01(mspec.accent_color_hex)) + [1.0]
    c_rescue = [0.85, 0.15, 0.15, 1.0]

    def tile_segment_rhythm(edge_info, seg_s0, seg_len, z0, floor_h, rhythm_ids, pilaster_every_n=0, global_floor_idx=0, is_refuge=False, rescue_tracker=None):
        if seg_len <= 0.15:
            return
        p0, edir, out_n, yaw = edge_info["p0"], edge_info["edir"], edge_info["out_n"], edge_info["yaw"]
        seg_start = p0 + edir * seg_s0
        avg_w = float(np.mean([catalog_map[m]["width"] for m in rhythm_ids]))
        if seg_len < avg_w * 0.70:
            mid = seg_start + edir * (seg_len * 0.5)
            place(trims.filler, [mid[0], mid[1], z0], yaw, seg_len, 1.0, floor_h)
            return
        n_bays = calc_bay_count(seg_len, avg_w)
        actual_w = seg_len / n_bays
        for b in range(n_bays):
            mid_id = rhythm_ids[b % len(rhythm_ids)]
            if mid_id == "bay_minimal_balcony_01" and z0 >= 24.0 and "bay_minimal_balcony_high_01" in catalog_map:
                mid_id = "bay_minimal_balcony_high_01"
                audit["balcony_high_upgraded"] += 1
            meta_m = catalog_map[mid_id]
            mw, mh = meta_m["width"], meta_m["height"]
            sz_scale = floor_h / mh
            bay_sc = seg_s0 + (b + 0.5) * actual_w
            c = p0 + edir * bay_sc
            place(mid_id, [c[0], c[1], z0], yaw, actual_w / mw, 1.0, sz_scale)

            if meta_m.get("is_balcony", False):
                req_gh = 1.11 if z0 >= 24.0 else 1.06
                actual_gh = float(meta_m.get("guardrail_height", 1.05)) * sz_scale
                if actual_gh < req_gh:
                    bar_z = z0 + 0.22 * sz_scale + req_gh
                    bm = trimesh.creation.box(extents=[actual_w - 0.16, 0.06, 0.05])
                    bm.apply_translation([0, -0.90, 0])
                    add_aux_mesh(bm, c_steel, 0.45, 0.30, pos=[c[0], c[1], bar_z], yaw=yaw)

            if (not is_refuge) and z0 > 0.5 and (not meta_m.get("is_balcony", False)) and meta_m.get("window_ratio", 0.0) >= 0.20:
                actual_sill = float(meta_m.get("sill_height", 0.90)) * sz_scale
                if actual_sill < 0.895:
                    bar_w = max(0.75, actual_w * min(0.84, math.sqrt(meta_m["window_ratio"])))
                    bm = trimesh.creation.box(extents=[bar_w, 0.045, 0.045])
                    bm.apply_translation([0, 0.05, 0.92])
                    add_aux_mesh(bm, c_steel, 0.40, 0.35, pos=[c[0], c[1], z0], yaw=yaw)
                    audit["low_sill_rails_added"] += 1

            if (not is_refuge) and edge_info.get("needs_sunshade", False) and (not meta_m.get("has_sunshade", False)):
                z_visor = z0 + floor_h - 0.14
                if z_visor >= 2.55 and meta_m.get("window_ratio", 0.0) >= 0.35:
                    vm = trimesh.creation.box(extents=[actual_w - 0.12, 0.48, 0.07])
                    vm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(14), [1, 0, 0]))
                    vm.apply_translation([0, -0.26, 0.0])
                    add_aux_mesh(vm, c_accent, 0.35, 0.38, pos=[c[0], c[1], z_visor], yaw=yaw)

            if (not is_refuge) and global_floor_idx >= 2 and rescue_tracker is not None:
                wr = float(meta_m.get("window_ratio", 0.0))
                if wr >= 0.25:
                    actual_sill = float(meta_m.get("sill_height", 0.75)) * sz_scale
                    est_cw = actual_w * min(0.82, max(0.38, math.sqrt(wr)))
                    est_ch = floor_h - max(actual_sill, 0.45) - 0.38
                    if est_cw >= 1.00 and est_ch >= 1.00:
                        last_s = rescue_tracker.get("last_s", -999.0)
                        need_one = (last_s < -100.0) or ((bay_sc - last_s) >= 16.0)
                        if need_one and (edge_info["is_fire_rescue_side"] or edge_info["elen"] >= 8.0):
                            z_r0, z_r1 = z0 + max(0.45, actual_sill), z0 + floor_h - 0.32
                            rc_poly = make_outward_box_2d(p0, edir, out_n, bay_sc, max(1.25, est_cw), 0.05, 2.00)
                            occ.register_fire_rescue_window(edge_info["edge_idx"], bay_sc, est_cw, est_ch, z_r0, z_r1, rc_poly, global_floor_idx)
                            mk = trimesh.creation.box(extents=[0.22, 0.04, 0.22])
                            mk.apply_translation([est_cw * 0.34, 0.04, max(0.65, actual_sill + 0.25)])
                            add_aux_mesh(mk, c_rescue, 0.05, 0.45, pos=[c[0], c[1], z0], yaw=yaw)
                            rescue_tracker["last_s"] = bay_sc
                            audit["fire_rescue_windows_cnt"] += 1

            if pilaster_every_n > 0 and (b + 1) % pilaster_every_n == 0 and b < n_bays - 1:
                sp = seg_start + edir * ((b + 1) * actual_w)
                place(trims.pilaster, [sp[0], sp[1], z0], yaw, 1.0, 1.0, floor_h)

    def add_segments_trim(segs, z_h, mod_id, min_height=None):
        mod_w, mod_h = catalog_map[mod_id]["width"], catalog_map[mod_id]["height"]
        sz = max(1.0, min_height / max(mod_h, 0.1)) if min_height is not None else 1.0
        for p0, p1 in segs:
            vec = p1 - p0
            elen = float(np.linalg.norm(vec))
            if elen <= 0.2:
                continue
            yaw, edir = math.atan2(vec[1], vec[0]), vec / elen
            if mod_w <= 1.05:
                mid = (p0 + p1) * 0.5
                place(mod_id, [mid[0], mid[1], z_h], yaw, (elen + 0.12) / mod_w, 1.0, sz)
            else:
                span = elen + 0.3
                n_seg = max(1, int(round(span / mod_w)))
                seg_w = span / n_seg
                start = p0 - edir * 0.15
                for s in range(n_seg):
                    c2d = start + edir * ((s + 0.5) * seg_w)
                    place(mod_id, [c2d[0], c2d[1], z_h], yaw, seg_w / mod_w, 1.0, sz)

    def add_ring_trim(ring_poly, z_h, mod_id, min_height=None):
        coords = list(ring_poly.exterior.coords)[:-1]
        mod_w, mod_h = catalog_map[mod_id]["width"], catalog_map[mod_id]["height"]
        sz = max(1.0, min_height / max(mod_h, 0.1)) if min_height is not None else 1.0
        for i in range(len(coords)):
            p0, p1 = np.array(coords[i]), np.array(coords[(i + 1) % len(coords)])
            vec = p1 - p0
            elen = float(np.linalg.norm(vec))
            if elen <= 0.2:
                continue
            yaw, edir = math.atan2(vec[1], vec[0]), vec / elen
            if mod_w <= 1.05:
                mid = (p0 + p1) * 0.5
                place(mod_id, [mid[0], mid[1], z_h], yaw, (elen + 0.2) / mod_w, 1.0, sz)
            else:
                span = elen + 0.8
                n_seg = max(1, int(round(span / mod_w)))
                seg_w = span / n_seg
                start = p0 - edir * 0.4
                for s in range(n_seg):
                    c2d = start + edir * ((s + 0.5) * seg_w)
                    place(mod_id, [c2d[0], c2d[1], z_h], yaw, seg_w / mod_w, 1.0, sz)

    def add_core(ring_poly, z0, h_core, tag=""):
        cp = ring_poly.buffer(-0.15, join_style=2)
        if cp.is_empty:
            cp = ring_poly
        if cp.geom_type == "MultiPolygon":
            cp = max(cp.geoms, key=lambda g: g.area)
        core = trimesh.creation.extrude_polygon(cp, height=h_core)
        core.apply_translation([0, 0, z0])
        core.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(core.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(baseColorFactor=[0.30, 0.32, 0.35, 1.0], roughnessFactor=0.90),
        )
        ckey = f"{building_id}_core_{tag}_{round(z0, 2)}" if tag else f"{building_id}_core_{round(z0, 2)}"
        master_scene.geometry[ckey] = core
        master_scene.graph.update(frame_to=f"{ckey}_n", matrix=np.eye(4), geometry=ckey)

    def add_roof_slab(roof_poly, z_top, tag=""):
        rp = roof_poly.buffer(-0.04, join_style=2)
        if rp.is_empty:
            rp = roof_poly
        if rp.geom_type == "MultiPolygon":
            rp = max(rp.geoms, key=lambda g: g.area)
        slab_h = 0.22
        slab = trimesh.creation.extrude_polygon(rp, height=slab_h)
        slab.apply_translation([0, 0, z_top - slab_h])
        add_aux_mesh(slab, c_conc, 0.02, 0.85)

    def add_soffit_deck(soffit_poly, z_bottom, exposed_edges):
        sp = soffit_poly.buffer(-0.02, join_style=2)
        if sp.is_empty:
            sp = soffit_poly
        if sp.geom_type == "MultiPolygon":
            sp = max(sp.geoms, key=lambda g: g.area)
        deck_h = 0.42
        deck = trimesh.creation.extrude_polygon(sp, height=deck_h)
        deck.apply_translation([0, 0, z_bottom - deck_h])
        add_aux_mesh(deck, c_dark, 0.35, 0.45)
        for p0, p1 in exposed_edges:
            vec = p1 - p0
            elen = float(np.linalg.norm(vec))
            if elen < 0.35:
                continue
            yaw_e = math.atan2(vec[1], vec[0])
            mid = 0.5 * (p0 + p1)
            beam = trimesh.creation.box(extents=[elen + 0.10, 0.34, 0.50])
            add_aux_mesh(beam, c_accent, 0.42, 0.35, pos=[float(mid[0]), float(mid[1]), float(z_bottom - 0.25)], yaw=yaw_e)

    def _edge_matches_corridor(tier_obj: Any, is_main: bool, compass_dir: str) -> bool:
        c_depth = float(getattr(tier_obj, "corridor_depth_m", 0.0) or 0.0)
        if c_depth < 0.35:
            return False
        c_sides = list(getattr(tier_obj, "corridor_sides", None) or [])
        if not c_sides or "all" in c_sides:
            return True
        if is_main and "main" in c_sides:
            return True
        if (not is_main) and "side" in c_sides:
            return True
        return compass_dir in c_sides

    def build_corridor_edge_shell(
        e: Dict[str, Any],
        zf: float,
        floor_h: float,
        c_depth: float,
        col_spacing: float,
        add_railing: bool,
        cap_start: bool,
        cap_end: bool,
        door_clear_slots: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        p0, edir, elen, yaw = e["p0"], e["edir"], e["elen"], e["yaw"]
        slab_t = 0.22
        col_w = 0.34
        y_col = 0.20
        mid_pt = p0 + edir * (elen * 0.5)
        anchor = [float(mid_pt[0]), float(mid_pt[1]), float(zf)]

        # 1. Walkable corridor floor slab & front fascia trim
        fl_m = trimesh.creation.box(extents=[elen + 0.06, c_depth + 0.16, slab_t])
        fl_m.apply_translation([0.0, c_depth * 0.5 + 0.04, slab_t * 0.5])
        add_aux_mesh(fl_m, c_conc, 0.0, 0.82, pos=anchor, yaw=yaw)

        fas_m = trimesh.creation.box(extents=[elen + 0.08, 0.10, slab_t + 0.06])
        fas_m.apply_translation([0.0, -0.02, slab_t * 0.5])
        add_aux_mesh(fas_m, c_accent, 0.25, 0.48, pos=anchor, yaw=yaw)

        # 2. Ceiling / soffit slab overhead
        ceil_m = trimesh.creation.box(extents=[elen + 0.06, c_depth + 0.16, slab_t])
        ceil_m.apply_translation([0.0, c_depth * 0.5 + 0.04, floor_h - slab_t * 0.5])
        add_aux_mesh(ceil_m, c_conc, 0.0, 0.85, pos=anchor, yaw=yaw)

        beam_m = trimesh.creation.box(extents=[elen + 0.08, 0.34, 0.32])
        beam_m.apply_translation([0.0, y_col, floor_h - 0.16])
        add_aux_mesh(beam_m, c_accent, 0.22, 0.52, pos=anchor, yaw=yaw)

        # 3. Structural outer column row (clear any column that would block a main entrance door)
        clear_h = max(1.8, floor_h - 0.32)
        n_spans = max(1, int(round(elen / max(2.4, col_spacing))))
        col_xs = [float(v) for v in np.linspace(-elen * 0.5 + col_w * 0.5, elen * 0.5 - col_w * 0.5, n_spans + 1)]
        if door_clear_slots:
            half_e = elen * 0.5
            filtered_xs: List[float] = []
            for cx in col_xs:
                col_s = cx + half_e
                blocked = any(
                    (sl["kind"] != "firewall_no_opening") and (sl["s0"] - 0.15 <= col_s <= sl["s1"] + 0.15)
                    for sl in door_clear_slots
                )
                if not blocked:
                    filtered_xs.append(cx)
            col_xs = filtered_xs
        for cx in col_xs:
            # Plinth base
            bm = trimesh.creation.box(extents=[col_w + 0.10, col_w + 0.10, 0.24])
            bm.apply_translation([float(cx), y_col, slab_t + 0.12])
            add_aux_mesh(bm, c_accent, 0.20, 0.58, pos=anchor, yaw=yaw)
            # Column shaft
            sm = trimesh.creation.box(extents=[col_w, col_w, clear_h - 0.20])
            sm.apply_translation([float(cx), y_col, slab_t + (clear_h - 0.20) * 0.5])
            add_aux_mesh(sm, c_conc, 0.05, 0.76, pos=anchor, yaw=yaw)
            # Capital
            cm = trimesh.creation.box(extents=[col_w + 0.12, col_w + 0.12, 0.16])
            cm.apply_translation([float(cx), y_col, floor_h - 0.32 - 0.08])
            add_aux_mesh(cm, c_accent, 0.20, 0.58, pos=anchor, yaw=yaw)

        # 4. Compliant guardrail between outer columns on upper floors
        if add_railing and zf > 0.5:
            req_gh = 1.12 if zf >= 24.0 else 1.06
            curb_h, rail_t = 0.10, 0.06
            gl_h = max(0.65, req_gh - curb_h - rail_t * 0.5)
            for k in range(len(col_xs) - 1):
                x0, x1 = float(col_xs[k]), float(col_xs[k + 1])
                span_w = max(0.20, (x1 - x0) - col_w)
                xm = 0.5 * (x0 + x1)
                cb = trimesh.creation.box(extents=[span_w, 0.09, curb_h])
                cb.apply_translation([xm, y_col, slab_t + curb_h * 0.5])
                add_aux_mesh(cb, c_accent, 0.25, 0.50, pos=anchor, yaw=yaw)
                gl = trimesh.creation.box(extents=[span_w, 0.05, gl_h])
                gl.apply_translation([xm, y_col, slab_t + curb_h + gl_h * 0.5])
                add_aux_mesh(gl, c_glass, 0.12, 0.07, pos=anchor, yaw=yaw)
                hr = trimesh.creation.box(extents=[span_w + 0.04, 0.08, rail_t])
                hr.apply_translation([xm, y_col, slab_t + req_gh - rail_t * 0.5])
                add_aux_mesh(hr, c_dark, 0.45, 0.32, pos=anchor, yaw=yaw)

        # 5. Side end-cap return walls where corridor meets a non-corridor facade
        if cap_start:
            cw_s = trimesh.creation.box(extents=[0.30, c_depth + 0.12, floor_h])
            cw_s.apply_translation([-elen * 0.5 + 0.15, c_depth * 0.5, floor_h * 0.5])
            add_aux_mesh(cw_s, mat_bundle["wall"][0], 0.0, 0.80, pos=anchor, yaw=yaw)
        if cap_end:
            cw_e = trimesh.creation.box(extents=[0.30, c_depth + 0.12, floor_h])
            cw_e.apply_translation([elen * 0.5 - 0.15, c_depth * 0.5, floor_h * 0.5])
            add_aux_mesh(cw_e, mat_bundle["wall"][0], 0.0, 0.80, pos=anchor, yaw=yaw)

    tier_heights = compute_tier_heights(grammar, total_height)
    corner_w = catalog_map[trims.corner]["width"]
    door_w, door_h = catalog_map[trims.entrance_door]["width"], catalog_map[trims.entrance_door]["height"]

    tiers_meta, valid_tier_objs, z_cursor = [], [], 0.0
    wwr_dir_samples: Dict[str, List] = {"N": [], "S": [], "E": [], "W": []}

    def _append_tier_entry(
        t_poly: Polygon,
        tier: Any,
        orig_idx: int,
        z0: float,
        t_h: float,
        inset_val: float,
        zone_mat_key: Optional[str] = None,
        zone_id: Optional[str] = None,
        allow_entrance_tags: bool = True,
    ) -> None:
        coords = list(t_poly.exterior.coords)[:-1]
        tags = infer_edge_tags(coords, preferred_entrance_side=preferred_entrance_side if allow_entrance_tags else None)
        n_floors = max(1, int(round(t_h / tier.floor_height_m)))
        actual_fh = t_h / n_floors
        real_t_idx = len(tiers_meta)

        edges_meta = []
        for i in range(len(coords)):
            p0, p1 = np.array(coords[i], dtype=float), np.array(coords[(i + 1) % len(coords)], dtype=float)
            vec = p1 - p0
            elen = float(np.linalg.norm(vec))
            if elen < 0.25:
                continue
            yaw, edir = math.atan2(vec[1], vec[0]), vec / elen
            out_n = np.array([edir[1], -edir[0]])
            cdir = get_compass_dir(out_n)
            inner_len = elen - corner_w
            is_main = tags[i] == "main_street"
            raw_rhythm = tier.main_rhythm if is_main else tier.side_rhythm

            eff_rhythm, eff_wwr, wwr_lim, needs_ss, was_adj = adapt_rhythm_for_wwr(raw_rhythm, cdir, btype, czone, catalog_map)
            if real_t_idx > 0 or n_floors > 1 or btype in ("residential", "industrial"):
                wwr_dir_samples[cdir].append((eff_wwr, wwr_lim))
            if was_adj:
                audit["wwr_adjusted_edges"] += 1
            if needs_ss:
                audit["sunshade_triggered_edges"] += 1

            bay_seams = compute_segment_seams(corner_w * 0.5, inner_len, eff_rhythm, catalog_map) if inner_len > 0.15 else [elen * 0.5]
            solid_piers = sorted(set(
                [round(max(0.28, corner_w * 0.5 + 0.04), 3), round(min(elen - 0.28, elen - corner_w * 0.5 - 0.04), 3)]
                + [round(s, 3) for s in bay_seams if 0.28 <= s <= elen - 0.28]
            ))
            c_depth = float(getattr(tier, "corridor_depth_m", 0.0) or 0.0)
            is_corr = _edge_matches_corridor(tier, is_main, cdir) and (elen >= 4.0)
            edges_meta.append({
                "edge_idx": i, "p0": p0, "p1": p1, "edir": edir, "elen": elen,
                "yaw": yaw, "out_n": out_n, "compass": cdir, "is_main": is_main,
                "is_fire_rescue_side": is_main, "raw_rhythm": raw_rhythm, "eff_rhythm": eff_rhythm,
                "eff_wwr": eff_wwr, "wwr_limit": wwr_lim, "needs_sunshade": needs_ss,
                "has_balcony": any("balcony" in m for m in eff_rhythm),
                "is_corridor": is_corr,
                "corridor_depth_m": c_depth if is_corr else 0.0,
                "solid_piers": solid_piers, "bay_seams": bay_seams,
            })

        corr_cnt = sum(1 for em in edges_meta if em["is_corridor"])
        if corr_cnt > 0:
            audit["corridor_edges_cnt"] += corr_cnt
            audit["corridor_tiers"].append(tier.tier_name)

        # Compute core polygon recessed inward along any corridor edges
        core_poly = t_poly
        for em in edges_meta:
            if em["is_corridor"]:
                cd = em["corridor_depth_m"]
                strip = make_outward_box_2d(em["p0"], em["edir"], em["out_n"], em["elen"] * 0.5, em["elen"] + 0.02, -cd - 0.02, 0.05)
                diff = core_poly.difference(strip)
                if not diff.is_empty:
                    if diff.geom_type == "MultiPolygon":
                        diff = max(diff.geoms, key=lambda g: g.area)
                    if diff.area >= 4.0:
                        core_poly = orient(diff, sign=1.0)

        tiers_meta.append({
            "tier_idx": real_t_idx, "orig_idx": orig_idx, "z0": z0, "z1": z0 + t_h,
            "inset_m": inset_val, "poly": t_poly, "core_poly": core_poly, "n_floors": n_floors, "actual_fh": actual_fh,
            "floor_zs": [z0 + f * actual_fh for f in range(n_floors + 1)], "edges": edges_meta,
            "zone_mat_key": zone_mat_key, "zone_id": zone_id,
        })
        valid_tier_objs.append(tier)

    if use_zoned and slice_plan is not None:
        g_tiers = list(grammar.tiers)
        podium_tier = g_tiers[0]
        body_tier = g_tiers[min(1, len(g_tiers) - 1)]
        crown_tier = g_tiers[-1]
        podium_h_ref = float(podium_tier.fixed_height_m) if podium_tier.fixed_height_m > 0.1 else float(podium_tier.floor_height_m)

        for sl in slice_plan["slices"]:
            sl_z0, sl_z1 = float(sl["z0"]), float(sl["z1"])
            sl_h = sl_z1 - sl_z0
            if sl_h < 2.2:
                continue

            # 首层切片若足够高，则拆分为裙房/底层 + 标准层；上层切片直接使用主体/顶冠文法
            if sl["slice_idx"] == 0 and len(g_tiers) >= 2 and sl_h >= podium_h_ref + 2.4:
                bands = [
                    (0.0, podium_h_ref, podium_tier, 0, True),
                    (podium_h_ref, sl_z1, body_tier, min(1, len(g_tiers) - 1), False),
                ]
            elif sl["slice_idx"] == 0:
                bands = [(0.0, sl_z1, podium_tier, 0, True)]
            else:
                use_t = crown_tier if (sl_z1 >= slice_plan["max_height"] - 0.1 and len(g_tiers) >= 3) else body_tier
                use_oi = (len(g_tiers) - 1) if use_t is crown_tier else min(1, len(g_tiers) - 1)
                bands = [(sl_z0, sl_z1, use_t, use_oi, False)]

            for bz0, bz1, t_obj, orig_i, is_ground_band in bands:
                bh = bz1 - bz0
                if bh < 2.2:
                    continue
                for comp in sl["components"]:
                    z_mkey = None
                    c_hex = comp.get("color_hex", "")
                    c_mid = comp.get("mat_id", "auto")
                    if (c_mid and c_mid != "auto") or c_hex:
                        use_id = c_mid if (c_mid and c_mid != "auto") else mat_bundle["meta"]["wall_mat_id"]
                        use_hex = c_hex or mspec.base_color_hex
                        zm_key = f"zone_{len(tiers_meta)}"
                        z_mat, z_uv, _ = mat_lib.resolve_pbr_material(
                            use_id, base_hex=use_hex, sec_hex=darken_hex(use_hex, 0.80),
                            pattern_scale=mspec.pattern_scale, mottle=mspec.mottle_strength,
                            weathering=float(getattr(mspec, "weathering_strength", 0.25)),
                            metallic=mspec.metallic, roughness=mspec.roughness_base,
                            tint_strength=float(getattr(mspec, "tint_strength", 0.38)),
                            size=512, seed=seed + 50 + len(tiers_meta), cap_metal=True,
                        )
                        tier_primary_mats[zm_key] = (z_mat, z_uv)
                        z_mkey = zm_key
                    _append_tier_entry(
                        comp["poly"], t_obj, orig_i, bz0, bh, inset_val=0.0,
                        zone_mat_key=z_mkey, zone_id=comp.get("zone_id"),
                        allow_entrance_tags=is_ground_band,
                    )
        z_cursor = float(slice_plan["max_height"])
    else:
        for t_idx, (tier, t_h) in enumerate(zip(grammar.tiers, tier_heights)):
            if t_h < 2.2:
                continue
            t_poly = orient(safe_buffer_polygon(base_poly, tier.inset_m), sign=1.0)
            _append_tier_entry(t_poly, tier, t_idx, z_cursor, t_h, inset_val=tier.inset_m)
            z_cursor += t_h

    for d_k, vals in wwr_dir_samples.items():
        if vals:
            audit["wwr_by_dir"][d_k] = f"{np.mean([v[0] for v in vals]):.2f}(≤{vals[0][1]:.2f})"

    refuge_floor_set = set()
    if z_cursor > 100.0 and "bay_refuge_louver_01" in catalog_map:
        all_fl_records = [
            (tm["tier_idx"], f, tm["floor_zs"][f])
            for tm in tiers_meta for f in range(tm["n_floors"])
            if not (tm["tier_idx"] == 0 and f == 0)
        ]
        n_refuge = max(1, math.ceil(z_cursor / 48.0) - 1)
        prev_z = 0.0
        for k in range(1, n_refuge + 1):
            target_z = min(prev_z + 48.0, z_cursor * (k / (n_refuge + 1)))
            cands = [r for r in all_fl_records if prev_z + 12.0 <= r[2] <= prev_z + 49.5]
            if cands:
                pick = min(cands, key=lambda r: abs(r[2] - target_z))
                refuge_floor_set.add((pick[0], pick[1]))
                prev_z = pick[2]
                audit["refuge_floors_z"].append(round(pick[2], 1))

    occ = SpatialOccupancy3D()
    ground_slots: Dict[int, List[Dict[str, Any]]] = {}
    reserved_stairs: List[Dict[str, Any]] = []

    if tiers_meta:
        t0, tier0_obj = tiers_meta[0], valid_tier_objs[0]
        fh0 = t0["actual_fh"]
        for e in t0["edges"]:
            if e["is_main"]:
                audit["main_entrance_compass"] = e["compass"]
            inner_len = e["elen"] - corner_w
            if tier0_obj.place_entrance and e["is_main"] and inner_len >= door_w + 1.2:
                sc = e["elen"] * 0.5
                s0, s1 = sc - door_w * 0.5, sc + door_w * 0.5
                ground_slots.setdefault(e["edge_idx"], []).append({"s0": s0, "s1": s1, "kind": "main_entrance", "dw": door_w, "dh": fh0})
                sp = make_outward_box_2d(e["p0"], e["edir"], e["out_n"], sc, door_w + 0.4, -0.35, 2.35)
                cp = make_outward_box_2d(e["p0"], e["edir"], e["out_n"], sc, door_w + 1.2, 0.15, 3.40)
                occ.register(sp, 0.0, fh0, "main_entrance", cp)

        if layout is not None:
            for ent in layout.extra_entrances:
                is_g = ent.entrance_type == "garage_loading_gate"
                placed = False
                ranked = rank_edges_by_dir(t0["edges"], ent.edge_dir, exclude_fire_rescue=(is_high_rise and is_g))
                if is_high_rise and is_g:
                    raw_top = rank_edges_by_dir(t0["edges"], ent.edge_dir, exclude_fire_rescue=False)
                    if raw_top and raw_top[0].get("is_fire_rescue_side", False):
                        audit["garage_rerouted_from_rescue"] += 1
                for e in ranked:
                    elen = e["elen"]
                    if is_g:
                        g_sub, dw, dh = resolve_garage_dims(ent, fh0, btype, total_height, elen)
                    else:
                        g_sub = "none"
                        dw = 3.6 if ent.entrance_type == "office_secondary_lobby" else 3.0
                        dh = min(4.2 if ent.entrance_type == "office_secondary_lobby" else 3.6, fh0)
                    depth = 1.65
                    if elen < dw + corner_w + 1.0:
                        continue
                    s_pref = elen * ent.along_ratio
                    lo, hi = corner_w * 0.5 + dw * 0.5 + 0.35, elen - corner_w * 0.5 - dw * 0.5 - 0.35
                    if lo > hi:
                        continue
                    cands = sorted(set([round(max(lo, min(hi, s_pref)), 2)] + [round(v, 2) for v in np.linspace(lo, hi, max(3, int((hi - lo) / 0.8) + 1))]), key=lambda s: abs(s - s_pref))
                    for sc in cands:
                        s0, s1 = sc - dw * 0.5, sc + dw * 0.5
                        if any(not (s1 + 0.50 <= sl["s0"] or s0 - 0.50 >= sl["s1"]) for sl in ground_slots.get(e["edge_idx"], [])):
                            continue
                        if not check_3d_wall_fit(tiers_meta, e, sc, dw, depth, 0.0, dh, end_margin=corner_w * 0.5 + 0.30, lat_clear=0.45):
                            continue
                        sp = make_outward_box_2d(e["p0"], e["edir"], e["out_n"], sc, dw + 0.2, -0.35, depth)
                        cp = make_outward_box_2d(e["p0"], e["edir"], e["out_n"], sc, dw + 1.0, 0.15, 2.80)
                        if not occ.can_place(sp, 0.0, dh, cp):
                            continue
                        ground_slots.setdefault(e["edge_idx"], []).append({
                            "s0": s0, "s1": s1, "kind": ent.entrance_type, "dw": dw, "dh": dh, "garage_sub": g_sub
                        })
                        occ.register(sp, 0.0, fh0, ent.entrance_type, cp)
                        if is_g:
                            audit["garage_gates"].append(f"{g_sub}({dw:.1f}×{dh:.1f}m@{e['compass']})")
                        placed = True
                        break
                    if placed:
                        break

            for att in layout.facade_attachments:
                if att.attachment_type != "exterior_staircase":
                    continue
                base_inset = t0["inset_m"]
                cont_tiers = []
                for t in tiers_meta:
                    if abs(t["inset_m"] - base_inset) <= 0.25:
                        cont_tiers.append(t)
                    else:
                        break
                all_zs = [0.0]
                for t in cont_tiers:
                    for zf in t["floor_zs"][1:]:
                        if zf <= min(z_cursor * att.height_ratio, 26.0) + 0.15:
                            all_zs.append(zf)
                if len(all_zs) < 2:
                    continue
                st_spec = compute_stair_spec(all_zs)
                stair_top, sw, st_depth = all_zs[-1], st_spec["sw"], st_spec["st_depth"]
                placed = False
                for edge in rank_edges_by_dir(t0["edges"], att.edge_dir, avoid_balcony=True):
                    elen = edge["elen"]
                    if elen < sw + 1.4:
                        continue
                    s_pref = elen * att.along_ratio
                    lo, hi = sw * 0.5 + 0.6, elen - sw * 0.5 - 0.6
                    cands = sorted(set([round(max(lo, min(hi, s_pref)), 2)] + [round(v, 2) for v in np.linspace(lo, hi, max(3, int((hi - lo) / 0.9) + 1))]), key=lambda s: abs(s - s_pref))
                    for s in cands:
                        if not check_3d_wall_fit(tiers_meta, edge, s, sw + 0.2, st_depth, 0.0, stair_top + 1.15, end_margin=0.55, lat_clear=0.55):
                            continue
                        sp = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], s, sw + 0.3, 0.12, st_depth)
                        if not occ.can_place(sp, 0.0, stair_top + 1.20):
                            continue
                        st_wall_box = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], s, sw, -0.05, st_depth)
                        fire_zone_2d = st_wall_box.buffer(2.0, join_style=1)
                        conflict_door = False
                        for oe in t0["edges"]:
                            o_ivs = extract_1d_intervals_on_edge(oe["p0"], oe["p1"], fire_zone_2d, 0.0, oe["elen"])
                            for a, b in o_ivs:
                                for sl in ground_slots.get(oe["edge_idx"], []):
                                    if not (b <= sl["s0"] + 0.05 or a >= sl["s1"] - 0.05):
                                        conflict_door = True
                                        break
                        if conflict_door:
                            continue
                        occ.register(sp, 0.0, stair_top + 1.20, "exterior_staircase")
                        occ.register_no_opening_zone(fire_zone_2d, 0.0, stair_top + 2.0, "stair_2m_fire_sep")
                        reserved_stairs.append({"edge": edge, "s": s, "all_zs": all_zs, "spec": st_spec})
                        audit["stair_2m_fire_zones"] += 1
                        placed = True
                        break
                    if placed:
                        break

    global_floor_idx = 0
    for tm, tier in zip(tiers_meta, valid_tier_objs):
        t_idx = tm["tier_idx"]
        t_key = f"tier_{tm['orig_idx']}"
        z_mkey = tm.get("zone_mat_key")
        if z_mkey and z_mkey in tier_primary_mats:
            active_mat_key[0] = z_mkey
        else:
            active_mat_key[0] = t_key if t_key in tier_primary_mats else ("podium" if t_idx == 0 else "wall")
        t_h = tm["z1"] - tm["z0"]
        actual_fh = tm["actual_fh"]

        corr_edge_idxs = {em["edge_idx"] for em in tm["edges"] if em.get("is_corridor")}
        n_edges_t = len(tm["edges"])
        col_spacing_t = float(getattr(tier, "corridor_column_spacing_m", 3.6) or 3.6)
        corr_rail_t = bool(getattr(tier, "corridor_railing", True))
        corr_open_ends_t = bool(getattr(tier, "corridor_open_ends", True))

        for f in range(tm["n_floors"]):
            zf = tm["z0"] + f * actual_fh
            is_refuge = (t_idx, f) in refuge_floor_set
            for ei_pos, e in enumerate(tm["edges"]):
                i, p0, edir, elen, yaw = e["edge_idx"], e["p0"], e["edir"], e["elen"], e["yaw"]
                is_corr = bool(e.get("is_corridor", False))
                cd = float(e.get("corridor_depth_m", 0.0) or 0.0)

                prev_e = tm["edges"][(ei_pos - 1) % n_edges_t]
                next_e = tm["edges"][(ei_pos + 1) % n_edges_t]
                prev_is_corr = bool(prev_e.get("is_corridor", False))
                next_is_corr = bool(next_e.get("is_corridor", False))
                prev_cd = float(prev_e.get("corridor_depth_m", 0.0) or 0.0) if prev_is_corr else 0.0
                next_cd = float(next_e.get("corridor_depth_m", 0.0) or 0.0) if next_is_corr else 0.0

                s_start = max(corner_w * 0.5, prev_cd)
                s_end = min(elen - corner_w * 0.5, elen - next_cd)
                eff_inner_len = max(0.0, s_end - s_start)

                if is_corr:
                    e_wall = dict(e)
                    e_wall["p0"] = e["p0"] - e["out_n"] * cd
                    e_wall["p1"] = e["p1"] - e["out_n"] * cd
                else:
                    place(trims.corner, [p0[0], p0[1], zf], yaw, 1.0, 1.0, actual_fh)
                    e_wall = e
                    # Fill adjacent corridor end-zones with solid wall so NO side window intrudes into the corridor
                    if prev_cd > 0.15:
                        mid_s = p0 + edir * (prev_cd * 0.5)
                        place(trims.filler, [mid_s[0], mid_s[1], zf], yaw, prev_cd, 1.0, actual_fh)
                    if next_cd > 0.15:
                        mid_e = p0 + edir * (elen - next_cd * 0.5)
                        place(trims.filler, [mid_e[0], mid_e[1], zf], yaw, next_cd, 1.0, actual_fh)
                p0_w = e_wall["p0"]

                # Clean corner post at recessed inner corner where two corridor edges meet
                if is_corr and prev_is_corr and prev_cd > 0.15:
                    ic_pt = p0_w + edir * prev_cd
                    place(trims.corner, [ic_pt[0], ic_pt[1], zf], yaw, 0.72, 0.72, actual_fh)

                if eff_inner_len <= 0.15:
                    if is_corr:
                        build_corridor_edge_shell(
                            e, zf, actual_fh, cd, col_spacing_t, corr_rail_t,
                            cap_start=False, cap_end=False, door_clear_slots=None,
                        )
                    continue

                floor_slots = []
                if t_idx == 0 and f == 0 and ground_slots.get(i):
                    for raw_sl in ground_slots[i]:
                        sl_copy = dict(raw_sl)
                        sw_sl = sl_copy["s1"] - sl_copy["s0"]
                        if sw_sl <= eff_inner_len:
                            sc_orig = 0.5 * (sl_copy["s0"] + sl_copy["s1"])
                            sc_clamped = max(s_start + sw_sl * 0.5, min(s_end - sw_sl * 0.5, sc_orig))
                            sl_copy["s0"] = sc_clamped - sw_sl * 0.5
                            sl_copy["s1"] = sc_clamped + sw_sl * 0.5
                            floor_slots.append(sl_copy)
                no_open_ivs = occ.get_no_opening_intervals(p0, e["p1"], zf, zf + actual_fh, s_start, s_end)
                for a, b in no_open_ivs:
                    floor_slots.append({"s0": a, "s1": b, "kind": "firewall_no_opening"})

                if is_corr:
                    # Non-corridor neighbor already fills the exact side return wall seamlessly with trims.filler;
                    # only add explicit end-cap here if corridor_open_ends=False on a wrap-around corner.
                    cap_start = (not corr_open_ends_t) and prev_is_corr
                    cap_end = (not corr_open_ends_t) and next_is_corr
                    build_corridor_edge_shell(
                        e, zf, actual_fh, cd, col_spacing_t, corr_rail_t, cap_start, cap_end,
                        door_clear_slots=floor_slots if (t_idx == 0 and f == 0) else None,
                    )

                rhythm_use = ["bay_refuge_louver_01"] if is_refuge else (
                    e["raw_rhythm"] if (t_idx == 0 and f == 0 and btype == "public") else e["eff_rhythm"]
                )
                rescue_tracker: Dict[str, Any] = {}

                if floor_slots:
                    for sl in floor_slots:
                        sc = (sl["s0"] + sl["s1"]) * 0.5
                        pt = p0_w + edir * sc
                        if sl["kind"] == "firewall_no_opening":
                            place(trims.filler, [pt[0], pt[1], zf], yaw, sl["s1"] - sl["s0"], 1.0, actual_fh)
                        elif sl["kind"] == "main_entrance":
                            if is_corr:
                                elev = 0.22
                                audit["entrance_aprons"].append({"elev": elev, "n_steps": 0, "divider_handrails": 0, "ramp_slope": "corridor_flush", "ramp_w": sl["dw"], "ok": True})
                            else:
                                apron_res = build_compliant_entrance_apron(
                                    add_aux_mesh, tiers_meta, e, occ, sc, sl["dw"], [pt[0], pt[1], zf], yaw, c_conc, c_dark, is_main=True
                                )
                                audit["entrance_aprons"].append(apron_res)
                                elev = apron_res["elev"]
                            use_dh = min(actual_fh - elev, door_h * 1.10)
                            place(trims.entrance_door, [pt[0], pt[1], zf + elev], yaw, 1.0, 1.0, use_dh / door_h)
                            if (actual_fh - elev) - use_dh > 0.12:
                                place(trims.filler, [pt[0], pt[1], zf + elev + use_dh], yaw, sl["dw"], 1.0, (actual_fh - elev) - use_dh)
                        else:
                            if sl["kind"] != "garage_loading_gate":
                                if is_corr:
                                    elev = 0.22
                                    audit["entrance_aprons"].append({"elev": elev, "n_steps": 0, "divider_handrails": 0, "ramp_slope": "corridor_flush", "ramp_w": sl["dw"], "ok": True})
                                else:
                                    apron_res = build_compliant_entrance_apron(
                                        add_aux_mesh, tiers_meta, e, occ, sc, sl["dw"], [pt[0], pt[1], zf], yaw, c_conc, c_dark, is_main=False
                                    )
                                    audit["entrance_aprons"].append(apron_res)
                                    elev = apron_res["elev"]
                                use_dh = min(actual_fh - elev, sl["dh"])
                                build_extra_door_meshes(add_aux_mesh, sl["kind"], sl["dw"], use_dh, [pt[0], pt[1], zf + elev], yaw, c_conc, c_dark, c_accent, c_glass)
                                if (actual_fh - elev) - use_dh > 0.12:
                                    place(trims.filler, [pt[0], pt[1], zf + elev + use_dh], yaw, sl["dw"], 1.0, (actual_fh - elev) - use_dh)
                            else:
                                build_extra_door_meshes(add_aux_mesh, sl["kind"], sl["dw"], sl["dh"], [pt[0], pt[1], zf], yaw, c_conc, c_dark, c_accent, c_glass, garage_sub=sl.get("garage_sub", "single_car"))
                                if actual_fh - sl["dh"] > 0.12:
                                    place(trims.filler, [pt[0], pt[1], zf + sl["dh"]], yaw, sl["dw"], 1.0, actual_fh - sl["dh"])

                    for seg_a, seg_b in split_wall_around_slots(s_start, s_end, floor_slots):
                        tile_segment_rhythm(e_wall, seg_a, seg_b - seg_a, zf, actual_fh, rhythm_use, 0 if (t_idx == 0 and f == 0) else tier.pilaster_every_n, global_floor_idx, is_refuge, rescue_tracker)
                else:
                    tile_segment_rhythm(e_wall, s_start, eff_inner_len, zf, actual_fh, rhythm_use, 0 if is_refuge else tier.pilaster_every_n, global_floor_idx, is_refuge, rescue_tracker)

            if is_refuge:
                add_ring_trim(tm["poly"], zf, trims.belt_course)
                add_ring_trim(tm["poly"], zf + actual_fh, trims.belt_course)
            global_floor_idx += 1

        if not build_interior:
            core_h = max(0.2, t_h - 0.24) if use_zoned else t_h
            add_core(tm.get("core_poly", tm["poly"]), tm["z0"], core_h, tag=f"t{tm['tier_idx']}")
        if not use_zoned:
            is_last = tm["tier_idx"] == len(tiers_meta) - 1
            next_insets = (not is_last) and (tiers_meta[tm["tier_idx"] + 1]["inset_m"] > tm["inset_m"] + 0.4)
            roof_kind = getattr(layout, "roof_type", "flat_modern") if layout is not None else "flat_modern"
            req_parapet_h = 1.12 if tm["z1"] >= 24.0 else 1.06
            if is_last:
                if roof_kind == "flat_modern":
                    add_ring_trim(tm["poly"], tm["z1"], trims.roof_edge, min_height=req_parapet_h)
                elif roof_kind != "villa_open_terrace":
                    add_ring_trim(tm["poly"], tm["z1"] - 0.22, trims.belt_course)
            elif next_insets:
                add_ring_trim(tm["poly"], tm["z1"], trims.roof_edge, min_height=req_parapet_h)
            elif tier.add_top_belt:
                add_ring_trim(tm["poly"], tm["z1"], trims.belt_course)
        elif tier.add_top_belt and tm["z0"] < 0.1 and tm["z1"] < z_cursor - 0.1:
            add_ring_trim(tm["poly"], tm["z1"], trims.belt_course)

    if use_zoned and slice_plan is not None:
        default_roof_kind = getattr(layout, "roof_type", "flat_modern") if layout is not None else "flat_modern"
        for rf in slice_plan["roofs"]:
            add_roof_slab(rf["poly"], rf["z"], tag=f"r{rf['roof_idx']}")
            eff_rk = rf.get("roof_type") or default_roof_kind
            req_parapet_h = 1.12 if rf["z"] >= 24.0 else 1.06
            if eff_rk == "flat_modern":
                add_segments_trim(rf["exposed_edges"], rf["z"], trims.roof_edge, min_height=req_parapet_h)
            elif eff_rk != "villa_open_terrace":
                add_segments_trim(rf["exposed_edges"], rf["z"] - 0.22, trims.belt_course)
        for sf in slice_plan.get("soffits", []):
            add_soffit_deck(sf["poly"], sf["z"], sf["exposed_edges"])

    if build_interior and tiers_meta:
        int_plan = getattr(layout, "interior_layout", None) if layout is not None else None
        int_stats = build_building_interior(
            master_scene, building_id, tiers_meta,
            mat_bundle=mat_bundle, include_elevator=include_elevator,
            glass_alpha=eff_glass_alpha, interior_plan=int_plan,
            building_type=btype, place_furniture=place_furniture,
            zoned_volumes=slice_plan.get("disjoint_volumes") if (use_zoned and slice_plan) else None,
        )
        audit["interior"] = int_stats
        total_fl = (
            len({round(zf, 2) for tm in tiers_meta for zf in tm["floor_zs"][:-1]})
            if use_zoned
            else sum(tm["n_floors"] for tm in tiers_meta)
        )
        audit["interior_review"] = review_interior_layout(
            int_stats, total_height=z_cursor, total_floors=total_fl, building_type=btype
        )

    return {
        "tiers": tiers_meta, "occupancy": occ, "corner_w": corner_w,
        "actual_total_height": z_cursor, "reserved_stairs": reserved_stairs,
        "refuge_floor_set": refuge_floor_set, "audit": audit, "mat_bundle": mat_bundle,
        "is_zoned_height": use_zoned,
        "zoned_roofs": slice_plan["roofs"] if slice_plan is not None else None,
    }


def apply_functional_layout(
    master_scene: trimesh.Scene,
    building_id: str,
    footprint_xy: Sequence[Sequence[float]],
    total_height: float,
    grammar: Any,
    layout: FunctionalLayoutPlan,
    mat_lib: MaterialLibrary,
    shell_meta: Optional[Dict[str, Any]] = None,
    plausibility_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if shell_meta is None or not shell_meta["tiers"]:
        return {}
    tiers_meta = shell_meta["tiers"]
    occ: SpatialOccupancy3D = shell_meta["occupancy"]
    actual_total_h = shell_meta["actual_total_height"]
    refuge_floor_set = shell_meta.get("refuge_floor_set", set())
    audit = shell_meta["audit"]
    btype = getattr(grammar, "building_type", "public")
    czone = getattr(grammar, "climate_zone", "hot_summer_cold_winter")

    if plausibility_ctx is None:
        tiers_dump = [t.model_dump() for t in grammar.tiers]
        plausibility_ctx = compute_building_program_metrics(
            footprint_xy, actual_total_h, tiers_dump, btype, czone,
            hvac_intensity=getattr(layout, "hvac_intensity", "auto"),
            solar_coverage=getattr(layout, "solar_coverage", "auto"),
            ac_density=getattr(layout, "ac_density", "auto"),
        )
        plausibility_ctx["plausibility_fixes"] = []

    audit.setdefault("ac_columns_placed", 0)
    audit.setdefault("ac_dirs_used", [])
    audit.setdefault("hvac_units_placed", 0)
    audit.setdefault("hvac_farms_desc", [])
    audit.setdefault("hvac_has_screen", False)
    audit.setdefault("penthouse_dims", None)
    audit.setdefault("solar_groups_placed", 0)
    audit.setdefault("roof_occ_ratio", 0.0)

    mat_bundle = shell_meta.get("mat_bundle")
    cnt = [0]

    def add_mesh(m, rgba, met=0.1, rough=0.6, pos=None, yaw=0.0):
        if abs(yaw) > 1e-5:
            m.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
        if pos is not None:
            m.apply_translation(pos)
        sem_mat, sem_uv = MaterialLibrary.match_semantic_material(rgba, mat_bundle)
        if sem_mat is None and mat_bundle and rgba is not None and not isinstance(rgba, trimesh.visual.material.Material):
            if np.linalg.norm(np.array(rgba[:3]) - hex_to_rgb01(grammar.material_spec.accent_color_hex)) < 0.05:
                sem_mat, sem_uv = mat_bundle["accent"]
            elif np.linalg.norm(np.array(rgba[:3]) - hex_to_rgb01(grammar.material_spec.glass_tint_hex)) < 0.05:
                sem_mat, sem_uv = mat_bundle["glass"]
        uv = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=sem_uv)
        mat = sem_mat if sem_mat is not None else trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, metallicFactor=met, roughnessFactor=rough)
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        cnt[0] += 1
        k = f"{building_id}_func_{cnt[0]}"
        master_scene.geometry[k] = m
        master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

    def box(ext, local_c, rgba, met=0.1, rough=0.6, anchor=None, yaw=0.0):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(local_c)
        add_mesh(m, rgba, met, rough, anchor, yaw)

    c_dark, c_steel, c_conc = [0.22, 0.24, 0.28, 1.0], [0.55, 0.58, 0.62, 1.0], [0.80, 0.79, 0.76, 1.0]
    c_glass = list(hex_to_rgb01(grammar.material_spec.glass_tint_hex)) + [1.0]
    c_accent = list(hex_to_rgb01(grammar.material_spec.accent_color_hex)) + [1.0]
    t0 = tiers_meta[0]

    for st in shell_meta.get("reserved_stairs", []):
        e = st["edge"]
        pt2d = e["p0"] + e["edir"] * st["s"]
        sm = build_ergonomic_staircase(add_mesh, st["all_zs"], st["spec"], [pt2d[0], pt2d[1], 0.0], e["yaw"], c_dark, c_steel)
        audit["stair_metrics"].append(sm)

    def _build_thin_display_screen(att_obj: Any, reg_label: str) -> None:
        if btype == "residential":
            return
        target_z = max(3.6, min(actual_total_h - 2.4, actual_total_h * att_obj.height_ratio))
        ranked_tiers = sorted(tiers_meta, key=lambda t: (0 if (t["z1"] - t["z0"]) >= 4.0 else 1, 0.0 if (t["z0"] <= target_z <= t["z1"]) else min(abs(target_z - t["z0"]), abs(target_z - t["z1"]))))
        led_screen_mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.07, 0.16, 0.28, 1.0],
            emissiveFactor=[0.12, 0.28, 0.48],
            metallicFactor=0.20, roughnessFactor=0.18,
            alphaMode="OPAQUE",
        )
        bezel_mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.11, 0.13, 0.16, 1.0],
            metallicFactor=0.55, roughnessFactor=0.30,
            alphaMode="OPAQUE",
        )
        for t in ranked_tiers:
            th = t["z1"] - t["z0"]
            if th < 3.2:
                continue
            for edge in rank_edges_by_dir(t["edges"], att_obj.edge_dir, avoid_balcony=True):
                elen = edge["elen"]
                if elen < 5.0:
                    continue
                scr_w = min(elen * 0.56, max(2.8, elen * 0.42))
                scr_h = min(th * 0.62, max(1.8, scr_w * 0.56))
                z_min = max(2.80, t["z0"] + 0.35, min(t["z1"] - scr_h - 0.30, target_z - scr_h * 0.5))
                z_max = z_min + scr_h
                if z_max > t["z1"] - 0.20:
                    continue
                zc = 0.5 * (z_min + z_max)
                s_pref = elen * att_obj.along_ratio
                lo_s, hi_s = scr_w * 0.5 + 0.65, elen - scr_w * 0.5 - 0.65
                if lo_s > hi_s:
                    continue
                sc = max(lo_s, min(hi_s, s_pref))
                if not check_3d_wall_fit(tiers_meta, edge, sc, scr_w, 0.80, z_min, z_max, end_margin=0.45, lat_clear=0.25):
                    continue
                sp = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], sc, scr_w + 0.15, 0.08, 0.80)
                if not occ.can_place(sp, z_min, z_max):
                    continue
                pt2d = edge["p0"] + edge["edir"] * sc
                anchor, yaw = [pt2d[0], pt2d[1], zc], edge["yaw"]
                # Offset clearly outside pilasters/sills/fins (no clipping or z-fighting!)
                m_bz = trimesh.creation.box(extents=[scr_w, 0.10, scr_h])
                m_bz.apply_translation([0, -0.62, 0])
                add_mesh(m_bz, bezel_mat, 0.55, 0.30, anchor, yaw)
                m_sc = trimesh.creation.box(extents=[scr_w - 0.22, 0.04, scr_h - 0.22])
                m_sc.apply_translation([0, -0.68, 0])
                add_mesh(m_sc, led_screen_mat, 0.20, 0.18, anchor, yaw)
                for sx in (-scr_w * 0.32, scr_w * 0.32):
                    for sz in (-scr_h * 0.26, scr_h * 0.26):
                        box([0.08, 0.56, 0.08], [sx, -0.29, sz], c_dark, 0.5, 0.35, anchor, yaw)
                occ.register(sp, z_min, z_max, reg_label)
                return

    priority_order = {"cantilever_glass_box": 1, "sunshade_canopy_strip": 2, "facade_display_screen": 3, "vertical_signboard": 3, "ac_louver_unit": 4}
    ac_array_done = False
    for att in sorted(layout.facade_attachments, key=lambda a: priority_order.get(a.attachment_type, 9)):
        if att.attachment_type == "exterior_staircase":
            continue
        elif att.attachment_type in ("cantilever_glass_box", "facade_display_screen"):
            _build_thin_display_screen(att, att.attachment_type)

        elif att.attachment_type == "vertical_signboard":
            # Slimmer profile, scaled proportionally to wall width/height, with dedicated OPAQUE display panel (never window glass)
            target_z = max(4.2, min(actual_total_h - 3.0, actual_total_h * att.height_ratio))
            ranked_tiers = sorted(tiers_meta, key=lambda t: (0 if (t["z1"] - t["z0"]) >= 4.0 else 1, 0.0 if (t["z0"] <= target_z <= t["z1"]) else min(abs(target_z - t["z0"]), abs(target_z - t["z1"]))))
            sign_panel_mat = trimesh.visual.material.PBRMaterial(
                baseColorFactor=[0.95, 0.78, 0.28, 1.0],
                emissiveFactor=[0.22, 0.16, 0.04],
                metallicFactor=0.10, roughnessFactor=0.22,
                alphaMode="OPAQUE",
            )
            placed = False
            for t in ranked_tiers:
                th = t["z1"] - t["z0"]
                if th < 3.4:
                    continue
                sh = min(9.0, max(2.8, th * 0.68), actual_total_h * 0.30)
                z_min = max(2.60, t["z0"] + 0.4, min(t["z1"] - sh - 0.3, target_z - sh * 0.5))
                z_max = min(t["z1"] - 0.2, z_min + sh)
                if z_max - z_min < 2.2:
                    continue
                sh, zc = z_max - z_min, (z_min + z_max) * 0.5
                for edge in rank_edges_by_dir(t["edges"], att.edge_dir):
                    sw = min(2.0, max(0.95, edge["elen"] * 0.09))
                    s_pref = edge["elen"] * att.along_ratio
                    for s in sorted(edge["solid_piers"], key=lambda s: abs(s - s_pref)):
                        if not check_3d_wall_fit(tiers_meta, edge, s, 0.16, sw + 0.45, z_min, z_max, end_margin=0.15, lat_clear=0.55):
                            continue
                        sp = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], s, 0.28, 0.12, sw + 0.45)
                        if not occ.can_place(sp, z_min, z_max):
                            continue
                        pt2d = edge["p0"] + edge["edir"] * s
                        anchor, yaw = [pt2d[0], pt2d[1], zc], edge["yaw"]
                        y_ctr = -(0.32 + sw * 0.5)
                        # Ultra-thin frame (0.10m) & opaque LED panel (0.12m proud of frame by 0.01m per side)
                        box([0.10, sw, sh], [0, y_ctr, 0], c_dark, 0.45, 0.32, anchor, yaw)
                        bm_scr = trimesh.creation.box(extents=[0.12, max(0.65, sw - 0.22), max(1.6, sh - 0.38)])
                        bm_scr.apply_translation([0, y_ctr, 0])
                        add_mesh(bm_scr, sign_panel_mat, 0.10, 0.22, anchor, yaw)
                        for sz in np.linspace(-sh * 0.36, sh * 0.36, max(2, int(round(sh / 2.6)) + 1)):
                            box([0.07, 0.36, 0.07], [0, -0.18, float(sz)], c_dark, 0.45, 0.35, anchor, yaw)
                        occ.register(sp, z_min, z_max, "vertical_signboard")
                        placed = True
                        break
                    if placed:
                        break
                if placed:
                    break

        elif att.attachment_type == "sunshade_canopy_strip":
            target_z = max(2.75, min(actual_total_h - 2.2, actual_total_h * att.height_ratio))
            ranked_tiers = sorted(tiers_meta, key=lambda t: 0.0 if (t["z0"] <= target_z <= t["z1"]) else min(abs(target_z - t["z0"]), abs(target_z - t["z1"])))
            placed = False
            for t in ranked_tiers:
                slab_zs = [z for z in t["floor_zs"][1:] if z >= 2.70 and z <= t["z1"] - 0.05] or ([t["z1"] - 0.25] if (t["z1"] - 0.25) >= 2.70 else [])
                if not slab_zs:
                    continue
                zc = min(slab_zs, key=lambda z: abs(z - target_z))
                for edge in rank_edges_by_dir(t["edges"], att.edge_dir, avoid_balcony=True):
                    elen = edge["elen"]
                    cw = min(9.2, max(3.2, elen * 0.55))
                    if elen < cw + 1.2:
                        continue
                    s_pref = elen * att.along_ratio
                    lo, hi = cw * 0.5 + 0.55, elen - cw * 0.5 - 0.55
                    cands = sorted(set([round(max(lo, min(hi, s_pref)), 2)] + [round(v, 2) for v in np.linspace(lo, hi, max(3, int((hi - lo) / 1.0) + 1))]), key=lambda s: abs(s - s_pref))
                    for s in cands:
                        if not check_3d_wall_fit(tiers_meta, edge, s, cw, 1.75, zc - 0.20, zc + 0.25, end_margin=0.50, lat_clear=0.45):
                            continue
                        sp = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], s, cw + 0.2, 0.10, 1.70)
                        if not occ.can_place(sp, zc - 0.22, zc + 0.28):
                            continue
                        pt2d = edge["p0"] + edge["edir"] * s
                        anchor, yaw = [pt2d[0], pt2d[1], zc], edge["yaw"]
                        box([cw, 1.60, 0.18], [0, -0.82, 0], c_dark, 0.35, 0.38, anchor, yaw)
                        for b in range(5):
                            box([cw - 0.2, 0.14, 0.06], [0, -0.32 - b * 0.28, -0.05], c_steel, 0.35, 0.4, anchor, yaw)
                        occ.register(sp, zc - 0.22, zc + 0.28, "sunshade_canopy_strip")
                        placed = True
                        break
                    if placed:
                        break
                if placed:
                    break

        elif att.attachment_type == "ac_louver_unit" and not ac_array_done:
            ac_array_done = True
            target_cols = max(2, int(plausibility_ctx.get("target_ac_per_floor", 3)))
            ac_w, ac_d, ac_h = 1.05, 0.52, 0.92
            max_cols_placed = 0
            dirs_used = set()
            for t in tiers_meta:
                valid_fs = [f for f in range(t["n_floors"]) if (t["floor_zs"][f] + 0.45) >= 2.55 and (t["tier_idx"], f) not in refuge_floor_set]
                if not valid_fs:
                    continue
                cand_edges = [e for e in t["edges"] if (not e["is_main"]) and (not e.get("has_balcony", False)) and e["elen"] >= 2.8]
                if not cand_edges:
                    cand_edges = [e for e in t["edges"] if (not e["is_main"]) and e["elen"] >= 2.8]
                cand_edges.sort(key=lambda e: (0 if e["compass"] == "N" else (1 if e["compass"] in ("E", "W") else 2), -e["elen"]))
                edge_pools = []
                for e in cand_edges:
                    raw_p = [s for s in e["solid_piers"] if 0.80 <= s <= e["elen"] - 0.80]
                    filtered = []
                    for s in raw_p:
                        if not filtered or abs(s - filtered[-1]) >= 2.30:
                            filtered.append(s)
                    if filtered:
                        order, lo_i, hi_i = [], 0, len(filtered) - 1
                        while lo_i <= hi_i:
                            order.append(filtered[lo_i])
                            if hi_i != lo_i:
                                order.append(filtered[hi_i])
                            lo_i += 1
                            hi_i -= 1
                        edge_pools.append((e, order))

                tier_cols_ok = 0
                idx_map = {e["edge_idx"]: 0 for e, _ in edge_pools}
                while tier_cols_ok < target_cols:
                    progressed = False
                    for e, piers in edge_pools:
                        if tier_cols_ok >= target_cols:
                            break
                        k = idx_map[e["edge_idx"]]
                        while k < len(piers):
                            s = piers[k]
                            k += 1
                            col_placed = 0
                            for f in valid_fs:
                                z_ac = t["floor_zs"][f] + 0.45
                                if not check_3d_wall_fit(tiers_meta, e, s, ac_w, ac_d, z_ac, z_ac + ac_h, end_margin=0.45, lat_clear=0.25):
                                    continue
                                sp = make_outward_box_2d(e["p0"], e["edir"], e["out_n"], s, ac_w + 0.15, 0.08, ac_d + 0.12)
                                if not occ.can_place(sp, z_ac, z_ac + ac_h):
                                    continue
                                pt2d = e["p0"] + e["edir"] * s
                                anchor, yaw = [pt2d[0], pt2d[1], z_ac], e["yaw"]
                                box([ac_w, ac_d, 0.08], [0, -ac_d / 2, 0.04], c_conc, 0.0, 0.82, anchor, yaw)
                                box([ac_w, ac_d, 0.06], [0, -ac_d / 2, ac_h - 0.03], c_accent, 0.35, 0.42, anchor, yaw)
                                box([0.06, ac_d, ac_h], [-ac_w / 2 + 0.03, -ac_d / 2, ac_h / 2], c_accent, 0.35, 0.42, anchor, yaw)
                                box([0.06, ac_d, ac_h], [ac_w / 2 - 0.03, -ac_d / 2, ac_h / 2], c_accent, 0.35, 0.42, anchor, yaw)
                                box([0.78, 0.32, 0.64], [0, -0.22, 0.42], [0.82, 0.84, 0.86, 1.0], 0.20, 0.55, anchor, yaw)
                                for bl in range(5):
                                    box([ac_w - 0.12, 0.08, 0.04], [0, -ac_d + 0.05, 0.18 + bl * 0.15], c_accent, 0.35, 0.40, anchor, yaw)
                                occ.register(sp, z_ac, z_ac + ac_h, "ac_louver_unit")
                                audit["ac_units_placed"] += 1
                                col_placed += 1
                            if col_placed > 0:
                                tier_cols_ok += 1
                                dirs_used.add(e["compass"])
                                progressed = True
                                break
                        idx_map[e["edge_idx"]] = k
                    if not progressed:
                        break
                max_cols_placed = max(max_cols_placed, tier_cols_ok)
            audit["ac_columns_placed"] = max_cols_placed
            audit["ac_dirs_used"] = sorted(dirs_used)

    zoned_roofs = shell_meta.get("zoned_roofs")
    roof_kind = getattr(layout, "roof_type", "flat_modern")

    def _build_nonflat_roof(target_poly: Polygon, target_z: float, r_kind: str, roof_cnt_ref: List[int]) -> None:
        r_hex = getattr(layout, "roof_color_hex", "#8B4A38")
        r_mat_id = mat_lib.auto_roof_mat_id(getattr(layout, "roof_mat_id", "auto"), r_hex)
        roof_mat, _, _ = mat_lib.resolve_pbr_material(
            r_mat_id, base_hex=r_hex, sec_hex=darken_hex(r_hex, 0.74),
            pattern_scale=1.0, mottle=0.20, weathering=0.22, tint_strength=0.42, size=512, seed=700 + len(building_id),
        )
        wall_mat = mat_bundle["wall"][0] if mat_bundle else list(hex_to_rgb01(grammar.material_spec.base_color_hex)) + [1.0]
        trim_mat = mat_bundle["accent"][0] if mat_bundle else c_accent
        glass_mat_r = mat_bundle["glass"][0] if mat_bundle else c_glass
        is_metal_roof = r_mat_id == "mat_roof_metal_seam"
        if r_kind == "pitched_gable":
            build_pitched_roof_assembly(master_scene, building_id, roof_cnt_ref, target_poly, target_z, roof_mat, trim_mat, wall_mat, glass_mat_r, with_dormers=False, add_metal_ribs=is_metal_roof)
        elif r_kind == "pitched_dormer":
            build_pitched_roof_assembly(master_scene, building_id, roof_cnt_ref, target_poly, target_z, roof_mat, trim_mat, wall_mat, glass_mat_r, with_dormers=True, add_metal_ribs=is_metal_roof)
        elif r_kind == "hipped_classic":
            build_hipped_roof_assembly(master_scene, building_id, roof_cnt_ref, target_poly, target_z, roof_mat, trim_mat, wall_mat, glass_mat_r, add_dormers=False)
        elif r_kind == "villa_open_terrace":
            build_villa_open_terrace(master_scene, building_id, roof_cnt_ref, target_poly, target_z, trim_mat, glass_mat_r, mat_bundle=mat_bundle)

    if zoned_roofs:
        roof_cnt = [0]
        flat_top_roofs = []
        for rf in zoned_roofs:
            eff_rk = rf.get("roof_type") or roof_kind
            if eff_rk != "flat_modern":
                _build_nonflat_roof(rf["poly"], float(rf["z"]), eff_rk, roof_cnt)
            elif rf.get("is_top", False):
                flat_top_roofs.append(rf)
        if not flat_top_roofs:
            return evaluate_plausibility_audit(audit, plausibility_ctx, tiers_meta, layout)
        primary_rf = max(flat_top_roofs, key=lambda r: float(r["area_m2"]))
        top_poly = primary_rf["poly"]
        actual_total_h = float(primary_rf["z"])
    else:
        top_poly = tiers_meta[-1]["poly"]
        if roof_kind != "flat_modern":
            _build_nonflat_roof(top_poly, actual_total_h, roof_kind, [0])
            return evaluate_plausibility_audit(audit, plausibility_ctx, tiers_meta, layout)

    planner = RoofLayoutPlanner2D(top_poly, parapet_margin=1.05)
    rfeats = list(layout.rooftop_features)

    if "helipad_deck" in rfeats and btype == "public" and actual_total_h > 100.0 and top_poly.area > 2000.0:
        req_r = 5.2
        hrec = planner.place_circle("helipad_deck", req_r, is_helipad=True, prefer_center=True, commit=True)
        if hrec is not None:
            ex1 = planner.place_rect("helipad_exit_1", 3.4, 2.8, prefer_near_edge=True, commit=True)
            ex2 = planner.place_rect("helipad_exit_2", 3.4, 2.8, prefer_far_from=ex1["center"] if ex1 else None, commit=True)
            if ex1 is None or ex2 is None:
                planner.placed = [p for p in planner.placed if not p["name"].startswith("helipad")]
            else:
                pt_h = hrec["center"]
                anchor = [pt_h[0], pt_h[1], actual_total_h]
                mp = trimesh.creation.cylinder(radius=req_r, height=0.40, sections=24)
                mp.apply_translation([0, 0, 0.20])
                add_mesh(mp, [0.34, 0.36, 0.38, 1.0], 0.1, 0.85, anchor)
                cy_col = [0.95, 0.78, 0.18, 1.0]
                box([0.45, 3.6, 0.06], [-1.15, 0, 0.43], cy_col, 0, 0.6, anchor, hrec["yaw"])
                box([0.45, 3.6, 0.06], [1.15, 0, 0.43], cy_col, 0, 0.6, anchor, hrec["yaw"])
                box([2.30, 0.45, 0.06], [0, 0, 0.43], cy_col, 0, 0.6, anchor, hrec["yaw"])
                for er in (ex1, ex2):
                    pe, eyaw = er["center"], er["yaw"]
                    e_anc = [pe[0], pe[1], actual_total_h]
                    box([3.2, 2.6, 2.8], [0, 0, 1.4], c_conc, 0.0, 0.82, e_anc, eyaw)
                    box([3.5, 2.9, 0.28], [0, 0, 2.94], c_dark, 0.25, 0.5, e_anc, eyaw)
                    box([1.1, 0.16, 2.2], [0, -1.32, 1.1], c_dark, 0.35, 0.4, e_anc, eyaw)
                audit["helipad_placed"] = True
                audit["helipad_exits_cnt"] = 2

    if "penthouse_core" in rfeats:
        pw0, pd0, ph0 = plausibility_ctx.get("target_penthouse_dims", (5.2, 4.0, 3.2))
        pw = min(pw0, max(3.4, planner.L_u * 0.34))
        pd = min(pd0, max(2.6, planner.W_v * 0.34))
        prec = None
        # 窄 L 形屋顶自适应紧凑回退，确保不再漏放核心筒
        for cand_w, cand_d in [(pw, pd), (min(4.2, pw), min(3.2, pd)), (3.2, 2.5), (2.6, 2.2)]:
            prec = planner.place_rect("penthouse_core", cand_w, cand_d, prefer_near_edge=True)
            if prec is not None:
                pw, pd = cand_w, cand_d
                break
        if prec is not None:
            anc, yaw = [prec["center"][0], prec["center"][1], actual_total_h], prec["yaw"]
            box([pw - 0.30, pd - 0.30, ph0], [0, 0, ph0 * 0.5], c_conc, 0.0, 0.82, anc, yaw)
            box([pw, pd, 0.28], [0, 0, ph0 + 0.14], c_dark, 0.25, 0.50, anc, yaw)
            box([1.10, 0.16, 2.20], [0, -(pd - 0.30) * 0.5 - 0.04, 1.10], c_dark, 0.35, 0.40, anc, yaw)
            for sgn in (-1, 1):
                box([pw * 0.62, 0.12, 0.60], [0, sgn * ((pd - 0.30) * 0.5 + 0.02), ph0 - 0.68], c_steel, 0.35, 0.45, anc, yaw)
            audit["penthouse_dims"] = (round(pw, 1), round(pd, 1), round(ph0, 1))
            if audit["helipad_placed"]:
                audit["helipad_exits_cnt"] += 1

    if "garden_pergola" in rfeats:
        gw, gd = 4.8, 3.8
        grec = planner.place_rect("garden_pergola", gw, gd, prefer_near_edge=False)
        if grec is not None:
            anc, yaw = [grec["center"][0], grec["center"][1], actual_total_h], grec["yaw"]
            c_wood = [0.56, 0.38, 0.22, 1.0]
            box([gw, gd, 0.55], [0, 0, 0.275], c_conc, 0.0, 0.85, anc, yaw)
            box([gw - 0.5, gd - 0.5, 0.25], [0, 0, 0.62], [0.26, 0.52, 0.22, 1.0], 0.0, 0.90, anc, yaw)
            for px in (-gw * 0.38, gw * 0.38):
                for py in (-gd * 0.35, gd * 0.35):
                    box([0.18, 0.18, 2.8], [px, py, 1.60], c_wood, 0.0, 0.72, anc, yaw)
            for b in range(6):
                box([0.12, gd - 0.6, 0.16], [-gw * 0.38 + b * (gw * 0.76 / 5.0), 0, 3.05], c_wood, 0.0, 0.72, anc, yaw)

    if "hvac_cooling" in rfeats:
        target_n = max(3, int(plausibility_ctx.get("target_hvac_units", 4)))
        hr, hc = plausibility_ctx.get("target_hvac_grid", (2, 2))
        if hr * hc < 3:
            hr, hc = (1, 3)
        pitch_x, pitch_y = 2.15, 2.35
        unit_w, unit_d = 1.65, 1.65
        unit_h = 1.95 if actual_total_h > 60.0 else 1.60

        def _build_hvac_farm(rec, r_cnt, c_cnt, add_screen):
            anc, yaw = [rec["center"][0], rec["center"][1], actual_total_h], rec["yaw"]
            fw, fd = rec["size_uv"]
            box([fw - 0.16, fd - 0.16, 0.24], [0, 0, 0.12], c_dark, 0.35, 0.48, anc, yaw)
            for r_i in range(r_cnt):
                vy = -(r_cnt - 1) * pitch_y * 0.5 + r_i * pitch_y
                for c_i in range(c_cnt):
                    ux = -(c_cnt - 1) * pitch_x * 0.5 + c_i * pitch_x
                    box([unit_w, unit_d, unit_h], [ux, vy, 0.24 + unit_h * 0.5], c_steel, 0.35, 0.45, anc, yaw)
                    mf = trimesh.creation.cylinder(radius=0.58, height=0.38, sections=14)
                    mf.apply_translation([ux, vy, 0.24 + unit_h + 0.19])
                    add_mesh(mf, c_dark, 0.38, 0.38, anc, yaw)
                pipe_y = vy + (unit_d * 0.5 + 0.18 if r_i < r_cnt - 1 else -(unit_d * 0.5 + 0.16))
                box([fw - 0.60, 0.22, 0.22], [0, pipe_y, 0.56], [0.46, 0.52, 0.58, 1.0], 0.40, 0.38, anc, yaw)
            if add_screen:
                scr_h = unit_h + 0.55
                for sx in (-fw * 0.5 + 0.08, fw * 0.5 - 0.08):
                    for sy in (-fd * 0.5 + 0.08, fd * 0.5 - 0.08):
                        box([0.12, 0.12, scr_h], [sx, sy, scr_h * 0.5], c_dark, 0.38, 0.40, anc, yaw)
                for bl in range(5):
                    bz = 0.42 + bl * ((scr_h - 0.55) / 4.0)
                    for sy in (-fd * 0.5 + 0.08, fd * 0.5 - 0.08):
                        box([fw - 0.16, 0.06, 0.12], [0, sy, bz], c_accent, 0.30, 0.45, anc, yaw)
                    box([0.06, fd - 0.16, 0.12], [fw * 0.5 - 0.08, 0, bz], c_accent, 0.30, 0.45, anc, yaw)
                audit["hvac_has_screen"] = True

        fw_main = (hc - 1) * pitch_x + unit_w + 0.90
        fd_main = (hr - 1) * pitch_y + unit_d + 0.90
        rec_main = planner.place_rect("hvac_farm_1", fw_main, fd_main, prefer_near_edge=True)
        if rec_main is not None:
            _build_hvac_farm(rec_main, hr, hc, add_screen=(hr * hc >= 6))
            audit["hvac_units_placed"] += hr * hc
            audit["hvac_farms_desc"].append(f"{hr}×{hc}({hr * hc}台)")
        else:
            rem, blk = target_n, 0
            for sr, sc in [(3, 4), (2, 5), (2, 4), (2, 3), (1, 4), (2, 2), (1, 3), (1, 2), (1, 1)]:
                while rem >= max(1, sr * sc) and blk < 4:
                    fw2 = (sc - 1) * pitch_x + unit_w + 0.65
                    fd2 = (sr - 1) * pitch_y + unit_d + 0.65
                    r2 = planner.place_rect(f"hvac_farm_{blk + 1}", fw2, fd2, prefer_near_edge=True)
                    if r2 is None:
                        break
                    blk += 1
                    _build_hvac_farm(r2, sr, sc, add_screen=(target_n >= 6 and sr * sc >= 4))
                    audit["hvac_units_placed"] += sr * sc
                    audit["hvac_farms_desc"].append(f"{sr}×{sc}({sr * sc}台)")
                    rem -= sr * sc
                if rem <= 0:
                    break

    if "solar_array" in rfeats:
        tgt_sol = max(3, int(plausibility_ctx.get("target_solar_groups", 6)))
        sol_placed = 0
        for sr, sc in [(3, 3), (2, 3), (2, 2), (1, 3), (1, 2), (1, 1)]:
            while sol_placed < tgt_sol:
                sw, sd = sc * 3.6 + 0.4, sr * 2.0 + 0.4
                srec = planner.place_rect(f"solar_bank_{sol_placed}", sw, sd, prefer_near_edge=True)
                if srec is None:
                    break
                anc, yaw = [srec["center"][0], srec["center"][1], actual_total_h], srec["yaw"]
                for r_i in range(sr):
                    vy = -(sr - 1) * 1.0 + r_i * 2.0
                    for c_i in range(sc):
                        ux = -(sc - 1) * 1.8 + c_i * 3.6
                        mpv = trimesh.creation.box(extents=[3.35, 1.15, 0.06])
                        mpv.apply_transform(trimesh.transformations.rotation_matrix(math.radians(22), [1, 0, 0]))
                        mpv.apply_translation([ux, vy, 0.68])
                        add_mesh(mpv, [0.14, 0.22, 0.42, 1.0], 0.25, 0.20, anc, yaw)
                        box([3.0, 0.10, 0.56], [ux, vy + 0.24, 0.28], c_steel, 0.35, 0.40, anc, yaw)
                box([0.50, 0.32, 0.80], [-sw * 0.5 + 0.30, 0.0, 0.40], c_conc, 0.10, 0.70, anc, yaw)
                sol_placed += sr * sc
            if sol_placed >= tgt_sol:
                break
        audit["solar_groups_placed"] = sol_placed

    if "roof_skylight" in rfeats and btype == "industrial":
        max_sky_area = top_poly.area * 0.14
        sky_area = 0.0
        for sk_i in range(2):
            sk_w = min(10.0, max(4.0, planner.L_u * 0.34))
            sk_d = 2.4
            if sky_area + sk_w * sk_d > max_sky_area:
                sk_w = (max_sky_area - sky_area) / sk_d
            if sk_w < 3.0:
                break
            skrec = planner.place_rect(f"roof_skylight_{sk_i + 1}", sk_w, sk_d, prefer_near_edge=False)
            if skrec is None:
                continue
            anc, yaw = [skrec["center"][0], skrec["center"][1], actual_total_h], skrec["yaw"]
            box([sk_w, sk_d, 0.36], [0, 0, 0.18], c_conc, 0.0, 0.82, anc, yaw)
            box([sk_w - 0.24, sk_d - 0.24, 0.28], [0, 0, 0.44], c_glass, 0.15, 0.08, anc, yaw)
            n_ribs = max(3, int(round(sk_w / 1.5)) + 1)
            for rx in np.linspace(-sk_w * 0.46, sk_w * 0.46, n_ribs):
                box([0.07, sk_d - 0.18, 0.32], [float(rx), 0, 0.46], c_dark, 0.35, 0.40, anc, yaw)
            sky_area += sk_w * sk_d
        audit["roof_skylight_ratio"] = round(sky_area / max(top_poly.area, 1.0), 4)

    if "landmark_spire" in rfeats:
        sprec = planner.place_rect("landmark_spire", 2.8, 2.8, prefer_near_edge=False)
        if sprec is not None:
            anc, yaw = [sprec["center"][0], sprec["center"][1], actual_total_h], sprec["yaw"]
            spire_scale = min(1.5, max(0.8, actual_total_h / 55.0))
            box([2.2, 2.2, 2.0], [0, 0, 1.0], c_accent, 0.35, 0.35, anc, yaw)
            m1 = trimesh.creation.cylinder(radius=0.32, height=6.5 * spire_scale, sections=12)
            m1.apply_translation([0, 0, 2.0 + 3.25 * spire_scale])
            add_mesh(m1, c_steel, 0.4, 0.32, anc, yaw)
            m2 = trimesh.creation.cylinder(radius=0.10, height=7.0 * spire_scale, sections=10)
            m2.apply_translation([0, 0, 2.0 + 6.5 * spire_scale + 3.5 * spire_scale])
            add_mesh(m2, [0.85, 0.22, 0.18, 1.0], 0.35, 0.35, anc, yaw)

    audit["roof_occ_ratio"] = round(planner.total_occupied_area() / max(top_poly.area, 1.0), 3)
    return evaluate_plausibility_audit(audit, plausibility_ctx, tiers_meta, layout)