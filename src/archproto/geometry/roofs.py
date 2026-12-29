from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from archproto.assets.materials import recompute_world_box_uv
from archproto.geometry.spatial import (
    SpatialOccupancy3D,
    check_3d_wall_fit,
    make_outward_box_2d,
    sample_roof_point_with_clearance,
)


def resolve_garage_dims(ent: Any, fh0: float, building_type: str, total_height: float, edge_len: float) -> Tuple[str, float, float]:
    sub = getattr(ent, "garage_subtype", "auto")
    if sub == "auto":
        if building_type == "industrial":
            sub = "loading_fire"
        elif building_type == "residential":
            sub = "double_car" if (total_height > 18.0 and edge_len >= 7.5) else "single_car"
        else:
            sub = "loading_fire" if fh0 >= 4.05 else ("double_car" if edge_len >= 7.5 else "single_car")

    if sub == "double_car":
        dw, dh = 5.6, min(2.8, max(2.3, fh0 - 0.15))
    elif sub == "loading_fire":
        dw, dh = 4.4, min(4.1, fh0)
    else:
        dw, dh = 3.2, min(2.6, max(2.3, fh0 - 0.15))
    return sub, dw, dh


def build_extra_door_meshes(
    add_mesh_fn: Callable, ent_type: str, dw: float, dh: float, anchor: Sequence[float], yaw: float,
    c_conc: Any, c_dark: Any, c_accent: Any, c_glass: Any, garage_sub: str = "single_car",
) -> None:
    def box(ext, local_c, rgba, met=0.1, rough=0.6):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(local_c)
        add_mesh_fn(m, rgba, met, rough, anchor, yaw)

    if ent_type == "garage_loading_gate":
        box([dw, 0.44, dh], [0, 0.0, dh / 2], c_conc, 0.0, 0.85)
        box([dw - 0.46, 0.14, dh - 0.40], [0, -0.18, (dh - 0.40) / 2], [0.36, 0.38, 0.40, 1.0], 0.3, 0.5)
        for k in range(5):
            sz = 0.42 + k * ((dh - 0.72) / 5.0)
            box([dw - 0.52, 0.18, 0.08], [0, -0.22, sz], c_dark, 0.35, 0.4)
        beam_col = [0.90, 0.68, 0.10, 1.0] if garage_sub == "loading_fire" else [0.78, 0.62, 0.18, 1.0]
        box([dw + 0.25, 0.85, 0.28], [0, -0.45, dh - 0.06], beam_col, 0.1, 0.5)
        box([dw - 0.10, 1.50, 0.10], [0, -0.90, 0.05], [0.32, 0.32, 0.34, 1.0], 0.0, 0.9)
        if garage_sub == "double_car":
            box([0.14, 1.45, 0.02], [0, -0.90, 0.11], [0.92, 0.82, 0.20, 1.0], 0.0, 0.7)
            box([0.16, 0.24, dh - 0.40], [0, -0.18, (dh - 0.40) / 2], c_dark, 0.35, 0.4)
    else:
        open_w = dw - 0.72
        transom_z = min(dh - 0.45, 2.55)
        box([0.36, 0.56, dh], [-dw / 2 + 0.18, -0.10, dh / 2], c_accent, 0.3, 0.4)
        box([0.36, 0.56, dh], [dw / 2 - 0.18, -0.10, dh / 2], c_accent, 0.3, 0.4)
        box([dw + 0.5, 1.50, 0.24], [0, -0.72, dh - 0.12], c_dark, 0.35, 0.35)
        # Perimeter frame, transom bar, center mullion, kickplate, and pull handles
        box([0.09, 0.18, dh - 0.24], [-open_w / 2 + 0.045, 0.04, (dh - 0.24) / 2], c_dark, 0.45, 0.35)
        box([0.09, 0.18, dh - 0.24], [open_w / 2 - 0.045, 0.04, (dh - 0.24) / 2], c_dark, 0.45, 0.35)
        box([open_w, 0.20, 0.11], [0, 0.04, transom_z], c_dark, 0.45, 0.35)
        box([0.08, 0.16, transom_z], [0, 0.04, transom_z * 0.5], c_dark, 0.45, 0.35)
        box([open_w, 0.16, 0.24], [0, 0.04, 0.12], c_dark, 0.45, 0.35)
        for sgn in (-1.0, 1.0):
            box([0.04, 0.06, 0.48], [sgn * 0.12, -0.04, 1.08], c_dark, 0.55, 0.30)
        box([open_w - 0.12, 0.08, dh - 0.24], [0, 0.09, (dh - 0.24) / 2], c_glass, 0.1, 0.08)


def build_compliant_entrance_apron(
    add_mesh_fn: Callable, tiers_meta: Sequence[Dict[str, Any]], edge: Dict[str, Any], occ: SpatialOccupancy3D,
    s_center: float, dw: float, anchor: Sequence[float], yaw: float, c_conc: Any, c_dark: Any, is_main: bool = True,
) -> Dict[str, Any]:
    def box(ext, local_c, rgba, met=0.15, rough=0.65, rot_x=0.0, rot_y=0.0):
        m = trimesh.creation.box(extents=ext)
        if abs(rot_x) > 1e-5:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_x), [1, 0, 0]))
        if abs(rot_y) > 1e-5:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y), [0, 1, 0]))
        m.apply_translation(local_c)
        add_mesh_fn(m, rgba, met, rough, anchor, yaw)

    plat_w, plat_d = dw + 0.40, 1.60
    step_w, tread, ramp_w = dw + 0.20, 0.32, 1.30
    elen = edge["elen"]

    chosen = None
    candidates = [(0.45, 3, 12.0), (0.30, 2, 12.0), (0.15, 1, 10.0)] if is_main else [(0.30, 2, 12.0), (0.15, 1, 10.0)]
    for elev, n_steps, slope_inv in candidates:
        ramp_len = elev * slope_inv
        for r_dir in (1, -1):
            ramp_s0 = s_center + r_dir * (plat_w * 0.5)
            ramp_s1 = ramp_s0 + r_dir * (ramp_len + 1.55)
            lo_s, hi_s = min(ramp_s0, ramp_s1), max(ramp_s0, ramp_s1)
            if lo_s < 0.35 or hi_s > elen - 0.35:
                continue
            r_center_s = (ramp_s0 + ramp_s0 + r_dir * ramp_len) * 0.5
            r_solid = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], r_center_s, ramp_len, 0.18, 0.22 + ramp_w)
            b_center_s = ramp_s0 + r_dir * (ramp_len + 0.78)
            b_clear = make_outward_box_2d(edge["p0"], edge["edir"], edge["out_n"], b_center_s, 1.55, 0.18, 0.22 + 1.55)
            if not check_3d_wall_fit(tiers_meta, edge, r_center_s, ramp_len, ramp_w + 0.35, 0.0, 1.4, end_margin=0.35, lat_clear=0.20):
                continue
            if occ.can_place(r_solid, 0.0, 1.4, b_clear):
                chosen = (elev, n_steps, slope_inv, ramp_len, r_dir, r_solid, b_clear)
                break
        if chosen is not None:
            break

    c_rail = [0.68, 0.71, 0.75, 1.0]
    if chosen is None:
        elev = 0.08
        box([dw, 0.55, elev], [0, 0.0, elev * 0.5], c_conc, 0.0, 0.85)
        box([plat_w, 1.60, elev], [0, -0.95, elev * 0.5], c_conc, 0.0, 0.85)
        return {"elev": elev, "n_steps": 0, "divider_handrails": 0, "ramp_slope": "1:20", "ramp_w": plat_w, "ok": True}

    elev, n_steps, slope_inv, ramp_len, r_dir, r_solid, b_clear = chosen
    occ.register(r_solid, 0.0, 1.4, "ada_wheelchair_ramp", b_clear)

    box([dw, 0.55, elev], [0, 0.0, elev * 0.5], c_conc, 0.0, 0.85)
    box([plat_w, plat_d, elev], [0, -(0.15 + plat_d * 0.5), elev * 0.5], c_conc, 0.0, 0.85)

    riser = elev / n_steps
    y_plat_front = -(0.15 + plat_d)
    for k in range(1, n_steps):
        sh = elev - k * riser
        y_mid = y_plat_front - (k - 0.5) * tread
        box([step_w, tread, sh], [0, y_mid, sh * 0.5], c_conc, 0.0, 0.86)
    step_run = max(0.32, (n_steps - 1) * tread + 0.16)
    y_step_end = y_plat_front - (n_steps - 1) * tread

    hr_h, divider_cnt = 0.88, 0
    rail_xs = []
    if n_steps >= 3 or step_w > 4.0:
        rail_xs.extend([-step_w * 0.5 + 0.06, step_w * 0.5 - 0.06])
    if step_w > 4.0:
        n_segs = math.ceil(step_w / 2.0)
        divider_cnt = n_segs - 1
        for j in range(1, n_segs):
            rail_xs.append(-step_w * 0.5 + j * (step_w / n_segs))

    step_diag = math.hypot(step_run, elev)
    step_ang = math.degrees(math.atan2(elev, step_run))
    for rx_pos in rail_xs:
        box([0.05, step_diag + 0.25, 0.05], [rx_pos, y_plat_front - step_run * 0.5, elev * 0.5 + hr_h], c_rail, 0.45, 0.32, rot_x=-step_ang)
        box([0.05, 0.05, hr_h], [rx_pos, y_plat_front + 0.08, elev + hr_h * 0.5], c_dark, 0.4, 0.35)
        box([0.05, 0.05, hr_h], [rx_pos, y_step_end - 0.12, hr_h * 0.5], c_dark, 0.4, 0.35)

    x_top = r_dir * (plat_w * 0.5)
    x_bot = x_top + r_dir * ramp_len
    y_r_in, y_r_out = -0.22, -(0.22 + ramp_w)
    v_w = np.array([
        [x_top, y_r_in, 0.0], [x_bot, y_r_in, 0.0], [x_top, y_r_in, elev],
        [x_top, y_r_out, 0.0], [x_bot, y_r_out, 0.0], [x_top, y_r_out, elev],
    ], dtype=np.float64)
    f_w = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [0, 2, 5], [0, 5, 3], [1, 4, 5], [1, 5, 2]], dtype=np.int64)
    if r_dir < 0:
        f_w = f_w[:, ::-1]
    wm = trimesh.Trimesh(vertices=v_w, faces=f_w, process=False)
    wm.fix_normals()
    add_mesh_fn(wm, c_conc, 0.0, 0.85, anchor, yaw)

    r_diag = math.hypot(ramp_len, elev)
    r_ang = math.degrees(math.atan2(elev, ramp_len)) * (1.0 if r_dir > 0 else -1.0)
    x_mid = (x_top + x_bot) * 0.5
    box([r_diag, 0.08, 0.08], [x_mid, y_r_out + 0.04, elev * 0.5 + 0.04], c_dark, 0.25, 0.55, rot_y=r_ang)
    for ry in (y_r_in - 0.06, y_r_out + 0.06):
        box([r_diag + 0.20, 0.05, 0.05], [x_mid, ry, elev * 0.5 + hr_h], c_rail, 0.45, 0.32, rot_y=r_ang)
        n_posts = max(2, int(round(ramp_len / 1.5)) + 1)
        for k in range(n_posts):
            t = k / max(1, n_posts - 1)
            px = x_top + (x_bot - x_top) * t
            pz = elev * (1.0 - t)
            box([0.045, 0.045, hr_h], [px, ry, pz + hr_h * 0.5], c_dark, 0.40, 0.38)

    return {
        "elev": elev, "n_steps": n_steps, "riser": round(riser, 3), "tread": tread,
        "step_w": round(step_w, 2), "divider_handrails": divider_cnt,
        "ramp_slope": f"1:{int(slope_inv)}", "ramp_w": ramp_w, "ok": True,
    }


def compute_stair_spec(all_zs: Sequence[float]) -> Dict[str, Any]:
    max_n_steps, min_headroom = 7, 99.0
    for f in range(len(all_zs) - 1):
        fl_h = all_zs[f + 1] - all_zs[f]
        n_runs = 2 if fl_h <= 4.20 else 3
        rh = fl_h / n_runs
        n_steps = max(7, math.ceil(rh / 0.175))
        max_n_steps = max(max_n_steps, n_steps)
        hr = (fl_h if n_runs == 2 else 2.0 * rh) - 0.22
        min_headroom = min(min_headroom, hr)
    run_len = max(2.85, round(max_n_steps * 0.265, 2))
    land_w = 1.10
    return {
        "run_len": run_len, "land_w": land_w, "sw": round(run_len + 2.0 * land_w, 2),
        "lane_w": 0.95, "st_depth": 2.40, "handrail_h": 1.12, "min_headroom": round(min_headroom, 2),
    }


def build_ergonomic_staircase(
    add_mesh_fn: Callable, all_zs: Sequence[float], stair_spec: Dict[str, Any],
    anchor: Sequence[float], yaw: float, c_dark: Any, c_steel: Any,
) -> Dict[str, Any]:
    def box(ext, local_c, rgba, met=0.25, rough=0.45, rot_y_deg=0.0):
        m = trimesh.creation.box(extents=ext)
        if abs(rot_y_deg) > 1e-5:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y_deg), [0, 1, 0]))
        m.apply_translation(local_c)
        add_mesh_fn(m, rgba, met, rough, anchor, yaw)

    run_len, land_w, sw = stair_spec["run_len"], stair_spec["land_w"], stair_spec["sw"]
    lane_w, hr_h = stair_spec["lane_w"], stair_spec["handrail_h"]
    y_back, y_front, y_in, y_out = -0.26, -2.36, -0.80, -1.82
    depth_total = y_back - y_front
    y_mid = (y_back + y_front) * 0.5
    stair_top = all_zs[-1]
    c_step, c_fdoor = [0.70, 0.73, 0.77, 1.0], [0.30, 0.34, 0.38, 1.0]

    col_h = stair_top + hr_h + 0.05
    for lx in (-sw / 2 + 0.08, sw / 2 - 0.08):
        for ly in (y_back - 0.08, y_front + 0.08):
            box([0.14, 0.14, col_h], [lx, ly, col_h * 0.5], c_dark, 0.35, 0.40)

    max_riser, min_tread, run_idx = 0.0, 99.0, 0
    for f in range(len(all_zs) - 1):
        zf0, zf1 = all_zs[f], all_zs[f + 1]
        fl_h = zf1 - zf0
        n_runs = 2 if fl_h <= 4.20 else 3
        rh = fl_h / n_runs
        diag = math.hypot(run_len, rh)
        for r in range(n_runs):
            rz0, rz1 = zf0 + r * rh, zf0 + (r + 1) * rh
            go_right = (run_idx % 2 == 0)
            y_lane = y_in if go_right else y_out
            x_start, x_end = (-run_len / 2, run_len / 2) if go_right else (run_len / 2, -run_len / 2)
            ang_deg = -math.degrees(math.atan2(rh, run_len)) if go_right else math.degrees(math.atan2(rh, run_len))

            for dy in (-lane_w / 2 + 0.04, lane_w / 2 - 0.04):
                box([diag, 0.06, 0.18], [0.0, y_lane + dy, (rz0 + rz1) * 0.5 - 0.04], c_dark, 0.35, 0.40, rot_y_deg=ang_deg)
            hr_y = y_lane + lane_w / 2 if go_right else y_lane - lane_w / 2
            box([diag, 0.05, 0.05], [0.0, hr_y, (rz0 + rz1) * 0.5 + hr_h], c_dark, 0.35, 0.40, rot_y_deg=ang_deg)
            box([diag, 0.035, 0.035], [0.0, hr_y, (rz0 + rz1) * 0.5 + hr_h * 0.5], c_steel, 0.35, 0.40, rot_y_deg=ang_deg)

            n_steps = max(7, math.ceil(rh / 0.175))
            step_dx = run_len / n_steps
            max_riser = max(max_riser, rh / n_steps)
            min_tread = min(min_tread, step_dx)
            for s in range(n_steps):
                t = (s + 0.5) / n_steps
                sx = x_start + (x_end - x_start) * t
                sz = rz0 + rh * ((s + 1) / n_steps) - 0.03
                box([step_dx * 1.04, lane_w - 0.08, 0.05], [sx, y_lane, sz], c_step, 0.25, 0.50)

            land_x = (run_len + land_w) * 0.5 if go_right else -(run_len + land_w) * 0.5
            box([land_w, depth_total, 0.12], [land_x, y_mid, rz1 - 0.06], c_steel, 0.30, 0.45)
            side_x = sw / 2 - 0.06 if go_right else -sw / 2 + 0.06
            for hz in (hr_h * 0.5, hr_h):
                box([land_w, 0.05, 0.05], [land_x, y_front + 0.06, rz1 + hz], c_dark, 0.35, 0.40)
                box([0.05, depth_total, 0.05], [side_x, y_mid, rz1 + hz], c_dark, 0.35, 0.40)

            if r == n_runs - 1:
                box([land_w, 0.34, 0.12], [land_x, -0.15, rz1 - 0.06], c_steel, 0.30, 0.45)
                box([1.08, 0.12, 2.22], [land_x, -0.18, rz1 + 1.11], c_dark, 0.35, 0.45)
                box([0.95, 0.08, 2.15], [land_x, -0.22, rz1 + 1.075], c_fdoor, 0.30, 0.48)
            run_idx += 1

    return {"max_riser": round(max_riser, 4), "min_tread": round(min_tread, 4), "handrail_h": hr_h, "lane_w": lane_w}


def _as_pbr_material(rgba_or_mat: Any, met: float = 0.1, rough: float = 0.65) -> trimesh.visual.material.Material:
    if isinstance(rgba_or_mat, trimesh.visual.material.Material):
        return rgba_or_mat
    return trimesh.visual.material.PBRMaterial(baseColorFactor=rgba_or_mat, metallicFactor=met, roughnessFactor=rough)


def _make_roof_mesh_from_tris(tris_list: List[Any], rgba: Any, met: float = 0.05, rough: float = 0.72, uv_scale: float = 2.2) -> trimesh.Trimesh:
    verts = np.array(tris_list, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    uvs = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=uv_scale)
    m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=_as_pbr_material(rgba, met=met, rough=rough))
    return m


def _add_roof_geom(
    master_scene: trimesh.Scene, building_id: str, cnt_ref: List[int], m: trimesh.Trimesh,
    rgba: Any = None, met: float = 0.1, rough: float = 0.65, pos: Optional[Sequence[float]] = None, yaw: float = 0.0, uv_scale: float = 2.2
) -> None:
    if abs(yaw) > 1e-5:
        m.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
    if pos is not None:
        m.apply_translation(pos)
    if rgba is not None:
        uvs = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=uv_scale)
        m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=_as_pbr_material(rgba, met=met, rough=rough))
    cnt_ref[0] += 1
    k = f"{building_id}_roof_{cnt_ref[0]}"
    master_scene.geometry[k] = m
    master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)


def build_hipped_roof_assembly(
    master_scene: trimesh.Scene, building_id: str, cnt_ref: List[int], top_poly: Polygon, z_roof: float,
    roof_rgba: Any, trim_rgba: Any, wall_rgba: Any, glass_rgba: Any, add_dormers: bool = False
) -> None:
    base = orient(top_poly, sign=1.0)
    eave_p = orient(base.buffer(0.62, join_style=2, mitre_limit=2.5), sign=1.0)
    if eave_p.geom_type == "MultiPolygon":
        eave_p = max(eave_p.geoms, key=lambda g: g.area)
    ec = list(eave_p.exterior.coords)[:-1]

    lo, hi, best_d, ridge_p = 0.5, 6.2, 0.5, None
    for _ in range(14):
        mid = (lo + hi) * 0.5
        cand = base.buffer(-mid, join_style=2, mitre_limit=2.5)
        if not cand.is_empty and cand.geom_type == "Polygon" and cand.area > 0.6 and len(list(cand.exterior.coords)[:-1]) == len(ec):
            best_d, ridge_p, lo = mid, orient(cand, sign=1.0), mid
        else:
            hi = mid
    if ridge_p is None:
        lo, hi = 0.5, 6.2
        for _ in range(14):
            mid = (lo + hi) * 0.5
            cand = base.buffer(-mid, join_style=2, mitre_limit=2.5)
            if not cand.is_empty and cand.geom_type == "Polygon" and cand.area > 0.6:
                best_d, ridge_p, lo = mid, orient(cand, sign=1.0), mid
            else:
                hi = mid
    if ridge_p is None:
        return

    ridge_h = min(4.8, max(1.8, best_d * math.tan(math.radians(28.0))))
    z_eave, z_top = z_roof - 0.04, z_roof + ridge_h

    soffit = trimesh.creation.extrude_polygon(eave_p, height=0.22)
    soffit.apply_translation([0, 0, z_eave])
    _add_roof_geom(master_scene, building_id, cnt_ref, soffit, trim_rgba, met=0.05, rough=0.75)

    rc = list(ridge_p.exterior.coords)[:-1]
    z_slope_base = z_eave + 0.20
    if len(ec) == len(rc):
        n = len(ec)
        best_shift, best_score = 0, -1e18
        for sh in range(n):
            score = 0.0
            for i in range(n):
                e0, e1 = np.array(ec[i]), np.array(ec[(i + 1) % n])
                r0, r1 = np.array(rc[(i + sh) % n]), np.array(rc[(i + sh + 1) % n])
                ve, vr = e1 - e0, r1 - r0
                score += float(np.dot(ve / (np.linalg.norm(ve) + 1e-9), vr / (np.linalg.norm(vr) + 1e-9))) * 100.0 - float(np.linalg.norm(e0 - r0))
            if score > best_score:
                best_score, best_shift = score, sh
        tris = []
        for i in range(n):
            p0, p1 = ec[i], ec[(i + 1) % n]
            q0, q1 = rc[(i + best_shift) % n], rc[(i + best_shift + 1) % n]
            v0, v1 = [p0[0], p0[1], z_slope_base], [p1[0], p1[1], z_slope_base]
            w0, w1 = [q0[0], q0[1], z_top], [q1[0], q1[1], z_top]
            tris.append([v0, v1, w1])
            tris.append([v0, w1, w0])
        roof_m = _make_roof_mesh_from_tris(tris, roof_rgba, met=0.08, rough=0.68)
    else:
        annulus = eave_p.difference(ridge_p)
        if annulus.geom_type == "MultiPolygon":
            annulus = max(annulus.geoms, key=lambda g: g.area)
        v2d, f2d = trimesh.creation.triangulate_polygon(annulus, engine="earcut")
        zs = np.array([z_top if ridge_p.exterior.distance(Point(x, y)) < 1e-2 else z_slope_base for x, y in v2d], dtype=np.float64)
        roof_m = trimesh.Trimesh(vertices=np.column_stack([v2d, zs]), faces=f2d, process=False)
        roof_m.fix_normals()
        uvs = recompute_world_box_uv(roof_m, 1.0, 1.0, 1.0, uv_scale=2.0)
        roof_m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=_as_pbr_material(roof_rgba, met=0.08, rough=0.68))
    _add_roof_geom(master_scene, building_id, cnt_ref, roof_m)

    ridge_cap = trimesh.creation.extrude_polygon(ridge_p, height=0.08)
    ridge_cap.apply_translation([0, 0, z_top - 0.04])
    _add_roof_geom(master_scene, building_id, cnt_ref, ridge_cap, roof_rgba, met=0.08, rough=0.68)

    for i in range(len(rc)):
        a, b = np.array(rc[i]), np.array(rc[(i + 1) % len(rc)])
        vec = b - a
        elen = float(np.linalg.norm(vec))
        if elen < 0.35:
            continue
        mid2 = (a + b) * 0.5
        cap = trimesh.creation.box(extents=[elen + 0.25, 0.32, 0.22])
        _add_roof_geom(master_scene, building_id, cnt_ref, cap, trim_rgba, 0.08, 0.65, pos=[mid2[0], mid2[1], z_top + 0.08], yaw=math.atan2(vec[1], vec[0]))

    if add_dormers and best_d >= 2.6 and ridge_h >= 2.1:
        bc = list(base.exterior.coords)[:-1]
        for i in range(len(bc)):
            p0, p1 = np.array(bc[i]), np.array(bc[(i + 1) % len(bc)])
            vec = p1 - p0
            elen = float(np.linalg.norm(vec))
            if elen < 8.5:
                continue
            edir = vec / elen
            in_n = np.array([-edir[1], edir[0]])
            yaw = math.atan2(vec[1], vec[0])
            mid_pt = (p0 + p1) * 0.5 + in_n * 1.35
            if not base.buffer(-0.8).contains(Point(mid_pt[0], mid_pt[1])):
                continue
            z_sill = z_roof + 1.35 * math.tan(math.radians(28.0)) - 0.10
            dw, dh, dd = 1.75, 1.35, 2.2
            def dbox(ext, lc, col, met=0.05, rough=0.7, rot_y=0.0):
                bm = trimesh.creation.box(extents=ext)
                if abs(rot_y) > 1e-5:
                    bm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y), [0, 1, 0]))
                bm.apply_translation(lc)
                _add_roof_geom(master_scene, building_id, cnt_ref, bm, col, met, rough, pos=[mid_pt[0], mid_pt[1], z_sill], yaw=yaw)
            dbox([dw, dd, dh + 0.25], [0, dd * 0.5, dh * 0.5 - 0.12], wall_rgba, 0.0, 0.80)
            dbox([dw - 0.34, 0.08, dh - 0.32], [0, -0.02, dh * 0.52], glass_rgba, 0.15, 0.08)
            dbox([dw + 0.16, 0.22, 0.10], [0, -0.08, 0.05], trim_rgba, 0.05, 0.70)
            drh = 0.55
            dpitch = math.degrees(math.atan2(drh, dw * 0.5 + 0.18))
            dslen = math.hypot(dw * 0.5 + 0.18, drh)
            for ds in (-1, 1):
                dbox([dslen, dd + 0.50, 0.12], [ds * (dw * 0.25 + 0.07), dd * 0.45, dh + drh * 0.5], roof_rgba, 0.08, 0.68, rot_y=ds * dpitch)


def build_pitched_roof_assembly(
    master_scene: trimesh.Scene, building_id: str, cnt_ref: List[int], top_poly: Polygon, z_roof: float,
    roof_rgba: Any, trim_rgba: Any, wall_rgba: Any, glass_rgba: Any, with_dormers: bool = False, add_metal_ribs: bool = False
) -> None:
    base = orient(top_poly, sign=1.0)
    mrr = base.minimum_rotated_rectangle
    if mrr.area <= 1e-3 or (base.area / mrr.area) < 0.86:
        build_hipped_roof_assembly(master_scene, building_id, cnt_ref, base, z_roof, roof_rgba, trim_rgba, wall_rgba, glass_rgba, add_dormers=with_dormers)
        return

    mc = list(mrr.exterior.coords)[:-1]
    e0, e1 = np.array(mc[1]) - np.array(mc[0]), np.array(mc[2]) - np.array(mc[1])
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    u_dir, L_raw, W_raw = (e0 / l0, l0, l1) if l0 >= l1 else (e1 / l1, l1, l0)
    yaw = math.atan2(u_dir[1], u_dir[0])
    cen = mrr.centroid
    anchor = [float(cen.x), float(cen.y), z_roof]

    L_ridge, W_span = L_raw + 0.34, W_raw + 0.34
    half_w = W_span * 0.5
    ridge_h = min(5.0, max(2.2, half_w * math.tan(math.radians(30.0))))
    tan_p = ridge_h / half_w
    eave = 0.62
    run_y = half_w + eave
    drop_z = ridge_h + eave * tan_p
    pitch_rad = math.atan2(drop_z, run_y)
    real_pitch = math.degrees(pitch_rad)
    slope_len = math.hypot(run_y, drop_z)
    roof_thick = 0.22

    def lbox(ext, lc, col, met=0.05, rough=0.72, rot_xyz=(0.0, 0.0, 0.0)):
        bm = trimesh.creation.box(extents=ext)
        rx, ry, rz = [math.radians(a) for a in rot_xyz]
        if abs(rx) > 1e-5: bm.apply_transform(trimesh.transformations.rotation_matrix(rx, [1, 0, 0]))
        if abs(ry) > 1e-5: bm.apply_transform(trimesh.transformations.rotation_matrix(ry, [0, 1, 0]))
        if abs(rz) > 1e-5: bm.apply_transform(trimesh.transformations.rotation_matrix(rz, [0, 0, 1]))
        bm.apply_translation(lc)
        _add_roof_geom(master_scene, building_id, cnt_ref, bm, col, met, rough, pos=anchor, yaw=yaw)

    v_g = np.array([
        [-L_ridge / 2, -half_w, 0.0], [-L_ridge / 2, half_w, 0.0], [-L_ridge / 2, 0.0, ridge_h],
        [L_ridge / 2, -half_w, 0.0], [L_ridge / 2, half_w, 0.0], [L_ridge / 2, 0.0, ridge_h],
    ], dtype=np.float64)
    f_g = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4]], dtype=np.int64)
    gable_m = trimesh.Trimesh(vertices=v_g, faces=f_g, process=False)
    gable_m.fix_normals()
    _add_roof_geom(master_scene, building_id, cnt_ref, gable_m, wall_rgba, 0.0, 0.82, pos=anchor, yaw=yaw)

    gable_eave = 0.48
    for side in (-1, 1):
        y_mid = side * (run_y * 0.5) + side * (roof_thick * 0.5) * math.sin(pitch_rad)
        z_mid = (ridge_h - eave * tan_p) * 0.5 + (roof_thick * 0.5) * math.cos(pitch_rad)
        rx = -side * real_pitch
        lbox([L_ridge + 2 * gable_eave, slope_len, roof_thick], [0.0, y_mid, z_mid], roof_rgba, 0.08, 0.68, (rx, 0, 0))
        if add_metal_ribs:
            n_ribs = max(4, int(L_ridge / 1.5))
            for rx_u in np.linspace(-L_ridge * 0.48, L_ridge * 0.48, n_ribs):
                lbox([0.07, slope_len - 0.08, 0.06], [float(rx_u), y_mid, z_mid + 0.12], roof_rgba, 0.12, 0.62, (rx, 0, 0))
    lbox([L_ridge + 2 * gable_eave + 0.08, 0.34, 0.22], [0.0, 0.0, ridge_h + roof_thick / math.cos(pitch_rad) * 0.82], trim_rgba, 0.08, 0.65)

    if L_ridge >= 8.0:
        ch_u, ch_v = L_ridge * 0.38, half_w * 0.28
        ch_z0 = ridge_h * (1.0 - abs(ch_v) / half_w) - 0.25
        ch_h = (ridge_h + 0.95) - ch_z0
        lbox([0.92, 0.82, ch_h], [ch_u, ch_v, ch_z0 + ch_h * 0.5], wall_rgba, 0.0, 0.85)
        lbox([1.08, 0.98, 0.14], [ch_u, ch_v, ch_z0 + ch_h + 0.07], trim_rgba, 0.05, 0.75)

    if with_dormers and W_span >= 7.0 and ridge_h >= 2.1:
        n_dorm = max(1, min(3, int(L_ridge // 5.0)))
        dw, dh, drh = 1.75, min(1.30, ridge_h * 0.40), 0.46
        v_front_abs = half_w * 0.72
        z_sill = ridge_h * (1.0 - v_front_abs / half_w) + 0.06
        z_top_d = z_sill + dh
        z_dorm_ridge = z_top_d + drh
        if z_dorm_ridge < ridge_h - 0.12:
            v_ridge_hit = max(0.10, half_w * (1.0 - z_dorm_ridge / ridge_h))
            v_back_roof = max(0.06, v_ridge_hit - 0.15)
            v_back_wall = max(v_back_roof + 0.06, half_w * (1.0 - z_top_d / ridge_h) - 0.15)
            d_wall_depth = max(0.90, v_front_abs - v_back_wall)
            d_wall_ymid = (v_front_abs + v_back_wall) * 0.5
            v_roof_front = v_front_abs + 0.26
            d_roof_len = v_roof_front - v_back_roof
            d_roof_ymid = (v_roof_front + v_back_roof) * 0.5
            d_half_span = dw * 0.5 + 0.22
            dpitch_rad = math.atan2(drh, d_half_span)
            dpitch_deg = math.degrees(dpitch_rad)
            dslen = math.hypot(d_half_span, drh)
            d_thick = 0.12
            u_xs = [0.0] if n_dorm == 1 else list(np.linspace(-L_ridge * 0.27, L_ridge * 0.27, n_dorm))
            for side in (-1, 1):
                for ux in u_xs:
                    lbox([dw, d_wall_depth, dh + 0.35], [ux, side * d_wall_ymid, z_sill + dh * 0.5 - 0.175], wall_rgba, 0.0, 0.80)
                    y_f, y_b = side * v_front_abs, side * v_back_roof
                    y0_g, y1_g = min(y_f, y_b), max(y_f, y_b)
                    vg_d = np.array([
                        [ux - dw / 2, y0_g, z_top_d], [ux + dw / 2, y0_g, z_top_d], [ux, y0_g, z_dorm_ridge],
                        [ux - dw / 2, y1_g, z_top_d], [ux + dw / 2, y1_g, z_top_d], [ux, y1_g, z_dorm_ridge],
                    ], dtype=np.float64)
                    fg_d = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [0, 2, 5], [0, 5, 3], [1, 4, 5], [1, 5, 2]], dtype=np.int64)
                    dg_m = trimesh.Trimesh(vertices=vg_d, faces=fg_d, process=False)
                    dg_m.fix_normals()
                    _add_roof_geom(master_scene, building_id, cnt_ref, dg_m, wall_rgba, 0.0, 0.80, pos=anchor, yaw=yaw)
                    lbox([dw - 0.34, 0.08, dh - 0.30], [ux, side * (v_front_abs + 0.02), z_sill + dh * 0.52], glass_rgba, 0.15, 0.08)
                    lbox([0.06, 0.12, dh - 0.28], [ux, side * (v_front_abs + 0.04), z_sill + dh * 0.52], trim_rgba, 0.1, 0.6)
                    lbox([dw - 0.32, 0.12, 0.06], [ux, side * (v_front_abs + 0.04), z_sill + dh * 0.54], trim_rgba, 0.1, 0.6)
                    lbox([dw + 0.16, 0.22, 0.09], [ux, side * (v_front_abs + 0.08), z_sill + 0.04], trim_rgba, 0.05, 0.70)
                    for ds in (-1, 1):
                        cx_d = ux + ds * (d_half_span * 0.5 + (d_thick * 0.5) * math.sin(dpitch_rad))
                        cz_d = z_top_d + (drh * 0.5 + (d_thick * 0.5) * math.cos(dpitch_rad))
                        lbox([dslen, d_roof_len, d_thick], [cx_d, side * d_roof_ymid, cz_d], roof_rgba, 0.08, 0.68, (0.0, ds * dpitch_deg, 0.0))
                    lbox([0.16, d_roof_len + 0.04, 0.12], [ux, side * d_roof_ymid, z_dorm_ridge + d_thick * 0.65], trim_rgba, 0.08, 0.65)


def build_villa_open_terrace(
    master_scene: trimesh.Scene, building_id: str, cnt_ref: List[int], top_poly: Polygon, z_roof: float,
    trim_rgba: Any, glass_rgba: Any, mat_bundle: Optional[Dict[str, Any]] = None
) -> None:
    base = orient(top_poly, sign=1.0)
    c_wood = mat_bundle["wood"][0] if mat_bundle else [0.64, 0.45, 0.28, 1.0]
    c_dark = mat_bundle["metal_dark"][0] if mat_bundle else [0.22, 0.24, 0.28, 1.0]
    c_conc = mat_bundle["concrete"][0] if mat_bundle else [0.85, 0.83, 0.79, 1.0]
    c_sofa, c_leaf = [0.90, 0.87, 0.81, 1.0], [0.24, 0.50, 0.22, 1.0]
    deck_h = 0.10
    req_guard_h = 1.12 if z_roof >= 24.0 else 1.06
    z_deck_top = z_roof + deck_h
    curb_h, rail_h = 0.16, 0.08
    glass_h = req_guard_h - curb_h - rail_h

    deck_p = base.buffer(-0.22, join_style=2)
    if not deck_p.is_empty:
        if deck_p.geom_type == "MultiPolygon":
            deck_p = max(deck_p.geoms, key=lambda g: g.area)
        deck_m = trimesh.creation.extrude_polygon(orient(deck_p, sign=1.0), height=deck_h)
        deck_m.apply_translation([0, 0, z_roof])
        _add_roof_geom(master_scene, building_id, cnt_ref, deck_m, c_wood, 0.0, 0.78)

    coords = list(base.exterior.coords)[:-1]
    for i in range(len(coords)):
        p0, p1 = np.array(coords[i], float), np.array(coords[(i + 1) % len(coords)], float)
        vec = p1 - p0
        elen = float(np.linalg.norm(vec))
        if elen < 0.4:
            continue
        edir, yaw = vec / elen, math.atan2(vec[1], vec[0])
        mid = (p0 + p1) * 0.5
        for ext, zc, col, met, rough in [
            ([elen + 0.14, 0.24, deck_h + curb_h], z_roof + (deck_h + curb_h) * 0.5, c_conc, 0.0, 0.82),
            ([elen - 0.08, 0.05, glass_h], z_deck_top + curb_h + glass_h * 0.5, glass_rgba, 0.15, 0.07),
            ([elen + 0.16, 0.10, rail_h], z_deck_top + req_guard_h - rail_h * 0.5, c_wood, 0.0, 0.65),
        ]:
            bm = trimesh.creation.box(extents=ext)
            _add_roof_geom(master_scene, building_id, cnt_ref, bm, col, met, rough, pos=[mid[0], mid[1], zc], yaw=yaw)
        n_posts = max(2, int(round(elen / 2.2)) + 1)
        for s in np.linspace(0.08, elen - 0.08, n_posts):
            pp = p0 + edir * s
            pm = trimesh.creation.box(extents=[0.07, 0.09, glass_h + rail_h])
            _add_roof_geom(master_scene, building_id, cnt_ref, pm, c_dark, 0.35, 0.40, pos=[pp[0], pp[1], z_deck_top + curb_h + (glass_h + rail_h) * 0.5], yaw=yaw)

    placed_objs: List[Tuple[float, float, float, str]] = []
    def rbox(ext, lc, col, anchor, met=0.05, rough=0.72):
        bm = trimesh.creation.box(extents=ext)
        bm.apply_translation(lc)
        _add_roof_geom(master_scene, building_id, cnt_ref, bm, col, met, rough, pos=anchor)

    pt_perg = sample_roof_point_with_clearance(base, 2.7, placed_objs)
    if pt_perg is not None:
        placed_objs.append((pt_perg[0], pt_perg[1], 2.7, "pergola"))
        anc = [pt_perg[0], pt_perg[1], z_deck_top]
        for px in (-2.0, 2.0):
            for py in (-1.5, 1.5):
                rbox([0.16, 0.16, 2.75], [px, py, 1.375], c_dark, anc, 0.35, 0.42)
        rbox([4.2, 0.16, 0.18], [0, -1.5, 2.78], c_dark, anc, 0.35, 0.42)
        rbox([4.2, 0.16, 0.18], [0, 1.5, 2.78], c_dark, anc, 0.35, 0.42)
        for b in range(9):
            rbox([0.10, 3.2, 0.14], [-1.92 + b * 0.48, 0.0, 2.84], c_wood, anc, 0.0, 0.72)
        rbox([2.6, 0.82, 0.42], [0.0, 0.75, 0.21], c_sofa, anc, 0.0, 0.88)
        rbox([2.6, 0.22, 0.40], [0.0, 1.05, 0.56], c_sofa, anc, 0.0, 0.88)
        rbox([0.82, 1.65, 0.42], [-0.90, -0.35, 0.21], c_sofa, anc, 0.0, 0.88)
        rbox([1.25, 0.75, 0.34], [0.35, -0.35, 0.17], c_wood, anc, 0.0, 0.68)

    pt_stair = sample_roof_point_with_clearance(base, 2.1, placed_objs)
    if pt_stair is not None:
        placed_objs.append((pt_stair[0], pt_stair[1], 2.1, "stair_head"))
        anc = [pt_stair[0], pt_stair[1], z_deck_top]
        rbox([3.2, 2.5, 2.55], [0, 0, 1.275], c_conc, anc, 0.0, 0.82)
        rbox([3.7, 3.0, 0.22], [0, 0, 2.66], c_dark, anc, 0.35, 0.45)
        rbox([1.8, 0.10, 2.15], [0, -1.26, 1.08], glass_rgba, anc, 0.15, 0.08)

    for _ in range(2):
        pt_pl = sample_roof_point_with_clearance(base, 1.3, placed_objs)
        if pt_pl is None:
            break
        placed_objs.append((pt_pl[0], pt_pl[1], 1.3, "planter"))
        anc = [pt_pl[0], pt_pl[1], z_deck_top]
        rbox([2.4, 0.85, 0.52], [0, 0, 0.26], c_conc, anc, 0.0, 0.84)
        for sx in (-0.75, 0.0, 0.75):
            sm = trimesh.creation.icosphere(subdivisions=1, radius=0.40)
            sm.apply_translation([sx, 0.0, 0.78])
            _add_roof_geom(master_scene, building_id, cnt_ref, sm, c_leaf, 0.0, 0.90, pos=anc)