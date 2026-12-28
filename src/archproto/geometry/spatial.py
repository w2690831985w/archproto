from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient


def safe_buffer_polygon(base_poly: Polygon, inset_m: float) -> Polygon:
    if abs(inset_m) < 0.05:
        return base_poly
    p = base_poly.buffer(-inset_m, join_style=2, mitre_limit=3.0)
    if p.is_empty:
        return base_poly.buffer(-min(0.6, max(-0.6, inset_m)), join_style=2)
    if p.geom_type == "MultiPolygon":
        lg = max(p.geoms, key=lambda g: g.area)
        return lg if lg.area >= 24.0 else base_poly
    return p if p.area >= 24.0 else base_poly


def infer_edge_tags(coords: Sequence[Sequence[float]], preferred_entrance_side: Optional[str | int] = None) -> List[str]:
    dir_vecs = {"S": (0.0, -1.0), "N": (0.0, 1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0)}
    edges = []
    for i in range(len(coords)):
        p0 = np.array(coords[i], dtype=float)
        p1 = np.array(coords[(i + 1) % len(coords)], dtype=float)
        vec = p1 - p0
        elen = float(np.linalg.norm(vec))
        if elen < 1e-3:
            continue
        edir = vec / elen
        out_n = np.array([edir[1], -edir[0]], dtype=float)
        edges.append((i, elen, out_n))

    if not edges:
        return ["side"] * len(coords)

    pref = preferred_entrance_side
    if isinstance(pref, int):
        best_idx = pref % len(coords)
    elif isinstance(pref, str) and pref.upper() in dir_vecs:
        tv = np.array(dir_vecs[pref.upper()], dtype=float)
        best_idx = max(
            edges,
            key=lambda e: float(np.dot(e[2], tv)) * 100.0 + (15.0 if e[1] >= 4.5 else 0.0) + min(e[1], 30.0) * 0.2,
        )[0]
    elif pref == "longest":
        best_idx = max(edges, key=lambda e: e[1])[0]
    elif pref == "shortest":
        best_idx = min(edges, key=lambda e: e[1])[0]
    else:
        best_idx = max(edges, key=lambda e: e[1] + (10.0 if e[2][1] < -0.4 else 0.0))[0]

    return ["main_street" if i == best_idx else "side" for i in range(len(coords))]


def compute_tier_heights(grammar: Any, total_height: float) -> List[float]:
    fixed_total = sum(t.fixed_height_m for t in grammar.tiers if t.fixed_height_m > 0.1)
    ratio_sum = sum(t.height_ratio for t in grammar.tiers if t.fixed_height_m <= 0.1)
    if ratio_sum <= 1e-3:
        scale_fix, rem_height = total_height / max(fixed_total, 1e-3), 0.0
    else:
        scale_fix = (total_height * 0.7) / fixed_total if fixed_total >= total_height * 0.85 else 1.0
        rem_height = max(0.0, total_height - fixed_total * scale_fix)
    return [
        (t.fixed_height_m * scale_fix) if t.fixed_height_m > 0.1 else (rem_height * (t.height_ratio / ratio_sum))
        for t in grammar.tiers
    ]


def calc_bay_count(seg_len: float, avg_w: float) -> int:
    n = max(1, int(math.floor(seg_len / (avg_w * 0.98))))
    if seg_len / n > avg_w * 1.55:
        n += 1
    return n


def compute_segment_seams(
    s_offset: float, seg_len: float, rhythm_ids: Sequence[str], catalog_map: Dict[str, Dict[str, Any]]
) -> List[float]:
    if seg_len <= 0.15:
        return [s_offset]
    avg_w = float(np.mean([catalog_map[m]["width"] for m in rhythm_ids]))
    if seg_len < avg_w * 0.70:
        return [s_offset, s_offset + seg_len]
    n_bays = calc_bay_count(seg_len, avg_w)
    actual_w = seg_len / n_bays
    return [s_offset + b * actual_w for b in range(n_bays + 1)]


def make_outward_box_2d(
    p0: np.ndarray, edir: np.ndarray, out_n: np.ndarray, s_center: float, width: float, out_start: float, out_end: float
) -> Polygon:
    c = p0 + edir * s_center
    hw = width * 0.5
    pts = [
        c - edir * hw + out_n * out_start,
        c + edir * hw + out_n * out_start,
        c + edir * hw + out_n * out_end,
        c - edir * hw + out_n * out_end,
    ]
    return Polygon([(float(x), float(y)) for x, y in pts])


def extract_1d_intervals_on_edge(
    p0: np.ndarray, p1: np.ndarray, zone_poly_2d: Polygon, s_min: float, s_max: float
) -> List[Tuple[float, float]]:
    line = LineString([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
    inter = line.intersection(zone_poly_2d)
    if inter.is_empty:
        return []
    vec = p1 - p0
    elen = float(np.linalg.norm(vec))
    if elen < 1e-6:
        return []
    edir = vec / elen
    geoms = [inter] if inter.geom_type == "LineString" else (list(inter.geoms) if hasattr(inter, "geoms") else [])
    intervals: List[Tuple[float, float]] = []
    for g in geoms:
        if g.geom_type == "LineString" and g.length > 0.05:
            ss = [float(np.dot(np.array(c[:2]) - p0, edir)) for c in g.coords]
            a, b = max(s_min, min(ss)), min(s_max, max(ss))
            if b - a > 0.05:
                intervals.append((a, b))
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for a, b in intervals[1:]:
        if a <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def split_wall_around_slots(s_start: float, s_end: float, slots: Sequence[Dict[str, Any]]) -> List[Tuple[float, float]]:
    ordered = sorted(slots, key=lambda x: x["s0"])
    segs, cur = [], s_start
    for sl in ordered:
        if sl["s0"] > cur + 0.05:
            segs.append((cur, sl["s0"]))
        cur = max(cur, sl["s1"])
    if s_end > cur + 0.05:
        segs.append((cur, s_end))
    return segs


def check_3d_wall_fit(
    tiers_meta: Sequence[Dict[str, Any]],
    edge_info: Dict[str, Any],
    s_center: float,
    width: float,
    depth: float,
    z_min: float,
    z_max: float,
    end_margin: float = 0.45,
    lat_clear: float = 0.35,
) -> bool:
    elen = edge_info["elen"]
    if s_center - width * 0.5 < end_margin or s_center + width * 0.5 > elen - end_margin:
        return False
    back_box = make_outward_box_2d(edge_info["p0"], edge_info["edir"], edge_info["out_n"], s_center, width, -0.28, -0.04)
    out_box = make_outward_box_2d(edge_info["p0"], edge_info["edir"], edge_info["out_n"], s_center, width + lat_clear, 0.16, depth + 0.25)
    has_backing = False
    for t in tiers_meta:
        if t["z1"] > z_min + 0.15 and t["z0"] < z_max - 0.15:
            has_backing = True
            if back_box.difference(t["poly"]).area > 1e-3:
                return False
        if t["z1"] > z_min - 0.15 and t["z0"] < z_max + 0.15:
            if out_box.intersects(t["poly"]):
                return False
    return has_backing


def rank_edges_by_dir(
    edges: Sequence[Dict[str, Any]], selector: str, avoid_balcony: bool = False, exclude_fire_rescue: bool = False
) -> List[Dict[str, Any]]:
    dir_vecs = {"S": (0, -1), "N": (0, 1), "E": (1, 0), "W": (-1, 0)}
    valid = [e for e in edges if e["elen"] >= 2.5 and not (exclude_fire_rescue and e.get("is_fire_rescue_side", False))]
    if not valid:
        return []
    balc_pen = lambda e: -25.0 if (avoid_balcony and e.get("has_balcony", False)) else 0.0
    if selector == "longest":
        return sorted(valid, key=lambda e: e["elen"] + balc_pen(e), reverse=True)
    if selector == "shortest":
        return sorted(valid, key=lambda e: e["elen"] - balc_pen(e))
    tv = np.array(dir_vecs[selector], dtype=float)
    return sorted(valid, key=lambda e: float(np.dot(e["out_n"], tv)) * 12.0 + min(e["elen"], 20.0) * 0.25 + balc_pen(e), reverse=True)


def sample_roof_point_with_clearance(
    roof_poly: Polygon, req_radius: float, placed_objs: Sequence[Tuple[float, float, float, str]],
    is_helipad: bool = False, prefer_far_from: Optional[Tuple[float, float]] = None,
) -> Optional[Tuple[float, float]]:
    radii_try = (req_radius,) if is_helipad else (req_radius, req_radius * 0.85, max(0.8, req_radius * 0.68))
    for r in radii_try:
        safe = roof_poly.buffer(-r, join_style=2)
        if safe.is_empty:
            continue
        if safe.geom_type == "MultiPolygon":
            safe = max(safe.geoms, key=lambda g: g.area)
        if safe.area < 0.25:
            continue
        rp = safe.representative_point()
        cands = [(float(rp.x), float(rp.y))]
        minx, miny, maxx, maxy = safe.bounds
        nx = max(4, int((maxx - minx) / 1.6) + 1)
        ny = max(4, int((maxy - miny) / 1.6) + 1)
        for gx in np.linspace(minx, maxx, nx):
            for gy in np.linspace(miny, maxy, ny):
                if safe.contains(Point(gx, gy)):
                    cands.append((float(gx), float(gy)))
        if prefer_far_from is not None:
            fx, fy = prefer_far_from
            cands.sort(key=lambda pt: math.hypot(pt[0] - fx, pt[1] - fy), reverse=True)
        for cx, cy in cands:
            ok = True
            for px, py, pr, pname in placed_objs:
                min_edge_gap = 5.05 if (is_helipad or pname == "helipad_deck") else 1.25
                if math.hypot(cx - px, cy - py) < (r + pr + min_edge_gap):
                    ok = False
                    break
            if ok:
                return (cx, cy)
    return None


class SpatialOccupancy3D:
    """3D 实体防碰撞 + 功能净空 + 2m 防火禁开窗区 + 消防救援口台账管理器。"""

    def __init__(self) -> None:
        self.solids: List[Tuple[Polygon, float, float, str]] = []
        self.clearances: List[Tuple[Polygon, float, float, str]] = []
        self.wall_no_opening_zones: List[Tuple[Polygon, float, float, str]] = []
        self.fire_rescue_windows: List[Dict[str, Any]] = []

    @staticmethod
    def _overlaps_2d(p1: Polygon, p2: Polygon) -> bool:
        return p1.intersects(p2) and (p1.intersection(p2).area > 1e-4)

    def can_place(
        self, solid_poly: Polygon, z0: float, z1: float, clearance_poly: Optional[Polygon] = None, z_pad: float = 0.05
    ) -> bool:
        for sp, oz0, oz1, _ in self.solids:
            if not (z1 - z_pad <= oz0 or z0 + z_pad >= oz1) and self._overlaps_2d(solid_poly, sp):
                return False
        for cp, oz0, oz1, _ in self.clearances:
            if not (z1 - z_pad <= oz0 or z0 + z_pad >= oz1) and self._overlaps_2d(solid_poly, cp):
                return False
        if clearance_poly is not None:
            for sp, oz0, oz1, _ in self.solids:
                if not (z1 - z_pad <= oz0 or z0 + z_pad >= oz1) and self._overlaps_2d(clearance_poly, sp):
                    return False
        return True

    def register(
        self, solid_poly: Polygon, z0: float, z1: float, label: str = "", clearance_poly: Optional[Polygon] = None
    ) -> None:
        self.solids.append((solid_poly, z0, z1, label))
        if clearance_poly is not None:
            self.clearances.append((clearance_poly, z0, z1, label + "_clear"))

    def register_no_opening_zone(self, zone_poly_2d: Polygon, z0: float, z1: float, label: str = "stair_2m_fire_sep") -> None:
        self.wall_no_opening_zones.append((zone_poly_2d, z0, z1, label))

    def get_no_opening_intervals(
        self, p0: np.ndarray, p1: np.ndarray, zf0: float, zf1: float, s_min: float, s_max: float
    ) -> List[Tuple[float, float]]:
        all_ivs: List[Tuple[float, float]] = []
        for zp, oz0, oz1, _ in self.wall_no_opening_zones:
            if not (zf1 - 0.05 <= oz0 or zf0 + 0.05 >= oz1):
                all_ivs.extend(extract_1d_intervals_on_edge(p0, p1, zp, s_min, s_max))
        if not all_ivs:
            return []
        all_ivs.sort()
        merged = [all_ivs[0]]
        for a, b in all_ivs[1:]:
            if a <= merged[-1][1] + 0.05:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    def register_fire_rescue_window(
        self, edge_idx: int, s_center: float, clear_w: float, clear_h: float,
        z0: float, z1: float, clearance_poly: Polygon, floor_idx: int
    ) -> None:
        self.fire_rescue_windows.append({
            "edge_idx": edge_idx, "s_center": round(s_center, 2),
            "clear_w": round(clear_w, 2), "clear_h": round(clear_h, 2),
            "z0": round(z0, 2), "z1": round(z1, 2), "floor_idx": floor_idx,
        })
        self.clearances.append((clearance_poly, z0, z1, f"fire_rescue_f{floor_idx + 1}"))


def _compute_roof_mrr_frame(poly: Polygon):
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


class RoofLayoutPlanner2D:
    """屋顶主轴对齐 2D OBB 排布器（含窄 L 形屋顶紧凑回退）。"""

    def __init__(self, roof_poly: Polygon, parapet_margin: float = 1.15) -> None:
        self.roof_poly = orient(roof_poly, sign=1.0)
        self.parapet_margin = parapet_margin
        self.u_dir, self.v_dir, self.yaw, self.L_u, self.W_v, self.origin = _compute_roof_mrr_frame(self.roof_poly)
        self.safe_poly = self.roof_poly.buffer(-parapet_margin, join_style=2)
        if self.safe_poly.is_empty or self.safe_poly.area < 12.0:
            self.safe_poly = self.roof_poly.buffer(-0.45, join_style=2)
        if self.safe_poly.geom_type == "MultiPolygon":
            self.safe_poly = max(self.safe_poly.geoms, key=lambda g: g.area)
        self.placed: List[Dict[str, Any]] = []

    def _to_world(self, u: float, v: float) -> np.ndarray:
        return self.origin + self.u_dir * u + self.v_dir * v

    def _make_obb(self, cx: float, cy: float, span_u: float, span_v: float) -> Polygon:
        hw, hh = span_u * 0.5, span_v * 0.5
        c = np.array([cx, cy], dtype=float)
        pts = [
            c - self.u_dir * hw - self.v_dir * hh,
            c + self.u_dir * hw - self.v_dir * hh,
            c + self.u_dir * hw + self.v_dir * hh,
            c - self.u_dir * hw + self.v_dir * hh,
        ]
        return Polygon([(float(x), float(y)) for x, y in pts])

    def _check_clearance(self, cand_poly: Polygon, is_helipad: bool = False) -> bool:
        if is_helipad:
            bp = self.roof_poly.buffer(-0.45, join_style=2)
            if bp.is_empty or not bp.contains(cand_poly):
                return False
        else:
            if self.safe_poly.is_empty or not self.safe_poly.contains(cand_poly):
                return False
        for item in self.placed:
            min_gap = 5.05 if (is_helipad or item["is_helipad"]) else 1.20
            if cand_poly.distance(item["poly"]) < min_gap:
                return False
        return True

    def place_circle(self, name: str, radius: float, is_helipad: bool = False, prefer_center: bool = True, commit: bool = True) -> Optional[Dict[str, Any]]:
        safe = self.roof_poly.buffer(-(radius + 0.50), join_style=2)
        if safe.is_empty:
            return None
        if safe.geom_type == "MultiPolygon":
            safe = max(safe.geoms, key=lambda g: g.area)
        cands = [(float(safe.representative_point().x), float(safe.representative_point().y))]
        minx, miny, maxx, maxy = safe.bounds
        for gx in np.linspace(minx, maxx, max(5, int((maxx - minx) / 1.8) + 1)):
            for gy in np.linspace(miny, maxy, max(5, int((maxy - miny) / 1.8) + 1)):
                if safe.contains(Point(gx, gy)):
                    cands.append((float(gx), float(gy)))
        if prefer_center:
            rc = self.roof_poly.centroid
            cands.sort(key=lambda pt: math.hypot(pt[0] - rc.x, pt[1] - rc.y))
        for cx, cy in cands:
            cpoly = Point(cx, cy).buffer(radius, resolution=16)
            if self._check_clearance(cpoly, is_helipad=is_helipad):
                rec = {"name": name, "poly": cpoly, "center": (cx, cy), "size_uv": (radius * 2, radius * 2), "is_helipad": is_helipad, "yaw": self.yaw}
                if commit:
                    self.placed.append(rec)
                return rec
        return None

    def place_rect(
        self, name: str, local_x: float, local_y: float, allow_rotate90: bool = True,
        prefer_far_from: Optional[Tuple[float, float]] = None, prefer_near_edge: bool = False, commit: bool = True,
    ) -> Optional[Dict[str, Any]]:
        orientations = [(local_x, local_y, self.yaw)]
        if allow_rotate90 and abs(local_x - local_y) > 0.35:
            orientations.append((local_y, local_x, self.yaw + math.pi * 0.5))
        u_vals = np.linspace(-self.L_u * 0.46, self.L_u * 0.46, max(7, int(self.L_u / 1.4) + 1))
        v_vals = np.linspace(-self.W_v * 0.46, self.W_v * 0.46, max(7, int(self.W_v / 1.4) + 1))
        grid_pts = []
        for u in u_vals:
            for v in v_vals:
                wp = self._to_world(float(u), float(v))
                if self.safe_poly.contains(Point(wp[0], wp[1])):
                    grid_pts.append((float(wp[0]), float(wp[1]), float(u), float(v)))
        if not grid_pts and not self.safe_poly.is_empty:
            rp = self.safe_poly.representative_point()
            grid_pts = [(float(rp.x), float(rp.y), 0.0, 0.0)]

        if prefer_far_from is not None:
            fx, fy = prefer_far_from
            grid_pts.sort(key=lambda g: math.hypot(g[0] - fx, g[1] - fy), reverse=True)
        elif prefer_near_edge:
            grid_pts.sort(key=lambda g: abs(g[2]) + abs(g[3]), reverse=True)
        else:
            grid_pts.sort(key=lambda g: abs(g[2]) + abs(g[3]))

        for span_u, span_v, use_yaw in orientations:
            for cx, cy, _, _ in grid_pts:
                obb = self._make_obb(cx, cy, span_u, span_v)
                if self._check_clearance(obb, is_helipad=False):
                    rec = {"name": name, "poly": obb, "center": (cx, cy), "size_uv": (local_x, local_y), "is_helipad": False, "yaw": use_yaw}
                    if commit:
                        self.placed.append(rec)
                    return rec
        return None

    def total_occupied_area(self) -> float:
        return float(sum(item["poly"].area for item in self.placed))