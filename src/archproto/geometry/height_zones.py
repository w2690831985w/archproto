from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union


class HeightZoneSpec(BaseModel):
    """单个建筑高度分区（2D 多边形 + 起止标高 [base_z_m, height_m] + 可选悬空连廊/屋顶/色彩/优先级）。"""

    zone_id: str = Field(default="zone_1")
    polygon: List[List[float]] = Field(min_length=3)
    base_z_m: float = Field(default=0.0, ge=0.0, le=220.0)
    height_m: float = Field(gt=2.5, le=260.0)
    zone_kind: Literal["auto", "solid", "skybridge"] = Field(default="auto")
    priority: int = Field(default=0)
    roof_type: Optional[str] = Field(default=None)
    color_hex: str = Field(default="")
    mat_id: str = Field(default="auto")

    @field_validator("polygon", mode="before")
    @classmethod
    def _clean_poly(cls, v: Any) -> List[List[float]]:
        pts = [[float(p[0]), float(p[1])] for p in v]
        if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
            pts = pts[:-1]
        return pts

    @property
    def is_skybridge(self) -> bool:
        return self.zone_kind == "skybridge" or (self.zone_kind == "auto" and self.base_z_m > 0.5)

    def to_shapely(self) -> Polygon:
        p = Polygon(self.polygon).buffer(0)
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area)
        return orient(p, sign=1.0)


class RectZoneInput(BaseModel):
    """参数化矩形分区输入（支持 base_z_m > 0 定义悬空连廊）。"""

    x: float = 0.0
    y: float = 0.0
    w: float = Field(gt=2.0)
    d: float = Field(gt=2.0)
    base_z_m: float = Field(default=0.0, ge=0.0, le=220.0)
    height_m: float = Field(gt=2.5, le=260.0)
    zone_kind: Literal["auto", "solid", "skybridge"] = Field(default="auto")
    zone_id: Optional[str] = None
    priority: int = 0
    roof_type: Optional[str] = None
    color_hex: str = ""


class HeightZoningPlan(BaseModel):
    """结构化建筑分区域高度控制方案（支持简单图形划分、折线多段、重叠矩形、双塔悬空连廊、条带切分及显式多边形）。"""

    mode: Literal[
        "l_shape",
        "polyline",
        "overlapping_rects",
        "twin_towers_skybridge",
        "strip_split",
        "explicit_polygons",
    ] = Field(default="l_shape")

    # 通用高度序列（如 L 型两段 [h1, h2]、折线型每折 [h1, h2, h3, ...]、重叠矩形 [h1, h2]、双塔 [h_left, h_right]）
    heights: List[float] = Field(default_factory=list)
    ratios: Optional[List[float]] = Field(default=None)
    zone_colors: Optional[List[str]] = Field(default=None)
    zone_roofs: Optional[List[Optional[str]]] = Field(default=None)

    # L 型参数（可作用于已有 L 型底面，也可纯参数生成）
    wing_order: Literal["long_short", "short_long", "W_to_E", "S_to_N"] = Field(default="long_short")
    corner_owner: Literal["taller", "shorter", "wing_1", "wing_2"] = Field(default="taller")
    l_dims: Optional[Dict[str, float]] = Field(default=None)  # e.g. {"w1": 24, "d1": 10, "w2": 10, "d2": 18}

    # 折线型参数（中心线点列 + 建筑进深宽度）
    polyline_points: Optional[List[List[float]]] = Field(default=None)
    polyline_width_m: float = Field(default=10.0, ge=4.0, le=30.0)

    # 重叠矩形参数（如两个四分之一重叠矩形）
    rect_size: Optional[List[float]] = Field(default=None)  # [w, d]
    overlap_ratio: float = Field(default=0.25, ge=0.0, le=0.85)
    overlap_corner: Literal["NE", "NW", "SE", "SW"] = Field(default="NE")
    rects: Optional[List[RectZoneInput]] = Field(default=None)

    # 双塔悬空连廊参数（mode="twin_towers_skybridge" 或附加任意模式上的 skybridges 列表）
    tower_size: Optional[List[float]] = Field(default=None)  # [w, d]
    tower_gap_m: float = Field(default=14.0, ge=4.0, le=40.0)
    bridge_base_z_m: float = Field(default=12.0, ge=3.5, le=200.0)
    bridge_height_m: float = Field(default=18.0, ge=6.5, le=240.0)
    bridge_width_m: float = Field(default=7.5, ge=3.0, le=20.0)
    skybridges: Optional[List[RectZoneInput]] = Field(default=None)

    # 条带切分轴向（用于任意多边形）
    split_axis: Literal["long", "short", "W_to_E", "S_to_N"] = Field(default="long")

    # 显式多边形分区
    zones: Optional[List[HeightZoneSpec]] = Field(default=None)

    # 原点偏移（纯参数化生成时使用）
    origin_xy: List[float] = Field(default_factory=lambda: [0.0, 0.0])


def _clean_polygon(geom: Any, min_area: float = 0.5) -> List[Polygon]:
    """提取合法、逆时针定向的非退化多边形列表。"""
    if geom is None or geom.is_empty:
        return []
    g = geom.buffer(0)
    polys: List[Polygon] = []
    if isinstance(g, Polygon):
        if g.area >= min_area:
            polys.append(orient(g.simplify(0.01, preserve_topology=True), sign=1.0))
    elif isinstance(g, MultiPolygon):
        for sub in g.geoms:
            if sub.area >= min_area:
                polys.append(orient(sub.simplify(0.01, preserve_topology=True), sign=1.0))
    elif hasattr(g, "geoms"):
        for sub in g.geoms:
            polys.extend(_clean_polygon(sub, min_area=min_area))
    return polys


def _poly_to_xy(poly: Polygon) -> List[List[float]]:
    p = orient(poly, sign=1.0)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in list(p.exterior.coords)[:-1]]


def _rect_poly(x0: float, y0: float, w: float, d: float) -> Polygon:
    return orient(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]), sign=1.0)


def _principal_frame(poly: Polygon) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """返回多边形最小外接矩形的 (origin, u_dir, v_dir, L_u, W_v)，其中 u_dir 为长轴。"""
    mrr = orient(poly, sign=1.0).minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)[:-1]
    e0 = np.array(mc[1], dtype=float) - np.array(mc[0], dtype=float)
    e1 = np.array(mc[2], dtype=float) - np.array(mc[1], dtype=float)
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if l0 >= l1:
        u_dir, v_dir, lu, wv = e0 / max(l0, 1e-9), e1 / max(l1, 1e-9), l0, l1
    else:
        u_dir, v_dir, lu, wv = e1 / max(l1, 1e-9), -e0 / max(l0, 1e-9), l1, l0
    if u_dir[0] * v_dir[1] - u_dir[1] * v_dir[0] < 0:
        v_dir = -v_dir
    c = mrr.centroid
    return np.array([float(c.x), float(c.y)], dtype=float), u_dir, v_dir, lu, wv


def _to_local_poly(poly: Polygon, origin: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray) -> Polygon:
    coords = []
    for x, y in list(poly.exterior.coords)[:-1]:
        d = np.array([x, y], dtype=float) - origin
        coords.append((float(np.dot(d, u_dir)), float(np.dot(d, v_dir))))
    return orient(Polygon(coords).buffer(0), sign=1.0)


def _from_local_poly(poly: Polygon, origin: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray) -> Polygon:
    coords = []
    for u, v in list(poly.exterior.coords)[:-1]:
        wp = origin + u_dir * float(u) + v_dir * float(v)
        coords.append((float(wp[0]), float(wp[1])))
    return orient(Polygon(coords).buffer(0), sign=1.0)


def _find_reflex_vertices(poly: Polygon) -> List[int]:
    """查找逆时针多边形中的所有凹顶点索引（内角 > 180°）。"""
    coords = list(orient(poly, sign=1.0).exterior.coords)[:-1]
    n = len(coords)
    reflex: List[int] = []
    for i in range(n):
        p_prev = np.array(coords[(i - 1) % n], dtype=float)
        p_curr = np.array(coords[i], dtype=float)
        p_next = np.array(coords[(i + 1) % n], dtype=float)
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        cross = float(v1[0] * v2[1] - v1[1] * v2[0]) / (l1 * l2)
        if cross < -0.15:
            reflex.append(i)
    return reflex


def decompose_l_shape_footprint(
    footprint_poly: Polygon,
    heights: Sequence[float],
    wing_order: str = "long_short",
    corner_owner: str = "taller",
    zone_colors: Optional[Sequence[str]] = None,
    zone_roofs: Optional[Sequence[Optional[str]]] = None,
) -> List[HeightZoneSpec]:
    """将 L 型多边形自动划分为两段（主翼 + 副翼），并根据 corner_owner 归属转角重叠区。"""
    if len(heights) < 2:
        h0 = float(heights[0]) if heights else 18.0
        return [HeightZoneSpec(zone_id="wing_1", polygon=_poly_to_xy(footprint_poly), height_m=h0)]

    h1, h2 = float(heights[0]), float(heights[1])
    poly = orient(footprint_poly.buffer(0), sign=1.0)
    origin, u_dir, v_dir, lu, wv = _principal_frame(poly)
    loc = _to_local_poly(poly, origin, u_dir, v_dir)
    minx, miny, maxx, maxy = loc.bounds
    coords = list(loc.exterior.coords)[:-1]
    reflex = _find_reflex_vertices(loc)

    wings_local: List[Polygon] = []
    if len(reflex) == 1:
        rx, ry = coords[reflex[0]]
        # 用凹点 (rx, ry) 的水平线和竖直线将 L 型切成 3 块：wing_u, wing_v, corner
        pad = max(lu, wv) + 5.0
        quads = [
            _rect_poly(minx - pad, miny - pad, (rx - (minx - pad)), (ry - (miny - pad))),
            _rect_poly(rx, miny - pad, (maxx + pad - rx), (ry - (miny - pad))),
            _rect_poly(minx - pad, ry, (rx - (minx - pad)), (maxy + pad - ry)),
            _rect_poly(rx, ry, (maxx + pad - rx), (maxy + pad - ry)),
        ]
        pieces = []
        for qi, q in enumerate(quads):
            inter = loc.intersection(q)
            ps = _clean_polygon(inter, min_area=1.0)
            if ps:
                pieces.append((qi, max(ps, key=lambda g: g.area)))

        if len(pieces) == 3:
            # 找出同时与另外两块共边（交线长度 > 0.5m，排除仅共顶点的两臂）的转角块（corner）
            adj_counts = []
            for idx_a, (_, pa) in enumerate(pieces):
                cnt = sum(
                    1 for idx_b, (_, pb) in enumerate(pieces)
                    if idx_a != idx_b and pa.buffer(1e-3).intersection(pb.buffer(1e-3)).length > 0.5
                )
                adj_counts.append((cnt, idx_a))
            adj_counts.sort(reverse=True)
            corner_i = adj_counts[0][1]
            corner_poly = pieces[corner_i][1]
            arm_polys = [pieces[i][1] for i in range(3) if i != corner_i]

            # 构建两翼（先暂含转角来测算翼长，再按 wing_order 排序）
            arm_with_corner = []
            for a in arm_polys:
                u = unary_union([a.buffer(1e-3, join_style=2), corner_poly.buffer(1e-3, join_style=2)]).buffer(-1e-3, join_style=2)
                uc = _clean_polygon(u, min_area=1.0)
                arm_with_corner.append(max(uc, key=lambda g: g.area) if uc else a)
            arm_world = [_from_local_poly(a, origin, u_dir, v_dir) for a in arm_with_corner]
            raw_arms_world = [_from_local_poly(a, origin, u_dir, v_dir) for a in arm_polys]
            corner_world = _from_local_poly(corner_poly, origin, u_dir, v_dir)

            def _sort_key(idx: int) -> float:
                p_full = arm_world[idx]
                p_raw = raw_arms_world[idx]
                _, _, _, l_arm, _ = _principal_frame(p_full)
                if wing_order == "long_short":
                    return -l_arm
                if wing_order == "short_long":
                    return l_arm
                if wing_order == "W_to_E":
                    return float(p_raw.centroid.x)
                if wing_order == "S_to_N":
                    return float(p_raw.centroid.y)
                return -l_arm

            order = sorted([0, 1], key=_sort_key)
            w0_raw, w1_raw = raw_arms_world[order[0]], raw_arms_world[order[1]]

            if corner_owner == "wing_1" or (corner_owner == "taller" and h1 >= h2) or (corner_owner == "shorter" and h1 <= h2):
                p0_fin = unary_union([w0_raw, corner_world]).buffer(0)
                p1_fin = w1_raw
            else:
                p0_fin = w0_raw
                p1_fin = unary_union([w1_raw, corner_world]).buffer(0)

            c0 = _clean_polygon(p0_fin, min_area=1.0)
            c1 = _clean_polygon(p1_fin, min_area=1.0)
            if c0 and c1:
                wings_local = [c0[0], c1[0]]

    if len(wings_local) != 2:
        # 回退到沿主轴二等分
        return decompose_strip_zones(
            poly, [h1, h2], axis="long", zone_colors=zone_colors, zone_roofs=zone_roofs
        )

    out: List[HeightZoneSpec] = []
    for idx, (wp, hv) in enumerate(zip(wings_local, [h1, h2])):
        out.append(
            HeightZoneSpec(
                zone_id=f"wing_{idx + 1}",
                polygon=_poly_to_xy(wp),
                height_m=hv,
                color_hex=zone_colors[idx] if (zone_colors and idx < len(zone_colors)) else "",
                roof_type=zone_roofs[idx] if (zone_roofs and idx < len(zone_roofs)) else None,
            )
        )
    return out


def build_l_shape_zones(
    w1: float = 24.0,
    d1: float = 10.0,
    w2: float = 10.0,
    d2: float = 18.0,
    heights: Sequence[float] = (12.0, 24.0),
    origin_xy: Sequence[float] = (0.0, 0.0),
    corner_owner: str = "taller",
    zone_colors: Optional[Sequence[str]] = None,
    zone_roofs: Optional[Sequence[Optional[str]]] = None,
) -> List[HeightZoneSpec]:
    """纯参数生成 L 型两段高度分区：底横段 (w1 x d1) + 左/右竖段 (w2 x d2)。"""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    h1 = float(heights[0]) if len(heights) >= 1 else 12.0
    h2 = float(heights[1]) if len(heights) >= 2 else 24.0

    # 两段在左下角 (ox, oy)-(ox+w2, oy+d1) 重叠，由 corner_owner 或较高段主导
    p1 = _rect_poly(ox, oy, w1, d1)
    p2 = _rect_poly(ox, oy, w2, d2)

    if corner_owner == "wing_1":
        p2 = p2.difference(p1)
    elif corner_owner == "wing_2":
        p1 = p1.difference(p2)
    elif corner_owner == "shorter":
        if h1 <= h2:
            p2 = p2.difference(p1)
        else:
            p1 = p1.difference(p2)
    # corner_owner == "taller": 保持自然重叠，水平切片按 max height 自动由高段接管转角

    out: List[HeightZoneSpec] = []
    for idx, (poly, hv, zid) in enumerate([(p1, h1, "l_wing_1"), (p2, h2, "l_wing_2")]):
        ps = _clean_polygon(poly, min_area=1.0)
        if ps:
            out.append(
                HeightZoneSpec(
                    zone_id=zid,
                    polygon=_poly_to_xy(ps[0]),
                    height_m=hv,
                    color_hex=zone_colors[idx] if (zone_colors and idx < len(zone_colors)) else "",
                    roof_type=zone_roofs[idx] if (zone_roofs and idx < len(zone_roofs)) else None,
                )
            )
    return out


def build_polyline_zones(
    points: Sequence[Sequence[float]],
    width_m: float,
    segment_heights: Sequence[float],
    zone_colors: Optional[Sequence[str]] = None,
    zone_roofs: Optional[Sequence[Optional[str]]] = None,
) -> List[HeightZoneSpec]:
    """根据折线中心点列 + 进深宽度，为每一折生成无缝衔接的矩形条带分区。"""
    if len(points) < 2:
        raise ValueError("折线至少需要 2 个顶点")
    n_seg = len(points) - 1
    hw = float(width_m) * 0.5
    out: List[HeightZoneSpec] = []

    for i in range(n_seg):
        p0 = np.array(points[i], dtype=float)
        p1 = np.array(points[i + 1], dtype=float)
        vec = p1 - p0
        seg_len = float(np.linalg.norm(vec))
        if seg_len < 1.0:
            continue
        u = vec / seg_len
        n = np.array([-u[1], u[0]], dtype=float)

        # 在内部折点处向外延伸 hw，使相邻两段在拐角处完整重叠（无缺口）
        ext_start = hw if i > 0 else 0.0
        ext_end = hw if i < n_seg - 1 else 0.0
        a = p0 - u * ext_start
        b = p1 + u * ext_end

        corners = [
            a - n * hw,
            b - n * hw,
            b + n * hw,
            a + n * hw,
        ]
        poly = orient(Polygon([(float(c[0]), float(c[1])) for c in corners]).buffer(0), sign=1.0)
        hv = float(segment_heights[i]) if i < len(segment_heights) else float(segment_heights[-1])
        out.append(
            HeightZoneSpec(
                zone_id=f"seg_{i + 1}",
                polygon=_poly_to_xy(poly),
                height_m=hv,
                color_hex=zone_colors[i] if (zone_colors and i < len(zone_colors)) else "",
                roof_type=zone_roofs[i] if (zone_roofs and i < len(zone_roofs)) else None,
            )
        )
    return out


def build_overlapping_rects_zones(
    w: float = 16.0,
    d: float = 12.0,
    overlap_ratio: float = 0.25,
    heights: Sequence[float] = (12.0, 24.0),
    corner: str = "NE",
    origin_xy: Sequence[float] = (0.0, 0.0),
    zone_colors: Optional[Sequence[str]] = None,
    zone_roofs: Optional[Sequence[Optional[str]]] = None,
) -> List[HeightZoneSpec]:
    """生成两个按面积比 overlap_ratio 重叠的矩形分区（默认 0.25 = 四分之一重叠）。"""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    h1 = float(heights[0]) if len(heights) >= 1 else 12.0
    h2 = float(heights[1]) if len(heights) >= 2 else 24.0

    # overlap_area = (f * w) * (f * d) = f^2 * (w * d) => f = sqrt(overlap_ratio)
    r = max(0.0, min(0.85, float(overlap_ratio)))
    f = math.sqrt(r)
    dx = (1.0 - f) * w
    dy = (1.0 - f) * d

    sx = dx if "E" in corner.upper() else -dx
    sy = dy if "N" in corner.upper() else -dy

    r1 = _rect_poly(ox, oy, w, d)
    r2 = _rect_poly(ox + sx, oy + sy, w, d)

    out: List[HeightZoneSpec] = []
    for idx, (rp, hv, zid) in enumerate([(r1, h1, "rect_1"), (r2, h2, "rect_2")]):
        out.append(
            HeightZoneSpec(
                zone_id=zid,
                polygon=_poly_to_xy(rp),
                height_m=hv,
                color_hex=zone_colors[idx] if (zone_colors and idx < len(zone_colors)) else "",
                roof_type=zone_roofs[idx] if (zone_roofs and idx < len(zone_roofs)) else None,
            )
        )
    return out


def decompose_strip_zones(
    footprint_poly: Polygon,
    heights: Sequence[float],
    axis: str = "long",
    ratios: Optional[Sequence[float]] = None,
    zone_colors: Optional[Sequence[str]] = None,
    zone_roofs: Optional[Sequence[Optional[str]]] = None,
) -> List[HeightZoneSpec]:
    """将任意多边形沿主轴/东西/南北方向按比例切分为 N 个不同高度的条带分区。"""
    n = len(heights)
    if n == 0:
        return []
    poly = orient(footprint_poly.buffer(0), sign=1.0)
    if n == 1:
        return [HeightZoneSpec(zone_id="strip_1", polygon=_poly_to_xy(poly), height_m=float(heights[0]))]

    if ratios and len(ratios) == n and sum(ratios) > 1e-6:
        rs = [float(r) / sum(ratios) for r in ratios]
    else:
        rs = [1.0 / n] * n

    origin, u_dir, v_dir, lu, wv = _principal_frame(poly)
    if axis == "short":
        u_dir, v_dir = v_dir, -u_dir
    elif axis == "W_to_E":
        u_dir, v_dir = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    elif axis == "S_to_N":
        u_dir, v_dir = np.array([0.0, 1.0]), np.array([-1.0, 0.0])

    loc = _to_local_poly(poly, origin, u_dir, v_dir)
    minx, miny, maxx, maxy = loc.bounds
    span_x = maxx - minx
    pad = max(span_x, maxy - miny) + 5.0

    out: List[HeightZoneSpec] = []
    cur_x = minx
    for idx, (r, hv) in enumerate(zip(rs, heights)):
        nxt_x = maxx if idx == n - 1 else (cur_x + span_x * r)
        clip_box = _rect_poly(cur_x - 1e-4, miny - pad, (nxt_x - cur_x) + 2e-4, (maxy - miny) + 2.0 * pad)
        inter = loc.intersection(clip_box)
        for sub_i, sp in enumerate(_clean_polygon(inter, min_area=1.0)):
            wp = _from_local_poly(sp, origin, u_dir, v_dir)
            out.append(
                HeightZoneSpec(
                    zone_id=f"strip_{idx + 1}" if sub_i == 0 else f"strip_{idx + 1}_{sub_i + 1}",
                    polygon=_poly_to_xy(wp),
                    height_m=float(hv),
                    color_hex=zone_colors[idx] if (zone_colors and idx < len(zone_colors)) else "",
                    roof_type=zone_roofs[idx] if (zone_roofs and idx < len(zone_roofs)) else None,
                )
            )
        cur_x = nxt_x
    return out


def _extract_heights_from_text(text: str, floor_h_default: float = 3.5) -> List[float]:
    """从中文或英文结构化提示词中提取有序高度列表（支持 米/m 和 层/F）。"""
    out: List[float] = []
    # 匹配 "12米", "24.5m", "4层", "8F"
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(米|m(?![a-zA-Z])|层|f(?![a-zA-Z]))", re.IGNORECASE)
    for m in pattern.finditer(text):
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit in ("层", "f"):
            val = round(val * floor_h_default, 2)
        if 2.8 <= val <= 260.0:
            out.append(val)
    return out


def build_twin_towers_skybridge_zones(
    tower_w: float = 11.0,
    tower_d: float = 20.0,
    gap_m: float = 14.0,
    tower_heights: Sequence[float] = (28.0, 24.0),
    bridge_base_z_m: float = 14.0,
    bridge_height_m: float = 20.0,
    bridge_width_m: float = 7.5,
    origin_xy: Sequence[float] = (0.0, 0.0),
    zone_colors: Optional[Sequence[str]] = None,
) -> List[HeightZoneSpec]:
    """生成双塔 + 悬空连廊高度分区（两座落地塔楼 + 悬空架起的空中连廊）。"""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    h_left = float(tower_heights[0]) if len(tower_heights) >= 1 else 28.0
    h_right = float(tower_heights[1]) if len(tower_heights) >= 2 else h_left
    b_top = min(min(h_left, h_right) - 0.5, max(bridge_base_z_m + 3.2, float(bridge_height_m)))
    b_base = max(3.5, min(float(bridge_base_z_m), b_top - 3.2))
    bw = min(tower_d - 2.0, max(3.2, float(bridge_width_m)))
    by0 = oy + (tower_d - bw) * 0.5

    p_left = _rect_poly(ox, oy, tower_w, tower_d)
    p_right = _rect_poly(ox + tower_w + gap_m, oy, tower_w, tower_d)
    # 连廊左右各插入塔楼 0.5m 确保水平切片无缝融合
    p_bridge = _rect_poly(ox + tower_w - 0.5, by0, gap_m + 1.0, bw)

    c0 = zone_colors[0] if (zone_colors and len(zone_colors) > 0) else ""
    c1 = zone_colors[1] if (zone_colors and len(zone_colors) > 1) else c0
    c2 = zone_colors[2] if (zone_colors and len(zone_colors) > 2) else ""

    return [
        HeightZoneSpec(zone_id="left_tower", polygon=_poly_to_xy(p_left), base_z_m=0.0, height_m=h_left, zone_kind="solid", color_hex=c0),
        HeightZoneSpec(zone_id="right_tower", polygon=_poly_to_xy(p_right), base_z_m=0.0, height_m=h_right, zone_kind="solid", color_hex=c1),
        HeightZoneSpec(zone_id="skybridge", polygon=_poly_to_xy(p_bridge), base_z_m=round(b_base, 2), height_m=round(b_top, 2), zone_kind="skybridge", color_hex=c2),
    ]


def parse_height_zoning_prompt(
    prompt_text: str,
    footprint_xy: Optional[Sequence[Sequence[float]]] = None,
    base_height: Optional[float] = None,
) -> Optional[HeightZoningPlan]:
    """
    将结构化中文/英文提示词解析为 HeightZoningPlan。
    支持：
    - 双塔悬空连廊：如 "双塔悬空连廊，左塔28米，右塔24米，连廊14米到20米" / "twin_towers_skybridge 28m 24m 14m..20m"
    - L型两段：如 "L型两段，长段24米，短段12米" / "L-shape: 12m, 24m"
    - 折线型多折：如 "折线型3折，各段高12m、24m、16m" / "polyline 4 segments: 10m, 22m, 14m, 26m"
    - 重叠矩形：如 "两个四分之一重叠矩形，16x12m，低区12米，高区24米" / "overlapping_rects overlap=0.25 12m 24m"
    - 条带分区：如 "东西两段，西段15m，东段28m" / "南北三段，12m/24m/18m"
    若提示词不包含分区域高度指令，返回 None。
    """
    if not prompt_text or not isinstance(prompt_text, str):
        return None
    txt = prompt_text.strip()
    low = txt.lower()

    # 0. 悬空连廊 / 空中连廊（双塔悬空连廊）
    if any(k in txt for k in ("悬空连廊", "空中连廊", "天桥连廊", "架空连廊")) or "skybridge" in low:
        # 提取连廊起止标高（如 "14米到20米" / "12m-18m" / "12m..18m" / "底标高12米、顶标高18米"）
        bridge_base, bridge_top = 12.0, 18.0
        txt_rem = txt
        range_m = re.search(
            r"(?:连廊|桥|skybridge)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:米|m|层|f)?\s*(?:到|至|-|~|\.\.)\s*(\d+(?:\.\d+)?)\s*(?:米|m|层|f)?",
            txt, re.IGNORECASE,
        )
        if range_m:
            bridge_base, bridge_top = float(range_m.group(1)), float(range_m.group(2))
            txt_rem = txt[: range_m.start()] + " " + txt[range_m.end() :]
        else:
            bz_m = re.search(r"(?:底标高|架空|起高|base_z\s*[=:])\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt, re.IGNORECASE)
            tz_m = re.search(r"(?:顶标高|连廊顶|top_z\s*[=:])\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt, re.IGNORECASE)
            if bz_m:
                bridge_base = float(bz_m.group(1))
                txt_rem = txt_rem.replace(bz_m.group(0), " ")
            if tz_m:
                bridge_top = float(tz_m.group(1))
                txt_rem = txt_rem.replace(tz_m.group(0), " ")

        # 可选连廊宽度与塔间距
        bw = 7.5
        gap = 14.0
        bw_m = re.search(r"(?:连廊宽|桥宽|bridge_w\s*[=:])\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt_rem, re.IGNORECASE)
        if bw_m:
            bw = max(3.2, min(18.0, float(bw_m.group(1))))
            txt_rem = txt_rem.replace(bw_m.group(0), " ")
        gp_m = re.search(r"(?:间距|跨度|gap\s*[=:])\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt_rem, re.IGNORECASE)
        if gp_m:
            gap = max(4.0, min(36.0, float(gp_m.group(1))))
            txt_rem = txt_rem.replace(gp_m.group(0), " ")

        tower_hs = _extract_heights_from_text(txt_rem)
        if len(tower_hs) >= 2:
            hs = tower_hs[:2]
        elif len(tower_hs) == 1:
            hs = [tower_hs[0], tower_hs[0]]
        else:
            h_def = float(base_height) if base_height else 28.0
            hs = [h_def, round(h_def * 0.85, 1)]

        if bridge_top <= bridge_base + 2.5:
            bridge_top = bridge_base + 4.2

        return HeightZoningPlan(
            mode="twin_towers_skybridge",
            heights=hs,
            tower_gap_m=gap,
            bridge_base_z_m=bridge_base,
            bridge_height_m=bridge_top,
            bridge_width_m=bw,
        )

    # 1. 重叠矩形（如四分之一重叠矩形）
    if ("重叠" in txt and "矩形" in txt) or "overlapping_rect" in low or "overlap" in low and "rect" in low:
        heights = _extract_heights_from_text(txt)
        # 剔除尺寸如 16x12m 中可能误匹配的 12m：先找 WxD 尺寸
        rect_size = None
        dim_m = re.search(r"(\d+(?:\.\d+)?)\s*[x×\*]\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt, re.IGNORECASE)
        if dim_m:
            rect_size = [float(dim_m.group(1)), float(dim_m.group(2))]
            # 重新在移除尺寸子串后的文本里提取高度
            txt_no_dim = txt[: dim_m.start()] + " " + txt[dim_m.end() :]
            heights = _extract_heights_from_text(txt_no_dim)

        overlap_ratio = 0.25
        if "四分之一" in txt or "1/4" in txt or "quarter" in low:
            overlap_ratio = 0.25
        elif "三分之一" in txt or "1/3" in txt:
            overlap_ratio = 0.333
        elif "二分之一" in txt or "一半" in txt or "1/2" in txt:
            overlap_ratio = 0.5
        else:
            ov_m = re.search(r"overlap\s*[=:]\s*(\d+(?:\.\d+)?)", low)
            if ov_m:
                overlap_ratio = float(ov_m.group(1))
                if overlap_ratio > 1.0:
                    overlap_ratio /= 100.0

        if len(heights) < 2:
            h_hi = float(base_height) if base_height else 24.0
            heights = [round(h_hi * 0.5, 1), h_hi]

        corner = "NE"
        for tok, cval in [("西北", "NW"), ("东北", "NE"), ("西南", "SW"), ("东南", "SE"), ("nw", "NW"), ("ne", "NE"), ("sw", "SW"), ("se", "SE")]:
            if tok in low:
                corner = cval
                break

        return HeightZoningPlan(
            mode="overlapping_rects",
            heights=heights[:2],
            rect_size=rect_size or [16.0, 12.0],
            overlap_ratio=overlap_ratio,
            overlap_corner=corner,  # type: ignore[arg-type]
        )

    # 2. 折线型多折（polyline / multi-bend / Z型 / U型）
    if any(k in txt for k in ("折线", "多折", "三折", "四折", "五折", "每一折", "每折", "Z型", "U型")) or "polyline" in low:
        # 提取宽度（如 "宽10米" / "width=10m"）
        width_m = 10.0
        txt_for_h = txt
        w_m = re.search(r"(?:宽|宽度|进深|width\s*[=:])\s*(\d+(?:\.\d+)?)\s*(?:米|m)?", txt, re.IGNORECASE)
        if w_m:
            width_m = max(4.0, min(30.0, float(w_m.group(1))))
            txt_for_h = txt[: w_m.start()] + " " + txt[w_m.end() :]

        heights = _extract_heights_from_text(txt_for_h)
        if len(heights) < 2:
            return None

        # 如果提示词中直接给出了折线坐标点 [(x,y), ...] 则解析，否则按段数生成典型折线
        n_seg = len(heights)
        pts_matches = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", txt)
        if len(pts_matches) >= 3:
            pts = [[float(a), float(b)] for a, b in pts_matches]
        else:
            # 按段数自动构造典型正交折线（U型 / Z型 / 多折锯齿）
            seg_l = max(14.0, width_m * 1.6)
            if "U型" in txt.upper() and n_seg == 3:
                pts = [[0.0, seg_l], [0.0, 0.0], [seg_l * 1.3, 0.0], [seg_l * 1.3, seg_l]]
            else:
                pts = [[0.0, 0.0]]
                cx, cy = 0.0, 0.0
                for si in range(n_seg):
                    if si % 2 == 0:
                        cx += seg_l
                    else:
                        cy += seg_l * (1.0 if (si // 2) % 2 == 0 else -0.8)
                    pts.append([round(cx, 2), round(cy, 2)])

        return HeightZoningPlan(
            mode="polyline",
            heights=heights,
            polyline_points=pts,
            polyline_width_m=width_m,
        )

    # 3. L 型两段
    if ("L型" in txt.upper() or "L形" in txt.upper() or "l-shape" in low or "l_shape" in low):
        heights = _extract_heights_from_text(txt)
        if len(heights) < 2:
            return None
        wing_order = "long_short"
        if "短段" in txt and "长段" in txt and txt.index("短段") < txt.index("长段"):
            wing_order = "short_long"
        elif "西段" in txt or "东段" in txt:
            wing_order = "W_to_E"
        elif "南段" in txt or "北段" in txt:
            wing_order = "S_to_N"
        return HeightZoningPlan(
            mode="l_shape",
            heights=heights[:2],
            wing_order=wing_order,  # type: ignore[arg-type]
            corner_owner="taller",
        )

    # 4. 东西 / 南北 / 分区条带切分
    if any(k in txt for k in ("东西", "南北", "分区域", "分区高度", "不同高度", "strip_split", "阶梯")):
        heights = _extract_heights_from_text(txt)
        if len(heights) >= 2:
            axis = "long"
            if "东西" in txt or ("西段" in txt and "东段" in txt):
                axis = "W_to_E"
            elif "南北" in txt or ("南段" in txt and "北段" in txt):
                axis = "S_to_N"
            return HeightZoningPlan(
                mode="strip_split",
                heights=heights,
                split_axis=axis,  # type: ignore[arg-type]
            )

    return None


def resolve_height_zones(
    plan: HeightZoningPlan,
    footprint_xy: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[List[HeightZoneSpec], List[List[float]]]:
    """
    将 HeightZoningPlan 解析为标准化的 (zones, union_footprint_xy)。
    - 若提供了 footprint_xy，则在 l_shape / strip_split 模式下直接划分该底面；
    - 在 polyline / overlapping_rects / explicit_polygons 模式下（或无底面时），生成对应分区并计算联合底面。
    """
    base_poly = orient(Polygon(footprint_xy).buffer(0), sign=1.0) if footprint_xy and len(footprint_xy) >= 3 else None

    if plan.mode == "explicit_polygons":
        zones = list(plan.zones or [])
    elif plan.mode == "twin_towers_skybridge":
        tw, td = (plan.tower_size[0], plan.tower_size[1]) if (plan.tower_size and len(plan.tower_size) >= 2) else (11.0, 20.0)
        zones = build_twin_towers_skybridge_zones(
            tower_w=tw, tower_d=td, gap_m=plan.tower_gap_m,
            tower_heights=plan.heights or [28.0, 24.0],
            bridge_base_z_m=plan.bridge_base_z_m,
            bridge_height_m=plan.bridge_height_m,
            bridge_width_m=plan.bridge_width_m,
            origin_xy=plan.origin_xy,
            zone_colors=plan.zone_colors,
        )
    elif plan.mode == "overlapping_rects":
        if plan.rects:
            zones = [
                HeightZoneSpec(
                    zone_id=r.zone_id or f"rect_{i + 1}",
                    polygon=_poly_to_xy(_rect_poly(r.x, r.y, r.w, r.d)),
                    base_z_m=r.base_z_m,
                    height_m=r.height_m,
                    zone_kind=r.zone_kind,
                    priority=r.priority,
                    roof_type=r.roof_type,
                    color_hex=r.color_hex,
                )
                for i, r in enumerate(plan.rects)
            ]
        else:
            w, d = (plan.rect_size[0], plan.rect_size[1]) if (plan.rect_size and len(plan.rect_size) >= 2) else (16.0, 12.0)
            ox, oy = plan.origin_xy[0], plan.origin_xy[1]
            if base_poly is not None:
                minx, miny, _, _ = base_poly.bounds
                ox, oy = minx, miny
            zones = build_overlapping_rects_zones(
                w=w, d=d, overlap_ratio=plan.overlap_ratio,
                heights=plan.heights or [12.0, 24.0],
                corner=plan.overlap_corner, origin_xy=(ox, oy),
                zone_colors=plan.zone_colors, zone_roofs=plan.zone_roofs,
            )
    elif plan.mode == "polyline":
        pts = plan.polyline_points
        if not pts:
            n_seg = max(2, len(plan.heights))
            seg_l = max(14.0, plan.polyline_width_m * 1.6)
            pts = [[0.0, 0.0]]
            cx, cy = 0.0, 0.0
            for si in range(n_seg):
                if si % 2 == 0:
                    cx += seg_l
                else:
                    cy += seg_l
                pts.append([cx, cy])
        zones = build_polyline_zones(
            points=pts, width_m=plan.polyline_width_m,
            segment_heights=plan.heights or [12.0, 20.0, 16.0],
            zone_colors=plan.zone_colors, zone_roofs=plan.zone_roofs,
        )
    elif plan.mode == "l_shape":
        if base_poly is not None and not plan.l_dims:
            zones = decompose_l_shape_footprint(
                base_poly,
                heights=plan.heights or [12.0, 24.0],
                wing_order=plan.wing_order,
                corner_owner=plan.corner_owner,
                zone_colors=plan.zone_colors,
                zone_roofs=plan.zone_roofs,
            )
        else:
            ld = plan.l_dims or {}
            zones = build_l_shape_zones(
                w1=float(ld.get("w1", 24.0)), d1=float(ld.get("d1", 10.0)),
                w2=float(ld.get("w2", 10.0)), d2=float(ld.get("d2", 18.0)),
                heights=plan.heights or [12.0, 24.0],
                origin_xy=plan.origin_xy,
                corner_owner=plan.corner_owner,
                zone_colors=plan.zone_colors,
                zone_roofs=plan.zone_roofs,
            )
    else:  # strip_split
        if base_poly is None:
            base_poly = _rect_poly(plan.origin_xy[0], plan.origin_xy[1], 24.0, 12.0)
        zones = decompose_strip_zones(
            base_poly,
            heights=plan.heights or [12.0, 24.0],
            axis=plan.split_axis,
            ratios=plan.ratios,
            zone_colors=plan.zone_colors,
            zone_roofs=plan.zone_roofs,
        )

    if plan.skybridges:
        for sb_i, sb in enumerate(plan.skybridges):
            zones.append(
                HeightZoneSpec(
                    zone_id=sb.zone_id or f"skybridge_{sb_i + 1}",
                    polygon=_poly_to_xy(_rect_poly(sb.x, sb.y, sb.w, sb.d)),
                    base_z_m=max(3.2, float(sb.base_z_m)),
                    height_m=sb.height_m,
                    zone_kind="skybridge",
                    priority=sb.priority,
                    roof_type=sb.roof_type,
                    color_hex=sb.color_hex,
                )
            )

    if not zones:
        raise ValueError("未能解析出有效的高度分区")

    union_geom = unary_union([z.to_shapely().buffer(1e-3, join_style=2) for z in zones]).buffer(-1e-3, join_style=2)
    union_polys = _clean_polygon(union_geom, min_area=1.0)
    union_fp = _poly_to_xy(max(union_polys, key=lambda g: g.area)) if union_polys else zones[0].polygon
    return zones, union_fp


def _extract_exposed_boundary_segments(roof_poly: Polygon, upper_union: Optional[Polygon]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    提取退台屋顶多边形 roof_poly 的外露女儿墙边界线段（剔除与上层建筑墙体 upper_union 相接的边）。
    """
    coords = list(orient(roof_poly, sign=1.0).exterior.coords)[:-1]
    upper_buf = upper_union.buffer(0.18, join_style=2) if (upper_union is not None and not upper_union.is_empty) else None
    segs: List[Tuple[np.ndarray, np.ndarray]] = []

    for i in range(len(coords)):
        p0 = np.array(coords[i], dtype=float)
        p1 = np.array(coords[(i + 1) % len(coords)], dtype=float)
        if float(np.linalg.norm(p1 - p0)) < 0.25:
            continue
        if upper_buf is None:
            segs.append((p0, p1))
            continue

        line = LineString([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
        diff = line.difference(upper_buf)
        if diff.is_empty:
            continue
        lines = [diff] if isinstance(diff, LineString) else (list(diff.geoms) if isinstance(diff, MultiLineString) else [])
        for ln in lines:
            if ln.length >= 0.30:
                c_list = list(ln.coords)
                segs.append((np.array(c_list[0][:2], dtype=float), np.array(c_list[-1][:2], dtype=float)))
    return segs


def compute_height_slices(zones: Sequence[HeightZoneSpec], height_merge_tol: float = 0.25) -> Dict[str, Any]:
    """
    核心水平等高面切片算法（Level-Slice Massing，支持 base_z_m > 0 的悬空连廊/挑空体量）：
    1. 收集所有分区的底标高 base_z_m 与顶标高 height_m 去重聚类得到递增标高断点 0 = z_0 < z_1 < ... < z_m；
    2. 对每个切片 s ∈ [z_{s-1}, z_s]：
       - 合并所有满足 base_z_m <= z_{s-1} + tol 且 height_m >= z_s - tol 的分区多边形为 P_s；
       - 若 P_s 为 MultiPolygon（如双塔悬空连廊的底层或上层），拆分为多个独立连通体量组件；
    3. 计算每层顶面的外露屋顶区域 R_s = P_s \\ P_{s+1}（顶层 R_m = P_m）及外露女儿墙线段；
    4. 计算每层底面的外露悬空底板 S_s = P_s \\ P_{s-1}（s > 0，供悬空连廊铺设结构底板与钢梁）。
    """
    if not zones:
        raise ValueError("zones 不能为空")

    zone_items = []
    for z in zones:
        p = z.to_shapely()
        bz = round(float(z.base_z_m), 2)
        hz = round(float(z.height_m), 2)
        if p.area >= 1.0 and hz > bz + 1.5:
            zone_items.append({
                "spec": z,
                "poly": p,
                "base_z": bz,
                "height": hz,
                "is_skybridge": bool(z.is_skybridge),
                "priority": int(z.priority),
            })

    if not zone_items:
        raise ValueError("无有效多边形分区")

    # 若存在不同优先级，高优先级区域仅裁切与自身高度区间重叠的低优先级区域
    priorities = {it["priority"] for it in zone_items}
    if len(priorities) > 1:
        zone_items.sort(key=lambda x: x["priority"], reverse=True)
        adjusted: List[Dict[str, Any]] = []
        for it in zone_items:
            p = it["poly"]
            for hi in adjusted:
                if hi["priority"] > it["priority"] and not (hi["height"] <= it["base_z"] + 0.1 or hi["base_z"] >= it["height"] - 0.1):
                    p = p.difference(hi["poly"])
            ps = _clean_polygon(p, min_area=1.0)
            if ps:
                it_new = dict(it)
                it_new["poly"] = unary_union(ps)
                adjusted.append(it_new)
        zone_items = adjusted

    # 2. 聚类全部起止标高断点（包含 0.0、所有 base_z 与所有 height）
    raw_zs = sorted({0.0} | {it["base_z"] for it in zone_items} | {it["height"] for it in zone_items})
    breakpoints: List[float] = []
    for zv in raw_zs:
        if not breakpoints or (zv - breakpoints[-1]) > height_merge_tol:
            breakpoints.append(zv)
        else:
            breakpoints[-1] = max(breakpoints[-1], zv)
    levels = [z for z in breakpoints if z > height_merge_tol]
    if not levels:
        raise ValueError("无有效高度层")

    # 3. 为每个高度带 [z0, z1] 生成联合几何 P_s
    slice_unions: List[Any] = []
    slice_active_items: List[List[Dict[str, Any]]] = []
    z_prev = 0.0
    for z_top in levels:
        act = [
            it for it in zone_items
            if it["base_z"] <= z_prev + height_merge_tol and it["height"] >= z_top - height_merge_tol
        ]
        if act:
            u = unary_union([it["poly"].buffer(1e-3, join_style=2) for it in act]).buffer(-1e-3, join_style=2)
        else:
            u = Polygon()
        slice_unions.append(u)
        slice_active_items.append(act)
        z_prev = z_top

    slices: List[Dict[str, Any]] = []
    roofs: List[Dict[str, Any]] = []
    soffits: List[Dict[str, Any]] = []
    z_prev = 0.0

    for s_idx, z_top in enumerate(levels):
        u_curr = slice_unions[s_idx]
        u_prev = slice_unions[s_idx - 1] if s_idx > 0 else None
        u_next = slice_unions[s_idx + 1] if s_idx + 1 < len(levels) else None
        act_items = slice_active_items[s_idx]
        comps = _clean_polygon(u_curr, min_area=1.5) if (u_curr is not None and not u_curr.is_empty) else []

        comp_records = []
        for c_i, cp in enumerate(comps):
            best_it = max(
                act_items,
                key=lambda it: float(cp.intersection(it["poly"]).area),
            )
            has_bridge = any(it["is_skybridge"] and cp.intersection(it["poly"]).area > 2.0 for it in act_items)
            comp_records.append({
                "comp_idx": c_i,
                "poly": cp,
                "zone_id": best_it["spec"].zone_id,
                "color_hex": best_it["spec"].color_hex,
                "mat_id": best_it["spec"].mat_id,
                "roof_type": best_it["spec"].roof_type,
                "is_skybridge": bool(best_it["is_skybridge"]),
                "contains_skybridge": has_bridge,
            })

        slices.append({
            "slice_idx": s_idx,
            "z0": round(z_prev, 3),
            "z1": round(z_top, 3),
            "height": round(z_top - z_prev, 3),
            "union_poly": u_curr,
            "components": comp_records,
        })

        # 计算本层底面的外露悬空底板 S_s = P_s \ P_{s-1}（仅 z_prev > 0.1 时存在悬空底面）
        if z_prev > 0.1 and u_curr is not None and not u_curr.is_empty:
            soffit_geom = u_curr if (u_prev is None or u_prev.is_empty) else u_curr.difference(u_prev.buffer(1e-3, join_style=2))
            for sp in _clean_polygon(soffit_geom, min_area=1.5):
                exp_segs = _extract_exposed_boundary_segments(sp, u_prev)
                soffits.append({
                    "soffit_idx": len(soffits),
                    "slice_idx": s_idx,
                    "z": round(z_prev, 3),
                    "poly": sp,
                    "area_m2": round(float(sp.area), 2),
                    "exposed_edges": exp_segs,
                })

        # 计算本层顶面的外露屋顶区域 R_s = P_s \ P_{s+1}
        if u_curr is not None and not u_curr.is_empty:
            roof_geom = u_curr if (u_next is None or u_next.is_empty) else u_curr.difference(u_next.buffer(1e-3, join_style=2))
            for rp in _clean_polygon(roof_geom, min_area=1.5):
                best_it = max(act_items, key=lambda it: float(rp.intersection(it["poly"]).area))
                exp_segs = _extract_exposed_boundary_segments(rp, u_next)
                roofs.append({
                    "roof_idx": len(roofs),
                    "slice_idx": s_idx,
                    "z": round(z_top, 3),
                    "is_top": (u_next is None or u_next.is_empty),
                    "poly": rp,
                    "area_m2": round(float(rp.area), 2),
                    "zone_id": best_it["spec"].zone_id,
                    "roof_type": best_it["spec"].roof_type,
                    "exposed_edges": exp_segs,
                })

        z_prev = z_top

    skybridges_cnt = sum(1 for it in zone_items if it["is_skybridge"])
    return {
        "levels": levels,
        "max_height": levels[-1],
        "min_height": min(it["height"] for it in zone_items),
        "slices": slices,
        "roofs": roofs,
        "soffits": soffits,
        "skybridges_count": skybridges_cnt,
        "soffits_area_m2": round(sum(sf["area_m2"] for sf in soffits), 2),
        "zone_count": len(zone_items),
        "disjoint_volumes": compute_disjoint_height_volumes(zones),
    }


def compute_disjoint_height_volumes(
    zones: Sequence[HeightZoneSpec],
    min_area: float = 6.0,
) -> List[Dict[str, Any]]:
    """
    将高度分区拆分为互不重叠的等高竖向子体量列表（供室内布局系统逐体量布置核心筒、走廊、隔间与家具）。
    - 落地体量 (base_z_m == 0) 按 (-priority, -height_m, -area) 依次裁切；
    - 悬空连廊 (base_z_m > 0.5) 仅裁切与其竖向区间重叠的已占体量，并保留 [base_z_m, height_m] 与 is_skybridge=True；
    - 若低区剩余块呈 L 型，自动再拆为两段规整矩形臂。
    """
    grounded = []
    elevated = []
    for z in zones:
        p = z.to_shapely()
        bz = round(float(z.base_z_m), 2)
        hz = round(float(z.height_m), 2)
        if p.area >= min_area and hz > bz + 1.5:
            rec = {
                "spec": z,
                "poly": p,
                "base_z": bz,
                "height": hz,
                "is_skybridge": bool(z.is_skybridge),
                "priority": int(z.priority),
            }
            if bz > 0.5:
                elevated.append(rec)
            else:
                grounded.append(rec)
    if not grounded and not elevated:
        return []

    grounded.sort(key=lambda it: (-it["priority"], -it["height"], -it["poly"].area))
    claimed_ground = None
    volumes: List[Dict[str, Any]] = []
    taller_polys: List[Tuple[Polygon, float]] = []

    for it in grounded:
        rem = it["poly"] if claimed_ground is None else it["poly"].difference(claimed_ground.buffer(1e-3, join_style=2))
        comps = _clean_polygon(rem, min_area=min_area)
        for cp in comps:
            sub_polys = [cp]
            if cp.area >= 32.0 and len(_find_reflex_vertices(cp)) == 1:
                try:
                    l_parts = decompose_l_shape_footprint(cp, [it["height"], it["height"]], corner_owner="wing_1")
                    cand_ps = [lp.to_shapely() for lp in l_parts if lp.to_shapely().area >= min_area]
                    if len(cand_ps) == 2:
                        sub_polys = cand_ps
                except Exception:
                    pass

            for sp_i, sp in enumerate(sub_polys):
                touches_taller = any(
                    sp.distance(tp) <= 0.35 and th > it["height"] + 0.25
                    for tp, th in taller_polys
                )
                is_primary = len(volumes) == 0
                needs_core = is_primary or (not touches_taller)
                volumes.append({
                    "vol_idx": len(volumes),
                    "zone_id": it["spec"].zone_id if sp_i == 0 else f"{it['spec'].zone_id}_arm{sp_i + 1}",
                    "poly": orient(sp, sign=1.0),
                    "base_z_m": 0.0,
                    "height_m": it["height"],
                    "area_m2": round(float(sp.area), 2),
                    "is_primary": is_primary,
                    "needs_core": needs_core,
                    "is_skybridge": False,
                })

        claimed_ground = it["poly"] if claimed_ground is None else unary_union([claimed_ground, it["poly"]])
        taller_polys.append((it["poly"], it["height"]))

    # 悬空连廊：仅剔除与其竖向区间重叠的落地塔楼部分，作为悬空走廊子体量（needs_core=False）
    for it in elevated:
        rem = it["poly"]
        for g_it in grounded:
            if g_it["height"] > it["base_z"] + 0.2:
                rem = rem.difference(g_it["poly"].buffer(1e-3, join_style=2))
        for cp in _clean_polygon(rem, min_area=min_area):
            volumes.append({
                "vol_idx": len(volumes),
                "zone_id": it["spec"].zone_id,
                "poly": orient(cp, sign=1.0),
                "base_z_m": it["base_z"],
                "height_m": it["height"],
                "area_m2": round(float(cp.area), 2),
                "is_primary": False,
                "needs_core": False,
                "is_skybridge": True,
            })

    return volumes
