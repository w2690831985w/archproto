from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
import yaml
from matplotlib.patches import Rectangle
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from archproto.assets.library import AssetLibrary, ParametricModuleRecipe
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.acceptance import run_full_acceptance_review
from archproto.compliance.reviewer import plan_building_bundle, run_dual_review_pipeline_v6
from archproto.compliance.schemas import (
    ROOF_TYPE_ALIASES,
    FunctionalLayoutPlan,
    apply_micro_variation,
    build_dynamic_grammar_cls,
)
from archproto.config import ArchProtoConfig
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell
from archproto.geometry.exporter import export_tile_dual_lod
from archproto.geometry.height_zones import (
    HeightZoneSpec,
    HeightZoningPlan,
    parse_height_zoning_prompt,
    resolve_height_zones,
)
from archproto.llm import HeuristicBackend, LLMBackend, create_llm_backend


def _morton_code(ix: float, iy: float) -> int:
    a, b = max(0, min(65535, int(ix))), max(0, min(65535, int(iy)))
    code = 0
    for bit in range(16):
        code |= ((a >> bit) & 1) << (2 * bit)
        code |= ((b >> bit) & 1) << (2 * bit + 1)
    return code


def _split_quadtree(
    items: List[Dict[str, Any]], x0: float, y0: float, x1: float, y1: float, max_per_tile: int, prefix: str
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    if len(items) <= max_per_tile or (x1 - x0) < 25.0 or (y1 - y0) < 25.0:
        return [(prefix, items)]
    xm, ym = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    quads: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for it in items:
        q = (1 if it["cx"] >= xm else 0) + (2 if it["cy"] >= ym else 0)
        quads[q].append(it)
    bmap = {0: (x0, y0, xm, ym), 1: (xm, y0, x1, ym), 2: (x0, ym, xm, y1), 3: (xm, ym, x1, y1)}
    out = []
    for q, sub in quads.items():
        if sub:
            bx0, by0, bx1, by1 = bmap[q]
            out.extend(_split_quadtree(sub, bx0, by0, bx1, by1, max_per_tile, f"{prefix}_q{q}"))
    return out


def _assemble_and_export_tile_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Windows / Linux spawn-safe 顶层多进程瓦片装配工作函数：
    仅接收纯 dict 参数，在子进程内独立装配整块瓦片、导出 HQ + Lite 双版本 GLB 并返回审计结果。
    """
    t0 = time.time()
    tile_id: str = payload["tile_id"]
    tile_cases: List[Dict[str, Any]] = payload["tile_cases"]
    bucket_plans_raw: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = payload["bucket_plans_raw"]

    al = AssetLibrary(Path(payload["assets_dir"]), Path(payload["staging_dir"]))
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(Path(payload["materials_dir"]), dedup_textures=bool(payload["dedup_textures"]))
    ml.init_library()
    DynGrammarCls = build_dynamic_grammar_cls(al, ml)

    tile_scene = trimesh.Scene()
    audits: List[Dict[str, Any]] = []
    t_xs: List[float] = []
    t_ys: List[float] = []
    explicit_checked, explicit_passed = 0, 0

    for c in tile_cases:
        var_pool = bucket_plans_raw[c["bucket_key"]]
        g_raw_d, l_raw_d = var_pool[c["seed"] % len(var_pool)]
        g_proto = DynGrammarCls.model_validate(g_raw_d)
        l_proto = FunctionalLayoutPlan.model_validate(l_raw_d)

        g_var, l_var = (g_proto, l_proto) if c["force_unique"] else apply_micro_variation(
            g_proto, l_proto, c["id"], seed=c["seed"], micro_cfg=c["micro_variation"], fixed_attrs=c["fixed_attrs"]
        )
        g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
            g_var, l_var, c["footprint"], c["height"],
            building_type=c["building_type"], climate_zone=c["climate_zone"],
            fixed_attrs=c["fixed_attrs"], mat_catalog_map=ml.catalog_map,
        )
        req_ent = cctx.get("explicit_meta", {}).get("entrance_side")
        meta = assemble_building_shell(
            tile_scene, c["id"], c["footprint"], c["height"], g_fin, al, ml,
            seed=c["seed"], layout=l_fin, compliance_ctx=cctx, preferred_entrance_side=req_ent,
            build_interior=bool(payload.get("build_interior", False)),
            include_elevator=bool(payload.get("include_elevator", True)),
            glass_alpha=float(payload.get("glass_alpha", 1.0)),
            place_furniture=bool(payload.get("place_furniture", False)),
            height_zones=c.get("height_zones"),
        )
        audit = apply_functional_layout(
            tile_scene, c["id"], c["footprint"], c["height"], g_fin, l_fin, ml, shell_meta=meta, plausibility_ctx=pctx
        )
        audit["zone_code"] = c["zone_code"]
        audit["archetype"] = c["archetype"]
        audit["zoning_source"] = c.get("zoning_source", "none")
        audits.append(audit)

        if req_ent in ("S", "N", "E", "W"):
            explicit_checked += 1
            if audit.get("main_entrance_compass") == req_ent:
                explicit_passed += 1
        if c["fixed_attrs"].get("roof_type"):
            explicit_checked += 1
            want_r = ROOF_TYPE_ALIASES.get(str(c["fixed_attrs"]["roof_type"]).lower(), c["fixed_attrs"]["roof_type"])
            if l_fin.roof_type == want_r:
                explicit_passed += 1

        for px, py in c["footprint"]:
            t_xs.append(px)
            t_ys.append(py)

    t_bounds = [round(min(t_xs), 2), round(min(t_ys), 2), round(max(t_xs), 2), round(max(t_ys), 2)]
    hq_kb, lite_kb, hq_info, lite_info = export_tile_dual_lod(
        tile_scene,
        Path(payload["out_hq_path"]),
        Path(payload["out_lite_path"]),
        t_bounds,
        ml,
        add_ground=bool(payload["add_ground"]),
        use_gltfpack=bool(payload.get("use_gltfpack", True)),
    )
    del tile_scene
    gc.collect()

    rec = {
        "tile_id": tile_id,
        "glb_hq": payload["hq_rel"],
        "hq_size_kb": hq_kb,
        "glb_lite": payload["lite_rel"],
        "lite_size_kb": lite_kb,
        "building_count": len(tile_cases),
        "raw_nodes": hq_info["raw_nodes"],
        "batched_meshes": hq_info["meshes"],
        "hq_tris": hq_info["tris"],
        "lite_tris": lite_info["tris"],
        "local_bounds_xy": t_bounds,
        "building_ids": [c["id"] for c in tile_cases],
    }

    # Optional: simultaneously export WITH-interior variant (transparent glass + stairwell/elevator/rooms/furniture)
    if bool(payload.get("export_both_variants", False)):
        int_scene = trimesh.Scene()
        int_ga = float(payload.get("interior_glass_alpha", 0.13))
        if int_ga >= 0.99:
            int_ga = 0.17
        for c in tile_cases:
            var_pool = bucket_plans_raw[c["bucket_key"]]
            g_raw_d, l_raw_d = var_pool[c["seed"] % len(var_pool)]
            g_proto = DynGrammarCls.model_validate(g_raw_d)
            l_proto = FunctionalLayoutPlan.model_validate(l_raw_d)
            g_var, l_var = (g_proto, l_proto) if c["force_unique"] else apply_micro_variation(
                g_proto, l_proto, c["id"], seed=c["seed"], micro_cfg=c["micro_variation"], fixed_attrs=c["fixed_attrs"]
            )
            g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
                g_var, l_var, c["footprint"], c["height"],
                building_type=c["building_type"], climate_zone=c["climate_zone"],
                fixed_attrs=c["fixed_attrs"], mat_catalog_map=ml.catalog_map,
            )
            req_ent = cctx.get("explicit_meta", {}).get("entrance_side")
            meta_i = assemble_building_shell(
                int_scene, c["id"], c["footprint"], c["height"], g_fin, al, ml,
                seed=c["seed"], layout=l_fin, compliance_ctx=cctx, preferred_entrance_side=req_ent,
                build_interior=True,
                include_elevator=bool(payload.get("include_elevator", True)),
                glass_alpha=int_ga,
                place_furniture=bool(payload.get("place_furniture", False)),
                height_zones=c.get("height_zones"),
            )
            apply_functional_layout(
                int_scene, c["id"], c["footprint"], c["height"], g_fin, l_fin, ml, shell_meta=meta_i, plausibility_ctx=pctx
            )
        int_hq_kb, int_lite_kb, int_hq_info, int_lite_info = export_tile_dual_lod(
            int_scene,
            Path(payload["out_int_hq_path"]),
            Path(payload["out_int_lite_path"]),
            t_bounds,
            ml,
            add_ground=bool(payload["add_ground"]),
            use_gltfpack=bool(payload.get("use_gltfpack", True)),
        )
        del int_scene
        gc.collect()
        rec["glb_interior_hq"] = payload["int_hq_rel"]
        rec["interior_hq_size_kb"] = int_hq_kb
        rec["glb_interior_lite"] = payload["int_lite_rel"]
        rec["interior_lite_size_kb"] = int_lite_kb
        rec["interior_raw_nodes"] = int_hq_info["raw_nodes"]
        rec["interior_batched_meshes"] = int_hq_info["meshes"]
        rec["interior_hq_tris"] = int_hq_info["tris"]
        rec["interior_lite_tris"] = int_lite_info["tris"]

    return {
        "tile_record": rec,
        "audits": audits,
        "explicit_checked": explicit_checked,
        "explicit_passed": explicit_passed,
        "elapsed_sec": round(time.time() - t0, 2),
    }


class ArchDistrictPipeline:
    """ArchProto V6 片区剧本驱动总控管线（跨 Windows/Linux 多核并行 + Dual-LOD 导出）。"""

    FIELD_ALIASES = {
        "bldg_id": ("bldg_id", "building_id", "building_i", "id", "name", "fid"),
        "zone_id": ("zone_id", "part_id", "sub_id", "wing_id"),
        "base_z": ("base_z", "base_z_m", "z_min", "elev_min", "bottom_z", "min_z"),
        "zone_kind": ("zone_kind", "part_kind", "is_bridge"),
        "zone_priority": ("priority", "zone_prio"),
        "zone_color": ("zone_color", "color_hex"),
        "height": ("height", "height_m", "bldg_h", "total_heig", "h"),
        "floors": ("floors", "num_floors", "floor_cnt", "stories"),
        "landuse": ("landuse", "land_use", "lu_code", "usage", "type"),
        "group": ("group", "archetype", "arch_group"),
        "entrance_side": ("entrance_side", "ent_side", "entrance_s", "entry_dir"),
        "roof_type": ("roof_type", "roof", "roof_style"),
        "design_attrs": ("design_attrs", "des_attrs", "design_att", "fixed_attrs"),
        "prompt": ("prompt", "qwen_prompt", "qwen_promp", "brief"),
        "need_new": ("need_new", "new_module", "custom_mod"),
        "seed": ("seed", "rand_seed"),
    }

    def __init__(self, config: Optional[ArchProtoConfig] = None) -> None:
        self.config = config or ArchProtoConfig()
        self.config.ensure_dirs()
        self.asset_lib = AssetLibrary(self.config.assets_dir, self.config.staging_dir)
        self.asset_lib.init_or_sync(force_rebuild=False)
        self.mat_lib = MaterialLibrary(self.config.materials_dir, dedup_textures=self.config.dedup_textures)
        self.mat_lib.init_library()

    @staticmethod
    def _clean_str(val: Any, default: str = "") -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        s = str(val).strip()
        return default if s.lower() in ("", "none", "nan", "null") else s

    def _resolve_cols(self, columns: Sequence[str]) -> Dict[str, str]:
        low = {c.lower(): c for c in columns}
        out = {}
        for k, aliases in self.FIELD_ALIASES.items():
            for a in aliases:
                if a in low:
                    out[k] = low[a]
                    break
        return out

    @staticmethod
    def _resolve_path(base_dir: Path, p: Optional[str]) -> Optional[Path]:
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() else (base_dir / path).resolve()

    @staticmethod
    def _safe_eval_expr(expr: Optional[str], ctx: Dict[str, Any]) -> bool:
        if not expr:
            return True
        if not re.match(r"^[0-9a-zA-Z_\s\.\<\>\=\!\(\)\+\-\*\/\'\"andornot]+$", str(expr)):
            return False
        try:
            return bool(eval(str(expr), {"__builtins__": {}}, ctx))
        except Exception:
            return False

    @staticmethod
    def _height_band(h: float) -> str:
        if h <= 24.0:
            return "low_le24"
        if h <= 60.0:
            return "mid_high_24_60"
        return "tall_gt60"

    def stage0_parse_and_bucket(self, yaml_path: Path | str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
        t0 = time.time()
        yp = Path(yaml_path).resolve()
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
        base_dir = yp.parent

        proj = cfg.get("project", {})
        in_cfg = cfg.get("inputs", {})
        archetypes = cfg.get("archetypes", {})
        rules = cfg.get("rules", [])
        overrides = cfg.get("overrides", {})

        bldg_path = self._resolve_path(base_dir, in_cfg.get("buildings_gis"))
        zones_path = self._resolve_path(base_dir, in_cfg.get("zones_gis"))
        hz_path = self._resolve_path(base_dir, in_cfg.get("height_zones_gis"))
        if not bldg_path or not bldg_path.exists():
            raise FileNotFoundError(f"找不到建筑矢量底图: {bldg_path}")

        try:
            gdf_b = gpd.read_file(bldg_path, encoding="utf-8")
        except Exception:
            gdf_b = gpd.read_file(bldg_path)

        orig_crs = str(gdf_b.crs) if gdf_b.crs is not None else "LOCAL_METERS"
        work_crs = orig_crs
        if gdf_b.crs is not None and gdf_b.crs.is_geographic:
            utm_crs = gdf_b.estimate_utm_crs()
            gdf_b = gdf_b.to_crs(utm_crs)
            work_crs = str(utm_crs)

        gdf_z = None
        if zones_path and zones_path.exists():
            try:
                gdf_z = gpd.read_file(zones_path, encoding="utf-8")
            except Exception:
                gdf_z = gpd.read_file(zones_path)
            if gdf_b.crs is not None and gdf_z.crs is not None and gdf_z.crs != gdf_b.crs:
                gdf_z = gdf_z.to_crs(gdf_b.crs)

        gdf_hz = None
        if hz_path and hz_path.exists():
            try:
                gdf_hz = gpd.read_file(hz_path, encoding="utf-8")
            except Exception:
                gdf_hz = gpd.read_file(hz_path)
            if gdf_b.crs is not None and gdf_hz.crs is not None and gdf_hz.crs != gdf_b.crs:
                gdf_hz = gdf_hz.to_crs(gdf_b.crs)

        valid_geoms = [g.buffer(0) for g in gdf_b.geometry if g is not None and not g.is_empty]
        b_arr = np.array([g.bounds for g in valid_geoms], dtype=float)
        minx, miny = float(b_arr[:, 0].min()), float(b_arr[:, 1].min())
        maxx, maxy = float(b_arr[:, 2].max()), float(b_arr[:, 3].max())
        origin_mode = in_cfg.get("origin_mode", "auto")
        if origin_mode == "recenter":
            ox, oy = minx, miny
        elif origin_mode == "keep":
            ox, oy = 0.0, 0.0
        else:
            ox, oy = (minx, miny) if max(abs(minx), abs(miny), abs(maxx), abs(maxy)) > 10000.0 else (0.0, 0.0)

        col_map = self._resolve_cols(list(gdf_b.columns))
        global_climate = proj.get("climate_zone", "hot_summer_cold_winter")
        granularity = proj.get("plan_granularity", "hybrid")
        first_arch = next(iter(archetypes.keys()))

        # 预解析每行记录，并将同 bldg_id 且相邻/重叠或含 zone_id 的多行矢量分区合并为一栋分区域高度建筑
        raw_records: List[Dict[str, Any]] = []
        for idx, row in gdf_b.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            geom = geom.buffer(0)
            if isinstance(geom, MultiPolygon):
                geom = max(geom.geoms, key=lambda g: g.area)
            if not isinstance(geom, Polygon) or geom.area < 4.0:
                continue

            poly_clean = orient(geom.simplify(0.02, preserve_topology=True), sign=1.0)
            local_xy = [[round(float(x) - ox, 4), round(float(y) - oy, 4)] for x, y in list(poly_clean.exterior.coords)[:-1]]
            local_poly = Polygon(local_xy)

            def _get(k: str, default: Any = "") -> Any:
                c = col_map.get(k)
                return row[c] if c is not None else default

            explicit_raw_id = self._clean_str(_get("bldg_id"), "")
            raw_id = explicit_raw_id or f"B_{idx + 1:04d}"
            safe_id = re.sub(r"[^A-Za-z0-9_]", "_", raw_id)

            height_m: Optional[float] = None
            try:
                hv = float(_get("height", float("nan")))
                if not math.isnan(hv) and hv > 2.8:
                    height_m = round(hv, 2)
            except Exception:
                pass
            if height_m is None:
                try:
                    height_m = round(max(3.5, float(_get("floors", 4.0)) * 3.4), 2)
                except Exception:
                    height_m = 18.0

            z_prio = 0
            try:
                pv = _get("zone_priority", 0)
                if pv != "" and pv is not None and not (isinstance(pv, float) and math.isnan(pv)):
                    z_prio = int(float(pv))
            except Exception:
                z_prio = 0

            base_z_m = 0.0
            try:
                bzv = _get("base_z", 0.0)
                if bzv != "" and bzv is not None and not (isinstance(bzv, float) and math.isnan(bzv)):
                    base_z_m = max(0.0, round(float(bzv), 2))
            except Exception:
                base_z_m = 0.0

            raw_zk = self._clean_str(_get("zone_kind"), "auto").lower()
            z_kind = "skybridge" if raw_zk in ("skybridge", "bridge", "corridor", "true", "1") else ("solid" if raw_zk == "solid" else "auto")

            raw_records.append({
                "idx": idx,
                "row": row,
                "explicit_id": bool(explicit_raw_id),
                "safe_id": safe_id,
                "poly_clean": poly_clean,
                "local_xy": local_xy,
                "local_poly": local_poly,
                "base_z_m": base_z_m,
                "height_m": height_m,
                "zone_kind": z_kind,
                "zone_id": self._clean_str(_get("zone_id"), ""),
                "zone_priority": z_prio,
                "zone_color": self._clean_str(_get("zone_color"), ""),
                "roof_type": self._clean_str(_get("roof_type"), ""),
            })

        # 按 explicit safe_id 分组：同 ID 且相交/接触(<=0.5m)或指定 zone_id 的行归并为多区域高度建筑
        grouped_records: List[Tuple[str, List[Dict[str, Any]]]] = []
        id_buckets: Dict[str, List[Dict[str, Any]]] = {}
        order_keys: List[Tuple[str, int]] = []
        for rec in raw_records:
            if rec["explicit_id"]:
                if rec["safe_id"] not in id_buckets:
                    id_buckets[rec["safe_id"]] = []
                    order_keys.append(("bucket", len(order_keys)))
                id_buckets[rec["safe_id"]].append(rec)
            else:
                order_keys.append(("single", rec["idx"]))

        used_ids: set = set()
        seen_buckets: set = set()
        for rec in raw_records:
            if rec["explicit_id"]:
                sid = rec["safe_id"]
                if sid in seen_buckets:
                    continue
                seen_buckets.add(sid)
                grp = id_buckets[sid]
                if len(grp) >= 2:
                    has_explicit_zone = any(r["zone_id"] for r in grp)
                    # 检查组内是否空间相邻/重叠
                    is_connected = has_explicit_zone
                    if not is_connected:
                        for i_a in range(len(grp)):
                            for i_b in range(i_a + 1, len(grp)):
                                if grp[i_a]["local_poly"].distance(grp[i_b]["local_poly"]) <= 0.5:
                                    is_connected = True
                                    break
                            if is_connected:
                                break
                    if is_connected:
                        used_ids.add(sid)
                        grouped_records.append((sid, grp))
                    else:
                        for r in grp:
                            uid = sid if sid not in used_ids else f"{sid}_{r['idx'] + 1}"
                            used_ids.add(uid)
                            grouped_records.append((uid, [r]))
                else:
                    uid = sid if sid not in used_ids else f"{sid}_{rec['idx'] + 1}"
                    used_ids.add(uid)
                    grouped_records.append((uid, grp))
            else:
                uid = rec["safe_id"]
                if uid in used_ids:
                    uid = f"{uid}_{rec['idx'] + 1}"
                used_ids.add(uid)
                grouped_records.append((uid, [rec]))

        # 若提供了独立高度分区矢量层 height_zones_gis，预解析其本地多边形
        hz_layer_items: List[Dict[str, Any]] = []
        if gdf_hz is not None:
            hz_col_map = self._resolve_cols(list(gdf_hz.columns))
            for h_idx, h_row in gdf_hz.iterrows():
                hg = h_row.geometry
                if hg is None or hg.is_empty:
                    continue
                hg = hg.buffer(0)
                if isinstance(hg, MultiPolygon):
                    hg = max(hg.geoms, key=lambda g: g.area)
                if not isinstance(hg, Polygon) or hg.area < 2.0:
                    continue
                h_clean = orient(hg.simplify(0.02, preserve_topology=True), sign=1.0)
                h_local_xy = [[round(float(x) - ox, 4), round(float(y) - oy, 4)] for x, y in list(h_clean.exterior.coords)[:-1]]
                h_local_poly = Polygon(h_local_xy)

                def _hget(k: str, default: Any = "") -> Any:
                    c = hz_col_map.get(k)
                    return h_row[c] if c is not None else default

                hh: Optional[float] = None
                try:
                    hv = float(_hget("height", float("nan")))
                    if not math.isnan(hv) and hv > 2.8:
                        hh = round(hv, 2)
                except Exception:
                    pass
                if hh is None:
                    try:
                        hh = round(max(3.5, float(_hget("floors", 4.0)) * 3.4), 2)
                    except Exception:
                        hh = 12.0

                hp = 0
                try:
                    pv = _hget("zone_priority", 0)
                    if pv != "" and pv is not None and not (isinstance(pv, float) and math.isnan(pv)):
                        hp = int(float(pv))
                except Exception:
                    hp = 0

                hbz = 0.0
                try:
                    bzv = _hget("base_z", 0.0)
                    if bzv != "" and bzv is not None and not (isinstance(bzv, float) and math.isnan(bzv)):
                        hbz = max(0.0, round(float(bzv), 2))
                except Exception:
                    hbz = 0.0
                hzk_raw = self._clean_str(_hget("zone_kind"), "auto").lower()
                hzk = "skybridge" if hzk_raw in ("skybridge", "bridge", "corridor", "true", "1") else ("solid" if hzk_raw == "solid" else "auto")

                hz_layer_items.append({
                    "bldg_id": re.sub(r"[^A-Za-z0-9_]", "_", self._clean_str(_hget("bldg_id"), "")) if self._clean_str(_hget("bldg_id"), "") else "",
                    "zone_id": self._clean_str(_hget("zone_id"), f"hz_{h_idx + 1}"),
                    "polygon": h_local_xy,
                    "local_poly": h_local_poly,
                    "base_z_m": hbz,
                    "height_m": hh,
                    "zone_kind": hzk,
                    "priority": hp,
                    "color_hex": self._clean_str(_hget("zone_color"), ""),
                    "roof_type": self._clean_str(_hget("roof_type"), "") or None,
                })

        cases = []
        for safe_id, grp in grouped_records:
            rep_rec = max(grp, key=lambda r: (r["height_m"], r["local_poly"].area))
            row = rep_rec["row"]
            idx = rep_rec["idx"]

            def _get(k: str, default: Any = "") -> Any:
                c = col_map.get(k)
                return row[c] if c is not None else default

            height_zones_out: Optional[List[Dict[str, Any]]] = None
            zoning_source = "none"

            if len(grp) >= 2:
                # Input Mode 1A: 同一建筑在矢量底图中绘制了多个不同高度分区
                u_poly_world = unary_union([r["poly_clean"].buffer(1e-3, join_style=2) for r in grp]).buffer(-1e-3, join_style=2)
                if isinstance(u_poly_world, MultiPolygon):
                    u_poly_world = max(u_poly_world.geoms, key=lambda g: g.area)
                poly_clean = orient(u_poly_world.simplify(0.02, preserve_topology=True), sign=1.0)
                local_xy = [[round(float(x) - ox, 4), round(float(y) - oy, 4)] for x, y in list(poly_clean.exterior.coords)[:-1]]
                local_poly = Polygon(local_xy)
                height_m = round(max(r["height_m"] for r in grp), 2)
                height_zones_out = [
                    HeightZoneSpec(
                        zone_id=r["zone_id"] or f"part_{gi + 1}",
                        polygon=r["local_xy"],
                        base_z_m=r.get("base_z_m", 0.0),
                        height_m=r["height_m"],
                        zone_kind=r.get("zone_kind", "auto"),
                        priority=r["zone_priority"],
                        roof_type=ROOF_TYPE_ALIASES.get(r["roof_type"].lower(), r["roof_type"]) if r["roof_type"] else None,
                        color_hex=r["zone_color"],
                    ).model_dump()
                    for gi, r in enumerate(grp)
                ]
                zoning_source = "vector_multi_row"
            else:
                poly_clean = rep_rec["poly_clean"]
                local_xy = rep_rec["local_xy"]
                local_poly = rep_rec["local_poly"]
                height_m = rep_rec["height_m"]

            # Input Mode 1B: 独立高度分区矢量图层 height_zones_gis 匹配
            if height_zones_out is None and hz_layer_items:
                matched_hz = [
                    it for it in hz_layer_items
                    if (it["bldg_id"] and it["bldg_id"] == safe_id)
                    or (not it["bldg_id"] and local_poly.intersects(it["local_poly"]) and local_poly.intersection(it["local_poly"]).area >= 2.0)
                ]
                if len(matched_hz) >= 2:
                    height_zones_out = [
                        HeightZoneSpec(
                            zone_id=it["zone_id"],
                            polygon=it["polygon"],
                            base_z_m=it.get("base_z_m", 0.0),
                            height_m=it["height_m"],
                            zone_kind=it.get("zone_kind", "auto"),
                            priority=it["priority"],
                            roof_type=ROOF_TYPE_ALIASES.get(it["roof_type"].lower(), it["roof_type"]) if it["roof_type"] else None,
                            color_hex=it["color_hex"],
                        ).model_dump()
                        for it in matched_hz
                    ]
                    height_m = round(max(it["height_m"] for it in matched_hz), 2)
                    u_hz = unary_union([it["local_poly"].buffer(1e-3, join_style=2) for it in matched_hz]).buffer(-1e-3, join_style=2)
                    if isinstance(u_hz, MultiPolygon):
                        u_hz = max(u_hz.geoms, key=lambda g: g.area)
                    if isinstance(u_hz, Polygon) and u_hz.area >= 4.0:
                        local_poly = orient(u_hz.simplify(0.02, preserve_topology=True), sign=1.0)
                        local_xy = [[round(float(x), 4), round(float(y), 4)] for x, y in list(local_poly.exterior.coords)[:-1]]
                    zoning_source = "vector_zones_layer"

            cen_local = local_poly.centroid

            zone_code = "DEFAULT_ZONE"
            if gdf_z is not None and "zone_code" in gdf_z.columns:
                hits = gdf_z[gdf_z.geometry.contains(poly_clean.centroid)]
                if len(hits) > 0:
                    zone_code = str(hits.iloc[0]["zone_code"])
                else:
                    inter_areas = gdf_z.geometry.intersection(poly_clean).area
                    if float(inter_areas.max()) > 0.1:
                        zone_code = str(gdf_z.iloc[int(inter_areas.idxmax())]["zone_code"])

            landuse = self._clean_str(_get("landuse"), "")
            explicit_group = self._clean_str(_get("group"), "")
            row_prompt = self._clean_str(_get("prompt"), "")
            row_need_new = self._clean_str(_get("need_new"), "")
            try:
                seed_v = int(float(_get("seed", 1000 + idx)))
            except Exception:
                seed_v = 1000 + idx

            ov = overrides.get(safe_id, {}) or {}
            arch_name = None
            if ov.get("archetype") in archetypes:
                arch_name = ov["archetype"]
            elif explicit_group in archetypes:
                arch_name = explicit_group
            else:
                eval_ctx = {"height": height_m, "area": float(poly_clean.area), "landuse": landuse, "zone_code": zone_code}
                for rule in rules:
                    m = rule.get("match", {}) or {}
                    if m.get("default"):
                        arch_name = rule["archetype"]
                        break
                    ok = True
                    if "zone_code" in m:
                        zc_req = m["zone_code"]
                        ok = ok and (zone_code in zc_req if isinstance(zc_req, list) else zone_code == zc_req)
                    if "landuse" in m:
                        lu_req = m["landuse"]
                        ok = ok and (landuse in lu_req if isinstance(lu_req, list) else landuse == lu_req)
                    if "expr" in m and ok:
                        ok = self._safe_eval_expr(m["expr"], eval_ctx)
                    if ok:
                        arch_name = rule["archetype"]
                        break
            if arch_name not in archetypes:
                arch_name = first_arch

            arch = archetypes[arch_name]
            btype = ov.get("building_type") or arch.get("building_type", "public")
            style_preset = ov.get("style_preset") or arch.get("style_preset", "sunny_modern_cbd")
            prompt = ov.get("prompt") or row_prompt or arch.get("prompt", f"{height_m:.0f}m高现代城市建筑")
            need_new = ov.get("need_new") or row_need_new or arch.get("need_new") or None
            force_unique = bool(ov.get("force_unique_llm", False)) or bool(row_prompt) or (granularity == "per_building")
            if granularity == "prototype":
                force_unique = False

            fixed_attrs: Dict[str, Any] = {}
            if isinstance(arch.get("fixed_attrs"), dict):
                fixed_attrs.update(arch["fixed_attrs"])
            raw_da = self._clean_str(_get("design_attrs"), "")
            if raw_da:
                try:
                    parsed = json.loads(raw_da)
                    if isinstance(parsed, dict):
                        fixed_attrs.update(parsed)
                except Exception:
                    pass
            if gis_ent := self._clean_str(_get("entrance_side"), ""):
                fixed_attrs["entrance_side"] = gis_ent
            if gis_roof := self._clean_str(_get("roof_type"), ""):
                fixed_attrs["roof_type"] = gis_roof
            if isinstance(ov.get("fixed_attrs"), dict):
                fixed_attrs.update(ov["fixed_attrs"])

            # Input Mode 1C & Input Mode 2: design_attrs / overrides 中的 height_zones、height_zoning 或结构化提示词
            if height_zones_out is None:
                raw_hz_list = ov.get("height_zones") or fixed_attrs.get("height_zones")
                raw_hz_plan = ov.get("height_zoning") or fixed_attrs.get("height_zoning")
                raw_hz_prompt = ov.get("height_zoning_prompt") or fixed_attrs.get("height_zoning_prompt") or row_prompt or ov.get("prompt")
                if isinstance(raw_hz_list, list) and len(raw_hz_list) >= 2:
                    hz_specs = [HeightZoneSpec.model_validate(z) for z in raw_hz_list]
                    height_zones_out = [z.model_dump() for z in hz_specs]
                    height_m = round(max(z.height_m for z in hz_specs), 2)
                    zoning_source = "explicit_json_zones"
                elif isinstance(raw_hz_plan, dict):
                    hz_plan = HeightZoningPlan.model_validate(raw_hz_plan)
                    hz_specs, union_fp = resolve_height_zones(hz_plan, footprint_xy=local_xy)
                    height_zones_out = [z.model_dump() for z in hz_specs]
                    local_xy = union_fp
                    local_poly = Polygon(local_xy)
                    cen_local = local_poly.centroid
                    height_m = round(max(z.height_m for z in hz_specs), 2)
                    zoning_source = "structured_spec"
                elif isinstance(raw_hz_prompt, str) and raw_hz_prompt.strip():
                    parsed_plan = parse_height_zoning_prompt(raw_hz_prompt, footprint_xy=local_xy, base_height=height_m)
                    if parsed_plan is not None:
                        hz_specs, union_fp = resolve_height_zones(parsed_plan, footprint_xy=local_xy)
                        height_zones_out = [z.model_dump() for z in hz_specs]
                        local_xy = union_fp
                        local_poly = Polygon(local_xy)
                        cen_local = local_poly.centroid
                        height_m = round(max(z.height_m for z in hz_specs), 2)
                        zoning_source = "structured_prompt"

            h_band = self._height_band(height_m)
            bucket_key = f"UNIQUE::{safe_id}" if force_unique else f"{arch_name}__{h_band}"
            cases.append({
                "id": safe_id, "zone_code": zone_code, "landuse": landuse, "archetype": arch_name,
                "building_type": btype, "climate_zone": global_climate, "style_preset": style_preset,
                "height": height_m, "prompt": prompt, "need_new": need_new, "seed": seed_v,
                "footprint": local_xy, "area_m2": round(float(local_poly.area), 2),
                "cx": round(float(cen_local.x), 3), "cy": round(float(cen_local.y), 3),
                "height_band": h_band, "bucket_key": bucket_key, "force_unique": force_unique,
                "variants": 1 if force_unique else max(1, min(5, int(arch.get("variants", 2)))),
                "micro_variation": arch.get("micro_variation", {"color_luma_jitter": 0.04, "shuffle_pilaster": False}),
                "fixed_attrs": fixed_attrs,
                "height_zones": height_zones_out,
                "zoning_source": zoning_source,
            })

        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for c in cases:
            buckets.setdefault(c["bucket_key"], []).append(c)

        spatial_meta = {
            "project": proj.get("name", "archproto_district"),
            "spec_version": str(cfg.get("spec_version", "1.0")),
            "yaml_dir": str(base_dir),
            "original_crs": orig_crs,
            "working_crs": work_crs,
            "origin_mode": origin_mode,
            "origin_offset_xy": [round(ox, 4), round(oy, 4)],
            "local_bounds_xy": [round(minx - ox, 3), round(miny - oy, 3), round(maxx - ox, 3), round(maxy - oy, 3)],
            "total_buildings": len(cases),
            "total_buckets": len(buckets),
            "stage0_sec": round(time.time() - t0, 3),
        }
        return cfg, cases, buckets, spatial_meta

    def stage1_presynthesize_modules(
        self, cases: Sequence[Dict[str, Any]], backend: LLMBackend, enable_new_module: bool = True
    ) -> Dict[str, str]:
        need_map: Dict[str, str] = {}
        if not enable_new_module or isinstance(backend, HeuristicBackend):
            return need_map
        unique_needs = sorted({c["need_new"] for c in cases if c.get("need_new")})
        if not unique_needs:
            return need_map
        print(f"🛠️ [Stage 1] 发现 {len(unique_needs)} 个唯一 Level-3 定制构件需求，开始去重预合成... | Found {len(unique_needs)} unique Level-3 custom module request(s); pre-synthesizing...")
        sys_p = "你是3D参数化构件设计师。从5种高精度母版中选最契合的一种并设定合理尺寸与参数。开间窗类母版宽度(width)必须 >= 3.0m。"
        for need_txt in unique_needs:
            try:
                spec = backend.generate_structured(sys_p, {"need": need_txt}, ParametricModuleRecipe, temperature=0.15, max_tokens=512, retries=1)
                self.asset_lib.build_parametric_module(spec)
                need_map[need_txt] = spec.module_id
            except Exception as exc:
                print(f"   ⚠️ Level-3 定制跳过 / skipped ({need_txt[:24]}): {exc}")
        return need_map

    def _proto_cache_key(self, rep: Dict[str, Any], variant_idx: int, new_mod_id: Optional[str], model_id: str) -> str:
        payload = {
            "bucket": rep["bucket_key"], "btype": rep["building_type"], "czone": rep["climate_zone"],
            "style": rep["style_preset"], "prompt": rep["prompt"], "h_band": rep["height_band"],
            "variant_idx": variant_idx, "new_mod_id": new_mod_id, "model": model_id,
            "cat_len": len(self.asset_lib.catalog),
        }
        return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def stage2_plan_buckets(
        self, buckets: Dict[str, List[Dict[str, Any]]], need_map: Dict[str, str],
        backend: LLMBackend, use_cache: bool = True, force_replan: bool = False,
    ) -> Tuple[Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]], Dict[str, Any]]:
        t0 = time.time()
        cache_path = self.config.cache_dir / "district_prototype_cache.json"
        cache_data: Dict[str, Any] = {}
        if use_cache and (not force_replan) and cache_path.exists():
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))

        is_heuristic = isinstance(backend, HeuristicBackend)
        model_id = "heuristic" if is_heuristic else self.config.resolve_model_name()
        bucket_plans_raw: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        stats = {"llm_calls": 0, "cache_hits": 0, "cpu_fallbacks": 0, "llm_total_sec": 0.0}
        cache_dirty = False

        for bkey, members in buckets.items():
            rep = sorted(members, key=lambda x: x["height"])[len(members) // 2]
            k_variants = min(rep["variants"], len(members))
            new_mod_id = need_map.get(rep.get("need_new"))
            var_list = []
            for vi in range(k_variants):
                ckey = self._proto_cache_key(rep, vi, new_mod_id, model_id)
                if use_cache and (not force_replan) and not is_heuristic and ckey in cache_data:
                    var_list.append((cache_data[ckey]["grammar"], cache_data[ckey]["layout"]))
                    stats["cache_hits"] += 1
                    continue

                g_raw, l_raw, dt = plan_building_bundle(
                    rep, backend, self.asset_lib, self.mat_lib, new_mod_id=new_mod_id,
                    fixed_attrs=rep["fixed_attrs"] if rep["force_unique"] else None, variant_idx=vi,
                )
                g_d, l_d = g_raw.model_dump(), l_raw.model_dump()
                var_list.append((g_d, l_d))
                if is_heuristic:
                    stats["cpu_fallbacks"] += 1
                else:
                    stats["llm_calls"] += 1
                    stats["llm_total_sec"] += dt
                    if use_cache:
                        cache_data[ckey] = {"grammar": g_d, "layout": l_d}
                        cache_dirty = True
            bucket_plans_raw[bkey] = var_list

        if cache_dirty:
            cache_path.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")

        stats["stage2_sec"] = round(time.time() - t0, 2)
        stats["total_variants_generated"] = sum(len(v) for v in bucket_plans_raw.values())
        return bucket_plans_raw, stats

    def _partition_tiles(self, cases: List[Dict[str, Any]], exp_cfg: Dict[str, Any]) -> List[Tuple[str, List[Dict[str, Any]]]]:
        strategy = exp_cfg.get("split_strategy", "by_grid")
        grid_size = float(exp_cfg.get("grid_size_m", 150.0))
        max_per = max(1, int(exp_cfg.get("max_buildings_per_glb", 25)))

        if strategy == "by_zone":
            by_z: Dict[str, List[Dict[str, Any]]] = {}
            for c in cases:
                by_z.setdefault(c["zone_code"], []).append(c)
            tiles = []
            for zc, grp in sorted(by_z.items()):
                if len(grp) <= max_per:
                    tiles.append((f"tile_{zc}", grp))
                else:
                    xs, ys = [it["cx"] for it in grp], [it["cy"] for it in grp]
                    tiles.extend(_split_quadtree(grp, min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1, max_per, f"tile_{zc}"))
            return tiles

        if strategy == "by_count":
            xs, ys = [c["cx"] for c in cases], [c["cy"] for c in cases]
            minx, maxx = min(xs), max(xs) + 1e-3
            miny, maxy = min(ys), max(ys) + 1e-3
            ordered = sorted(cases, key=lambda c: _morton_code((c["cx"] - minx) / (maxx - minx) * 65535, (c["cy"] - miny) / (maxy - miny) * 65535))
            return [(f"tile_chunk_{i // max_per:02d}", ordered[i : i + max_per]) for i in range(0, len(ordered), max_per)]

        grid: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for c in cases:
            gx, gy = int(math.floor(c["cx"] / grid_size)), int(math.floor(c["cy"] / grid_size))
            grid.setdefault((gx, gy), []).append(c)
        tiles = []
        for (gx, gy), grp in sorted(grid.items()):
            tiles.extend(_split_quadtree(grp, gx * grid_size, gy * grid_size, (gx + 1) * grid_size, (gy + 1) * grid_size, max_per, f"tile_{gx}_{gy}"))
        return tiles

    @staticmethod
    def _render_tiles_alignment_png(
        tiles_records: Sequence[Dict[str, Any]], cases_by_id: Dict[str, Dict[str, Any]], spatial_meta: Dict[str, Any], out_png: Path
    ) -> Path:
        fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=120)
        palette = ["#2563EB", "#D97706", "#059669", "#7C3AED", "#DC2626", "#0891B2", "#4F46E5", "#BE123C"]
        for t_idx, trec in enumerate(tiles_records):
            col = palette[t_idx % len(palette)]
            x0, y0, x1, y1 = trec["local_bounds_xy"]
            ax.add_patch(Rectangle((x0 - 3, y0 - 3), (x1 - x0) + 6, (y1 - y0) + 6, fill=True, facecolor=col, alpha=0.07, edgecolor=col, linestyle="--", linewidth=2.0))
            lbl = f"{trec['tile_id']} ({trec['building_count']} bldg | HQ:{trec['hq_size_kb']:.0f}KB / Lite:{trec['lite_size_kb']:.0f}KB)"
            ax.text(x0, y1 + 4.5, lbl, fontsize=7.8, fontweight="bold", color=col, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.88))
            for bid in trec["building_ids"]:
                c = cases_by_id[bid]
                pts = np.array(c["footprint"] + [c["footprint"][0]])
                ec = "#DC2626" if c["force_unique"] else col
                ax.fill(pts[:, 0], pts[:, 1], facecolor=col, alpha=0.35, edgecolor=ec, linewidth=1.6 if c["force_unique"] else 0.9)
        ox, oy = spatial_meta["origin_offset_xy"]
        ax.set_title(f"ArchProto V6 Dual-LOD Tiles | {spatial_meta['total_buildings']} Buildings -> {len(tiles_records)} Tiles | Shared Origin=({ox}, {oy})", fontsize=9.5)
        ax.set_xlabel("Local X (m, East)")
        ax.set_ylabel("Local Y (m, North)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle=":", alpha=0.45)
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close(fig)
        return out_png

    def run(
        self,
        yaml_path: Path | str,
        llm_mode: Literal["auto", "force_llm", "cpu_only"] = "auto",
        use_cache: bool = True,
        force_replan: bool = False,
        enable_new_module: bool = True,
        split_strategy_override: Optional[str] = None,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        t_all = time.time()
        cfg, cases, buckets, spatial_meta = self.stage0_parse_and_bucket(yaml_path)
        exp_cfg = dict(cfg.get("export", {}))
        if split_strategy_override:
            exp_cfg["split_strategy"] = split_strategy_override

        raw_out = exp_cfg.get("out_dir")
        out_dir = self._resolve_path(Path(spatial_meta["yaml_dir"]), raw_out) if raw_out else (self.config.outputs_dir / spatial_meta["project"])
        assert out_dir is not None
        (out_dir / "tiles_hq").mkdir(parents=True, exist_ok=True)
        (out_dir / "tiles_lite").mkdir(parents=True, exist_ok=True)
        export_both = bool(exp_cfg.get("export_both_variants", False))
        if export_both:
            (out_dir / "tiles_interior_hq").mkdir(parents=True, exist_ok=True)
            (out_dir / "tiles_interior_lite").mkdir(parents=True, exist_ok=True)

        backend = create_llm_backend(self.config, mode=llm_mode)
        print(f"🗺️ [Stage 0] 片区/District [{spatial_meta['project']}] ({spatial_meta['stage0_sec']}s) | 建筑/Buildings={len(cases)} | 原型桶/Buckets={len(buckets)} | 后端/Backend={backend.name}")

        need_map = self.stage1_presynthesize_modules(cases, backend, enable_new_module=enable_new_module)
        bucket_plans_raw, s2_stats = self.stage2_plan_buckets(buckets, need_map, backend, use_cache=use_cache, force_replan=force_replan)

        planned_calls = s2_stats["total_variants_generated"]
        save_vs_per_bldg = (1.0 - planned_calls / max(1, len(cases))) * 100.0
        save_vs_v5 = (1.0 - planned_calls / max(1, len(cases) * 2)) * 100.0
        print(f"🧠 [Stage 2] 规划完成/Planning done ({s2_stats['stage2_sec']}s) | 唯一原型基因/Unique prototypes={planned_calls} | 相比逐栋节省/Saved vs per-bldg {save_vs_per_bldg:.1f}% (vs V5 {save_vs_v5:.1f}%)")

        # Stage 3 & 4：Windows/Linux spawn-safe 多核瓦片并行装配与 Dual-LOD 导出
        t_s3 = time.time()
        tiles_plan = self._partition_tiles(cases, exp_cfg)
        n_workers = max(1, min(len(tiles_plan), workers if workers is not None else self.config.max_workers_cpu))
        payloads = []
        for tile_id, tile_cases in tiles_plan:
            hq_rel, lite_rel = f"tiles_hq/{tile_id}.glb", f"tiles_lite/{tile_id}.glb"
            int_hq_rel, int_lite_rel = f"tiles_interior_hq/{tile_id}.glb", f"tiles_interior_lite/{tile_id}.glb"
            needed_keys = {c["bucket_key"] for c in tile_cases}
            payloads.append({
                "tile_id": tile_id,
                "tile_cases": tile_cases,
                "bucket_plans_raw": {k: bucket_plans_raw[k] for k in needed_keys},
                "assets_dir": str(self.config.assets_dir),
                "staging_dir": str(self.config.staging_dir),
                "materials_dir": str(self.config.materials_dir),
                "dedup_textures": bool(exp_cfg.get("dedup_textures", True)),
                "add_ground": bool(exp_cfg.get("add_ground", True)),
                "build_interior": False if export_both else bool(exp_cfg.get("build_interior", False)),
                "export_both_variants": export_both,
                "include_elevator": bool(exp_cfg.get("include_elevator", True)),
                "glass_alpha": 1.0 if export_both else float(exp_cfg.get("glass_alpha", 1.0)),
                "interior_glass_alpha": float(exp_cfg.get("glass_alpha", 0.13)),
                "place_furniture": bool(exp_cfg.get("place_furniture", False)),
                "use_gltfpack": True,
                "hq_rel": hq_rel,
                "lite_rel": lite_rel,
                "int_hq_rel": int_hq_rel,
                "int_lite_rel": int_lite_rel,
                "out_hq_path": str(out_dir / hq_rel),
                "out_lite_path": str(out_dir / lite_rel),
                "out_int_hq_path": str(out_dir / int_hq_rel),
                "out_int_lite_path": str(out_dir / int_lite_rel),
            })

        print(f"⚙️ [Stage 3-4] 开始装配导出/Assembling & exporting {len(payloads)} 块/tile(s) Dual-LOD (workers={n_workers})...")
        results_by_id: Dict[str, Dict[str, Any]] = {}
        if n_workers == 1:
            for p in payloads:
                r = _assemble_and_export_tile_worker(p)
                results_by_id[p["tile_id"]] = r
                tr = r["tile_record"]
                print(f"   📦 {tr['tile_id']:10s} | {tr['building_count']:2d}栋/bldg | DrawCall {tr['raw_nodes']:5d}→{tr['batched_meshes']:2d} | HQ={tr['hq_size_kb']:6.1f}KB | Lite={tr['lite_size_kb']:6.1f}KB | {r['elapsed_sec']}s")
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs = {pool.submit(_assemble_and_export_tile_worker, p): p["tile_id"] for p in payloads}
                for fut in as_completed(futs):
                    r = fut.result()
                    tr = r["tile_record"]
                    results_by_id[tr["tile_id"]] = r
                    print(f"   📦 {tr['tile_id']:10s} | {tr['building_count']:2d}栋/bldg | DrawCall {tr['raw_nodes']:5d}→{tr['batched_meshes']:2d} | HQ={tr['hq_size_kb']:6.1f}KB | Lite={tr['lite_size_kb']:6.1f}KB | {r['elapsed_sec']}s")

        tiles_records, all_audits = [], []
        explicit_checked, explicit_passed = 0, 0
        for tile_id, _ in tiles_plan:
            r = results_by_id[tile_id]
            tiles_records.append(r["tile_record"])
            all_audits.extend(r["audits"])
            explicit_checked += r["explicit_checked"]
            explicit_passed += r["explicit_passed"]

        s34_sec = round(time.time() - t_s3, 2)
        cases_by_id = {c["id"]: c for c in cases}
        align_png = self._render_tiles_alignment_png(tiles_records, cases_by_id, spatial_meta, out_dir / "district_tiles_alignment.png")

        report_path = out_dir / "acceptance_report.json"
        acceptance = None
        if exp_cfg.get("run_acceptance", True):
            acceptance = run_full_acceptance_review(
                [(f"V6片区: {spatial_meta['project']}", all_audits)],
                pass_compliance=90, pass_plausibility=85,
                mode_label=f"ArchProto V6 ({backend.name})",
                save_json_path=report_path, verbose=False,
            )

        tot_hq_kb = round(sum(t["hq_size_kb"] for t in tiles_records), 1)
        tot_lite_kb = round(sum(t["lite_size_kb"] for t in tiles_records), 1)
        manifest = {
            "project": spatial_meta["project"],
            "spec_version": "1.1-dual-lod",
            "working_crs": spatial_meta["working_crs"],
            "origin_offset_xy": spatial_meta["origin_offset_xy"],
            "gltf_axis_convention": "Y-up (glTF_X = X - ox, glTF_Z = -(Y - oy), glTF_Y = Z)",
            "split_strategy": exp_cfg.get("split_strategy", "by_grid"),
            "total_buildings": len(cases),
            "total_tiles": len(tiles_records),
            "total_hq_size_kb": tot_hq_kb,
            "total_lite_size_kb": tot_lite_kb,
            "lite_compression_pct": round((1.0 - tot_lite_kb / max(tot_hq_kb, 1.0)) * 100.0, 1),
            "llm_planning_stats": {
                "buckets": len(buckets),
                "unique_variants_needed": planned_calls,
                "saving_vs_per_building_pct": round(save_vs_per_bldg, 1),
                "saving_vs_v5_dual_stage_pct": round(save_vs_v5, 1),
                "actual_llm_calls": s2_stats["llm_calls"],
                "cache_hits": s2_stats["cache_hits"],
            },
            "tiles": tiles_records,
            "acceptance_report": "acceptance_report.json",
            "alignment_preview_png": "district_tiles_alignment.png",
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        avg_c = acceptance["summary"]["avg_compliance_score"] if acceptance else 0.0
        avg_p = acceptance["summary"]["avg_plausibility_score"] if acceptance else 0.0
        pass_rate = acceptance["summary"]["pass_rate_pct"] if acceptance else 0.0
        print("\n" + "★" * 76)
        print(f"🏁 ArchProto V6 完成 / Done! 总耗时 / Total: {time.time() - t_all:.1f}s (多核装配+双版本导出 / Assembly+Dual-LOD export {s34_sec}s)")
        print(f"   • 稳定性 & 显式属性 / Stability & Explicit attrs: {len(cases)}/{len(cases)} 栋零报错 (0 errors) | 显式指定 / Explicit {explicit_passed}/{explicit_checked} 通过/passed")
        print(f"   • Dual-LOD 体积 / Size: HQ={tot_hq_kb / 1024:.2f} MB | Lite={tot_lite_kb / 1024:.2f} MB (压缩 / saved {manifest['lite_compression_pct']}%)")
        print(f"   • 双核验收 / Acceptance: 达标率/Pass rate={pass_rate}% | 工程合规/Compliance={avg_c:.1f}/100 | 设计合理性/Plausibility={avg_p:.1f}/100")
        print(f"   📁 清单 / Manifest: {manifest_path}")
        print("★" * 76)

        return {
            "out_dir": str(out_dir), "manifest_path": str(manifest_path),
            "manifest": manifest, "align_png": str(align_png),
            "acceptance": acceptance, "audits": all_audits,
        }