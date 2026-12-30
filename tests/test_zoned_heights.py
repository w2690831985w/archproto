from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
import trimesh
import yaml
from shapely.geometry import Polygon

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.config import ArchProtoConfig
from archproto.district.pipeline import ArchDistrictPipeline
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell
from archproto.geometry.height_zones import (
    HeightZoneSpec,
    HeightZoningPlan,
    build_overlapping_rects_zones,
    build_polyline_zones,
    compute_height_slices,
    decompose_l_shape_footprint,
    parse_height_zoning_prompt,
    resolve_height_zones,
)
from archproto.llm.heuristic import HeuristicBackend


def _rect(x0: float, y0: float, w: float, d: float):
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + d], [x0, y0 + d]]


def _make_libs(tmp_path: Path):
    al = AssetLibrary(tmp_path / "assets", tmp_path / "staging")
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(tmp_path / "materials")
    ml.init_library()
    return al, ml


def test_compute_height_slices_overlapping_quarter_rects():
    """两个四分之一重叠的矩形，高矩形占优重叠区，低矩形形成 L 形退台屋顶。"""
    zones = build_overlapping_rects_zones(w=16.0, d=12.0, overlap_ratio=0.25, heights=[12.0, 24.0], corner="NE")
    p1 = zones[0].to_shapely()
    p2 = zones[1].to_shapely()
    inter_area = p1.intersection(p2).area
    # 16 * 12 = 192 m², 1/4 overlap = 48 m²
    assert pytest.approx(inter_area, rel=1e-2) == 48.0

    sp = compute_height_slices(zones)
    assert sp["levels"] == [12.0, 24.0]
    assert len(sp["slices"]) == 2
    # 0..12m 联合体量面积 = 192 + 192 - 48 = 336 m²
    assert pytest.approx(sp["slices"][0]["components"][0]["poly"].area, rel=1e-2) == 336.0
    # 12..24m 仅高矩形 = 192 m²
    assert pytest.approx(sp["slices"][1]["components"][0]["poly"].area, rel=1e-2) == 192.0
    # 12m 外露退台屋顶面积 = 336 - 192 = 144 m² (L 形露台)
    stepped = [r for r in sp["roofs"] if not r["is_top"]]
    assert len(stepped) == 1
    assert pytest.approx(stepped[0]["area_m2"], rel=1e-2) == 144.0
    # 外露女儿墙线段不应覆盖与上层相接的内边
    assert len(stepped[0]["exposed_edges"]) >= 4


def test_compute_height_slices_u_shape_disconnected_upper_towers():
    """U 型建筑中间低、两侧高：上层切片自动拆分为两个独立塔楼组件（MultiPolygon）。"""
    zones = [
        HeightZoneSpec(zone_id="left_tower", polygon=_rect(0, 0, 10, 24), height_m=24.0),
        HeightZoneSpec(zone_id="mid_bridge", polygon=_rect(10, 0, 16, 10), height_m=12.0),
        HeightZoneSpec(zone_id="right_tower", polygon=_rect(26, 0, 10, 24), height_m=28.0),
    ]
    sp = compute_height_slices(zones)
    assert sp["levels"] == [12.0, 24.0, 28.0]
    assert len(sp["slices"][0]["components"]) == 1  # 0..12m 整体连通 U 型
    assert len(sp["slices"][1]["components"]) == 2  # 12..24m 左右双塔分离
    assert len(sp["slices"][2]["components"]) == 1  # 24..28m 仅右塔


def test_structured_prompt_parsers_and_l_shape_decomposition():
    """结构化提示词解析：L型两段、多折折线型、四分之一重叠矩形。"""
    # 1. L 型已有底面自动划分两段
    l_poly = Polygon([(0, 0), (26, 0), (26, 10), (10, 10), (10, 20), (0, 20)])
    plan_l = parse_height_zoning_prompt("L型两段，长段24米，短段12米")
    assert plan_l is not None and plan_l.mode == "l_shape"
    assert plan_l.heights == [24.0, 12.0]
    zones_l, _ = resolve_height_zones(plan_l, footprint_xy=list(l_poly.exterior.coords)[:-1])
    assert len(zones_l) == 2
    assert sorted([z.height_m for z in zones_l]) == [12.0, 24.0]
    # 面积守恒
    tot_area = sum(z.to_shapely().area for z in zones_l)
    assert pytest.approx(tot_area, rel=1e-2) == l_poly.area

    # 2. 折线型多折
    plan_pl = parse_height_zoning_prompt("三折折线型建筑，宽10米，各段高12m、24m、16m")
    assert plan_pl is not None and plan_pl.mode == "polyline"
    assert plan_pl.heights == [12.0, 24.0, 16.0]
    assert plan_pl.polyline_width_m == 10.0
    zones_pl, _ = resolve_height_zones(plan_pl)
    assert len(zones_pl) == 3

    # 3. 两个四分之一重叠矩形
    plan_ov = parse_height_zoning_prompt("两个四分之一重叠矩形，16x12m，低区12米，高区24米")
    assert plan_ov is not None and plan_ov.mode == "overlapping_rects"
    assert plan_ov.overlap_ratio == 0.25
    assert plan_ov.rect_size == [16.0, 12.0]
    assert plan_ov.heights == [12.0, 24.0]


def test_assemble_zoned_building_shell_and_export(tmp_path: Path):
    """直接调用 assemble_building_shell 装配分区域高度建筑并验证三维高度包络与导出。"""
    al, ml = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(al, ml)
    backend = HeuristicBackend()

    zones = build_polyline_zones(
        points=[[0, 0], [16, 0], [16, 16], [32, 16]],
        width_m=9.0,
        segment_heights=[11.0, 24.0, 16.0],
    )
    _, union_fp = resolve_height_zones(HeightZoningPlan(mode="explicit_polygons", zones=zones))

    g_d, l_d = backend.build_plan_dict({
        "id": "zoned_poly_test", "building_type": "public", "height": 24.0,
        "style_preset": "sunny_modern_cbd", "prompt": "三折分区域高度公建",
    })
    g = DynGrammar.model_validate(g_d)
    l = FunctionalLayoutPlan.model_validate(l_d)

    scene = trimesh.Scene()
    meta = assemble_building_shell(
        scene, "zoned_poly_test", union_fp, 24.0, g, al, ml, seed=42, layout=l, height_zones=zones
    )
    audit = apply_functional_layout(scene, "zoned_poly_test", union_fp, 24.0, g, l, ml, shell_meta=meta)

    assert audit["is_zoned_height"] is True
    assert audit["height_zones_count"] == 3
    assert audit["height_levels_m"] == [11.0, 16.0, 24.0]
    assert audit["stepped_roofs_count"] == 2
    assert audit["stepped_roofs_area_m2"] > 50.0

    # 验证 3D 场景实际 Z 包络高度 >= 24.0m
    bounds = scene.bounds
    assert bounds is not None
    assert bounds[1][2] >= 24.0

    glb_path = tmp_path / "zoned_poly_test.glb"
    scene.export(glb_path)
    assert glb_path.exists() and glb_path.stat().st_size > 10_000


def test_pipeline_both_vector_and_prompt_zoned_inputs(tmp_path: Path):
    """端到端片区管线测试：同时验证底面矢量图多区域输入 + 结构化提示词输入。"""
    # 构造 GeoJSON：
    # - B_VEC_OVERLAP: 同 bldg_id 两行四分之一重叠矩形 (12m + 24m)
    # - B_PROMPT_L: 单行 L 型底面 + 结构化提示词 "L型两段，长段22米，短段11米"
    rows = [
        {
            "bldg_id": "B_VEC_OVERLAP", "zone_id": "rect_low", "height": 12.0,
            "landuse": "C2", "prompt": "", "design_attrs": "",
            "geometry": Polygon(_rect(0, 0, 16, 12)),
        },
        {
            "bldg_id": "B_VEC_OVERLAP", "zone_id": "rect_high", "height": 24.0,
            "landuse": "C2", "prompt": "", "design_attrs": "",
            "geometry": Polygon(_rect(8, 6, 16, 12)),
        },
        {
            "bldg_id": "B_PROMPT_L", "zone_id": "", "height": 22.0,
            "landuse": "R2", "prompt": "L型两段，长段22米，短段11米", "design_attrs": "",
            "geometry": Polygon([(40, 0), (64, 0), (64, 10), (50, 10), (50, 22), (40, 22)]),
        },
    ]
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:32650")
    gis_path = tmp_path / "buildings.geojson"
    gdf.to_file(gis_path, driver="GeoJSON")

    district_cfg = {
        "spec_version": "1.0",
        "project": {"name": "zoned_pipeline_test", "climate_zone": "hot_summer_cold_winter", "plan_granularity": "hybrid"},
        "inputs": {"buildings_gis": str(gis_path), "origin_mode": "recenter"},
        "archetypes": {
            "modern_office": {"building_type": "public", "style_preset": "sunny_modern_cbd", "variants": 1},
            "modern_resid": {"building_type": "residential", "style_preset": "residential_villa", "variants": 1},
        },
        "rules": [
            {"match": {"landuse": "C2"}, "archetype": "modern_office"},
            {"match": {"default": True}, "archetype": "modern_resid"},
        ],
        "export": {
            "out_dir": str(tmp_path / "out"),
            "split_strategy": "by_count",
            "max_buildings_per_glb": 10,
            "add_ground": True,
            "run_acceptance": True,
        },
    }
    yaml_path = tmp_path / "district.yaml"
    yaml_path.write_text(yaml.safe_dump(district_cfg, allow_unicode=True), encoding="utf-8")

    cfg = ArchProtoConfig(work_dir=tmp_path / ".work", max_workers_cpu=1)
    pipe = ArchDistrictPipeline(cfg)
    res = pipe.run(yaml_path, llm_mode="cpu_only", workers=1)

    audits_by_id = {a["building_id"]: a for a in res["audits"]}
    assert set(audits_by_id.keys()) == {"B_VEC_OVERLAP", "B_PROMPT_L"}

    a_vec = audits_by_id["B_VEC_OVERLAP"]
    assert a_vec["is_zoned_height"] is True
    assert a_vec["zoning_source"] == "vector_multi_row"
    assert a_vec["height_levels_m"] == [12.0, 24.0]

    a_pr = audits_by_id["B_PROMPT_L"]
    assert a_pr["is_zoned_height"] is True
    assert a_pr["zoning_source"] == "structured_prompt"
    assert a_pr["height_levels_m"] == [11.0, 22.0]


def test_zoned_heights_interior_layout_overlapping_and_u_twin_towers(tmp_path: Path):
    """验证分区域不同高度建筑与室内布局（楼梯/电梯/隔墙/家具/透明玻璃/合规评审）完全兼容。"""
    al, ml = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(al, ml)
    backend = HeuristicBackend()

    # 1. 两个四分之一重叠矩形 (12m + 24m) 开启室内 + 家具 + 透明玻璃
    ov_zones = build_overlapping_rects_zones(w=16.0, d=12.0, overlap_ratio=0.25, heights=[12.0, 24.0], corner="NE")
    _, ov_fp = resolve_height_zones(HeightZoningPlan(mode="explicit_polygons", zones=ov_zones))
    g_d, l_d = backend.build_plan_dict({
        "id": "zoned_int_overlap", "building_type": "residential", "height": 24.0,
        "style_preset": "residential_villa", "prompt": "四分之一重叠矩形住宅",
    })
    sc_ov = trimesh.Scene()
    meta_ov = assemble_building_shell(
        sc_ov, "zoned_int_overlap", ov_fp, 24.0,
        DynGrammar.model_validate(g_d), al, ml, seed=42,
        layout=FunctionalLayoutPlan.model_validate(l_d),
        build_interior=True, include_elevator=True, glass_alpha=0.13, place_furniture=True,
        height_zones=ov_zones,
    )
    audit_ov = meta_ov["audit"]
    ist_ov = audit_ov["interior"]
    irev_ov = audit_ov["interior_review"]

    assert ist_ov["zoned_sub_volumes_built"] >= 2
    assert ist_ov["stairs_count"] >= 1
    assert ist_ov["elevators_count"] >= 1
    assert ist_ov["rooms_built"] >= 10
    assert ist_ov["furniture_items"] > 0
    assert ist_ov["empty_rooms"] == 0
    assert ist_ov["main_entrance_blocked"] is False
    # 低区外伸臂必须也有房间（不能是空壳楼板）
    assert all(cnt > 0 for cnt in ist_ov["zoned_sub_volume_rooms"].values()), ist_ov["zoned_sub_volume_rooms"]
    assert irev_ov["passed"] is True, irev_ov

    # 校验室内所有构件的真实顶点严格留在建筑 2D 联合底面内（允许 0.25m 容差）
    from shapely.geometry import MultiPoint
    fp_buf = Polygon(ov_fp).buffer(0.25)
    for node_name in sc_ov.graph.nodes_geometry:
        T, gname = sc_ov.graph[node_name]
        suffix = gname[len("zoned_int_overlap"):] if gname.startswith("zoned_int_overlap") else gname
        if "_int_" in suffix or "_zint_" in suffix or "_furn_" in suffix:
            verts = trimesh.transformations.transform_points(sc_ov.geometry[gname].vertices, T)
            assert fp_buf.contains(MultiPoint(verts[:, :2])), f"Interior mesh {gname} protruded outside footprint!"

    # 2. U 型合院双塔（左塔 22m、中连桥 10.5m、右塔 28m）开启室内 + 家具
    u_zones = [
        HeightZoneSpec(zone_id="left_tower", polygon=_rect(0, 0, 10, 22), height_m=22.0),
        HeightZoneSpec(zone_id="mid_bridge", polygon=_rect(10, 0, 14, 10), height_m=10.5),
        HeightZoneSpec(zone_id="right_tower", polygon=_rect(24, 0, 10, 22), height_m=28.0),
    ]
    _, u_fp = resolve_height_zones(HeightZoningPlan(mode="explicit_polygons", zones=u_zones))
    g_d2, l_d2 = backend.build_plan_dict({
        "id": "zoned_int_u_twin", "building_type": "public", "height": 28.0,
        "style_preset": "sunny_modern_cbd", "prompt": "U型双塔办公楼",
    })
    sc_u = trimesh.Scene()
    meta_u = assemble_building_shell(
        sc_u, "zoned_int_u_twin", u_fp, 28.0,
        DynGrammar.model_validate(g_d2), al, ml, seed=42,
        layout=FunctionalLayoutPlan.model_validate(l_d2),
        build_interior=True, include_elevator=True, glass_alpha=0.13, place_furniture=True,
        height_zones=u_zones,
    )
    ist_u = meta_u["audit"]["interior"]
    irev_u = meta_u["audit"]["interior_review"]
    assert ist_u["zoned_sub_volumes_built"] == 3
    # 左右双塔各自独立核心筒，合计楼梯 >= 2，且中间低连桥也有房间
    assert ist_u["stairs_count"] >= 2
    assert ist_u["zoned_sub_volume_rooms"]["left_tower"] > 0
    assert ist_u["zoned_sub_volume_rooms"]["right_tower"] > 0
    assert ist_u["zoned_sub_volume_rooms"]["mid_bridge"] > 0
    assert ist_u["empty_rooms"] == 0
    assert irev_u["passed"] is True, irev_u


def test_skybridge_slicing_assembly_and_interior(tmp_path: Path):
    """验证分块高度悬空连廊（矢量 base_z + 结构化提示词 + 悬空底板 + 内构兼容）。"""
    # 1. 结构化提示词解析双塔悬空连廊
    plan_sb = parse_height_zoning_prompt("双塔悬空连廊，左塔28米，右塔24米，连廊14米到20米")
    assert plan_sb is not None and plan_sb.mode == "twin_towers_skybridge"
    assert plan_sb.heights == [28.0, 24.0]
    assert plan_sb.bridge_base_z_m == 14.0
    assert plan_sb.bridge_height_m == 20.0

    zones_sb, union_fp = resolve_height_zones(plan_sb)
    sp = compute_height_slices(zones_sb)
    assert sp["levels"] == [14.0, 20.0, 24.0, 28.0]
    assert sp["skybridges_count"] == 1
    assert sp["soffits_area_m2"] > 80.0
    # 0..14m 双塔分离（连廊下方完全架空）
    assert len(sp["slices"][0]["components"]) == 2
    # 14..20m 连廊将双塔无缝连通为一个 H 型整体
    assert len(sp["slices"][1]["components"]) == 1
    # 20..24m 再次分离为两座塔楼
    assert len(sp["slices"][2]["components"]) == 2

    # 2. 装配 + 内构 + 透明玻璃测试
    al, ml = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(al, ml)
    backend = HeuristicBackend()
    g_d, l_d = backend.build_plan_dict({
        "id": "twin_skybridge_int", "building_type": "public", "height": 28.0,
        "style_preset": "sunny_modern_cbd", "prompt": "高科技双塔悬空连廊",
    })
    sc = trimesh.Scene()
    meta = assemble_building_shell(
        sc, "twin_skybridge_int", union_fp, 28.0,
        DynGrammar.model_validate(g_d), al, ml, seed=42,
        layout=FunctionalLayoutPlan.model_validate(l_d),
        build_interior=True, include_elevator=True, glass_alpha=0.13, place_furniture=True,
        height_zones=zones_sb,
    )
    audit = meta["audit"]
    assert audit["skybridges_count"] == 1
    assert audit["soffits_area_m2"] > 80.0
    assert audit["interior"]["stairs_count"] >= 2
    assert audit["interior"]["empty_rooms"] == 0
    assert audit["interior_review"]["passed"] is True, audit["interior_review"]

    # 严格验证悬空连廊净空内部无任何家具或隔墙（保持通透玻璃连廊）
    sb_vol = next(v for v in sp["disjoint_volumes"] if v["is_skybridge"])
    sb_poly_inner = sb_vol["poly"].buffer(-0.20)
    for node_name in sc.graph.nodes_geometry:
        T, gname = sc.graph[node_name]
        if "_furn_" in gname or "_int_room" in gname:
            verts = trimesh.transformations.transform_points(sc.geometry[gname].vertices, T)
            z_mid = float(verts[:, 2].mean())
            if sb_vol["base_z_m"] - 0.1 <= z_mid <= sb_vol["height_m"] + 0.1:
                from shapely.geometry import Point
                cx, cy = float(verts[:, 0].mean()), float(verts[:, 1].mean())
                assert not sb_poly_inner.contains(Point(cx, cy)), f"Skybridge must not contain furniture/room wall: {gname}"


def test_rooftop_penthouse_omitted_for_low_rise_and_hightech(tmp_path: Path):
    """验证低层建筑（≤2层）与高科技现代幕墙建筑默认不放屋顶电梯配电房，传统多层建筑保留。"""
    from archproto.compliance.reviewer import run_dual_review_pipeline_v6

    al, ml = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(al, ml)
    backend = HeuristicBackend()
    fp = _rect(0, 0, 14, 10)

    # 1. 两层低层建筑 (7.2m) -> 无屋顶机房且合理性满分
    g1_d, l1_d = backend.build_plan_dict({
        "id": "low_2f", "building_type": "residential", "height": 7.2,
        "style_preset": "warm_sunlit_brick", "prompt": "两层红砖住宅",
    })
    g1, l1, c1, p1 = run_dual_review_pipeline_v6(
        DynGrammar.model_validate(g1_d), FunctionalLayoutPlan.model_validate(l1_d),
        fp, 7.2, building_type="residential", climate_zone="hot_summer_cold_winter", mat_catalog_map=ml.catalog_map,
    )
    assert "penthouse_core" not in l1.rooftop_features
    sc1 = trimesh.Scene()
    m1 = assemble_building_shell(sc1, "low_2f", fp, 7.2, g1, al, ml, layout=l1, compliance_ctx=c1)
    a1 = apply_functional_layout(sc1, "low_2f", fp, 7.2, g1, l1, ml, shell_meta=m1, plausibility_ctx=p1)
    assert a1["penthouse_dims"] is None
    assert a1["plausibility"]["score"] >= 95

    # 2. 高科技现代幕墙建筑 (24m, sunny_modern_cbd / cyber_dark) -> 机房内置，屋顶无 penthouse_core
    g2_d, l2_d = backend.build_plan_dict({
        "id": "hightech_tower", "building_type": "public", "height": 24.0,
        "style_preset": "cyber_dark", "prompt": "高科技研发中心",
    })
    g2, l2, c2, p2 = run_dual_review_pipeline_v6(
        DynGrammar.model_validate(g2_d), FunctionalLayoutPlan.model_validate(l2_d),
        fp, 24.0, building_type="public", climate_zone="hot_summer_cold_winter", mat_catalog_map=ml.catalog_map,
    )
    assert "penthouse_core" not in l2.rooftop_features
    sc2 = trimesh.Scene()
    m2 = assemble_building_shell(sc2, "hightech_tower", fp, 24.0, g2, al, ml, layout=l2, compliance_ctx=c2)
    a2 = apply_functional_layout(sc2, "hightech_tower", fp, 24.0, g2, l2, ml, shell_meta=m2, plausibility_ctx=p2)
    assert a2["penthouse_dims"] is None
    assert a2["plausibility"]["score"] >= 95

    # 3. 传统砖石多层建筑 (20m, warm_sunlit_brick) -> 正常保留屋顶机房
    g3_d, l3_d = backend.build_plan_dict({
        "id": "classic_brick_mid", "building_type": "public", "height": 20.0,
        "style_preset": "warm_sunlit_brick", "prompt": "传统红砖办公楼",
    })
    g3, l3, c3, p3 = run_dual_review_pipeline_v6(
        DynGrammar.model_validate(g3_d), FunctionalLayoutPlan.model_validate(l3_d),
        fp, 20.0, building_type="public", climate_zone="hot_summer_cold_winter", mat_catalog_map=ml.catalog_map,
    )
    assert "penthouse_core" in l3.rooftop_features
    sc3 = trimesh.Scene()
    m3 = assemble_building_shell(sc3, "classic_brick_mid", fp, 20.0, g3, al, ml, layout=l3, compliance_ctx=c3)
    a3 = apply_functional_layout(sc3, "classic_brick_mid", fp, 20.0, g3, l3, ml, shell_meta=m3, plausibility_ctx=p3)
    assert a3["penthouse_dims"] is not None
