from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell


def _make_libs(tmp_path: Path):
    assets_dir = tmp_path / "assets"
    staging_dir = tmp_path / "staging"
    mats_dir = tmp_path / "materials"
    asset_lib = AssetLibrary(assets_dir, staging_dir)
    asset_lib.init_or_sync(force_rebuild=True)
    mat_lib = MaterialLibrary(mats_dir)
    mat_lib.init_library()
    return asset_lib, mat_lib


def _rect(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def test_door_modules_have_dedicated_door_and_hardware_parts(tmp_path: Path):
    asset_lib, mat_lib = _make_libs(tmp_path)

    for door_id in ("door_classic_arch_01", "door_grand_canopy_01"):
        sc = trimesh.load(asset_lib.get_glb_path(door_id))
        names = list(sc.geometry.keys())
        assert any(n.startswith("door") for n in names), f"{door_id} missing dedicated door leaf mesh: {names}"
        assert any(n.startswith("metal_dark") for n in names), f"{door_id} missing hardware/frame mesh: {names}"
        assert any(n.startswith("glass") for n in names), f"{door_id} missing transom/vision glass mesh: {names}"

    # Verify door_terrace_sliding_01 has dark frame/handles + glass
    sc_t = trimesh.load(asset_lib.get_glb_path("door_terrace_sliding_01"))
    t_names = list(sc_t.geometry.keys())
    assert any(n.startswith("metal_dark") for n in t_names)
    assert any(n.startswith("glass") for n in t_names)

    # Verify brick building picks dedicated wood door texture, not brick/stone wall
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)
    g = DynGrammar.model_validate({
        "building_id": "h_brick",
        "building_type": "residential",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "brick cottage test",
        "material_spec": {
            "wall_pattern": "brick",
            "wall_mat_id": "mat_brick_red",
            "base_color_hex": "#CC7456",
            "secondary_color_hex": "#A45A42",
            "accent_color_hex": "#E8DFD0",
            "glass_tint_hex": "#7EA8C0",
            "pattern_scale": 1.0,
            "mottle_strength": 0.22,
            "metallic": 0.06,
            "roughness_base": 0.78,
        },
        "trims": {
            "entrance_door": "door_classic_arch_01",
            "pilaster": "pilaster_stone_column_01",
            "belt_course": "belt_cornice_classic_01",
            "corner": "corner_stone_classic_01",
            "filler": "wall_filler_solid_01",
            "roof_edge": "roof_cornice_classic_01",
        },
        "tiers": [
            {
                "tier_name": "ground",
                "fixed_height_m": 3.8,
                "height_ratio": 0.5,
                "inset_m": 0.0,
                "floor_height_m": 3.8,
                "place_entrance": True,
                "pilaster_every_n": 0,
                "add_top_belt": True,
                "main_rhythm": ["bay_brick_classic_01"],
                "side_rhythm": ["bay_brick_classic_01"],
            },
            {
                "tier_name": "upper",
                "fixed_height_m": 0.0,
                "height_ratio": 0.5,
                "inset_m": 0.0,
                "floor_height_m": 3.2,
                "place_entrance": False,
                "pilaster_every_n": 0,
                "add_top_belt": False,
                "main_rhythm": ["bay_residential_std_01"],
                "side_rhythm": ["bay_residential_std_01"],
            },
        ],
    })
    bundle = mat_lib.build_building_mat_bundle(g, seed=1)
    assert bundle["meta"]["door_mat_id"] == "mat_door_wood"


def test_balcony_both_sides_capped_and_no_full_height_side_wall(tmp_path: Path):
    asset_lib, _ = _make_libs(tmp_path)

    for balc_id, expected_gh in (("bay_minimal_balcony_01", 1.08), ("bay_minimal_balcony_high_01", 1.15)):
        sc = trimesh.load(asset_lib.get_glb_path(balc_id))
        slab_top = 0.22
        max_guard_z = slab_top + expected_gh + 0.05

        left_side_parts = []
        right_side_parts = []
        for pname, geom in sc.geometry.items():
            bmin, bmax = geom.bounds
            cy = 0.5 * (bmin[1] + bmax[1])
            cx = 0.5 * (bmin[0] + bmax[0])
            # Only look at cantilevered balcony parts protruding in front of the wall (y < -0.15)
            if bmin[1] < -0.15:
                assert bmax[2] <= max_guard_z, (
                    f"{balc_id} part {pname} rises to z={bmax[2]:.2f}m (exceeds guardrail top {max_guard_z:.2f}m) "
                    f"— full-height side wall detected!"
                )
                if cx < -1.55 and cy < -0.35:
                    left_side_parts.append((pname, bmin, bmax))
                elif cx > 1.55 and cy < -0.35:
                    right_side_parts.append((pname, bmin, bmax))

        assert len(left_side_parts) >= 2, f"{balc_id} left side guardrail missing: {left_side_parts}"
        assert len(right_side_parts) >= 2, f"{balc_id} right side guardrail missing (uncapped!): {right_side_parts}"


def test_small_houses_with_corridor_arcade(tmp_path: Path):
    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    # House with ground-floor front arcade & upper-floor 2-side wrap corridor
    g = DynGrammar.model_validate({
        "building_id": "house_arcade_01",
        "building_type": "residential",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "small house with ground colonnade and upper corridor",
        "material_spec": {
            "wall_pattern": "stone_blocks",
            "wall_mat_id": "mat_stone_limestone",
            "base_color_hex": "#E2D9C8",
            "secondary_color_hex": "#C4B7A0",
            "accent_color_hex": "#5E5549",
            "glass_tint_hex": "#86B6D0",
            "pattern_scale": 1.0,
            "mottle_strength": 0.18,
            "metallic": 0.08,
            "roughness_base": 0.72,
        },
        "trims": {
            "entrance_door": "door_classic_arch_01",
            "pilaster": "pilaster_stone_column_01",
            "belt_course": "belt_cornice_classic_01",
            "corner": "corner_stone_classic_01",
            "filler": "wall_filler_solid_01",
            "roof_edge": "roof_cornice_classic_01",
        },
        "tiers": [
            {
                "tier_name": "arcade_ground",
                "fixed_height_m": 4.0,
                "height_ratio": 0.5,
                "inset_m": 0.0,
                "floor_height_m": 4.0,
                "place_entrance": True,
                "pilaster_every_n": 0,
                "add_top_belt": True,
                "main_rhythm": ["bay_brick_classic_01"],
                "side_rhythm": ["bay_residential_std_01"],
                "corridor_depth_m": 2.4,
                "corridor_sides": ["S"],
                "corridor_column_spacing_m": 3.2,
                "corridor_railing": False,
                "corridor_open_ends": True,
            },
            {
                "tier_name": "gallery_upper",
                "fixed_height_m": 0.0,
                "height_ratio": 0.5,
                "inset_m": 0.0,
                "floor_height_m": 3.2,
                "place_entrance": False,
                "pilaster_every_n": 0,
                "add_top_belt": False,
                "main_rhythm": ["bay_residential_std_01"],
                "side_rhythm": ["bay_residential_std_01"],
                "corridor_depth_m": 2.0,
                "corridor_sides": ["S", "E"],
                "corridor_column_spacing_m": 3.2,
                "corridor_railing": True,
                "corridor_open_ends": True,
            },
        ],
    })
    layout = FunctionalLayoutPlan.model_validate({
        "layout_concept": "small house hipped roof",
        "roof_type": "hipped_classic",
        "roof_color_hex": "#4A5460",
        "roof_mat_id": "mat_roof_slate",
        "extra_entrances": [],
        "facade_attachments": [],
        "rooftop_features": [],
    })

    scene = trimesh.Scene()
    fp = _rect(0.0, 0.0, 12.0, 9.0)
    shell = assemble_building_shell(scene, "house_arcade_01", fp, 7.2, g, asset_lib, mat_lib, seed=7, layout=layout)
    apply_functional_layout(scene, "house_arcade_01", fp, 7.2, g, layout, mat_lib, shell_meta=shell)

    audit = shell["audit"]
    assert audit["corridor_edges_cnt"] == 3  # 1 on ground (S) + 2 on upper (S, E)
    assert "arcade_ground" in audit["corridor_tiers"]
    assert "gallery_upper" in audit["corridor_tiers"]

    # Recessed core must be strictly smaller than outer footprint polygon
    t0 = shell["tiers"][0]
    t1 = shell["tiers"][1]
    assert t0["core_poly"].area < t0["poly"].area - 20.0
    assert t1["core_poly"].area < t1["poly"].area - 25.0

    # Verify NO side-wall window or recessed wall glass intrudes into the open SE corner corridor!
    # Floor 0 (z in [0, 4.0]): S & E corridors with cd=2.4m -> open zone is y < 2.2m OR x > 9.8m (excluding outer railing glass at y=0.20 / x=11.80)
    for node_name in scene.graph.nodes_geometry:
        T, gname = scene.graph[node_name]
        if "bay_" not in gname or "glass" not in gname:
            continue
        pts = trimesh.transformations.transform_points(scene.geometry[gname].vertices, T)
        z_mid = 0.5 * (pts[:, 2].min() + pts[:, 2].max())
        x_mid = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
        y_mid = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
        if z_mid < 4.0:
            # Ground floor (cd=2.4m): side windows must stay outside S corridor (y >= 2.25) and E corridor (x <= 9.75)
            assert not (y_mid < 2.20 and x_mid > 9.80), f"Window intrudes into SE corridor corner: {gname} center=({x_mid:.2f}, {y_mid:.2f}, {z_mid:.2f})"
            # No East or West wall glass inside S corridor zone
            if np.ptp(pts[:, 0]) < 0.3:  # E/W facing bay
                assert y_mid >= 2.25 or x_mid < 0.25 or x_mid > 9.5, f"Side bay glass overlaps S corridor: {gname} ({x_mid:.2f}, {y_mid:.2f})"
        else:
            # Upper floor (cd=2.0m): SE corner must stay clear of wall bays
            assert not (y_mid < 1.80 and x_mid > 10.20), f"Upper window intrudes into SE corridor corner: {gname} center=({x_mid:.2f}, {y_mid:.2f}, {z_mid:.2f})"

    # Scene must export cleanly to GLB bytes
    glb_bytes = scene.export(file_type="glb")
    assert len(glb_bytes) > 50_000
