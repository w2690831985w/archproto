from __future__ import annotations

from pathlib import Path
import trimesh

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell


def _rect(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def _make_libs(tmp_path: Path):
    asset_lib = AssetLibrary(tmp_path / "assets", tmp_path / "staging")
    asset_lib.init_or_sync(force_rebuild=True)
    mat_lib = MaterialLibrary(tmp_path / "materials")
    mat_lib.init_library()
    return asset_lib, mat_lib


def test_interior_layout_and_transparent_glass(tmp_path: Path):
    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    g = DynGrammar.model_validate({
        "building_id": "bldg_int_01",
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "3-story glass building with stairwell, elevator and rooms",
        "material_spec": {
            "wall_pattern": "metal_panel",
            "wall_mat_id": "mat_metal_panel",
            "base_color_hex": "#DCE2E8",
            "secondary_color_hex": "#B8C2CC",
            "accent_color_hex": "#45505C",
            "glass_tint_hex": "#9CC8E2",
            "pattern_scale": 1.0,
            "mottle_strength": 0.14,
            "metallic": 0.22,
            "roughness_base": 0.40,
        },
        "trims": {
            "entrance_door": "door_grand_canopy_01",
            "pilaster": "pilaster_metal_fin_01",
            "belt_course": "belt_ledge_modern_01",
            "corner": "corner_metal_dark_01",
            "filler": "wall_filler_solid_01",
            "roof_edge": "roof_parapet_modern_01",
        },
        "tiers": [
            {
                "tier_name": "podium",
                "fixed_height_m": 4.2,
                "height_ratio": 0.36,
                "inset_m": 0.0,
                "floor_height_m": 4.2,
                "place_entrance": True,
                "pilaster_every_n": 0,
                "add_top_belt": True,
                "main_rhythm": ["ground_lobby_glass_01"],
                "side_rhythm": ["bay_modern_glass_01"],
            },
            {
                "tier_name": "upper",
                "fixed_height_m": 0.0,
                "height_ratio": 0.64,
                "inset_m": 0.0,
                "floor_height_m": 3.6,
                "place_entrance": False,
                "pilaster_every_n": 0,
                "add_top_belt": False,
                "main_rhythm": ["bay_modern_glass_01"],
                "side_rhythm": ["bay_modern_glass_01"],
            },
        ],
    })
    layout = FunctionalLayoutPlan.model_validate({
        "layout_concept": "flat roof",
        "roof_type": "flat_modern",
        "roof_color_hex": "#5C6670",
        "roof_mat_id": "auto",
        "extra_entrances": [],
        "facade_attachments": [],
        "rooftop_features": [],
    })

    scene = trimesh.Scene()
    fp = _rect(0.0, 0.0, 16.0, 11.0)
    shell = assemble_building_shell(
        scene, "bldg_int_01", fp, 11.4, g, asset_lib, mat_lib,
        seed=11, layout=layout,
        build_interior=True, include_elevator=True,
    )
    apply_functional_layout(scene, "bldg_int_01", fp, 11.4, g, layout, mat_lib, shell_meta=shell)

    # 1. No opaque core box allowed when build_interior=True
    assert not any("_core_" in name for name in scene.geometry.keys()), "Opaque core box should be skipped in interior mode!"

    # 2. High-transparency glass check (default lowered by 5% -> 0.17)
    glass_mat = shell["mat_bundle"]["glass"][0]
    assert getattr(glass_mat, "alphaMode", None) == "BLEND"
    ga = float(glass_mat.baseColorFactor[3])
    ga = ga / 255.0 if ga > 1.5 else ga
    assert abs(ga - 0.17) < 0.02

    # 3. Interior elements created (floors, enclosed stairwell + exterior windows, elevator stops, rooms, door frames)
    istats = shell["audit"]["interior"]
    assert istats["floors_built"] == 3
    assert istats["slabs_built"] == 4  # 3 floors + top ceiling
    assert istats["stair_flights_built"] == 4  # 2 inter-floor transitions * 2 flights
    assert istats["stair_windows_built"] == 3  # 1 exterior window per floor in enclosed stairwell
    assert istats["elevator_stops"] == 3
    assert istats["rooms_built"] >= 12
    assert istats["door_frames_built"] >= 18  # rooms + stairwell doors + elevator doors

    # 4. Verify stairwell, exterior stairwell window, elevator, and room geometry names exist
    gnames = list(scene.geometry.keys())
    assert any("int_stair_step" in n for n in gnames)
    assert any("int_stair_win_glass" in n for n in gnames)
    assert any("int_elev_door" in n for n in gnames)
    assert any("int_room_dframe" in n for n in gnames)

    # 5. Export via Dual-LOD exporter and verify upright Y-up orientation for Blender
    from archproto.geometry.exporter import export_tile_dual_lod
    hq_p = tmp_path / "hq.glb"
    lite_p = tmp_path / "lite.glb"
    export_tile_dual_lod(scene, hq_p, lite_p, [0.0, 0.0, 16.0, 11.0], mat_lib, add_ground=False, use_gltfpack=False)
    loaded = trimesh.load(hq_p)
    ext = loaded.bounds[1] - loaded.bounds[0]
    assert 11.0 <= ext[1] <= 14.0, f"Expected Y-up height ~12m, got Y={ext[1]:.2f}m"
    assert abs(ext[0] - 16.0) < 2.5, f"Expected X span ~16m, got X={ext[0]:.2f}m"
