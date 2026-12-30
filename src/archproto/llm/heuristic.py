from __future__ import annotations

from typing import Any, Dict, Tuple, Type, TypeVar

from pydantic import BaseModel

from archproto.llm.base import LLMBackend

T = TypeVar("T", bound=BaseModel)

STYLE_PALETTES = {
    "sunny_modern_cbd": ("metal_panel", "#DCE2E8", "#C0CAD4", "#45505C", "#88BCD8", 0.24, 0.42, "door_grand_canopy_01", "pilaster_metal_fin_01", "belt_ledge_modern_01", "corner_metal_dark_01", "roof_parapet_modern_01", "mat_metal_panel"),
    "warm_sunlit_brick": ("brick", "#CC7456", "#A45A42", "#E8DFD0", "#7EA8C0", 0.06, 0.78, "door_classic_arch_01", "pilaster_stone_column_01", "belt_cornice_classic_01", "corner_stone_classic_01", "roof_cornice_classic_01", "mat_brick_red"),
    "daylight_neo_chinese": ("concrete", "#E4E0D8", "#C8C2B8", "#8C4A32", "#7FA8BE", 0.06, 0.74, "door_classic_arch_01", "pilaster_stone_column_01", "belt_cornice_classic_01", "corner_stone_classic_01", "roof_cornice_classic_01", "mat_concrete_smooth"),
    "warm_limestone_culture": ("stone_blocks", "#DFD5C3", "#C4B7A0", "#6E6254", "#7EA6BC", 0.08, 0.75, "door_classic_arch_01", "pilaster_stone_column_01", "belt_cornice_classic_01", "corner_stone_classic_01", "roof_cornice_classic_01", "mat_stone_limestone"),
    "residential_villa": ("stone_blocks", "#EAE4D8", "#D4CBB8", "#4A4E54", "#86BCD8", 0.10, 0.68, "door_grand_canopy_01", "pilaster_metal_fin_01", "belt_ledge_modern_01", "corner_metal_dark_01", "roof_parapet_modern_01", "mat_stone_limestone"),
    "clean_industrial": ("ribbed_concrete", "#CFD4DC", "#B4BCC6", "#3B4450", "#7EA6BE", 0.18, 0.64, "door_grand_canopy_01", "pilaster_metal_fin_01", "belt_ledge_modern_01", "corner_metal_dark_01", "roof_parapet_modern_01", "mat_concrete_ribbed"),
    "cyber_dark": ("metal_panel", "#3C4450", "#2A303A", "#22D3EE", "#38BDF8", 0.45, 0.35, "door_grand_canopy_01", "pilaster_metal_fin_01", "belt_ledge_modern_01", "corner_metal_dark_01", "roof_parapet_modern_01", "mat_metal_panel"),
}


class HeuristicBackend(LLMBackend):
    """风格感知零 LLM 规则兜底引擎（供无 GPU 环境与 CI 自动化测试使用）。"""

    name = "heuristic"

    def is_available(self) -> bool:
        return True

    def build_plan_dict(self, case: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        btype = case.get("building_type", "public")
        czone = case.get("climate_zone", "hot_summer_cold_winter")
        h = float(case.get("height", 18.0))
        style = case.get("style_preset", "sunny_modern_cbd")
        prompt = str(case.get("prompt", ""))
        wp, c1, c2, ac, gl, met, ro, door, pil, belt, cor, re_mod, w_mat = STYLE_PALETTES.get(
            style, STYLE_PALETTES["sunny_modern_cbd"]
        )

        if btype == "residential":
            tiers = [
                {"tier_name": "base", "fixed_height_m": 3.6, "height_ratio": 0.25, "inset_m": 0.0, "floor_height_m": 3.6,
                 "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                 "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"]},
                {"tier_name": "resid", "fixed_height_m": 0.0, "height_ratio": 0.75, "inset_m": 0.0, "floor_height_m": 3.2,
                 "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                 "main_rhythm": ["bay_minimal_balcony_01", "bay_residential_std_01"],
                 "side_rhythm": ["bay_residential_std_01", "bay_narrow_ribbed_01"]},
            ]
        elif btype == "industrial":
            tiers = [
                {"tier_name": "hall", "fixed_height_m": 5.4, "height_ratio": 0.35, "inset_m": 0.0, "floor_height_m": 5.4,
                 "place_entrance": True, "pilaster_every_n": 2, "add_top_belt": True,
                 "main_rhythm": ["bay_ribbed_side_wall_01"], "side_rhythm": ["bay_ribbed_side_wall_01"]},
                {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.65, "inset_m": 0.0, "floor_height_m": 4.2,
                 "place_entrance": False, "pilaster_every_n": 2, "add_top_belt": False,
                 "main_rhythm": ["bay_ribbed_side_wall_01"], "side_rhythm": ["bay_ribbed_side_wall_01", "bay_narrow_ribbed_01"]},
            ]
        else:
            podium_h = 5.0 if h >= 30.0 else 4.4
            g_bay = "ground_lobby_glass_01" if style == "sunny_modern_cbd" else "ground_brick_shop_01"
            tiers = [
                {"tier_name": "podium", "fixed_height_m": podium_h, "height_ratio": 0.18, "inset_m": 0.0, "floor_height_m": podium_h,
                 "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                 "main_rhythm": [g_bay], "side_rhythm": [g_bay]},
                {"tier_name": "body", "fixed_height_m": 0.0, "height_ratio": 0.56, "inset_m": 1.0 if h >= 40.0 else 0.0, "floor_height_m": 3.8,
                 "place_entrance": False, "pilaster_every_n": 2, "add_top_belt": True,
                 "main_rhythm": ["bay_sunshade_public_01", "bay_modern_glass_01"] if style == "sunny_modern_cbd" else ["bay_brick_classic_01", "bay_sunshade_public_01"],
                 "side_rhythm": ["bay_sunshade_public_01", "bay_ribbed_side_wall_01"]},
                {"tier_name": "crown", "fixed_height_m": 0.0, "height_ratio": 0.26, "inset_m": 2.2 if h >= 45.0 else 0.0, "floor_height_m": 3.8,
                 "place_entrance": False, "pilaster_every_n": 2, "add_top_belt": False,
                 "main_rhythm": ["bay_sunshade_public_01"], "side_rhythm": ["bay_ribbed_side_wall_01"]},
            ]

        extra_ent, atts, rfeats = [], [], []
        is_hightech = style in ("cyber_dark", "sunny_modern_cbd") or any(
            k in prompt.lower() for k in ("科技", "高科技", "赛博", "未来", "无机房", "cyber", "high-tech", "sleek")
        )
        need_penthouse = (h >= 10.5) and (not is_hightech)
        if btype == "industrial":
            extra_ent.append({"entrance_type": "garage_loading_gate", "edge_dir": "E", "along_ratio": 0.5, "garage_subtype": "loading_fire"})
            atts.append({"attachment_type": "exterior_staircase", "edge_dir": "W", "along_ratio": 0.5, "height_ratio": 0.55})
            rfeats = (["penthouse_core"] if need_penthouse else []) + ["hvac_cooling", "solar_array", "roof_skylight"]
        elif btype == "public":
            if "招牌" in prompt:
                atts.append({"attachment_type": "vertical_signboard", "edge_dir": "S", "along_ratio": 0.80, "height_ratio": 0.35})
            if "观景盒" in prompt:
                atts.append({"attachment_type": "cantilever_glass_box", "edge_dir": "S", "along_ratio": 0.62, "height_ratio": 0.52})
            rfeats = (["penthouse_core"] if need_penthouse else []) + (["hvac_cooling"] if h >= 12.0 else [])
            if "塔尖" in prompt and h >= 24.0:
                rfeats.append("landmark_spire")
        else:
            rfeats = ["penthouse_core"] if need_penthouse else []

        grammar_dict = {
            "building_id": case["id"],
            "building_type": btype,
            "climate_zone": czone,
            "design_concept": f"[Heuristic] {prompt[:42]}",
            "material_spec": {
                "wall_pattern": wp, "wall_mat_id": w_mat,
                "podium_mat_id": "mat_granite_base" if (btype == "public" and h >= 35.0) else "auto",
                "base_color_hex": c1, "secondary_color_hex": c2,
                "accent_color_hex": ac, "glass_tint_hex": gl,
                "pattern_scale": 1.0, "mottle_strength": 0.22, "metallic": met, "roughness_base": ro,
            },
            "trims": {
                "entrance_door": door, "pilaster": pil, "belt_course": belt,
                "corner": cor, "filler": "wall_filler_solid_01", "roof_edge": re_mod,
            },
            "tiers": tiers,
        }
        if btype == "residential":
            int_plan = {
                "core_position": "north_center" if h >= 21.0 else "west_end",
                "corridor_style": "double_loaded" if h >= 21.0 else "auto",
                "elevator_position": "beside_stair" if h >= 18.0 else "none",
                "target_room_width_m": 3.5,
                "stair_window_on_exterior": True,
                "auto_snap_walls_to_piers": True,
            }
        elif btype == "industrial":
            int_plan = {
                "core_position": "west_end",
                "corridor_style": "auto",
                "elevator_position": "beside_stair" if h >= 12.0 else "none",
                "target_room_width_m": 5.2,
                "stair_window_on_exterior": True,
                "auto_snap_walls_to_piers": True,
            }
        elif h >= 36.0:
            int_plan = {
                "core_position": "center_core",
                "corridor_style": "double_loaded",
                "elevator_position": "opposite_stair",
                "target_room_width_m": 4.2,
                "stair_window_on_exterior": True,
                "auto_snap_walls_to_piers": True,
            }
        elif style == "warm_sunlit_brick":
            int_plan = {
                "core_position": "east_end",
                "corridor_style": "auto",
                "elevator_position": "beside_stair",
                "target_room_width_m": 3.8,
                "stair_window_on_exterior": True,
                "auto_snap_walls_to_piers": True,
            }
        else:
            int_plan = {
                "core_position": "west_end",
                "corridor_style": "auto",
                "elevator_position": "beside_stair",
                "target_room_width_m": 3.8,
                "stair_window_on_exterior": True,
                "auto_snap_walls_to_piers": True,
            }

        layout_dict = {
            "layout_concept": "[Heuristic] 片区合规标准布局",
            "roof_type": "flat_modern", "roof_color_hex": "#6E4B3A",
            "extra_entrances": extra_ent[:3], "facade_attachments": atts[:5], "rooftop_features": rfeats[:5],
            "interior_layout": int_plan,
        }
        return grammar_dict, layout_dict

    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 0,
    ) -> T:
        g_dict, l_dict = self.build_plan_dict(user_payload)
        return schema_cls.model_validate({"grammar": g_dict, "layout": l_dict})