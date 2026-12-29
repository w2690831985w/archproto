from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import numpy as np
from pydantic import BaseModel, Field, create_model, field_validator

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.rules import BuildingType, ClimateZone, CompassDir, GarageSubtype


def _clamp(v: Any, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def fix_hex(v: Any, default: str = "#888888") -> str:
    s = str(v).strip()
    if not s.startswith("#"):
        s = "#" + s
    return s if re.match(r"^#[0-9A-Fa-f]{6}$", s) else default


class CustomMaterialSpec(BaseModel):
    wall_pattern: Literal["brick", "stone_blocks", "ribbed_concrete", "metal_panel", "concrete"]
    base_color_hex: str
    secondary_color_hex: str
    accent_color_hex: str
    glass_tint_hex: str
    pattern_scale: float = Field(ge=0.5, le=2.5)
    mottle_strength: float = Field(ge=0.05, le=0.75)
    metallic: float = Field(ge=0.0, le=0.85)
    roughness_base: float = Field(ge=0.18, le=0.92)
    wall_mat_id: str = Field(default="auto")
    podium_mat_id: str = Field(default="auto")
    podium_color_hex: str = Field(default="")
    accent_mat_id: str = Field(default="auto")
    glass_style: Literal["clear_sky", "office_blinds", "warm_curtain", "tinted_mirror"] = Field(default="office_blinds")
    weathering_strength: float = Field(default=0.25, ge=0.0, le=0.80)
    tint_strength: float = Field(default=0.38, ge=0.0, le=1.0)

    @field_validator("base_color_hex", "secondary_color_hex", "accent_color_hex", "glass_tint_hex", mode="before")
    @classmethod
    def check_hex(cls, v: Any) -> str:
        return fix_hex(v)

    @field_validator("podium_color_hex", mode="before")
    @classmethod
    def check_phex(cls, v: Any) -> str:
        s = str(v or "").strip()
        return fix_hex(s, "") if s else ""

    @field_validator("pattern_scale", mode="before")
    @classmethod
    def c_sc(cls, v: Any) -> float:
        return _clamp(v, 0.5, 2.5)

    @field_validator("mottle_strength", mode="before")
    @classmethod
    def c_mt(cls, v: Any) -> float:
        return _clamp(v, 0.05, 0.75)

    @field_validator("weathering_strength", mode="before")
    @classmethod
    def c_wt(cls, v: Any) -> float:
        return _clamp(v, 0.0, 0.80)

    @field_validator("tint_strength", mode="before")
    @classmethod
    def c_ts(cls, v: Any) -> float:
        return _clamp(v, 0.0, 1.0)

    @field_validator("metallic", mode="before")
    @classmethod
    def c_me(cls, v: Any) -> float:
        return _clamp(v, 0.0, 0.85)

    @field_validator("roughness_base", mode="before")
    @classmethod
    def c_ro(cls, v: Any) -> float:
        return _clamp(v, 0.18, 0.92)


class VolumeTierBase(BaseModel):
    tier_name: str
    fixed_height_m: float = Field(ge=0.0, le=120.0)
    height_ratio: float = Field(ge=0.05, le=1.0)
    inset_m: float = Field(ge=-1.5, le=7.0)
    floor_height_m: float = Field(ge=2.8, le=6.5)
    place_entrance: bool
    pilaster_every_n: int = Field(ge=0, le=3)
    add_top_belt: bool
    is_refuge_tier: bool = Field(default=False)
    tier_mat_id: str = Field(default="auto")
    tier_color_hex: str = Field(default="")
    # 连廊 / 外廊 / 骑楼参数（corridor_depth_m > 0 时启用退进式开敞柱廊）
    corridor_depth_m: float = Field(default=0.0, ge=0.0, le=4.5)
    corridor_sides: List[Literal["all", "main", "side", "S", "N", "E", "W"]] = Field(default_factory=list)
    corridor_column_spacing_m: float = Field(default=3.6, ge=2.4, le=6.5)
    corridor_railing: bool = Field(default=True)
    corridor_open_ends: bool = Field(default=True)

    @field_validator("corridor_depth_m", mode="before")
    @classmethod
    def c_cd(cls, v: Any) -> float:
        return _clamp(v or 0.0, 0.0, 4.5)

    @field_validator("corridor_column_spacing_m", mode="before")
    @classmethod
    def c_ccs(cls, v: Any) -> float:
        return _clamp(v or 3.6, 2.4, 6.5)

    @field_validator("tier_color_hex", mode="before")
    @classmethod
    def c_thex(cls, v: Any) -> str:
        s = str(v or "").strip()
        return fix_hex(s, "") if s else ""

    @field_validator("fixed_height_m", mode="before")
    @classmethod
    def c_fh(cls, v: Any) -> float:
        return _clamp(v, 0.0, 120.0)

    @field_validator("height_ratio", mode="before")
    @classmethod
    def c_hr(cls, v: Any) -> float:
        return _clamp(v, 0.05, 1.0)

    @field_validator("inset_m", mode="before")
    @classmethod
    def c_in(cls, v: Any) -> float:
        return _clamp(v, -1.5, 7.0)

    @field_validator("floor_height_m", mode="before")
    @classmethod
    def c_fl(cls, v: Any) -> float:
        return _clamp(v, 2.8, 6.5)

    @field_validator("pilaster_every_n", mode="before")
    @classmethod
    def c_pi(cls, v: Any) -> int:
        return int(_clamp(v, 0, 3))


class ExtraEntrancePlan(BaseModel):
    entrance_type: Literal["side_commercial_door", "office_secondary_lobby", "garage_loading_gate"]
    edge_dir: CompassDir
    along_ratio: float = Field(ge=0.2, le=0.8)
    garage_subtype: GarageSubtype = Field(default="auto")

    @field_validator("along_ratio", mode="before")
    @classmethod
    def c_ar(cls, v: Any) -> float:
        return _clamp(v, 0.2, 0.8)


class FacadeAttachmentPlan(BaseModel):
    attachment_type: Literal[
        "exterior_staircase", "cantilever_glass_box", "vertical_signboard", "facade_display_screen", "sunshade_canopy_strip", "ac_louver_unit"
    ]
    edge_dir: CompassDir
    along_ratio: float = Field(ge=0.18, le=0.82)
    height_ratio: float = Field(ge=0.2, le=0.82)

    @field_validator("along_ratio", mode="before")
    @classmethod
    def c_ar(cls, v: Any) -> float:
        return _clamp(v, 0.18, 0.82)

    @field_validator("height_ratio", mode="before")
    @classmethod
    def c_hr(cls, v: Any) -> float:
        return _clamp(v, 0.2, 0.82)


class InteriorLayoutPlan(BaseModel):
    """LLM/规则驱动的室内核体与隔间布局方案（无家具，遵循国标防火与防穿窗原则）。"""

    core_position: Literal["west_end", "east_end", "center_core", "north_center"] = Field(default="west_end")
    corridor_style: Literal["auto", "double_loaded", "single_loaded_south", "single_loaded_north"] = Field(default="auto")
    elevator_position: Literal["beside_stair", "opposite_stair", "none"] = Field(default="beside_stair")
    target_room_width_m: float = Field(default=3.8, ge=2.6, le=7.0)
    stair_window_on_exterior: bool = Field(default=True)
    auto_snap_walls_to_piers: bool = Field(default=True)

    @field_validator("target_room_width_m", mode="before")
    @classmethod
    def c_trw(cls, v: Any) -> float:
        return _clamp(v or 3.8, 2.6, 7.0)


class FunctionalLayoutPlan(BaseModel):
    layout_concept: str
    roof_type: Literal[
        "flat_modern", "pitched_gable", "pitched_dormer", "hipped_classic", "villa_open_terrace"
    ] = Field(default="flat_modern")
    roof_color_hex: str = Field(default="#8B4A38")
    roof_mat_id: Literal["auto", "mat_roof_terracotta", "mat_roof_slate", "mat_roof_metal_seam"] = Field(default="auto")
    extra_entrances: List[ExtraEntrancePlan] = Field(min_length=0, max_length=3)
    facade_attachments: List[FacadeAttachmentPlan] = Field(min_length=0, max_length=5)
    rooftop_features: List[Literal[
        "penthouse_core", "hvac_cooling", "solar_array", "garden_pergola", "helipad_deck", "landmark_spire", "roof_skylight"
    ]] = Field(min_length=0, max_length=5)
    hvac_intensity: Literal["auto", "light", "medium", "heavy"] = Field(default="auto")
    solar_coverage: Literal["auto", "compact", "standard", "extensive"] = Field(default="auto")
    ac_density: Literal["auto", "low", "standard", "high"] = Field(default="auto")
    interior_layout: Optional[InteriorLayoutPlan] = Field(default=None)

    @field_validator("roof_color_hex", mode="before")
    @classmethod
    def c_rhex(cls, v: Any) -> str:
        return fix_hex(v, "#8B4A38")

    @field_validator("rooftop_features", mode="before")
    @classmethod
    def dedup_rfeats(cls, v: Any) -> List[str]:
        if not isinstance(v, list):
            return []
        seen, out = set(), []
        for item in v:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out[:5]

    @field_validator("roof_mat_id", mode="before")
    @classmethod
    def c_rmat(cls, v: Any) -> str:
        s = str(v or "auto").strip()
        return s if s in ("auto", "mat_roof_terracotta", "mat_roof_slate", "mat_roof_metal_seam") else "auto"


def build_dynamic_grammar_cls(asset_lib: AssetLibrary, mat_lib: MaterialLibrary) -> Type[BaseModel]:
    bay_ids = asset_lib.bay_ids()
    wall_mat_ids = ("auto",) + tuple(m["id"] for m in mat_lib.catalog if m["role"] == "wall")
    accent_mat_ids = ("auto",) + tuple(m["id"] for m in mat_lib.catalog if m["role"] in ("accent", "wall"))

    DynMat = create_model(
        "DynMaterialSpec",
        __base__=CustomMaterialSpec,
        wall_mat_id=(Literal[wall_mat_ids], Field(default="auto")),
        podium_mat_id=(Literal[wall_mat_ids], Field(default="auto")),
        accent_mat_id=(Literal[accent_mat_ids], Field(default="auto")),
    )
    DynTier = create_model(
        "DynVolumeTier",
        __base__=VolumeTierBase,
        main_rhythm=(List[Literal[bay_ids]], Field(min_length=1, max_length=3)),
        side_rhythm=(List[Literal[bay_ids]], Field(min_length=1, max_length=3)),
        tier_mat_id=(Literal[wall_mat_ids], Field(default="auto")),
    )
    DynTrims = create_model(
        "DynTrimModules",
        entrance_door=(Literal[asset_lib.by_role("entrance")], ...),
        pilaster=(Literal[asset_lib.by_role("pilaster")], ...),
        belt_course=(Literal[asset_lib.by_role("belt_course")], ...),
        corner=(Literal[asset_lib.by_role("corner")], ...),
        filler=(Literal[asset_lib.by_role("filler")], ...),
        roof_edge=(Literal[asset_lib.by_role("roof_edge")], ...),
    )
    return create_model(
        "DynBuildingGrammar",
        building_id=(str, ...),
        building_type=(BuildingType, Field(default="public")),
        climate_zone=(ClimateZone, Field(default="hot_summer_cold_winter")),
        design_concept=(str, ...),
        material_spec=(DynMat, ...),
        trims=(DynTrims, ...),
        tiers=(List[DynTier], Field(min_length=2, max_length=5)),
    )


def build_dynamic_plan_bundle_cls(asset_lib: AssetLibrary, mat_lib: MaterialLibrary) -> Type[BaseModel]:
    DynGrammarCls = build_dynamic_grammar_cls(asset_lib, mat_lib)
    return create_model(
        "BuildingPlanBundle",
        grammar=(DynGrammarCls, ...),
        layout=(FunctionalLayoutPlan, ...),
    )


def build_static_bundle_system_prompt(asset_lib: AssetLibrary, mat_lib: MaterialLibrary) -> str:
    """静态前缀系统提示词（固定放 messages[0]，最大化命中 KV Prefix Cache）。"""
    cat_brief = [
        {
            "id": c["id"], "role": c["role"], "w": c["width"], "h": c["height"],
            "wwr": c.get("window_ratio"), "style": c["style"][:3], "notes": c["notes"][:36],
        }
        for c in asset_lib.catalog
    ]
    mat_brief = [
        {"id": m["id"], "role": m["role"], "style": m["style"][:3], "notes": m["notes"][:30]}
        for m in mat_lib.catalog if m["role"] in ("wall", "accent", "roof")
    ]
    return (
        "你是严格遵守中国国家建筑规范与工程常理的资深主创建筑师，需在单次 JSON 中同时输出建筑体量文法(grammar)与外部功能机电布局(layout)。\n"
        "必须严格遵守以下设计铁律：\n"
        "1. 【阳光明快色调】除非指定 cyber_dark，外墙主色严禁发黑，metallic <= 0.35；\n"
        "2. 【分类型节能与语义】公建单立面常规<=0.70(禁选住宅阳台)；居住建筑严控东西北向窗墙比(多用 bay_residential_std_01 / bay_narrow_ribbed_01 / bay_north_compact_01，二层以上禁选 ground_*)；工业建筑总窗墙比<=0.50；\n"
        "3. 【层高与体量收分】严格参考 plausibility_hints.recommended_floor_height_m；体量栈 tiers 呈下大上小(上层 inset_m >= 下层 inset_m)，高层(>24m公建或>27m住宅)裙房相对塔楼退台 <= 4.0m；\n"
        "4. 【B+A 分部位选材】从下方 MATERIAL_CATALOG 选择 wall_mat_id、podium_mat_id(高层公建裙房推荐 mat_granite_base/mat_stone_limestone)、accent_mat_id、roof_mat_id 与 glass_style；\n"
        "5. 【屋顶与机电常理】>27m高层与工业厂房默认 flat_modern；平屋顶必须遵循 plausibility_hints.must_include_rooftop_if_flat；仅 helipad_allowed=true 时允许 helipad_deck；严禁使用 forbidden_attachments；\n"
        "6. 【显式属性优先】若输入中提供了 fixed_attrs（如指定 roof_type / facade_material / podium_floors），必须严格遵循指定项，其余未指定项由你结合风格自由设计；\n"
        "7. 【室内布局(可选 interior_layout)】若启用室内生成，请按体量与功能选择 core_position(west_end/east_end/center_core/north_center)、corridor_style、elevator_position，并保持 stair_window_on_exterior=true 与 auto_snap_walls_to_piers=true（隔墙对齐外墙实墙/窗间柱，禁止顶在窗户正中）。\n\n"
        "=== 静态构件库 CATALOG ===\n"
        + json.dumps(cat_brief, ensure_ascii=False, separators=(",", ":"))
        + "\n=== 静态材质库 MATERIAL_CATALOG ===\n"
        + json.dumps(mat_brief, ensure_ascii=False, separators=(",", ":"))
    )


ROOF_TYPE_ALIASES: Dict[str, str] = {
    "flat": "flat_modern", "flat_modern": "flat_modern",
    "gable": "pitched_gable", "pitched": "pitched_gable", "pitched_gable": "pitched_gable",
    "dormer": "pitched_dormer", "pitched_dormer": "pitched_dormer",
    "hip": "hipped_classic", "hipped": "hipped_classic", "hipped_classic": "hipped_classic",
    "terrace": "villa_open_terrace", "villa_open_terrace": "villa_open_terrace",
}

WALL_MAT_ALIASES: Dict[str, Tuple[str, str]] = {
    "brick": ("mat_brick_red", "brick"),
    "mat_brick_red": ("mat_brick_red", "brick"),
    "stone": ("mat_stone_limestone", "stone_blocks"),
    "limestone": ("mat_stone_limestone", "stone_blocks"),
    "mat_stone_limestone": ("mat_stone_limestone", "stone_blocks"),
    "granite": ("mat_granite_base", "stone_blocks"),
    "mat_granite_base": ("mat_granite_base", "stone_blocks"),
    "concrete": ("mat_concrete_smooth", "concrete"),
    "mat_concrete_smooth": ("mat_concrete_smooth", "concrete"),
    "ribbed_concrete": ("mat_concrete_ribbed", "ribbed_concrete"),
    "mat_concrete_ribbed": ("mat_concrete_ribbed", "ribbed_concrete"),
    "metal": ("mat_metal_panel", "metal_panel"),
    "mat_metal_panel": ("mat_metal_panel", "metal_panel"),
    "terracotta": ("mat_terracotta_panel", "brick"),
    "mat_terracotta_panel": ("mat_terracotta_panel", "brick"),
}


def normalize_entrance_side(val: Any) -> Optional[str | int]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in ("AUTO", "NONE", "NAN", "NULL"):
        return None
    if s in ("S", "N", "E", "W"):
        return s
    if s in ("LONGEST", "SHORTEST"):
        return s.lower()
    if re.match(r"^\d+$", s):
        return int(s)
    return None


def apply_explicit_fixed_attrs(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    fixed_attrs: Optional[Dict[str, Any]],
    total_height: float,
    mat_catalog_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan, Dict[str, Any]]:
    """指定照做、未指定自动设计：将用户显式指定的建筑细部属性硬锁定到 grammar / layout 中。"""
    if not fixed_attrs:
        return grammar, layout, {"entrance_side": None, "applied": [], "warnings": []}

    DynCls = type(grammar)
    g_dict = grammar.model_dump()
    l_dict = layout.model_dump()
    applied: List[str] = []
    warnings: List[str] = []
    entrance_side = normalize_entrance_side(fixed_attrs.get("entrance_side"))
    if entrance_side is not None:
        applied.append(f"entrance_side={entrance_side}")

    raw_roof = str(fixed_attrs.get("roof_type") or "").strip().lower()
    if raw_roof:
        mapped_roof = ROOF_TYPE_ALIASES.get(raw_roof)
        if mapped_roof:
            l_dict["roof_type"] = mapped_roof
            applied.append(f"roof_type={mapped_roof}")
            if mapped_roof != "flat_modern":
                l_dict["rooftop_features"] = []
                if total_height > 27.0:
                    warnings.append(f"[显式属性告警] 高度 {total_height:.1f}m>27m 仍强制指定 {mapped_roof} 坡/露台屋顶（已按指定照做）")
                elif mapped_roof == "villa_open_terrace" and total_height > 15.0:
                    warnings.append(f"[显式属性告警] 高度 {total_height:.1f}m>15m 仍强制指定 villa_open_terrace（已按指定照做）")

    raw_mat = str(fixed_attrs.get("facade_material") or fixed_attrs.get("wall_mat_id") or "").strip().lower()
    if raw_mat:
        if raw_mat in WALL_MAT_ALIASES:
            mid, pat = WALL_MAT_ALIASES[raw_mat]
            g_dict["material_spec"]["wall_mat_id"] = mid
            g_dict["material_spec"]["wall_pattern"] = pat
            if not fixed_attrs.get("wall_color_hex") and mat_catalog_map and mid in mat_catalog_map:
                g_dict["material_spec"]["base_color_hex"] = mat_catalog_map[mid]["def_hex"]
                g_dict["material_spec"]["secondary_color_hex"] = mat_catalog_map[mid]["def_sec"]
            applied.append(f"facade_material={mid}")
        elif mat_catalog_map and raw_mat in mat_catalog_map:
            g_dict["material_spec"]["wall_mat_id"] = raw_mat
            applied.append(f"facade_material={raw_mat}")

    raw_hex = str(fixed_attrs.get("wall_color_hex") or "").strip()
    if raw_hex:
        fixed_h = fix_hex(raw_hex, "")
        if fixed_h:
            g_dict["material_spec"]["base_color_hex"] = fixed_h
            applied.append(f"wall_color_hex={fixed_h}")

    if fixed_attrs.get("podium_floors") is not None and g_dict["tiers"]:
        try:
            pf = max(1, min(5, int(fixed_attrs["podium_floors"])))
            fh0 = float(g_dict["tiers"][0]["floor_height_m"])
            target_h = min(total_height * 0.65, round(pf * fh0, 2))
            g_dict["tiers"][0]["fixed_height_m"] = round(target_h, 2)
            applied.append(f"podium_floors={pf}({target_h:.1f}m)")
        except Exception:
            pass

    if fixed_attrs.get("floor_height_m") is not None and len(g_dict["tiers"]) >= 2:
        try:
            fh_req = max(2.8, min(6.5, float(fixed_attrs["floor_height_m"])))
            for t in g_dict["tiers"][1:]:
                t["floor_height_m"] = round(fh_req, 2)
            applied.append(f"floor_height_m={fh_req:.2f}m")
        except Exception:
            pass

    return (
        DynCls.model_validate(g_dict),
        FunctionalLayoutPlan.model_validate(l_dict),
        {"entrance_side": entrance_side, "applied": applied, "warnings": warnings},
    )


def _quantized_luma_jitter_hex(hex_str: str, delta_luma: float) -> str:
    s = str(hex_str).lstrip("#")
    rgb = np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    rgb = np.clip(rgb * (1.0 + float(delta_luma)), 0.08, 0.96)
    q = np.clip(np.round(rgb * 255.0 / 8.0) * 8.0, 0, 255).astype(int)
    return "#{:02X}{:02X}{:02X}".format(q[0], q[1], q[2])


def apply_micro_variation(
    grammar: BaseModel,
    layout: FunctionalLayoutPlan,
    building_id: str,
    seed: int = 42,
    micro_cfg: Optional[Dict[str, Any]] = None,
    fixed_attrs: Optional[Dict[str, Any]] = None,
) -> Tuple[BaseModel, FunctionalLayoutPlan]:
    DynCls = type(grammar)
    g_dict = grammar.model_dump()
    l_dict = layout.model_dump()
    g_dict["building_id"] = building_id

    cfg = micro_cfg or {}
    jitter = float(cfg.get("color_luma_jitter", 0.04))
    shuffle_pil = bool(cfg.get("shuffle_pilaster", False))
    locked_color = bool((fixed_attrs or {}).get("wall_color_hex"))

    rng = np.random.default_rng(int(seed))
    if jitter > 1e-4 and not locked_color:
        delta = float(rng.choice([-jitter, 0.0, jitter]))
        if abs(delta) > 1e-5:
            g_dict["material_spec"]["base_color_hex"] = _quantized_luma_jitter_hex(
                g_dict["material_spec"]["base_color_hex"], delta
            )
            g_dict["material_spec"]["secondary_color_hex"] = _quantized_luma_jitter_hex(
                g_dict["material_spec"]["secondary_color_hex"], delta
            )

    if shuffle_pil and len(g_dict["tiers"]) >= 2:
        for t in g_dict["tiers"][1:]:
            cur = int(t.get("pilaster_every_n", 0))
            if cur > 0:
                t["pilaster_every_n"] = int(max(1, min(3, cur + int(rng.choice([-1, 0, 1])))))

    return DynCls.model_validate(g_dict), FunctionalLayoutPlan.model_validate(l_dict)