# ArchProto Input Specification v1.0

[English](#archproto-input-specification-v10) | [中文](#archproto-输入规范-v10)

ArchProto V6 uses a single unified input format: **`district.yaml` + GIS vector basemap** (plus optional wind/style zone polygons).

## 1. GIS Building Footprints (`buildings_gis`)

- **Formats**: `.gpkg` (recommended, no field-name truncation), `.shp` (UTF-8 `.cpg`), `.geojson`.
- **CRS**: Any metric projected CRS (e.g. UTM, CGCS2000) or geographic WGS84 (`EPSG:4326`, auto-reprojected to local UTM). Invalid geometries are cleaned with `buffer(0)` and `simplify(0.02)`.

| Field | Required | Type | Description & `.shp` Alias Compatibility |
|---|---|---|---|
| `height` | **Yes** (or `floors`) | `float` | Total building height in meters (aliases: `height_m`, `bldg_h`, `h`). |
| `floors` | Optional | `int/float` | Used to estimate height when `height` is absent. |
| `bldg_id` | Optional | `str` | Unique building ID (auto-assigned `B_0001` if omitted). |
| `landuse` | Optional | `str` | Planning land-use code (e.g. `R2`, `C2`, `M1`) for rule routing. |
| `group` | Optional | `str` | Direct archetype assignment (bypasses `rules` matching). |
| `entrance_side` | Optional | `str` | Explicit main entrance direction (`S`/`N`/`E`/`W`/`longest`/`shortest` or edge index; alias: `ent_side`). Leave blank for auto-design. |
| `roof_type` | Optional | `str` | Explicit roof type (`flat`/`gable`/`dormer`/`hip`/`terrace`). Leave blank for auto-design. |
| `design_attrs` | Optional | `str` | JSON dict of extra explicit constraints, e.g. `{"podium_floors": 2, "facade_material": "brick", "wall_color_hex": "#DFD5C3"}` (alias: `des_attrs`). |
| `prompt` | Optional | `str` | Leave blank for normal buildings; fill only for unique landmarks. |
| `need_new` | Optional | `str` | Optional Level-3 custom parametric module request. |
| `seed` | Optional | `int` | Deterministic variation seed. |

### Explicit Attribute Precedence ("Obey Specified, Auto-Design Unspecified")
1. Per-building `overrides.<id>.fixed_attrs` & GIS explicit columns (`entrance_side`, `roof_type`, `design_attrs`)
2. Archetype `archetypes.<name>.fixed_attrs`
3. Automatic design by LLM + dual-core compliance engine

If a specified attribute conflicts with building-code heuristics (e.g. pitched roof on a >27m tower), ArchProto honors the explicit specification and emits a warning in `acceptance_report.json`.

## 2. Optional Style Zones (`zones_gis`)

Polygon layer containing a string attribute `zone_code` (e.g. `HISTORIC_CORE`, `CBD_CORE`, `RES_NORTH`, `TECH_PARK`). ArchProto spatially joins `zone_code` onto every building via centroid / maximum intersection area.

## 3. District Script (`district.yaml`)

- `project`: `name`, `climate_zone` (`severe_cold | cold | hot_summer_cold_winter | hot_summer_warm_winter | temperate_a`), `plan_granularity` (`prototype | hybrid | per_building`).
- `inputs`: `buildings_gis`, optional `zones_gis`, `origin_mode` (`auto | keep | recenter`).
- `archetypes`: Reusable building style templates with `building_type`, `style_preset`, `variants` (1–5), `micro_variation`, optional `fixed_attrs`, `prompt`, `need_new`.
- `rules`: Top-down first-match routing rules supporting `zone_code`, `landuse`, safe `expr` (e.g. `height >= 45`), and `default: true`.
- `overrides`: Per-building high-priority overrides keyed by `bldg_id` (supports `force_unique_llm: true`).
- `export`: `out_dir`, `split_strategy` (`by_grid | by_zone | by_count`), `grid_size_m`, `max_buildings_per_glb`, `add_ground`, `dedup_textures`, `run_acceptance`.

## 4. Output Protocol (`manifest.json`)

All exported tiles in `tiles_hq/*.glb` and `tiles_lite/*.glb` share the exact same `origin_offset_xy` and glTF Y-up convention (`glTF_X = X - ox, glTF_Z = -(Y - oy), glTF_Y = Z`), allowing batch drag-and-drop into Blender, Three.js, Cesium, or UE with zero spatial drift.

---

# ArchProto 输入规范 v1.0

[English](#archproto-input-specification-v10) | [中文](#archproto-输入规范-v10)

ArchProto V6 采用单一统一输入格式：**`district.yaml` + GIS 矢量底图**（可选风貌/风格分区多边形）。

## 1. GIS 建筑基底（`buildings_gis`）

- **格式**：`.gpkg`（推荐，无字段名截断）、`.shp`（UTF-8 `.cpg`）、`.geojson`。
- **坐标系（CRS）**：任意以米为单位的投影坐标系（如 UTM、CGCS2000）或 WGS84 地理坐标系（`EPSG:4326`，自动重投影至本地 UTM）。无效几何会通过 `buffer(0)` 和 `simplify(0.02)` 自动修复清理。

| 字段 | 是否必填 | 类型 | 说明与 `.shp` 短字段别名兼容 |
|---|---|---|---|
| `height` | **是**（或填 `floors`） | `float` | 建筑总高度，单位为米（别名：`height_m`, `bldg_h`, `h`）。 |
| `floors` | 可选 | `int/float` | 在缺失 `height` 时用于估算建筑高度。 |
| `bldg_id` | 可选 | `str` | 建筑唯一 ID（省略时自动生成 `B_0001` 等）。 |
| `landuse` | 可选 | `str` | 规划用地代码（如 `R2`、`C2`、`M1`），用于规则路由。 |
| `group` | 可选 | `str` | 直接指定原型分组（跳过 `rules` 匹配）。 |
| `entrance_side` | 可选 | `str` | 显式指定主入口朝向（`S`/`N`/`E`/`W`/`longest`/`shortest` 或边索引；别名：`ent_side`）。留空则自动设计。 |
| `roof_type` | 可选 | `str` | 显式指定屋顶类型（`flat`/`gable`/`dormer`/`hip`/`terrace`）。留空则自动设计。 |
| `design_attrs` | 可选 | `str` | 额外显式约束的 JSON 字典，如 `{"podium_floors": 2, "facade_material": "brick", "wall_color_hex": "#DFD5C3"}`（别名：`des_attrs`）。 |
| `prompt` | 可选 | `str` | 普通建筑留空；仅在独特地标建筑上填写。 |
| `need_new` | 可选 | `str` | 可选的 Level-3 自定义参数化构件需求描述。 |
| `seed` | 可选 | `int` | 确定性变体随机种子。 |

### 显式属性优先级（“指定必遵、未指定自动设计”）
1. 单栋 `overrides.<id>.fixed_attrs` 及 GIS 显式列（`entrance_side`、`roof_type`、`design_attrs`）
2. 原型 `archetypes.<name>.fixed_attrs`
3. 由 LLM + 双核合规引擎自动设计

若指定属性与建筑规范启发式规则冲突（例如在 >27m 高层塔楼上指定坡屋顶），ArchProto 会尊重显式指定，并在 `acceptance_report.json` 中发出警告。

## 2. 可选风格分区（`zones_gis`）

包含字符串属性 `zone_code` 的多边形图层（如 `HISTORIC_CORE`、`CBD_CORE`、`RES_NORTH`、`TECH_PARK`）。ArchProto 会通过质心/最大相交面积将 `zone_code` 空间连接至每栋建筑。

## 3. 片区脚本（`district.yaml`）

- `project`：`name`、`climate_zone`（`severe_cold | cold | hot_summer_cold_winter | hot_summer_warm_winter | temperate_a`）、`plan_granularity`（`prototype | hybrid | per_building`）。
- `inputs`：`buildings_gis`、可选 `zones_gis`、`origin_mode`（`auto | keep | recenter`）。
- `archetypes`：可复用的建筑风格模板，包含 `building_type`、`style_preset`、`variants`（1–5）、`micro_variation`，可选 `fixed_attrs`、`prompt`、`need_new`。
- `rules`：自上而下首条匹配的路由规则，支持 `zone_code`、`landuse`、安全表达式 `expr`（如 `height >= 45`）以及 `default: true`。
- `overrides`：以 `bldg_id` 为键的单栋高优先级覆写（支持 `force_unique_llm: true`）。
- `export`：`out_dir`、`split_strategy`（`by_grid | by_zone | by_count`）、`grid_size_m`、`max_buildings_per_glb`、`add_ground`、`dedup_textures`、`run_acceptance`。

## 4. 输出协议（`manifest.json`）

`tiles_hq/*.glb` 与 `tiles_lite/*.glb` 中所有导出的瓦片均共享完全相同的 `origin_offset_xy` 与 glTF Y-up 坐标约定（`glTF_X = X - ox, glTF_Z = -(Y - oy), glTF_Y = Z`），支持零空间漂移批量拖入 Blender、Three.js、Cesium 或 UE。
