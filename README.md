# ArchProto V6

[English](#archproto-v6) | [中文](#archproto-v6-中文)

**District-scale procedural 3D architecture generator** driven by a unified district design script (`district.yaml` + GIS vector basemap), featuring LLM structured planning, Chinese building code compliance checks, explicit attribute locking, and multi-GLB Dual-LOD tiled export.

## Key Features

- **Unified District Script Input**: Single standard workflow — `district.yaml` + GIS footprints (`.gpkg` / `.shp` / `.geojson`) + optional style zones (`zones.shp`).
- **Explicit Constraint Locking ("Obey Specified, Auto-Design Unspecified")**: Specify fine-grained building attributes (`entrance_side`, `roof_type`, `facade_material`, `podium_floors`, `wall_color_hex`) per building or per archetype; specified items are strictly enforced while unspecified items are automatically designed.
- **District-Scale Speedups**:
  - **Prototype Bucketing + K-Variants**: Cuts LLM calls by **~78%–89%** across 60–120+ building districts with deterministic micro-variations.
  - **Merged Single-Pass Schema (`BuildingPlanBundle`) + Static Prefix KV Cache**: Combines massing grammar and functional/MEP layout into one structured request (**~6× faster** than two-stage prompting).
  - **Cross-Platform Multi-Core Assembly (`spawn`-safe)**: Parallel tile assembly on both Windows and Linux.
- **Dual-Core Compliance & Plausibility Review**: Automated checks & self-healing for WWR by orientation/climate zone, ADA entrance ramps & divider handrails, fire rescue windows, exterior staircase 2m fire-separation solid walls, super-high-rise refuge floors, and rooftop MEP sizing.
- **Multi-GLB Dual-LOD Tiled Export**:
  - Material-batched meshes (reducing **28,000+ DrawCalls → ~20 Meshes** per tile).
  - Simultaneous export of **`tiles_hq/*.glb`** (512px PBR, full detail for Blender/offline rendering) and **`tiles_lite/*.glb`** (vertex-welded, 256px JPEG, optional `gltfpack` meshopt compression for Three.js/Cesium Web).
  - Shared `origin_offset_xy` in `manifest.json` guarantees zero-offset tile assembly in Blender, Three.js, Cesium, and UE.

## Demo Preview (`riverside_district_demo`)

All images below are generated from the built-in 60-building demo district (`archproto init-demo --scale 1`), exported as **6 Dual-LOD tiles** sharing a single `origin_offset_xy` (`[352089.0465, 3456187.1277]`, `EPSG:32650`).

| Metric | Value |
|---|---|
| Buildings / Tiles | `60` buildings → `6` tiles (`by_grid`) |
| Prototype Bucketing | `8` buckets, `13` unique variants (`78.3%` fewer than per-building, `89.2%` vs V5 dual-stage) |
| DrawCall Batching | e.g. `tile_1_0`: `28,946` raw nodes → `20` meshes; `tile_0_0`: `16,466` → `25` meshes |
| Dual-LOD Size | HQ `59.33 MB` (`60,758.2 KB`) vs Lite `11.21 MB` (`11,478.1 KB`, **81.1% smaller**) |

### Tile Spatial Alignment (`district_tiles_alignment.png`)

![District Tiles Alignment](docs/images/district_tiles_alignment.png)

*Auto-generated 2D alignment diagnostic showing all 6 tiles partitioned by grid with shared local origin `(0, 0)` (mapped to `origin_offset_xy` in `manifest.json`). Each label reports building count and HQ / Lite GLB file sizes.*

### District Overview (`tiles_hq/*.glb` — 6 Tiles Assembled)

![District HQ Overview](docs/images/tiles_hq_overview.png)

*Full 60-building district overview with all 6 `tiles_hq/*.glb` tiles loaded together seamlessly (zero spatial drift). Four distinct style zones are visible: historic brick (front), residential mid-rise (left), tech park (rear center), and CBD towers (right).*

### Architectural & Compliance Showcases

![Compliant & Mutated Typologies](docs/images/showcase_compliant_mutated.png)

*`city_v5_compliant_mutated.glb` — Four distinct building typologies side by side (low-rise industrial/office, mid-rise classic stone with rooftop antenna & HVAC units, ~113 m chamfered glass curtain-wall tower, and brick office), showcasing exterior fire staircases, podiums, and facade material diversity.*

| Engineering Extremes (~133 m Super-High-Rise) | Roof Typology Showcase |
| :---: | :---: |
| ![Engineering Extremes](docs/images/showcase_engineering_extremes.png) | ![Roof Showcase](docs/images/showcase_roof_showcase.png) |
| *`city_v5_engineering_extremes.glb` — Super-high-rise tower (~133 m) with two dark horizontal **refuge louver floors**, paired with mid-rise residential and low-rise office buildings.* | *`city_v5_roof_showcase.glb` — Four explicit roof types in one row: **dormer** pitched roof, **terrace** roof with pergola & greenery, **gable** roof, and L-shaped **hip** roof.* |

### Doors, Symmetric Capped Balconies & Open Corridors

- **Dedicated Entrance Door Materials & Geometry**: Added `door` (`mat_door_wood` / `mat_door_metal`) and `metal_dark` slots so `door_classic_arch_01`, `door_grand_canopy_01`, `door_terrace_sliding_01`, and secondary doors render as framed double-leaf doors with handles, push bars, kickplates, and transom mullions instead of brick/stone wall slabs.
- **Symmetric Capped Balconies**: Removed the full-height left side divider wall in `bay_minimal_balcony_01` / `bay_minimal_balcony_high_01`; both sides are now capped with matching glass guardrails, handrails, curbs, and wall-return posts.
- **Open Recessed Corridors / Arcades / Wrap Galleries**: `VolumeTier` supports `corridor_depth_m`, `corridor_sides` (`all`/`main`/`side`/`S`/`N`/`E`/`W`), `corridor_column_spacing_m`, and `corridor_railing`, with automatic core recession, neighbor solid-wall trimming (no windows intruding into corridors), inner corner posts, and main-entrance column clearance.

![Brick Cottage Wooden Double Door](docs/images/assets_door_balcony_fixed.png)

*Chrome WebGL render of `house_01_brick_door.glb` — `door_classic_arch_01` now shows real recessed wood-grain double-leaf panels, vision windows, kickplates, dark handles, and glazed transom mullions.*

![Small Houses: Doors, Balconies, Arcade & Wrap Gallery](docs/images/showcase_corridor_houses.png)

*Chrome WebGL render of `small_houses_showcase.glb` — All 4 test houses side by side: brick cottage with wooden door, 3F townhouse with **symmetric capped balconies** (no continuous side wall), front arcade colonnade + upper corridor, and L-shaped wrap-around gallery (`S+E`) with hipped slate roof.*

### Optional Interior Layout, Furniture & Dual-Variant Export

Enable interior generation via `export.build_interior: true` or export **both** exterior-only and with-interior Dual-LOD GLBs in a single run via `export.export_both_variants: true`:

- **GB-Compliant Enclosed Stairwells**: 4-sided enclosed shafts per GB 50016 §6.4.2 / GB 55037 §7.1.8 with exterior daylight/ventilation windows (`1.4 m × 1.5 m`), double-run flights, landings, handrails, and framed doors.
- **Area-Based Core Sizing & Entrance Clearance**: Automatically sizes `1–2` opposite-end stairwells (≥ 200 m² triggers dual egress stairs) and `0–3` side-by-side elevator shafts, while reserving a mandatory `4.6 m × 3.4 m` main-entrance lobby clearance so cores never block the front door.
- **Pier-Snapped Partitions & LLM Planning**: `InteriorLayoutPlan` integrates with `FunctionalLayoutPlan` (LLM + `HeuristicBackend`); partition walls snap to exterior solid piers/bay seams, and `review_interior_layout` scores compliance, entrance clearance, and empty rooms (`0–100`).
- **Typology-Matched Furniture & Split AC**: Optional `export.place_furniture: true` populates `living`, `bedroom`, `studio`, and `bathroom` rooms matched to `residential` / `public` / `industrial` buildings (with wall-mounted AC units in living/bedroom/studio rooms, none in bathrooms) and scales multi-row desks/dining sets for deep rooms.
- **High-Transparency Glass & Dual Export**: Interior mode uses `alphaMode="BLEND"` (`glass_alpha=0.17` default, `0.13` in examples) preserved through Dual-LOD export; `export_both_variants: true` writes both `tiles_hq/` + `tiles_lite/` (exterior-only) and `tiles_interior_hq/` + `tiles_interior_lite/` (with interior), all upright **Y-up** for Blender.

| 3D Transparent Glass Interior Buildings | 4 Taller Diverse Buildings (With Interior & Furniture) |
| :---: | :---: |
| ![Interior Transparent Preview](docs/images/showcase_interior_transparent.png) | ![4 Taller Diverse Buildings With Interior](docs/images/showcase_taller_interior.png) |

*`examples/interior_buildings_test.py` & `examples/run_taller_buildings_pipeline_test.py` — 4 taller diverse buildings (12F CBD office, 10F residential, 8F brick culture, 6F R&D industrial): `4/4` zero errors, `100.0/100` compliance & plausibility, `0` empty rooms across `235` rooms, Exterior HQ `6.23 MB` / Lite `0.92 MB`, Interior HQ `10.61 MB` / Lite `1.20 MB`, `pytest` `8/8` passed.*

### Multi-Zone Building Heights & Elevated Skybridges (Vector Regions & Structured Prompts)

ArchProto supports stepped multi-height buildings and **elevated skybridges / suspended corridors** via generalized horizontal level-slicing (`archproto.geometry.height_zones`), eliminating internal seam walls, capping every stepped terrace with roof slabs and exposed-edge parapets, adding structural underside soffit decks/beams for suspended bridges, and supporting disconnected upper towers (`MultiPolygon`):

- **Input Mode 1 — Vector Basemap Drawn Regions (Fine-Grained)**: Draw touching/overlapping sub-regions sharing `bldg_id` (with per-region `height`, optional `base_z > 0.5` for elevated skybridges, `zone_kind`, `zone_id`, `zone_color`, `priority`, `roof_type`) in `buildings_gis`, or supply a separate `inputs.height_zones_gis` layer.
- **Input Mode 2 — Structured Prompt / Spec (`HeightZoningPlan`)**: Control simple shapes via structured Chinese/English prompts (`parse_height_zoning_prompt`) or YAML/JSON specs (`l_shape`, `polyline`, `overlapping_rects`, `twin_towers_skybridge`, `strip_split`, plus optional `skybridges` attachable to any mode).
- **Smart Rooftop Penthouse Policy**: Low-rise buildings (`height < 10.5m`, ≤ 2 floors) and high-tech / modern metal-curtain-wall buildings automatically treat elevator/electrical rooms as internal (omitting protruding rooftop `penthouse_core`), while traditional mid/high-rise buildings retain rooftop cores (explicitly overridable via `fixed_attrs.rooftop_penthouse`).
- **Verified Examples (`examples/zoned_heights_test.py`)**: 10 test buildings across both modes (L-shape two wings, two 1/4-overlapping rectangles, 3-bend & 4-bend polylines, U-shape twin towers, and high-tech twin towers with elevated skybridge `14m..20m`), **fully compatible with `build_interior=True`, transparent glass (`glass_alpha=0.13`), and furniture** (skybridges remain open glass walkways with **zero furniture**). Mode 1 dual-variant pipeline: `5/5` zero errors, `100.0/100` compliance & plausibility, Exterior HQ `6.95 MB` / Lite `1.16 MB` (`8,781 → 23` meshes); Mode 2 structured prompt/spec: `5/5` zero errors; `pytest` `18/18` passed.

| Vector-Drawn Zoned Heights (5 Buildings, Exterior) | Vector-Drawn Zoned Heights (Transparent Glass + Interior, Open Skybridge) |
| :---: | :---: |
| ![Zoned Heights Vector Exterior](docs/images/showcase_zoned_heights_vector.png) | ![Zoned Heights Transparent Interior](docs/images/showcase_zoned_heights_interior.png) |
| *Chrome WebGL render of `mode1_vector_exported/tiles_hq/tile_chunk_00.glb` — L-shape, 1/4-overlapping rectangles, 4-bend zigzag, U-shape twin towers, and high-tech twin towers with elevated skybridge (`base_z=14m..20m`).* | *Chrome WebGL render of `tiles_interior_hq/tile_chunk_00.glb` — Transparent glass (`glass_alpha=0.13`) revealing furnished rooms across high towers & low stepped wings, with the elevated skybridge kept open and furniture-free.* |

| Structured Prompt / Spec Zoned Heights (5 Buildings) | High-Tech Twin Towers + Elevated Skybridge (Internal MEP Roof) |
| :---: | :---: |
| ![Zoned Heights Prompt Showcase](docs/images/showcase_zoned_heights_prompt.png) | ![High-Tech Twin Towers Skybridge](docs/images/showcase_skybridge_twins.png) |
| *Chrome WebGL render of `mode2_prompt_showcase.glb` — Generated from Chinese structured prompts & `HeightZoningPlan` specs (L-shape, 3-bend & 4-bend polylines, 1/4-overlapping rectangles, twin towers + skybridge).* | *Chrome WebGL close-up of `prompt_05_skybridge_twins.glb` — Asymmetric 28 m / 24 m towers linked by a 14 m–20 m glazed skybridge with underside soffit deck/beams and clean high-tech roofs (no protruding rooftop penthouse).* |

## Quick Start

```bash
conda create -n archproto python=3.11 -y
conda activate archproto
pip install -e ".[dev]"

# 1. Check GPU/VRAM tier, LLM endpoint & optional gltfpack
archproto doctor

# 2. Generate a 60-building multi-zone demo district
archproto init-demo --out ./examples/riverside_demo --scale 1

# 3. Validate script & GIS inputs
archproto validate ./examples/riverside_demo/district.yaml

# 4. Run full pipeline (auto-detects LLM; falls back to CPU HeuristicBackend if offline)
archproto run ./examples/riverside_demo/district.yaml --mode auto --workers 4
```

## Hardware & LLM Backend Deployment (16 GB – 48 GB VRAM)

ArchProto uses a unified OpenAI-compatible Structured Output backend (`--llm-url`), supporting **`llama-server` (`llama.cpp`)**, **Ollama (`/v1`)**, **vLLM / SGLang**, and cloud APIs. Thinking mode is disabled by default for maximum JSON throughput.

| VRAM Tier | Recommended Model | Recommended Engine | Concurrency |
|---|---|---|---|
| **16 GB** (e.g. RTX 5070 Ti / 4080) | `Qwen4-35B-A3B` (UD-Q3_K_XL, Engram offload) or `Qwen3.8-27B` (IQ4_XS) | `llama-server` (Win/Linux) | `np=1–2`, `ctx=8192` |
| **24 GB** (e.g. RTX 4090 / L4) | `Qwen4-35B-A3B` (UD-IQ4_XS) or `qwen3.8:27b` (Q4_K_M) | `llama-server` / `Ollama` | `np=2–3`, `ctx=16384` |
| **48 GB** (e.g. A6000 / L40S) | `Qwen4-35B-A3B` (Q4_K_M / FP8) or `Qwen3.8-27B` (FP8) | `vLLM` / `SGLang` / `llama-server` | `np=4–8`, `ctx=32768` |
| **CPU / No GPU** | Built-in `HeuristicBackend` or Cloud OpenAI-compat API | Built-in / Cloud | — |

Example running against a local `llama-server` or Ollama endpoint:

```bash
archproto run ./examples/riverside_demo/district.yaml \
  --mode force_llm \
  --llm-url http://127.0.0.1:11434/v1 \
  --model qwen3.8:27b \
  --workers 4
```

## Documentation

- [Input Specification (`docs/INPUT_SPEC.md`)](docs/INPUT_SPEC.md) — GIS attribute schema, `district.yaml` routing & explicit attribute rules, and `manifest.json` protocol.

## Engineering Disclaimer

The built-in Chinese building code checks (referencing GB 50016, GB 55037, GB 55015, GB 50352, GB 55019, JGJ 100) are **simplified geometric approximations for conceptual urban massing, procedural visualization, and research prototyping only**. Generated 3D models and compliance reports **must not** be used directly for construction drawings, statutory code review, structural engineering, or fire-safety certification.

## License

Licensed under the [Apache License 2.0](LICENSE). All default PBR textures are procedurally synthesized; if you drop external scanned PBR packs into `materials/`, please ensure they are CC0 or appropriately licensed.

---

# ArchProto V6 中文

[English](#archproto-v6) | [中文](#archproto-v6-中文)

**片区级程序化 3D 建筑生成器**，由统一的片区设计脚本（`district.yaml` + GIS 矢量底图）驱动，支持 LLM 结构化规划、中国建筑规范合规性检查、显式属性锁定以及多 GLB Dual-LOD 分块导出。

## 核心特性

- **统一片区脚本输入**：单一标准工作流——`district.yaml` + GIS 建筑基底（`.gpkg` / `.shp` / `.geojson`）+ 可选风貌分区（`zones.shp`）。
- **显式约束锁定（“指定必遵、未指定自动设计”）**：支持按单栋或按原型指定精细建筑属性（`entrance_side`、`roof_type`、`facade_material`、`podium_floors`、`wall_color_hex`）；指定项严格执行，未指定项由系统自动设计。
- **片区级加速优化**：
  - **原型分桶 + K 变体**：在 60–120+ 栋片区上通过确定性微变体将 LLM 调用量减少 **约 78%–89%**。
  - **单次合并 Schema（`BuildingPlanBundle`）+ 静态前缀 KV 缓存**：将体量文法与功能/机电布局合并为一次结构化请求（相比两阶段提示 **快约 6 倍**）。
  - **跨平台多核装配（`spawn` 安全）**：在 Windows 与 Linux 上均支持瓦片并行装配。
- **双核合规与合理性验收**：针对分朝向/分气候区窗墙比、无障碍坡道与中分扶手、消防救援窗、外挂楼梯 2m 防火实墙间距、超高层避难层以及屋顶机电设备规模提供自动检查与自愈修正。
- **多 GLB Dual-LOD 分块导出**：
  - 按材质合并网格（每瓦片 **28,000+ DrawCall → 约 20 个 Mesh**）。
  - 同步导出 **`tiles_hq/*.glb`**（512px PBR，完整细节，适用于 Blender/离线渲染）与 **`tiles_lite/*.glb`**（顶点焊接、256px JPEG、可选 `gltfpack` meshopt 压缩，适用于 Three.js/Cesium Web 端）。
  - `manifest.json` 中共享 `origin_offset_xy`，确保在 Blender、Three.js、Cesium 与 UE 中零偏移拼装。

## 演示效果预览（`riverside_district_demo`）

以下图片均来自内置的 60 栋示例片区（`archproto init-demo --scale 1`），导出为 **6 块 Dual-LOD 瓦片**，共享同一原点偏移 `origin_offset_xy`（`[352089.0465, 3456187.1277]`，`EPSG:32650`）。

| 指标 | 数值 |
|---|---|
| 建筑 / 瓦片数 | `60` 栋建筑 → `6` 块瓦片（`by_grid` 网格切分） |
| 原型分桶统计 | `8` 个原型桶、`13` 套唯一变体（相比逐栋规划减少 `78.3%`，相比 V5 双阶段减少 `89.2%`） |
| DrawCall 合批 | 例如 `tile_1_0`：`28,946` 原始节点 → `20` 个 Mesh；`tile_0_0`：`16,466` → `25` 个 Mesh |
| Dual-LOD 总体积 | HQ `59.33 MB`（`60,758.2 KB`）vs Lite `11.21 MB`（`11,478.1 KB`，**压缩 81.1%**） |

### 瓦片空间对齐图（`district_tiles_alignment.png`）

![片区瓦片对齐图](docs/images/district_tiles_alignment.png)

*管线自动生成的 2D 对齐诊断图：6 块瓦片按网格切分并共享局部原点 `(0, 0)`（对应 `manifest.json` 中的 `origin_offset_xy`）。每个标签标出该瓦片包含的建筑栋数以及 HQ / Lite GLB 体积。*

### 片区总览（`tiles_hq/*.glb` — 6 块瓦片拼装）

![片区 HQ 总览](docs/images/tiles_hq_overview.png)

*6 块 `tiles_hq/*.glb` 直接加载拼装后的 60 栋片区总览（零空间偏移）。可清晰看到四个风格分区：历史砖石区（前景）、多层/中高层住宅区（左侧）、科技园低层区（后中）以及 CBD 高层区（右侧）。*

### 建筑多样性与规范特性示例

![合规与变异建筑类型示例](docs/images/showcase_compliant_mutated.png)

*`city_v5_compliant_mutated.glb` — 四类不同建筑并列展示（低层工业/办公、带屋顶天线与 HVAC 机组的中高层石材办公、约 113 m 倒角玻璃幕墙超高层、砖石办公），呈现外挂疏散楼梯、裙房与多材质立面效果。*

| 工程极限示例（约 133 m 超高层） | 屋顶类型示例 |
| :---: | :---: |
| ![工程极限示例](docs/images/showcase_engineering_extremes.png) | ![屋顶类型示例](docs/images/showcase_roof_showcase.png) |
| *`city_v5_engineering_extremes.glb` — 约 133 m 超高层塔楼，包含两道深色水平**避难层百叶带**，并列搭配中高层住宅与低层办公楼。* | *`city_v5_roof_showcase.glb` — 四种显式屋顶类型同框：**老虎窗坡屋顶（dormer）**、带廊架与绿化的**退台露台屋顶（terrace）**、**双坡屋顶（gable）**及 L 形**四坡屋顶（hip）**。* |

### 大门贴图修复、双侧封口阳台与开敞连廊

- **独立门材质与双开门造型**：新增 `door`（`mat_door_wood` / `mat_door_metal`）与 `metal_dark` 材质槽，重构 `door_classic_arch_01`、`door_grand_canopy_01`、`door_terrace_sliding_01` 及次入口，补齐门缝、门框、踢脚板、拉手/推杆与亮窗竖框，解决门板变成砖墙/石墙的问题。
- **双侧对称封口阳台**：移除 `bay_minimal_balcony_01` / `bay_minimal_balcony_high_01` 左侧通高隔墙，改为左右对称的玻璃护栏 + 扶手 + 挡水边 + 立柱封口。
- **退进式开敞连廊 / 骑楼 / 环廊**：`VolumeTier` 支持 `corridor_depth_m`、`corridor_sides`（`all`/`main`/`side`/`S`/`N`/`E`/`W`）、`corridor_column_spacing_m` 与 `corridor_railing`；自动退进核心筒、裁剪相邻侧墙防止窗户侵入连廊、收口内转角并避让正门柱位。

![红砖小屋与双开实木门](docs/images/assets_door_balcony_fixed.png)

*Chrome WebGL 实渲染 `house_01_brick_door.glb` — `door_classic_arch_01` 呈现真实木纹双开嵌板门、玻璃视窗、踢脚板、竖拉手与亮窗竖框。*

![四栋小房子：木门、双侧封口阳台、骑楼与环廊](docs/images/showcase_corridor_houses.png)

*Chrome WebGL 实渲染 `small_houses_showcase.glb` — 四栋小房子并列：红砖双开木门小屋、3 层**双侧对称封口阳台**住宅（无通高侧墙）、底层骑楼+二层外廊及 `S+E` 双面贯通转角环廊。*

### 可选室内布局、家具空调与双版本导出

支持通过 `export.build_interior: true` 生成室内，或通过 `export.export_both_variants: true` 一次运行同时导出**无内构版**与**有内构版**两套 Dual-LOD GLB：

- **国标四面封闭楼梯间**：参考 GB 50016 §6.4.2 / GB 55037 §7.1.8，四面围护并配北向外墙采光通风窗（`1.4 m × 1.5 m`）、双跑踏步、平台、扶手与门框。
- **按面积配置梯量与正门净空**：自动配置 `1–2` 部对置疏散楼梯（`≥ 200㎡` 双楼梯）与 `0–3` 部并排电梯井，并强制预留 `4.6 m × 3.4 m` 正门大厅净空，严禁挡住正门。
- **窗间柱吸附、LLM 接入与室内审查**：`InteriorLayoutPlan` 接入 `FunctionalLayoutPlan`（LLM + `HeuristicBackend`），隔墙自动吸附外墙窗间柱/开间缝避免顶窗；`review_interior_layout` 输出 `0–100` 审查得分与问题清单。
- **匹配房屋类型的家具与空调**：开启 `export.place_furniture: true` 后自动布置**家居/客厅、卧室、工作室、卫生间**（住宅/公建/工业按类型匹配；客厅/卧室/工作室配壁挂空调，卫生间不放空调），深房间自动加密双排工位或餐桌区，消除空房间。
- **高透玻璃与双版本导出**：室内模式启用 `alphaMode="BLEND"` 高透玻璃（默认 `glass_alpha=0.17`，示例 `0.13`）并在 Lite GLB 中保留透明；`export_both_variants: true` 同步输出 `tiles_hq/` + `tiles_lite/`（无内构）与 `tiles_interior_hq/` + `tiles_interior_lite/`（有内构），均为 Blender 直立 **Y-up** 朝向。

| 透明玻璃室内布局两栋示例 | 4 栋高层不同类型建筑（含内构与家具） |
| :---: | :---: |
| ![室内高透预览](docs/images/showcase_interior_transparent.png) | ![4 栋高层含内构建筑](docs/images/showcase_taller_interior.png) |

*`examples/interior_buildings_test.py` 与 `examples/run_taller_buildings_pipeline_test.py` — 4 栋高层不同类型建筑（12 层 CBD 写字楼、10 层高层住宅、8 层红砖文化楼、6 层研发厂房）：`4/4` 零报错、双核验收 `100.0/100`、`235` 间房间 `0` 空房；无内构 HQ `6.23 MB` / Lite `0.92 MB`，有内构 HQ `10.61 MB` / Lite `1.20 MB`，`pytest` `8/8` 通过。*

### 建筑分区域不同高度与悬空连廊（矢量分区 + 结构化提示词）

通过广义水平等高面切片引擎（`archproto.geometry.height_zones`）支持单栋建筑不同区域设定不同高度及**悬空连廊**，自动消除内部交界墙，为每个退台铺设屋顶楼板与外露边女儿墙，为悬空连廊底面铺设结构底板与钢梁，并完整兼容透明玻璃内构与家具（**悬空连廊保持通透玻璃通道，不放家具**）：

- **输入方式一：底面矢量图画区域（精细控制）**：在 `buildings_gis` 中绘制共享 `bldg_id` 的多区域（或配置 `inputs.height_zones_gis`），支持 `base_z > 0.5` 定义 `[base_z, height]` 悬空连廊以及 `zone_kind`、`zone_color`、`priority`、`roof_type`。
- **输入方式二：结构化提示词 / 规格**：支持 `HeightZoningPlan`（`l_shape`、`polyline`、`overlapping_rects`、`twin_towers_skybridge`、`strip_split` 及任意模式附加 `skybridges`）与中英文结构化提示词解析（`parse_height_zoning_prompt`）。
- **屋顶电梯/配电房智能过滤**：低层建筑（`height < 10.5m`，≤ 2 层）与高科技/现代金属幕墙建筑默认不放突出屋顶的 `penthouse_core`（视为内置机房/无机房电梯），传统砖石多层/高层建筑照常保留。

| 底面矢量图分区 5 栋总览（外观版） | 底面矢量图分区 5 栋总览（高透内构版，悬空连廊无家具） |
| :---: | :---: |
| ![矢量分区高度外观](docs/images/showcase_zoned_heights_vector.png) | ![矢量分区高度内构](docs/images/showcase_zoned_heights_interior.png) |
| *Chrome WebGL 实渲染 `tiles_hq/tile_chunk_00.glb` — L 型两段、1/4 重叠矩形、四折红砖折线、U 型合院双塔及高科技双塔悬空连廊（`base_z=14m..20m`）。* | *Chrome WebGL 实渲染 `tiles_interior_hq/tile_chunk_00.glb` — 高透玻璃（`glass_alpha=0.13`）展示高塔与低区退台翼满铺房间家具，右侧悬空连廊通透无家具。* |

| 结构化提示词 / 规格 5 栋总览 | 高科技双塔悬空连廊特写（内置机房洁净屋面） |
| :---: | :---: |
| ![结构化提示词分区高度](docs/images/showcase_zoned_heights_prompt.png) | ![高科技双塔悬空连廊](docs/images/showcase_skybridge_twins.png) |
| *Chrome WebGL 实渲染 `mode2_prompt_showcase.glb` — 由中文结构化提示词与 `HeightZoningPlan` 直接驱动生成（L 型、三折/四折折线、1/4 重叠矩形、双塔悬空连廊）。* | *Chrome WebGL 实渲染 `prompt_05_skybridge_twins.glb` — 28 m / 24 m 不等高双塔 + 14 m–20 m 悬空连廊（含底面结构梁板），高科技屋面无突出配电房。* |

*`examples/zoned_heights_test.py` — 两种输入共 10 栋测试建筑：方式一双版本管线 `5/5` 零报错、`100.0/100` 合规与合理性、外观 HQ `6.95 MB` / Lite `1.16 MB`；`pytest` `18/18` 全部通过。*

## 快速开始

```bash
conda create -n archproto python=3.11 -y
conda activate archproto
pip install -e ".[dev]"

# 1. 检测 GPU/显存档位、LLM 端点及可选的 gltfpack
archproto doctor

# 2. 生成 60 栋多分区示例片区
archproto init-demo --out ./examples/riverside_demo --scale 1

# 3. 校验设计脚本与 GIS 输入
archproto validate ./examples/riverside_demo/district.yaml

# 4. 运行完整管线（自动探测 LLM；离线时回退至 CPU HeuristicBackend）
archproto run ./examples/riverside_demo/district.yaml --mode auto --workers 4
```

## 硬件与 LLM 后端部署（16 GB – 48 GB 显存）

ArchProto 使用统一的 OpenAI 兼容结构化输出后端（`--llm-url`），支持 **`llama-server`（`llama.cpp`）**、**Ollama（`/v1`）**、**vLLM / SGLang** 以及云端 API。默认关闭 Thinking 模式以获得最高 JSON 吞吐率。

| 显存档位 | 推荐模型 | 推荐引擎 | 并发配置 |
|---|---|---|---|
| **16 GB**（如 RTX 5070 Ti / 4080） | `Qwen4-35B-A3B`（UD-Q3_K_XL，Engram 卸载）或 `Qwen3.8-27B`（IQ4_XS） | `llama-server`（Win/Linux） | `np=1–2`, `ctx=8192` |
| **24 GB**（如 RTX 4090 / L4） | `Qwen4-35B-A3B`（UD-IQ4_XS）或 `qwen3.8:27b`（Q4_K_M） | `llama-server` / `Ollama` | `np=2–3`, `ctx=16384` |
| **48 GB**（如 A6000 / L40S） | `Qwen4-35B-A3B`（Q4_K_M / FP8）或 `Qwen3.8-27B`（FP8） | `vLLM` / `SGLang` / `llama-server` | `np=4–8`, `ctx=32768` |
| **CPU / 无 GPU** | 内置 `HeuristicBackend` 或云端 OpenAI 兼容 API | 内置 / 云端 | — |

连接本地 `llama-server` 或 Ollama 端点的示例命令：

```bash
archproto run ./examples/riverside_demo/district.yaml \
  --mode force_llm \
  --llm-url http://127.0.0.1:11434/v1 \
  --model qwen3.8:27b \
  --workers 4
```

## 文档

- [输入规范（`docs/INPUT_SPEC.md`）](docs/INPUT_SPEC.md) — GIS 属性字段规范、`district.yaml` 路由与显式属性规则，以及 `manifest.json` 协议。

## 工程免责声明

内置的中国建筑规范检查（参考 GB 50016、GB 55037、GB 55015、GB 50352、GB 55019、JGJ 100）仅为**用于概念性城市体量、程序化可视化与研究原型的简化几何近似**。生成的 3D 模型与合规报告**不得**直接用于施工图设计、法定审查、结构工程或消防安全认证。

## 许可证

采用 [Apache License 2.0](LICENSE) 许可。所有默认 PBR 贴图均为程序化合成；若自行将外部扫描 PBR 材质包放入 `materials/`，请确保其为 CC0 或具备适当授权。
