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
