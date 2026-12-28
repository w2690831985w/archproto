from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

VramTier = Literal["cpu", "16g", "24g", "48g"]


@dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str
    vram_gb: float
    tier: VramTier
    os_name: str
    recommended_model: str
    fallback_model: str
    recommended_backend: str
    max_concurrency: int
    context_length: int
    disable_thinking: bool = True


def _query_nvidia_smi() -> tuple[str, float]:
    """跨 Windows / Linux 探测 NVIDIA GPU 名称与显存总量 (GB)。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
        if not out:
            return ("None", 0.0)
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else 0.0
        return (name, vram_gb)
    except Exception:
        return ("None", 0.0)


def detect_vram_profile(vram_tier_override: Optional[VramTier] = None) -> HardwareProfile:
    """
    自动探测本机显存并匹配 Qwen3.8 ~ Qwen4 最佳量化与并发档位（默认关闭 Thinking 模式）。
    """
    os_name = platform.system()
    gpu_name, vram_gb = _query_nvidia_smi()

    if vram_tier_override in ("cpu", "16g", "24g", "48g"):
        tier: VramTier = vram_tier_override
    elif vram_gb >= 40.0:
        tier = "48g"
    elif vram_gb >= 20.0:
        tier = "24g"
    elif vram_gb >= 12.0:
        tier = "16g"
    else:
        tier = "cpu"

    if tier == "48g":
        return HardwareProfile(
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            tier="48g",
            os_name=os_name,
            recommended_model="qwen4:35b-a3b",
            fallback_model="qwen3.8:27b",
            recommended_backend="vLLM / SGLang" if os_name == "Linux" else "llama-server / Ollama",
            max_concurrency=4,
            context_length=32768,
            disable_thinking=True,
        )
    if tier == "24g":
        return HardwareProfile(
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            tier="24g",
            os_name=os_name,
            recommended_model="qwen4:35b-a3b",
            fallback_model="qwen3.8:27b",
            recommended_backend="llama-server / Ollama",
            max_concurrency=2,
            context_length=16384,
            disable_thinking=True,
        )
    if tier == "16g":
        return HardwareProfile(
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            tier="16g",
            os_name=os_name,
            recommended_model="qwen4:35b-a3b-q3",
            fallback_model="qwen3.8:27b-iq4",
            recommended_backend="llama-server (Engram offload to RAM/SSD)",
            max_concurrency=1,
            context_length=8192,
            disable_thinking=True,
        )
    return HardwareProfile(
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        tier="cpu",
        os_name=os_name,
        recommended_model="heuristic-cpu",
        fallback_model="cloud-openai-compat",
        recommended_backend="HeuristicBackend / Cloud API",
        max_concurrency=1,
        context_length=8192,
        disable_thinking=True,
    )


@dataclass
class ArchProtoConfig:
    """全局运行配置（彻底剥离 Colab 路径硬编码，支持环境变量与 CLI 覆写）。"""

    work_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("ARCHPROTO_HOME", Path.cwd() / ".archproto_work"))
    )
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get("ARCHPROTO_LLM_URL", "http://127.0.0.1:11434/v1")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.environ.get("ARCHPROTO_LLM_API_KEY", "sk-local-no-key")
    )
    llm_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("ARCHPROTO_LLM_MODEL") or None
    )
    vram_tier: Optional[VramTier] = None
    max_workers_cpu: int = field(default_factory=lambda: max(1, min(8, (os.cpu_count() or 2) - 1)))
    dedup_textures: bool = True

    @property
    def assets_dir(self) -> Path:
        return self.work_dir / "assets"

    @property
    def materials_dir(self) -> Path:
        return self.work_dir / "materials"

    @property
    def staging_dir(self) -> Path:
        return self.work_dir / "staging"

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "cache"

    @property
    def outputs_dir(self) -> Path:
        return self.work_dir / "outputs"

    def ensure_dirs(self) -> None:
        for d in (
            self.work_dir,
            self.assets_dir,
            self.materials_dir,
            self.staging_dir,
            self.cache_dir,
            self.outputs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_hardware(self) -> HardwareProfile:
        return detect_vram_profile(self.vram_tier)

    def resolve_model_name(self) -> str:
        if self.llm_model:
            return self.llm_model
        return self.resolve_hardware().recommended_model