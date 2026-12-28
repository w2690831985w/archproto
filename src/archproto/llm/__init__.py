from __future__ import annotations

from typing import Literal

from archproto.config import ArchProtoConfig
from archproto.llm.base import LLMBackend
from archproto.llm.heuristic import HeuristicBackend
from archproto.llm.openai_compat import OpenAICompatBackend


def create_llm_backend(
    config: ArchProtoConfig,
    mode: Literal["auto", "force_llm", "cpu_only"] = "auto",
) -> LLMBackend:
    """根据运行模式与显存档位自动创建 LLM 后端。"""
    if mode == "cpu_only":
        return HeuristicBackend()

    hw = config.resolve_hardware()
    backend = OpenAICompatBackend(
        base_url=config.llm_base_url,
        model=config.resolve_model_name(),
        api_key=config.llm_api_key,
        max_concurrency=hw.max_concurrency,
        disable_thinking=hw.disable_thinking,
    )
    if backend.is_available():
        return backend
    if mode == "force_llm":
        raise RuntimeError(f"无法连接 OpenAI 兼容推理服务: {config.llm_base_url}")
    return HeuristicBackend()


__all__ = ["LLMBackend", "OpenAICompatBackend", "HeuristicBackend", "create_llm_backend"]