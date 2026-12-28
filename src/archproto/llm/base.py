from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMBackend(ABC):
    """统一结构化规划推理后端抽象层。"""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """检查当前后端是否可用。"""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        """同步结构化生成（带 Pydantic 校验自愈）。"""

    async def agenerate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        """异步结构化生成（子类可重写以支持真正异步并发槽）。"""
        return self.generate_structured(
            system_prompt=system_prompt,
            user_payload=user_payload,
            schema_cls=schema_cls,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        )