from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

from archproto.llm.base import LLMBackend

T = TypeVar("T", bound=BaseModel)


def _strip_json_fences(raw_text: str) -> str:
    """清理部分兼容后端偶尔包裹的 ```json ... ``` 或 <think>...</think> 标签。"""
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.S)
    if m:
        return m.group(1).strip()
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        return txt[first : last + 1]
    return txt


class OpenAICompatBackend(LLMBackend):
    """
    OpenAI Structured Output 兼容推理后端：
    - 本地引擎: llama-server (llama.cpp) / Ollama (/v1) / LM Studio / vLLM / SGLang
    - 云端引擎: 阿里云百炼 (Qwen) / DeepSeek / OpenAI / OpenRouter
    自动固定静态前缀 messages[0] 以吃满 KV Prefix Cache，并默认关闭 Thinking 模式。
    """

    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen3.8:27b",
        api_key: str = "sk-local-no-key",
        timeout_sec: float = 180.0,
        max_concurrency: int = 2,
        disable_thinking: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_concurrency = max(1, int(max_concurrency))
        self.disable_thinking = disable_thinking
        self._sem: Optional[asyncio.Semaphore] = None

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(f"{self.base_url}/models", headers=self._headers())
                if r.status_code < 500:
                    return True
        except Exception:
            pass
        # 兼容部分本地根路径健康检查
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(root)
                return r.status_code < 500
        except Exception:
            return False

    def _build_body(
        self,
        messages: List[Dict[str, str]],
        schema_cls: Type[BaseModel],
        temperature: float,
        max_tokens: int,
        use_json_schema: bool = True,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "strict": True,
                    "schema": schema_cls.model_json_schema(),
                },
            }
        else:
            body["response_format"] = {"type": "json_object"}

        if self.disable_thinking:
            # 兼容 Ollama / vLLM / 百炼 / llama-server 关闭思考模式
            body["think"] = False
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        use_json_schema = True
        last_err: Optional[Exception] = None

        with httpx.Client(timeout=self.timeout_sec) as client:
            for attempt in range(retries + 1):
                body = self._build_body(
                    messages,
                    schema_cls,
                    temperature=temperature if attempt == 0 else 0.1,
                    max_tokens=max_tokens,
                    use_json_schema=use_json_schema,
                )
                try:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=self._headers(),
                        json=body,
                    )
                    if resp.status_code == 400 and use_json_schema:
                        # 服务端不支持 strict json_schema，自动降级为 json_object 重试
                        use_json_schema = False
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return schema_cls.model_validate_json(_strip_json_fences(content))
                except Exception as exc:
                    last_err = exc
                    messages.append(
                        {
                            "role": "user",
                            "content": f"上次输出 JSON 校验失败：{str(exc)[:220]}。请严格修正字段名、枚举ID和数值范围后重新输出完整 JSON。",
                        }
                    )
        raise RuntimeError(f"OpenAICompatBackend 结构化生成失败 ({schema_cls.__name__}): {last_err}")

    async def agenerate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_concurrency)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        use_json_schema = True
        last_err: Optional[Exception] = None

        async with self._sem:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                for attempt in range(retries + 1):
                    body = self._build_body(
                        messages,
                        schema_cls,
                        temperature=temperature if attempt == 0 else 0.1,
                        max_tokens=max_tokens,
                        use_json_schema=use_json_schema,
                    )
                    try:
                        resp = await client.post(
                            f"{self.base_url}/chat/completions",
                            headers=self._headers(),
                            json=body,
                        )
                        if resp.status_code == 400 and use_json_schema:
                            use_json_schema = False
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        content = data["choices"][0]["message"]["content"]
                        return schema_cls.model_validate_json(_strip_json_fences(content))
                    except Exception as exc:
                        last_err = exc
                        messages.append(
                            {
                                "role": "user",
                                "content": f"上次输出 JSON 校验失败：{str(exc)[:220]}。请严格修正字段后重新输出完整 JSON。",
                            }
                        )
        raise RuntimeError(f"OpenAICompatBackend 异步结构化生成失败 ({schema_cls.__name__}): {last_err}")