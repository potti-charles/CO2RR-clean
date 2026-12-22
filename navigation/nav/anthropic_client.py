"""Minimal Anthropic Messages API client for Claude models behind Paratera.

The Paratera Claude models reject the OpenAI ``/chat/completions`` route:
they accept only ``POST /v1/messages`` (Anthropic Messages API).  This
client keeps the same ``chat(prompt, *, max_tokens, json_mode)`` shape as
the DeepSeek client so ``call_json`` and ``CachedChatClient`` can treat it
identically.  (2026-12-19: ``Claude-Sonnet-5.5`` was verified end-to-end
through the translation gateway; the AWS-Claude-Sonnet-5.5 model group
returned HTTP 503 "no available channel" at that time.)

This class is an implementation detail of the language gateway: application
code should not call it directly -- Claude requests go through DeepSeek
translation first (see ``nav/language_gateway.py``).
"""

from __future__ import annotations

import json
import ssl
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _errors() -> tuple[type[Exception], type[Exception]]:
    from .bridge import _ensure_improvement1

    _ensure_improvement1()
    from kb.llm import LLMError, LLMTruncatedError

    return LLMError, LLMTruncatedError


class AnthropicMessagesClient:
    """``POST {base_url}/messages`` with x-api-key + anthropic-version."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        LLMError, LLMTruncatedError = _errors()
        base = str(self.settings.base_url or "").rstrip("/")
        url = base + "/messages" if base.endswith("/v1") else base + "/v1/messages"
        limit = int(max_tokens or self.settings.max_tokens or 4096)
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": limit,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Anthropic Messages has no response_format; callers already require JSON
        # in the prompt.  ``json_mode`` is accepted only for signature parity.
        last_error: Exception | None = None
        for attempt in range(5):
            request = Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "x-api-key": str(self.settings.api_key),
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                method="POST",
            )
            try:
                context = ssl.create_default_context()
                with urlopen(request, timeout=self.settings.timeout, context=context) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:2000]
                except Exception:
                    pass
                if exc.code in {429, 500, 502, 503, 504} and attempt < 4:
                    last_error = LLMError(f"HTTP {exc.code}: {body}")
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"HTTP {exc.code}: {body}") from exc
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"Anthropic API 调用失败：{exc}") from exc

            try:
                blocks = data.get("content") or []
                text_parts = [
                    str(block.get("text") or "")
                    for block in blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                content = "\n".join(part for part in text_parts if part).strip()
            except (AttributeError, TypeError) as exc:
                raise LLMError(f"Anthropic 响应格式异常：{str(data)[:1200]}") from exc
            if data.get("stop_reason") == "max_tokens":
                raise LLMTruncatedError("Claude 输出被截断（stop_reason=max_tokens）。")
            if not content:
                raise LLMError(f"Anthropic 返回空内容：{str(data)[:500]}")
            return content
        raise LLMError(f"Anthropic 重试失败：{last_error}")
