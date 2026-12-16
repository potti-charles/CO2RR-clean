"""One multimodal chat-completions call per paper."""

from __future__ import annotations

import json
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import Settings


class APIError(RuntimeError):
    pass


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def convert_paper(
    settings: Settings,
    system_prompt: str,
    content: list[dict[str, Any]],
) -> tuple[str, str | None, dict[str, Any]]:
    """Send the whole paper in one request and return the Markdown answer."""
    payload = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": settings.max_tokens,
    }
    request = Request(
        _endpoint(settings.base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        context = ssl.create_default_context()
        with urlopen(request, timeout=settings.timeout, context=context) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:1200]
        except Exception:
            pass
        raise APIError(f"HTTP {exc.code}: {body}") from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise APIError(str(exc)) from exc

    try:
        choice = data["choices"][0]
        markdown = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
        usage = data.get("usage", {}) or {}
    except (KeyError, IndexError, TypeError) as exc:
        raise APIError(f"API 响应格式不符合预期：{str(data)[:1200]}") from exc
    if not isinstance(markdown, str) or not markdown.strip():
        raise APIError("模型返回了空内容。")
    return markdown.strip(), finish_reason, usage
