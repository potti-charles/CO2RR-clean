"""One multimodal chat-completions call per paper."""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import http.client
import threading
from datetime import datetime, timezone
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


def _rate_limit_wait_seconds(body: str, attempt: int = 0) -> float:
    wait = float(2 ** attempt)
    m = re.search(
        r"Limit\s+resets\s+at\s*[:：]\s*"
        r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s*(?:UTC|Z)?",
        body or "",
        flags=re.IGNORECASE,
    )
    if m:
        raw = m.group(1).replace("T", " ")
        try:
            fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in raw else "%Y-%m-%d %H:%M:%S"
            reset = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            wait = max(wait, (reset - datetime.now(timezone.utc)).total_seconds() + 1.0)
        except ValueError:
            pass
    return wait


def _write_429_event(exc: HTTPError, *, attempt: int, wait: float, body: str, model: str, limit: int) -> None:
    """Append a structured 429 event when CO2RR_429_JSONL is configured."""
    path = os.environ.get("CO2RR_429_JSONL", "").strip()
    if not path:
        return
    now = datetime.now(timezone.utc)
    try:
        headers = {str(k): str(v) for k, v in (exc.headers.items() if exc.headers else [])}
    except Exception:
        headers = {}
    event = {
        "at_utc": now.isoformat(timespec="milliseconds"),
        "at_local": now.astimezone().isoformat(timespec="milliseconds"),
        "epoch": round(time.time(), 3),
        "http_status": 429,
        "attempt": attempt + 1,
        "wait_seconds_computed": round(wait, 3),
        "model": model,
        "max_tokens": limit,
        "body": body[:2000],
        "headers": headers,
        "thread": threading.get_ident(),
        "pid": os.getpid(),
    }
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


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
    data: dict[str, Any] = {}
    for attempt in range(10):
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
            break
        except HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:1200]
            except Exception:
                pass
            if exc.code == 429:
                wait = _rate_limit_wait_seconds(body, attempt)
                _write_429_event(
                    exc, attempt=attempt, wait=wait, body=body,
                    model=str(getattr(settings, "model", "")),
                    limit=int(getattr(settings, "max_tokens", 0) or 0),
                )
                max_wait = float(os.environ.get("CO2RR_MAX_429_WAIT", "7200"))
                if wait > max_wait:
                    raise APIError(
                        f"HTTP 429 需要等待 {wait:.1f}s，超过 CO2RR_MAX_429_WAIT={max_wait:g}s：{body[:500]}"
                    ) from exc
                print(
                    f"[转换 API 429] {wait:.1f}s 后重试（第 {attempt + 1} 次尝试；按 Limit resets at）",
                    flush=True,
                )
                time.sleep(wait)
                continue
            if exc.code in {500, 502, 503, 504} and attempt < 8:
                wait = 2 ** attempt
                try:
                    header = exc.headers.get("Retry-After") if exc.headers else None
                    if header:
                        wait = max(wait, min(float(header), 120.0))
                except (TypeError, ValueError):
                    pass
                print(
                    f"[转换 API 重试] HTTP {exc.code}，{wait:g}s 后重试（第 {attempt + 1} 次）",
                    flush=True,
                )
                time.sleep(wait)
                continue
            raise APIError(f"HTTP {exc.code}: {body}") from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError, http.client.HTTPException) as exc:
            if attempt < 8:
                wait = 2 ** attempt
                print(
                    f"[转换 API 重试] {type(exc).__name__}: {exc}，{wait:g}s 后重试（第 {attempt + 1}/5 次）",
                    flush=True,
                )
                time.sleep(wait)
                continue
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
