"""DeepSeek client helpers: file cache + JSON response parsing."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from .bridge import parse_json_object

DEFAULT_MAX_TOKENS = 16384
TRUNCATION_RETRY_MAX_TOKENS = 32768


class CachedChatClient:
    """Wrap any object with ``.chat(prompt, *, max_tokens, json_mode)``.

    Cache key covers model, prompt, max_tokens and json_mode, so editing a
    prompt (or changing model) invalidates only affected calls. Cache files live
    under the nav output directory, never in the source corpus.
    """

    def __init__(self, inner: Any, cache_dir: str | Path | None, *, model: str = "") -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.model = model or str(getattr(getattr(inner, "settings", None), "model", "") or "")

    def _key(self, prompt: str, max_tokens: int | None, json_mode: bool) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "json_mode": bool(json_mode),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        key = self._key(prompt, max_tokens, json_mode)
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / key[:2] / f"{key}.json"
            if cache_path.is_file():
                try:
                    data = json.loads(cache_path.read_text(encoding="utf-8"))
                    content = data.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                except (OSError, json.JSONDecodeError):
                    pass
        content = self.inner.chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
        if cache_path is not None and isinstance(content, str):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Unique per process/thread: parallel map/evidence workers may
            # miss the same prompt concurrently; a fixed ".json.tmp" name
            # could make one worker's os.replace fail.
            tmp = cache_path.with_name(
                f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(
                json.dumps(
                    {
                        "model": self.model,
                        "max_tokens": max_tokens,
                        "content": content,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp.replace(cache_path)
        return content

    def usage_summary(self) -> dict:
        inner = self.inner
        fn = getattr(inner, "usage_summary", None)
        return fn() if callable(fn) else {}


def call_json(client: Any, prompt: str, *, max_tokens: int | None = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    """DeepSeek JSON call with an adaptive larger-budget retry on finish_reason=length.

    deepseek-flash spends part of max_tokens on reasoning before emitting JSON.
    If an initial budget is exhausted we retry at 16,384 and then at 32,768
    (never beyond); the final LLMTruncatedError only survives after 32k still
    was not enough.  The old single 4k->8k retry was too tight for aggregate /
    answer steps with long context.
    """
    limit = int(max_tokens or DEFAULT_MAX_TOKENS)
    budgets: list[int] = [limit]
    if limit < DEFAULT_MAX_TOKENS:
        budgets.append(DEFAULT_MAX_TOKENS)
    if budgets[-1] < TRUNCATION_RETRY_MAX_TOKENS:
        budgets.append(TRUNCATION_RETRY_MAX_TOKENS)
    raw = ""
    for idx, budget in enumerate(budgets):
        try:
            raw = client.chat(prompt, max_tokens=budget, json_mode=True)
            break
        except Exception as exc:
            if type(exc).__name__ == "LLMTruncatedError" and idx + 1 < len(budgets):
                continue
            raise
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回了空内容")
    obj = parse_json_object(raw)
    if not isinstance(obj, dict):
        raise ValueError("模型输出不是 JSON 对象")
    return obj
