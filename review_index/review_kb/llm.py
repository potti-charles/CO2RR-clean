"""DeepSeek 客户端配置；默认模型 deepseek-flash。"""

from __future__ import annotations

import os
from pathlib import Path

from . import config
from .compat import DeepSeekClient, LLMError, Settings
from co2rr_db.llm import load_settings


def _read_env_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def build_client(
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> tuple[DeepSeekClient, Settings]:
    """读取 review_index/.env、database/.env 和项目根 .env，然后创建客户端。"""

    _read_env_file(config.INDEX_DIR / ".env")
    try:
        settings = load_settings(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
        )
    except RuntimeError as exc:
        raise LLMError(str(exc)) from exc
    return DeepSeekClient(settings), settings


__all__ = ["build_client", "LLMError", "Settings"]
