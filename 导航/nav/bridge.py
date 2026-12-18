"""Thin bridge to the existing 改进1/kb modules without modifying them.

The upstream package is imported lazily so that importing ``nav`` itself has
no networking or API-key requirements. ``改进1/kb`` is deliberately used as a
source-code dependency rather than copied: its Markdown parser (chapter tree +
atomic blocks), DeepSeek client, and .env settings stay the single upstream
source of truth.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .config import IMPROVEMENT1_DIR


class BridgeError(RuntimeError):
    pass


def _ensure_improvement1() -> None:
    required = IMPROVEMENT1_DIR / "kb" / "markdown_parser.py"
    if not required.is_file():
        raise BridgeError(
            f"找不到上游 改进1/kb：{required}。请确认 导航/ 与 改进1/ 同在 CO2RR-clean 下。"
        )
    value = str(IMPROVEMENT1_DIR)
    if value not in sys.path:
        sys.path.insert(0, value)


def parse_markdown(markdown: str, fallback_title: str = "") -> Any:
    """复用 改进1/kb/markdown_parser.parse_markdown 的章节树与原子 block。"""
    _ensure_improvement1()
    from kb.markdown_parser import parse_markdown as _parse

    return _parse(markdown, fallback_title)


def load_nav_settings(
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> Any:
    """复用 改进1 的 .env 查找与默认模型规则（默认 deepseek-flash）。"""
    _ensure_improvement1()
    from kb.config import load_settings

    return load_settings(
        model=model,
        base_url=base_url,
        timeout=timeout,
        max_tokens=max_tokens,
    )


def make_deepseek_client(settings: Any) -> Any:
    """复用 改进1 的 OpenAI-compatible DeepSeek 客户端。"""
    _ensure_improvement1()
    from kb.llm import DeepSeekClient

    return DeepSeekClient(settings)


def parse_json_object(text: str) -> dict[str, Any]:
    _ensure_improvement1()
    from kb.llm import parse_json_object as _parse

    return _parse(text)
