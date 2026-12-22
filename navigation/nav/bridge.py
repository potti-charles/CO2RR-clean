"""Thin bridge to the existing chunk_tree/kb modules without modifying them.

The upstream package is imported lazily so that importing ``nav`` itself has
no networking or API-key requirements. ``chunk_tree/kb`` is deliberately used as a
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
            f"找不到上游 chunk_tree/kb：{required}。请确认 navigation/ 与 chunk_tree/ 同在 CO2RR-clean 下。"
        )
    value = str(IMPROVEMENT1_DIR)
    if value not in sys.path:
        sys.path.insert(0, value)


def parse_markdown(markdown: str, fallback_title: str = "") -> Any:
    """复用 chunk_tree/kb/markdown_parser.parse_markdown 的章节树与原子 block。"""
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
    """复用 chunk_tree 的 .env 查找与默认模型规则（默认 deepseek-flash）。"""
    _ensure_improvement1()
    from kb.config import load_settings

    return load_settings(
        model=model,
        base_url=base_url,
        timeout=timeout,
        max_tokens=max_tokens,
    )


def make_deepseek_client(settings: Any) -> Any:
    """复用 chunk_tree 的 OpenAI-compatible DeepSeek 客户端。"""
    _ensure_improvement1()
    from kb.llm import DeepSeekClient

    return DeepSeekClient(settings)


def parse_json_object(text: str) -> dict[str, Any]:
    _ensure_improvement1()
    from kb.llm import parse_json_object as _parse

    return _parse(text)


def build_tree(main_text: str, fallback_title: str = "") -> Any:
    """Build the canonical chapter tree owned by the chunking layer."""

    _ensure_improvement1()
    from kb.tree import build_tree as _build

    return _build(main_text, fallback_title)


def block_map(blocks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    _ensure_improvement1()
    from kb.tree import block_map as _block_map

    return _block_map(blocks)


def node_map(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    _ensure_improvement1()
    from kb.tree import node_map as _node_map

    return _node_map(nodes)


def tree_indent(node: dict[str, Any]) -> int:
    _ensure_improvement1()
    from kb.tree import tree_indent as _tree_indent

    return _tree_indent(node)


def validate_tree_artifact(artifact: dict[str, Any]) -> None:
    """Reject old-schema, stale-code or structurally broken canonical trees."""

    _ensure_improvement1()
    from kb.tree import validate_tree_artifact as _validate

    _validate(artifact)


def build_tree_artifact(
    doc_id: str, source_path: Any, *, traceability: Any = None, canonical: Any = None
) -> dict[str, Any]:
    _ensure_improvement1()
    from kb.tree import build_tree_artifact as _build

    return _build(doc_id, source_path, traceability=traceability, canonical=canonical)


def write_tree_artifact(
    tree_dir: Any,
    doc_id: str,
    source_path: Any,
    *,
    force: bool = False,
    traceability: Any = None,
    canonical: Any = None,
) -> tuple[dict[str, Any], Any, bool]:
    _ensure_improvement1()
    from kb.tree import write_tree_artifact as _write

    return _write(
        tree_dir, doc_id, source_path, force=force, traceability=traceability, canonical=canonical
    )
