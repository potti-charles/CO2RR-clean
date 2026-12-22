"""Prompt loading/rendering. Prompts live as editable UTF-8 text in prompts/."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .config import PROMPTS_DIR

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Z0-9_]+)\s*\}\}")
_PROMPT_NAMES = (
    "guidance_summary",
    "section_brief",
    "guidance_review",
    "section_brief_review",
    "part_notes",
    "guidance_merge",
    "query_keywords",
    "route_sections",
    "route_review",
    "answer_followup",
    "answer_review",
)


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"找不到提示词：{path}")
    return path.read_text(encoding="utf-8")


def render(name: str, **values: object) -> str:
    template = load_prompt(name)

    def replace(match: re.Match) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"提示词 {name} 缺少占位符值：{key}")
        return str(values[key])

    return _PLACEHOLDER_RE.sub(replace, template)


def prompt_version() -> str:
    digest = hashlib.sha256()
    for name in _PROMPT_NAMES:
        path = PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def summary_review_prompt_version() -> str:
    """Version of the independent guidance/node-gist reviewer prompts only."""

    digest = hashlib.sha256()
    for name in ("guidance_review", "section_brief_review"):
        path = PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]
