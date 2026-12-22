"""Prompt loading and versioning for the direction-oriented layer."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .. import config


PROMPTS_DIR = config.INDEX_DIR / "prompts" / "direction"
PROMPT_FILES = {
    "system": "system.txt",
    "propose": "unit_propose.txt",
    "review": "unit_review.txt",
    "revise": "unit_revise.txt",
}


def load_prompt(name: str) -> str:
    filename = PROMPT_FILES.get(name, name)
    path = PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少方向层提示词：{path}")
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **values: object) -> str:
    text = load_prompt(name)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def prompt_version(model: str) -> str:
    digest = hashlib.sha256()
    digest.update(config.PIPELINE_VERSION.encode("utf-8"))
    digest.update(config.SCHEMA_VERSION.encode("utf-8"))
    digest.update(b"direction-1")
    digest.update(model.encode("utf-8"))
    for name in sorted(PROMPT_FILES):
        digest.update(load_prompt(name).encode("utf-8"))
    parser_path = config.IMPROVEMENT1_DIR / "kb" / "markdown_parser.py"
    try:
        digest.update(parser_path.read_bytes())
    except OSError:
        digest.update(b"parser-unavailable")
    return digest.hexdigest()[:12]


__all__ = ["PROMPTS_DIR", "PROMPT_FILES", "load_prompt", "render_prompt", "prompt_version"]
