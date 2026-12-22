from __future__ import annotations

import hashlib
from pathlib import Path

from . import config


PROMPT_FILES = {
    "system": "system.txt",
    "section_card": "section_card.txt",
    "overview_card": "overview_card.txt",
}


def load_prompt(name: str) -> str:
    if name not in PROMPT_FILES:
        raise KeyError(f"未知提示词：{name}")
    path = config.PROMPTS_DIR / PROMPT_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"缺少提示词文件：{path}")
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **values: object) -> str:
    text = load_prompt(name)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def prompt_version(model: str) -> str:
    """Extraction fingerprint: code/prompts/model/parser all affect card blocks.

    旧版本只看 prompt 和模型。上游 parser 改了 block 边界后，同一份源
    Markdown 的 hash 不变，旧卡片的 block_id/quote 却已对不上；因此把
    实际使用的 chunk_tree parser 文件 hash 也纳入，用来让旧产物自动失效。
    """

    digest = hashlib.sha256()
    digest.update(config.PIPELINE_VERSION.encode("utf-8"))
    digest.update(config.SCHEMA_VERSION.encode("utf-8"))
    digest.update(model.encode("utf-8"))
    for name in sorted(PROMPT_FILES):
        digest.update(load_prompt(name).encode("utf-8"))
    parser_path = config.IMPROVEMENT1_DIR / "kb" / "markdown_parser.py"
    try:
        digest.update(parser_path.read_bytes())
    except OSError:
        digest.update(b"parser-unavailable")
    return digest.hexdigest()[:12]
