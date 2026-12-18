"""提示词加载、渲染和版本哈希。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .constants import SCHEMA_VERSION, SPEC_VERSION

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"

PROMPT_FILES = {
    "system": "system.txt",
    "document_profile": "document_profile.txt",
    "experimental_extract": "experimental_extract.txt",
    "computational_extract": "computational_extract.txt",
    "review_extract": "review_extract.txt",
}


def load_prompt(name: str) -> str:
    if name not in PROMPT_FILES:
        raise KeyError(f"未知提示词：{name}")
    path = PROMPTS_DIR / PROMPT_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"缺少提示词文件：{path}")
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **values: object) -> str:
    text = load_prompt(name)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def prompt_version(model: str) -> str:
    digest = hashlib.sha256()
    digest.update(SCHEMA_VERSION.encode("utf-8"))
    digest.update(SPEC_VERSION.encode("utf-8"))
    digest.update(model.encode("utf-8"))
    for name in sorted(PROMPT_FILES):
        digest.update(load_prompt(name).encode("utf-8"))
    return digest.hexdigest()[:12]
