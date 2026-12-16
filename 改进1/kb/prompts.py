from __future__ import annotations

import hashlib

from .config import PROMPTS_DIR, SCHEMA_VERSION

PROMPT_FILES = {
    "document_profile": "document_profile.txt",
    "section_extract": "section_extract.txt",
}


def load_prompt(name: str) -> str:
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
    h = hashlib.sha256()
    h.update(SCHEMA_VERSION.encode("utf-8"))
    h.update(model.encode("utf-8"))
    for name in sorted(PROMPT_FILES):
        h.update(load_prompt(name).encode("utf-8"))
    return h.hexdigest()[:12]
