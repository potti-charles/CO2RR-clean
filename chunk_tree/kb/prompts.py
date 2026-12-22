from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import PROMPTS_DIR, SCHEMA_VERSION

PROMPT_FILES = {
    "document_profile": "document_profile.txt",
    "section_extract": "section_extract.txt",
    "section_review": "section_review.txt",
}

# These source files influence what an ingest produces.  Their hash is part of
# the cache fingerprint so that editing the parser/validator does not silently
# reuse documents produced by older code.
CODE_FILES = ("markdown_parser.py", "tree.py", "llm.py", "pipeline.py", "prompts.py")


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


def code_version() -> str:
    """Hash the extraction/validation code so cache keys react to code edits."""
    h = hashlib.sha256()
    kb_dir = Path(__file__).resolve().parent
    for name in CODE_FILES:
        h.update(name.encode("utf-8"))
        h.update((kb_dir / name).read_bytes())
    return h.hexdigest()[:12]


def pipeline_fingerprint(
    model: str,
    *,
    max_chars_per_call: int,
    max_tokens: int,
    review_rounds: int,
) -> dict[str, object]:
    """Return the full cache fingerprint for one ingest configuration.

    The old ``prompt_version`` only covered prompts + model.  Code changes and
    generation settings could therefore reuse stale documents.  This adds a
    code hash and every setting that changes the generated result.
    """
    prompt_v = prompt_version(model)
    code_v = code_version()
    settings = {
        "max_chars_per_call": int(max_chars_per_call),
        "max_tokens": int(max_tokens),
        "review_rounds": int(review_rounds),
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "prompt_version": prompt_v,
        "code_version": code_v,
        "generation_settings": settings,
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "pipeline_version": digest,
        "prompt_version": prompt_v,
        "code_version": code_v,
        "generation_settings": settings,
    }
