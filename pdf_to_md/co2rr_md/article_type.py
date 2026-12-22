"""Simple AI article-type confirmation: research article vs review.

After the main Markdown exists, the conversion pipeline asks the model once
(title + abstract only) whether the paper is a research article, a review, or
uncertain.  The result is written to ``article_type.json`` next to the run
manifest.  ``batch_ingest.py`` only admits ``research`` into the navigation
library.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .llm import convert_paper

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "article_type.txt"
ARTICLE_TYPES = ("research", "review", "uncertain")
MAX_INPUT_CHARS = 8000
MAX_TOKENS = 2048
SYSTEM_PROMPT = "你是严谨的 CO2RR 文献类型判定员。只输出一个 JSON 对象，不要 Markdown 代码块或额外文字。"
_SYNONYMS = {
    "article": "research",
    "research_article": "research",
    "research article": "research",
    "review_article": "review",
    "review article": "review",
    "mini-review": "review",
    "minireview": "review",
    "perspective": "review",
    "overview": "review",
    "other": "uncertain",
}
_INVALID_JSON_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')


def _loads_model_json(text: str) -> Any:
    """Parse model JSON, tolerating invalid backslash escapes such as ``\\*``.

    The model occasionally copies Markdown-escaped chemistry (``\\*COOH``)
    into a JSON string without doubling the backslash.  That is invalid JSON
    even though the intended text is unambiguous.  Re-escape only backslashes
    that do not begin a valid JSON escape; everything else stays untouched.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_INVALID_JSON_ESCAPE.sub(lambda _match: "\\\\", text))


def prompt_version() -> str:
    return hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()[:16]


def classification_excerpt(markdown: str, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Title + Abstract when present (cheap, one call); else the opening text."""
    text = str(markdown or "").strip()
    if not text:
        return ""
    match = re.search(r"(?m)^##\s+(?:Abstract|摘要)\s*$", text)
    if match:
        rest = text[match.end():]
        nxt = re.search(r"(?m)^##\s+", rest)
        abstract = rest[: nxt.start()] if nxt else rest
        title = text[: match.start()].strip()
        text = (title + "\n\n## Abstract\n" + abstract.strip()).strip()
    return text[:max_chars].strip()


def parse_article_type(raw: str) -> dict[str, Any]:
    """Parse the model's JSON answer; raise ValueError on anything unusable."""
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = _loads_model_json(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"article_type 输出不是 JSON：{text[:200]!r}")
        try:
            obj = _loads_model_json(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"article_type 输出 JSON 无法解析：{text[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise ValueError("article_type 输出不是 JSON 对象")
    label = str(obj.get("article_type") or "").strip().lower()
    label = _SYNONYMS.get(label, label)
    if label not in ARTICLE_TYPES:
        raise ValueError(f"article_type 非法：{label!r}")
    confidence = str(obj.get("confidence") or "low").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    reason = " ".join(str(obj.get("reason") or "").split())[:500]
    return {"article_type": label, "confidence": confidence, "reason": reason}


def classify_article_type(markdown: str, settings: Settings) -> dict[str, Any]:
    """One small text-only call; returns the classification dict with metadata."""
    excerpt = classification_excerpt(markdown)
    if not excerpt:
        raise ValueError("article_type 判定没有可用文本")
    prompt = PROMPT_PATH.read_text(encoding="utf-8").replace("{{PAPER_TEXT}}", excerpt)
    raw, finish_reason, usage = convert_paper(
        replace(settings, max_tokens=MAX_TOKENS),
        SYSTEM_PROMPT,
        [{"type": "text", "text": prompt}],
    )
    if finish_reason not in (None, "stop"):
        raise ValueError(f"article_type 判定输出未正常结束：finish_reason={finish_reason!r}")
    info = parse_article_type(raw)
    info.update(
        {
            "model": str(getattr(settings, "model", "") or ""),
            "prompt_version": prompt_version(),
            "usage": usage or {},
            "input_chars": len(excerpt),
            "classified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    return info
