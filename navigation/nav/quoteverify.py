"""Deterministic quote matching for reviewer-provided evidence.

The transformer blocks are Markdown text, so a quote that is visually
verbatim may omit Markdown escape backslashes (``COOH\\*`` vs ``COOH*``).
That difference is typographic, not semantic.  Normalisation is limited to
whitespace/case plus Markdown escape backslashes before punctuation; it never
rewrites words, numbers, or punctuation.
"""

from __future__ import annotations

import re
from typing import Any


_MARKDOWN_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>~|])")


def normalize_for_quote_check(text: Any) -> str:
    value = _MARKDOWN_ESCAPE_RE.sub(r"\1", str(text or ""))
    return " ".join(value.split()).casefold()


def quote_in_text_normalized(quote: Any, text: Any) -> bool:
    q = normalize_for_quote_check(quote)
    return bool(q) and q in normalize_for_quote_check(text)


__all__ = ["normalize_for_quote_check", "quote_in_text_normalized"]
