"""Simple Chinese-aware lexical baseline over evidence-bound review units.

This is deliberately only a baseline:
- one flat candidate pool over accepted units;
- Chinese runs are tokenised into overlapping character bigrams, so a natural
  question is not required to appear verbatim as one substring;
- field-weighted TF-IDF-like scoring (no external package, no citation graph);
- optional aspect filter, but no hard-wired aspect routing yet.

Whether the final system should have one or several retrieval entrances is an
open empirical question. This module gives tests one working reference point.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from typing import Any, Iterable

from . import store
from .taxonomy import ASPECTS


STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has
    have having he her here hers him his how i if in into is it its may might more
    most much must my no nor not of on one only or other our out over own same she
    should so some such than that the their them then there these they this those
    through to too under until up very was we were what when where which who whom
    why will with would you your
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-+._][a-z0-9]+)*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """English words + CJK character bigrams (single CJK chars preserved)."""

    value = str(text or "")
    tokens: list[str] = []
    for match in _WORD_RE.finditer(value.casefold()):
        word = match.group(0)
        if (len(word) < 2 and not word.isdigit()) or word in STOPWORDS:
            continue
        tokens.append(word)
    for run in _CJK_RE.findall(value):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _unit_haystack(unit: dict[str, Any]) -> str:
    parts: list[str] = [
        str(unit.get("review_title") or ""),
        str(unit.get("statement") or ""),
        str(unit.get("statement") or ""),  # statement is the main field; weight x2
        str(unit.get("conditions") or ""),
        str(unit.get("time") or unit.get("time_text") or ""),
    ]
    for aspect in unit.get("aspects") or []:
        parts.append(str(ASPECTS.get(aspect, aspect)))
    for item in unit.get("evidence") or []:
        if isinstance(item, dict):
            parts.append(str(item.get("quote") or ""))
    return " ".join(part for part in parts if part)


def rank_units(
    units: list[dict[str, Any]], query: str, *, top: int = 5
) -> list[dict[str, Any]]:
    """Rank already-filtered units by query-token IDF coverage + term frequency."""

    if top < 1:
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    query_unique = list(dict.fromkeys(query_tokens))
    docs: list[tuple[dict[str, Any], Counter[str]]] = [
        (unit, Counter(tokenize(_unit_haystack(unit)))) for unit in units
    ]
    count = len(docs)
    if count == 0:
        return []
    document_frequency: Counter[str] = Counter()
    for _unit, tokens in docs:
        document_frequency.update(set(tokens))
    idf = {
        term: math.log((count + 1) / (document_frequency.get(term, 0) + 1)) + 1.0
        for term in query_unique
    }
    scored: list[dict[str, Any]] = []
    for unit, tokens in docs:
        matched = [term for term in query_unique if tokens.get(term, 0) > 0]
        if not matched:
            continue
        score = 0.0
        for term in matched:
            # coverage is primary; log-tf just breaks ties between units.
            score += idf[term] * (1.0 + math.log1p(tokens[term]))
        coverage = len(matched) / len(query_unique)
        result = dict(unit)
        result["score"] = round(score, 4)
        result["coverage"] = round(coverage, 4)
        result["matched_terms"] = matched
        scored.append(result)
    scored.sort(
        key=lambda item: (
            -float(item["coverage"]),
            -float(item["score"]),
            str(item.get("review_id") or ""),
            int(item.get("order_index") or 0),
        )
    )
    return scored[:top]


def search_units(
    connection: sqlite3.Connection,
    query: str,
    *,
    top: int = 5,
    aspects: Iterable[str] | None = None,
    review_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return accepted units ranked by the baseline lexical score.

    ``aspects`` is an optional AND filter on AI-assigned aspects. It is a
    facility for later comparison, not a claim that nine separate search
    entrances should exist.
    """

    requested_aspects = [str(x) for x in (aspects or []) if str(x)]
    unknown = [item for item in requested_aspects if item not in ASPECTS]
    if unknown:
        raise ValueError(f"未知观察面：{unknown}；可选 {list(ASPECTS)}")
    units = store.load_units(connection, statuses=("accepted",), review_ids=review_ids)
    if requested_aspects:
        units = [
            unit
            for unit in units
            if all(aspect in (unit.get("aspects") or []) for aspect in requested_aspects)
        ]
    return rank_units(units, query, top=top)


def aspect_view(
    connection: sqlite3.Connection,
    aspect: str,
    *,
    review_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return accepted units carrying an AI-assigned aspect (a view, not an entry)."""

    if aspect not in ASPECTS:
        raise ValueError(f"未知观察面：{aspect!r}")
    units = store.load_units(
        connection, statuses=("accepted",), review_ids=[review_id] if review_id else None
    )
    return [unit for unit in units if aspect in (unit.get("aspects") or [])][: max(0, limit)]


__all__ = ["tokenize", "rank_units", "search_units", "aspect_view"]
