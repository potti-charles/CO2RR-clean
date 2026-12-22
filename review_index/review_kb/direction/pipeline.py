"""Build the direction-oriented review knowledge layer for one ParsedReview."""

from __future__ import annotations

import sqlite3
from typing import Any

from ..markdown import ParsedReview
from . import store
from .extract import extract_review
from .frame import build_frame


def build_direction_review(
    connection: sqlite3.Connection,
    parsed: ParsedReview,
    client: Any,
    *,
    model: str,
    prompt_version: str,
    max_rounds: int = 2,
    section_ids: list[str] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Frame + AI propose + independent AI review + persist accepted/uncertain."""

    frame = build_frame(parsed)
    extraction = extract_review(
        frame,
        client,
        max_rounds=max_rounds,
        section_ids=section_ids,
        verbose=verbose,
    )
    saved = store.save_review_layer(
        connection,
        frame,
        extraction,
        model=model,
        prompt_version=prompt_version,
    )
    store.set_meta(connection, "direction_model", model)
    store.set_meta(connection, "direction_prompt_version", prompt_version)
    return {
        "review_id": frame["review_id"],
        "title": frame["title"],
        "sections": len(frame["sections"]),
        "blocks": sum(len(section["blocks"]) for section in frame["sections"]),
        "accepted": saved["accepted"],
        "uncertain": saved["uncertain"],
        "issues": len(extraction["issues"]),
        "llm_calls": extraction["llm_calls"],
    }


__all__ = ["build_direction_review"]
