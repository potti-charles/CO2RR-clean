"""Deterministic checks for guidance / node-gist review records.

The model proposes a summary or a node gist, then a second independent model
call reviews it against the original blocks.  This module does not judge
semantics itself: it only checks that the recorded review is present, is for
the current candidate and prompt version, was accepted, and covers every
required field.  Missing / malformed / stale records are never treated as
verified.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import prompts

SUMMARY_REVIEW_SCHEMA_VERSION = "nav-summary-review-1"
GUIDANCE_REVIEW_FIELDS = ("problem", "approach", "key_results", "discussion", "outlook", "boundary", "keywords")
BRIEF_REVIEW_FIELDS = ("gist", "keywords")
VERDICTS = frozenset({"accept", "revise", "reject", "uncertain"})


def canonical_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def guidance_sha(guidance: dict[str, Any]) -> str:
    return canonical_sha(guidance or {})


def annotation_sha(annotation: dict[str, Any]) -> str:
    return canonical_sha(
        {
            "gist": str((annotation or {}).get("gist") or ""),
            "keywords": list((annotation or {}).get("keywords") or []),
        }
    )


def _review_problems(
    review: Any,
    *,
    candidate_sha: str,
    required_fields: tuple[str, ...],
    meta: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    label = "guidance_review" if tuple(required_fields) == GUIDANCE_REVIEW_FIELDS else "node_review"
    if not isinstance(review, dict):
        return [f"{label}:missing"]
    if review.get("schema_version") != SUMMARY_REVIEW_SCHEMA_VERSION:
        reasons.append(f"{label}:schema_mismatch")
    if str(review.get("verdict") or "").strip().lower() != "accept":
        reasons.append(f"{label}:not_accepted:{review.get('verdict') or 'missing'}")
    if str(review.get("candidate_sha256") or "") != candidate_sha:
        reasons.append(f"{label}:candidate_hash_mismatch")
    if str(review.get("review_prompt_version") or "") != prompts.summary_review_prompt_version():
        reasons.append(f"{label}:review_prompt_version_stale")
    # New documents store the reviewer model separately (a genuinely distinct
    # reviewer is allowed).  Old documents without meta.reviewer_model keep
    # the historical same-model expectation.
    expected_reviewer = str(meta.get("reviewer_model") or meta.get("model") or "")
    if str(review.get("reviewer_model") or "") != expected_reviewer:
        reasons.append(f"{label}:reviewer_model_mismatch")
    if review.get("generator_model") is not None and str(review.get("generator_model")) != str(meta.get("model") or ""):
        reasons.append(f"{label}:generator_model_mismatch")
    fields = review.get("field_reviews")
    by_field: dict[str, dict[str, Any]] = {}
    if isinstance(fields, list):
        for item in fields:
            if isinstance(item, dict):
                by_field[str(item.get("field") or "")] = item
    for field in required_fields:
        item = by_field.get(field)
        if item is None:
            reasons.append(f"{label}:missing_field_review:{field}")
        elif str(item.get("verdict") or "").strip().lower() != "accept":
            reasons.append(f"{label}:field_not_accepted:{field}")
    return reasons


def document_verification(doc: dict[str, Any], *, model_name: str | None = None) -> dict[str, Any]:
    """Return ``{"status": "verified"|"unverified", "problems": [...]}``.

    ``doc`` may be the navigation overlay or a composed document.  When a tree
    is present, every node that owns direct source blocks must also have a
    node annotation and an accepted review.
    """

    meta = doc.get("meta") or {}
    problems: list[str] = []
    if str(meta.get("prompt_version") or "") != prompts.prompt_version():
        problems.append("guidance_prompt_version_stale")
    if model_name is not None and str(meta.get("model") or "") != str(model_name):
        problems.append("model_mismatch")
    problems.extend(
        _review_problems(
            doc.get("guidance_review"),
            candidate_sha=guidance_sha(doc.get("guidance") or {}),
            required_fields=GUIDANCE_REVIEW_FIELDS,
            meta=meta,
        )
    )
    annotations = doc.get("node_annotations")
    if not isinstance(annotations, dict) or not annotations:
        problems.append("node_annotations:missing")
        annotations = {}
    reviews = doc.get("node_reviews")
    if not isinstance(reviews, dict):
        problems.append("node_reviews:missing")
        reviews = {}
    missing_reviews = sorted(set(annotations) - set(reviews))
    extra_reviews = sorted(set(reviews) - set(annotations))
    if missing_reviews or extra_reviews:
        problems.append(
            "node_reviews:coverage_mismatch:"
            f"missing={len(missing_reviews)},extra={len(extra_reviews)}"
        )
    for node_id, annotation in annotations.items():
        if not isinstance(annotation, dict):
            problems.append("node_annotations:invalid")
            continue
        node_problems = _review_problems(
            reviews.get(node_id),
            candidate_sha=annotation_sha(annotation),
            required_fields=BRIEF_REVIEW_FIELDS,
            meta=meta,
        )
        if node_problems:
            problems.append(f"node={node_id}:" + ",".join(node_problems))
    tree = doc.get("tree")
    if isinstance(tree, dict):
        expected = {
            str(node.get("node_id") or "")
            for node in (tree.get("nodes") or [])
            if isinstance(node, dict) and node.get("block_ids")
        }
        if expected != set(annotations):
            problems.append(
                "node_annotations:tree_coverage_mismatch:"
                f"missing={len(expected - set(annotations))},extra={len(set(annotations) - expected)}"
            )
    return {
        "status": "verified" if not problems else "unverified",
        "problems": problems,
        "guidance_verdict": str((doc.get("guidance_review") or {}).get("verdict") or "missing"),
        "node_review_count": len(reviews),
    }


def is_verified(doc: dict[str, Any], *, model_name: str | None = None) -> bool:
    return document_verification(doc, model_name=model_name)["status"] == "verified"
