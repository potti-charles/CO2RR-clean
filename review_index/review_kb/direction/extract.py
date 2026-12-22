"""AI proposes evidence-bound units; a separate AI reviews and can force revision.

Only deterministic checks live here: block ids, verbatim quotes, schema choices.
Whether a claim is supported, over-generalised, belongs to an aspect, or is
important remains a semantic judgement for the LLM reviewer.
"""

from __future__ import annotations

import json
from typing import Any

from ..compat import quote_in_text
from . import prompts
from .frame import render_toc
from .taxonomy import ASPECTS, aspect_guide


REVIEW_DECISIONS = ("accept", "revise", "reject", "uncertain")


def _as_text(value: Any) -> str:
    return str(value or "").strip()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _render_blocks(section: dict[str, Any]) -> str:
    lines: list[str] = []
    for block in section.get("blocks") or []:
        lines.append(
            f"[{block.get('block_id', '')}] kind={block.get('kind', '')}\n"
            f"{block.get('text', '')}"
        )
    return "\n\n".join(lines)


def section_context(frame: dict[str, Any], section: dict[str, Any]) -> dict[str, str]:
    """Everything the author already gave us, plus the current section's text."""

    path = " > ".join(section.get("path") or [section.get("heading", "")])
    abstract = _as_text(frame.get("abstract")) or "（原文没有单独标注的摘要；不要凭标题补写）"
    return {
        "TITLE": _as_text(frame.get("title")),
        "ABSTRACT": abstract,
        "TOC": render_toc(frame),
        "SECTION_PATH": path,
        "BLOCKS": _render_blocks(section),
        "ASPECT_GUIDE": aspect_guide(),
    }


def validate_unit(
    raw: Any,
    block_texts: dict[str, str],
    *,
    review_id: str,
    section_id: str,
    stage: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate one proposed unit; semantic correctness belongs to the reviewer AI."""

    issues: list[dict[str, Any]] = []
    if not isinstance(raw, dict):
        return None, [{"stage": stage, "code": "UNIT_NOT_OBJECT", "message": "候选单元不是 JSON 对象"}]
    statement = _as_text(raw.get("statement"))
    if not statement:
        return None, [{"stage": stage, "code": "STATEMENT_EMPTY", "message": "候选单元缺少 statement"}]

    evidence: list[dict[str, str]] = []
    seen_quotes: set[tuple[str, str]] = set()
    for item in _as_list(raw.get("evidence")):
        if not isinstance(item, dict):
            issues.append(
                {"stage": stage, "code": "EVIDENCE_NOT_OBJECT", "message": "evidence 条目不是对象"}
            )
            continue
        block_id = _as_text(item.get("block_id"))
        quote = _as_text(item.get("quote"))
        if block_id not in block_texts:
            issues.append(
                {
                    "stage": stage,
                    "code": "EVIDENCE_BLOCK_UNKNOWN",
                    "message": f"evidence 的 block_id 不属于当前章节：{block_id!r}",
                    "detail": {"block_id": block_id},
                }
            )
            continue
        if not quote or not quote_in_text(quote, block_texts[block_id]):
            issues.append(
                {
                    "stage": stage,
                    "code": "EVIDENCE_QUOTE_NOT_FOUND",
                    "message": f"quote 不是 block {block_id} 的原文逐字连续片段",
                    "detail": {"block_id": block_id, "quote": quote[:200]},
                }
            )
            continue
        key = (block_id, quote)
        if key not in seen_quotes:
            seen_quotes.add(key)
            evidence.append({"block_id": block_id, "quote": quote})
    if not evidence:
        issues.append(
            {
                "stage": stage,
                "code": "UNIT_WITHOUT_VALID_EVIDENCE",
                "message": "候选单元没有通过确定性校验的 evidence，未交给复核",
            }
        )
        return None, issues

    aspects: list[str] = []
    for item in _as_list(raw.get("aspects")):
        key = _as_text(item).lower()
        if key in ASPECTS:
            if key not in aspects:
                aspects.append(key)
        elif key:
            issues.append(
                {
                    "stage": stage,
                    "code": "ASPECT_UNKNOWN",
                    "message": f"未知观察面 id，已忽略：{key!r}",
                    "detail": {"aspect": key},
                }
            )

    return {
        "review_id": review_id,
        "section_id": section_id,
        "statement": statement,
        "conditions": _as_text(raw.get("conditions")),
        "time": _as_text(raw.get("time") or raw.get("time_text")),
        "aspects": aspects,
        "evidence": evidence,
    }, issues


def validate_units_response(
    obj: Any,
    block_texts: dict[str, str],
    *,
    review_id: str,
    section_id: str,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(obj, dict):
        raise ValueError("模型返回的内容不是 JSON 对象")
    raw_units = obj.get("units")
    if not isinstance(raw_units, list):
        raise ValueError("模型返回缺少 units 数组")
    units: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for raw in raw_units:
        unit, unit_issues = validate_unit(
            raw,
            block_texts,
            review_id=review_id,
            section_id=section_id,
            stage=stage,
        )
        issues.extend(unit_issues)
        if unit is not None:
            units.append(unit)
    return units, issues


def normalise_review(obj: Any, unit_count: int) -> dict[str, Any]:
    """Ensure every candidate gets exactly one explicit reviewer decision."""

    if not isinstance(obj, dict):
        raise ValueError("复核返回的内容不是 JSON 对象")
    raw_verdicts = obj.get("verdicts")
    if not isinstance(raw_verdicts, list):
        raw_verdicts = []
    by_index: dict[int, dict[str, Any]] = {}
    for item in raw_verdicts:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        if index < 1 or index > unit_count or index in by_index:
            continue
        decision = _as_text(item.get("decision")).lower()
        feedback = _as_text(item.get("feedback") or item.get("reason"))
        if decision not in REVIEW_DECISIONS:
            feedback = (feedback + " " if feedback else "") + f"未知 decision={decision!r}，按不确定处理"
            decision = "uncertain"
        by_index[index] = {"index": index, "decision": decision, "feedback": feedback}

    verdicts: list[dict[str, Any]] = []
    for index in range(1, unit_count + 1):
        verdicts.append(
            by_index.get(
                index,
                {
                    "index": index,
                    "decision": "uncertain",
                    "feedback": "复核没有给出该条的 verdict，按不确定处理",
                },
            )
        )
    missing_raw = obj.get("missing")
    missing: list[str] = []
    for item in _as_list(missing_raw):
        if isinstance(item, str) and item.strip():
            missing.append(item.strip())
        elif isinstance(item, dict) and item:
            missing.append(json.dumps(item, ensure_ascii=False))
    return {"verdicts": verdicts, "missing": missing}


def _call_chat_json(client: Any, prompt: str, system: str) -> Any:
    """Call the same client protocol already used by the legacy layer."""

    return client.chat_json(prompt, system=system)


def extract_section(
    frame: dict[str, Any],
    section: dict[str, Any],
    client: Any,
    *,
    max_rounds: int = 2,
    verbose: bool = False,
) -> dict[str, Any]:
    """Propose -> validate -> independent review -> revise -> review again.

    ``max_rounds`` counts review rounds, not total LLM calls.  At the end,
    accepted units are usable; unresolved ones are returned as uncertain and
    are not part of the default retrieval set.
    """

    if max_rounds < 1:
        raise ValueError("max_rounds 必须 >= 1")
    context = section_context(frame, section)
    block_texts = {
        str(block.get("block_id")): str(block.get("text") or "")
        for block in section.get("blocks") or []
    }
    review_id = str(frame.get("review_id") or "")
    section_id = str(section.get("section_id") or "")
    system = prompts.load_prompt("system")
    calls = 0
    issues: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    prompt = prompts.render_prompt("propose", **context)
    raw = _call_chat_json(client, prompt, system)
    calls += 1
    units, new_issues = validate_units_response(
        raw, block_texts, review_id=review_id, section_id=section_id, stage="propose"
    )
    issues.extend(new_issues)
    if verbose:
        print(f"[direction] propose {section_id}: valid_units={len(units)}")

    for round_no in range(1, max_rounds + 1):
        review_context = {
            **context,
            "CANDIDATES": json.dumps(units, ensure_ascii=False, indent=2),
        }
        review_prompt = prompts.render_prompt("review", **review_context)
        review_raw = _call_chat_json(client, review_prompt, system)
        calls += 1
        review = normalise_review(review_raw, len(units))
        audit.append(
            {
                "round": round_no,
                "unit_count": len(units),
                "review": review,
            }
        )
        if verbose:
            decisions = [item["decision"] for item in review["verdicts"]]
            print(
                f"[direction] review {section_id} round {round_no}: "
                f"decisions={decisions} missing={len(review['missing'])}"
            )

        decisions = [item["decision"] for item in review["verdicts"]]
        all_accept = bool(decisions) and all(d == "accept" for d in decisions) and not review["missing"]
        if not units and not review["missing"]:
            # Reviewer saw the empty proposal and did not claim a missing item.
            all_accept = True

        if all_accept or round_no == max_rounds:
            accepted: list[dict[str, Any]] = []
            uncertain: list[dict[str, Any]] = []
            for index, unit in enumerate(units):
                verdict = review["verdicts"][index]
                item = {
                    **unit,
                    "section_path": list(section.get("path") or []),
                    "review_status": "accepted" if verdict["decision"] == "accept" else "uncertain",
                    "review_rounds": round_no,
                    "review_decision": verdict["decision"],
                    "review_feedback": verdict["feedback"],
                }
                if verdict["decision"] == "accept":
                    accepted.append(item)
                else:
                    uncertain.append(item)
            return {
                "accepted": accepted,
                "uncertain": uncertain,
                "issues": issues,
                "audit": audit,
                "llm_calls": calls,
            }

        revise_context = {
            **context,
            "CANDIDATES": json.dumps(units, ensure_ascii=False, indent=2),
            "REVIEW": json.dumps(review, ensure_ascii=False, indent=2),
        }
        revision_prompt = prompts.render_prompt("revise", **revise_context)
        revision_raw = _call_chat_json(client, revision_prompt, system)
        calls += 1
        units, new_issues = validate_units_response(
            revision_raw,
            block_texts,
            review_id=review_id,
            section_id=section_id,
            stage=f"revise_round_{round_no}",
        )
        issues.extend(new_issues)
        if verbose:
            print(f"[direction] revise {section_id} after round {round_no}: valid_units={len(units)}")

    raise AssertionError("unreachable")


def extract_review(
    frame: dict[str, Any],
    client: Any,
    *,
    max_rounds: int = 2,
    section_ids: list[str] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the propose/review loop over all content sections in the frame."""

    selected = set(section_ids) if section_ids else None
    accepted: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    calls = 0
    for section in frame.get("sections") or []:
        if selected is not None and section.get("section_id") not in selected:
            continue
        if not section.get("blocks"):
            continue
        result = extract_section(
            frame,
            section,
            client,
            max_rounds=max_rounds,
            verbose=verbose,
        )
        accepted.extend(result["accepted"])
        uncertain.extend(result["uncertain"])
        issues.extend(result["issues"])
        audit.extend(
            {"section_id": section.get("section_id"), **item} for item in result["audit"]
        )
        calls += int(result["llm_calls"])
    return {
        "units": accepted,
        "uncertain": uncertain,
        "issues": issues,
        "audit": audit,
        "llm_calls": calls,
    }


__all__ = [
    "REVIEW_DECISIONS",
    "section_context",
    "validate_unit",
    "validate_units_response",
    "normalise_review",
    "extract_section",
    "extract_review",
]
