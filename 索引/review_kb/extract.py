"""综述知识抽取：LLM 负责判断，程序负责 block/quote/候选论文约束。"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from .compat import LLMError, quote_in_text
from .markdown import (
    ParsedReview,
    ReviewBlock,
    ReviewSection,
    extract_citation_numbers,
    extract_reference_entries,
)
from .prompts import load_prompt, render_prompt
from .search import research_documents_by_dois, search_research_candidates


TOPIC_SKIP_MARKERS = (
    "reference",
    "bibliography",
    "acknowledg",
    "funding",
    "author contribution",
    "conflict",
    "competing interest",
    "supplementary",
    "supporting information",
    "abstract",
    "summary",
    "introduction",
    "background",
    "conclusion",
    "outlook",
    "perspective",
    "future",
    "challenge",
    "open question",
    "remaining",
    "参考文献",
    "致谢",
    "基金",
    "摘要",
    "引言",
    "背景",
    "结论",
    "展望",
    "总结",
    "不足",
)

OVERVIEW_MARKERS = (
    "abstract",
    "summary",
    "conclusion",
    "outlook",
    "perspective",
    "future",
    "challenge",
    "open question",
    "remaining",
    "limitation",
    "摘要",
    "总结",
    "结论",
    "展望",
    "未来",
    "挑战",
    "不足",
)

CANDIDATE_ABSTRACT_CHARS = 800


def _section_path_text(section: ReviewSection) -> str:
    return " > ".join(part for part in section.path if part) or section.heading or "(无标题)"


def _contains_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = (text or "").casefold()
    return any(marker in lowered for marker in markers)


def _is_topic_skipped(section: ReviewSection) -> bool:
    if not section.blocks:
        return True
    heading = section.heading or ""
    if not heading.strip():
        return True
    return _contains_marker(heading, TOPIC_SKIP_MARKERS)


def _is_overview_section(section: ReviewSection) -> bool:
    return _contains_marker(section.heading or "", OVERVIEW_MARKERS) or _contains_marker(
        _section_path_text(section), OVERVIEW_MARKERS
    )


def _batch_blocks(
    blocks: list[ReviewBlock], max_chars: int
) -> list[list[ReviewBlock]]:
    batches: list[list[ReviewBlock]] = []
    current: list[ReviewBlock] = []
    size = 0
    for block in blocks:
        length = len(block.text)
        if current and size + length > max_chars:
            batches.append(current)
            current = []
            size = 0
        current.append(block)
        size += length
    if current:
        batches.append(current)
    return batches


def _render_blocks(blocks: list[ReviewBlock]) -> str:
    return "\n\n".join(
        f"[{block.block_id}] kind={block.kind} anchor={block.anchor}\n{block.text}"
        for block in blocks
    )


def _render_candidates(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "（本轮没有候选库内研究论文）"
    lines: list[str] = []
    for doc in candidates:
        abstract = " ".join(str(doc.get("abstract") or "").split())
        if len(abstract) > CANDIDATE_ABSTRACT_CHARS:
            abstract = abstract[:CANDIDATE_ABSTRACT_CHARS] + "…"
        lines.append(
            f"- doc_id: {doc.get('doc_id', '')}\n"
            f"  title: {doc.get('title', '')}\n"
            f"  doi: {doc.get('doi', '')}\n"
            f"  year: {doc.get('year') if doc.get('year') is not None else ''}\n"
            f"  abstract: {abstract or '（无摘要）'}"
        )
    return "\n".join(lines)


def _render_outline(sections: list[ReviewSection]) -> str:
    lines = []
    for section in sections:
        lines.append(f"- {_section_path_text(section)}")
    return "\n".join(lines) or "（无章节标题）"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _clean_block_id(value: Any) -> str:
    return str(value or "").strip().strip("[]`")


def _with_issue(
    issues: list[dict[str, Any]],
    *,
    review_id: str,
    stage: str,
    code: str,
    message: str,
    detail: dict[str, Any] | None = None,
) -> None:
    issues.append(
        {
            "review_id": review_id,
            "stage": stage,
            "code": code,
            "message": message,
            "detail": detail or {},
        }
    )


def validate_card(
    raw_card: Any,
    *,
    block_texts: dict[str, str],
    review_id: str,
    stage: str,
    model: str,
    prompt_version: str,
    default_title: str = "",
    issues: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """校验 LLM 返回的卡片；quote 必须逐字来自本批 block。"""

    if not isinstance(raw_card, dict):
        return None
    issues = issues if issues is not None else []
    title = str(raw_card.get("title") or default_title or "").strip()
    summary = str(raw_card.get("summary") or "").strip()
    if not title or not summary:
        _with_issue(
            issues,
            review_id=review_id,
            stage=stage,
            code="CARD_EMPTY",
            message="卡片缺少 title 或 summary，已丢弃。",
            detail={"title": title, "summary_preview": summary[:120]},
        )
        return None

    key_points: list[dict[str, str]] = []
    for raw_point in _as_list(raw_card.get("key_points")):
        if not isinstance(raw_point, dict):
            continue
        block_ids = _as_list(raw_point.get("block_ids"))
        block_id = _clean_block_id(raw_point.get("block_id") or (block_ids[0] if block_ids else ""))
        quote = str(raw_point.get("quote") or "").strip()
        text = str(raw_point.get("text") or "").strip()
        if not block_id or block_id not in block_texts:
            _with_issue(
                issues,
                review_id=review_id,
                stage=stage,
                code="KEYPOINT_BLOCK_UNKNOWN",
                message=f"key point 引用了未知 block：{block_id!r}",
                detail={"block_id": block_id, "text": text[:200]},
            )
            continue
        if not quote or not quote_in_text(quote, block_texts[block_id]):
            _with_issue(
                issues,
                review_id=review_id,
                stage=stage,
                code="KEYPOINT_QUOTE_NOT_FOUND",
                message=f"key point 的 quote 不在 block {block_id} 中。",
                detail={"block_id": block_id, "quote": quote[:300]},
            )
            continue
        key_points.append(
            {
                "text": text or quote[:240],
                "block_id": block_id,
                "quote": quote,
            }
        )

    if not key_points:
        _with_issue(
            issues,
            review_id=review_id,
            stage=stage,
            code="CARD_WITHOUT_EVIDENCE",
            message="卡片没有通过校验的 key point，已丢弃。",
            detail={"title": title},
        )
        return None

    keywords: list[str] = []
    for item in _as_list(raw_card.get("keywords")):
        value = str(item or "").strip()
        if value and value not in keywords:
            keywords.append(value)
        if len(keywords) >= 30:
            break
    block_ids = list(dict.fromkeys(point["block_id"] for point in key_points))
    return {
        "card_type": "topic",
        "title": title,
        "summary": summary,
        "key_points": key_points,
        "keywords": keywords,
        "block_ids": block_ids,
        "section_id": "",
        "section_path": [],
        "model": model,
        "prompt_version": prompt_version,
    }


def validate_paper_links(
    raw_links: Any,
    *,
    candidate_map: dict[str, dict[str, Any]],
    block_texts: dict[str, str],
    review_id: str,
    section_id: str,
    stage: str,
    model: str,
    prompt_version: str,
    issues: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """只保留 LLM 从候选清单中选中、且 quote 在原文中的论文链接。"""

    issues = issues if issues is not None else []
    valid: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_link in _as_list(raw_links):
        if not isinstance(raw_link, dict):
            continue
        doc_id = str(raw_link.get("doc_id") or "").strip()
        block_id = _clean_block_id(raw_link.get("block_id"))
        quote = str(raw_link.get("quote") or "").strip()
        if doc_id not in candidate_map:
            _with_issue(
                issues,
                review_id=review_id,
                stage=stage,
                code="LINK_DOC_UNKNOWN",
                message=f"paper_link 的 doc_id 不在候选清单：{doc_id!r}",
                detail={"doc_id": doc_id, "block_id": block_id},
            )
            continue
        if block_id not in block_texts:
            _with_issue(
                issues,
                review_id=review_id,
                stage=stage,
                code="LINK_BLOCK_UNKNOWN",
                message=f"paper_link 引用了未知 block：{block_id!r}",
                detail={"doc_id": doc_id, "block_id": block_id},
            )
            continue
        if not quote or not quote_in_text(quote, block_texts[block_id]):
            _with_issue(
                issues,
                review_id=review_id,
                stage=stage,
                code="LINK_QUOTE_NOT_FOUND",
                message=f"paper_link 的 quote 不在 block {block_id} 中。",
                detail={"doc_id": doc_id, "quote": quote[:300]},
            )
            continue
        key = (doc_id, block_id)
        if key in seen:
            continue
        seen.add(key)
        candidate = candidate_map[doc_id]
        valid.append(
            {
                "primary_doc_id": doc_id,
                "primary_title": str(candidate.get("title") or ""),
                "primary_doi": str(candidate.get("doi") or ""),
                "section_id": section_id,
                "block_id": block_id,
                "quote": quote,
                "rationale": str(raw_link.get("rationale") or "").strip(),
                "model": model,
                "prompt_version": prompt_version,
            }
        )
    return valid


def _overview_blocks(
    parsed: ParsedReview, *, max_chars: int
) -> list[ReviewBlock]:
    selected_sections = [
        section for section in parsed.sections if _is_overview_section(section)
    ]
    if not selected_sections:
        content_sections = [section for section in parsed.sections if section.blocks]
        if content_sections:
            selected_sections = content_sections[:1] + content_sections[-1:]

    blocks: list[ReviewBlock] = []
    used = 0
    seen: set[str] = set()
    for section in selected_sections:
        for block in section.blocks:
            if block.block_id in seen:
                continue
            if blocks and used + len(block.text) > max_chars:
                return blocks
            seen.add(block.block_id)
            blocks.append(block)
            used += len(block.text)
    return blocks


def extract_review(
    connection: sqlite3.Connection,
    parsed: ParsedReview,
    client: Any,
    *,
    model: str,
    prompt_version: str,
    max_chars_per_call: int = 30000,
    max_candidates: int = 12,
    max_cards: int = 12,
    max_links: int = 100,
    min_section_chars: int = 200,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """生成综述总览卡、主题卡和库内研究论文链接。"""

    system = load_prompt("system")
    issues: list[dict[str, Any]] = []
    topic_cards: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    stats = {
        "sections": len(parsed.sections),
        "batches": 0,
        "llm_calls": 0,
        "candidates": 0,
        "cards": 0,
        "links": 0,
        "issues": 0,
    }
    reference_entries = extract_reference_entries(parsed)
    reference_doi_by_number = {
        entry["ref_number"]: entry["doi"]
        for entry in reference_entries
        if entry.get("ref_number") and entry.get("doi")
    }

    for section in parsed.sections:
        if _is_topic_skipped(section):
            continue
        section_text = "\n\n".join(block.text for block in section.blocks)
        if len(section_text) < min_section_chars:
            continue
        batches = _batch_blocks(section.blocks, max_chars_per_call)
        for batch_index, batch in enumerate(batches, start=1):
            stats["batches"] += 1
            batch_text = "\n\n".join(block.text for block in batch)
            block_texts = {block.block_id: block.text for block in batch}
            citation_numbers = extract_citation_numbers(batch_text)
            cited_dois = [
                reference_doi_by_number[str(number)]
                for number in citation_numbers
                if str(number) in reference_doi_by_number
            ]
            exact_docs = research_documents_by_dois(connection, cited_dois)
            retrieved_docs = search_research_candidates(
                connection,
                f"{section.heading}\n{batch_text}",
                limit=max_candidates,
            )
            candidates: list[dict[str, Any]] = []
            seen_candidate_ids: set[str] = set()
            for doc in [*exact_docs, *retrieved_docs]:
                doc_id = str(doc.get("doc_id") or "")
                if not doc_id or doc_id in seen_candidate_ids:
                    continue
                seen_candidate_ids.add(doc_id)
                candidates.append(doc)
                if len(candidates) >= max_candidates:
                    break
            candidate_map = {str(doc["doc_id"]): doc for doc in candidates}
            stats["candidates"] += len(candidates)
            stage = f"section:{section.section_id}:batch:{batch_index}"
            prompt = render_prompt(
                "section_card",
                REVIEW_TITLE=parsed.title,
                REVIEW_ID=parsed.review_id,
                SECTION_PATH=_section_path_text(section),
                BATCH_NOTE=f"{batch_index}/{len(batches)}",
                BLOCKS=_render_blocks(batch),
                CANDIDATES=_render_candidates(candidates),
            )
            if verbose:
                print(
                    f"[review_kb] LLM section {parsed.review_id} "
                    f"{section.section_id} batch {batch_index}/{len(batches)} "
                    f"chars={len(prompt)} candidates={len(candidates)}"
                )
            raw = client.chat_json(prompt, system=system)
            stats["llm_calls"] += 1
            if not isinstance(raw, dict):
                raise LLMError("DeepSeek 返回的内容不是 JSON 对象")

            card = validate_card(
                raw.get("card"),
                block_texts=block_texts,
                review_id=parsed.review_id,
                stage=stage,
                model=model,
                prompt_version=prompt_version,
                issues=issues,
            )
            if card:
                card["section_id"] = section.section_id
                card["section_path"] = list(section.path)
                card["title"] = str(card["title"] or _section_path_text(section))
                topic_cards.append(card)

            section_links = validate_paper_links(
                raw.get("paper_links"),
                candidate_map=candidate_map,
                block_texts=block_texts,
                review_id=parsed.review_id,
                section_id=section.section_id,
                stage=stage,
                model=model,
                prompt_version=prompt_version,
                issues=issues,
            )
            links.extend(section_links)

    cards: list[dict[str, Any]] = []

    overview_blocks = _overview_blocks(parsed, max_chars=max_chars_per_call)
    if overview_blocks:
        stage = "overview"
        block_texts = {block.block_id: block.text for block in overview_blocks}
        prompt = render_prompt(
            "overview_card",
            REVIEW_TITLE=parsed.title,
            REVIEW_ID=parsed.review_id,
            OUTLINE=_render_outline(parsed.sections),
            BLOCKS=_render_blocks(overview_blocks),
        )
        if verbose:
            print(
                f"[review_kb] LLM overview {parsed.review_id} "
                f"blocks={len(overview_blocks)} chars={len(prompt)}"
            )
        raw = client.chat_json(prompt, system=system)
        stats["llm_calls"] += 1
        overview = validate_card(
            raw.get("card") if isinstance(raw, dict) else None,
            block_texts=block_texts,
            review_id=parsed.review_id,
            stage=stage,
            model=model,
            prompt_version=prompt_version,
            default_title="综述总览",
            issues=issues,
        )
        if overview:
            overview["card_type"] = "overview"
            overview["card_id"] = f"{parsed.review_id}::overview"
            cards.append(overview)

    for index, card in enumerate(topic_cards[: max(0, int(max_cards))], start=1):
        card["card_id"] = f"{parsed.review_id}::card{index:04d}"
        cards.append(card)

    deduped_links: list[dict[str, Any]] = []
    seen_links: set[tuple[str, str]] = set()
    for link in links:
        key = (link["primary_doc_id"], link["block_id"])
        if key in seen_links:
            continue
        seen_links.add(key)
        deduped_links.append(link)
        if len(deduped_links) >= max_links:
            break

    stats["cards"] = len(cards)
    stats["links"] = len(deduped_links)
    stats["issues"] = len(issues)
    return cards, deduped_links, issues, stats


__all__ = [
    "extract_review",
    "validate_card",
    "validate_paper_links",
]
