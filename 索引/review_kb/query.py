"""查询演示与文本渲染。"""

from __future__ import annotations

import sqlite3
from typing import Any

from .search import attach_review_knowledge, search_research


def _clip(text: str, limit: int = 700) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[:limit] + "…"


def _year_text(value: Any) -> str:
    return f"（{value}）" if value not in (None, "") else ""


def _card_type_label(value: str) -> str:
    return {"overview": "总览卡", "topic": "主题卡"}.get(value, "知识卡")


def render_review_knowledge(knowledge: dict[str, Any]) -> str:
    cards = knowledge.get("cards") or []
    links = knowledge.get("links") or []
    if not cards and not links:
        return "（没有检索到相关综述知识）"

    lines = ["=== 综述知识（二手，不参与原始研究数值与排名） ==="]
    for card in cards:
        lines.append(
            f"- 综述：{card.get('review_title', '')}"
            f"{_year_text(card.get('review_year'))} "
            f"DOI: {card.get('review_doi', '') or '未记录'}"
        )
        lines.append(
            f"  [{_card_type_label(str(card.get('card_type') or ''))}] "
            f"{card.get('title', '')}"
        )
        summary = str(card.get("summary") or "").strip()
        if summary:
            lines.append(f"    {summary}")
        for point in card.get("key_points") or []:
            if not isinstance(point, dict):
                continue
            lines.append(
                f"    · {point.get('text', '')} "
                f"[block {point.get('block_id', '')}]"
            )
            quote = _clip(str(point.get("quote") or ""), 500)
            if quote:
                lines.append(f"      原文：{quote}")
        keywords = card.get("keywords") or []
        if keywords:
            lines.append("    关键词：" + "、".join(str(item) for item in keywords))
        lines.append("")

    for link in links:
        lines.append(
            f"- 论文关联：{link.get('primary_title', '')} "
            f"（{link.get('primary_doc_id', '')}；"
            f"综述：{link.get('review_title', '')}"
            f"{_year_text(link.get('review_year'))}）"
        )
        rationale = str(link.get("rationale") or "").strip()
        if rationale:
            lines.append(f"    关联理由：{rationale}")
        lines.append(
            f"    原文 [section {link.get('section_id', '')}; "
            f"block {link.get('block_id', '')}]："
            f"{_clip(str(link.get('quote') or ''), 500)}"
        )
        lines.append("")
    return "\n".join(lines).rstrip()


def combined_search(
    connection: sqlite3.Connection,
    text: str,
    *,
    top: int = 5,
    max_cards: int = 3,
    max_links: int = 6,
) -> dict[str, Any]:
    """演示流程：先找研究论文，再把综述知识挂到结果后面。"""

    research_documents = search_research(connection, text, limit=top)
    doc_ids = [str(doc["doc_id"]) for doc in research_documents]
    knowledge = attach_review_knowledge(
        connection,
        doc_ids=doc_ids,
        query=text,
        max_cards=max_cards,
        max_links=max_links,
    )
    return {
        "query": text,
        "research_documents": research_documents,
        "review_knowledge": knowledge,
    }


def render_query_result(result: dict[str, Any]) -> str:
    documents = result.get("research_documents") or []
    lines = ["=== 研究论文候选（本索引中的轻量标题/摘要检索） ==="]
    if not documents:
        lines.append("（没有匹配的研究论文）")
    for index, doc in enumerate(documents, start=1):
        lines.append(
            f"{index}. {doc.get('title', '')} "
            f"doc_id={doc.get('doc_id', '')} "
            f"DOI={doc.get('doi', '') or '未记录'} "
            f"year={doc.get('year') if doc.get('year') is not None else ''}"
        )
        abstract = _clip(str(doc.get("abstract") or ""), 450)
        if abstract:
            lines.append(f"   摘要预览：{abstract}")
    lines.append("")
    lines.append(render_review_knowledge(result.get("review_knowledge") or {}))
    return "\n".join(lines)


def render_attach_result(knowledge: dict[str, Any]) -> str:
    return render_review_knowledge(knowledge)


def render_cards(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "（没有找到综述知识卡）"
    return render_review_knowledge({"cards": cards, "links": []})


__all__ = [
    "combined_search",
    "render_query_result",
    "render_attach_result",
    "render_review_knowledge",
    "render_cards",
]
