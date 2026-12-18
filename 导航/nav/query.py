"""Online query side: initial guidance-summary search + chapter-tree follow-up."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import prompts
from .config import SCHEMA_VERSION
from .index import search_guidance
from .llm import call_json
from .tree import block_map, node_map

_SPLIT_RE = re.compile(r"[\s,，。;；、?？!！()（）\[\]【】]+")


def _clean_keyword_list(value: Any, *, max_items: int = 30) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("关键词必须是 JSON 数组")
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()
        if not text or len(text) > 120:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= max_items:
            break
    return result


def _raw_query_terms(query: str) -> list[str]:
    pieces = [piece.strip() for piece in _SPLIT_RE.split(query or "") if piece.strip()]
    return [piece for piece in pieces if len(piece) <= 80]


def expand_query(client: Any, query: str, *, max_tokens: int = 4096) -> list[str]:
    prompt = prompts.render("query_keywords", QUERY=query)
    obj = call_json(client, prompt, max_tokens=max_tokens)
    keywords = _clean_keyword_list(obj.get("keywords"))
    if not keywords:
        raise ValueError("查询扩展没有返回关键词")
    return keywords


def initial_search(
    out_dir: str | Path,
    query: str,
    *,
    client: Any | None = None,
    top: int = 5,
    label_filters: list[tuple[str, str]] | None = None,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Stage-1 search over guidance summaries.

    ``client=None`` skips LLM keyword expansion and uses raw query pieces.
    Caller may already have filtered candidate docs with explicit labels; this
    function passes the label filters through to the summary index.
    """
    terms: list[str] = []
    if client is not None:
        terms.extend(expand_query(client, query, max_tokens=max_tokens))
    terms.extend(_raw_query_terms(query))
    # 保持顺序去重
    clean: list[str] = []
    seen: set[str] = set()
    for term in terms:
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            clean.append(term)
    results = search_guidance(
        out_dir,
        clean,
        top=top,
        label_filters=label_filters,
    )
    return {
        "query": query,
        "search_keywords": clean,
        "label_filters": label_filters or [],
        "results": results,
    }


def load_doc(out_dir: str | Path, doc_id: str) -> dict[str, Any]:
    path = Path(out_dir).expanduser().resolve() / "docs" / f"{doc_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到文档：{path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"文档 schema 版本不匹配：{path}")
    return doc


def _format_outline(doc: dict[str, Any], *, gist_limit: int = 520) -> str:
    nodes = doc["tree"]["nodes"]
    blocks_by_id = block_map(doc.get("blocks") or [])
    lines: list[str] = []
    for node in nodes:
        block_ids = node.get("block_ids") or []
        if not block_ids:
            continue  # only content-bearing nodes can directly answer
        chars = sum(len(blocks_by_id[bid]["text"]) for bid in block_ids if bid in blocks_by_id)
        gist = str(node.get("gist") or "").strip()
        if len(gist) > gist_limit:
            gist = gist[:gist_limit] + "…"
        kw = "、".join(str(x) for x in (node.get("keywords") or [])[:16])
        path = " > ".join(node.get("path") or [node.get("heading", "")])
        lines.append(
            f"[{node['node_id']}] {path} | blocks={len(block_ids)} chars={chars}\n"
            f"  浓缩：{gist or '（无节点摘要）'}\n"
            + (f"  关键词：{kw}\n" if kw else "")
        )
    return "".join(lines)


def route_sections(
    client: Any,
    doc: dict[str, Any],
    query: str,
    *,
    max_tokens: int = 4096,
    max_nodes: int = 3,
) -> dict[str, Any]:
    outline = _format_outline(doc)
    candidates = {
        str(node["node_id"])
        for node in doc["tree"]["nodes"]
        if node.get("block_ids")
    }
    if not candidates or not outline.strip():
        return {"node_ids": [], "reason": "该文档没有可用于路由的内容节点", "outline": outline}
    prompt = prompts.render(
        "route_sections",
        DOC_TITLE=str(doc["meta"].get("title") or ""),
        QUERY=query,
        OUTLINE=outline,
    )
    obj = call_json(client, prompt, max_tokens=max_tokens)
    raw_ids = obj.get("node_ids", [])
    if raw_ids is None:
        raw_ids = []
    if not isinstance(raw_ids, list):
        raise ValueError("route_sections 返回的 node_ids 不是数组")
    selected: list[str] = []
    for item in raw_ids:
        if not isinstance(item, str):
            continue
        node_id = item.strip()
        if node_id in candidates and node_id not in selected:
            selected.append(node_id)
        if len(selected) >= max_nodes:
            break
    return {
        "node_ids": selected,
        "reason": str(obj.get("reason") or ""),
        "outline": outline,
    }


def _trim_blocks(
    blocks: list[dict[str, Any]],
    terms: list[str],
    max_chars: int,
) -> list[dict[str, Any]]:
    """If selected subtree is too large, keep keyword-relevant blocks (LLM terms + raw)."""
    total = sum(len(b.get("text") or "") for b in blocks)
    if total <= max_chars:
        return [dict(b) for b in blocks]

    clean_terms = [term.casefold() for term in terms if term and len(term) >= 2]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, block in enumerate(blocks):
        text = str(block.get("text") or "").casefold()
        score = sum(text.count(term) for term in clean_terms)
        scored.append((score, index, block))
    order = sorted(scored, key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, dict[str, Any]]] = []
    remaining = max_chars
    for _score, index, block in order:
        text = str(block.get("text") or "")
        if len(text) <= remaining:
            chosen.append((index, dict(block)))
            remaining -= len(text) + 40
        elif remaining > 300 and not chosen:
            piece = dict(block)
            piece["text"] = text[:remaining]
            piece["partial"] = True
            chosen.append((index, piece))
            remaining = 0
        if remaining <= 0:
            break
    if not chosen and blocks:
        piece = dict(blocks[0])
        piece["text"] = str(piece.get("text") or "")[:max_chars]
        piece["partial"] = True
        chosen = [(0, piece)]
    chosen.sort(key=lambda item: item[0])
    return [block for _index, block in chosen]


def _norm_for_quote(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _quote_in_text(quote: str, text: str) -> bool:
    return bool(quote and _norm_for_quote(quote) in _norm_for_quote(text))


def follow_up(
    out_dir: str | Path,
    doc_id: str,
    query: str,
    *,
    client: Any,
    max_nodes: int = 3,
    max_evidence_chars: int = 48000,
    route_max_tokens: int = 4096,
    answer_max_tokens: int = 4096,
    expand_on_trim: bool = True,
) -> dict[str, Any]:
    """Stage-2: within the selected paper, route chapter-tree nodes then answer from blocks."""
    doc = load_doc(out_dir, doc_id)
    nodes = doc["tree"]["nodes"]
    blocks = doc.get("blocks") or []
    blocks_by_id = block_map(blocks)
    nodes_by_id = node_map(nodes)

    route = route_sections(client, doc, query, max_tokens=route_max_tokens, max_nodes=max_nodes)
    selected_ids: list[str] = list(route["node_ids"])
    selected_meta = [
        {
            "node_id": nid,
            "path": nodes_by_id[nid].get("path") or [nodes_by_id[nid].get("heading", "")],
            "gist": nodes_by_id[nid].get("gist") or "",
        }
        for nid in selected_ids
    ]
    if not selected_ids:
        return {
            "doc_id": doc_id,
            "title": doc["meta"].get("title") or "",
            "query": query,
            "answer": "没有在选定论文的章节树中找到足以回答该追问的节点。",
            "missing": True,
            "citations": [],
            "selected_nodes": [],
            "evidence_blocks": [],
            "route_reason": route.get("reason") or "",
            "warnings": ["no_route"],
        }

    chosen_blocks: list[dict[str, Any]] = []
    for nid in selected_ids:
        node = nodes_by_id[nid]
        for bid in node.get("block_ids") or []:
            if bid in blocks_by_id:
                chosen_blocks.append(dict(blocks_by_id[bid]))
    chosen_blocks.sort(key=lambda b: int(b.get("order_index") or 0))

    warnings: list[str] = []
    total_chars = sum(len(b.get("text") or "") for b in chosen_blocks)
    if total_chars > max_evidence_chars:
        trim_terms: list[str] = _raw_query_terms(query)
        if expand_on_trim:
            try:
                trim_terms.extend(expand_query(client, query, max_tokens=min(4096, route_max_tokens)))
            except Exception as exc:  # keyword trim is only a budget fallback
                warnings.append(f"trim_expand_failed: {type(exc).__name__}: {exc}")
        chosen_blocks = _trim_blocks(chosen_blocks, trim_terms, max_evidence_chars)
        warnings.append("evidence_trimmed_to_budget")

    lines: list[str] = []
    for block in chosen_blocks:
        node = nodes_by_id.get(str(block.get("node_id") or ""), {})
        path = " > ".join(node.get("path") or [node.get("heading", "")])
        partial = "（已截断）" if block.get("partial") else ""
        lines.append(
            f"=== [{block['block_id']}] 类型:{block.get('kind', '')} | 章节:{path} {partial} ===\n"
            f"{block.get('text', '')}\n"
        )
    evidence_text = "\n".join(lines)
    if len(evidence_text) > max_evidence_chars + 5000:
        evidence_text = evidence_text[: max_evidence_chars + 5000] + "\n…（证据因预算被截断）"

    prompt = prompts.render(
        "answer_followup",
        DOC_TITLE=str(doc["meta"].get("title") or ""),
        QUERY=query,
        EVIDENCE=evidence_text,
    )
    obj = call_json(client, prompt, max_tokens=answer_max_tokens)
    answer = obj.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("追问回答缺少 answer")
    raw_citations = obj.get("citations") or []
    if not isinstance(raw_citations, list):
        raise ValueError("追问回答的 citations 不是数组")

    valid_ids = {b["block_id"] for b in chosen_blocks}
    citations: list[dict[str, Any]] = []
    seen_cit: set[tuple[str, str]] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        bid = str(item.get("block_id") or "").strip()
        quote = str(item.get("quote") or "").strip()
        if bid not in valid_ids:
            warnings.append(f"citation_block_not_selected: {bid}")
            continue
        block = blocks_by_id.get(bid) or next(
            (b for b in chosen_blocks if b["block_id"] == bid), {}
        )
        quote_ok = _quote_in_text(quote, str(block.get("text") or ""))
        if quote and not quote_ok:
            warnings.append(f"citation_quote_not_verbatim: {bid}")
        key = (bid, quote)
        if key in seen_cit:
            continue
        seen_cit.add(key)
        node = nodes_by_id.get(str(block.get("node_id") or ""), {})
        citations.append(
            {
                "block_id": bid,
                "section_path": node.get("path") or [],
                "quote": quote,
                "quote_ok": quote_ok,
            }
        )

    evidence_blocks = []
    for block in chosen_blocks:
        node = nodes_by_id.get(str(block.get("node_id") or ""), {})
        evidence_blocks.append(
            {
                "block_id": block["block_id"],
                "node_id": block.get("node_id") or "",
                "section_path": node.get("path") or [],
                "kind": block.get("kind") or "",
                "text": block.get("text") or "",
                "partial": bool(block.get("partial")),
            }
        )

    return {
        "doc_id": doc_id,
        "title": doc["meta"].get("title") or "",
        "query": query,
        "answer": answer.strip(),
        "missing": bool(obj.get("missing", False)),
        "citations": citations,
        "selected_nodes": selected_meta,
        "evidence_blocks": evidence_blocks,
        "route_reason": route.get("reason") or "",
        "warnings": warnings,
    }
