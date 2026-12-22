"""Online query side: initial guidance-summary search + chapter-tree follow-up."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import prompts
from .index import has_doc_label_index, search_guidance, search_guidance_label_index, search_guidance_three_valued
from .llm import call_json
from .quoteverify import normalize_for_quote_check
from .store import load_doc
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


def expand_query(client: Any, query: str, *, max_tokens: int = 8192) -> list[str]:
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
    need: dict[str, Any] | str | Path | None = None,
    use_verified_labels: bool = True,
    use_label_index: bool = True,
    max_tokens: int = 8192,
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
    filters = list(label_filters or [])
    need_obj: dict[str, Any] | None = None
    if need is not None:
        from .needs import load_need

        need_obj = load_need(path=need) if isinstance(need, (str, Path)) else load_need(mapping=need)
        need_filters = [(i["axis"], i["value"]) for i in need_obj.get("labels") or []]
        filters = filters + [f for f in need_filters if f not in filters]
    if filters and use_verified_labels:
        if use_label_index and has_doc_label_index(out_dir):
            # Query path: fixed taxonomy-default labels materialized in
            # index.sqlite.  No per-doc load_doc, no per-query definitions.
            filtered = search_guidance_label_index(
                out_dir, clean, top=top, label_filters=filters, need=need_obj
            )
        else:
            filtered = search_guidance_three_valued(
                out_dir, clean, top=top, label_filters=filters, need=need_obj
            )
        results = filtered["results"]
        report = filtered["report"]
    else:
        # Legacy manual two-valued path (backward compatible tests / debugging).
        # Rank the complete hit list once so the web layer can page through it
        # without re-running BM25 per page; only the requested top slice is returned.
        all_results = search_guidance(out_dir, clean, top=10**9, label_filters=filters)
        results = all_results[:top]
        report = {
            "filters": [{"axis": a, "value": v} for a, v in filters],
            "fallback": False,
            "legacy_two_valued": True,
            "counts": {"ranked_total": len(all_results), "returned": len(results)},
        }
    return {
        "query": query,
        "search_keywords": clean,
        "label_filters": filters,
        "label_report": report,
        "need": need_obj,
        "results": results,
    }


_REVIEW_VERDICTS = frozenset({"accept", "revise", "reject", "uncertain"})


def _clean_review_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


def _normalize_review(obj: dict[str, Any]) -> dict[str, Any]:
    """Never turn a missing/malformed/unexplained verdict into acceptance."""

    raw = str(obj.get("verdict") or "").strip().lower()
    feedback = " ".join(str(obj.get("feedback") or "").split()).strip()
    notes: list[str] = []
    if raw not in _REVIEW_VERDICTS:
        notes.append(f"复核输出缺少合法 verdict（原值：{raw or '空'}），按 uncertain 处理。")
        verdict = "uncertain"
    elif not feedback:
        notes.append("复核没有给出任何依据，按 uncertain 处理，不默认通过。")
        verdict = "uncertain"
    else:
        verdict = raw
    if len(feedback) > 4000:
        feedback = feedback[:4000] + "…"
    if notes:
        feedback = " ".join(notes + ([feedback] if feedback else []))
    result: dict[str, Any] = {"verdict": verdict, "feedback": feedback}
    for key in ("missing_node_ids", "problem_node_ids"):
        ids = _clean_review_ids(obj.get(key))
        if ids:
            result[key] = ids
    return result


def _node_card(node: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> str:
    """Compact routing card for one candidate branch (summary, not evidence)."""

    path = " > ".join(str(p) for p in (node.get("path") or [node.get("heading", "")]))
    lines = [
        f"[{node['node_id']}] {path} | 直接块数={len(node.get('block_ids') or [])}"
    ]
    gist = str(node.get("gist") or "").strip()
    if len(gist) > 700:
        gist = gist[:700] + "…"
    lines.append("  摘要：" + (gist or "（无节点摘要）"))
    kws = [str(x) for x in (node.get("keywords") or [])][:18]
    if kws:
        lines.append("  关键词：" + "、".join(kws))
    child_ids = [str(x) for x in (node.get("children") or [])]
    if child_ids:
        lines.append("  下级节点概览：")
        for child_id in child_ids[:8]:
            child = nodes_by_id.get(child_id) or {}
            child_gist = str(child.get("gist") or "").strip()
            if len(child_gist) > 160:
                child_gist = child_gist[:160] + "…"
            lines.append(
                f"    - [{child_id}] {child.get('heading', '')}：{child_gist or '（无摘要）'}"
            )
        if len(child_ids) > 8:
            lines.append("    - …")
    return "\n".join(lines)


def _branch_candidates_text(
    candidate_ids: list[str], nodes_by_id: dict[str, dict[str, Any]]
) -> str:
    return "\n\n".join(
        _node_card(nodes_by_id[node_id], nodes_by_id)
        for node_id in candidate_ids
        if node_id in nodes_by_id
    )


def _proposed_excerpt(
    doc: dict[str, Any],
    node_ids: list[str],
    blocks_by_id: dict[str, dict[str, Any]],
    *,
    max_chars: int = 12000,
) -> str:
    """Original text behind proposed branches; container shows child cards only."""

    nodes_by_id = node_map(doc.get("tree", {}).get("nodes") or [])
    if not node_ids:
        return "（前一位 AI 没有选择任何分支）"
    lines: list[str] = []
    for node_id in node_ids:
        node = nodes_by_id.get(node_id) or {}
        path = " > ".join(str(p) for p in (node.get("path") or [node.get("heading", "")]))
        lines.append(f"=== node {node_id} | {path} ===")
        blocks = [blocks_by_id[bid] for bid in (node.get("block_ids") or []) if bid in blocks_by_id]
        if blocks:
            for block in blocks:
                lines.append(f"[{block['block_id']} | {block.get('kind', '')}]\n{block.get('text', '')}\n")
        else:
            children = [str(x) for x in (node.get("children") or [])]
            if children:
                lines.append("（容器节点，无直接正文；下级概览：）")
                for child_id in children[:8]:
                    child = nodes_by_id.get(child_id) or {}
                    child_gist = " ".join(str(child.get("gist") or "").split())
                    if len(child_gist) > 200:
                        child_gist = child_gist[:200] + "…"
                    lines.append(f"- [{child_id}] {child.get('heading', '')}：{child_gist or '（无摘要）'}")
            else:
                lines.append("（该节点没有直接正文块）")
    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（复核用原文节选已截断）"
    return text


def choose_child_branches(
    client: Any,
    doc: dict[str, Any],
    query: str,
    parent_id: str | None,
    *,
    max_choices: int = 2,
    max_tokens: int = 8192,
    review_rounds: int = 2,
) -> dict[str, Any]:
    """AI ranks child branches of one tree node.

    ``review_rounds=0`` (the current Q&A default) means a single routing call
    with no reviewer.  Positive values keep the legacy proposal+review path.
    Deliberately only sees the children of the current parent (plus that
    parent's gist), never the flat outline of the whole document.
    """

    if review_rounds < 0:
        raise ValueError("review_rounds 不能小于 0（0 表示单轮选择、无复核）")
    nodes = doc.get("tree", {}).get("nodes") or []
    nodes_by_id = node_map(nodes)
    blocks_by_id = block_map(doc.get("blocks") or [])
    if parent_id is None:
        candidate_ids = [str(n["node_id"]) for n in nodes if n.get("parent_id") is None]
        parent_path = "（文档根节点）"
        parent_gist = "（无；从顶层直接子节点中按与问题的相关性排序）"
    else:
        parent = nodes_by_id.get(parent_id)
        if parent is None:
            raise ValueError(f"父节点不存在：{parent_id}")
        candidate_ids = [str(x) for x in (parent.get("children") or []) if str(x) in nodes_by_id]
        parent_path = " > ".join(str(p) for p in (parent.get("path") or [parent.get("heading", "")]))
        parent_gist = str(parent.get("gist") or "") or "（无节点摘要）"
    if not candidate_ids:
        return {
            "accepted": True,
            "node_ids": [],
            "candidate_ids": [],
            "reason": "没有候选子节点",
            "review": {"verdict": "accept", "feedback": "无候选子节点，不需要选择。"},
            "rounds": 0,
            "review_history": [],
            "warnings": [],
        }

    max_choices = max(1, min(int(max_choices), len(candidate_ids)))
    candidates_text = _branch_candidates_text(candidate_ids, nodes_by_id)
    allowed = set(candidate_ids)
    doc_title = str(doc.get("meta", {}).get("title") or "")
    if review_rounds == 0:
        prompt = prompts.render(
            "route_sections",
            DOC_TITLE=doc_title,
            QUERY=query,
            PARENT_PATH=parent_path,
            PARENT_GIST=parent_gist,
            CANDIDATES=candidates_text,
            MAX_CHOICES=str(max_choices),
            REVIEW_FEEDBACK="无（单轮选择，无复核）",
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
            if node_id in allowed and node_id not in selected:
                selected.append(node_id)
            if len(selected) >= max_choices:
                break
        reason = str(obj.get("reason") or "")
        return {
            "accepted": True,
            "node_ids": selected,
            "candidate_ids": candidate_ids,
            "reason": reason,
            "review": {"verdict": "not_reviewed", "feedback": ""},
            "rounds": 1,
            "review_history": [{"round": 1, "node_ids": list(selected), "reason": reason}],
            "warnings": [],
        }
    feedback = ""
    history: list[dict[str, Any]] = []
    last_review: dict[str, Any] = {"verdict": "uncertain", "feedback": ""}
    for attempt in range(1, review_rounds + 1):
        prompt = prompts.render(
            "route_sections",
            DOC_TITLE=doc_title,
            QUERY=query,
            PARENT_PATH=parent_path,
            PARENT_GIST=parent_gist,
            CANDIDATES=candidates_text,
            MAX_CHOICES=str(max_choices),
            REVIEW_FEEDBACK=feedback or "无（首轮选择）",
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
            if node_id in allowed and node_id not in selected:
                selected.append(node_id)
            if len(selected) >= max_choices:
                break
        reason = str(obj.get("reason") or "")
        proposal = {"node_ids": selected, "reason": reason}
        review_prompt = prompts.render(
            "route_review",
            DOC_TITLE=doc_title,
            QUERY=query,
            PARENT_PATH=parent_path,
            PARENT_GIST=parent_gist,
            CANDIDATES=candidates_text,
            PROPOSAL=json.dumps(proposal, ensure_ascii=False, indent=2),
            PROPOSED_EXCERPT=_proposed_excerpt(doc, selected, blocks_by_id),
        )
        last_review = _normalize_review(call_json(client, review_prompt, max_tokens=max_tokens))
        history.append(
            {
                "round": attempt,
                "node_ids": list(selected),
                "reason": reason,
                **last_review,
            }
        )
        if last_review["verdict"] == "accept":
            return {
                "accepted": True,
                "node_ids": selected,
                "candidate_ids": candidate_ids,
                "reason": reason,
                "review": last_review,
                "rounds": attempt,
                "review_history": history,
                "warnings": [],
            }
        if last_review["verdict"] == "reject":
            return {
                "accepted": False,
                "node_ids": [],
                "candidate_ids": candidate_ids,
                "reason": "独立复核认为该父节点下没有合适的候选：" + last_review["feedback"],
                "review": last_review,
                "rounds": attempt,
                "review_history": history,
                "warnings": ["route_rejected"],
            }
        feedback = json.dumps(
            {"previous_selection": proposal, "independent_review": last_review},
            ensure_ascii=False,
            indent=2,
        )
    return {
        "accepted": False,
        "node_ids": [],
        "candidate_ids": candidate_ids,
        "reason": "独立复核未在限定轮数内接受任何分支选择。",
        "review": last_review,
        "rounds": review_rounds,
        "review_history": history,
        "warnings": ["route_not_accepted"],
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
    return normalize_for_quote_check(text)


def _quote_in_text(quote: str, text: str) -> bool:
    return bool(quote and _norm_for_quote(quote) in _norm_for_quote(text))

def _evidence_text(chosen_blocks: list[dict[str, Any]], nodes_by_id: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = []
    for block in chosen_blocks:
        node = nodes_by_id.get(str(block.get("node_id") or ""), {})
        path = " > ".join(node.get("path") or [node.get("heading", "")])
        partial = "（已截断）" if block.get("partial") else ""
        lines.append(
            f"=== [{block['block_id']}] 类型:{block.get('kind', '')} | 章节:{path} {partial} ===\n"
            f"{block.get('text', '')}\n"
        )
    return "\n".join(lines)


def _answer_attempt(
    client: Any,
    *,
    doc_title: str,
    query: str,
    chosen_blocks: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
    max_evidence_chars: int,
    answer_max_tokens: int,
    review_rounds: int,
    warnings: list[str],
) -> dict[str, Any]:
    """Generate one evidence-grounded answer for the current evidence pool.

    ``review_rounds=0`` makes one answer call with no reviewer.  A legacy
    positive value keeps the old proposal+independent-review loop.  A
    ``missing=true`` answer means the evidence is insufficient and makes the
    search continue/backtrack.
    """

    evidence_text = _evidence_text(chosen_blocks, nodes_by_id)
    if len(evidence_text) > max_evidence_chars + 5000:
        evidence_text = evidence_text[: max_evidence_chars + 5000] + "\n…（证据因预算被截断）"

    if review_rounds == 0:
        prompt = prompts.render(
            "answer_followup",
            DOC_TITLE=doc_title,
            QUERY=query,
            EVIDENCE=evidence_text,
            REVIEW_FEEDBACK="无（单轮作答，无复核）",
        )
        obj = call_json(client, prompt, max_tokens=answer_max_tokens)
        answer_value = obj.get("answer")
        if not isinstance(answer_value, str) or not answer_value.strip():
            raise ValueError("追问回答缺少 answer")
        raw_citations = obj.get("citations") or []
        if not isinstance(raw_citations, list):
            raise ValueError("追问回答的 citations 不是数组")
        return {
            "answer": answer_value.strip(),
            "missing": bool(obj.get("missing", False)),
            "raw_citations": raw_citations,
            "answer_review": {"verdict": "not_reviewed", "feedback": ""},
            "answer_accepted": True,
            "rejected_answer": None,
            "rounds": 1,
        }

    answer_review: dict[str, Any] = {"verdict": "uncertain", "feedback": ""}
    answer_accepted = False
    rejected_answer: dict[str, Any] | None = None
    answer_feedback = ""
    answer = ""
    raw_citations: list[Any] = []
    missing_flag = True
    obj: dict[str, Any] = {}
    rounds = 0
    for attempt in range(1, review_rounds + 1):
        rounds = attempt
        prompt = prompts.render(
            "answer_followup",
            DOC_TITLE=doc_title,
            QUERY=query,
            EVIDENCE=evidence_text,
            REVIEW_FEEDBACK=answer_feedback or "无（首轮作答）",
        )
        obj = call_json(client, prompt, max_tokens=answer_max_tokens)
        answer_value = obj.get("answer")
        if not isinstance(answer_value, str) or not answer_value.strip():
            raise ValueError("追问回答缺少 answer")
        raw_citations = obj.get("citations") or []
        if not isinstance(raw_citations, list):
            raise ValueError("追问回答的 citations 不是数组")
        answer = answer_value
        candidate_answer = {
            "answer": answer.strip(),
            "citations": raw_citations,
            "missing": bool(obj.get("missing", False)),
        }
        review_prompt = prompts.render(
            "answer_review",
            DOC_TITLE=doc_title,
            QUERY=query,
            EVIDENCE=evidence_text,
            ANSWER_JSON=json.dumps(candidate_answer, ensure_ascii=False, indent=2),
        )
        answer_review = _normalize_review(
            call_json(client, review_prompt, max_tokens=answer_max_tokens)
        )
        if answer_review["verdict"] == "accept":
            answer_accepted = True
            rejected_answer = None
            break
        rejected_answer = candidate_answer
        if answer_review["verdict"] == "reject":
            break
        answer_feedback = json.dumps(
            {"previous_answer": candidate_answer, "independent_review": answer_review},
            ensure_ascii=False,
            indent=2,
        )

    if not answer_accepted:
        verdict = str(answer_review.get("verdict") or "uncertain")
        warnings.append(f"answer_not_accepted:{verdict}")
        answer = "独立复核未接受当前回答，不能把未核实内容作为确定答案。"
        raw_citations = []
        missing_flag = True
    else:
        missing_flag = bool(obj.get("missing", False))
    return {
        "answer": answer.strip(),
        "missing": missing_flag,
        "raw_citations": raw_citations,
        "answer_review": answer_review,
        "answer_accepted": answer_accepted,
        "rejected_answer": rejected_answer,
        "rounds": rounds,
    }


def follow_up(
    out_dir: str | Path,
    doc_id: str,
    query: str,
    *,
    client: Any,
    max_nodes: int = 3,
    max_evidence_chars: int = 48000,
    route_max_tokens: int = 8192,
    answer_max_tokens: int = 8192,
    expand_on_trim: bool = True,
    review_rounds: int = 2,
    tree_dir: str | Path | None = None,
    branch_width: int = 2,
    max_tree_steps: int | None = None,
) -> dict[str, Any]:
    """Stage-2 follow-up: top-down tree search, evidence, answer, backtracking.

    Starting at the root's children, an AI ranks only the current parent's
    child branches.  The chosen children are pushed above their unchosen
    siblings on a candidate stack (depth-first, AI-ordered).  Whenever a
    content-bearing node is visited, its direct original blocks are added to
    an evidence pool and a one-shot answer is generated.  The default
    Active web/CLI callers pass ``review_rounds=0`` (single routing call and
    one-shot answer, no LLM reviewer); the default keeps the legacy reviewed
    path for old direct callers.  A ``missing=true`` answer or exhausted node
    budget makes the search pop the next branch.
    """

    if max_nodes < 1:
        raise ValueError("max_nodes 至少为 1")
    if branch_width < 1:
        raise ValueError("branch_width 至少为 1")
    if review_rounds < 0:
        raise ValueError("review_rounds 不能小于 0（0 表示单轮选择与作答、无复核）")
    if max_tree_steps is not None and max_tree_steps < 1:
        raise ValueError("max_tree_steps 至少为 1")

    doc = load_doc(out_dir, doc_id, tree_dir=tree_dir)
    nodes = doc["tree"]["nodes"]
    blocks = doc.get("blocks") or []
    nodes_by_id = node_map(nodes)
    blocks_by_id = block_map(blocks)
    doc_title = str(doc["meta"].get("title") or "")
    branch_budget = int(max_tree_steps) if max_tree_steps is not None else max(4, max_nodes * 3)

    warnings: list[str] = []
    trace: list[dict[str, Any]] = []
    visited: set[str] = set()
    stack: list[str] = []
    branch_calls = 0
    evidence_checks = 0
    evidence_pool: dict[str, dict[str, Any]] = {}
    route_rounds_total = 0
    route_review: dict[str, Any] = {"verdict": "uncertain", "feedback": ""}
    route_reason = ""
    last_outcome: dict[str, Any] | None = None
    saw_accepted_missing = False

    def warn(code: str) -> None:
        if code not in warnings:
            warnings.append(code)

    def snapshot(stop_reason: str) -> dict[str, Any]:
        return {
            "algorithm": "topdown_branch_backtracking_v1",
            "stop_reason": stop_reason,
            "max_nodes": max_nodes,
            "branch_width": branch_width,
            "max_tree_steps": branch_budget,
            "branch_selections": branch_calls,
            "evidence_checks": evidence_checks,
            "visited_node_ids": list(visited),
            "trace": list(trace),
        }

    def branch_event(parent_id: str | None, selection: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "branch_selection",
            "parent_id": parent_id,
            "candidate_ids": list(selection.get("candidate_ids") or []),
            "selected_node_ids": list(selection.get("node_ids") or []),
            "accepted": bool(selection.get("accepted")),
            "rounds": int(selection.get("rounds") or 0),
            "reason": str(selection.get("reason") or ""),
            "review": selection.get("review") or {},
            "history": list(selection.get("review_history") or []),
        }

    def push_siblings(candidate_ids: list[str], selected: list[str]) -> None:
        chosen = set(selected)
        fallback = [nid for nid in candidate_ids if nid not in chosen]
        # LIFO stack: fallbacks first, then selected in reverse so the first
        # selected child is popped next.  Unselected siblings remain available
        # for backtracking but are never visited before the chosen branches.
        for nid in reversed(fallback):
            stack.append(nid)
        for nid in reversed(selected):
            stack.append(nid)

    def refusal(answer: str, stop_reason: str, extra_warnings: list[str] | None = None) -> dict[str, Any]:
        if extra_warnings:
            for code in extra_warnings:
                warn(code)
        return {
            "doc_id": doc_id,
            "title": doc_title,
            "query": query,
            "answer": answer,
            "missing": True,
            "citations": [],
            "selected_nodes": [],
            "evidence_blocks": [],
            "route_reason": route_reason,
            "route_review": route_review,
            "route_rounds": route_rounds_total,
            "answer_review": (last_outcome or {}).get("answer_review") or {"verdict": "uncertain", "feedback": ""},
            "answer_accepted": False,
            "rejected_answer": (last_outcome or {}).get("rejected_answer"),
            "warnings": list(warnings),
            "tree_search": snapshot(stop_reason),
        }

    # ---- Top-down step 0: rank only the document root's direct children ----
    root_selection = choose_child_branches(
        client,
        doc,
        query,
        None,
        max_choices=branch_width,
        max_tokens=route_max_tokens,
        review_rounds=review_rounds,
    )
    branch_calls += 1
    trace.append(branch_event(None, root_selection))
    route_rounds_total += int(root_selection.get("rounds") or 0)
    route_review = root_selection.get("review") or route_review
    route_reason = str(root_selection.get("reason") or "")
    if not root_selection.get("accepted"):
        return refusal(
            "选定论文的顶层章节分支选择没有通过独立 AI 复核，无法继续导航。",
            "root_not_accepted",
            list(root_selection.get("warnings") or []) + ["no_route"],
        )
    if not root_selection.get("node_ids"):
        return refusal(
            "没有在选定论文的章节树中找到足以回答该追问的节点。",
            "root_empty",
            ["no_route"],
        )
    push_siblings(list(root_selection.get("candidate_ids") or []), list(root_selection.get("node_ids") or []))

    # ---- Top-down search: pop branch -> evidence if content -> push children ----
    while stack and evidence_checks < max_nodes:
        node_id = stack.pop()
        if node_id in visited:
            continue
        node = nodes_by_id.get(node_id)
        if node is None:
            continue
        visited.add(node_id)

        if node.get("block_ids"):
            evidence_checks += 1
            for block_id in node.get("block_ids") or []:
                block = blocks_by_id.get(str(block_id))
                if block is not None and str(block_id) not in evidence_pool:
                    evidence_pool[str(block_id)] = dict(block)
            pool = sorted(
                evidence_pool.values(), key=lambda item: int(item.get("order_index") or 0)
            )
            chosen_blocks = [dict(block) for block in pool]
            total_chars = sum(len(block.get("text") or "") for block in chosen_blocks)
            trimmed = False
            if total_chars > max_evidence_chars:
                trim_terms = _raw_query_terms(query)
                if expand_on_trim:
                    try:
                        trim_terms.extend(expand_query(client, query, max_tokens=min(8192, route_max_tokens)))
                    except Exception as exc:  # keyword trim is only a budget fallback
                        warn(f"trim_expand_failed:{type(exc).__name__}:{exc}")
                chosen_blocks = _trim_blocks(chosen_blocks, trim_terms, max_evidence_chars)
                trimmed = True
                warn("evidence_trimmed_to_budget")
            outcome = _answer_attempt(
                client,
                doc_title=doc_title,
                query=query,
                chosen_blocks=chosen_blocks,
                nodes_by_id=nodes_by_id,
                max_evidence_chars=max_evidence_chars,
                answer_max_tokens=answer_max_tokens,
                review_rounds=review_rounds,
                warnings=warnings,
            )
            last_outcome = outcome
            trace.append(
                {
                    "type": "evidence_check",
                    "node_id": node_id,
                    "attempt": evidence_checks,
                    "block_ids": [block["block_id"] for block in chosen_blocks],
                    "trimmed": trimmed,
                    "answer_accepted": bool(outcome["answer_accepted"]),
                    "missing": bool(outcome["missing"]),
                    "rounds": int(outcome["rounds"]),
                    "review": outcome["answer_review"],
                }
            )
            if outcome["answer_accepted"] and not outcome["missing"]:
                # ---- Build the final successful result ----
                valid_ids = {block["block_id"] for block in chosen_blocks}
                citations: list[dict[str, Any]] = []
                seen_citations: set[tuple[str, str]] = set()
                for item in outcome["raw_citations"]:
                    if not isinstance(item, dict):
                        continue
                    bid = str(item.get("block_id") or "").strip()
                    quote = str(item.get("quote") or "").strip()
                    if bid not in valid_ids:
                        warn(f"citation_block_not_selected:{bid}")
                        continue
                    block = blocks_by_id.get(bid) or next(
                        (b for b in chosen_blocks if b["block_id"] == bid), {}
                    )
                    quote_ok = _quote_in_text(quote, str(block.get("text") or ""))
                    if quote and not quote_ok:
                        warn(f"citation_quote_not_verbatim:{bid}")
                    key = (bid, quote)
                    if key in seen_citations:
                        continue
                    seen_citations.add(key)
                    citation_node = nodes_by_id.get(str(block.get("node_id") or ""), {})
                    citations.append(
                        {
                            "block_id": bid,
                            "section_path": citation_node.get("path") or [],
                            "quote": quote,
                            "quote_ok": quote_ok,
                        }
                    )
                # Deterministic citation gate: an accepted review is not enough
                # if the answer has no verbatim-verifiable citation.  Without
                # this, an accepted answer with fabricated/empty citations was
                # returned with answer_accepted=True (only a warning recorded).
                citation_gate_ok = bool(citations) and all(
                    bool(item.get("quote_ok")) for item in citations
                )
                if not citation_gate_ok:
                    return refusal(
                        "程序引文校验未通过，不能把这个候选作为正式答案。",
                        "citation_gate_failed",
                        ["citation_gate_failed"],
                    )
                selected_ids: list[str] = []
                for block in chosen_blocks:
                    selected_id = str(block.get("node_id") or "")
                    if selected_id and selected_id not in selected_ids:
                        selected_ids.append(selected_id)
                selected_meta = [
                    {
                        "node_id": selected_id,
                        "path": nodes_by_id.get(selected_id, {}).get("path")
                        or [nodes_by_id.get(selected_id, {}).get("heading", "")],
                        "gist": nodes_by_id.get(selected_id, {}).get("gist") or "",
                    }
                    for selected_id in selected_ids
                ]
                evidence_blocks = []
                for block in chosen_blocks:
                    block_node = nodes_by_id.get(str(block.get("node_id") or ""), {})
                    evidence_blocks.append(
                        {
                            "block_id": block["block_id"],
                            "node_id": block.get("node_id") or "",
                            "section_path": block_node.get("path") or [],
                            "kind": block.get("kind") or "",
                            "text": block.get("text") or "",
                            "partial": bool(block.get("partial")),
                        }
                    )
                return {
                    "doc_id": doc_id,
                    "title": doc_title,
                    "query": query,
                    "answer": outcome["answer"],
                    "missing": False,
                    "citations": citations,
                    "selected_nodes": selected_meta,
                    "evidence_blocks": evidence_blocks,
                    "route_reason": route_reason,
                    "route_review": route_review,
                    "route_rounds": route_rounds_total,
                    "answer_review": outcome["answer_review"],
                    "answer_accepted": True,
                    "rejected_answer": outcome["rejected_answer"],
                    "warnings": list(warnings),
                    "tree_search": snapshot("answered"),
                }
            if outcome["answer_accepted"] and outcome["missing"]:
                saw_accepted_missing = True

        children = [str(cid) for cid in (node.get("children") or []) if str(cid) in nodes_by_id]
        if children and branch_calls < branch_budget:
            selection = choose_child_branches(
                client,
                doc,
                query,
                node_id,
                max_choices=branch_width,
                max_tokens=route_max_tokens,
                review_rounds=review_rounds,
            )
            branch_calls += 1
            trace.append(branch_event(node_id, selection))
            route_rounds_total += int(selection.get("rounds") or 0)
            if selection.get("accepted") and selection.get("node_ids"):
                route_review = selection.get("review") or route_review
                route_reason = str(selection.get("reason") or "")
                push_siblings(
                    list(selection.get("candidate_ids") or []),
                    list(selection.get("node_ids") or []),
                )
        elif children:
            warn("tree_step_budget_exhausted")

    if evidence_checks >= max_nodes:
        stop_reason = "node_budget_exhausted"
    elif saw_accepted_missing and not stack:
        stop_reason = "evidence_insufficient"
    else:
        stop_reason = "stack_exhausted"
    return refusal(
        "按章节树逐层检索后，没有找到足以回答该追问的证据。",
        stop_reason,
        ["no_accepted_answer"],
    )


__all__ = ["expand_query", "follow_up", "initial_search", "load_doc", "choose_child_branches"]
