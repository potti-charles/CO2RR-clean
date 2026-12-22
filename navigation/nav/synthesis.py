"""Cross-paper, evidence-grounded answer synthesis.

This is the answer stage on top of the structures already built for navigation:

    need/label three-valued filter + guidance-summary initial search
        -> top candidate papers
        -> for each paper: chapter-tree top-down branch selection (each choice
           independently reviewed) -> original blocks (same branch/gist/block
           mechanism as follow_up, WITHOUT dumping whole papers)
        -> one review-style synthesis answer with inline [1] [2] citations
        -> independent AI review against the same evidence (retry/revise)

Nothing here reads a whole paper into one prompt: evidence always comes from
the chapter tree's blocks selected by the reviewed top-down procedure.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import prompts
from .llm import call_json
from .query import _normalize_review, _quote_in_text, _trim_blocks, choose_child_branches
from .store import load_doc
from .tree import block_map, node_map

SYNTHESIS_PROMPT_NAMES = ("answer_synthesis", "answer_synthesis_review")
_MARKER_RE = re.compile(r"\[(\d+)\]")


def synthesis_prompt_version() -> str:
    digest = hashlib.sha256()
    for name in SYNTHESIS_PROMPT_NAMES:
        path = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _dedupe_warning(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def citation_gate_problems(candidate: dict[str, Any] | None) -> list[str]:
    """Non-negotiable program checks for an otherwise accepted answer.

    A model reviewer accepting an answer is not enough: a non-missing answer
    must carry at least one verbatim-verified citation and every inline
    reference marker must resolve to a valid citation.  These are deterministic
    facts computed before the reviewer sees the candidate.
    """

    if not candidate or candidate.get("missing"):
        return []
    problems: list[str] = []
    citations = candidate.get("citations") or []
    if not citations:
        problems.append("no_valid_citations")
    if any(not bool(item.get("quote_ok")) for item in citations):
        problems.append("citation_quote_not_verified")
    cited_refs = {item.get("ref") for item in citations}
    used_refs = list(candidate.get("used_refs") or [])
    if not used_refs:
        problems.append("no_inline_citation_markers")
    for ref in used_refs:
        if ref not in cited_refs:
            problems.append(f"no_valid_citation_for_ref:{ref}")
    return problems


def _section_path(block: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> list[str]:
    node = nodes_by_id.get(str(block.get("node_id") or ""), {})
    path = node.get("path") or [node.get("heading") or ""]
    return [str(item) for item in path if str(item).strip()]


def _push_with_fallbacks(stack: list[str], candidate_ids: list[str], selected_ids: list[str]) -> None:
    """Same LIFO order as follow_up: selected branches first, then unselected siblings."""

    chosen = set(selected_ids)
    for node_id in reversed(candidate_ids):
        if node_id not in chosen:
            stack.append(node_id)
    for node_id in reversed(selected_ids):
        stack.append(node_id)


def collect_doc_evidence(
    doc: dict[str, Any],
    query: str,
    *,
    client: Any,
    max_nodes: int = 5,
    branch_width: int = 2,
    max_chars: int = 32000,
    review_rounds: int = 2,
    route_max_tokens: int = 8192,
    max_tree_steps: int | None = None,
) -> dict[str, Any]:
    """Collect original evidence blocks along one paper's chapter tree.

    This reuses the branch-selection mechanism from follow_up.  With
    ``review_rounds=0`` each branch selection is one routing call with no
    reviewer.  Unlike follow_up it does NOT stop at the first answerable
    content node: it walks the selected branches in order until the evidence
    budget is used, so a synthesis answer can draw on multiple sections of
    the paper (e.g. Introduction overview + Results and discussion details).
    """

    if max_nodes < 1:
        raise ValueError("max_nodes 至少为 1")
    if branch_width < 1:
        raise ValueError("branch_width 至少为 1")
    if review_rounds < 0:
        raise ValueError("review_rounds 不能小于 0（0 表示单轮分支选择、无复核）")

    nodes = doc.get("tree", {}).get("nodes") or []
    nodes_by_id = node_map(nodes)
    blocks_by_id = block_map(doc.get("blocks") or [])
    title = str((doc.get("meta") or {}).get("title") or "")
    doc_id = str((doc.get("meta") or {}).get("doc_id") or "")
    budget = int(max_tree_steps) if max_tree_steps is not None else max(4, max_nodes * 4)

    warnings: list[str] = []
    trace: list[dict[str, Any]] = []
    visited: set[str] = set()
    evidence_pool: dict[str, dict[str, Any]] = {}
    stack: list[str] = []
    branch_calls = 0
    content_nodes = 0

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
    trace.append(
        {
            "parent_id": None,
            "candidate_ids": list(root_selection.get("candidate_ids") or []),
            "selected_node_ids": list(root_selection.get("node_ids") or []),
            "accepted": bool(root_selection.get("accepted")),
            "rounds": int(root_selection.get("rounds") or 0),
            "review": root_selection.get("review") or {},
        }
    )
    if root_selection.get("accepted") and root_selection.get("node_ids"):
        _push_with_fallbacks(
            stack,
            list(root_selection.get("candidate_ids") or []),
            list(root_selection.get("node_ids") or []),
        )
    elif root_selection.get("accepted"):
        # Reviewer accepted an EMPTY selection.  Treat it as "no relevant
        # branch", never as "all candidates are fallbacks".
        _dedupe_warning(warnings, "root_branch_empty_selection")
    else:
        _dedupe_warning(warnings, "root_branch_not_accepted")

    while stack and content_nodes < max_nodes and branch_calls < budget:
        node_id = stack.pop()
        if node_id in visited:
            continue
        node = nodes_by_id.get(node_id)
        if node is None:
            continue
        visited.add(node_id)

        if node.get("block_ids"):
            content_nodes += 1
            for block_id in node.get("block_ids") or []:
                block = blocks_by_id.get(str(block_id))
                if block is not None and str(block_id) not in evidence_pool:
                    evidence_pool[str(block_id)] = dict(block)

        child_ids = [str(x) for x in (node.get("children") or []) if str(x) in nodes_by_id]
        if child_ids and branch_calls < budget and content_nodes < max_nodes:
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
            trace.append(
                {
                    "parent_id": node_id,
                    "candidate_ids": list(selection.get("candidate_ids") or []),
                    "selected_node_ids": list(selection.get("node_ids") or []),
                    "accepted": bool(selection.get("accepted")),
                    "rounds": int(selection.get("rounds") or 0),
                    "review": selection.get("review") or {},
                }
            )
            if selection.get("accepted") and selection.get("node_ids"):
                _push_with_fallbacks(
                    stack,
                    list(selection.get("candidate_ids") or []),
                    list(selection.get("node_ids") or []),
                )
            elif selection.get("accepted"):
                _dedupe_warning(warnings, f"branch_empty_selection:{node_id}")
            else:
                _dedupe_warning(warnings, f"branch_not_accepted:{node_id}")

    blocks = sorted(evidence_pool.values(), key=lambda b: int(b.get("order_index") or 0))
    total_chars = sum(len(str(b.get("text") or "")) for b in blocks)
    if total_chars > max_chars:
        terms = [part for part in re.split(r"[\s,，。；;:：、?？!！()（）]+", query) if part.strip()]
        blocks = _trim_blocks(blocks, terms, max_chars)
        _dedupe_warning(warnings, "evidence_trimmed_to_budget")
    if not blocks:
        _dedupe_warning(warnings, "no_evidence_blocks_collected")

    enriched: list[dict[str, Any]] = []
    for block in blocks:
        enriched.append(
            {
                "doc_id": doc_id,
                "block_id": str(block.get("block_id") or ""),
                "node_id": str(block.get("node_id") or ""),
                "kind": str(block.get("kind") or ""),
                "section_path": _section_path(block, nodes_by_id),
                "text": str(block.get("text") or ""),
                "partial": bool(block.get("partial")),
            }
        )
    return {
        "doc_id": doc_id,
        "title": title,
        "evidence_blocks": enriched,
        "selected_node_ids": sorted(visited),
        "content_nodes": content_nodes,
        "branch_calls": branch_calls,
        "trace": trace,
        "warnings": warnings,
    }


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EN_PUNCT_RE = re.compile(r"[\u3000-\u303f\uff00-\uffef]")


def english_only_evidence(text: str) -> str:
    """English view of a block for prompts (no Chinese captions/proofreading notes).

    The original block (used for verbatim quote validation) is never mutated.
    Lines that are predominantly Chinese are dropped; mixed lines keep only
    their English part.  This also prevents the translation gateway from
    translating evidence text, which would make quotes fail verbatim checks.
    """

    if not _CJK_RE.search(text or ""):
        return text
    out: list[str] = []
    for line in text.splitlines():
        if not _CJK_RE.search(line):
            out.append(line)
            continue
        cjk = len(_CJK_RE.findall(line))
        latin = len(re.findall(r"[A-Za-z]", line))
        if latin >= 15 and cjk <= 0.2 * (cjk + latin):
            cleaned = _CJK_RE.sub(" ", line)
            cleaned = _EN_PUNCT_RE.sub(" ", cleaned)
            cleaned = re.sub(r"\*\*\s*\*\*", "", cleaned)
            cleaned = " ".join(cleaned.split())
            if len(re.findall(r"[A-Za-z]", cleaned)) >= 15:
                out.append(cleaned)
        # otherwise drop the predominantly-Chinese line
    return "\n".join(out).strip()


def _with_hint(query: str, hint: str = "") -> str:
    hint = (hint or "").strip()
    if not hint:
        return query
    return query + "\n\n【用户检索指引（只约束检索，不是事实证据）】\n" + hint


def _format_evidence(sources: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for source in sources:
        ref = source["ref"]
        lines.append(f"===== [{ref}] 《{source['title']}》  doc_id: {source['doc_id']} =====")
        for block in source["evidence_blocks"]:
            path = " > ".join(block.get("section_path") or [])
            partial = "（块已按预算截断）" if block.get("partial") else ""
            lines.append(
                f"--- block_id: {block['block_id']} | 章节: {path} | 类型: {block.get('kind', '')}{partial} ---"
            )
            lines.append(english_only_evidence(block.get("text") or ""))
            lines.append("")
    return "\n".join(lines).strip()


def _evidence_digest(blocks: list[dict[str, Any]], *, max_block_chars: int = 700, max_total: int = 14000) -> str:
    lines: list[str] = []
    for block in blocks:
        text = english_only_evidence(block.get("text") or "")
        path = " > ".join(block.get("section_path") or [])
        lines.append(f"[{block.get('block_id', '')}] {path} | {block.get('kind', '')}\n{text[:max_block_chars]}")
    joined = "\n\n".join(lines)
    return joined[:max_total]


def deep_collect_doc_evidence(
    doc: dict[str, Any],
    query: str,
    *,
    client: Any,
    hint: str = "",
    evidence_rounds: int = 2,
    nodes_per_round: int = 2,
    branch_width: int = 2,
    max_chars: int = 32000,
    review_rounds: int = 2,
    route_max_tokens: int = 8192,
    max_tree_steps: int | None = None,
) -> dict[str, Any]:
    """Bounded 'read → reflect on gaps → route again' evidence loop.

    Uses the existing reviewed top-down tree collector for each round, then an
    evidence_plan LLM call (DeepSeek directly, or Claude through the language
    gateway in hybrid mode) decides whether evidence is sufficient and what to
    look for next.  Stops early when sufficient; respects the round budget.
    """

    if evidence_rounds < 1:
        raise ValueError("evidence_rounds 至少为 1")
    base_query = _with_hint(query, hint)
    all_blocks: dict[str, dict[str, Any]] = {}
    selected_nodes: set[str] = set()
    warnings: list[str] = []
    round_trace: list[dict[str, Any]] = []
    plan_trace: list[dict[str, Any]] = []
    branch_calls = 0
    content_nodes = 0
    focus = ""
    rounds = 0

    for rnd in range(1, evidence_rounds + 1):
        rounds = rnd
        round_query = base_query
        if focus:
            round_query += "\n\n上一轮反思后下一步检索重点：\n" + focus
        collected = collect_doc_evidence(
            doc,
            round_query,
            client=client,
            max_nodes=nodes_per_round,
            branch_width=branch_width,
            max_chars=max_chars,
            review_rounds=review_rounds,
            route_max_tokens=route_max_tokens,
            max_tree_steps=max_tree_steps,
        )
        branch_calls += int(collected.get("branch_calls") or 0)
        content_nodes += int(collected.get("content_nodes") or 0)
        selected_nodes.update(collected.get("selected_node_ids") or [])
        for code in collected.get("warnings") or []:
            _dedupe_warning(warnings, code)
        new_blocks = []
        for block in collected.get("evidence_blocks") or []:
            key = str(block.get("block_id") or "")
            if key and key not in all_blocks:
                all_blocks[key] = block
                new_blocks.append(block)
        round_trace.append(
            {
                "round": rnd,
                "round_query": round_query,
                "content_nodes": collected.get("content_nodes", 0),
                "branch_calls": collected.get("branch_calls", 0),
                "new_block_ids": [b.get("block_id") for b in new_blocks],
                "selected_node_ids": collected.get("selected_node_ids") or [],
            }
        )
        if rnd >= evidence_rounds:
            break
        if not all_blocks:
            break
        digest = _evidence_digest(list(all_blocks.values()))
        prompt = prompts.render(
            "evidence_plan",
            QUERY=query,
            HINT=(hint or "（无）"),
            EVIDENCE=digest,
            ROUND=str(rnd),
            MAX_ROUNDS=str(evidence_rounds),
            BUDGET_LEFT=str(max(0, evidence_rounds - rnd)),
        )
        try:
            plan = call_json(client, prompt, max_tokens=4096)
        except Exception as exc:
            _dedupe_warning(warnings, f"evidence_plan_failed:{type(exc).__name__}")
            plan_trace.append({"round": rnd, "error": f"{type(exc).__name__}: {exc}"})
            break
        missing = [str(x).strip() for x in (plan.get("missing") or []) if str(x).strip()]
        next_focus = " ".join(str(plan.get("next_focus") or "").split()).strip()
        sufficient = bool(plan.get("sufficient"))
        plan_trace.append(
            {
                "round": rnd,
                "sufficient": sufficient,
                "missing": missing[:8],
                "next_focus": next_focus,
                "reason": str(plan.get("reason") or ""),
            }
        )
        if sufficient:
            break
        if not new_blocks:
            break
        if not next_focus and not missing:
            break
        focus = next_focus or "；".join(missing)

    blocks = list(all_blocks.values())
    total_chars = sum(len(str(b.get("text") or "")) for b in blocks)
    if total_chars > max_chars:
        blocks = _trim_blocks(blocks, re.split(r"[\s,，。；;:：、?？!！()（）]+", query), max_chars)
        _dedupe_warning(warnings, "evidence_trimmed_to_budget")
    return {
        "doc_id": collected.get("doc_id") or "",
        "title": collected.get("title") or "",
        "evidence_blocks": blocks,
        "selected_node_ids": sorted(selected_nodes),
        "content_nodes": content_nodes,
        "branch_calls": branch_calls,
        "trace": round_trace,
        "plan_trace": plan_trace,
        "evidence_rounds": rounds,
        "warnings": warnings,
    }


def _review_candidate(candidate: dict[str, Any], dropped: int) -> dict[str, Any]:
    return {
        "answer": candidate["answer"],
        "citations": [
            {
                "ref": item["ref"],
                "doc_id": item["doc_id"],
                "block_id": item["block_id"],
                "quote": item["quote"],
            }
            for item in candidate["citations"]
        ],
        "missing": bool(candidate.get("missing")),
        "program_validation": {
            "valid_verbatim_citations": len(candidate["citations"]),
            "dropped_invalid_citations": dropped,
        },
    }


def _normalize_synthesis_candidate(
    obj: Any,
    sources_by_ref: dict[int, dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("answer_synthesis 输出不是 JSON 对象")
    answer = str(obj.get("answer") or "").strip()
    if not answer:
        raise ValueError("answer_synthesis 缺少 answer")
    raw_citations = obj.get("citations") or []
    if not isinstance(raw_citations, list):
        raise ValueError("answer_synthesis 的 citations 不是数组")
    citations: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()
    dropped = 0
    for raw in raw_citations:
        if not isinstance(raw, dict):
            dropped += 1
            continue
        try:
            ref = int(str(raw.get("ref")).strip())
        except (TypeError, ValueError):
            ref = -1
        source = sources_by_ref.get(ref)
        if source is None:
            dropped += 1
            _dedupe_warning(warnings, "invalid_citation_ref_dropped")
            continue
        doc_id = str(raw.get("doc_id") or "").strip() or source["doc_id"]
        if doc_id != source["doc_id"]:
            dropped += 1
            _dedupe_warning(warnings, "citation_doc_mismatch_dropped")
            continue
        block_id = str(raw.get("block_id") or "").strip()
        block = source["blocks_by_id"].get(block_id)
        if block is None:
            dropped += 1
            _dedupe_warning(warnings, "citation_block_not_in_evidence_dropped")
            continue
        quote = str(raw.get("quote") or "").strip()
        if not quote or not _quote_in_text(quote, block.get("text") or ""):
            dropped += 1
            _dedupe_warning(warnings, "citation_quote_not_verbatim_dropped")
            continue
        key = (ref, block_id, quote)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "ref": ref,
                "doc_id": doc_id,
                "title": source["title"],
                "block_id": block_id,
                "section_path": list(block.get("section_path") or []),
                "quote": quote,
                "quote_ok": True,
            }
        )
    missing = bool(obj.get("missing", False))
    used_refs = sorted({int(m.group(1)) for m in _MARKER_RE.finditer(answer)})
    for ref in used_refs:
        if ref not in sources_by_ref:
            _dedupe_warning(warnings, "answer_marker_ref_not_in_sources")
        elif not any(item["ref"] == ref for item in citations):
            _dedupe_warning(warnings, f"no_valid_citation_for_ref:{ref}")
    if not used_refs and not missing:
        _dedupe_warning(warnings, "no_inline_citation_markers")
    return {
        "answer": answer,
        "citations": citations,
        "missing": missing,
        "used_refs": used_refs,
        "dropped_citations": dropped,
    }


def _source_public(source: dict[str, Any], used_refs: list[int]) -> dict[str, Any]:
    return {
        "ref": source["ref"],
        "doc_id": source["doc_id"],
        "title": source["title"],
        "used": source["ref"] in used_refs,
        "evidence_node_ids": list(source["evidence_node_ids"]),
        "evidence_block_ids": [b["block_id"] for b in source["evidence_blocks"]],
        "branch_calls": int(source["branch_calls"]),
        "warnings": list(source["warnings"]),
    }


def synthesize_answer(
    out_dir: str | Path,
    query: str,
    candidate_results: list[dict[str, Any]],
    *,
    client: Any,
    max_papers: int = 3,
    max_nodes_per_paper: int = 5,
    branch_width: int = 2,
    review_rounds: int = 2,
    route_max_tokens: int = 8192,
    answer_max_tokens: int = 8192,
    max_evidence_chars: int = 64000,
    max_tree_steps: int | None = None,
    outline: str | None = None,
    hint: str = "",
    evidence_rounds: int = 1,
) -> dict[str, Any]:
    """Synthesize a cited, review-style answer from top candidate papers.

    ``candidate_results`` is the ``results`` list from ``ask_library``'s
    initial search (only its first ``max_papers`` entries are considered).
    Candidates' guidance summaries selected them; the answer's facts come only
    from original blocks collected through each paper's chapter tree.
    """

    if review_rounds < 1:
        raise ValueError("review_rounds 至少为 1：综合回答必须经过独立 AI 复核")
    prompt_query = _with_hint(query, hint)
    candidates = [item for item in (candidate_results or []) if isinstance(item, dict)][: max(1, int(max_papers))]
    warnings: list[str] = []
    sources: list[dict[str, Any]] = []
    all_evidence: list[dict[str, Any]] = []
    documents_trace: list[dict[str, Any]] = []
    per_doc_evidence_cap = max(4000, int(max_evidence_chars // max(1, len(candidates))))

    for item in candidates:
        doc_id = str(item.get("doc_id") or "")
        if not doc_id:
            continue
        try:
            doc = load_doc(out_dir, doc_id)
        except Exception as exc:  # isolate one broken paper; do not lose the others
            _dedupe_warning(warnings, f"load_doc_failed:{doc_id}:{type(exc).__name__}")
            documents_trace.append({"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        try:
            collected = deep_collect_doc_evidence(
                doc,
                query,
                client=client,
                hint=hint,
                evidence_rounds=evidence_rounds,
                nodes_per_round=max(1, max_nodes_per_paper // max(1, int(evidence_rounds))),
                branch_width=branch_width,
                max_chars=per_doc_evidence_cap,
                review_rounds=review_rounds,
                route_max_tokens=route_max_tokens,
                max_tree_steps=max_tree_steps,
            )
        except Exception as exc:
            _dedupe_warning(warnings, f"evidence_collect_failed:{doc_id}:{type(exc).__name__}")
            documents_trace.append({"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        for code in collected.get("warnings") or []:
            _dedupe_warning(warnings, f"{doc_id}:{code}")
        documents_trace.append(
            {
                "doc_id": doc_id,
                "title": collected["title"],
                "content_nodes": collected["content_nodes"],
                "branch_calls": collected["branch_calls"],
                "evidence_block_count": len(collected["evidence_blocks"]),
                "evidence_rounds": collected.get("evidence_rounds", 1),
                "plan_trace": collected.get("plan_trace") or [],
                "warnings": collected["warnings"],
            }
        )
        if not collected["evidence_blocks"]:
            continue
        ref = len(sources) + 1
        source = {
            "ref": ref,
            "doc_id": doc_id,
            "title": collected["title"] or str(item.get("title") or doc_id),
            "evidence_blocks": collected["evidence_blocks"],
            "evidence_node_ids": collected["selected_node_ids"],
            "branch_calls": collected["branch_calls"],
            "warnings": collected["warnings"],
        }
        source["blocks_by_id"] = {b["block_id"]: b for b in collected["evidence_blocks"]}
        sources.append(source)
        all_evidence.extend({"ref": ref, **block} for block in collected["evidence_blocks"])

    if not sources:
        return {
            "query": query,
            "answer": "没有检索到足够的原文证据来回答这个问题。",
            "missing": True,
            "answer_accepted": False,
            "answer_review": {"verdict": "uncertain", "feedback": ""},
            "rounds": 0,
            "citations": [],
            "sources": [],
            "used_refs": [],
            "evidence_blocks": [],
            "evidence_chars": 0,
            "warnings": warnings or ["no_evidence"],
            "documents_trace": documents_trace,
            "candidate_count": len(candidates),
            "model": str(getattr(client, "model", "") or ""),
            "prompt_version": synthesis_prompt_version(),
        }

    evidence_text = _format_evidence(sources)
    if len(evidence_text) > max_evidence_chars:
        # Last-resort cap: keep whole blocks in order, never cut a quote mid-way.
        kept: list[dict[str, Any]] = []
        used = 0
        for block in all_evidence:
            cost = len(block.get("text") or "") + 180
            if used + cost > max_evidence_chars and kept:
                break
            kept.append(block)
            used += cost
        all_evidence = kept
        # Rebuild the sources' block lists from what survived.
        for source in sources:
            source["evidence_blocks"] = [b for b in source["evidence_blocks"] if any(
                e.get("ref") == source["ref"] and e.get("block_id") == b["block_id"] for e in kept
            )]
            source["blocks_by_id"] = {b["block_id"]: b for b in source["evidence_blocks"]}
        sources = [s for s in sources if s["evidence_blocks"]]
        evidence_text = _format_evidence(sources)
        _dedupe_warning(warnings, "synthesis_evidence_trimmed_to_budget")

    sources_by_ref = {source["ref"]: source for source in sources}
    if not sources:
        return {
            "query": query,
            "answer": "证据超出预算，未能整理出可用的原文证据。",
            "missing": True,
            "answer_accepted": False,
            "answer_review": {"verdict": "uncertain", "feedback": ""},
            "rounds": 0,
            "citations": [],
            "sources": [],
            "used_refs": [],
            "evidence_blocks": [],
            "evidence_chars": 0,
            "warnings": warnings,
            "documents_trace": documents_trace,
            "candidate_count": len(candidates),
            "model": str(getattr(client, "model", "") or ""),
            "prompt_version": synthesis_prompt_version(),
        }

    feedback = ""
    history: list[dict[str, Any]] = []
    candidate: dict[str, Any] | None = None
    last_review: dict[str, Any] = {"verdict": "uncertain", "feedback": ""}
    rounds = 0
    for attempt in range(1, review_rounds + 1):
        rounds = attempt
        prompt = prompts.render(
            "answer_synthesis",
            QUERY=prompt_query,
            EVIDENCE=evidence_text,
            OUTLINE=outline or "无（直接根据原文证据回答）",
            REVIEW_FEEDBACK=feedback or "无（首轮作答）",
        )
        raw_obj = call_json(client, prompt, max_tokens=answer_max_tokens)
        candidate = _normalize_synthesis_candidate(raw_obj, sources_by_ref, warnings)
        review_obj = _review_candidate(candidate, int(candidate.get("dropped_citations") or 0))
        review_prompt = prompts.render(
            "answer_synthesis_review",
            QUERY=prompt_query,
            EVIDENCE=evidence_text,
            ANSWER_JSON=json.dumps(review_obj, ensure_ascii=False, indent=2),
        )
        raw_review = call_json(client, review_prompt, max_tokens=answer_max_tokens)
        last_review = _normalize_review(raw_review)
        if isinstance(raw_review, dict) and isinstance(raw_review.get("problems"), list):
            last_review["problems"] = raw_review["problems"]
        history.append(
            {
                "round": attempt,
                "candidate": review_obj,
                "review": last_review,
            }
        )
        if last_review["verdict"] == "accept":
            break
        if last_review["verdict"] == "reject":
            break
        feedback = json.dumps(
            {"previous_answer": review_obj, "independent_review": last_review},
            ensure_ascii=False,
            indent=2,
        )

    accepted_review = last_review.get("verdict") == "accept"
    gate_problems = citation_gate_problems(candidate) if accepted_review else []
    for code in gate_problems:
        _dedupe_warning(warnings, f"answer_rejected_by_program:{code}")
    accepted = bool(
        accepted_review and candidate is not None and not candidate.get("missing") and not gate_problems
    )
    rejected_answer: dict[str, Any] | None = None
    if accepted:
        answer_text = candidate["answer"]
        citations = candidate["citations"]
        used_refs = candidate["used_refs"]
        missing = False
    elif accepted_review and candidate is not None and (candidate.get("missing") or gate_problems):
        answer_text = candidate["answer"]
        if gate_problems:
            answer_text = "独立复核通过，但程序引文校验未通过，不能把这个候选作为正式答案。"
        citations = []
        used_refs = []
        missing = True
        if gate_problems:
            rejected_answer = {
                "answer": candidate["answer"],
                "citations": candidate["citations"],
                "missing": candidate["missing"],
            }
    else:
        answer_text = "独立复核未接受当前回答，不能把未核实内容作为确定答案。"
        citations = []
        used_refs = []
        missing = True
        if candidate is not None:
            rejected_answer = {
                "answer": candidate["answer"],
                "citations": candidate["citations"],
                "missing": candidate["missing"],
            }

    public_sources = [_source_public(source, used_refs) for source in sources]
    return {
        "query": query,
        "answer": answer_text,
        "missing": missing,
        "answer_accepted": accepted,
        "answer_review": last_review,
        "rounds": rounds,
        "citations": citations,
        "sources": public_sources,
        "used_refs": used_refs,
        "evidence_blocks": all_evidence if accepted else [],
        "evidence_chars": len(evidence_text),
        "warnings": warnings,
        "history": history,
        "rejected_answer": rejected_answer,
        "documents_trace": documents_trace,
        "candidate_count": len(candidates),
        "model": str(getattr(client, "model", "") or ""),
        "prompt_version": synthesis_prompt_version(),
    }
