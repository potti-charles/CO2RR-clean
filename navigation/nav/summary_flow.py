"""Guidance-level synthesis with on-demand evidence backtracking.

Main-answer flow:
  all relevant papers' guidance
    -> one cross-paper synthesis draft (with [n] references)
    -> the same AI lists the claims/questions that need checking
    -> check the guidance it was given first
    -> only unresolved requests: targeted chapter-tree evidence lookup
    -> one revision pass based on the check outcomes

There is no independent reviewer role and no blanket evidence collection before
writing the summary.  Tree retrieval is used only for a specific claim/question.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import prompts
from .llm import call_json
from .mapreduce import _guidance_text
from .quoteverify import quote_in_text_normalized
from .semantic_flow import label_constraints_text
from .store import load_doc
from .synthesis import collect_doc_evidence

PIPELINE = "guidance_all_synthesis_selfcheck_v1"
MAX_SYNTHESIS_CHARS = 1_800_000
DEFAULT_MAX_REQUESTS = 5
DEFAULT_MAX_TREE_DOCS = 4
DEFAULT_MAX_TREE_NODES = 2
DEFAULT_MAX_TREE_CHARS = 6000
_CHECK_STATUSES = {"supported", "contradicted", "unclear"}
_STATUS_VERDICTS = {"supported", "contradicted", "unclear"}


def summary_prompt_version() -> str:
    digest = hashlib.sha256()
    for name in ("guidance_synthesis", "summary_claim_check", "summary_revise"):
        path = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _refuse(query: str, candidate_count: int, warnings: list[str], message: str) -> dict[str, Any]:
    return {
        "query": query,
        "answer": message,
        "missing": True,
        "answer_accepted": False,
        "citations": [],
        "sources": [],
        "used_refs": [],
        "evidence_blocks": [],
        "evidence_chars": 0,
        "evidence_checks": [],
        "draft_answer": "",
        "warnings": warnings,
        "candidate_count": candidate_count,
        "pipeline": PIPELINE,
        "verification": {
            "requests": 0, "guidance_supported": 0, "tree_supported": 0,
            "contradicted": 0, "unclear": 0,
        },
    }


def _clean(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit].strip()


def _paper_text(ref: int, candidate: dict[str, Any]) -> str:
    decision = str(candidate.get("screen_decision") or "")
    reason = _clean(candidate.get("screen_reason"), 400)
    lines = [f"[{ref}] {_guidance_text(candidate)}"]
    if decision:
        lines.append("筛选回执：" + decision + (" — " + reason if reason else ""))
    return "\n".join(lines)


def _format_tree_sources(blocks: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for block in blocks:
        path = " > ".join(str(x) for x in (block.get("section_path") or []))
        lines.append(
            f"[ref {block['ref']} | block_id: {block['block_id']} | 章节: {path} | 类型: {block.get('kind', '')}]\n"
            + str(block.get("text") or "")
        )
    return "\n\n".join(lines).strip()


def _valid_markers(answer: str, count: int) -> tuple[list[int], list[int]]:
    valid: list[int] = []
    invalid: list[int] = []
    for raw in re.findall(r"\[(\d+)\]", answer or ""):
        number = int(raw)
        if 1 <= number <= count:
            if number not in valid:
                valid.append(number)
        elif number not in invalid:
            invalid.append(number)
    return valid, invalid


def _normalize_draft(
    obj: Any, *, count: int, max_requests: int, warnings: list[str]
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("guidance_synthesis 输出不是 JSON 对象")
    answer = str(obj.get("answer") or "").strip()
    if not answer:
        raise ValueError("guidance_synthesis 缺少 answer")
    raw_requests = obj.get("evidence_requests") or []
    if not isinstance(raw_requests, list):
        raw_requests = []
        warnings.append("evidence_requests_not_list")
    valid: list[dict[str, Any]] = []
    discarded = 0
    for raw in raw_requests:
        if not isinstance(raw, dict):
            discarded += 1
            continue
        claim = _clean(raw.get("claim"), 500)
        question = _clean(raw.get("question"), 500)
        if not claim and not question:
            discarded += 1
            continue
        claim = claim or question
        question = question or claim
        refs: list[int] = []
        for item in raw.get("refs") or []:
            try:
                number = int(item)
            except (TypeError, ValueError):
                continue
            if 1 <= number <= count and number not in refs:
                refs.append(number)
        if not refs:
            discarded += 1
            continue
        valid.append({"claim": claim, "question": question, "refs": refs})
    if len(valid) > max_requests:
        discarded += len(valid) - max_requests
        valid = valid[:max_requests]
    if discarded:
        warnings.append(f"evidence_requests_discarded:{discarded}")
    for number, request in enumerate(valid, start=1):
        request["request_id"] = number
    return {"answer": answer, "requests": valid}


def _check_claim(
    client: Any,
    *,
    query: str,
    claim: str,
    question: str,
    source_kind: str,
    sources: str,
) -> dict[str, Any]:
    prompt = prompts.render(
        "summary_claim_check",
        QUERY=query,
        CLAIM=claim,
        QUESTION=question,
        SOURCE_KIND=source_kind,
        SOURCES=sources,
    )
    try:
        obj = call_json(client, prompt, max_tokens=4096)
    except Exception as exc:
        return {
            "status": "unclear", "quote": "", "source_ref": None, "block_id": "",
            "note": f"check_call_failed:{type(exc).__name__}: {exc}"[:500],
        }
    if not isinstance(obj, dict):
        obj = {}
    status = str(obj.get("status") or "").strip().lower()
    if status not in _CHECK_STATUSES:
        status = "unclear"
    return {
        "status": status,
        "quote": str(obj.get("quote") or "").strip(),
        "source_ref": obj.get("source_ref"),
        "block_id": str(obj.get("block_id") or "").strip(),
        "note": _clean(obj.get("note"), 500),
    }


def _locate_guidance_quote(
    quote: str, source_texts: dict[int, str]
) -> tuple[int | None, bool]:
    if not quote:
        return None, False
    for ref, text in source_texts.items():
        if quote_in_text_normalized(quote, text):
            return ref, True
    return None, False


def _locate_tree_quote(
    quote: str, blocks: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, bool]:
    if not quote:
        return None, False
    for block in blocks:
        if quote_in_text_normalized(quote, block.get("text") or ""):
            return block, True
    return None, False


def synthesize_from_guidance(
    out_dir: str | Path,
    query: str,
    candidates: list[dict[str, Any]],
    *,
    client: Any,
    hint: str = "",
    label_filters: list[tuple[str, str]] | None = None,
    normalized_question: str = "",
    history_text: str = "",
    max_evidence_requests: int = DEFAULT_MAX_REQUESTS,
    max_tree_docs: int = DEFAULT_MAX_TREE_DOCS,
    max_tree_nodes: int = DEFAULT_MAX_TREE_NODES,
    max_tree_chars: int = DEFAULT_MAX_TREE_CHARS,
) -> dict[str, Any]:
    """Synthesize from all eligible guidance, then backtrack only on request."""

    eligible = [c for c in candidates if isinstance(c, dict) and c.get("guidance")]
    if not eligible:
        return _refuse(query, len(candidates), ["no_eligible_candidates"],
                       "没有语义筛选保留的相关论文，无法生成综合回答。")

    paper_texts = {
        number: _paper_text(number, candidate)
        for number, candidate in enumerate(eligible, start=1)
    }
    papers = "\n\n".join(paper_texts[number] for number in sorted(paper_texts))
    warnings: list[str] = []
    if len(papers) > MAX_SYNTHESIS_CHARS:
        return _refuse(
            query, len(eligible), ["summary_context_too_large"],
            f"相关论文的 guidance 共 {len(papers):,} 字符，超过单次综合的上下文预算 "
            f"{MAX_SYNTHESIS_CHARS:,}；请先分批精简。",
        )

    prompt = prompts.render(
        "guidance_synthesis",
        QUERY=query,
        NORMALIZED_QUESTION=" ".join(str(normalized_question or "").split()) or "（无）",
        USER_LABELS=label_constraints_text(label_filters),
        HINT=hint.strip() or "（无）",
        HISTORY=history_text.strip() or "（无；独立的新问题）",
        PAPER_COUNT=str(len(eligible)),
        PAPERS=papers,
        MAX_REQUESTS=str(max(0, int(max_evidence_requests))),
    )
    draft_obj = call_json(client, prompt, max_tokens=8192)
    draft = _normalize_draft(
        draft_obj, count=len(eligible), max_requests=max(0, int(max_evidence_requests)),
        warnings=warnings,
    )
    draft_answer = draft["answer"]
    valid_refs, invalid_refs = _valid_markers(draft_answer, len(eligible))
    if invalid_refs:
        warnings.append(f"summary_invalid_refs:{len(invalid_refs)}")
    if not valid_refs:
        warnings.append("summary_without_citations")

    records: list[dict[str, Any]] = []
    for request in draft["requests"]:
        source_texts = {ref: paper_texts[ref] for ref in request["refs"]}
        sources = "\n\n".join(
            f"[ref {ref}]\n{source_texts[ref]}" for ref in sorted(source_texts)
        )
        guidance_check = _check_claim(
            client, query=query, claim=request["claim"], question=request["question"],
            source_kind="guidance 指导性摘要（总结时拿到的数据）", sources=sources,
        )
        if guidance_check["status"] in {"supported", "contradicted"}:
            located_ref, _ok = _locate_guidance_quote(
                guidance_check["quote"], source_texts
            )
            if located_ref is None:
                guidance_check["status"] = "unclear"
                guidance_check["note"] = (
                    guidance_check["note"] + "；quote 未在 guidance 中逐字找到，转原文回溯"
                ).strip("；")
            else:
                guidance_check["source_ref"] = located_ref
                guidance_check["quote_ok"] = True
        records.append({
            **request,
            "guidance_check": guidance_check,
            "tree_check": None,
            "final_status": guidance_check["status"],
            "evidence_stage": "guidance" if guidance_check["status"] in {"supported", "contradicted"} else "none",
            "final_quote": guidance_check["quote"] if guidance_check["status"] in {"supported", "contradicted"} else "",
            "final_source_ref": guidance_check.get("source_ref"),
            "final_block_id": "",
            "final_section_path": [],
            "final_note": guidance_check.get("note") or "",
        })

    tree_blocks_all: list[dict[str, Any]] = []
    tree_docs_used = 0
    for record in records:
        if record["final_status"] in {"supported", "contradicted"}:
            continue
        tree_sources: list[dict[str, Any]] = []
        for ref in record["refs"]:
            if tree_docs_used >= max_tree_docs:
                warnings.append("tree_evidence_budget_exhausted")
                break
            candidate = eligible[ref - 1]
            doc_id = str(candidate.get("doc_id") or "")
            try:
                doc = load_doc(out_dir, doc_id)
            except Exception as exc:
                warnings.append(f"tree_load_failed:{doc_id}:{type(exc).__name__}")
                continue
            tree_docs_used += 1
            tree_query = (
                f"{query}\n\n待核实论断：{record['claim']}\n具体问题：{record['question']}"
            )
            try:
                collected = collect_doc_evidence(
                    doc, tree_query, client=client, max_nodes=max_tree_nodes,
                    branch_width=2, max_chars=max_tree_chars, review_rounds=0,
                    max_tree_steps=max(4, max_tree_nodes * 4),
                )
            except Exception as exc:
                warnings.append(f"tree_evidence_failed:{doc_id}:{type(exc).__name__}")
                continue
            for block in collected.get("evidence_blocks") or []:
                item = {
                    "ref": ref,
                    "doc_id": doc_id,
                    "title": str(candidate.get("title") or doc_id),
                    "block_id": str(block.get("block_id") or ""),
                    "node_id": str(block.get("node_id") or ""),
                    "kind": str(block.get("kind") or ""),
                    "section_path": list(block.get("section_path") or []),
                    "text": str(block.get("text") or ""),
                    "partial": bool(block.get("partial")),
                }
                tree_sources.append(item)
                tree_blocks_all.append(item)
        if not tree_sources:
            record["final_status"] = "unclear"
            record["final_note"] = (record.get("final_note") or "") + "；章节树未取到可用原文"
            continue
        tree_check = _check_claim(
            client, query=query, claim=record["claim"], question=record["question"],
            source_kind="章节树原文 blocks（按需回溯）", sources=_format_tree_sources(tree_sources),
        )
        if tree_check["status"] in {"supported", "contradicted"}:
            block, _ok = _locate_tree_quote(tree_check["quote"], tree_sources)
            if block is None:
                tree_check["status"] = "unclear"
                tree_check["note"] = (
                    tree_check["note"] + "；quote 未在取到的原文块中逐字找到"
                ).strip("；")
            else:
                tree_check["block_id"] = block["block_id"]
                tree_check["source_ref"] = block["ref"]
                tree_check["quote_ok"] = True
                record["final_source_ref"] = block["ref"]
                record["final_block_id"] = block["block_id"]
                record["final_section_path"] = block.get("section_path") or []
        record["tree_check"] = tree_check
        record["final_status"] = tree_check["status"]
        record["final_quote"] = tree_check["quote"] if tree_check["status"] in {"supported", "contradicted"} else ""
        record["final_note"] = tree_check.get("note") or record.get("final_note") or ""
        if tree_check["status"] in {"supported", "contradicted"}:
            record["evidence_stage"] = "tree"

    final_answer = draft_answer
    revision_failed = False
    needs_revision = any(r["final_status"] in {"contradicted", "unclear"} for r in records)
    if needs_revision and records:
        checks_payload = [{
            "request_id": r["request_id"], "claim": r["claim"], "refs": r["refs"],
            "question": r["question"], "status": r["final_status"],
            "evidence_stage": r["evidence_stage"], "quote": r["final_quote"],
            "source_ref": r.get("final_source_ref"),
            "block_id": r.get("final_block_id") or "", "note": r.get("final_note") or "",
        } for r in records]
        try:
            revise_obj = call_json(
                client,
                prompts.render(
                    "summary_revise",
                    QUERY=query,
                    DRAFT=draft_answer,
                    CHECKS=json.dumps(checks_payload, ensure_ascii=False, indent=2),
                ),
                max_tokens=8192,
            )
            revised = str((revise_obj or {}).get("answer") or "").strip() if isinstance(revise_obj, dict) else ""
            if revised:
                revised_valid, revised_invalid = _valid_markers(revised, len(eligible))
                if revised_invalid:
                    warnings.append(f"revised_answer_invalid_refs:{len(revised_invalid)}")
                    revision_failed = True
                else:
                    final_answer = revised
            else:
                warnings.append("summary_revision_empty")
                revision_failed = True
        except Exception as exc:
            warnings.append(f"summary_revision_failed:{type(exc).__name__}")
            revision_failed = True

    cited_refs, invalid_refs = _valid_markers(final_answer, len(eligible))
    if invalid_refs:
        warnings.append(f"final_answer_invalid_refs:{len(invalid_refs)}")
    if not cited_refs:
        warnings.append("final_answer_without_citations")

    # Fail closed: a contradicted/unclear draft must not become the final
    # answer when revision failed, and a final answer needs at least one valid
    # in-range citation.  Keep the rejected text and checks for audit only.
    gate_failure = ""
    if revision_failed:
        gate_failure = "revision_failed_with_unresolved_checks"
    elif invalid_refs:
        gate_failure = "invalid_citations"
    elif not cited_refs:
        gate_failure = "no_valid_citations"
    rejected_answer = ""
    if gate_failure:
        warnings.append(f"answer_not_accepted:{gate_failure}")
        rejected_answer = final_answer
        if gate_failure == "revision_failed_with_unresolved_checks":
            final_answer = (
                "证据回溯发现矛盾或仍无法确认的论断，且自动修订未成功；"
                "为避免把未修正的内容当作最终答案，本次不给出综合结论。"
            )
        else:
            final_answer = (
                "综合回答未通过引用检查：没有有效引用或存在越界引用；"
                "为避免给出无来源依据的结论，本次不返回该草稿作为最终答案。"
            )
        cited_refs = []
        invalid_refs = []

    sources: list[dict[str, Any]] = []
    for ref in cited_refs:
        candidate = eligible[ref - 1]
        sources.append({
            "ref": ref,
            "doc_id": str(candidate.get("doc_id") or ""),
            "title": str(candidate.get("title") or candidate.get("doc_id") or ""),
            "used": True,
        })

    citations: list[dict[str, Any]] = []
    seen_citations: set[tuple[Any, ...]] = set()
    for record in records:
        if record["final_status"] != "supported":
            continue
        ref = record.get("final_source_ref")
        if not isinstance(ref, int) or ref not in cited_refs:
            continue
        stage = record.get("evidence_stage") or "guidance"
        quote = record.get("final_quote") or ""
        entry: dict[str, Any] = {
            "ref": ref,
            "doc_id": str(eligible[ref - 1].get("doc_id") or ""),
            "title": str(eligible[ref - 1].get("title") or ""),
            "basis": stage,
            "quote": quote,
            "quote_ok": True,
            "claim": record.get("claim") or "",
            "note": record.get("final_note") or "",
        }
        if stage == "tree":
            entry["block_id"] = record.get("final_block_id") or ""
            entry["section_path"] = record.get("final_section_path") or []
        key = (ref, stage, entry.get("block_id") or "", quote)
        if key in seen_citations:
            continue
        seen_citations.add(key)
        citations.append(entry)

    statuses = [r["final_status"] for r in records]
    verification = {
        "requests": len(records),
        "guidance_supported": sum(
            1 for r in records if r["final_status"] == "supported" and r["evidence_stage"] == "guidance"
        ),
        "tree_supported": sum(
            1 for r in records if r["final_status"] == "supported" and r["evidence_stage"] == "tree"
        ),
        "contradicted": statuses.count("contradicted"),
        "unclear": statuses.count("unclear"),
        "tree_docs_used": tree_docs_used,
    }
    evidence_blocks = []
    seen_blocks: set[tuple[str, str]] = set()
    for block in tree_blocks_all:
        key = (block["doc_id"], block["block_id"])
        if key not in seen_blocks:
            seen_blocks.add(key)
            evidence_blocks.append(block)
    return {
        "query": query,
        "answer": final_answer,
        "missing": bool(gate_failure),
        "answer_accepted": not gate_failure,
        "citations": citations,
        "sources": sources,
        "used_refs": cited_refs,
        "evidence_blocks": evidence_blocks,
        "evidence_chars": sum(len(b.get("text") or "") for b in evidence_blocks),
        "evidence_checks": records,
        "draft_answer": draft_answer,
        "rejected_answer": rejected_answer,
        "warnings": warnings,
        "candidate_count": len(eligible),
        "model": str(getattr(client, "model", "") or ""),
        "prompt_version": summary_prompt_version(),
        "pipeline": PIPELINE,
        "verification": verification,
    }
