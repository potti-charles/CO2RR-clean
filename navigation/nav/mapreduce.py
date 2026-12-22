"""Guidance-level map -> reduce -> tree evidence -> concise final answer.

For pools larger than the small direct-synthesis case, do NOT send all
candidate guidance summaries to one model.  Instead:

    many candidates (guidance summaries only)
        -> batched map workers (parallel, bounded) -> compact fact cards
        -> reduce worker: merge themes + choose representative doc_ids
        -> chapter-tree evidence collection only for those representatives
        -> concise review-style answer -> independent review

Workers are ordinary independent LLM calls coordinated by this module (not
autonomous agents).  Every card keeps its doc_id; the final answer may cite
only blocks collected from the chapter trees of the selected papers.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import prompts
from .llm import call_json
from .query import _normalize_review
from .store import load_doc
from .synthesis import (
    _dedupe_warning,
    _format_evidence,
    _normalize_synthesis_candidate,
    _review_candidate,
    _source_public,
    _with_hint,
    citation_gate_problems,
    deep_collect_doc_evidence,
    synthesis_prompt_version,
)

MAP_PROMPT_NAMES = ("guidance_map", "guidance_reduce")
_GUIDE_LABELS = (
    ("problem", "研究对象与问题"),
    ("approach", "研究思路与解法"),
    ("key_results", "关键结果与条件"),
    ("discussion", "讨论与作者解释"),
    ("outlook", "展望与未解决问题"),
    ("boundary", "边界与局限"),
)


def mapreduce_prompt_version() -> str:
    digest = hashlib.sha256()
    for name in MAP_PROMPT_NAMES:
        path = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _guidance_text(candidate: dict[str, Any]) -> str:
    g = candidate.get("guidance") or {}
    doc_id = str(candidate.get("doc_id") or "")
    lines = [f"### doc_id: {doc_id}", "标题: " + str(candidate.get("title") or "")]
    for key, label in _GUIDE_LABELS:
        value = str(g.get(key) or "").strip()
        if value:
            lines.append(f"{label}：{value}")
    kws = g.get("keywords") or candidate.get("keywords") or []
    if kws:
        lines.append("关键词：" + "、".join(str(x) for x in kws))
    return "\n".join(lines)


def _dedupe_candidates(candidate_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in candidate_results or []:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id") or "").strip()
        if not doc_id or doc_id in seen:
            continue
        if not (item.get("guidance") or {}):
            continue
        seen.add(doc_id)
        out.append(item)
    return out


def _normalize_map_cards(obj: Any, batch_ids: set[str]) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(obj, dict) or not isinstance(obj.get("cards"), list):
        raise ValueError("guidance_map 输出缺少 cards 数组")
    cards: list[dict[str, Any]] = []
    seen: set[str] = set()
    bad = 0
    for raw in obj.get("cards") or []:
        if not isinstance(raw, dict):
            bad += 1
            continue
        doc_id = str(raw.get("doc_id") or "").strip()
        if doc_id not in batch_ids or doc_id in seen:
            bad += 1
            continue
        point = " ".join(str(raw.get("point") or "").split()).strip()
        if not point:
            bad += 1
            continue
        seen.add(doc_id)
        cards.append(
            {
                "doc_id": doc_id,
                "theme": " ".join(str(raw.get("theme") or "").split()).strip()[:160],
                "point": point[:1400],
            }
        )
    return cards, bad


def map_guidance_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    client: Any,
    batch_size: int = 10,
    max_workers: int = 4,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Map batches of guidance summaries to compact fact cards (parallel)."""

    if batch_size < 1:
        raise ValueError("batch_size 至少为 1")
    if max_workers < 1:
        raise ValueError("max_workers 至少为 1")
    batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]
    errors: list[dict[str, Any]] = []
    prompt_chars = 0

    def run_one(batch: list[dict[str, Any]]) -> dict[str, Any]:
        batch_text = "\n\n".join(_guidance_text(item) for item in batch)
        prompt = prompts.render(
            "guidance_map",
            QUERY=query,
            BATCH=batch_text,
            CANDIDATE_COUNT=str(len(batch)),
        )
        obj = call_json(client, prompt, max_tokens=max_tokens)
        cards, bad = _normalize_map_cards(obj, {str(c.get("doc_id")) for c in batch})
        return {"cards": cards, "bad": bad, "prompt_chars": len(prompt)}

    results: list[dict[str, Any] | None] = [None] * len(batches)
    if len(batches) == 1 or max_workers == 1:
        for i, batch in enumerate(batches):
            try:
                results[i] = run_one(batch)
            except Exception as exc:  # isolate one failed map batch
                errors.append({"batch": i, "error": f"{type(exc).__name__}: {exc}"})
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as pool:
            futures = {pool.submit(run_one, batch): i for i, batch in enumerate(batches)}
            for future, i in [(f, futures[f]) for f in futures]:
                try:
                    results[i] = future.result()
                except Exception as exc:
                    errors.append({"batch": i, "error": f"{type(exc).__name__}: {exc}"})

    cards: list[dict[str, Any]] = []
    seen_cards: set[str] = set()
    for result in results:
        if not result:
            continue
        prompt_chars += int(result.get("prompt_chars") or 0)
        for card in result["cards"]:
            if card["doc_id"] in seen_cards:
                continue
            seen_cards.add(card["doc_id"])
            cards.append(card)
    return {
        "cards": cards,
        "batch_count": len(batches),
        "prompt_chars": prompt_chars,
        "errors": errors,
    }


def reduce_guidance_cards(
    query: str,
    cards: list[dict[str, Any]],
    *,
    client: Any,
    max_tokens: int = 8192,
    valid_doc_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Merge cards into themes and select representative doc ids."""

    prompt = prompts.render(
        "guidance_reduce",
        QUERY=query,
        CARDS=json.dumps(cards, ensure_ascii=False, indent=2),
    )
    obj = call_json(client, prompt, max_tokens=max_tokens)
    if not isinstance(obj, dict):
        raise ValueError("guidance_reduce 输出不是 JSON 对象")
    allowed = valid_doc_ids if valid_doc_ids is not None else {c.get("doc_id") for c in cards}
    themes: list[dict[str, Any]] = []
    for raw in obj.get("themes") or []:
        if not isinstance(raw, dict):
            continue
        ids = [str(x) for x in (raw.get("doc_ids") or []) if str(x) in allowed]
        themes.append(
            {
                "name": " ".join(str(raw.get("name") or "").split()).strip()[:160],
                "summary": " ".join(str(raw.get("summary") or "").split()).strip()[:1200],
                "doc_ids": ids,
            }
        )
    selected: list[str] = []
    for raw_id in obj.get("selected_doc_ids") or []:
        doc_id = str(raw_id)
        if doc_id in allowed and doc_id not in selected:
            selected.append(doc_id)
    return {
        "themes": themes,
        "selected_doc_ids": selected,
        "notes": " ".join(str(obj.get("notes") or "").split()).strip()[:1000],
        "prompt_chars": len(prompt),
    }


def _refuse_result(query: str, candidates_count: int, warnings: list[str], message: str) -> dict[str, Any]:
    return {
        "query": query,
        "answer": message,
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
        "candidate_count": candidates_count,
    }


def answer_with_mapreduce(
    out_dir: str | Path,
    query: str,
    candidate_results: list[dict[str, Any]],
    *,
    client: Any,
    map_batch_size: int = 10,
    map_workers: int = 4,
    evidence_workers: int = 4,
    max_representatives: int = 8,
    max_nodes_per_paper: int = 5,
    branch_width: int = 2,
    review_rounds: int = 2,
    route_max_tokens: int = 8192,
    answer_max_tokens: int = 8192,
    max_evidence_chars: int = 64000,
    max_tree_steps: int | None = None,
    hint: str = "",
    evidence_rounds: int = 1,
    prebuilt_reduction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Guidance-map -> reduce -> tree-evidence -> synthesis (or reuse semantic screen reps).

    When ``prebuilt_reduction`` is given, the caller already ran guidance semantic
    screening + representative selection; skip the duplicate guidance map/reduce
    calls and go straight to tree evidence + synthesis.  ``review_rounds=0``
    uses single-call tree routing and single-pass answer synthesis with no LLM
    reviewer (deterministic citation checks still apply).
    """

    if review_rounds < 0:
        raise ValueError("review_rounds 不能小于 0（0 表示无 LLM 复核）")
    if max_representatives < 1:
        raise ValueError("max_representatives 至少为 1")
    prompt_query = _with_hint(query, hint)
    candidates = _dedupe_candidates(candidate_results)
    warnings: list[str] = []
    if not candidates:
        return _refuse_result(query, 0, ["no_candidates"], "没有检索到可用的候选论文，无法回答。")

    if prebuilt_reduction is not None:
        # Semantic screening + aggregate already selected representatives.  Do
        # NOT run guidance_map/reduce a second time over the same summaries
        # (it was both slower and a common source of finish_reason=length).
        valid_ids = {str(c.get("doc_id")) for c in candidates}
        selected: list[str] = []
        for doc_id in prebuilt_reduction.get("selected_doc_ids") or []:
            doc_id = str(doc_id)
            if doc_id in valid_ids and doc_id not in selected:
                selected.append(doc_id)
            if len(selected) >= max_representatives:
                break
        if not selected:
            return _refuse_result(query, len(candidates), warnings + ["no_selected_representatives"],
                                  "语义筛选没有给出可用的代表论文。")
        reduced = {
            "themes": prebuilt_reduction.get("themes") or [],
            "selected_doc_ids": selected,
            "notes": str(prebuilt_reduction.get("notes") or ""),
            "prompt_chars": 0,
        }
        cards: list[dict[str, Any]] = []
        mapped = {"cards": cards, "batch_count": 0, "prompt_chars": 0, "errors": []}
    else:
        mapped = map_guidance_candidates(
            prompt_query, candidates, client=client, batch_size=map_batch_size, max_workers=map_workers
        )
        for err in mapped.get("errors") or []:
            _dedupe_warning(warnings, f"map_batch_error:{err.get('batch')}")
        cards = mapped["cards"]
        if not cards:
            return _refuse_result(
                query, len(candidates), warnings + ["no_relevant_cards"],
                "候选论文的指导性摘要中没有提取到与问题相关的事实卡，无法给出有证据的回答。",
            )

        valid_ids = {str(c.get("doc_id")) for c in candidates}
        try:
            reduced = reduce_guidance_cards(prompt_query, cards, client=client, valid_doc_ids=valid_ids)
        except Exception as exc:
            _dedupe_warning(warnings, f"reduce_failed:{type(exc).__name__}")
            reduced = {"themes": [], "selected_doc_ids": [], "notes": ""}

        # Validate selected ids; fall back to theme/card order if the reducer was incomplete.
        selected: list[str] = []
        candidate_order = [str(c.get("doc_id")) for c in candidates]
        card_order = [str(c.get("doc_id")) for c in cards]
        fallback_ids: list[str] = []
        for doc_id in reduced.get("selected_doc_ids") or []:
            if doc_id in valid_ids and doc_id not in selected:
                selected.append(doc_id)
        selected = selected[:max_representatives]
        for theme in reduced.get("themes") or []:
            for doc_id in theme.get("doc_ids") or []:
                if doc_id in valid_ids and doc_id not in fallback_ids:
                    fallback_ids.append(doc_id)
        if not selected:
            # Reducer gave no usable selection (or failed): fall back deterministically.
            for doc_id in fallback_ids + card_order + candidate_order:
                if doc_id in valid_ids and doc_id not in selected:
                    selected.append(doc_id)
                if len(selected) >= max_representatives:
                    break
        if not selected:
            return _refuse_result(query, len(candidates), warnings + ["no_selected_representatives"],
                                  "没有从候选里选出可供原文核验的代表论文。")


    candidate_by_id = {str(c.get("doc_id")): c for c in candidates}
    per_doc_cap = max(4000, int(max_evidence_chars // max(1, len(selected))))

    def gather(doc_id: str) -> dict[str, Any] | None:
        try:
            doc = load_doc(out_dir, doc_id)
            collected = deep_collect_doc_evidence(
                doc,
                query,
                client=client,
                hint=hint,
                evidence_rounds=evidence_rounds,
                nodes_per_round=max(1, max_nodes_per_paper // max(1, int(evidence_rounds))),
                branch_width=branch_width,
                max_chars=per_doc_cap,
                review_rounds=review_rounds,
                route_max_tokens=route_max_tokens,
                max_tree_steps=max_tree_steps,
            )
            return {"doc_id": doc_id, "doc": doc, "collected": collected}
        except Exception as exc:
            return {"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"}

    gathered: list[dict[str, Any] | None] = [None] * len(selected)
    if evidence_workers > 1 and len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(evidence_workers, len(selected))) as pool:
            futures = {pool.submit(gather, doc_id): i for i, doc_id in enumerate(selected)}
            for future, i in [(f, futures[f]) for f in futures]:
                try:
                    gathered[i] = future.result()
                except Exception as exc:
                    gathered[i] = {"doc_id": selected[i], "error": f"{type(exc).__name__}: {exc}"}
    else:
        for i, doc_id in enumerate(selected):
            gathered[i] = gather(doc_id)

    sources: list[dict[str, Any]] = []
    all_evidence: list[dict[str, Any]] = []
    documents_trace: list[dict[str, Any]] = []
    for i, got in enumerate(gathered):
        doc_id = selected[i]
        if not got or got.get("error"):
            _dedupe_warning(warnings, f"evidence_collect_failed:{doc_id}")
            documents_trace.append({"doc_id": doc_id, "error": (got or {}).get("error", "unknown")})
            continue
        collected = got["collected"]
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
            "title": collected["title"] or str((candidate_by_id.get(doc_id) or {}).get("title") or doc_id),
            "evidence_blocks": collected["evidence_blocks"],
            "evidence_node_ids": collected["selected_node_ids"],
            "branch_calls": collected["branch_calls"],
            "warnings": collected["warnings"],
        }
        source["blocks_by_id"] = {b["block_id"]: b for b in collected["evidence_blocks"]}
        sources.append(source)
        all_evidence.extend({"ref": ref, **block} for block in collected["evidence_blocks"])

    if not sources:
        return _refuse_result(query, len(candidates), warnings + ["no_tree_evidence"],
                              "选出的代表论文没有能够从章节树取到原文证据，无法给出有证据的回答。")

    evidence_text = _format_evidence(sources)
    if len(evidence_text) > max_evidence_chars:
        kept: list[dict[str, Any]] = []
        used = 0
        for block in all_evidence:
            cost = len(block.get("text") or "") + 180
            if used + cost > max_evidence_chars and kept:
                break
            kept.append(block)
            used += cost
        all_evidence = kept
        for source in sources:
            source["evidence_blocks"] = [
                b
                for b in source["evidence_blocks"]
                if any(e.get("ref") == source["ref"] and e.get("block_id") == b["block_id"] for e in kept)
            ]
            source["blocks_by_id"] = {b["block_id"]: b for b in source["evidence_blocks"]}
        sources = [s for s in sources if s["evidence_blocks"]]
        evidence_text = _format_evidence(sources)
        _dedupe_warning(warnings, "synthesis_evidence_trimmed_to_budget")
    if not sources:
        return _refuse_result(query, len(candidates), warnings + ["evidence_budget_empty"],
                              "原文证据超出预算，未能保留可核验的证据块。")

    sources_by_ref = {source["ref"]: source for source in sources}
    outline = {
        "themes": reduced.get("themes") or [],
        "notes": reduced.get("notes") or "",
    }
    outline_verification: dict[str, Any] | None = None
    if outline["themes"] and review_rounds > 0:
        # Provenance check: the reduce outline came from DeepSeek's summary
        # cards; before using it as a writing guide, let the reasoning model
        # compare it with the original tree-gathered evidence and drop/correct
        # anything the originals do not support.
        try:
            verify_prompt = prompts.render(
                "outline_verify",
                QUERY=prompt_query,
                OUTLINE=json.dumps(outline, ensure_ascii=False, indent=2),
                EVIDENCE=evidence_text,
            )
            verified_obj = call_json(client, verify_prompt, max_tokens=answer_max_tokens)
            valid_docs = {str(source["doc_id"]) for source in sources}
            verified_themes: list[dict[str, Any]] = []
            for raw_theme in verified_obj.get("verified_themes") or []:
                if not isinstance(raw_theme, dict):
                    continue
                doc_ids = [
                    str(x) for x in (raw_theme.get("doc_ids") or []) if str(x) in valid_docs
                ]
                summary = " ".join(str(raw_theme.get("summary") or "").split()).strip()
                if summary and doc_ids:
                    verified_themes.append(
                        {
                            "name": " ".join(str(raw_theme.get("name") or "").split()).strip()[:160],
                            "summary": summary[:1200],
                            "doc_ids": doc_ids,
                        }
                    )
            dropped = verified_obj.get("dropped") if isinstance(verified_obj.get("dropped"), list) else []
            outline = {
                "themes": verified_themes,
                "notes": " ".join(str(verified_obj.get("notes") or "").split()).strip()[:1000],
            }
            outline_verification = {
                "verified_count": len(verified_themes),
                "dropped_count": len(dropped),
            }
            if dropped:
                _dedupe_warning(warnings, f"outline_verification_dropped:{len(dropped)}")
        except Exception as exc:
            _dedupe_warning(warnings, f"outline_verify_failed:{type(exc).__name__}")
            outline_verification = {"error": f"{type(exc).__name__}: {exc}"}
    outline_text = json.dumps(outline, ensure_ascii=False, indent=2)
    feedback = ""
    history: list[dict[str, Any]] = []
    candidate: dict[str, Any] | None = None
    last_review: dict[str, Any] = {"verdict": "uncertain", "feedback": ""}
    rounds = 0
    for attempt in range(1, max(1, int(review_rounds)) + 1):
        rounds = attempt
        prompt = prompts.render(
            "answer_synthesis",
            QUERY=prompt_query,
            EVIDENCE=evidence_text,
            OUTLINE=outline_text,
            REVIEW_FEEDBACK=feedback or ("无（单轮综合，无复核）" if review_rounds == 0 else "无（首轮作答）"),
        )
        raw_obj = call_json(client, prompt, max_tokens=answer_max_tokens)
        candidate = _normalize_synthesis_candidate(raw_obj, sources_by_ref, warnings)
        if review_rounds == 0:
            last_review = {"verdict": "not_reviewed", "feedback": ""}
            history.append({"round": attempt, "candidate": candidate, "review": last_review})
            break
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
        history.append({"round": attempt, "candidate": review_obj, "review": last_review})
        if last_review["verdict"] == "accept":
            break
        if last_review["verdict"] == "reject":
            break
        feedback = json.dumps(
            {"previous_answer": review_obj, "independent_review": last_review},
            ensure_ascii=False,
            indent=2,
        )

    accepted_review = (review_rounds == 0) or last_review.get("verdict") == "accept"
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
            answer_text = "程序引文校验未通过，不能把这个候选作为正式答案。"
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

    return {
        "query": query,
        "answer": answer_text,
        "missing": missing,
        "answer_accepted": accepted,
        "answer_review": last_review,
        "rounds": rounds,
        "citations": citations,
        "sources": [_source_public(s, used_refs) for s in sources],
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
        "pipeline": "mapreduce_guidance_tree_synthesis_v1",
        "mapreduce": {
            "batches": mapped["batch_count"],
            "cards": len(cards),
            "map_prompt_chars": mapped.get("prompt_chars") or 0,
            "map_errors": mapped.get("errors") or [],
            "themes": outline.get("themes") or [],
            "outline_verification": outline_verification,
            "selected_doc_ids": selected,
            "reduce_prompt_chars": reduced.get("prompt_chars") or 0,
            "prompt_version": mapreduce_prompt_version(),
        },
    }
