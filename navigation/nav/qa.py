"""Thin orchestration for the Q&A flows.

Library-level main chain (no LLM review):
  question -> query gate -> single-pass need parse -> positive-tag coarse
  filter -> guidance semantic screen -> synthesis from all relevant guidance
  -> on-demand backtracking -> revision.

Single-paper follow-up:
  user picks a paper -> top-down chapter-tree routing -> original blocks ->
  one-shot evidence-grounded answer (no LLM reviewer).

No retrieval logic lives here: this module only joins the pieces so the CLI,
the local web page and tests all exercise the same path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .labels import label_build_documents
from .needs import parse_user_need_once, save_need_audit
from .query import initial_search

HISTORY_QUERY_MAX_CHARS = 2000
HISTORY_ANSWER_MAX_CHARS = 12000


def format_history_context(history: list[dict[str, Any]] | None) -> str:
    """Keep only the latest completed turn; this is conversation context, not evidence."""

    if not history:
        return ""
    turn = history[-1]
    if not isinstance(turn, dict):
        return ""
    previous_query = " ".join(str(turn.get("query") or "").split())[:HISTORY_QUERY_MAX_CHARS]
    previous_answer = str(turn.get("answer") or "").strip()[:HISTORY_ANSWER_MAX_CHARS]
    if not previous_query or not previous_answer:
        return ""
    return (
        "上一轮用户问题：\n" + previous_query + "\n\n"
        "上一轮最终回答（仅供理解本轮指代；其中的 [n] 是上一轮引用编号，不是本轮文献证据）：\n"
        + previous_answer
    )


def ask_library(
    out_dir: str | Path,
    query: str,
    *,
    client: Any,
    top: int = 5,
    taxonomy: dict[str, Any] | None = None,
    use_query_expansion: bool = True,
    max_tokens: int = 8192,
    save_audit: bool = True,
    build_labels: bool = False,
    label_model_name: str | None = None,
    label_review_rounds: int = 2,
) -> dict[str, Any]:
    """Single-pass need parse, then the legacy guidance-summary search.

    Returns the normal ``initial_search`` payload plus ``need_parse`` (the
    single-pass proposal audit).  High-confidence label candidates enter the
    search; if none survived, the search runs without a hard filter.  This is
    the legacy CLI search helper; the web main chain is ask_library_semantic.
    """

    parsed = parse_user_need_once(
        query,
        client=client,
        taxonomy=taxonomy,
        max_tokens=max_tokens,
    )
    if save_audit:
        save_need_audit(out_dir, parsed)
    label_build = None
    if build_labels and parsed["need"]["labels"]:
        # A parsed need's labels only filter when a label record exists for
        # that exact need (same definitions).  For the small local library we
        # build/refresh it on demand.  label_build itself skips matching
        # records, so repeated questions with the same need cost no calls.
        model_name = label_model_name or str(getattr(client, "model", "") or "") or None
        summary = label_build_documents(
            out_dir,
            client,
            need=parsed["need"],
            model_name=model_name,
            review_rounds=label_review_rounds,
            progress=None,
        )
        label_build = {
            "built": summary.get("built") or [],
            "skipped": summary.get("skipped") or [],
            "failed": summary.get("failed") or [],
        }
    payload = initial_search(
        out_dir,
        query,
        client=client if use_query_expansion else None,
        top=top,
        need=parsed["need"],
        use_label_index=True,
    )
    payload["need_parse"] = parsed["audit"]
    if label_build is not None:
        payload["label_build"] = label_build
    return payload


def ask_library_semantic(
    out_dir: str | Path,
    query: str,
    *,
    client: Any,
    hint: str = "",
    screen_batch_chars: int = 48000,
    screen_max_workers: int = 10,
    screen_retries: int = 2,
    screen_max_docs: int = 24,
    budget: Any | None = None,
    save_audit: bool = True,
    history: list[dict[str, Any]] | None = None,
    extra_label_filters: list[tuple[str, str]] | None = None,
    use_query_gate: bool = True,
    gate_max_tokens: int = 8192,
    screen_limit: int = 500,
) -> dict[str, Any]:
    """Library-level Q&A: screen papers, then synthesize from all their guidance.

    Main chain:
      query gate -> single-pass need parse -> positive-tag filter ->
      guidance semantic screen -> all relevant guidance (uncertain excluded) ->
      synthesis draft -> on-demand backtracking (guidance first, then tree).

    No representative subset, no blanket tree-evidence collection, and no
    independent reviewer.  The synthesis AI checks only the claims it flags.
    """
    from .budget import BudgetedChatClient
    from .mapreduce import _dedupe_warning
    from .needs import parse_user_need_once
    from .query_gate import blocked_answer_payload, triage_query
    from .semantic_flow import run_semantic_screen
    from .summary_flow import _refuse as _summary_refuse
    from .summary_flow import synthesize_from_guidance

    history_text = format_history_context(history)
    manual_filters: list[list[str]] = []
    for axis, value in extra_label_filters or []:
        if [axis, value] not in manual_filters:
            manual_filters.append([axis, value])
    selected_ids = [f"{a}={v}" for a, v in manual_filters]
    gate = (
        triage_query(
            query, client=client, selected_labels=selected_ids,
            max_tokens=gate_max_tokens, history=history_text,
        )
        if use_query_gate else None
    )
    if gate is not None and gate.get("scope") != "in_scope":
        return blocked_answer_payload(query, gate, budget=budget)
    normalized_question = str((gate or {}).get("normalized_question") or "").strip()
    # For a contextual follow-up, query_gate produces a self-contained
    # normalized question.  Use that to parse label needs as well; without
    # history keep the existing raw-query behaviour unchanged.
    need_query = normalized_question if history_text and normalized_question else query
    try:
        parsed = parse_user_need_once(need_query, client=client, max_tokens=8192)
    except Exception as exc:
        parse_gate = {
            "scope": "parse_error", "reason": f"{type(exc).__name__}: {exc}"[:600],
            "normalized_question": str(query).strip(), "clarification": "",
            "suggested_labels": [], "gate_source": "need_parse_error",
        }
        return blocked_answer_payload(query, parse_gate, budget=budget)
    if save_audit:
        save_need_audit(out_dir, parsed)
    filters = [(i["axis"], i["value"]) for i in parsed["need"].get("labels") or []]
    for axis, value in manual_filters:
        if (axis, value) not in filters:
            filters.append((axis, value))
    work_client = client
    if budget is not None and not isinstance(client, BudgetedChatClient):
        work_client = BudgetedChatClient(client, budget)
    flow = run_semantic_screen(
        out_dir, query, label_filters=filters, client=work_client, budget=budget,
        normalized_question=normalized_question,
        hint=hint, batch_char_budget=screen_batch_chars, max_batch_docs=screen_max_docs,
        max_workers=screen_max_workers, max_retries=screen_retries,
        max_candidates=int(screen_limit),
        select_reps=False,
    )
    screen = flow["screen"]
    counts = screen.get("counts") or {}
    screening_scope = {
        "limit": flow.get("screening_limit"),
        "candidate_count_before_limit": flow.get("candidate_count_before_limit"),
        "screened_count": flow.get("screen_candidate_count"),
        "not_screened_count": flow.get("not_screened_count"),
        "capped": bool(flow.get("capped_by_limit")),
        "message": flow.get("screening_notice") or "",
    }
    warnings: list[str] = []
    if screen.get("unprocessed"):
        warnings.append(f"semantic_unprocessed:{len(screen['unprocessed'])}")
    if not counts.get("relevant"):
        warnings.append("semantic_no_relevant")
    if counts.get("uncertain"):
        warnings.append(f"semantic_uncertain_excluded:{int(counts['uncertain'])}")
    if screening_scope["capped"]:
        warnings.append(f"screened_capped_at_{screening_scope['limit']}")
    semantic_summary = {
        "candidate_count": screen.get("candidate_count"),
        "candidate_count_before_limit": flow.get("candidate_count_before_limit"),
        "screened_count": flow.get("screen_candidate_count"),
        "not_screened_count": flow.get("not_screened_count"),
        "capped_by_limit": bool(flow.get("capped_by_limit")),
        "screening_notice": flow.get("screening_notice") or "",
        "batch_count": screen.get("batch_count"),
        "rounds": screen.get("rounds"),
        "counts": counts,
        "coverage_ok": screen.get("coverage_ok"),
        "unprocessed": screen.get("unprocessed") or [],
        "errors": screen.get("errors") or [],
        "prompt_version": screen.get("prompt_version"),
        "eligible_count": int(counts.get("relevant") or 0),
    }
    # 暂定口径：uncertain 不进入综合，只有语义筛选判 relevant 的论文作为综合输入。
    eligible = [
        item for item in flow["screened"]
        if item.get("screen_decision") == "relevant"
    ]
    try:
        answer_result = synthesize_from_guidance(
            out_dir, query, eligible, client=work_client, hint=hint,
            label_filters=filters, normalized_question=normalized_question,
            history_text=history_text,
        )
    except Exception as exc:
        answer_result = _summary_refuse(
            query, len(eligible),
            ["answer_synthesis_failed", f"{type(exc).__name__}: {exc}"],
            "综合回答生成失败，本次不返回未核实的回答；候选论文列表仍保留。",
        )
        answer_result["pipeline"] = "answer_synthesis_failed"
    for warning in warnings:
        _dedupe_warning(answer_result.setdefault("warnings", []), warning)
    answer_result["semantic_screen"] = semantic_summary
    answer_result["screening_scope"] = screening_scope
    display = [s for s in flow["screened"] if s.get("screen_decision") != "irrelevant"]
    payload: dict[str, Any] = {
        "query": query,
        "normalized_question": normalized_question,
        "context_used": bool(history_text),
        "search_keywords": [],
        "label_filters": [[a, v] for a, v in filters],
        "manual_label_filters": manual_filters,
        "label_report": flow["coarse"]["report"],
        "need": parsed["need"],
        "need_parse": parsed["audit"],
        "results": display,
        "semantic_screen": {
            **semantic_summary,
            "receipts": screen.get("receipts") or {},
            "screen_errors": screen.get("errors") or [],
        },
        "answer_result": answer_result,
        "screening_scope": screening_scope,
        "warnings": warnings,
        "main_chain": "label_coarse_filter -> guidance_semantic_screen -> all_guidance_synthesis -> on_demand_backtrack -> revise",
        "fts_required": False,
        "answer_generated": True,
    }
    if gate is not None:
        payload["query_gate"] = gate
    if budget is not None:
        try:
            payload["usage"] = budget.snapshot()
        except Exception:
            pass
    return payload
