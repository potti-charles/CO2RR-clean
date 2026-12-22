"""Main Q&A chain: label coarse filter -> AI semantic reading of guidance.

FTS/keyword ranking is deliberately NOT on this mandatory path.  The flow is:

    structured need (reviewed) -> label coarse filter over all verified docs
      -> parallel guidance semantic screening workers (one receipt per doc_id)
      -> coverage validation + retry / explicit unprocessed
      -> aggregate worker merges themes + selects representative doc_ids
      -> existing evidence + synthesis + independent review pipeline

The module also exposes the screen stage separately for tests/CLI.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import prompts
from .budget import BudgetExceeded, BudgetedChatClient, TokenBudget
from .labels import hard_filter_allowed, load_taxonomy
from .llm import call_json
from .mapreduce import _dedupe_candidates, _guidance_text
from .synthesis import _with_hint

DECISIONS = ("relevant", "irrelevant", "uncertain", "unprocessed")
SCREEN_CANDIDATE_LIMIT = 500

_AXIS_TITLES = {
    "products": "目标产物",
    "material_family": "材料家族",
    "conditions_device": "条件 / 器件",
    "methods": "特殊方法（可选）",
    "active_site": "活性位尺度",
}
_OPTION_LABELS = {
    "products": {
        "ethylene": "乙烯", "ethanol": "乙醇", "acetate": "乙酸盐/乙酸", "n_propanol": "正丙醇",
        "c2_plus": "C2+ 多碳（家族）", "c3_plus": "C3+ 多碳（家族）", "co": "一氧化碳 CO",
        "formate_formic_acid": "甲酸/甲酸盐", "methane": "甲烷", "methanol": "甲醇",
        "syngas": "合成气", "other_specific": "其他含碳产物",
    },
    "material_family": {
        "cu_based": "铜基", "bi_based": "铋基", "sn_based": "锡基", "other_metal_based": "其他金属基",
        "alloy_intermetallic": "合金/金属间化合物", "carbon_based": "碳基", "mof_cof": "MOF/COF",
        "molecular_catalyst": "分子催化剂", "metal_free": "无金属",
    },
    "conditions_device": {
        "neutral": "中性介质", "alkaline": "碱性介质", "acidic": "酸性介质", "h_cell": "H 型电解池",
        "flow_cell": "流动池", "gde": "气体扩散电极 GDE", "mea": "膜电极/零间隙 MEA",
        "flow_gde_mea": "流动池/GDE/MEA（家族）", "ionic_liquid": "离子液体/熔盐",
        "solid_oxide_high_temp": "SOEC/高温固体电解质",
    },
    "methods": {
        "dft_theory": "DFT/理论计算", "operando_in_situ": "原位/operando 表征",
        "machine_learning": "机器学习", "tea_lca_system": "TEA/LCA/系统分析",
        "other_or_unspecified": "其他/常规实验（无特殊方法）",
    },
    "active_site": {
        "single_atom": "单原子", "dual_atom": "双原子", "cluster": "团簇", "nanoparticle": "纳米颗粒",
        "bulk_or_unspecified": "其他/未明确（体相或未指明）",
    },
}
_OPTION_ORDER = {
    "products": ["ethylene", "ethanol", "acetate", "n_propanol", "c2_plus", "c3_plus", "co",
                 "formate_formic_acid", "methane", "methanol", "syngas", "other_specific"],
}


def user_label_options(taxonomy_path: str | Path | None = None) -> dict[str, Any]:
    """Selectable hard-filter label options for the web UI (no LLM call)."""

    taxonomy = load_taxonomy(taxonomy_path)
    groups: list[dict[str, Any]] = []
    for axis in ("products", "material_family", "conditions_device", "methods", "active_site"):
        allowed = taxonomy["hard_filter_axes"].get(axis) or set()
        labels = taxonomy["axes"][axis]["labels"]
        order = _OPTION_ORDER.get(axis) or list(labels)
        seen: set[str] = set()
        options: list[dict[str, Any]] = []
        for value in order + [v for v in labels if v not in order]:
            if value not in allowed or value in seen:
                continue
            seen.add(value)
            options.append({
                "id": f"{axis}={value}", "value": value,
                "label": _OPTION_LABELS.get(axis, {}).get(value, value),
                "definition": labels[value],
            })
        if options:
            groups.append({"axis": axis, "title": _AXIS_TITLES[axis], "options": options})
    note = (
        "可多选；不同轴之间以及同一轴的多个选项都按 AND（论文需同时具备）处理。"
        "不勾选某组 = 不限制该维度；一个都不勾选则由 AI 从问题中解析 label。"
        "标签由 AI 只读标题、原文摘要和指导性摘要后标出，分为确定命中(hit)和可能命中(maybe)，两者都算候选。"
        "没有返回的标签就是没命中，不当作“论文不涉及”。"
        "methods 的“其他/常规实验”是一个普通标签，由 AI 直接从摘要文字判断，程序不推导。"
    )
    retired = [str(axis) for axis in (taxonomy.get("retired_hard_filter_axes") or [])]
    if retired:
        note += (
            " 暂不开放硬筛：" + "、".join(retired)
            + "（摘要级标签无法可靠覆盖正文中的条件/器件信息，待全文证据级重标验证后再评估）。"
        )
    return {"groups": groups, "note": note}


def parse_user_label_filters(values: list[str] | None) -> list[tuple[str, str]]:
    taxonomy = load_taxonomy()
    result: list[tuple[str, str]] = []
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"label 选项格式应为 axis=value：{raw!r}")
        axis, value = (part.strip() for part in text.split("=", 1))
        if not hard_filter_allowed(taxonomy, axis, value):
            raise ValueError(f"{axis}={value} 不是可硬筛的 label 选项")
        if (axis, value) not in result:
            result.append((axis, value))
    return result


def label_constraints_text(label_filters: list[tuple[str, str]] | None) -> str:
    """Format active label filters for prompts, with their Chinese option names."""

    if not label_filters:
        return "（无）"
    lines: list[str] = []
    for axis, value in label_filters:
        label = _OPTION_LABELS.get(axis, {}).get(value)
        lines.append(f"- {axis}={value}" + (f"（{label}）" if label else ""))
    return "\n".join(lines)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _keywords_for_prompt() -> str:
    digest = hashlib.sha256()
    for name in ("semantic_screen", "semantic_aggregate"):
        p = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(p.read_bytes() if p.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def prefilter_by_labels(
    out_dir: str | Path,
    label_filters: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Positive tag filter over all verified docs.

    A selected tag matches a document when its tag state is ``hit`` or
    ``maybe``; a tag that was not returned is simply not a match.  All selected
    tags must match (AND).  If an explicit filter matches nothing, return no
    candidates; never silently turn it into an unfiltered full-library search.
    """

    out = Path(out_dir).expanduser().resolve()
    db = out / "index.sqlite"
    if not db.is_file():
        raise FileNotFoundError(f"找不到索引：{db}")
    filters = [tuple(f) for f in (label_filters or [])]
    taxonomy = load_taxonomy()
    for axis, value in filters:
        if not hard_filter_allowed(taxonomy, axis, value):
            raise ValueError(f"{axis}={value} 不能作为硬筛条件（泛称/兜底或主焦点轴）")
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT doc_id,title,doi,guidance_json,labels_json,source_path,node_count,block_count"
            " FROM docs WHERE verification_state='verified' ORDER BY doc_id"
        ).fetchall()
        state_maps: list[dict[str, str]] = []
        for axis, value in filters:
            try:
                r = conn.execute(
                    "SELECT doc_id,state FROM doc_labels WHERE axis=? AND value=?",
                    (axis, value),
                ).fetchall()
                state_maps.append({str(x["doc_id"]): str(x["state"]) for x in r})
            except sqlite3.Error:
                state_maps.append({})
    finally:
        conn.close()

    all_entries: list[dict[str, Any]] = []
    hit: list[dict[str, Any]] = []
    maybe: list[dict[str, Any]] = []
    missed = 0
    per_filter = [{"axis": a, "value": v, "hit": 0, "maybe": 0, "missing": 0} for a, v in filters]
    for row in rows:
        entry = {
            "doc_id": row["doc_id"],
            "title": row["title"],
            "doi": row["doi"] or "",
            "score": None,
            "guidance": json.loads(row["guidance_json"] or "{}"),
            "labels": json.loads(row["labels_json"] or "{}"),
            "keywords": (json.loads(row["guidance_json"] or "{}") or {}).get("keywords") or [],
            "source_path": row["source_path"],
            "node_count": row["node_count"],
            "block_count": row["block_count"],
        }
        if not filters:
            entry["label_state"] = "unfiltered"
            entry["label_flags"] = []
            all_entries.append(entry)
            continue
        states: list[str] = []
        flags: list[dict[str, str]] = []
        for pos, (axis, value) in enumerate(filters):
            state = state_maps[pos].get(str(row["doc_id"]), "missing")
            if state not in {"hit", "maybe"}:
                state = "missing"
            per_filter[pos][state] += 1
            states.append(state)
            if state == "maybe":
                flags.append({"axis": axis, "value": value, "reason": "tag_maybe"})
        if all(s == "hit" for s in states):
            outcome = "hit"
        elif all(s in {"hit", "maybe"} for s in states):
            outcome = "maybe"
        else:
            outcome = "missing"
        entry["label_state"] = outcome
        entry["label_flags"] = flags
        all_entries.append(entry)
        if outcome == "hit":
            hit.append(entry)
        elif outcome == "maybe":
            maybe.append(entry)
        else:
            missed += 1

    # hit first, then maybe; keep deterministic doc_id order inside.
    hit.sort(key=lambda e: str(e["doc_id"]))
    maybe.sort(key=lambda e: str(e["doc_id"]))
    if not filters:
        selected = all_entries
    else:
        selected = hit + maybe
    report = {
        "filters": [{"axis": a, "value": v} for a, v in filters],
        "counts": {
            "ranked_total": len(all_entries),
            "matched": len(hit) + len(maybe),
            "hit": len(hit),
            "maybe": len(maybe),
            "not_matched": missed,
            "returned": len(selected),
            "per_filter": per_filter,
        },
        "fallback": False,
        "fallback_reason": "",
        "label_index": "simple_tag_hits",
        "selection_mode": "label_coarse_filter_all_verified_docs",
        "rule": "positive tags only: all selected tags must be hit/maybe; zero matches returns zero candidates (no full-library fallback)",
    }
    return {"results": selected, "report": report, "all_verified": len(all_entries)}


def make_batches(
    candidates: list[dict[str, Any]],
    *,
    char_budget: int = 18000,
    max_docs: int = 10,
) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for cand in candidates:
        text = _guidance_text(cand)
        piece = len(text) + 50
        if current and (size + piece > char_budget or len(current) >= max_docs):
            batches.append(current)
            current, size = [], 0
        current.append(cand)
        size += piece
    if current:
        batches.append(current)
    return batches


def _normalize_receipts(obj: Any, batch_ids: set[str]) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Return accepted receipts, missing ids, invalid notes."""

    raw = obj.get("receipts") if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        raise ValueError("semantic_screen 输出缺少 receipts 数组")
    accepted: dict[str, dict[str, Any]] = {}
    invalid: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            invalid.append("非对象回执")
            continue
        doc_id = str(item.get("doc_id") or "").strip()
        decision = str(item.get("decision") or "").strip().lower()
        reason = " ".join(str(item.get("reason") or "").split())[:500]
        if doc_id not in batch_ids:
            invalid.append(f"本批之外 doc_id={doc_id!r}")
            continue
        if decision not in {"relevant", "irrelevant", "uncertain"}:
            invalid.append(f"{doc_id}: decision 非法 {decision!r}")
            continue
        if doc_id in accepted:
            invalid.append(f"{doc_id}: 重复回执")
            continue
        if not reason:
            invalid.append(f"{doc_id}: reason 为空")
            continue
        accepted[doc_id] = {"doc_id": doc_id, "decision": decision, "reason": reason}
    missing = sorted(batch_ids - set(accepted))
    return accepted, missing, invalid


def screen_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    client: Any,
    budget: TokenBudget | None = None,
    hint: str = "",
    label_filters: list[tuple[str, str]] | None = None,
    normalized_question: str = "",
    batch_char_budget: int = 18000,
    max_batch_docs: int = 10,
    max_workers: int = 3,
    max_retries: int = 2,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Parallel guidance semantic screening with per-doc receipt coverage."""

    work_client = client
    own_budget = None
    if budget is not None and not isinstance(client, BudgetedChatClient):
        work_client = BudgetedChatClient(client, budget)
        own_budget = budget
    candidates = _dedupe_candidates(candidates)
    by_id = {str(c["doc_id"]): c for c in candidates}
    if not candidates:
        return {
            "query": query, "candidate_count": 0, "batch_count": 0, "receipts": {},
            "counts": {d: 0 for d in DECISIONS}, "unprocessed": [], "errors": [],
            "prompt_version": _keywords_for_prompt(), "rounds": 0,
        }
    initial_batches = make_batches(candidates, char_budget=batch_char_budget, max_docs=max_batch_docs)
    prompt_query = _with_hint(query, hint)
    prompt_labels = label_constraints_text(label_filters)
    prompt_normalized = " ".join(str(normalized_question or "").split()) or "（无）"
    pending: list[tuple[list[dict[str, Any]], str]] = [(b, "") for b in initial_batches]
    receipts: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    rounds = 0
    while pending:
        rounds += 1
        results: list[tuple[int, list[dict[str, Any]], str, dict[str, Any] | None, str | None]] = []

        def run_one(idx: int, batch: list[dict[str, Any]], feedback: str) -> tuple[int, list[dict[str, Any]], str, dict[str, Any] | None, str | None]:
            batch_ids = {str(c["doc_id"]) for c in batch}
            batch_text = "\n\n".join(_guidance_text(c) for c in batch)
            prompt = prompts.render(
                "semantic_screen",
                QUERY=prompt_query,
                NORMALIZED_QUESTION=prompt_normalized,
                USER_LABELS=prompt_labels,
                BATCH=batch_text,
                CANDIDATE_COUNT=str(len(batch)),
                FEEDBACK=feedback or "无（首轮筛选）",
            )
            try:
                obj = call_json(work_client, prompt, max_tokens=max_tokens)
                accepted, missing, invalid = _normalize_receipts(obj, batch_ids)
                return idx, batch, {"accepted": accepted, "missing": missing, "invalid": invalid, "prompt_chars": len(prompt)}, None, None
            except Exception as exc:  # isolate worker failure; missing stays explicit
                return idx, batch, {"accepted": {}, "missing": sorted(batch_ids), "invalid": []}, f"{type(exc).__name__}: {exc}", None

        if len(pending) == 1 or max_workers <= 1:
            for idx, (batch, feedback) in enumerate(pending):
                results.append(run_one(idx, batch, feedback))
        else:
            with ThreadPoolExecutor(max_workers=min(int(max_workers), len(pending))) as pool:
                futures = [pool.submit(run_one, idx, batch, feedback) for idx, (batch, feedback) in enumerate(pending)]
                for fut in futures:
                    results.append(fut.result())
        results.sort(key=lambda x: x[0])
        new_pending: list[tuple[list[dict[str, Any]], str]] = []
        for _idx, batch, outcome, err, _ in results:
            for doc_id, rec in outcome["accepted"].items():
                receipts[doc_id] = {**rec, "attempts": rounds}
            if err:
                errors.append({"round": rounds, "doc_ids": [c["doc_id"] for c in batch], "error": err})
            missing = outcome["missing"]
            if missing:
                if rounds <= max_retries:
                    miss_batch = [by_id[x] for x in missing if x in by_id]
                    feedback = (
                        "上一轮回执校验未通过：\n"
                        + ("调用异常：" + err + "\n" if err else "")
                        + ("缺少这些 doc_id 的回执：" + ", ".join(missing) + "\n" if missing else "")
                        + ("无效项：" + "；".join(outcome["invalid"][:10]) + "\n" if outcome["invalid"] else "")
                        + "请重新只输出这些缺少 doc_id 的完整逐篇回执。"
                    )
                    new_pending.append((miss_batch, feedback))
                else:
                    for doc_id in missing:
                        receipts[doc_id] = {
                            "doc_id": doc_id, "decision": "unprocessed",
                            "reason": "语义筛选重试后仍未得到有效逐篇回执：" + (err or "缺少回执或回执非法"),
                            "attempts": rounds, "unprocessed": True,
                        }
            elif outcome["invalid"]:
                errors.append({"round": rounds, "doc_ids": [c["doc_id"] for c in batch], "invalid": outcome["invalid"]})
        pending = new_pending

    counts = {d: 0 for d in DECISIONS}
    for rec in receipts.values():
        counts[rec["decision"]] = counts.get(rec["decision"], 0) + 1
    unprocessed = sorted(d for d, r in receipts.items() if r["decision"] == "unprocessed")
    return {
        "query": query,
        "candidate_count": len(candidates),
        "batch_count": len(initial_batches),
        "batch_char_budget": batch_char_budget,
        "max_batch_docs": max_batch_docs,
        "receipts": receipts,
        "counts": counts,
        "unprocessed": unprocessed,
        "errors": errors,
        "rounds": rounds,
        "prompt_version": _keywords_for_prompt(),
        "coverage_ok": len(receipts) == len(candidates),
    }


def select_representatives(
    query: str,
    screen: dict[str, Any],
    candidates_by_id: dict[str, dict[str, Any]],
    *,
    client: Any,
    max_representatives: int = 8,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    recs = screen.get("receipts") or {}
    eligible = [
        {**recs[d], "title": str((candidates_by_id.get(d) or {}).get("title") or "")}
        for d in sorted(recs)
        if recs[d].get("decision") in {"relevant", "uncertain"}
    ]
    if not eligible:
        return {"themes": [], "selected_doc_ids": [], "notes": "", "eligible_count": 0, "prompt_chars": 0, "fallback": ""}
    prompt = prompts.render(
        "semantic_aggregate",
        QUERY=_with_hint(query),
        RECEIPTS=json.dumps(eligible, ensure_ascii=False, indent=2),
        MAX_REPRESENTATIVES=str(max_representatives),
    )
    allowed = {str(r["doc_id"]) for r in eligible}
    themes: list[dict[str, Any]] = []
    selected: list[str] = []
    notes = ""
    fallback = ""
    try:
        obj = call_json(client, prompt, max_tokens=max_tokens)
        for raw in obj.get("themes") or []:
            if not isinstance(raw, dict):
                continue
            ids = [str(x) for x in raw.get("doc_ids") or [] if str(x) in allowed]
            if ids:
                themes.append({
                    "name": " ".join(str(raw.get("name") or "").split())[:160],
                    "summary": " ".join(str(raw.get("summary") or "").split())[:1200],
                    "doc_ids": ids,
                })
        for raw_id in obj.get("selected_doc_ids") or []:
            doc_id = str(raw_id)
            if doc_id in allowed and doc_id not in selected:
                selected.append(doc_id)
        notes = " ".join(str(obj.get("notes") or "").split())[:1000]
    except Exception as exc:
        fallback = f"aggregate_failed:{type(exc).__name__}"
    if not selected:
        fallback = fallback or "aggregate_selected_none"
        ordered = sorted(eligible, key=lambda r: (0 if r["decision"] == "relevant" else 1, -len(r.get("reason") or ""), r["doc_id"]))
        selected = [r["doc_id"] for r in ordered[:max_representatives]]
    selected = selected[:max_representatives]
    if not themes:
        themes = [{
            "name": "语义筛选保留的候选",
            "summary": "由逐篇回执汇总（聚合模型未给出可用主题，按 relevant/uncertain 回执回退）。",
            "doc_ids": selected,
        }]
    return {"themes": themes, "selected_doc_ids": selected, "notes": notes, "eligible_count": len(eligible),
            "prompt_chars": len(prompt), "fallback": fallback}


def run_semantic_screen(
    out_dir: str | Path,
    query: str,
    *,
    label_filters: list[tuple[str, str]] | None = None,
    normalized_question: str = "",
    client: Any,
    budget: TokenBudget | None = None,
    hint: str = "",
    batch_char_budget: int = 18000,
    max_batch_docs: int = 10,
    max_workers: int = 3,
    max_retries: int = 2,
    max_representatives: int = 8,
    aggregate_max_tokens: int = 8192,
    max_candidates: int = SCREEN_CANDIDATE_LIMIT,
    select_reps: bool = True,
) -> dict[str, Any]:
    """Label prefilter + semantic screening + representative selection (no answer)."""

    if max_candidates < 1:
        raise ValueError("max_candidates 至少为 1")
    coarse = prefilter_by_labels(out_dir, label_filters)
    all_candidates = coarse["results"]
    candidate_total = len(all_candidates)
    capped = candidate_total > max_candidates
    candidates = all_candidates[:max_candidates]
    not_screened = max(0, candidate_total - len(candidates))
    if capped:
        screening_notice = (
            f"label 粗筛后候选 {candidate_total} 篇，超过 {max_candidates} 篇上限；"
            f"本次实际筛选 {len(candidates)} 篇，其余 {not_screened} 篇未纳入本次筛选。"
        )
    else:
        screening_notice = f"本次已筛选 {len(candidates)} 篇文献（上限 {max_candidates} 篇）。"
    counts = coarse["report"].setdefault("counts", {})
    counts["candidate_total_before_limit"] = candidate_total
    counts["screen_limit"] = max_candidates
    counts["screened_count"] = len(candidates)
    counts["not_screened_due_limit"] = not_screened
    coarse["report"]["capped_by_screen_limit"] = capped
    coarse["report"]["screening_notice"] = screening_notice
    before = budget.snapshot() if budget is not None else None
    if budget is not None and not isinstance(client, BudgetedChatClient):
        work_client = BudgetedChatClient(client, budget)
    else:
        work_client = client
    screen = screen_candidates(
        query, candidates, client=work_client, budget=None,
        hint=hint, label_filters=label_filters, normalized_question=normalized_question,
        batch_char_budget=batch_char_budget, max_batch_docs=max_batch_docs,
        max_workers=max_workers, max_retries=max_retries,
    )
    by_id = {str(c["doc_id"]): c for c in candidates}
    if select_reps:
        selection = select_representatives(
            query, screen, by_id, client=work_client, max_representatives=max_representatives,
            max_tokens=aggregate_max_tokens,
        )
        screen["selected_doc_ids"] = selection["selected_doc_ids"]
        screen["themes"] = selection["themes"]
        screen["aggregate_notes"] = selection["notes"]
        screen["aggregate_fallback"] = selection["fallback"]
    else:
        # Main synthesis covers relevant guidance only (uncertain is not
        # included); no 8-paper representative pre-selection is needed.
        eligible_count = sum(
            1 for rec in (screen.get("receipts") or {}).values()
            if rec.get("decision") == "relevant"
        )
        selection = {
            "themes": [], "selected_doc_ids": [], "notes": "",
            "eligible_count": eligible_count, "prompt_chars": 0, "fallback": "",
        }
        screen["selected_doc_ids"] = []
        screen["themes"] = []
        screen["aggregate_notes"] = ""
        screen["aggregate_fallback"] = ""
    if before is not None and budget is not None:
        screen["budget"] = {"before": before, "after": budget.snapshot()}
    # Screened candidate ordering for display: relevant, uncertain, unprocessed, irrelevant last.
    rank = {"relevant": 0, "uncertain": 1, "unprocessed": 2, "irrelevant": 3}
    recs = screen.get("receipts") or {}
    screened = []
    for c in candidates:
        did = str(c["doc_id"])
        rec = recs.get(did) or {"decision": "unprocessed", "reason": "no receipt"}
        item = dict(c)
        item["screen_decision"] = rec.get("decision")
        item["screen_reason"] = rec.get("reason") or ""
        item["screen_attempts"] = rec.get("attempts")
        screened.append(item)
    screened.sort(key=lambda e: (rank.get(str(e.get("screen_decision")), 9), str(e["doc_id"])))
    return {
        "coarse": coarse,
        "candidates": candidates,
        "screen": screen,
        "screened": screened,
        "selection": selection,
        "screening_limit": max_candidates,
        "candidate_count_before_limit": candidate_total,
        "screen_candidate_count": len(candidates),
        "capped_by_limit": capped,
        "not_screened_count": not_screened,
        "screening_notice": screening_notice,
    }
