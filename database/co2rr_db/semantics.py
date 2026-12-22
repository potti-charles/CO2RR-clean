"""语义归并与比较口径：AI 提议 + 独立 AI 复核 + 程序确定性落地。

原则（2026-12-18 用户确定，见根目录 工作日志.md）：
- 语义判断（这是哪种物理量、什么基准、哪些计算记录支撑主结论、按什么口径比较）
  交给 AI；一次不确定可以重试，并让另一个独立上下文的 AI 复核前一个 AI 的成果。
- 程序只做确定性工作：批次切分、覆盖/枚举/引用校验、单位换算、数值范围、
  过滤与排序执行；不裁决语义等价，不改数值，不丢证据。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from . import prompts
from .constants import CONFIDENCE_LEVELS, METRIC_SPECS, SEMANTIC_VERSION
from .models import (
    ComputationalRecord,
    ConditionSet,
    Conflict,
    Document,
    Issue,
    Measurement,
    Sample,
)
from .standardize import convert_unit
from .tiers import assign_tiers

RECLASSIFY_TARGET_METRICS = ("other", "descriptor_value")
SYSTEM = (
    "你是 CO2RR 数据层的语义复核员。只根据用户给出的原文证据判断，不得引入外部知识；"
    "不确定就明确标注，不要猜。只输出 JSON 对象，不要 Markdown 围栏或解释文字。"
)


# ---------------------------------------------------------------------------
# 视图构建（喂给 AI 的紧凑输入；ref 一律是真实 ID）
# ---------------------------------------------------------------------------


def _vocab_text() -> str:
    lines = []
    for key, spec in METRIC_SPECS.items():
        desc = spec.get("desc")
        suffix = f" — {desc}" if desc else ""
        lines.append(f"- {key}（单位：{spec.get('unit') or '按原文'}）{suffix}")
    return "\n".join(lines)


def _condition_view(condition: ConditionSet | None) -> dict[str, Any]:
    if condition is None:
        return {}
    data = asdict(condition)
    keys = (
        "potential_V_RHE",
        "potential_original_V",
        "potential_reference",
        "ir_corrected",
        "electrolyte_composition",
        "electrolyte_concentration_M",
        "electrolyte_pH",
        "device",
        "temperature_C",
        "mode",
        "duration_h",
    )
    return {key: data[key] for key in keys if data.get(key) not in (None, "", [], {})}


def _measurement_view(
    m: Measurement,
    samples: dict[str, Sample],
    conditions: dict[str, ConditionSet],
) -> dict[str, Any]:
    sample = samples.get(m.sample_id)
    return {
        "ref": m.measurement_id,
        "kind": "measurement",
        "sample": sample.label if sample else "",
        "sample_role": sample.role if sample else "",
        "product": m.product,
        "product_role": m.product_role,
        "metric_raw": m.metric,
        "value": m.value,
        "unit": m.unit,
        "basis": m.basis,
        "normalization": m.normalization,
        "record_role": m.record_role,
        "origin": m.origin,
        "condition": _condition_view(conditions.get(m.condition_id)),
        "evidence": [
            {"block_id": e.block_id, "quote": e.quote, "level": e.level}
            for e in m.evidence
        ],
    }


def _comp_view(r: ComputationalRecord, samples: dict[str, Sample]) -> dict[str, Any]:
    result = r.result or {}
    sample = samples.get(r.sample_id) if r.sample_id else None
    model = r.model or {}
    method = r.method or {}
    return {
        "ref": r.record_id,
        "kind": "computational",
        "sample": sample.label if sample else "",
        "metric_raw": str(result.get("metric") or ""),
        "value": result.get("value_original"),
        "unit": result.get("unit_original"),
        "reaction_step": result.get("reaction_step") or "",
        "reference_state": result.get("reference_state") or "",
        "model_facet": model.get("facet") or "",
        "adsorbates": model.get("adsorbates") or [],
        "method": method.get("code") or "",
        "record_role": r.record_role,
        "origin": r.origin,
        "evidence": [
            {"block_id": e.block_id, "quote": e.quote, "level": e.level}
            for e in r.evidence
        ],
    }


def _main_claim_text(doc: Document) -> str:
    main_ids = set(doc.main_claim_ids)
    texts = [c.text for c in doc.claims if c.claim_id in main_ids and c.text]
    return " ".join(texts)[:2000] or "（无主结论）"


def _blocks_text(views: list[dict[str, Any]], blocks: dict[str, str]) -> str:
    wanted: list[str] = []
    for view in views:
        for e in view.get("evidence") or []:
            bid = str(e.get("block_id") or "")
            if bid and bid not in wanted:
                wanted.append(bid)
    lines = []
    for bid in wanted:
        text = (blocks or {}).get(bid, "（block 缺失）")
        if len(text) > 1200:
            text = text[:1200] + "…"
        lines.append(f"[{bid}] {text}")
    return "\n\n".join(lines) if lines else "（无）"


# ---------------------------------------------------------------------------
# 1) 物理量语义归并：AI 提议 -> 独立 AI 复核 ->（必要时带反馈重提）-> 确定性落地
# ---------------------------------------------------------------------------


def build_reclassify_batches(
    doc: Document, batch_size: int = 60
) -> list[list[dict[str, Any]]]:
    samples = {s.sample_id: s for s in doc.samples}
    conditions = {c.condition_id: c for c in doc.condition_sets}
    targets: list[dict[str, Any]] = [
        _measurement_view(m, samples, conditions)
        for m in doc.measurements
        if m.metric in RECLASSIFY_TARGET_METRICS
    ]
    targets.extend(
        _comp_view(r, samples)
        for r in doc.computational_records
        if str((r.result or {}).get("metric") or "") in RECLASSIFY_TARGET_METRICS
    )
    size = max(1, int(batch_size))
    return [targets[i : i + size] for i in range(0, len(targets), size)]


def _reclassify_prompt(
    doc: Document,
    views: list[dict[str, Any]],
    blocks: dict[str, str],
    feedback: Any = None,
) -> str:
    return prompts.render_prompt(
        "reclassify",
        TITLE=doc.title,
        DOC_ID=doc.doc_id,
        ARTICLE_TYPE=doc.article_type,
        STREAMS=json.dumps(doc.streams, ensure_ascii=False),
        MAIN_CLAIM=_main_claim_text(doc),
        VOCAB=_vocab_text(),
        RECORDS=json.dumps(views, ensure_ascii=False, indent=1),
        BLOCKS=_blocks_text(views, blocks),
        FEEDBACK=json.dumps(feedback, ensure_ascii=False, indent=1)
        if feedback is not None
        else "（无）",
    )


def _reclassify_review_prompt(
    doc: Document,
    views: list[dict[str, Any]],
    blocks: dict[str, str],
    proposal: dict[str, Any],
) -> str:
    return prompts.render_prompt(
        "reclassify_review",
        TITLE=doc.title,
        DOC_ID=doc.doc_id,
        VOCAB=_vocab_text(),
        RECORDS=json.dumps(views, ensure_ascii=False, indent=1),
        BLOCKS=_blocks_text(views, blocks),
        PROPOSAL=json.dumps(proposal, ensure_ascii=False, indent=1),
    )


def _coverage_errors(views: list[dict[str, Any]], proposal: dict[str, Any]) -> list[str]:
    expected = {v["ref"] for v in views}
    got: list[str] = []
    for item in proposal.get("records") or []:
        if isinstance(item, dict) and item.get("ref"):
            got.append(str(item["ref"]))
    errors = []
    missing = sorted(expected - set(got))
    extra = sorted(set(got) - expected)
    dup = sorted({x for x in got if got.count(x) > 1})
    if missing:
        errors.append(f"遗漏记录：{missing[:10]}")
    if extra:
        errors.append(f"多出记录：{extra[:10]}")
    if dup:
        errors.append(f"重复覆盖：{dup[:10]}")
    return errors


def run_reclassify(
    client: Any,
    doc: Document,
    *,
    blocks: dict[str, str] | None = None,
    batch_size: int = 60,
    max_attempts: int = 2,
    verbose: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """逐批跑 AI 归并提议 + 独立复核；返回可应用的映射与摘要。

    结构性失败（覆盖不全/重复）或复核 revise 且重试后仍未通过的记录，
    一律不进入 accepted——保持原 metric，由调用方记 issue。
    """
    blocks = blocks or {}
    accepted: dict[str, dict[str, Any]] = {}
    proposed_quantities: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "semantic_version": SEMANTIC_VERSION,
        "prompt_version": prompts.semantic_prompt_version(),
        "batches": [],
        "accepted": 0,
        "rejected": 0,
    }
    for index, views in enumerate(build_reclassify_batches(doc, batch_size), start=1):
        if not views:
            continue
        batch_summary: dict[str, Any] = {
            "batch": index,
            "records": len(views),
            "attempts": [],
        }
        feedback: Any = None
        proposal: dict[str, Any] | None = None
        review: dict[str, Any] | None = None
        ok = False
        for _attempt in range(1, max(1, max_attempts) + 1):
            proposal = client.chat_json(
                _reclassify_prompt(doc, views, blocks, feedback),
                system=SYSTEM,
                max_tokens=32768,
            )
            coverage = _coverage_errors(views, proposal)
            if coverage:
                batch_summary["attempts"].append(
                    {"coverage_errors": coverage}
                )
                feedback = {"problems": [{"detail": "；".join(coverage)}]}
                continue
            review = client.chat_json(
                _reclassify_review_prompt(doc, views, blocks, proposal),
                system=SYSTEM,
                max_tokens=16384,
            )
            batch_summary["attempts"].append(
                {
                    "verdict": review.get("verdict"),
                    "problem_count": len(review.get("problems") or []),
                }
            )
            if str(review.get("verdict") or "").lower() == "accept":
                ok = True
                break
            feedback = review
        if review is not None and not ok:
            batch_summary["last_review"] = review
        if not ok or proposal is None:
            batch_summary["status"] = "rejected"
            summary["rejected"] += len(views)
            summary["batches"].append(batch_summary)
            continue
        problem_refs = {
            str(p.get("ref"))
            for p in review.get("problems") or []
            if isinstance(p, dict) and p.get("ref")
        }
        applied_here = 0
        for item in proposal.get("records") or []:
            ref = str(item.get("ref") or "")
            if not ref or ref in problem_refs:
                continue
            accepted[ref] = item
            applied_here += 1
        batch_summary["status"] = "accepted"
        batch_summary["applied"] = applied_here
        batch_summary["blocked_by_review"] = len(problem_refs)
        summary["accepted"] += applied_here
        summary["rejected"] += len(views) - applied_here
        for q in proposal.get("proposed_quantities") or []:
            if isinstance(q, dict) and q.get("key"):
                proposed_quantities.append(q)
        summary["batches"].append(batch_summary)
        if verbose:
            print(
                f"[reclassify] batch {index}: {applied_here}/{len(views)} accepted, "
                f"blocked={len(problem_refs)}",
                flush=True,
            )
    summary["proposed_quantities"] = proposed_quantities
    return accepted, summary


def apply_reclassification(
    doc: Document,
    accepted: dict[str, dict[str, Any]],
    summary: dict[str, Any] | None = None,
) -> list[Issue]:
    """确定性落地：只接受词表内的 quantity_key；单位换算失败保留原单位。"""
    issues: list[Issue] = []
    summary = summary if summary is not None else {"proposed_quantities": []}
    measurements = {m.measurement_id: m for m in doc.measurements}
    records = {r.record_id: r for r in doc.computational_records}
    target_keys = set(RECLASSIFY_TARGET_METRICS)
    for ref, item in accepted.items():
        key = str(item.get("quantity_key") or "").strip()
        reason = str(item.get("reason") or "")[:300]
        if key not in METRIC_SPECS or key in target_keys:
            issues.append(
                Issue(
                    code="W_QUANTITY_PROPOSED",
                    message=(
                        f"AI 提出/未采纳的 quantity_key={key!r}"
                        + (f"（{reason}）" if reason else "")
                        + "；记录保持原 metric，待词表扩展"
                    ),
                    severity="warning",
                    owner_type="semantic",
                    owner_id=ref,
                )
            )
            continue
        spec = METRIC_SPECS[key]
        confidence = str(item.get("confidence") or "medium")
        if confidence not in CONFIDENCE_LEVELS:
            confidence = "medium"
        basis_key = str(item.get("basis_key") or "")[:200]
        if ref in measurements:
            m = measurements[ref]
            if m.metric not in target_keys:
                continue
            old = m.metric
            target_unit = spec.get("unit")
            new_value, new_unit = m.value, m.unit
            if m.value is not None and target_unit:
                converted, unit_used, error = convert_unit(
                    float(m.value), m.unit or "", str(target_unit)
                )
                if error is not None:
                    # 单位换算失败时不能改 metric：否则校验必然报单位不匹配。
                    # 保持原 metric，登记待处理，不猜、不硬换。
                    issues.append(
                        Issue(
                            code="W_UNIT_NOT_CONVERTED",
                            message=(
                                f"{key}: 无法把 {m.unit!r} 换算成 {target_unit!r}，"
                                f"保持 metric={old!r} 不变（AI 判断：{reason}）"
                            ),
                            severity="warning",
                            owner_type="measurement",
                            owner_id=ref,
                        )
                    )
                    continue
                new_value, new_unit = converted, unit_used
            m.metric = key
            m.metric_raw = old
            m.semantic_basis = basis_key
            m.semantic_confidence = confidence
            m.value = new_value
            m.unit = new_unit
            issues.append(
                Issue(
                    code="W_METRIC_RECLASSIFIED",
                    message=f"metric {old} -> {key}（{reason}）",
                    severity="warning",
                    owner_type="measurement",
                    owner_id=ref,
                )
            )
        elif ref in records:
            r = records[ref]
            result = r.result if isinstance(r.result, dict) else {}
            if str(result.get("metric") or "") not in RECLASSIFY_TARGET_METRICS:
                continue
            old = str(result.get("metric") or "")
            result["metric"] = key
            result["metric_raw"] = old
            result["semantic_basis"] = basis_key
            result["semantic_confidence"] = confidence
            r.result = result
            issues.append(
                Issue(
                    code="W_METRIC_RECLASSIFIED",
                    message=f"计算记录 metric {old} -> {key}（{reason}）",
                    severity="warning",
                    owner_type="computational_record",
                    owner_id=ref,
                )
            )
    assign_tiers(doc)
    doc.issues.extend(issues)
    return issues


# ---------------------------------------------------------------------------
# 2) 计算分支 core 路径：AI 挑选支撑主结论的计算记录 -> 独立复核 -> 落地
# ---------------------------------------------------------------------------


def _core_links_records(doc: Document) -> list[dict[str, Any]]:
    samples = {s.sample_id: s for s in doc.samples}
    return [_comp_view(r, samples) for r in doc.computational_records]


def run_core_links(
    client: Any, doc: Document, *, max_attempts: int = 2, verbose: bool = False
) -> tuple[list[str], dict[str, Any]]:
    if not doc.computational_records:
        return [], {"status": "no_computational_records"}
    views = _core_links_records(doc)
    feedback: Any = None
    review: dict[str, Any] | None = None
    for _attempt in range(1, max(1, max_attempts) + 1):
        proposal = client.chat_json(
            prompts.render_prompt(
                "core_links",
                TITLE=doc.title,
                DOC_ID=doc.doc_id,
                MAIN_CLAIM=_main_claim_text(doc),
                RECORDS=json.dumps(views, ensure_ascii=False, indent=1),
                FEEDBACK=json.dumps(feedback, ensure_ascii=False, indent=1)
                if feedback is not None
                else "（无）",
            ),
            system=SYSTEM,
            max_tokens=16384,
        )
        review = client.chat_json(
            prompts.render_prompt(
                "core_links_review",
                TITLE=doc.title,
                DOC_ID=doc.doc_id,
                MAIN_CLAIM=_main_claim_text(doc),
                RECORDS=json.dumps(views, ensure_ascii=False, indent=1),
                PROPOSAL=json.dumps(proposal, ensure_ascii=False, indent=1),
            ),
            system=SYSTEM,
            max_tokens=16384,
        )
        if str(review.get("verdict") or "").lower() == "accept":
            known = {r.record_id for r in doc.computational_records}
            key_ids = [str(x) for x in proposal.get("key_record_ids") or [] if str(x) in known]
            if verbose:
                print(f"[core-links] accepted {len(key_ids)} records", flush=True)
            return key_ids, {
                "status": "accepted",
                "main_question": proposal.get("main_question"),
                "reasons": proposal.get("reasons"),
                "review_notes": review.get("notes"),
            }
        feedback = review
    return [], {"status": "rejected", "last_review": review}


def apply_core_links(doc: Document, key_ids: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    if not key_ids:
        return issues
    main_ids = set(doc.main_claim_ids)
    known = {r.record_id for r in doc.computational_records}
    accepted = sorted({i for i in key_ids if i in known})
    linked = 0
    for claim in doc.claims:
        if claim.claim_id in main_ids:
            before = set(claim.support_computational_ids)
            claim.support_computational_ids = sorted(before | set(accepted))
            linked += 1
    if linked:
        issues.append(
            Issue(
                code="W_METRIC_RECLASSIFIED",
                message=(
                    f"AI 复核通过后为 {linked} 条主 claim 关联 "
                    f"{len(accepted)} 条支撑计算记录（core 路径）"
                ),
                severity="info",
                owner_type="semantic",
                owner_id=doc.doc_id,
            )
        )
    assign_tiers(doc)
    doc.issues.extend(issues)
    return issues


# ---------------------------------------------------------------------------
# 2b) 试点复核通过的“逻辑结果 / 原文提及”归并方案正式落库
# ---------------------------------------------------------------------------


def apply_semantic_merge_plan(
    doc: Document,
    *,
    sample_groups: list[dict[str, Any]],
    result_groups: list[dict[str, Any]],
) -> list[Issue]:
    """把 AI 提议 + 独立 AI 复核通过的归并方案写进 Document（确定性校验）。

    - 样品别名：同组样品写 sample_group_id=组内第一个成员的 sample_id（规范样品）。
    - same_result：组内所有 measurement 设同一 logical_result_id/status；选代表
      （层级最高→条件最完整→证据最多→原文顺序），把其他提及的 evidence 合并进
      代表记录（按 block_id+quote 去重），不丢任何原文引文。
    - conflict：不合并数值；写入 doc.conflicts，保留双方。
    - 覆盖校验：所有 sample / measurement 必须恰好出现一次。
    """
    issues: list[Issue] = []
    samples = {s.sample_id: s for s in doc.samples}
    measurements = {m.measurement_id: m for m in doc.measurements}
    seen_samples: list[str] = []
    seen_measurements: list[str] = []
    for g in sample_groups:
        seen_samples.extend(g.get("members") or [])
    for g in result_groups:
        seen_measurements.extend(g.get("members") or [])
    if sorted(seen_samples) != sorted(samples):
        raise ValueError("sample_groups 覆盖不完整或重复")
    if sorted(seen_measurements) != sorted(measurements):
        raise ValueError("result_groups 覆盖不完整或重复")

    merged_sample_groups = 0
    for g in sample_groups:
        members = g.get("members") or []
        if not members:
            continue
        canonical_id = str(members[0])
        if canonical_id not in samples:
            continue
        for sid in members:
            if sid in samples:
                samples[sid].sample_group_id = canonical_id
        if len(members) > 1:
            merged_sample_groups += 1

    conditions = {c.condition_id: c for c in doc.condition_sets}
    order = {m.measurement_id: i for i, m in enumerate(doc.measurements)}
    tier_rank = {"core": 3, "supporting": 2, "detail": 1}

    def condition_score(m: Measurement) -> int:
        cond = conditions.get(m.condition_id)
        if cond is None:
            return 0
        data = asdict(cond)
        skipped = {"condition_id", "scope", "scope_ref", "provenance", "evidence", "missing", "notes"}
        return sum(
            1 for k, v in data.items() if k not in skipped and v not in (None, "", [], {})
        )

    same_groups = 0
    conflicts_added = 0
    for g in result_groups:
        members = [measurements[x] for x in (g.get("members") or []) if x in measurements]
        if not members:
            continue
        gid = str(g.get("group_id") or members[0].measurement_id)
        status = str(g.get("status") or "single")
        for m in members:
            m.logical_result_id = gid
            m.logical_result_status = status
            m.logical_representative = False
        if status == "same_result" and len(members) > 1:
            values = [m.value for m in members]
            units = {m.unit for m in members}
            if any(v is None for v in values) or max(values) - min(values) > 1e-9 or len(units) != 1:
                raise ValueError(
                    f"same_result 组 {gid} 的数值/单位不一致，拒绝合并：{values} {units}"
                )
            rep = max(
                members,
                key=lambda m: (
                    tier_rank.get(m.tier, 0),
                    condition_score(m),
                    len(m.evidence),
                    -order.get(m.measurement_id, 0),
                ),
            )
            rep.logical_representative = True
            existing = {(e.block_id, e.quote) for e in rep.evidence}
            for other in members:
                if other is rep:
                    continue
                for e in other.evidence:
                    marker = (e.block_id, e.quote)
                    if marker not in existing:
                        rep.evidence.append(e)
                        existing.add(marker)
            same_groups += 1
        elif status == "conflict" and len(members) > 1:
            conflict_id = f"{doc.doc_id}::logical::{gid}"
            if not any(c.conflict_id == conflict_id for c in doc.conflicts):
                values = []
                for m in members:
                    s = samples.get(m.sample_id)
                    if s is not None and s.sample_group_id and s.sample_group_id in samples:
                        canonical_label = samples[s.sample_group_id].label
                    else:
                        canonical_label = s.label if s is not None else ""
                    values.append(
                        {
                            "measurement_id": m.measurement_id,
                            "value": m.value,
                            "unit": m.unit,
                            "sample_label": canonical_label,
                            "quote": m.evidence[0].quote if m.evidence else "",
                        }
                    )
                doc.conflicts.append(
                    Conflict(
                        conflict_id=conflict_id,
                        key=str(g.get("summary") or gid),
                        field="value",
                        values=values,
                        status="open",
                    )
                )
                conflicts_added += 1
                issues.append(
                    Issue(
                        code="W_CONFLICT",
                        message=f"AI 归并后保留冲突组 {gid}：{g.get('summary') or ''}",
                        severity="warning",
                        owner_type="semantic",
                        owner_id=doc.doc_id,
                    )
                )
    doc.meta["semantic_merge"] = {
        "status": "applied",
        "sample_groups": len(sample_groups),
        "merged_sample_groups": merged_sample_groups,
        "result_groups": len(result_groups),
        "merged_same_result_groups": same_groups,
        "conflicts_added": conflicts_added,
    }
    summary_issue = Issue(
        code="W_SEMANTIC_MERGE_APPLIED",
        message=(
            f"已落库 AI 复核通过的归并：样品 {len(samples)} 条→{len(sample_groups)} 组，"
            f"测量 {len(measurements)} 条→{len(result_groups)} 组（same_result {same_groups} 组、"
            f"conflict {conflicts_added} 组）"
        ),
        severity="info",
        owner_type="semantic",
        owner_id=doc.doc_id,
    )
    issues.append(summary_issue)
    doc.issues.extend(issues)
    return issues


# ---------------------------------------------------------------------------
# 3) 比较口径：AI 定义口径 + 独立复核 -> 程序确定性执行
# ---------------------------------------------------------------------------


def _collect_rows(connection: Any) -> list[dict[str, Any]]:
    from .store import load_document

    rows: list[dict[str, Any]] = []
    doc_ids = [
        r["doc_id"]
        for r in connection.execute("SELECT doc_id FROM documents ORDER BY doc_id")
    ]
    for doc_id in doc_ids:
        doc = load_document(connection, doc_id)
        if doc is None:
            continue
        assign_tiers(doc)
        samples = {s.sample_id: s for s in doc.samples}
        conditions = {c.condition_id: c for c in doc.condition_sets}
        conflict_texts = [
            json.dumps(
                {"key": c.key, "field": c.field, "values": c.values},
                ensure_ascii=False,
            )
            for c in doc.conflicts
        ]
        # 样品别名：使用规范化样品组的标签（sample_group_id 指向规范样品的 sample_id）
        sample_label_by_id: dict[str, str] = {}
        for s in doc.samples:
            canonical = samples.get(s.sample_group_id) if s.sample_group_id else None
            sample_label_by_id[s.sample_id] = (canonical.label if canonical else s.label)

        def evidence_brief(evidence_items: list[Any]) -> list[dict[str, Any]]:
            return [
                {
                    "block_id": e.block_id,
                    "quote": e.quote,
                    "section_path": list(e.section_path or []),
                    "level": e.level,
                    "verified_against": e.verified_against,
                }
                for e in evidence_items
            ]

        tier_rank = {"core": 3, "supporting": 2, "detail": 1}
        logical_members: dict[str, list[Measurement]] = {}
        for m in doc.measurements:
            if m.logical_result_status == "same_result" and m.logical_result_id:
                logical_members.setdefault(m.logical_result_id, []).append(m)
        consumed: set[str] = set()
        for m in doc.measurements:
            members = logical_members.get(m.logical_result_id or "", [])
            if m.logical_result_status == "same_result" and len(members) > 1:
                # 同一逻辑结果只出一行：代表记录 + 合并全部提及证据
                if m.measurement_id in consumed:
                    continue
                consumed.update(x.measurement_id for x in members)
                rep = next(
                    (x for x in members if x.logical_representative), members[0]
                )
                label = sample_label_by_id.get(rep.sample_id, "")
                merged_evidence = []
                seen_markers: set[tuple[str, str]] = set()
                for x in members:
                    for e in x.evidence:
                        marker = (str(e.block_id or ""), str(e.quote or ""))
                        if marker not in seen_markers:
                            seen_markers.add(marker)
                            merged_evidence.append(e)
                tier = max(
                    (x.tier for x in members),
                    key=lambda t: tier_rank.get(t, 0),
                )
                rows.append(
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "kind": "measurement",
                        "record_id": rep.measurement_id,
                        "member_measurement_ids": [x.measurement_id for x in members],
                        "logical_result_id": rep.logical_result_id,
                        "logical_result_status": "same_result",
                        "sample": label,
                        "product": rep.product,
                        "metric": rep.metric,
                        "value": rep.value,
                        "unit": rep.unit,
                        "tier": tier,
                        "record_role": rep.record_role,
                        "origin": rep.origin,
                        "derived": any(bool(x.derived_from) for x in members),
                        "condition": _condition_view(conditions.get(rep.condition_id)),
                        "evidence_levels": sorted({e.level for e in merged_evidence}),
                        "verified_against": sorted(
                            {e.verified_against for e in merged_evidence}
                        ),
                        "evidence": evidence_brief(merged_evidence),
                        "conflicts": [
                            t
                            for t in conflict_texts
                            if (rep.product and rep.product in t)
                            or (label and label in t)
                        ],
                    }
                )
                continue
            sample = samples.get(m.sample_id)
            label = sample_label_by_id.get(
                m.sample_id, sample.label if sample else ""
            )
            rows.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "kind": "measurement",
                    "record_id": m.measurement_id,
                    "member_measurement_ids": [m.measurement_id],
                    "logical_result_id": m.logical_result_id,
                    "logical_result_status": m.logical_result_status,
                    "sample": label,
                    "product": m.product,
                    "metric": m.metric,
                    "value": m.value,
                    "unit": m.unit,
                    "tier": m.tier,
                    "record_role": m.record_role,
                    "origin": m.origin,
                    "derived": bool(m.derived_from),
                    "condition": _condition_view(conditions.get(m.condition_id)),
                    "evidence_levels": sorted({e.level for e in m.evidence}),
                    "verified_against": sorted({e.verified_against for e in m.evidence}),
                    "evidence": evidence_brief(m.evidence),
                    "conflicts": [
                        t
                        for t in conflict_texts
                        if (m.product and m.product in t)
                        or (label and label in t)
                    ],
                }
            )
        for r in doc.computational_records:
            result = r.result or {}
            value = result.get("value_original")
            if value is None or not isinstance(value, (int, float)):
                continue
            sample = samples.get(r.sample_id) if r.sample_id else None
            comp_label = sample_label_by_id.get(
                r.sample_id, sample.label if sample else ""
            )
            rows.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "kind": "computational",
                    "record_id": r.record_id,
                    "sample": comp_label,
                    "product": str(result.get("metric") or ""),
                    "metric": str(result.get("metric") or ""),
                    "value": float(value),
                    "unit": str(result.get("unit_original") or ""),
                    "tier": r.tier,
                    "record_role": r.record_role,
                    "origin": r.origin,
                    "derived": False,
                    "condition": {},
                    "evidence_levels": sorted({e.level for e in r.evidence}),
                    "verified_against": sorted({e.verified_against for e in r.evidence}),
                    "conflicts": [],
                }
            )
    return rows


def _rows_brief(rows: list[dict[str, Any]], limit: int = 400) -> str:
    lines = []
    for row in rows[:limit]:
        cond = row.get("condition") or {}
        cond_text = "; ".join(
            f"{k}={v}" for k, v in cond.items() if v not in (None, "", [], {})
        )
        lines.append(
            f"- {row['doc_id']} | {row['kind']} | {row['record_id']}"
            f" | 样品={row['sample']} | 产物={row['product']}"
            f" | metric={row['metric']} | {row['value']} {row['unit']}"
            f" | tier={row['tier']} | role={row['record_role']}"
            f" | origin={row['origin']} | derived={row['derived']} | {cond_text}"
        )
    if len(rows) > limit:
        lines.append(f"（其余 {len(rows) - limit} 条略）")
    return "\n".join(lines) or "（空）"


def _db_summary(rows: list[dict[str, Any]]) -> str:
    docs = {r["doc_id"]: r["title"] for r in rows}
    metrics: dict[str, int] = {}
    products: dict[str, int] = {}
    samples: dict[str, int] = {}
    tiers: dict[str, int] = {}
    for row in rows:
        metrics[row["metric"]] = metrics.get(row["metric"], 0) + 1
        if row["product"]:
            products[row["product"]] = products.get(row["product"], 0) + 1
        if row["sample"]:
            samples[row["sample"]] = samples.get(row["sample"], 0) + 1
        tiers[row["tier"]] = tiers.get(row["tier"], 0) + 1
    return json.dumps(
        {
            "documents": docs,
            "metric_counts": metrics,
            "product_counts": products,
            "sample_counts": dict(list(samples.items())[:30]),
            "tier_counts": tiers,
        },
        ensure_ascii=False,
        indent=1,
    )


def _normalize_scope(scope: dict[str, Any]) -> dict[str, Any]:
    """确定性口径：非法值回退到保守默认，不猜语义。"""
    clean: dict[str, Any] = {}
    clean["metrics"] = [str(x) for x in scope.get("metrics") or [] if str(x)]
    clean["products"] = [str(x) for x in scope.get("products") or []]
    clean["direction"] = (
        "min" if str(scope.get("direction") or "").lower() == "min" else "max"
    )
    tiers = [str(x) for x in scope.get("allowed_tiers") or []]
    clean["allowed_tiers"] = [
        t for t in tiers if t in ("core", "supporting", "detail")
    ] or ["core"]
    origins = [str(x) for x in scope.get("allowed_origins") or []]
    clean["allowed_origins"] = origins or [
        "this_work_experimental",
        "this_work_computational",
    ]
    clean["include_derived"] = bool(scope.get("include_derived"))
    clean["exclude_estimated_from_figure"] = bool(
        scope.get("exclude_estimated_from_figure", True)
    )
    for key in ("potential_min", "potential_max"):
        value = scope.get(key)
        clean[key] = float(value) if isinstance(value, (int, float)) else None
    for key in ("electrolyte_contains", "sample_label_contains", "unit"):
        value = scope.get(key)
        clean[key] = str(value).strip() if value else None
    clean["notes"] = [str(x) for x in scope.get("notes") or []]
    clean["unresolved"] = [str(x) for x in scope.get("unresolved") or []]
    return clean


def execute_compare_scope(
    rows: list[dict[str, Any]], scope: dict[str, Any], top: int | None = None
) -> dict[str, Any]:
    """确定性执行：过滤、单位换算、排序全部由程序完成；不改数值。"""
    scope = _normalize_scope(scope)
    metrics = set(scope["metrics"])
    products = {p.casefold() for p in scope["products"]}
    excluded: dict[str, int] = {
        "metric_mismatch": 0,
        "product_mismatch": 0,
        "tier_not_allowed": 0,
        "origin_not_allowed": 0,
        "derived_excluded": 0,
        "estimated_from_figure": 0,
        "potential_out_of_range": 0,
        "potential_missing": 0,
        "electrolyte_mismatch": 0,
        "sample_mismatch": 0,
        "no_value": 0,
        "unit_not_comparable": 0,
    }
    first_metric = next(iter(scope["metrics"]), "")
    target_unit = scope.get("unit") or (
        METRIC_SPECS.get(first_metric) or {}
    ).get("unit")
    eligible: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        if row["metric"] not in metrics:
            excluded["metric_mismatch"] += 1
            continue
        if products and str(row["product"] or "").casefold() not in products:
            excluded["product_mismatch"] += 1
            continue
        if row["tier"] not in scope["allowed_tiers"]:
            excluded["tier_not_allowed"] += 1
            continue
        if row["origin"] not in scope["allowed_origins"]:
            excluded["origin_not_allowed"] += 1
            continue
        if row["derived"] and not scope["include_derived"]:
            excluded["derived_excluded"] += 1
            continue
        if scope["exclude_estimated_from_figure"] and "estimated_from_figure" in (
            row.get("evidence_levels") or []
        ):
            excluded["estimated_from_figure"] += 1
            continue
        condition = row.get("condition") or {}
        if scope["potential_min"] is not None or scope["potential_max"] is not None:
            potential = condition.get("potential_V_RHE")
            if potential is None:
                excluded["potential_missing"] += 1
                continue
            if scope["potential_min"] is not None and potential < scope["potential_min"]:
                excluded["potential_out_of_range"] += 1
                continue
            if scope["potential_max"] is not None and potential > scope["potential_max"]:
                excluded["potential_out_of_range"] += 1
                continue
        if scope["electrolyte_contains"]:
            electrolyte = str(condition.get("electrolyte_composition") or "")
            if scope["electrolyte_contains"].casefold() not in electrolyte.casefold():
                excluded["electrolyte_mismatch"] += 1
                continue
        if scope["sample_label_contains"]:
            label = str(row.get("sample") or "")
            if scope["sample_label_contains"].casefold() not in label.casefold():
                excluded["sample_mismatch"] += 1
                continue
        value = row.get("value")
        if value is None or not isinstance(value, (int, float)):
            excluded["no_value"] += 1
            continue
        converted = float(value)
        unit_flag = None
        if target_unit and row.get("unit") and row["unit"] != target_unit:
            new_value, unit_used, error = convert_unit(
                converted, row["unit"], str(target_unit)
            )
            if error is None:
                converted = float(new_value)
                unit_flag = f"{row['unit']} -> {unit_used}"
            else:
                excluded["unit_not_comparable"] += 1
                continue
        enriched = dict(row)
        enriched["display_value"] = converted
        enriched["display_unit"] = target_unit or row.get("unit") or ""
        enriched["unit_converted_from"] = unit_flag
        eligible.append((converted, enriched))
    if scope["direction"] == "max":
        eligible.sort(key=lambda pair: pair[0], reverse=True)
    else:
        eligible.sort(key=lambda pair: pair[0])
    ranked = eligible[: int(top)] if top and int(top) > 0 else eligible
    docs = {r["doc_id"] for r in rows}
    caveats = list(scope["notes"]) + list(scope["unresolved"])
    caveats.append(
        f"结果仅代表当前数据库 {len(docs)} 篇文档、当前口径下可比的记录；"
        "不表示全领域最高/最低。"
    )
    if excluded["unit_not_comparable"]:
        caveats.append(
            f"{excluded['unit_not_comparable']} 条记录单位无法换算到 {target_unit}，"
            "未参与排名（未删除）。"
        )
    if excluded["potential_missing"]:
        caveats.append(
            f"{excluded['potential_missing']} 条记录缺少电位条件，按口径未参与排名（未删除）。"
        )
    return {
        "scope": scope,
        "ranked": [row for _, row in ranked],
        "matched": len(eligible),
        "excluded_counts": excluded,
        "caveats": caveats,
        "coverage": {"documents": len(docs), "rows_total": len(rows)},
    }


def run_compare(
    client: Any,
    connection: Any,
    question: str,
    *,
    top: int = 10,
    max_attempts: int = 2,
) -> dict[str, Any]:
    rows = _collect_rows(connection)
    summary_text = _db_summary(rows)
    rows_text = _rows_brief(rows)
    feedback: Any = None
    scope: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    for _attempt in range(max(1, max_attempts)):
        scope = client.chat_json(
            prompts.render_prompt(
                "compare_scope",
                QUESTION=question,
                DB_SUMMARY=summary_text,
                ROWS=rows_text,
                FEEDBACK=json.dumps(feedback, ensure_ascii=False, indent=1)
                if feedback is not None
                else "（无）",
            ),
            system=SYSTEM,
            max_tokens=8192,
        )
        review = client.chat_json(
            prompts.render_prompt(
                "compare_scope_review",
                QUESTION=question,
                DB_SUMMARY=summary_text,
                ROWS=rows_text,
                SCOPE=json.dumps(scope, ensure_ascii=False, indent=1),
            ),
            system=SYSTEM,
            max_tokens=8192,
        )
        if str(review.get("verdict") or "").lower() == "accept":
            break
        feedback = review
    assert scope is not None
    result = execute_compare_scope(rows, scope, top)
    result["question"] = question
    result["scope_review"] = review
    return result


def render_compare(result: dict[str, Any]) -> str:
    lines = [
        f"比较问题：{result.get('question', '')}",
        f"口径：metric={result['scope']['metrics']}"
        f" | direction={result['scope']['direction']}"
        f" | tiers={result['scope']['allowed_tiers']}"
        f" | origins={result['scope']['allowed_origins']}"
        f" | 排除派生={not result['scope']['include_derived']}"
        f" | 排除图估读={result['scope']['exclude_estimated_from_figure']}",
        f"可比记录：{result['matched']} 条"
        f"（库内 {result['coverage']['documents']} 篇 / "
        f"{result['coverage']['rows_total']} 条记录）",
        "",
    ]
    for index, row in enumerate(result.get("ranked") or [], start=1):
        cond = row.get("condition") or {}
        cond_text = "; ".join(
            f"{k}={v}" for k, v in cond.items() if v not in (None, "", [], {})
        )
        lines.append(
            f"[{index}] {row['display_value']} {row['display_unit']}"
            f" | {row['doc_id']} | 样品={row['sample'] or '—'}"
            f" | 产物={row['product'] or '—'} | tier={row['tier']}"
            f" | {row['record_id']}"
        )
        if cond_text:
            lines.append(f"    条件：{cond_text}")
        if row.get("unit_converted_from"):
            lines.append(f"    单位换算：{row['unit_converted_from']}")
        if row.get("verified_against"):
            lines.append(
                f"    证据验证级别：{', '.join(row['verified_against'])}"
                f"（level={', '.join(row.get('evidence_levels') or [])}）"
            )
        for conflict in row.get("conflicts") or []:
            lines.append(f"    ⚠ 相关冲突：{conflict}")
    if not result.get("ranked"):
        lines.append("（该口径下没有可比记录；看 excluded_counts 了解被过滤的原因）")
    lines.append("")
    lines.append("注意事项：")
    for caveat in result.get("caveats") or []:
        lines.append(f"- {caveat}")
    excluded = result.get("excluded_counts") or {}
    if any(excluded.values()):
        lines.append(
            "被过滤计数："
            + json.dumps({k: v for k, v in excluded.items() if v}, ensure_ascii=False)
        )
    return "\n".join(lines)
