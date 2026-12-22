"""语义校验：角色、来源、单位、范围、证据、缺失、主次和冲突。"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from typing import Any

from .constants import (
    ARTICLE_TYPES,
    CLAIM_TYPES,
    CONDITION_SCOPES,
    CONFIDENCE_LEVELS,
    EVIDENCE_LEVELS,
    FACET_VOCAB,
    MAIN_FOCUS_VALUES,
    METRIC_SPECS,
    MISSING_REASONS,
    ORIGINS,
    PROVENANCE_VALUES,
    PRODUCT_ROLES,
    RECORD_ROLES,
    SAMPLE_ROLES,
    STREAMS,
    VERIFICATION_LEVELS,
)
from .models import (
    Claim,
    ComputationalRecord,
    ConditionSet,
    Conflict,
    Document,
    Evidence,
    Issue,
    Measurement,
    Sample,
)


def norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u00a0", " ")
    # Markdown 转义（例如 \*OCCO）在语义上和 *OCCO 相同；
    # 比较 quote 时去掉反斜杠，避免同一句话因转义差异被误报。
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>])", r"\1", text)
    return " ".join(text.split())


def quote_in_text(quote: str, text: str) -> bool:
    q = norm_text(quote)
    if not q:
        return False
    body = norm_text(text)
    return q in body or q.casefold() in body.casefold()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_document(
    doc: Document,
    block_texts: dict[str, str] | None = None,
    source_text: str | None = None,
) -> tuple[list[Issue], list[Conflict]]:
    issues: list[Issue] = []
    conflicts: list[Conflict] = []

    def add(
        code: str,
        message: str,
        severity: str = "error",
        owner_type: str = "",
        owner_id: str = "",
        evidence: str = "",
    ) -> None:
        issues.append(
            Issue(
                code=code,
                message=message,
                severity=severity,
                owner_type=owner_type,
                owner_id=owner_id,
                evidence=evidence[:1500],
            )
        )

    def check_facets(
        facets: dict[str, list[str]], owner_type: str, owner_id: str
    ) -> None:
        for field, values in (facets or {}).items():
            if field not in FACET_VOCAB:
                add(
                    "E_UNKNOWN_FACET_FIELD",
                    f"未知 facet 字段：{field}",
                    severity="warning",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )
                continue
            allowed = set(FACET_VOCAB[field])
            for value in values:
                if value not in allowed:
                    add(
                        "E_UNKNOWN_FACET_VALUE",
                        f"{field} 的值 {value!r} 不在受控词表中",
                        severity="warning",
                        owner_type=owner_type,
                        owner_id=owner_id,
                    )

    def check_evidence(
        evidence: list[Evidence],
        owner_type: str,
        owner_id: str,
        *,
        required: bool = True,
        primary: bool = False,
    ) -> None:
        if not evidence:
            if required:
                add(
                    "E_EVIDENCE_MISSING",
                    "记录缺少 evidence",
                    severity="error",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )
            return
        for ev in evidence:
            if not str(ev.quote or "").strip():
                add(
                    "E_QUOTE_MISSING",
                    "evidence.quote 为空",
                    severity="error",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )
                continue
            if ev.level not in EVIDENCE_LEVELS:
                add(
                    "E_INVALID_EVIDENCE_LEVEL",
                    f"evidence.level={ev.level!r} 不在允许值中",
                    severity="error",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )
            if ev.verified_against not in VERIFICATION_LEVELS:
                add(
                    "E_INVALID_VERIFICATION",
                    f"evidence.verified_against={ev.verified_against!r} 不在允许值中",
                    severity="error",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )
            if primary and ev.verified_against not in ("original_pdf", "original_table"):
                add(
                    "W_PRIMARY_MODEL_MARKDOWN_ONLY",
                    "主结果证据只校验到模型生成的 Markdown，尚未回查原 PDF/原表",
                    severity="warning",
                    owner_type=owner_type,
                    owner_id=owner_id,
                    evidence=ev.quote[:200],
                )
            if block_texts is not None and ev.block_id:
                if ev.block_id in block_texts:
                    if not quote_in_text(ev.quote, block_texts[ev.block_id]):
                        add(
                            "E_QUOTE_NOT_FOUND",
                            f"quote 不在 block {ev.block_id} 中",
                            severity="error",
                            owner_type=owner_type,
                            owner_id=owner_id,
                            evidence=ev.quote[:200],
                        )
                else:
                    add(
                        "W_UNKNOWN_BLOCK",
                        f"引用的 block_id 不存在：{ev.block_id}",
                        severity="warning",
                        owner_type=owner_type,
                        owner_id=owner_id,
                    )
            elif source_text:
                if not quote_in_text(ev.quote, source_text):
                    add(
                        "E_QUOTE_NOT_FOUND",
                        "quote 不在提供的 source_text 中",
                        severity="error",
                        owner_type=owner_type,
                        owner_id=owner_id,
                        evidence=ev.quote[:200],
                    )

    def check_missing(missing: dict[str, str], owner_type: str, owner_id: str) -> None:
        for key, value in (missing or {}).items():
            if value not in MISSING_REASONS:
                add(
                    "E_INVALID_MISSING_REASON",
                    f"missing[{key}]={value!r} 不在允许值中",
                    severity="error",
                    owner_type=owner_type,
                    owner_id=owner_id,
                )

    # ------------------------------------------------------------------
    # 文档
    # ------------------------------------------------------------------
    if not str(doc.doc_id or "").strip():
        add("E_DOC_ID_MISSING", "doc_id 为空")
    if doc.article_type not in ARTICLE_TYPES:
        add("E_INVALID_ARTICLE_TYPE", f"article_type={doc.article_type!r}")
    if not doc.streams:
        add("W_MISSING_FIELD", "streams 为空", severity="warning")
    for stream in doc.streams:
        if stream not in STREAMS:
            add("E_INVALID_STREAM", f"未知 stream：{stream!r}")
    if doc.main_focus and doc.main_focus not in MAIN_FOCUS_VALUES:
        add("E_INVALID_MAIN_FOCUS", f"main_focus={doc.main_focus!r}")
    elif not doc.main_focus:
        add("W_MISSING_FIELD", "main_focus 为空", severity="warning")

    review_like = doc.article_type == "review" or "review" in doc.streams
    if review_like:
        if "review" not in doc.streams:
            add(
                "E_INVALID_STREAM",
                "综述/视角论文应在 streams 中包含 review",
                severity="error",
            )
        if not doc.review_mainline:
            add("E_REVIEW_MAINLINE_MISSING", "综述必须填写 review_mainline")
        elif doc.review_mainline not in FACET_VOCAB["review_mainline"]:
            add(
                "E_INVALID_REVIEW_MAINLINE",
                f"review_mainline={doc.review_mainline!r} 不在受控词表中",
            )
    elif doc.review_mainline:
        add(
            "E_INVALID_REVIEW_MAINLINE",
            "非综述不应填写 review_mainline",
            severity="warning",
        )

    check_facets(doc.tags, "document", doc.doc_id)

    sample_by_id: dict[str, Sample] = {}
    for sample in doc.samples:
        if sample.sample_id in sample_by_id:
            add(
                "E_DUPLICATE_SAMPLE_ID",
                f"重复 sample_id：{sample.sample_id}",
                owner_type="sample",
                owner_id=sample.sample_id,
            )
        sample_by_id[sample.sample_id] = sample
        if not sample.label.strip():
            add(
                "W_MISSING_FIELD",
                "sample.label 为空",
                severity="warning",
                owner_type="sample",
                owner_id=sample.sample_id,
            )
        if sample.role not in SAMPLE_ROLES:
            add(
                "E_INVALID_ROLE",
                f"sample.role={sample.role!r}",
                owner_type="sample",
                owner_id=sample.sample_id,
            )
        check_facets(sample.facets, "sample", sample.sample_id)
        check_evidence(sample.evidence, "sample", sample.sample_id, required=True)
        check_missing(sample.missing, "sample", sample.sample_id)
        for index, characterization in enumerate(sample.characterizations or [], start=1):
            if not isinstance(characterization, dict):
                continue
            raw_evidence = characterization.get("evidence") or []
            evidence = [
                item if isinstance(item, Evidence) else Evidence.from_dict(item)
                for item in raw_evidence
                if isinstance(item, (Evidence, dict))
            ]
            check_evidence(
                evidence,
                "characterization",
                f"{sample.sample_id}::char{index}",
                required=True,
            )

    condition_by_id: dict[str, ConditionSet] = {}
    for condition in doc.condition_sets:
        if condition.condition_id in condition_by_id:
            add(
                "E_DUPLICATE_CONDITION_ID",
                f"重复 condition_id：{condition.condition_id}",
                owner_type="condition_set",
                owner_id=condition.condition_id,
            )
        condition_by_id[condition.condition_id] = condition
        if condition.scope not in CONDITION_SCOPES:
            add(
                "E_INVALID_ROLE",
                f"condition.scope={condition.scope!r}",
                owner_type="condition_set",
                owner_id=condition.condition_id,
            )
        for field, value in (condition.provenance or {}).items():
            if value not in PROVENANCE_VALUES:
                add(
                    "E_PROVENANCE_INVALID",
                    f"provenance[{field}]={value!r}",
                    owner_type="condition_set",
                    owner_id=condition.condition_id,
                )
        check_missing(condition.missing, "condition_set", condition.condition_id)
        check_evidence(condition.evidence, "condition_set", condition.condition_id, required=True)
        if condition.electrolyte_pH is not None and not (
            _is_number(condition.electrolyte_pH) and 0 <= condition.electrolyte_pH <= 14
        ):
            add(
                "E_INVALID_METRIC_VALUE",
                f"electrolyte_pH={condition.electrolyte_pH!r} 不在 0–14",
                owner_type="condition_set",
                owner_id=condition.condition_id,
            )
        if condition.potential_original_V is not None and not condition.potential_reference:
            add(
                "W_MISSING_FIELD",
                "有 potential_original_V 但 missing potential_reference",
                severity="warning",
                owner_type="condition_set",
                owner_id=condition.condition_id,
            )
        if condition.potential_V_RHE is not None and not _is_number(condition.potential_V_RHE):
            add(
                "E_INVALID_METRIC_VALUE",
                f"potential_V_RHE={condition.potential_V_RHE!r}",
                owner_type="condition_set",
                owner_id=condition.condition_id,
            )

    measurement_by_id: dict[str, Measurement] = {}
    for measurement in doc.measurements:
        if measurement.measurement_id in measurement_by_id:
            add(
                "E_DUPLICATE_MEASUREMENT_ID",
                f"重复 measurement_id：{measurement.measurement_id}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        measurement_by_id[measurement.measurement_id] = measurement
        if measurement.sample_id not in sample_by_id:
            add(
                "E_UNKNOWN_SAMPLE",
                f"measurement 引用未知 sample：{measurement.sample_id}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.condition_id not in condition_by_id:
            add(
                "E_UNKNOWN_CONDITION",
                f"measurement 引用未知 condition：{measurement.condition_id}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.metric not in METRIC_SPECS:
            add(
                "E_UNKNOWN_METRIC",
                f"未知 metric：{measurement.metric!r}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.record_role not in RECORD_ROLES:
            add(
                "E_INVALID_ROLE",
                f"record_role={measurement.record_role!r}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.origin not in ORIGINS:
            add(
                "E_INVALID_ORIGIN",
                f"origin={measurement.origin!r}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        elif measurement.origin == "this_work_computational":
            add(
                "E_INVALID_ORIGIN",
                "实验测量记录不应使用 this_work_computational",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.product_role and measurement.product_role not in PRODUCT_ROLES:
            add(
                "E_INVALID_ROLE",
                f"product_role={measurement.product_role!r}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        if measurement.confidence not in CONFIDENCE_LEVELS:
            add(
                "E_INVALID_ROLE",
                f"confidence={measurement.confidence!r}",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )
        check_missing(measurement.missing, "measurement", measurement.measurement_id)
        check_evidence(
            measurement.evidence,
            "measurement",
            measurement.measurement_id,
            required=True,
            primary=(measurement.record_role == "primary"),
        )
        if measurement.value is None:
            if "value" not in (measurement.missing or {}):
                add(
                    "E_MISSING_REASON",
                    "measurement.value 为空但没有 missing['value'] 原因",
                    owner_type="measurement",
                    owner_id=measurement.measurement_id,
                )
        else:
            if not _is_number(measurement.value):
                add(
                    "E_INVALID_METRIC_VALUE",
                    f"value 不是有限数字：{measurement.value!r}",
                    owner_type="measurement",
                    owner_id=measurement.measurement_id,
                )
            spec = METRIC_SPECS.get(measurement.metric)
            if spec is not None:
                expected_unit = spec.get("unit")
                if expected_unit is not None and measurement.unit != expected_unit:
                    add(
                        "E_INVALID_UNIT",
                        f"metric={measurement.metric} 需要单位 {expected_unit!r}，"
                        f"实际 {measurement.unit!r}",
                        owner_type="measurement",
                        owner_id=measurement.measurement_id,
                    )
                if expected_unit is None and not measurement.unit:
                    add(
                        "W_UNIT_UNKNOWN",
                        "指标单位为空",
                        severity="warning",
                        owner_type="measurement",
                        owner_id=measurement.measurement_id,
                    )
                if _is_number(measurement.value):
                    minimum = spec.get("min")
                    maximum = spec.get("max")
                    if minimum is not None and measurement.value < minimum:
                        add(
                            "E_INVALID_METRIC_VALUE",
                            f"value={measurement.value} 小于 {minimum}",
                            owner_type="measurement",
                            owner_id=measurement.measurement_id,
                        )
                    if maximum is not None and measurement.value > maximum:
                        add(
                            "E_INVALID_METRIC_VALUE",
                            f"value={measurement.value} 大于 {maximum}",
                            owner_type="measurement",
                            owner_id=measurement.measurement_id,
                        )
        for reference in measurement.derived_from:
            if reference not in measurement_by_id and reference not in {
                item.measurement_id for item in doc.measurements
            }:
                add(
                    "E_DERIVED_FROM_UNKNOWN",
                    f"derived_from 引用未知 measurement：{reference}",
                    owner_type="measurement",
                    owner_id=measurement.measurement_id,
                )
        if review_like and measurement.origin in (
            "this_work_experimental",
            "this_work_computational",
        ):
            add(
                "E_REVIEW_PRIMARY_MEASUREMENT",
                "综述/视角论文不应出现本文主测量记录",
                owner_type="measurement",
                owner_id=measurement.measurement_id,
            )

    for record in doc.computational_records:
        if record.record_id in {
            item.record_id for item in doc.computational_records if item is not record
        }:
            add(
                "E_DUPLICATE_MEASUREMENT_ID",
                f"重复 computational record_id：{record.record_id}",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if record.sample_id and record.sample_id not in sample_by_id:
            add(
                "E_UNKNOWN_SAMPLE",
                f"computational record 引用未知 sample：{record.sample_id}",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if record.origin not in ORIGINS:
            add(
                "E_INVALID_ORIGIN",
                f"origin={record.origin!r}",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        elif record.origin == "this_work_experimental":
            add(
                "E_INVALID_ORIGIN",
                "计算记录不应使用 this_work_experimental",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if record.record_role not in RECORD_ROLES:
            add(
                "E_INVALID_ROLE",
                f"record_role={record.record_role!r}",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if record.confidence not in CONFIDENCE_LEVELS:
            add(
                "E_INVALID_ROLE",
                f"confidence={record.confidence!r}",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        check_missing(record.missing, "computational_record", record.record_id)
        check_evidence(
            record.evidence,
            "computational_record",
            record.record_id,
            required=True,
            primary=(record.record_role == "primary"),
        )
        if not record.model:
            add(
                "W_MISSING_FIELD",
                "computational record 缺少 model",
                severity="warning",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if not record.method:
            add(
                "W_MISSING_FIELD",
                "computational record 缺少 method",
                severity="warning",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if not record.result:
            add(
                "W_MISSING_FIELD",
                "computational record 缺少 result",
                severity="warning",
                owner_type="computational_record",
                owner_id=record.record_id,
            )
        if review_like and record.origin in (
            "this_work_experimental",
            "this_work_computational",
        ):
            add(
                "E_REVIEW_PRIMARY_MEASUREMENT",
                "综述/视角论文不应出现本文主计算记录",
                owner_type="computational_record",
                owner_id=record.record_id,
            )

    claim_by_id: dict[str, Claim] = {}
    for claim in doc.claims:
        if claim.claim_id in claim_by_id:
            add(
                "E_CLAIM_SUPPORT_UNKNOWN",
                f"重复 claim_id：{claim.claim_id}",
                severity="warning",
                owner_type="claim",
                owner_id=claim.claim_id,
            )
        claim_by_id[claim.claim_id] = claim
        if claim.claim_type not in CLAIM_TYPES:
            add(
                "E_INVALID_ROLE",
                f"claim_type={claim.claim_type!r}",
                owner_type="claim",
                owner_id=claim.claim_id,
            )
        if claim.origin not in ORIGINS:
            add(
                "E_INVALID_ORIGIN",
                f"origin={claim.origin!r}",
                owner_type="claim",
                owner_id=claim.claim_id,
            )
        if claim.confidence not in CONFIDENCE_LEVELS:
            add(
                "E_INVALID_ROLE",
                f"confidence={claim.confidence!r}",
                owner_type="claim",
                owner_id=claim.claim_id,
            )
        for reference in claim.support_measurement_ids:
            if reference not in measurement_by_id and reference not in {
                item.measurement_id for item in doc.measurements
            }:
                add(
                    "E_CLAIM_SUPPORT_UNKNOWN",
                    f"claim 引用未知 measurement：{reference}",
                    owner_type="claim",
                    owner_id=claim.claim_id,
                )
        for reference in claim.support_computational_ids:
            if reference not in {
                item.record_id for item in doc.computational_records
            }:
                add(
                    "E_CLAIM_SUPPORT_UNKNOWN",
                    f"claim 引用未知 computational record：{reference}",
                    owner_type="claim",
                    owner_id=claim.claim_id,
                )
        check_evidence(
            claim.evidence,
            "claim",
            claim.claim_id,
            required=False,
        )
        if not claim.evidence:
            add(
                "W_MAIN_EVIDENCE_MISSING",
                "claim 没有 evidence",
                severity="warning",
                owner_type="claim",
                owner_id=claim.claim_id,
            )

    for sample_id in doc.main_catalyst_ids:
        if sample_id not in sample_by_id:
            add(
                "E_MAIN_ENTITY_UNKNOWN",
                f"main_catalyst_ids 引用未知 sample：{sample_id}",
            )
    if not doc.main_catalyst_ids and doc.samples and not review_like:
        add(
            "W_AMBIGUOUS_MAIN",
            "未标出主催化剂",
            severity="warning",
            owner_type="document",
            owner_id=doc.doc_id,
        )
    for product in doc.main_products:
        if product not in FACET_VOCAB["product"]:
            add(
                "E_UNKNOWN_FACET_VALUE",
                f"main_products 中的 {product!r} 不在 product 受控词表中",
                severity="warning",
            )
    for claim_id in doc.main_claim_ids:
        if claim_id not in claim_by_id:
            add(
                "E_MAIN_ENTITY_UNKNOWN",
                f"main_claim_ids 引用未知 claim：{claim_id}",
            )

    # ------------------------------------------------------------------
    # 冲突 / 重复
    # ------------------------------------------------------------------
    groups: dict[tuple[str, str, str, str, str, str], list[Measurement]] = defaultdict(
        list
    )
    for measurement in doc.measurements:
        if measurement.value is None:
            continue
        groups[
            (
                measurement.sample_id,
                measurement.condition_id,
                measurement.product,
                measurement.metric,
                measurement.basis,
                measurement.normalization,
            )
        ].append(measurement)

    for group_index, (key, items) in enumerate(sorted(groups.items()), start=1):
        distinct = {round(float(item.value), 9) for item in items if item.value is not None}
        if len(distinct) > 1:
            conflict = Conflict(
                conflict_id=f"{doc.doc_id}::conflict::{group_index}",
                key="|".join(key),
                field=key[3],
                values=[
                    {
                        "measurement_id": item.measurement_id,
                        "value": item.value,
                        "unit": item.unit,
                        "record_role": item.record_role,
                        "origin": item.origin,
                        "blocks": [ev.block_id for ev in item.evidence],
                    }
                    for item in items
                ],
                status="open",
            )
            conflicts.append(conflict)
            add(
                "W_CONFLICT",
                "同一 样品+条件+产物+指标 出现不同数值："
                + ", ".join(sorted(str(value) for value in distinct)),
                severity="warning",
                owner_type="document",
                owner_id=doc.doc_id,
                evidence=conflict.key,
            )

    return issues, conflicts


def summarize_issues(issues: list[Issue]) -> dict[str, int]:
    summary: dict[str, int] = defaultdict(int)
    for issue in issues:
        summary[f"{issue.severity}:{issue.code}"] += 1
    return dict(sorted(summary.items()))
