"""默认展示层级：core / supporting / detail。

层级只决定“默认先给什么”，不删除任何数据；所有层都可以按需检索。
"""

from __future__ import annotations

from .constants import CORE_METRICS, TIERS
from .models import Document

SI_MARKERS = (
    "补充信息",
    "Supporting Information",
    "Supplementary Information",
    "Supporting information",
    "Supplementary information",
)


def normalize_tier_filter(tier: str | None) -> str | None:
    """校验 tier 过滤值；返回单个层级，或 None 表示显式展开全部层级。"""
    if tier in (None, "all"):
        return None
    if tier not in TIERS:
        raise ValueError(
            f"未知 tier：{tier!r}；只能是 {' / '.join(TIERS)} / all"
        )
    return tier


def _is_si(evidence) -> bool:
    for item in evidence or []:
        anchor = str(item.anchor or "").strip().lower()
        if anchor.startswith("si-"):
            return True
        path = " ".join(str(part) for part in (item.section_path or []))
        if any(marker.casefold() in path.casefold() for marker in SI_MARKERS):
            return True
    return False


def _main_sample_ids(doc: Document) -> set[str]:
    ids = set(doc.main_catalyst_ids)
    if not ids:
        ids = {sample.sample_id for sample in doc.samples if sample.is_main}
    if not ids:
        ids = {sample.sample_id for sample in doc.samples if sample.role == "target"}
    return ids


def assign_tiers(doc: Document) -> None:
    """按确定性规则赋值；保留所有记录，不删除细节数据。"""
    samples = {sample.sample_id: sample for sample in doc.samples}
    main_ids = _main_sample_ids(doc)
    main_claim_ids = set(doc.main_claim_ids)

    for claim in doc.claims:
        if claim.claim_id in main_claim_ids:
            claim.tier = "core"
        elif _is_si(claim.evidence) or claim.origin in ("cited", "review"):
            claim.tier = "detail"
        else:
            claim.tier = "supporting"

    for measurement in doc.measurements:
        if _is_si(measurement.evidence):
            measurement.tier = "detail"
            continue
        sample = samples.get(measurement.sample_id)
        is_main_sample = measurement.sample_id in main_ids or (
            sample is not None and sample.is_main
        )
        if not is_main_sample:
            measurement.tier = "supporting"
            continue
        if measurement.origin in ("cited", "benchmark") or measurement.record_role in (
            "comparison",
            "cited",
        ):
            measurement.tier = "supporting"
            continue
        if measurement.record_role == "primary" and measurement.metric in CORE_METRICS:
            if (
                measurement.metric in ("fe_pct", "selectivity_pct")
                and measurement.product_role != "main"
                and not measurement.is_main
            ):
                measurement.tier = "supporting"
            else:
                measurement.tier = "core"
        else:
            measurement.tier = "supporting"

    core_claim_support: set[str] = set()
    for claim in doc.claims:
        if claim.tier == "core":
            core_claim_support.update(claim.support_computational_ids)

    for record in doc.computational_records:
        if _is_si(record.evidence):
            record.tier = "detail"
        elif record.origin in ("cited", "benchmark") or record.record_role in (
            "comparison",
            "cited",
        ):
            record.tier = "supporting"
        elif record.record_role == "primary" and record.record_id in core_claim_support:
            record.tier = "core"
        else:
            record.tier = "supporting"

    for obj in [*doc.claims, *doc.measurements, *doc.computational_records]:
        if obj.tier not in TIERS:
            obj.tier = "supporting"
