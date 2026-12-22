"""数据层的数据模型（仅使用标准库，可直接 JSON 序列化）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


def _filtered(cls: type, data: Any) -> dict[str, Any]:
    allowed = {item.name for item in fields(cls)}
    return {key: value for key, value in (data or {}).items() if key in allowed}


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                result.append(text)
        return result
    text = str(value).strip()
    return [text] if text else []


def _facet_map(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, list[str]] = {}
    for key, raw in value.items():
        values = _string_list(raw)
        if str(key).strip() and values:
            result[str(key).strip()] = values
    return result


def _evidence_list(value: Any) -> list["Evidence"]:
    result: list[Evidence] = []
    items = value if isinstance(value, (list, tuple)) else ([value] if value else [])
    for item in items:
        if isinstance(item, Evidence):
            result.append(item)
        elif isinstance(item, dict):
            result.append(Evidence(**_filtered(Evidence, item)))
    return result


@dataclass
class Evidence:
    doc_id: str = ""
    quote: str = ""
    block_id: str | None = None
    section_path: list[str] = field(default_factory=list)
    anchor: str | None = None
    page: str | None = None
    level: str = "exact"
    verified_against: str = "unverified"

    @classmethod
    def from_dict(cls, data: Any) -> "Evidence":
        raw = _filtered(cls, data)
        raw["section_path"] = _string_list(raw.get("section_path"))
        return cls(**raw)


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "warning"
    owner_type: str = ""
    owner_id: str = ""
    evidence: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> "Issue":
        return cls(**_filtered(cls, data))


@dataclass
class Conflict:
    conflict_id: str
    key: str
    field: str
    values: list[dict[str, Any]] = field(default_factory=list)
    status: str = "open"

    @classmethod
    def from_dict(cls, data: Any) -> "Conflict":
        raw = _filtered(cls, data)
        raw["values"] = list(raw.get("values") or [])
        return cls(**raw)


@dataclass
class Sample:
    sample_id: str
    label: str = ""
    role: str = "target"
    is_main: bool = False
    facets: dict[str, list[str]] = field(default_factory=dict)
    composition: str = ""
    phase_facet: str = ""
    support_substrate: str = ""
    sample_group_id: str = ""  # 语义归并后的样品组（同组含别名写法；空=独立样品）
    synthesis: dict[str, Any] = field(default_factory=dict)
    electrode: dict[str, Any] = field(default_factory=dict)
    characterizations: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    missing: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "Sample":
        raw = _filtered(cls, data)
        raw["facets"] = _facet_map(raw.get("facets"))
        raw["evidence"] = _evidence_list(raw.get("evidence"))
        characterizations: list[dict[str, Any]] = []
        for item in raw.get("characterizations") or []:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            entry["evidence"] = _evidence_list(entry.get("evidence"))
            characterizations.append(entry)
        raw["characterizations"] = characterizations
        return cls(**raw)


@dataclass
class ConditionSet:
    condition_id: str
    scope: str = "experiment"
    scope_ref: str = ""
    device: list[str] = field(default_factory=list)
    device_detail: str = ""
    membrane: str = ""
    ionomer: str = ""
    electrolyte_composition: str = ""
    electrolyte_concentration_M: float | None = None
    electrolyte_pH: float | None = None
    electrolyte_volume_mL: float | None = None
    electrolyte_flow_mL_min: float | None = None
    co2_purity: str = ""
    co2_flow_sccm: float | None = None
    co2_pressure_bar: float | None = None
    temperature_C: float | None = None
    pressure_bar: float | None = None
    potential_original_V: float | None = None
    potential_reference: str = ""
    potential_V_RHE: float | None = None
    ir_corrected: bool | None = None
    current_density_mA_cm2: float | None = None
    current_density_basis: str = ""
    mode: str = ""
    pulse_params: str = ""
    duration_h: float | None = None
    provenance: dict[str, str] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    missing: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> "ConditionSet":
        raw = _filtered(cls, data)
        raw["device"] = _string_list(raw.get("device"))
        raw["evidence"] = _evidence_list(raw.get("evidence"))
        raw["notes"] = _string_list(raw.get("notes"))
        raw["provenance"] = dict(raw.get("provenance") or {})
        return cls(**raw)


@dataclass
class Measurement:
    measurement_id: str
    sample_id: str
    condition_id: str
    product: str = ""
    product_role: str = ""
    metric: str = ""
    value: float | None = None
    unit: str = ""
    value_original: float | None = None
    unit_original: str = ""
    record_role: str = "primary"
    origin: str = "this_work_experimental"
    is_main: bool = False
    basis: str = ""
    normalization: str = ""
    metric_raw: str = ""  # 语义归并前的原始 metric（如 other），归并后保留备查
    semantic_basis: str = ""  # AI 归并给出的语义基准键（如 cdl_scan_rate_fit）
    semantic_confidence: str = ""  # AI 归并置信度 high/medium/low
    derived_from: list[str] = field(default_factory=list)
    uncertainty: dict[str, Any] = field(default_factory=dict)
    confidence: str = "medium"
    tier: str = "supporting"  # core / supporting / detail，供默认展示和细问展开
    logical_result_id: str = ""  # 语义归并后的逻辑结果组（同组为同一结果的多次提及）
    logical_result_status: str = ""  # same_result / single / conflict
    logical_representative: bool = False  # 同组中承载合并证据的代表记录
    evidence: list[Evidence] = field(default_factory=list)
    missing: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "Measurement":
        raw = _filtered(cls, data)
        raw["derived_from"] = _string_list(raw.get("derived_from"))
        raw["evidence"] = _evidence_list(raw.get("evidence"))
        raw["uncertainty"] = dict(raw.get("uncertainty") or {})
        return cls(**raw)


@dataclass
class ComputationalRecord:
    record_id: str
    sample_id: str = ""
    model: dict[str, Any] = field(default_factory=dict)
    method: dict[str, Any] = field(default_factory=dict)
    conditions: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    record_role: str = "primary"
    origin: str = "this_work_computational"
    comparison_to_experiment: str = ""
    confidence: str = "medium"
    tier: str = "supporting"
    evidence: list[Evidence] = field(default_factory=list)
    missing: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "ComputationalRecord":
        raw = _filtered(cls, data)
        raw["evidence"] = _evidence_list(raw.get("evidence"))
        return cls(**raw)


@dataclass
class Claim:
    claim_id: str
    text: str = ""
    claim_type: str = "other"
    origin: str = "this_work_experimental"
    support_measurement_ids: list[str] = field(default_factory=list)
    support_computational_ids: list[str] = field(default_factory=list)
    support_characterization_refs: list[str] = field(default_factory=list)
    contrary_evidence: list[str] = field(default_factory=list)
    confidence: str = "medium"
    tier: str = "supporting"
    evidence: list[Evidence] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> "Claim":
        raw = _filtered(cls, data)
        raw["support_measurement_ids"] = _string_list(raw.get("support_measurement_ids"))
        raw["support_computational_ids"] = _string_list(
            raw.get("support_computational_ids")
        )
        raw["support_characterization_refs"] = _string_list(
            raw.get("support_characterization_refs")
        )
        raw["contrary_evidence"] = _string_list(raw.get("contrary_evidence"))
        raw["evidence"] = _evidence_list(raw.get("evidence"))
        return cls(**raw)


@dataclass
class Document:
    doc_id: str
    title: str = ""
    doi: str = ""
    year: int | None = None
    article_type: str = "research"
    streams: list[str] = field(default_factory=list)
    main_focus: str = ""
    review_mainline: str = ""
    tags: dict[str, list[str]] = field(default_factory=dict)
    main_catalyst_ids: list[str] = field(default_factory=list)
    main_products: list[str] = field(default_factory=list)
    main_claim_ids: list[str] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)
    condition_sets: list[ConditionSet] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    computational_records: list[ComputationalRecord] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    source_path: str = ""
    source_sha256: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "Document":
        raw = _filtered(cls, data)
        raw["title"] = str(raw.get("title") or "")
        raw["streams"] = _string_list(raw.get("streams"))
        raw["tags"] = _facet_map(raw.get("tags"))
        raw["main_catalyst_ids"] = _string_list(raw.get("main_catalyst_ids"))
        raw["main_products"] = _string_list(raw.get("main_products"))
        raw["main_claim_ids"] = _string_list(raw.get("main_claim_ids"))
        raw["samples"] = [
            Sample.from_dict(item)
            for item in raw.get("samples") or []
            if isinstance(item, dict)
        ]
        raw["condition_sets"] = [
            ConditionSet.from_dict(item)
            for item in raw.get("condition_sets") or []
            if isinstance(item, dict)
        ]
        raw["measurements"] = [
            Measurement.from_dict(item)
            for item in raw.get("measurements") or []
            if isinstance(item, dict)
        ]
        raw["computational_records"] = [
            ComputationalRecord.from_dict(item)
            for item in raw.get("computational_records") or []
            if isinstance(item, dict)
        ]
        raw["claims"] = [
            Claim.from_dict(item)
            for item in raw.get("claims") or []
            if isinstance(item, dict)
        ]
        raw["issues"] = [
            Issue.from_dict(item)
            for item in raw.get("issues") or []
            if isinstance(item, dict)
        ]
        raw["conflicts"] = [
            Conflict.from_dict(item)
            for item in raw.get("conflicts") or []
            if isinstance(item, dict)
        ]
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_document_dict(data: Any) -> dict[str, Any]:
    """把任意 JSON 形态规整为 Document 的字典形态。"""
    return Document.from_dict(data).to_dict()
