"""按证据包调用模型抽取，并合并为规范化 Document。

流程：复用 chunk_tree 解析器 → document_profile → 按 stream 分支抽取
      → 合并 sample/condition/measurement/computational/claim → 标准化 → 校验。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import context, prompts
from .constants import (
    CLAIM_TYPES,
    CONFIDENCE_LEVELS,
    EVIDENCE_LEVELS,
    ORIGINS,
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SPEC_VERSION,
)
from .llm import (
    DeepSeekClient,
    LLMError,
    LLMTruncationError,
    Settings,
    parse_json_object,
)
from .models import (
    Claim,
    ComputationalRecord,
    ConditionSet,
    Document,
    Evidence,
    Issue,
    Measurement,
    Sample,
)
from .standardize import standardize_document
from .validate import quote_in_text, validate_document

DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")


def extract_doi(text: str) -> str:
    match = DOI_RE.search(text[:50000])
    return match.group(0).rstrip(".,);]") if match else ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "是"}
    return bool(value)


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                result.append(text)
        return result
    text = str(value).strip()
    return [text] if text else []


def _json_value(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


class _Merger:
    def __init__(
        self,
        doc: Document,
        block_texts: dict[str, str],
        block_meta: dict[str, dict[str, Any]] | None = None,
    ):
        self.doc = doc
        self.block_texts = block_texts
        self.block_meta = block_meta or {}
        self.sample_by_label: dict[str, Sample] = {}
        self.sample_counter = 0
        self.computational_ids: set[str] = set()
        self.claim_counter = 0

    # ------------------------------------------------------------------
    # evidence / samples
    # ------------------------------------------------------------------
    def evidence(self, raw: Any, default_path: list[str] | None = None) -> list[Evidence]:
        result: list[Evidence] = []
        items = raw if isinstance(raw, list) else ([raw] if raw else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote") or "").strip()
            block_id = str(item.get("block_id") or "").strip() or None
            section_path = _string_list(item.get("section_path")) or list(default_path or [])
            level = str(item.get("level") or "exact").strip() or "exact"
            anchor = str(item.get("anchor") or "").strip() or None
            verified = "unverified"
            if block_id and block_id in self.block_texts and quote_in_text(
                quote, self.block_texts[block_id]
            ):
                verified = "model_markdown"
            elif quote:
                matches = [
                    candidate
                    for candidate, text in self.block_texts.items()
                    if quote_in_text(quote, text)
                ]
                if len(matches) == 1:
                    matched_id = matches[0]
                    matched_meta = self.block_meta.get(matched_id, {})
                    self.doc.issues.append(
                        Issue(
                            code="W_BLOCK_REASSIGNED",
                            message=(
                                f"quote 不在所引 block {block_id!r} 中，"
                                f"已改挂到唯一匹配的 block {matched_id}"
                            ),
                            severity="warning",
                            owner_type="evidence",
                            owner_id=matched_id,
                            evidence=quote[:200],
                        )
                    )
                    block_id = matched_id
                    verified = "model_markdown"
                    if matched_meta:
                        section_path = list(matched_meta.get("section_path") or section_path)
                        if not anchor:
                            anchor = str(matched_meta.get("anchor") or "").strip() or None
            result.append(
                Evidence(
                    doc_id=self.doc.doc_id,
                    quote=quote,
                    block_id=block_id,
                    section_path=section_path,
                    anchor=anchor,
                    page=str(item.get("page") or "").strip() or None,
                    level=level,
                    verified_against=verified,
                )
            )
        return result

    def _find_sample(self, label: str) -> Sample | None:
        return self.sample_by_label.get(label.strip().casefold())

    def _sample(self, raw: dict[str, Any], section_path: list[str]) -> tuple[str, str]:
        local_key = str(raw.get("sample_key") or raw.get("label") or "").strip()
        label = str(raw.get("label") or local_key).strip()
        if not label:
            return local_key, ""
        key = label.casefold()
        existing = self.sample_by_label.get(key)
        facets_raw = raw.get("facets") if isinstance(raw.get("facets"), dict) else {}
        incoming = Sample(
            sample_id="",
            label=label,
            role=str(raw.get("role") or "target"),
            is_main=_as_bool(raw.get("is_main")),
            facets={
                str(name): _string_list(values)
                for name, values in facets_raw.items()
            },
            composition=str(raw.get("composition") or ""),
            phase_facet=str(raw.get("phase_facet") or ""),
            support_substrate=str(raw.get("support_substrate") or ""),
            synthesis=dict(raw.get("synthesis") or {}),
            electrode=dict(raw.get("electrode") or {}),
            characterizations=[],
            evidence=self.evidence(raw.get("evidence"), section_path),
            missing=dict(raw.get("missing") or {}),
        )
        for item in raw.get("characterizations") or []:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            entry["evidence"] = self.evidence(entry.get("evidence"), section_path)
            incoming.characterizations.append(entry)

        if existing is not None:
            self._merge_sample(existing, incoming)
            return local_key, existing.sample_id

        self.sample_counter += 1
        incoming.sample_id = f"{self.doc.doc_id}::S{self.sample_counter}"
        self.sample_by_label[key] = incoming
        self.doc.samples.append(incoming)
        return local_key, incoming.sample_id

    @staticmethod
    def _merge_sample(existing: Sample, incoming: Sample) -> None:
        for attr in ("composition", "phase_facet", "support_substrate"):
            if not getattr(existing, attr) and getattr(incoming, attr):
                setattr(existing, attr, getattr(incoming, attr))
        if incoming.role and (
            not existing.label
            or (existing.role == "mentioned" and incoming.role != "mentioned")
        ):
            existing.role = incoming.role
        existing.is_main = existing.is_main or incoming.is_main
        for field, values in incoming.facets.items():
            current = existing.facets.setdefault(field, [])
            for value in values:
                if value not in current:
                    current.append(value)
        for mapping_name in ("synthesis", "electrode"):
            current = getattr(existing, mapping_name)
            for key, value in getattr(incoming, mapping_name).items():
                if key not in current or current[key] in (None, "", [], {}):
                    if value not in (None, "", [], {}):
                        current[key] = value
        existing_quotes = {
            (item.block_id, item.quote) for item in existing.evidence
        }
        for item in incoming.evidence:
            marker = (item.block_id, item.quote)
            if marker not in existing_quotes:
                existing.evidence.append(item)
                existing_quotes.add(marker)
        existing_chars = {
            (
                str(item.get("technique") or ""),
                str(item.get("conditions") or ""),
                str(item.get("observation") or ""),
            )
            for item in existing.characterizations
            if isinstance(item, dict)
        }
        for item in incoming.characterizations:
            marker = (
                str(item.get("technique") or ""),
                str(item.get("conditions") or ""),
                str(item.get("observation") or ""),
            )
            if marker not in existing_chars:
                existing.characterizations.append(item)
                existing_chars.add(marker)
        for key, value in incoming.missing.items():
            existing.missing.setdefault(key, value)

    # ------------------------------------------------------------------
    # merge section output
    # ------------------------------------------------------------------
    def merge(
        self,
        raw: Any,
        *,
        call_key: str,
        section_path: list[str],
        branch: str,
    ) -> None:
        if not isinstance(raw, dict):
            self.doc.issues.append(
                Issue(
                    code="W_MISSING_FIELD",
                    message="模型返回不是 JSON 对象",
                    severity="warning",
                    owner_type="extraction",
                    owner_id=call_key,
                )
            )
            return

        sample_map: dict[str, str] = {}
        for item in raw.get("samples") or []:
            if not isinstance(item, dict):
                continue
            local_key, sample_id = self._sample(item, section_path)
            if local_key and sample_id:
                sample_map[local_key] = sample_id
                sample_map[local_key.casefold()] = sample_id
                sample_map[str(item.get("label") or "").casefold()] = sample_id

        condition_map: dict[str, str] = {}
        created_conditions: list[ConditionSet] = []
        for index, item in enumerate(raw.get("condition_sets") or [], start=1):
            if not isinstance(item, dict):
                continue
            local_key = str(item.get("condition_key") or f"cond_{index}").strip()
            condition_id = f"{self.doc.doc_id}::{call_key}::C{index}"
            payload = dict(item)
            payload["condition_id"] = condition_id
            payload["scope"] = str(payload.get("scope") or "experiment")
            payload["scope_ref"] = str(payload.get("scope_ref") or "")
            payload["evidence"] = self.evidence(payload.get("evidence"), section_path)
            payload.pop("condition_key", None)
            condition = ConditionSet.from_dict(payload)
            self.doc.condition_sets.append(condition)
            condition_map[local_key] = condition_id
            created_conditions.append(condition)

        measurement_map: dict[str, str] = {}
        for index, item in enumerate(raw.get("measurements") or [], start=1):
            if not isinstance(item, dict):
                continue
            local_key = str(item.get("measurement_key") or f"m{index}").strip()
            measurement_id = f"{self.doc.doc_id}::{call_key}::M{index}"
            sample_local = str(item.get("sample_key") or "").strip()
            sample_id = sample_map.get(sample_local) or sample_map.get(sample_local.casefold(), "")
            condition_local = str(item.get("condition_key") or "").strip()
            condition_id = condition_map.get(condition_local, "")
            value_original = item.get("value_original")
            if value_original is None:
                value_original = item.get("value")
            unit_original = item.get("unit_original") or item.get("unit") or ""
            measurement = Measurement(
                measurement_id=measurement_id,
                sample_id=sample_id,
                condition_id=condition_id,
                product=str(item.get("product") or "").strip(),
                product_role=str(item.get("product_role") or "").strip(),
                metric=str(item.get("metric") or "").strip(),
                value=None,
                unit="",
                value_original=value_original,
                unit_original=str(unit_original),
                record_role=str(item.get("record_role") or "primary"),
                origin=str(item.get("origin") or "this_work_experimental"),
                is_main=_as_bool(item.get("is_main")),
                basis=str(item.get("basis") or ""),
                normalization=str(item.get("normalization") or ""),
                uncertainty=dict(item.get("uncertainty") or {}),
                confidence=str(item.get("confidence") or "medium"),
                evidence=self.evidence(item.get("evidence"), section_path),
                missing=dict(item.get("missing") or {}),
            )
            self.doc.measurements.append(measurement)
            measurement_map[local_key] = measurement_id
            measurement_map[local_key.casefold()] = measurement_id

        for condition in created_conditions:
            ref = condition.scope_ref
            if condition.scope == "sample" and ref in sample_map:
                condition.scope_ref = sample_map[ref]
            elif condition.scope == "measurement" and ref in measurement_map:
                condition.scope_ref = measurement_map[ref]

        computational_map: dict[str, str] = {}
        for index, item in enumerate(raw.get("computational_records") or [], start=1):
            if not isinstance(item, dict):
                continue
            local_key = str(item.get("record_key") or f"cr{index}").strip()
            record_id = f"{self.doc.doc_id}::{call_key}::CR{index}"
            sample_local = str(item.get("sample_key") or "").strip()
            sample_id = sample_map.get(sample_local) or sample_map.get(sample_local.casefold(), "")
            record = ComputationalRecord(
                record_id=record_id,
                sample_id=sample_id,
                model=dict(item.get("model") or {}),
                method=dict(item.get("method") or {}),
                conditions=dict(item.get("conditions") or {}),
                result=dict(item.get("result") or {}),
                record_role=str(item.get("record_role") or "primary"),
                origin=str(item.get("origin") or "this_work_computational"),
                comparison_to_experiment=str(item.get("comparison_to_experiment") or ""),
                confidence=str(item.get("confidence") or "medium"),
                evidence=self.evidence(item.get("evidence"), section_path),
                missing=dict(item.get("missing") or {}),
            )
            self.doc.computational_records.append(record)
            computational_map[local_key] = record_id
            computational_map[local_key.casefold()] = record_id
            self.computational_ids.add(record_id)

        claim_origin = {
            "experimental": "this_work_experimental",
            "computational": "this_work_computational",
            "review": "review",
        }.get(branch, "this_work_experimental")
        for index, item in enumerate(raw.get("claims") or [], start=1):
            if not isinstance(item, dict):
                continue
            self.claim_counter += 1
            claim_id = f"{self.doc.doc_id}::{call_key}::CL{self.claim_counter}"
            support_measurements = []
            for key in _string_list(item.get("support_measurement_keys")):
                mapped = measurement_map.get(key) or measurement_map.get(key.casefold())
                if mapped:
                    support_measurements.append(mapped)
                else:
                    self.doc.issues.append(
                        Issue(
                            code="E_CLAIM_SUPPORT_UNKNOWN",
                            message=f"claim 引用了本响应中不存在的 measurement_key：{key}",
                            severity="warning",
                            owner_type="extraction",
                            owner_id=call_key,
                        )
                    )
            support_computational = []
            for key in _string_list(item.get("support_computational_keys")):
                mapped = computational_map.get(key) or computational_map.get(key.casefold())
                if mapped:
                    support_computational.append(mapped)
                else:
                    self.doc.issues.append(
                        Issue(
                            code="E_CLAIM_SUPPORT_UNKNOWN",
                            message=f"claim 引用了本响应中不存在的 computational_key：{key}",
                            severity="warning",
                            owner_type="extraction",
                            owner_id=call_key,
                        )
                    )
            claim_type = str(item.get("claim_type") or "other")
            if claim_type not in CLAIM_TYPES:
                claim_type = "other"
            confidence = str(item.get("confidence") or "medium")
            if confidence not in CONFIDENCE_LEVELS:
                confidence = "medium"
            self.doc.claims.append(
                Claim(
                    claim_id=claim_id,
                    text=str(item.get("text") or ""),
                    claim_type=claim_type,
                    origin=claim_origin,
                    support_measurement_ids=support_measurements,
                    support_computational_ids=support_computational,
                    support_characterization_refs=_string_list(
                        item.get("support_characterization_refs")
                    ),
                    contrary_evidence=_string_list(item.get("contrary_evidence")),
                    confidence=confidence,
                    evidence=self.evidence(item.get("evidence"), section_path),
                )
            )

        for item in raw.get("issues") or []:
            if not isinstance(item, dict):
                continue
            self.doc.issues.append(
                Issue(
                    code=str(item.get("code") or "ISSUE"),
                    message=str(item.get("message") or ""),
                    severity=str(item.get("severity") or "warning"),
                    owner_type="extraction",
                    owner_id=call_key,
                    evidence=str(item.get("evidence") or ""),
                )
            )

    def resolve_main_labels(self, labels: list[str]) -> None:
        for label in labels:
            sample = self._find_sample(label)
            if sample is None:
                self.doc.issues.append(
                    Issue(
                        code="E_MAIN_ENTITY_UNKNOWN",
                        message=f"profile 的主催化剂标签未在抽取到的样品中找到：{label}",
                        severity="warning",
                        owner_type="document",
                        owner_id=self.doc.doc_id,
                    )
                )
                continue
            sample.is_main = True
            if sample.sample_id not in self.doc.main_catalyst_ids:
                self.doc.main_catalyst_ids.append(sample.sample_id)


def _call_json(
    client: DeepSeekClient,
    prompt: str,
    *,
    system: str,
    max_tokens: int,
    attempts: int = 2,
) -> dict[str, Any]:
    current = prompt
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            return parse_json_object(
                client.chat(current, system=system, max_tokens=max_tokens, json_mode=True)
            )
        except LLMTruncationError:
            raise
        except (LLMError, ValueError, KeyError) as exc:
            last_error = exc
            current = (
                prompt
                + "\n\n上一次输出无法通过解析或校验，请只重新输出一个完整 JSON 对象。错误："
                + str(exc)[:800]
            )
    raise RuntimeError(f"模型输出无法解析为 JSON：{last_error}")


def _cache_key(
    prompt: str, system: str, settings: Settings, max_tokens: int
) -> str:
    digest = hashlib.sha256()
    digest.update(system.encode("utf-8"))
    digest.update(prompt.encode("utf-8"))
    digest.update(settings.model.encode("utf-8"))
    digest.update(str(max_tokens).encode("utf-8"))
    return digest.hexdigest()[:24]


def _call_cached_json(
    client: DeepSeekClient,
    prompt: str,
    *,
    system: str,
    max_tokens: int,
    cache_dir: str | Path | None,
    doc_id: str,
    force: bool = False,
) -> dict[str, Any]:
    cache_path: Path | None = None
    if cache_dir:
        cache_path = (
            Path(cache_dir)
            / f"{doc_id}__{_cache_key(prompt, system, client.settings, max_tokens)}.json"
        )
        if cache_path.is_file() and not force:
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
    result = _call_json(
        client, prompt, system=system, max_tokens=max_tokens
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


def extract_document(
    markdown_text: str,
    doc_id: str,
    settings: Settings,
    *,
    source_path: str = "",
    doi: str = "",
    year: int | None = None,
    max_chars_per_call: int = 30000,
    max_sections: int | None = None,
    verbose: bool = False,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> tuple[Document, list[dict[str, Any]]]:
    parsed = context.parse_markdown(
        markdown_text, fallback_title=Path(source_path).stem if source_path else doc_id
    )
    title = str(getattr(parsed, "title", "") or Path(source_path).stem or doc_id)
    blocks = context.flatten_blocks(parsed)
    for block in blocks:
        block["doc_id"] = doc_id
    block_texts = {block["block_id"]: block["text"] for block in blocks}
    block_meta = {block["block_id"]: block for block in blocks}
    client = DeepSeekClient(settings)
    system = prompts.load_prompt("system")

    profile_prompt = prompts.render_prompt(
        "document_profile",
        TITLE=title,
        SECTIONS=context.profile_context(parsed),
    )
    profile = _call_cached_json(
        client,
        profile_prompt,
        system=system,
        max_tokens=4096,
        cache_dir=cache_dir,
        doc_id=doc_id,
        force=force,
    )

    article_type = str(profile.get("article_type") or "other")
    streams = _string_list(profile.get("streams"))
    main_focus = str(profile.get("main_focus") or "")
    review_like = article_type == "review" or "review" in streams
    review_mainline = str(profile.get("review_mainline") or "") if review_like else ""
    tags = profile.get("tags") if isinstance(profile.get("tags"), dict) else {}
    main_products = _string_list(profile.get("main_products"))
    main_labels = _string_list(profile.get("main_catalyst_labels"))

    doc = Document(
        doc_id=doc_id,
        title=title,
        doi=doi or extract_doi(markdown_text),
        year=year,
        article_type=article_type,
        streams=streams,
        main_focus=main_focus,
        review_mainline=review_mainline,
        tags={
            str(field): _string_list(values)
            for field, values in tags.items()
        },
        main_products=main_products,
        source_path=source_path,
        source_sha256=hashlib.sha256(markdown_text.encode("utf-8")).hexdigest(),
        meta={
            "schema_version": SCHEMA_VERSION,
            "spec_version": SPEC_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "prompt_version": prompts.prompt_version(settings.model),
            "model": settings.model,
            "profile_confidence": profile.get("confidence"),
        },
    )

    merger = _Merger(doc, block_texts, block_meta)
    for item in profile.get("issues") or []:
        if isinstance(item, dict):
            doc.issues.append(
                Issue(
                    code=str(item.get("code") or "ISSUE"),
                    message=str(item.get("message") or ""),
                    severity=str(item.get("severity") or "warning"),
                    owner_type="document_profile",
                    owner_id=doc_id,
                    evidence=str(item.get("evidence") or ""),
                )
            )

    main_claim = str(profile.get("main_claim") or "").strip()
    if main_claim:
        confidence = str(profile.get("confidence") or "medium")
        if confidence not in CONFIDENCE_LEVELS:
            confidence = "medium"
        if review_like:
            claim_origin = "review"
        elif "experimental" in streams:
            claim_origin = "this_work_experimental"
        else:
            claim_origin = "this_work_computational"
        main_claim_id = f"{doc_id}::main_claim"
        doc.claims.append(
            Claim(
                claim_id=main_claim_id,
                text=main_claim,
                claim_type="other",
                origin=claim_origin,
                confidence=confidence,
                evidence=merger.evidence(profile.get("main_claim_evidence"), []),
            )
        )
        doc.main_claim_ids.append(main_claim_id)

    packets = context.build_packets(parsed, max_chars=max_chars_per_call)
    if max_sections is not None:
        packets = packets[: max(0, int(max_sections))]

    if review_like:
        branches = [("review", "review_extract")]
    else:
        branches = []
        if "experimental" in streams:
            branches.append(("experimental", "experimental_extract"))
        if "computational" in streams:
            branches.append(("computational", "computational_extract"))
        if not branches:
            branches = [("experimental", "experimental_extract")]
            doc.issues.append(
                Issue(
                    code="W_MISSING_FIELD",
                    message="profile 未给出有效 streams，暂按 experimental 分支抽取",
                    severity="warning",
                    owner_type="document",
                    owner_id=doc_id,
                )
            )

    for packet in packets:
        for branch, prompt_name in branches:
            call_key = (
                f"{packet['section_id']}-b{packet['batch_index']}-{branch}"
            )
            batch_note = (
                f"本小节共 {packet['batch_count']} 批，这是第 "
                f"{packet['batch_index']}/{packet['batch_count']} 批；只处理本批 blocks。"
            )
            prompt = prompts.render_prompt(
                prompt_name,
                TITLE=title,
                PAPER_TYPE=article_type,
                STREAMS=_json_value(streams),
                SECTION_PATH=" > ".join(packet.get("path") or []),
                SECTION_HEADING=packet.get("heading") or "",
                BATCH_NOTE=batch_note,
                BLOCKS=context.render_packet(packet),
            )
            if verbose:
                print(
                    f"[extract] {doc_id} section={packet['section_id']} "
                    f"batch={packet['batch_index']}/{packet['batch_count']} branch={branch}"
                )
            raw = _call_cached_json(
                client,
                prompt,
                system=system,
                max_tokens=settings.max_tokens,
                cache_dir=cache_dir,
                doc_id=doc_id,
                force=force,
            )
            merger.merge(
                raw,
                call_key=call_key,
                section_path=list(packet.get("path") or []),
                branch=branch,
            )

    merger.resolve_main_labels(main_labels)

    doc, standardize_issues = standardize_document(doc)
    validation_issues, conflicts = validate_document(doc, block_texts=block_texts)
    doc.issues = [*doc.issues, *standardize_issues, *validation_issues]
    doc.conflicts = conflicts
    return doc, blocks
