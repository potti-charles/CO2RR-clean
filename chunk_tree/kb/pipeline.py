from __future__ import annotations

import hashlib
import json
import re
import traceback
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SCHEMA_VERSION, Settings
from .llm import DeepSeekClient, LLMTruncatedError, parse_json_object
from .markdown_parser import Block, ParsedDocument, Section, parse_markdown
from .prompts import pipeline_fingerprint, render_prompt
from .tree import build_tree_from_parsed, canonical_block_id


VALID_STREAMS = {
    "experimental",
    "computational",
    "review",
    "background",
    "bridge",
    "other",
}
REVIEW_PATCH_FIELDS = frozenset(
    {
        "stream",
        "aspect",
        "title",
        "about",
        "mentions",
        "facets",
        "model",
        "method",
        "evidence_level",
        "uncertain",
    }
)


class OutputValidationError(RuntimeError):
    """The model returned a response that failed semantic validation."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def normalize_string_list(value: Any) -> list[str]:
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


def normalize_facets(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, list[str]] = {}
    for key, raw in value.items():
        field = str(key).strip()
        values = normalize_string_list(raw)
        if field and values:
            result[field] = values
    return result


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def make_issue(
    stage: str,
    code: str,
    message: str,
    evidence: Any = "",
    *,
    doc_id: str | None = None,
    section_id: str | None = None,
    chunk_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(evidence, str):
        evidence = json.dumps(evidence, ensure_ascii=False)
    return {
        "stage": stage,
        "code": code,
        "message": message,
        "evidence": evidence[:1500],
        "doc_id": doc_id,
        "section_id": section_id,
        "chunk_id": chunk_id,
    }


def normalize_issues(raw: Any, stage: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    items = raw if isinstance(raw, list) else [raw]
    result = []
    for item in items:
        if isinstance(item, dict):
            code = str(item.get("code") or "ISSUE").strip()
            message = str(item.get("message") or item.get("msg") or "").strip()
            evidence = item.get("evidence") or ""
            if not isinstance(evidence, str):
                evidence = json.dumps(evidence, ensure_ascii=False)
        elif isinstance(item, str):
            code = "ISSUE"
            message = item.strip()
            evidence = ""
        else:
            continue
        if not message and not evidence:
            continue
        result.append(
            {
                "stage": stage,
                "code": code,
                "message": message,
                "evidence": str(evidence)[:1500],
                "doc_id": None,
                "section_id": None,
                "chunk_id": None,
            }
        )
    return result


def build_profile_context(document: ParsedDocument) -> str:
    lines = []
    for section in document.sections:
        path = " > ".join(section.path) if section.path else (section.heading or "(preamble)")
        preview = re.sub(r"\s+", " ", section.text).strip()
        if len(preview) > 400:
            preview = preview[:400] + "…"
        if preview:
            lines.append(f"- {path}: {preview}")
        else:
            lines.append(f"- {path}: (无直接正文)")
    return "\n".join(lines)[:24000]


def validate_profile(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("profile 输出不是 JSON 对象")
    allowed = {"experimental", "computational", "review"}
    raw_streams = data.get("streams")
    if isinstance(raw_streams, str):
        raw_streams = [raw_streams]
    if not isinstance(raw_streams, list):
        raise ValueError("streams 必须是数组")
    streams: list[str] = []
    for item in raw_streams:
        value = str(item).strip().lower()
        if not value:
            continue
        if value not in allowed:
            raise ValueError(f"未知 stream：{value}")
        if value not in streams:
            streams.append(value)
    if not streams:
        raise ValueError("streams 为空")
    paper_type = str(data.get("paper_type") or "other").strip().lower()
    if paper_type not in {"research", "review", "perspective", "other"}:
        paper_type = "other"
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return {
        "paper_type": paper_type,
        "streams": streams,
        "confidence": confidence,
        "features": normalize_string_list(data.get("features")),
        "issues": normalize_issues(data.get("issues"), "profile"),
    }


def batch_blocks(blocks: list[Block], max_chars: int) -> list[list[Block]]:
    batches: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        length = len(block.text)
        if current and size + length > max_chars:
            batches.append(current)
            current = []
            size = 0
        current.append(block)
        size += length
    if current:
        batches.append(current)
    return batches


def validate_section_output(
    data: Any,
    batch: list[Block],
    profile: dict[str, Any],
    section: Section,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(data, dict):
        raise ValueError("section 输出不是 JSON 对象")
    raw_chunks = data.get("chunks")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise ValueError("chunks 必须是非空数组")

    expected = [block.block_id for block in batch]
    seen: list[str] = []
    for chunk in raw_chunks:
        if not isinstance(chunk, dict):
            raise ValueError("chunk 必须是对象")
        ids = chunk.get("block_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("chunk 缺少非空 block_ids")
        seen.extend(str(item).strip() for item in ids)
    if seen != expected:
        missing = [item for item in expected if item not in seen]
        extra = [item for item in seen if item not in expected]
        raise ValueError(
            f"block 覆盖/顺序错误；期望 {expected}；实际 {seen}；"
            f"缺失={missing}；多出={extra}"
        )

    block_map = {block.block_id: block for block in batch}
    # Only the vocabulary itself is enforced here.  Whether a stream disagrees
    # with the document profile is handled after extraction/review as an
    # UNCOVERED_STRUCTURE issue instead of rejecting the truthful model answer.
    allowed_streams = VALID_STREAMS

    issues = normalize_issues(data.get("issues"), "section_extract")
    result = []
    for chunk in raw_chunks:
        ids = [str(item).strip() for item in chunk["block_ids"]]
        stream = str(chunk.get("stream") or "").strip().lower()
        if stream not in allowed_streams:
            raise ValueError(f"chunk stream={stream!r}，允许值={sorted(allowed_streams)}")
        aspect = str(chunk.get("aspect") or "other").strip() or "other"
        title = str(chunk.get("title") or aspect).strip()
        text = "\n\n".join(block_map[block_id].text for block_id in ids)
        raw_facts = chunk.get("facts")
        if raw_facts is None:
            raw_facts = []
        if not isinstance(raw_facts, list):
            issues.append(
                make_issue(
                    "section_extract",
                    "INVALID_FACTS",
                    f"chunk {title!r} 的 facts 不是数组",
                    section_id=section.section_id,
                )
            )
            raw_facts = []
        facts = [item for item in raw_facts if isinstance(item, dict)]
        if len(facts) != len(raw_facts):
            issues.append(
                make_issue(
                    "section_extract",
                    "INVALID_FACT",
                    f"chunk {title!r} 的 facts 含非对象条目",
                    section_id=section.section_id,
                )
            )
        result.append(
            {
                "block_ids": ids,
                "stream": stream,
                "aspect": aspect,
                "title": title,
                "text": text,
                "about": normalize_string_list(chunk.get("about")),
                "mentions": normalize_string_list(chunk.get("mentions")),
                "facets": normalize_facets(chunk.get("facets")),
                "model": chunk.get("model") if isinstance(chunk.get("model"), dict) else None,
                "method": chunk.get("method") if isinstance(chunk.get("method"), dict) else None,
                "evidence_level": str(chunk.get("evidence_level") or "other").strip() or "other",
                "uncertain": normalize_bool(chunk.get("uncertain", False)),
                "facts": facts,
            }
        )
    return result, issues


def normalize_for_match(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def verify_facts(chunk: dict[str, Any], issues: list[dict[str, Any]]) -> None:
    body = normalize_for_match(chunk["text"])
    body_folded = body.casefold()
    kept = []
    for fact in chunk["facts"]:
        quote = fact.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            issues.append(
                make_issue(
                    "label",
                    "QUOTE_MISSING",
                    f"chunk {chunk['chunk_id']} 的 fact 缺少 quote",
                    doc_id=chunk["doc_id"],
                    section_id=chunk["section_id"],
                    chunk_id=chunk["chunk_id"],
                )
            )
            continue
        normalized = normalize_for_match(quote)
        if normalized and (normalized in body or normalized.casefold() in body_folded):
            kept.append(fact)
        else:
            issues.append(
                make_issue(
                    "label",
                    "QUOTE_NOT_FOUND",
                    f"chunk {chunk['chunk_id']} 的 fact quote 无法在原文定位",
                    quote,
                    doc_id=chunk["doc_id"],
                    section_id=chunk["section_id"],
                    chunk_id=chunk["chunk_id"],
                )
            )
    chunk["facts"] = kept


def call_json(
    client: DeepSeekClient,
    prompt: str,
    validate: Any,
    *,
    max_tokens: int,
    stage: str,
    attempts: int = 2,
) -> Any:
    last_error: Exception | None = None
    current = prompt
    for attempt in range(attempts):
        try:
            text = client.chat(current, max_tokens=max_tokens)
        except LLMTruncatedError:
            # Truncation is deterministic for the same request; let the caller
            # split the batch instead of sending the same prompt again.
            raise
        try:
            data = parse_json_object(text)
            return validate(data)
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                break
            hint = str(exc)[:1500]
            current = (
                prompt
                + "\n\n【上一次输出没有通过检查，请重新输出完整 JSON】\n"
                + hint
            )
    raise OutputValidationError(f"{stage} 失败：{last_error}") from last_error


def expected_streams_for_profile(profile: dict[str, Any]) -> set[str]:
    """Streams plausible for a profile; disagreement is an issue, not a failure."""
    streams = set(profile.get("streams") or [])
    expected = streams | {"background", "other"}
    if {"experimental", "computational"} <= streams:
        expected.add("bridge")
    return expected


def stream_scope_issue(
    profile: dict[str, Any],
    stream: str,
    *,
    doc_id: str,
    section_id: str,
) -> dict[str, Any] | None:
    expected = expected_streams_for_profile(profile)
    if stream in expected:
        return None
    return make_issue(
        "label",
        "UNCOVERED_STRUCTURE",
        f"chunk stream={stream!r} 不在 profile streams={sorted(set(profile.get('streams') or []))}"
        f" 的预计范围 {sorted(expected)}；已保留该 chunk。请复核 profile 是否漏判证据流。",
        f"stream={stream}",
        doc_id=doc_id,
        section_id=section_id,
    )


def _review_chunk_index(value: Any, chunk_count: int) -> int:
    if isinstance(value, bool):
        raise ValueError("chunk_index 不能是布尔值")
    if isinstance(value, int):
        index = value
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        index = int(value.strip())
    else:
        raise ValueError(f"chunk_index 必须是整数：{value!r}")
    if not 0 <= index < chunk_count:
        raise ValueError(f"chunk_index 越界：{index}（共 {chunk_count} 个候选 chunk）")
    return index


def validate_review_output(data: Any, chunk_count: int) -> dict[str, Any]:
    """Validate the shape of a review response before applying its patches."""
    if not isinstance(data, dict):
        raise ValueError("复核输出不是 JSON 对象")
    raw_issues = data.get("issues")
    if raw_issues is None:
        raw_issues = []
    if not isinstance(raw_issues, list):
        raise ValueError("复核输出 issues 必须是数组")
    issues: list[dict[str, Any]] = []
    for item in raw_issues:
        if isinstance(item, str):
            item = {"message": item}
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "REVIEW_ISSUE").strip()
        message = str(item.get("message") or item.get("msg") or "").strip()
        evidence = item.get("evidence") or ""
        if not isinstance(evidence, str):
            evidence = json.dumps(evidence, ensure_ascii=False)
        if not message and not evidence:
            continue
        index = None
        if item.get("chunk_index") is not None:
            try:
                index = _review_chunk_index(item.get("chunk_index"), chunk_count)
            except ValueError:
                index = item.get("chunk_index")
        issues.append(
            {
                "code": code,
                "message": message,
                "evidence": evidence[:1500],
                "chunk_index": index,
                "field": str(item.get("field") or "").strip() or None,
            }
        )

    raw_patches = data.get("patches")
    if raw_patches is None:
        raw_patches = []
    if not isinstance(raw_patches, list):
        raise ValueError("复核输出 patches 必须是数组")
    patches: list[dict[str, Any]] = []
    for item in raw_patches:
        if not isinstance(item, dict):
            raise ValueError("复核 patch 必须是对象")
        index = _review_chunk_index(item.get("chunk_index"), chunk_count)
        fields = item.get("fields")
        if fields is None:
            fields = {}
        if not isinstance(fields, dict):
            raise ValueError(f"chunk_index={index} 的 patch.fields 必须是对象")
        selected: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in REVIEW_PATCH_FIELDS:
                continue
            if key == "facets" and not isinstance(value, dict):
                raise ValueError(f"chunk_index={index} 的 patch.facets 必须是完整对象")
            if key in {"model", "method"} and value is not None and not isinstance(value, dict):
                raise ValueError(f"chunk_index={index} 的 patch.{key} 必须是对象或 null")
            if key == "stream" and str(value or "").strip().lower() not in VALID_STREAMS:
                raise ValueError(f"chunk_index={index} 的 patch.stream 不是合法取值：{value!r}")
            selected[key] = value
        if selected:
            patches.append(
                {
                    "chunk_index": index,
                    "fields": selected,
                    "reason": str(item.get("reason") or "")[:500],
                }
            )
    return {"issues": issues, "patches": patches}


def apply_review_patches(
    chunks: list[dict[str, Any]],
    review: dict[str, Any],
    *,
    doc_id: str,
    section_id: str,
) -> list[dict[str, Any]]:
    """Apply reviewer label patches. Block ids, text and facts never change."""
    problems: list[dict[str, Any]] = []
    for patch in review.get("patches") or []:
        index = patch.get("chunk_index")
        if not isinstance(index, int) or not 0 <= index < len(chunks):
            continue
        target = chunks[index]
        for key, value in (patch.get("fields") or {}).items():
            if key not in REVIEW_PATCH_FIELDS:
                continue
            if key == "stream":
                stream = str(value or "").strip().lower()
                if stream not in VALID_STREAMS:
                    problems.append(
                        make_issue(
                            "section_review",
                            "INVALID_REVIEW_PATCH",
                            f"chunk_index={index} 给出非法 stream={value!r}，已忽略该字段",
                            "stream",
                            doc_id=doc_id,
                            section_id=section_id,
                        )
                    )
                    continue
                target["stream"] = stream
            elif key in {"aspect", "title"}:
                text = str(value or "").strip()
                if text:
                    target[key] = text
            elif key == "evidence_level":
                target[key] = str(value or "other").strip() or "other"
            elif key in {"about", "mentions"}:
                target[key] = normalize_string_list(value)
            elif key == "facets":
                target[key] = normalize_facets(value)
            elif key in {"model", "method"}:
                target[key] = value if isinstance(value, dict) else None
            elif key == "uncertain":
                target[key] = normalize_bool(value)
    return problems


def build_section_extract_prompt(
    title: str,
    profile: dict[str, Any],
    section: Section,
    batch: list[Block],
    batch_note: str,
) -> str:
    blocks_text = "\n\n".join(
        f"[{block.block_id}] type={block.kind}\n{block.text}" for block in batch
    )
    return render_prompt(
        "section_extract",
        TITLE=title,
        PAPER_TYPE=profile["paper_type"],
        STREAMS=json.dumps(profile["streams"], ensure_ascii=False),
        SECTION_PATH=" > ".join(section.path) if section.path else "(preamble)",
        SECTION_HEADING=section.heading or "(preamble)",
        BATCH_NOTE=batch_note,
        BLOCKS=blocks_text,
    )


def build_section_review_prompt(section_prompt: str, raw_chunks: list[dict[str, Any]]) -> str:
    candidates = []
    for index, chunk in enumerate(raw_chunks):
        item = {"chunk_index": index}
        item.update({key: value for key, value in chunk.items() if key != "text"})
        candidates.append(item)
    return section_prompt + "\n\n" + render_prompt(
        "section_review",
        CANDIDATE_CHUNKS=json.dumps(candidates, ensure_ascii=False, indent=1),
    )


def extract_section_batch(
    client: DeepSeekClient,
    settings: Settings,
    title: str,
    profile: dict[str, Any],
    section: Section,
    batch: list[Block],
    *,
    batch_note: str,
    stage: str,
    review_rounds: int,
    doc_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract one batch, splitting on truncation/invalid output, then LLM-review it."""
    prompt = build_section_extract_prompt(title, profile, section, batch, batch_note)
    try:
        raw_chunks, section_issues = call_json(
            client,
            prompt,
            lambda data: validate_section_output(data, batch, profile, section),
            max_tokens=settings.max_tokens,
            stage=stage,
        )
    except (LLMTruncatedError, OutputValidationError) as exc:
        if len(batch) <= 1:
            raise RuntimeError(
                f"{stage} 在单个 block 上仍失败，无法再拆分；可提高 --max-tokens 或人工拆分该 block：{exc}"
            ) from exc
        middle = len(batch) // 2
        split_issue = make_issue(
            "section_extract",
            "BATCH_SPLIT",
            f"小节 {section.section_id} 本批 {len(batch)} 个 blocks 抽取失败"
            f"（{type(exc).__name__}：{str(exc)[:400]}），已自动对半拆成两个子批重试。",
            ",".join(block.block_id for block in batch),
            doc_id=doc_id,
            section_id=section.section_id,
        )
        left_chunks, left_issues = extract_section_batch(
            client,
            settings,
            title,
            profile,
            section,
            batch[:middle],
            batch_note=batch_note + "（上一批输出失败，已自动对半拆分，只处理本子批）",
            stage=stage + ".L",
            review_rounds=review_rounds,
            doc_id=doc_id,
        )
        right_chunks, right_issues = extract_section_batch(
            client,
            settings,
            title,
            profile,
            section,
            batch[middle:],
            batch_note=batch_note + "（上一批输出失败，已自动对半拆分，只处理本子批）",
            stage=stage + ".R",
            review_rounds=review_rounds,
            doc_id=doc_id,
        )
        return left_chunks + right_chunks, [split_issue, *left_issues, *right_issues]

    for round_number in range(1, review_rounds + 1):
        review_prompt = build_section_review_prompt(prompt, raw_chunks)
        try:
            review = call_json(
                client,
                review_prompt,
                lambda data: validate_review_output(data, len(raw_chunks)),
                max_tokens=settings.max_tokens,
                stage=f"{stage} review {round_number}",
            )
        except Exception as exc:
            # A failed reviewer call must not throw away a valid extraction.
            section_issues.append(
                make_issue(
                    "section_review",
                    "LLM_REVIEW_FAILED",
                    f"第 {round_number} 轮 LLM 复核失败，保留上一轮结果："
                    f"{type(exc).__name__}: {str(exc)[:800]}",
                    doc_id=doc_id,
                    section_id=section.section_id,
                )
            )
            break
        for item in review["issues"]:
            prefix_parts = []
            if item.get("chunk_index") is not None:
                prefix_parts.append(f"chunk_index={item['chunk_index']}")
            if item.get("field"):
                prefix_parts.append(str(item["field"]))
            message = str(item.get("message") or "")
            if prefix_parts:
                message = f"[{', '.join(prefix_parts)}] {message}"
            issue = make_issue(
                "section_review",
                str(item.get("code") or "REVIEW_ISSUE"),
                message,
                item.get("evidence", ""),
                doc_id=doc_id,
                section_id=section.section_id,
            )
            issue["chunk_index"] = item.get("chunk_index")
            issue["field"] = item.get("field")
            section_issues.append(issue)
        section_issues.extend(
            apply_review_patches(
                raw_chunks,
                review,
                doc_id=doc_id,
                section_id=section.section_id,
            )
        )
    return raw_chunks, section_issues


def _load_checkpoint(
    path: Path | None,
    *,
    doc_id: str,
    input_sha: str,
    text_sha: str,
    pipeline_version: str,
) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    if data.get("doc_id") != doc_id:
        return None
    if data.get("input_sha256") != input_sha:
        return None
    if data.get("text_sha256") != text_sha:
        return None
    if data.get("pipeline_version") != pipeline_version:
        return None
    if not isinstance(data.get("batches"), dict):
        data["batches"] = {}
    return data


def _save_checkpoint(path: Path | None, checkpoint: dict[str, Any]) -> None:
    if path is not None:
        atomic_write_json(path, checkpoint)


def process_document(
    doc_id: str,
    path: Path,
    raw_text: str,
    input_sha: str,
    client: DeepSeekClient,
    settings: Settings,
    fingerprint: dict[str, Any],
    max_chars_per_call: int,
    *,
    review_rounds: int = 1,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Extract one document, resuming completed batches from a checkpoint."""
    raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    pipeline_version = str(fingerprint["pipeline_version"])
    parsed = parse_markdown(raw_text, fallback_title=path.stem)
    if not parsed.sections:
        raise RuntimeError("Markdown 未解析出任何章节或内容")
    title = parsed.title or path.stem
    _, tree_nodes, tree_blocks = build_tree_from_parsed(parsed)

    checkpoint = _load_checkpoint(
        checkpoint_path,
        doc_id=doc_id,
        input_sha=input_sha,
        text_sha=text_sha,
        pipeline_version=pipeline_version,
    )
    if checkpoint is None:
        checkpoint = {
            "schema_version": SCHEMA_VERSION,
            "doc_id": doc_id,
            "input_sha256": input_sha,
            "text_sha256": text_sha,
            "pipeline_version": pipeline_version,
            "profile": None,
            "batches": {},
        }

    profile = checkpoint.get("profile")
    if not isinstance(profile, dict):
        profile_prompt = render_prompt(
            "document_profile",
            TITLE=title,
            SECTIONS=build_profile_context(parsed),
        )
        profile = call_json(
            client,
            profile_prompt,
            validate_profile,
            max_tokens=2048,
            stage="document_profile",
        )
        checkpoint["profile"] = profile
        _save_checkpoint(checkpoint_path, checkpoint)

    issues: list[dict[str, Any]] = []
    for issue in profile["issues"]:
        issues.append({**issue, "doc_id": doc_id})
    if profile["confidence"] < 0.5:
        issues.append(
            make_issue(
                "profile",
                "LOW_CONFIDENCE",
                f"profile confidence={profile['confidence']}",
                doc_id=doc_id,
            )
        )

    chunks: list[dict[str, Any]] = []
    sections_out: list[dict[str, Any]] = []
    saved_batches: dict[str, Any] = checkpoint["batches"]
    for section in parsed.sections:
        if not section.blocks:
            sections_out.append(
                {
                    "section_id": section.section_id,
                    "parent_id": section.parent_id,
                    "children": list(section.children),
                    "heading": section.heading,
                    "level": section.level,
                    "path": list(section.path),
                    "text": "",
                    "block_ids": [],
                    "chunk_ids": [],
                }
            )
            continue
        batches = batch_blocks(section.blocks, max_chars_per_call)
        section_chunk_ids: list[str] = []
        for batch_number, batch in enumerate(batches, start=1):
            if len(batches) == 1:
                batch_note = "本批覆盖该小节全部 blocks。"
            else:
                batch_note = (
                    f"该小节共 {len(batches)} 批，这是第 {batch_number}/{len(batches)} 批；"
                    "只处理本批 blocks。"
                )
            expected_block_ids = [block.block_id for block in batch]
            batch_key = f"{section.section_id}#{batch_number}"
            cached_batch = saved_batches.get(batch_key)
            if (
                isinstance(cached_batch, dict)
                and cached_batch.get("block_ids") == expected_block_ids
                and isinstance(cached_batch.get("chunks"), list)
                and isinstance(cached_batch.get("issues"), list)
            ):
                raw_chunks = cached_batch["chunks"]
                section_issues = cached_batch["issues"]
            else:
                raw_chunks, section_issues = extract_section_batch(
                    client,
                    settings,
                    title,
                    profile,
                    section,
                    batch,
                    batch_note=batch_note,
                    stage=f"section {section.section_id} batch {batch_number}/{len(batches)}",
                    review_rounds=review_rounds,
                    doc_id=doc_id,
                )
                saved_batches[batch_key] = {
                    "block_ids": expected_block_ids,
                    "chunks": raw_chunks,
                    "issues": section_issues,
                }
                _save_checkpoint(checkpoint_path, checkpoint)

            for issue in section_issues:
                issues.append(
                    {
                        **issue,
                        "doc_id": issue.get("doc_id") or doc_id,
                        "section_id": issue.get("section_id") or section.section_id,
                    }
                )

            for raw_chunk in raw_chunks:
                chunk_id = f"{doc_id}::ch{len(chunks) + 1:04d}"
                local_block_ids = [
                    str(item).strip() for item in (raw_chunk.get("block_ids") or [])
                ]
                chunk = {
                    **raw_chunk,
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_id": section.section_id,
                    "section_heading": section.heading,
                    "section_path": list(section.path),
                    "order_index": len(chunks),
                    # Canonical evidence ids are global (sX:bY), matching the
                    # database layer.  The section-local ids stay available
                    # for provenance/debugging.
                    "local_block_ids": local_block_ids,
                    "block_ids": [
                        canonical_block_id(section.section_id, item)
                        for item in local_block_ids
                    ],
                }
                verify_facts(chunk, issues)
                if chunk.get("uncertain"):
                    issues.append(
                        make_issue(
                            "label",
                            "UNCERTAIN_CHUNK",
                            f"chunk {chunk_id} 被模型标记为 uncertain=true",
                            doc_id=doc_id,
                            section_id=section.section_id,
                            chunk_id=chunk_id,
                        )
                    )
                scope_issue = stream_scope_issue(
                    profile,
                    str(chunk.get("stream") or ""),
                    doc_id=doc_id,
                    section_id=section.section_id,
                )
                if scope_issue is not None:
                    scope_issue["chunk_id"] = chunk_id
                    issues.append(scope_issue)
                chunks.append(chunk)
                section_chunk_ids.append(chunk_id)

        sections_out.append(
            {
                "section_id": section.section_id,
                "parent_id": section.parent_id,
                "children": list(section.children),
                "heading": section.heading,
                "level": section.level,
                "path": list(section.path),
                "text": section.text,
                "block_ids": [
                    canonical_block_id(section.section_id, block.block_id)
                    for block in section.blocks
                ],
                "chunk_ids": section_chunk_ids,
            }
        )

    if not chunks:
        raise RuntimeError("没有生成任何 chunk")

    document = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "doc_id": doc_id,
            "title": title,
            "source_path": str(path),
            "input_sha256": input_sha,
            "text_sha256": text_sha,
            "model": settings.model,
            "base_url": settings.base_url,
            "pipeline_version": pipeline_version,
            "prompt_version": fingerprint["prompt_version"],
            "code_version": fingerprint["code_version"],
            "generation_settings": fingerprint.get("generation_settings", {}),
            "processed_at": utc_now(),
        },
        "profile": profile,
        "sections": sections_out,
        "chunks": chunks,
        "issues": issues,
        "tree": {"title": title, "nodes": tree_nodes},
        "blocks": tree_blocks,
    }
    if checkpoint_path is not None:
        try:
            checkpoint_path.unlink(missing_ok=True)
        except OSError:
            pass
    return document


DERIVED_MARKDOWN_NAMES = frozenset({"figure_reviews.md", "document.reviewed.md"})
DERIVED_DIR_NAMES = frozenset({"reviews", "units"})


def sanitize_doc_id(value: str) -> str:
    base = re.sub(r"[^\w.-]+", "_", str(value).strip(), flags=re.UNICODE).strip("._")
    return base or "doc"


def _is_derived_path(path: Path) -> bool:
    return path.name in DERIVED_MARKDOWN_NAMES or path.parent.name in DERIVED_DIR_NAMES


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 run_manifest.json：{path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"run_manifest.json 不是 JSON 对象：{path}")
    return data


def _manifest_path(value: str, base_dir: Path) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    if not candidate.exists():
        # Be tolerant of a copied output directory whose manifest kept old
        # absolute paths: try the same file name next to the manifest.
        sibling = base_dir / candidate.name
        if sibling.exists():
            candidate = sibling
    return candidate.resolve()


def _staged_manifest_document(directory: Path) -> tuple[str, Path]:
    manifest_path = directory / "run_manifest.json"
    manifest = _read_manifest(manifest_path)
    status = str(manifest.get("status") or "").lower()
    if status and status != "complete":
        raise ValueError(f"run_manifest.json 状态不是 complete：{status!r}（{manifest_path}）")
    outputs = manifest.get("outputs") if isinstance(manifest.get("outputs"), dict) else {}
    raw_value = outputs.get("raw_markdown")
    raw_doc_id = manifest.get("doc_id")
    if not raw_value or not raw_doc_id:
        raise ValueError(
            f"run_manifest.json 缺少 doc_id 或 outputs.raw_markdown，无法确定 canonical 主文：{manifest_path}"
        )
    raw_path = _manifest_path(str(raw_value), directory)
    if not raw_path.is_file():
        raise FileNotFoundError(f"run_manifest.json 指向的 canonical 主文不存在：{raw_path}")
    return sanitize_doc_id(str(raw_doc_id)), raw_path


def _manifest_doc_id_for_file(path: Path) -> str | None:
    for base in (path.parent, path.parent.parent):
        manifest_path = base / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = _read_manifest(manifest_path)
        except ValueError:
            continue
        outputs = manifest.get("outputs") if isinstance(manifest.get("outputs"), dict) else {}
        raw_value = outputs.get("raw_markdown")
        raw_doc_id = manifest.get("doc_id")
        if not raw_value or not raw_doc_id:
            continue
        candidate = _manifest_path(str(raw_value), base)
        if candidate == path.resolve():
            return sanitize_doc_id(str(raw_doc_id))
    return None


def resolve_documents(input_path: str | Path, doc_id: str | None = None) -> list[tuple[str, Path]]:
    """Resolve an input into (doc_id, canonical Markdown) without guessing.

    The old implementation rglob-ed every .md below a directory and silently
    hashed duplicate stems.  That pulled reviews/, units/ and test outputs into
    docs/ and made ids depend on directory layout.  New rules:

    * a file must be a canonical main Markdown (not a derived review), and
      ``doc_id`` may be given explicitly;
    * a directory with ``run_manifest.json`` contributes exactly its staged
      ``outputs.raw_markdown`` and uses the manifest ``doc_id``;
    * any other directory contributes only its top-level .md files; duplicate
      ids are an error, never an automatic path-hash rename;
    * recursion is intentionally not performed.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() != ".md":
            raise ValueError(f"输入文件不是 .md：{input_path}")
        if _is_derived_path(input_path):
            raise ValueError(
                f"这是复核/分单元派生 Markdown，不应作为论文正文入库：{input_path}；"
                "请传入 run_manifest.json 指向的 outputs.raw_markdown 或论文主文。"
            )
        canonical = sanitize_doc_id(doc_id) if doc_id else (
            _manifest_doc_id_for_file(input_path) or sanitize_doc_id(input_path.stem)
        )
        return [(canonical, input_path)]
    if not input_path.is_dir():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    if input_path.name in DERIVED_DIR_NAMES:
        raise ValueError(
            f"{input_path} 是分单元/复核派生目录；请传入含 run_manifest.json 的 run 输出目录或 canonical 主文文件。"
        )

    manifest_path = input_path / "run_manifest.json"
    if manifest_path.is_file():
        manifest_doc_id, raw_path = _staged_manifest_document(input_path)
        return [(sanitize_doc_id(doc_id) if doc_id else manifest_doc_id, raw_path)]

    files = sorted(
        path
        for path in input_path.glob("*.md")
        if path.is_file() and not path.name.startswith("~$") and not _is_derived_path(path)
    )
    if not files:
        raise FileNotFoundError(
            f"目录顶层没有 canonical .md：{input_path}。"
            "不再递归扫描：reviews/、units/ 和测试子目录里的 Markdown 不会自动入库；"
            "请传具体子目录/文件，或带 run_manifest.json 的 run 输出目录。"
        )
    result: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    for path in files:
        canonical = sanitize_doc_id(path.stem)
        folded = canonical.casefold()
        if folded in seen:
            raise ValueError(
                f"doc_id 冲突：{canonical!r} 同时来自 {seen[folded]} 和 {path}。"
                "请分开运行并用 --doc-id 显式指定，不再自动按路径哈希改名。"
            )
        seen[folded] = path
        result.append((canonical, path))
    if doc_id:
        if len(result) != 1:
            raise ValueError("--doc-id 只能用于单篇输入；多篇目录请用 run_manifest.json 或拆开运行。")
        result = [(sanitize_doc_id(doc_id), result[0][1])]
    return result


def discover_markdown(input_path: str | Path) -> list[Path]:
    """Backward-compatible path list; uses :func:`resolve_documents` rules."""
    return [path for _, path in resolve_documents(input_path)]


def make_doc_ids(files: list[Path], input_path: Path | None = None) -> list[tuple[str, Path]]:
    """Deprecated stem-based helper kept for callers; duplicates now raise."""
    result: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for path in files:
        canonical = sanitize_doc_id(path.stem)
        if canonical.casefold() in seen:
            raise ValueError(
                f"doc_id 冲突：{canonical!r}；请改用 resolve_documents() 或显式 doc_id，不再自动加路径哈希。"
            )
        seen.add(canonical.casefold())
        result.append((canonical, path))
    return result


def cache_valid(path: Path, input_sha: str, pipeline_version_value: str) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    meta = data.get("meta") or {}
    return (
        data.get("schema_version") == SCHEMA_VERSION
        and meta.get("input_sha256") == input_sha
        and meta.get("pipeline_version") == pipeline_version_value
    )


def _archive_file(out_dir: Path, source: Path, category: str) -> str:
    archive_dir = out_dir / "archive" / category
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = archive_dir / f"{source.stem}.{stamp}{source.suffix}"
    suffix = 2
    while target.exists():
        target = archive_dir / f"{source.stem}.{stamp}-{suffix}{source.suffix}"
        suffix += 1
    source.replace(target)
    return str(target.relative_to(out_dir))


def archive_stale_outputs(out_dir: Path, planned_ids: set[str]) -> list[str]:
    """Move docs/failures that are not in this input plan into out/archive/."""
    archived: list[str] = []
    for subdir in ("docs", "failures"):
        directory = out_dir / subdir
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            if path.stem not in planned_ids:
                archived.append(_archive_file(out_dir, path, f"stale_{subdir}"))
    return archived


def decode_markdown_bytes(raw_bytes: bytes) -> str:
    """Decode like the database layer: UTF-8-SIG, universal newlines."""
    text = raw_bytes.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_reports(
    out_dir: Path,
    input_path: str | Path,
    settings: Settings,
    fingerprint: dict[str, Any],
    *,
    planned_documents: int | None = None,
    archived: list[str] | None = None,
) -> dict[str, Any]:
    docs_dir = out_dir / "docs"
    failures_dir = out_dir / "failures"
    doc_files = sorted(docs_dir.glob("*.json"))
    failure_files = sorted(failures_dir.glob("*.json"))
    issues: list[dict[str, Any]] = []
    chunks_count = 0
    facts_count = 0
    for path in doc_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta") or {}
        doc_id = str(meta.get("doc_id") or path.stem)
        chunks = data.get("chunks") or []
        chunks_count += len(chunks)
        facts_count += sum(len(chunk.get("facts") or []) for chunk in chunks)
        for issue in data.get("issues") or []:
            issues.append({**issue, "doc_id": issue.get("doc_id") or doc_id})

    failed_documents = []
    for path in failure_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        doc_id = str(data.get("doc_id") or path.stem)
        failed_documents.append(
            {
                "doc_id": doc_id,
                "error": data.get("error", ""),
                "source_path": data.get("source_path", ""),
            }
        )
        issues.append(
            {
                "stage": "ingest",
                "code": "DOC_FAILED",
                "message": str(data.get("error") or "document failed"),
                "evidence": str(data.get("source_path") or ""),
                "doc_id": doc_id,
                "section_id": None,
                "chunk_id": None,
            }
        )

    issue_counts = Counter(str(item.get("code") or "ISSUE") for item in issues)
    manifest = {
        "generated_at": utc_now(),
        "input": str(input_path),
        "model": settings.model,
        "base_url": settings.base_url,
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": fingerprint["pipeline_version"],
        "prompt_version": fingerprint["prompt_version"],
        "code_version": fingerprint["code_version"],
        "generation_settings": fingerprint.get("generation_settings", {}),
        "planned_documents": planned_documents if planned_documents is not None else len(doc_files),
        "documents": len(doc_files),
        "chunks": chunks_count,
        "facts": facts_count,
        "issues": len(issues),
        "issue_counts": dict(sorted(issue_counts.items())),
        "failed_documents": failed_documents,
        "archived": archived or [],
    }
    atomic_write_text(
        out_dir / "issues.jsonl",
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in issues),
    )
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def _ingest_document_plans(
    documents: list[tuple[str, Path]],
    input_label: str,
    out_dir: str | Path,
    settings: Settings,
    *,
    limit: int | None,
    force: bool,
    max_chars_per_call: int,
    review_rounds: int,
) -> dict[str, Any]:
    out_dir = Path(out_dir).expanduser().resolve()
    docs_dir = out_dir / "docs"
    failures_dir = out_dir / "failures"
    partial_dir = out_dir / "partial"
    docs_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = pipeline_fingerprint(
        settings.model,
        max_chars_per_call=max_chars_per_call,
        max_tokens=settings.max_tokens,
        review_rounds=review_rounds,
    )
    version = str(fingerprint["pipeline_version"])
    client = DeepSeekClient(settings)

    processed = 0
    made = 0
    skipped = 0
    failed = 0
    archived: list[str] = []
    for doc_id, path in documents:
        if limit is not None and processed >= limit:
            break
        raw_bytes = path.read_bytes()
        input_sha = hashlib.sha256(raw_bytes).hexdigest()
        success_path = docs_dir / f"{doc_id}.json"
        failure_path = failures_dir / f"{doc_id}.json"
        partial_path = partial_dir / f"{doc_id}.json"
        if not force and cache_valid(success_path, input_sha, version):
            skipped += 1
            if partial_path.exists():
                partial_path.unlink()
            continue
        processed += 1
        try:
            raw_text = decode_markdown_bytes(raw_bytes)
            document = process_document(
                doc_id,
                path,
                raw_text,
                input_sha,
                client,
                settings,
                fingerprint,
                max_chars_per_call,
                review_rounds=review_rounds,
                checkpoint_path=partial_path,
            )
            atomic_write_json(success_path, document)
            if failure_path.exists():
                failure_path.unlink()
            made += 1
            print(f"[ok] {doc_id}  chunks={len(document['chunks'])}  issues={len(document['issues'])}")
        except Exception as exc:
            failed += 1
            failure = {
                "doc_id": doc_id,
                "source_path": str(path),
                "error": str(exc),
                "traceback": traceback.format_exc()[-4000:],
                "input_sha256": input_sha,
                "model": settings.model,
                "pipeline_version": version,
                "prompt_version": fingerprint["prompt_version"],
                "code_version": fingerprint["code_version"],
                "generation_settings": fingerprint.get("generation_settings", {}),
                "failed_at": utc_now(),
            }
            atomic_write_json(failure_path, failure)
            if success_path.exists():
                archived.append(_archive_file(out_dir, success_path, "replaced_success"))
            print(f"[fail] {doc_id}: {exc}")

    archived.extend(archive_stale_outputs(out_dir, {item_doc_id for item_doc_id, _ in documents}))
    manifest = write_reports(
        out_dir,
        input_label,
        settings,
        fingerprint,
        planned_documents=len(documents),
        archived=archived,
    )
    return {
        "processed": processed,
        "made": made,
        "skipped": skipped,
        "failed": failed,
        "archived": archived,
        "manifest": manifest,
    }


def ingest(
    input_path: str | Path,
    out_dir: str | Path,
    settings: Settings,
    *,
    limit: int | None = None,
    force: bool = False,
    max_chars_per_call: int = 30000,
    doc_id: str | None = None,
    review_rounds: int = 1,
) -> dict[str, Any]:
    if max_chars_per_call < 2000:
        raise ValueError("--max-chars-per-call 至少为 2000")
    if review_rounds < 0:
        raise ValueError("--review-rounds 不能小于 0")
    input_path = Path(input_path).expanduser().resolve()
    documents = resolve_documents(input_path, doc_id)
    return _ingest_document_plans(
        documents,
        str(input_path),
        out_dir,
        settings,
        limit=limit,
        force=force,
        max_chars_per_call=max_chars_per_call,
        review_rounds=review_rounds,
    )


def ingest_many(
    input_paths: list[str | Path],
    out_dir: str | Path,
    settings: Settings,
    *,
    limit: int | None = None,
    force: bool = False,
    max_chars_per_call: int = 30000,
    review_rounds: int = 1,
) -> dict[str, Any]:
    """Ingest several canonical inputs as one plan (one shared stale check)."""
    if max_chars_per_call < 2000:
        raise ValueError("--max-chars-per-call 至少为 2000")
    if review_rounds < 0:
        raise ValueError("--review-rounds 不能小于 0")
    documents: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    labels: list[str] = []
    for raw_path in input_paths:
        path = Path(raw_path).expanduser().resolve()
        labels.append(str(path))
        for doc_key, document_path in resolve_documents(path):
            folded = doc_key.casefold()
            if folded in seen:
                raise ValueError(
                    f"doc_id 冲突：{doc_key!r} 同时来自 {seen[folded]} 和 {document_path}；"
                    "同一批次不能用两个不同来源抢同一个 doc_id。"
                )
            seen[folded] = document_path
            documents.append((doc_key, document_path))
    if not documents:
        raise FileNotFoundError("没有解析出任何可入库的 canonical Markdown。")
    return _ingest_document_plans(
        documents,
        "; ".join(labels),
        out_dir,
        settings,
        limit=limit,
        force=force,
        max_chars_per_call=max_chars_per_call,
        review_rounds=review_rounds,
    )
