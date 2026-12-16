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
from .llm import DeepSeekClient, parse_json_object
from .markdown_parser import Block, ParsedDocument, Section, parse_markdown
from .prompts import prompt_version, render_prompt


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
    allowed_streams = set(profile["streams"]) | {"background", "other"}
    if {"experimental", "computational"} <= set(profile["streams"]):
        allowed_streams.add("bridge")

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
    raise RuntimeError(f"{stage} 失败：{last_error}") from last_error


def process_document(
    doc_id: str,
    path: Path,
    raw_text: str,
    input_sha: str,
    client: DeepSeekClient,
    settings: Settings,
    pipeline_version: str,
    max_chars_per_call: int,
) -> dict[str, Any]:
    parsed = parse_markdown(raw_text, fallback_title=path.stem)
    if not parsed.sections:
        raise RuntimeError("Markdown 未解析出任何章节或内容")
    title = parsed.title or path.stem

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
    for section in parsed.sections:
        if not section.blocks:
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
            blocks_text = "\n\n".join(
                f"[{block.block_id}] type={block.kind}\n{block.text}" for block in batch
            )
            section_prompt = render_prompt(
                "section_extract",
                TITLE=title,
                PAPER_TYPE=profile["paper_type"],
                STREAMS=json.dumps(profile["streams"], ensure_ascii=False),
                SECTION_PATH=" > ".join(section.path) if section.path else "(preamble)",
                SECTION_HEADING=section.heading or "(preamble)",
                BATCH_NOTE=batch_note,
                BLOCKS=blocks_text,
            )

            def validate_section(data: Any, batch: list[Block] = batch) -> Any:
                return validate_section_output(data, batch, profile, section)

            raw_chunks, section_issues = call_json(
                client,
                section_prompt,
                validate_section,
                max_tokens=settings.max_tokens,
                stage=f"section {section.section_id} batch {batch_number}/{len(batches)}",
            )
            for issue in section_issues:
                issues.append({**issue, "doc_id": doc_id, "section_id": section.section_id})

            for raw_chunk in raw_chunks:
                chunk_id = f"{doc_id}::ch{len(chunks) + 1:04d}"
                chunk = {
                    **raw_chunk,
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_id": section.section_id,
                    "section_heading": section.heading,
                    "section_path": list(section.path),
                    "order_index": len(chunks),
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
                chunks.append(chunk)
                section_chunk_ids.append(chunk_id)

        sections_out.append(
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "level": section.level,
                "path": list(section.path),
                "text": section.text,
                "chunk_ids": section_chunk_ids,
            }
        )

    if not chunks:
        raise RuntimeError("没有生成任何 chunk")

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "doc_id": doc_id,
            "title": title,
            "source_path": str(path),
            "input_sha256": input_sha,
            "model": settings.model,
            "base_url": settings.base_url,
            "pipeline_version": pipeline_version,
            "prompt_version": prompt_version(settings.model),
            "processed_at": utc_now(),
        },
        "profile": profile,
        "sections": sections_out,
        "chunks": chunks,
        "issues": issues,
    }


def discover_markdown(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".md":
            raise ValueError(f"输入文件不是 .md：{input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    files = sorted(
        path
        for path in input_path.rglob("*.md")
        if path.is_file() and not path.name.startswith("~$")
    )
    if not files:
        raise FileNotFoundError(f"目录下没有 .md 文件：{input_path}")
    return files


def make_doc_ids(files: list[Path], input_path: Path) -> list[tuple[str, Path]]:
    root = input_path if input_path.is_dir() else input_path.parent
    raw = []
    for path in files:
        try:
            relative = str(path.relative_to(root))
        except ValueError:
            relative = path.name
        stem = path.stem.strip() or "doc"
        base = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._") or "doc"
        raw.append((base, relative, path))
    counts = Counter(item[0] for item in raw)
    used: set[str] = set()
    result = []
    for base, relative, path in raw:
        doc_id = base
        if counts[base] > 1:
            doc_id = f"{base}-{hashlib.sha1(relative.encode('utf-8')).hexdigest()[:6]}"
        candidate = doc_id
        suffix = 2
        while candidate.casefold() in used:
            candidate = f"{doc_id}-{suffix}"
            suffix += 1
        used.add(candidate.casefold())
        result.append((candidate, path))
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


def write_reports(
    out_dir: Path,
    input_path: Path,
    settings: Settings,
    pipeline_version_value: str,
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
        "pipeline_version": pipeline_version_value,
        "prompt_version": prompt_version(settings.model),
        "documents": len(doc_files),
        "chunks": chunks_count,
        "facts": facts_count,
        "issues": len(issues),
        "issue_counts": dict(sorted(issue_counts.items())),
        "failed_documents": failed_documents,
    }
    atomic_write_text(
        out_dir / "issues.jsonl",
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in issues),
    )
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def ingest(
    input_path: str | Path,
    out_dir: str | Path,
    settings: Settings,
    *,
    limit: int | None = None,
    force: bool = False,
    max_chars_per_call: int = 30000,
) -> dict[str, Any]:
    if max_chars_per_call < 2000:
        raise ValueError("--max-chars-per-call 至少为 2000")
    input_path = Path(input_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    docs_dir = out_dir / "docs"
    failures_dir = out_dir / "failures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)

    files = discover_markdown(input_path)
    documents = make_doc_ids(files, input_path)
    version = prompt_version(settings.model)
    client = DeepSeekClient(settings)

    processed = 0
    made = 0
    skipped = 0
    failed = 0
    for doc_id, path in documents:
        if limit is not None and processed >= limit:
            break
        raw_bytes = path.read_bytes()
        input_sha = hashlib.sha256(raw_bytes).hexdigest()
        success_path = docs_dir / f"{doc_id}.json"
        failure_path = failures_dir / f"{doc_id}.json"
        if not force and cache_valid(success_path, input_sha, version):
            skipped += 1
            continue
        processed += 1
        try:
            raw_text = raw_bytes.decode("utf-8-sig")
            document = process_document(
                doc_id,
                path,
                raw_text,
                input_sha,
                client,
                settings,
                version,
                max_chars_per_call,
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
                "failed_at": utc_now(),
            }
            atomic_write_json(failure_path, failure)
            if success_path.exists():
                success_path.unlink()
            print(f"[fail] {doc_id}: {exc}")

    manifest = write_reports(out_dir, input_path, settings, version)
    return {
        "processed": processed,
        "made": made,
        "skipped": skipped,
        "failed": failed,
        "manifest": manifest,
    }
