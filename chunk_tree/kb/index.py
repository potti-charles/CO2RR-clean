from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SCHEMA_VERSION

SCHEMA_SQL = """
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    source_path TEXT,
    paper_type TEXT,
    streams_json TEXT,
    profile_json TEXT,
    meta_json TEXT
);
CREATE TABLE sections (
    doc_id TEXT,
    section_id TEXT,
    parent_id TEXT,
    heading TEXT,
    level INTEGER,
    path_json TEXT,
    text TEXT,
    block_ids_json TEXT,
    chunk_ids_json TEXT,
    children_json TEXT,
    order_index INTEGER,
    PRIMARY KEY (doc_id, section_id)
);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT,
    section_id TEXT,
    section_path_json TEXT,
    stream TEXT,
    aspect TEXT,
    title TEXT,
    text TEXT,
    labels_json TEXT,
    facts_json TEXT,
    block_ids_json TEXT,
    order_index INTEGER
);
CREATE TABLE facet_values (
    chunk_id TEXT,
    field TEXT,
    value TEXT,
    PRIMARY KEY (chunk_id, field, value)
);
CREATE TABLE facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT,
    chunk_id TEXT,
    stream TEXT,
    aspect TEXT,
    kind TEXT,
    name TEXT,
    value_num REAL,
    value_text TEXT,
    unit TEXT,
    subject TEXT,
    conditions TEXT,
    quote TEXT,
    extra_json TEXT
);
CREATE TABLE issues (
    issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT,
    section_id TEXT,
    chunk_id TEXT,
    stage TEXT,
    code TEXT,
    message TEXT,
    evidence TEXT
);
CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_chunks_section ON chunks(section_id);
CREATE INDEX idx_facets_lookup ON facet_values(field, value);
CREATE INDEX idx_facts_chunk ON facts(chunk_id);
CREATE INDEX idx_facts_name ON facts(name);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    body,
    labels,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _flatten_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(_flatten_values(item))
        return result
    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(_flatten_values(item))
        return result
    text = str(value).strip()
    return [text] if text else []


def _facet_pairs(chunk: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for field in ("about", "mentions"):
        for value in _flatten_values(chunk.get(field)):
            pairs.add((field, value))
    facets = chunk.get("facets")
    if isinstance(facets, dict):
        for field, values in facets.items():
            for value in _flatten_values(values):
                pairs.add((str(field), value))
    for field in ("stream", "aspect", "evidence_level"):
        value = chunk.get(field)
        if value:
            pairs.add((field, str(value)))
    for key in ("model", "method"):
        obj = chunk.get(key)
        if isinstance(obj, dict):
            for field, values in obj.items():
                for value in _flatten_values(values):
                    pairs.add((f"{key}.{field}", value))
    return pairs


def _labels_text(chunk: dict[str, Any]) -> str:
    seen: set[str] = set()
    pieces: list[str] = []
    for _, value in sorted(_facet_pairs(chunk)):
        if value not in seen:
            seen.add(value)
            pieces.append(value)
    return " ".join(pieces)


def _search_title(doc_title: str, chunk: dict[str, Any]) -> str:
    path = " > ".join(str(item) for item in (chunk.get("section_path") or []))
    parts = [doc_title, str(chunk.get("title") or ""), path]
    return " | ".join(part for part in parts if part)


def _labels_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "about": chunk.get("about") or [],
        "mentions": chunk.get("mentions") or [],
        "facets": chunk.get("facets") or {},
        "model": chunk.get("model"),
        "method": chunk.get("method"),
        "evidence_level": chunk.get("evidence_level"),
        "uncertain": bool(chunk.get("uncertain", False)),
    }


def _value_pair(value: Any) -> tuple[float | None, str]:
    if isinstance(value, bool):
        return None, str(value)
    if isinstance(value, (int, float)):
        return float(value), str(value)
    return None, _as_text(value)


def build_index(out_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(out_dir).expanduser().resolve()
    docs_dir = out_dir / "docs"
    failures_dir = out_dir / "failures"
    doc_paths = sorted(docs_dir.glob("*.json"))
    if not doc_paths:
        raise RuntimeError(f"没有可索引的文档：{docs_dir}/*.json")

    # Refuse to silently mix documents produced by different prompt/code
    # versions.  build_index has no way to tell which chunk boundaries are
    # authoritative after a parser/prompt change, so re-ingest is required.
    identities: dict[tuple[str, str, str, str], list[str]] = {}
    source_meta: dict[str, Any] = {}
    for doc_path in doc_paths:
        document = json.loads(doc_path.read_text(encoding="utf-8"))
        meta = document.get("meta") or {}
        if document.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(
                f"文档 schema_version 不匹配：{doc_path} "
                f"(文档={document.get('schema_version')!r}, 当前={SCHEMA_VERSION!r})；请重新 ingest。"
            )
        tree = document.get("tree") or {}
        if not isinstance(tree.get("nodes"), list) or not tree.get("nodes") or not document.get("blocks"):
            raise RuntimeError(
                f"文档缺少共享章节树/全局块清单：{doc_path}；请重新 ingest。"
            )
        identity = (
            str(meta.get("pipeline_version") or ""),
            str(meta.get("prompt_version") or ""),
            str(meta.get("code_version") or ""),
            str(meta.get("model") or ""),
        )
        if not all(identity):
            raise RuntimeError(
                f"文档缺少 pipeline/prompt/code/model 版本信息：{doc_path}；"
                "这是旧版产物，请重新 ingest 后再建索引。"
            )
        identities.setdefault(identity, []).append(doc_path.name)
        source_meta = meta
    if len(identities) > 1:
        detail = "; ".join(
            f"{key[0]}... -> {len(names)} docs" for key, names in identities.items()
        )
        raise RuntimeError(
            "out/docs 中混有不同版本的文档，拒绝建索引："
            + detail
            + "。请重新 ingest 全部文档，或先归档旧版本产物。"
        )

    db_path = out_dir / "index.sqlite"
    temp_db = out_dir / "index.sqlite.tmp"
    chunks_temp = out_dir / "chunks.jsonl.tmp"
    if temp_db.exists():
        temp_db.unlink()
    if chunks_temp.exists():
        chunks_temp.unlink()

    connection = sqlite3.connect(temp_db)
    stats = {
        "documents": 0,
        "sections": 0,
        "chunks": 0,
        "facts": 0,
        "issues": 0,
        "facets": 0,
    }
    try:
        connection.executescript(SCHEMA_SQL)
        chunks_file = chunks_temp.open("w", encoding="utf-8")
        try:
            for doc_path in doc_paths:
                document = json.loads(doc_path.read_text(encoding="utf-8"))
                meta = document.get("meta") or {}
                profile = document.get("profile") or {}
                doc_id = str(meta.get("doc_id") or doc_path.stem)
                doc_title = str(meta.get("title") or doc_id)
                connection.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        doc_title,
                        str(meta.get("source_path") or ""),
                        str(profile.get("paper_type") or ""),
                        json.dumps(profile.get("streams") or [], ensure_ascii=False),
                        json.dumps(profile, ensure_ascii=False),
                        json.dumps(meta, ensure_ascii=False),
                    ),
                )
                stats["documents"] += 1

                for section_index, section in enumerate(document.get("sections") or []):
                    connection.execute(
                        "INSERT INTO sections ("
                        "doc_id, section_id, parent_id, heading, level, path_json, text, "
                        "block_ids_json, chunk_ids_json, children_json, order_index"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            doc_id,
                            str(section.get("section_id") or ""),
                            section.get("parent_id"),
                            str(section.get("heading") or ""),
                            int(section.get("level") or 0),
                            json.dumps(section.get("path") or [], ensure_ascii=False),
                            str(section.get("text") or ""),
                            json.dumps(section.get("block_ids") or [], ensure_ascii=False),
                            json.dumps(section.get("chunk_ids") or [], ensure_ascii=False),
                            json.dumps(section.get("children") or [], ensure_ascii=False),
                            section_index,
                        ),
                    )
                    stats["sections"] += 1

                for chunk in document.get("chunks") or []:
                    chunk_id = str(chunk.get("chunk_id") or "")
                    labels_json = json.dumps(_labels_payload(chunk), ensure_ascii=False)
                    facts_json = json.dumps(chunk.get("facts") or [], ensure_ascii=False)
                    block_ids_json = json.dumps(chunk.get("block_ids") or [], ensure_ascii=False)
                    section_path_json = json.dumps(
                        chunk.get("section_path") or [], ensure_ascii=False
                    )
                    connection.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            chunk_id,
                            doc_id,
                            str(chunk.get("section_id") or ""),
                            section_path_json,
                            str(chunk.get("stream") or ""),
                            str(chunk.get("aspect") or ""),
                            str(chunk.get("title") or ""),
                            str(chunk.get("text") or ""),
                            labels_json,
                            facts_json,
                            block_ids_json,
                            int(chunk.get("order_index") or 0),
                        ),
                    )
                    for field, value in _facet_pairs(chunk):
                        cursor = connection.execute(
                            "INSERT OR IGNORE INTO facet_values VALUES (?, ?, ?)",
                            (chunk_id, field, value),
                        )
                        stats["facets"] += cursor.rowcount
                    connection.execute(
                        "INSERT INTO chunks_fts(chunk_id, title, body, labels) VALUES (?, ?, ?, ?)",
                        (
                            chunk_id,
                            _search_title(doc_title, chunk),
                            str(chunk.get("text") or ""),
                            _labels_text(chunk),
                        ),
                    )
                    for fact in chunk.get("facts") or []:
                        if not isinstance(fact, dict):
                            continue
                        value_num, value_text = _value_pair(fact.get("value"))
                        known = {
                            "kind",
                            "name",
                            "value",
                            "unit",
                            "subject",
                            "conditions",
                            "quote",
                        }
                        extra = {
                            key: value for key, value in fact.items() if key not in known
                        }
                        connection.execute(
                            "INSERT INTO facts ("
                            "doc_id, chunk_id, stream, aspect, kind, name, value_num, value_text, "
                            "unit, subject, conditions, quote, extra_json"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                doc_id,
                                chunk_id,
                                str(chunk.get("stream") or ""),
                                str(chunk.get("aspect") or ""),
                                _as_text(fact.get("kind")),
                                _as_text(fact.get("name")),
                                value_num,
                                value_text,
                                _as_text(fact.get("unit")),
                                _as_text(fact.get("subject")),
                                _as_text(fact.get("conditions")),
                                _as_text(fact.get("quote")),
                                json.dumps(extra, ensure_ascii=False),
                            ),
                        )
                        stats["facts"] += 1
                    stats["chunks"] += 1
                    record = {
                        **chunk,
                        "doc_title": doc_title,
                        "paper_type": profile.get("paper_type"),
                        "doc_streams": profile.get("streams") or [],
                    }
                    chunks_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                for issue in document.get("issues") or []:
                    connection.execute(
                        "INSERT INTO issues ("
                        "doc_id, section_id, chunk_id, stage, code, message, evidence"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            doc_id,
                            issue.get("section_id"),
                            issue.get("chunk_id"),
                            _as_text(issue.get("stage")),
                            _as_text(issue.get("code")),
                            _as_text(issue.get("message")),
                            _as_text(issue.get("evidence")),
                        ),
                    )
                    stats["issues"] += 1
        finally:
            chunks_file.close()

        for failure_path in sorted(failures_dir.glob("*.json")):
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
            connection.execute(
                "INSERT INTO issues ("
                "doc_id, section_id, chunk_id, stage, code, message, evidence"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    str(failure.get("doc_id") or failure_path.stem),
                    None,
                    None,
                    "ingest",
                    "DOC_FAILED",
                    str(failure.get("error") or ""),
                    str(failure.get("source_path") or ""),
                ),
            )
            stats["issues"] += 1

        connection.commit()
    except Exception:
        connection.close()
        if temp_db.exists():
            temp_db.unlink()
        if chunks_temp.exists():
            chunks_temp.unlink()
        raise
    else:
        connection.close()

    os.replace(temp_db, db_path)
    os.replace(chunks_temp, out_dir / "chunks.jsonl")
    index_manifest = {
        **stats,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "database": str(db_path),
        "fts5": True,
        "fts_weights": {"title": 4.0, "body": 1.0, "labels": 3.0},
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": source_meta.get("pipeline_version"),
        "prompt_version": source_meta.get("prompt_version"),
        "code_version": source_meta.get("code_version"),
        "model": source_meta.get("model"),
        "generation_settings": source_meta.get("generation_settings") or {},
        "source_document_count": len(doc_paths),
    }
    manifest_text = json.dumps(index_manifest, ensure_ascii=False, indent=2)
    manifest_tmp = out_dir / "index_manifest.json.tmp"
    manifest_tmp.write_text(manifest_text, encoding="utf-8")
    os.replace(manifest_tmp, out_dir / "index_manifest.json")
    return index_manifest
