"""SQLite 存储：可查询的标量列 + 完整 JSON payload + 原文 block 索引。"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .constants import SCHEMA_VERSION
from .models import Document
from .tiers import assign_tiers, normalize_tier_filter


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    doi TEXT,
    year INTEGER,
    article_type TEXT,
    streams_json TEXT,
    main_focus TEXT,
    review_mainline TEXT,
    tags_json TEXT,
    main_catalyst_ids_json TEXT,
    main_products_json TEXT,
    main_claim_ids_json TEXT,
    source_path TEXT,
    source_sha256 TEXT,
    payload_json TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS samples (
    doc_id TEXT,
    sample_id TEXT,
    label TEXT,
    role TEXT,
    is_main INTEGER,
    payload_json TEXT,
    PRIMARY KEY (doc_id, sample_id)
);
CREATE TABLE IF NOT EXISTS condition_sets (
    doc_id TEXT,
    condition_id TEXT,
    scope TEXT,
    scope_ref TEXT,
    payload_json TEXT,
    PRIMARY KEY (doc_id, condition_id)
);
CREATE TABLE IF NOT EXISTS measurements (
    measurement_id TEXT PRIMARY KEY,
    doc_id TEXT,
    sample_id TEXT,
    condition_id TEXT,
    product TEXT,
    metric TEXT,
    value_num REAL,
    unit TEXT,
    record_role TEXT,
    origin TEXT,
    is_main INTEGER,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS computational_records (
    record_id TEXT PRIMARY KEY,
    doc_id TEXT,
    sample_id TEXT,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    doc_id TEXT,
    claim_type TEXT,
    origin TEXT,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS source_blocks (
    doc_id TEXT,
    block_id TEXT,
    kind TEXT,
    section_id TEXT,
    section_path_json TEXT,
    text TEXT,
    anchor TEXT,
    PRIMARY KEY (doc_id, block_id)
);
CREATE TABLE IF NOT EXISTS issues (
    issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT,
    code TEXT,
    severity TEXT,
    message TEXT,
    owner_type TEXT,
    owner_id TEXT,
    evidence TEXT
);
CREATE TABLE IF NOT EXISTS conflicts (
    doc_id TEXT,
    conflict_id TEXT,
    key TEXT,
    field TEXT,
    values_json TEXT,
    status TEXT,
    PRIMARY KEY (doc_id, conflict_id)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT,
    doc_id TEXT,
    pipeline_version TEXT,
    prompt_version TEXT,
    model TEXT,
    created_at TEXT,
    stats_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_measurements_doc ON measurements(doc_id);
CREATE INDEX IF NOT EXISTS idx_measurements_metric ON measurements(metric);
CREATE INDEX IF NOT EXISTS idx_measurements_value ON measurements(value_num);
CREATE INDEX IF NOT EXISTS idx_samples_doc ON samples(doc_id);
"""

FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS source_blocks_fts USING fts5(
    doc_id UNINDEXED,
    block_id UNINDEXED,
    section_path UNINDEXED,
    body,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA_SQL)
    try:
        connection.executescript(FTS_SQL)
    except sqlite3.OperationalError:
        # SQLite 构建未启用 FTS5 时仍然可以存储和查询结构化表。
        pass
    connection.commit()


def _has_fts(connection: sqlite3.Connection) -> bool:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='source_blocks_fts'"
    ).fetchone()
    return row is not None


def _delete_document(connection: sqlite3.Connection, doc_id: str) -> None:
    for table in (
        "documents",
        "samples",
        "condition_sets",
        "measurements",
        "computational_records",
        "claims",
        "source_blocks",
        "issues",
        "conflicts",
    ):
        connection.execute(f"DELETE FROM {table} WHERE doc_id = ?", (doc_id,))
    if _has_fts(connection):
        connection.execute("DELETE FROM source_blocks_fts WHERE doc_id = ?", (doc_id,))


def save_document(
    connection: sqlite3.Connection,
    doc: Document,
    blocks: Iterable[dict[str, Any]] | None = None,
    run_meta: dict[str, Any] | None = None,
) -> str:
    """写入/覆盖一篇文档；同 doc_id 的旧数据会被整体替换。"""
    init_db(connection)
    payload = doc.to_dict()
    with connection:
        _delete_document(connection, doc.doc_id)
        connection.execute(
            """
            INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                doc.doc_id,
                doc.title,
                doc.doi,
                doc.year,
                doc.article_type,
                json.dumps(doc.streams, ensure_ascii=False),
                doc.main_focus,
                doc.review_mainline,
                json.dumps(doc.tags, ensure_ascii=False),
                json.dumps(doc.main_catalyst_ids, ensure_ascii=False),
                json.dumps(doc.main_products, ensure_ascii=False),
                json.dumps(doc.main_claim_ids, ensure_ascii=False),
                doc.source_path,
                doc.source_sha256,
                json.dumps(payload, ensure_ascii=False),
                utc_now(),
            ),
        )
        for sample in doc.samples:
            connection.execute(
                "INSERT INTO samples VALUES (?,?,?,?,?,?)",
                (
                    doc.doc_id,
                    sample.sample_id,
                    sample.label,
                    sample.role,
                    1 if sample.is_main else 0,
                    json.dumps(asdict(sample), ensure_ascii=False),
                ),
            )
        for condition in doc.condition_sets:
            connection.execute(
                "INSERT INTO condition_sets VALUES (?,?,?,?,?)",
                (
                    doc.doc_id,
                    condition.condition_id,
                    condition.scope,
                    condition.scope_ref,
                    json.dumps(asdict(condition), ensure_ascii=False),
                ),
            )
        for measurement in doc.measurements:
            connection.execute(
                "INSERT INTO measurements VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    measurement.measurement_id,
                    doc.doc_id,
                    measurement.sample_id,
                    measurement.condition_id,
                    measurement.product,
                    measurement.metric,
                    measurement.value,
                    measurement.unit,
                    measurement.record_role,
                    measurement.origin,
                    1 if measurement.is_main else 0,
                    json.dumps(asdict(measurement), ensure_ascii=False),
                ),
            )
        for record in doc.computational_records:
            connection.execute(
                "INSERT INTO computational_records VALUES (?,?,?,?)",
                (
                    record.record_id,
                    doc.doc_id,
                    record.sample_id,
                    json.dumps(asdict(record), ensure_ascii=False),
                ),
            )
        for claim in doc.claims:
            connection.execute(
                "INSERT INTO claims VALUES (?,?,?,?,?)",
                (
                    claim.claim_id,
                    doc.doc_id,
                    claim.claim_type,
                    claim.origin,
                    json.dumps(asdict(claim), ensure_ascii=False),
                ),
            )
        for issue in doc.issues:
            connection.execute(
                "INSERT INTO issues (doc_id, code, severity, message, owner_type, owner_id, evidence) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    doc.doc_id,
                    issue.code,
                    issue.severity,
                    issue.message,
                    issue.owner_type,
                    issue.owner_id,
                    issue.evidence,
                ),
            )
        for conflict in doc.conflicts:
            connection.execute(
                "INSERT INTO conflicts VALUES (?,?,?,?,?,?)",
                (
                    doc.doc_id,
                    conflict.conflict_id,
                    conflict.key,
                    conflict.field,
                    json.dumps(conflict.values, ensure_ascii=False),
                    conflict.status,
                ),
            )
        if blocks is not None:
            for block in blocks:
                block_id = str(block.get("block_id") or "")
                if not block_id:
                    continue
                connection.execute(
                    "INSERT OR REPLACE INTO source_blocks VALUES (?,?,?,?,?,?,?)",
                    (
                        doc.doc_id,
                        block_id,
                        str(block.get("kind") or ""),
                        str(block.get("section_id") or ""),
                        json.dumps(block.get("section_path") or [], ensure_ascii=False),
                        str(block.get("text") or ""),
                        str(block.get("anchor") or ""),
                    ),
                )
                if _has_fts(connection):
                    connection.execute(
                        "INSERT INTO source_blocks_fts (doc_id, block_id, section_path, body) "
                        "VALUES (?,?,?,?)",
                        (
                            doc.doc_id,
                            block_id,
                            " > ".join(block.get("section_path") or []),
                            str(block.get("text") or ""),
                        ),
                    )
        meta = run_meta or {}
        run_id = str(meta.get("run_id") or f"{doc.doc_id}::{utc_now()}")
        connection.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
            (
                run_id,
                doc.doc_id,
                str(meta.get("pipeline_version") or doc.meta.get("pipeline_version") or ""),
                str(meta.get("prompt_version") or doc.meta.get("prompt_version") or ""),
                str(meta.get("model") or doc.meta.get("model") or ""),
                utc_now(),
                json.dumps(meta.get("stats") or {}, ensure_ascii=False),
            ),
        )
    return doc.doc_id


def load_document(connection: sqlite3.Connection, doc_id: str) -> Document | None:
    row = connection.execute(
        "SELECT payload_json FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    if row is None:
        return None
    return Document.from_dict(json.loads(row["payload_json"]))


def get_evidence_package(
    connection: sqlite3.Connection,
    doc_id: str,
    measurement_ids: Iterable[str] | None = None,
    computational_record_ids: Iterable[str] | None = None,
    tier: str | None = "core",
) -> dict[str, Any]:
    """把某篇文档的测量记录、样品、条件和原文 block 组织成证据包。

    默认只返回 core 层；supporting / detail 通过 tier 显式展开，tier="all"
    （或 None）返回全层。显式给出 measurement_ids / computational_record_ids
    时仍按原语义绕过默认层级过滤。
    """
    tier = normalize_tier_filter(tier)
    doc = load_document(connection, doc_id)
    if doc is None:
        return {}
    assign_tiers(doc)

    all_mode = measurement_ids is None and computational_record_ids is None
    explicit_selection = not all_mode
    if all_mode:
        selected_measurements = doc.measurements
        selected_computational = doc.computational_records
        if tier:
            selected_measurements = [
                item for item in selected_measurements if item.tier == tier
            ]
            selected_computational = [
                item for item in selected_computational if item.tier == tier
            ]
    else:
        wanted_measurements = set(measurement_ids or [])
        wanted_computational = set(computational_record_ids or [])
        selected_measurements = [
            item for item in doc.measurements
            if item.measurement_id in wanted_measurements
        ]
        selected_computational = [
            item for item in doc.computational_records
            if item.record_id in wanted_computational
        ]

    if tier == "core" and not explicit_selection:
        # 核心视图只做展示层去重，不删除库里的任何记录。
        condition_by_id = {item.condition_id: item for item in doc.condition_sets}

        def section_rank(measurement) -> int:
            text = " ".join(
                " ".join(evidence.section_path) for evidence in measurement.evidence
            ).casefold()
            if "result" in text or "结果" in text:
                return 0
            if "abstract" in text or "摘要" in text:
                return 1
            if "conclusion" in text or "结论" in text:
                return 2
            return 3

        def condition_score(measurement) -> int:
            condition = condition_by_id.get(measurement.condition_id)
            if condition is None:
                return 0
            values = asdict(condition)
            ignored = {
                "condition_id",
                "scope",
                "scope_ref",
                "provenance",
                "evidence",
                "missing",
                "notes",
            }
            return sum(
                1
                for key, value in values.items()
                if key not in ignored and value not in (None, "", [], {})
            )

        grouped: dict[tuple[Any, ...], list[Any]] = {}
        for measurement in selected_measurements:
            value = (
                round(float(measurement.value), 6)
                if isinstance(measurement.value, (int, float))
                else measurement.value
            )
            key = (
                measurement.sample_id,
                measurement.product,
                measurement.metric,
                value,
                measurement.unit,
            )
            grouped.setdefault(key, []).append(measurement)
        kept = []
        for group in grouped.values():
            group.sort(
                key=lambda item: (
                    section_rank(item),
                    -len(item.evidence),
                    -condition_score(item),
                    0 if item.record_role == "primary" else 1,
                )
            )
            kept.append(group[0])
        order = {id(item): index for index, item in enumerate(doc.measurements)}
        selected_measurements = sorted(kept, key=lambda item: order.get(id(item), 0))

    selected_measurement_ids = {item.measurement_id for item in selected_measurements}
    selected_computational_ids = {item.record_id for item in selected_computational}
    sample_ids = {item.sample_id for item in selected_measurements}
    sample_ids.update(
        item.sample_id for item in selected_computational if item.sample_id
    )
    condition_ids = {item.condition_id for item in selected_measurements}
    block_ids = {
        evidence.block_id
        for item in [*selected_measurements, *selected_computational]
        for evidence in item.evidence
        if evidence.block_id
    }

    samples = [
        asdict(sample) for sample in doc.samples if sample.sample_id in sample_ids
    ]
    conditions = [
        asdict(condition)
        for condition in doc.condition_sets
        if condition.condition_id in condition_ids
    ]
    if tier and not explicit_selection:
        selected_claims = [
            claim for claim in doc.claims if claim.tier == tier
        ]
    else:
        selected_claims = [
            claim
            for claim in doc.claims
            if claim.claim_id in doc.main_claim_ids
            or selected_measurement_ids.intersection(claim.support_measurement_ids)
            or selected_computational_ids.intersection(claim.support_computational_ids)
        ]
    claims = [asdict(claim) for claim in selected_claims]
    blocks = []
    if block_ids:
        placeholders = ",".join("?" for _ in block_ids)
        rows = connection.execute(
            f"SELECT * FROM source_blocks WHERE doc_id = ? AND block_id IN ({placeholders})",
            [doc_id, *sorted(block_ids)],
        ).fetchall()
        for row in rows:
            blocks.append(
                {
                    "doc_id": row["doc_id"],
                    "block_id": row["block_id"],
                    "kind": row["kind"],
                    "section_id": row["section_id"],
                    "section_path": json.loads(row["section_path_json"] or "[]"),
                    "text": row["text"],
                    "anchor": row["anchor"],
                }
            )

    return {
        "document": doc.to_dict(),
        "tier": tier or "all",
        "tier_filter_applied": bool(tier and not explicit_selection),
        "measurements": [asdict(item) for item in selected_measurements],
        "computational_records": [asdict(item) for item in selected_computational],
        "samples": samples,
        "condition_sets": conditions,
        "claims": claims,
        "source_blocks": blocks,
    }


def search_measurements(
    connection: sqlite3.Connection,
    *,
    doc_id: str | None = None,
    tier: str | None = "core",
    metric: str | None = None,
    product: str | None = None,
    origin: str | None = None,
    record_role: str | None = None,
    sample_id: str | None = None,
    condition_id: str | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    facet: tuple[str, str] | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    clauses = ["1=1"]
    params: list[Any] = []
    tier = normalize_tier_filter(tier)
    if tier is not None:
        clauses.append("json_extract(m.payload_json, '$.tier') = ?")
        params.append(tier)
    scalar_filters = {
        "doc_id": doc_id,
        "metric": metric,
        "product": product,
        "origin": origin,
        "record_role": record_role,
        "sample_id": sample_id,
        "condition_id": condition_id,
    }
    for field, value in scalar_filters.items():
        if value is not None:
            clauses.append(f"m.{field} = ?")
            params.append(value)
    if min_value is not None:
        clauses.append("m.value_num >= ?")
        params.append(min_value)
    if max_value is not None:
        clauses.append("m.value_num <= ?")
        params.append(max_value)
    limit_value = max(1, int(limit))
    sql = (
        "SELECT m.payload_json, s.payload_json AS sample_payload "
        "FROM measurements m "
        "LEFT JOIN samples s ON s.doc_id = m.doc_id AND s.sample_id = m.sample_id "
        "WHERE " + " AND ".join(clauses) + " ORDER BY m.value_num ASC"
    )
    if facet is None:
        sql += " LIMIT ?"
        params.append(limit_value)
    rows = connection.execute(sql, params).fetchall()
    results: list[dict[str, Any]] = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        if facet is not None:
            field, value = facet
            sample_payload = json.loads(row["sample_payload"]) if row["sample_payload"] else {}
            facets = sample_payload.get("facets") or {}
            values = facets.get(field) or []
            if value not in values:
                continue
        results.append(payload)
    return results[:limit_value]


def table_counts(connection: sqlite3.Connection) -> dict[str, int]:
    tables = (
        "documents",
        "samples",
        "condition_sets",
        "measurements",
        "computational_records",
        "claims",
        "source_blocks",
        "issues",
        "conflicts",
    )
    return {
        table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in tables
    }
