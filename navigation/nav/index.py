"""SQLite + FTS5 index for the 导航 layer.

Stage-1 retrieval intentionally searches **指导性摘要 only** (after optional
explicit-label filter). Chapter-node briefs/blocks stay in doc JSON for the
follow-up tree router; they are not mixed into this index.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import LABEL_SCHEMA_VERSION
from .labels import _hard_status_for_record, _record_is_fresh, hard_filter_allowed, load_label_record, load_taxonomy
from .needs import definition_sha, load_need
from .store import compose_document, load_doc, load_overlay, load_tree_artifact, resolve_tree_dir
from .verification import document_verification

INDEX_SCHEMA_VERSION = "nav-index-6"

SCHEMA_SQL = """
CREATE TABLE docs (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    doi TEXT NOT NULL DEFAULT '',
    source_path TEXT,
    source_sha256 TEXT,
    model TEXT,
    guidance_json TEXT,
    guidance_text TEXT,
    keywords_text TEXT,
    labels_json TEXT,
    node_count INTEGER,
    block_count INTEGER,
    verification_state TEXT NOT NULL DEFAULT 'unverified',
    verification_reason TEXT NOT NULL DEFAULT ''
);
CREATE TABLE nodes (
    doc_id TEXT,
    node_id TEXT,
    parent_id TEXT,
    heading TEXT,
    level INTEGER,
    path_json TEXT,
    gist TEXT,
    keywords_text TEXT,
    block_ids_json TEXT,
    children_json TEXT,
    order_index INTEGER,
    PRIMARY KEY (doc_id, node_id)
);
CREATE TABLE blocks (
    doc_id TEXT,
    block_id TEXT,
    node_id TEXT,
    kind TEXT,
    text TEXT,
    order_index INTEGER,
    PRIMARY KEY (doc_id, block_id)
);
CREATE VIRTUAL TABLE docs_fts USING fts5(
    doc_id UNINDEXED,
    title,
    guidance,
    keywords,
    tokenize='unicode61 remove_diacritics 2'
);
CREATE INDEX idx_nodes_doc ON nodes(doc_id);
CREATE INDEX idx_blocks_doc ON blocks(doc_id);
-- Materialized, query-independent label states under the FIXED taxonomy
-- default criteria.  Rebuilt from out/labels/<doc_id>.json at index time
-- (and refreshed by label_build / human decisions).  Queries read this table
-- only; they never load full documents or re-validate hashes per doc.
CREATE TABLE doc_labels (
    doc_id TEXT NOT NULL,
    axis TEXT NOT NULL,
    value TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    definition_sha256 TEXT NOT NULL DEFAULT '',
    confidence TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (doc_id, axis, value)
);
CREATE INDEX idx_doc_labels_lookup ON doc_labels(axis, value, state);
CREATE INDEX idx_doc_labels_doc ON doc_labels(doc_id);
"""

_GUIDANCE_TEXT_LABELS = {
    "problem": "研究对象与问题",
    "approach": "研究思路与解决方法",
    "key_results": "关键结果与条件",
    "discussion": "讨论与作者解释",
    "outlook": "展望与未解决问题",
    "boundary": "边界与局限",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_labels(out_dir: Path, doc_id: str, doc: dict[str, Any] | None = None) -> dict[str, Any]:
    """读取可选 label 文件 out/labels/<doc_id>.json；当前不自动生成标签。"""
    labels: dict[str, Any] = {}
    if isinstance(doc, dict) and isinstance(doc.get("labels"), dict):
        labels.update(doc["labels"])
    path = out_dir / "labels" / f"{doc_id}.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"label 文件无法解析：{path}: {exc}") from exc
        if isinstance(raw, dict):
            labels.update(raw)
        elif isinstance(raw, list):
            labels["tags"] = [str(item) for item in raw]
        else:
            raise ValueError(f"label 文件必须是 JSON 对象或字符串数组：{path}")
    return labels


def _guidance_text(guidance: dict[str, Any]) -> str:
    parts = [f"{name}：{guidance.get(key, '')}" for key, name in _GUIDANCE_TEXT_LABELS.items()]
    return "\n".join(parts)


def _label_default_definition(taxonomy: dict[str, Any], axis: str, value: str) -> str | None:
    spec = (taxonomy.get("axes") or {}).get(axis) or {}
    definition = (spec.get("labels") or {}).get(value)
    return definition if isinstance(definition, str) else None


def _materialized_label_rows(
    record: dict[str, Any] | None,
    doc: dict[str, Any],
    taxonomy: dict[str, Any],
    doc_model: str,
) -> list[tuple[str, str, str, str, str, str, str]]:
    """Turn one label record into fixed-criteria doc_labels rows.

    The index is query-independent: only the taxonomy's default definition
    counts (definition_sha256 must be the default's hash).  Human overrides
    and accepted/high-confidence AI labels are respected exactly as in the
    old three-valued check, but this expensive validation happens once here.
    A missing/stale/uncertain label is materialized as ``uncertain`` so the
    query layer can still keep the document in the pool and flag it.
    """

    if not isinstance(record, dict) or record.get("schema_version") != LABEL_SCHEMA_VERSION:
        return []
    doc_id = str((doc.get("meta") or {}).get("doc_id") or record.get("doc_id") or "")
    if not doc_id:
        return []
    fresh = _record_is_fresh(record, doc, taxonomy, model_name=doc_model)
    guidance_verified = document_verification(doc, model_name=doc_model)["status"] == "verified"
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for item in record.get("labels") or []:
        if not isinstance(item, dict):
            continue
        axis = str(item.get("axis") or "")
        value = str(item.get("value") or "")
        default = _label_default_definition(taxonomy, axis, value)
        if default is None:
            continue
        expected_sha = definition_sha(default)
        if not fresh:
            state, reason = "uncertain", "stale_label_record"
        elif not guidance_verified:
            state, reason = "uncertain", "unverified_guidance"
        else:
            status = _hard_status_for_record(record, axis, value)
            if status in {"present", "absent"}:
                if item.get("definition_sha256") != expected_sha:
                    state, reason = "uncertain", "criterion_mismatch"
                else:
                    state, reason = status, "verified_high_confidence"
            elif item.get("status") in {"revised", "uncertain", "rejected"}:
                state, reason = "uncertain", f"review_{item.get('status')}"
            elif item.get("confidence") != "high":
                state, reason = "uncertain", "confidence_not_high"
            else:
                state, reason = "uncertain", "not_hard_filter_allowed_or_human_rejected"
        rows.append(
            (
                doc_id,
                axis,
                value,
                state,
                reason,
                str(item.get("definition_sha256") or ""),
                str(item.get("confidence") or ""),
            )
        )
    return rows


def _insert_doc_labels(conn: sqlite3.Connection, rows: list[tuple[str, str, str, str, str, str, str]]) -> int:
    for row in rows:
        conn.execute(
            "INSERT OR REPLACE INTO doc_labels(doc_id,axis,value,state,reason,definition_sha256,confidence)"
            " VALUES(?,?,?,?,?,?,?)",
            row,
        )
    return len(rows)


def build_index(out_dir: str | Path, tree_dir: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir).expanduser().resolve()
    docs_dir = out / "docs"
    paths = sorted(docs_dir.glob("*.json"))
    if not paths:
        raise RuntimeError(f"没有可索引的文档：{docs_dir}/*.json")

    db_path = out / "index.sqlite"
    tmp_path = out / "index.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()
    conn = sqlite3.connect(str(tmp_path))
    docs_count = nodes_count = blocks_count = label_rows_count = 0
    verified_docs_count = unverified_docs_count = 0
    taxonomy = load_taxonomy()
    from .tags import load_tag_record, materialize_tag_rows
    try:
        conn.executescript(SCHEMA_SQL)
        for path in paths:
            overlay = load_overlay(out, path.stem)
            meta = overlay.get("meta") or {}
            doc_id = str(meta.get("doc_id") or path.stem)
            effective_tree_dir = resolve_tree_dir(overlay, tree_dir)
            artifact = load_tree_artifact(effective_tree_dir, doc_id)
            doc = compose_document(overlay, artifact)
            verification = document_verification(doc, model_name=str(meta.get("model") or ""))
            if verification["status"] == "verified":
                verified_docs_count += 1
            else:
                unverified_docs_count += 1
            title = str(meta.get("title") or "")
            guidance = doc.get("guidance") or {}
            guidance_text = _guidance_text(guidance)
            keywords_text = " ".join(str(x) for x in guidance.get("keywords") or [])
            labels = _load_labels(out, doc_id, doc)
            # Simple positive tags: only hit/maybe rows exist in doc_labels.
            # A tag that is absent from the table is simply not a hit.
            label_rows = materialize_tag_rows(load_tag_record(out, doc_id), taxonomy)
            label_rows_count += _insert_doc_labels(conn, label_rows)
            tree = doc.get("tree") or {}
            nodes = tree.get("nodes") or []
            blocks = doc.get("blocks") or []
            conn.execute(
                "INSERT INTO docs(doc_id,title,doi,source_path,source_sha256,model,guidance_json,guidance_text,"
                "keywords_text,labels_json,node_count,block_count,verification_state,verification_reason)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc_id,
                    title,
                    str(meta.get("doi") or ""),
                    str(meta.get("source_path") or ""),
                    str(meta.get("source_sha256") or ""),
                    str(meta.get("model") or ""),
                    json.dumps(guidance, ensure_ascii=False),
                    guidance_text,
                    keywords_text,
                    json.dumps(labels, ensure_ascii=False),
                    len(nodes),
                    len(blocks),
                    verification["status"],
                    "; ".join(verification["problems"]),
                ),
            )
            conn.execute(
                "INSERT INTO docs_fts(doc_id,title,guidance,keywords) VALUES(?,?,?,?)",
                (doc_id, title, guidance_text, keywords_text),
            )
            for node in nodes:
                conn.execute(
                    "INSERT INTO nodes(doc_id,node_id,parent_id,heading,level,path_json,gist,keywords_text,"
                    "block_ids_json,children_json,order_index) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc_id,
                        str(node.get("node_id") or ""),
                        node.get("parent_id"),
                        str(node.get("heading") or ""),
                        int(node.get("level") or 0),
                        json.dumps(node.get("path") or [], ensure_ascii=False),
                        str(node.get("gist") or ""),
                        " ".join(str(x) for x in node.get("keywords") or []),
                        json.dumps(node.get("block_ids") or [], ensure_ascii=False),
                        json.dumps(node.get("children") or [], ensure_ascii=False),
                        int(node.get("order_index") or 0),
                    ),
                )
                nodes_count += 1
            for block in blocks:
                conn.execute(
                    "INSERT INTO blocks(doc_id,block_id,node_id,kind,text,order_index) VALUES(?,?,?,?,?,?)",
                    (
                        doc_id,
                        str(block.get("block_id") or ""),
                        str(block.get("node_id") or ""),
                        str(block.get("kind") or ""),
                        str(block.get("text") or ""),
                        int(block.get("order_index") or 0),
                    ),
                )
                blocks_count += 1
            docs_count += 1
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp_path, db_path)

    manifest = {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "built_at": _now(),
        "docs": docs_count,
        "verified_docs": verified_docs_count,
        "unverified_docs": unverified_docs_count,
        "nodes": nodes_count,
        "blocks": blocks_count,
        "doc_label_rows": label_rows_count,
        "index_path": str(db_path),
    }
    (out / "index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def parse_label_filters(values: list[str] | None) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for raw in values or []:
        if "=" not in raw:
            raise ValueError(f"--label 需要 key=value 形式：{raw!r}")
        key, value = raw.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or not value:
            raise ValueError(f"--label 的 key/value 不能为空：{raw!r}")
        result.append((key, value))
    return result


def _label_values(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(item) for item in raw]
    return [str(raw)]


def labels_match(labels: dict[str, Any], filters: list[tuple[str, str]]) -> bool:
    for key, wanted in filters:
        candidates = _label_values(labels.get(key))
        if not any(item.casefold() == wanted.casefold() for item in candidates):
            return False
    return True


def _fts_query(terms: list[str]) -> str:
    pieces: list[str] = []
    for term in terms:
        cleaned = " ".join(str(term).split()).strip()
        if cleaned:
            pieces.append('"' + cleaned.replace('"', '""') + '"')
    return " OR ".join(pieces)


def _row_to_result(row: sqlite3.Row, score: float | None) -> dict[str, Any]:
    guidance = json.loads(row["guidance_json"] or "{}")
    labels = json.loads(row["labels_json"] or "{}")
    return {
        "doc_id": row["doc_id"],
        "title": row["title"],
        "doi": (row["doi"] if "doi" in row.keys() else ""),
        "score": score,
        "guidance": guidance,
        "labels": labels,
        "keywords": guidance.get("keywords") or [],
        "source_path": row["source_path"],
        "node_count": row["node_count"],
        "block_count": row["block_count"],
    }


def search_guidance(
    out_dir: str | Path,
    terms: list[str],
    *,
    top: int = 5,
    label_filters: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Search the guidance-summary index with keywords/BM25 (and optional labels)."""
    if top < 1:
        raise ValueError("top 必须大于 0")
    filters = label_filters or []
    clean_terms: list[str] = []
    seen: set[str] = set()
    for term in terms:
        value = " ".join(str(term).split()).strip()
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            clean_terms.append(value)
    if not clean_terms:
        return []

    out = Path(out_dir).expanduser().resolve()
    database = out / "index.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"找不到索引：{database}；请先运行 `python -m nav index --out ...`。")

    query = _fts_query(clean_terms)
    conn = sqlite3.connect(str(database))
    conn.row_factory = sqlite3.Row
    try:
        try:
            rows = conn.execute(
                """
                SELECT d.doc_id, d.title, d.doi, d.guidance_json, d.labels_json, d.source_path,
                       d.node_count, d.block_count,
                       bm25(docs_fts, 0.0, 5.0, 1.0, 3.0) AS rank
                FROM docs_fts
                JOIN docs d ON d.doc_id = docs_fts.doc_id
                WHERE docs_fts MATCH ? AND d.verification_state = 'verified'
                ORDER BY rank
                """,
                (query,),
            ).fetchall()
            scored = [(row, -float(row["rank"])) for row in rows]
        except sqlite3.OperationalError:
            scored = []
        if not scored:
            # LIKE 兜底：处理 FTS 中文/词形切分漏召回
            lowered = [term.casefold() for term in clean_terms]
            rows = conn.execute(
                "SELECT doc_id,title,doi,guidance_json,guidance_text,keywords_text,labels_json,source_path,"
                "node_count,block_count FROM docs WHERE verification_state = 'verified'"
            ).fetchall()
            fallback: list[tuple[sqlite3.Row, float]] = []
            for row in rows:
                haystack = " ".join(
                    [str(row["title"] or ""), str(row["doi"] or ""), str(row["guidance_text"] or ""), str(row["keywords_text"] or "")]
                ).casefold()
                score = sum(haystack.count(term) for term in lowered)
                if score > 0:
                    fallback.append((row, float(score)))
            fallback.sort(key=lambda item: (-item[1], str(item[0]["doc_id"])))
            scored = fallback
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for row, score in scored:
        labels = json.loads(row["labels_json"] or "{}")
        if filters and not labels_match(labels, filters):
            continue
        results.append(_row_to_result(row, score))
        if len(results) >= top:
            break
    return results


def _three_valued_label_status(record: dict[str, Any] | None, doc: dict[str, Any], taxonomy: dict[str, Any], model_name: str, axis: str, value: str) -> tuple[str, str]:
    """Return (status, reason).  status is present/absent/uncertain."""

    if not isinstance(record, dict) or record.get("schema_version") != LABEL_SCHEMA_VERSION:
        return "uncertain", "not_labeled_or_old_schema"
    if not _record_is_fresh(record, doc, taxonomy, model_name=model_name):
        return "uncertain", "stale_label_record"
    if document_verification(doc, model_name=model_name)["status"] != "verified":
        return "uncertain", "unverified_guidance"
    status = _hard_status_for_record(record, axis, value)
    if status in {"present", "absent"}:
        return status, "verified_high_confidence"
    items = {f"{i.get('axis')}={i.get('value')}": i for i in record.get("labels") or []}
    item = items.get(f"{axis}={value}")
    if item is None:
        return "uncertain", "not_in_requirement"
    if item.get("status") in {"revised", "uncertain", "rejected"}:
        return "uncertain", f"review_{item.get('status')}"
    if item.get("confidence") != "high":
        return "uncertain", "confidence_not_high"
    return "uncertain", "not_hard_filter_allowed_or_human_rejected"


def search_guidance_three_valued(
    out_dir: str | Path,
    terms: list[str],
    *,
    top: int = 5,
    label_filters: list[tuple[str, str]] | None = None,
    need: dict[str, Any] | None = None,
    fallback_when_empty: bool = True,
) -> dict[str, Any]:
    """Guidance-summary BM25 search with three-valued, verified label filtering.

    * confirmed present -> candidate
    * confirmed absent -> excluded
    * unknown/uncertain/low confidence/not yet labelled -> kept and flagged
    * unverified/filter-disallowed labels are never used as hard evidence
    * if confirmed candidates are empty (or after confirmed results the pool is
      too narrow), the unfiltered ranked candidates are returned and the
      fallback is explicitly recorded; nothing is silently dropped.

    The older ``search_guidance`` (two-valued exact match) is left untouched
    for backward compatibility and for the legacy ``nav search --label`` path.
    """

    if top < 1:
        raise ValueError("top 必须大于 0")
    filters = list(label_filters or [])
    need_obj = load_need(mapping=need) if need is not None else None
    need_definitions = {
        (item["axis"], item["value"]): item["definition"]
        for item in (need_obj or {}).get("labels") or []
    }
    out = Path(out_dir).expanduser().resolve()
    database = out / "index.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"找不到索引：{database}；请先运行 `python -m nav index --out ...`。")
    taxonomy = load_taxonomy()
    conn = sqlite3.connect(str(database))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT doc_id, title, doi, guidance_json, guidance_text, keywords_text, labels_json, source_path, node_count, block_count, model, source_sha256 FROM docs").fetchall()
    finally:
        conn.close()
    if not rows:
        return {"results": [], "report": {"filters": [list(f) for f in filters], "note": "索引为空"}}
    # Simple deterministic ranking identical in spirit to search_guidance:
    # BM25 would need FTS; reuse search_guidance for real ranking by querying
    # unfiltered then applying the three-valued rules in the original order.
    clean_terms: list[str] = []
    seen: set[str] = set()
    for term in terms:
        value = " ".join(str(term).split()).strip()
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            clean_terms.append(value)
    if not clean_terms:
        return {"results": [], "report": {"filters": [list(f) for f in filters], "note": "没有检索词"}}
    all_ranked = search_guidance(out, clean_terms, top=10**9, label_filters=None)
    # Map ranked rows back to models/tree docs for freshness checks.
    docs_by_id = {str(r["doc_id"]): dict(r) for r in rows}
    records: dict[str, dict[str, Any] | None] = {}
    for doc_id in docs_by_id:
        try:
            records[doc_id] = load_label_record(out, doc_id)
        except Exception:
            records[doc_id] = None
    full_docs: dict[str, dict[str, Any] | None] = {}
    confirmed: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    state_counts = {"present": 0, "absent": 0, "uncertain": 0}
    per_filter_counts = [{"axis": a, "value": v, "present": 0, "absent": 0, "uncertain": 0} for a, v in filters]
    for axis, value in filters:
        if not hard_filter_allowed(taxonomy, axis, value):
            raise ValueError(f"{axis}={value} 不能作为硬筛条件（泛称/兜底或主焦点轴）；请改用明确 facet")
    for row in all_ranked:
        doc_id = str(row["doc_id"])
        record = records.get(doc_id)
        dbrow = docs_by_id.get(doc_id) or {}
        doc_model = str(row.get("model") or dbrow.get("model") or "")
        entry = dict(row)
        flags: list[dict[str, Any]] = []
        outcome = "uncertain"
        if filters:
            if doc_id not in full_docs:
                try:
                    full_docs[doc_id] = load_doc(out, doc_id)
                except Exception:
                    full_docs[doc_id] = None
            full_doc = full_docs.get(doc_id)
            states: list[str] = []
            for pos, (axis, value) in enumerate(filters):
                if full_doc is None:
                    status, reason = "uncertain", "document_unavailable"
                else:
                    status, reason = _three_valued_label_status(
                        record, full_doc, taxonomy, doc_model, axis, value
                    )
                    if status in {"present", "absent"}:
                        # An empty definition in a need means "use the taxonomy
                        # default" (see labels._validate_requested).  Resolve it
                        # the same way here so the definition hash actually
                        # matches the label record built from that need.
                        expected_definition = need_definitions.get((axis, value)) or taxonomy["axes"][axis]["labels"][value]
                        expected_sha = definition_sha(expected_definition)
                        declared = {
                            f"{i.get('axis')}={i.get('value')}": i
                            for i in (record or {}).get("labels") or []
                        }.get(f"{axis}={value}") or {}
                        if declared.get("definition_sha256") != expected_sha:
                            status, reason = "uncertain", "criterion_mismatch"
                per_filter_counts[pos][status] += 1
                states.append(status)
                if status == "uncertain":
                    flags.append({"axis": axis, "value": value, "reason": reason})
            if all(s == "present" for s in states):
                outcome = "present"
            elif any(s == "absent" for s in states):
                outcome = "absent"
            else:
                outcome = "uncertain"
        entry["label_state"] = outcome
        entry["label_flags"] = flags
        if filters and outcome == "present":
            confirmed.append(entry)
        elif filters and outcome == "absent":
            excluded.append(entry)
        else:
            unknown.append(entry)
    # Build result: confirmed first (ranked). If none and fallback enabled,
    # return ranked candidates with unknown flags instead of empty exclusion.
    fallback = False
    fallback_reason = ""
    if filters and not confirmed and fallback_when_empty and unknown:
        fallback = True
        fallback_reason = "no_confirmed_candidates"
        selected = unknown[:top]
    elif filters and confirmed:
        selected = confirmed[:top]
        # Uncertain/unlabelled papers stay in the pool after confirmed hits.
        # They are exposed in ``report`` unless the requested top is not filled.
        if len(confirmed) < top and unknown:
            pool = (confirmed + unknown)[:top]
            fallback = True
            fallback_reason = "too_narrow_pool_uncertain_retained"
            selected = pool
    else:
        selected = unknown[:top] if filters else all_ranked[:top]
    report = {
        "filters": [{"axis": a, "value": v} for a, v in filters],
        "counts": {
            "ranked_total": len(all_ranked),
            "present_confirmed": len(confirmed),
            "absent_excluded": len(excluded),
            "uncertain_or_unlabelled_kept": len(unknown),
            "returned": len(selected),
            "per_filter": per_filter_counts,
        },
        "fallback": fallback,
        "fallback_reason": fallback_reason,
        "need_id": (need_obj or {}).get("need_id") or "",
        "rule": "hard filter uses only explicit high-confidence verified labels; uncertain/unlabelled papers are kept and flagged",
    }
    return {"results": selected, "report": report}


def has_doc_label_index(out_dir: str | Path) -> bool:
    """Whether index.sqlite contains the materialized doc_labels table."""

    path = Path(out_dir).expanduser().resolve() / "index.sqlite"
    if not path.is_file():
        return False
    try:
        conn = sqlite3.connect(str(path))
        try:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='doc_labels' LIMIT 1"
            ).fetchone()
            return row is not None
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def refresh_label_index_for_doc(out_dir: str | Path, doc_id: str) -> bool:
    """Recompute one doc's rows in the materialized doc_labels table.

    Called after label_build / human decisions when an index already exists.
    Returns False when there is no ready index to update.  This keeps the
    precomputed query-time state consistent without forcing a full reindex for
    every single-document decision.
    """

    out = Path(out_dir).expanduser().resolve()
    db_path = out / "index.sqlite"
    if not db_path.is_file():
        return False
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            ready = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='doc_labels' LIMIT 1"
            ).fetchone()
            if ready is None:
                return False
            record = load_label_record(out, doc_id)
            rows: list[tuple[str, str, str, str, str, str, str]] = []
            if record is not None:
                doc = load_doc(out, doc_id)
                taxonomy = load_taxonomy()
                doc_model = str((doc.get("meta") or {}).get("model") or "")
                rows = _materialized_label_rows(record, doc, taxonomy, doc_model)
            conn.execute("DELETE FROM doc_labels WHERE doc_id=?", (doc_id,))
            _insert_doc_labels(conn, rows)
            conn.commit()
            return True
        finally:
            conn.close()
    except (OSError, sqlite3.Error, ValueError, RuntimeError, KeyError):
        return False


def search_guidance_label_index(
    out_dir: str | Path,
    terms: list[str],
    *,
    top: int = 5,
    label_filters: list[tuple[str, str]] | None = None,
    need: dict[str, Any] | None = None,
    fallback_when_empty: bool = True,
) -> dict[str, Any]:
    """Filter guidance hits by the materialized simple positive tags.

    A selected tag matches when the document has that tag as ``hit`` or
    ``maybe``.  Documents without the tag are simply not matches; there is no
    negative/absent label.  If a filter matches nothing, the result falls back
    to the unfiltered guidance ranking (``fallback_reason=no_tag_matches``).
    """

    if top < 1:
        raise ValueError("top 必须大于 0")
    filters = list(label_filters or [])
    out = Path(out_dir).expanduser().resolve()
    database = out / "index.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"找不到索引：{database}；请先运行 `python -m nav index --out ...`。")
    taxonomy = load_taxonomy()
    for axis, value in filters:
        if not hard_filter_allowed(taxonomy, axis, value):
            raise ValueError(f"{axis}={value} 不能作为硬筛条件（泛称/兜底或主焦点轴）；请改用明确 facet")

    all_ranked = search_guidance(out, terms, top=10**9, label_filters=None)
    if not filters:
        return {
            "results": all_ranked[:top],
            "report": {
                "filters": [],
                "counts": {
                    "ranked_total": len(all_ranked),
                    "matched": 0, "hit": 0, "maybe": 0, "not_matched": 0,
                    "returned": min(len(all_ranked), top),
                },
                "fallback": False,
                "fallback_reason": "",
                "label_index": "simple_tag_hits",
            },
        }

    conn = sqlite3.connect(str(database))
    conn.row_factory = sqlite3.Row
    try:
        ready = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='doc_labels' LIMIT 1"
        ).fetchone()
        if ready is None:
            raise RuntimeError("index.sqlite 没有 doc_labels 表；请运行 `python -m nav index` 重建固定 label 索引")
        state_maps: list[dict[str, str]] = []
        for axis, value in filters:
            rows = conn.execute(
                "SELECT doc_id, state FROM doc_labels WHERE axis=? AND value=?",
                (axis, value),
            ).fetchall()
            state_maps.append({str(row["doc_id"]): str(row["state"]) for row in rows})
    finally:
        conn.close()

    hit: list[dict[str, Any]] = []
    maybe: list[dict[str, Any]] = []
    missed = 0
    per_filter_counts = [{"axis": a, "value": v, "hit": 0, "maybe": 0, "missing": 0} for a, v in filters]
    for entry in all_ranked:
        doc_id = str(entry.get("doc_id") or "")
        states: list[str] = []
        flags: list[dict[str, Any]] = []
        for pos, (axis, value) in enumerate(filters):
            state = state_maps[pos].get(doc_id, "missing")
            if state not in {"hit", "maybe"}:
                state = "missing"
            per_filter_counts[pos][state] += 1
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
        if outcome == "hit":
            hit.append(entry)
        elif outcome == "maybe":
            maybe.append(entry)
        else:
            missed += 1

    matched = hit + maybe
    fallback = False
    fallback_reason = ""
    if not matched and fallback_when_empty and all_ranked:
        fallback = True
        fallback_reason = "no_tag_matches"
        selected = all_ranked[:top]
        for entry in selected:
            entry["label_state"] = "fallback"
    else:
        selected = matched[:top]
    report = {
        "filters": [{"axis": a, "value": v} for a, v in filters],
        "counts": {
            "ranked_total": len(all_ranked),
            "matched": len(matched), "hit": len(hit), "maybe": len(maybe),
            "not_matched": missed,
            "returned": len(selected),
            "per_filter": per_filter_counts,
        },
        "fallback": fallback,
        "fallback_reason": fallback_reason,
        "need_id": (need or {}).get("need_id") or "",
        "label_index": "simple_tag_hits",
        "rule": "positive tags only: selected tags must all be hit/maybe; missing is not a negative label",
    }
    return {"results": selected, "report": report}
