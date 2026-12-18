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

from .config import SCHEMA_VERSION

INDEX_SCHEMA_VERSION = "nav-index-1"

SCHEMA_SQL = """
CREATE TABLE docs (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    source_path TEXT,
    source_sha256 TEXT,
    model TEXT,
    guidance_json TEXT,
    guidance_text TEXT,
    keywords_text TEXT,
    labels_json TEXT,
    node_count INTEGER,
    block_count INTEGER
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
"""

_GUIDANCE_TEXT_LABELS = {
    "problem": "研究对象与问题",
    "approach": "研究思路与解决方法",
    "key_results": "关键结果与条件",
    "discussion": "讨论与作者解释",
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


def build_index(out_dir: str | Path) -> dict[str, Any]:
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
    docs_count = nodes_count = blocks_count = 0
    try:
        conn.executescript(SCHEMA_SQL)
        for path in paths:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("schema_version") != SCHEMA_VERSION:
                raise RuntimeError(
                    f"文档 schema_version 不匹配：{path}；当前 {SCHEMA_VERSION}。请用导航 build 重建。"
                )
            meta = doc.get("meta") or {}
            doc_id = str(meta.get("doc_id") or path.stem)
            title = str(meta.get("title") or "")
            guidance = doc.get("guidance") or {}
            guidance_text = _guidance_text(guidance)
            keywords_text = " ".join(str(x) for x in guidance.get("keywords") or [])
            labels = _load_labels(out, doc_id, doc)
            tree = doc.get("tree") or {}
            nodes = tree.get("nodes") or []
            blocks = doc.get("blocks") or []
            conn.execute(
                "INSERT INTO docs(doc_id,title,source_path,source_sha256,model,guidance_json,guidance_text,"
                "keywords_text,labels_json,node_count,block_count) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc_id,
                    title,
                    str(meta.get("source_path") or ""),
                    str(meta.get("source_sha256") or ""),
                    str(meta.get("model") or ""),
                    json.dumps(guidance, ensure_ascii=False),
                    guidance_text,
                    keywords_text,
                    json.dumps(labels, ensure_ascii=False),
                    len(nodes),
                    len(blocks),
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
        "nodes": nodes_count,
        "blocks": blocks_count,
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
                SELECT d.doc_id, d.title, d.guidance_json, d.labels_json, d.source_path,
                       d.node_count, d.block_count,
                       bm25(docs_fts, 0.0, 5.0, 1.0, 3.0) AS rank
                FROM docs_fts
                JOIN docs d ON d.doc_id = docs_fts.doc_id
                WHERE docs_fts MATCH ?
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
                "SELECT doc_id,title,guidance_json,guidance_text,keywords_text,labels_json,source_path,"
                "node_count,block_count FROM docs"
            ).fetchall()
            fallback: list[tuple[sqlite3.Row, float]] = []
            for row in rows:
                haystack = " ".join(
                    [str(row["title"] or ""), str(row["guidance_text"] or ""), str(row["keywords_text"] or "")]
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
