"""从现有 database/ 的 SQLite 导入研究论文元数据快照。

这里不重做研究论文抽取，只读取 documents/source_blocks 生成：
- 研究论文的检索入口（标题 + 摘要预览）；
- 综述链接到库内研究论文时使用的候选元数据。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import store


ABSTRACT_MAX_CHARS = 4000
ABSTRACT_MARKERS = ("abstract", "摘要", "summary")
EXCLUDED_ARTICLE_TYPES = {"review", "perspective"}


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row["name"])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
    }


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _extract_abstract(connection: sqlite3.Connection, doc_id: str) -> str:
    if "source_blocks" not in _table_names(connection):
        return ""
    columns = _columns(connection, "source_blocks")
    if not {"doc_id", "text"}.issubset(columns):
        return ""
    if "section_path_json" in columns:
        rows = connection.execute(
            "SELECT section_path_json, text FROM source_blocks "
            "WHERE doc_id = ? ORDER BY rowid",
            (doc_id,),
        ).fetchall()
    else:
        rows = [
            {"section_path_json": "[]", "text": row["text"]}
            for row in connection.execute(
                "SELECT text FROM source_blocks WHERE doc_id = ? ORDER BY rowid",
                (doc_id,),
            ).fetchall()
        ]

    preferred: list[str] = []
    fallback: list[str] = []
    for row in rows:
        text = str(row["text"] or "").strip()
        if not text:
            continue
        if len(fallback) < 2:
            fallback.append(text)
        try:
            path = " ".join(json.loads(row["section_path_json"] or "[]"))
        except (TypeError, ValueError):
            path = ""
        lowered = path.casefold()
        if any(marker in lowered for marker in ABSTRACT_MARKERS):
            preferred.append(text)

    combined = "\n\n".join(preferred or fallback)
    return combined[:ABSTRACT_MAX_CHARS]


def read_research_documents(library_db: str | Path) -> list[dict[str, Any]]:
    path = Path(library_db).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到研究论文数据库：{path}")
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    try:
        tables = _table_names(connection)
        if "documents" not in tables:
            raise ValueError(
                f"{path} 里没有 documents 表；请传入 database/co2rr_db 生成的 SQLite。"
            )
        doc_columns = _columns(connection, "documents")
        required = {"doc_id", "title"}
        if not required.issubset(doc_columns):
            raise ValueError(f"{path} 的 documents 表缺少字段：{sorted(required - doc_columns)}")

        optional = [
            name
            for name in ("doi", "year", "article_type", "streams_json")
            if name in doc_columns
        ]
        select_columns = ", ".join(["doc_id", "title", *optional])
        rows = connection.execute(
            f"SELECT {select_columns} FROM documents ORDER BY rowid"
        ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            doc = dict(row)
            article_type = str(doc.get("article_type") or "").strip().casefold()
            if article_type in EXCLUDED_ARTICLE_TYPES:
                continue
            streams: list[str] = []
            raw_streams = doc.get("streams_json")
            if raw_streams:
                try:
                    parsed = json.loads(raw_streams)
                    if isinstance(parsed, list):
                        streams = [str(item) for item in parsed]
                except (TypeError, ValueError):
                    streams = []
            if "review" in {item.casefold() for item in streams}:
                continue
            doc_id = str(doc.get("doc_id") or "").strip()
            title = str(doc.get("title") or doc_id).strip()
            if not doc_id:
                continue
            results.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "doi": str(doc.get("doi") or ""),
                    "year": doc.get("year"),
                    "article_type": article_type,
                    "streams_json": json.dumps(streams, ensure_ascii=False),
                    "abstract": _extract_abstract(connection, doc_id),
                    "source": str(path),
                }
            )
        return results
    finally:
        connection.close()


def import_research_library(
    connection: sqlite3.Connection, library_db: str | Path
) -> int:
    documents = read_research_documents(library_db)
    store.replace_research_documents(connection, documents)
    return len(documents)


__all__ = ["read_research_documents", "import_research_library"]
