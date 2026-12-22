"""综述知识层的 SQLite 存储。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config
from .markdown import ParsedReview, extract_reference_entries


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    year INTEGER,
    article_type TEXT NOT NULL DEFAULT '',
    streams_json TEXT NOT NULL DEFAULT '[]',
    abstract TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS review_documents (
    review_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    year INTEGER,
    source_path TEXT NOT NULL DEFAULT '',
    source_sha256 TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS review_blocks (
    review_id TEXT NOT NULL,
    block_id TEXT NOT NULL,
    local_block_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    section_id TEXT NOT NULL DEFAULT '',
    section_path_json TEXT NOT NULL DEFAULT '[]',
    text TEXT NOT NULL DEFAULT '',
    anchor TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (review_id, block_id)
);
CREATE TABLE IF NOT EXISTS review_cards (
    card_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL,
    card_type TEXT NOT NULL DEFAULT 'topic',
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    key_points_json TEXT NOT NULL DEFAULT '[]',
    keywords_json TEXT NOT NULL DEFAULT '[]',
    block_ids_json TEXT NOT NULL DEFAULT '[]',
    section_id TEXT NOT NULL DEFAULT '',
    section_path_json TEXT NOT NULL DEFAULT '[]',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS review_paper_links (
    link_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL,
    primary_doc_id TEXT NOT NULL,
    primary_title TEXT NOT NULL DEFAULT '',
    primary_doi TEXT NOT NULL DEFAULT '',
    section_id TEXT NOT NULL DEFAULT '',
    block_id TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL DEFAULT '',
    rationale TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    UNIQUE (review_id, primary_doc_id, block_id)
);
CREATE TABLE IF NOT EXISTS review_issues (
    issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    code TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS review_references (
    review_id TEXT NOT NULL,
    ref_key TEXT NOT NULL,
    ref_number TEXT NOT NULL DEFAULT '',
    ref_text TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    block_id TEXT NOT NULL DEFAULT '',
    primary_doc_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (review_id, ref_key)
);
CREATE INDEX IF NOT EXISTS idx_research_documents_doi
    ON research_documents(doi);
CREATE INDEX IF NOT EXISTS idx_review_cards_review
    ON review_cards(review_id);
CREATE INDEX IF NOT EXISTS idx_review_links_primary
    ON review_paper_links(primary_doc_id);
CREATE INDEX IF NOT EXISTS idx_review_links_review
    ON review_paper_links(review_id);
CREATE INDEX IF NOT EXISTS idx_review_issues_review
    ON review_issues(review_id);
CREATE INDEX IF NOT EXISTS idx_review_references_doi
    ON review_references(doi);
"""


FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS research_documents_fts USING fts5(
    doc_id UNINDEXED,
    title,
    abstract,
    tokenize='unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS review_cards_fts USING fts5(
    card_id UNINDEXED,
    review_id UNINDEXED,
    title,
    summary,
    key_points,
    keywords,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path) -> sqlite3.Connection:
    target = str(path)
    if target != ":memory:":
        Path(target).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA_SQL)
    try:
        connection.executescript(FTS_SQL)
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            "当前 SQLite 未启用 FTS5，索引层无法构建。请使用带 FTS5 的 Python/SQLite。"
        ) from exc
    connection.execute(
        "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (config.SCHEMA_VERSION,),
    )
    connection.commit()


def set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    connection.commit()


def get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else None


def replace_research_documents(
    connection: sqlite3.Connection, documents: Iterable[dict[str, Any]]
) -> int:
    rows = list(documents)
    with connection:
        connection.execute("DELETE FROM research_documents_fts")
        connection.execute("DELETE FROM research_documents")
        for doc in rows:
            connection.execute(
                """
                INSERT INTO research_documents
                    (doc_id, title, doi, year, article_type, streams_json, abstract, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(doc.get("doc_id") or ""),
                    str(doc.get("title") or ""),
                    str(doc.get("doi") or ""),
                    doc.get("year"),
                    str(doc.get("article_type") or ""),
                    str(doc.get("streams_json") or "[]"),
                    str(doc.get("abstract") or ""),
                    str(doc.get("source") or ""),
                ),
            )
            connection.execute(
                "INSERT INTO research_documents_fts(doc_id, title, abstract) VALUES (?, ?, ?)",
                (
                    str(doc.get("doc_id") or ""),
                    str(doc.get("title") or ""),
                    str(doc.get("abstract") or ""),
                ),
            )
    return len(rows)


def _link_id(review_id: str, doc_id: str, block_id: str) -> str:
    digest = hashlib.sha1(
        f"{review_id}\0{doc_id}\0{block_id}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{review_id}::link::{digest}"


def save_review(
    connection: sqlite3.Connection,
    parsed: ParsedReview,
    *,
    cards: list[dict[str, Any]],
    links: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    model: str,
    prompt_version: str,
) -> None:
    """整篇替换：同一 review_id 重跑时不会留下旧卡片、旧链接或旧 FTS 行。"""

    review_id = parsed.review_id
    created_at = utc_now()
    with connection:
        connection.execute(
            "DELETE FROM review_cards_fts WHERE review_id = ?", (review_id,)
        )
        connection.execute("DELETE FROM review_cards WHERE review_id = ?", (review_id,))
        connection.execute("DELETE FROM review_blocks WHERE review_id = ?", (review_id,))
        connection.execute(
            "DELETE FROM review_paper_links WHERE review_id = ?", (review_id,)
        )
        connection.execute("DELETE FROM review_issues WHERE review_id = ?", (review_id,))
        connection.execute(
            "DELETE FROM review_references WHERE review_id = ?", (review_id,)
        )
        connection.execute(
            "DELETE FROM review_documents WHERE review_id = ?", (review_id,)
        )

        connection.execute(
            """
            INSERT INTO review_documents
                (review_id, title, doi, year, source_path, source_sha256,
                 model, prompt_version, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                parsed.title,
                parsed.doi,
                None,
                parsed.source_path,
                parsed.source_sha256,
                model,
                prompt_version,
                created_at,
            ),
        )
        for block in parsed.blocks:
            connection.execute(
                """
                INSERT INTO review_blocks
                    (review_id, block_id, local_block_id, kind, section_id,
                     section_path_json, text, anchor)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    block.block_id,
                    block.local_block_id,
                    block.kind,
                    block.section_id,
                    json.dumps(block.section_path, ensure_ascii=False),
                    block.text,
                    block.anchor,
                ),
            )

        for card in cards:
            key_points = card.get("key_points") or []
            keywords = card.get("keywords") or []
            block_ids = card.get("block_ids") or []
            connection.execute(
                """
                INSERT INTO review_cards
                    (card_id, review_id, card_type, title, summary,
                     key_points_json, keywords_json, block_ids_json,
                     section_id, section_path_json, model, prompt_version, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(card.get("card_id") or ""),
                    review_id,
                    str(card.get("card_type") or "topic"),
                    str(card.get("title") or ""),
                    str(card.get("summary") or ""),
                    json.dumps(key_points, ensure_ascii=False),
                    json.dumps(keywords, ensure_ascii=False),
                    json.dumps(block_ids, ensure_ascii=False),
                    str(card.get("section_id") or ""),
                    json.dumps(card.get("section_path") or [], ensure_ascii=False),
                    str(card.get("model") or model),
                    str(card.get("prompt_version") or prompt_version),
                    created_at,
                ),
            )
            key_points_text = " ".join(
                f"{item.get('text', '')} {item.get('quote', '')}"
                for item in key_points
                if isinstance(item, dict)
            )
            connection.execute(
                """
                INSERT INTO review_cards_fts
                    (card_id, review_id, title, summary, key_points, keywords)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(card.get("card_id") or ""),
                    review_id,
                    str(card.get("title") or ""),
                    str(card.get("summary") or ""),
                    key_points_text,
                    " ".join(str(item) for item in keywords),
                ),
            )

        for link in links:
            link_id = _link_id(
                review_id,
                str(link.get("primary_doc_id") or ""),
                str(link.get("block_id") or ""),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO review_paper_links
                    (link_id, review_id, primary_doc_id, primary_title, primary_doi,
                     section_id, block_id, quote, rationale, model, prompt_version, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    link_id,
                    review_id,
                    str(link.get("primary_doc_id") or ""),
                    str(link.get("primary_title") or ""),
                    str(link.get("primary_doi") or ""),
                    str(link.get("section_id") or ""),
                    str(link.get("block_id") or ""),
                    str(link.get("quote") or ""),
                    str(link.get("rationale") or ""),
                    str(link.get("model") or model),
                    str(link.get("prompt_version") or prompt_version),
                    created_at,
                ),
            )

        for issue in issues:
            connection.execute(
                """
                INSERT INTO review_issues
                    (review_id, stage, code, message, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    str(issue.get("stage") or ""),
                    str(issue.get("code") or ""),
                    str(issue.get("message") or ""),
                    json.dumps(issue.get("detail") or {}, ensure_ascii=False),
                    created_at,
                ),
            )

        for reference in extract_reference_entries(parsed):
            doi = str(reference.get("doi") or "")
            primary_doc_id = ""
            if doi:
                row = connection.execute(
                    "SELECT doc_id FROM research_documents WHERE LOWER(doi) = LOWER(?)",
                    (doi,),
                ).fetchone()
                if row:
                    primary_doc_id = str(row["doc_id"])
            connection.execute(
                """
                INSERT OR REPLACE INTO review_references
                    (review_id, ref_key, ref_number, ref_text, doi, block_id, primary_doc_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    str(reference.get("ref_key") or ""),
                    str(reference.get("ref_number") or ""),
                    str(reference.get("text") or ""),
                    doi,
                    str(reference.get("block_id") or ""),
                    primary_doc_id,
                ),
            )


def get_review_source_hash(
    connection: sqlite3.Connection, review_id: str
) -> str | None:
    row = connection.execute(
        "SELECT source_sha256 FROM review_documents WHERE review_id = ?",
        (review_id,),
    ).fetchone()
    return str(row["source_sha256"]) if row else None


def get_review_build_state(
    connection: sqlite3.Connection, review_id: str
) -> dict[str, str] | None:
    """返回上次构建该综述时记录的版本信息；没有时返回 None。"""

    row = connection.execute(
        "SELECT source_sha256, model, prompt_version FROM review_documents "
        "WHERE review_id = ?",
        (review_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "source_sha256": str(row["source_sha256"] or ""),
        "model": str(row["model"] or ""),
        "prompt_version": str(row["prompt_version"] or ""),
    }


def counts(connection: sqlite3.Connection) -> dict[str, int]:
    tables = (
        "research_documents",
        "review_documents",
        "review_blocks",
        "review_cards",
        "review_paper_links",
        "review_issues",
        "review_references",
    )
    return {
        table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in tables
    }


__all__ = [
    "connect",
    "init_db",
    "set_meta",
    "get_meta",
    "replace_research_documents",
    "save_review",
    "get_review_source_hash",
    "get_review_build_state",
    "counts",
    "utc_now",
]
