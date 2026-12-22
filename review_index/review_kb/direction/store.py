"""SQLite persistence for the direction-oriented review knowledge layer."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DB_SCHEMA_VERSION = "direction-db-1"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dir_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dir_reviews (
    review_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    abstract TEXT NOT NULL DEFAULT '',
    source_path TEXT NOT NULL DEFAULT '',
    source_sha256 TEXT NOT NULL DEFAULT '',
    frame_json TEXT NOT NULL DEFAULT '{}',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    audit_json TEXT NOT NULL DEFAULT '[]',
    issues_json TEXT NOT NULL DEFAULT '[]',
    built_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS dir_units (
    unit_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    section_path_json TEXT NOT NULL DEFAULT '[]',
    order_index INTEGER NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'accepted',
    statement TEXT NOT NULL,
    conditions TEXT NOT NULL DEFAULT '',
    time_text TEXT NOT NULL DEFAULT '',
    aspects_json TEXT NOT NULL DEFAULT '[]',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    review_rounds INTEGER NOT NULL DEFAULT 0,
    review_decision TEXT NOT NULL DEFAULT '',
    review_feedback TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_dir_units_review ON dir_units(review_id);
CREATE INDEX IF NOT EXISTS idx_dir_units_status ON dir_units(review_status);
"""


def now_utc() -> str:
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
    connection.execute(
        "INSERT INTO dir_meta(key, value) VALUES('db_schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (DB_SCHEMA_VERSION,),
    )
    connection.commit()


def set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO dir_meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    connection.commit()


def get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM dir_meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else None


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def save_review_layer(
    connection: sqlite3.Connection,
    frame: dict[str, Any],
    extraction: dict[str, Any],
    *,
    model: str,
    prompt_version: str,
) -> dict[str, int]:
    """Replace one review's frame and all units (accepted + uncertain)."""

    review_id = str(frame.get("review_id") or "")
    if not review_id:
        raise ValueError("frame 缺少 review_id")
    units = list(extraction.get("units") or [])
    uncertain = list(extraction.get("uncertain") or [])
    all_units = [*units, *uncertain]
    created = now_utc()
    with connection:
        connection.execute("DELETE FROM dir_units WHERE review_id = ?", (review_id,))
        connection.execute("DELETE FROM dir_reviews WHERE review_id = ?", (review_id,))
        connection.execute(
            """
            INSERT INTO dir_reviews
                (review_id, title, doi, abstract, source_path, source_sha256,
                 frame_json, model, prompt_version, audit_json, issues_json, built_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                str(frame.get("title") or ""),
                str(frame.get("doi") or ""),
                str(frame.get("abstract") or ""),
                str(frame.get("source_path") or ""),
                str(frame.get("source_sha256") or ""),
                _dumps(frame),
                model,
                prompt_version,
                _dumps(extraction.get("audit") or []),
                _dumps(extraction.get("issues") or []),
                created,
            ),
        )
        for order, unit in enumerate(all_units, start=1):
            connection.execute(
                """
                INSERT INTO dir_units
                    (unit_id, review_id, section_id, section_path_json, order_index, review_status,
                     statement, conditions, time_text, aspects_json, evidence_json,
                     review_rounds, review_decision, review_feedback, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{review_id}::u{order:04d}",
                    review_id,
                    str(unit.get("section_id") or ""),
                    _dumps(unit.get("section_path") or []),
                    order,
                    str(unit.get("review_status") or "accepted"),
                    str(unit.get("statement") or ""),
                    str(unit.get("conditions") or ""),
                    str(unit.get("time") or unit.get("time_text") or ""),
                    _dumps(unit.get("aspects") or []),
                    _dumps(unit.get("evidence") or []),
                    int(unit.get("review_rounds") or 0),
                    str(unit.get("review_decision") or ""),
                    str(unit.get("review_feedback") or ""),
                    created,
                ),
            )
    return {
        "accepted": len(units),
        "uncertain": len(uncertain),
        "total": len(all_units),
    }


def _unit_from_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["aspects"] = json.loads(data.pop("aspects_json") or "[]")
    data["evidence"] = json.loads(data.pop("evidence_json") or "[]")
    data["section_path"] = json.loads(data.pop("section_path_json", "[]") or "[]")
    data["time"] = data.get("time_text") or ""
    return data


def load_units(
    connection: sqlite3.Connection,
    *,
    statuses: Iterable[str] = ("accepted",),
    review_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    status_list = list(statuses)
    if not status_list:
        return []
    placeholders = ",".join("?" for _ in status_list)
    params: list[Any] = list(status_list)
    sql = (
        "SELECT u.*, r.title AS review_title, r.abstract AS review_abstract "
        "FROM dir_units u JOIN dir_reviews r ON r.review_id = u.review_id "
        f"WHERE u.review_status IN ({placeholders})"
    )
    if review_ids is not None:
        ids = [str(x) for x in review_ids]
        if not ids:
            return []
        sql += " AND u.review_id IN (" + ",".join("?" for _ in ids) + ")"
        params.extend(ids)
    sql += " ORDER BY u.review_id, u.order_index"
    rows = connection.execute(sql, params).fetchall()
    return [_unit_from_row(row) for row in rows]


def get_review(
    connection: sqlite3.Connection, review_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM dir_reviews WHERE review_id = ?", (review_id,)
    ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["frame"] = json.loads(data.pop("frame_json") or "{}")
    data["audit"] = json.loads(data.pop("audit_json") or "[]")
    data["issues"] = json.loads(data.pop("issues_json") or "[]")
    return data


def counts(connection: sqlite3.Connection) -> dict[str, int]:
    tables = ("dir_reviews", "dir_units")
    result = {
        table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in tables
    }
    result["accepted"] = int(
        connection.execute(
            "SELECT COUNT(*) FROM dir_units WHERE review_status='accepted'"
        ).fetchone()[0]
    )
    result["uncertain"] = int(
        connection.execute(
            "SELECT COUNT(*) FROM dir_units WHERE review_status='uncertain'"
        ).fetchone()[0]
    )
    return result


__all__ = [
    "DB_SCHEMA_VERSION",
    "connect",
    "init_db",
    "set_meta",
    "get_meta",
    "save_review_layer",
    "load_units",
    "get_review",
    "counts",
    "now_utc",
]
