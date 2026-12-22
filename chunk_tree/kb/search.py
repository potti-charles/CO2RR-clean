from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any


def _fts_query(text: str) -> str:
    tokens = [token for token in re.split(r"\s+", text.strip()) if token]
    if not tokens:
        return ""
    return " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)


def _like_pattern(text: str) -> str:
    """Escape LIKE wildcards so a query such as 100% is searched literally."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _filter_sql(stream: str | None, facets: list[tuple[str, str]]) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if stream:
        clauses.append("c.stream = ?")
        params.append(stream)
    for field, value in facets:
        clauses.append(
            "EXISTS (SELECT 1 FROM facet_values f "
            "WHERE f.chunk_id = c.chunk_id AND f.field = ? AND f.value = ?)"
        )
        params.extend([field, value])
    if not clauses:
        return "", params
    return " AND " + " AND ".join(clauses), params


def search_index(
    out_dir: str | Path,
    query: str,
    *,
    top: int = 8,
    stream: str | None = None,
    facets: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    out_dir = Path(out_dir).expanduser().resolve()
    database = out_dir / "index.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"找不到索引：{database}，请先运行 index 子命令。")
    facets = facets or []
    if top < 1:
        raise ValueError("top 必须是大于 0 的整数")
    if not query.strip():
        return []
    filter_sql, filter_params = _filter_sql(stream, facets)
    connection = sqlite3.connect(str(database))
    connection.row_factory = sqlite3.Row
    select_columns = """
        c.chunk_id, c.doc_id, d.title AS doc_title, c.section_id,
        c.section_path_json, c.stream, c.aspect, c.title AS chunk_title,
        c.text, c.labels_json, c.facts_json, c.block_ids_json
    """
    try:
        fts_query = _fts_query(query)
        rows: list[sqlite3.Row] = []
        if fts_query:
            try:
                rows = connection.execute(
                    f"""
                    SELECT {select_columns},
                           bm25(chunks_fts, 0.0, 4.0, 1.0, 3.0) AS score
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                    JOIN documents d ON d.doc_id = c.doc_id
                    WHERE chunks_fts MATCH ? {filter_sql}
                    ORDER BY score
                    LIMIT ?
                    """,
                    [fts_query, *filter_params, top],
                ).fetchall()
            except sqlite3.OperationalError as exc:
                # Only an FTS5 query-syntax problem should fall back.  Broader
                # OperationalErrors (missing table, corrupt DB, ...) must not be
                # silently hidden as an empty FTS result.
                message = str(exc).lower()
                if "fts5: syntax error" not in message and "fts5: phrase" not in message:
                    raise
                rows = []

        if not rows:
            like = _like_pattern(query.strip())
            rows = connection.execute(
                f"""
                SELECT {select_columns}, NULL AS score
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE (c.text LIKE ? ESCAPE '\\' OR c.title LIKE ? ESCAPE '\\'
                       OR c.labels_json LIKE ? ESCAPE '\\' OR d.title LIKE ? ESCAPE '\\')
                {filter_sql}
                ORDER BY c.rowid
                LIMIT ?
                """,
                [like, like, like, like, *filter_params, top],
            ).fetchall()
    finally:
        connection.close()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["section_path"] = json.loads(item.pop("section_path_json") or "[]")
        item["labels"] = json.loads(item.pop("labels_json") or "{}")
        item["facts"] = json.loads(item.pop("facts_json") or "[]")
        item["block_ids"] = json.loads(item.pop("block_ids_json") or "[]")
        results.append(item)
    return results


def print_results(results: list[dict[str, Any]]) -> None:
    if not results:
        print("没有找到结果。")
        return
    for index, item in enumerate(results, start=1):
        section_path = " > ".join(str(part) for part in item.get("section_path") or [])
        score = item.get("score")
        score_text = "n/a" if score is None else f"{float(score):.4f}"
        print(
            f"\n[{index}] score={score_text} stream={item.get('stream')} "
            f"aspect={item.get('aspect')}"
        )
        print(f"    {item.get('doc_title')} | {section_path}")
        print(f"    chunk: {item.get('chunk_title')} ({item.get('chunk_id')})")
        if item.get("block_ids"):
            print("    blocks: " + ", ".join(str(block_id) for block_id in item["block_ids"]))
        snippet = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "..."
        print("    " + snippet)
