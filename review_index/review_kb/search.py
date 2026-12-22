"""检索与附加接口：给研究论文检索结果挂载综述知识。"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Iterable


STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has
    have having he her here hers him his how i if in into is it its may might more
    most much must my no nor not of on one only or other our out over own same she
    should so some such than that the their them then there these they this those
    through to too under until up very was we were what when where which who whom
    why will with would you your
    """.split()
)

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-]*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MIXED_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-]*|[\u4e00-\u9fff]+")


def _has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def _query_terms(text: str, limit: int = 80) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in WORD_RE.findall(text or ""):
        term = raw.casefold().strip("-_")
        if len(term) < 2 or term in STOPWORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def _fts_query(text: str, limit: int = 80) -> str:
    terms = _query_terms(text, limit=limit)
    if not terms:
        return ""
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _like_fragments(text: str, limit: int = 12) -> list[str]:
    fragments: list[str] = []
    seen: set[str] = set()
    for raw in MIXED_TOKEN_RE.findall(text or ""):
        value = raw.strip()
        if not value or value.casefold() in STOPWORDS or value in seen:
            continue
        seen.add(value)
        fragments.append(value)
        if len(fragments) >= limit:
            break
    if not fragments and (text or "").strip():
        fragments = [(text or "").strip()[:120]]
    return fragments


def _like_pattern(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _like_clause(columns: list[str], fragments: list[str]) -> tuple[str, list[str]]:
    if not fragments:
        return "", []
    conditions: list[str] = []
    params: list[str] = []
    for fragment in fragments:
        pattern = _like_pattern(fragment)
        conditions.append(
            "(" + " OR ".join(f"{column} LIKE ? ESCAPE '\\'" for column in columns) + ")"
        )
        params.extend([pattern] * len(columns))
    return " AND ".join(conditions), params


def _research_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["score"] = data.get("score")
    return data


def search_research(
    connection: sqlite3.Connection, text: str, *, limit: int = 10
) -> list[dict[str, Any]]:
    """轻量研究论文检索：只查快照中的标题和摘要，不是主数据层检索。"""

    query = (text or "").strip()
    limit = max(0, int(limit))
    if not query or limit == 0:
        return []

    if not _has_cjk(query):
        try:
            fts_query = _fts_query(query, limit=100)
            if fts_query:
                rows = connection.execute(
                    """
                    SELECT d.*, bm25(research_documents_fts, 0.0, 4.0, 1.0) AS score
                    FROM research_documents_fts
                    JOIN research_documents d ON d.doc_id = research_documents_fts.doc_id
                    WHERE research_documents_fts MATCH ?
                    ORDER BY score
                    LIMIT ?
                    """,
                    (fts_query, limit),
                ).fetchall()
                if rows:
                    return [_research_row(row) for row in rows]
        except sqlite3.OperationalError:
            pass

    fragments = _like_fragments(query)
    where, params = _like_clause(["title", "abstract"], fragments)
    if not where:
        return []
    rows = connection.execute(
        f"SELECT *, NULL AS score FROM research_documents "
        f"WHERE {where} ORDER BY rowid LIMIT ?",
        [*params, limit],
    ).fetchall()
    return [_research_row(row) for row in rows]


def search_research_candidates(
    connection: sqlite3.Connection, text: str, *, limit: int = 12
) -> list[dict[str, Any]]:
    """给综述小节找候选库内研究论文，最终是否关联由 LLM 判断。"""

    return search_research(connection, text, limit=limit)


def research_documents_by_dois(
    connection: sqlite3.Connection, dois: Iterable[str]
) -> list[dict[str, Any]]:
    values = [str(item).casefold() for item in dict.fromkeys(dois) if item]
    if not values:
        return []
    placeholders = ",".join("?" for _ in values)
    rows = connection.execute(
        f"SELECT *, NULL AS score FROM research_documents "
        f"WHERE LOWER(doi) IN ({placeholders}) ORDER BY rowid",
        values,
    ).fetchall()
    return [_research_row(row) for row in rows]


def _parse_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _card_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    key_points = _parse_json_list(data.pop("key_points_json", "[]"))
    keywords = _parse_json_list(data.pop("keywords_json", "[]"))
    block_ids = _parse_json_list(data.pop("block_ids_json", "[]"))
    section_path = _parse_json_list(data.pop("section_path_json", "[]"))
    data["key_points"] = key_points if isinstance(key_points, list) else []
    data["keywords"] = [str(item) for item in keywords] if isinstance(keywords, list) else []
    data["block_ids"] = [str(item) for item in block_ids] if isinstance(block_ids, list) else []
    data["section_path"] = [str(item) for item in section_path] if isinstance(section_path, list) else []
    return data


def _search_cards_fts(
    connection: sqlite3.Connection,
    query: str,
    *,
    limit: int,
    review_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    fts_query = _fts_query(query, limit=100)
    if not fts_query:
        return []
    params: list[Any] = [fts_query]
    review_filter = ""
    if review_ids:
        placeholders = ",".join("?" for _ in review_ids)
        review_filter = f" AND c.review_id IN ({placeholders})"
        params.extend(review_ids)
    params.append(limit)
    try:
        rows = connection.execute(
            f"""
            SELECT c.*, d.title AS review_title, d.doi AS review_doi,
                   d.year AS review_year
            FROM review_cards_fts
            JOIN review_cards c ON c.card_id = review_cards_fts.card_id
            JOIN review_documents d ON d.review_id = c.review_id
            WHERE review_cards_fts MATCH ? {review_filter}
            ORDER BY bm25(review_cards_fts, 0.0, 0.0, 4.0, 2.0, 1.0, 3.0)
            LIMIT ?
            """,
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [_card_dict(row) for row in rows]


def _search_cards_like(
    connection: sqlite3.Connection,
    query: str,
    *,
    limit: int,
    review_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    fragments = _like_fragments(query)
    where, params = _like_clause(
        ["c.title", "c.summary", "c.key_points_json", "c.keywords_json", "c.block_ids_json"],
        fragments,
    )
    if not where:
        return []
    review_filter = ""
    if review_ids:
        placeholders = ",".join("?" for _ in review_ids)
        review_filter = f" AND c.review_id IN ({placeholders})"
        params.extend(review_ids)
    rows = connection.execute(
        f"""
        SELECT c.*, d.title AS review_title, d.doi AS review_doi,
               d.year AS review_year
        FROM review_cards c
        JOIN review_documents d ON d.review_id = c.review_id
        WHERE {where} {review_filter}
        ORDER BY c.rowid
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()
    return [_card_dict(row) for row in rows]


def search_review_cards(
    connection: sqlite3.Connection,
    text: str,
    *,
    limit: int = 5,
    review_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    query = (text or "").strip()
    limit = max(0, int(limit))
    if not query or limit == 0:
        return []
    if not _has_cjk(query):
        rows = _search_cards_fts(
            connection, query, limit=limit, review_ids=review_ids
        )
        if rows:
            return rows
    return _search_cards_like(
        connection, query, limit=limit, review_ids=review_ids
    )


def overview_cards_for_reviews(
    connection: sqlite3.Connection, review_ids: Iterable[str], *, limit: int = 5
) -> list[dict[str, Any]]:
    ids = [review_id for review_id in dict.fromkeys(review_ids) if review_id]
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        f"""
        SELECT c.*, d.title AS review_title, d.doi AS review_doi,
               d.year AS review_year
        FROM review_cards c
        JOIN review_documents d ON d.review_id = c.review_id
        WHERE c.card_type = 'overview' AND c.review_id IN ({placeholders})
        ORDER BY c.rowid
        LIMIT ?
        """,
        [*ids, max(1, int(limit))],
    ).fetchall()
    return [_card_dict(row) for row in rows]


def _link_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def links_for_documents(
    connection: sqlite3.Connection,
    doc_ids: Iterable[str] = (),
    dois: Iterable[str] = (),
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    ids = [str(item) for item in dict.fromkeys(doc_ids) if item]
    doi_values = [str(item).casefold() for item in dict.fromkeys(dois) if item]
    conditions: list[str] = []
    params: list[Any] = []
    if ids:
        placeholders = ",".join("?" for _ in ids)
        conditions.append(f"l.primary_doc_id IN ({placeholders})")
        params.extend(ids)
    if doi_values:
        placeholders = ",".join("?" for _ in doi_values)
        conditions.append(f"LOWER(l.primary_doi) IN ({placeholders})")
        params.extend(doi_values)
    if not conditions:
        return []
    where = " OR ".join(conditions)
    rows = connection.execute(
        f"""
        SELECT l.*, d.title AS review_title, d.doi AS review_doi,
               d.year AS review_year
        FROM review_paper_links l
        JOIN review_documents d ON d.review_id = l.review_id
        WHERE {where}
        ORDER BY COALESCE(d.year, 0) DESC, l.link_id
        LIMIT ?
        """,
        [*params, max(1, int(limit))],
    ).fetchall()
    return [_link_dict(row) for row in rows]


def _doc_ids_for_dois(
    connection: sqlite3.Connection, dois: Iterable[str]
) -> list[str]:
    values = [str(item).casefold() for item in dict.fromkeys(dois) if item]
    if not values:
        return []
    placeholders = ",".join("?" for _ in values)
    rows = connection.execute(
        f"SELECT doc_id FROM research_documents WHERE LOWER(doi) IN ({placeholders})",
        values,
    ).fetchall()
    return [str(row["doc_id"]) for row in rows]


def _titles_for_doc_ids(
    connection: sqlite3.Connection, doc_ids: Iterable[str]
) -> list[str]:
    ids = [str(item) for item in dict.fromkeys(doc_ids) if item]
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        f"SELECT title FROM research_documents WHERE doc_id IN ({placeholders})",
        ids,
    ).fetchall()
    return [str(row["title"] or "") for row in rows]


def attach_review_knowledge(
    connection: sqlite3.Connection,
    *,
    doc_ids: Iterable[str] = (),
    dois: Iterable[str] = (),
    query: str = "",
    max_cards: int = 3,
    max_links: int = 6,
) -> dict[str, Any]:
    """给研究论文检索结果附加综述知识。

    主检索流程只需把命中的 doc_id 或 DOI 传进来：
    - links 是按论文关联到的综述上下文；
    - cards 是按查询/论文标题召回的综述知识卡（含总览卡）。
    """

    id_list = [str(item) for item in dict.fromkeys(doc_ids) if item]
    if not id_list and dois:
        id_list = _doc_ids_for_dois(connection, dois)

    links = links_for_documents(
        connection, id_list, dois, limit=max(1, int(max_links))
    )
    review_ids = [str(link["review_id"]) for link in links]

    search_text = (query or "").strip()
    if not search_text:
        search_text = " ".join(_titles_for_doc_ids(connection, id_list))

    cards: list[dict[str, Any]] = []
    seen: set[str] = set()
    if search_text:
        for card in search_review_cards(
            connection, search_text, limit=max_cards
        ):
            if card["card_id"] in seen:
                continue
            seen.add(card["card_id"])
            cards.append(card)
    for card in overview_cards_for_reviews(
        connection, review_ids, limit=max_cards
    ):
        if card["card_id"] in seen:
            continue
        seen.add(card["card_id"])
        cards.append(card)

    return {
        "cards": cards[: max(0, int(max_cards))],
        "links": links,
    }


__all__ = [
    "search_research",
    "search_research_candidates",
    "research_documents_by_dois",
    "search_review_cards",
    "overview_cards_for_reviews",
    "links_for_documents",
    "attach_review_knowledge",
]
