"""Deterministically retain a paper's numbered bibliography for traceability.

The bibliography is extracted from the PDF text layer, not written by a
generative model.  It is stored separately from the AI-visible main text (and
may be attached to the shared tree as a traceability-only appendix); no
summary, gist, retrieval or answer prompt reads it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz

REFERENCES_SCHEMA_VERSION = "co2rr-references-1"

_HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+|[IVXLC]+)(?:\.\s*|\s+))?"
    r"(references|bibliography|literature\s+cited|参考文献)"
    r"(?:\s*(?:and|&)\s*notes?)?\s*[:：]?\s*$",
    re.IGNORECASE,
)
_BRACKET_ENTRY_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_DOTTED_ENTRY_RE = re.compile(r"^\s*(\d{1,3})[.)]\s+(.+)$")
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalise_line_key(line: str) -> str:
    return " ".join(line.split()).strip()


def _page_lines(document: Any) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text") or ""
        for line in text.splitlines():
            rows.append((page_number, line.rstrip()))
    return rows


def _page_furniture(rows: list[tuple[int, str]]) -> set[str]:
    """Find repeated running headers/footers (e.g. journal name, author line)."""

    pages_by_key: dict[str, set[int]] = defaultdict(set)
    total_pages = max((page for page, _ in rows), default=0)
    for page, line in rows:
        key = _normalise_line_key(line)
        if key and len(key) <= 240 and not _PAGE_NUMBER_RE.match(line):
            pages_by_key[key].add(page)
    threshold = max(2, (total_pages + 1) // 2)
    return {key for key, pages in pages_by_key.items() if len(pages) >= threshold}


def _find_heading(rows: list[tuple[int, str]]) -> tuple[int, int, str] | None:
    for index, (page, line) in enumerate(rows):
        if _HEADING_RE.match(line):
            return index, page, line.strip()
    return None


def _append_text(current: str, fragment: str) -> str:
    text = fragment.strip()
    if not text:
        return current
    if not current:
        return text
    if current.endswith("\u00ad"):
        return current[:-1] + text
    return current + " " + text


def _parse_entries(rows: list[tuple[int, str]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse numbered entries; prefer explicit [n] labels over bare ``n.``."""

    warnings: list[str] = []
    for regex in (_BRACKET_ENTRY_RE, _DOTTED_ENTRY_RE):
        entries: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for page, line in rows:
            match = regex.match(line)
            if match:
                if current is not None:
                    entries.append(current)
                number = int(match.group(1))
                tail = match.group(2) if match.lastindex and match.lastindex >= 2 else ""
                current = {
                    "number": number,
                    "label": f"[{number}]",
                    "text": _append_text("", tail),
                    "pdf_pages": [page],
                }
            elif current is not None:
                stripped = line.strip()
                if not stripped:
                    continue
                current["text"] = _append_text(current["text"], stripped)
                if page not in current["pdf_pages"]:
                    current["pdf_pages"].append(page)
        if current is not None:
            entries.append(current)
        if regex is _DOTTED_ENTRY_RE:
            # Bare-dot parsing is only accepted when it clearly looks like a
            # numbered bibliography (starts at 1, sequential, >=2 entries).
            numbers = [entry["number"] for entry in entries]
            if len(entries) < 2 or numbers[:2] != [1, 2] or any(
                b != a + 1 for a, b in zip(numbers, numbers[1:])
            ):
                continue
        if entries:
            numbers = [entry["number"] for entry in entries]
            if numbers and numbers[0] != 1:
                warnings.append(f"first_reference_number_is_{numbers[0]}_not_1")
            for previous, following in zip(numbers, numbers[1:]):
                if following != previous + 1:
                    warnings.append(f"non_sequential_reference_numbers:{previous}->{following}")
            return entries, warnings
    return [], warnings


def extract_references(pdf_path: str | Path, *, doc_id: str | None = None) -> dict[str, Any]:
    """Extract the numbered reference list from a PDF's text layer.

    No semantic interpretation or fabrication is involved.  If no reference
    heading/entries can be found, status says so and the raw tail text is kept.
    """

    path = Path(pdf_path).expanduser().resolve()
    raw_bytes = path.read_bytes()
    with fitz.open(str(path)) as document:
        rows = _page_lines(document)
        page_count = document.page_count
    heading = _find_heading(rows)
    base: dict[str, Any] = {
        "schema_version": REFERENCES_SCHEMA_VERSION,
        "doc_id": str(doc_id or path.stem),
        "source_pdf": str(path),
        "source_sha256": _sha256_bytes(raw_bytes),
        "page_count": page_count,
    }
    if heading is None:
        return {
            **base,
            "status": "not_found",
            "heading": None,
            "heading_page": None,
            "entry_count": 0,
            "entries": [],
            "raw_text": "",
            "warnings": ["reference_heading_not_found"],
        }
    heading_index, heading_page, heading_text = heading
    furniture = _page_furniture(rows)
    tail_rows = [
        (page, line)
        for page, line in rows[heading_index + 1 :]
        if _normalise_line_key(line) not in furniture and not _PAGE_NUMBER_RE.match(line)
    ]
    entries, warnings = _parse_entries(tail_rows)
    raw_text = "\n".join(line for _, line in tail_rows).strip()
    status = "parsed" if entries else "unparsed"
    if not entries:
        warnings.append("reference_heading_found_but_entries_not_parsed")
    return {
        **base,
        "status": status,
        "heading": heading_text,
        "heading_page": heading_page,
        "entry_count": len(entries),
        "entries": entries,
        "raw_text": raw_text,
        "warnings": warnings,
    }


def render_references_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# 参考文献（仅用户溯源用，不进入 AI 摘要/检索/回答）",
        "",
        f"> 来源 PDF：{data.get('source_pdf', '')}",
        f"> 抽取状态：{data.get('status', '')}；条目数：{data.get('entry_count', 0)}",
        "",
    ]
    entries = data.get("entries") or []
    if entries:
        for entry in entries:
            lines.append(f"[{entry.get('number')}] {entry.get('text', '')}".rstrip())
            lines.append("")
    elif data.get("raw_text"):
        lines.extend([data["raw_text"], ""])
    else:
        lines.extend(["（未在 PDF 文本层中找到可解析的参考文献列表。）", ""])
    return "\n".join(lines).rstrip() + "\n"


def write_references_artifacts(
    pdf_path: str | Path,
    dest_dir: str | Path,
    *,
    doc_id: str | None = None,
    stem: str = "references",
) -> dict[str, Any]:
    """Write ``<stem>.json`` and ``<stem>.md`` next to the conversion output."""

    data = extract_references(pdf_path, doc_id=doc_id)
    dest = Path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / f"{stem}.json"
    md_path = dest / f"{stem}.md"
    tmp = json_path.with_suffix(json_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, json_path)
    md_path.write_text(render_references_markdown(data), encoding="utf-8")
    return {
        "json_path": str(json_path),
        "markdown_path": str(md_path),
        "status": data.get("status"),
        "entry_count": data.get("entry_count", 0),
    }
