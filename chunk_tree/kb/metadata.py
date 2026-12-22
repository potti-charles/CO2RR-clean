"""Canonical title / DOI metadata parsed from a source PDF filename.

The 测试文献 corpus names each PDF as::

    <title>_<DOI with '/' replaced by '_'>.pdf

This module makes that filename the authoritative source of the document
title and DOI (no LLM extraction).  A missing/unparseable filename returns no
metadata rather than inventing one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


_PDF_NAME_RE = re.compile(r"^(?P<title>.+)_(?P<doi>10\.\d{4,9}_.+)\.pdf$", re.IGNORECASE)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_DOC_ID_RE = re.compile(r"[^0-9A-Za-z._-]+")


def parse_pdf_filename(filename: str) -> dict[str, str]:
    """Return canonical ``title``/``doi`` for a ``<title>_<DOI>.pdf`` name.

    Raises ``ValueError`` when the filename does not follow the convention.
    """

    name = Path(str(filename)).name
    match = _PDF_NAME_RE.match(name)
    if match is None:
        raise ValueError(f"文件名不是 <title>_<DOI>.pdf 规范：{name!r}")
    title = " ".join(match.group("title").split()).strip()
    doi = match.group("doi").replace("_", "/", 1).strip()
    if not title or not _DOI_RE.fullmatch(doi):
        raise ValueError(f"文件名里的标题或 DOI 无效：{name!r}")
    return {"title": title, "doi": doi, "source_filename": name}


def doc_id_from_doi(doi: str) -> str:
    """Deterministic, filesystem-safe document id derived from a DOI."""

    value = _DOC_ID_RE.sub("_", str(doi).strip()).strip("._")
    if not value:
        raise ValueError(f"无法从 DOI 生成 doc_id：{doi!r}")
    return value


def canonical_from_manifest(manifest: dict[str, Any]) -> dict[str, str] | None:
    """Read canonical metadata from a run manifest.

    First prefer an explicit ``canonical`` object written by the ingest
    driver; otherwise parse the basename of the source PDF recorded as
    ``main_pdf``.  Returns ``None`` when the filename has no DOI convention.
    """

    canonical = manifest.get("canonical")
    if isinstance(canonical, dict) and canonical.get("title") and canonical.get("doi"):
        return {
            "title": " ".join(str(canonical["title"]).split()).strip(),
            "doi": str(canonical["doi"]).strip(),
            "source_filename": str(canonical.get("source_filename") or ""),
        }
    main_pdf = manifest.get("main_pdf")
    if main_pdf:
        try:
            return parse_pdf_filename(Path(str(main_pdf)).name)
        except ValueError:
            return None
    return None


def canonical_from_source_path(source_path: str | Path) -> dict[str, str] | None:
    """Find the canonical metadata for a converted main Markdown path.

    Looks for ``run_manifest.json`` beside the file or one/two levels above
    (``units/main.md`` -> run directory).  No file is modified.
    """

    path = Path(source_path).expanduser().resolve()
    for base in (path.parent, path.parent.parent, path.parent.parent.parent):
        manifest_path = base / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return canonical_from_manifest(data)
    return None


__all__ = [
    "parse_pdf_filename",
    "doc_id_from_doi",
    "canonical_from_manifest",
    "canonical_from_source_path",
]
