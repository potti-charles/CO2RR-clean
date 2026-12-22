"""Read-only alignment between the 300-paper plan and the WoS JCR Q1 Excel.

The usable sheet is ``JCR_Q1数据`` (17,017 rows; the first sheet misses some
pilot records).  DOI is matched after normalisation; if that fails we fall
back to a punctuation-insensitive title match (one filename-derived DOI,
10.1093/nsr_nwad149, differs from the real DOI 10.1093/nsr/nwad149).
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

DEFAULT_XLSX = Path(
    os.environ.get(
        "CO2RR_WOS_XLSX",
        r"C:\Users\61888\Desktop\CO2RR wos excel数据\JCR_Q1_Article_CO2RR.xlsx",
    )
)
USABLE_SHEET = "JCR_Q1数据"

# column names in the WoS export -> stable source-field id used by prompts/records
FIELD_MAP = {
    "Article Title": "title",
    "DOI": "doi",
    "Abstract": "abstract",
    "Author Keywords": "author_keywords",
    "Keywords Plus": "keywords_plus",
    "WoS Categories": "wos_categories",
    "Research Areas": "research_areas",
    "Publication Year": "publication_year",
    "Publication Date": "publication_date",
    "Source Title": "source_title",
    "Document Type": "document_type",
    "Language": "language",
    "Open Access Designations": "open_access",
    "JCR JIF Quartile": "jcr_quartile",
    "JCR Year": "jcr_year",
    "Authors": "authors",
    "UT (Unique WOS ID)": "wos_uid",
}


def norm_doi(value: Any) -> str:
    return (
        str(value or "")
        .strip()
        .lower()
        .removeprefix("https://doi.org/")
        .removeprefix("http://doi.org/")
        .removeprefix("https://dx.doi.org/")
        .removeprefix("http://dx.doi.org/")
    )


def norm_title(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^0-9a-z]+", "", text)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wos_rows(
    plan_items: Iterable[dict[str, Any]],
    *,
    xlsx_path: str | Path | None = None,
    sheet: str = USABLE_SHEET,
) -> dict[str, Any]:
    """Return ``{doc_id: record}`` for the plan items found in the workbook."""

    import openpyxl  # local import keeps nav import light when unused

    path = Path(xlsx_path) if xlsx_path else DEFAULT_XLSX
    items = list(plan_items)
    by_doi: dict[str, dict[str, Any]] = {}
    by_title: dict[str, dict[str, Any]] = {}
    for item in items:
        by_doi.setdefault(norm_doi(item.get("doi")), item)
        by_title.setdefault(norm_title(item.get("title")), item)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        header = list(next(it))
        idx = {str(h): i for i, h in enumerate(header) if h is not None}
        missing_columns = [c for c in FIELD_MAP if c not in idx]
        if missing_columns:
            raise ValueError(f"WoS sheet {sheet!r} 缺少列：{missing_columns}")
        found: dict[str, dict[str, Any]] = {}
        matched_by: dict[str, str] = {}
        for row_number, row in enumerate(it, start=2):
            raw_doi = row[idx["DOI"]] if idx["DOI"] < len(row) else None
            raw_title = row[idx["Article Title"]] if idx["Article Title"] < len(row) else None
            item = by_doi.get(norm_doi(raw_doi)) or by_title.get(norm_title(raw_title))
            if item is None:
                continue
            doc_id = str(item["doc_id"])
            if doc_id in found:
                continue
            record: dict[str, Any] = {"doc_id": doc_id, "plan_rank": int(item.get("rank") or 0)}
            for column, key in FIELD_MAP.items():
                v = row[idx[column]] if idx[column] < len(row) else None
                record[key] = "" if v is None else str(v).strip()
            record["row_number"] = row_number
            record["sheet"] = sheet
            record["matched_by"] = "doi" if norm_doi(raw_doi) in by_doi else "title"
            found[doc_id] = record
            matched_by[doc_id] = record["matched_by"]
    finally:
        wb.close()
    sha = _sha256_file(path)
    for rec in found.values():
        rec["_xlsx_path"] = str(path)
        rec["_xlsx_sha256"] = sha
    missing = [str(it.get("doc_id")) for it in items if str(it.get("doc_id")) not in found]
    return {
        "rows": found,
        "missing": missing,
        "matched_by": matched_by,
        "sheet": sheet,
        "xlsx_path": str(path),
        "xlsx_sha256": sha,
        "n_plan": len(items),
        "n_found": len(found),
    }
