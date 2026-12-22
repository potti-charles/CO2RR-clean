"""Author-provided review skeleton: title, abstract, TOC and section hierarchy."""

from __future__ import annotations

import re
from typing import Any

from ..markdown import DOI_RE, ParsedReview, extract_reference_entries


SCHEMA_VERSION = "direction-frame-1"
_ABSTRACT_RE = re.compile(r"\babstract\b|摘要", re.IGNORECASE)
_REF_HEADING_RE = re.compile(
    r"(?im)^\s{0,3}#{1,6}\s+[^\n]*(?:reference|bibliography|参考文献)[^\n]*$"
)


def _is_abstract_section(section: Any) -> bool:
    return any(_ABSTRACT_RE.search(part or "") for part in [section.heading, *section.path])


def review_doi(parsed: ParsedReview) -> str:
    """A conservative review DOI: only look before the References heading.

    ParsedReview.doi historically used the first DOI anywhere in the Markdown,
    which can be a cited paper's DOI when the review itself does not print one.
    """

    marker = _REF_HEADING_RE.search(parsed.markdown or "")
    front = (parsed.markdown or "")[: marker.start()] if marker else (parsed.markdown or "")
    match = DOI_RE.search(front[:200000])
    return match.group(0).rstrip(".,);]") if match else ""


def build_frame(parsed: ParsedReview) -> dict[str, Any]:
    """Keep everything the authors already structured for us.

    The frame is deterministic: no LLM is used to decide abstract/TOC/sections.
    A section may later be read with AI, but the author's skeleton is never lost.
    """

    sections: list[dict[str, Any]] = []
    toc: list[dict[str, Any]] = []
    abstract_parts: list[str] = []
    for order, section in enumerate(parsed.sections):
        path = list(section.path or ([section.heading] if section.heading else []))
        blocks = [
            {
                "block_id": block.block_id,
                "kind": block.kind,
                "anchor": block.anchor,
                "text": block.text,
            }
            for block in section.blocks
        ]
        entry = {
            "section_id": section.section_id,
            "heading": section.heading,
            "path": path,
            "level": len(path) if path else 1,
            "order_index": order,
            "block_count": len(blocks),
            "char_count": sum(len(block["text"]) for block in blocks),
        }
        toc.append(entry)
        sections.append({**entry, "blocks": blocks})
        if _is_abstract_section(section):
            abstract_parts.extend(block["text"] for block in blocks if block["text"].strip())

    references = extract_reference_entries(parsed)
    return {
        "schema_version": SCHEMA_VERSION,
        "review_id": parsed.review_id,
        "title": parsed.title,
        # Do not trust ParsedReview.doi blindly: it may be a reference DOI.
        "doi": review_doi(parsed),
        "source_path": parsed.source_path,
        "source_sha256": parsed.source_sha256,
        "abstract": "\n\n".join(abstract_parts).strip(),
        "toc": toc,
        "sections": sections,
        "references": references,
    }


def render_toc(frame: dict[str, Any], *, max_entries: int | None = None) -> str:
    entries = frame.get("toc") or []
    if max_entries is not None:
        entries = entries[:max_entries]
    lines: list[str] = []
    for entry in entries:
        depth = max(0, int(entry.get("level") or 1) - 1)
        path = entry.get("path") or [entry.get("heading", "")]
        lines.append("  " * depth + f"[{entry.get('section_id', '')}] " + " > ".join(path))
    if max_entries is not None and len(frame.get("toc") or []) > max_entries:
        lines.append(f"…（其余 {len(frame.get('toc') or []) - max_entries} 节省略）")
    return "\n".join(lines)


def section_by_id(frame: dict[str, Any], section_id: str) -> dict[str, Any]:
    for section in frame.get("sections") or []:
        if section.get("section_id") == section_id:
            return section
    raise KeyError(f"frame 中没有 section_id={section_id!r}")


__all__ = ["SCHEMA_VERSION", "review_doi", "build_frame", "render_toc", "section_by_id"]
