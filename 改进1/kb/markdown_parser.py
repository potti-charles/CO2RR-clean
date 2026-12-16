from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
ANCHOR_RE = re.compile(r'<a\s+id="([^"]+)"[^>]*></a>', re.IGNORECASE)
LIST_MARKER_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")

FIGURE_PREFIXES = ("**图", "**Figure", "**Scheme", "**Caption", "**Alt")
TABLE_PREFIXES = ("**表", "**Table", "**表格说明")


@dataclass
class Block:
    block_id: str
    kind: str
    text: str


@dataclass
class Section:
    section_id: str
    heading: str
    level: int
    path: list[str]
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class ParsedDocument:
    title: str
    sections: list[Section]


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n[ \t]*\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _is_table(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return len(lines) >= 2 and all(line.startswith("|") for line in lines)


def _is_list(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    return sum(1 for line in lines if LIST_MARKER_RE.match(line)) >= max(1, len(lines) // 2)


def _is_asset_start(text: str) -> bool:
    return bool(ANCHOR_RE.search(text))


def _asset_id(text: str) -> str:
    match = ANCHOR_RE.search(text)
    return match.group(1) if match else ""


def _asset_kind(anchor_id: str) -> str | None:
    value = anchor_id.lower()
    if "table" in value:
        return "table"
    if "fig" in value or "scheme" in value:
        return "figure"
    return None


def _asset_continuation(text: str, kind: str) -> bool:
    stripped = text.lstrip()
    if stripped.startswith("<a "):
        return False
    if _is_table(text):
        return kind in {"table", "asset"}
    first = _first_line(text)
    if kind == "figure":
        return any(first.startswith(prefix) for prefix in FIGURE_PREFIXES)
    if kind == "table":
        return any(first.startswith(prefix) for prefix in TABLE_PREFIXES)
    return any(
        first.startswith(prefix)
        for prefix in (*FIGURE_PREFIXES, *TABLE_PREFIXES)
    )


def _blocks_from_text(text: str) -> list[Block]:
    paragraphs = _split_paragraphs(text)
    raw: list[tuple[str, str]] = []
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        if _is_asset_start(paragraph):
            anchor_id = _asset_id(paragraph)
            kind_hint = _asset_kind(anchor_id)
            parts = [paragraph]
            index += 1
            while index < len(paragraphs) and _asset_continuation(
                paragraphs[index], kind_hint or "asset"
            ):
                parts.append(paragraphs[index])
                index += 1
            joined = "\n\n".join(parts)
            if kind_hint is None:
                kind_hint = "table" if any(_is_table(part) for part in parts) else "asset"
            raw.append((kind_hint, joined))
            continue
        if _is_table(paragraph):
            raw.append(("table", paragraph))
        elif _is_list(paragraph):
            raw.append(("list", paragraph))
        else:
            raw.append(("paragraph", paragraph))
        index += 1
    return [
        Block(block_id=f"b{number}", kind=kind, text=text.strip())
        for number, (kind, text) in enumerate(raw, start=1)
        if text.strip()
    ]


def parse_markdown(markdown: str, fallback_title: str = "") -> ParsedDocument:
    """Parse a paper Markdown into heading sections and ordered content blocks.

    H1 is treated as the document title. H2+ headings create sections. Blocks are
    paragraphs, lists, standalone tables, and atomic figure/table anchor clusters.
    """
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    title = ""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current: Section | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal current, buffer
        if current is not None:
            current.blocks = _blocks_from_text("\n".join(buffer))
            current = None
        buffer = []

    def ensure_preamble() -> None:
        nonlocal current
        if current is None:
            current = Section(section_id="", heading="", level=1, path=[])
            sections.append(current)

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            flush()
            if level == 1 and not title:
                title = heading
                stack = []
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            path = [stack_title for _, stack_title in stack] + [heading]
            current = Section(section_id="", heading=heading, level=level, path=path)
            sections.append(current)
            stack.append((level, heading))
        else:
            if current is None and line.strip():
                ensure_preamble()
            if current is not None:
                buffer.append(line)

    flush()
    filtered = [section for section in sections if section.heading or section.blocks]
    for index, section in enumerate(filtered, start=1):
        section.section_id = f"s{index}"
    return ParsedDocument(title=title.strip() or fallback_title, sections=filtered)
