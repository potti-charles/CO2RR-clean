from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
ANCHOR_RE = re.compile(r'<a\s+id="([^"]+)"[^>]*></a>', re.IGNORECASE)
LIST_MARKER_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")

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
    parent_id: str | None = None
    children: list[str] = field(default_factory=list)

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


def _is_asset_continuation(text: str) -> bool:
    """Return whether this paragraph is still part of an anchor-started asset.

    ``pdf_to_md`` 的 Markdown 约定是：anchor 后面可以依次跟图/表标题、图注/表注、
    文字替代、图内数据（其后可能是列表或表格）等段落。中文标签（如
    ``**文字替代``、``**图内数据``）和 ``**补充图`` / ``**补充数据说明``
    都出现过。继续用少量前缀白名单会漏词并把图块切成散段，所以这里改用
    结构判断：只要还是加粗标签段、列表或表格，就继续归入同一个图/表块；
    遇到普通正文段落、新 anchor 或新标题即停止。
    """
    stripped = text.lstrip()
    if not stripped:
        return False
    first = _first_line(stripped)
    if stripped.startswith("<a ") or first.startswith("#"):
        return False
    if _is_table(stripped) or _is_list(stripped):
        return True
    if first.startswith("**"):
        return True
    # Some supplementary-data anchors are followed by a plain "工作表：..."
    # paragraph and then a Markdown table.
    return first.startswith(("工作表：", "工作表:"))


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
            while index < len(paragraphs) and _is_asset_continuation(paragraphs[index]):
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
    parent_stack: list[Section] = []
    for index, section in enumerate(filtered, start=1):
        section.section_id = f"s{index}"
        is_preamble = not section.heading
        if is_preamble:
            # Text between the H1 title and the first H2 (often Abstract +
            # Introduction) still needs a readable citation path.
            section.heading = "(preamble)"
            section.path = ["(preamble)"]
        if not is_preamble:
            # Explicit chapter-tree links. The ordered section list is kept for
            # callers that only need section-local blocks; parent_id/children
            # are the canonical hierarchy shared with navigation and storage.
            while parent_stack and parent_stack[-1].level >= section.level:
                parent_stack.pop()
            if parent_stack:
                parent = parent_stack[-1]
                section.parent_id = parent.section_id
                parent.children.append(section.section_id)
            parent_stack.append(section)
    return ParsedDocument(title=title.strip() or fallback_title, sections=filtered)
