"""综述 Markdown 解析：复用 chunk_tree 的 block 切分，不重写解析器。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .compat import markdown_context


DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
REFERENCE_HEADING_MARKERS = ("reference", "bibliography", "参考文献")
REFERENCE_ENTRY_RE = re.compile(r"(?m)^\s*\[(\d+)\]\s*")
CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*[,–—−-]\s*\d+)*)\s*\]")


@dataclass
class ReviewBlock:
    block_id: str
    local_block_id: str
    kind: str
    section_id: str
    section_path: list[str]
    text: str
    anchor: str


@dataclass
class ReviewSection:
    section_id: str
    heading: str
    path: list[str]
    blocks: list[ReviewBlock] = field(default_factory=list)


@dataclass
class ParsedReview:
    review_id: str
    title: str
    doi: str
    source_path: str
    source_sha256: str
    markdown: str
    blocks: list[ReviewBlock]
    sections: list[ReviewSection]


def safe_doc_id(value: str) -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", (value or "").strip(), flags=re.UNICODE)
    cleaned = cleaned.strip("._")
    return cleaned or "review"


def extract_doi(text: str) -> str:
    match = DOI_RE.search(text[:200000] if text else "")
    return match.group(0).rstrip(".,);]") if match else ""


def parse_review_file(path: str | Path, *, review_id: str | None = None) -> ParsedReview:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    return parse_review_markdown(
        text,
        fallback_title=file_path.stem,
        source_path=str(file_path),
        review_id=review_id or safe_doc_id(file_path.stem),
    )


def parse_review_markdown(
    markdown: str,
    *,
    fallback_title: str = "",
    source_path: str = "",
    review_id: str = "review",
) -> ParsedReview:
    """解析一篇综述。

    章节、段落、列表、表格、图表 anchor 的切分全部调用现有
    `chunk_tree/kb/markdown_parser.py`；这里只做三件事：
    - 给 block 加全局 ID（`sN:bM`），避免不同 section 的 `b1` 冲突；
    - 把 block 按 section 分组；
    - 从文本里找 DOI。
    """

    parsed = markdown_context.parse_markdown(markdown, fallback_title=fallback_title)
    flattened = markdown_context.flatten_blocks(parsed)

    blocks: list[ReviewBlock] = []
    for item in flattened:
        blocks.append(
            ReviewBlock(
                block_id=str(item.get("block_id") or ""),
                local_block_id=str(item.get("local_block_id") or ""),
                kind=str(item.get("kind") or ""),
                section_id=str(item.get("section_id") or ""),
                section_path=list(item.get("section_path") or []),
                text=str(item.get("text") or ""),
                anchor=str(item.get("anchor") or ""),
            )
        )

    by_section: dict[str, ReviewSection] = {}
    for block in blocks:
        section = by_section.get(block.section_id)
        if section is None:
            path = list(block.section_path)
            section = ReviewSection(
                section_id=block.section_id,
                heading=path[-1] if path else "",
                path=path,
                blocks=[],
            )
            by_section[block.section_id] = section
        section.blocks.append(block)

    return ParsedReview(
        review_id=safe_doc_id(review_id),
        title=(parsed.title or fallback_title or review_id).strip(),
        doi=extract_doi(markdown),
        source_path=source_path,
        source_sha256=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        markdown=markdown,
        blocks=blocks,
        sections=list(by_section.values()),
    )


def iter_markdown_files(path: str | Path) -> list[Path]:
    target = Path(path)
    if target.is_file():
        if target.suffix.lower() != ".md":
            raise ValueError(f"不是 Markdown 文件：{target}")
        return [target]
    if not target.exists():
        raise FileNotFoundError(f"找不到综述输入：{target}")
    files: list[Path] = []
    for candidate in target.rglob("*.md"):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(target)
        if any(part.startswith(".") for part in relative.parts):
            continue
        files.append(candidate)
    return sorted(files)


def extract_reference_entries(parsed: ParsedReview) -> list[dict[str, str]]:
    """从 `## References` 解析条目。

    综述专用转换提示词要求每条参考文献单独成段，并以 `[n]` 开头；这里按
    block 解析并在 block 内按 `[n]` 切分。作者-年份体系的条目没有数字编号，
    会保留为无编号条目，供后续 LLM/候选匹配使用。
    """

    entries: list[dict[str, str]] = []
    seen_numbers: set[str] = set()
    for section in parsed.sections:
        heading = (section.heading or "").casefold()
        if not any(marker in heading for marker in REFERENCE_HEADING_MARKERS):
            continue
        for block in section.blocks:
            matches = list(REFERENCE_ENTRY_RE.finditer(block.text))
            if matches:
                for index, match in enumerate(matches):
                    end = matches[index + 1].start() if index + 1 < len(matches) else len(block.text)
                    entry = block.text[match.start() : end].strip()
                    number = str(match.group(1))
                    if number in seen_numbers:
                        continue
                    seen_numbers.add(number)
                    entries.append(
                        {
                            "ref_number": number,
                            "ref_key": number,
                            "text": entry,
                            "doi": extract_doi(entry),
                            "block_id": block.block_id,
                        }
                    )
            else:
                entry = block.text.strip()
                if not entry:
                    continue
                entry_index = len(entries) + 1
                entries.append(
                    {
                        "ref_number": "",
                        "ref_key": f"entry{entry_index}",
                        "text": entry,
                        "doi": extract_doi(entry),
                        "block_id": block.block_id,
                    }
                )
    return entries


def extract_citation_numbers(text: str) -> list[int]:
    """展开正文中的数字引用标记，如 `[12]`、`[1–3]`、`[1, 2]`。"""

    numbers: set[int] = set()
    for match in CITATION_RE.finditer(text or ""):
        for part in re.split(r"\s*,\s*", match.group(1)):
            interval = re.split(r"\s*[–—−-]\s*", part)
            if len(interval) == 1:
                if interval[0].isdigit():
                    numbers.add(int(interval[0]))
            elif len(interval) == 2 and all(value.isdigit() for value in interval):
                start, end = int(interval[0]), int(interval[1])
                if start <= end and end - start <= 500:
                    numbers.update(range(start, end + 1))
    return sorted(numbers)
