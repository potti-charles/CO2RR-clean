"""复用 chunk_tree 的 Markdown 解析器，建立 block 与图表引用的证据包。

不重复实现章节/段落/表格拆分；只补“正文引用 → 图表 block”的关联。
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
_PARSER_MODULE: Any = None

ANCHOR_RE = re.compile(r'<a\s+id="([^"]+)"', re.IGNORECASE)
LINK_RE = re.compile(r"\]\(#([^)]+)\)")
METHOD_SECTION_WORDS = ("method", "experimental", "materials and methods")
METHOD_CONDITION_WORDS = (
    "electrolyte",
    "khco3",
    "koh",
    "co2",
    "rhe",
    "potential",
    "current density",
    "flow",
    "mea",
    "membrane",
    "temperature",
    "pressure",
    "loading",
    "catalyst ink",
)


def _parser_candidates() -> list[Path]:
    candidates: list[Path] = []
    configured = os.getenv("CO2RR_IMPROVEMENT1_DIR")
    if configured:
        candidates.append(Path(configured) / "kb" / "markdown_parser.py")
    candidates.append(PROJECT_ROOT / "chunk_tree" / "kb" / "markdown_parser.py")
    candidates.append(ROOT / "kb" / "markdown_parser.py")
    return candidates


def load_markdown_parser() -> Any:
    global _PARSER_MODULE
    if _PARSER_MODULE is not None:
        return _PARSER_MODULE
    errors = []
    for path in _parser_candidates():
        if not path.is_file():
            errors.append(f"不存在：{path}")
            continue
        spec = importlib.util.spec_from_file_location(
            "_co2rr_improvement1_markdown_parser", path
        )
        if spec is None or spec.loader is None:
            errors.append(f"无法加载：{path}")
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _PARSER_MODULE = module
        return module
    raise FileNotFoundError(
        "找不到 chunk_tree/kb/markdown_parser.py；可设置 CO2RR_IMPROVEMENT1_DIR。\n"
        + "\n".join(errors)
    )


def parse_markdown(markdown: str, fallback_title: str = "") -> Any:
    parser = load_markdown_parser()
    return parser.parse_markdown(markdown, fallback_title=fallback_title)


def flatten_blocks(parsed: Any) -> list[dict[str, Any]]:
    """把各 section 的局部 block_id 变成文档内全局唯一的 ID。

    chunk_tree 的解析器在每个 section 内都从 b1 开始编号，因此必须加 section 前缀，
    否则证据 block_id 会跨小节冲突。
    """
    blocks: list[dict[str, Any]] = []
    for section in parsed.sections:
        for block in section.blocks:
            anchor_match = ANCHOR_RE.search(block.text)
            block_id = f"{section.section_id}:{block.block_id}"
            blocks.append(
                {
                    "doc_id": "",
                    "block_id": block_id,
                    "local_block_id": block.block_id,
                    "kind": block.kind,
                    "section_id": section.section_id,
                    "section_path": list(section.path),
                    "text": block.text,
                    "anchor": anchor_match.group(1) if anchor_match else "",
                    "references": sorted(set(LINK_RE.findall(block.text))),
                }
            )
    return blocks


def profile_context(
    parsed: Any, *, preview_chars: int = 400, max_chars: int = 24000
) -> str:
    lines: list[str] = []
    for section in parsed.sections:
        path = " > ".join(section.path) if section.path else (section.heading or "(preamble)")
        text = " ".join(section.text.split())
        preview = text[:preview_chars] + ("…" if len(text) > preview_chars else "")
        lines.append(f"- {path}: {preview or '(无直接正文)'}")
    return "\n".join(lines)[:max_chars]


def _batch_blocks(blocks: list[dict[str, Any]], max_chars: int) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for block in blocks:
        length = len(block["text"])
        if current and size + length > max_chars:
            batches.append(current)
            current = []
            size = 0
        current.append(block)
        size += length
    if current:
        batches.append(current)
    return batches


def _methods_context(
    all_blocks: list[dict[str, Any]],
    *,
    current_section_id: str,
    max_chars: int = 6000,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used = 0
    for block in all_blocks:
        section_text = " ".join(block.get("section_path") or []).lower()
        if block.get("section_id") == current_section_id:
            continue
        if not any(word in section_text for word in METHOD_SECTION_WORDS):
            continue
        text_lower = block.get("text", "").lower()
        if not any(word in text_lower for word in METHOD_CONDITION_WORDS):
            continue
        if used + len(block["text"]) > max_chars:
            break
        selected.append(block)
        used += len(block["text"])
    return selected


def build_packets(
    parsed: Any,
    *,
    max_chars: int = 30000,
    methods_char_limit: int = 6000,
) -> list[dict[str, Any]]:
    all_blocks = flatten_blocks(parsed)
    by_id = {block["block_id"]: block for block in all_blocks}
    anchor_blocks: dict[str, list[dict[str, Any]]] = {}
    referencing_blocks: dict[str, list[dict[str, Any]]] = {}
    for block in all_blocks:
        if block.get("anchor"):
            anchor_blocks.setdefault(block["anchor"], []).append(block)
        for anchor in block.get("references", []):
            referencing_blocks.setdefault(anchor, []).append(block)

    packets: list[dict[str, Any]] = []
    for section in parsed.sections:
        section_blocks = [
            block for block in all_blocks if block["section_id"] == section.section_id
        ]
        if not section_blocks:
            continue
        batches = _batch_blocks(section_blocks, max_chars)
        for batch_index, batch in enumerate(batches, start=1):
            batch_ids = {block["block_id"] for block in batch}
            attached: list[dict[str, Any]] = []
            attached_ids: set[str] = set()
            for block in batch:
                for anchor in block.get("references", []):
                    for target in anchor_blocks.get(anchor, []):
                        if target["block_id"] not in batch_ids and target["block_id"] not in attached_ids:
                            attached_ids.add(target["block_id"])
                            attached.append({**target, "attached_reason": "referenced_anchor"})
                if block.get("anchor"):
                    for source in referencing_blocks.get(block["anchor"], []):
                        if source["block_id"] not in batch_ids and source["block_id"] not in attached_ids:
                            attached_ids.add(source["block_id"])
                            attached.append({**source, "attached_reason": "referencing_text"})
            packets.append(
                {
                    "section_id": section.section_id,
                    "heading": section.heading,
                    "path": list(section.path),
                    "batch_index": batch_index,
                    "batch_count": len(batches),
                    "blocks": batch,
                    "attached_blocks": attached,
                    "methods_context": _methods_context(
                        all_blocks,
                        current_section_id=section.section_id,
                        max_chars=methods_char_limit,
                    ),
                }
            )
    return packets


def render_block(block: dict[str, Any]) -> str:
    references = block.get("references") or []
    ref_text = f" references={references}" if references else ""
    return (
        f"[{block.get('block_id')}] kind={block.get('kind')} "
        f"anchor={block.get('anchor') or ''}{ref_text}\n{block.get('text', '')}"
    )


def render_packet(packet: dict[str, Any]) -> str:
    lines = [
        f"当前小节：{' > '.join(packet.get('path') or [])}",
        f"本批：{packet.get('batch_index')}/{packet.get('batch_count')}",
        "",
        "=== 本批 block ===",
    ]
    lines.extend(render_block(block) for block in packet.get("blocks", []))
    if packet.get("attached_blocks"):
        lines.append("")
        lines.append("=== 图表引用/被引用上下文 ===")
        lines.extend(
            f"(附带原因：{block.get('attached_reason', '')})\n" + render_block(block)
            for block in packet["attached_blocks"]
        )
    if packet.get("methods_context"):
        lines.append("")
        lines.append("=== Methods 条件上下文（仅作条件判断，不代表当前数据点）===")
        lines.extend(render_block(block) for block in packet["methods_context"])
    return "\n\n".join(lines)
