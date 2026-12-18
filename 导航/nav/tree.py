"""Chapter tree over the upstream 改进1 Markdown parser.

The upstream parser returns a flat ordered list of sections with heading level,
path, and section-local blocks (``b1..`` per section). Here we:

- build explicit parent/child links for the chapter tree;
- make block IDs globally unique (``<section_id>::bN``);
- keep node order for display and later tree routing.
"""

from __future__ import annotations

from .bridge import parse_markdown


def build_tree(main_text: str, fallback_title: str = "") -> tuple[str, list[dict], list[dict]]:
    """Return ``(title, nodes, blocks)``.

    Nodes contain ``node_id``, ``parent_id``, ``children``, ``heading``,
    ``level``, ``path``, ``block_ids`` and placeholders for ``gist``/``keywords``.
    Block IDs are global within this document, because 改进1's parser numbers
    blocks per section.
    """
    parsed = parse_markdown(main_text, fallback_title=fallback_title)
    title = (getattr(parsed, "title", "") or fallback_title or "").strip()

    nodes: list[dict] = []
    blocks: list[dict] = []
    by_id: dict[str, dict] = {}
    stack: list[tuple[int, str]] = []

    for section in parsed.sections:
        section_id = str(section.section_id or "").strip()
        if not section_id:
            raise ValueError("解析结果缺少 section_id")
        heading = str(section.heading or "").strip()
        is_preamble = heading == "(preamble)" and section.level == 1

        parent_id: str | None = None
        if not is_preamble:
            while stack and stack[-1][0] >= int(section.level):
                stack.pop()
            if stack:
                parent_id = stack[-1][1]

        node = {
            "node_id": section_id,
            "parent_id": parent_id,
            "children": [],
            "heading": heading,
            "level": int(section.level),
            "path": [str(part) for part in (section.path or [])],
            "block_ids": [],
            "gist": "",
            "keywords": [],
            "order_index": len(nodes),
        }
        nodes.append(node)
        by_id[section_id] = node
        if parent_id is not None:
            by_id[parent_id]["children"].append(section_id)

        for local in getattr(section, "blocks", []):
            block_id = f"{section_id}::{local.block_id}"
            block = {
                "block_id": block_id,
                "node_id": section_id,
                "local_id": str(local.block_id),
                "kind": str(local.kind),
                "text": str(local.text),
                "order_index": len(blocks),
            }
            blocks.append(block)
            node["block_ids"].append(block_id)

        if not is_preamble:
            stack.append((int(section.level), section_id))

    return title, nodes, blocks


def node_map(nodes: list[dict]) -> dict[str, dict]:
    return {node["node_id"]: node for node in nodes}


def block_map(blocks: list[dict]) -> dict[str, dict]:
    return {block["block_id"]: block for block in blocks}


def tree_indent(node: dict) -> int:
    """Display indentation derived from the actual parent chain (not just level)."""
    level = max(0, int(node.get("level") or 1) - 2)
    if node.get("parent_id") is None:
        return 0
    return level
