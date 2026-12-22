"""The one canonical chapter tree + block vocabulary shared by all layers.

The upstream Markdown parser already creates explicit ``parent_id``/``children``
links.  This module serialises that hierarchy into the data structure consumed
by chunk indexing, database evidence alignment, and navigation.  Navigation
must import this module instead of building a parallel tree of its own.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .markdown_parser import ParsedDocument, parse_markdown

TREE_SCHEMA_VERSION = "kb-tree-1"
_TREE_CODE_FILES = ("markdown_parser.py", "tree.py")


def traceability_digest(traceability: dict[str, Any] | None) -> str:
    if traceability is None:
        return ""
    payload = json.dumps(traceability, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_digest(canonical: dict[str, Any] | None) -> str:
    if not canonical:
        return ""
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_block_id(section_id: str, local_block_id: str) -> str:
    """Return the global evidence id, e.g. ``s3:b2`` (same as the database layer)."""

    return f"{section_id}:{local_block_id}"


def validate_tree(nodes: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    """Deterministic integrity check for the canonical tree (no semantics)."""

    by_node: dict[str, dict[str, Any]] = {}
    for node in nodes:
        node_id = str(node.get("node_id") or "")
        if not node_id or node_id in by_node:
            raise ValueError(f"章节树 node_id 为空或重复：{node_id!r}")
        by_node[node_id] = node
    by_block: dict[str, dict[str, Any]] = {}
    for block in blocks:
        block_id = str(block.get("block_id") or "")
        if not block_id or block_id in by_block:
            raise ValueError(f"章节树 block_id 为空或重复：{block_id!r}")
        by_block[block_id] = block
    assigned: set[str] = set()
    for node_id, node in by_node.items():
        parent_id = node.get("parent_id")
        if parent_id is not None:
            parent = by_node.get(str(parent_id))
            if parent is None:
                raise ValueError(f"节点 {node_id} 的 parent_id 不存在：{parent_id!r}")
            if node_id not in (parent.get("children") or []):
                raise ValueError(f"父子关系不对称：{parent_id} 的 children 不含 {node_id}")
        for child_id in node.get("children") or []:
            child = by_node.get(str(child_id))
            if child is None:
                raise ValueError(f"节点 {node_id} 的 child 不存在：{child_id!r}")
            if child.get("parent_id") != node_id:
                raise ValueError(f"父子关系不对称：{child_id} 的 parent_id 不是 {node_id}")
        for block_id in node.get("block_ids") or []:
            block = by_block.get(str(block_id))
            if block is None:
                raise ValueError(f"节点 {node_id} 引用了不存在的 block：{block_id!r}")
            if block.get("node_id") != node_id:
                raise ValueError(f"block {block_id} 的 node_id 与所属节点 {node_id} 不一致")
            if block_id in assigned:
                raise ValueError(f"block {block_id} 被多个节点重复挂载")
            assigned.add(str(block_id))
    if assigned != set(by_block):
        raise ValueError("存在未挂到任何节点的 block，或节点块号与块清单不一致")


def build_tree_from_parsed(parsed: ParsedDocument) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(title, nodes, blocks)`` from an already parsed document.

    Nodes keep *direct* block ids only.  Children are explicit and parents with
    no direct blocks are retained as routing nodes.  Use ``subtree_block_ids``
    when a caller needs the aggregated evidence range of a subtree.
    """

    nodes: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for section in parsed.sections:
        section_id = str(section.section_id or "").strip()
        if not section_id:
            raise ValueError("解析结果缺少 section_id")
        node = {
            "node_id": section_id,
            "parent_id": section.parent_id,
            "children": list(section.children),
            "heading": str(section.heading or "").strip(),
            "level": int(section.level),
            "path": [str(part) for part in (section.path or [])],
            "block_ids": [],
            "gist": "",
            "keywords": [],
            "order_index": len(nodes),
        }
        nodes.append(node)
        for local in getattr(section, "blocks", []):
            block_id = canonical_block_id(section_id, str(local.block_id))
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
    validate_tree(nodes, blocks)
    return str(parsed.title or "").strip(), nodes, blocks


def build_tree(main_text: str, fallback_title: str = "") -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Markdown and return the canonical shared chapter tree."""

    return build_tree_from_parsed(parse_markdown(main_text, fallback_title=fallback_title))


def tree_code_version() -> str:
    """Hash parser + tree code; changes invalidate persisted tree artifacts."""

    digest = hashlib.sha256()
    kb_dir = Path(__file__).resolve().parent
    for name in _TREE_CODE_FILES:
        digest.update(name.encode("utf-8"))
        digest.update((kb_dir / name).read_bytes())
    return digest.hexdigest()[:12]


def build_tree_artifact(
    doc_id: str,
    source_path: str | Path,
    *,
    traceability: dict[str, Any] | None = None,
    canonical: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, persistent canonical-tree artifact for one main text.

    No LLM is called.  The artifact is owned by the chunking layer and is the
    only tree that navigation is allowed to read.
    """

    source = Path(source_path).expanduser().resolve()
    raw_bytes = source.read_bytes()
    text = raw_bytes.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    title, nodes, blocks = build_tree(text, fallback_title=doc_id)
    if canonical is not None:
        canonical_title = " ".join(str(canonical.get("title") or "").split()).strip()
        canonical_doi = str(canonical.get("doi") or "").strip()
        if not canonical_title or not canonical_doi:
            raise ValueError("canonical 元数据必须同时含非空 title 与 doi")
        title = canonical_title
    meta = {
        "doc_id": str(doc_id),
        "title": title,
        "source_path": str(source),
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_chars": len(text),
        "code_version": tree_code_version(),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if traceability is not None:
        meta["traceability_sha256"] = traceability_digest(traceability)
    if canonical is not None:
        meta["doi"] = canonical_doi
        meta["title_source"] = "filename"
        if canonical.get("source_filename"):
            meta["source_filename"] = str(canonical["source_filename"])
        meta["canonical_sha256"] = canonical_digest(canonical)
    artifact: dict[str, Any] = {
        "schema_version": TREE_SCHEMA_VERSION,
        "meta": meta,
        "tree": {"title": title, "nodes": nodes},
        "blocks": blocks,
    }
    if traceability is not None:
        artifact["traceability"] = traceability
    validate_tree_artifact(artifact)
    return artifact


def validate_tree_artifact(artifact: dict[str, Any]) -> None:
    """Reject malformed, old-schema or structurally inconsistent tree artifacts."""

    if not isinstance(artifact, dict):
        raise ValueError("章节树产物不是 JSON 对象")
    if artifact.get("schema_version") != TREE_SCHEMA_VERSION:
        raise ValueError(
            f"章节树产物 schema 不匹配：{artifact.get('schema_version')!r}，当前为 {TREE_SCHEMA_VERSION!r}"
        )
    meta = artifact.get("meta")
    tree = artifact.get("tree")
    if not isinstance(meta, dict) or not isinstance(tree, dict):
        raise ValueError("章节树产物缺少 meta 或 tree")
    if not meta.get("doc_id") or not meta.get("source_sha256") or not meta.get("code_version"):
        raise ValueError("章节树产物缺少 doc_id/source_sha256/code_version")
    if meta.get("code_version") != tree_code_version():
        raise ValueError("章节树产物代码版本与当前切块层不一致，请重新运行 kb tree")
    nodes = tree.get("nodes")
    blocks = artifact.get("blocks")
    if not isinstance(nodes, list) or not isinstance(blocks, list) or not nodes:
        raise ValueError("章节树产物缺少 nodes/blocks")
    validate_tree(nodes, blocks)
    traceability = artifact.get("traceability")
    if traceability is not None:
        if not isinstance(traceability, dict):
            raise ValueError("章节树产物的 traceability 必须是对象")
        if "references" in traceability and not isinstance(traceability["references"], dict):
            raise ValueError("章节树产物的 traceability.references 必须是对象")


def write_tree_artifact(
    tree_dir: str | Path,
    doc_id: str,
    source_path: str | Path,
    *,
    force: bool = False,
    traceability: dict[str, Any] | None = None,
    canonical: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path, bool]:
    """Write ``<tree_dir>/<doc_id>.json`` atomically; reuse if hash+code match."""

    doc_id = str(doc_id).strip()
    if not doc_id or any(char in doc_id for char in "/\\") or doc_id in {".", ".."}:
        raise ValueError(f"非法 doc_id：{doc_id!r}")
    target_dir = Path(tree_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{doc_id}.json"
    source = Path(source_path).expanduser().resolve()
    raw_bytes = source.read_bytes()
    expected_trace = traceability_digest(traceability)
    expected_canonical = canonical_digest(canonical)
    existing = None
    if target.is_file() and not force:
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            validate_tree_artifact(existing)
            meta = existing["meta"]
            if (
                meta.get("doc_id") == doc_id
                and meta.get("source_sha256") == hashlib.sha256(raw_bytes).hexdigest()
                and meta.get("traceability_sha256", "") == expected_trace
                and meta.get("canonical_sha256", "") == expected_canonical
            ):
                return existing, target, False
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            existing = None
    artifact = build_tree_artifact(doc_id, source, traceability=traceability, canonical=canonical)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return artifact, target, True


def node_map(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(node["node_id"]): node for node in nodes}


def block_map(blocks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(block["block_id"]): block for block in blocks}


def tree_indent(node: dict[str, Any]) -> int:
    """Display indentation derived from the actual parent chain (not just level)."""

    level = max(0, int(node.get("level") or 1) - 2)
    if node.get("parent_id") is None:
        return 0
    return level


def ancestor_node_ids(nodes_by_id: dict[str, dict[str, Any]], node_id: str) -> list[str]:
    """Return ancestors nearest-first; relation uses the explicit parent links."""

    result: list[str] = []
    seen: set[str] = set()
    current = nodes_by_id.get(node_id)
    while current is not None:
        parent_id = current.get("parent_id")
        if not parent_id or parent_id in seen or parent_id not in nodes_by_id:
            break
        seen.add(parent_id)
        result.append(parent_id)
        current = nodes_by_id[parent_id]
    return result


def descendant_node_ids(nodes_by_id: dict[str, dict[str, Any]], node_id: str) -> list[str]:
    """Return descendants in pre-order, excluding ``node_id`` itself."""

    result: list[str] = []
    seen: set[str] = set()
    stack = list(reversed(nodes_by_id.get(node_id, {}).get("children") or []))
    while stack:
        child_id = stack.pop()
        if child_id in seen or child_id not in nodes_by_id:
            continue
        seen.add(child_id)
        result.append(child_id)
        stack.extend(reversed(nodes_by_id[child_id].get("children") or []))
    return result


def subtree_block_ids(nodes_by_id: dict[str, dict[str, Any]], node_id: str) -> list[str]:
    """Return direct + descendant block ids in document order."""

    result: list[str] = []
    for current in [node_id, *descendant_node_ids(nodes_by_id, node_id)]:
        result.extend(nodes_by_id.get(current, {}).get("block_ids") or [])
    return result


__all__ = [
    "TREE_SCHEMA_VERSION",
    "ancestor_node_ids",
    "block_map",
    "build_tree",
    "build_tree_artifact",
    "build_tree_from_parsed",
    "canonical_block_id",
    "descendant_node_ids",
    "node_map",
    "subtree_block_ids",
    "tree_code_version",
    "traceability_digest",
    "tree_indent",
    "validate_tree",
    "validate_tree_artifact",
    "write_tree_artifact",
]
