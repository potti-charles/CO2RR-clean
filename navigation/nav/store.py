"""Navigation store: semantic overlay + read-only access to the canonical tree.

Navigation outputs no longer contain a second copy of the chapter tree or its
blocks.  The canonical tree is produced and persisted by the chunking layer
(``kb tree``); navigation only stores guidance and per-node gist/keywords.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .bridge import validate_tree_artifact
from .config import DEFAULT_TREE_DIR, SCHEMA_VERSION


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{what}无法读取：{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{what}不是 JSON 对象：{path}")
    return data


def load_overlay(out_dir: str | Path, doc_id: str) -> dict[str, Any]:
    path = Path(out_dir).expanduser().resolve() / "docs" / f"{doc_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到导航标注：{path}")
    overlay = _read_json(path, "导航标注")
    if overlay.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            f"导航标注 schema 版本不匹配：{path}（{overlay.get('schema_version')!r}，当前 {SCHEMA_VERSION!r}）；"
            "请用新的导航 build 重新生成（它需要切块层的共享树产物）。"
        )
    if "tree" in overlay or "blocks" in overlay:
        raise RuntimeError(f"导航标注不应再保存整棵树/块副本：{path}；请用新的导航 build 重建。")
    return overlay


def resolve_tree_dir(overlay: dict[str, Any], tree_dir: str | Path | None = None) -> Path:
    if tree_dir is not None:
        return Path(tree_dir).expanduser().resolve()
    stored = (overlay.get("meta") or {}).get("tree_dir")
    if stored:
        return Path(str(stored)).expanduser().resolve()
    return DEFAULT_TREE_DIR.expanduser().resolve()


def load_tree_artifact(tree_dir: str | Path, doc_id: str) -> dict[str, Any]:
    path = Path(tree_dir).expanduser().resolve() / f"{doc_id}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少切块层的共享章节树产物：{path}；请先在切块层运行 "
            f"`python -m kb tree --input <主文> --out <切块层out> --doc-id {doc_id}`"
        )
    artifact = _read_json(path, "共享章节树产物")
    try:
        validate_tree_artifact(artifact)
    except ValueError as exc:
        raise RuntimeError(f"共享章节树产物无效（{path}）：{exc}") from exc
    if str((artifact.get("meta") or {}).get("doc_id") or "") != doc_id:
        raise RuntimeError(
            f"共享章节树产物的 doc_id 不匹配：{path} 中是 {(artifact.get('meta') or {}).get('doc_id')!r}，需要 {doc_id!r}"
        )
    return artifact


def compose_document(overlay: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    """Merge read-only canonical tree with navigation annotations into a view."""

    meta = overlay.get("meta") or {}
    artifact_meta = artifact.get("meta") or {}
    if meta.get("tree_source_sha256") != artifact_meta.get("source_sha256"):
        raise RuntimeError("导航标注与共享章节树产物的来源哈希不一致；请重建导航标注")
    if meta.get("tree_code_version") != artifact_meta.get("code_version"):
        raise RuntimeError("导航标注对应的共享树代码版本已变化；请重建导航标注")
    nodes = copy.deepcopy((artifact.get("tree") or {}).get("nodes") or [])
    annotations = overlay.get("node_annotations") or {}
    if not isinstance(annotations, dict):
        raise RuntimeError("导航标注的 node_annotations 必须是按 node_id 索引的对象")
    known_ids = {str(node.get("node_id") or "") for node in nodes}
    unknown = sorted(set(annotations) - known_ids)
    if unknown:
        raise RuntimeError(f"导航标注引用了共享树中不存在的节点：{unknown[:5]}")
    for node in nodes:
        annotation = annotations.get(node.get("node_id")) or {}
        node["gist"] = str(annotation.get("gist") or "")
        node["keywords"] = list(annotation.get("keywords") or [])
    return {
        "schema_version": overlay.get("schema_version"),
        "meta": meta,
        "guidance": overlay.get("guidance") or {},
        "guidance_review": copy.deepcopy(overlay.get("guidance_review")),
        "node_annotations": copy.deepcopy(annotations),
        "node_reviews": copy.deepcopy(overlay.get("node_reviews")),
        "traceability": copy.deepcopy(artifact.get("traceability")),
        "tree": {
            "title": (artifact.get("tree") or {}).get("title") or artifact_meta.get("title") or "",
            "nodes": nodes,
        },
        "blocks": copy.deepcopy(artifact.get("blocks") or []),
    }


def load_doc(out_dir: str | Path, doc_id: str, tree_dir: str | Path | None = None) -> dict[str, Any]:
    overlay = load_overlay(out_dir, doc_id)
    effective_tree_dir = resolve_tree_dir(overlay, tree_dir)
    artifact = load_tree_artifact(effective_tree_dir, doc_id)
    return compose_document(overlay, artifact)
