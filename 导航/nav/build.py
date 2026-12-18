"""Offline build: main markdown -> guidance summary + chapter-node briefs.

All semantic work (guidance摘要 / 节点浓缩) is sent to the injected LLM client
(normally DeepSeek via 改进1/kb/llm.py). This module only does deterministic
chunking, JSON-schema validation, file layout and bookkeeping.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import prompts
from .config import SCHEMA_VERSION
from .llm import call_json
from .textseg import extract_main_text, sha256_bytes, sha256_text
from .tree import block_map, build_tree

GUIDANCE_FIELDS = ("problem", "approach", "key_results", "discussion", "boundary")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dedupe_keywords(value: Any, *, nonempty: bool = True) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("keywords 必须是 JSON 数组")
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    if nonempty and not result:
        raise ValueError("keywords 为空")
    return result


def validate_guidance(obj: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in GUIDANCE_FIELDS:
        value = obj.get(field)
        if not isinstance(value, str) or not value.strip():
            if field == "boundary":
                value = "主文未明确说明。"
            else:
                raise ValueError(f"指导性摘要字段缺失或为空：{field}")
        result[field] = value.strip()
    result["keywords"] = _dedupe_keywords(obj.get("keywords"))
    return result


def validate_part_notes(obj: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in GUIDANCE_FIELDS:
        value = obj.get(field)
        result[field] = value.strip() if isinstance(value, str) else ""
    result["keywords"] = _dedupe_keywords(obj.get("keywords"), nonempty=False)
    return result


def validate_brief(obj: dict[str, Any]) -> dict[str, Any]:
    gist = obj.get("gist")
    if not isinstance(gist, str) or not gist.strip():
        raise ValueError("节点浓缩缺少 gist")
    return {"gist": gist.strip(), "keywords": _dedupe_keywords(obj.get("keywords", []))}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _text_windows(nodes: list[dict], blocks_by_id: dict[str, dict], max_chars: int) -> list[str]:
    """按章节树/block 顺序把主文切成不超过 max_chars 的阅读窗口。"""
    if max_chars < 500:
        raise ValueError("max_summary_chars 至少应为 500")
    windows: list[str] = []
    buffer: list[str] = []
    length = 0

    def flush() -> None:
        nonlocal buffer, length
        if buffer:
            windows.append("".join(buffer))
            buffer = []
            length = 0

    for node in nodes:
        path = " > ".join(node.get("path") or [node.get("heading", "")])
        for block_id in node.get("block_ids") or []:
            block = blocks_by_id[block_id]
            chunk = (
                f"### 章节：{path}\n"
                f"[{block_id} | {block.get('kind', '')}]\n"
                f"{block.get('text', '')}\n\n"
            )
            if len(chunk) > max_chars:
                flush()
                # 极长单块：按字符硬切；仅用于长文兜底，不改变原文。
                for start in range(0, len(chunk), max_chars):
                    windows.append(chunk[start : start + max_chars])
                continue
            if buffer and length + len(chunk) > max_chars:
                flush()
            buffer.append(chunk)
            length += len(chunk)
    flush()
    return windows


def _guidance_for(client: Any, *, title: str, main_text: str, nodes: list[dict],
                  blocks: list[dict], max_chars: int, max_tokens: int) -> dict[str, Any]:
    if len(main_text) <= max_chars:
        prompt = prompts.render("guidance_summary", TITLE=title, MAIN_TEXT=main_text)
        return validate_guidance(call_json(client, prompt, max_tokens=max_tokens))

    blocks_by_id = block_map(blocks)
    windows = _text_windows(nodes, blocks_by_id, max_chars)
    if not windows:
        raise ValueError("长文切分后没有阅读窗口")
    notes: list[dict[str, Any]] = []
    for number, window in enumerate(windows, start=1):
        prompt = prompts.render("part_notes", TITLE=title, PART_TEXT=window)
        note = validate_part_notes(call_json(client, prompt, max_tokens=max_tokens))
        note["part"] = number
        notes.append(note)
    merge_prompt = prompts.render(
        "guidance_merge",
        TITLE=title,
        NOTES=json.dumps(notes, ensure_ascii=False, indent=2),
    )
    return validate_guidance(call_json(client, merge_prompt, max_tokens=max_tokens))


def build_one(
    doc_id: str,
    path: str | Path,
    client: Any,
    *,
    model_name: str,
    max_tokens: int = 8192,
    max_summary_chars: int = 260000,
) -> dict[str, Any]:
    source_path = Path(path).expanduser().resolve()
    raw_bytes = source_path.read_bytes()
    markdown = raw_bytes.decode("utf-8-sig")
    main = extract_main_text(markdown)
    if len(main.text.strip()) < 200:
        raise ValueError(f"截断后的主文过短，拒绝摘要：{source_path}")

    title, nodes, blocks = build_tree(main.text, fallback_title=doc_id)
    if not title:
        title = doc_id
    if not nodes or not blocks:
        raise ValueError(f"没有解析出章节或 block：{source_path}")

    blocks_by_id = block_map(blocks)
    guidance = _guidance_for(
        client,
        title=title,
        main_text=main.text,
        nodes=nodes,
        blocks=blocks,
        max_chars=max_summary_chars,
        max_tokens=max_tokens,
    )

    for node in nodes:
        if not node["block_ids"]:
            continue  # 容器章节没有直接正文；其子节各有自己的 node brief
        node_text = "\n\n".join(blocks_by_id[bid]["text"] for bid in node["block_ids"])
        prompt = prompts.render(
            "section_brief",
            TITLE=title,
            SECTION_PATH=" > ".join(node.get("path") or [node.get("heading", "")]),
            SECTION_TEXT=node_text,
        )
        brief = validate_brief(call_json(client, prompt, max_tokens=max_tokens))
        node["gist"] = brief["gist"]
        node["keywords"] = brief["keywords"]

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "doc_id": doc_id,
            "title": title,
            "source_path": str(source_path),
            "source_sha256": sha256_bytes(raw_bytes),
            "main_sha256": sha256_text(main.text),
            "main_chars": len(main.text),
            **main.as_meta(),
            "model": model_name,
            "prompt_version": prompts.prompt_version(),
            "built_at": _now(),
        },
        "guidance": guidance,
        "tree": {"title": title, "nodes": nodes},
        "blocks": blocks,
    }


def _existing_matches(existing: Any, *, source_sha: str, model_name: str) -> bool:
    if not isinstance(existing, dict):
        return False
    meta = existing.get("meta") or {}
    return (
        existing.get("schema_version") == SCHEMA_VERSION
        and meta.get("source_sha256") == source_sha
        and meta.get("model") == model_name
        and meta.get("prompt_version") == prompts.prompt_version()
    )


def build_documents(
    plans: list[tuple[str, Path]],
    out_dir: str | Path,
    client: Any,
    *,
    model_name: str,
    max_tokens: int = 8192,
    max_summary_chars: int = 260000,
    force: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Build docs for ``plans``; errors are isolated per document."""
    from .index import build_index

    out = Path(out_dir).expanduser().resolve()
    docs_dir = out / "docs"
    failures_dir = out / "failures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)

    started = _now()
    built: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, Any]] = []

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    for doc_id, path in plans:
        target = docs_dir / f"{doc_id}.json"
        existing = None
        if target.is_file():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
        try:
            source_sha = sha256_bytes(Path(path).read_bytes())
            if not force and existing is not None and _existing_matches(existing, source_sha=source_sha, model_name=model_name):
                skipped.append(doc_id)
                say(f"[skip] {doc_id}  （source/model/prompt 未变，复用已有结果）")
                continue
            say(f"[build] {doc_id}  <- {path}")
            doc = build_one(
                doc_id,
                path,
                client,
                model_name=model_name,
                max_tokens=max_tokens,
                max_summary_chars=max_summary_chars,
            )
            _write_json(target, doc)
            built.append(doc_id)
            (failures_dir / f"{doc_id}.json").unlink(missing_ok=True)
            say(f"[ok] {doc_id}  nodes={len(doc['tree']['nodes'])} blocks={len(doc['blocks'])}")
        except Exception as exc:  # isolate one bad document
            error = {
                "doc_id": doc_id,
                "source_path": str(path),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "at": _now(),
            }
            _write_json(failures_dir / f"{doc_id}.json", error)
            failed.append({"doc_id": doc_id, "error_type": type(exc).__name__, "error": str(exc)})
            say(f"[fail] {doc_id}: {type(exc).__name__}: {exc}")

    index_summary = None
    if any(docs_dir.glob("*.json")):
        index_summary = build_index(out)
    else:
        say("[index] 没有成功文档，未建立索引")

    summary = {
        "started_at": started,
        "completed_at": _now(),
        "out_dir": str(out),
        "model": model_name,
        "prompt_version": prompts.prompt_version(),
        "built": built,
        "skipped": skipped,
        "failed": failed,
        "index": index_summary,
    }
    _write_json(out / "manifest.json", summary)
    return summary
