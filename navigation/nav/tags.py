"""Simple positive tag labels for navigation.

One AI call per document, reading only the title, original abstract and the
guidance summary.  The model returns ``hits`` and ``maybe`` tags from the
hard-filter taxonomy.  There is no absent state, no quote requirement, no
review pass and no derived tag: a tag that was not returned is simply not a hit.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import prompts
from .labels import load_taxonomy
from .llm import call_json
from .needs import definition_sha, filter_label_catalog

SCHEMA_VERSION = "nav-tag-hits-1"
PROMPT_NAME = "tag_hits"
TAGS_DIRNAME = "tags"
TAG_STATES = ("hit", "maybe")

_GUIDANCE_FIELDS = (
    ("problem", "研究对象与问题"),
    ("approach", "研究思路与方法"),
    ("key_results", "关键结果与条件"),
    ("discussion", "讨论"),
    ("outlook", "展望"),
    ("boundary", "边界与局限"),
    ("keywords", "关键词"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_text(text: Any) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def prompt_version() -> str:
    path = prompts.PROMPTS_DIR / f"{PROMPT_NAME}.txt"
    digest = hashlib.sha256()
    digest.update(PROMPT_NAME.encode("utf-8"))
    digest.update(b"\0")
    digest.update(path.read_bytes() if path.is_file() else b"")
    return digest.hexdigest()[:16]


def tag_catalog(taxonomy: dict[str, Any]) -> str:
    """The 41 hard-filter tags and their definitions."""

    return filter_label_catalog(taxonomy)


def allowed_tags(taxonomy: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map ``axis=value`` to (axis, value), in taxonomy order."""

    hard = taxonomy.get("hard_filter_axes") or {}
    out: dict[str, tuple[str, str]] = {}
    for axis, spec in (taxonomy.get("axes") or {}).items():
        allowed = hard.get(axis) or set()
        for value in (spec.get("labels") or {}):
            if value in allowed:
                out[f"{axis}={value}"] = (axis, value)
    return out


def _source_text(overlay: dict[str, Any], wos: dict[str, Any]) -> tuple[str, dict[str, str]]:
    meta = overlay.get("meta") or {}
    guidance = overlay.get("guidance") or {}
    title = str(wos.get("title") or meta.get("title") or "").strip()
    abstract = str(wos.get("abstract") or "").strip()
    lines = ["【标题】", title or "（无）", "", "【原文摘要】", abstract or "（无）", "", "【指导性摘要】"]
    for key, label in _GUIDANCE_FIELDS:
        value = guidance.get(key)
        if isinstance(value, list):
            value = "；".join(str(x) for x in value)
        value = str(value or "").strip()
        if value:
            lines.append(f"{label}：{value}")
    text = "\n".join(lines).strip()
    sha = {
        "title": _sha_text(title),
        "abstract": _sha_text(abstract),
        "guidance": _sha_text(json.dumps(guidance, ensure_ascii=False, sort_keys=True)),
    }
    return text, sha


def _resolve_tag(raw: Any, lookup: dict[tuple[str, str], tuple[str, str]], plain: dict[str, tuple[str, str]]) -> tuple[str, str] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if "=" in text:
        axis, value = text.split("=", 1)
        return lookup.get((axis.strip().casefold(), value.strip().casefold()))
    return plain.get(text.casefold())


def _normalize_tags(obj: Any, taxonomy: dict[str, Any]) -> tuple[list[str], list[str]]:
    if not isinstance(obj, dict):
        raise ValueError("标签输出不是 JSON 对象")
    if "hits" not in obj and "maybe" not in obj:
        raise ValueError("标签输出缺少 hits/maybe")
    allowed = allowed_tags(taxonomy)
    lookup = {(a.casefold(), v.casefold()): (a, v) for a, v in allowed.values()}
    plain_counts: dict[str, int] = {}
    for _axis, value in allowed.values():
        plain_counts[value.casefold()] = plain_counts.get(value.casefold(), 0) + 1
    plain = {
        value.casefold(): (axis, value)
        for _tag, (axis, value) in allowed.items()
        if plain_counts.get(value.casefold(), 0) == 1
    }

    def collect(raw: Any) -> list[tuple[str, str]]:
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            return []
        out: list[tuple[str, str]] = []
        for item in raw:
            pair = _resolve_tag(item, lookup, plain)
            if pair is not None and pair not in out:
                out.append(pair)
        return out

    hit_pairs = collect(obj.get("hits"))
    hit_set = set(hit_pairs)
    maybe_pairs = [p for p in collect(obj.get("maybe")) if p not in hit_set]
    hits = sorted(f"{a}={v}" for a, v in hit_pairs)
    maybe = sorted(f"{a}={v}" for a, v in maybe_pairs)
    return hits, maybe


def tags_path(out_dir: str | Path, doc_id: str) -> Path:
    return Path(out_dir).expanduser().resolve() / TAGS_DIRNAME / f"{doc_id}.json"


def load_tag_record(out_dir: str | Path, doc_id: str) -> dict[str, Any] | None:
    path = tags_path(out_dir, doc_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        return None
    return data


def record_fresh(
    record: dict[str, Any] | None,
    *,
    source_sha256: dict[str, str],
    model_name: str,
    taxonomy: dict[str, Any],
) -> bool:
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        return False
    if record.get("prompt_version") != prompt_version():
        return False
    if record.get("model") != model_name:
        return False
    if record.get("taxonomy_sha256") != taxonomy.get("sha256"):
        return False
    return record.get("source_sha256") == source_sha256


def label_document(
    out_dir: str | Path,
    doc_id: str,
    wos: dict[str, Any],
    *,
    client: Any,
    taxonomy: dict[str, Any] | None = None,
    catalog: str | None = None,
    max_tokens: int = 8192,
    force: bool = False,
) -> dict[str, Any]:
    """Return one document's positive tags, calling the model at most once."""

    out = Path(out_dir).expanduser().resolve()
    taxonomy = taxonomy or load_taxonomy()
    overlay_path = out / "docs" / f"{doc_id}.json"
    if not overlay_path.is_file():
        raise FileNotFoundError(f"缺少导航文档：{overlay_path}")
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    source_text, source_sha256 = _source_text(overlay, wos)
    model_name = str(getattr(client, "model", "") or (overlay.get("meta") or {}).get("model") or "")
    existing = load_tag_record(out, doc_id)
    if not force and record_fresh(existing, source_sha256=source_sha256, model_name=model_name, taxonomy=taxonomy):
        return {"status": "skipped", "doc_id": doc_id, "record": existing}

    prompt = prompts.render(
        PROMPT_NAME,
        SOURCE_TEXT=source_text,
        CATALOG=catalog or tag_catalog(taxonomy),
    )
    obj = call_json(client, prompt, max_tokens=max_tokens)
    hits, maybe = _normalize_tags(obj, taxonomy)
    record = {
        "schema_version": SCHEMA_VERSION,
        "doc_id": doc_id,
        "built_at": _now(),
        "model": model_name,
        "prompt_version": prompt_version(),
        "taxonomy_version": str(taxonomy.get("version") or ""),
        "taxonomy_sha256": str(taxonomy.get("sha256") or ""),
        "source_sha256": source_sha256,
        "hits": hits,
        "maybe": maybe,
    }
    target = tags_path(out, doc_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return {"status": "built", "doc_id": doc_id, "record": record}


def materialize_tag_rows(record: dict[str, Any] | None, taxonomy: dict[str, Any]) -> list[tuple[str, str, str, str, str, str, str]]:
    """Turn a simple tag record into doc_labels rows (only hits/maybe rows exist)."""

    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        return []
    if record.get("taxonomy_sha256") != taxonomy.get("sha256"):
        return []
    allowed = allowed_tags(taxonomy)
    doc_id = str(record.get("doc_id") or "")
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for state in TAG_STATES:
        record_key = "hits" if state == "hit" else "maybe"
        for tag_id in record.get(record_key) or []:
            pair = allowed.get(str(tag_id))
            if pair is None or pair in seen:
                continue
            seen.add(pair)
            axis, value = pair
            definition = taxonomy["axes"][axis]["labels"][value]
            rows.append((
                doc_id, axis, value, state, f"tag_{state}",
                definition_sha(definition), "",
            ))
    return rows
