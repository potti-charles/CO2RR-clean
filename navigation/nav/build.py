"""Offline build: main markdown -> guidance summary + chapter-node briefs.

All semantic work (guidance摘要 / 节点浓缩) is sent to the injected LLM client
(normally DeepSeek via chunk_tree/kb/llm.py). This module only does deterministic
chunking, JSON-schema validation, file layout and bookkeeping.
"""

from __future__ import annotations

import copy
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import prompts
from .config import DEFAULT_TREE_DIR, SCHEMA_VERSION
from .llm import call_json
from .quoteverify import normalize_for_quote_check
from .store import load_tree_artifact
from .textseg import extract_main_text, sha256_bytes, sha256_text
from .tree import block_map
from .verification import (
    BRIEF_REVIEW_FIELDS,
    GUIDANCE_REVIEW_FIELDS,
    SUMMARY_REVIEW_SCHEMA_VERSION,
    VERDICTS,
    annotation_sha,
    document_verification,
    guidance_sha,
)

GUIDANCE_FIELDS = ("problem", "approach", "key_results", "discussion", "outlook", "boundary")
GUIDANCE_EVIDENCE_REQUIRED = frozenset({"problem", "approach", "key_results", "discussion", "outlook"})
BRIEF_EVIDENCE_REQUIRED = frozenset({"gist"})
REVIEW_MIN_MAX_TOKENS = 16384
# Reviewer evidence can be long enough to exhaust 32k (observed on doc 6 of
# the test100 batch); the provider accepted 65536 for the conversion calls.
REVIEW_RETRY_MAX_TOKENS = 65536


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
            if field in {"boundary", "outlook"}:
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


def _blocks_text(blocks: list[dict[str, Any]]) -> str:
    if not blocks:
        return "（没有可用原文块；无法核对时应判 uncertain）"
    lines = []
    for block in blocks:
        lines.append(
            f"=== [{block.get('block_id', '')} | {block.get('kind', '')}] ===\n"
            f"{block.get('text', '')}\n"
        )
    return "\n".join(lines)


def _norm_quote(text: Any) -> str:
    return normalize_for_quote_check(text)


def _quote_in_block(quote: Any, block_text: Any) -> bool:
    q = _norm_quote(quote)
    return bool(q) and q in _norm_quote(block_text)


def _clean_feedback(value: Any, limit: int = 5000) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _append_feedback(prompt: str, feedback: str) -> str:
    if not feedback:
        return prompt
    return (
        prompt
        + "\n\n【上一轮独立复核反馈（请据此修正，仍只输出完整 JSON）】\n"
        + feedback
    )


def _call_review_json(client: Any, prompt: str, *, max_tokens: int) -> dict[str, Any]:
    """Call the independent reviewer with enough room for long JSON evidence.

    Review outputs enumerate every field plus verbatim evidence, so the normal
    generation budget can truncate them (observed with DeepSeek-V4.1 on the
    pilot).  A truncated reviewer response is retried once at a larger budget;
    it is never treated as a pass.
    """

    limit = int(max_tokens or REVIEW_MIN_MAX_TOKENS)
    try:
        return call_json(client, prompt, max_tokens=limit)
    except Exception as exc:
        if type(exc).__name__ == "LLMTruncatedError" and limit < REVIEW_RETRY_MAX_TOKENS:
            return call_json(client, prompt, max_tokens=REVIEW_RETRY_MAX_TOKENS)
        raise


def _looks_unstated_outlook(value: Any) -> bool:
    """Whether a candidate explicitly says the paper gives no outlook."""

    compact = "".join(str(value or "").split()).rstrip("。.；;")
    return compact in {"主文未明确说明", "原文未明确说明", "未明确说明", "未提及", "未报告", "暂无", "无"} or compact.startswith(
        ("主文未明确说明", "原文未明确说明")
    )


def _normalize_evidence(
    raw_evidence: Any, blocks_by_id: dict[str, dict[str, Any]], problems: list[str]
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    if raw_evidence is None:
        return evidence
    if not isinstance(raw_evidence, list):
        problems.append("evidence 必须是数组")
        return evidence
    for ev in raw_evidence:
        if not isinstance(ev, dict):
            continue
        bid = str(ev.get("block_id") or "").strip()
        quote = str(ev.get("quote") or "").strip()
        if not bid or not quote:
            problems.append("evidence 缺少 block_id 或 quote")
            continue
        if bid not in blocks_by_id:
            problems.append(f"引用了未提供的原文块：{bid}")
            continue
        ok = _quote_in_block(quote, blocks_by_id[bid].get("text") or "")
        evidence.append({"block_id": bid, "quote": quote, "quote_ok": ok})
        if not ok:
            problems.append(f"引文不是 {bid} 的逐字连续原文")
    return evidence


def _normalize_summary_review(
    raw: Any,
    *,
    required_fields: tuple[str, ...],
    evidence_required_fields: frozenset[str],
    blocks_by_id: dict[str, dict[str, Any]],
    candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate an independent review; malformed/missing evidence => uncertain."""

    obj = raw if isinstance(raw, dict) else {}
    problems: list[str] = []
    overall_raw = str(obj.get("verdict") or "").strip().lower()
    feedback = _clean_feedback(obj.get("feedback"), 4000)
    if overall_raw not in VERDICTS:
        problems.append(f"整体 verdict 非法或缺失（原值：{overall_raw or '空'}）")
    if not feedback:
        problems.append("缺少整体复核依据")
    raw_fields = obj.get("field_reviews")
    if isinstance(raw_fields, dict):
        raw_fields = [dict(v, field=k) for k, v in raw_fields.items() if isinstance(v, dict)]
    entries = raw_fields if isinstance(raw_fields, list) else []
    by_field: dict[str, dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        field = str(item.get("field") or "").strip()
        if field not in required_fields:
            continue
        if field in by_field:
            problems.append(f"field_reviews 中字段重复：{field}")
            continue
        by_field[field] = item
    normalized: list[dict[str, Any]] = []
    for field in required_fields:
        item = by_field.get(field)
        field_problems: list[str] = []
        if item is None:
            problems.append(f"缺少字段复核：{field}")
            normalized.append(
                {
                    "field": field,
                    "verdict": "uncertain",
                    "feedback": "独立复核没有给出该字段的判定。",
                    "evidence": [],
                    "problems": ["missing_field_review"],
                }
            )
            continue
        verdict = str(item.get("verdict") or "").strip().lower()
        if verdict not in VERDICTS:
            field_problems.append(f"verdict 非法或缺失（原值：{verdict or '空'}）")
            verdict = "uncertain"
        field_feedback = _clean_feedback(item.get("feedback"), 3000)
        if not field_feedback:
            field_problems.append("缺少该字段复核依据")
        evidence = _normalize_evidence(item.get("evidence"), blocks_by_id, field_problems)
        valid_evidence = bool(evidence) and all(e["quote_ok"] for e in evidence)
        evidence_needed = field in evidence_required_fields
        if field == "outlook" and candidate is not None and _looks_unstated_outlook(candidate.get("outlook")):
            evidence_needed = False
        if verdict == "accept" and evidence_needed and not valid_evidence:
            field_problems.append("accept 但没有可回查的逐字原文证据")
        if field_problems:
            verdict = "uncertain"
            problems.extend(f"{field}: {p}" for p in field_problems)
        if field_feedback and field_problems:
            field_feedback += "；" + "；".join(field_problems)
        normalized.append(
            {
                "field": field,
                "verdict": verdict,
                "feedback": field_feedback or "缺少该字段复核依据。",
                "evidence": evidence,
                "problems": field_problems,
            }
        )
    verdicts = [item["verdict"] for item in normalized]
    if all(v == "accept" for v in verdicts):
        computed = "accept"
    elif "reject" in verdicts:
        computed = "reject"
    elif "revise" in verdicts:
        computed = "revise"
    else:
        computed = "uncertain"
    overall = computed
    if overall_raw in VERDICTS and overall_raw != computed:
        problems.append(f"整体 verdict（{overall_raw}）与逐字段结论（{computed}）不一致")
        overall = "uncertain"
    if overall_raw not in VERDICTS or not feedback:
        overall = "uncertain"
    if problems and overall == "accept":
        overall = "uncertain"
    full_feedback = feedback or "独立复核未给出整体依据，按 uncertain 处理。"
    if problems:
        full_feedback += "；" + "；".join(problems)
    evidence_ok = all(
        bool(item["evidence"]) and all(e["quote_ok"] for e in item["evidence"])
        for item in normalized
        if item["field"] in evidence_required_fields
        and item["verdict"] == "accept"
        and not (
            item["field"] == "outlook"
            and candidate is not None
            and _looks_unstated_outlook(candidate.get("outlook"))
        )
    )
    return {
        "verdict": overall,
        "feedback": full_feedback,
        "field_reviews": normalized,
        "problems": problems,
        "evidence_ok": evidence_ok,
    }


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
                  blocks: list[dict], max_chars: int, max_tokens: int,
                  feedback: str = "") -> dict[str, Any]:
    if len(main_text) <= max_chars:
        prompt = prompts.render("guidance_summary", TITLE=title, MAIN_TEXT=main_text)
        prompt = _append_feedback(prompt, feedback)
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
    merge_prompt = _append_feedback(merge_prompt, feedback)
    return validate_guidance(call_json(client, merge_prompt, max_tokens=max_tokens))


def build_one(
    doc_id: str,
    path: str | Path,
    client: Any,
    *,
    model_name: str,
    max_tokens: int = 32768,
    max_summary_chars: int = 260000,
    tree_dir: str | Path | None = None,
    review_client: Any | None = None,
    reviewer_model_name: str | None = None,
    review_rounds: int = 2,
    review_max_tokens: int | None = None,
) -> dict[str, Any]:
    if review_rounds < 1:
        raise ValueError("review_rounds 至少为 1：指导性摘要与节点 gist 必须经过独立复核")
    reviewer = review_client if review_client is not None else client
    reviewer_model = str(reviewer_model_name or model_name)
    review_budget = int(review_max_tokens or max(max_tokens, REVIEW_MIN_MAX_TOKENS))
    source_path = Path(path).expanduser().resolve()
    raw_bytes = source_path.read_bytes()
    markdown = raw_bytes.decode("utf-8-sig")
    main = extract_main_text(markdown)
    if len(main.text.strip()) < 200:
        raise ValueError(f"截断后的主文过短，拒绝摘要：{source_path}")

    tree_root = (
        Path(tree_dir).expanduser().resolve()
        if tree_dir is not None
        else DEFAULT_TREE_DIR.expanduser().resolve()
    )
    artifact = load_tree_artifact(tree_root, doc_id)
    artifact_meta = artifact.get("meta") or {}
    if artifact_meta.get("text_sha256") != sha256_text(main.text):
        raise RuntimeError(
            "切块层共享章节树不是由这份导航主文构建的（text_sha256 不一致）；"
            "请用同一份 units/main.md 重新运行 kb tree，不要用带 SI/References 的整篇合订稿充当主文。"
        )
    # Title/DOI come from the source PDF filename (canonical, not LLM text)
    # when the tree artifact carries the filename-derived metadata.
    title = str((artifact.get("tree") or {}).get("title") or artifact_meta.get("title") or doc_id)
    nodes = (artifact.get("tree") or {}).get("nodes") or []
    blocks = artifact.get("blocks") or []
    if not title:
        title = doc_id
    if not nodes or not blocks:
        raise ValueError(f"切块层共享章节树没有节点或 block：{source_path}")

    blocks_by_id = block_map(blocks)
    guidance_blocks = sorted(blocks, key=lambda item: int(item.get("order_index") or 0))
    guidance_blocks_by_id = block_map(guidance_blocks)

    guidance: dict[str, Any] = {}
    guidance_review: dict[str, Any] = {}
    guidance_history: list[dict[str, Any]] = []
    feedback = ""
    for round_no in range(1, review_rounds + 1):
        for schema_attempt in (1, 2):
            try:
                guidance = _guidance_for(
                    client,
                    title=title,
                    main_text=main.text,
                    nodes=nodes,
                    blocks=blocks,
                    max_chars=max_summary_chars,
                    max_tokens=max_tokens,
                    feedback=feedback,
                )
                break
            except ValueError as exc:
                # Small robustness fix: a model that omits keywords (or
                # otherwise violates the required JSON schema) gets one
                # schema-feedback retry instead of failing the whole paper.
                if schema_attempt == 2:
                    raise
                feedback = (
                    (feedback + "\n\n" if feedback else "")
                    + f"上一轮输出未通过结构校验：{exc}。请严格按指定 JSON schema 重新输出完整对象；"
                    "keywords 必须是 JSON 字符串数组。"
                )
        review_prompt = prompts.render(
            "guidance_review",
            TITLE=title,
            CANDIDATE=json.dumps(guidance, ensure_ascii=False, indent=2),
            ORIGINAL_BLOCKS=_blocks_text(guidance_blocks),
        )
        raw_review = _call_review_json(reviewer, review_prompt, max_tokens=review_budget)
        normalized = _normalize_summary_review(
            raw_review,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=guidance_blocks_by_id,
            candidate=guidance,
        )
        guidance_history.append(
            {
                "round": round_no,
                "candidate": copy.deepcopy(guidance),
                "candidate_sha256": guidance_sha(guidance),
                "review": copy.deepcopy(normalized),
            }
        )
        guidance_review = {
            "schema_version": SUMMARY_REVIEW_SCHEMA_VERSION,
            "kind": "guidance",
            "candidate_sha256": guidance_sha(guidance),
            "reviewer_model": reviewer_model,
            "generator_model": model_name,
            "review_prompt_version": prompts.summary_review_prompt_version(),
            "reviewed_at": _now(),
            "rounds": round_no,
            **normalized,
            "history": guidance_history,
        }
        if normalized["verdict"] in {"accept", "reject"}:
            break
        feedback = normalized["feedback"]

    annotations: dict[str, dict[str, Any]] = {}
    node_reviews: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if not node["block_ids"]:
            continue  # 容器章节没有直接正文；其子节各有自己的 node brief
        node_id = str(node["node_id"])
        node_blocks = [blocks_by_id[bid] for bid in node["block_ids"]]
        node_blocks_by_id = block_map(node_blocks)
        section_path = " > ".join(node.get("path") or [node.get("heading", "")])
        node_text = "\n\n".join(blocks_by_id[bid]["text"] for bid in node["block_ids"])
        annotation: dict[str, Any] = {}
        node_history: list[dict[str, Any]] = []
        node_review: dict[str, Any] = {}
        feedback = ""
        for round_no in range(1, review_rounds + 1):
            prompt = prompts.render(
                "section_brief",
                TITLE=title,
                SECTION_PATH=section_path,
                SECTION_TEXT=node_text,
            )
            for schema_attempt in (1, 2):
                try:
                    brief = validate_brief(
                        call_json(client, _append_feedback(prompt, feedback), max_tokens=max_tokens)
                    )
                    break
                except ValueError as exc:
                    if schema_attempt == 2:
                        raise
                    feedback = (
                        (feedback + "\n\n" if feedback else "")
                        + f"上一轮输出未通过结构校验：{exc}。请严格按指定 JSON schema 重新输出完整对象；"
                        "keywords 必须是 JSON 字符串数组。"
                    )
            annotation = {"gist": brief["gist"], "keywords": brief["keywords"]}
            review_prompt = prompts.render(
                "section_brief_review",
                TITLE=title,
                SECTION_PATH=section_path,
                CANDIDATE=json.dumps(annotation, ensure_ascii=False, indent=2),
                ORIGINAL_BLOCKS=_blocks_text(node_blocks),
            )
            raw_review = _call_review_json(reviewer, review_prompt, max_tokens=review_budget)
            normalized = _normalize_summary_review(
                raw_review,
                required_fields=BRIEF_REVIEW_FIELDS,
                evidence_required_fields=BRIEF_EVIDENCE_REQUIRED,
                blocks_by_id=node_blocks_by_id,
            )
            node_history.append(
                {
                    "round": round_no,
                    "candidate": copy.deepcopy(annotation),
                    "candidate_sha256": annotation_sha(annotation),
                    "review": copy.deepcopy(normalized),
                }
            )
            node_review = {
                "schema_version": SUMMARY_REVIEW_SCHEMA_VERSION,
                "kind": "section_brief",
                "node_id": node_id,
                "candidate_sha256": annotation_sha(annotation),
                "reviewer_model": reviewer_model,
                "generator_model": model_name,
                "review_prompt_version": prompts.summary_review_prompt_version(),
                "reviewed_at": _now(),
                "rounds": round_no,
                **normalized,
                "history": node_history,
            }
            if normalized["verdict"] in {"accept", "reject"}:
                break
            feedback = normalized["feedback"]
        annotations[node_id] = annotation
        node_reviews[node_id] = node_review

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "doc_id": doc_id,
            "title": title,
            "doi": str(artifact_meta.get("doi") or ""),
            "title_source": str(artifact_meta.get("title_source") or ""),
            "source_path": str(source_path),
            "source_sha256": sha256_bytes(raw_bytes),
            "main_sha256": sha256_text(main.text),
            "main_chars": len(main.text),
            **main.as_meta(),
            "tree_dir": str(tree_root),
            "tree_schema_version": artifact.get("schema_version") or "",
            "tree_source_sha256": artifact_meta.get("source_sha256") or "",
            "tree_code_version": artifact_meta.get("code_version") or "",
            "model": model_name,
            "reviewer_model": reviewer_model,
            "prompt_version": prompts.prompt_version(),
            "review_prompt_version": prompts.summary_review_prompt_version(),
            "review_rounds": review_rounds,
            "review_max_tokens": review_budget,
            "built_at": _now(),
        },
        "guidance": guidance,
        "node_annotations": annotations,
        "guidance_review": guidance_review,
        "node_reviews": node_reviews,
    }


def _existing_matches(
    existing: Any,
    *,
    source_sha: str,
    model_name: str,
    tree_meta: dict[str, Any],
) -> bool:
    if not isinstance(existing, dict):
        return False
    meta = existing.get("meta") or {}
    return (
        existing.get("schema_version") == SCHEMA_VERSION
        and meta.get("source_sha256") == source_sha
        and meta.get("model") == model_name
        and meta.get("prompt_version") == prompts.prompt_version()
        and meta.get("tree_source_sha256") == tree_meta.get("source_sha256")
        and meta.get("tree_code_version") == tree_meta.get("code_version")
        and meta.get("main_sha256") == tree_meta.get("text_sha256")
        and str(meta.get("doi") or "") == str(tree_meta.get("doi") or "")
        and str(meta.get("title") or "") == str(tree_meta.get("title") or "")
        and document_verification(existing, model_name=model_name)["status"] == "verified"
    )


def build_documents(
    plans: list[tuple[str, Path]],
    out_dir: str | Path,
    client: Any,
    *,
    model_name: str,
    max_tokens: int = 32768,
    max_summary_chars: int = 260000,
    force: bool = False,
    progress: Callable[[str], None] | None = print,
    tree_dir: str | Path | None = None,
    review_client: Any | None = None,
    reviewer_model_name: str | None = None,
    review_rounds: int = 2,
    review_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build docs for ``plans``; errors are isolated per document."""
    from .index import build_index

    if review_rounds < 1:
        raise ValueError("review_rounds 至少为 1：指导性摘要与节点 gist 必须经过独立复核")
    out = Path(out_dir).expanduser().resolve()
    tree_root = (
        Path(tree_dir).expanduser().resolve()
        if tree_dir is not None
        else DEFAULT_TREE_DIR.expanduser().resolve()
    )
    docs_dir = out / "docs"
    failures_dir = out / "failures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)

    started = _now()
    built: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []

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
            artifact = load_tree_artifact(tree_root, doc_id)
            if not force and existing is not None and _existing_matches(
                existing,
                source_sha=source_sha,
                model_name=model_name,
                tree_meta=artifact.get("meta") or {},
            ):
                skipped.append(doc_id)
                say(f"[skip] {doc_id}  （source/model/prompt/共享树 未变，复用已有结果）")
                continue
            say(f"[build] {doc_id}  <- {path}")
            doc = build_one(
                doc_id,
                path,
                client,
                model_name=model_name,
                max_tokens=max_tokens,
                max_summary_chars=max_summary_chars,
                tree_dir=tree_root,
                review_client=review_client,
                reviewer_model_name=reviewer_model_name,
                review_rounds=review_rounds,
                review_max_tokens=review_max_tokens,
            )
            _write_json(target, doc)
            built.append(doc_id)
            (failures_dir / f"{doc_id}.json").unlink(missing_ok=True)
            verification = document_verification(doc, model_name=model_name)
            if verification["status"] == "verified":
                say(f"[verified] {doc_id}  guidance/nodes 均经独立复核 accept")
            else:
                unverified.append({"doc_id": doc_id, "problems": verification["problems"]})
                say(
                    f"[unverified] {doc_id}  {len(verification['problems'])} 个复核问题；"
                    "默认检索与硬筛不使用它"
                )
            say(
                f"[ok] {doc_id}  nodes={len(artifact['tree']['nodes'])} "
                f"blocks={len(artifact['blocks'])}"
            )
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
        index_summary = build_index(out, tree_dir=tree_root)
    else:
        say("[index] 没有成功文档，未建立索引")

    summary = {
        "started_at": started,
        "completed_at": _now(),
        "out_dir": str(out),
        "tree_dir": str(tree_root),
        "model": model_name,
        "prompt_version": prompts.prompt_version(),
        "built": built,
        "skipped": skipped,
        "failed": failed,
        "unverified": unverified,
        "index": index_summary,
    }
    _write_json(out / "manifest.json", summary)
    return summary
