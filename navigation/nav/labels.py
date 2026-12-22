"""Document-level coarse labels for navigation filtering.

The layer follows the already validated silver-label workflow of
``CO2RR_ML_Classification``: a controlled taxonomy, an explicit requirement,
an AI proposal, an independent AI review grounded in original blocks, and
minimal human review.  It deliberately has NO machine-learning classifier.

Core invariants
---------------
* proposal AI sees only title + guidance summary (the guidance is the map);
* review AI sees the proposal AND the original blocks it needs to verify;
* a label may filter hard only when it is explicitly accepted AND high
  confidence AND agrees with any human decision AND its source hashes match;
* unknown / uncertain / stale / low-confidence / unlabelled papers are kept
  and flagged, never silently dropped.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import prompts
from .config import LABEL_SCHEMA_VERSION, LABELS_DIR
from .llm import call_json
from .needs import definition_sha, load_need, need_from_filters, need_sha
from .quoteverify import normalize_for_quote_check
from .store import load_doc, load_tree_artifact
from .verification import document_verification

LABEL_PROMPT_NAMES = ("label_propose", "label_review")
STATUSES = frozenset({"present", "absent", "uncertain"})
CONFIDENCES = frozenset({"high", "medium", "low"})
VERDICTS = frozenset({"accept", "revise", "reject", "uncertain"})
STRUCTURED_STATUSES = frozenset({"accepted", "revised", "rejected", "uncertain"})
HUMAN_DECISIONS = frozenset({"approved", "rejected", "corrected"})
RESTORE_ORIGINAL_HUMAN = "restore_original"
SOURCE_REVIEW_ACCEPT = "ai_review_accept"
SOURCE_AI_HUMAN_CORRECTION = "ai_proposal_with_human_correction"
SOURCE_HUMAN_DIRECT = "human_direct"
# 2026-12-20: device/electrode conditions usually live only in the experimental
# section and are lost by the title+abstract+guidance tagger.  Keep the axis
# definitions in taxonomy.json for an evidence-backed rebuild, but withdraw the
# axis from hard filtering until that rebuild is validated.  See 工作日志.md.
RETIRED_HARD_FILTER_AXES = frozenset({"conditions_device"})
__all__ = [
    "LabelError",
    "load_taxonomy",
    "label_build",
    "label_build_documents",
    "apply_human_decision",
    "release_human_claim",
    "review_queue",
    "load_label_record",
    "label_prompt_version",
    "label_source_hashes",
]


class LabelError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _norm_quote(text: str) -> str:
    return normalize_for_quote_check(text)


def quote_in_block(quote: str, block_text: str) -> bool:
    """Deterministic verbatim (whitespace/case-normalized) quote check."""

    q = _norm_quote(quote)
    return bool(q) and q in _norm_quote(block_text)


def _clean_text(value: Any, limit: int = 4000) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def load_taxonomy(path: str | Path | None = None) -> dict[str, Any]:
    taxonomy_path = Path(path).expanduser().resolve() if path is not None else (LABELS_DIR / "taxonomy.json")
    if not taxonomy_path.is_file():
        raise FileNotFoundError(f"找不到 label 词表：{taxonomy_path}")
    raw = taxonomy_path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelError(f"label 词表损坏：{taxonomy_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise LabelError(f"label 词表必须是 JSON 对象：{taxonomy_path}")
    axes: dict[str, dict[str, Any]] = {}
    facets = data.get("facets") or {}
    if not isinstance(facets, dict):
        raise LabelError("词表的 facets 必须是对象")
    for axis, spec in facets.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("labels"), dict):
            raise LabelError(f"词表轴 {axis!r} 缺少 labels 对象")
        axes[str(axis)] = {
            "role": str(spec.get("role") or ""),
            "labels": {str(k): str(v) for k, v in spec["labels"].items()},
        }
    if not axes:
        raise LabelError("词表没有可用的 facets")
    policy = data.get("policy") or {}
    hard_allowed: dict[str, set[str]] = {}
    raw_allowed = policy.get("hard_filter_axes") or {}
    if not isinstance(raw_allowed, dict):
        raise LabelError("词表 policy.hard_filter_axes 必须是对象")
    for axis, values in raw_allowed.items():
        if str(axis) not in axes:
            raise LabelError(f"policy.hard_filter_axes 引用了词表外的轴：{axis!r}")
        if not isinstance(values, list):
            raise LabelError(f"policy.hard_filter_axes[{axis!r}] 必须是数组")
        for value in values:
            if str(value) not in axes[str(axis)]["labels"]:
                raise LabelError(f"policy.hard_filter_axes 引用了词表外的值：{axis}={value}")
        hard_allowed[str(axis)] = {str(v) for v in values}
    # Hard-filter withdrawal happens only after the raw taxonomy was fully
    # validated.  The file hash above still covers the original taxonomy, so
    # existing tag records remain valid and only this one axis is hidden.
    for retired_axis in RETIRED_HARD_FILTER_AXES:
        hard_allowed.pop(retired_axis, None)
    return {
        "source_path": str(taxonomy_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "version": str(data.get("version") or ""),
        "scope": str(data.get("scope") or ""),
        "axes": axes,
        "hard_filter_axes": hard_allowed,
        "retired_hard_filter_axes": sorted(RETIRED_HARD_FILTER_AXES & set(axes)),
        "fallback_suffixes": [str(x) for x in policy.get("fallback_label_suffixes") or []],
        "policy": policy,
    }


def hard_filter_allowed(taxonomy: dict[str, Any], axis: str, value: str) -> bool:
    """Whether this value is semantically explicit enough to be a hard condition."""

    v = str(value).strip()
    if str(axis) not in taxonomy["hard_filter_axes"]:
        return False
    if v not in taxonomy["hard_filter_axes"][str(axis)]:
        return False
    if v.casefold() in {"other", "other", "unclear"}:
        return False
    return not any(v.endswith(suffix) for suffix in taxonomy["fallback_suffixes"])


def label_prompt_version() -> str:
    digest = hashlib.sha256()
    for name in LABEL_PROMPT_NAMES:
        path = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def label_source_hashes(doc: dict[str, Any], *, guidance_identity: str = "", taxonomy_sha: str = "") -> dict[str, str]:
    """Hashes that make a label record stale when its basis changes."""

    meta = doc.get("meta") or {}
    return {
        "doc_id": str(meta.get("doc_id") or ""),
        "main_sha256": str(meta.get("main_sha256") or ""),
        "tree_code_version": str(meta.get("tree_code_version") or ""),
        "guidance_sha256": _sha_json(doc.get("guidance") or {}),
        "guidance_identity": str(guidance_identity or ""),
        "taxonomy_sha256": str(taxonomy_sha or ""),
    }


def _validate_requested(
    need: dict[str, Any], taxonomy: dict[str, Any], *, hard_only: bool | None = None
) -> list[dict[str, Any]]:
    labels = need.get("labels") or []
    if not labels:
        raise LabelError("结构化需求没有 label；请传入 axis/value（可带 definition），不要期望从 raw_query 猜测条件")
    out: list[dict[str, Any]] = []
    for item in labels:
        axis, value = item["axis"], item["value"]
        if axis not in taxonomy["axes"]:
            raise LabelError(f"结构化需求中的轴不在词表中：{axis!r}")
        allowed_values = taxonomy["axes"][axis]["labels"]
        if value not in allowed_values:
            raise LabelError(f"词表 {axis!r} 中没有值 {value!r}")
        hard_allowed = hard_filter_allowed(taxonomy, axis, value)
        if hard_only is True and not hard_allowed:
            raise LabelError(f"{axis}={value} 是泛称/兜底或主焦点轴，不能作为硬筛条件")
        definition = str(item.get("definition") or "").strip()
        default_definition = allowed_values[value]
        out.append(
            {
                "axis": axis,
                "value": value,
                "definition": definition or default_definition,
                "definition_source": "need_override" if definition else "taxonomy_default",
                "definition_sha256": definition_sha(definition or default_definition),
                "hard_filter_allowed": hard_allowed,
            }
        )
    return out


def _requested_text(requested: list[dict[str, Any]]) -> str:
    payload = [
        {
            "axis": item["axis"],
            "value": item["value"],
            "definition": item["definition"],
        }
        for item in requested
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _guide_text(guidance: dict[str, Any]) -> str:
    mapping = {
        "problem": "研究对象与问题",
        "approach": "研究思路与解决方法",
        "key_results": "关键结果与条件",
        "discussion": "讨论与作者解释",
        "outlook": "展望与未解决问题（仅作者明确表述）",
        "boundary": "边界与局限",
    }
    lines = []
    for key, label in mapping.items():
        value = str(guidance.get(key) or "").strip()
        if value:
            lines.append(f"【{label}】\n{value}")
    keywords = guidance.get("keywords") or []
    if keywords:
        lines.append("【检索关键词】\n" + "；".join(str(x) for x in keywords))
    return "\n\n".join(lines) or "（无指导性摘要内容）"


def _guidance_identity(doc: dict[str, Any], *, model_name: str = "") -> dict[str, Any]:
    """Describe whether the guidance summary itself is verified.

    Verified requires an accepted independent review of the exact current
    candidate, a current prompt version, and accepted reviews for every node
    gist. Older pilots without those records remain explicitly unverified.
    """

    meta = doc.get("meta") or {}
    current_prompt = prompts.prompt_version()
    effective_model = str(model_name or meta.get("model") or "")
    verification = document_verification(doc, model_name=effective_model or None)
    status = verification["status"]
    identity = {
        "status": status,
        "model": str(meta.get("model") or ""),
        "prompt_version": str(meta.get("prompt_version") or ""),
        "guidance_sha256": _sha_json(doc.get("guidance") or {}),
        "current_prompt_version": current_prompt,
        "problems": verification["problems"],
    }
    return identity


def _guidance_status_text(identity: dict[str, Any]) -> str:
    verdict = identity.get("status")
    if verdict == "verified":
        return "verified（已有独立 AI 复核 accept）"
    reasons = "；".join(str(x) for x in (identity.get("problems") or []))
    suffix = f"；问题：{reasons}" if reasons else ""
    return (
        "unverified（指导性摘要/节点 gist 尚未通过当前版本的独立复核；"
        "不能当作已核实路标或硬筛依据）" + suffix + "。"
    )


def _clean_check_terms(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()
        if not text or len(text) > 100:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= 10:
            break
    return out


def _normalize_proposal(obj: Any, requested: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(obj, dict) or not isinstance(obj.get("labels"), list):
        raise LabelError("label 提议输出缺少 labels 数组")
    by_key = {(i["axis"], i["value"]): i for i in requested}
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    problems: list[str] = []
    for raw in obj["labels"]:
        if not isinstance(raw, dict):
            problems.append("labels 中存在非对象项")
            continue
        axis, value = str(raw.get("axis") or "").strip(), str(raw.get("value") or "").strip()
        key = (axis, value)
        if key not in by_key:
            problems.append(f"提议了未请求的 label：{axis}={value}")
            continue
        status = str(raw.get("status") or "").strip().lower()
        confidence = str(raw.get("confidence") or "").strip().lower()
        if status not in STATUSES or confidence not in CONFIDENCES:
            problems.append(f"{axis}={value} 的 status/confidence 非法")
            continue
        if key in seen:
            problems.append(f"重复提议：{axis}={value}")
            continue
        seen[key] = {
            "axis": axis,
            "value": value,
            "status": status,
            "confidence": confidence,
            "guidance_quote": _clean_text(raw.get("guidance_quote"), 2000),
            "check_terms": _clean_check_terms(raw.get("check_terms")),
            "reason": _clean_text(raw.get("reason"), 2000),
        }
    missing = [f"{a}={v}" for (a, v) in by_key if (a, v) not in seen]
    if missing:
        problems.append("缺少请求的 label：" + "、".join(missing))
    if problems:
        raise LabelError("label 提议输出无效：" + "；".join(problems))
    ordered = [seen[(i["axis"], i["value"])] for i in requested]
    return {"labels": ordered, "notes": _clean_text(obj.get("notes"), 2000)}


def _search_terms(text: str) -> list[str]:
    import re

    pieces = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-*./]*|[\u4e00-\u9fff]{1,12}", str(text or ""))
    return [p.casefold() for p in pieces if len(p) >= 2]


def _select_review_blocks(
    doc: dict[str, Any],
    proposal: dict[str, Any],
    requested: list[dict[str, Any]],
    *,
    max_chars: int = 24000,
) -> list[dict[str, Any]]:
    """Deterministically choose original blocks for the reviewer.

    The proposal only saw title+guidance; here we use its check terms and the
    requirement values to locate relevant original blocks.  If a proposal is
    uncertain (or terms do not hit), the abstract/opening blocks are included
    so the reviewer can check whether the abstract supports or contradicts it.
    """

    blocks = sorted(doc.get("blocks") or [], key=lambda b: int(b.get("order_index") or 0))
    if not blocks:
        return []
    terms: list[str] = []
    for item in requested:
        terms.append(item["value"])
        terms.extend(_search_terms(item["definition"]))
    for item in proposal.get("labels") or []:
        terms.extend(_search_terms(item.get("reason") or ""))
        terms.extend(_search_terms(item.get("guidance_quote") or ""))
        terms.extend(t.casefold() for t in item.get("check_terms") or [])
    # unique, deterministic term list, cap to avoid pathological prompts
    seen: set[str] = set()
    clean_terms: list[str] = []
    for term in terms:
        t = term.casefold().strip()
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            clean_terms.append(t)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, block in enumerate(blocks):
        text = str(block.get("text") or "")
        lower = text.casefold()
        score = sum(lower.count(term) for term in clean_terms)
        # Prefer abstract/results/conclusion blocks when there are no term hits.
        heading = str(block.get("node_id") or "").casefold()
        if score == 0 and index <= 1:
            score = 1
        scored.append((score, index, block))
    positive = [x for x in scored if x[0] > 0]
    if not positive:
        # fall back to the first blocks (abstract/intro) for the reviewer
        positive = scored[:4]
    positive.sort(key=lambda x: (-x[0], x[1]))
    chosen: list[dict[str, Any]] = []
    used = 0
    for _score, _index, block in positive:
        text = str(block.get("text") or "")
        if used + len(text) > max_chars and chosen:
            continue
        chosen.append(
            {
                "block_id": str(block.get("block_id") or ""),
                "node_id": str(block.get("node_id") or ""),
                "kind": str(block.get("kind") or ""),
                "text": text[:max_chars],
            }
        )
        used += len(text)
        if len(chosen) >= 10:
            break
    chosen.sort(key=lambda b: int(_index_of(blocks, b["block_id"])))
    return chosen


def _index_of(blocks: list[dict[str, Any]], block_id: str) -> int:
    for i, block in enumerate(blocks):
        if block.get("block_id") == block_id:
            return i
    return 10**9


def _blocks_text(blocks: list[dict[str, Any]]) -> str:
    if not blocks:
        return "（没有可用原文块；无法核对时应判 uncertain）"
    lines = []
    for block in blocks:
        lines.append(f"=== [{block['block_id']} | {block.get('kind', '')}] ===\n{block.get('text', '')}\n")
    return "\n".join(lines)


def _empty_review_item(axis: str, value: str, note: str) -> dict[str, Any]:
    return {
        "axis": axis,
        "value": value,
        "verdict": "uncertain",
        "feedback": note,
        "evidence": [],
        "evidence_ok": False,
        "problems": [note],
        "proposal_status": "uncertain",
        "proposal_confidence": "low",
    }


def _normalize_review(
    obj: Any,
    requested: list[dict[str, Any]],
    proposal: dict[str, Any],
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse independent review; malformed / missing / ungrounded => uncertain."""

    prop_by = {(i["axis"], i["value"]): i for i in proposal["labels"]}
    block_by = {b["block_id"]: b for b in blocks}
    items_by: dict[tuple[str, str], dict[str, Any]] = {}
    raw_items = obj.get("labels") if isinstance(obj, dict) else None
    if isinstance(raw_items, list):
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            key = (str(raw.get("axis") or "").strip(), str(raw.get("value") or "").strip())
            if key not in prop_by or key in items_by:
                continue
            verdict = str(raw.get("verdict") or "").strip().lower()
            feedback = _clean_text(raw.get("feedback"), 3000)
            problems: list[str] = []
            if verdict not in VERDICTS:
                problems.append(f"verdict 非法或缺失（原值：{verdict or '空'}）")
                verdict = "uncertain"
            if not feedback:
                problems.append("缺少复核依据")
                verdict = "uncertain"
            evidence: list[dict[str, str]] = []
            evidence_ok = False
            raw_evidence = raw.get("evidence")
            if isinstance(raw_evidence, list):
                for ev in raw_evidence:
                    if not isinstance(ev, dict):
                        continue
                    bid = str(ev.get("block_id") or "").strip()
                    quote = str(ev.get("quote") or "").strip()
                    if not bid or not quote:
                        continue
                    if bid not in block_by:
                        problems.append(f"引用了未提供的原文块：{bid}")
                        verdict = "uncertain"
                        continue
                    ok = quote_in_block(quote, str(block_by[bid].get("text") or ""))
                    evidence.append({"block_id": bid, "quote": quote, "quote_ok": ok})
                    if not ok:
                        problems.append(f"引文不是 {bid} 的逐字连续原文")
                        verdict = "uncertain"
            evidence_ok = bool(evidence) and all(e["quote_ok"] for e in evidence)
            if verdict == "accept" and prop_by[key]["status"] == "present" and not evidence_ok:
                problems.append("接受 present 但没有可回查的逐字原文证据")
                verdict = "uncertain"
            if verdict == "accept" and prop_by[key]["status"] == "absent" and not evidence:
                problems.append("接受 absent 但没有原文依据记录")
                verdict = "uncertain"
            if problems and verdict == "accept":
                verdict = "uncertain"
            items_by[key] = {
                "axis": key[0],
                "value": key[1],
                "verdict": verdict,
                "feedback": feedback + (" " + "；".join(problems) if problems else ""),
                "evidence": evidence,
                "evidence_ok": evidence_ok,
                "problems": problems,
                "proposal_status": prop_by[key]["status"],
                "proposal_confidence": prop_by[key]["confidence"],
            }
    ordered = []
    for item in requested:
        key = (item["axis"], item["value"])
        if key not in items_by:
            ordered.append(_empty_review_item(key[0], key[1], "独立复核没有给出该项 verdict"))
        else:
            ordered.append(items_by[key])
    verdicts = [i["verdict"] for i in ordered]
    raw_overall = str((obj or {}).get("verdict") or "").strip().lower() if isinstance(obj, dict) else ""
    overall_feedback = _clean_text((obj or {}).get("feedback") if isinstance(obj, dict) else "", 3000)
    if not overall_feedback:
        overall_feedback = "独立复核未给出整体依据，按 uncertain 处理。"
    if all(v == "accept" for v in verdicts):
        overall = "accept"
    elif "reject" in verdicts:
        overall = "reject"
    elif any(v == "revise" for v in verdicts):
        overall = "revise"
    else:
        overall = "uncertain"
    if raw_overall not in VERDICTS:
        overall_feedback += f"（整体 verdict 原值无效：{raw_overall or '空'}）"
    return {"verdict": overall, "feedback": overall_feedback, "labels": ordered}


def _stored_verdict(proposal_item: dict[str, Any], review_item: dict[str, Any]) -> str:
    """Map one label's proposal + independent review to its structured status."""

    verdict = review_item["verdict"]
    if verdict == "accept":
        return "accepted"
    if verdict == "reject":
        return "rejected"
    if verdict == "revise":
        return "revised"
    return "uncertain"


def _label_key(axis: str, value: str) -> str:
    return f"{axis}={value}"




def _hard_status_for_record(
    record: dict[str, Any] | None,
    axis: str,
    value: str,
    *,
    doc: dict[str, Any] | None = None,
    taxonomy: dict[str, Any] | None = None,
    model_name: str = "",
) -> str:
    """Return 'present' | 'absent' | 'uncertain' for hard filtering.

    A value is usable only when its current structured status is accepted with
    high confidence, the independent review accepted it, no human override
    contradicts it, source/taxonomy hashes match, and the value is an
    explicit (non-fallback) hard-filter axis/value.  Everything else is
    uncertain and therefore kept in the candidate pool and flagged.
    """

    if not isinstance(record, dict) or record.get("schema_version") != LABEL_SCHEMA_VERSION:
        return "uncertain"
    if record.get("stale"):
        return "uncertain"
    if doc is not None and taxonomy is not None:
        if not _record_is_fresh(record, doc, taxonomy, model_name=model_name):
            return "uncertain"
    if doc is not None:
        effective_model = model_name or str((doc.get("meta") or {}).get("model") or "")
        if _guidance_identity(doc, model_name=effective_model)["status"] != "verified":
            return "uncertain"
    items = {
        _label_key(str(i.get("axis") or ""), str(i.get("value") or "")): i
        for i in record.get("labels") or []
        if isinstance(i, dict)
    }
    item = items.get(_label_key(axis, value))
    if item is None:
        return "uncertain"
    if not item.get("hard_filter_allowed") or item.get("hard_filter") is False:
        return "uncertain"
    human = item.get("human") or {}
    if human.get("decision"):
        final = str(human.get("final_status") or "uncertain")
        if final in {"present", "absent"} and item.get("hard_filter"):
            return final
        return "uncertain"
    status = item.get("status")
    if status != "accepted" or item.get("confidence") != "high":
        return "uncertain"
    if (item.get("review") or {}).get("verdict") != "accept":
        return "uncertain"
    proposal = item.get("proposal") or {}
    if proposal.get("status") not in {"present", "absent"}:
        return "uncertain"
    return str(proposal["status"])


def _identity_text(identity: dict[str, Any]) -> str:
    return json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _required(
    *,
    proposal: dict[str, Any],
    review: dict[str, Any],
    human: dict[str, Any],
    hard_filter: bool,
    hard_filter_allowed: bool,
) -> bool:
    """Whether this label still needs a human decision.

    Only a high-confidence, explicitly hard-filter-allowed accepted label with
    no prior human decision leaves the queue.  Other labels may be reviewed
    too, but can never be used as hard filters on their own.
    """

    if human.get("decision"):
        return False
    return not (
        hard_filter
        and hard_filter_allowed
        and proposal.get("status") in {"present", "absent"}
        and proposal.get("confidence") == "high"
        and review.get("verdict") == "accept"
    )


def _record_is_fresh(
    record: dict[str, Any], doc: dict[str, Any], taxonomy: dict[str, Any], *, model_name: str = ""
) -> bool:
    if record.get("schema_version") != LABEL_SCHEMA_VERSION:
        return False
    identity = _guidance_identity(doc, model_name=model_name)
    expected = label_source_hashes(
        doc, guidance_identity=_identity_text(identity), taxonomy_sha=taxonomy["sha256"]
    )
    stored = record.get("source_hashes") or {}
    for key in (
        "doc_id",
        "main_sha256",
        "tree_code_version",
        "guidance_sha256",
        "guidance_identity",
        "taxonomy_sha256",
    ):
        if stored.get(key) != expected.get(key):
            return False
    return True


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _refresh_label_index_after_change(out_dir: str | Path, doc_id: str) -> None:
    """Keep the materialized fixed-label table in sync if an index already exists."""

    try:
        from .index import refresh_label_index_for_doc

        refresh_label_index_for_doc(out_dir, doc_id)
    except Exception:
        # The index may not exist yet (label build often happens before the
        # first full `nav index`); the next build_index materializes it.
        pass


def _labels_path(out_dir: str | Path, doc_id: str) -> Path:
    return Path(out_dir).expanduser().resolve() / "labels" / f"{doc_id}.json"


def load_label_record(out_dir: str | Path, doc_id: str) -> dict[str, Any] | None:
    path = _labels_path(out_dir, doc_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelError(f"label 记录无法解析：{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise LabelError(f"label 记录必须是 JSON 对象：{path}")
    return data


def _review_feedback_for_retry(proposal: dict[str, Any], review: dict[str, Any]) -> str:
    problems = [i for i in review.get("labels", []) if i.get("verdict") != "accept"]
    payload = {
        "overall": {"verdict": review.get("verdict"), "feedback": review.get("feedback")},
        "labels": [
            {
                "axis": i["axis"],
                "value": i["value"],
                "verdict": i["verdict"],
                "feedback": i.get("feedback") or "",
            }
            for i in problems
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_labels_with_review(
    client: Any,
    *,
    doc: dict[str, Any],
    requested: list[dict[str, Any]],
    model_name: str = "",
    review_rounds: int = 2,
    propose_max_tokens: int = 8192,
    review_max_tokens: int = 8192,
    max_review_chars: int = 24000,
) -> dict[str, Any]:
    """Call AI proposal and independent AI review; retry proposal on revise/uncertain.

    The reviewer is a fresh call each round.  It always receives the original
    blocks selected for this proposal (never only the previous review), and
    malformed/missing/ungrounded acceptance is downgraded to uncertain.
    ``reject`` stops the loop.
    """

    if review_rounds < 1:
        raise LabelError("review_rounds 至少为 1：label 必须经过独立 AI 复核")
    meta = doc.get("meta") or {}
    title = str(meta.get("title") or "")
    guidance = doc.get("guidance") or {}
    identity = _guidance_identity(doc, model_name=model_name or str(meta.get("model") or ""))
    req_text = json.dumps(
        [{"axis": i["axis"], "value": i["value"], "definition": i["definition"]} for i in requested],
        ensure_ascii=False,
        indent=2,
    )
    feedback = ""
    history: list[dict[str, Any]] = []
    proposal: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    selected_blocks: list[dict[str, Any]] = []
    rounds = 0
    for attempt in range(1, review_rounds + 1):
        rounds = attempt
        prompt = prompts.render(
            "label_propose",
            TITLE=title,
            GUIDANCE_STATUS=_guidance_status_text(identity),
            GUIDANCE=_guide_text(guidance),
            REQUESTED_LABELS=req_text,
            REVIEW_FEEDBACK=feedback or "无（首轮提议）",
        )
        proposal = _normalize_proposal(call_json(client, prompt, max_tokens=propose_max_tokens), requested)
        selected_blocks = _select_review_blocks(doc, proposal, requested, max_chars=max_review_chars)
        review_prompt = prompts.render(
            "label_review",
            TITLE=title,
            GUIDANCE_STATUS=_guidance_status_text(identity),
            GUIDANCE=_guide_text(guidance),
            REQUESTED_LABELS=req_text,
            PROPOSAL=json.dumps(proposal, ensure_ascii=False, indent=2),
            ORIGINAL_BLOCKS=_blocks_text(selected_blocks),
            REVIEW_FEEDBACK=feedback or "无（首轮复核）",
        )
        review = _normalize_review(
            call_json(client, review_prompt, max_tokens=review_max_tokens), requested, proposal, selected_blocks
        )
        history.append(
            {
                "round": attempt,
                "proposal": copy.deepcopy(proposal),
                "review": copy.deepcopy(review),
                "review_block_ids": [b["block_id"] for b in selected_blocks],
            }
        )
        if review["verdict"] == "accept":
            break
        if review["verdict"] == "reject":
            break
        feedback = _review_feedback_for_retry(proposal, review)
    assert proposal is not None and review is not None
    return {
        "proposal": proposal,
        "review": review,
        "review_block_ids": [b["block_id"] for b in selected_blocks],
        "rounds": rounds,
        "history": history,
        "guidance_identity": identity,
    }


def _build_record(
    doc: dict[str, Any],
    taxonomy: dict[str, Any],
    need: dict[str, Any],
    requested: list[dict[str, Any]],
    outcome: dict[str, Any],
    *,
    model_name: str,
    built_at: str | None = None,
) -> dict[str, Any]:
    identity = outcome["guidance_identity"]
    source_hashes = label_source_hashes(
        doc,
        guidance_identity=_identity_text(identity),
        taxonomy_sha=taxonomy["sha256"],
    )
    prop_by = {(i["axis"], i["value"]): i for i in outcome["proposal"]["labels"]}
    rev_by = {(i["axis"], i["value"]): i for i in outcome["review"]["labels"]}
    guidance_verified = identity.get("status") == "verified"
    labels: list[dict[str, Any]] = []
    for req in requested:
        key = (req["axis"], req["value"])
        prop = prop_by[key]
        rev = rev_by[key]
        status = _stored_verdict(prop, rev)
        hard = (
            guidance_verified
            and status == "accepted"
            and prop["confidence"] == "high"
            and prop["status"] in {"present", "absent"}
            and rev["verdict"] == "accept"
            and bool(rev.get("evidence_ok"))
            and bool(req["hard_filter_allowed"])
        )
        human = {"required": True, "decision": None, "final_status": None}
        human["required"] = _required(
            proposal=prop,
            review=rev,
            human=human,
            hard_filter=bool(hard),
            hard_filter_allowed=bool(req["hard_filter_allowed"]),
        )
        labels.append(
            {
                "axis": req["axis"],
                "value": req["value"],
                "definition": req["definition"],
                "definition_source": req["definition_source"],
                "definition_sha256": req["definition_sha256"],
                "hard_filter_allowed": req["hard_filter_allowed"],
                "proposal": prop,
                "review": {
                    "verdict": rev["verdict"],
                    "feedback": rev.get("feedback") or "",
                    "evidence": rev.get("evidence") or [],
                    "evidence_ok": bool(rev.get("evidence_ok")),
                    "problems": rev.get("problems") or [],
                },
                "status": status,
                "confidence": prop["confidence"],
                "hard_filter": bool(hard),
                "human": human,
            }
        )
    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "doc_id": str((doc.get("meta") or {}).get("doc_id") or ""),
        "title": str((doc.get("meta") or {}).get("title") or ""),
        "built_at": built_at or _now(),
        "model": model_name,
        "label_prompt_version": label_prompt_version(),
        "guidance_prompt_version": prompts.prompt_version(),
        "taxonomy": {"version": taxonomy["version"], "sha256": taxonomy["sha256"], "path": taxonomy["source_path"]},
        "source_hashes": source_hashes,
        "guidance_identity": identity,
        "requirement": {
            "need_id": need.get("need_id") or "",
            "raw_query": need.get("raw_query") or "",
            "need_sha256": need_sha(need),
            "labels": [
                {
                    "axis": i["axis"],
                    "value": i["value"],
                    "definition": i["definition"],
                    "definition_source": i["definition_source"],
                    "definition_sha256": i["definition_sha256"],
                }
                for i in requested
            ],
        },
        "labels": labels,
        "review": outcome["review"],
        "review_rounds": outcome["rounds"],
        "review_block_ids": outcome["review_block_ids"],
        "history": outcome["history"],
        "warnings": [] if guidance_verified else ["guidance_unverified_no_hard_filter"],
    }


def _matches_existing(
    existing: dict[str, Any] | None,
    *,
    doc: dict[str, Any],
    taxonomy: dict[str, Any],
    need: dict[str, Any],
    model_name: str,
) -> bool:
    if not isinstance(existing, dict) or existing.get("schema_version") != LABEL_SCHEMA_VERSION:
        return False
    if existing.get("model") != model_name:
        return False
    if existing.get("label_prompt_version") != label_prompt_version():
        return False
    if (existing.get("requirement") or {}).get("need_sha256") != need_sha(need):
        return False
    if (existing.get("taxonomy") or {}).get("sha256") != taxonomy["sha256"]:
        return False
    if existing.get("stale"):
        return False
    return _record_is_fresh(existing, doc, taxonomy, model_name=model_name)


def _merge_human(existing: dict[str, Any] | None, record: dict[str, Any], need: dict[str, Any]) -> None:
    """Carry human decisions only for the identical requirement definition."""

    if not existing or not isinstance(existing.get("labels"), list):
        return
    old_by = {
        _label_key(str(i.get("axis") or ""), str(i.get("value") or "")): i
        for i in existing["labels"]
        if isinstance(i, dict)
    }
    same_need = (existing.get("requirement") or {}).get("need_sha256") == need_sha(need)
    for item in record["labels"]:
        old = old_by.get(_label_key(item["axis"], item["value"]))
        if not old or not old.get("human") or not old["human"].get("decision"):
            continue
        if not same_need:
            record.setdefault("warnings", []).append(
                f"human_decision_dropped_for_changed_requirement:{item['axis']}={item['value']}"
            )
            continue
        human = copy.deepcopy(old["human"])
        human["carried_over_from"] = old.get("status")
        item["human"] = human
        if human.get("decision") in {"approved", "rejected", "corrected"}:
            final = str(human.get("final_status") or "uncertain")
            item["status"] = "human_" + str(human.get("decision"))
            item["final"] = {"status": final, "confidence": "human", "decision": human.get("decision")}
            item["hard_filter"] = bool(
                item.get("hard_filter_allowed") and final in {"present", "absent"} and human.get("decision") != "rejected"
            )
            item["human"]["required"] = False


def label_build(
    out_dir: str | Path,
    doc_id: str,
    client: Any,
    *,
    need: dict[str, Any] | None = None,
    need_path: str | Path | None = None,
    taxonomy_path: str | Path | None = None,
    model_name: str | None = None,
    tree_dir: str | Path | None = None,
    review_rounds: int = 2,
    force: bool = False,
    max_review_chars: int = 24000,
    propose_max_tokens: int = 8192,
    review_max_tokens: int = 8192,
) -> dict[str, Any]:
    """Build/refresh the label record for one document and one explicit need."""

    out = Path(out_dir).expanduser().resolve()
    if need_path is not None:
        need = load_need(path=need_path)
    elif need is None:
        raise LabelError("label build 需要结构化需求（标签项 axis/value，可带 definition）")
    else:
        need = load_need(mapping=need)
    taxonomy = load_taxonomy(taxonomy_path)
    requested = _validate_requested(need, taxonomy, hard_only=True)
    doc = load_doc(out, doc_id, tree_dir=tree_dir)
    model = str(model_name or (doc.get("meta") or {}).get("model") or "")
    path = _labels_path(out, doc_id)
    existing: dict[str, Any] | None = None
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
    if not force and _matches_existing(existing, doc=doc, taxonomy=taxonomy, need=need, model_name=model):
        return {"status": "skipped", "doc_id": doc_id, "record": existing, "path": str(path)}
    outcome = _build_labels_with_review(
        client,
        doc=doc,
        requested=requested,
        model_name=model,
        review_rounds=review_rounds,
        propose_max_tokens=propose_max_tokens,
        review_max_tokens=review_max_tokens,
        max_review_chars=max_review_chars,
    )
    record = _build_record(doc, taxonomy, need, requested, outcome, model_name=model, built_at=_now())
    _merge_human(existing, record, need)
    record["human_required"] = [
        _label_key(i["axis"], i["value"])
        for i in record["labels"]
        if (i.get("human") or {}).get("required") and not (i.get("human") or {}).get("decision")
    ]
    _write_json(path, record)
    _refresh_label_index_after_change(out, doc_id)
    return {"status": "built", "doc_id": doc_id, "record": record, "path": str(path)}


def label_build_documents(
    out_dir: str | Path,
    client: Any,
    *,
    need: dict[str, Any] | None = None,
    need_path: str | Path | None = None,
    doc_ids: list[str] | None = None,
    taxonomy_path: str | Path | None = None,
    model_name: str | None = None,
    tree_dir: str | Path | None = None,
    review_rounds: int = 2,
    force: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Run label_build for documents; errors are isolated per document."""

    out = Path(out_dir).expanduser().resolve()
    if need_path is not None:
        need_obj = load_need(path=need_path)
    elif need is not None:
        need_obj = load_need(mapping=need)
    else:
        raise LabelError("label build 需要结构化需求")
    taxonomy = load_taxonomy(taxonomy_path)
    _validate_requested(need_obj, taxonomy, hard_only=True)
    docs_dir = out / "docs"
    targets = list(doc_ids) if doc_ids else sorted(p.stem for p in docs_dir.glob("*.json"))
    if not targets:
        raise LabelError("没有任何导航文档可标注；请先运行 nav build")
    built: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []
    failures_dir = out / "failures"
    for doc_id in targets:
        try:
            result = label_build(
                out,
                doc_id,
                client,
                need=need_obj,
                taxonomy_path=taxonomy["source_path"],
                model_name=model_name,
                tree_dir=tree_dir,
                review_rounds=review_rounds,
                force=force,
            )
            if result["status"] == "skipped":
                skipped.append(doc_id)
                if progress:
                    progress(f"[skip] {doc_id} label 已存在且依据未变化")
            else:
                built.append(doc_id)
                if progress:
                    progress(f"[ok] {doc_id} labels={len(result['record']['labels'])}")
                (failures_dir / f"label-{doc_id}.json").unlink(missing_ok=True)
        except Exception as exc:
            error = {
                "doc_id": doc_id,
                "stage": "labels",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "at": _now(),
            }
            _write_json(failures_dir / f"label-{doc_id}.json", error)
            failed.append({"doc_id": doc_id, "error_type": type(exc).__name__, "error": str(exc)})
            if progress:
                progress(f"[fail] {doc_id}: {type(exc).__name__}: {exc}")
    return {"built": built, "skipped": skipped, "failed": failed, "need": need_obj}


def apply_human_decision(
    out_dir: str | Path,
    doc_id: str,
    axis: str,
    value: str,
    decision: str,
    *,
    final_status: str | None = None,
    note: str = "",
    reviewer: str = "",
) -> dict[str, Any]:
    """Minimal human review: approve / reject / correct one label."""

    decision = str(decision or "").strip().lower()
    if decision not in HUMAN_DECISIONS:
        raise LabelError("人工决定必须是 approved / rejected / corrected")
    path = _labels_path(out_dir, doc_id)
    record = load_label_record(out_dir, doc_id)
    if not record or record.get("schema_version") != LABEL_SCHEMA_VERSION:
        raise LabelError(f"找不到可用的 label 记录：{path}")
    items = record.get("labels") or []
    target = next((i for i in items if i.get("axis") == axis and i.get("value") == value), None)
    if target is None:
        raise LabelError(f"该文档没有待审 label：{axis}={value}")
    if decision == "approved":
        if final_status is None:
            prop_status = (target.get("proposal") or {}).get("status")
            final = prop_status if prop_status in {"present", "absent"} else "uncertain"
            if final == "uncertain":
                raise LabelError("提议状态不确定，不能直接 approve；请使用 corrected 并给出 present/absent/uncertain")
        else:
            final = str(final_status).strip().lower()
        if final not in STATUSES:
            raise LabelError("人工最终状态必须是 present / absent / uncertain")
    elif decision == "rejected":
        # Rejecting the AI's call makes it uncertain, never a hidden negative.
        final = "uncertain"
    else:  # corrected
        if final_status is None:
            raise LabelError("corrected 需要明确 final_status（present/absent/uncertain）")
        final = str(final_status).strip().lower()
        if final not in STATUSES:
            raise LabelError("人工最终状态必须是 present / absent / uncertain")
    human = {
        "decision": decision,
        "final_status": final,
        "note": _clean_text(note, 2000),
        "reviewer": _clean_text(reviewer, 120),
        "decided_at": _now(),
    }
    target["human"] = {**(target.get("human") or {}), **human, "required": False}
    target["status"] = "human_" + decision
    target["final"] = {
        "status": final,
        "confidence": "human",
        "decision": decision,
        "note": human["note"],
        "decided_at": human["decided_at"],
    }
    target["hard_filter"] = bool(
        target.get("hard_filter_allowed") and final in {"present", "absent"} and decision != "rejected"
    )
    if target.get("hard_filter"):
        record.setdefault("human_decisions", {})[_label_key(axis, value)] = copy.deepcopy(human)
    record["human_required"] = [
        _label_key(i["axis"], i["value"])
        for i in items
        if (i.get("human") or {}).get("required") and not (i.get("human") or {}).get("decision")
    ]
    record["updated_at"] = _now()
    _write_json(path, record)
    _refresh_label_index_after_change(out_dir, doc_id)
    return record


def release_human_claim(out_dir: str | Path, doc_id: str, axis: str, value: str) -> dict[str, Any]:
    """Undo a human claim so the item returns to the queue."""

    record = load_label_record(out_dir, doc_id)
    if not record:
        raise LabelError(f"找不到 label 记录：{doc_id}")
    target = next((i for i in record.get("labels") or [] if i.get("axis") == axis and i.get("value") == value), None)
    if target is None:
        raise LabelError(f"该文档没有此 label：{axis}={value}")
    human = target.get("human") or {}
    prop = target.get("proposal") or {}
    rev = target.get("review") or {}
    human["required"] = _required(
        proposal=prop,
        review=rev,
        human={},
        hard_filter=bool(
            target.get("hard_filter_allowed")
            and prop.get("status") in {"present", "absent"}
            and prop.get("confidence") == "high"
            and rev.get("verdict") == "accept"
            and rev.get("evidence_ok")
        ),
        hard_filter_allowed=bool(target.get("hard_filter_allowed")),
    )
    human["decision"] = None
    human["final_status"] = None
    human["notes_claim_released"] = True
    target["human"] = human
    target["status"] = _stored_verdict(
        {"status": prop.get("status", "uncertain"), "confidence": prop.get("confidence", "low")},
        {"verdict": rev.get("verdict", "uncertain")},
    )
    target.pop("final", None)
    target["hard_filter"] = bool(
        target["status"] == "accepted"
        and prop.get("status") in {"present", "absent"}
        and prop.get("confidence") == "high"
        and rev.get("verdict") == "accept"
        and rev.get("evidence_ok")
        and target.get("hard_filter_allowed")
    )
    record.get("human_decisions", {}).pop(_label_key(axis, value), None)
    record["human_required"] = [
        _label_key(i["axis"], i["value"])
        for i in record.get("labels") or []
        if (i.get("human") or {}).get("required") and not (i.get("human") or {}).get("decision")
    ]
    record["updated_at"] = _now()
    _write_json(_labels_path(out_dir, doc_id), record)
    _refresh_label_index_after_change(out_dir, doc_id)
    return record


def review_queue(out_dir: str | Path) -> dict[str, Any]:
    """Collect label items that need human attention (never silently dropped)."""

    out = Path(out_dir).expanduser().resolve()
    pending: list[dict[str, Any]] = []
    spotcheck: list[dict[str, Any]] = []
    labels_dir = out / "labels"
    if labels_dir.is_dir():
        for path in sorted(labels_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(record, dict) or record.get("schema_version") != LABEL_SCHEMA_VERSION:
                continue
            for item in record.get("labels") or []:
                base = {
                    "doc_id": record.get("doc_id") or path.stem,
                    "title": record.get("title") or "",
                    "axis": item.get("axis"),
                    "value": item.get("value"),
                    "status": item.get("status"),
                    "confidence": item.get("confidence"),
                    "definition": item.get("definition"),
                    "proposal": item.get("proposal"),
                    "review": item.get("review"),
                    "human": item.get("human"),
                    "need_id": (record.get("requirement") or {}).get("need_id") or "",
                }
                human = item.get("human") or {}
                if human.get("required") and not human.get("decision"):
                    pending.append(base)
                elif item.get("hard_filter"):
                    spotcheck.append(base)
    payload = {"pending": pending, "accepted_for_spotcheck": spotcheck}
    _write_json(out / "label_review_queue.json", payload)
    return payload
