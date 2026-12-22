"""Structured user-need boundary for the label layer.

A natural-language question is parsed by an LLM into an explicit
``{"need_id", "raw_query", "labels": [{axis, value, definition}]}`` object.
The parse is an AI proposal followed by an independent AI review (retry on
revise / uncertain); code only validates the controlled vocabulary, applies
the verdicts and computes stable hashes.  It never guesses a filter from
keywords.

The label layer stays the only authority on what a label means: a need only
chooses axis/value from ``taxonomy.policy.hard_filter_axes`` and may narrow
the wording into ``definition`` (empty means "use the taxonomy default").
Only labels accepted by the reviewer with proposer confidence ``high`` enter
the emitted need.  If nothing survives, the need has no labels and
``initial_search`` performs no hard filter at all.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

NEED_SCHEMA_VERSION = "need-parse-1"
NEED_PROMPT_NAMES = ("need_parse", "need_review")
REVIEW_VERDICTS = frozenset({"accept", "revise", "reject", "uncertain"})
CONFIDENCES = frozenset({"high", "medium", "low"})


class NeedParserError(ValueError):
    """Raised when the query or an LLM need-parse response cannot be used."""


class NeedParserNotImplemented(NotImplementedError):
    """Deprecated compatibility name; the natural-language parser now exists."""


def _clean_definition(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} 的 definition 必须是字符串")
    text = " ".join(value.split()).strip()
    if len(text) > 2000:
        raise ValueError(f"{what} 的 definition 过长（超过 2000 字符）")
    return text


def load_need(path: str | Path | None = None, *, mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read and normalize an explicit requirement JSON.

    Shape: {"need_id": "...", "raw_query": "...",
            "definitions": {"axis": {"value": "definition"} or {"_all": "definition"}},
            "labels": [{"axis": "...", "value": "...", "definition": "..."}]}
    ``raw_query`` is recorded only; this module never interprets it.
    """

    if path is not None:
        p = Path(path).expanduser().resolve()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"需求文件无法解析：{p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"需求文件必须是 JSON 对象：{p}")
        # ``out/needs/<need_id>.json`` saved by save_need_audit wraps the need
        # next to its proposal/review audit; accept that envelope as a need file
        # so `nav label build --need-file out/needs/<id>.json` works directly.
        if isinstance(data.get("need"), dict) and ("audit" in data or "need_parse" in data):
            data = data["need"]
        return normalize_need(data)
    if mapping is None:
        return {"need_id": "", "raw_query": "", "labels": []}
    return normalize_need(mapping)


def normalize_need(data: dict[str, Any]) -> dict[str, Any]:
    """Validate explicit variants and deduplicate equivalent requirements.

    Also accepts the alternate spelling ``definition`` as a top-level object
    mapping ``"axis=value"`` (or ``"axis"``) to definition strings.
    """

    if not isinstance(data, dict):
        raise ValueError("结构化需求必须是 JSON 对象")
    need_id = str(data.get("need_id") or "").strip()
    if len(need_id) > 120:
        raise ValueError("need_id 过长（最多 120 字符）")
    raw_query = str(data.get("raw_query") or "").strip()
    specs: dict[tuple[str, str], str] = {}

    def add(axis: Any, value: Any, definition: Any = "") -> None:
        a = str(axis or "").strip()
        v = str(value or "").strip()
        if not a or not v:
            raise ValueError("结构化需求中的 axis 和 value 不能为空")
        text = _clean_definition(definition if definition is not None else "", f"{a}={v}")
        key = (a, v)
        if key in specs and specs[key] and text and specs[key] != text:
            raise ValueError(f"同一需求中 {a}={v} 出现了互相矛盾的 definition")
        if text or key not in specs:
            specs[key] = text

    raw_defs = data.get("definitions") or {}
    if isinstance(raw_defs, dict):
        for axis, values in raw_defs.items():
            if isinstance(values, str):
                specs[(str(axis).strip(), "*")] = _clean_definition(values, f"{axis}.*")
            elif isinstance(values, dict):
                for value, definition in values.items():
                    key = (str(axis).strip(), str(value).strip())
                    if key[0] and key[1]:
                        specs.setdefault(key, "")
                        if definition:
                            specs[key] = _clean_definition(definition, f"{key[0]}={key[1]}")
            else:
                raise ValueError(f"definitions[{axis!r}] 必须是字符串或对象")
    elif raw_defs:
        raise ValueError("definitions 必须是对象")

    raw_definition = data.get("definition")
    if raw_definition:
        if not isinstance(raw_definition, dict):
            raise ValueError("definition 必须是对象")
        for key, definition in raw_definition.items():
            if "=" in str(key):
                axis, value = str(key).split("=", 1)
                add(axis, value, definition)
            elif isinstance(definition, str):
                specs[(str(key).strip(), "*")] = _clean_definition(definition, f"{key}.*")
            else:
                raise ValueError(f"definition[{key!r}] 必须是字符串")

    raw_labels = data.get("labels") or []
    if not isinstance(raw_labels, list):
        raise ValueError("labels 必须是数组")
    for item in raw_labels:
        if isinstance(item, str):
            if "=" not in item:
                raise ValueError(f"labels 字符串项需要 axis=value：{item!r}")
            axis, value = item.split("=", 1)
            add(axis, value, "")
        elif isinstance(item, dict):
            axis = item.get("axis")
            value = item.get("value")
            definition = item.get("definition", "")
            add(axis, value, definition)
        else:
            raise ValueError("labels 的每一项必须是对象或 axis=value 字符串")

    labels: list[dict[str, str]] = []
    for (axis, value), definition in specs.items():
        if axis == "" or value == "":
            raise ValueError("结构化需求中的 axis 和 value 不能为空")
        labels.append({"axis": axis, "value": value, "definition": definition})
    labels.sort(key=lambda item: (item["axis"], item["value"]))
    # Wildcard definitions stay separately; they are not concrete labels.
    concrete = [item for item in labels if item["value"] != "*"]
    wildcards = {item["axis"]: item["definition"] for item in labels if item["value"] == "*"}
    for item in concrete:
        if not item["definition"] and wildcards.get(item["axis"]):
            item["definition"] = wildcards[item["axis"]]
    return {"need_id": need_id, "raw_query": raw_query, "labels": concrete}


def _sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def definition_sha(definition: str) -> str:
    return hashlib.sha256(" ".join(definition.split()).strip().encode("utf-8")).hexdigest()


def need_sha(need: dict[str, Any]) -> str:
    """Fingerprint only the semantic requirement (labels + definitions).

    ``need_id`` and ``raw_query`` are recorded for traceability but do not
    affect what is being judged.
    """

    return _sha(
        [
            {"axis": item["axis"], "value": item["value"], "definition": item.get("definition", "")}
            for item in sorted(need.get("labels") or [], key=lambda x: (x["axis"], x["value"]))
        ]
    )


def need_from_filters(filters: list[tuple[str, str]] | None) -> dict[str, Any]:
    """Turn manual ``--label axis=value`` filters into an explicit requirement."""

    return normalize_need({"labels": [{"axis": a, "value": v} for a, v in (filters or [])]})


# ---------------------------------------------------------------------------
# Natural-language need parsing: AI proposal + independent AI review + code
# ---------------------------------------------------------------------------


def _short_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text if len(text) <= limit else text[:limit]


def need_prompt_version() -> str:
    """Prompt-only version for the need parser (does not disturb nav's build cache)."""

    from . import prompts

    digest = hashlib.sha256()
    for name in NEED_PROMPT_NAMES:
        path = prompts.PROMPTS_DIR / f"{name}.txt"
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def filter_label_catalog(taxonomy: dict[str, Any]) -> str:
    """Render only the hard-filter-allowed axes/values and their default criteria."""

    hard = taxonomy.get("hard_filter_axes") or {}
    axes = taxonomy.get("axes") or {}
    lines: list[str] = []
    for axis, spec in axes.items():
        allowed = hard.get(axis)
        if not allowed:
            continue
        lines.append(f"[{axis}]")
        for value, definition in (spec.get("labels") or {}).items():
            if value in allowed:
                lines.append(f"- {value}: {definition}")
        lines.append("")
    return "\n".join(lines).strip()


def _proposal_for_prompt(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "labels": proposal.get("labels") or [],
        "unsupported": proposal.get("unsupported") or [],
        "notes": proposal.get("notes") or "",
    }


def _normalize_need_proposal(obj: Any, taxonomy: dict[str, Any]) -> dict[str, Any]:
    """Validate a need proposal against the *hard-filter* part of the taxonomy.

    Anything outside the controlled vocabulary is dropped and recorded in
    ``invalid``; it can never become a filter condition.
    """

    if not isinstance(obj, dict) or not isinstance(obj.get("labels"), list):
        raise NeedParserError("需求解析 AI 没有返回 labels 数组")
    hard = taxonomy.get("hard_filter_axes") or {}
    labels: list[dict[str, Any]] = []
    invalid: list[str] = []
    seen: set[tuple[str, str]] = set()
    for raw in obj.get("labels") or []:
        if not isinstance(raw, dict):
            invalid.append("labels 中存在非对象项")
            continue
        axis = str(raw.get("axis") or "").strip()
        value = str(raw.get("value") or "").strip()
        if axis not in hard or value not in (hard.get(axis) or set()):
            invalid.append(f"{axis}={value} 不在可硬筛词表内，已丢弃")
            continue
        key = (axis, value)
        if key in seen:
            continue
        seen.add(key)
        # Labels use the FIXED taxonomy-default definition.  A per-query
        # definition override was part of the earlier (too expensive / not
        # reusable) design; a non-empty definition is rejected here.
        raw_definition = raw.get("definition") or ""
        if isinstance(raw_definition, str) and raw_definition.strip():
            invalid.append(
                f"{axis}={value} 的 definition 必须留空（固定 taxonomy 口径）；收到：{_short_text(raw_definition, 120)}"
            )
            continue
        definition = ""
        confidence = str(raw.get("confidence") or "").strip().lower()
        if confidence not in CONFIDENCES:
            confidence = "low"
        labels.append(
            {
                "axis": axis,
                "value": value,
                "definition": definition,
                "confidence": confidence,
                "quote": _short_text(raw.get("quote"), 500),
                "reason": _short_text(raw.get("reason"), 1000),
            }
        )
    unsupported = [
        _short_text(item, 500)
        for item in (obj.get("unsupported") or [])
        if isinstance(item, (str, int, float)) and str(item).strip()
    ][:20]
    return {
        "labels": labels,
        "invalid": invalid,
        "unsupported": unsupported,
        "notes": _short_text(obj.get("notes"), 1000),
    }


def _normalize_need_review(obj: Any, proposed: list[dict[str, Any]]) -> dict[str, Any]:
    """Normalize the independent reviewer output.

    Missing / malformed per-label verdicts become ``uncertain`` -- never an
    implicit accept.  ``missing`` is a list of axis/value the reviewer thinks
    the proposer omitted (not directly adopted; it triggers another round).
    """

    if not isinstance(obj, dict):
        raise NeedParserError("需求解析复核 AI 的输出不是 JSON 对象")
    raw_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in obj.get("labels") or []:
        if not isinstance(raw, dict):
            continue
        key = (str(raw.get("axis") or "").strip(), str(raw.get("value") or "").strip())
        if key in raw_by_key:
            continue
        verdict = str(raw.get("verdict") or "").strip().lower()
        if verdict not in REVIEW_VERDICTS:
            verdict = "uncertain"
        raw_by_key[key] = {
            "axis": key[0],
            "value": key[1],
            "verdict": verdict,
            "feedback": _short_text(raw.get("feedback"), 2000),
        }
    reviewed: list[dict[str, Any]] = []
    for item in proposed:
        key = (item["axis"], item["value"])
        row = raw_by_key.get(key)
        if row is None:
            row = {
                "axis": key[0],
                "value": key[1],
                "verdict": "uncertain",
                "feedback": "独立复核没有对这个 label 给出逐条 verdict，按 uncertain 处理。",
            }
        reviewed.append(row)
    missing: list[dict[str, str]] = []
    for raw in obj.get("missing") or []:
        if isinstance(raw, dict):
            axis = str(raw.get("axis") or "").strip()
            value = str(raw.get("value") or "").strip()
            if axis and value:
                missing.append({"axis": axis, "value": value})
    overall = str(obj.get("verdict") or "").strip().lower()
    if overall not in REVIEW_VERDICTS:
        overall = "uncertain"
    return {
        "verdict": overall,
        "feedback": _short_text(obj.get("feedback"), 2000),
        "labels": reviewed,
        "missing": missing,
        "notes": _short_text(obj.get("notes"), 1000),
    }


def _need_feedback_for_retry(proposal: dict[str, Any], review: dict[str, Any]) -> str:
    """Compact reviewer feedback fed back to the proposer on the next round."""

    payload = {
        "overall": {"verdict": review.get("verdict"), "feedback": review.get("feedback")},
        "labels": [
            {
                "axis": item["axis"],
                "value": item["value"],
                "verdict": item["verdict"],
                "feedback": item.get("feedback") or "",
            }
            for item in review.get("labels") or []
            if item.get("verdict") != "accept"
        ],
        "missing": review.get("missing") or [],
        "invalid": proposal.get("invalid") or [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def understand_user_need(
    query: str,
    *,
    client: Any,
    taxonomy: dict[str, Any] | None = None,
    review_rounds: int = 2,
    max_tokens: int = 8192,
    review_max_tokens: int = 8192,
) -> dict[str, Any]:
    """Natural language question -> reviewed structured need + audit trail.

    Returns ``{"need": <normalized need>, "audit": {...}}``.

    Only labels that (a) came from the hard-filter taxonomy, (b) had
    proposer confidence ``high`` and (c) received an explicit ``accept`` from
    the independent reviewer in the final round enter ``need.labels``.
    Everything else is kept in the audit.  A question with no robust filter
    yields ``need.labels == []`` (no hard filter downstream).
    """

    if client is None:
        raise NeedParserError(
            "自然语言需求解析需要 LLM client；请通过 CLI/服务配置 DEEPSEEK_API_KEY，"
            "或先手工传入结构化需求。"
        )
    text = str(query or "").strip()
    if not text:
        raise ValueError("用户问题不能为空")
    if review_rounds < 1:
        raise ValueError("review_rounds 至少为 1：需求解析必须经过独立 AI 复核")
    if taxonomy is None:
        from .labels import load_taxonomy

        taxonomy = load_taxonomy()
    if "axes" not in taxonomy or "hard_filter_axes" not in taxonomy:
        raise NeedParserError("taxonomy 必须是 nav.labels.load_taxonomy() 的返回值")

    from . import prompts
    from .llm import call_json

    catalog = filter_label_catalog(taxonomy)
    feedback = ""
    history: list[dict[str, Any]] = []
    proposal: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    rounds = 0
    for attempt in range(1, review_rounds + 1):
        rounds = attempt
        parse_prompt = prompts.render(
            "need_parse",
            QUERY=text,
            CATALOG=catalog,
            REVIEW_FEEDBACK=feedback or "无（首轮提议）",
        )
        proposal = _normalize_need_proposal(call_json(client, parse_prompt, max_tokens=max_tokens), taxonomy)
        review_prompt = prompts.render(
            "need_review",
            QUERY=text,
            CATALOG=catalog,
            PROPOSAL=json.dumps(_proposal_for_prompt(proposal), ensure_ascii=False, indent=2),
            REVIEW_FEEDBACK=feedback or "无（首轮复核）",
        )
        review = _normalize_need_review(
            call_json(client, review_prompt, max_tokens=review_max_tokens), proposal["labels"]
        )
        history.append(
            {
                "round": attempt,
                "proposal": copy_json(proposal),
                "review": copy_json(review),
            }
        )
        unresolved = [item for item in review["labels"] if item["verdict"] in {"revise", "uncertain"}]
        if not unresolved and not review["missing"] and not proposal["invalid"]:
            break
        if attempt == review_rounds:
            break
        feedback = _need_feedback_for_retry(proposal, review)

    assert proposal is not None and review is not None
    # The reviewer's overall verdict is a veto: malformed/missing or an
    # explicit uncertain/reject answer must not still drive a hard label
    # filter through per-label accepts.  ``revise`` with individually accepted
    # labels is allowed to contribute those accepted labels (the per-label
    # verdicts remain the structured contract).
    gate_blocked = ""
    overall_verdict = str(review.get("verdict") or "").strip().lower()
    if overall_verdict in {"reject", "uncertain"}:
        gate_blocked = f"overall_review_{overall_verdict}"
    elif review.get("missing"):
        gate_blocked = "review_reported_missing"
    review_by_key = {(item["axis"], item["value"]): item for item in review["labels"]}
    accepted: list[dict[str, Any]] = []
    accepted_details: list[dict[str, Any]] = []
    not_used: list[dict[str, Any]] = []
    for item in proposal["labels"]:
        verdict = review_by_key.get((item["axis"], item["value"]), {})
        if (
            not gate_blocked
            and verdict.get("verdict") == "accept"
            and item["confidence"] == "high"
        ):
            accepted.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "definition": item["definition"],
                }
            )
            resolved_definition = item["definition"] or (
                ((taxonomy.get("axes") or {}).get(item["axis"]) or {}).get("labels") or {}
            ).get(item["value"], "")
            accepted_details.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "definition": item["definition"],
                    "resolved_definition": resolved_definition,
                    "confidence": item["confidence"],
                    "quote": item["quote"],
                    "reason": item["reason"],
                }
            )
        else:
            not_used.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "confidence": item["confidence"],
                    "review_verdict": verdict.get("verdict", "uncertain"),
                    "feedback": verdict.get("feedback", ""),
                }
            )
    need = normalize_need({"raw_query": text, "labels": accepted})
    digest = need_sha(need)
    need["need_id"] = f"nl-{digest[:12]}"
    model_name = str(getattr(client, "model", "") or "")
    audit = {
        "schema_version": NEED_SCHEMA_VERSION,
        "query": text,
        "need_id": need["need_id"],
        "need_sha256": digest,
        "model": model_name,
        "prompt_version": need_prompt_version(),
        "taxonomy_version": str(taxonomy.get("version") or ""),
        "taxonomy_sha256": str(taxonomy.get("sha256") or ""),
        "rounds": rounds,
        "review_rounds": review_rounds,
        "accepted": [f"{i['axis']}={i['value']}" for i in accepted],
        "accepted_details": accepted_details,
        "not_used": not_used,
        "proposal": proposal,
        "review": review,
        "history": history,
        "overall_verdict": overall_verdict,
        "gate_blocked_reason": gate_blocked,
        "used_as_hard_filter": bool(accepted),
        "rule": (
            "only labels from the hard-filter taxonomy with proposer confidence=high and an explicit "
            "independent-review accept enter the need; uncertain/revise/reject/absent labels never filter"
        ),
    }
    return {"need": need, "audit": audit}


def copy_json(value: Any) -> Any:
    """Small local deep-copy helper (keeps this module dependency-free)."""

    return json.loads(json.dumps(value, ensure_ascii=False))


def parse_user_need(
    query: str,
    *,
    client: Any = None,
    taxonomy: dict[str, Any] | None = None,
    review_rounds: int = 2,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Natural language question -> structured requirement (need only).

    The reviewed details live in :func:`understand_user_need`'s ``audit``.
    """

    return understand_user_need(
        query,
        client=client,
        taxonomy=taxonomy,
        review_rounds=review_rounds,
        max_tokens=max_tokens,
    )["need"]


def parse_user_need_once(
    query: str,
    *,
    client: Any,
    taxonomy: dict[str, Any] | None = None,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Single-pass need parsing without any LLM reviewer.

    One model call turns the question into hard-filter label candidates; only
    ``confidence=high`` candidates are used.  Medium/low candidates stay in the
    audit as not used.  This deliberately has no second-opinion round.
    """

    if client is None:
        raise NeedParserError("自然语言需求解析需要 LLM client")
    text = str(query or "").strip()
    if not text:
        raise ValueError("用户问题不能为空")
    if taxonomy is None:
        from .labels import load_taxonomy

        taxonomy = load_taxonomy()
    if "axes" not in taxonomy or "hard_filter_axes" not in taxonomy:
        raise NeedParserError("taxonomy 必须是 nav.labels.load_taxonomy() 的返回值")

    from . import prompts
    from .llm import call_json

    catalog = filter_label_catalog(taxonomy)
    proposal = _normalize_need_proposal(
        call_json(
            client,
            prompts.render(
                "need_parse",
                QUERY=text,
                CATALOG=catalog,
                REVIEW_FEEDBACK="无（单轮解析，无复核）",
            ),
            max_tokens=max_tokens,
        ),
        taxonomy,
    )
    accepted: list[dict[str, Any]] = []
    accepted_details: list[dict[str, Any]] = []
    not_used: list[dict[str, Any]] = []
    for item in proposal["labels"]:
        if item["confidence"] == "high":
            accepted.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "definition": item["definition"],
                }
            )
            resolved_definition = (
                ((taxonomy.get("axes") or {}).get(item["axis"]) or {}).get("labels") or {}
            ).get(item["value"], "")
            accepted_details.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "definition": item["definition"],
                    "resolved_definition": resolved_definition,
                    "confidence": item["confidence"],
                    "quote": item["quote"],
                    "reason": item["reason"],
                }
            )
        else:
            not_used.append(
                {
                    "axis": item["axis"],
                    "value": item["value"],
                    "confidence": item["confidence"],
                    "review_verdict": "not_reviewed",
                    "feedback": "单轮解析：只采用 confidence=high 的候选，没有复核",
                }
            )
    need = normalize_need({"raw_query": text, "labels": accepted})
    digest = need_sha(need)
    need["need_id"] = f"nl-{digest[:12]}"
    audit = {
        "schema_version": NEED_SCHEMA_VERSION,
        "query": text,
        "need_id": need["need_id"],
        "need_sha256": digest,
        "model": str(getattr(client, "model", "") or ""),
        "prompt_version": need_prompt_version(),
        "taxonomy_version": str(taxonomy.get("version") or ""),
        "taxonomy_sha256": str(taxonomy.get("sha256") or ""),
        "rounds": 1,
        "review_rounds": 0,
        "reviewed": False,
        "accepted": [f"{i['axis']}={i['value']}" for i in accepted],
        "accepted_details": accepted_details,
        "not_used": not_used,
        "proposal": proposal,
        "review": None,
        "overall_verdict": "not_reviewed",
        "gate_blocked_reason": "",
        "used_as_hard_filter": bool(accepted),
        "rule": "single-pass need parse; confidence=high labels only; no LLM review",
    }
    return {"need": need, "audit": audit}


def save_need_audit(out_dir: str | Path, result: dict[str, Any]) -> Path:
    """Persist the latest parse audit for a need at ``out/needs/<need_id>.json``."""

    from .labels import _write_json  # reuse the same atomic writer

    need = result.get("need") or {}
    need_id = str(need.get("need_id") or "unknown")
    path = Path(out_dir).expanduser().resolve() / "needs" / f"{need_id}.json"
    _write_json(path, result)
    return path
