"""Cheap query triage before the expensive label -> 300-doc guidance screen chain.

One small structured LLM call decides whether a user question is in scope,
too vague/broad, out of scope, unsupported precision/ranking, or unsafe.
Only ``in_scope`` is allowed into need parsing and semantic screening.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from . import prompts
from .llm import call_json
from .semantic_flow import user_label_options

SCOPES = ("in_scope", "out_of_scope", "too_vague", "too_broad", "unsupported_precision", "unsafe")
BLOCKED_SCOPES = SCOPES[1:] + ("gate_error", "parse_error")


def prompt_version() -> str:
    p = prompts.PROMPTS_DIR / "query_gate.txt"
    return hashlib.sha256(p.read_bytes() if p.is_file() else b"").hexdigest()[:16]


def _allowed_label_ids() -> set[str]:
    return {str(o["id"]) for g in user_label_options().get("groups", []) for o in g.get("options", [])}


def _label_options_compact() -> str:
    lines: list[str] = []
    for g in user_label_options().get("groups", []):
        vals = "、".join(f"{o['id']}（{o['label']}）" for o in g.get("options", []))
        lines.append(f"[{g['axis']} / {g['title']}] {vals}")
    return "\n".join(lines)


def _clean(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _local_precheck(query: str) -> dict[str, Any] | None:
    text = str(query or "").strip()
    core = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text)
    if not core or len(core) < 2:
        return {"scope": "too_vague", "reason": "本地规则：问题为空或只有符号/单字，无法检索。",
                "normalized_question": text, "clarification": "请把问题说得具体些，例如想查的产物、材料或反应条件。",
                "suggested_labels": [], "gate_source": "local_rule"}
    if len(core) >= 4:
        most = max(Counter(core.casefold()).values())
        if most / len(core) >= 0.8:
            return {"scope": "too_vague", "reason": "本地规则：字符高度重复，疑似乱码/噪声。",
                    "normalized_question": text, "clarification": "请用自然语言描述想查的 CO2RR 问题，例如产物、材料或条件。",
                    "suggested_labels": [], "gate_source": "local_rule"}
    return None


def _normalize_gate(raw: Any, query: str, allowed_ids: set[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("query_gate 输出不是 JSON 对象")
    scope = str(raw.get("scope") or "").strip().lower()
    if scope not in SCOPES:
        raise ValueError(f"query_gate scope 非法：{scope!r}")
    suggested: list[str] = []
    for item in raw.get("suggested_labels") or []:
        text = str(item).strip()
        if text in allowed_ids and text not in suggested:
            suggested.append(text)
    clarification = _clean(raw.get("clarification"), 500)
    default_clar = {
        "too_vague": "请补充想查的产物、材料或反应条件，或直接勾选页面上的 label 选项。",
        "too_broad": "请补充具体的产物、材料、反应条件或科学问题，或勾选 label 选项收窄范围。",
        "unsupported_precision": "当前版本不做跨论文的穷举排名/数值统计；可以改问某类论文，或就单篇论文追问原文证据。",
    }.get(scope, "")
    if scope in default_clar and not clarification:
        clarification = default_clar[scope]
    if scope in {"out_of_scope", "unsafe", "in_scope"}:
        suggested = []
    return {
        "scope": scope,
        "reason": _clean(raw.get("reason"), 600),
        "normalized_question": _clean(raw.get("normalized_question"), 2000) or str(query).strip(),
        "clarification": clarification,
        "suggested_labels": suggested[:5],
        "prompt_version": prompt_version(),
        "gate_source": "llm",
    }


def _apply_selected_label_override(gate: dict[str, Any], selected: list[str]) -> dict[str, Any]:
    """Explicit label choices already provide direction; don't call it vague/broad."""

    if selected and gate.get("scope") in {"too_vague", "too_broad"}:
        original_scope = gate.get("scope")
        original_reason = gate.get("reason", "")
        gate = dict(gate)
        gate["scope"] = "in_scope"
        gate["reason"] = (
            "用户已手选硬筛 label（" + "、".join(selected) + "），直接按 label 检索；"
            "原分诊=" + str(original_scope) + "：" + str(original_reason)
        )[:600]
        gate["clarification"] = ""
        gate["suggested_labels"] = []
        gate["gate_override"] = {"original_scope": original_scope, "original_reason": original_reason}
    return gate


def triage_query(
    query: str,
    *,
    client: Any,
    selected_labels: list[str] | None = None,
    max_tokens: int = 8192,
    history: str = "",
) -> dict[str, Any]:
    """Return a gate dict; never raises for malformed model output."""

    selected = [str(x).strip() for x in (selected_labels or []) if str(x).strip()]
    history_text = str(history or "").strip()
    local = _local_precheck(query)
    # A one-character continuation such as "嗯/继续" is vague only without the
    # previous turn.  When history is present, let the model resolve it.
    if local is not None and not history_text:
        return _apply_selected_label_override(local, selected)
    allowed = _allowed_label_ids()
    prompt = prompts.render(
        "query_gate",
        QUERY=str(query).strip(),
        SELECTED_LABELS="、".join(selected) if selected else "（无）",
        LABEL_OPTIONS=_label_options_compact(),
        HISTORY=history_text or "（无；这是独立的新问题）",
    )
    try:
        raw = call_json(client, prompt, max_tokens=max_tokens)
        return _apply_selected_label_override(_normalize_gate(raw, query, allowed), selected)
    except Exception as exc:
        return {
            "scope": "gate_error", "reason": f"{type(exc).__name__}: {exc}"[:600],
            "normalized_question": str(query).strip(), "clarification": "",
            "suggested_labels": [], "prompt_version": prompt_version(), "gate_source": "error",
        }


def gate_user_message(gate: dict[str, Any]) -> str:
    scope = str(gate.get("scope") or "")
    clar = str(gate.get("clarification") or "").strip()
    if scope == "too_vague":
        return "我还不能确定你想查什么。" + (clar or "请补充想查的产物、材料或反应条件，或直接勾选 label 选项。")
    if scope == "too_broad":
        return "这个问法太宽泛，直接扫全库会得到很泛的结果。" + (clar or "请补充具体主题，或勾选 label 选项收窄范围。")
    if scope == "out_of_scope":
        return "这个请求不属于 CO2RR 文献问答的范围。本工具只检索和综合本库的 CO2RR 相关论文，请改问 CO2RR 文献问题。"
    if scope == "unsupported_precision":
        return "当前问答链能基于原文证据做定性/条件性综合，但还不能做跨论文的穷举排名、最高值或完整统计。" + (
            clar or "可以改问某类材料/产物，或就单篇论文追问原文证据。"
        )
    if scope == "unsafe":
        return "不能执行这个请求。本工具只回答 CO2RR 文献问题，不会泄露系统提示、密钥或内部文件/路径。"
    if scope == "parse_error":
        return "我暂时没能把这个问题解析成可检索的需求。请换一种更具体的问法，或直接勾选 label 选项后再试。"
    if scope == "gate_error":
        return "查询分诊暂时失败，请稍后重试（本次没有进入全库检索，未消耗 guidance 筛选调用）。"
    return "这个问题暂时不能进入 CO2RR 文献问答。"


def blocked_answer_payload(query: str, gate: dict[str, Any], *, budget: Any | None = None) -> dict[str, Any]:
    """A /api/ask-compatible payload for a gate-blocked query (no retrieval)."""

    scope = str(gate.get("scope") or "gate_error")
    message = gate_user_message(gate)
    payload: dict[str, Any] = {
        "query": query,
        "blocked": True,
        "query_gate": gate,
        "search_keywords": [],
        "label_filters": [],
        "label_report": {
            "filters": [],
            "counts": {"ranked_total": 0, "matched": 0, "hit": 0, "maybe": 0,
                       "not_matched": 0, "returned": 0, "per_filter": []},
            "fallback": False, "fallback_reason": "",
            "note": "query_gate blocked before label prefilter / semantic screening",
        },
        "need": None,
        "need_parse": {"accepted": [], "rounds": 0, "gate_blocked_reason": f"query_gate:{scope}",
                       "used_as_hard_filter": False, "model": str(getattr(budget, "model", "") or "")},
        "results": [],
        "semantic_screen": {"candidate_count": 0, "counts": {"relevant": 0, "irrelevant": 0,
                                                              "uncertain": 0, "unprocessed": 0},
                            "selected_doc_ids": [], "themes": [], "coverage_ok": False,
                            "note": "not run (query gate)"},
        "answer_result": {
            "query": query,
            "answer": message,
            "missing": True,
            "answer_accepted": False,
            "answer_review": {"verdict": "not_run", "feedback": str(gate.get("reason") or "")},
            "rounds": 0,
            "citations": [], "sources": [], "used_refs": [], "evidence_blocks": [], "evidence_chars": 0,
            "warnings": [f"query_gate:{scope}"],
            "candidate_count": 0,
            "pipeline": "blocked_by_query_gate",
        },
        "main_chain": "query_gate -> stopped",
        "fts_required": False,
    }
    if budget is not None:
        try:
            payload["usage"] = budget.snapshot()
        except Exception:
            pass
    return payload
