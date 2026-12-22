"""Language boundary for Claude calls.

Hard rule (see repository AGENTS.md): application code must not call Claude
directly.  Every Claude request goes through this gateway:

    Chinese prompt -> DeepSeek translation to English -> Claude (English JSON)
    -> DeepSeek translation back to Chinese -> existing Chinese pipeline

The Anthropic client is only constructed inside ``build_hybrid_client`` /
``ClaudeTranslationGateway``.  DeepSeek is the translator.  Structural data
(JSON keys, numbers, ids, citation markers, verbatim quote fields) is never
translated; JSON structure and citation markers are validated after the
round-trip.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import prompts
from .anthropic_client import AnthropicMessagesClient
from .bridge import parse_json_object
from .llm import CachedChatClient

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MARKER_RE = re.compile(r"\[(\d+)\]")

# Prompt kinds that are reasoning / synthesis / review and therefore go to
# Claude in the hybrid mode.  Everything else (need parsing, query expansion,
# guidance map, chapter-tree branch selection) stays on DeepSeek.
CLAUDE_PROMPT_MARKERS = (
    "你是 CO2RR 文献问答的 reduce worker",
    "【事实卡（JSON）】",
    "【合并提纲（来自 guidance 分批归纳",
    "【待复核的候选回答（另一位 AI 的 JSON）】",
    "【原文证据块（完整证据上下文）】",
    "【原文证据块（block_id、章节路径、类型、原文）】",
    "【证据账本",
    "【提纲核验任务】",
)


def is_claude_prompt(prompt: str) -> bool:
    return any(marker in prompt for marker in CLAUDE_PROMPT_MARKERS)


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


class LanguageGatewayError(ValueError):
    pass


def _structure_signature(value: Any) -> Any:
    if isinstance(value, dict):
        return ("dict", tuple(sorted(value)), tuple(_structure_signature(value[k]) for k in sorted(value)))
    if isinstance(value, list):
        return ("list", len(value), tuple(_structure_signature(v) for v in value))
    if isinstance(value, str):
        return ("str",)
    if isinstance(value, bool):
        return ("bool",)
    if isinstance(value, (int, float)):
        return ("num",)
    if value is None:
        return ("null",)
    return (type(value).__name__,)


def _markers_in_answers(value: Any) -> list[tuple[int, ...]]:
    """Citation-marker tuples of every natural-language answer/feedback field."""

    found: list[tuple[int, ...]] = []
    if isinstance(value, dict):
        for key, val in value.items():
            if key in {"answer", "feedback", "reason", "summary", "point"} and isinstance(val, str):
                found.append(tuple(int(m.group(1)) for m in _MARKER_RE.finditer(val)))
            elif isinstance(val, (dict, list)):
                found.extend(_markers_in_answers(val))
    elif isinstance(value, list):
        for item in value:
            found.extend(_markers_in_answers(item))
    return found


def _translate_with_retry(client: Any, prompt: str, *, json_mode: bool, limit: int) -> str:
    """Small wrapper around the translator client; grows max_tokens on truncation."""

    current = max(1024, int(limit))
    for _ in range(3):
        try:
            return client.chat(prompt, max_tokens=current, json_mode=json_mode)
        except Exception as exc:
            if type(exc).__name__ == "LLMTruncatedError" and current < 32768:
                current = min(32768, current * 2)
                continue
            raise
    raise LanguageGatewayError("DeepSeek translation repeatedly truncated")


def translate_prompt_to_english(translator: Any, prompt: str) -> str:
    """Translate a full Chinese prompt to English and verify no CJK remains."""

    if not has_cjk(prompt):
        return prompt
    rendered = prompts.render("translate_prompt_to_en", TEXT=prompt)
    limit = min(32768, max(4096, int(len(prompt) * 1.2) + 256))
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            english = _translate_with_retry(
                translator, rendered, json_mode=False, limit=max(1024, limit - attempt * 17)
            )
            if not has_cjk(english):
                return english
            last_error = LanguageGatewayError(
                "English prompt still contains CJK characters after translation"
            )
        except Exception as exc:  # retry a malformed / truncated translation once
            last_error = exc
    raise last_error or LanguageGatewayError("prompt translation failed")


def translate_response_to_chinese(translator: Any, english_text: str) -> str:
    """Translate natural-language fields of an English JSON response back to Chinese.

    Validates JSON structure and citation-marker sets before/after translation.
    """

    obj = parse_json_object(english_text)
    rendered = prompts.render("translate_response_to_zh", TEXT=json.dumps(obj, ensure_ascii=False))
    limit = min(16384, max(2048, int(len(english_text) * 1.5) + 256))
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            translated = _translate_with_retry(
                translator, rendered, json_mode=True, limit=max(1024, limit - attempt * 17)
            )
            zh = parse_json_object(translated)
            if _structure_signature(zh) != _structure_signature(obj):
                raise LanguageGatewayError("translation changed JSON structure")
            if _markers_in_answers(zh) != _markers_in_answers(obj):
                raise LanguageGatewayError("translation changed citation markers")
            return json.dumps(zh, ensure_ascii=False)
        except Exception as exc:
            last_error = exc
    raise last_error or LanguageGatewayError("response translation failed")


class ClaudeTranslationGateway:
    """Chinese prompt -> DeepSeek English translation -> Claude -> Chinese response."""

    def __init__(self, translator: Any, claude: Any) -> None:
        self.translator = translator
        self.claude = claude

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        english_prompt = translate_prompt_to_english(self.translator, prompt)
        # Claude Sonnet 5.5 spends part of its output budget on thinking;
        # the pipeline's DeepSeek-sized 4096/8192 limits truncated the JSON.
        claude_budget = max(int(max_tokens or 0), 16384)
        english_response = self.claude.chat(english_prompt, max_tokens=claude_budget, json_mode=json_mode)
        return translate_response_to_chinese(self.translator, english_response)


class RoutedChatClient:
    """DeepSeek for map/retrieval prompts; translated Claude for reasoning/synthesis prompts."""

    def __init__(self, deepseek: Any, claude_via_translation: Any, *, label: str = "hybrid") -> None:
        self.deepseek = deepseek
        self.claude_via_translation = claude_via_translation
        self.model = label
        self.counts = {"deepseek": 0, "claude": 0}

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        if is_claude_prompt(prompt):
            self.counts["claude"] += 1
            return self.claude_via_translation.chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
        self.counts["deepseek"] += 1
        return self.deepseek.chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


def build_hybrid_client(
    deepseek_cached: Any,
    claude_settings: Any,
    cache_dir: str | Path,
    *,
    label: str | None = None,
) -> RoutedChatClient:
    """Create the hybrid client graph.  The raw Anthropic client never leaves this function."""

    raw_claude = AnthropicMessagesClient(claude_settings)
    claude_cached = CachedChatClient(
        ClaudeTranslationGateway(deepseek_cached, raw_claude),
        cache_dir,
        model=f"translated-claude:{claude_settings.model}",
    )
    return RoutedChatClient(
        deepseek_cached,
        claude_cached,
        label=label or f"hybrid({getattr(deepseek_cached, 'model', 'DeepSeek')}+{claude_settings.model})",
    )
