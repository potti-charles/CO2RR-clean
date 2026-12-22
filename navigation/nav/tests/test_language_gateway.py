from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from nav import prompts
from nav.anthropic_client import AnthropicMessagesClient
from nav.language_gateway import (
    ClaudeTranslationGateway,
    LanguageGatewayError,
    RoutedChatClient,
    has_cjk,
    is_claude_prompt,
    translate_response_to_chinese,
)
from nav.synthesis import english_only_evidence


class FakeTranslator:
    """Cheap deterministic translation stub.  Never sends real data anywhere."""

    def __init__(self, *, bad_marker: bool = False) -> None:
        self.calls: list[str] = []
        self.bad_marker = bad_marker

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.calls.append(prompt)
        if "SOURCE START" in prompt:
            return "Translate this English instruction and answer as JSON [1]."
        if "英文 JSON 开始" in prompt:
            raw = prompt.split("=== 英文 JSON 开始 ===\n", 1)[1].rsplit("\n=== 英文 JSON 结束 ===", 1)[0]
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                obj["answer"] = "中文答案" + (" [2]" if self.bad_marker else " [1]")
            return json.dumps(obj, ensure_ascii=False)
        raise AssertionError("unexpected translator prompt: " + prompt[:100])


class FakeClaude:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.prompts.append(prompt)
        return json.dumps(
            {
                "answer": "Copper catalysts improve selectivity [1].",
                "citations": [{"ref": 1, "doc_id": "paper-x", "block_id": "s1:b1", "quote": "Copper quote"}],
                "missing": False,
            },
            ensure_ascii=False,
        )


class LanguageGatewayTests(unittest.TestCase):
    def test_prompt_roles_route_to_expected_models(self) -> None:
        for name in ("guidance_reduce", "answer_synthesis", "answer_synthesis_review", "answer_followup", "answer_review", "evidence_plan"):
            self.assertTrue(is_claude_prompt(prompts.load_prompt(name)), name)
        for name in ("guidance_map", "need_parse", "need_review", "query_keywords", "route_sections", "route_review"):
            self.assertFalse(is_claude_prompt(prompts.load_prompt(name)), name)

        class Stub:
            def __init__(self, value: str) -> None:
                self.value = value

            def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
                return self.value

        client = RoutedChatClient(Stub("D"), Stub("C"))
        self.assertEqual(client.chat(prompts.load_prompt("guidance_map")), "D")
        self.assertEqual(client.chat(prompts.load_prompt("answer_synthesis")), "C")
        self.assertEqual(client.chat(prompts.load_prompt("evidence_plan")), "C")
        self.assertEqual(client.counts, {"deepseek": 1, "claude": 2})

    def test_gateway_sends_english_to_claude_and_returns_chinese(self) -> None:
        translator = FakeTranslator()
        claude = FakeClaude()
        gateway = ClaudeTranslationGateway(translator, claude)
        result = gateway.chat("请根据证据回答：铜催化剂为什么选择性高？ [1]")
        self.assertFalse(has_cjk(claude.prompts[0]))
        self.assertIn("Translate this English instruction", claude.prompts[0])
        obj = json.loads(result)
        self.assertEqual(obj["answer"], "中文答案 [1]")
        self.assertEqual(obj["citations"][0]["quote"], "Copper quote")  # quote never translated
        self.assertEqual(len(translator.calls), 2)

    def test_translation_that_changes_citation_markers_is_rejected(self) -> None:
        english = json.dumps(
            {"answer": "Answer [1].", "citations": [{"quote": "Copper quote"}], "missing": False}
        )
        with self.assertRaises(LanguageGatewayError):
            translate_response_to_chinese(FakeTranslator(bad_marker=True), english)

    def test_english_only_evidence_removes_chinese_captions_and_notes(self) -> None:
        mixed = (
            "**图 1｜Cu/Co 催化剂的合成示意、PXRD 与 Cu2Co1 的 Rietveld 精修**\n"
            "**图注：** Fig. 1. XRD patterns of the catalysts.\n"
            "**文字替代：** 这是中文翻译说明。\n"
            "This is the original sentence [原文如此，疑为 acetic acid] and continues."
        )
        cleaned = english_only_evidence(mixed)
        self.assertFalse(has_cjk(cleaned))
        self.assertIn("Fig. 1. XRD patterns of the catalysts.", cleaned)
        self.assertIn("original sentence", cleaned)
        self.assertNotIn("中文翻译说明", cleaned)
        self.assertEqual(mixed.count("图"), 2)  # original never mutated

    def test_anthropic_client_uses_messages_api_and_detects_truncation(self) -> None:
        settings = SimpleNamespace(
            base_url="https://example.test/v1",
            api_key="test-key-not-real",
            model="AWS-Claude-Sonnet-5.5",
            timeout=5,
            max_tokens=128,
        )
        captured = {}

        class FakeResponse:
            def __init__(self, body: dict) -> None:
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.body).encode()

        def fake_urlopen(request, timeout=None, context=None):
            captured["url"] = request.full_url
            captured["headers"] = {k.lower(): v for k, v in request.header_items()}
            captured["body"] = json.loads(request.data.decode())
            return FakeResponse(
                {"content": [{"type": "text", "text": '{"ok": true}'}], "stop_reason": "end_turn"}
            )

        client = AnthropicMessagesClient(settings)
        with mock.patch("nav.anthropic_client.urlopen", side_effect=fake_urlopen):
            out = client.chat("Return JSON", max_tokens=64, json_mode=True)
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(captured["url"], "https://example.test/v1/messages")
        self.assertEqual(captured["headers"].get("x-api-key"), "test-key-not-real")
        self.assertIn("anthropic-version", captured["headers"])
        self.assertEqual(captured["body"]["model"], "AWS-Claude-Sonnet-5.5")
        self.assertEqual(captured["body"]["max_tokens"], 64)

        def truncated(request, timeout=None, context=None):
            return FakeResponse(
                {"content": [{"type": "text", "text": '{"a": 1}'}], "stop_reason": "max_tokens"}
            )

        with mock.patch("nav.anthropic_client.urlopen", side_effect=truncated):
            with self.assertRaises(Exception) as ctx:
                client.chat("Return JSON", max_tokens=64)
        self.assertEqual(type(ctx.exception).__name__, "LLMTruncatedError")


if __name__ == "__main__":
    unittest.main()
