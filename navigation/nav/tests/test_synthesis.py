from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.synthesis import deep_collect_doc_evidence, synthesize_answer
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text


def candidate_from_prompt(prompt: str) -> dict:
    """A small deterministic synthesis answer that cites a real block from the prompt."""

    head = re.search(r"===== \[(\d+)\][^\n]*doc_id:\s*(\S+)\s*=====", prompt)
    if head is None:
        raise AssertionError("synthesis prompt has no evidence header")
    ref, doc_id = int(head.group(1)), head.group(2)
    blocks = re.findall(r"--- block_id: ([^|\n]+) \|[^\n]*---\n(.*?)(?=\n--- block_id:|\n===== |\Z)", prompt, re.S)
    for block_id, text in blocks:
        if "retained 80% FE" in text:
            return {
                "answer": "Cu-Ag 串联催化剂通过 CO spillover 提高 C2+ 选择性，并在 200 mA cm-2 下保持 80% FE 达 100 h [1]。",
                "citations": [
                    {
                        "ref": ref,
                        "doc_id": doc_id,
                        "block_id": block_id.strip(),
                        "quote": "The catalyst retained 80% FE for 100 h at 200 mA cm-2.",
                    }
                ],
                "missing": False,
            }
    raise AssertionError("expected stability block not found in synthesis prompt")


class SynthesisFakeClient(FakeClient):
    """Routes branch prompts to the existing FakeClient and the new synthesis prompts to scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.syn_calls = 0
        self.syn_review_calls = 0
        self.syn_prompts: list[str] = []
        self.review_prompts: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【论文原文证据（按证据编号" in prompt:
            self.syn_calls += 1
            self.syn_prompts.append(prompt)
            return json.dumps(candidate_from_prompt(prompt), ensure_ascii=False)
        if "【待复核的候选回答（另一位 AI 的 JSON）】" in prompt:
            self.syn_review_calls += 1
            self.review_prompts.append(prompt)
            return json.dumps({"verdict": "accept", "feedback": "主要论断有原文证据，引用编号与原文一致。"}, ensure_ascii=False)
        if "【证据账本" in prompt:
            return json.dumps(
                {"sufficient": True, "missing": [], "next_focus": "", "reason": "现有证据足够回答。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class RevisingSynthesisFakeClient(SynthesisFakeClient):
    def __init__(self) -> None:
        super().__init__()
        self._review_n = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【论文原文证据（按证据编号" in prompt:
            self.syn_calls += 1
            self.syn_prompts.append(prompt)
            obj = candidate_from_prompt(prompt)
            if self.syn_calls == 1:
                obj["answer"] = "这个催化剂稳定 [1]。"
            return json.dumps(obj, ensure_ascii=False)
        if "【待复核的候选回答（另一位 AI 的 JSON）】" in prompt:
            self.syn_review_calls += 1
            self.review_prompts.append(prompt)
            self._review_n += 1
            if self._review_n == 1:
                return json.dumps({"verdict": "revise", "feedback": "请补充 80% FE、100 h 和 200 mA cm-2 的条件。"}, ensure_ascii=False)
            return json.dumps({"verdict": "accept", "feedback": "修改后补齐了条件与引用。"}, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class InvalidCitationFakeClient(SynthesisFakeClient):
    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【论文原文证据（按证据编号" in prompt:
            self.syn_calls += 1
            self.syn_prompts.append(prompt)
            obj = candidate_from_prompt(prompt)
            obj["citations"].append(
                {
                    "ref": 1,
                    "doc_id": obj["citations"][0]["doc_id"],
                    "block_id": obj["citations"][0]["block_id"],
                    "quote": "这句话并不在原文里，应被丢弃。",
                }
            )
            return json.dumps(obj, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class InsufficientThenSufficientClient(SynthesisFakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls = 0
        self.plan_prompts: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【证据账本" in prompt:
            self.plan_calls += 1
            self.plan_prompts.append(prompt)
            if self.plan_calls == 1:
                return json.dumps(
                    {"sufficient": False, "missing": ["还缺电解液条件"], "next_focus": "查看电解液条件", "reason": "只有概述。"},
                    ensure_ascii=False,
                )
            return json.dumps(
                {"sufficient": True, "missing": [], "next_focus": "", "reason": "已有实验细节。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class SynthesisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.md_path = self.root / "sample.md"
        self.md_path.write_text(SAMPLE_MD, encoding="utf-8")
        self.out = self.root / "out"
        self.tree_dir = self.root / "trees"
        main_only = self.root / "main.md"
        main_only.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
        write_tree_artifact(self.tree_dir, "paper-x", main_only)
        build_documents(
            [("paper-x", self.md_path)],
            self.out,
            FakeClient(),
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )
        self.candidates = [{"doc_id": "paper-x", "title": "Copper catalyst for CO2 to C2+ products"}]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_synthesis_uses_tree_evidence_and_returns_verified_citations(self) -> None:
        client = SynthesisFakeClient()
        result = synthesize_answer(self.out, "这个催化剂为什么稳定？", self.candidates, client=client)
        self.assertTrue(result["answer_accepted"], result.get("warnings"))
        self.assertFalse(result["missing"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertTrue(result["sources"][0]["used"])
        self.assertTrue(result["citations"])
        self.assertTrue(all(c["quote_ok"] and c["ref"] == 1 for c in result["citations"]))
        self.assertEqual(client.syn_calls, 1)
        self.assertEqual(client.syn_review_calls, 1)
        # Both the selected Stability node and another content node reached from the
        # reviewed stack were collected: evidence gathering does not stop at the
        # first accepted section (unlike single-answer follow_up early exit).
        self.assertGreaterEqual(result["documents_trace"][0]["content_nodes"], 2)
        ids = {b["block_id"] for b in result["evidence_blocks"]}
        self.assertIn("s5:b1", ids)
        self.assertIn("s4:b1", ids)
        self.assertIn("block_id", client.syn_prompts[0])
        self.assertIn("retained 80% FE", client.syn_prompts[0])

    def test_invalid_citation_quote_is_dropped_before_review(self) -> None:
        client = InvalidCitationFakeClient()
        result = synthesize_answer(self.out, "这个催化剂为什么稳定？", self.candidates, client=client)
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertIn("citation_quote_not_verbatim_dropped", result["warnings"])
        # reviewer saw the dropped count in program_validation
        self.assertIn("dropped_invalid_citations", client.review_prompts[0])
        self.assertIn('"dropped_invalid_citations": 1', client.review_prompts[0])

    def test_revise_retries_with_feedback_then_accepts(self) -> None:
        client = RevisingSynthesisFakeClient()
        result = synthesize_answer(self.out, "这个催化剂为什么稳定？", self.candidates, client=client)
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(client.syn_calls, 2)
        self.assertEqual(client.syn_review_calls, 2)
        self.assertIn("请补充 80% FE、100 h 和 200 mA cm-2 的条件", client.syn_prompts[1])
        self.assertTrue(result["answer_accepted"])
        self.assertIn("80% FE", result["answer"])

    def test_no_candidates_is_an_explicit_unanswered_result(self) -> None:
        result = synthesize_answer(self.out, "没有任何候选的问题", [], client=SynthesisFakeClient())
        self.assertFalse(result["answer_accepted"])
        self.assertTrue(result["missing"])
        self.assertEqual(result["citations"], [])
        self.assertIn("没有检索到足够的原文证据", result["answer"])

    def test_deep_evidence_loop_uses_gap_feedback_for_second_round(self) -> None:
        from nav.store import load_doc

        doc = load_doc(self.out, "paper-x")
        client = InsufficientThenSufficientClient()
        result = deep_collect_doc_evidence(
            doc,
            "这个催化剂为什么稳定？",
            client=client,
            evidence_rounds=2,
            nodes_per_round=1,
            branch_width=2,
        )
        self.assertEqual(result["evidence_rounds"], 2)
        self.assertEqual(client.plan_calls, 1)  # called after round 1 (round 2 has no budget left)
        self.assertIn("1 / 2", client.plan_prompts[0])
        self.assertIn("查看电解液条件", result["trace"][1]["round_query"])
        self.assertEqual(result["plan_trace"][0]["sufficient"], False)
        self.assertTrue(result["evidence_blocks"])

    def test_deep_evidence_can_stop_early_when_plan_says_sufficient(self) -> None:
        from nav.store import load_doc

        doc = load_doc(self.out, "paper-x")
        client = SynthesisFakeClient()
        result = deep_collect_doc_evidence(doc, "这个催化剂为什么稳定？", client=client, evidence_rounds=3)
        self.assertEqual(result["evidence_rounds"], 1)
        self.assertTrue(result["plan_trace"][0]["sufficient"])


if __name__ == "__main__":
    unittest.main()
