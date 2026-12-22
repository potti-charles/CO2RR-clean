from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.store import load_doc
from nav.summary_flow import synthesize_from_guidance
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text


class ScriptedSummaryClient(FakeClient):
    """Guidance synthesis fake: draft -> claim checks -> optional revision."""

    def __init__(self, *, draft: dict, guidance_check: dict | None = None,
                 tree_check: dict | None = None, revised: dict | None = None,
                 revise_error: Exception | None = None) -> None:
        super().__init__()
        self.draft = draft
        self.guidance_check = guidance_check
        self.tree_check = tree_check
        self.revised = revised
        self.revise_error = revise_error
        self.stages: list[str] = []
        self.draft_prompts: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【全部相关论文的 guidance 精简信息" in prompt:
            self.stages.append("draft")
            self.draft_prompts.append(prompt)
            self.calls.append(prompt)
            return json.dumps(self.draft, ensure_ascii=False)
        if "【待核实论断】" in prompt:
            is_tree = "章节树原文 blocks" in prompt
            self.stages.append("check:tree" if is_tree else "check:guidance")
            self.calls.append(prompt)
            obj = self.tree_check if is_tree else self.guidance_check
            return json.dumps(obj or {"status": "unclear", "quote": "", "note": "no check"}, ensure_ascii=False)
        if "【证据回溯结果（JSON）】" in prompt:
            self.stages.append("revise")
            self.calls.append(prompt)
            if self.revise_error is not None:
                raise self.revise_error
            return json.dumps(self.revised or {"answer": "（未提供修订）"}, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class SummaryFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        md_path = root / "sample.md"
        md_path.write_text(SAMPLE_MD, encoding="utf-8")
        self.out = root / "out"
        self.tree_dir = root / "trees"
        main_only = root / "main.md"
        main_only.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
        write_tree_artifact(self.tree_dir, "paper-x", main_only)
        build_documents(
            [("paper-x", md_path)], self.out, FakeClient(),
            model_name="deepseek-flash", max_tokens=1024, progress=None,
            tree_dir=self.tree_dir,
        )
        doc = load_doc(self.out, "paper-x")
        self.candidate = {
            "doc_id": "paper-x",
            "title": doc["meta"]["title"],
            "guidance": doc["guidance"],
            "screen_decision": "relevant",
            "screen_reason": "测试回执",
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_guidance_check_resolves_without_tree_or_review(self) -> None:
        draft = {
            "answer": "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h [1]。",
            "evidence_requests": [{
                "claim": "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h",
                "refs": [1], "question": "条件与数值是否准确？",
            }],
        }
        client = ScriptedSummaryClient(
            draft=draft,
            guidance_check={
                "status": "supported",
                "quote": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                "source_ref": 1, "block_id": "", "note": "guidance 明确",
            },
        )
        result = synthesize_from_guidance(
            self.out, "稳定性如何？", [self.candidate], client=client,
        )
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(result["verification"]["guidance_supported"], 1)
        self.assertEqual(result["verification"]["tree_supported"], 0)
        self.assertEqual(result["verification"]["tree_docs_used"], 0)
        self.assertEqual(result["evidence_blocks"], [])
        self.assertEqual(result["citations"][0]["basis"], "guidance")
        self.assertTrue(result["citations"][0]["quote_ok"])
        self.assertEqual(client.stages, ["draft", "check:guidance"])
        self.assertFalse(any("独立复核员" in prompt for prompt in client.calls))
        self.assertFalse(any("【候选子节点（按原文顺序）】" in prompt for prompt in client.calls))

    def test_unclear_guidance_escalates_to_targeted_tree_evidence_only(self) -> None:
        draft = {
            "answer": "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h [1]。",
            "evidence_requests": [{
                "claim": "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h",
                "refs": [1], "question": "这个数值和条件原文有没有写？",
            }],
        }
        quote = "The catalyst retained 80% FE for 100 h at 200 mA cm-2."
        client = ScriptedSummaryClient(
            draft=draft,
            guidance_check={"status": "unclear", "quote": "", "note": "guidance 没写全"},
            tree_check={
                "status": "supported", "quote": quote, "source_ref": 1,
                "block_id": "s5:b1", "note": "原文明确",
            },
        )
        result = synthesize_from_guidance(
            self.out, "稳定性如何？", [self.candidate], client=client,
        )
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(result["verification"]["guidance_supported"], 0)
        self.assertEqual(result["verification"]["tree_supported"], 1)
        self.assertEqual(result["verification"]["unclear"], 0)
        self.assertTrue(result["evidence_blocks"])
        self.assertEqual(result["citations"][0]["basis"], "tree")
        self.assertEqual(result["citations"][0]["block_id"], "s5:b1")
        self.assertTrue(result["citations"][0]["quote_ok"])
        self.assertEqual(client.stages, ["draft", "check:guidance", "check:tree"])
        self.assertTrue(any("【候选子节点（按原文顺序）】" in prompt for prompt in client.calls))
        self.assertFalse(any("独立复核员" in prompt for prompt in client.calls))

    def test_contradicted_claim_triggers_revision(self) -> None:
        draft = {
            "answer": "该催化剂需要 500 mA cm-2 才能达到 80% FE [1]。",
            "evidence_requests": [{
                "claim": "需要 500 mA cm-2 才能达到 80% FE",
                "refs": [1], "question": "这个电流条件对吗？",
            }],
        }
        client = ScriptedSummaryClient(
            draft=draft,
            guidance_check={
                "status": "contradicted",
                "quote": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                "source_ref": 1, "block_id": "", "note": "guidance 给出的电流是 200 mA cm-2",
            },
            revised={"answer": "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h [1]。"},
        )
        result = synthesize_from_guidance(
            self.out, "稳定性如何？", [self.candidate], client=client,
        )
        self.assertEqual(result["verification"]["contradicted"], 1)
        self.assertTrue(result["answer_accepted"])
        self.assertFalse(result["missing"])
        self.assertEqual(result["answer"], "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h [1]。")
        self.assertNotEqual(result["answer"], result["draft_answer"])
        self.assertEqual(client.stages, ["draft", "check:guidance", "revise"])

    def test_failed_revision_does_not_accept_contradicted_draft(self) -> None:
        draft = {
            "answer": "该催化剂需要 500 mA cm-2 才能达到 80% FE [1]。",
            "evidence_requests": [{
                "claim": "需要 500 mA cm-2 才能达到 80% FE",
                "refs": [1], "question": "这个电流条件对吗？",
            }],
        }
        client = ScriptedSummaryClient(
            draft=draft,
            guidance_check={
                "status": "contradicted",
                "quote": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                "source_ref": 1, "block_id": "", "note": "guidance 给出的电流是 200 mA cm-2",
            },
            revise_error=RuntimeError("simulated revision failure"),
        )
        result = synthesize_from_guidance(
            self.out, "稳定性如何？", [self.candidate], client=client,
        )
        self.assertFalse(result["answer_accepted"])
        self.assertTrue(result["missing"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["used_refs"], [])
        self.assertEqual(result["draft_answer"], draft["answer"])
        self.assertEqual(result["rejected_answer"], draft["answer"])
        self.assertNotEqual(result["answer"], draft["answer"])
        self.assertIn("summary_revision_failed:RuntimeError", result["warnings"])
        self.assertIn(
            "answer_not_accepted:revision_failed_with_unresolved_checks", result["warnings"],
        )
        self.assertEqual(result["verification"]["contradicted"], 1)
        self.assertEqual(client.stages, ["draft", "check:guidance", "revise"])

    def test_revised_answer_without_citations_is_not_accepted(self) -> None:
        draft = {
            "answer": "该催化剂需要 500 mA cm-2 才能达到 80% FE [1]。",
            "evidence_requests": [{
                "claim": "需要 500 mA cm-2 才能达到 80% FE",
                "refs": [1], "question": "这个电流条件对吗？",
            }],
        }
        revised = "该催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。"
        client = ScriptedSummaryClient(
            draft=draft,
            guidance_check={
                "status": "contradicted",
                "quote": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                "source_ref": 1, "block_id": "", "note": "guidance 给出的电流是 200 mA cm-2",
            },
            revised={"answer": revised},
        )
        result = synthesize_from_guidance(
            self.out, "稳定性如何？", [self.candidate], client=client,
        )
        self.assertFalse(result["answer_accepted"])
        self.assertTrue(result["missing"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["used_refs"], [])
        self.assertEqual(result["rejected_answer"], revised)
        self.assertIn("answer_not_accepted:no_valid_citations", result["warnings"])
        self.assertNotEqual(result["answer"], revised)

    def test_summary_prompt_contains_all_ten_papers_not_only_eight(self) -> None:
        candidates = []
        for index in range(10):
            candidates.append({
                "doc_id": f"d{index + 1}", "title": f"Paper {index + 1}",
                "guidance": {"problem": f"研究问题 {index + 1}", "key_results": f"结果 {index + 1}"},
                "screen_decision": "relevant", "screen_reason": "test",
            })

        class DraftOnlyClient(FakeClient):
            def __init__(self) -> None:
                super().__init__()
                self.prompt = ""

            def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
                self.prompt = prompt
                refs = re.findall(r"^\[(\d+)\] ", prompt, flags=re.M)
                return json.dumps({
                    "answer": "综合结论：" + "".join(f"[{n}]" for n in refs) + "。",
                    "evidence_requests": [],
                }, ensure_ascii=False)

        client = DraftOnlyClient()
        result = synthesize_from_guidance(
            self.out, "有哪些结果？", candidates, client=client,
        )
        refs = re.findall(r"^\[(\d+)\] ", client.prompt, flags=re.M)
        self.assertEqual(refs, [str(i) for i in range(1, 11)])
        self.assertEqual(result["candidate_count"], 10)
        self.assertEqual(result["used_refs"], list(range(1, 11)))
        self.assertEqual(len(result["sources"]), 10)
        self.assertEqual(result["verification"]["requests"], 0)


if __name__ == "__main__":
    unittest.main()
