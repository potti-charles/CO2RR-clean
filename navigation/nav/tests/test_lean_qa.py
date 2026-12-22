from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from nav import cli as nav_cli
from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index
from nav.labels import load_taxonomy
from nav.needs import parse_user_need_once
from nav.semantic_flow import prefilter_by_labels
from nav.tests.test_need_parse import NeedFakeClient, _item
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.tests.test_webapp import WebFakeClient
from nav.textseg import extract_main_text
from webapp import create_app


class SinglePassNeedTests(unittest.TestCase):
    def test_parse_once_uses_only_high_confidence_and_never_calls_review(self) -> None:
        items = [
            _item("material_family", "cu_based"),
            _item("products", "c2_plus", confidence="medium"),
        ]
        client = NeedFakeClient([{"labels": items}], [])
        result = parse_user_need_once("帮我找铜基催化剂产多碳的论文", client=client)
        self.assertEqual(
            [(i["axis"], i["value"]) for i in result["need"]["labels"]],
            [("material_family", "cu_based")],
        )
        self.assertEqual(result["audit"]["review_rounds"], 0)
        self.assertFalse(result["audit"]["reviewed"])
        self.assertIsNone(result["audit"]["review"])
        self.assertEqual(result["audit"]["not_used"][0]["confidence"], "medium")
        self.assertEqual(client.parse_calls, 1)
        self.assertEqual(client.review_calls, 0)


class LeanMainChainTests(unittest.TestCase):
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
            [("paper-x", md_path)],
            self.out,
            FakeClient(),
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )
        taxonomy = load_taxonomy()
        tag_dir = self.out / "tags"
        tag_dir.mkdir(parents=True, exist_ok=True)
        (tag_dir / "paper-x.json").write_text(
            json.dumps(
                {
                    "schema_version": "nav-tag-hits-1",
                    "doc_id": "paper-x",
                    "taxonomy_sha256": taxonomy["sha256"],
                    "hits": ["material_family=cu_based", "products=c2_plus"],
                    "maybe": [],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        build_index(self.out)
        items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        self.fake = WebFakeClient(NeedFakeClient([{"labels": items}], []))
        self.app = create_app(self.out, client=self.fake)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ask_returns_summary_themes_and_papers_without_any_review(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/ask", json={"query": "铜基做多碳"})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()

        self.assertEqual(
            data["main_chain"],
            "label_coarse_filter -> guidance_semantic_screen -> all_guidance_synthesis -> on_demand_backtrack -> revise",
        )
        self.assertTrue(data["answer_generated"])
        answer = data["answer_result"]
        self.assertTrue(answer["answer_accepted"], answer.get("warnings"))
        self.assertFalse(answer["missing"])
        self.assertIn("[1]", answer["answer"])
        self.assertTrue(answer["sources"])
        self.assertEqual(answer["used_refs"], [1])
        self.assertEqual(answer["verification"]["requests"], 0)
        self.assertEqual(answer["evidence_blocks"], [])
        self.assertNotIn("answer_review", answer)
        self.assertEqual(data["need_parse"]["review_rounds"], 0)
        self.assertFalse(data["need_parse"]["reviewed"])
        self.assertEqual(self.fake.need_client.parse_calls, 1)
        self.assertEqual(self.fake.need_client.review_calls, 0)
        self.assertEqual(self.fake.summary_calls, 1)
        self.assertEqual(self.fake.synthesis_calls, 0)
        self.assertEqual(data["semantic_screen"]["counts"]["relevant"], 1)
        self.assertEqual(len(data["results"]), 1)
        self.assertEqual(data["results"][0]["screen_decision"], "relevant")
        self.assertNotIn("selected_doc_ids", data["semantic_screen"])
        self.assertNotIn("themes", data["semantic_screen"])
        self.assertFalse(any("独立复核员" in prompt for prompt in self.fake.calls))
        self.assertFalse(any("待复核的解析结果" in prompt for prompt in self.fake.need_client.calls))
        screen_prompt = self.fake.screen_prompts[0]
        self.assertIn("material_family=cu_based（铜基）", screen_prompt)
        self.assertIn("products=c2_plus（C2+ 多碳（家族））", screen_prompt)
        self.assertIn("铜基催化剂如何把 CO2 还原为多碳产物？", screen_prompt)
        self.assertNotIn("不要因为不是主产物", screen_prompt)
        self.assertNotIn("召回优先", screen_prompt)
        summary_prompt = self.fake.summary_prompts[0]
        self.assertIn("material_family=cu_based（铜基）", summary_prompt)
        self.assertIn("products=c2_plus（C2+ 多碳（家族））", summary_prompt)
        self.assertIn("铜基催化剂如何把 CO2 还原为多碳产物？", summary_prompt)

    def test_zero_match_label_filter_returns_no_candidates_not_full_library(self) -> None:
        direct = prefilter_by_labels(self.out, [("products", "syngas")])
        self.assertEqual(direct["results"], [])
        self.assertFalse(direct["report"]["fallback"])
        self.assertEqual(direct["report"]["counts"]["matched"], 0)
        self.assertEqual(direct["report"]["counts"]["returned"], 0)

        with TestClient(self.app) as client:
            res = client.post(
                "/api/ask",
                json={"query": "铜基做多碳", "labels": ["products=syngas"]},
            )
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
        self.assertEqual(data["results"], [])
        self.assertFalse(data["label_report"]["fallback"])
        self.assertEqual(data["label_report"]["counts"]["matched"], 0)
        self.assertEqual(data["label_report"]["counts"]["returned"], 0)
        self.assertEqual(data["semantic_screen"]["candidate_count"], 0)
        self.assertFalse(data["answer_result"]["answer_accepted"])
        self.assertTrue(data["answer_result"]["missing"])

    def test_uncertain_screening_result_is_not_synthesized(self) -> None:
        fake = WebFakeClient(self.fake.need_client, screen_decision="uncertain")
        app = create_app(self.out, client=fake)
        with TestClient(app) as client:
            res = client.post("/api/ask", json={"query": "铜基做多碳"})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
        self.assertEqual(data["semantic_screen"]["counts"]["uncertain"], 1)
        self.assertEqual(data["semantic_screen"]["counts"]["relevant"], 0)
        self.assertEqual(data["semantic_screen"]["eligible_count"], 0)
        self.assertEqual(data["answer_result"]["candidate_count"], 0)
        self.assertFalse(data["answer_result"]["answer_accepted"])
        self.assertTrue(data["answer_result"]["missing"])
        self.assertEqual(fake.summary_calls, 0)
        self.assertIn("semantic_uncertain_excluded:1", data["warnings"])
        self.assertEqual(data["results"][0]["screen_decision"], "uncertain")

    def test_followup_uses_tree_without_any_review_call(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/follow", json={"doc_id": "paper-x", "query": "这个催化剂为什么稳定？"})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
        self.assertTrue(data["answer_accepted"])
        self.assertFalse(data["missing"])
        self.assertTrue(data["citations"])
        self.assertTrue(data["evidence_blocks"])
        self.assertFalse(any("独立复核员" in prompt for prompt in self.fake.calls))


class AskCliDisplayTests(unittest.TestCase):
    def test_cmd_ask_prints_synthesis_answer_and_warnings(self) -> None:
        payload = {
            "semantic_screen": {"counts": {"relevant": 1, "uncertain": 0, "irrelevant": 0, "unprocessed": 0}},
            "answer_result": {
                "answer": "综合回答 [1]。", "answer_accepted": True, "missing": False,
                "warnings": ["w1"],
                "citations": [{"ref": 1, "basis": "guidance", "quote": "quote"}],
                "sources": [{"ref": 1, "doc_id": "d1", "title": "t"}],
                "verification": {"requests": 0},
            },
            "results": [],
        }
        args = SimpleNamespace(query="测试问题", out=".", top=5, model=None, base_url=None, json=False)
        buf = StringIO()
        with patch.object(nav_cli, "_client_for", return_value=(object(), "fake")), \
                patch("nav.qa.ask_library_semantic", return_value=payload), \
                redirect_stdout(buf):
            rc = nav_cli._cmd_ask(args)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("综合回答 [1]。", out)
        self.assertIn("warnings：w1", out)
        self.assertIn("引用[1]", out)


if __name__ == "__main__":
    unittest.main()
