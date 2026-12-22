from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.labels import label_build
from nav.needs import NeedParserError, load_need, need_sha, save_need_audit, understand_user_need
from nav.qa import ask_library
from nav.tests.test_labels import LabelProposalClient
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text


def _item(axis: str, value: str, *, confidence: str = "high", definition: str = "") -> dict:
    return {
        "axis": axis,
        "value": value,
        "definition": definition,
        "confidence": confidence,
        "quote": "用户原话中的依据片段",
        "reason": "用户明确按这个条件找文献。",
    }


def _review(items: list[dict], *, verdict: str = "accept", override: dict | None = None, missing=None) -> dict:
    override = override or {}
    labels = []
    for item in items:
        key = (item["axis"], item["value"])
        labels.append(
            {
                "axis": item["axis"],
                "value": item["value"],
                "verdict": override.get(key, verdict),
                "feedback": "复核意见：" + str(override.get(key, verdict)),
            }
        )
    return {
        "verdict": "accept" if all(i["verdict"] == "accept" for i in labels) else "revise",
        "feedback": "总体复核意见",
        "labels": labels,
        "missing": missing or [],
        "notes": "",
    }


class NeedFakeClient:
    """Routes the two new prompts to scripted proposal / review objects."""

    def __init__(self, proposals: list[dict], reviews: list[dict], *, query_keywords: list[str] | None = None):
        self.proposals = list(proposals)
        self.reviews = list(reviews)
        self.query_keywords = query_keywords
        self.calls: list[str] = []
        self.parse_calls = 0
        self.review_calls = 0
        self.keyword_calls = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.calls.append(prompt)
        if "待复核的解析结果" in prompt:
            obj = self.reviews[min(self.review_calls, len(self.reviews) - 1)]
            self.review_calls += 1
            return json.dumps(obj, ensure_ascii=False)
        if "【可硬筛的 label 词表" in prompt and "【用户原话】" in prompt:
            obj = self.proposals[min(self.parse_calls, len(self.proposals) - 1)]
            self.parse_calls += 1
            return json.dumps(obj, ensure_ascii=False)
        if self.query_keywords is not None and "【用户问题】" in prompt:
            self.keyword_calls += 1
            return json.dumps({"keywords": self.query_keywords}, ensure_ascii=False)
        raise AssertionError("unexpected prompt: " + prompt[:160])


class NeedParseTests(unittest.TestCase):
    def test_proposal_and_independent_review_produce_need(self) -> None:
        items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        proposal = {"labels": items, "unsupported": [], "notes": "找到两个筛选条件"}
        client = NeedFakeClient([proposal], [_review(items)])
        result = understand_user_need("帮我找用铜基催化剂产多碳的论文", client=client)
        need, audit = result["need"], result["audit"]
        self.assertEqual(
            [(i["axis"], i["value"]) for i in need["labels"]],
            [("material_family", "cu_based"), ("products", "c2_plus")],
        )
        self.assertTrue(all(i["definition"] == "" for i in need["labels"]))  # empty = taxonomy default
        self.assertTrue(need["need_id"].startswith("nl-"))
        self.assertTrue(audit["used_as_hard_filter"])
        self.assertEqual(audit["accepted"], ["material_family=cu_based", "products=c2_plus"])
        self.assertIn("Cu基/铜基催化剂", audit["accepted_details"][0]["resolved_definition"])
        self.assertEqual(audit["rounds"], 1)
        self.assertEqual(client.parse_calls, 1)
        self.assertEqual(client.review_calls, 1)
        # proposer sees the controlled vocabulary; reviewer sees the original query + proposal
        self.assertIn("Cu基/铜基催化剂", client.calls[0])
        self.assertIn("待复核的解析结果", client.calls[1])
        self.assertIn("帮我找用铜基催化剂产多碳的论文", client.calls[1])
        self.assertIn("cu_based", client.calls[1])

    def test_reviewer_uncertain_or_reject_drops_label(self) -> None:
        items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        review = _review(
            items, override={("products", "c2_plus"): "uncertain"}
        )
        client = NeedFakeClient([{"labels": items}], [review])
        result = understand_user_need("铜基做多碳", client=client, review_rounds=1)
        need = result["need"]
        self.assertEqual([(i["axis"], i["value"]) for i in need["labels"]], [("material_family", "cu_based")])
        self.assertEqual(len(result["audit"]["not_used"]), 1)
        self.assertEqual(result["audit"]["not_used"][0]["review_verdict"], "uncertain")
        # all rejected -> no hard filter at all, never a guessed filter
        all_rejected = _review(items, verdict="reject")
        client2 = NeedFakeClient([{"labels": items}], [all_rejected])
        result2 = understand_user_need("铜基做多碳", client=client2, review_rounds=1)
        self.assertEqual(result2["need"]["labels"], [])
        self.assertFalse(result2["audit"]["used_as_hard_filter"])

    def test_revise_feedback_retries_and_accepts(self) -> None:
        first = [
            _item("material_family", "cu_based", definition="只算纯铜单质，含氧化物不算"),
            _item("products", "c2_plus"),
        ]
        first_review = _review(first, override={("material_family", "cu_based"): "revise"})
        second = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        client = NeedFakeClient([{"labels": first}, {"labels": second}], [first_review, _review(second)])
        result = understand_user_need("铜基做多碳", client=client, review_rounds=2)
        self.assertEqual(result["audit"]["rounds"], 2)
        self.assertEqual(client.parse_calls, 2)
        self.assertEqual(client.review_calls, 2)
        self.assertIn("只算纯铜", client.calls[2])  # feedback carried into the second proposal prompt
        self.assertEqual(
            [(i["axis"], i["value"], i["definition"]) for i in result["need"]["labels"]],
            [("material_family", "cu_based", ""), ("products", "c2_plus", "")],
        )
        self.assertTrue(result["audit"]["used_as_hard_filter"])

    def test_invalid_taxonomy_value_is_dropped_and_not_used(self) -> None:
        items = [
            _item("material_family", "cu_based"),
            _item("products", "general_or_unspecified"),
            _item("primary_focus", "mechanism_theory"),
        ]
        client = NeedFakeClient([{"labels": items}], [_review([items[0]])])
        result = understand_user_need("铜基做多碳", client=client, review_rounds=1)
        self.assertEqual([(i["axis"], i["value"]) for i in result["need"]["labels"]], [("material_family", "cu_based")])
        self.assertEqual(len(result["audit"]["proposal"]["invalid"]), 2)

    def test_medium_confidence_accepted_but_not_hard_filtered(self) -> None:
        items = [_item("material_family", "cu_based", confidence="medium")]
        client = NeedFakeClient([{"labels": items}], [_review(items)])
        result = understand_user_need("铜基做多碳", client=client, review_rounds=1)
        self.assertEqual(result["need"]["labels"], [])
        self.assertEqual(result["audit"]["not_used"][0]["confidence"], "medium")
        self.assertFalse(result["audit"]["used_as_hard_filter"])

    def test_empty_proposal_is_a_normal_no_filter_result(self) -> None:
        client = NeedFakeClient([{"labels": [], "notes": "宽泛问题，没有明确硬筛条件"}], [{"verdict": "accept", "labels": []}])
        result = understand_user_need("CO2RR 怎么提高选择性？", client=client)
        self.assertEqual(result["need"]["labels"], [])
        self.assertEqual(result["audit"]["accepted"], [])
        self.assertFalse(result["audit"]["used_as_hard_filter"])

    def test_missing_proposed_label_triggers_retry(self) -> None:
        items = [_item("material_family", "cu_based")]
        review = _review(items, missing=[{"axis": "products", "value": "c2_plus"}])
        client = NeedFakeClient([{"labels": items}, {"labels": items}], [review, _review(items)])
        result = understand_user_need("铜基做多碳", client=client, review_rounds=2)
        self.assertEqual(result["audit"]["rounds"], 2)
        self.assertIn("missing", client.calls[2])
        self.assertIn("c2_plus", client.calls[2])

    def test_parse_requires_client(self) -> None:
        with self.assertRaises(NeedParserError):
            understand_user_need("铜基做多碳", client=None)

    def test_saved_audit_envelope_can_be_used_as_need_file(self) -> None:
        items = [_item("material_family", "cu_based")]
        client = NeedFakeClient([{"labels": items}], [_review(items)])
        result = understand_user_need("铜基做多碳", client=client)
        with tempfile.TemporaryDirectory() as raw:
            path = save_need_audit(raw, result)
            self.assertEqual(path.name, result["need"]["need_id"] + ".json")
            loaded = load_need(path=path)
            self.assertEqual(need_sha(loaded), need_sha(result["need"]))
            self.assertEqual(loaded["labels"], result["need"]["labels"])


class NeedToFilterIntegrationTests(unittest.TestCase):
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

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parsed_need_with_default_definitions_drives_three_valued_filter(self) -> None:
        items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        proposal = {"labels": items}
        review = _review(items)
        parsed = understand_user_need("铜基做多碳", client=NeedFakeClient([proposal], [review]))
        need = parsed["need"]
        self.assertTrue(all(i["definition"] == "" for i in need["labels"]))
        # Labels are built against exactly this need (empty definition -> taxonomy default).
        label_build(self.out, "paper-x", LabelProposalClient(), need=need, model_name="deepseek-flash", tree_dir=self.tree_dir)
        # End-to-end: parse the question again -> need -> three-valued filter.
        client = NeedFakeClient([proposal], [review], query_keywords=["copper", "铜基"])
        payload = ask_library(self.out, "铜基做多碳", client=client, top=5, save_audit=False)
        self.assertEqual(payload["label_filters"], [("material_family", "cu_based"), ("products", "c2_plus")])
        self.assertEqual(payload["results"][0]["label_state"], "present")
        self.assertEqual(payload["label_report"]["counts"]["present_confirmed"], 1)
        self.assertFalse(payload["label_report"]["fallback"])
        self.assertEqual(payload["need_parse"]["accepted"], ["material_family=cu_based", "products=c2_plus"])

    def test_unlabelled_need_keeps_results_flagged_not_silently_dropped(self) -> None:
        items = [_item("material_family", "cu_based")]
        client = NeedFakeClient([{"labels": items}], [_review(items)], query_keywords=["copper"])
        # No label record was built for this need.
        payload = ask_library(self.out, "铜基", client=client, top=5, save_audit=False)
        self.assertEqual(payload["label_filters"], [("material_family", "cu_based")])
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["results"][0]["label_state"], "uncertain")
        self.assertTrue(payload["label_report"]["fallback"])


if __name__ == "__main__":
    unittest.main()
