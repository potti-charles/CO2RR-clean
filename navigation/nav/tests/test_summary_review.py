from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from nav.build import _normalize_summary_review, build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index, search_guidance
from nav.labels import label_build
from nav.textseg import extract_main_text
from nav.verification import (
    annotation_sha,
    document_verification,
    guidance_sha,
)
from nav.tests.test_labels import LabelProposalClient, NEED
from nav.tests.test_nav import FakeClient, SAMPLE_MD


class RevisingSummaryReviewClient(FakeClient):
    """First guidance and first node review say revise, then accept."""

    def __init__(self) -> None:
        super().__init__()
        self.guidance_reviews = 0
        self.node_reviews = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【待复核的指导性摘要候选" in prompt:
            self.guidance_reviews += 1
            accepted = json.loads(super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode))
            if self.guidance_reviews == 1:
                for item in accepted["field_reviews"]:
                    if item["field"] == "key_results":
                        item["verdict"] = "revise"
                        item["feedback"] = "请把 200 mA cm-2 与 100 h 的测试条件写全。"
                        item["evidence"] = []
                accepted["verdict"] = "revise"
                accepted["feedback"] = "首轮 key_results 需要补充条件。"
            return json.dumps(accepted, ensure_ascii=False)
        if "【待复核的节点浓缩候选" in prompt:
            self.node_reviews += 1
            accepted = json.loads(super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode))
            if self.node_reviews == 1:
                for item in accepted["field_reviews"]:
                    if item["field"] == "gist":
                        item["verdict"] = "revise"
                        item["feedback"] = "gist 应明确写出 80% FE、100 h 与 200 mA cm-2 条件。"
                        item["evidence"] = []
                accepted["verdict"] = "revise"
                accepted["feedback"] = "首轮 gist 需要补充条件。"
            return json.dumps(accepted, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class AlwaysReviseGuidanceClient(FakeClient):
    """Guidance review never accepts; node reviews accept normally."""

    def __init__(self) -> None:
        super().__init__()
        self.guidance_reviews = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【待复核的指导性摘要候选" in prompt:
            self.guidance_reviews += 1
            accepted = json.loads(super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode))
            for item in accepted["field_reviews"]:
                if item["field"] == "key_results":
                    item["verdict"] = "revise"
                    item["feedback"] = "key_results 的条件不完整。"
                    item["evidence"] = []
            accepted["verdict"] = "revise"
            accepted["feedback"] = "指导性摘要未通过，须补充条件。"
            return json.dumps(accepted, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class RejectGuidanceClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.guidance_reviews = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【待复核的指导性摘要候选" in prompt:
            self.guidance_reviews += 1
            accepted = json.loads(super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode))
            for item in accepted["field_reviews"]:
                if item["field"] == "problem":
                    item["verdict"] = "reject"
                    item["feedback"] = "摘要研究对象与原文不符。"
                    item["evidence"] = []
            accepted["verdict"] = "reject"
            accepted["feedback"] = "研究对象错误，不能通过。"
            return json.dumps(accepted, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class FakeQuoteGuidanceClient(FakeClient):
    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【待复核的指导性摘要候选" in prompt:
            accepted = json.loads(super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode))
            for item in accepted["field_reviews"]:
                if item["field"] == "key_results":
                    item["evidence"] = [{"block_id": "s1:b1", "quote": "this quote is not in the original"}]
            return json.dumps(accepted, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class SummaryReviewTests(unittest.TestCase):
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

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build(self, client: FakeClient, *, out: Path | None = None, review_rounds: int = 2):
        return build_documents(
            [("paper-x", self.md_path)],
            out or self.out,
            client,
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
            review_rounds=review_rounds,
        )

    def _overlay(self) -> dict:
        return json.loads((self.out / "docs" / "paper-x.json").read_text(encoding="utf-8"))

    def test_build_records_independent_reviews_and_verified_index_state(self) -> None:
        client = FakeClient()
        summary = self._build(client)
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["unverified"], [])
        overlay = self._overlay()
        self.assertEqual(document_verification(overlay, model_name="deepseek-flash")["status"], "verified")
        guidance_review = overlay["guidance_review"]
        self.assertEqual(guidance_review["verdict"], "accept")
        self.assertEqual(guidance_review["rounds"], 1)
        self.assertEqual(guidance_review["candidate_sha256"], guidance_sha(overlay["guidance"]))
        self.assertEqual(guidance_review["reviewer_model"], "deepseek-flash")
        self.assertEqual(len(guidance_review["field_reviews"]), 7)
        self.assertEqual(overlay["guidance"]["outlook"], "作者预期该 tandem 设计可指导其他催化剂的制备。")
        outlook_review = next(
            item for item in guidance_review["field_reviews"] if item["field"] == "outlook"
        )
        self.assertEqual(outlook_review["verdict"], "accept")
        self.assertTrue(outlook_review["evidence"][0]["quote_ok"])
        self.assertEqual(len(overlay["node_annotations"]), len(overlay["node_reviews"]))
        for node_id, annotation in overlay["node_annotations"].items():
            review = overlay["node_reviews"][node_id]
            self.assertEqual(review["verdict"], "accept")
            self.assertEqual(review["candidate_sha256"], annotation_sha(annotation))
        self.assertTrue(any("【待复核的指导性摘要候选" in call for call in client.calls))
        self.assertTrue(any("【待复核的节点浓缩候选" in call for call in client.calls))
        conn = sqlite3.connect(self.out / "index.sqlite")
        try:
            state, reason = conn.execute(
                "SELECT verification_state, verification_reason FROM docs WHERE doc_id='paper-x'"
            ).fetchone()
        finally:
            conn.close()
        self.assertEqual(state, "verified")
        self.assertEqual(reason, "")

    def test_revise_feedback_regen_then_rechecks_both_guidance_and_gist(self) -> None:
        client = RevisingSummaryReviewClient()
        summary = self._build(client)
        self.assertEqual(summary["unverified"], [])
        overlay = self._overlay()
        guidance_review = overlay["guidance_review"]
        self.assertEqual(guidance_review["rounds"], 2)
        self.assertEqual(guidance_review["history"][0]["review"]["verdict"], "revise")
        self.assertEqual(guidance_review["verdict"], "accept")
        self.assertEqual(client.guidance_reviews, 2)
        self.assertEqual(client.node_reviews, len(overlay["node_annotations"]) + 1)
        self.assertTrue(any(review["rounds"] == 2 for review in overlay["node_reviews"].values()))
        self.assertTrue(all(review["verdict"] == "accept" for review in overlay["node_reviews"].values()))
        self.assertTrue(
            any(
                "【正文主文开始】" in prompt
                and "上一轮独立复核反馈" in prompt
                and "首轮 key_results 需要补充条件" in prompt
                for prompt in client.calls
            )
        )
        self.assertTrue(
            any(
                "【本节点正文】" in prompt
                and "上一轮独立复核反馈" in prompt
                and "首轮 gist 需要补充条件" in prompt
                for prompt in client.calls
            )
        )
        self.assertEqual(document_verification(overlay, model_name="deepseek-flash")["status"], "verified")

    def test_repeated_revision_and_reject_leave_doc_unverified_and_unindexed(self) -> None:
        client = AlwaysReviseGuidanceClient()
        summary = self._build(client)
        self.assertEqual(summary["built"], ["paper-x"])
        self.assertEqual(len(summary["unverified"]), 1)
        self.assertEqual(client.guidance_reviews, 2)
        overlay = self._overlay()
        self.assertEqual(overlay["guidance_review"]["rounds"], 2)
        self.assertEqual(overlay["guidance"]["outlook"], "作者预期该 tandem 设计可指导其他催化剂的制备。")
        self.assertNotEqual(overlay["guidance_review"]["verdict"], "accept")
        self.assertEqual(document_verification(overlay, model_name="deepseek-flash")["status"], "unverified")
        self.assertEqual(search_guidance(self.out, ["copper"], top=5), [])
        index_manifest = json.loads((self.out / "index_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(index_manifest["verified_docs"], 0)
        self.assertEqual(index_manifest["unverified_docs"], 1)
        self.assertEqual(summary["index"]["verified_docs"], 0)

        reject_out = self.root / "out-reject"
        client_reject = RejectGuidanceClient()
        reject_summary = self._build(client_reject, out=reject_out)
        self.assertEqual(len(reject_summary["unverified"]), 1)
        self.assertEqual(client_reject.guidance_reviews, 1)
        rejected = json.loads((reject_out / "docs" / "paper-x.json").read_text(encoding="utf-8"))
        self.assertEqual(rejected["guidance_review"]["verdict"], "reject")
        self.assertEqual(document_verification(rejected, model_name="deepseek-flash")["status"], "unverified")

    def test_fake_quote_is_not_accepted_as_evidence(self) -> None:
        client = FakeQuoteGuidanceClient()
        summary = self._build(client)
        self.assertEqual(len(summary["unverified"]), 1)
        overlay = self._overlay()
        self.assertNotEqual(overlay["guidance_review"]["verdict"], "accept")
        self.assertTrue(any("不是" in p and "逐字" in p for p in overlay["guidance_review"]["problems"]))
        for item in overlay["guidance_review"]["field_reviews"]:
            if item["field"] == "key_results":
                self.assertEqual(item["verdict"], "uncertain")
                self.assertFalse(item["evidence"][0]["quote_ok"])
        self.assertEqual(document_verification(overlay, model_name="deepseek-flash")["status"], "unverified")

    def test_unverified_guidance_forbids_hard_filter_even_with_accepted_labels(self) -> None:
        self._build(AlwaysReviseGuidanceClient())
        result = label_build(
            self.out, "paper-x", LabelProposalClient(), need=NEED,
            model_name="deepseek-flash", tree_dir=self.tree_dir,
        )
        record = result["record"]
        self.assertEqual(record["guidance_identity"]["status"], "unverified")
        self.assertTrue(all(item["status"] == "accepted" for item in record["labels"]))
        self.assertTrue(all(item["hard_filter"] is False for item in record["labels"]))
        self.assertIn("guidance_unverified_no_hard_filter", record["warnings"])
        conn = sqlite3.connect(self.out / "index.sqlite")
        try:
            rows = conn.execute(
                "SELECT state, reason FROM doc_labels WHERE doc_id='paper-x' ORDER BY axis"
            ).fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [("uncertain", "unverified_guidance"), ("uncertain", "unverified_guidance")])

    def test_verification_detects_stale_or_tampered_review_records(self) -> None:
        self._build(FakeClient())
        overlay = self._overlay()
        self.assertEqual(document_verification(overlay, model_name="deepseek-flash")["status"], "verified")

        bad_prompt = copy.deepcopy(overlay)
        bad_prompt["meta"]["prompt_version"] = "old-prompt"
        self.assertEqual(document_verification(bad_prompt, model_name="deepseek-flash")["status"], "unverified")

        bad_model = copy.deepcopy(overlay)
        bad_model["meta"]["model"] = "another-model"
        self.assertEqual(document_verification(bad_model, model_name="another-model")["status"], "unverified")

        changed_guidance = copy.deepcopy(overlay)
        changed_guidance["guidance"]["problem"] = "被手工改过的摘要"
        self.assertEqual(document_verification(changed_guidance, model_name="deepseek-flash")["status"], "unverified")

        missing_node_review = copy.deepcopy(overlay)
        missing_node_review["node_reviews"].pop(next(iter(missing_node_review["node_reviews"])))
        self.assertEqual(document_verification(missing_node_review, model_name="deepseek-flash")["status"], "unverified")

    def test_review_normalizer_requires_all_fields_and_rejects_missing_verdict(self) -> None:
        blocks = {"s1:b1": {"block_id": "s1:b1", "text": "The catalyst retained 80% FE for 100 h at 200 mA cm-2."}}
        from nav.build import GUIDANCE_EVIDENCE_REQUIRED
        from nav.verification import GUIDANCE_REVIEW_FIELDS

        evidence = [{"block_id": "s1:b1", "quote": "The catalyst retained 80% FE for 100 h at 200 mA cm-2."}]
        field_names = list(GUIDANCE_REVIEW_FIELDS)
        reviews = [
            {
                "field": name,
                "verdict": "accept",
                "feedback": "有原文依据。",
                "evidence": evidence if name in GUIDANCE_EVIDENCE_REQUIRED else [],
            }
            for name in field_names
        ]
        good = {"verdict": "accept", "feedback": "全部有据。", "field_reviews": reviews}
        ok = _normalize_summary_review(
            good,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=blocks,
        )
        self.assertEqual(ok["verdict"], "accept")
        missing_field = copy.deepcopy(good)
        missing_field["field_reviews"] = missing_field["field_reviews"][:-1]
        normalized = _normalize_summary_review(
            missing_field,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=blocks,
        )
        self.assertEqual(normalized["verdict"], "uncertain")
        missing_verdict = copy.deepcopy(good)
        missing_verdict.pop("verdict")
        normalized = _normalize_summary_review(
            missing_verdict,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=blocks,
        )
        self.assertEqual(normalized["verdict"], "uncertain")
        placeholder = copy.deepcopy(good)
        for item in placeholder["field_reviews"]:
            if item["field"] == "outlook":
                item["evidence"] = []
        allowed = _normalize_summary_review(
            placeholder,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=blocks,
            candidate={"outlook": "主文未明确说明。"},
        )
        self.assertEqual(allowed["verdict"], "accept")
        needs_evidence = _normalize_summary_review(
            placeholder,
            required_fields=GUIDANCE_REVIEW_FIELDS,
            evidence_required_fields=GUIDANCE_EVIDENCE_REQUIRED,
            blocks_by_id=blocks,
            candidate={"outlook": "作者预期该方法可推广到其他金属。"},
        )
        self.assertEqual(needs_evidence["verdict"], "uncertain")


if __name__ == "__main__":
    unittest.main()
