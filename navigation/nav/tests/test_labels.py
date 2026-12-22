from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index, search_guidance_three_valued
from nav.labels import (
    LabelError,
    _hard_status_for_record,
    apply_human_decision,
    label_build,
    label_build_documents,
    load_label_record,
    review_queue,
)
from nav.needs import NeedParserError, load_need, parse_user_need
from nav.query import initial_search
from nav.textseg import extract_main_text
from nav.tests.test_nav import FakeClient, SAMPLE_MD

NEED = {
    "need_id": "cu_c2plus_v0",
    "raw_query": "用铜基催化剂把 CO2 还原成多碳产物的论文（旧口径）",
    "labels": [
        {
            "axis": "material_family",
            "value": "cu_based",
            "definition": "本文实际研究的催化剂是 Cu 基（Cu / Cu 氧化物 / Cu 衍生），不是仅引用或对照。",
        },
        {
            "axis": "products",
            "value": "c2_plus",
            "definition": "本文实际研究或报告 C2+ 多碳产物；仅背景或展望提及不算。",
        },
    ],
}


class LabelProposalClient:
    """Fake only for the label prompts (does not answer nav guidance itself)."""

    def __init__(self, *, statuses=None, confidence="high", verdict="accept", quote_ok=True, guidance_quote_ok=True, missing_review=False, revise_first=False):
        self.calls: list[str] = []
        self.statuses = dict(statuses or {"material_family=cu_based": "present", "products=c2_plus": "present"})
        self.confidences = {k: confidence for k in self.statuses}
        self.confidences.update(getattr(self, "_extra_conf", {}))
        self.verdict = verdict
        self.quote_ok = quote_ok
        self.guidance_quote_ok = guidance_quote_ok
        self.missing_review = missing_review
        self.revise_first = revise_first
        self.review_calls = 0
        self.proposal_calls = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.calls.append(prompt)
        if "【本次需要判断的 label" in prompt:
            self.proposal_calls += 1
            assert "【指导性摘要" in prompt  # proposal sees guidance
            section = prompt.split("【本次需要判断的 label（必须逐项给出，axis/value 原样返回）】", 1)[1].split("【上一轮独立复核反馈】", 1)[0]
            requested = re.findall(r'"axis": "([^"]+)",\s*"value": "([^"]+)"', section)
            labels = []
            for axis, value in requested:
                key = f"{axis}={value}"
                labels.append(
                    {
                        "axis": axis,
                        "value": value,
                        "status": self.statuses.get(key, "present"),
                        "confidence": self.confidences.get(key, "high"),
                        "guidance_quote": "铜基催化剂将 CO2 还原为 C2+ 多碳产物" if self.guidance_quote_ok else "摘要里根本没有这句",
                        "check_terms": ["Cu", "C2+", "catalyst", "copper"],
                        "reason": "指导性摘要写明本文使用 Cu–Ag tandem 催化剂并报告 C2+ 产物。",
                    }
                )
            return json.dumps({"labels": labels, "notes": "只依据指导性摘要提议，需复核"}, ensure_ascii=False)
        if "【从共享章节树按需取回的原文块" in prompt:
            self.review_calls += 1
            section = prompt.split("【本次需要复核的 label】", 1)[1].split("【前一位提议 AI 的输出】", 1)[0]
            requested = re.findall(r'"axis": "([^"]+)",\s*"value": "([^"]+)"', section)
            blocks = re.findall(r"=== \[([^\]]+?)\s*\|[^\]]*\] ===\n(.*?)(?=\n=== \[|\Z)", prompt, flags=re.S)
            block_text = "\n".join(text for _, text in blocks)
            if self.missing_review:
                return json.dumps({"verdict": "accept", "feedback": "通过"}, ensure_ascii=False)
            if self.revise_first and self.review_calls == 1:
                return json.dumps(
                    {
                        "verdict": "revise",
                        "feedback": "请降低置信度并说明依据",
                        "labels": [
                            {"axis": a, "value": v, "verdict": "revise", "feedback": "证据不够直接，改为 medium", "evidence": []}
                            for a, v in requested
                        ],
                    },
                    ensure_ascii=False,
                )
            evidence = []
            if self.quote_ok:
                preferred = [
                    "The Cu-Ag tandem catalyst enhances C2+ production by CO spillover and stabilizes the interface.",
                    "This work designs a Cu-Ag tandem catalyst to improve C2+ selectivity.",
                    "The catalyst retained 80% FE for 100 h at 200 mA cm-2.",
                ]
                chosen = next(((bid, text) for bid, text in blocks if any(q in text for q in preferred)), None)
                if chosen is not None:
                    quote = next(q for q in preferred if q in chosen[1])
                    evidence = [{"block_id": chosen[0], "quote": quote}]
                else:
                    evidence = [{"block_id": blocks[0][0], "quote": "identifiable original sentence"}]
            else:
                evidence = [{"block_id": blocks[0][0], "quote": "this sentence is not in original text"}]
            verdict = self.verdict
            return json.dumps(
                {
                    "verdict": verdict,
                    "feedback": "已核对原文块：Cu-Ag tandem 催化剂并报告 C2+ 产物，提议与原文一致。",
                    "labels": [
                        {"axis": a, "value": v, "verdict": verdict, "feedback": "核对结果与提议一致", "evidence": evidence}
                        for a, v in requested
                    ],
                },
                ensure_ascii=False,
            )
        raise AssertionError("unexpected prompt: " + prompt[:120])


class LabelPipelineTests(unittest.TestCase):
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
        base = FakeClient()
        build_documents(
            [("paper-x", self.md_path)],
            self.out,
            base,
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_need_requires_llm_and_structured_labels(self) -> None:
        with self.assertRaises(NeedParserError):
            parse_user_need("用铜基催化剂把 CO2 还原成多碳产物的论文")
        with self.assertRaises(LabelError):
            label_build(self.out, "paper-x", LabelProposalClient(), need={"raw_query": "铜基 多碳"})

    def test_label_build_uses_guidance_for_proposal_and_original_for_review(self) -> None:
        client = LabelProposalClient()
        result = label_build(
            self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir
        )
        self.assertEqual(result["status"], "built")
        record = result["record"]
        self.assertEqual(record["schema_version"], "doc-labels-1")
        self.assertEqual(record["requirement"]["need_id"], "cu_c2plus_v0")
        self.assertEqual(record["guidance_identity"]["status"], "verified")
        self.assertEqual(client.proposal_calls, 1)
        self.assertEqual(client.review_calls, 1)
        prop_prompt = next(p for p in client.calls if "【本次需要判断的 label" in p)
        self.assertIn("【指导性摘要", prop_prompt)
        self.assertNotIn("【从共享章节树按需取回的原文块", prop_prompt)
        self.assertNotIn("retained 80% FE", prop_prompt)
        review_prompt = next(p for p in client.calls if "【从共享章节树按需取回的原文块" in p)
        self.assertIn("=== [", review_prompt)
        self.assertIn("Cu-Ag", review_prompt)
        self.assertTrue(record["labels"])
        for item in record["labels"]:
            self.assertEqual(item["status"], "accepted")
            self.assertEqual(item["review"]["verdict"], "accept")
            self.assertTrue(item["hard_filter"])
            self.assertTrue(item["review"]["evidence_ok"])
        # Cached rebuild with the same need/prompt/model/sources does not call the model.
        again = label_build(self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        self.assertEqual(again["status"], "skipped")
        self.assertEqual(client.proposal_calls, 1)

    def test_missing_review_or_bad_quote_is_uncertain_and_queued(self) -> None:
        for kwargs in ({"missing_review": True}, {"quote_ok": False}):
            client = LabelProposalClient(**kwargs)
            result = label_build(
                self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir, force=True
            )
            for item in result["record"]["labels"]:
                self.assertEqual(item["status"], "uncertain")
                self.assertFalse(item["hard_filter"])
                self.assertTrue(item["human"]["required"])
            payload = search_guidance_three_valued(
                self.out, ["copper"], top=5, need=NEED, label_filters=[("material_family", "cu_based")]
            )
            self.assertEqual(len(payload["results"]), 1)
            self.assertEqual(payload["results"][0]["label_state"], "uncertain")
            self.assertTrue(payload["results"][0]["label_flags"])
            self.assertEqual(payload["report"]["counts"]["present_confirmed"], 0)
            self.assertTrue(payload["report"]["fallback"])
            queue = review_queue(self.out)
            self.assertTrue(queue["pending"])

    def test_revise_feedback_retries_then_accepts(self) -> None:
        foil = LabelProposalClient(revise_first=True)
        tmp_out = self.root / "out_rev"
        import shutil

        shutil.copytree(self.out, tmp_out)
        # Fix absolute tree_dir stored inside overlay: copy docs already points at self.tree_dir.
        result = label_build(tmp_out, "paper-x", foil, need=NEED, model_name="deepseek-flash")
        self.assertEqual(result["record"]["review_rounds"], 2)
        self.assertEqual(foil.proposal_calls, 2)
        self.assertEqual(foil.review_calls, 2)
        self.assertTrue(all(i["status"] == "accepted" for i in result["record"]["labels"]))
        second_prop = [p for p in foil.calls if "【本次需要判断的 label" in p][1]
        self.assertIn("证据不够直接", second_prop)

    def test_low_confidence_is_displayed_but_not_hard_filter_eligible(self) -> None:
        client = LabelProposalClient(confidence="medium")
        result = label_build(
            self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir, force=True
        )
        for item in result["record"]["labels"]:
            self.assertEqual(item["status"], "accepted")
            self.assertFalse(item["hard_filter"])
        payload = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("products", "c2_plus")]
        )
        self.assertEqual(payload["results"][0]["label_state"], "uncertain")

    def test_human_review_three_valued_filter_and_staleness(self) -> None:
        client = LabelProposalClient()
        label_build(self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        # Confirmed present passes hard filter with no fallback.
        hit = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("material_family", "cu_based")]
        )
        self.assertEqual(len(hit["results"]), 1)
        self.assertEqual(hit["results"][0]["label_state"], "present")
        self.assertFalse(hit["report"]["fallback"])
        # Same axis/value but the query is using a different definition (the
        # taxonomy default, not the need override): must NOT inherit the label.
        mismatch = search_guidance_three_valued(
            self.out, ["copper"], top=5, label_filters=[("material_family", "cu_based")]
        )
        self.assertEqual(mismatch["results"][0]["label_state"], "uncertain")
        self.assertEqual(mismatch["results"][0]["label_flags"][0]["reason"], "criterion_mismatch")
        # The other requested value is not in the record -> kept and flagged.
        other = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("products", "formate_formic_acid")]
        )
        self.assertEqual(len(other["results"]), 1)
        self.assertEqual(other["results"][0]["label_state"], "uncertain")
        self.assertTrue(other["results"][0]["label_flags"])
        # Human rejects present -> uncertain, kept.
        record = apply_human_decision(
            self.out, "paper-x", "material_family", "cu_based", "rejected", note="原文实际只有 Ag 对照"
        )
        item = record["labels"][0]
        self.assertEqual(item["status"], "human_rejected")
        self.assertFalse(item["hard_filter"])
        rejected = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("material_family", "cu_based")]
        )
        self.assertEqual(rejected["results"][0]["label_state"], "uncertain")
        self.assertTrue(rejected["report"]["fallback"])
        # Human corrects to a confirmed negative -> excluded.
        record = apply_human_decision(
            self.out, "paper-x", "material_family", "cu_based", "corrected", final_status="absent", note="核实非 Cu"
        )
        item = record["labels"][0]
        self.assertEqual(item["final"]["status"], "absent")
        self.assertTrue(item["hard_filter"])
        negative = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("material_family", "cu_based")]
        )
        self.assertEqual(len(negative["results"]), 0)
        self.assertEqual(negative["report"]["counts"]["absent_excluded"], 1)
        self.assertEqual(_hard_status_for_record(record, "material_family", "cu_based"), "absent")
        # Requirement definition change invalidates carried-over human decision.
        changed = json.loads(json.dumps(NEED))
        changed["labels"][0]["definition"] = "改为只算纯 Cu 单质；含氧化物不算。"
        rebuild = label_build(
            self.out, "paper-x", client, need=changed, model_name="deepseek-flash", tree_dir=self.tree_dir, force=True
        )
        self.assertIsNone(rebuild["record"]["labels"][0]["human"]["decision"])
        self.assertTrue(rebuild["record"]["warnings"])
        self.assertTrue(rebuild["record"]["labels"][0]["hard_filter"])
        # Stale source/tree mismatch turns an accepted record uncertain.
        record["source_hashes"]["main_sha256"] = "0" * 64
        (self.out / "labels" / "paper-x.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        stale_hit = search_guidance_three_valued(
            self.out, ["copper"], top=5, need=NEED, label_filters=[("material_family", "cu_based")]
        )
        self.assertEqual(stale_hit["results"][0]["label_state"], "uncertain")
        self.assertTrue(stale_hit["report"]["fallback"])

    def test_initial_search_wires_three_valued_report(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        payload = initial_search(
            self.out, "怎么用铜基催化剂产生多碳产物", client=FakeClient(), top=5,
            label_filters=[("material_family", "cu_based")], need=NEED,
        )
        self.assertIn("label_report", payload)
        self.assertEqual(payload["results"][0]["label_state"], "present")
        self.assertEqual(payload["label_report"]["counts"]["present_confirmed"], 1)

    def test_index_rebuild_does_not_destroy_label_and_default_search_unchanged(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        build_index(self.out)
        self.assertTrue((self.out / "labels" / "paper-x.json").is_file())
        # Without explicit need/labels no label filter is applied (no guessing from the query).
        payload = initial_search(self.out, "铜基", client=None, top=5)
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["label_filters"], [])

    def test_fallback_label_value_cannot_be_sent_to_hard_filter(self) -> None:
        with self.assertRaises(LabelError):
            label_build(
                self.out, "paper-x", LabelProposalClient(),
                need={"labels": [{"axis": "products", "value": "general_or_unspecified"}]},
                model_name="deepseek-flash", tree_dir=self.tree_dir,
            )
        with self.assertRaises(ValueError):
            search_guidance_three_valued(
                self.out, ["copper"], top=5, need=NEED, label_filters=[("products", "general_or_unspecified")]
            )


if __name__ == "__main__":
    unittest.main()
