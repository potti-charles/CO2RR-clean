from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path


INDEX_DIR = Path(__file__).resolve().parents[1]
if str(INDEX_DIR) not in sys.path:
    sys.path.insert(0, str(INDEX_DIR))

from review_kb import markdown  # noqa: E402
from review_kb.direction import extract, prompts, search, store  # noqa: E402
from review_kb.direction.extract import extract_section, normalise_review  # noqa: E402
from review_kb.direction.frame import build_frame, render_toc, section_by_id  # noqa: E402
from review_kb.direction.pipeline import build_direction_review  # noqa: E402


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "review_sample.md"

_QUOTE = (
    "Tandem Cu-Co catalysts are designed to enrich *CO intermediates and "
    "promote C-C coupling, improving ethylene selectivity."
)
_DRAFT = {
    "statement": "串联 Cu-Co 催化剂有利于富集 *CO 中间体并提高乙烯选择性。",
    "conditions": "",
    "time": "",
    "aspects": ["conclusion"],
    "evidence": [{"block_id": "s3:b1", "quote": _QUOTE}],
}
_REVISED = {
    "statement": "该综述把串联 Cu-Co 催化剂作为富集 *CO 中间体、促进 C-C 偶联以提高乙烯选择性的例子。",
    "conditions": "对象为串联 Cu-Co 催化剂",
    "time": "",
    "aspects": ["conclusion", "method_standard"],
    "evidence": [{"block_id": "s3:b1", "quote": _QUOTE}],
}


class LoopClient:
    """Fake model: only the Tandem section gets a unit; first review asks revise."""

    def __init__(self):
        self.calls: list[str] = []
        self.review_calls_for_tandem = 0
        self.revise_calls = 0

    def chat_json(self, prompt: str, *, system: str | None = None, max_tokens=None):
        self.calls.append(prompt)
        if prompt.startswith("任务：初提。"):
            if "Tandem Cu-Co catalysts are designed to enrich" in prompt:
                return {"units": [dict(_DRAFT)]}
            return {"units": []}
        if prompt.startswith("任务：独立复核。"):
            has_candidate = '"statement"' in prompt and "串联 Cu-Co 催化剂" in prompt
            if not has_candidate:
                return {"verdicts": [], "missing": []}
            self.review_calls_for_tandem += 1
            if self.review_calls_for_tandem == 1:
                return {
                    "verdicts": [
                        {
                            "index": 1,
                            "decision": "revise",
                            "feedback": "statement 需要明确这是该综述的表述；保留原文证据。",
                        }
                    ],
                    "missing": [],
                }
            return {
                "verdicts": [{"index": 1, "decision": "accept", "feedback": "有原文依据，限定清楚。"}],
                "missing": [],
            }
        if prompt.startswith("任务：按复核意见修订。"):
            self.revise_calls += 1
            return {"units": [dict(_REVISED)]}
        raise AssertionError("未识别的提示词")


class DirectionFrameAndReviewTests(unittest.TestCase):
    def setUp(self):
        self.parsed = markdown.parse_review_file(FIXTURE)
        self.frame = build_frame(self.parsed)
        self.tandem = section_by_id(self.frame, "s3")

    def test_frame_keeps_title_abstract_toc_and_section_paths(self):
        self.assertEqual(self.frame["title"], "Copper Catalysts for CO2 Electroreduction: A Review")
        self.assertIn("C-C coupling strategies", self.frame["abstract"])
        self.assertEqual(self.frame["doi"], "")  # references' DOIs must not become the review DOI
        headings = [entry["heading"] for entry in self.frame["toc"]]
        self.assertIn("Tandem Catalysts and C-C Coupling", headings)
        self.assertTrue(any("Abstract" in entry["path"] for entry in self.frame["toc"]))
        self.assertEqual(self.tandem["path"], ["Tandem Catalysts and C-C Coupling"])
        self.assertEqual(self.tandem["blocks"][0]["block_id"], "s3:b1")
        self.assertIn("Tandem Catalysts and C-C Coupling", render_toc(self.frame))
        self.assertEqual(len(self.frame["references"]), 2)

    def test_propose_review_revise_review_accept(self):
        client = LoopClient()
        result = extract_section(self.frame, self.tandem, client, max_rounds=2)
        self.assertEqual(result["uncertain"], [])
        self.assertEqual(len(result["accepted"]), 1)
        unit = result["accepted"][0]
        self.assertIn("该综述把", unit["statement"])
        self.assertEqual(unit["review_status"], "accepted")
        self.assertEqual(unit["review_rounds"], 2)
        self.assertEqual(unit["aspects"], ["conclusion", "method_standard"])
        self.assertEqual(result["llm_calls"], 4)
        self.assertEqual([item["review"]["verdicts"][0]["decision"] for item in result["audit"]], ["revise", "accept"])
        self.assertEqual(client.revise_calls, 1)
        self.assertEqual(client.review_calls_for_tandem, 2)
        # The independent reviewer gets the original block, not only the summary.
        first_review_prompt = client.calls[1]
        self.assertIn("Tandem Cu-Co catalysts are designed to enrich", first_review_prompt)
        self.assertIn('"decision"', json.dumps(result["audit"][0]["review"]))

    def test_invalid_quote_is_rejected_before_review(self):
        class BadQuoteClient:
            def __init__(self):
                self.calls = 0

            def chat_json(self, prompt, *, system=None, max_tokens=None):
                self.calls += 1
                if prompt.startswith("任务：初提。"):
                    bad = dict(_DRAFT)
                    bad["evidence"] = [{"block_id": "s3:b1", "quote": "不是原文的句子"}]
                    return {"units": [bad]}
                return {"verdicts": [], "missing": []}

        client = BadQuoteClient()
        result = extract_section(self.frame, self.tandem, client, max_rounds=1)
        self.assertEqual(result["accepted"], [])
        self.assertEqual(result["uncertain"], [])
        self.assertTrue(any(item["code"] == "EVIDENCE_QUOTE_NOT_FOUND" for item in result["issues"]))
        self.assertEqual(client.calls, 2)  # propose + review of the empty valid set

    def test_reviewer_without_verdict_never_becomes_accepted(self):
        class NoVerdictClient:
            def chat_json(self, prompt, *, system=None, max_tokens=None):
                if prompt.startswith("任务：初提。"):
                    return {"units": [dict(_DRAFT)]}
                return {"verdicts": [], "missing": []}

        result = extract_section(self.frame, self.tandem, NoVerdictClient(), max_rounds=1)
        self.assertEqual(result["accepted"], [])
        self.assertEqual(len(result["uncertain"]), 1)
        self.assertEqual(result["uncertain"][0]["review_decision"], "uncertain")

    def test_normalise_review_fills_missing_indices_as_uncertain(self):
        review = normalise_review(
            {"verdicts": [{"index": 1, "decision": "accept", "feedback": "ok"}], "missing": []},
            unit_count=2,
        )
        self.assertEqual([item["decision"] for item in review["verdicts"]], ["accept", "uncertain"])

    def test_build_full_layer_persists_and_keeps_audit(self):
        client = LoopClient()
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "direction.sqlite"
            connection = store.connect(database)
            store.init_db(connection)
            try:
                summary = build_direction_review(
                    connection,
                    self.parsed,
                    client,
                    model="fake-model",
                    prompt_version="fake-version",
                    max_rounds=2,
                )
                self.assertEqual(summary["accepted"], 1)
                self.assertEqual(summary["uncertain"], 0)
                self.assertEqual(summary["llm_calls"], 14)
                counts = store.counts(connection)
                self.assertEqual(counts["dir_reviews"], 1)
                self.assertEqual(counts["accepted"], 1)
                saved = store.get_review(connection, "review_sample")
                self.assertEqual(saved["frame"]["title"], self.frame["title"])
                self.assertEqual(len(saved["audit"]), 7)  # s1..s6 plus second review round for s3
                self.assertEqual(saved["model"], "fake-model")
                # Stored frame still carries author structure, not flat text.
                self.assertIn("toc", saved["frame"])
                self.assertIn("abstract", saved["frame"])
                stored_unit = store.load_units(connection)[0]
                self.assertEqual(
                    stored_unit["section_path"], ["Tandem Catalysts and C-C Coupling"]
                )
            finally:
                connection.close()


class DirectionSearchTests(unittest.TestCase):
    def setUp(self):
        self.parsed = markdown.parse_review_file(FIXTURE)
        self.frame = build_frame(self.parsed)
        self.connection = store.connect(":memory:")
        store.init_db(self.connection)
        extraction = extract.extract_review(
            self.frame, LoopClient(), max_rounds=2, section_ids=["s3"]
        )
        store.save_review_layer(
            self.connection,
            self.frame,
            extraction,
            model="fake-model",
            prompt_version="fake-version",
        )

    def tearDown(self):
        self.connection.close()

    def test_chinese_natural_question_hits_without_spaces(self):
        # The old whole-substring path returned zero for this form of question.
        hits = search.search_units(
            self.connection, "串联Cu-Co催化剂如何提高乙烯选择性", top=3
        )
        self.assertTrue(hits)
        self.assertIn("乙烯", hits[0]["statement"])
        self.assertEqual(hits[0]["review_title"], self.frame["title"])
        self.assertGreater(hits[0]["coverage"], 0)

    def test_aspect_filter_is_optional_and_and_across_aspects(self):
        both = search.search_units(
            self.connection,
            "串联Cu-Co催化剂如何提高乙烯选择性",
            top=3,
            aspects=["conclusion", "method_standard"],
        )
        only_one = search.search_units(
            self.connection,
            "串联Cu-Co催化剂如何提高乙烯选择性",
            top=3,
            aspects=["method_standard"],
        )
        none = search.search_units(
            self.connection, "串联Cu-Co催化剂如何提高乙烯选择性", aspects=["history"]
        )
        self.assertEqual(len(both), 1)
        self.assertEqual(len(only_one), 1)
        self.assertEqual(none, [])
        with self.assertRaises(ValueError):
            search.search_units(self.connection, "x", aspects=["not_an_aspect"])

    def test_aspect_view_returns_accepted_units_only(self):
        view = search.aspect_view(self.connection, "conclusion")
        self.assertEqual(len(view), 1)
        self.assertEqual(search.aspect_view(self.connection, "history"), [])

    def test_tokenizer_handles_chinese_and_english(self):
        tokens = search.tokenize("离域态如何影响产物选择性 CO2RR selectivity")
        self.assertIn("离域", tokens)
        self.assertIn("选择", tokens)
        self.assertIn("co2rr", tokens)
        self.assertIn("selectivity", tokens)


if __name__ == "__main__":
    unittest.main()
