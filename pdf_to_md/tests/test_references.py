from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import fitz

from co2rr_md import staged
from co2rr_md.references import extract_references, write_references_artifacts


def _make_pdf(path: Path, lines: list[str]) -> None:
    doc = fitz.open()
    page = doc.new_page(width=1000, height=900)
    y = 50
    for line in lines:
        page.insert_text((36, y), line, fontsize=8)
        y += 12
    doc.save(str(path))
    doc.close()


class ReferenceExtractionTests(unittest.TestCase):
    def test_extracts_numbered_entries_and_continuations(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            pdf = Path(raw) / "sample.pdf"
            _make_pdf(
                pdf,
                [
                    "A paper title",
                    "1. Introduction",
                    "Body text cites [1] and [2].",
                    "References",
                    "[1] A. Author, A title of the first reference,",
                    "Journal of Tests 1 (2020) 1-10.",
                    "[2] B. Author, Another title,",
                    "Journal of Tests 2 (2021) 20-30.",
                ],
            )
            data = extract_references(pdf, doc_id="sample")
            self.assertEqual(data["status"], "parsed")
            self.assertEqual(data["entry_count"], 2)
            self.assertEqual([item["number"] for item in data["entries"]], [1, 2])
            self.assertIn("Journal of Tests 1 (2020) 1-10.", data["entries"][0]["text"])
            self.assertEqual(data["entries"][0]["label"], "[1]")
            self.assertEqual(data["heading"], "References")

    def test_missing_reference_heading_is_not_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            pdf = Path(raw) / "none.pdf"
            _make_pdf(pdf, ["A short paper", "Only body text, no bibliography heading."])
            data = extract_references(pdf)
            self.assertEqual(data["status"], "not_found")
            self.assertEqual(data["entries"], [])
            self.assertEqual(data["entry_count"], 0)

    def test_writes_json_and_markdown_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            pdf = root / "sample.pdf"
            _make_pdf(pdf, ["Body", "References", "[1] First reference entry."])
            result = write_references_artifacts(pdf, root / "run", doc_id="sample")
            self.assertEqual(result["status"], "parsed")
            self.assertEqual(result["entry_count"], 1)
            data = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "co2rr-references-1")
            text = Path(result["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("[1] First reference entry.", text)
            self.assertIn("仅用户溯源用", text)

    def test_real_pilot_pdf_has_complete_numbered_reference_list(self) -> None:
        pdf = Path(r"C:\Users\61888\Desktop\CO2RRC2+文献\1-s2.0-S0042207X24000630-main.pdf")
        if not pdf.is_file():
            self.skipTest("pilot PDF not on this machine")
        data = extract_references(pdf, doc_id="1-s2.0-S0042207X24000630-main")
        self.assertEqual(data["status"], "parsed")
        self.assertEqual(data["entry_count"], 50)
        self.assertEqual([entry["number"] for entry in data["entries"]], list(range(1, 51)))
        self.assertTrue(data["entries"][0]["text"].startswith("G. Wang"))
        self.assertTrue(data["entries"][-1]["text"].endswith("8696–8700."))
        all_text = " ".join(entry["text"] for entry in data["entries"])
        self.assertNotIn("Vacuum 222 (2024) 113017", all_text)
        self.assertNotIn("J. Wang et al.", all_text)

    def test_staged_run_writes_references_sidecars_without_calling_model(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            pdf = root / "sample.pdf"
            _make_pdf(pdf, ["Main text", "References", "[1] A traceable reference."])
            out = root / "run"
            settings = SimpleNamespace(model="fake", page_dpi=100, max_tokens=100)
            with mock.patch.object(
                staged,
                "_load_or_create_unit",
                return_value=("# Sample\n\nMain text.\n", {"status": "complete", "usage": {}}, True),
            ), mock.patch.object(staged, "pdf_review_images", return_value=[]), mock.patch.object(
                staged,
                "_load_or_classify_article_type",
                return_value={"article_type": "research", "confidence": "high", "reason": "test"},
            ):
                manifest = staged.run_staged(pdf, [], out, settings, "sample")
            self.assertEqual(manifest["references"]["status"], "parsed")
            self.assertEqual(manifest["references"]["entry_count"], 1)
            self.assertEqual(manifest["article_type"]["article_type"], "research")
            self.assertTrue(manifest["ingest_eligible"])
            self.assertTrue(Path(manifest["outputs"]["references_json"]).is_file())
            self.assertTrue(Path(manifest["outputs"]["references_markdown"]).is_file())
            self.assertNotIn(
                "A traceable reference.", (out / "document.raw.md").read_text(encoding="utf-8")
            )


if __name__ == "__main__":
    unittest.main()
