from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.store import load_doc
from nav.textseg import extract_main_text
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from webapp import create_app

REF_MARKER = "TRACE_ONLY_REFERENCE_7 never feed this to a summarizer."


def _traceability() -> dict:
    return {
        "kind": "references",
        "visibility": "user_trace_only",
        "note": "仅用户溯源用",
        "references": {
            "schema_version": "co2rr-references-1",
            "doc_id": "paper-x",
            "status": "parsed",
            "entry_count": 1,
            "entries": [
                {"number": 1, "label": "[1]", "text": REF_MARKER, "pdf_pages": [7]}
            ],
        },
    }


class TraceabilityIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.md_path = self.root / "sample.md"
        self.md_path.write_text(SAMPLE_MD, encoding="utf-8")
        self.out = self.root / "out"
        self.tree_dir = self.root / "trees"
        main_only = self.root / "main.md"
        main_only.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
        write_tree_artifact(self.tree_dir, "paper-x", main_only, traceability=_traceability())
        self.fake = FakeClient()
        self.summary = build_documents(
            [("paper-x", self.md_path)],
            self.out,
            self.fake,
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_references_are_preserved_but_never_sent_to_ai_or_indexed(self) -> None:
        self.assertEqual(self.summary["failed"], [])
        doc = load_doc(self.out, "paper-x")
        self.assertEqual(doc["traceability"]["references"]["entries"][0]["text"], REF_MARKER)
        self.assertNotIn(REF_MARKER, json.dumps(doc["blocks"], ensure_ascii=False))
        self.assertNotIn(REF_MARKER, json.dumps(doc["tree"], ensure_ascii=False))
        self.assertTrue(self.fake.calls)
        self.assertFalse(any(REF_MARKER in prompt for prompt in self.fake.calls))
        conn = sqlite3.connect(self.out / "index.sqlite")
        try:
            stored = " ".join(
                str(row[0] or "")
                for row in conn.execute("SELECT guidance_json FROM docs").fetchall()
            )
        finally:
            conn.close()
        self.assertNotIn(REF_MARKER, stored)

    def test_references_endpoint_is_on_demand_and_keeps_traceability_separate(self) -> None:
        app = create_app(self.out, client=FakeClient())
        with TestClient(app) as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("trace-refs", page.text)
            response = client.get("/api/references", params={"doc_id": "paper-x"})
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["available"])
            self.assertTrue(data["traceability_only"])
            self.assertEqual(data["entry_count"], 1)
            self.assertEqual(data["entries"][0]["text"], REF_MARKER)
            missing = client.get("/api/references", params={"doc_id": "does-not-exist"})
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
