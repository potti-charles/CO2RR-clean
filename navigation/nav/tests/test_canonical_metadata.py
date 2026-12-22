from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index
from nav.store import load_doc
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text


class CanonicalMetadataFlowTests(unittest.TestCase):
    def test_build_uses_filename_title_and_stores_doi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            (run / "units").mkdir(parents=True)
            main = run / "units" / "main.md"
            main.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
            (run / "run_manifest.json").write_text(
                json.dumps({"doc_id": "10.9999_test.1", "main_pdf": "x/Canonical Title_10.9999_test.1.pdf"}),
                encoding="utf-8",
            )
            tree_dir = root / "trees"
            write_tree_artifact(
                tree_dir,
                "10.9999_test.1",
                main,
                canonical={"title": "Canonical Title", "doi": "10.9999/test.1", "source_filename": "Canonical Title_10.9999_test.1.pdf"},
            )
            out = root / "out"
            summary = build_documents(
                [("10.9999_test.1", main)],
                out,
                FakeClient(),
                model_name="deepseek-flash",
                max_tokens=1024,
                progress=None,
                tree_dir=tree_dir,
            )
            self.assertEqual(summary["built"], ["10.9999_test.1"])
            self.assertEqual(summary["failed"], [])
            doc = load_doc(out, "10.9999_test.1")
            self.assertEqual(doc["meta"]["title"], "Canonical Title")
            self.assertEqual(doc["meta"]["doi"], "10.9999/test.1")
            self.assertEqual(doc["meta"]["title_source"], "filename")
            # index carries the DOI and search results expose it
            con = sqlite3.connect(out / "index.sqlite")
            try:
                row = con.execute("select title, doi from docs where doc_id=?", ("10.9999_test.1",)).fetchone()
            finally:
                con.close()
            self.assertEqual(tuple(row), ("Canonical Title", "10.9999/test.1"))
            build_index(out, tree_dir=tree_dir)


if __name__ == "__main__":
    unittest.main()
