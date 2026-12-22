from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index, has_doc_label_index, refresh_label_index_for_doc, search_guidance_label_index
from nav.labels import label_build
from nav.query import initial_search
from nav.tests.test_labels import LabelProposalClient
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text

NEED = {"labels": [{"axis": "material_family", "value": "cu_based"}]}
NEED_BOTH = {
    "labels": [
        {"axis": "material_family", "value": "cu_based"},
        {"axis": "products", "value": "c2_plus"},
    ]
}


class MaterializedLabelIndexTests(unittest.TestCase):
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

    def _rows(self) -> dict[tuple[str, str], tuple[str, str]]:
        conn = sqlite3.connect(str(self.out / "index.sqlite"))
        try:
            rows = conn.execute("SELECT axis, value, state, reason FROM doc_labels WHERE doc_id='paper-x'").fetchall()
        finally:
            conn.close()
        return {(axis, value): (state, reason) for axis, value, state, reason in rows}

    def test_label_build_materializes_fixed_states_and_fast_search_never_loads_docs(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED_BOTH, model_name="deepseek-flash", tree_dir=self.tree_dir)
        self.assertTrue(has_doc_label_index(self.out))
        rows = self._rows()
        self.assertEqual(rows[("material_family", "cu_based")][0], "present")
        self.assertEqual(rows[("products", "c2_plus")][0], "present")
        # The fast query path must not call load_doc (full doc + tree + hash checks) at all.
        with mock.patch("nav.index.load_doc", side_effect=AssertionError("query must not load full docs")):
            payload = search_guidance_label_index(
                self.out,
                ["copper"],
                top=5,
                label_filters=[("material_family", "cu_based"), ("products", "c2_plus")],
            )
        self.assertEqual(payload["report"]["label_index"], "materialized_fixed_defaults")
        self.assertEqual(payload["report"]["counts"]["present_confirmed"], 1)
        self.assertEqual(payload["results"][0]["label_state"], "present")
        self.assertFalse(payload["report"]["fallback"])

    def test_rebuild_index_populates_from_existing_label_records(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        # Simulate an index that predates the doc_labels table by rebuilding it from label files.
        build_index(self.out)
        self.assertEqual(self._rows()[("material_family", "cu_based")][0], "present")
        fast = search_guidance_label_index(self.out, ["copper"], top=5, label_filters=[("material_family", "cu_based")])
        self.assertEqual(fast["report"]["counts"]["present_confirmed"], 1)

    def test_absent_label_is_excluded_in_materialized_path(self) -> None:
        client = LabelProposalClient(statuses={"material_family=cu_based": "absent"})
        label_build(self.out, "paper-x", client, need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        self.assertEqual(self._rows()[("material_family", "cu_based")][0], "absent")
        payload = search_guidance_label_index(self.out, ["copper"], top=5, label_filters=[("material_family", "cu_based")])
        self.assertEqual(payload["report"]["counts"]["absent_excluded"], 1)
        self.assertEqual(payload["report"]["counts"]["present_confirmed"], 0)
        self.assertEqual(payload["results"], [])

    def test_stale_label_record_becomes_uncertain_at_index_time(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        path = self.out / "labels" / "paper-x.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["source_hashes"]["main_sha256"] = "0" * 64
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        self.assertTrue(refresh_label_index_for_doc(self.out, "paper-x"))
        self.assertEqual(self._rows()[("material_family", "cu_based")][0], "uncertain")
        payload = search_guidance_label_index(self.out, ["copper"], top=5, label_filters=[("material_family", "cu_based")])
        self.assertEqual(payload["results"][0]["label_state"], "uncertain")
        self.assertTrue(payload["report"]["fallback"])

    def test_initial_search_uses_materialized_index_when_requested(self) -> None:
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        with mock.patch("nav.index.load_doc", side_effect=AssertionError("query must not load full docs")):
            payload = initial_search(
                self.out, "copper", client=None, top=5, need=NEED, use_label_index=True,
                label_filters=[("material_family", "cu_based")],
            )
        self.assertEqual(payload["label_report"]["label_index"], "materialized_fixed_defaults")
        self.assertEqual(payload["results"][0]["label_state"], "present")
        self.assertEqual(payload["label_report"]["counts"]["present_confirmed"], 1)

    def test_no_label_index_falls_back_to_old_path(self) -> None:
        # Simulate an index built before any label records exist.
        label_build(self.out, "paper-x", LabelProposalClient(), need=NEED, model_name="deepseek-flash", tree_dir=self.tree_dir)
        # Drop the table to represent an old index; legacy path should still work.
        conn = sqlite3.connect(str(self.out / "index.sqlite"))
        try:
            conn.execute("DROP TABLE doc_labels")
            conn.commit()
        finally:
            conn.close()
        self.assertFalse(has_doc_label_index(self.out))
        payload = initial_search(
            self.out, "copper", client=None, top=5, need=NEED, use_label_index=True,
            label_filters=[("material_family", "cu_based")],
        )
        self.assertNotIn("label_index", payload["label_report"])
        self.assertEqual(payload["results"][0]["label_state"], "present")


if __name__ == "__main__":
    unittest.main()
