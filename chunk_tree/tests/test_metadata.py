from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kb.metadata import (
    canonical_from_source_path,
    doc_id_from_doi,
    parse_pdf_filename,
)
from kb.tree import write_tree_artifact


class FilenameMetadataTests(unittest.TestCase):
    def test_real_filename_title_and_doi(self) -> None:
        parsed = parse_pdf_filename(
            "2D Copper Tetrahydroxyquinone Conductive Metal-Organic Framework for Selective "
            "CO2 Electrocatalysis at Low Overpotentials_10.1002_adma.202004393.pdf"
        )
        self.assertEqual(
            parsed["title"],
            "2D Copper Tetrahydroxyquinone Conductive Metal-Organic Framework for Selective "
            "CO2 Electrocatalysis at Low Overpotentials",
        )
        self.assertEqual(parsed["doi"], "10.1002/adma.202004393")

    def test_title_may_contain_underscores_and_chemical_commas(self) -> None:
        parsed = parse_pdf_filename("[BMIM][BF4]-Functionalized ZIF-8 hybrids_ Microenvironment_10.1016_j.apsusc.2025.165076.pdf")
        self.assertEqual(parsed["title"], "[BMIM][BF4]-Functionalized ZIF-8 hybrids_ Microenvironment")
        self.assertEqual(parsed["doi"], "10.1016/j.apsusc.2025.165076")

    def test_nonconforming_name_raises_not_invents(self) -> None:
        with self.assertRaises(ValueError):
            parse_pdf_filename("some paper without doi.pdf")

    def test_doc_id_is_deterministic_and_safe(self) -> None:
        self.assertEqual(doc_id_from_doi("10.1002/adma.202004393"), "10.1002_adma.202004393")

    def test_canonical_metadata_survives_tree_write_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            (run / "units").mkdir(parents=True)
            main = run / "units" / "main.md"
            main.write_text("# Wrong LLM heading\n\n## Intro\n\nEnough text for a tree block.\n", encoding="utf-8")
            (run / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "doc_id": "10.1002_adma.202004393",
                        "main_pdf": "C:/x/Some title_10.1002_adma.202004393.pdf",
                    }
                ),
                encoding="utf-8",
            )
            meta = canonical_from_source_path(main)
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta["title"], "Some title")
            self.assertEqual(meta["doi"], "10.1002/adma.202004393")

            tree_dir = root / "trees"
            artifact, _target, written = write_tree_artifact(
                tree_dir, "10.1002_adma.202004393", main, canonical=meta
            )
            self.assertTrue(written)
            self.assertEqual(artifact["meta"]["title"], "Some title")
            self.assertEqual(artifact["tree"]["title"], "Some title")
            self.assertEqual(artifact["meta"]["doi"], "10.1002/adma.202004393")
            self.assertEqual(artifact["meta"]["title_source"], "filename")

            again, _target, written_again = write_tree_artifact(
                tree_dir, "10.1002_adma.202004393", main, canonical=meta
            )
            self.assertFalse(written_again)

            changed = dict(meta)
            changed["title"] = "Another canonical title"
            _artifact2, _target, written_changed = write_tree_artifact(
                tree_dir, "10.1002_adma.202004393", main, canonical=changed
            )
            self.assertTrue(written_changed)


if __name__ == "__main__":
    unittest.main()
