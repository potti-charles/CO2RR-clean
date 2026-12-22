from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb import cli
from kb.tree import validate_tree_artifact, write_tree_artifact

MAIN = "# Test paper\n\n## Results\n\nOnly the main scientific text is here.\n"
REF_MARKER = "TRACE_ONLY_REFERENCE_7 Do not show this to the summarizer."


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


class TraceabilityReferenceTests(unittest.TestCase):
    def test_tree_keeps_references_as_traceability_appendix_not_as_ai_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "main.md"
            source.write_text(MAIN, encoding="utf-8")
            trees = root / "trees"
            artifact, target, written = write_tree_artifact(
                trees, "paper-x", source, traceability=_traceability()
            )
            self.assertTrue(written)
            self.assertEqual(artifact["traceability"], _traceability())
            self.assertNotIn(REF_MARKER, json.dumps(artifact["tree"], ensure_ascii=False))
            self.assertNotIn(REF_MARKER, json.dumps(artifact["blocks"], ensure_ascii=False))
            validate_tree_artifact(artifact)
            self.assertTrue(target.is_file())

            again, _, written_again = write_tree_artifact(
                trees, "paper-x", source, traceability=_traceability()
            )
            self.assertFalse(written_again)
            self.assertEqual(again["traceability"], _traceability())

            changed = _traceability()
            changed["references"]["entry_count"] = 2
            _, _, written_changed = write_tree_artifact(
                trees, "paper-x", source, traceability=changed
            )
            self.assertTrue(written_changed)

    def test_tree_cli_discovers_run_sidecar_and_keeps_it_out_of_nodes_and_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run = root / "run"
            units = run / "units"
            units.mkdir(parents=True)
            (units / "main.md").write_text(MAIN, encoding="utf-8")
            (run / "run_manifest.json").write_text(
                json.dumps({"doc_id": "paper-x", "status": "complete"}, ensure_ascii=False),
                encoding="utf-8",
            )
            (run / "references.json").write_text(
                json.dumps(_traceability()["references"], ensure_ascii=False),
                encoding="utf-8",
            )
            out = root / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli.main(["tree", "--input", str(run), "--out", str(out)])
            self.assertIn("trace-only", buf.getvalue())
            artifact = json.loads((out / "trees" / "paper-x.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["traceability"]["visibility"], "user_trace_only")
            self.assertEqual(
                artifact["traceability"]["references"]["entries"][0]["text"], REF_MARKER
            )
            self.assertNotIn(REF_MARKER, json.dumps(artifact["blocks"], ensure_ascii=False))
            self.assertNotIn(REF_MARKER, json.dumps(artifact["tree"], ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
