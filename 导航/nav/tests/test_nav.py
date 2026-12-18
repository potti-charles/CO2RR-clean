from __future__ import annotations

import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from nav.build import build_documents
from nav.cli import main as cli_main
from nav.index import build_index, search_guidance
from nav.query import expand_query, follow_up, initial_search
from nav.textseg import discover_inputs, extract_main_text
from nav.tree import build_tree

SAMPLE_MD = """# Copper catalyst for CO2 to C2+ products

## Abstract
Copper catalysts convert CO2 into multicarbon products. This work designs a Cu-Ag tandem catalyst to improve C2+ selectivity.

## 1. Introduction
The conversion of CO2 to C2+ products on copper-based catalysts requires C-C coupling. The main bottleneck is selectivity and stability. This introduction is long enough to exceed the tiny threshold used by the test pipeline and mentions Cu-based catalysts, tandem catalysis, carbon dioxide reduction and multi-carbon products.

## 2. Results and discussion
### 2.1 Catalyst design
We prepared a Cu-Ag tandem catalyst by co-precipitation. The strategy couples CO generation on Ag with C-C coupling on Cu. In the main text we attribute the improved selectivity to *CO spillover.

### 2.2 Stability
The catalyst retained 80% FE for 100 h at 200 mA cm-2. The authors attribute the stability to a stable Cu+ interface.

<a id="fig-1"></a>
**Figure 1 | Performance**
**Caption:** C2+ Faradaic efficiency and stability.

## 3. Conclusion
The Cu-Ag tandem catalyst enhances C2+ production by CO spillover and stabilizes the interface.

## References
This reference text must not enter the main text passed to the LLM.
"""


class FakeClient:
    """Deterministic stand-in for DeepSeekClient used only by offline tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.calls.append(prompt)
        if "【主文片段】" in prompt:
            return json.dumps(
                {
                    "problem": "铜基催化剂、C2+ 产物、选择性与稳定性瓶颈。",
                    "approach": "Cu-Ag tandem 催化剂，通过 CO spillover 促进偶联。",
                    "key_results": "本片段给出部分性能与条件。",
                    "discussion": "作者把高选择性和稳定性归因于 CO spillover 和 Cu+ 界面。",
                    "boundary": "",
                    "keywords": ["Cu-Ag", "tandem", "C2+"],
                },
                ensure_ascii=False,
            )
        if "分段阅读笔记（JSON 数组）" in prompt:
            return json.dumps(
                {
                    "problem": "铜基催化剂将 CO2 还原为 C2+ 多碳产物，瓶颈是选择性和稳定性。",
                    "approach": "Cu-Ag tandem 催化：Ag 上生成 CO，Cu 上发生 C-C 偶联；核心是 CO spillover。",
                    "key_results": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                    "discussion": "作者将性能归因于 CO spillover 与稳定的 Cu+ 界面。",
                    "boundary": "主文未明确说明长期工业适用性。",
                    "keywords": ["铜基", "copper-based", "Cu-based", "C2+", "multi-carbon", "tandem", "CO spillover"],
                },
                ensure_ascii=False,
            )
        if "【正文主文开始】" in prompt:
            return json.dumps(
                {
                    "problem": "铜基催化剂将 CO2 还原为 C2+ 多碳产物，瓶颈是选择性和稳定性。",
                    "approach": "Cu-Ag tandem 催化：Ag 上生成 CO，Cu 上发生 C-C 偶联；核心是 CO spillover。",
                    "key_results": "催化剂在 200 mA cm-2 下保持 80% FE 达 100 h。",
                    "discussion": "作者将性能归因于 CO spillover 与稳定的 Cu+ 界面。",
                    "boundary": "主文未明确说明长期工业适用性。",
                    "keywords": ["铜基", "copper-based", "Cu-based", "C2+", "multi-carbon", "tandem", "CO spillover"],
                },
                ensure_ascii=False,
            )
        if "【本节点正文】" in prompt:
            if "Stability" in prompt:
                gist = "2.2 稳定性：催化剂 200 mA cm-2 下 80% FE 保持 100 h，作者归因于 Cu+ 界面。"
                kws = ["稳定性", "stability", "Cu+ 界面", "100 h"]
            else:
                gist = "铜基 Cu-Ag tandem 催化剂设计、CO spillover 与 C2+ 选择性结果。"
                kws = ["铜基", "Cu-Ag", "tandem", "C2+", "CO spillover"]
            return json.dumps({"gist": gist, "keywords": kws}, ensure_ascii=False)
        if "【用户问题】" in prompt:
            return json.dumps(
                {"keywords": ["copper-based", "Cu-based", "C2+", "multi-carbon", "铜基", "多碳", "tandem"]},
                ensure_ascii=False,
            )
        if "【候选章节节点】" in prompt:
            selected = []
            for match in re.finditer(r"^\[(s\d+)\] [^\n]*$", prompt, flags=re.MULTILINE):
                if "Stability" in match.group(0):
                    selected.append(match.group(1))
            if not selected:
                m = re.search(r"^\[(s\d+)\]", prompt, flags=re.MULTILINE)
                if m:
                    selected.append(m.group(1))
            return json.dumps({"node_ids": selected[:1], "reason": "稳定性数据在 2.2 节"}, ensure_ascii=False)
        if "【原文证据块" in prompt:
            blocks = []
            starts = list(re.finditer(r"=== \[([^\]]+)\] [^\n]*\n", prompt))
            for i, match in enumerate(starts):
                end = starts[i + 1].start() if i + 1 < len(starts) else prompt.find("\n要求：", match.end())
                blocks.append((match.group(1), prompt[match.end() : end]))
            target = next(((bid, text) for bid, text in blocks if "retained 80% FE" in text), None)
            if target is None:
                target = blocks[0] if blocks else ("", "")
            quote = "The catalyst retained 80% FE for 100 h at 200 mA cm-2."
            if quote not in target[1]:
                quote = target[1].strip().splitlines()[0][:120]
            return json.dumps(
                {
                    "answer": "该铜基 tandem 催化剂在 200 mA cm-2 下保持 80% FE 达 100 h，作者将其归因于稳定的 Cu+ 界面。",
                    "citations": [{"block_id": target[0], "quote": quote}],
                    "missing": False,
                },
                ensure_ascii=False,
            )
        raise AssertionError("unexpected prompt: " + prompt[:200])


class TreeAndInputTests(unittest.TestCase):
    def test_extract_main_text_stops_before_si(self) -> None:
        md = (
            "# T\n\n## Results\n\n" + "body text " * 30 + "\n\n"
            "## Supporting Information\n\nThis SI text must not appear.\n"
            "## 图片独立复核（AI，只依据原图）\n\nreview text\n"
        )
        result = extract_main_text(md)
        self.assertNotIn("SI text", result.text)
        self.assertNotIn("review text", result.text)
        self.assertIn("results", result.text.lower())
        self.assertEqual(result.stopped_at_heading, "Supporting Information")

    def test_chapter_tree_links_and_global_block_ids(self) -> None:
        title, nodes, blocks = build_tree(SAMPLE_MD.encode("utf-8").decode("utf-8"), fallback_title="fallback")
        self.assertEqual(title, "Copper catalyst for CO2 to C2+ products")
        by = {node["node_id"]: node for node in nodes}
        results = next(node for node in nodes if "Results and discussion" in node["heading"])
        design = next(node for node in nodes if node["heading"] == "2.1 Catalyst design")
        stability = next(node for node in nodes if node["heading"] == "2.2 Stability")
        self.assertEqual(design["parent_id"], results["node_id"])
        self.assertEqual(stability["parent_id"], results["node_id"])
        self.assertIn(design["node_id"], by[results["node_id"]]["children"])
        ids = [block["block_id"] for block in blocks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all("::b" in block_id for block_id in ids))
        self.assertTrue(any(block["kind"] == "figure" for block in blocks))

    def test_discover_inputs_prefers_main_unit_and_manifest_doc_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = Path(raw) / "run"
            units = run / "units"
            units.mkdir(parents=True)
            md = units / "main.md"
            md.write_text(SAMPLE_MD, encoding="utf-8")
            (run / "run_manifest.json").write_text(
                json.dumps({"doc_id": "paper-x", "status": "complete", "outputs": {"raw_markdown": str(run / "document.raw.md")}}),
                encoding="utf-8",
            )
            plans = discover_inputs(run)
            self.assertEqual(plans[0][0], "paper-x")
            self.assertEqual(plans[0][1], md.resolve())
            plans2 = discover_inputs(md)
            self.assertEqual(plans2[0][0], "paper-x")


class BuildSearchFollowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.md_path = self.root / "sample.md"
        self.md_path.write_text(SAMPLE_MD, encoding="utf-8")
        self.out = self.root / "out"
        self.fake = FakeClient()
        self.summary = build_documents(
            [("paper-x", self.md_path)],
            self.out,
            self.fake,
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_build_writes_docs_and_briefs_without_si(self) -> None:
        self.assertEqual(self.summary["built"], ["paper-x"])
        self.assertEqual(self.summary["failed"], [])
        doc = json.loads((self.out / "docs" / "paper-x.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["guidance"]["problem"], "铜基催化剂将 CO2 还原为 C2+ 多碳产物，瓶颈是选择性和稳定性。")
        self.assertIn("tandem", doc["guidance"]["approach"])
        self.assertTrue((self.out / "index.sqlite").is_file())
        self.assertEqual(doc["meta"]["model"], "deepseek-flash")
        self.assertTrue(doc["meta"]["stopped_at_heading"] == "References")
        self.assertNotIn("must not enter", json.dumps(doc, ensure_ascii=False))
        self.assertTrue(all(not "must not enter" in b["text"] for b in doc["blocks"]))
        content_nodes = [n for n in doc["tree"]["nodes"] if n["block_ids"]]
        self.assertTrue(content_nodes)
        self.assertTrue(all(n["gist"] for n in content_nodes))
        self.assertTrue(any("Stability" in " ".join(n["path"]) for n in content_nodes))

    def test_initial_search_uses_expanded_keywords_and_guidance_only(self) -> None:
        payload = initial_search(self.out, "怎么用铜基催化剂产生多碳产物", client=self.fake, top=5)
        self.assertIn("copper-based", payload["search_keywords"])
        self.assertEqual(len(payload["results"]), 1)
        hit = payload["results"][0]
        self.assertEqual(hit["doc_id"], "paper-x")
        self.assertIn("approach", hit["guidance"])
        self.assertEqual(hit["score"] > 0, True)

    def test_labels_are_hard_filters_when_sidecar_provided(self) -> None:
        self.assertEqual(search_guidance(self.out, ["copper"], top=5)[0]["doc_id"], "paper-x")
        labels_dir = self.out / "labels"
        labels_dir.mkdir()
        (labels_dir / "paper-x.json").write_text(
            json.dumps({"target_product": ["C2+"], "catalyst": "Cu-based"}), encoding="utf-8"
        )
        build_index(self.out)
        ok = search_guidance(self.out, ["copper"], top=5, label_filters=[("target_product", "c2+")])
        self.assertEqual(len(ok), 1)
        self.assertEqual(ok[0]["labels"]["catalyst"], "Cu-based")
        bad = search_guidance(self.out, ["copper"], top=5, label_filters=[("target_product", "CH4")])
        self.assertEqual(bad, [])

    def test_follow_up_routes_tree_and_validates_citation(self) -> None:
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=self.fake)
        self.assertFalse(result["missing"])
        self.assertIn("100 h", result["answer"])
        self.assertEqual(len(result["selected_nodes"]), 1)
        self.assertIn("Stability", " ".join(result["selected_nodes"][0]["path"]))
        self.assertTrue(result["citations"])
        self.assertTrue(result["citations"][0]["quote_ok"])
        self.assertFalse(result["warnings"])
        self.assertTrue(result["evidence_blocks"])

    def test_long_document_fallback_uses_part_notes_then_merge(self) -> None:
        out2 = self.root / "out-long"
        fake2 = FakeClient()
        summary = build_documents(
            [("paper-long", self.md_path)],
            out2,
            fake2,
            model_name="deepseek-flash",
            max_tokens=1024,
            max_summary_chars=500,
            progress=None,
        )
        self.assertEqual(summary["built"], ["paper-long"])
        self.assertTrue(any("【主文片段】" in p for p in fake2.calls))
        self.assertTrue(any("分段阅读笔记（JSON 数组）" in p for p in fake2.calls))

    def test_cli_search_and_outline_work_without_api(self) -> None:
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["search", "copper-based", "--out", str(self.out), "--no-expand", "--top", "1"])
        self.assertEqual(rc, 0)
        self.assertIn("paper-x", buf.getvalue())
        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["outline", "--doc-id", "paper-x", "--out", str(self.out)])
        self.assertEqual(rc2, 0)
        self.assertIn("Stability", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
