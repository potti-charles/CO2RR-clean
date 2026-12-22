from __future__ import annotations

import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.cli import main as cli_main
from nav.index import build_index, search_guidance
from nav.query import expand_query, follow_up, initial_search, load_doc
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
The Cu-Ag tandem catalyst enhances C2+ production by CO spillover and stabilizes the interface. The authors expect this tandem design to guide the preparation of other catalysts.

## References
This reference text must not enter the main text passed to the LLM.
"""


def _review_evidence(prompt: str, preferred: tuple[str, ...]) -> list[dict[str, str]]:
    """Return a verbatim quote + block_id from a reviewer prompt for fake clients."""

    headers = list(re.finditer(r"^=== \[([^\]]+?) \| [^\]]*\] ===\r?\n", prompt, flags=re.MULTILINE))
    if not headers:
        return []
    for quote in preferred:
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(prompt)
            if quote in prompt[header.end() : end]:
                return [{"block_id": header.group(1), "quote": quote}]
    header = headers[0]
    start = header.end()
    end = headers[1].start() if len(headers) > 1 else prompt.find("\n\n复核规则", start)
    if end < 0:
        end = len(prompt)
    lines = [line.strip() for line in prompt[start:end].splitlines() if line.strip()]
    return [{"block_id": header.group(1), "quote": (lines[0] if lines else "")[:160]}]


class FakeClient:
    """Deterministic stand-in for DeepSeekClient used only by offline tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        self.calls.append(prompt)
        if "【待复核的指导性摘要候选" in prompt:
            fields = [
                (
                    "problem",
                    ("Copper catalysts convert CO2 into multicarbon products.",),
                ),
                (
                    "approach",
                    ("This work designs a Cu-Ag tandem catalyst to improve C2+ selectivity.",),
                ),
                (
                    "key_results",
                    ("The catalyst retained 80% FE for 100 h at 200 mA cm-2.",),
                ),
                (
                    "discussion",
                    ("The Cu-Ag tandem catalyst enhances C2+ production by CO spillover and stabilizes the interface.",),
                ),
                (
                    "outlook",
                    ("The authors expect this tandem design to guide the preparation of other catalysts.",),
                ),
                ("boundary", ()),
                ("keywords", ()),
            ]
            return json.dumps(
                {
                    "verdict": "accept",
                    "feedback": "逐字段对照原文，七个字段均有依据或合理说明。",
                    "field_reviews": [
                        {
                            "field": field,
                            "verdict": "accept",
                            "feedback": "已核对原文，候选与原文一致。",
                            "evidence": [] if not quotes else _review_evidence(prompt, quotes),
                        }
                        for field, quotes in fields
                    ],
                },
                ensure_ascii=False,
            )
        if "【待复核的节点浓缩候选" in prompt:
            preferred: tuple[str, ...] = ()
            if "Stability" in prompt:
                preferred = ("The catalyst retained 80% FE for 100 h at 200 mA cm-2.",)
            elif "Catalyst design" in prompt:
                preferred = ("We prepared a Cu-Ag tandem catalyst by co-precipitation.",)
            return json.dumps(
                {
                    "verdict": "accept",
                    "feedback": "gist 与 keywords 均能由本节点原文支持。",
                    "field_reviews": [
                        {
                            "field": "gist",
                            "verdict": "accept",
                            "feedback": "gist 的关键断言有逐字原文支持。",
                            "evidence": _review_evidence(prompt, preferred),
                        },
                        {
                            "field": "keywords",
                            "verdict": "accept",
                            "feedback": "关键词均来自本节点内容或同义术语，没有编造。",
                            "evidence": [],
                        },
                    ],
                },
                ensure_ascii=False,
            )
        if "独立复核员" in prompt:
            if "【前一位 AI 的选择】" in prompt:
                return json.dumps(
                    {"verdict": "accept", "feedback": "所选稳定性小节直接包含性能与稳定性证据，没有明显漏选。"},
                    ensure_ascii=False,
                )
            return json.dumps(
                {"verdict": "accept", "feedback": "回答中的数值、条件和解释均有对应原文证据支持。"},
                ensure_ascii=False,
            )
        if "【主文片段】" in prompt:
            return json.dumps(
                {
                    "problem": "铜基催化剂、C2+ 产物、选择性与稳定性瓶颈。",
                    "approach": "Cu-Ag tandem 催化剂，通过 CO spillover 促进偶联。",
                    "key_results": "本片段给出部分性能与条件。",
                    "discussion": "作者把高选择性和稳定性归因于 CO spillover 和 Cu+ 界面。",
                    "outlook": "作者预期该 tandem 设计可指导其他催化剂的制备。",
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
                    "outlook": "作者预期该 tandem 设计可指导其他催化剂的制备。",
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
                    "outlook": "作者预期该 tandem 设计可指导其他催化剂的制备。",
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
        if "【候选子节点（按原文顺序）】" in prompt:
            candidates = re.findall(
                r"^\[(s\d+)\] ([^|\n]+) \| 直接块数=\d+", prompt, flags=re.MULTILINE
            )
            selected: list[str] = []
            for node_id, heading in candidates:
                if "Stability" in heading:
                    selected = [node_id]
                    break
            if not selected:
                for node_id, heading in candidates:
                    if "Results and discussion" in heading:
                        selected = [node_id]
                        break
            if not selected and candidates:
                selected = [candidates[0][0]]
            return json.dumps(
                {"node_ids": selected[:1], "reason": "逐层选择：稳定性/结果分支配独立复核。"},
                ensure_ascii=False,
            )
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


class UncertainRouteClient(FakeClient):
    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "独立复核员" in prompt and "【前一位 AI 的选择】" in prompt:
            self.calls.append(prompt)
            return json.dumps(
                {"verdict": "uncertain", "feedback": "仅凭摘要无法确认该节点一定直接包含答案。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class UncertainAnswerClient(FakeClient):
    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "独立复核员" in prompt and "【前一位 AI 的回答（JSON）】" in prompt:
            self.calls.append(prompt)
            return json.dumps(
                {"verdict": "uncertain", "feedback": "无法确认回答中的归因是否被证据充分支持。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class RevisingRouteClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.route_reviews = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "独立复核员" in prompt and "【前一位 AI 的选择】" in prompt:
            self.calls.append(prompt)
            self.route_reviews += 1
            if self.route_reviews == 1:
                return json.dumps(
                    {
                        "verdict": "revise",
                        "feedback": "第一轮选的主要是背景；应补入含 Stability 的候选节点，那里直接有稳定性数据。",
                        "missing_node_ids": ["s6"],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {"verdict": "accept", "feedback": "修订后选入稳定性节点，直接对应追问。"},
                ensure_ascii=False,
            )
        if "【候选子节点（按原文顺序）】" in prompt and "independent_review" not in prompt:
            self.calls.append(prompt)
            candidates = re.findall(
                r"^\[(s\d+)\] ([^|\n]+) \| 直接块数=\d+", prompt, flags=re.MULTILINE
            )
            selected = [candidates[0][0]] if candidates else []
            for node_id, heading in candidates:
                if "Stability" in heading:
                    selected = [node_id]
                    break
            return json.dumps(
                {"node_ids": selected, "reason": "先选一个分支。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class RevisingAnswerClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.answer_reviews = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "独立复核员" in prompt and "【前一位 AI 的回答（JSON）】" in prompt:
            self.calls.append(prompt)
            self.answer_reviews += 1
            if self.answer_reviews == 1:
                return json.dumps(
                    {"verdict": "revise", "feedback": "请明确把 Cu+ 界面稳定性的解释写成作者归因，不要写成已证实事实。"},
                    ensure_ascii=False,
                )
            return json.dumps(
                {"verdict": "accept", "feedback": "已区分作者解释与观察事实，引用与证据一致。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class BacktrackingClient(FakeClient):
    """Picks the wrong child first; only the second branch has the answer."""

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "独立复核员" in prompt:
            return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
        if "【候选子节点（按原文顺序）】" in prompt:
            self.calls.append(prompt)
            candidates = re.findall(
                r"^\[(s\d+)\] ([^|\n]+) \| 直接块数=\d+", prompt, flags=re.MULTILINE
            )
            selected = [candidates[0][0]] if candidates else []
            for node_id, heading in candidates:
                if "design" in heading.casefold():
                    selected = [node_id]
                    break
                if "Results and discussion" in heading:
                    selected = [node_id]
            return json.dumps(
                {"node_ids": selected, "reason": "先试具体分支；若证据不足再由栈回溯。"},
                ensure_ascii=False,
            )
        if "【原文证据块" in prompt:
            if "retained 80% FE" not in prompt:
                self.calls.append(prompt)
                return json.dumps(
                    {"answer": "现有证据没有稳定性数据，不足以回答。", "citations": [], "missing": True},
                    ensure_ascii=False,
                )
            return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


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
        self.assertEqual(results["block_ids"], [])
        self.assertTrue(design["block_ids"])
        ids = [block["block_id"] for block in blocks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(re.fullmatch(r"s\d+:b\d+", block_id) for block_id in ids))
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
        self.tree_dir = self.root / "trees"
        main_only_path = self.root / "main-only-for-tree.md"
        main_only_path.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
        write_tree_artifact(self.tree_dir, "paper-x", main_only_path)
        write_tree_artifact(self.tree_dir, "paper-long", main_only_path)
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

    def _node(self, node_id: str) -> dict:
        doc = load_doc(self.out, "paper-x")
        return next(node for node in doc["tree"]["nodes"] if node["node_id"] == node_id)

    def test_build_writes_docs_and_briefs_without_si(self) -> None:
        self.assertEqual(self.summary["built"], ["paper-x"])
        self.assertEqual(self.summary["failed"], [])
        overlay = json.loads((self.out / "docs" / "paper-x.json").read_text(encoding="utf-8"))
        self.assertNotIn("tree", overlay)
        self.assertNotIn("blocks", overlay)
        self.assertIn("node_annotations", overlay)
        self.assertEqual(overlay["meta"]["tree_source_sha256"], json.loads((self.tree_dir / "paper-x.json").read_text(encoding="utf-8"))["meta"]["source_sha256"])
        doc = load_doc(self.out, "paper-x")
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

    def test_build_requires_persisted_tree_artifact(self) -> None:
        missing_out = self.root / "out-missing-tree"
        client = FakeClient()
        summary = build_documents(
            [("missing-doc", self.md_path)],
            missing_out,
            client,
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )
        self.assertEqual(summary["built"], [])
        self.assertEqual(len(summary["failed"]), 1)
        self.assertIn("缺少切块层的共享章节树产物", summary["failed"][0]["error"])
        self.assertEqual(client.calls, [])
        self.assertFalse((missing_out / "docs" / "missing-doc.json").exists())

    def test_follow_up_reads_persisted_tree_not_input_markdown(self) -> None:
        self.md_path.unlink()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=self.fake)
        self.assertFalse(result["missing"])
        self.assertTrue(result["citations"])
        self.assertEqual(result["route_review"]["verdict"], "accept")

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
        self.assertTrue(result["route_review"]["verdict"] == "accept")
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(result["answer_review"]["verdict"], "accept")
        trace = result["tree_search"]["trace"]
        self.assertEqual(result["tree_search"]["algorithm"], "topdown_branch_backtracking_v1")
        self.assertEqual(result["tree_search"]["stop_reason"], "answered")
        branch_events = [event for event in trace if event["type"] == "branch_selection"]
        evidence_events = [event for event in trace if event["type"] == "evidence_check"]
        self.assertEqual(len(branch_events), 2)
        self.assertIsNone(branch_events[0]["parent_id"])
        stability_id = result["selected_nodes"][0]["node_id"]
        self.assertEqual(branch_events[1]["parent_id"], self._node(stability_id)["parent_id"])
        self.assertEqual(evidence_events[0]["node_id"], stability_id)
        self.assertTrue(evidence_events[0]["answer_accepted"])
        self.assertFalse(evidence_events[0]["missing"])

    def test_tree_search_backtracks_after_accepted_missing_evidence(self) -> None:
        client = BacktrackingClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client)
        doc = load_doc(self.out, "paper-x")
        design = next(n for n in doc["tree"]["nodes"] if n["heading"] == "2.1 Catalyst design")
        stability = next(n for n in doc["tree"]["nodes"] if n["heading"] == "2.2 Stability")
        checks = [e for e in result["tree_search"]["trace"] if e["type"] == "evidence_check"]
        self.assertEqual([e["node_id"] for e in checks], [design["node_id"], stability["node_id"]])
        self.assertTrue(checks[0]["answer_accepted"])
        self.assertTrue(checks[0]["missing"])
        self.assertTrue(checks[1]["answer_accepted"])
        self.assertFalse(checks[1]["missing"])
        self.assertTrue(result["answer_accepted"])
        self.assertFalse(result["missing"])
        self.assertEqual(result["tree_search"]["stop_reason"], "answered")
        self.assertIn("Stability", " ".join(result["selected_nodes"][-1]["path"]))

    def test_tree_search_stops_when_node_budget_is_exhausted(self) -> None:
        client = BacktrackingClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client, max_nodes=1)
        self.assertTrue(result["missing"])
        self.assertFalse(result["answer_accepted"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["tree_search"]["stop_reason"], "node_budget_exhausted")
        checks = [e for e in result["tree_search"]["trace"] if e["type"] == "evidence_check"]
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[0]["missing"])
        self.assertIn("no_accepted_answer", result["warnings"])

    def test_unaccepted_route_is_not_turned_into_an_answer(self) -> None:
        client = UncertainRouteClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client)
        self.assertTrue(result["missing"])
        self.assertEqual(result["citations"], [])
        self.assertIn("no_route", result["warnings"])
        self.assertIn("route_not_accepted", result["warnings"])
        self.assertEqual(result["route_rounds"], 2)
        self.assertEqual(result["route_review"]["verdict"], "uncertain")
        self.assertEqual(
            sum("独立复核员" in p and "【前一位 AI 的选择】" in p for p in client.calls),
            2,
        )

    def test_unaccepted_answer_is_not_returned_as_fact(self) -> None:
        client = UncertainAnswerClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client)
        self.assertTrue(result["missing"])
        self.assertFalse(result["answer_accepted"])
        self.assertEqual(result["citations"], [])
        self.assertIn("answer_not_accepted:uncertain", result["warnings"])
        self.assertIsNotNone(result["rejected_answer"])
        self.assertNotIn("100 h", result["answer"])

    def test_route_revision_uses_independent_feedback_and_can_accept_later(self) -> None:
        client = RevisingRouteClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client)
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(result["route_rounds"], 3)
        self.assertEqual(result["route_review"]["verdict"], "accept")
        self.assertIn("Stability", " ".join(result["selected_nodes"][0]["path"]))
        self.assertTrue(
            any("independent_review" in p and "【候选子节点（按原文顺序）】" in p for p in client.calls)
        )
        self.assertEqual(client.route_reviews, 3)

    def test_answer_revision_rechecks_then_accepts(self) -> None:
        client = RevisingAnswerClient()
        result = follow_up(self.out, "paper-x", "这个催化剂为什么稳定？", client=client)
        self.assertTrue(result["answer_accepted"])
        self.assertEqual(result["answer_review"]["verdict"], "accept")
        self.assertEqual(client.answer_reviews, 2)
        self.assertEqual(result["warnings"], [])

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
            tree_dir=self.tree_dir,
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
