from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb import link, pipeline
from kb.config import SCHEMA_VERSION, Settings
from kb.index import build_index
from kb.llm import LLMTruncatedError
from kb.markdown_parser import Block, Section, parse_markdown
from kb.prompts import load_prompt, pipeline_fingerprint, prompt_version
from kb.search import _like_pattern, search_index
from kb.tree import (
    TREE_SCHEMA_VERSION,
    ancestor_node_ids,
    block_map,
    build_tree,
    build_tree_from_parsed,
    descendant_node_ids,
    node_map,
    subtree_block_ids,
    tree_code_version,
    validate_tree,
    validate_tree_artifact,
    write_tree_artifact,
)


def _settings() -> Settings:
    return Settings(api_key="test-key", base_url="http://example.invalid", model="fake-model")


def _profile(streams: list[str] | None = None) -> dict:
    return {
        "paper_type": "research",
        "streams": streams or ["experimental"],
        "confidence": 0.9,
        "features": [],
        "issues": [],
    }


def _chunk(block_ids: list[str], stream: str = "experimental", text: str = "") -> dict:
    return {
        "block_ids": block_ids,
        "stream": stream,
        "aspect": "other",
        "title": "candidate chunk",
        "text": text,
        "about": ["Cu"],
        "mentions": [],
        "facets": {"product": ["C2H4"]},
        "model": None,
        "method": None,
        "evidence_level": "this_work_experimental",
        "uncertain": False,
        "facts": [],
    }


class ParserAssetBlockTests(unittest.TestCase):
    def test_chinese_alt_and_image_data_stay_in_anchor_block(self) -> None:
        markdown = "\n".join(
            [
                "# Test paper",
                "",
                "## Results",
                "",
                '<a id="fig-1"></a>',
                "",
                "**图 1｜测试图**",
                "",
                "**图注：** Fig. 1. caption text.",
                "",
                "**文字替代：** 图内描述，包含 0.72 eV。",
                "",
                "**图内数据：**",
                "",
                "- (a) barrier 0.72 eV",
                "- (b) FE 60 %",
                "",
                "This is ordinary body text after the figure.",
                "",
                '<a id="si-fig-s1"></a>',
                "",
                "**补充图 S1｜补充图**",
                "",
                "**图注：** Supplementary Fig. 1 caption.",
                "",
                "**文字替代：** 补充图描述。",
                "",
            ]
        )
        parsed = parse_markdown(markdown)
        blocks = parsed.sections[0].blocks
        self.assertEqual([block.kind for block in blocks], ["figure", "paragraph", "figure"])
        figure = blocks[0].text
        for expected in ("fig-1", "**图注：**", "**文字替代：**", "**图内数据：**", "barrier 0.72 eV", "FE 60 %"):
            self.assertIn(expected, figure)
        self.assertEqual(blocks[1].text, "This is ordinary body text after the figure.")
        self.assertIn("补充图 S1", blocks[2].text)
        self.assertIn("补充图描述", blocks[2].text)
        self.assertEqual(sum(block.text.count("**文字替代") for block in blocks), 2)
        self.assertEqual(sum(block.text.count("**图内数据") for block in blocks), 1)

    def test_real_markdown_has_no_orphan_alt_or_image_data(self) -> None:
        out = ROOT.parent / "pdf_to_md" / "out"
        if not out.is_dir():
            self.skipTest("真实 pdf_to_md/out 不在当前机器")
        files = sorted(out.rglob("*.md"))
        main_files = [
            path
            for path in files
            if path.parent.name != "reviews"
            and path.name not in {"figure_reviews.md", "document.reviewed.md"}
        ]
        # 2026-12-19: 旧测试 out 已按用户确认清理；当前真实回归集只剩仍在用的
        # pdf_to_md/out/分单元复核测试（3 个主 Markdown，约 102 blocks / 26 anchors）。
        self.assertGreaterEqual(len(main_files), 3)
        anchors = 0
        for path in main_files:
            parsed = parse_markdown(path.read_text(encoding="utf-8-sig"))
            for section in parsed.sections:
                for block in section.blocks:
                    started = block.text.lstrip().startswith("<a ")
                    if started:
                        anchors += 1
                    if block.text.lstrip().startswith(("**文字替代", "**图内数据")):
                        self.fail(f"{path.name}: {block.block_id} still orphaned: {block.text[:80]!r}")
        self.assertGreaterEqual(anchors, 20)

    def test_preamble_before_first_h2_gets_readable_path(self) -> None:
        parsed = parse_markdown("# Title\n\nAbstract and introduction text.\n\n## Results\n\nbody")
        self.assertEqual(parsed.sections[0].heading, "(preamble)")
        self.assertEqual(parsed.sections[0].path, ["(preamble)"])
        self.assertEqual(parsed.sections[1].path, ["Results"])
        self.assertIsNone(parsed.sections[0].parent_id)
        self.assertIsNone(parsed.sections[1].parent_id)
        self.assertEqual(parsed.sections[0].children, [])


class CanonicalTreeTests(unittest.TestCase):
    def test_parser_tree_keeps_empty_parents_and_uses_global_block_ids(self) -> None:
        markdown = (
            "# T\n\n## Results\n\n### Design\n\nDesign text.\n\n"
            "### Stability\n\nStable text.\n\n## Conclusion\n\nDone.\n"
        )
        parsed = parse_markdown(markdown)
        by_section = {section.heading: section for section in parsed.sections}
        results = by_section["Results"]
        design = by_section["Design"]
        stability = by_section["Stability"]
        conclusion = by_section["Conclusion"]
        self.assertEqual(results.blocks, [])
        self.assertEqual(results.children, [design.section_id, stability.section_id])
        self.assertEqual(design.parent_id, results.section_id)
        self.assertEqual(stability.parent_id, results.section_id)
        self.assertIsNone(conclusion.parent_id)
        self.assertEqual(conclusion.children, [])

        title, nodes, blocks = build_tree_from_parsed(parsed)
        self.assertEqual(title, "T")
        by_node = node_map(nodes)
        self.assertEqual(by_node[results.section_id]["block_ids"], [])
        self.assertEqual(by_node[results.section_id]["children"], [design.section_id, stability.section_id])
        self.assertEqual([block["block_id"] for block in blocks], ["s2:b1", "s3:b1", "s4:b1"])
        self.assertEqual(subtree_block_ids(by_node, results.section_id), ["s2:b1", "s3:b1"])
        self.assertEqual(ancestor_node_ids(by_node, design.section_id), [results.section_id])
        self.assertEqual(descendant_node_ids(by_node, results.section_id), [design.section_id, stability.section_id])
        self.assertEqual(set(block_map(blocks)), {"s2:b1", "s3:b1", "s4:b1"})

        title2, nodes2, blocks2 = build_tree(markdown)
        self.assertEqual((title2, nodes2, blocks2), (title, nodes, blocks))

    def test_tree_artifact_is_persisted_hashed_and_reused(self) -> None:
        markdown = (
            "# T\n\n## Results\n\n### Design\n\nDesign text.\n\n"
            "### Stability\n\nStable text.\n\n## Conclusion\n\nDone.\n"
        )
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "main.md"
            source.write_text(markdown, encoding="utf-8")
            trees = root / "trees"
            artifact, target, written = write_tree_artifact(trees, "paper", source)
            self.assertTrue(written)
            self.assertTrue(target.is_file())
            self.assertEqual(artifact["schema_version"], TREE_SCHEMA_VERSION)
            self.assertEqual(artifact["meta"]["doc_id"], "paper")
            self.assertEqual(artifact["meta"]["code_version"], tree_code_version())
            self.assertEqual(artifact["meta"]["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(artifact["meta"]["text_sha256"], hashlib.sha256(markdown.encode("utf-8")).hexdigest())
            self.assertEqual(artifact["tree"]["nodes"][0]["children"], ["s2", "s3"])
            self.assertEqual(artifact["tree"]["nodes"][0]["block_ids"], [])
            self.assertEqual(validate_tree_artifact(artifact), None)

            again, target2, written2 = write_tree_artifact(trees, "paper", source)
            self.assertFalse(written2)
            self.assertEqual(target, target2)
            self.assertEqual(again["meta"]["built_at"], artifact["meta"]["built_at"])

            validate_tree_artifact(artifact)
            bad = json.loads(json.dumps(artifact))
            bad["tree"]["nodes"][0]["children"].append("s999")
            with self.assertRaises(ValueError):
                validate_tree(bad["tree"]["nodes"], bad["blocks"])
            with self.assertRaises(ValueError):
                validate_tree_artifact(bad)

            source.write_text(markdown + "\nExtra paragraph.\n", encoding="utf-8")
            changed, _target3, written3 = write_tree_artifact(trees, "paper", source)
            self.assertTrue(written3)
            self.assertNotEqual(changed["meta"]["source_sha256"], artifact["meta"]["source_sha256"])


class ResolveDocumentsTests(unittest.TestCase):
    def test_directory_scan_is_top_level_only_and_skips_derived(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw) / "flat"
            directory.mkdir()
            for name in ("paperA.md", "paperB.md", "figure_reviews.md", "document.reviewed.md"):
                (directory / name).write_text("# T\n\n## H\n\nbody", encoding="utf-8")
            (directory / "reviews").mkdir()
            (directory / "reviews" / "main_img01.md").write_text("review only", encoding="utf-8")
            (directory / "units").mkdir()
            (directory / "units" / "main.md").write_text("unit only", encoding="utf-8")
            pairs = pipeline.resolve_documents(directory)
            self.assertEqual([doc_id for doc_id, _ in pairs], ["paperA", "paperB"])
            self.assertTrue(all(path.parent == directory for _, path in pairs))

    def test_staged_manifest_uses_canonical_raw_markdown_and_doc_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            staged = Path(raw) / "staged"
            staged.mkdir()
            raw_md = staged / "document.raw.md"
            raw_md.write_text("# T\n\n## H\n\nbody", encoding="utf-8")
            (staged / "document.reviewed.md").write_text("review", encoding="utf-8")
            (staged / "figure_reviews.md").write_text("review", encoding="utf-8")
            (staged / "units").mkdir()
            (staged / "units" / "main.md").write_text("unit", encoding="utf-8")
            manifest = {
                "status": "complete",
                "doc_id": "paper-canonical",
                # Deliberately stale absolute path: resolution must fall back to
                # the same filename next to the manifest.
                "outputs": {"raw_markdown": str(staged / "gone" / "document.raw.md")},
            }
            (staged / "run_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            pairs = pipeline.resolve_documents(staged)
            self.assertEqual(pairs, [("paper-canonical", raw_md.resolve())])
            for derived in (staged / "document.reviewed.md", staged / "figure_reviews.md", staged / "units"):
                with self.assertRaises(ValueError):
                    pipeline.resolve_documents(derived)

    def test_doc_id_override_and_no_recursive_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paper = directory / "paper.md"
            paper.write_text("# T\n\n## H\n\nbody", encoding="utf-8")
            self.assertEqual(
                pipeline.resolve_documents(paper, "my paper id"),
                [("my_paper_id", paper.resolve())],
            )
            only_nested = Path(raw) / "only_nested"
            nested = only_nested / "nested"
            nested.mkdir(parents=True)
            (nested / "x.md").write_text("# T\n\n## H\n\nbody", encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as context:
                pipeline.resolve_documents(only_nested)
            self.assertIn("不再递归扫描", str(context.exception))


class StreamValidationTests(unittest.TestCase):
    def test_new_stream_is_kept_and_reported_instead_of_rejected(self) -> None:
        batch = [Block("b1", "paragraph", "we measured FE 60%")]
        section = Section("s1", "H", 2, ["H"], batch)
        profile = _profile(["computational"])
        data = {
            "chunks": [
                {
                    "block_ids": ["b1"],
                    "stream": "experimental",
                    "aspect": "performance",
                    "title": "new stream",
                    "facts": [],
                }
            ],
            "issues": [],
        }
        chunks, issues = pipeline.validate_section_output(data, batch, profile, section)
        self.assertEqual(chunks[0]["stream"], "experimental")
        scope = pipeline.stream_scope_issue(profile, "experimental", doc_id="d", section_id="s1")
        self.assertIsNotNone(scope)
        self.assertEqual(scope["code"], "UNCOVERED_STRUCTURE")
        self.assertIsNone(pipeline.stream_scope_issue(profile, "computational", doc_id="d", section_id="s1"))
        bad = dict(data)
        bad["chunks"] = [dict(data["chunks"][0], stream="not-a-stream")]
        with self.assertRaises(ValueError):
            pipeline.validate_section_output(bad, batch, profile, section)


class ReviewApplicationTests(unittest.TestCase):
    def test_review_patch_only_changes_allowed_label_fields(self) -> None:
        chunks = [_chunk(["b1"], text="original text")]
        review = pipeline.validate_review_output(
            {
                "issues": [
                    {
                        "code": "UNKNOWN_FACET_VALUE",
                        "chunk_index": 0,
                        "field": "facets.product",
                        "message": "product 不在受控值中",
                        "evidence": "the product is C2H4",
                    }
                ],
                "patches": [
                    {
                        "chunk_index": 0,
                        "fields": {
                            "aspect": "performance",
                            "facets": {"product": ["C2H4"], "metal_center": ["Cu"]},
                            "uncertain": False,
                            "block_ids": ["b999"],
                            "text": "hacked",
                            "facts": [{"quote": "fabricated"}],
                        },
                        "reason": "facet was wrong",
                    }
                ],
            },
            chunk_count=1,
        )
        self.assertEqual(review["issues"][0]["code"], "UNKNOWN_FACET_VALUE")
        problems = pipeline.apply_review_patches(chunks, review, doc_id="d", section_id="s1")
        self.assertEqual(problems, [])
        self.assertEqual(chunks[0]["aspect"], "performance")
        self.assertEqual(chunks[0]["facets"], {"product": ["C2H4"], "metal_center": ["Cu"]})
        self.assertEqual(chunks[0]["block_ids"], ["b1"])
        self.assertEqual(chunks[0]["text"], "original text")
        self.assertEqual(chunks[0]["facts"], [])

    def test_out_of_range_or_illegal_stream_patch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pipeline.validate_review_output(
                {"issues": [], "patches": [{"chunk_index": 5, "fields": {"aspect": "performance"}}]},
                chunk_count=1,
            )
        with self.assertRaises(ValueError):
            pipeline.validate_review_output(
                {"issues": [], "patches": [{"chunk_index": 0, "fields": {"stream": "made-up"}}]},
                chunk_count=1,
            )
        self.assertIn("第二轮", load_prompt("section_review"))


class FakeClient:
    def __init__(self, *, fail_marker: str | None = None, review_patch: bool = False):
        self.prompts: list[str] = []
        self.fail_marker = fail_marker
        self.review_patch = review_patch

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        self.prompts.append(prompt)
        if self.fail_marker and self.fail_marker in prompt:
            raise RuntimeError("simulated failure")
        if "结构分析器" in prompt:
            return json.dumps(
                {
                    "paper_type": "research",
                    "streams": ["experimental"],
                    "confidence": 0.9,
                    "features": [],
                    "issues": [],
                },
                ensure_ascii=False,
            )
        if "第二轮：独立复核候选 chunks" in prompt:
            if self.review_patch:
                return json.dumps(
                    {
                        "issues": [
                            {
                                "code": "UNKNOWN_FACET_VALUE",
                                "chunk_index": 0,
                                "field": "facets.product",
                                "message": "corrected facet",
                                "evidence": "C2H4",
                            }
                        ],
                        "patches": [
                            {
                                "chunk_index": 0,
                                "fields": {
                                    "aspect": "performance",
                                    "facets": {"product": ["C2H4"]},
                                },
                                "reason": "review correction",
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            return json.dumps({"issues": [], "patches": []}, ensure_ascii=False)
        ids = re.findall(r"\[(b\d+)\] type=", prompt)
        if not ids:
            raise AssertionError("extraction prompt had no block ids")
        chunk = _chunk(ids, text="placeholder")
        if "The FE reached 60%" in prompt:
            chunk["text"] = "The FE reached 60%"
            chunk["facts"] = [
                {
                    "kind": "performance",
                    "name": "FE",
                    "value": 60,
                    "unit": "%",
                    "subject": "Cu",
                    "conditions": "",
                    "quote": "The FE reached 60%",
                }
            ]
        # Make the pre-review facet intentionally wrong when a review is used.
        if self.review_patch:
            chunk["facets"] = {"product": ["CO2"]}
            chunk["aspect"] = "other"
        return json.dumps({"chunks": [chunk], "issues": []}, ensure_ascii=False)


class ProcessDocumentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.settings = _settings()
        self.fingerprint = pipeline_fingerprint(
            self.settings.model,
            max_chars_per_call=30000,
            max_tokens=self.settings.max_tokens,
            review_rounds=1,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_process_document_applies_llm_review_and_metadata(self) -> None:
        text = "# Fake paper\n\n## Results\n\nThe FE reached 60% on Cu.\n"
        path = self.dir / "paper.md"
        path.write_text(text, encoding="utf-8")
        client = FakeClient(review_patch=True)
        document = pipeline.process_document(
            "paper",
            path,
            text,
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            client,
            self.settings,
            self.fingerprint,
            30000,
            review_rounds=1,
        )
        chunk = document["chunks"][0]
        self.assertEqual(chunk["aspect"], "performance")
        self.assertEqual(chunk["facets"], {"product": ["C2H4"]})
        self.assertEqual(len(chunk["facts"]), 1)
        self.assertTrue(any(issue["code"] == "UNKNOWN_FACET_VALUE" for issue in document["issues"]))
        self.assertEqual(document["meta"]["text_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertEqual(document["meta"]["generation_settings"]["review_rounds"], 1)
        self.assertEqual(document["meta"]["code_version"], self.fingerprint["code_version"])
        self.assertEqual(sum("第二轮：独立复核候选 chunks" in prompt for prompt in client.prompts), 1)
        self.assertEqual(len(client.prompts), 3)  # profile + extract + review

    def test_document_contains_canonical_tree_and_global_chunk_ids(self) -> None:
        text = (
            "# Fake paper\n\n## Results\n\n### Design\n\nALPHA text.\n\n"
            "### Stability\n\nBETA text.\n\n## Conclusion\n\nGAMMA text.\n"
        )
        path = self.dir / "tree-paper.md"
        path.write_text(text, encoding="utf-8")
        document = pipeline.process_document(
            "tree-paper",
            path,
            text,
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            FakeClient(),
            self.settings,
            self.fingerprint,
            30000,
            review_rounds=0,
        )
        nodes = document["tree"]["nodes"]
        by_node = {node["node_id"]: node for node in nodes}
        self.assertEqual(by_node["s1"]["heading"], "Results")
        self.assertEqual(by_node["s1"]["block_ids"], [])
        self.assertEqual(by_node["s1"]["children"], ["s2", "s3"])
        self.assertEqual(by_node["s2"]["parent_id"], "s1")
        self.assertEqual(by_node["s3"]["parent_id"], "s1")
        self.assertIsNone(by_node["s4"]["parent_id"])
        self.assertEqual([block["block_id"] for block in document["blocks"]], ["s2:b1", "s3:b1", "s4:b1"])
        self.assertEqual(
            [chunk["block_ids"] for chunk in document["chunks"]],
            [["s2:b1"], ["s3:b1"], ["s4:b1"]],
        )
        self.assertEqual(document["chunks"][0]["local_block_ids"], ["b1"])
        self.assertEqual(by_node["s1"]["block_ids"], [])
        self.assertEqual(by_node["s2"]["block_ids"], ["s2:b1"])

    def test_checkpoint_resume_skips_completed_sections(self) -> None:
        text = "# Fake paper\n\n## A\n\nALPHA text.\n\n## B\n\nBETA text.\n"
        path = self.dir / "two.md"
        path.write_text(text, encoding="utf-8")
        checkpoint = self.dir / "partial" / "two.json"
        input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        first = FakeClient(fail_marker="当前小节标题：B")
        with self.assertRaises(RuntimeError):
            pipeline.process_document(
                "two",
                path,
                text,
                input_sha,
                first,
                self.settings,
                self.fingerprint,
                30000,
                review_rounds=1,
                checkpoint_path=checkpoint,
            )
        self.assertTrue(checkpoint.is_file())
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["batches"]), 1)
        second = FakeClient()
        document = pipeline.process_document(
            "two",
            path,
            text,
            input_sha,
            second,
            self.settings,
            self.fingerprint,
            30000,
            review_rounds=1,
            checkpoint_path=checkpoint,
        )
        self.assertFalse(checkpoint.exists())
        self.assertEqual(len(document["chunks"]), 2)
        self.assertFalse(any("结构分析器" in prompt for prompt in second.prompts))
        self.assertFalse(any("当前小节标题：A" in prompt for prompt in second.prompts))
        self.assertTrue(any("当前小节标题：B" in prompt for prompt in second.prompts))
        self.assertEqual(len(second.prompts), 2)  # extract B + review B

    def test_truncation_splits_batch_recursively(self) -> None:
        parsed = parse_markdown("# T\n\n## H\n\nALPHA_BLOCK text.\n\nBETA_BLOCK text.\n")
        section = parsed.sections[0]
        batch = section.blocks
        self.assertEqual([block.block_id for block in batch], ["b1", "b2"])

        class TruncatingClient(FakeClient):
            def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
                if (
                    "ALPHA_BLOCK" in prompt
                    and "BETA_BLOCK" in prompt
                    and "自动对半拆分" not in prompt
                ):
                    self.prompts.append(prompt)
                    raise LLMTruncatedError("finish_reason=length")
                return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)

        client = TruncatingClient()
        chunks, issues = pipeline.extract_section_batch(
            client,
            self.settings,
            "T",
            _profile(),
            section,
            batch,
            batch_note="测试批次",
            stage="test",
            review_rounds=0,
            doc_id="doc",
        )
        self.assertEqual([chunk["block_ids"] for chunk in chunks], [["b1"], ["b2"]])
        self.assertTrue(any(issue["code"] == "BATCH_SPLIT" for issue in issues))
        self.assertEqual(len(client.prompts), 3)  # original + two half batches


class FingerprintIndexSearchTests(unittest.TestCase):
    def test_fingerprint_changes_with_settings_and_includes_review_prompt(self) -> None:
        base = pipeline_fingerprint("m", max_chars_per_call=30000, max_tokens=8192, review_rounds=1)
        same = pipeline_fingerprint("m", max_chars_per_call=30000, max_tokens=8192, review_rounds=1)
        more_review = pipeline_fingerprint("m", max_chars_per_call=30000, max_tokens=8192, review_rounds=2)
        other_chars = pipeline_fingerprint("m", max_chars_per_call=20000, max_tokens=8192, review_rounds=1)
        self.assertEqual(base, same)
        self.assertNotEqual(base["pipeline_version"], more_review["pipeline_version"])
        self.assertNotEqual(base["pipeline_version"], other_chars["pipeline_version"])
        self.assertEqual(base["prompt_version"], more_review["prompt_version"])
        self.assertIn("独立复核", load_prompt("section_review"))
        self.assertTrue(prompt_version("m"))

    @staticmethod
    def _doc(doc_id: str, pipeline_version: str) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "meta": {
                "doc_id": doc_id,
                "title": "Test title",
                "source_path": "x",
                "input_sha256": "a",
                "text_sha256": "b",
                "model": "fake-model",
                "pipeline_version": pipeline_version,
                "prompt_version": "pv",
                "code_version": "cv",
                "generation_settings": {"review_rounds": 1, "max_tokens": 8192},
            },
            "profile": _profile(),
            "sections": [
                {
                    "section_id": "s1",
                    "parent_id": None,
                    "children": [],
                    "heading": "H",
                    "level": 2,
                    "path": ["H"],
                    "text": "efficiency is 100% stable.",
                    "block_ids": ["s1:b1"],
                    "chunk_ids": [f"{doc_id}::ch0001"],
                }
            ],
            "chunks": [
                {
                    **_chunk(["s1:b1"], text="efficiency is 100% stable."),
                    "chunk_id": f"{doc_id}::ch0001",
                    "doc_id": doc_id,
                    "section_id": "s1",
                    "section_path": ["H"],
                    "order_index": 0,
                    "local_block_ids": ["b1"],
                }
            ],
            "tree": {
                "title": "Test title",
                "nodes": [
                    {
                        "node_id": "s1",
                        "parent_id": None,
                        "children": [],
                        "heading": "H",
                        "level": 2,
                        "path": ["H"],
                        "block_ids": ["s1:b1"],
                        "gist": "",
                        "keywords": [],
                        "order_index": 0,
                    }
                ],
            },
            "blocks": [
                {
                    "block_id": "s1:b1",
                    "node_id": "s1",
                    "local_id": "b1",
                    "kind": "paragraph",
                    "text": "efficiency is 100% stable.",
                    "order_index": 0,
                }
            ],
            "issues": [],
        }

    def test_index_refuses_mixed_versions_and_search_escapes_like(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            out = Path(raw)
            (out / "docs").mkdir()
            (out / "docs" / "d1.json").write_text(
                json.dumps(self._doc("d1", "v1"), ensure_ascii=False), encoding="utf-8"
            )
            manifest = build_index(out)
            self.assertEqual(manifest["pipeline_version"], "v1")
            self.assertEqual(manifest["generation_settings"]["review_rounds"], 1)
            hits = search_index(out, "efficiency", top=3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["chunk_id"], "d1::ch0001")
            self.assertEqual(hits[0]["block_ids"], ["s1:b1"])
            conn = sqlite3.connect(out / "index.sqlite")
            try:
                row = conn.execute(
                    "SELECT parent_id, block_ids_json, children_json FROM sections WHERE doc_id='d1'"
                ).fetchone()
            finally:
                conn.close()
            self.assertEqual(row, (None, '["s1:b1"]', "[]"))
            with self.assertRaises(ValueError):
                search_index(out, "efficiency", top=0)
            self.assertEqual(_like_pattern("100%"), "%100\\%%")
            self.assertEqual(_like_pattern("a_b"), "%a\\_b%")
            (out / "docs" / "d2.json").write_text(
                json.dumps(self._doc("d2", "v2"), ensure_ascii=False), encoding="utf-8"
            )
            with self.assertRaises(RuntimeError) as context:
                build_index(out)
            self.assertIn("不同版本", str(context.exception))


class ArchiveTests(unittest.TestCase):
    def test_archive_stale_outputs_moves_only_unplanned_files(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            out = Path(raw)
            for sub in ("docs", "failures"):
                (out / sub).mkdir()
            (out / "docs" / "keep.json").write_text("{}", encoding="utf-8")
            (out / "docs" / "old.json").write_text("{}", encoding="utf-8")
            (out / "failures" / "oldfail.json").write_text("{}", encoding="utf-8")
            archived = pipeline.archive_stale_outputs(out, {"keep"})
            self.assertEqual(len(archived), 2)
            self.assertTrue((out / "docs" / "keep.json").is_file())
            self.assertFalse((out / "docs" / "old.json").exists())
            self.assertFalse((out / "failures" / "oldfail.json").exists())
            for relative in archived:
                self.assertTrue((out / relative).is_file())


class IngestIntegrationTests(unittest.TestCase):
    def test_ingest_writes_manifest_archives_stale_and_reuses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            inputs = tmp / "inputs"
            inputs.mkdir()
            (inputs / "paperX.md").write_text(
                "# Paper X\n\n## Results\n\nThe FE reached 60% on Cu.\n", encoding="utf-8"
            )
            out = tmp / "out"
            (out / "docs").mkdir(parents=True)
            (out / "docs" / "stale.json").write_text("{}", encoding="utf-8")
            settings = _settings()
            with mock.patch.object(pipeline, "DeepSeekClient", lambda settings: FakeClient()):
                first = pipeline.ingest(inputs, out, settings, review_rounds=0)
            self.assertEqual(first["made"], 1)
            self.assertEqual(first["failed"], 0)
            self.assertTrue((out / "docs" / "paperX.json").is_file())
            self.assertFalse((out / "docs" / "stale.json").exists())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["documents"], 1)
            self.assertEqual(manifest["planned_documents"], 1)
            self.assertEqual(manifest["generation_settings"]["review_rounds"], 0)
            self.assertEqual(manifest["issue_counts"].get("DOC_FAILED", 0), 0)
            self.assertEqual(len(manifest["archived"]), 1)
            self.assertTrue((out / manifest["archived"][0]).is_file())
            with mock.patch.object(pipeline, "DeepSeekClient", lambda settings: FakeClient()):
                second = pipeline.ingest(inputs, out, settings, review_rounds=0)
            self.assertEqual(second["skipped"], 1)
            self.assertEqual(second["processed"], 0)
            # Changing a generation setting changes the fingerprint and reruns.
            with mock.patch.object(pipeline, "DeepSeekClient", lambda settings: FakeClient()):
                third = pipeline.ingest(inputs, out, settings, review_rounds=1)
            self.assertEqual(third["processed"], 1)
            self.assertEqual(third["made"], 1)


class LinkToImprovementTests(unittest.TestCase):
    def test_from_pdf_chain_uses_same_doc_id_and_runs_ingest_plus_index(self) -> None:
        from types import SimpleNamespace

        class FakeStaged:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str]] = []

            def run_staged(self, main_pdf, si_files, out, settings, doc_id):
                self.calls.append((str(main_pdf), doc_id))
                out.mkdir(parents=True, exist_ok=True)
                raw = out / "document.raw.md"
                raw.write_text(
                    "# Converted paper\n\n## Results\n\nThe FE reached 60% on Cu.\n",
                    encoding="utf-8",
                )
                manifest = {
                    "status": "complete",
                    "doc_id": doc_id,
                    "main_pdf": str(main_pdf),
                    "outputs": {"raw_markdown": str(raw)},
                }
                (out / "run_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
                )
                return manifest

        class FakeExtract:
            def __init__(self, pdf: Path) -> None:
                self.pdf = pdf

            def scan_papers(self, input_path, si_dir=None):
                return SimpleNamespace(
                    warnings=[], papers=[SimpleNamespace(main=self.pdf, si=[])]
                )

        class FakeConfig:
            def load_settings(self, **kwargs):
                values = dict(kwargs)
                values.setdefault("model", "fake-model")
                return SimpleNamespace(**values)

        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            pdf = tmp / "1-s2.0-TEST-main.pdf"
            pdf.write_bytes(b"%PDF fake")
            out = tmp / "out"
            fake_staged = FakeStaged()
            with mock.patch.object(
                link,
                "_import_improvement_modules",
                return_value=(fake_staged, FakeExtract(pdf), FakeConfig()),
            ), mock.patch.object(link, "load_settings", return_value=_settings()), mock.patch.object(
                pipeline, "DeepSeekClient", lambda settings: FakeClient()
            ):
                result = link.run_from_pdf(pdf, out, review_rounds=0)
            self.assertEqual(fake_staged.calls, [(str(pdf), "1-s2.0-TEST-main")])
            self.assertEqual(len(result["converted"]), 1)
            self.assertEqual(result["converted"][0]["doc_id"], "1-s2.0-TEST-main")
            self.assertEqual(result["ingest"]["made"], 1)
            self.assertIsNotNone(result["index"])
            self.assertEqual(result["index"]["documents"], 1)
            self.assertTrue((out / "docs" / "1-s2.0-TEST-main.json").is_file())
            self.assertTrue((out / "converted" / "1-s2.0-TEST-main" / "run_manifest.json").is_file())
            doc = json.loads(
                (out / "docs" / "1-s2.0-TEST-main.json").read_text(encoding="utf-8")
            )
            self.assertEqual(doc["meta"]["doc_id"], "1-s2.0-TEST-main")

    def test_collect_converted_run_dirs_supports_root_and_subdirs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for name, status in (("good", "complete"), ("failed", "failed")):
                d = root / name
                d.mkdir()
                (d / "run_manifest.json").write_text(
                    json.dumps(
                        {
                            "status": status,
                            "doc_id": name,
                            "outputs": {"raw_markdown": str(d / "document.raw.md")},
                        }
                    ),
                    encoding="utf-8",
                )
            (root / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "doc_id": "rootdoc",
                        "outputs": {"raw_markdown": str(root / "document.raw.md")},
                    }
                ),
                encoding="utf-8",
            )
            found = link.collect_converted_run_dirs(root)
            self.assertEqual(found, [root.resolve(), (root / "good").resolve()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
