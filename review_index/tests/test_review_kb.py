from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
import unittest
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


INDEX_DIR = Path(__file__).resolve().parents[1]
if str(INDEX_DIR) not in sys.path:
    sys.path.insert(0, str(INDEX_DIR))

from review_kb import cli, config, extract, library, markdown, prompts, query, search, store  # noqa: E402
from review_kb.convert import convert_review_pdfs  # noqa: E402


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "review_sample.md"
BLOCK_RE = re.compile(
    r"\[(s\d+:b\d+)\]\s+kind=[^\n]*\n(.*?)(?=\n\n\[|\n\n【|\n\n请输出|\Z)",
    re.DOTALL,
)


def make_library(path: Path) -> None:
    connection = sqlite3.connect(str(path))
    connection.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            title TEXT,
            doi TEXT,
            year INTEGER,
            article_type TEXT,
            streams_json TEXT
        );
        CREATE TABLE source_blocks (
            doc_id TEXT,
            section_path_json TEXT,
            text TEXT
        );
        """
    )
    connection.executemany(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                "P1",
                "Tandem Cu-Co catalysts for CO2 reduction to ethylene",
                "10.1000/p1",
                2023,
                "research",
                '["experimental"]',
            ),
            (
                "P2",
                "Oxide-derived copper catalysts for C-C coupling",
                "10.1000/p2",
                2022,
                "research",
                '["experimental"]',
            ),
            (
                "R1",
                "A review that should not enter the research snapshot",
                "10.1000/r1",
                2024,
                "review",
                '["review"]',
            ),
        ],
    )
    connection.executemany(
        "INSERT INTO source_blocks VALUES (?, ?, ?)",
        [
            (
                "P1",
                '["Abstract"]',
                "Tandem Cu-Co catalysts increase local CO coverage and favor ethylene "
                "formation through C-C coupling.",
            ),
            (
                "P2",
                '["Abstract"]',
                "Oxide-derived copper stabilizes Cu+ species and promotes C-C coupling "
                "to ethylene.",
            ),
        ],
    )
    connection.commit()
    connection.close()


class FakeLLM:
    def __init__(self):
        self.calls: list[str] = []

    def chat_json(self, prompt: str, *, system: str | None = None, max_tokens=None):
        self.calls.append(prompt)
        blocks = BLOCK_RE.findall(prompt)
        if not blocks:
            return {"card": None, "paper_links": []}
        block_id, block_text = blocks[0]
        quote = " ".join(block_text.split())[:160]
        card = {
            "title": "测试知识卡",
            "summary": "这是离线测试生成的中文综述知识。",
            "key_points": [
                {
                    "text": "离线测试要点",
                    "block_id": block_id,
                    "quote": quote,
                }
            ],
            "keywords": ["C-C coupling", "乙烯", "tandem catalyst"],
        }
        if "任务：生成综述总览卡" in prompt:
            return {"card": card}
        doc_ids = [
            match.strip() for match in re.findall(r"^- doc_id: (.+)$", prompt, re.M)
        ]
        links = []
        if "Tandem Cu-Co catalysts" in prompt and "P1" in doc_ids:
            links.append(
                {
                    "doc_id": "P1",
                    "block_id": block_id,
                    "quote": quote,
                    "rationale": "测试：该小节实质讨论了串联 Cu-Co 催化剂。",
                }
            )
        return {"card": card, "paper_links": links}


class ReviewKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.library_db = self.root / "library.sqlite"
        self.index_db = self.root / "index.sqlite"
        make_library(self.library_db)

    def tearDown(self):
        self.tempdir.cleanup()

    def _build(self):
        parsed = markdown.parse_review_file(FIXTURE)
        connection = store.connect(self.index_db)
        store.init_db(connection)
        library.import_research_library(connection, self.library_db)
        fake = FakeLLM()
        cards, links, issues, stats = extract.extract_review(
            connection,
            parsed,
            fake,
            model="fake-model",
            prompt_version="test-version",
            max_chars_per_call=20000,
            max_candidates=5,
            max_cards=5,
            max_links=20,
            min_section_chars=20,
        )
        store.save_review(
            connection,
            parsed,
            cards=cards,
            links=links,
            issues=issues,
            model="fake-model",
            prompt_version="test-version",
        )
        return connection, parsed, fake, cards, links, issues, stats

    def test_markdown_reuses_block_ids(self):
        parsed = markdown.parse_review_file(FIXTURE)
        self.assertEqual(parsed.title, "Copper Catalysts for CO2 Electroreduction: A Review")
        self.assertGreaterEqual(len(parsed.sections), 4)
        self.assertTrue(all(":" in block.block_id for block in parsed.blocks))
        self.assertEqual(len({block.block_id for block in parsed.blocks}), len(parsed.blocks))

    def test_reference_entries_and_citation_numbers(self):
        parsed = markdown.parse_review_file(FIXTURE)
        references = markdown.extract_reference_entries(parsed)
        by_number = {
            entry["ref_number"]: entry["doi"]
            for entry in references
            if entry.get("ref_number")
        }
        self.assertEqual(by_number, {"1": "10.1000/p1", "2": "10.1000/p2"})
        self.assertEqual(
            markdown.extract_citation_numbers("text [1, 2] and [3–5] but not [13C]"),
            [1, 2, 3, 4, 5],
        )

    def test_library_import_excludes_reviews(self):
        parsed = markdown.parse_review_file(FIXTURE)
        connection = store.connect(self.index_db)
        store.init_db(connection)
        count = library.import_research_library(connection, self.library_db)
        self.assertEqual(count, 2)
        rows = connection.execute(
            "SELECT doc_id FROM research_documents ORDER BY doc_id"
        ).fetchall()
        self.assertEqual([row["doc_id"] for row in rows], ["P1", "P2"])
        self.assertIn("Tandem Cu-Co", connection.execute(
            "SELECT abstract FROM research_documents WHERE doc_id = 'P1'"
        ).fetchone()["abstract"])
        connection.close()

    def test_extract_and_save_without_api(self):
        connection, parsed, fake, cards, links, issues, stats = self._build()
        try:
            self.assertTrue(cards)
            self.assertGreater(stats["llm_calls"], 0)
            self.assertEqual(stats["llm_calls"], len(fake.calls))
            self.assertGreaterEqual(len(cards), 2)
            self.assertTrue(any(card["card_type"] == "overview" for card in cards))
            self.assertTrue(links)
            self.assertTrue(all(link["primary_doc_id"] == "P1" for link in links))
            self.assertEqual(
                store.get_review_source_hash(connection, parsed.review_id),
                parsed.source_sha256,
            )
            counts = store.counts(connection)
            self.assertEqual(counts["review_documents"], 1)
            self.assertEqual(counts["research_documents"], 2)
            self.assertEqual(counts["review_cards"], len(cards))
            self.assertEqual(counts["review_paper_links"], len(links))
            self.assertEqual(counts["review_references"], 2)
            fts_count = connection.execute(
                "SELECT COUNT(*) FROM review_cards_fts"
            ).fetchone()[0]
            self.assertEqual(fts_count, len(cards))
            referenced = connection.execute(
                "SELECT ref_number, primary_doc_id FROM review_references "
                "ORDER BY ref_number"
            ).fetchall()
            self.assertEqual(
                [(row["ref_number"], row["primary_doc_id"]) for row in referenced],
                [("1", "P1"), ("2", "P2")],
            )
        finally:
            connection.close()

    def test_quote_validation_drops_invalid_evidence(self):
        issues: list[dict] = []
        card = extract.validate_card(
            {
                "title": "bad",
                "summary": "bad",
                "key_points": [
                    {
                        "text": "bad",
                        "block_id": "s3:b1",
                        "quote": "not present in the block",
                    }
                ],
                "keywords": ["test"],
            },
            block_texts={"s3:b1": "Tandem Cu-Co catalysts improve ethylene selectivity."},
            review_id="r",
            stage="test",
            model="fake",
            prompt_version="test",
            issues=issues,
        )
        self.assertIsNone(card)
        self.assertTrue(any(item["code"] == "KEYPOINT_QUOTE_NOT_FOUND" for item in issues))

        links_issues: list[dict] = []
        links = extract.validate_paper_links(
            [
                {
                    "doc_id": "P1",
                    "block_id": "s3:b1",
                    "quote": "Tandem Cu-Co catalysts improve ethylene selectivity.",
                    "rationale": "valid",
                },
                {
                    "doc_id": "UNKNOWN",
                    "block_id": "s3:b1",
                    "quote": "Tandem Cu-Co catalysts improve ethylene selectivity.",
                    "rationale": "unknown",
                },
                {
                    "doc_id": "P1",
                    "block_id": "s3:b1",
                    "quote": "wrong quote",
                    "rationale": "bad quote",
                },
            ],
            candidate_map={
                "P1": {"title": "Title", "doi": "10.1000/p1"},
            },
            block_texts={"s3:b1": "Tandem Cu-Co catalysts improve ethylene selectivity."},
            review_id="r",
            section_id="s3",
            stage="test",
            model="fake",
            prompt_version="test",
            issues=links_issues,
        )
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["primary_doc_id"], "P1")
        codes = {item["code"] for item in links_issues}
        self.assertIn("LINK_DOC_UNKNOWN", codes)
        self.assertIn("LINK_QUOTE_NOT_FOUND", codes)

    def test_search_and_attach_review_knowledge(self):
        connection, parsed, fake, cards, links, issues, stats = self._build()
        try:
            research = search.search_research(
                connection, "tandem Cu-Co ethylene", limit=5
            )
            self.assertTrue(research)
            self.assertEqual(research[0]["doc_id"], "P1")

            matched_cards = search.search_review_cards(
                connection, "C-C coupling", limit=10
            )
            self.assertTrue(matched_cards)
            self.assertTrue(all("review_title" in card for card in matched_cards))

            knowledge = search.attach_review_knowledge(
                connection,
                doc_ids=["P1"],
                query="tandem Cu-Co ethylene",
                max_cards=3,
                max_links=5,
            )
            self.assertTrue(knowledge["links"])
            self.assertTrue(knowledge["cards"])

            combined = query.combined_search(
                connection, "tandem Cu-Co ethylene", top=5
            )
            self.assertEqual(combined["research_documents"][0]["doc_id"], "P1")
            rendered = query.render_query_result(combined)
            self.assertIn("研究论文候选", rendered)
            self.assertIn("综述知识（二手", rendered)
        finally:
            connection.close()

    def test_resaving_same_review_is_idempotent(self):
        connection, parsed, fake, cards, links, issues, stats = self._build()
        try:
            before = store.counts(connection)
            store.save_review(
                connection,
                parsed,
                cards=cards,
                links=links,
                issues=issues,
                model="fake-model",
                prompt_version="test-version",
            )
            after = store.counts(connection)
            self.assertEqual(before, after)
        finally:
            connection.close()

    def test_prompt_version_changes_when_upstream_parser_changes(self):
        before = prompts.prompt_version("fake-model")
        with tempfile.TemporaryDirectory() as directory:
            fake_parser = Path(directory) / "kb" / "markdown_parser.py"
            fake_parser.parent.mkdir(parents=True)
            fake_parser.write_text("# changed parser\n", encoding="utf-8")
            with mock.patch.object(config, "IMPROVEMENT1_DIR", Path(directory)):
                after = prompts.prompt_version("fake-model")
        self.assertNotEqual(before, after)

    def test_saved_review_is_rebuilt_when_model_or_version_changes(self):
        connection, parsed, fake, cards, links, issues, stats = self._build()
        connection.close()
        args = SimpleNamespace(
            reviews=str(FIXTURE), out=str(self.index_db), limit=None, force=False
        )

        same = cli._pending_reviews(
            args, model_name="fake-model", prompt_version="test-version"
        )
        self.assertEqual(same, [])

        other_version = cli._pending_reviews(
            args, model_name="fake-model", prompt_version="test-version-v2"
        )
        self.assertEqual([item.review_id for item in other_version], [parsed.review_id])

        other_model = cli._pending_reviews(
            args, model_name="another-model", prompt_version="test-version"
        )
        self.assertEqual([item.review_id for item in other_model], [parsed.review_id])

    def test_review_conversion_prompt_keeps_references(self):
        prompt = (
            INDEX_DIR / "prompts" / "review_to_markdown.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("## References", prompt)
        self.assertIn("引用标记必须保留", prompt)
        self.assertIn("DOI", prompt)

    def test_convert_review_pdfs_with_injected_functions(self):
        paper = SimpleNamespace(main=Path("review_one.pdf"), si=[])
        scan_result = SimpleNamespace(papers=[paper], si_dir=None, warnings=[])
        settings = SimpleNamespace(page_dpi=130, model="fake-model")
        result = convert_review_pdfs(
            "ignored",
            self.root / "review_md",
            settings=settings,
            scan_fn=lambda input_path, si_dir=None: scan_result,
            build_fn=lambda paper, page_dpi: [],
            convert_fn=lambda settings, prompt, content: (
                "```markdown\n# Fake Review\n\n## References\n\n[1] DOI: 10.1000/p1\n```",
                None,
                {},
            ),
            verbose=False,
        )
        self.assertEqual(result["success"], 1)
        self.assertEqual(result["failed"], 0)
        output = (self.root / "review_md" / "review_one.md").read_text(encoding="utf-8")
        self.assertTrue(output.startswith("# Fake Review"))
        self.assertIn("## References", output)
        self.assertNotIn("```markdown", output)

    def test_cli_non_api_commands(self):
        connection, parsed, fake, cards, links, issues, stats = self._build()
        connection.close()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(["stats", "--db", str(self.index_db)])
        self.assertEqual(code, 0)
        self.assertIn("review_cards", output.getvalue())

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(
                [
                    "query",
                    "--db",
                    str(self.index_db),
                    "--text",
                    "tandem Cu-Co ethylene",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["research_documents"][0]["doc_id"], "P1")

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(
                [
                    "attach",
                    "--db",
                    str(self.index_db),
                    "--doc-id",
                    "P1",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        knowledge = json.loads(output.getvalue())
        self.assertTrue(knowledge["links"])


if __name__ == "__main__":
    unittest.main()
