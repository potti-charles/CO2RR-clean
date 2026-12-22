from __future__ import annotations

import json
import io
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
for _p in (str(ROOT), str(PROJECT / "navigation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from co2rr_md import article_type  # noqa: E402
from co2rr_md.config import Settings  # noqa: E402
import batch_ingest  # noqa: E402


def _settings() -> Settings:
    return Settings(api_key="test", base_url="http://example.invalid", model="fake",
                    max_tokens=100, page_dpi=100, timeout=2)


class ArticleTypeTests(unittest.TestCase):
    def test_excerpt_uses_title_and_abstract_not_body(self) -> None:
        md = (
            "# A Review of Things\n\n## Abstract\n\nThis review summarizes recent work.\n\n"
            "## Introduction\n\nSECRET BODY TEXT\n"
        )
        excerpt = article_type.classification_excerpt(md)
        self.assertIn("A Review of Things", excerpt)
        self.assertIn("This review summarizes recent work.", excerpt)
        self.assertNotIn("SECRET BODY TEXT", excerpt)

    def test_classify_article_type_parses_review_and_calls_model_once(self) -> None:
        captured = {}

        def fake_convert(settings, system_prompt, content):
            captured["system_prompt"] = system_prompt
            captured["prompt"] = content[0]["text"]
            captured["max_tokens"] = settings.max_tokens
            return json.dumps({"article_type": "review", "confidence": "high", "reason": "摘要自述为综述"}), "stop", {"total_tokens": 12}

        with mock.patch.object(article_type, "convert_paper", side_effect=fake_convert):
            info = article_type.classify_article_type(
                "# A Review\n\n## Abstract\n\nThis review summarizes...\n\n## Intro\n\nBody", _settings()
            )
        self.assertEqual(info["article_type"], "review")
        self.assertEqual(info["confidence"], "high")
        self.assertIn("This review summarizes", captured["prompt"])
        self.assertNotIn("Body", captured["prompt"].split("【论文标题与摘要】")[1])
        self.assertEqual(captured["max_tokens"], article_type.MAX_TOKENS)
        self.assertEqual(info["prompt_version"], article_type.prompt_version())

    def test_parse_rejects_unknown_type_and_accepts_synonyms(self) -> None:
        with self.assertRaises(ValueError):
            article_type.parse_article_type('{"article_type":"banana"}')
        self.assertEqual(article_type.parse_article_type('{"article_type":"perspective","reason":"x"}')["article_type"], "review")
        self.assertEqual(article_type.parse_article_type('```json\n{"article_type":"article"}\n```')["article_type"], "research")

    def test_manifest_gate_excludes_review_but_allows_legacy_missing(self) -> None:
        self.assertTrue(batch_ingest.article_type_excluded({"article_type": {"article_type": "review"}}))
        self.assertTrue(batch_ingest.article_type_excluded({"article_type": "uncertain"}))
        self.assertFalse(batch_ingest.article_type_excluded({"article_type": {"article_type": "research"}}))
        self.assertFalse(batch_ingest.article_type_excluded({}))

    def test_cached_convert_skips_review_manifest_without_calling_model(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run = root / "doc-review"
            run.mkdir()
            (run / "run_manifest.json").write_text(
                json.dumps({"status": "complete", "article_type": {"article_type": "review"}}), encoding="utf-8"
            )
            item = {"rank": 1, "doc_id": "doc-review", "file": "x.pdf", "path": "x.pdf",
                    "title": "T", "doi": "10.0/x"}
            result = batch_ingest._convert_worker(item, str(root))
            self.assertEqual(result["status"], "excluded")
            self.assertEqual(result["article_type"], "review")

    def test_429_logger_writes_structured_event(self) -> None:
        from co2rr_md import llm

        with tempfile.TemporaryDirectory() as raw:
            log_path = Path(raw) / "429.jsonl"
            exc = SimpleNamespace(headers={"Retry-After": "3", "X-Test": "yes"})
            with mock.patch.dict(os.environ, {"CO2RR_429_JSONL": str(log_path)}):
                llm._write_429_event(exc, attempt=1, wait=2.5, body="too many requests",
                                     model="fake", limit=2048)
            event = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(event["http_status"], 429)
            self.assertEqual(event["attempt"], 2)
            self.assertIn("at_utc", event)
            self.assertIn("epoch", event)
            self.assertEqual(event["body"], "too many requests")
            self.assertEqual(event["headers"]["Retry-After"], "3")

    def test_convert_paper_429_is_logged_without_name_error(self) -> None:
        from co2rr_md import llm

        body = b'{"error":"rate limited, Limit resets at: 2099-01-01 00:00:00 UTC"}'
        error = urllib.error.HTTPError(
            "http://example.invalid", 429, "Too Many Requests", {}, io.BytesIO(body)
        )
        with tempfile.TemporaryDirectory() as raw:
            log_path = Path(raw) / "429.jsonl"
            env = {"CO2RR_429_JSONL": str(log_path), "CO2RR_MAX_429_WAIT": "0.01"}
            with mock.patch.dict(os.environ, env), mock.patch.object(llm, "urlopen", side_effect=error):
                with self.assertRaises(llm.APIError):
                    llm.convert_paper(_settings(), "sys", [{"type": "text", "text": "x"}])
            event = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(event["http_status"], 429)
            self.assertEqual(event["attempt"], 1)
            self.assertEqual(event["model"], "fake")
            self.assertIn("Limit resets", event["body"])


if __name__ == "__main__":
    unittest.main()
