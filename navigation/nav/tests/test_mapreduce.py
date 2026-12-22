from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.mapreduce import answer_with_mapreduce
from nav.store import load_doc
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.tests.test_synthesis import candidate_from_prompt
from nav.textseg import extract_main_text


class MapReduceFakeClient(FakeClient):
    def __init__(self, *, selected_ids: list[str] | None = None, empty_cards: bool = False) -> None:
        super().__init__()
        self.selected_ids = selected_ids
        self.empty_cards = empty_cards
        self.map_calls = 0
        self.reduce_calls = 0
        self.final_calls = 0
        self.final_review_calls = 0
        self.final_prompts: list[str] = []

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "【候选论文（共" in prompt and "### doc_id:" in prompt:
            self.map_calls += 1
            ids = re.findall(r"^### doc_id: (\S+)$", prompt, flags=re.M)
            if self.empty_cards:
                return json.dumps({"cards": []}, ensure_ascii=False)
            cards = [
                {
                    "doc_id": doc_id,
                    "theme": "Cu-Ag tandem",
                    "point": "Cu-Ag tandem 催化剂通过 CO spillover 提高 C2+ 选择性。",
                }
                for doc_id in ids
            ]
            return json.dumps({"cards": cards}, ensure_ascii=False)
        if "【事实卡（JSON）】" in prompt:
            self.reduce_calls += 1
            selected = self.selected_ids
            if selected is None:
                match = re.search(r"【事实卡（JSON）】\n(.*?)\n\n要求：", prompt, flags=re.S)
                cards = json.loads(match.group(1)) if match else []
                ids = []
                for card in cards:
                    if card["doc_id"] not in ids:
                        ids.append(card["doc_id"])
                selected = ids[:2]
            return json.dumps(
                {
                    "themes": [
                        {"name": "Cu-Ag tandem", "summary": "Cu-Ag 串联催化剂通过 CO spillover 提高 C2+ 选择性。", "doc_ids": selected}
                    ],
                    "selected_doc_ids": selected,
                    "notes": "",
                },
                ensure_ascii=False,
            )
        if "【提纲核验任务】" in prompt:
            selected = self.selected_ids or []
            return json.dumps(
                {
                    "verified_themes": (
                        [{"name": "Cu-Ag tandem", "summary": "Cu-Ag 串联催化剂通过 CO spillover 提高 C2+ 选择性。", "doc_ids": selected}]
                        if selected
                        else []
                    ),
                    "dropped": [],
                    "notes": "",
                },
                ensure_ascii=False,
            )
        if "【论文原文证据（按证据编号" in prompt:
            self.final_calls += 1
            self.final_prompts.append(prompt)
            return json.dumps(candidate_from_prompt(prompt), ensure_ascii=False)
        if "【待复核的候选回答（另一位 AI 的 JSON）】" in prompt:
            self.final_review_calls += 1
            return json.dumps({"verdict": "accept", "feedback": "引用和证据一致。"}, ensure_ascii=False)
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class MapReduceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "out"
        self.tree_dir = self.root / "trees"
        plans = []
        for i in range(3):
            doc_id = f"paper-{i}"
            md = self.root / f"{doc_id}.md"
            md.write_text(SAMPLE_MD, encoding="utf-8")
            main = self.root / f"{doc_id}-main.md"
            main.write_text(extract_main_text(SAMPLE_MD).text, encoding="utf-8")
            write_tree_artifact(self.tree_dir, doc_id, main)
            plans.append((doc_id, md))
        build_documents(
            plans,
            self.out,
            FakeClient(),
            model_name="deepseek-flash",
            max_tokens=1024,
            progress=None,
            tree_dir=self.tree_dir,
        )
        self.candidates = []
        for i in range(3):
            doc = load_doc(self.out, f"paper-{i}")
            self.candidates.append(
                {
                    "doc_id": f"paper-{i}",
                    "title": doc["meta"]["title"],
                    "guidance": doc["guidance"],
                }
            )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_map_batches_then_reduce_selects_representatives_then_tree_evidence_answer(self) -> None:
        client = MapReduceFakeClient(selected_ids=["paper-0", "paper-1"])
        result = answer_with_mapreduce(
            self.out,
            "这个催化剂为什么稳定？",
            self.candidates,
            client=client,
            map_batch_size=2,
            map_workers=2,
            evidence_workers=2,
            max_representatives=2,
        )
        self.assertEqual(result["pipeline"], "mapreduce_guidance_tree_synthesis_v1")
        self.assertEqual(result["mapreduce"]["batches"], 2)
        self.assertEqual(result["mapreduce"]["cards"], 3)
        self.assertEqual(result["mapreduce"]["selected_doc_ids"], ["paper-0", "paper-1"])
        self.assertTrue(result["answer_accepted"], result.get("warnings"))
        self.assertFalse(result["missing"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual(len(result["sources"]), 2)
        self.assertTrue(result["sources"][0]["used"])
        self.assertTrue(result["citations"])
        self.assertTrue(all(c["quote_ok"] for c in result["citations"]))
        self.assertEqual(client.map_calls, 2)
        self.assertEqual(client.reduce_calls, 1)
        self.assertEqual(client.final_calls, 1)
        self.assertEqual(client.final_review_calls, 1)
        self.assertIn("【合并提纲", client.final_prompts[0])
        self.assertIn("Cu-Ag tandem", client.final_prompts[0])

    def test_unknown_selected_ids_are_filtered_and_fallback_to_valid_cards(self) -> None:
        client = MapReduceFakeClient(selected_ids=["does-not-exist"])
        result = answer_with_mapreduce(
            self.out,
            "这个催化剂为什么稳定？",
            self.candidates[:2],
            client=client,
            map_batch_size=1,
            map_workers=1,
            evidence_workers=1,
            max_representatives=2,
        )
        self.assertNotIn("does-not-exist", result["mapreduce"]["selected_doc_ids"])
        self.assertGreaterEqual(len(result["mapreduce"]["selected_doc_ids"]), 1)
        self.assertTrue(result["answer_accepted"], result.get("warnings"))

    def test_empty_map_cards_return_explicit_refusal_without_final_call(self) -> None:
        client = MapReduceFakeClient(empty_cards=True)
        result = answer_with_mapreduce(
            self.out,
            "这个催化剂为什么稳定？",
            self.candidates,
            client=client,
            map_batch_size=2,
            map_workers=1,
        )
        self.assertFalse(result["answer_accepted"])
        self.assertTrue(result["missing"])
        self.assertEqual(result["citations"], [])
        self.assertIn("没有提取到与问题相关的事实卡", result["answer"])
        self.assertEqual(client.final_calls, 0)
        self.assertEqual(client.reduce_calls, 0)


if __name__ == "__main__":
    unittest.main()
