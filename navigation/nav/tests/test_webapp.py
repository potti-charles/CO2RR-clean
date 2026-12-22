from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from nav.build import build_documents
from nav.bridge import write_tree_artifact
from nav.index import build_index
from nav.labels import load_taxonomy
from nav.tests.test_need_parse import NeedFakeClient, _item, _review
from nav.tests.test_synthesis import candidate_from_prompt
from nav.tests.test_nav import FakeClient, SAMPLE_MD
from nav.textseg import extract_main_text
from webapp import create_app


def write_tag_hits(out: Path, doc_ids: list[str], hits: list[str]) -> None:
    """Write minimal current-schema positive tag records and rebuild the index."""
    taxonomy = load_taxonomy()
    tag_dir = out / "tags"
    tag_dir.mkdir(parents=True, exist_ok=True)
    for doc_id in doc_ids:
        (tag_dir / f"{doc_id}.json").write_text(
            json.dumps(
                {
                    "schema_version": "nav-tag-hits-1",
                    "doc_id": doc_id,
                    "taxonomy_sha256": taxonomy["sha256"],
                    "hits": list(hits),
                    "maybe": [],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    build_index(out)


class WebFakeClient(FakeClient):
    """Fake that answers the two need prompts, and delegates all other prompts to FakeClient."""

    def __init__(self, need_client: NeedFakeClient, screen_decision: str = "relevant") -> None:
        super().__init__()
        self.need_client = need_client
        self.screen_decision = screen_decision
        self.synthesis_calls = 0
        self.summary_calls = 0
        self.summary_prompts: list[str] = []
        self.screen_prompts: list[str] = []
        self.map_calls = 0
        self.reduce_calls = 0

    def chat(self, prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
        if "查询分诊员" in prompt:
            return json.dumps(
                {"scope": "in_scope", "reason": "测试假分诊：问题与 CO2RR 文献问答直接相关。",
                 "normalized_question": "铜基催化剂如何把 CO2 还原为多碳产物？",
                 "clarification": "", "suggested_labels": []},
                ensure_ascii=False,
            )
        if "待复核的解析结果" in prompt or ("【可硬筛的 label 词表" in prompt and "【用户原话】" in prompt):
            return self.need_client.chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
        if "【本批候选论文的指导性摘要（共" in prompt:
            self.screen_prompts.append(prompt)
            ids = re.findall(r"^### doc_id: (\S+)$", prompt, flags=re.M)
            return json.dumps(
                {"receipts": [
                    {"doc_id": doc_id, "decision": self.screen_decision, "reason": "指导性摘要与问题直接相关（测试假回执）。"}
                    for doc_id in ids
                ]},
                ensure_ascii=False,
            )
        if "【逐篇回执（doc_id、标题、decision、理由" in prompt:
            ids = list(dict.fromkeys(re.findall(r'"doc_id":\s*"([^"]+)"', prompt)))
            return json.dumps(
                {"themes": [{"name": "Cu-Ag tandem", "summary": "测试主题", "doc_ids": ids}],
                 "selected_doc_ids": ids[:8], "notes": ""},
                ensure_ascii=False,
            )
        if "【全部相关论文的 guidance 精简信息（共" in prompt:
            self.summary_calls += 1
            self.summary_prompts.append(prompt)
            refs = re.findall(r"^\[(\d+)\] ", prompt, flags=re.M)
            answer = "综合结论：" + "；".join(
                f"相关论文报告了可比的候选结果 [{number}]" for number in refs
            ) + "。"
            return json.dumps({"answer": answer, "evidence_requests": []}, ensure_ascii=False)
        if "【候选论文（共" in prompt and "### doc_id:" in prompt:
            self.map_calls += 1
            ids = [
                line.split("doc_id: ", 1)[1].strip()
                for line in prompt.splitlines()
                if line.startswith("### doc_id: ")
            ]
            return json.dumps(
                {
                    "cards": [
                        {"doc_id": doc_id, "theme": "Cu-Ag tandem", "point": "Cu-Ag 串联催化剂通过 CO spillover 提高 C2+ 选择性。"}
                        for doc_id in ids
                    ]
                },
                ensure_ascii=False,
            )
        if "【事实卡（JSON）】" in prompt:
            self.reduce_calls += 1
            ids = []
            for doc_id in re.findall(r'"doc_id":\s*"([^"]+)"', prompt):
                if doc_id not in ids:
                    ids.append(doc_id)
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
        if "【证据账本" in prompt:
            return json.dumps(
                {"sufficient": True, "missing": [], "next_focus": "", "reason": "已读证据足够回答。"},
                ensure_ascii=False,
            )
        if "【提纲核验任务】" in prompt:
            return json.dumps(
                {"verified_themes": [], "dropped": [], "notes": ""},
                ensure_ascii=False,
            )
        if "【论文原文证据（按证据编号" in prompt:
            self.synthesis_calls += 1
            return json.dumps(candidate_from_prompt(prompt), ensure_ascii=False)
        if "【待复核的候选回答（另一位 AI 的 JSON）】" in prompt:
            return json.dumps(
                {"verdict": "accept", "feedback": "综合回答有原文证据，可以给用户看。"},
                ensure_ascii=False,
            )
        return super().chat(prompt, max_tokens=max_tokens, json_mode=json_mode)


class WebAppTests(unittest.TestCase):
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
        self.items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        self.proposal = {"labels": self.items}
        self.review = _review(self.items)
        write_tag_hits(self.out, ["paper-x"], ["material_family=cu_based", "products=c2_plus"])
        self.make_app()

    def make_app(self) -> None:
        need_client = NeedFakeClient([self.proposal], [self.review])
        self.fake = WebFakeClient(need_client)
        self.app = create_app(self.out, client=self.fake)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_and_index_page(self) -> None:
        with TestClient(self.app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["docs"], 1)
            self.assertTrue(health.json()["has_index"])
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("CO2RR 文献问答", page.text)
            self.assertIn("/static/app.js", page.text)
            js = client.get("/static/app.js")
            self.assertEqual(js.status_code, 200)

    def test_ask_route_parses_need_then_returns_filtered_guidance(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/ask", json={"query": "铜基做多碳", "top": 5})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertEqual(data["need_parse"]["accepted"], ["material_family=cu_based", "products=c2_plus"])
            self.assertEqual(data["label_filters"], [["material_family", "cu_based"], ["products", "c2_plus"]])
            self.assertEqual(data["results"][0]["doc_id"], "paper-x")
            self.assertEqual(data["results"][0]["label_state"], "hit")
            self.assertFalse(data["label_report"]["fallback"])
            self.assertEqual(data["label_report"]["label_index"], "simple_tag_hits")
            self.assertNotIn("label_build", data)  # fixed labels: no per-query auto-labelling
            self.assertEqual(data["paging"], {"page": 1, "page_size": 5, "total": 1, "pages": 1, "start": 0})
            answer = data["answer_result"]
            self.assertTrue(answer["answer_accepted"], answer.get("warnings"))
            self.assertFalse(answer["missing"])
            self.assertIn("[1]", answer["answer"])
            self.assertTrue(answer["sources"])
            self.assertEqual(answer["used_refs"], [1])
            self.assertEqual(answer["verification"]["requests"], 0)
            self.assertEqual(answer["citations"], [])
            self.assertTrue(data["answer_generated"])
            self.assertEqual(data["semantic_screen"]["counts"]["relevant"], 1)
            self.assertNotIn("selected_doc_ids", data["semantic_screen"])
            self.assertNotIn("themes", data["semantic_screen"])
            self.assertEqual(self.fake.need_client.review_calls, 0)
            self.assertEqual(self.fake.summary_calls, 1)
            self.assertEqual(self.fake.synthesis_calls, 0)
            self.assertFalse(any("独立复核员" in prompt for prompt in self.fake.calls))
            need_id = data["need"]["need_id"]
            self.assertTrue((self.out / "needs" / f"{need_id}.json").is_file())

    def test_ask_rejects_blank_question(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/ask", json={"query": "   ", "top": 5})
            self.assertEqual(res.status_code, 400)

    def test_label_options_endpoint_exposes_active_site_and_methods_other(self) -> None:
        with TestClient(self.app) as client:
            res = client.get("/api/label_options")
            self.assertEqual(res.status_code, 200)
            data = res.json()
            groups = {g["axis"]: g for g in data["groups"]}
            self.assertEqual(len(groups["active_site"]["options"]), 5)
            self.assertIn("bulk_or_unspecified", [o["value"] for o in groups["active_site"]["options"]])
            self.assertEqual(len(groups["methods"]["options"]), 5)
            self.assertIn("other_or_unspecified", [o["value"] for o in groups["methods"]["options"]])
            # conditions_device is temporarily withdrawn from hard filtering.
            self.assertNotIn("conditions_device", groups)
            self.assertEqual(set(groups), {"products", "material_family", "methods", "active_site"})
            self.assertEqual(sum(len(g["options"]) for g in data["groups"]), 31)
            self.assertIn("暂不开放硬筛：conditions_device", data["note"])

    def test_retired_conditions_device_filter_is_rejected(self) -> None:
        with TestClient(self.app) as client:
            res = client.post(
                "/api/ask",
                json={"query": "找用膜电极的铜基催化剂", "labels": ["conditions_device=mea"]},
            )
            self.assertEqual(res.status_code, 400)
            self.assertIn("不是可硬筛的 label 选项", res.json()["detail"])

    def test_query_gate_blocks_out_of_scope_before_need_parse_or_search(self) -> None:
        fake = WebFakeClient(NeedFakeClient([self.proposal], [self.review]))
        orig_chat = fake.chat

        def chat(prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
            if "查询分诊员" in prompt:
                return json.dumps(
                    {"scope": "out_of_scope", "reason": "与 CO2RR 文献无关",
                     "normalized_question": "今天天气怎么样", "clarification": "",
                     "suggested_labels": []},
                    ensure_ascii=False,
                )
            return orig_chat(prompt, max_tokens=max_tokens, json_mode=json_mode)

        fake.chat = chat
        app = create_app(self.out, client=fake)
        with TestClient(app) as client:
            res = client.post("/api/ask", json={"query": "今天天气怎么样？"})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertTrue(data["blocked"])
            self.assertEqual(data["query_gate"]["scope"], "out_of_scope")
            self.assertFalse(data["answer_result"]["answer_accepted"])
            self.assertTrue(data["answer_result"]["missing"])
            self.assertEqual(data["results"], [])
            self.assertEqual(fake.need_client.parse_calls, 0)
            self.assertEqual(fake.synthesis_calls, 0)

    def test_selected_labels_override_too_vague_gate(self) -> None:
        fake = WebFakeClient(NeedFakeClient([self.proposal], [self.review]))
        orig_chat = fake.chat

        def chat(prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
            if "查询分诊员" in prompt:
                return json.dumps(
                    {"scope": "too_vague", "reason": "没有指明目标产物",
                     "normalized_question": "帮我找合成目标产物的催化剂",
                     "clarification": "请补充产物", "suggested_labels": ["products=c2_plus"]},
                    ensure_ascii=False,
                )
            return orig_chat(prompt, max_tokens=max_tokens, json_mode=json_mode)

        fake.chat = chat
        app = create_app(self.out, client=fake)
        with TestClient(app) as client:
            res = client.post(
                "/api/ask",
                json={"query": "帮我找合成目标产物的催化剂", "labels": ["products=c2_plus"]},
            )
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertFalse(data.get("blocked", False), data.get("query_gate"))
            self.assertEqual(data["query_gate"]["scope"], "in_scope")
            self.assertEqual(data["query_gate"]["gate_override"]["original_scope"], "too_vague")
            self.assertIn(["products", "c2_plus"], data["label_filters"])
            self.assertTrue(data["answer_result"]["answer_accepted"], data["answer_result"].get("warnings"))
            self.assertTrue(data["results"])
            self.assertEqual(data["results"][0]["screen_decision"], "relevant")

    def test_history_reaches_gate_and_normalized_followup_drives_need_parse(self) -> None:
        fake = self.fake
        seen: list[str] = []
        orig_chat = fake.chat

        def chat(prompt: str, *, max_tokens=None, json_mode: bool = True) -> str:
            seen.append(prompt)
            return orig_chat(prompt, max_tokens=max_tokens, json_mode=json_mode)

        fake.chat = chat
        history = [{
            "query": "铜基制C2+有哪些方向？",
            "answer": "1. 稳定 Cu+/Cu0 界面。2. 晶面与晶界调控。[3]",
        }]
        with TestClient(self.app) as client:
            res = client.post("/api/ask", json={"query": "那第二个方向呢？", "history": history})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()

        gate_prompt = next(p for p in seen if "查询分诊员" in p)
        self.assertIn("上一轮用户问题", gate_prompt)
        self.assertIn("晶面与晶界调控", gate_prompt)
        self.assertIn("上一轮对话", gate_prompt)
        self.assertTrue(data["context_used"])
        self.assertEqual(data["query"], "那第二个方向呢？")
        self.assertEqual(data["normalized_question"], "铜基催化剂如何把 CO2 还原为多碳产物？")
        # The contextual normalized question, not the elliptical raw query, is
        # what need parsing sees.
        self.assertEqual(fake.need_client.parse_calls, 1)
        self.assertIn("铜基催化剂如何把 CO2 还原为多碳产物？", fake.need_client.calls[0])
        self.assertNotIn("那第二个方向呢？", fake.need_client.calls[0])
        self.assertIn("上一轮对话", fake.summary_prompts[-1])
        self.assertIn("晶面与晶界调控", fake.summary_prompts[-1])

    def test_history_lets_short_followup_bypass_local_too_vague_precheck(self) -> None:
        with TestClient(self.app) as client:
            blocked = client.post("/api/ask", json={"query": "嗯"}).json()
            self.assertTrue(blocked["blocked"])
            res = client.post(
                "/api/ask",
                json={"query": "嗯", "history": [{"query": "铜基制C2+有哪些方向？", "answer": "上一轮回答。"}]},
            )
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertFalse(data.get("blocked", False), data.get("query_gate"))
            self.assertTrue(data["context_used"])

    def test_ask_accepts_hybrid_mode_and_hint(self) -> None:
        fake = WebFakeClient(NeedFakeClient([self.proposal], [self.review]))
        app = create_app(self.out, client=fake, hybrid_client=fake)
        with TestClient(app) as client:
            res = client.post(
                "/api/ask",
                json={"query": "铜基做多碳", "mode": "hybrid", "hint": "重点看实验部分"},
            )
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertEqual(data["mode"], "hybrid")
            self.assertEqual(data["hint"], "重点看实验部分")
            self.assertTrue(data["answer_result"]["answer_accepted"], data["answer_result"].get("warnings"))
            self.assertEqual(data["semantic_screen"]["counts"]["relevant"], 1)

    def test_follow_route_returns_answer_with_citations_without_review(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/follow", json={"doc_id": "paper-x", "query": "这个催化剂为什么稳定？"})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertTrue(data["answer_accepted"])
            self.assertFalse(data["missing"])
            self.assertTrue(data["citations"])
            self.assertTrue(data["citations"][0]["quote_ok"])
            self.assertEqual(data["tree_search"]["stop_reason"], "answered")
            self.assertFalse(any("独立复核员" in prompt for prompt in self.fake.calls))


class WebPagingTests(unittest.TestCase):
    """A few copies of the sample paper to exercise the compact list + pages."""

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
        self.items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        self.proposal = {"labels": self.items}
        self.review = _review(self.items)
        write_tag_hits(
            self.out,
            [f"paper-{i}" for i in range(3)],
            ["material_family=cu_based", "products=c2_plus"],
        )
        self.app = create_app(
            self.out,
            client=WebFakeClient(NeedFakeClient([self.proposal], [self.review])),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_server_side_pagination_caps_payload_and_reports_total(self) -> None:
        with TestClient(self.app) as client:
            first = client.post("/api/ask", json={"query": "铜基做多碳", "page": 1, "page_size": 2})
            self.assertEqual(first.status_code, 200, first.text[:500])
            d1 = first.json()
            self.assertEqual(len(d1["results"]), 2)
            self.assertEqual(d1["paging"]["total"], 3)
            self.assertEqual(d1["paging"]["pages"], 2)
            self.assertEqual(d1["paging"]["page"], 1)
            self.assertTrue(all(r["label_state"] == "hit" for r in d1["results"]))
            second = client.post("/api/ask", json={"query": "铜基做多碳", "page": 2, "page_size": 2})
            self.assertEqual(second.status_code, 200, second.text[:500])
            d2 = second.json()
            self.assertEqual(len(d2["results"]), 1)
            self.assertEqual(d2["paging"]["page"], 2)
            self.assertEqual(d2["paging"]["total"], 3)
            ids = [r["doc_id"] for r in d1["results"]] + [r["doc_id"] for r in d2["results"]]
            self.assertEqual(len(set(ids)), 3)
            over = client.post("/api/ask", json={"query": "铜基做多碳", "page": 3, "page_size": 2})
            self.assertEqual(over.status_code, 400)
            self.assertIn("页码超出", over.json()["detail"])

    def test_no_filter_search_also_has_total_for_paging(self) -> None:
        need_client = NeedFakeClient([{"labels": []}], [{"verdict": "accept", "labels": []}])
        app = create_app(self.out, client=WebFakeClient(need_client))
        with TestClient(app) as client:
            res = client.post("/api/ask", json={"query": "铜基做多碳", "page": 1, "page_size": 2})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertEqual(data["label_filters"], [])
            self.assertEqual(len(data["results"]), 2)
            self.assertEqual(data["paging"]["total"], 3)
            self.assertEqual(data["paging"]["pages"], 2)


class LeanMultipleCandidatesTests(unittest.TestCase):
    """Several candidates reuse semantic-screen reps and run one synthesis pass."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "out"
        self.tree_dir = self.root / "trees"
        plans = []
        for i in range(6):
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
        items = [_item("material_family", "cu_based"), _item("products", "c2_plus")]
        write_tag_hits(
            self.out,
            [f"paper-{i}" for i in range(6)],
            ["material_family=cu_based", "products=c2_plus"],
        )
        self.fake = WebFakeClient(NeedFakeClient([{"labels": items}], [_review(items)]))
        self.app = create_app(self.out, client=self.fake)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ask_with_six_candidates_synthesizes_from_semantic_reps(self) -> None:
        with TestClient(self.app) as client:
            res = client.post("/api/ask", json={"query": "铜基做多碳", "page": 1, "page_size": 10})
            self.assertEqual(res.status_code, 200, res.text[:500])
            data = res.json()
            self.assertEqual(data["paging"]["total"], 6)
            self.assertEqual(len(data["results"]), 6)
            ans = data["answer_result"]
            self.assertEqual(ans["pipeline"], "guidance_all_synthesis_selfcheck_v1")
            self.assertTrue(ans["answer_accepted"], ans.get("warnings"))
            self.assertNotIn("answer_review", ans)
            self.assertNotIn("mapreduce", ans)
            self.assertEqual(len(ans["sources"]), 6)
            self.assertEqual(ans["candidate_count"], 6)
            self.assertEqual(ans["used_refs"], [1, 2, 3, 4, 5, 6])
            self.assertIn("共 6 篇", self.fake.summary_prompts[0])
            self.assertEqual(
                re.findall(r"^\[(\d+)\] ", self.fake.summary_prompts[0], flags=re.M),
                ["1", "2", "3", "4", "5", "6"],
            )
            # No representative cap / old map-reduce / blanket tree evidence path.
            self.assertEqual(self.fake.map_calls, 0)
            self.assertEqual(self.fake.reduce_calls, 0)
            self.assertEqual(self.fake.synthesis_calls, 0)
            self.assertEqual(self.fake.summary_calls, 1)


if __name__ == "__main__":
    unittest.main()
