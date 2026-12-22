"""语义层测试：AI 提议 + 独立复核的流程骨架（FakeClient）+ 确定性落地。"""

from __future__ import annotations

import unittest

from co2rr_db import semantics
from co2rr_db.models import (
    Claim,
    ComputationalRecord,
    ConditionSet,
    Document,
    Evidence,
    Measurement,
    Sample,
)
from co2rr_db.tiers import assign_tiers


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(self, prompt, system=None, max_tokens=None):
        self.calls.append(prompt)
        if not self.responses:
            raise AssertionError("没有更多脚本化的模型响应")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_document() -> Document:
    doc = Document(
        doc_id="sem-demo",
        title="Semantic demo",
        streams=["experimental", "computational"],
        main_catalyst_ids=["S1"],
        main_claim_ids=["c-main"],
        samples=[Sample(sample_id="S1", label="Cu2Co1", role="target", is_main=True)],
        condition_sets=[
            ConditionSet(
                condition_id="C1",
                electrolyte_composition="0.1 M KHCO3",
                potential_V_RHE=-1.0,
            )
        ],
        measurements=[
            Measurement(
                measurement_id="m-cdl",
                sample_id="S1",
                condition_id="C1",
                metric="other",
                value=2.94,
                unit="mF cm−2",
                record_role="supporting",
                origin="this_work_experimental",
                evidence=[
                    Evidence(
                        doc_id="sem-demo",
                        quote="good Cdl (2.94 mF cm−2)",
                        block_id="s10:b7",
                        level="exact",
                    )
                ],
            ),
            Measurement(
                measurement_id="m-rct",
                sample_id="S1",
                condition_id="C1",
                metric="other",
                value=154.5,
                unit="Ω cm²",
                record_role="supporting",
                origin="this_work_experimental",
                evidence=[
                    Evidence(
                        doc_id="sem-demo",
                        quote="Rct 154.5",
                        block_id="s10:b9",
                        level="exact",
                    )
                ],
            ),
            Measurement(
                measurement_id="m-badunit",
                sample_id="S1",
                condition_id="C1",
                metric="other",
                value=6.0,
                unit="xx",
                record_role="supporting",
                origin="this_work_experimental",
                evidence=[
                    Evidence(
                        doc_id="sem-demo",
                        quote="mystery 6.0",
                        block_id="s10:b10",
                        level="exact",
                    )
                ],
            ),
        ],
        computational_records=[
            ComputationalRecord(
                record_id="cr1",
                sample_id="S1",
                result={
                    "metric": "descriptor_value",
                    "value_original": 0.5,
                    "unit_original": "eV",
                    "reaction_step": "*CO dimerization",
                },
                record_role="primary",
                evidence=[
                    Evidence(
                        doc_id="sem-demo",
                        quote="barrier 0.5 eV",
                        block_id="s5:b2",
                        level="exact",
                    )
                ],
            )
        ],
        claims=[
            Claim(
                claim_id="c-main",
                text="main claim",
            )
        ],
    )
    assign_tiers(doc)
    return doc


BLOCKS = {
    "s10:b7": "good Cdl (2.94 mF cm−2) fitted from scan rates.",
    "s10:b9": "Rct 154.5 obtained from Nyquist fitting.",
    "s10:b10": "mystery 6.0 of unknown meaning.",
    "s5:b2": "The barrier 0.5 eV limits *CO dimerization.",
}


def proposal(records):
    return {"records": records, "proposed_quantities": []}


CDL_ITEM = {
    "ref": "m-cdl",
    "quantity_key": "double_layer_capacitance_mF_cm2",
    "basis_key": "cdl_scan_rate_fit",
    "confidence": "high",
    "reason": "Cdl 来自 Δj-扫速拟合",
    "evidence_block_ids": ["s10:b7"],
}

RCT_ITEM = {
    "ref": "m-rct",
    "quantity_key": "charge_transfer_resistance_ohm_cm2",
    "basis_key": "rct_nyquist_fit",
    "confidence": "high",
    "reason": "Rct 来自 Nyquist 拟合",
    "evidence_block_ids": ["s10:b9"],
}

BAD_UNIT_ITEM = {
    "ref": "m-badunit",
    "quantity_key": "co2_adsorption_mmol_g",
    "basis_key": "unknown",
    "confidence": "low",
    "reason": "语义是吸附量但单位无法确认",
    "evidence_block_ids": ["s10:b10"],
}

CR1_ITEM = {
    "ref": "cr1",
    "quantity_key": "activation_barrier_eV",
    "basis_key": "co_dimerization_barrier",
    "confidence": "high",
    "reason": "能垒",
    "evidence_block_ids": ["s5:b2"],
}

ACCEPT_REVIEW = {"verdict": "accept", "problems": [], "notes": []}


class ApplyReclassificationTests(unittest.TestCase):
    def test_apply_known_quantity_and_unit_conversion(self):
        doc = make_document()
        accepted = {"m-cdl": CDL_ITEM, "m-rct": RCT_ITEM}
        issues = semantics.apply_reclassification(doc, accepted, {"proposed_quantities": []})
        cdl = doc.measurements[0]
        rct = doc.measurements[1]
        self.assertEqual(cdl.metric, "double_layer_capacitance_mF_cm2")
        self.assertEqual(cdl.metric_raw, "other")
        self.assertEqual(cdl.unit, "mF/cm2")
        self.assertEqual(cdl.value, 2.94)
        self.assertEqual(cdl.semantic_basis, "cdl_scan_rate_fit")
        self.assertEqual(rct.metric, "charge_transfer_resistance_ohm_cm2")
        self.assertEqual(rct.unit, "ohm*cm2")
        self.assertEqual(rct.value, 154.5)
        codes = [i.code for i in issues]
        self.assertIn("W_METRIC_RECLASSIFIED", codes)

    def test_unknown_quantity_kept_with_issue(self):
        doc = make_document()
        item = dict(CDL_ITEM, quantity_key="mystery_quantity")
        issues = semantics.apply_reclassification(doc, {"m-cdl": item}, {"proposed_quantities": []})
        self.assertEqual(doc.measurements[0].metric, "other")
        codes = [i.code for i in issues]
        self.assertIn("W_QUANTITY_PROPOSED", codes)

    def test_unit_not_convertible_keeps_original_metric(self):
        doc = make_document()
        issues = semantics.apply_reclassification(
            doc, {"m-badunit": BAD_UNIT_ITEM}, {"proposed_quantities": []}
        )
        bad = doc.measurements[2]
        self.assertEqual(bad.metric, "other")
        self.assertEqual(bad.unit, "xx")
        codes = [i.code for i in issues]
        self.assertIn("W_UNIT_NOT_CONVERTED", codes)

    def test_computational_result_metric_updated(self):
        doc = make_document()
        item = {
            "ref": "cr1",
            "quantity_key": "activation_barrier_eV",
            "basis_key": "co_dimerization_barrier",
            "confidence": "high",
            "reason": "能垒",
            "evidence_block_ids": ["s5:b2"],
        }
        semantics.apply_reclassification(doc, {"cr1": item}, {"proposed_quantities": []})
        result = doc.computational_records[0].result
        self.assertEqual(result["metric"], "activation_barrier_eV")
        self.assertEqual(result["metric_raw"], "descriptor_value")
        self.assertEqual(result["semantic_basis"], "co_dimerization_barrier")


class RunReclassifyTests(unittest.TestCase):
    def test_accept_path(self):
        doc = make_document()
        client = FakeClient(
            [
                proposal([CDL_ITEM, RCT_ITEM, BAD_UNIT_ITEM, CR1_ITEM]),
                ACCEPT_REVIEW,
            ]
        )
        accepted, summary = semantics.run_reclassify(client, doc, blocks=BLOCKS)
        self.assertEqual(len(client.calls), 2)  # 提议一次 + 复核一次
        self.assertEqual(summary["accepted"], 4)
        self.assertEqual(set(accepted), {"m-cdl", "m-rct", "m-badunit", "cr1"})

    def test_coverage_violation_triggers_retry(self):
        doc = make_document()
        client = FakeClient(
            [
                proposal([CDL_ITEM]),  # 遗漏 m-rct / m-badunit / cr1
                proposal([CDL_ITEM, RCT_ITEM, BAD_UNIT_ITEM, CR1_ITEM]),
                ACCEPT_REVIEW,
            ]
        )
        accepted, summary = semantics.run_reclassify(client, doc, blocks=BLOCKS)
        self.assertEqual(summary["batches"][0]["status"], "accepted")
        self.assertEqual(len(client.calls), 3)  # 结构校验失败重提了一次

    def test_review_revise_blocks_records_when_attempts_exhausted(self):
        doc = make_document()
        review = {
            "verdict": "revise",
            "problems": [
                {"ref": "m-cdl", "type": "unsupported", "detail": "证据不足", "required": "保持 other"}
            ],
            "notes": [],
        }
        client = FakeClient(
            [proposal([CDL_ITEM, RCT_ITEM, BAD_UNIT_ITEM, CR1_ITEM]), review]
        )
        accepted, summary = semantics.run_reclassify(
            client, doc, blocks=BLOCKS, max_attempts=1
        )
        self.assertEqual(summary["batches"][0]["status"], "rejected")
        self.assertEqual(accepted, {})

    def test_review_problems_block_specific_records(self):
        doc = make_document()
        review = {
            "verdict": "accept",
            "problems": [
                {"ref": "m-badunit", "type": "unsupported", "detail": "证据不足", "required": "保持 other"}
            ],
            "notes": [],
        }
        client = FakeClient(
            [proposal([CDL_ITEM, RCT_ITEM, BAD_UNIT_ITEM, CR1_ITEM]), review]
        )
        accepted, summary = semantics.run_reclassify(client, doc, blocks=BLOCKS)
        self.assertEqual(set(accepted), {"m-cdl", "m-rct", "cr1"})
        self.assertEqual(summary["rejected"], 1)


class CoreLinksTests(unittest.TestCase):
    def test_core_links_give_computational_records_core_tier(self):
        doc = make_document()
        proposal = {
            "main_question": "*CO 偶联路径的能垒",
            "key_record_ids": ["cr1", "missing-id"],
            "reasons": {"cr1": "主路径能垒"},
            "confidence": {"cr1": "high"},
            "notes": [],
        }
        review = {"verdict": "accept", "problems": [], "notes": []}
        client = FakeClient([proposal, review])
        key_ids, summary = semantics.run_core_links(client, doc)
        self.assertEqual(key_ids, ["cr1"])  # 未知 id 被程序过滤
        self.assertEqual(summary["status"], "accepted")
        semantics.apply_core_links(doc, key_ids)
        main_claim = doc.claims[0]
        self.assertEqual(main_claim.support_computational_ids, ["cr1"])
        self.assertEqual(doc.computational_records[0].tier, "core")

    def test_core_links_rejected_after_attempts(self):
        doc = make_document()
        review = {
            "verdict": "revise",
            "remove": ["cr1"],
            "add": [],
            "problems": [{"ref": "cr1", "detail": "不支持主结论", "required": "移出"}],
            "notes": [],
        }
        client = FakeClient(
            [
                {
                    "main_question": "x",
                    "key_record_ids": ["cr1"],
                    "reasons": {},
                    "confidence": {},
                    "notes": [],
                },
                review,
            ]
        )
        key_ids, summary = semantics.run_core_links(client, doc, max_attempts=1)
        self.assertEqual(key_ids, [])
        self.assertEqual(summary["status"], "rejected")


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            self.row("r1", sample="A", value=70.0, unit="%", tier="core"),
            self.row("r2", sample="B", value=60.0, unit="%", tier="core"),
            self.row("r3", sample="A", value=80.0, unit="%", tier="supporting"),
            self.row(
                "r4",
                sample="A",
                value=99.0,
                unit="%",
                tier="core",
                evidence_levels=["estimated_from_figure"],
            ),
            self.row("r5", sample="A", value=95.0, unit="%", tier="core", derived=True),
            self.row("r6", sample="C", value=90.0, unit="%", tier="core", origin="cited"),
            self.row(
                "r7", sample="A", value=0.72, unit="fraction", tier="core"
            ),
        ]

    @staticmethod
    def row(
        rid,
        *,
        sample,
        value,
        unit,
        tier,
        origin="this_work_experimental",
        evidence_levels=("exact",),
        derived=False,
    ):
        return {
            "doc_id": "d1",
            "title": "T",
            "kind": "measurement",
            "record_id": rid,
            "sample": sample,
            "product": "乙烯",
            "metric": "fe_pct",
            "value": value,
            "unit": unit,
            "tier": tier,
            "record_role": "primary",
            "origin": origin,
            "derived": derived,
            "condition": {
                "potential_V_RHE": -1.0,
                "electrolyte_composition": "0.1 M KHCO3",
            },
            "evidence_levels": list(evidence_levels),
            "verified_against": ["model_markdown"],
            "conflicts": [],
        }

    def scope(self, **overrides):
        base = {
            "metrics": ["fe_pct"],
            "products": ["乙烯"],
            "direction": "max",
            "allowed_tiers": ["core"],
            "allowed_origins": ["this_work_experimental"],
            "include_derived": False,
            "exclude_estimated_from_figure": True,
            "potential_min": None,
            "potential_max": None,
            "electrolyte_contains": None,
            "sample_label_contains": None,
            "unit": "%",
            "notes": [],
            "unresolved": [],
        }
        base.update(overrides)
        return base

    def test_deterministic_filter_and_rank(self):
        result = semantics.execute_compare_scope(self.rows, self.scope(), top=10)
        ids = [r["record_id"] for r in result["ranked"]]
        # r3(tier) r4(图估读) r5(派生) r6(cited) 被口径排除；fraction 行换算成 72%
        # r7 是 0.72 fraction，程序换算成 72%，排在 70% 之前
        self.assertEqual(ids, ["r7", "r1", "r2"])
        self.assertEqual(result["ranked"][0]["display_value"], 72.0)
        self.assertEqual(result["ranked"][0]["unit_converted_from"], "fraction -> %")
        self.assertEqual(result["ranked"][1]["display_value"], 70.0)
        self.assertEqual(result["excluded_counts"]["tier_not_allowed"], 1)
        self.assertEqual(result["excluded_counts"]["estimated_from_figure"], 1)
        self.assertEqual(result["excluded_counts"]["derived_excluded"], 1)
        self.assertEqual(result["excluded_counts"]["origin_not_allowed"], 1)
        self.assertTrue(
            any("不表示全领域最高" in c for c in result["caveats"])
        )

    def test_direction_min_and_top(self):
        result = semantics.execute_compare_scope(
            self.rows, self.scope(direction="min"), top=1
        )
        self.assertEqual([r["record_id"] for r in result["ranked"]], ["r2"])

    def test_potential_filter_excludes_missing_condition(self):
        rows = [self.row("r1", sample="A", value=70.0, unit="%", tier="core")]
        rows[0]["condition"] = {"electrolyte_composition": "0.1 M KHCO3"}
        result = semantics.execute_compare_scope(
            rows, self.scope(potential_max=-0.9), top=10
        )
        self.assertEqual(result["matched"], 0)
        self.assertEqual(result["excluded_counts"]["potential_missing"], 1)

    def test_scope_normalization_falls_back_to_defaults(self):
        result = semantics.execute_compare_scope(
            self.rows,
            {
                "metrics": ["fe_pct"],
                "direction": "sideways",  # 非法值回退 max
                "allowed_tiers": ["bogus"],  # 回退 core
            },
            top=10,
        )
        self.assertEqual(result["scope"]["direction"], "max")
        self.assertEqual(result["scope"]["allowed_tiers"], ["core"])


class SemanticMergePlanTests(unittest.TestCase):
    def test_same_result_merges_evidence_and_keeps_one_representative(self):
        doc = make_document()
        duplicate = Measurement(
            measurement_id="m-cdl-dup",
            sample_id="S1",
            condition_id="C1",
            metric="double_layer_capacitance_mF_cm2",
            value=2.94,
            unit="mF cm−2",
            record_role="supporting",
            origin="this_work_experimental",
            tier="supporting",
            evidence=[
                Evidence(
                    doc_id="sem-demo",
                    quote="Cdl again 2.94 mF/cm2",
                    block_id="s10:b8",
                    level="exact",
                )
            ],
        )
        doc.measurements[0].metric = "double_layer_capacitance_mF_cm2"
        doc.measurements.insert(1, duplicate)
        sample_groups = [{"group_id": "sg1", "members": ["S1"]}]
        result_groups = [
            {"group_id": "rg1", "status": "same_result", "members": ["m-cdl", "m-cdl-dup"]},
            {"group_id": "rg2", "status": "single", "members": ["m-rct"]},
            {"group_id": "rg3", "status": "single", "members": ["m-badunit"]},
        ]
        issues = semantics.apply_semantic_merge_plan(
            doc, sample_groups=sample_groups, result_groups=result_groups
        )
        reps = [m for m in doc.measurements if m.logical_representative]
        self.assertEqual([m.measurement_id for m in reps], ["m-cdl"])
        self.assertEqual(reps[0].logical_result_id, "rg1")
        self.assertEqual(len(reps[0].evidence), 2)
        self.assertEqual(doc.measurements[1].logical_result_id, "rg1")
        self.assertFalse(doc.measurements[1].logical_representative)
        self.assertIn("W_SEMANTIC_MERGE_APPLIED", [i.code for i in issues])
        self.assertEqual(doc.meta["semantic_merge"]["merged_same_result_groups"], 1)

    def test_incomplete_coverage_is_rejected(self):
        doc = make_document()
        with self.assertRaises(ValueError):
            semantics.apply_semantic_merge_plan(
                doc,
                sample_groups=[{"group_id": "sg1", "members": ["S1"]}],
                result_groups=[
                    {"group_id": "rg1", "status": "single", "members": ["m-cdl"]}
                ],
            )


if __name__ == "__main__":
    unittest.main()
