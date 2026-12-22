"""Tier visibility contract: default core everywhere, other tiers explicit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from co2rr_db import store
from co2rr_db.models import (
    Claim,
    ComputationalRecord,
    ConditionSet,
    Document,
    Evidence,
    Measurement,
    Sample,
)
from co2rr_db.retrieval import build_context_package
from co2rr_db.tiers import assign_tiers


def make_document() -> Document:
    return Document(
        doc_id="tier-demo",
        title="Tier visibility demo",
        streams=["experimental", "computational"],
        main_catalyst_ids=["s1"],
        main_claim_ids=["claim-main"],
        samples=[
            Sample(
                sample_id="s1",
                label="Cu2Co1",
                role="target",
                is_main=True,
            )
        ],
        condition_sets=[ConditionSet(condition_id="c1")],
        measurements=[
            Measurement(
                measurement_id="m-core",
                sample_id="s1",
                condition_id="c1",
                product="乙烯",
                product_role="main",
                metric="fe_pct",
                value=70.0,
                unit="%",
                record_role="primary",
                origin="this_work_experimental",
                is_main=True,
            ),
            Measurement(
                measurement_id="m-support",
                sample_id="s1",
                condition_id="c1",
                metric="tafel_slope_mV_dec",
                value=120.0,
                unit="mV/dec",
                record_role="supporting",
                origin="this_work_experimental",
            ),
            Measurement(
                measurement_id="m-detail",
                sample_id="s1",
                condition_id="c1",
                product="乙烯",
                product_role="main",
                metric="fe_pct",
                value=65.0,
                unit="%",
                record_role="primary",
                origin="this_work_experimental",
                is_main=True,
                evidence=[
                    Evidence(
                        doc_id="tier-demo",
                        quote="SI value",
                        block_id="s9:b1",
                        section_path=["Supporting Information"],
                        anchor="si-1",
                    )
                ],
            ),
        ],
        computational_records=[
            ComputationalRecord(
                record_id="r-core",
                sample_id="s1",
                record_role="primary",
                origin="this_work_computational",
                result={
                    "metric": "descriptor_value",
                    "value_original": 0.5,
                    "unit_original": "eV",
                },
            ),
            ComputationalRecord(
                record_id="r-support",
                sample_id="s1",
                record_role="supporting",
                origin="this_work_computational",
                result={
                    "metric": "descriptor_value",
                    "value_original": 0.4,
                    "unit_original": "eV",
                },
            ),
        ],
        claims=[
            Claim(
                claim_id="claim-main",
                text="main claim",
                support_measurement_ids=["m-core"],
                support_computational_ids=["r-core"],
            )
        ],
    )


class TierVisibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.conn = store.connect(Path(self.tmp.name) / "tier.sqlite")
        self.addCleanup(self.conn.close)
        doc = make_document()
        assign_tiers(doc)
        self.assert_tier_map(doc)
        store.save_document(self.conn, doc, blocks=[])

    def assert_tier_map(self, doc: Document) -> None:
        tiers = {m.measurement_id: m.tier for m in doc.measurements}
        self.assertEqual(
            tiers, {"m-core": "core", "m-support": "supporting", "m-detail": "detail"}
        )
        comp_tiers = {r.record_id: r.tier for r in doc.computational_records}
        self.assertEqual(comp_tiers, {"r-core": "core", "r-support": "supporting"})

    def ids(self, items) -> list[str]:
        return sorted(item["measurement_id"] for item in items)

    def test_evidence_package_defaults_to_core(self) -> None:
        package = store.get_evidence_package(self.conn, "tier-demo")
        self.assertEqual(package["tier"], "core")
        self.assertTrue(package["tier_filter_applied"])
        self.assertEqual(self.ids(package["measurements"]), ["m-core"])
        self.assertEqual(
            [item["record_id"] for item in package["computational_records"]],
            ["r-core"],
        )
        self.assertEqual(
            [item["claim_id"] for item in package["claims"]], ["claim-main"]
        )

    def test_evidence_package_tiers_explicit(self) -> None:
        support = store.get_evidence_package(self.conn, "tier-demo", tier="supporting")
        self.assertEqual(self.ids(support["measurements"]), ["m-support"])
        self.assertEqual(
            [item["record_id"] for item in support["computational_records"]],
            ["r-support"],
        )
        detail = store.get_evidence_package(self.conn, "tier-demo", tier="detail")
        self.assertEqual(self.ids(detail["measurements"]), ["m-detail"])
        everything = store.get_evidence_package(self.conn, "tier-demo", tier="all")
        self.assertEqual(
            self.ids(everything["measurements"]),
            ["m-core", "m-detail", "m-support"],
        )

    def test_explicit_record_ids_bypass_default_tier(self) -> None:
        package = store.get_evidence_package(
            self.conn, "tier-demo", measurement_ids=["m-support"]
        )
        self.assertFalse(package["tier_filter_applied"])
        self.assertEqual(self.ids(package["measurements"]), ["m-support"])

    def test_context_package_defaults_to_core(self) -> None:
        package = build_context_package(self.conn, "tier-demo")
        self.assertEqual(package["tier"], "core")
        self.assertEqual(self.ids(package["measurements"]), ["m-core"])

    def test_search_measurements_defaults_to_core(self) -> None:
        default = store.search_measurements(self.conn)
        self.assertEqual(self.ids(default), ["m-core"])
        self.assertEqual(
            self.ids(store.search_measurements(self.conn, tier="supporting")),
            ["m-support"],
        )
        self.assertEqual(
            self.ids(store.search_measurements(self.conn, tier="detail")),
            ["m-detail"],
        )
        self.assertEqual(
            self.ids(store.search_measurements(self.conn, tier="all")),
            ["m-core", "m-detail", "m-support"],
        )
        self.assertEqual(
            self.ids(store.search_measurements(self.conn, tier=None)),
            ["m-core", "m-detail", "m-support"],
        )

    def test_unknown_tier_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            store.get_evidence_package(self.conn, "tier-demo", tier="everything")
        with self.assertRaises(ValueError):
            store.search_measurements(self.conn, tier="everything")


if __name__ == "__main__":
    unittest.main()
