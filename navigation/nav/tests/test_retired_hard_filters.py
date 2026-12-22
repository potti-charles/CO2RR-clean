from __future__ import annotations

import unittest

from nav.labels import RETIRED_HARD_FILTER_AXES, hard_filter_allowed, load_taxonomy
from nav.needs import filter_label_catalog
from nav.semantic_flow import parse_user_label_filters, user_label_options
from nav.tags import allowed_tags, materialize_tag_rows


class RetiredHardFilterTests(unittest.TestCase):
    def test_conditions_device_is_retired_only_from_hard_filtering(self) -> None:
        taxonomy = load_taxonomy()
        self.assertEqual(RETIRED_HARD_FILTER_AXES, frozenset({"conditions_device"}))
        self.assertIn("conditions_device", taxonomy["axes"])
        self.assertNotIn("conditions_device", taxonomy["hard_filter_axes"])
        self.assertIn("conditions_device", taxonomy["retired_hard_filter_axes"])
        self.assertFalse(hard_filter_allowed(taxonomy, "conditions_device", "mea"))

        options = user_label_options()
        self.assertEqual(
            [group["axis"] for group in options["groups"]],
            ["products", "material_family", "methods", "active_site"],
        )
        self.assertEqual(sum(len(group["options"]) for group in options["groups"]), 31)
        self.assertNotIn("[conditions_device]", filter_label_catalog(taxonomy))
        self.assertNotIn("conditions_device=mea", allowed_tags(taxonomy))
        with self.assertRaises(ValueError):
            parse_user_label_filters(["conditions_device=mea"])

        # Old tag files keep their audit data, but a rebuild must not
        # materialize withdrawn-axis rows into the queryable doc_labels table.
        rows = materialize_tag_rows(
            {
                "schema_version": "nav-tag-hits-1",
                "doc_id": "paper-x",
                "taxonomy_sha256": taxonomy["sha256"],
                "hits": ["conditions_device=mea", "methods=dft_theory"],
                "maybe": ["conditions_device=gde"],
            },
            taxonomy,
        )
        self.assertEqual(
            [(row[1], row[2], row[3]) for row in rows],
            [("methods", "dft_theory", "hit")],
        )


if __name__ == "__main__":
    unittest.main()
