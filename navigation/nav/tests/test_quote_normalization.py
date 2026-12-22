from __future__ import annotations

import unittest

from nav.build import _quote_in_block
from nav.labels import quote_in_block
from nav.query import _quote_in_text


class MarkdownEscapeQuoteTests(unittest.TestCase):
    def test_markdown_escape_backslash_is_optional_for_a_verbatim_quote(self) -> None:
        block = "The formation of COOH\\* at 0 V versus RHE is endergonic with a free energy of 0.60 eV."
        quote = "The formation of COOH* at 0 V versus RHE is endergonic with a free energy of 0.60 eV."
        self.assertTrue(_quote_in_block(quote, block))
        self.assertTrue(quote_in_block(quote, block))
        self.assertTrue(_quote_in_text(quote, block))

    def test_normalization_does_not_hide_a_changed_number(self) -> None:
        block = "The formation of COOH\\* at 0 V versus RHE is endergonic with a free energy of 0.60 eV."
        quote = "The formation of COOH* at 0 V versus RHE is endergonic with a free energy of 0.80 eV."
        self.assertFalse(_quote_in_block(quote, block))
        self.assertFalse(quote_in_block(quote, block))
        self.assertFalse(_quote_in_text(quote, block))


if __name__ == "__main__":
    unittest.main()
