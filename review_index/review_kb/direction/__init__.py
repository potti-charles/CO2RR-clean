"""Direction-oriented review knowledge layer.

This is a new, separate path from the legacy ``review_kb`` card/link build.
It keeps the author's title/abstract/TOC/section hierarchy as first-class
context and extracts evidence-bound review knowledge units through an
independent AI review loop. Retrieval is a simple lexical baseline for now.
"""

from .taxonomy import ASPECTS, ASPECT_ORDER

__all__ = ["ASPECTS", "ASPECT_ORDER"]
