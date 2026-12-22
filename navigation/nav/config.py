from __future__ import annotations

from pathlib import Path

NAV_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = NAV_ROOT.parent
IMPROVEMENT1_DIR = PROJECT_ROOT / "chunk_tree"
PROMPTS_DIR = NAV_ROOT / "prompts"
LABELS_DIR = NAV_ROOT / "labels"
DEFAULT_OUT = NAV_ROOT / "out"
DEFAULT_TREE_DIR = PROJECT_ROOT / "chunk_tree" / "out" / "trees"

SCHEMA_VERSION = "nav-3"
LABEL_SCHEMA_VERSION = "doc-labels-1"
DEFAULT_MODEL = "deepseek-flash"
