from __future__ import annotations

from pathlib import Path

NAV_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = NAV_ROOT.parent
IMPROVEMENT1_DIR = PROJECT_ROOT / "改进1"
PROMPTS_DIR = NAV_ROOT / "prompts"
DEFAULT_OUT = NAV_ROOT / "out"

SCHEMA_VERSION = "nav-1"
DEFAULT_MODEL = "deepseek-flash"
