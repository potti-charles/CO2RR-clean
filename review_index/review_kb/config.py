from __future__ import annotations

import os
import sys
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
INDEX_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = INDEX_DIR.parent

DATA_LAYER_DIR = Path(
    os.getenv("CO2RR_DATA_LAYER_DIR", str(PROJECT_ROOT / "database"))
).resolve()
IMPROVEMENT1_DIR = Path(
    os.getenv("CO2RR_IMPROVEMENT1_DIR", str(PROJECT_ROOT / "chunk_tree"))
).resolve()
IMPROVEMENT_DIR = Path(
    os.getenv("CO2RR_IMPROVEMENT_DIR", str(PROJECT_ROOT / "pdf_to_md"))
).resolve()

DEFAULT_DB_PATH = INDEX_DIR / "out" / "index.sqlite"
PROMPTS_DIR = INDEX_DIR / "prompts"

SCHEMA_VERSION = "0.1.0"
PIPELINE_VERSION = "0.2.0"
PIPELINE_DEFAULT_MODEL = "deepseek-flash"


def ensure_import_paths() -> None:
    """让新模块复用 database/co2rr_db 的解析器、LLM 客户端和 quote 校验。"""

    data_layer = str(DATA_LAYER_DIR)
    if data_layer not in sys.path:
        sys.path.insert(0, data_layer)
    os.environ.setdefault("CO2RR_IMPROVEMENT1_DIR", str(IMPROVEMENT1_DIR))
