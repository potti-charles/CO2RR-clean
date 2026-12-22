"""对现有数据层模块的薄封装，避免重复实现。"""

from __future__ import annotations

from . import config

config.ensure_import_paths()

from co2rr_db import context as markdown_context  # noqa: E402
from co2rr_db.llm import (  # noqa: E402
    DeepSeekClient,
    LLMError,
    LLMTruncationError,
    Settings,
)
from co2rr_db.validate import quote_in_text  # noqa: E402

__all__ = [
    "DeepSeekClient",
    "LLMError",
    "LLMTruncationError",
    "Settings",
    "markdown_context",
    "quote_in_text",
]
