"""Small configuration layer for the DeepSeek-first converter."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_MAX_TOKENS = 393216
DEFAULT_PAGE_DPI = 130
DEFAULT_TIMEOUT = 1800


@dataclass
class Settings:
    api_key: str
    base_url: str
    model: str
    max_tokens: int
    page_dpi: int
    timeout: int


def load_env_files() -> None:
    """Load the first .env values found without overriding process variables."""
    seen: set[Path] = set()
    for candidate in (
        Path.cwd() / ".env",
        PROJECT_DIR / ".env",
        PROJECT_DIR.parent / ".env",
    ):
        try:
            path = candidate.resolve()
        except OSError:
            continue
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            os.environ.setdefault(key, value)


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, "") or default)
        return value if value > 0 else default
    except ValueError:
        return default


def load_settings(
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    page_dpi: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> Settings:
    load_env_files()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "缺少 DEEPSEEK_API_KEY。可在 pdf_to_md/.env、父目录 CO2RR-clean/.env 或环境变量中配置。"
        )
    resolved = Settings(
        api_key=api_key,
        base_url=(base_url or os.getenv("DEEPSEEK_BASE_URL", "") or DEFAULT_BASE_URL).rstrip("/"),
        model=(model or os.getenv("DEEPSEEK_MODEL", "") or DEFAULT_MODEL).strip(),
        max_tokens=max_tokens or _env_int("DEEPSEEK_MAX_TOKENS", DEFAULT_MAX_TOKENS),
        page_dpi=page_dpi or _env_int("CO2RR_MD_PAGE_DPI", DEFAULT_PAGE_DPI),
        timeout=_env_int("DEEPSEEK_TIMEOUT", DEFAULT_TIMEOUT),
    )
    if not 60 <= resolved.page_dpi <= 300:
        raise ValueError("page-dpi 需要在 60–300 之间。")
    return resolved
