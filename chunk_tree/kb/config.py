from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
PROMPTS_DIR = ROOT / "prompts"
SCHEMA_VERSION = "2"

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def _read_env_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def load_env() -> None:
    """Load .env values without overriding already-set environment variables."""
    for path in (Path.cwd() / ".env", ROOT / ".env", PROJECT_ROOT / ".env"):
        _read_env_file(path)


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    timeout: float = 600.0
    max_tokens: int = 8192


def load_settings(
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> Settings:
    load_env()
    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY。请在 CO2RR-clean\\.env 或 chunk_tree\\.env 中配置，"
            "或设置同名环境变量。"
        )
    resolved_base = (base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).strip()
    resolved_model = (model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip()
    return Settings(
        api_key=api_key,
        base_url=resolved_base or DEFAULT_BASE_URL,
        model=resolved_model or DEFAULT_MODEL,
        timeout=float(timeout if timeout is not None else 600.0),
        max_tokens=int(max_tokens if max_tokens is not None else 8192),
    )
