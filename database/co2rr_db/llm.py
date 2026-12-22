"""OpenAI 兼容接口调用；不依赖第三方库。"""

from __future__ import annotations

import json
import os
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MAX_TOKENS = 65536
ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = 900.0
    max_tokens: int = DEFAULT_MAX_TOKENS


class LLMError(RuntimeError):
    pass


class LLMTruncationError(LLMError):
    """模型输出被 max_tokens 截断；同参数重试不会成功。"""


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
    for path in (
        Path.cwd() / ".env",
        ROOT / ".env",
        PROJECT_ROOT / ".env",
    ):
        _read_env_file(path)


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
            "未找到 DEEPSEEK_API_KEY；请在 CO2RR-clean\\.env 或 database\\.env 中配置。"
        )
    return Settings(
        api_key=api_key,
        base_url=(base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).strip(),
        model=(model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip(),
        timeout=float(timeout if timeout is not None else os.getenv("DEEPSEEK_TIMEOUT", 900)),
        max_tokens=int(
            max_tokens
            if max_tokens is not None
            else os.getenv("DEEPSEEK_MAX_TOKENS", DEFAULT_MAX_TOKENS)
        ),
    )


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def parse_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise LLMError("模型返回了空内容")
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    try:
        obj = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise LLMError(f"无法解析 JSON：{value[:300]}")
        try:
            obj = json.loads(value[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"无法解析 JSON：{value[:300]}") from exc
    if not isinstance(obj, dict):
        raise LLMError("模型输出不是 JSON 对象")
    return obj


class DeepSeekClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> str:
        url = _endpoint(self.settings.base_url)
        limit = int(max_tokens or self.settings.max_tokens)
        use_json = bool(json_mode)
        last_error: Exception | None = None

        for attempt in range(5):
            payload: dict[str, Any] = {
                "model": self.settings.model,
                "messages": [
                    {"role": "system", "content": system or ""},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": limit,
                "stream": False,
            }
            if use_json:
                payload["response_format"] = {"type": "json_object"}
            request = Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.settings.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                context = ssl.create_default_context()
                with urlopen(request, timeout=self.settings.timeout, context=context) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:2000]
                except Exception:
                    pass
                if exc.code == 400 and use_json and "response_format" in body:
                    use_json = False
                    last_error = LLMError(f"HTTP 400: {body}")
                    continue
                if exc.code in {429, 500, 502, 503, 504} and attempt < 4:
                    last_error = LLMError(f"HTTP {exc.code}: {body}")
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise LLMError(f"HTTP {exc.code}: {body}") from exc
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise LLMError(f"API 调用失败：{exc}") from exc

            try:
                choice = data["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMError(f"API 响应格式异常：{str(data)[:1200]}") from exc
            if finish_reason == "length":
                raise LLMTruncationError(
                    "模型输出被截断（finish_reason=length）；请调小 --max-chars-per-call 或提高 max_tokens"
                )
            if not isinstance(content, str) or not content.strip():
                raise LLMError("模型返回空内容")
            return content.strip()
        raise LLMError(f"API 重试失败：{last_error}")

    def chat_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        return parse_json_object(
            self.chat(prompt, system=system, max_tokens=max_tokens, json_mode=True)
        )
