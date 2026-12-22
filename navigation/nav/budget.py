"""Shared-token-window budgeting + usage accounting for navigation calls.

The provider key is shared between DSH and CO2RR-clean and the provider exposes
only a rolling token window (about 1,000,000 tokens, HTTP 429 + ``Limit resets
at``).  Absolute provider-side remaining quota is not queryable, so this module
does two conservative things:

* bounds concurrent in-flight requests and reserves an estimate per request
  (prompt characters are a token upper-bound proxy) inside one process/job;
* records every real ``usage`` returned by the provider into a JSONL ledger
  and refuses the next call once an explicitly configured local cap is reached.

Provider 429/reset waiting itself lives in ``kb.llm.DeepSeekClient.chat`` so all
existing callers (build / labels / query) inherit it too.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class BudgetExceeded(RuntimeError):
    def __init__(self, message: str, snapshot: dict[str, Any] | None = None):
        super().__init__(message)
        self.snapshot = snapshot or {}


def _usage_from_inner(inner: Any, thread_id: int | None = None) -> int:
    """Best-effort total actual tokens recorded by the underlying client."""

    seen: set[int] = set()
    total = 0
    stack = [inner]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        events = getattr(obj, "usage_events", None)
        if isinstance(events, list):
            for ev in events:
                usage = ev.get("usage") if isinstance(ev, dict) else None
                if isinstance(usage, dict) and (
                    thread_id is None or int(ev.get("thread") or 0) == int(thread_id)
                ):
                    total += int(usage.get("total_tokens") or 0)
        for attr in ("inner", "deepseek", "claude_via_translation"):
            nxt = getattr(obj, attr, None)
            if nxt is not None and id(nxt) not in seen:
                stack.append(nxt)
    return total


class TokenBudget:
    """A small concurrency + usage budget shared by one orchestration run."""

    def __init__(
        self,
        *,
        limit_tokens: int | None = None,
        max_inflight: int = 3,
        ledger_path: str | Path | None = None,
        prompt_token_factor: float = 0.55,
        safety_margin_tokens: int = 8000,
    ) -> None:
        self.limit_tokens = int(limit_tokens) if limit_tokens is not None else None
        self.max_inflight = max(1, int(max_inflight))
        self.prompt_token_factor = max(0.1, float(prompt_token_factor))
        self.safety_margin_tokens = max(0, int(safety_margin_tokens))
        self._cond = threading.Condition(threading.RLock())
        self._inflight = 0
        self._reserved = 0
        self._actual_tokens = 0
        self._reserved_tokens = 0
        self._calls = 0
        self._blocked = 0
        self.ledger_path = Path(ledger_path) if ledger_path else None
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def set_max_inflight(self, value: int) -> None:
        """Allow the web form to choose per-request concurrency (default 10)."""
        with self._cond:
            self.max_inflight = max(1, min(100, int(value)))
            self._cond.notify_all()

    def estimate(self, prompt: str, max_tokens: int | None) -> int:
        return int(len(prompt or "") * self.prompt_token_factor) + int(max_tokens or 0)

    @contextmanager
    def slot(self, prompt: str, max_tokens: int | None) -> Iterator[None]:
        est = self.estimate(prompt, max_tokens)
        with self._cond:
            while self._inflight >= self.max_inflight:
                self._cond.wait(timeout=1.0)
            if self.limit_tokens is not None:
                if self._actual_tokens + self._reserved + est + self.safety_margin_tokens > self.limit_tokens:
                    self._blocked += 1
                    snap = self.snapshot()
                    raise BudgetExceeded(
                        "本地 token 预算不足，停止发起新请求；请缩小任务或重置预算。", snap
                    )
            self._inflight += 1
            self._reserved += est
            self._reserved_tokens += est
        try:
            yield
        finally:
            with self._cond:
                self._inflight -= 1
                self._reserved -= est
                self._cond.notify_all()

    def record(self, *, prompt: str, max_tokens: int | None, usage: dict[str, Any] | None) -> dict[str, Any]:
        usage = usage or {}
        total = int(usage.get("total_tokens") or 0)
        with self._cond:
            self._calls += 1
            self._actual_tokens += total
            snap = {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "call": self._calls,
                "usage": usage,
                "prompt_chars": len(prompt or ""),
                "max_tokens": max_tokens,
            }
            self._last_usage = usage
        if self.ledger_path is not None:
            try:
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return snap

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "started_at": self._started_at,
                "limit_tokens": self.limit_tokens,
                "max_inflight": self.max_inflight,
                "calls": self._calls,
                "actual_tokens": self._actual_tokens,
                "inflight": self._inflight,
                "reserved_estimate_tokens": self._reserved,
                "budget_blocked": self._blocked,
                "safety_margin_tokens": self.safety_margin_tokens,
            }


class BudgetedChatClient:
    """Wrap a chat client with a TokenBudget and record actual provider usage."""

    def __init__(self, inner: Any, budget: TokenBudget) -> None:
        self.inner = inner
        self.budget = budget
        self.model = str(getattr(inner, "model", "") or getattr(getattr(inner, "settings", None), "model", "") or "")

    def chat(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool = True) -> str:
        tid = threading.get_ident()
        before = _usage_from_inner(self.inner, tid)
        with self.budget.slot(prompt, max_tokens):
            text = self.inner.chat(prompt, max_tokens=max_tokens, json_mode=json_mode)
            after = _usage_from_inner(self.inner, tid)
        # The inner client records real usage events; the difference is this
        # call's usage when no other thread on the same client is active.
        delta = max(0, after - before)
        if delta:
            usage = {"total_tokens": delta, "estimated_from_inner_delta": True}
        else:
            usage = {}
        self.budget.record(prompt=prompt, max_tokens=max_tokens, usage=usage)
        return text


def env_budget(out_dir: str | Path, *, default_limit_tokens: int | None = None) -> TokenBudget:
    """Create a budget from env: CO2RR_TOKEN_WINDOW / CO2RR_MAX_INFLIGHT."""

    limit = os.environ.get("CO2RR_TOKEN_WINDOW")
    if limit is None:
        limit_tokens = default_limit_tokens
    else:
        limit_tokens = int(limit) if limit.strip() not in {"", "0", "none", "None"} else None
    return TokenBudget(
        limit_tokens=limit_tokens,
        max_inflight=int(os.environ.get("CO2RR_MAX_INFLIGHT", "10") or 10),
        ledger_path=Path(out_dir) / "usage" / "token_budget_ledger.jsonl",
    )
