#!/usr/bin/env python
"""Local-only CO2RR Q&A web page.

Run from anywhere:

    ..\\.venv\\Scripts\\python.exe -X utf8 webapp.py
    # open http://127.0.0.1:7865 in Edge

The server is a thin FastAPI wrapper around the navigation core:
question -> query gate -> single-pass need parse -> positive-tag coarse filter
-> guidance semantic screen -> synthesis from all relevant guidance ->
on-demand backtracking -> revision.  Chapter-tree evidence is used on demand
and for an explicit single-paper follow-up.  No LLM reviewer is called.
It binds to 127.0.0.1 by default.  No old root app.py code is used.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Literal

NAV_ROOT = Path(__file__).resolve().parent
if str(NAV_ROOT) not in sys.path:
    sys.path.insert(0, str(NAV_ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from nav.bridge import load_nav_settings, make_deepseek_client  # noqa: E402
from nav.budget import BudgetedChatClient, env_budget  # noqa: E402
from nav.cli import _out_path  # noqa: E402
from nav.config import DEFAULT_OUT  # noqa: E402
from nav.llm import CachedChatClient  # noqa: E402
from nav.qa import ask_library_semantic  # noqa: E402
from nav.query import follow_up  # noqa: E402
from nav.semantic_flow import parse_user_label_filters, user_label_options  # noqa: E402
from nav.store import load_doc  # noqa: E402


WEB_DIR = NAV_ROOT / "web"


class HistoryTurn(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=12000)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    page: int = Field(1, ge=1, le=500)
    page_size: int = Field(10, ge=1, le=50)
    top: int | None = Field(None, ge=1, le=50, description="已弃用的 page_size 别名，仅为旧调用兼容")
    mode: Literal["deepseek", "hybrid"] = "deepseek"
    hint: str = Field("", max_length=1000, description="可选检索指引（中文）")
    labels: list[str] = Field(default_factory=list, max_length=30,
                              description="用户手选的硬筛 label（axis=value），可多选，和解析 label 取并集")
    workers: int | None = Field(None, ge=1, le=50, description="本轮并发的语义筛选 worker 数；不填默认 10")
    history: list[HistoryTurn] = Field(default_factory=list, max_length=1,
                                       description="可选的上一轮问答；只使用最近一轮作为对话上下文")


class FollowRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=300)
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["deepseek", "hybrid"] = "deepseek"


class WebState:
    """Lazy DeepSeek/hybrid clients + cache shared by all requests in this process."""

    def __init__(
        self,
        out_dir: Path,
        client: Any | None = None,
        *,
        auto_label: bool = False,
        hybrid_client: Any | None = None,
        claude_model: str | None = None,
    ) -> None:
        self.out_dir = out_dir
        self._client = client
        self._hybrid_client = hybrid_client
        self.model = str(getattr(client, "model", "") or "")
        # 2026-12-19: Paratera's AWS-Claude-Sonnet-5.5 group returned HTTP 503
        # "No available channel"; the same-key Claude-Sonnet-5.5 was verified
        # through the translation gateway.  Override with CO2RR_CLAUDE_MODEL.
        self.claude_model = claude_model or os.getenv("CO2RR_CLAUDE_MODEL", "Claude-Sonnet-5.5").strip()
        self._lock = threading.RLock()
        self.auto_label = auto_label
        # One shared process budget: controls in-flight LLM calls; optional
        # CO2RR_TOKEN_WINDOW env adds a hard actual-token ceiling.
        self.budget = env_budget(self.out_dir)

    def client(self, mode: str = "deepseek") -> Any:
        if mode == "hybrid":
            return self.hybrid_client()
        return self.deepseek_client()

    def deepseek_client(self) -> Any:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    settings = load_nav_settings()
                    os.environ.setdefault(
                        "CO2RR_USAGE_JSONL",
                        str(self.out_dir / "usage" / "nav_api_usage.jsonl"),
                    )
                    inner = make_deepseek_client(settings)
                    self._client = CachedChatClient(
                        inner, self.out_dir / "cache" / "llm", model=settings.model
                    )
                    self.model = settings.model
        return self._client

    def hybrid_client(self) -> Any:
        if self._hybrid_client is None:
            with self._lock:
                if self._hybrid_client is None:
                    from nav.language_gateway import build_hybrid_client

                    deepseek = self.deepseek_client()
                    claude_settings = load_nav_settings(model=self.claude_model)
                    self._hybrid_client = build_hybrid_client(
                        deepseek,
                        claude_settings,
                        self.out_dir / "cache" / "llm",
                    )
        return self._hybrid_client


def create_app(
    out_dir: str | Path | None = None,
    client: Any | None = None,
    *,
    auto_label: bool = False,
    hybrid_client: Any | None = None,
    claude_model: str | None = None,
) -> FastAPI:
    out = Path(out_dir).expanduser().resolve() if out_dir else Path(DEFAULT_OUT).expanduser().resolve()
    state = WebState(
        out, client, auto_label=auto_label, hybrid_client=hybrid_client, claude_model=claude_model
    )
    app = FastAPI(title="CO2RR 文献问答 · 本地版", version="0.1.0")
    app.state.web = state

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docs = sorted((out / "docs").glob("*.json")) if (out / "docs").is_dir() else []
        return {
            "ok": True,
            "out_dir": str(out),
            "docs": len(docs),
            "model": state.model or "(first request loads settings)",
            "claude_model": state.claude_model,
            "modes": ["deepseek", "hybrid"],
            "has_index": (out / "index.sqlite").is_file(),
        }

    @app.get("/api/label_options")
    def label_options() -> dict[str, Any]:
        """Selectable hard-filter label options for the ask form (no API call)."""
        return user_label_options()

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="问题不能为空")
        page_size = request.page_size
        if (
            "top" in request.model_fields_set
            and "page_size" not in request.model_fields_set
            and request.top is not None
        ):
            page_size = request.top
        needed = request.page * page_size
        if needed > 2000:
            raise HTTPException(status_code=400, detail="最多查看前 2000 条结果")
        workers = int(request.workers or os.environ.get("CO2RR_MAX_INFLIGHT", "10") or 10)
        state.budget.set_max_inflight(workers)
        try:
            manual_filters = parse_user_label_filters(request.labels)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        client = state.client(request.mode)
        hint = request.hint.strip()
        try:
            budgeted = BudgetedChatClient(client, state.budget)
            payload = ask_library_semantic(
                out,
                query,
                client=budgeted,
                hint=hint,
                budget=state.budget,
                history=[{"query": h.query, "answer": h.answer} for h in request.history],
                extra_label_filters=manual_filters,
                screen_max_workers=state.budget.max_inflight,
                screen_batch_chars=48000,
                screen_max_docs=24,
            )
            payload["mode"] = request.mode
            payload["workers"] = workers
            if hint:
                payload["hint"] = hint
            all_results = payload.get("results") or []
            total = len(all_results)
            pages = (total + page_size - 1) // page_size if total else 0
            if total and request.page > pages:
                raise HTTPException(status_code=400, detail=f"页码超出：共 {pages} 页")
            start = (request.page - 1) * page_size
            payload["results"] = all_results[start : start + page_size]
            payload["paging"] = {
                "page": request.page,
                "page_size": page_size,
                "total": total,
                "pages": pages,
                "start": start,
            }
            return payload
        except HTTPException:
            raise
        except Exception as exc:  # local single-team tool: return a readable error to the page
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/follow")
    def follow(request: FollowRequest) -> dict[str, Any]:
        query = request.query.strip()
        doc_id = request.doc_id.strip()
        if not query:
            raise HTTPException(status_code=400, detail="追问不能为空")
        try:
            budgeted = BudgetedChatClient(state.client(request.mode), state.budget)
            return follow_up(out, doc_id, query, client=budgeted, review_rounds=0)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/references")
    def references(doc_id: str) -> dict[str, Any]:
        """Return traceability-only bibliography; never used by search/answer."""

        doc_id = doc_id.strip()
        if not doc_id:
            raise HTTPException(status_code=400, detail="doc_id 不能为空")
        try:
            doc = load_doc(out, doc_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"{type(exc).__name__}: {exc}") from exc
        trace = doc.get("traceability") or {}
        refs = trace.get("references") if isinstance(trace, dict) else None
        if not isinstance(refs, dict):
            return {
                "doc_id": doc_id,
                "available": False,
                "traceability_only": True,
                "note": "该文档没有保存参考文献溯源信息。",
                "entries": [],
                "entry_count": 0,
            }
        return {
            "doc_id": doc_id,
            "available": True,
            "traceability_only": True,
            "status": refs.get("status") or "",
            "entry_count": int(refs.get("entry_count") or len(refs.get("entries") or [])),
            "heading": refs.get("heading"),
            "heading_page": refs.get("heading_page"),
            "entries": refs.get("entries") or [],
            "raw_text": refs.get("raw_text") or "",
            "warnings": refs.get("warnings") or [],
            "source_pdf": refs.get("source_pdf") or "",
            "source_sha256": refs.get("source_sha256") or "",
            "note": trace.get("note") or "参考文献仅供用户溯源，不进入 AI 摘要、检索或回答。",
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/favicon.ico")
    def favicon() -> FileResponse:
        return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


def _open_when_ready(url: str) -> None:
    def worker() -> None:
        time.sleep(1.5)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=worker, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CO2RR 文献问答 · 本地网页（默认只监听 127.0.0.1）")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="导航输出目录（默认 navigation/out）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址；本地用默认，穿网时再由隧道转发到它")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--open", action="store_true", help="启动后用默认浏览器打开本地页面")
    parser.add_argument(
        "--auto-label", action="store_true",
        help="可选（仅小库调试）：查询时按 need 为全部导航文档生成/复用 label；固定 label 入库/建 index 后不要开",
    )
    args = parser.parse_args(argv)

    import uvicorn

    out = _out_path(args.out)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[CO2RR 本地问答] {url}   out={out}   (Ctrl+C 停止)")
    if args.open:
        _open_when_ready(url)
    uvicorn.run(create_app(out, auto_label=args.auto_label), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
