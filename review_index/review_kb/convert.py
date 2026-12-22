"""综述专用 PDF -> Markdown 入口。

复用 pdf_to_md/co2rr_md 的扫描、PDF/DOCX 打包和 DeepSeek 调用，只替换 prompt。
研究论文仍然使用 pdf_to_md/prompts/paper_to_markdown.txt，不需要改它。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from . import config


def _load_improvement_modules() -> tuple[Any, Any, Any, Any, Any]:
    improvement = str(config.IMPROVEMENT_DIR)
    if improvement not in sys.path:
        sys.path.insert(0, improvement)
    from co2rr_md.config import load_settings
    from co2rr_md.extract import build_content_parts, scan_papers
    from co2rr_md.llm import APIError, convert_paper

    return load_settings, scan_papers, build_content_parts, convert_paper, APIError


def strip_outer_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```") and lines[-1].strip() == "```":
            value = "\n".join(lines[1:-1]).strip()
    return value


def _describe(paper: Any) -> str:
    if not getattr(paper, "si", None):
        return "SI：无"
    return "SI：" + "；".join(Path(path).name for path in paper.si)


def convert_review_pdfs(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    si_dir: str | None = None,
    limit: int | None = None,
    model: str | None = None,
    base_url: str | None = None,
    page_dpi: int | None = None,
    max_tokens: int | None = None,
    prompt_path: str | Path | None = None,
    settings: Any | None = None,
    scan_fn: Callable[..., Any] | None = None,
    build_fn: Callable[..., Any] | None = None,
    convert_fn: Callable[..., Any] | None = None,
    api_error_type: type[BaseException] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """用综述专用 prompt 把 PDF 目录转成保留 References 的 Markdown。"""

    if limit is not None and limit <= 0:
        raise ValueError("--limit 必须大于 0")
    prompt_file = Path(
        prompt_path or (config.PROMPTS_DIR / "review_to_markdown.txt")
    ).expanduser().resolve()
    if not prompt_file.is_file():
        raise FileNotFoundError(f"找不到综述转换提示词：{prompt_file}")

    load_settings_fn = scan_papers = build_content_parts = convert_paper = None
    error_type: type[BaseException] = RuntimeError
    if scan_fn is None or build_fn is None or convert_fn is None or settings is None:
        (
            load_settings_fn,
            scan_papers,
            build_content_parts,
            convert_paper,
            api_error_type,
        ) = _load_improvement_modules()
        error_type = api_error_type or RuntimeError
    if scan_fn is None:
        scan_fn = scan_papers
    if build_fn is None:
        build_fn = build_content_parts
    if convert_fn is None:
        convert_fn = convert_paper
    if settings is None:
        settings = load_settings_fn(
            model=model,
            base_url=base_url,
            page_dpi=page_dpi,
            max_tokens=max_tokens,
        )
    if api_error_type is not None:
        error_type = api_error_type

    system_prompt = prompt_file.read_text(encoding="utf-8")
    scan = scan_fn(input_path, si_dir)
    papers = list(scan.papers)
    if limit:
        papers = papers[:limit]
    if not papers:
        return {
            "total": 0,
            "success": 0,
            "failed": 0,
            "output_dir": str(Path(out_dir).expanduser().resolve()),
            "warnings": list(scan.warnings),
        }

    output_dir = Path(out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for warning in scan.warnings:
        if verbose:
            print(f"[配对警告] {warning}")
    if verbose:
        print(
            f"输入：{input_path}\n"
            f"主文：{len(papers)} 篇；SI 目录：{scan.si_dir or '未找到'}；"
            f"模型：{getattr(settings, 'model', '?')}；"
            f"页面 DPI：{getattr(settings, 'page_dpi', '?')}\n"
            f"提示词：{prompt_file}"
        )

    failures = 0
    for index, paper in enumerate(papers, start=1):
        if verbose:
            print(f"\n[{index}/{len(papers)}] {Path(paper.main).name}")
            print(f"  {_describe(paper)}")
        try:
            content = build_fn(paper, settings.page_dpi)
            markdown, finish_reason, usage = convert_fn(
                settings, system_prompt, content
            )
            markdown = strip_outer_fence(str(markdown or ""))
            if not markdown:
                raise ValueError("模型返回空 Markdown")
        except (error_type, OSError, ValueError, RuntimeError) as exc:
            failures += 1
            if verbose:
                print(f"  [失败] {exc}")
            continue
        output_path = output_dir / f"{Path(paper.main).stem}.md"
        output_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
        if verbose:
            print(f"  已写出：{output_path}")
            if finish_reason == "length":
                print("  [警告] finish_reason=length，输出可能被截断。")
            if usage:
                print(
                    "  token 使用："
                    f"prompt={usage.get('prompt_tokens', '?')}, "
                    f"completion={usage.get('completion_tokens', '?')}, "
                    f"total={usage.get('total_tokens', '?')}"
                )

    return {
        "total": len(papers),
        "success": len(papers) - failures,
        "failed": failures,
        "output_dir": str(output_dir),
        "warnings": list(scan.warnings),
    }


__all__ = ["convert_review_pdfs", "strip_outer_fence"]
