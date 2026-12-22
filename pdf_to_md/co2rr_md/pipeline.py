"""Command line flow: scan -> package one paper -> one DeepSeek call -> .md."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from .config import PROJECT_DIR, Settings, load_settings
from .extract import PaperSpec, build_content_parts, scan_papers
from .llm import APIError, convert_paper
from .references import write_references_artifacts


PROMPT_PATH = PROJECT_DIR / "prompts" / "paper_to_markdown.txt"


def _strip_outer_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```") and lines[-1].strip() == "```":
            value = "\n".join(lines[1:-1]).strip()
    return value


def _describe(paper: PaperSpec) -> str:
    if not paper.si:
        return "SI：无"
    return "SI：" + "；".join(path.name for path in paper.si)


def _print_usage(usage: dict[str, Any]) -> None:
    if usage:
        print(
            "  token 使用："
            f"prompt={usage.get('prompt_tokens', '?')}, "
            f"completion={usage.get('completion_tokens', '?')}, "
            f"total={usage.get('total_tokens', '?')}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="用一次多模态 DeepSeek 调用，把一篇 CO2RR 文献（主文 + SI）转成 Markdown。"
    )
    parser.add_argument("--input", required=True, help="主文 PDF 所在文件夹，或单个主文 PDF。")
    parser.add_argument("--out", default="markdown_output", help="Markdown 输出目录。")
    parser.add_argument("--si-dir", default=None, help="SI 目录；默认使用输入目录下的 SI/。")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 篇。")
    parser.add_argument("--model", default=None, help="模型名；默认 DEEPSEEK_MODEL 或 deepseek-flash。")
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容接口地址。")
    parser.add_argument("--page-dpi", type=int, default=None, help="PDF 页面渲染 DPI；越低越省 token。")
    parser.add_argument("--max-tokens", type=int, default=None, help="单次回答的最大输出 token。")
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        print("--limit 必须大于 0。")
        return 2

    try:
        settings: Settings = load_settings(
            model=args.model,
            base_url=args.base_url,
            page_dpi=args.page_dpi,
            max_tokens=args.max_tokens,
        )
    except ValueError as exc:
        print(f"[配置错误] {exc}")
        return 2

    try:
        system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"[prompt 读取失败] {exc}")
        return 2

    try:
        scan = scan_papers(args.input, args.si_dir)
    except (OSError, ValueError) as exc:
        print(f"[输入错误] {exc}")
        return 2
    for warning in scan.warnings:
        print(f"[配对警告] {warning}")

    papers = scan.papers[: args.limit] if args.limit else scan.papers
    if not papers:
        print("没有找到主文 PDF。")
        return 1

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"输入：{args.input}\n"
        f"主文：{len(papers)} 篇；SI 目录：{scan.si_dir or '未找到'}；"
        f"模型：{settings.model}；页面 DPI：{settings.page_dpi}"
    )

    failures = 0
    for index, paper in enumerate(papers, start=1):
        print(f"\n[{index}/{len(papers)}] {paper.main.name}")
        print(f"  {_describe(paper)}")
        try:
            content = build_content_parts(paper, settings.page_dpi)
            image_count = sum(1 for part in content if part.get("type") == "image_url")
            print(f"  打包完成：{image_count} 张图像，{len(content)} 个消息片段；开始调用模型（单次）。")
            markdown, finish_reason, usage = convert_paper(settings, system_prompt, content)
        except (APIError, OSError, ValueError, RuntimeError) as exc:
            failures += 1
            print(f"  [失败] {exc}")
            continue

        markdown = _strip_outer_fence(markdown)
        if not markdown:
            failures += 1
            print("  [失败] 模型返回空 Markdown。")
            continue
        output_path = out_dir / f"{paper.main.stem}.md"
        output_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
        print(f"  已写出：{output_path}")
        try:
            refs = write_references_artifacts(
                paper.main, out_dir, doc_id=paper.main.stem, stem=f"{paper.main.stem}.references"
            )
            print(f"  参考文献（仅溯源用，不进入 AI）：status={refs.get('status')} entries={refs.get('entry_count')}")
        except Exception as exc:  # bibliography is auxiliary; keep the converted markdown
            print(f"  [警告] 参考文献提取失败（不影响正文转换）：{exc}")
        if finish_reason == "length":
            print("  [警告] finish_reason=length，输出可能被 max_tokens 截断。")
        _print_usage(usage)

    print(f"\n完成：{len(papers) - failures}/{len(papers)} 成功；输出目录：{out_dir}")
    return 1 if failures else 0
