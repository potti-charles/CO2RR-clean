from __future__ import annotations

import argparse
import json

from . import __version__
from .config import ROOT, load_settings
from .index import build_index
from .pipeline import ingest
from .search import print_results, search_index


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb",
        description="DeepSeek-first CO2RR Markdown chunk / label / index pipeline",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="调用 DeepSeek 切分、标注、抽事实并写入 out/docs"
    )
    ingest_parser.add_argument("--input", required=True, help="Markdown 文件或目录")
    ingest_parser.add_argument("--out", default=str(ROOT / "out"), help="输出目录")
    ingest_parser.add_argument("--model", default=None, help="默认 deepseek-flash")
    ingest_parser.add_argument("--base-url", default=None)
    ingest_parser.add_argument("--timeout", type=float, default=None)
    ingest_parser.add_argument("--max-tokens", type=int, default=None)
    ingest_parser.add_argument(
        "--max-chars-per-call",
        type=int,
        default=30000,
        help="每个 section prompt 的 block 总字符上限",
    )
    ingest_parser.add_argument("--limit", type=int, default=None, help="本次最多处理多少篇")
    ingest_parser.add_argument("--force", action="store_true", help="忽略已有成功结果，强制重跑")
    ingest_parser.add_argument(
        "--doc-id",
        default=None,
        help="仅单篇输入时显式指定 canonical doc_id（优先于文件名/ manifest）",
    )
    ingest_parser.add_argument(
        "--review-rounds",
        type=int,
        default=1,
        help="每批首轮抽取后的独立 LLM 复核轮数；0 表示关闭复核（默认 1）",
    )
    ingest_parser.set_defaults(func=_cmd_ingest)

    index_parser = subparsers.add_parser("index", help="从 out/docs 构建 SQLite + FTS5 索引")
    index_parser.add_argument("--out", default=str(ROOT / "out"), help="out 目录")
    index_parser.set_defaults(func=_cmd_index)

    search_parser = subparsers.add_parser("search", help="最小检索调试：FTS5 + facet 过滤")
    search_parser.add_argument("query", help="查询字符串")
    search_parser.add_argument("--out", default=str(ROOT / "out"), help="out 目录")
    search_parser.add_argument("--top", type=int, default=8)
    search_parser.add_argument("--stream", default=None, help="experimental/computational/review/background/bridge")
    search_parser.add_argument(
        "--facet",
        action="append",
        default=[],
        help="facet 过滤，例如 --facet device=MEA；可重复",
    )
    search_parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    search_parser.set_defaults(func=_cmd_search)

    from_pdf_parser = subparsers.add_parser(
        "from-pdf",
        help="一条命令：改进(PDF→Markdown) → 改进1 ingest(含LLM复核) → 自动 build_index",
    )
    from_pdf_parser.add_argument("--input", required=True, help="主文 PDF 或包含主文 PDF 的目录")
    from_pdf_parser.add_argument("--out", default=str(ROOT / "out"), help="改进1 输出目录")
    from_pdf_parser.add_argument(
        "--markdown-out",
        default=None,
        help="改进 Markdown 输出根目录（默认 <out>/converted/<doc_id>/）",
    )
    from_pdf_parser.add_argument("--si-dir", default=None, help="改进 的 SI 目录（默认按 改进 的规则自动寻找）")
    from_pdf_parser.add_argument("--doc-id", default=None, help="仅单篇输入时显式指定两个阶段共用的 canonical doc_id")
    from_pdf_parser.add_argument("--limit", type=int, default=None, help="本次最多转换多少篇主文")
    from_pdf_parser.add_argument("--page-dpi", type=int, default=None, help="改进 转换的 PDF 页面 DPI")
    from_pdf_parser.add_argument(
        "--conversion-max-tokens", type=int, default=None, help="改进 转换每个单元的输出上限（默认沿用 改进 配置）"
    )
    from_pdf_parser.add_argument("--max-tokens", type=int, default=None, help="改进1 抽取的输出上限（默认 8192）")
    from_pdf_parser.add_argument("--max-chars-per-call", type=int, default=30000)
    from_pdf_parser.add_argument(
        "--review-rounds", type=int, default=1, help="改进1 每批首轮抽取后的独立 LLM 复核轮数（默认 1）"
    )
    from_pdf_parser.add_argument("--model", default=None)
    from_pdf_parser.add_argument("--base-url", default=None)
    from_pdf_parser.add_argument("--no-index", action="store_true", help="完成后不自动 build_index")
    from_pdf_parser.set_defaults(func=_cmd_from_pdf)
    return parser


def _cmd_ingest(args: argparse.Namespace) -> None:
    settings = load_settings(
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
    )
    result = ingest(
        args.input,
        args.out,
        settings,
        limit=args.limit,
        force=args.force,
        max_chars_per_call=args.max_chars_per_call,
        doc_id=args.doc_id,
        review_rounds=args.review_rounds,
    )
    manifest = result["manifest"]
    print(
        f"\n完成：处理 {result['processed']}，成功 {result['made']}，"
        f"跳过 {result['skipped']}，失败 {result['failed']}"
    )
    print(
        f"documents={manifest['documents']} chunks={manifest['chunks']} "
        f"facts={manifest['facts']} issues={manifest['issues']}"
    )
    if manifest.get("issue_counts"):
        print("issue codes:", json.dumps(manifest["issue_counts"], ensure_ascii=False))
    if manifest.get("failed_documents"):
        print(f"失败文档见：{args.out}/failures 和 {args.out}/issues.jsonl")
    if manifest.get("archived"):
        print(f"已归档旧产物到 {args.out}/archive/：{len(manifest['archived'])} 个文件")
    if result["failed"]:
        # Batch/automation callers must be able to detect a partial failure.
        raise SystemExit(1)


def _cmd_index(args: argparse.Namespace) -> None:
    stats = build_index(args.out)
    print(
        f"索引完成：documents={stats['documents']} sections={stats['sections']} "
        f"chunks={stats['chunks']} facts={stats['facts']} issues={stats['issues']}"
    )
    print(f"database: {args.out}/index.sqlite")
    print(f"chunks:   {args.out}/chunks.jsonl")


def _cmd_search(args: argparse.Namespace) -> None:
    facets = []
    for item in args.facet:
        if "=" not in item:
            raise SystemExit(f"--facet 需要 field=value 格式：{item}")
        field, value = item.split("=", 1)
        facets.append((field, value))
    results = search_index(
        args.out,
        args.query,
        top=args.top,
        stream=args.stream,
        facets=facets,
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print_results(results)


def _cmd_from_pdf(args: argparse.Namespace) -> None:
    from .link import run_from_pdf

    try:
        result = run_from_pdf(
            args.input,
            args.out,
            markdown_out=args.markdown_out,
            si_dir=args.si_dir,
            doc_id=args.doc_id,
            limit=args.limit,
            model=args.model,
            base_url=args.base_url,
            page_dpi=args.page_dpi,
            conversion_max_tokens=args.conversion_max_tokens,
            ingest_max_tokens=args.max_tokens,
            review_rounds=args.review_rounds,
            max_chars_per_call=args.max_chars_per_call,
            build_index_after=not args.no_index,
        )
    except Exception as exc:
        print(f"[from-pdf 失败] {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    print("\n== 改进 → 改进1 完成汇总 ==")
    print(f"转换成功：{len(result['converted'])}；转换失败：{len(result['failed_conversions'])}")
    for item in result["failed_conversions"]:
        print(f"  [转换失败] {item['doc_id']}: {item['error']}")
    ingest_result = result.get("ingest")
    if ingest_result:
        print(
            f"改进1 ingest：处理 {ingest_result['processed']}，成功 {ingest_result['made']}，"
            f"跳过 {ingest_result['skipped']}，失败 {ingest_result['failed']}"
        )
    if result.get("index"):
        index_manifest = result["index"]
        print(
            f"索引：documents={index_manifest['documents']} chunks={index_manifest['chunks']} "
            f"index={index_manifest['database']}"
        )
    if result["failed_conversions"] or (ingest_result and ingest_result["failed"]):
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    args.func(args)
