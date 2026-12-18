from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import config, extract, library, markdown, prompts, query, search, store
from .llm import LLMError, build_client


def _cmd_import_library(args: argparse.Namespace) -> int:
    connection = store.connect(args.db)
    store.init_db(connection)
    count = library.import_research_library(connection, args.library_db)
    store.set_meta(connection, "library_source", str(Path(args.library_db).resolve()))
    print(f"导入研究论文快照：{count} 篇 -> {args.db}")
    return 0


def _cmd_convert_reviews(args: argparse.Namespace) -> int:
    from .convert import convert_review_pdfs

    stats = convert_review_pdfs(
        args.input,
        args.out,
        si_dir=args.si_dir,
        limit=args.limit,
        model=args.model,
        base_url=args.base_url,
        page_dpi=args.page_dpi,
        max_tokens=args.max_tokens,
        prompt_path=args.prompt,
        verbose=not args.quiet,
    )
    print(
        f"完成：{stats['success']}/{stats['total']} 成功；"
        f"输出目录：{stats['output_dir']}"
    )
    return 1 if stats["failed"] else 0


def _pending_reviews(args: argparse.Namespace) -> list[markdown.ParsedReview]:
    paths = markdown.iter_markdown_files(args.reviews)
    if args.limit is not None:
        paths = paths[: max(0, int(args.limit))]
    pending: list[markdown.ParsedReview] = []
    connection = store.connect(args.out)
    store.init_db(connection)
    try:
        for path in paths:
            parsed = markdown.parse_review_file(path)
            previous = store.get_review_source_hash(connection, parsed.review_id)
            if not args.force and previous == parsed.source_sha256:
                print(f"跳过（源文件未变化）：{path} [{parsed.review_id}]")
                continue
            pending.append(parsed)
    finally:
        connection.close()
    return pending


def _cmd_build(args: argparse.Namespace) -> int:
    connection = store.connect(args.out)
    store.init_db(connection)
    try:
        if args.library_db:
            library_count = library.import_research_library(
                connection, args.library_db
            )
            store.set_meta(
                connection, "library_source", str(Path(args.library_db).resolve())
            )
            print(f"导入研究论文快照：{library_count} 篇")
        else:
            print("未提供 --library-db：只生成综述知识卡，不建立研究论文链接。")

        pending = _pending_reviews(args)
        if not pending:
            print("没有需要处理的综述。")
            print("tables:", json.dumps(store.counts(connection), ensure_ascii=False))
            return 0

        client, settings = build_client(
            model=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
        )
        model_name = settings.model
        prompt_ver = prompts.prompt_version(model_name)
        store.set_meta(connection, "prompt_version", prompt_ver)
        store.set_meta(connection, "model", model_name)

        for parsed in pending:
            print(f"\n处理综述：{parsed.title} [{parsed.review_id}]")
            cards, links, issues, stats = extract.extract_review(
                connection,
                parsed,
                client,
                model=model_name,
                prompt_version=prompt_ver,
                max_chars_per_call=args.max_chars_per_call,
                max_candidates=args.max_candidates,
                max_cards=args.max_cards,
                max_links=args.max_links,
                min_section_chars=args.min_section_chars,
                verbose=args.verbose,
            )
            store.save_review(
                connection,
                parsed,
                cards=cards,
                links=links,
                issues=issues,
                model=model_name,
                prompt_version=prompt_ver,
            )
            print(
                f"完成：cards={len(cards)} links={len(links)} issues={len(issues)} "
                f"llm_calls={stats.get('llm_calls', 0)}"
            )
        print("tables:", json.dumps(store.counts(connection), ensure_ascii=False))
        return 0
    finally:
        connection.close()


def _load_connection(db_path: str) -> Any:
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到索引数据库：{path}")
    connection = store.connect(path)
    store.init_db(connection)
    return connection


def _cmd_query(args: argparse.Namespace) -> int:
    connection = _load_connection(args.db)
    try:
        result = query.combined_search(
            connection,
            args.text,
            top=args.top,
            max_cards=args.max_cards,
            max_links=args.max_links,
        )
    finally:
        connection.close()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(query.render_query_result(result))
    return 0


def _cmd_attach(args: argparse.Namespace) -> int:
    connection = _load_connection(args.db)
    try:
        knowledge = search.attach_review_knowledge(
            connection,
            doc_ids=args.doc_id or (),
            dois=args.doi or (),
            query=args.query or "",
            max_cards=args.max_cards,
            max_links=args.max_links,
        )
    finally:
        connection.close()
    if args.json:
        print(json.dumps(knowledge, ensure_ascii=False, indent=2))
    else:
        print(query.render_attach_result(knowledge))
    return 0


def _cmd_review_search(args: argparse.Namespace) -> int:
    connection = _load_connection(args.db)
    try:
        cards = search.search_review_cards(
            connection, args.text, limit=args.top
        )
    finally:
        connection.close()
    if args.json:
        print(json.dumps(cards, ensure_ascii=False, indent=2))
    else:
        print(query.render_cards(cards))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    connection = _load_connection(args.db)
    try:
        data = {
            "db": str(Path(args.db).resolve()),
            "tables": store.counts(connection),
            "library_source": store.get_meta(connection, "library_source"),
            "model": store.get_meta(connection, "model"),
            "prompt_version": store.get_meta(connection, "prompt_version"),
        }
    finally:
        connection.close()
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review_kb",
        description="CO2RR 综述知识层：综述知识卡 + 库内研究论文链接 + 检索附加接口",
    )
    parser.add_argument("--version", action="version", version=config.PIPELINE_VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build",
        help="处理综述 Markdown，构建综述知识层（会调用 DeepSeek）",
    )
    build_parser.add_argument(
        "--reviews", required=True, help="综述 Markdown 文件或目录（只能放综述/perspective）"
    )
    build_parser.add_argument(
        "--library-db",
        default=None,
        help="现有 数据库/co2rr_db 生成的 SQLite，用来解析库内研究论文",
    )
    build_parser.add_argument(
        "--out",
        default=str(config.DEFAULT_DB_PATH),
        help=f"输出索引 SQLite，默认 {config.DEFAULT_DB_PATH}",
    )
    build_parser.add_argument("--model", default=None, help="默认 deepseek-flash")
    build_parser.add_argument("--base-url", default=None)
    build_parser.add_argument("--timeout", type=float, default=None)
    build_parser.add_argument("--max-tokens", type=int, default=None)
    build_parser.add_argument("--max-chars-per-call", type=int, default=30000)
    build_parser.add_argument("--max-candidates", type=int, default=12)
    build_parser.add_argument("--max-cards", type=int, default=12)
    build_parser.add_argument("--max-links", type=int, default=100)
    build_parser.add_argument("--min-section-chars", type=int, default=200)
    build_parser.add_argument("--limit", type=int, default=None)
    build_parser.add_argument("--force", action="store_true", help="忽略相同源文件的缓存")
    build_parser.add_argument("--verbose", action="store_true")
    build_parser.set_defaults(func=_cmd_build)

    import_parser = subparsers.add_parser(
        "import-library",
        help="只刷新研究论文元数据快照（不调用 API）",
    )
    import_parser.add_argument("--db", required=True)
    import_parser.add_argument("--library-db", required=True)
    import_parser.set_defaults(func=_cmd_import_library)

    convert_parser = subparsers.add_parser(
        "convert-reviews",
        help="用综述专用 prompt 把 PDF 转成保留 References 的 Markdown（会调用 DeepSeek）",
    )
    convert_parser.add_argument(
        "--input", required=True, help="综述 PDF 文件或目录（主文）"
    )
    convert_parser.add_argument(
        "--out",
        default=str(config.INDEX_DIR / "out" / "review_md"),
        help="输出 Markdown 目录",
    )
    convert_parser.add_argument("--si-dir", default=None, help="SI 目录")
    convert_parser.add_argument("--limit", type=int, default=None)
    convert_parser.add_argument("--model", default=None, help="默认 deepseek-flash")
    convert_parser.add_argument("--base-url", default=None)
    convert_parser.add_argument("--page-dpi", type=int, default=None)
    convert_parser.add_argument("--max-tokens", type=int, default=None)
    convert_parser.add_argument(
        "--prompt",
        default=str(config.PROMPTS_DIR / "review_to_markdown.txt"),
        help="综述转 Markdown 的提示词",
    )
    convert_parser.add_argument("--quiet", action="store_true")
    convert_parser.set_defaults(func=_cmd_convert_reviews)

    query_parser = subparsers.add_parser(
        "query",
        help="演示检索：先查研究论文快照，再附加综述知识（不调用 API）",
    )
    query_parser.add_argument("--db", required=True)
    query_parser.add_argument("--text", required=True)
    query_parser.add_argument("--top", type=int, default=5)
    query_parser.add_argument("--max-cards", type=int, default=3)
    query_parser.add_argument("--max-links", type=int, default=6)
    query_parser.add_argument("--json", action="store_true")
    query_parser.set_defaults(func=_cmd_query)

    attach_parser = subparsers.add_parser(
        "attach",
        help="给定研究论文 doc_id/DOI，返回相关综述知识（不调用 API）",
    )
    attach_parser.add_argument("--db", required=True)
    attach_parser.add_argument("--doc-id", action="append", default=[])
    attach_parser.add_argument("--doi", action="append", default=[])
    attach_parser.add_argument("--query", default="")
    attach_parser.add_argument("--max-cards", type=int, default=3)
    attach_parser.add_argument("--max-links", type=int, default=6)
    attach_parser.add_argument("--json", action="store_true")
    attach_parser.set_defaults(func=_cmd_attach)

    review_search = subparsers.add_parser(
        "review-search",
        help="直接检索综述知识卡（不调用 API）",
    )
    review_search.add_argument("--db", required=True)
    review_search.add_argument("--text", required=True)
    review_search.add_argument("--top", type=int, default=5)
    review_search.add_argument("--json", action="store_true")
    review_search.set_defaults(func=_cmd_review_search)

    stats_parser = subparsers.add_parser("stats", help="查看索引统计")
    stats_parser.add_argument("--db", default=str(config.DEFAULT_DB_PATH))
    stats_parser.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (LLMError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
