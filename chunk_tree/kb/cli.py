from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import __version__
from .config import ROOT, load_settings
from .index import build_index
from .metadata import canonical_from_source_path
from .pipeline import ingest, sanitize_doc_id
from .search import print_results, search_index
from .tree import write_tree_artifact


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

    tree_parser = subparsers.add_parser(
        "tree", help="不调用 LLM，只把主文建成共享章节树产物 out/trees/<doc_id>.json（导航读取它）"
    )
    tree_parser.add_argument("--input", required=True, help="主文 Markdown，或含 units/main.md 的转化 run 目录")
    tree_parser.add_argument("--out", default=str(ROOT / "out"), help="切块层输出目录（树写到 <out>/trees/）")
    tree_parser.add_argument("--doc-id", default=None, help="仅单篇时显式指定 doc_id")
    tree_parser.add_argument("--force", action="store_true", help="即使哈希和代码版本未变也重建")
    tree_parser.set_defaults(func=_cmd_tree)

    from_pdf_parser = subparsers.add_parser(
        "from-pdf",
        help="一条命令：pdf_to_md(PDF→Markdown) → chunk_tree ingest(含LLM复核) → 自动 build_index",
    )
    from_pdf_parser.add_argument("--input", required=True, help="主文 PDF 或包含主文 PDF 的目录")
    from_pdf_parser.add_argument("--out", default=str(ROOT / "out"), help="chunk_tree输出目录")
    from_pdf_parser.add_argument(
        "--markdown-out",
        default=None,
        help="pdf_to_md 的 Markdown 输出根目录（默认 <out>/converted/<doc_id>/）",
    )
    from_pdf_parser.add_argument("--si-dir", default=None, help="pdf_to_md 的 SI 目录（默认按其规则自动寻找）")
    from_pdf_parser.add_argument("--doc-id", default=None, help="仅单篇输入时显式指定两个阶段共用的 canonical doc_id")
    from_pdf_parser.add_argument("--limit", type=int, default=None, help="本次最多转换多少篇主文")
    from_pdf_parser.add_argument("--page-dpi", type=int, default=None, help="pdf_to_md 转换的 PDF 页面 DPI")
    from_pdf_parser.add_argument(
        "--conversion-max-tokens", type=int, default=None, help="pdf_to_md 转换每个单元的输出上限（默认沿用其配置）"
    )
    from_pdf_parser.add_argument("--max-tokens", type=int, default=None, help="chunk_tree抽取的输出上限（默认 8192）")
    from_pdf_parser.add_argument("--max-chars-per-call", type=int, default=30000)
    from_pdf_parser.add_argument(
        "--review-rounds", type=int, default=1, help="chunk_tree每批首轮抽取后的独立 LLM 复核轮数（默认 1）"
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


def _tree_input(input_value: str) -> Path:
    path = Path(input_value).expanduser().resolve()
    if path.is_dir():
        for candidate in (path / "units" / "main.md", path / "main.md"):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"目录里没有 units/main.md 或 main.md：{path}；共享主文树只从主文单位构建"
        )
    if not path.is_file():
        raise FileNotFoundError(f"输入不存在：{path}")
    if path.suffix.lower() != ".md":
        raise ValueError(f"输入不是 Markdown：{path}")
    return path


def _tree_doc_id(main_path: Path, explicit: str | None) -> str:
    if explicit:
        return sanitize_doc_id(explicit)
    for base in (main_path.parent, main_path.parent.parent):
        manifest_path = base / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("doc_id"):
                return sanitize_doc_id(str(manifest["doc_id"]))
    return sanitize_doc_id(main_path.stem)


def _tree_traceability(main_path: Path) -> dict[str, Any] | None:
    """Load traceability-only references produced by the PDF conversion."""

    candidates: list[Path] = []
    for base in (main_path.parent, main_path.parent.parent):
        manifest_path = base / "run_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            for key in ("references_json",):
                value = (manifest.get("outputs") or {}).get(key)
                if value:
                    candidates.append(Path(str(value)).expanduser())
        candidates.extend([base / "references.json", base / f"{main_path.stem}.references.json"])
    seen: set[Path] = set()
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else candidate.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        return {
            "kind": "references",
            "visibility": "user_trace_only",
            "note": "参考文献仅供用户溯源；不进入 AI 摘要、节点 gist、检索或回答提示词。",
            "references": data,
        }
    return None


def _cmd_tree(args: argparse.Namespace) -> None:
    main_path = _tree_input(args.input)
    doc_id = _tree_doc_id(main_path, args.doc_id)
    tree_dir = Path(args.out).expanduser().resolve() / "trees"
    traceability = _tree_traceability(main_path)
    canonical = canonical_from_source_path(main_path)
    artifact, target, written = write_tree_artifact(
        tree_dir, doc_id, main_path, force=args.force, traceability=traceability, canonical=canonical
    )
    state = "written" if written else "skip (unchanged)"
    refs = ((artifact.get("traceability") or {}).get("references") or {})
    print(
        f"[{state}] {doc_id} -> {target}  nodes={len(artifact['tree']['nodes'])} "
        f"blocks={len(artifact['blocks'])} references={refs.get('entry_count', 0)} "
        f"({refs.get('status', 'none')}; trace-only) doi={artifact['meta'].get('doi', '') or '-'}"
    )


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

    print("\n== pdf_to_md → chunk_tree 完成汇总 ==")
    print(f"转换成功：{len(result['converted'])}；转换失败：{len(result['failed_conversions'])}")
    for item in result["failed_conversions"]:
        print(f"  [转换失败] {item['doc_id']}: {item['error']}")
    ingest_result = result.get("ingest")
    if ingest_result:
        print(
            f"chunk_tree ingest：处理 {ingest_result['processed']}，成功 {ingest_result['made']}，"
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
