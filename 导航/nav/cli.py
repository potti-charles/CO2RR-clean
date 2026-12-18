from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bridge import load_nav_settings, make_deepseek_client
from .build import build_documents
from .config import DEFAULT_OUT
from .index import build_index, parse_label_filters
from .llm import CachedChatClient
from .query import follow_up, initial_search, load_doc
from .textseg import discover_inputs


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nav",
        description="CO2RR 指导性摘要导航：label 预留 → 摘要初检 → 章节树追问",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="用 DeepSeek 生成指导性摘要/节点浓缩并建索引")
    build.add_argument(
        "--input", action="append", required=True, metavar="PATH",
        help="主文 .md；或含 units/main.md 的 run 目录；或顶层主文 md 的目录。可重复。",
    )
    build.add_argument("--out", default=str(DEFAULT_OUT), help="导航输出目录（默认 导航/out）")
    build.add_argument("--doc-id", default=None, help="单篇输入时显式指定 doc_id")
    build.add_argument("--limit", type=int, default=None, help="本次最多 build 多少篇")
    build.add_argument("--force", action="store_true", help="忽略已有成功缓存，强制重建")
    build.add_argument("--model", default=None, help="默认 deepseek-flash（沿用 改进1 配置）")
    build.add_argument("--base-url", default=None)
    build.add_argument("--timeout", type=float, default=None)
    build.add_argument("--max-tokens", type=int, default=None, help="单次模型调用输出上限；默认沿用 改进1 配置")
    build.add_argument("--max-chars", type=int, default=260000, help="直接送全文的字符上限；超过则分段笔记后合并")
    build.set_defaults(func=_cmd_build)

    index = sub.add_parser("index", help="从 out/docs 重建 SQLite + FTS5 索引")
    index.add_argument("--out", default=str(DEFAULT_OUT))
    index.set_defaults(func=_cmd_index)

    search = sub.add_parser("search", help="指导性摘要初检（可选明确 label 硬过滤）")
    search.add_argument("query")
    search.add_argument("--out", default=str(DEFAULT_OUT))
    search.add_argument("--top", type=int, default=5)
    search.add_argument(
        "--label", action="append", default=[], metavar="KEY=VALUE",
        help="明确 label 硬过滤；标签文件是 out/labels/<doc_id>.json；可重复",
    )
    search.add_argument("--no-expand", action="store_true", help="不调用 DeepSeek 做查询同义扩展")
    search.add_argument("--model", default=None)
    search.add_argument("--base-url", default=None)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=_cmd_search)

    follow = sub.add_parser("follow", help="用户追问：在选中论文的章节树里路由并回原子 block 回答")
    follow.add_argument("query")
    follow.add_argument("--doc-id", required=True)
    follow.add_argument("--out", default=str(DEFAULT_OUT))
    follow.add_argument("--max-nodes", type=int, default=3, help="最多选多少个章节节点")
    follow.add_argument("--max-evidence-chars", type=int, default=48000)
    follow.add_argument("--model", default=None)
    follow.add_argument("--base-url", default=None)
    follow.add_argument("--json", action="store_true")
    follow.set_defaults(func=_cmd_follow)

    outline = sub.add_parser("outline", help="查看某篇论文的章节树、节点浓缩与 block 数（不调用 API）")
    outline.add_argument("--doc-id", required=True)
    outline.add_argument("--out", default=str(DEFAULT_OUT))
    outline.set_defaults(func=_cmd_outline)

    return p


def _out_path(value: str | None) -> Path:
    return Path(value or DEFAULT_OUT).expanduser().resolve()


def _client_for(args: argparse.Namespace, out_dir: Path, *, max_tokens: int | None = None) -> tuple[object, str]:
    settings = load_nav_settings(
        model=getattr(args, "model", None),
        base_url=getattr(args, "base_url", None),
        timeout=getattr(args, "timeout", None),
        max_tokens=max_tokens,
    )
    inner = make_deepseek_client(settings)
    cached = CachedChatClient(inner, out_dir / "cache" / "llm", model=settings.model)
    return cached, settings.model


def _cmd_build(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit 必须大于 0")
    plans = discover_inputs(args.input, doc_id=args.doc_id)
    if args.limit is not None:
        plans = plans[: args.limit]
    out_dir = _out_path(args.out)
    client, model_name = _client_for(args, out_dir, max_tokens=args.max_tokens)
    settings = load_nav_settings(model=args.model, base_url=args.base_url, timeout=args.timeout, max_tokens=args.max_tokens)
    summary = build_documents(
        plans,
        out_dir,
        client,
        model_name=model_name,
        max_tokens=settings.max_tokens,
        max_summary_chars=args.max_chars,
        force=args.force,
    )
    print(
        f"[done] built={len(summary['built'])} skipped={len(summary['skipped'])} "
        f"failed={len(summary['failed'])} model={model_name} out={out_dir}"
    )
    return 1 if summary["failed"] else 0


def _cmd_index(args: argparse.Namespace) -> int:
    result = build_index(_out_path(args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _print_search_result(item: dict, index: int) -> None:
    print(f"\n[{index}] {item.get('title') or '(untitled)'}  ({item['doc_id']})  score={item.get('score')}")
    g = item.get("guidance") or {}
    for key, label in (
        ("problem", "问题"),
        ("approach", "思路/方法"),
        ("key_results", "关键结果"),
        ("discussion", "讨论"),
        ("boundary", "边界"),
    ):
        print(f"  {label}：{g.get(key, '')}")
    if g.get("keywords"):
        print("  关键词：" + "；".join(str(x) for x in g["keywords"]))


def _cmd_search(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    client = None
    if not args.no_expand:
        client, _model = _client_for(args, out_dir)
    payload = initial_search(
        out_dir,
        args.query,
        client=client,
        top=args.top,
        label_filters=parse_label_filters(args.label),
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print("检索词：" + "；".join(payload.get("search_keywords") or []))
    if not payload["results"]:
        print("没有命中。")
    else:
        for number, item in enumerate(payload["results"], start=1):
            _print_search_result(item, number)
    return 0


def _cmd_follow(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    client, _model = _client_for(args, out_dir)
    payload = follow_up(
        out_dir,
        args.doc_id,
        args.query,
        client=client,
        max_nodes=args.max_nodes,
        max_evidence_chars=args.max_evidence_chars,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"论文：{payload.get('title')}（{payload['doc_id']}）")
    print(f"追问：{payload['query']}\n")
    print(payload["answer"])
    if payload.get("selected_nodes"):
        print("\n选定章节：")
        for node in payload["selected_nodes"]:
            print(f"  [{node['node_id']}] {' > '.join(node.get('path') or [])}")
    if payload.get("citations"):
        print("\n引用：")
        for cit in payload["citations"]:
            flag = "" if cit.get("quote_ok") else "  [引文未逐字核对]"
            print(f"  [{cit['block_id']}] {' > '.join(cit.get('section_path') or [])}{flag}")
            if cit.get("quote"):
                print(f"    {cit['quote']}")
    if payload.get("warnings"):
        print("\n警告：" + "；".join(str(x) for x in payload["warnings"]))
    return 0


def _cmd_outline(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    doc = load_doc(out_dir, args.doc_id)
    print(f"{doc['meta'].get('title')}  [{args.doc_id}]")
    blocks = {b["block_id"]: b for b in doc.get("blocks") or []}
    for node in doc["tree"]["nodes"]:
        indent = "  " * max(0, int(node.get("level") or 2) - 2)
        text_len = sum(len(blocks[bid]["text"]) for bid in node.get("block_ids") or [] if bid in blocks)
        print(f"{indent}[{node['node_id']}] {node.get('heading')}  blocks={len(node.get('block_ids') or [])} chars={text_len}")
        if node.get("gist"):
            print(f"{indent}    {node['gist']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("中断。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
