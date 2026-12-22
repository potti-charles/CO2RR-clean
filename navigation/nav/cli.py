from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .bridge import load_nav_settings, make_deepseek_client
from .build import build_documents
from .config import DEFAULT_OUT
from .index import build_index, parse_label_filters
from .labels import (
    LabelError,
    apply_human_decision,
    label_build_documents,
    load_label_record,
    release_human_claim,
    review_queue,
)
from .llm import CachedChatClient
from .needs import parse_user_need_once, save_need_audit
from .qa import ask_library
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
    build.add_argument("--out", default=str(DEFAULT_OUT), help="导航输出目录（默认 navigation/out）")
    build.add_argument("--doc-id", default=None, help="单篇输入时显式指定 doc_id")
    build.add_argument("--limit", type=int, default=None, help="本次最多 build 多少篇")
    build.add_argument("--force", action="store_true", help="忽略已有成功缓存，强制重建")
    build.add_argument("--model", default=None, help="默认取 .env 的 DEEPSEEK_MODEL（沿用 chunk_tree 配置）")
    build.add_argument("--base-url", default=None)
    build.add_argument("--timeout", type=float, default=None)
    build.add_argument("--max-tokens", type=int, default=32768, help="单次模型调用输出上限；默认 32768（长文 guidance/gist 足够）")
    build.add_argument("--max-chars", type=int, default=260000, help="直接送全文的字符上限；超过则分段笔记后合并")
    build.add_argument(
        "--review-rounds", type=int, default=2,
        help="指导性摘要与节点 gist 的独立复核最多轮数（默认 2，至少 1）",
    )
    build.add_argument(
        "--review-max-tokens", type=int, default=65536,
        help="独立复核调用的输出预算（默认 65536；被截断时自动用 65536 再试一次）",
    )
    build.add_argument(
        "--tree-dir", default=None,
        help="切块层共享章节树产物目录（默认 chunk_tree/out/trees）",
    )
    build.set_defaults(func=_cmd_build)

    index = sub.add_parser("index", help="从 out/docs 重建 SQLite + FTS5 索引")
    index.add_argument("--out", default=str(DEFAULT_OUT))
    index.add_argument("--tree-dir", default=None, help="共享章节树产物目录（默认用构建时记录的路径）")
    index.set_defaults(func=_cmd_index)

    search = sub.add_parser("search", help="指导性摘要初检（可选明确 label 硬过滤）")
    search.add_argument("query")
    search.add_argument("--out", default=str(DEFAULT_OUT))
    search.add_argument("--top", type=int, default=5)
    search.add_argument(
        "--label", action="append", default=[], metavar="KEY=VALUE",
        help="显式结构化 label 条件 axis=value（可重复）；与 --need-file 一起走三值硬筛",
    )
    search.add_argument(
        "--need-file", default=None,
        help="结构化用户需求 JSON（axis/value/definition）；自然语言请用 --auto-need",
    )
    search.add_argument("--legacy-label", action="store_true", help="回退旧的二值 sidecar 精确匹配（调试用）")
    search.add_argument("--no-expand", action="store_true", help="不调用 DeepSeek 做查询同义扩展")
    search.add_argument(
        "--auto-need", action="store_true",
        help="先用 AI 单轮解析成结构化 need，再做三值 label 粗筛（与 --need-file 互斥）",
    )
    search.add_argument("--model", default=None)
    search.add_argument("--base-url", default=None)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=_cmd_search)

    ask = sub.add_parser("ask", help="主问答链：需求解析 → label 粗筛 → guidance 语义筛选 → 综合推理 → 按需回溯")
    ask.add_argument("query")
    ask.add_argument("--out", default=str(DEFAULT_OUT))
    ask.add_argument("--top", type=int, default=5)
    ask.add_argument("--model", default=None)
    ask.add_argument("--base-url", default=None)
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    need = sub.add_parser("need", help="自然语言需求解析：AI 单轮解析 → 结构化 need")
    need_sub = need.add_subparsers(dest="need_command", required=True)
    need_parse = need_sub.add_parser("parse", help="只做需求解析（不检索、不标注）")
    need_parse.add_argument("query")
    need_parse.add_argument("--out", default=str(DEFAULT_OUT))
    need_parse.add_argument("--taxonomy", default=None)
    need_parse.add_argument("--model", default=None)
    need_parse.add_argument("--base-url", default=None)
    need_parse.add_argument("--json", action="store_true")
    need_parse.set_defaults(func=_cmd_need_parse)

    follow = sub.add_parser("follow", help="单篇追问：沿章节树自顶向下选分支、回溯、读原文 block 回答（无复核）")
    follow.add_argument("query")
    follow.add_argument("--doc-id", required=True)
    follow.add_argument("--out", default=str(DEFAULT_OUT))
    follow.add_argument("--max-nodes", type=int, default=3, help="最多检查多少个内容节点的原文证据")
    follow.add_argument("--branch-width", type=int, default=2, help="每层父节点最多优先查看几个子分支（默认 2）")
    follow.add_argument("--max-tree-steps", type=int, default=None, help="最多做多少次逐层分支选择（默认 max(4, max-nodes*3)）")
    follow.add_argument("--max-evidence-chars", type=int, default=48000)
    follow.add_argument("--tree-dir", default=None, help="共享章节树产物目录（默认用构建时记录的路径）")
    follow.add_argument("--model", default=None)
    follow.add_argument("--base-url", default=None)
    follow.add_argument("--json", action="store_true")
    follow.set_defaults(func=_cmd_follow)

    outline = sub.add_parser("outline", help="查看某篇论文的章节树、节点浓缩与 block 数（不调用 API）")
    outline.add_argument("--doc-id", required=True)
    outline.add_argument("--out", default=str(DEFAULT_OUT))
    outline.add_argument("--tree-dir", default=None, help="共享章节树产物目录（默认用构建时记录的路径）")
    outline.set_defaults(func=_cmd_outline)

    label = sub.add_parser("label", help="文档级 label：结构化需求 → AI 提议 → 独立复核 → 人审队列")
    label_sub = label.add_subparsers(dest="label_command", required=True)

    label_build = label_sub.add_parser("build", help="对导航文档生成 label 提议 + 独立复核")
    label_build.add_argument("--out", default=str(DEFAULT_OUT))
    label_build.add_argument("--doc-id", default=None, help="只标注这一篇；省略则处理 out/docs 全部")
    label_build.add_argument("--need-file", required=True, help="结构化用户需求 JSON（axis/value）；请先用 nav need parse 从自然语言得到")
    label_build.add_argument("--taxonomy", default=None, help="词表文件（默认 navigation/labels/taxonomy.json）")
    label_build.add_argument("--tree-dir", default=None, help="共享章节树产物目录（默认用构建时记录的路径）")
    label_build.add_argument("--review-rounds", type=int, default=2, help="提议+独立复核的轮数（默认 2，至少 1）")
    label_build.add_argument("--force", action="store_true", help="忽略已有缓存，强制重建")
    label_build.add_argument("--model", default=None)
    label_build.add_argument("--base-url", default=None)
    label_build.add_argument("--json", action="store_true")
    label_build.set_defaults(func=_cmd_label_build)

    label_review = label_sub.add_parser("review", help="查看人审队列（仅输出，不调用 API）")
    label_review.add_argument("--out", default=str(DEFAULT_OUT))
    label_review.add_argument("--json", action="store_true")
    label_review.set_defaults(func=_cmd_label_review)

    label_decide = label_sub.add_parser("decide", help="人工通过/拒绝/改正一个 label")
    label_decide.add_argument("--out", default=str(DEFAULT_OUT))
    label_decide.add_argument("--doc-id", required=True)
    label_decide.add_argument("--axis", required=True)
    label_decide.add_argument("--value", required=True)
    label_decide.add_argument("--decision", required=True, choices=["approved", "rejected", "corrected"])
    label_decide.add_argument("--final", default=None, choices=["present", "absent", "uncertain"])
    label_decide.add_argument("--note", default="")
    label_decide.add_argument("--reviewer", default="")
    label_decide.set_defaults(func=_cmd_label_decide)

    label_release = label_sub.add_parser("release", help="撤销人工决定并将该项放回队列")
    label_release.add_argument("--out", default=str(DEFAULT_OUT))
    label_release.add_argument("--doc-id", required=True)
    label_release.add_argument("--axis", required=True)
    label_release.add_argument("--value", required=True)
    label_release.set_defaults(func=_cmd_label_release)

    label_show = label_sub.add_parser("show", help="查看一篇文档的 label 记录（不调用 API）")
    label_show.add_argument("--out", default=str(DEFAULT_OUT))
    label_show.add_argument("--doc-id", required=True)
    label_show.add_argument("--json", action="store_true")
    label_show.set_defaults(func=_cmd_label_show)

    return p


def _out_path(value: str | None) -> Path:
    return Path(value or DEFAULT_OUT).expanduser().resolve()


def _client_for(args: argparse.Namespace, out_dir: Path, *, max_tokens: int | None = None) -> tuple[object, str]:
    os.environ.setdefault("CO2RR_USAGE_JSONL", str(out_dir / "usage" / "nav_api_usage.jsonl"))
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
        tree_dir=args.tree_dir,
        review_rounds=args.review_rounds,
        review_max_tokens=args.review_max_tokens,
    )
    print(
        f"[done] built={len(summary['built'])} skipped={len(summary['skipped'])} "
        f"failed={len(summary['failed'])} unverified={len(summary.get('unverified', []))} "
        f"model={model_name} out={out_dir}"
    )
    return 1 if summary["failed"] else 0


def _cmd_index(args: argparse.Namespace) -> int:
    result = build_index(_out_path(args.out), tree_dir=args.tree_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _print_search_result(item: dict, index: int) -> None:
    print(f"\n[{index}] {item.get('title') or '(untitled)'}  ({item['doc_id']})  score={item.get('score')}")
    if item.get("doi"):
        print(f"  DOI：{item['doi']}")
    g = item.get("guidance") or {}
    for key, label in (
        ("problem", "问题"),
        ("approach", "思路/方法"),
        ("key_results", "关键结果"),
        ("discussion", "讨论"),
        ("outlook", "展望"),
        ("boundary", "边界"),
    ):
        print(f"  {label}：{g.get(key, '')}")
    if g.get("keywords"):
        print("  关键词：" + "；".join(str(x) for x in g["keywords"]))


def _cmd_search(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    if getattr(args, "auto_need", False) and args.need_file:
        raise ValueError("--auto-need 和 --need-file 只能用一个")
    client = None
    if not args.no_expand or getattr(args, "auto_need", False):
        client, _model = _client_for(args, out_dir)
    if getattr(args, "auto_need", False):
        payload = ask_library(
            out_dir,
            args.query,
            client=client,
            top=args.top,
            use_query_expansion=not args.no_expand,
        )
        payload["label_filters"] = [
            (item["axis"], item["value"]) for item in (payload.get("need") or {}).get("labels") or []
        ]
    else:
        payload = initial_search(
            out_dir,
            args.query,
            client=client,
            top=args.top,
            label_filters=parse_label_filters(args.label),
            need=args.need_file,
            use_verified_labels=not args.legacy_label,
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if payload.get("blocked"):
        gate = payload.get("query_gate") or {}
        print("查询分诊：" + str(gate.get("scope") or "blocked") + " — " + str(gate.get("reason") or ""))
        ans = payload.get("answer_result") or {}
        print("答案：" + str(ans.get("answer") or ""))
        if gate.get("suggested_labels"):
            print("建议 label：" + "；".join(str(x) for x in gate["suggested_labels"]))
        return 0
    _print_need_summary(payload)
    print("检索词：" + "；".join(payload.get("search_keywords") or []))
    if not payload["results"]:
        print("没有命中。")
    else:
        for number, item in enumerate(payload["results"], start=1):
            _print_search_result(item, number)
    return 0


def _print_need_summary(payload: dict) -> None:
    parse = payload.get("need_parse")
    if not parse:
        return
    accepted = parse.get("accepted") or []
    print("需求解析（单轮，无复核）：" + ("；".join(accepted) if accepted else "没有可硬筛的明确条件，不做 label 硬筛"))
    if parse.get("not_used"):
        print("未采用的候选：" + "；".join(
            f"{i['axis']}={i['value']} (confidence={i.get('confidence')})" for i in parse["not_used"]
        ))
    label_build = payload.get("label_build")
    if label_build is not None:
        print(
            "label 生成：新标注 {b} 篇，复用 {s} 篇，失败 {f} 篇".format(
                b=len(label_build.get("built") or []),
                s=len(label_build.get("skipped") or []),
                f=len(label_build.get("failed") or []),
            )
        )
    report = payload.get("label_report") or {}
    counts = report.get("counts") or {}
    if counts:
        print(
            "label 命中粗筛：命中 {m} 篇（hit {h} / maybe {q}），未命中 {n}；fallback={f}".format(
                m=counts.get("matched", 0),
                h=counts.get("hit", 0),
                q=counts.get("maybe", 0),
                n=counts.get("not_matched", 0),
                f=bool(report.get("fallback")),
            )
        )


def _cmd_ask(args: argparse.Namespace) -> int:
    from .qa import ask_library_semantic

    out_dir = _out_path(args.out)
    client, _model = _client_for(args, out_dir)
    payload = ask_library_semantic(
        out_dir,
        args.query,
        client=client,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    _print_need_summary(payload)
    ss = payload.get("semantic_screen") or {}
    print("guidance 语义筛选：" + json.dumps(ss.get("counts") or {}, ensure_ascii=False))
    ans = payload.get("answer_result") or {}
    if ans:
        print(f"\n综合推理回答：answer_accepted={bool(ans.get('answer_accepted'))}")
        print(ans.get("answer") or "")
        if ans.get("warnings"):
            print("warnings：" + "；".join(str(x) for x in ans["warnings"]))
        for cit in ans.get("citations") or []:
            print(f"  引用[{cit.get('ref')}] {cit.get('basis') or ''} {cit.get('quote') or ''}")
        for src in ans.get("sources") or []:
            print(f"  来源[{src.get('ref')}] {src.get('doc_id')} {src.get('title') or ''}")
        if ans.get("verification"):
            print("verification：" + json.dumps(ans["verification"], ensure_ascii=False))
    if not payload.get("results"):
        print("没有语义筛选后的候选。")
    else:
        for number, item in enumerate(payload["results"], start=1):
            _print_search_result(item, number)
    return 0


def _cmd_need_parse(args: argparse.Namespace) -> int:
    from .labels import load_taxonomy

    out_dir = _out_path(args.out)
    client, _model = _client_for(args, out_dir)
    result = parse_user_need_once(
        args.query,
        client=client,
        taxonomy=load_taxonomy(args.taxonomy),
    )
    path = save_need_audit(out_dir, result)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    need = result["need"]
    print(f"need_id: {need['need_id']}")
    if need["labels"]:
        for item in need["labels"]:
            print(f"  {item['axis']}={item['value']}  definition={item['definition'] or '（使用词表默认口径）'}")
    else:
        print("  没有可硬筛的明确条件（不进行 label 硬筛）。")
    print(f"审计记录：{path}")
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
        branch_width=args.branch_width,
        max_tree_steps=args.max_tree_steps,
        max_evidence_chars=args.max_evidence_chars,
        review_rounds=0,
        tree_dir=args.tree_dir,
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


def _cmd_label_build(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    client, model_name = _client_for(args, out_dir)
    summary = label_build_documents(
        out_dir,
        client,
        need_path=args.need_file,
        doc_ids=[args.doc_id] if args.doc_id else None,
        taxonomy_path=args.taxonomy,
        model_name=model_name,
        tree_dir=args.tree_dir,
        review_rounds=args.review_rounds,
        force=args.force,
    )
    print(
        f"[done] built={len(summary['built'])} skipped={len(summary['skipped'])} "
        f"failed={len(summary['failed'])} model={model_name} out={out_dir}"
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failed"] else 0


def _cmd_label_review(args: argparse.Namespace) -> int:
    payload = review_queue(_out_path(args.out))
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    pending = payload["pending"]
    if not pending:
        print("人审队列为空。")
    for item in pending:
        prop = item.get("proposal") or {}
        rev = item.get("review") or {}
        print(
            f"{item['doc_id']} | {item['axis']}={item['value']} | "
            f"AI={prop.get('status')}/{prop.get('confidence')} | 复核={rev.get('verdict')} | 当前={item.get('status')}"
        )
    print(f"待人工决策：{len(pending)} 条；已硬筛可用待抽检：{len(payload['accepted_for_spotcheck'])} 条")
    return 0


def _cmd_label_decide(args: argparse.Namespace) -> int:
    record = apply_human_decision(
        _out_path(args.out),
        args.doc_id,
        args.axis,
        args.value,
        args.decision,
        final_status=args.final,
        note=args.note,
        reviewer=args.reviewer,
    )
    print(json.dumps({"doc_id": record.get("doc_id"), "human_required": record.get("human_required")}, ensure_ascii=False))
    return 0


def _cmd_label_release(args: argparse.Namespace) -> int:
    record = release_human_claim(_out_path(args.out), args.doc_id, args.axis, args.value)
    print(json.dumps({"doc_id": record.get("doc_id"), "human_required": record.get("human_required")}, ensure_ascii=False))
    return 0


def _cmd_label_show(args: argparse.Namespace) -> int:
    record = load_label_record(_out_path(args.out), args.doc_id)
    if record is None:
        print("没有 label 记录。")
        return 0
    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return 0
    print(f"{record.get('title')} [{args.doc_id}] need={record.get('requirement', {}).get('need_id')}")
    for item in record.get("labels") or []:
        prop = item.get("proposal") or {}
        print(
            f"  {item['axis']}={item['value']}  提议={prop.get('status')}/{prop.get('confidence')} "
            f"状态={item.get('status')} hard_filter={item.get('hard_filter')}"
        )
        print(f"    定义：{item.get('definition')}")
        print(f"    理由：{prop.get('reason')}")
        human = item.get("human") or {}
        if human.get("decision"):
            print(f"    人工：{human.get('decision')} → {human.get('final_status')} {human.get('note') or ''}")
    return 0


def _cmd_outline(args: argparse.Namespace) -> int:
    out_dir = _out_path(args.out)
    doc = load_doc(out_dir, args.doc_id, tree_dir=args.tree_dir)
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
