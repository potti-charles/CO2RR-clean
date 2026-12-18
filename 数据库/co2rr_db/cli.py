"""命令行入口。"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .constants import PIPELINE_VERSION, SCHEMA_VERSION, SPEC_VERSION
from .llm import load_settings
from .models import Document, Issue
from .standardize import standardize_document
from .store import (
    connect,
    init_db,
    save_document,
    search_measurements,
    table_counts,
)
from .validate import validate_document


def _load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_blocks(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    data = _load_json(path)
    if isinstance(data, dict) and isinstance(data.get("blocks"), list):
        data = data["blocks"]
    if not isinstance(data, list):
        raise ValueError("blocks JSON 必须是数组，或包含 blocks 数组的对象")
    return [item for item in data if isinstance(item, dict)]


def _dedupe_issues(issues: list[Issue]) -> list[Issue]:
    seen = set()
    result = []
    for issue in issues:
        key = (issue.code, issue.severity, issue.owner_type, issue.owner_id, issue.message)
        if key in seen:
            continue
        seen.add(key)
        result.append(issue)
    return result


def _prepare(
    doc: Document,
    blocks: list[dict[str, Any]],
) -> tuple[Document, list[Issue], list[Any]]:
    doc, standardize_issues = standardize_document(doc)
    block_texts = {str(block.get("block_id")): str(block.get("text") or "") for block in blocks}
    validation_issues, conflicts = validate_document(
        doc, block_texts=block_texts if blocks else None
    )
    doc.issues = _dedupe_issues([*doc.issues, *standardize_issues, *validation_issues])
    doc.conflicts = conflicts
    return doc, doc.issues, conflicts


def _print_issues(issues: list[Issue]) -> None:
    for issue in issues:
        location = ""
        if issue.owner_type or issue.owner_id:
            location = f" ({issue.owner_type}:{issue.owner_id})"
        print(f"[{issue.severity}] {issue.code}{location}: {issue.message}")
    errors = sum(1 for issue in issues if issue.severity == "error")
    warnings = len(issues) - errors
    print(f"issues：errors={errors}, warnings={warnings}")


def _cmd_validate(args: argparse.Namespace) -> None:
    doc = Document.from_dict(_load_json(args.input))
    blocks = _load_blocks(args.blocks)
    doc, issues, conflicts = _prepare(doc, blocks)
    _print_issues(issues)
    print(f"conflicts={len(conflicts)}")
    if args.out:
        Path(args.out).write_text(
            json.dumps(doc.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"normalized JSON: {args.out}")
    has_error = any(issue.severity == "error" for issue in issues)
    raise SystemExit(1 if has_error else 0)


def _cmd_ingest(args: argparse.Namespace) -> None:
    doc = Document.from_dict(_load_json(args.input))
    blocks = _load_blocks(args.blocks)
    doc, issues, conflicts = _prepare(doc, blocks)
    _print_issues(issues)
    print(f"conflicts={len(conflicts)}")
    has_error = any(issue.severity == "error" for issue in issues)
    if has_error and not args.allow_errors:
        print("存在 error 级 issue，未写入数据库；可使用 --allow-errors 强制记录。")
        raise SystemExit(1)
    connection = connect(args.db)
    init_db(connection)
    save_document(
        connection,
        doc,
        blocks=blocks or None,
        run_meta={
            "pipeline_version": doc.meta.get("pipeline_version", PIPELINE_VERSION),
            "prompt_version": doc.meta.get("prompt_version", ""),
            "model": doc.meta.get("model", ""),
            "stats": {"source": "cli-ingest"},
        },
    )
    print(f"saved: {doc.doc_id} -> {args.db}")
    print("tables:", json.dumps(table_counts(connection), ensure_ascii=False))
    connection.close()


def _default_doc_id(path: Path) -> str:
    stem = path.stem.strip() or "doc"
    value = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
    return value or "doc"


def _cmd_extract(args: argparse.Namespace) -> None:
    from .extract import extract_document

    settings = load_settings(
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
    )
    path = Path(args.input)
    markdown = path.read_text(encoding="utf-8-sig")
    doc_id = args.doc_id or _default_doc_id(path)
    out_path = Path(args.out)
    doc, blocks = extract_document(
        markdown,
        doc_id,
        settings,
        source_path=str(path),
        doi=args.doi or "",
        year=args.year,
        max_chars_per_call=args.max_chars_per_call,
        max_sections=args.limit_sections,
        verbose=args.verbose,
        cache_dir=args.cache_dir or str(out_path.parent / "cache"),
        force=args.force,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(doc.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"extracted: {doc_id} samples={len(doc.samples)} "
        f"conditions={len(doc.condition_sets)} measurements={len(doc.measurements)} "
        f"computational={len(doc.computational_records)} claims={len(doc.claims)} "
        f"issues={len(doc.issues)}"
    )
    print(f"annotation JSON: {out_path}")
    if args.blocks_out:
        blocks_path = Path(args.blocks_out)
        blocks_path.parent.mkdir(parents=True, exist_ok=True)
        blocks_path.write_text(
            json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"blocks JSON: {blocks_path}")
    _print_issues(doc.issues)
    if args.db:
        has_error = any(issue.severity == "error" for issue in doc.issues)
        if has_error and not args.allow_errors:
            print("存在 error 级 issue，未写入数据库；可使用 --allow-errors 强制记录。")
            raise SystemExit(1)
        connection = connect(args.db)
        init_db(connection)
        save_document(
            connection,
            doc,
            blocks=blocks,
            run_meta={
                "pipeline_version": PIPELINE_VERSION,
                "prompt_version": doc.meta.get("prompt_version", ""),
                "model": doc.meta.get("model", ""),
                "stats": {"source": "cli-extract"},
            },
        )
        print(f"saved: {doc.doc_id} -> {args.db}")
        connection.close()


def _cmd_evidence(args: argparse.Namespace) -> None:
    from .retrieval import build_context_package, render_evidence_package

    connection = connect(args.db)
    measurement_ids = (
        [item.strip() for item in args.measurement_ids.split(",") if item.strip()]
        if args.measurement_ids
        else None
    )
    record_ids = (
        [item.strip() for item in args.record_ids.split(",") if item.strip()]
        if args.record_ids
        else None
    )
    package = build_context_package(
        connection,
        args.doc_id,
        measurement_ids,
        record_ids,
        tier=None if args.tier == "all" else args.tier,
        window=args.window,
    )
    connection.close()
    if not package:
        print("未找到证据包。")
        raise SystemExit(1)
    if args.json:
        text = json.dumps(package, ensure_ascii=False, indent=2)
    else:
        text = render_evidence_package(package)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"evidence package: {args.out}")
    else:
        print(text)


def _cmd_search(args: argparse.Namespace) -> None:
    connection = connect(args.db)
    facet = None
    if args.facet:
        if "=" not in args.facet:
            raise SystemExit("--facet 需要 field=value 格式")
        field, value = args.facet.split("=", 1)
        facet = (field, value)
    results = search_measurements(
        connection,
        doc_id=args.doc_id,
        metric=args.metric,
        product=args.product,
        origin=args.origin,
        record_role=args.record_role,
        min_value=args.min_value,
        max_value=args.max_value,
        facet=facet,
        limit=args.limit,
    )
    connection.close()
    print(json.dumps(results, ensure_ascii=False, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="co2rr_db",
        description="CO2RR 数据层：标注规范校验、SQLite 存储、证据抽取",
    )
    parser.add_argument("--version", action="version", version=PIPELINE_VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="标准化并校验 annotation JSON")
    validate_parser.add_argument("--input", required=True)
    validate_parser.add_argument("--blocks", default=None, help="source blocks JSON（用于 quote 校验）")
    validate_parser.add_argument("--out", default=None, help="写出标准化后的 JSON")
    validate_parser.set_defaults(func=_cmd_validate)

    ingest_parser = subparsers.add_parser("ingest", help="校验后写入 SQLite")
    ingest_parser.add_argument("--input", required=True)
    ingest_parser.add_argument("--db", required=True)
    ingest_parser.add_argument("--blocks", default=None)
    ingest_parser.add_argument("--allow-errors", action="store_true")
    ingest_parser.set_defaults(func=_cmd_ingest)

    extract_parser = subparsers.add_parser("extract", help="从 Markdown 调用模型抽取 annotation")
    extract_parser.add_argument("--input", required=True, help="改进1 风格的 Markdown")
    extract_parser.add_argument("--doc-id", default=None)
    extract_parser.add_argument("--out", default="annotation.json")
    extract_parser.add_argument("--blocks-out", default=None)
    extract_parser.add_argument("--db", default=None)
    extract_parser.add_argument("--allow-errors", action="store_true")
    extract_parser.add_argument("--doi", default="")
    extract_parser.add_argument("--year", type=int, default=None)
    extract_parser.add_argument("--model", default=None)
    extract_parser.add_argument("--base-url", default=None)
    extract_parser.add_argument("--timeout", type=float, default=None)
    extract_parser.add_argument("--max-tokens", type=int, default=None)
    extract_parser.add_argument("--max-chars-per-call", type=int, default=30000)
    extract_parser.add_argument("--limit-sections", type=int, default=None)
    extract_parser.add_argument("--cache-dir", default=None)
    extract_parser.add_argument("--force", action="store_true", help="忽略已缓存的模型调用结果")
    extract_parser.add_argument("--verbose", action="store_true")
    extract_parser.set_defaults(func=_cmd_extract)

    evidence_parser = subparsers.add_parser("evidence", help="把数据库记录组装成回答证据包")
    evidence_parser.add_argument("--db", required=True)
    evidence_parser.add_argument("--doc-id", required=True)
    evidence_parser.add_argument("--measurement-ids", default=None)
    evidence_parser.add_argument("--record-ids", default=None, help="计算记录 id，逗号分隔")
    evidence_parser.add_argument(
        "--tier",
        choices=["core", "supporting", "detail", "all"],
        default="core",
        help="默认只返回核心层；细问时用 supporting/detail/all",
    )
    evidence_parser.add_argument("--window", type=int, default=2)
    evidence_parser.add_argument("--json", action="store_true")
    evidence_parser.add_argument("--out", default=None)
    evidence_parser.set_defaults(func=_cmd_evidence)

    search_parser = subparsers.add_parser("search", help="按受控字段搜索测量记录")
    search_parser.add_argument("--db", required=True)
    search_parser.add_argument("--doc-id", default=None)
    search_parser.add_argument("--metric", default=None)
    search_parser.add_argument("--product", default=None)
    search_parser.add_argument("--origin", default=None)
    search_parser.add_argument("--record-role", default=None)
    search_parser.add_argument("--facet", default=None, help="field=value")
    search_parser.add_argument("--min-value", type=float, default=None)
    search_parser.add_argument("--max-value", type=float, default=None)
    search_parser.add_argument("--limit", type=int, default=100)
    search_parser.set_defaults(func=_cmd_search)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.func(args)
    return 0
