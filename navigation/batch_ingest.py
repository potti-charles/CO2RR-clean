#!/usr/bin/env python
"""Batch ingest for the 100-paper core test (no SI; no database/review-index).

Core chain only:
    PDF -> pdf_to_md (staged main-only) -> kb tree (shared canonical tree)
        -> nav build (guidance + node gist with independent review) -> nav index

The document title and DOI are parsed from the source PDF filename as the
canonical metadata (see kb.metadata).  The database layer and 综述索引 layer
are intentionally NOT imported or called here (user requested a pause).

Typical use (PowerShell, any cwd):
    ..\\.venv\\Scripts\\python.exe -X utf8 batch_ingest.py plan
    ..\\.venv\\Scripts\\python.exe -X utf8 batch_ingest.py convert --limit 1
    ..\\.venv\\Scripts\\python.exe -X utf8 batch_ingest.py tree
    ..\\.venv\\Scripts\\python.exe -X utf8 batch_ingest.py nav --workers 4
    ..\\.venv\\Scripts\\python.exe -X utf8 batch_ingest.py report
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CONV_DIR = PROJECT / "pdf_to_md"

for _p in (str(HERE), str(CONV_DIR), str(PROJECT / "chunk_tree")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nav.config import DEFAULT_OUT, DEFAULT_TREE_DIR  # noqa: E402
from kb.metadata import (  # noqa: E402
    canonical_from_source_path,
    doc_id_from_doi,
    parse_pdf_filename,
)


DEFAULT_PDF_DIR = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop" / "测试文献"
DEFAULT_PLAN = HERE / "batch_test1487_plan.json"
DEFAULT_CONVERSION_OUT = CONV_DIR / "out" / "测试文献前100"
PLAN_SCHEMA = "batch-test100-plan-1"
CONVERSION_MAX_TOKENS = 65536


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_article_type(manifest: dict[str, Any]) -> str:
    """Return article_type from a conversion manifest ('' when absent/legacy)."""
    value = manifest.get("article_type")
    if isinstance(value, dict):
        value = value.get("article_type")
    return str(value or "").strip().lower()


def article_type_excluded(manifest: dict[str, Any]) -> bool:
    """Only a confirmed 'research' paper may be ingested; review/uncertain excluded.

    Old manifests without an article_type field (the existing 300) are kept
    as-is; they predate this gate and need a separate backfill classification.
    """
    value = manifest_article_type(manifest)
    return bool(value) and value != "research"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_plan(pdf_dir: Path, limit: int) -> dict[str, Any]:
    pdf_dir = pdf_dir.expanduser().resolve()
    files = sorted(
        [p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
        key=lambda p: p.name.casefold(),
    )
    items: list[dict[str, Any]] = []
    seen_doc_ids: dict[str, str] = {}
    for rank, pdf in enumerate(files[:limit], start=1):
        meta = parse_pdf_filename(pdf.name)
        doc_id = doc_id_from_doi(meta["doi"])
        if doc_id in seen_doc_ids:
            raise ValueError(f"doc_id 重复：{doc_id} ({seen_doc_ids[doc_id]} / {pdf.name})")
        seen_doc_ids[doc_id] = pdf.name
        items.append(
            {
                "rank": rank,
                "file": pdf.name,
                "path": str(pdf),
                "title": meta["title"],
                "doi": meta["doi"],
                "doc_id": doc_id,
            }
        )
    return {
        "schema": PLAN_SCHEMA,
        "created_at": _now(),
        "pdf_dir": str(pdf_dir),
        "limit": limit,
        "total_pdfs_in_dir": len(files),
        "order": "filename.casefold ascending",
        "items": items,
    }


def load_plan(path: Path) -> dict[str, Any]:
    data = _read_json(path)
    if data.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"计划文件 schema 不匹配：{path}")
    return data


def _selected(items: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    ranks = getattr(args, "ranks", None)
    if ranks:
        wanted = {int(part) for part in str(ranks).replace("，", ",").split(",") if part.strip()}
        selected = [item for item in items if int(item["rank"]) in wanted]
        return selected[: args.limit] if getattr(args, "limit", None) is not None else selected
    start = max(1, int(getattr(args, "start_rank", 1) or 1))
    items = items[start - 1 :]
    if getattr(args, "limit", None) is not None:
        return items[: args.limit]
    return items


# ---------------------------------------------------------------------------
# Stage 1: PDF -> Markdown (staged main-only; si_files=[] explicitly)
# ---------------------------------------------------------------------------


def _convert_worker(item: dict[str, Any], conv_root: str, force: bool = False) -> dict[str, Any]:
    doc_id = item["doc_id"]
    run_dir = Path(conv_root) / doc_id
    manifest_path = run_dir / "run_manifest.json"
    log_path = Path(conv_root) / "_logs" / f"{doc_id}.log"
    started = time.time()

    if manifest_path.is_file() and not force:
        try:
            old = _read_json(manifest_path)
            if old.get("status") == "complete":
                meta = old.setdefault("canonical", {})
                meta.update({"title": item["title"], "doi": item["doi"], "source_filename": item["file"]})
                old.setdefault("title", item["title"])
                old.setdefault("doi", item["doi"])
                _write_json(manifest_path, old)
                if article_type_excluded(old):
                    return {
                        "rank": item["rank"],
                        "doc_id": doc_id,
                        "status": "excluded",
                        "article_type": manifest_article_type(old),
                        "seconds": 0,
                    }
                return {
                    "rank": item["rank"],
                    "doc_id": doc_id,
                    "status": "skipped",
                    "seconds": 0,
                }
        except (OSError, json.JSONDecodeError):
            pass

    buf = io.StringIO()
    try:
        from dataclasses import replace

        from co2rr_md.config import load_settings
        from co2rr_md.staged import run_staged

        settings = replace(load_settings(), max_tokens=CONVERSION_MAX_TOKENS)
        with contextlib.redirect_stdout(buf):
            # 核心链只用 units/main.md；逐图复核不被导航消费，按“最核心”口径默认跳过。
            manifest = run_staged(Path(item["path"]), [], run_dir, settings, doc_id, review_images=False)
        manifest["canonical"] = {
            "title": item["title"],
            "doi": item["doi"],
            "source_filename": item["file"],
        }
        manifest["title"] = item["title"]
        manifest["doi"] = item["doi"]
        _write_json(manifest_path, manifest)
        art_type = manifest_article_type(manifest)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(buf.getvalue() + "\nstatus=complete at " + _now() + "\n", encoding="utf-8")
        return {
            "rank": item["rank"],
            "doc_id": doc_id,
            "status": "converted" if art_type == "research" else "excluded",
            "article_type": art_type,
            "seconds": round(time.time() - started, 1),
            "usage_total": manifest.get("usage_total") or {},
            "units": len(manifest.get("units") or []),
            "reviews": len(manifest.get("reviews") or []),
        }
    except Exception as exc:  # isolate failures per document
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            buf.getvalue() + "\nFAILED: " + traceback.format_exc(), encoding="utf-8"
        )
        return {
            "rank": item["rank"],
            "doc_id": doc_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.time() - started, 1),
        }


def cmd_convert(plan: dict[str, Any], args: argparse.Namespace) -> int:
    items = _selected(plan["items"], args)
    root = Path(args.conversion_out).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    started = time.time()
    workers = max(1, int(args.workers))
    if workers == 1:
        for item in items:
            result = _convert_worker(item, str(root), bool(args.force))
            results.append(result)
            print(f"[convert] {len(results)}/{len(items)} {result['doc_id']} {result['status']} ({result.get('seconds')}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_convert_worker, item, str(root), bool(args.force)): item for item in items}
            for fut in as_completed(futs):
                result = fut.result()
                results.append(result)
                print(
                    f"[convert] {len(results)}/{len(items)} {result['doc_id']} {result['status']} ({result.get('seconds')}s)",
                    flush=True,
                )
    ok = sum(1 for r in results if r["status"] != "failed")
    excluded = sum(1 for r in results if r["status"] == "excluded")
    print(f"[convert done] excluded_by_article_type={excluded}")
    print(f"[convert done] ok={ok} failed={len(results) - ok} elapsed={round(time.time() - started, 1)}s")
    _write_json(root / "_convert_results.json", results)
    return 1 if any(r["status"] == "failed" for r in results) else 0


# ---------------------------------------------------------------------------
# Article-type backfill for already converted docs: classify only, no re-convert
# ---------------------------------------------------------------------------


def _classify_worker(item: dict[str, Any], conv_root: str) -> dict[str, Any]:
    doc_id = item["doc_id"]
    run_dir = Path(conv_root) / doc_id
    main_path = run_dir / "units" / "main.md"
    manifest_path = run_dir / "run_manifest.json"
    if not main_path.is_file() or not manifest_path.is_file():
        return {
            "rank": item["rank"], "doc_id": doc_id, "status": "failed",
            "error": "缺少 units/main.md 或 run_manifest.json",
        }
    try:
        from co2rr_md import staged
        from co2rr_md.config import load_settings

        info = staged._load_or_classify_article_type(
            run_dir, main_path.read_text(encoding="utf-8"), load_settings()
        )
        manifest = _read_json(manifest_path)
        manifest["article_type"] = info
        manifest["ingest_eligible"] = info.get("article_type") == "research"
        _write_json(manifest_path, manifest)
        return {
            "rank": item["rank"], "doc_id": doc_id, "status": "classified",
            "article_type": info.get("article_type"), "confidence": info.get("confidence"),
            "reason": info.get("reason"),
        }
    except Exception as exc:
        return {
            "rank": item["rank"], "doc_id": doc_id, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


def cmd_classify(plan: dict[str, Any], args: argparse.Namespace) -> int:
    items = _selected(plan["items"], args)
    root = Path(args.conversion_out).expanduser().resolve()
    workers = max(1, int(getattr(args, "workers", 1)))
    results: list[dict[str, Any]] = []
    started = time.time()
    if workers == 1:
        for item in items:
            result = _classify_worker(item, str(root))
            results.append(result)
            print(f"[classify] {len(results)}/{len(items)} {result['doc_id']} {result.get('article_type') or result['status']}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_classify_worker, item, str(root)): item for item in items}
            for fut in as_completed(futs):
                result = fut.result()
                results.append(result)
                print(f"[classify] {len(results)}/{len(items)} {result['doc_id']} {result.get('article_type') or result['status']}", flush=True)
    counts: dict[str, int] = {}
    for result in results:
        key = "failed" if result.get("status") == "failed" else str(result.get("article_type") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    print(f"[classify done] {json.dumps(counts, ensure_ascii=False)} elapsed={round(time.time() - started, 1)}s")
    _write_json(root / "_classify_results.json", results)
    return 1 if counts.get("failed") else 0


# ---------------------------------------------------------------------------
# Stage 2: shared canonical chapter tree (deterministic, no LLM)
# ---------------------------------------------------------------------------


def cmd_tree(plan: dict[str, Any], args: argparse.Namespace) -> int:
    from kb.cli import _tree_doc_id, _tree_input, _tree_traceability
    from kb.tree import write_tree_artifact

    conv_root = Path(args.conversion_out).expanduser().resolve()
    tree_dir = Path(args.tree_dir).expanduser().resolve()
    items = _selected(plan["items"], args)
    written = skipped = failed = excluded = 0
    for item in items:
        run_dir = conv_root / item["doc_id"]
        manifest = run_dir / "run_manifest.json"
        try:
            if not manifest.is_file():
                raise FileNotFoundError(f"缺少转换 manifest：{manifest}")
            manifest_data = _read_json(manifest)
            if manifest_data.get("status") != "complete":
                raise RuntimeError("转换 manifest 状态不是 complete")
            if article_type_excluded(manifest_data):
                excluded += 1
                print(f"[tree] EXCLUDED article_type={manifest_article_type(manifest_data)} {item['doc_id']}")
                continue
            main_path = _tree_input(str(run_dir))
            doc_id = _tree_doc_id(main_path, None)
            if doc_id != item["doc_id"]:
                raise ValueError(f"tree doc_id 不一致：{doc_id!r} != {item['doc_id']!r}")
            traceability = _tree_traceability(main_path)
            canonical = canonical_from_source_path(main_path)
            if canonical is None:
                raise ValueError("没找到文件名派生的 canonical title/doi")
            artifact, target, wrote = write_tree_artifact(
                tree_dir, doc_id, main_path, force=bool(args.force), traceability=traceability, canonical=canonical
            )
            if wrote:
                written += 1
                state = "written"
            else:
                skipped += 1
                state = "skip"
            print(
                f"[tree] {state} {doc_id} nodes={len(artifact['tree']['nodes'])} "
                f"blocks={len(artifact['blocks'])} title={artifact['meta'].get('title', '')[:80]}"
            )
        except Exception as exc:
            failed += 1
            print(f"[tree] FAILED {item['doc_id']}: {type(exc).__name__}: {exc}")
    print(f"[tree done] written={written} skipped={skipped} excluded={excluded} failed={failed}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Stage 3: navigation build with independent review + index
# ---------------------------------------------------------------------------


def _nav_one(
    item: dict[str, Any],
    *,
    out: str,
    tree_dir: str,
    client: Any,
    model_name: str,
    max_tokens: int,
    review_rounds: int,
    review_max_tokens: int,
    force: bool,
) -> dict[str, Any]:
    from nav.build import _existing_matches, _write_json, build_one
    from nav.store import load_tree_artifact
    from nav.textseg import sha256_bytes
    from nav.verification import document_verification
    from pathlib import Path as _Path

    doc_id = item["doc_id"]
    out_dir = _Path(out)
    main_path = _Path(item.get("_main_path") or "")
    if not main_path.is_file():
        # derive from the conversion root captured in the plan field
        main_path = _Path(item["_run_dir"]) / "units" / "main.md"
    target = out_dir / "docs" / f"{doc_id}.json"
    started = time.time()
    try:
        manifest_file = _Path(item["_run_dir"]) / "run_manifest.json"
        if manifest_file.is_file():
            manifest_data = _read_json(manifest_file)
            if article_type_excluded(manifest_data):
                return {
                    "rank": item["rank"],
                    "doc_id": doc_id,
                    "status": "excluded",
                    "article_type": manifest_article_type(manifest_data),
                    "seconds": 0,
                }
        artifact = load_tree_artifact(_Path(tree_dir), doc_id)
        existing = _read_json(target) if target.is_file() else None
        source_sha = sha256_bytes(main_path.read_bytes())
        if (
            not force
            and existing is not None
            and _existing_matches(
                existing,
                source_sha=source_sha,
                model_name=model_name,
                tree_meta=artifact.get("meta") or {},
            )
        ):
            return {
                "rank": item["rank"],
                "doc_id": doc_id,
                "status": "skipped",
                "verification": "verified",
                "seconds": 0,
            }
        doc = build_one(
            doc_id,
            main_path,
            client,
            model_name=model_name,
            max_tokens=max_tokens,
            tree_dir=tree_dir,
            review_rounds=review_rounds,
            review_max_tokens=review_max_tokens,
        )
        _write_json(target, doc)
        (out_dir / "failures" / f"{doc_id}.json").unlink(missing_ok=True)
        verification = document_verification(doc, model_name=model_name)
        return {
            "rank": item["rank"],
            "doc_id": doc_id,
            "status": "built",
            "verification": verification["status"],
            "problems": verification.get("problems") or [],
            "nodes": len((doc.get("node_reviews") or {})),
            "seconds": round(time.time() - started, 1),
            "guidance_rounds": (doc.get("guidance_review") or {}).get("rounds"),
        }
    except Exception as exc:
        failure = {
            "doc_id": doc_id,
            "source_path": str(main_path),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "at": _now(),
        }
        _write_json(out_dir / "failures" / f"{doc_id}.json", failure)
        return {
            "rank": item["rank"],
            "doc_id": doc_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.time() - started, 1),
        }


def cmd_nav(plan: dict[str, Any], args: argparse.Namespace) -> int:
    from nav.bridge import load_nav_settings, make_deepseek_client
    from nav.index import build_index
    from nav.llm import CachedChatClient

    conv_root = Path(args.conversion_out).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    tree_dir = Path(args.tree_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)
    (out_dir / "failures").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CO2RR_USAGE_JSONL", str(out_dir / "usage" / "nav_api_usage.jsonl"))

    settings = load_nav_settings(timeout=float(args.timeout), max_tokens=int(args.max_tokens))
    client = CachedChatClient(make_deepseek_client(settings), out_dir / "cache" / "llm", model=settings.model)
    model_name = settings.model
    items = _selected(plan["items"], args)
    for item in items:
        item["_run_dir"] = str(conv_root / item["doc_id"])
        item["_main_path"] = str(conv_root / item["doc_id"] / "units" / "main.md")

    results: list[dict[str, Any]] = []
    started = time.time()
    workers = max(1, int(args.workers))
    print(f"[nav] model={model_name} max_tokens={settings.max_tokens} review_rounds={args.review_rounds} workers={workers} items={len(items)}", flush=True)

    def run(item: dict[str, Any]) -> dict[str, Any]:
        return _nav_one(
            item,
            out=str(out_dir),
            tree_dir=str(tree_dir),
            client=client,
            model_name=model_name,
            max_tokens=int(args.max_tokens),
            review_rounds=int(args.review_rounds),
            review_max_tokens=int(args.review_max_tokens),
            force=bool(args.force),
        )

    if workers == 1:
        for item in items:
            result = run(item)
            results.append(result)
            print(f"[nav] {len(results)}/{len(items)} {result['doc_id']} {result['status']} {result.get('verification', '')} {result.get('seconds')}s", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run, item): item for item in items}
            for fut in as_completed(futs):
                result = fut.result()
                results.append(result)
                print(
                    f"[nav] {len(results)}/{len(items)} {result['doc_id']} {result['status']} "
                    f"{result.get('verification', '')} {result.get('seconds')}s",
                    flush=True,
                )

    ok = sum(1 for r in results if r["status"] != "failed")
    print(f"[nav done] ok={ok} failed={len(results) - ok} elapsed={round(time.time() - started, 1)}s", flush=True)
    try:
        if hasattr(client, "usage_summary"):
            print("[usage] " + json.dumps(client.usage_summary(), ensure_ascii=False), flush=True)
    except Exception:
        pass
    _write_json(out_dir / "batch_ingest_nav_results.json", results)

    if args.no_index:
        print("[index] skipped (--no-index); rebuild later with `nav index`", flush=True)
        return 1 if any(r["status"] == "failed" for r in results) else 0
    # Single writer rebuilds the index after worker docs have all been written.
    try:
        summary = build_index(out_dir, tree_dir=tree_dir)
        print("[index] " + json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(f"[index] FAILED: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 1 if any(r["status"] == "failed" for r in results) else 0


# ---------------------------------------------------------------------------
# Status report
# ---------------------------------------------------------------------------


def collect_report(plan: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from nav.verification import document_verification

    conv_root = Path(args.conversion_out).expanduser().resolve()
    tree_dir = Path(args.tree_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    for item in plan["items"]:
        doc_id = item["doc_id"]
        run_dir = conv_root / doc_id
        mf = run_dir / "run_manifest.json"
        conv: dict[str, Any] = {"status": "missing"}
        usage: dict[str, Any] = {}
        if mf.is_file():
            try:
                m = _read_json(mf)
                conv = {"status": m.get("status"), "model": m.get("model")}
                usage = m.get("usage_total") or {}
            except Exception:
                conv = {"status": "bad_manifest"}
        tree_file = tree_dir / f"{doc_id}.json"
        tree = {"exists": tree_file.is_file()}
        if tree_file.is_file():
            try:
                t = _read_json(tree_file)
                tree.update(
                    {
                        "nodes": len((t.get("tree") or {}).get("nodes") or []),
                        "blocks": len(t.get("blocks") or []),
                        "title_ok": (t.get("meta") or {}).get("title") == item["title"],
                        "doi_ok": (t.get("meta") or {}).get("doi") == item["doi"],
                    }
                )
            except Exception:
                tree["error"] = True
        doc_file = out_dir / "docs" / f"{doc_id}.json"
        nav = {"exists": doc_file.is_file()}
        if doc_file.is_file():
            try:
                d = _read_json(doc_file)
                v = document_verification(d)
                nav.update(
                    {
                        "verified": v["status"] == "verified",
                        "problems": v.get("problems") or [],
                        "node_reviews": len(d.get("node_reviews") or {}),
                        "model": (d.get("meta") or {}).get("model"),
                        "doi": (d.get("meta") or {}).get("doi"),
                        "title": (d.get("meta") or {}).get("title"),
                    }
                )
            except Exception as exc:
                nav["error"] = str(exc)
        rows.append(
            {
                "rank": item["rank"],
                "doc_id": doc_id,
                "doi": item["doi"],
                "title": item["title"],
                "conversion": conv,
                "usage_total": usage,
                "tree": tree,
                "nav": nav,
            }
        )
    summary = {
        "generated_at": _now(),
        "total": len(rows),
        "conversion_complete": sum(1 for r in rows if r["conversion"].get("status") == "complete"),
        "tree_written": sum(1 for r in rows if r["tree"].get("exists")),
        "nav_built": sum(1 for r in rows if r["nav"].get("exists")),
        "nav_verified": sum(1 for r in rows if r["nav"].get("verified")),
        "nav_unverified": sum(1 for r in rows if r["nav"].get("exists") and not r["nav"].get("verified")),
        "total_prompt_tokens": sum(int(r["usage_total"].get("prompt_tokens") or 0) for r in rows),
        "total_completion_tokens": sum(int(r["usage_total"].get("completion_tokens") or 0) for r in rows),
        "rows": rows,
    }
    return summary


def cmd_report(plan: dict[str, Any], args: argparse.Namespace) -> int:
    summary = collect_report(plan, args)
    out = Path(args.out).expanduser().resolve()
    _write_json(out / "batch_ingest_report.json", summary)
    print(
        json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CO2RR 测试文献前100篇核心批量入库（无 SI；不跑database/综述索引）")
    parser.add_argument("--plan-file", default=str(DEFAULT_PLAN))
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--conversion-out", default=str(DEFAULT_CONVERSION_OUT))
    parser.add_argument("--tree-dir", default=str(DEFAULT_TREE_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="从 PDF 目录生成前100篇计划（文件名解析标题/DOI）")
    p_plan.add_argument("--limit", type=int, default=100)
    p_plan.add_argument("--force", action="store_true")
    p_plan.set_defaults(func=lambda args: _cmd_plan(args))

    p_convert = sub.add_parser("convert", help="PDF→Markdown（分单元主文；显式 SI=[]）")
    p_convert.add_argument("--workers", type=int, default=1)
    p_convert.add_argument("--limit", type=int, default=None)
    p_convert.add_argument("--start-rank", type=int, default=1)
    p_convert.add_argument("--ranks", default=None, help="逗号分隔的 rank 列表，如 1,17,21")
    p_convert.add_argument("--force", action="store_true", help="force 重跑（prompt 变动时用于重转 main 单元；仍按单元 prompt hash 判缓存）")
    p_convert.set_defaults(func=lambda args: cmd_convert(load_plan(Path(args.plan_file)), args))

    p_classify = sub.add_parser("classify", help="用 AI 回填文章类型（读已有 units/main.md，不重转；写 run_manifest.article_type）")
    p_classify.add_argument("--workers", type=int, default=1)
    p_classify.add_argument("--limit", type=int, default=None)
    p_classify.add_argument("--start-rank", type=int, default=1)
    p_classify.add_argument("--ranks", default=None)
    p_classify.set_defaults(func=lambda args: cmd_classify(load_plan(Path(args.plan_file)), args))

    p_tree = sub.add_parser("tree", help="生成共享章节树（带文件名派生的规范标题/DOI）")
    p_tree.add_argument("--limit", type=int, default=None)
    p_tree.add_argument("--start-rank", type=int, default=1)
    p_tree.add_argument("--ranks", default=None)
    p_tree.add_argument("--force", action="store_true")
    p_tree.set_defaults(func=lambda args: cmd_tree(load_plan(Path(args.plan_file)), args))

    p_nav = sub.add_parser("nav", help="导航 guidance/gist（独立复核）+ 索引")
    p_nav.add_argument("--workers", type=int, default=1)
    p_nav.add_argument("--limit", type=int, default=None)
    p_nav.add_argument("--start-rank", type=int, default=1)
    p_nav.add_argument("--ranks", default=None)
    p_nav.add_argument("--no-index", action="store_true", help="本轮不重建 index.sqlite（多个 nav 进程并行时只让一个建索引）")
    p_nav.add_argument("--force", action="store_true")
    p_nav.add_argument("--review-rounds", type=int, default=4)
    p_nav.add_argument("--review-max-tokens", type=int, default=16384)
    # Some long papers exhaust 8192 reasoning+content tokens for guidance;
    # 32768 avoids needless LLMTruncatedError failures (observed on test100).
    p_nav.add_argument("--max-tokens", type=int, default=32768)
    p_nav.add_argument("--timeout", type=float, default=1200.0)
    p_nav.set_defaults(func=lambda args: cmd_nav(load_plan(Path(args.plan_file)), args))

    p_report = sub.add_parser("report", help="汇总各阶段计数/失败/用量")
    p_report.set_defaults(func=lambda args: cmd_report(load_plan(Path(args.plan_file)), args))

    args = parser.parse_args(argv)
    os.environ.setdefault(
        "CO2RR_429_JSONL", str(Path(args.out).expanduser().resolve() / "usage" / "429_events.jsonl")
    )
    return int(args.func(args) or 0)


def _cmd_plan(args: argparse.Namespace) -> int:
    if Path(args.plan_file).exists() and not args.force:
        print(f"计划已存在（--force 可覆盖）：{args.plan_file}")
        return 0
    plan = make_plan(Path(args.pdf_dir), int(args.limit))
    _write_json(Path(args.plan_file), plan)
    print(f"[plan] {len(plan['items'])} PDFs -> {args.plan_file}")
    for item in plan["items"][:3]:
        print(f"  {item['rank']:3d} {item['doc_id']} | {item['title'][:80]}")
    print("  ...")
    last = plan["items"][-1]
    print(f"  {last['rank']:3d} {last['doc_id']} | {last['title'][:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
