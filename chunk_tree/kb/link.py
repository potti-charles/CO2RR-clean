"""One-command bridge between pdf_to_md (co2rr_md) and chunk_tree (kb).

pdf_to_md owns PDF/SI -> Markdown conversion (``co2rr_md.staged``);
chunk_tree owns Markdown -> chunks / labels / SQLite.
This module only composes the two, without copying either module's logic:

1. pdf_to_md's ``run_staged`` writes ``<markdown_root>/<doc_id>/run_manifest.json``
   plus ``document.raw.md``;
2. chunk_tree reads that same manifest: doc_id and canonical raw Markdown come from
   the manifest (``resolve_documents``), not from guessing file names;
3. ingest + build_index consume the converted documents.

The pdf_to_md directory is looked up next to chunk_tree (``CO2RR-clean/pdf_to_md``); its
``co2rr_md`` package is imported at call time, not modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config import ROOT, load_settings
from .index import build_index
from .pipeline import ingest_many, sanitize_doc_id

IMPROVEMENT_DIR = (ROOT.parent / "pdf_to_md").resolve()


class ImprovementLinkError(RuntimeError):
    pass


def _import_improvement_modules() -> tuple[Any, Any, Any]:
    staged_file = IMPROVEMENT_DIR / "co2rr_md" / "staged.py"
    if not staged_file.is_file():
        raise ImprovementLinkError(
            f"找不到 pdf_to_md 的 co2rr_md 包：{IMPROVEMENT_DIR}；"
            "请确认 pdf_to_md/ 与 chunk_tree/ 同在 CO2RR-clean 目录下。"
        )
    improvement_path = str(IMPROVEMENT_DIR)
    if improvement_path not in sys.path:
        sys.path.insert(0, improvement_path)
    try:
        from co2rr_md import config as conversion_config
        from co2rr_md import extract as conversion_extract
        from co2rr_md import staged as conversion_staged
    except Exception as exc:  # import-time dependency error is actionable here
        raise ImprovementLinkError(
            f"无法导入 pdf_to_md/co2rr_md（检查其依赖是否安装在当前解释器）：{type(exc).__name__}: {exc}"
        ) from exc
    return conversion_staged, conversion_extract, conversion_config


def _read_complete_manifest(run_dir: Path) -> dict[str, Any] | None:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("status") != "complete":
        return None
    outputs = data.get("outputs")
    if not isinstance(outputs, dict) or not outputs.get("raw_markdown"):
        return None
    if not data.get("doc_id"):
        return None
    return data


def collect_converted_run_dirs(markdown_root: str | Path) -> list[Path]:
    """Return all completed pdf_to_md staged run dirs below a wrapper markdown root.

    Supports both a single staged dir (``markdown_root/run_manifest.json``)
    and the per-document layout produced by :func:`run_from_pdf`
    (``markdown_root/<doc_id>/run_manifest.json``).  Later, ingest_many()
    re-checks the manifest, so a malformed manifest is not trusted twice.
    """
    root = Path(markdown_root).expanduser().resolve()
    candidates: list[Path] = []
    if not root.is_dir():
        return candidates
    if (root / "run_manifest.json").is_file():
        candidates.append(root)
    candidates.extend(sorted(p.parent for p in root.glob("*/run_manifest.json")))
    return [path for path in candidates if _read_complete_manifest(path) is not None]


def run_from_pdf(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    markdown_out: str | Path | None = None,
    si_dir: str | Path | None = None,
    doc_id: str | None = None,
    limit: int | None = None,
    model: str | None = None,
    base_url: str | None = None,
    page_dpi: int | None = None,
    conversion_max_tokens: int | None = None,
    ingest_max_tokens: int | None = None,
    review_rounds: int = 1,
    max_chars_per_call: int = 30000,
    build_index_after: bool = True,
) -> dict[str, Any]:
    """Run pdf_to_md conversion for PDF(s), then chunk_tree ingest + index.

    Conversion output is arranged per document under
    ``markdown_root/<doc_id>/`` (default ``<out_dir>/converted``).  Both stages
    use the same canonical doc_id: it is passed to pdf_to_md as its manifest doc_id
    and is later read back by chunk_tree from that manifest.
    """
    if limit is not None and limit <= 0:
        raise ValueError("--limit 必须大于 0")
    if review_rounds < 0:
        raise ValueError("--review-rounds 不能小于 0")
    if max_chars_per_call < 2000:
        raise ValueError("--max-chars-per-call 至少为 2000")
    input_path = Path(input_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    markdown_root = (
        Path(markdown_out).expanduser().resolve()
        if markdown_out is not None
        else (out_dir / "converted")
    )
    conversion_staged, conversion_extract, conversion_config = _import_improvement_modules()

    try:
        conversion_settings = conversion_config.load_settings(
            model=model,
            base_url=base_url,
            page_dpi=page_dpi,
            max_tokens=conversion_max_tokens,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise ImprovementLinkError(f"pdf_to_md 转换配置加载失败：{exc}") from exc
    try:
        ingest_settings = load_settings(
            model=model,
            base_url=base_url,
            max_tokens=ingest_max_tokens,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise ImprovementLinkError(f"chunk_tree 抽取配置加载失败：{exc}") from exc

    try:
        scan = conversion_extract.scan_papers(input_path, str(si_dir) if si_dir else None)
    except (OSError, ValueError) as exc:
        raise ImprovementLinkError(f"pdf_to_md 扫描 PDF/SI 失败：{exc}") from exc
    for warning in scan.warnings:
        print(f"[pdf_to_md 配对警告] {warning}")
    papers = list(scan.papers)
    if limit is not None:
        papers = papers[:limit]
    if not papers:
        raise ImprovementLinkError(f"没有找到主文 PDF：{input_path}")
    if doc_id is not None and len(papers) != 1:
        raise ValueError("--doc-id 只能用于单篇输入；多篇请不传或拆开运行。")

    plans: list[tuple[str, Any]] = []
    seen: dict[str, Path] = {}
    for paper in papers:
        canonical = sanitize_doc_id(doc_id) if doc_id is not None else sanitize_doc_id(Path(paper.main).stem)
        folded = canonical.casefold()
        if folded in seen:
            raise ValueError(
                f"doc_id 冲突：{canonical!r} 同时来自 {seen[folded]} 和 {paper.main}；"
                "请拆开运行或预先按论文指定 doc_id。"
            )
        seen[folded] = Path(paper.main)
        plans.append((canonical, paper))

    converted: list[dict[str, Any]] = []
    failed_conversions: list[dict[str, Any]] = []
    for canonical, paper in plans:
        target_dir = markdown_root / canonical
        print(f"[pdf_to_md→Markdown] {canonical}：{Path(paper.main).name}（SI 数={len(paper.si)}）")
        try:
            manifest = conversion_staged.run_staged(
                Path(paper.main),
                list(paper.si),
                target_dir,
                conversion_settings,
                canonical,
            )
            converted.append(
                {
                    "doc_id": canonical,
                    "run_dir": str(target_dir),
                    "outputs": manifest.get("outputs") or {},
                }
            )
        except Exception as exc:
            failed_conversions.append(
                {
                    "doc_id": canonical,
                    "source_pdf": str(paper.main),
                    "stage": "improvement_conversion",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[pdf_to_md 转换失败] {canonical}: {type(exc).__name__}: {exc}")

    # Include all completed converted docs below markdown_root (not only the
    # PDFs converted in this call), so a wrapper-managed corpus stays one
    # coherent ingest plan and previous docs are not mis-treated as stale.
    run_dirs = collect_converted_run_dirs(markdown_root)
    if not run_dirs:
        result: dict[str, Any] = {
            "input": str(input_path),
            "out_dir": str(out_dir),
            "markdown_root": str(markdown_root),
            "converted": converted,
            "failed_conversions": failed_conversions,
            "ingest": None,
            "index": None,
        }
        return result

    ingest_result = ingest_many(
        [str(path) for path in run_dirs],
        out_dir,
        ingest_settings,
        review_rounds=review_rounds,
        max_chars_per_call=max_chars_per_call,
    )
    index_manifest = None
    if build_index_after and ingest_result["manifest"].get("documents", 0) > 0:
        index_manifest = build_index(out_dir)
    return {
        "input": str(input_path),
        "out_dir": str(out_dir),
        "markdown_root": str(markdown_root),
        "converted": converted,
        "failed_conversions": failed_conversions,
        "ingest": ingest_result,
        "index": index_manifest,
    }


# Convenience alias for callers that prefer the shorter verb.
from_pdf = run_from_pdf
