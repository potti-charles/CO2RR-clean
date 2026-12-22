"""主文输入解析：只用主文，绝不碰 SI。

- 接受 pdf_to_md/out 的主文单位 Markdown 或普通主文 Markdown；
- 若误传带 SI / 图片复核附录的合订稿，在内存中确定性地截断，不改源文件；
- 输入发现会优先使用 staged run 的 units/main.md，其次 manifest 指向的
  canonical raw_markdown，最后才是目录顶层的主文 Markdown。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_STOP_HEADING_WORDS = re.compile(
    r"(supplement(?:ary|al)?\s+(?:information|materials?|data)"
    r"|supporting\s+(?:information|materials?|data)"
    r"|补充信息|补充材料|支持信息"
    r"|references|bibliography|参考文献"
    r"|acknowledg(?:e)?ments?|致谢"
    r"|author\s+contributions?|作者贡献"
    r"|funding|基金|利益冲突"
    r"|conflict\s+of\s+interest|competing\s+interests?"
    r"|declaration\s+of\s+competing\s+interest"
    r"|图片(?:独立)?复核|image\s+review\s+appendix)",
    re.IGNORECASE,
)

_EXCLUDED_MD_NAMES = {
    "figure_reviews.md",
    "document.reviewed.md",
    "document.raw.md",
    "readme.md",
}
_GENERATED_SI_NAME = re.compile(r"^(?:si|supp|supplement(?:ary)?)[_-]", re.IGNORECASE)


@dataclass(frozen=True)
class MainTextResult:
    text: str
    stopped_at_line: int | None = None  # 1-based line in the original file
    stopped_at_heading: str | None = None

    def as_meta(self) -> dict[str, object]:
        return {
            "stopped_at_line": self.stopped_at_line,
            "stopped_at_heading": self.stopped_at_heading,
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_doc_id(value: str) -> str:
    base = re.sub(r"[^\w.-]+", "_", str(value).strip(), flags=re.UNICODE).strip("._")
    return base or "doc"


def extract_main_text(markdown: str) -> MainTextResult:
    """Cut at the first heading that starts SI / appendix / references etc.

    Only *heading* lines are considered, so a normal sentence mentioning
    "Supporting Information" is not cut. The source file is never modified.
    """
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    for index, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if not match:
            continue
        heading = match.group(2).strip()
        if _STOP_HEADING_WORDS.search(heading):
            kept = "\n".join(lines[:index]).rstrip()
            return MainTextResult(kept + ("\n" if kept else ""), index + 1, heading)
    return MainTextResult(text.rstrip() + ("\n" if text.strip() else ""))


def _read_manifest(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _manifest_doc_id_for_file(path: Path) -> str | None:
    for base in (path.parent, path.parent.parent):
        data = _read_manifest(base / "run_manifest.json")
        if data and data.get("doc_id"):
            return sanitize_doc_id(str(data["doc_id"]))
    return None


def _manifest_main_path(run_dir: Path, manifest: dict) -> Path | None:
    """Prefer the clean main-only unit; fall back to manifest raw markdown."""
    unit = run_dir / "units" / "main.md"
    if unit.is_file():
        return unit
    outputs = manifest.get("outputs") if isinstance(manifest.get("outputs"), dict) else {}
    raw = outputs.get("raw_markdown") if isinstance(outputs, dict) else None
    if raw:
        candidate = Path(str(raw))
        if not candidate.is_absolute():
            candidate = run_dir / candidate
        if not candidate.is_file():
            candidate = run_dir / Path(str(raw)).name
        if candidate.is_file():
            return candidate
    return None


def _is_generated_si_name(path: Path) -> bool:
    return bool(_GENERATED_SI_NAME.search(path.stem))


def discover_inputs(inputs: str | Path | list | tuple, doc_id: str | None = None) -> list[tuple[str, Path]]:
    """Resolve input paths to ``(doc_id, main_markdown_path)``.

    Supported forms:
    - one main-text .md file (explicit doc id or manifest-derived id);
    - a pdf_to_md staged run directory with run_manifest.json (prefer units/main.md);
    - a directory containing units/main.md;
    - a directory of top-level main-text .md files (no recursion; derived
      figure reviews and raw merged docs are skipped).
    """
    if isinstance(inputs, (str, Path)):
        raw_inputs = [inputs]
    else:
        raw_inputs = list(inputs)
    plans: list[tuple[str, Path]] = []

    for raw in raw_inputs:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"输入路径不存在：{path}")
        if path.is_file():
            if path.suffix.lower() != ".md":
                raise ValueError(f"输入不是 Markdown：{path}")
            if _is_generated_si_name(path):
                raise ValueError(f"这看起来是 SI Markdown，不进入导航：{path}")
            chosen = sanitize_doc_id(doc_id) if doc_id else (
                _manifest_doc_id_for_file(path) or sanitize_doc_id(path.stem)
            )
            plans.append((chosen, path))
            continue
        if not path.is_dir():
            raise ValueError(f"不支持的输入：{path}")

        manifest = _read_manifest(path / "run_manifest.json")
        if manifest:
            if not manifest.get("doc_id"):
                raise ValueError(f"run_manifest.json 缺少 doc_id：{path / 'run_manifest.json'}")
            main_path = _manifest_main_path(path, manifest)
            if main_path is None:
                raise FileNotFoundError(
                    f"manifest 对应目录里找不到 units/main.md 或 outputs.raw_markdown：{path}"
                )
            chosen = sanitize_doc_id(str(doc_id) if doc_id else str(manifest["doc_id"]))
            plans.append((chosen, main_path))
            continue

        unit = path / "units" / "main.md"
        if unit.is_file():
            chosen = sanitize_doc_id(doc_id) if doc_id else sanitize_doc_id(path.name)
            plans.append((chosen, unit))
            continue

        files = sorted(
            item
            for item in path.glob("*.md")
            if item.is_file()
            and item.name.lower() not in _EXCLUDED_MD_NAMES
            and not item.name.startswith("~$")
            and not _is_generated_si_name(item)
        )
        if not files:
            raise FileNotFoundError(
                f"目录顶层没有可用的主文 Markdown：{path}；"
                "请传具体主文文件、含 units/main.md 的目录或带 run_manifest.json 的 run 目录。"
            )
        for item in files:
            chosen = sanitize_doc_id(doc_id) if doc_id else (
                _manifest_doc_id_for_file(item) or sanitize_doc_id(item.stem)
            )
            plans.append((chosen, item))

    if doc_id is not None and len(plans) > 1:
        raise ValueError("--doc-id 只能用于单篇输入；多篇请拆开运行或使用 manifest doc_id。")

    seen: dict[str, Path] = {}
    for chosen, path in plans:
        key = chosen.casefold()
        if key in seen:
            raise ValueError(
                f"doc_id 冲突：{chosen!r} 同时来自 {seen[key]} 和 {path}。请拆开运行或指定 --doc-id。"
            )
        seen[key] = path
    return plans
