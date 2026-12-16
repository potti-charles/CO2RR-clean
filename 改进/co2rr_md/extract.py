"""Turn one paper folder into the multimodal input for a single DeepSeek call.

The program extracts what the API needs:
- PDF pages -> page images;
- DOCX -> text, tables and embedded images;
- XLSX/XLS -> Markdown tables;
- TXT -> text;
- ZIP -> file listing.

Everything semantic (chapters, references, figure/table identification and
placement) is left to the model.
"""

from __future__ import annotations

import base64
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import fitz
from PIL import Image
from docx import Document as WordDocument
from docx.table import Table as WordTable
from docx.text.paragraph import Paragraph as WordParagraph


SUPPORTED_SI = {".pdf", ".docx", ".xlsx", ".xls", ".txt", ".zip"}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


@dataclass
class PaperSpec:
    main: Path
    si: list[Path]


@dataclass
class ScanResult:
    papers: list[PaperSpec]
    si_dir: Optional[Path]
    warnings: list[str]


def _natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def _copy_marker_free(value: str) -> str:
    return re.sub(r"\s*[\(（][^)）]*[\)）]\s*$", "", value)


def _ascii_key(value: str) -> str:
    value = re.sub(r"\.(?:pdf|docx|xlsx?|txt|zip)$", "", value, flags=re.I)
    value = _copy_marker_free(value)
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _main_key(stem: str) -> str:
    # Elsevier names look like 1-s2.0-<PII>-main.pdf.
    stem = _copy_marker_free(stem)
    stem = re.sub(r"(?:[ _-]main)$", "", stem, flags=re.I)
    return _ascii_key(stem)


def _si_identity(path: Path, si_root: Path) -> str:
    # Include ancestor directory names because publisher folders such as
    # s41467-025-66673-0-si contain the only stable paper identifier.
    relative = path.relative_to(si_root)
    return _ascii_key(" ".join([relative.stem, *relative.parent.parts]))


def _looks_temporary(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    name = path.name
    return (
        "__macosx" in parts
        or name.startswith(".")
        or name.startswith("~$")
        or name.startswith("._")
    )


def _find_si_dir(root: Path, explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = root / path
        return path if path.is_dir() else None
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() in {
            "si", "supporting information", "supplementary information",
        }:
            return child
    return None


def _scan_si_files(si_dir: Optional[Path]) -> list[Path]:
    if si_dir is None or not si_dir.is_dir():
        return []
    return sorted(
        (
            path
            for path in si_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_SI
            and not _looks_temporary(path)
        ),
        key=lambda path: _natural_key(str(path.relative_to(si_dir))),
    )


def scan_papers(input_path: str | Path, si_dir_arg: Optional[str] = None) -> ScanResult:
    """Find main PDFs and assign each SI file to its most specific main PDF."""
    input_path = Path(input_path).expanduser()
    single_input_file = input_path.is_file()
    warnings: list[str] = []
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError("--input 为文件时必须是主文 PDF。")
        root = input_path.parent
        main_pdfs = [input_path]
    elif input_path.is_dir():
        root = input_path
        main_pdfs = sorted(
            (path for path in root.glob("*.pdf") if not _looks_temporary(path)),
            key=lambda path: _natural_key(path.name),
        )
    else:
        raise FileNotFoundError(f"输入路径不存在：{input_path}")

    si_dir = _find_si_dir(root, si_dir_arg)
    if si_dir_arg and si_dir is None:
        warnings.append(f"指定的 SI 目录不存在：{si_dir_arg}")
    si_files = _scan_si_files(si_dir)

    main_keys = [
        (path, _main_key(path.stem))
        for path in main_pdfs
        if len(_main_key(path.stem)) >= 6
    ]
    assigned: dict[Path, list[Path]] = {path: [] for path in main_pdfs}
    unmatched: list[Path] = []
    for si_path in si_files:
        identity = _si_identity(si_path, si_dir) if si_dir is not None else ""
        candidates = [
            (len(key), main_path)
            for main_path, key in main_keys
            if identity and key in identity
        ]
        if not candidates:
            unmatched.append(si_path)
            continue
        candidates.sort(key=lambda item: item[0], reverse=True)
        assigned[candidates[0][1]].append(si_path)

    if unmatched and not single_input_file:
        warnings.append(
            "以下 SI 文件未能根据文件名配对，未纳入转换："
            + ", ".join(
                str(path.relative_to(si_dir)) if si_dir else path.name
                for path in unmatched
            )
        )
    papers = [PaperSpec(main=path, si=assigned.get(path, [])) for path in main_pdfs]
    return ScanResult(papers=papers, si_dir=si_dir, warnings=warnings)


def _text_part(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _image_part(jpeg: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(jpeg).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
    }


def _jpeg_bytes(image: Image.Image) -> bytes:
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.split()[-1])
        image = background
    else:
        image = image.convert("RGB")
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85, optimize=True)
    return output.getvalue()


def _pdf_page_jpeg(page: "fitz.Page", dpi: int) -> bytes:
    pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return _jpeg_bytes(image)


def _pdf_parts(path: Path, role: str, dpi: int) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    with fitz.open(str(path)) as document:
        if document.needs_pass:
            raise ValueError(f"PDF 已加密：{path.name}")
        total = document.page_count
        if total == 0:
            raise ValueError(f"PDF 没有页面：{path.name}")
        for page_index in range(total):
            page = document[page_index]
            page_text = page.get_text("text").strip()
            parts.append(
                _text_part(
                    f"{role}《{path.name}》第 {page_index + 1}/{total} 页：\n\n"
                    "本页文本层（供核对化学式、数值、单位和符号；抽取顺序可能有误，"
                    "图表与版式以下方页面图像为准）：\n\n"
                    + (page_text if page_text else "（本页没有可提取的文本层）")
                )
            )
            parts.append(_image_part(_pdf_page_jpeg(page, dpi)))
    return parts


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if hasattr(value, "isoformat"):
        try:
            return str(value.isoformat())
        except Exception:
            pass
    return str(value)


def _rows_to_markdown(rows: list[list[Any]]) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [_cell_text(value) for value in row]
        while cells and cells[-1] == "":
            cells.pop()
        if any(cell.strip() for cell in cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    for row in cleaned:
        if len(row) < width:
            row.extend([""] * (width - len(row)))

    def escape(value: str) -> str:
        value = value.replace("|", "\\|")
        value = re.sub(r"\r?\n", "<br>", value)
        return re.sub(r"\s+", " ", value).strip()

    lines = [
        "| " + " | ".join(escape(cell) for cell in cleaned[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(escape(cell) for cell in row) + " |")
    return "\n".join(lines)


def _docx_paragraph_text(paragraph: Any) -> str:
    pieces: list[str] = []
    for node in paragraph._p.iter():
        if node.tag in (W + "t", M + "t"):
            pieces.append(node.text or "")
        elif node.tag == W + "tab":
            pieces.append(" ")
        elif node.tag in (W + "br", W + "cr"):
            pieces.append("\n")
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def _docx_heading_prefix(paragraph: Any) -> str:
    style_name = ""
    try:
        if paragraph.style is not None and paragraph.style.name:
            style_name = str(paragraph.style.name)
    except Exception:
        pass
    match = re.match(r"(?:Heading|标题)\s*(\d+)", style_name, re.I)
    if match:
        return "#" * min(4, int(match.group(1))) + " "
    p_style = paragraph._p.find(f".//{W}pStyle")
    if p_style is not None:
        value = p_style.get(W + "val", "")
        if re.fullmatch(r"\d+", value or ""):
            return "#" * min(4, int(value)) + " "
    return ""


def _docx_table_markdown(table: Any) -> str:
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    return _rows_to_markdown(rows)


def _docx_image_jpeg(blob: bytes) -> Optional[bytes]:
    try:
        with Image.open(io.BytesIO(blob)) as image:
            image.load()
            if image.width < 80 or image.height < 60:
                return None
            return _jpeg_bytes(image)
    except Exception:
        return None


def _docx_parts(path: Path) -> list[dict[str, Any]]:
    document = WordDocument(str(path))
    parts: list[dict[str, Any]] = [
        _text_part(f"SI 文件《{path.name}》（DOCX 内容，含表格与图片）：")
    ]
    buffer: list[str] = []
    image_number = 0

    def flush() -> None:
        if buffer:
            parts.append(_text_part("\n\n".join(buffer)))
            buffer.clear()

    for child in document.element.body.iterchildren():
        if child.tag == W + "p":
            paragraph = WordParagraph(child, document)
            text = _docx_paragraph_text(paragraph)
            if text:
                buffer.append(_docx_heading_prefix(paragraph) + text)
            for blip in child.iter(A + "blip"):
                relationship_id = blip.get(R + "embed")
                if not relationship_id:
                    continue
                related = document.part.related_parts.get(relationship_id)
                blob = getattr(related, "blob", None)
                if not blob:
                    continue
                jpeg = _docx_image_jpeg(blob)
                if jpeg is None:
                    continue
                flush()
                image_number += 1
                parts.append(
                    _text_part(
                        f"SI 文件《{path.name}》图片 {image_number}（原图紧随其后的文字可能是图注）："
                    )
                )
                parts.append(_image_part(jpeg))
        elif child.tag == W + "tbl":
            table = WordTable(child, document)
            markdown = _docx_table_markdown(table)
            if markdown:
                flush()
                parts.append(_text_part("表格：\n\n" + markdown))
    flush()
    return parts


def _xlsx_sheets(path: Path) -> list[tuple[str, list[list[Any]]]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，请安装 requirements.txt。") from exc
    workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sheets: list[tuple[str, list[list[Any]]]] = []
    try:
        for worksheet in workbook.worksheets:
            sheets.append(
                (worksheet.title, [list(row) for row in worksheet.iter_rows(values_only=True)])
            )
    finally:
        workbook.close()
    return sheets


def _xls_sheets(path: Path) -> list[tuple[str, list[list[Any]]]]:
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError("缺少 xlrd，请安装 requirements.txt。") from exc
    workbook = xlrd.open_workbook(str(path), on_demand=True)
    sheets: list[tuple[str, list[list[Any]]]] = []
    try:
        for sheet in workbook.sheets():
            rows: list[list[Any]] = []
            for row_index in range(sheet.nrows):
                rows.append(
                    [sheet.cell_value(row_index, col_index) for col_index in range(sheet.ncols)]
                )
            sheets.append((sheet.name, rows))
    finally:
        try:
            workbook.release_resources()
        except Exception:
            pass
    return sheets


def _workbook_parts(path: Path) -> list[dict[str, Any]]:
    sheets = _xlsx_sheets(path) if path.suffix.lower() == ".xlsx" else _xls_sheets(path)
    lines = [f"SI 文件《{path.name}》（工作簿数据）："]
    for name, rows in sheets:
        markdown = _rows_to_markdown(rows)
        lines.append(f"工作表：{name}\n\n{markdown or '（空工作表）'}")
    return [_text_part("\n\n".join(lines))]


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _txt_parts(path: Path) -> list[dict[str, Any]]:
    return [_text_part(f"SI 文件《{path.name}》（TXT 内容）：\n\n{_read_text(path)}")]


def _zip_parts(path: Path) -> list[dict[str, Any]]:
    entries: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/")
                if (
                    name.startswith("__MACOSX/")
                    or Path(name).name == ".DS_Store"
                    or Path(name).name.startswith("._")
                ):
                    continue
                entries.append((name, info.file_size))
    except zipfile.BadZipFile:
        entries = []
    listing = "\n".join(f"- {name}（{size} bytes）" for name, size in entries)
    content = listing or "（无法读取压缩包内文件清单）"
    return [
        _text_part(
            f"SI 文件《{path.name}》（ZIP 压缩包，含 {len(entries)} 个文件）：\n\n{content}"
        )
    ]


def _si_parts(path: Path, dpi: int) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_parts(path, "SI 文件", dpi)
    if suffix == ".docx":
        return _docx_parts(path)
    if suffix in {".xlsx", ".xls"}:
        return _workbook_parts(path)
    if suffix == ".txt":
        return _txt_parts(path)
    if suffix == ".zip":
        return _zip_parts(path)
    return [_text_part(f"SI 文件《{path.name}》为未支持的格式：{suffix}")]


def build_content_parts(paper: PaperSpec, page_dpi: int) -> list[dict[str, Any]]:
    """Build the single user message: main page images, then all SI content."""
    si_hint = (
        "和全部 SI 内容（包含页面图像、PDF 文本层、表格和数据）。"
        if paper.si
        else "。本次输入没有提供任何 SI 文件或补充材料内容。"
    )
    parts: list[dict[str, Any]] = [
        _text_part(
            "下面按顺序提供一篇论文的主文页面内容"
            + si_hint
            + "请站在整篇论文的角度处理，直接输出最终 Markdown。"
        )
    ]
    if not paper.si:
        parts.append(
            _text_part(
                "注意：本次输入未提供 SI 文件。请不要生成补充信息章节、SI 锚点或指向 SI 的内部链接；"
                "主文中的 Supplementary/Fig. S/Table S 等引用保留为普通文本即可。"
            )
        )
    parts.extend(_pdf_parts(paper.main, "主文", page_dpi))
    for si_path in paper.si:
        parts.extend(_si_parts(si_path, page_dpi))
    parts.append(
        _text_part(
            "以上是全部输入。请输出完整 Markdown，不要输出解释文字或代码围栏。"
        )
    )
    return parts
