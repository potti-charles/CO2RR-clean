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


def _iter_docx_blocks(container: Any, document: Any):
    """Yield paragraphs/tables in document order, including content controls."""
    for child in container.iterchildren():
        if child.tag == W + "p":
            yield "paragraph", WordParagraph(child, document)
        elif child.tag == W + "tbl":
            yield "table", WordTable(child, document)
        elif child.tag == W + "sdt":
            content = child.find(W + "sdtContent")
            if content is not None:
                yield from _iter_docx_blocks(content, document)
        elif child.tag == W + "customXml":
            yield from _iter_docx_blocks(child, document)


def _docx_cell_content_text(cell: Any, document: Any) -> str:
    """Cell text including paragraphs/images' surrounding text inside sdt and nested tables."""
    pieces: list[str] = []
    for kind, node in _iter_docx_blocks(cell._tc, document):
        if kind == "paragraph":
            text = _docx_paragraph_text(node)
            if text:
                pieces.append(text)
        else:
            nested_rows: list[str] = []
            for row in node.rows:
                nested_rows.append(
                    " | ".join(_docx_cell_content_text(nested_cell, document) for nested_cell in row.cells)
                )
            if nested_rows:
                pieces.extend(nested_rows)
    return "\n".join(pieces)


def _docx_table_markdown(table: Any, document: Any) -> str:
    rows = [
        [_docx_cell_content_text(cell, document) for cell in row.cells]
        for row in table.rows
    ]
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

    def append_blip_image(blip: Any, note: str) -> None:
        nonlocal image_number
        relationship_id = blip.get(R + "embed")
        if not relationship_id:
            return
        related = document.part.related_parts.get(relationship_id)
        blob = getattr(related, "blob", None)
        if not blob:
            return
        jpeg = _docx_image_jpeg(blob)
        flush()
        image_number += 1
        if jpeg is None:
            parts.append(
                _text_part(
                    f"[抽取警告] SI 文件《{path.name}》图片 {image_number} {note}，"
                    "但无法解码或尺寸过小，未发送给模型。"
                )
            )
            return
        parts.append(
            _text_part(f"SI 文件《{path.name}》图片 {image_number}（{note}）：")
        )
        parts.append(_image_part(jpeg))

    def process_paragraph(paragraph: Any) -> None:
        text = _docx_paragraph_text(paragraph)
        if text:
            buffer.append(_docx_heading_prefix(paragraph) + text)
        for blip in paragraph._p.iter(A + "blip"):
            append_blip_image(blip, "原图紧随其后的文字可能是图注")

    def process_table(table: Any) -> None:
        flush()
        markdown = _docx_table_markdown(table, document)
        if markdown:
            parts.append(_text_part("表格：\n\n" + markdown))
        # Also pick up pictures located inside table cells (including nested tables/sdt).
        for blip in table._tbl.iter(A + "blip"):
            append_blip_image(blip, "位于表格单元格内；紧随其后的文字可能是图注")

    for kind, node in _iter_docx_blocks(document.element.body, document):
        if kind == "paragraph":
            process_paragraph(node)
        else:
            process_table(node)
    flush()
    return parts


def _xlsx_sheets(path: Path) -> list[tuple[str, list[list[Any]]]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，请安装 requirements.txt。") from exc
    from itertools import zip_longest

    values_book = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    formulas_book = openpyxl.load_workbook(str(path), read_only=True, data_only=False)
    sheets: list[tuple[str, list[list[Any]]]] = []
    try:
        for value_sheet, formula_sheet in zip(values_book.worksheets, formulas_book.worksheets):
            rows: list[list[Any]] = []
            value_rows = value_sheet.iter_rows(values_only=True)
            formula_rows = formula_sheet.iter_rows(values_only=True)
            for value_row, formula_row in zip_longest(value_rows, formula_rows, fillvalue=()):
                value_row = tuple(value_row or ())
                formula_row = tuple(formula_row or ())
                width = max(len(value_row), len(formula_row))
                row: list[Any] = []
                for column in range(width):
                    cached = value_row[column] if column < len(value_row) else None
                    entered = formula_row[column] if column < len(formula_row) else None
                    if isinstance(entered, str) and entered.startswith("="):
                        if cached is not None:
                            row.append(cached)
                        else:
                            row.append(f"[公式，无缓存结果] {entered}")
                    else:
                        row.append(cached if cached is not None else entered)
                rows.append(row)
            sheets.append((value_sheet.title, rows))
    finally:
        values_book.close()
        formulas_book.close()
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


def _zip_unicode_path_name(info: zipfile.ZipInfo, raw_name: Optional[bytes]) -> Optional[str]:
    """Read Info-ZIP Unicode Path extra field 0x7075 when present and valid."""
    extra = info.extra or b""
    position = 0
    while position + 4 <= len(extra):
        field_id = int.from_bytes(extra[position : position + 2], "little")
        size = int.from_bytes(extra[position + 2 : position + 4], "little")
        position += 4
        data = extra[position : position + size]
        position += size
        if field_id != 0x7075 or len(data) < 5 or data[0] != 1:
            continue
        if raw_name is not None:
            import zlib

            expected_crc = int.from_bytes(data[1:5], "little")
            if zlib.crc32(raw_name) & 0xFFFFFFFF != expected_crc:
                continue
        try:
            return data[5:].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def _decode_zip_filename(info: zipfile.ZipInfo) -> tuple[str, Optional[str]]:
    """Undo zipfile's CP437 fallback for unmarked UTF-8/GB18030/NFC names."""
    if info.flag_bits & 0x800:
        return info.filename, None
    try:
        # zipfile decodes unflagged non-ASCII bytes as CP437; round-trip to raw bytes.
        raw_name = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename, "ZIP 条目名不是可往返的 CP437/UTF-8，无法恢复原始字节。"
    unicode_name = _zip_unicode_path_name(info, raw_name)
    if unicode_name is not None:
        return unicode_name, None
    if raw_name.isascii():
        return info.filename, None
    for encoding in ("utf-8", "gb18030"):
        try:
            return raw_name.decode(encoding), None
        except UnicodeDecodeError:
            continue
    return info.filename, "ZIP 条目名无法可靠解码，以下按 zipfile 默认显示。"


def _zip_parts(path: Path) -> list[dict[str, Any]]:
    entries: list[tuple[str, int]] = []
    warnings: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                decoded_name, warning = _decode_zip_filename(info)
                if warning:
                    warnings.append(warning)
                name = decoded_name.replace("\\", "/")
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
    if warnings:
        content += "\n\n[文件名解码警告] " + "；".join(dict.fromkeys(warnings))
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
