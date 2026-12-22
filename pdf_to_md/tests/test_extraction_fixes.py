from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches
from openpyxl import Workbook
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
SI_ROOT = Path(r"C:\Users\61888\Desktop\CO2RRC2+文献\SI")
sys.path.insert(0, str(ROOT))
from co2rr_md import extract, staged

TMP = Path(tempfile.mkdtemp(prefix="co2rr_extract_test_"))
checks: list[str] = []


def ok(name: str, detail: str = "") -> None:
    checks.append(name)
    print("PASS", name, detail)


# ---------- 1. DOCX: image inside a table cell + text in content controls ----------
pic_buf = io.BytesIO()
Image.new("RGB", (160, 120), (30, 120, 200)).save(pic_buf, format="PNG")
pic_buf.seek(0)
doc = Document()
doc.add_paragraph("before table")
table = doc.add_table(rows=1, cols=2)
cell_left = table.cell(0, 0)
cell_left.paragraphs[0].add_run("inside cell text; ")
cell_left.paragraphs[0].add_run().add_picture(pic_buf, width=Inches(1.2))
# Replace the second cell's ordinary paragraph with block-level content-control text.
cell_right = table.cell(0, 1)
for child in list(cell_right._tc):
    if child.tag == qn("w:p"):
        cell_right._tc.remove(child)
sdt_cell = parse_xml(
    f'<w:sdt {nsdecls("w")}><w:sdtPr/><w:sdtContent>'
    '<w:p><w:r><w:t>text inside cell control</w:t></w:r></w:p>'
    '</w:sdtContent></w:sdt>'
)
cell_right._tc.append(sdt_cell)
doc.add_paragraph("caption after table")
sdt_body = parse_xml(
    f'<w:sdt {nsdecls("w")}><w:sdtPr/><w:sdtContent>'
    '<w:p><w:r><w:t>text inside body control</w:t></w:r></w:p>'
    '</w:sdtContent></w:sdt>'
)
doc.element.body.sectPr.addprevious(sdt_body)
doc.add_paragraph("after content control")
docx_path = TMP / "controls_and_table_image.docx"
doc.save(str(docx_path))

parts = extract._docx_parts(docx_path)
texts = "\n".join(p["text"] for p in parts if p["type"] == "text")
images = [p for p in parts if p["type"] == "image_url"]
for required in ["before table", "inside cell text", "text inside cell control", "caption after table", "text inside body control", "after content control"]:
    assert required in texts, f"missing DOCX text: {required}"
assert len(images) == 1, f"table-cell image not sent exactly once: {len(images)}"
assert "位于表格单元格内" in texts
order = [texts.index(x) for x in ["before table", "inside cell text", "text inside cell control", "caption after table", "text inside body control", "after content control"]]
assert order == sorted(order), order
ok("DOCX 表格单元格里的图片已发送", f"图片数={len(images)}，位置标记正确")
ok("DOCX 表格/正文内容控件文本按顺序保留", f"文本顺序={order}")

target_docx = SI_ROOT / "1-s2.0-S0042207X24000630-mmc1.docx"
target_parts = extract._docx_parts(target_docx)
target_text = "\n".join(p["text"] for p in target_parts if p["type"] == "text")
target_images = [p for p in target_parts if p["type"] == "image_url"]
assert len(target_images) == 8, len(target_images)
for required in ["Fig. S1.", "Fig. S7.", "Table S1", "Table S2", "Reference electrode calibration"]:
    assert required in target_text, required
ok("目标 DOCX 回归：8 张原图、图表题注和正文仍在", f"文本片段={sum(p['type']=='text' for p in target_parts)}，图片={len(target_images)}")

# ---------- 2. XLSX: uncached formulas survive; cached formula result is preferred ----------
wb = Workbook()
ws = wb.active
ws.title = "Formulas"
ws["A1"] = "kind"
ws["B1"] = "value"
ws["A2"] = "ordinary_number"
ws["B2"] = 2
ws["A3"] = "uncached_formula"
ws["B3"] = "=1+1"
ws["A4"] = "cached_formula"
ws["B4"] = "=B2*3"
raw_xlsx = TMP / "formula_raw.xlsx"
wb.save(raw_xlsx)
xlsx_path = TMP / "formula_mix.xlsx"
with zipfile.ZipFile(raw_xlsx) as src, zipfile.ZipFile(xlsx_path, "w", zipfile.ZIP_DEFLATED) as dst:
    for info in src.infolist():
        data = src.read(info.filename)
        if info.filename == "xl/worksheets/sheet1.xml":
            xml = data.decode("utf-8")
            assert "<f>B2*3</f><v></v>" in xml
            data = xml.replace("<f>B2*3</f><v></v>", "<f>B2*3</f><v>6</v>").encode("utf-8")
        dst.writestr(info, data)

sheets = extract._xlsx_sheets(xlsx_path)
assert len(sheets) == 1 and sheets[0][0] == "Formulas"
rows = sheets[0][1]
assert rows[0] == ["kind", "value"], rows[0]
assert rows[1] == ["ordinary_number", 2], rows[1]
assert rows[2][1] == "[公式，无缓存结果] =1+1", rows[2]
assert rows[3][1] == 6, rows[3]
workbook_text = "\n".join(p["text"] for p in extract._workbook_parts(xlsx_path) if p["type"] == "text")
assert "[公式，无缓存结果] =1+1" in workbook_text and "| cached_formula | 6 |" in workbook_text
ok("XLSX 未缓存公式保留原式并显式标注", repr(rows[2][1]))
ok("XLSX 有缓存公式优先取计算结果", repr(rows[3][1]))

# Sidecar CSV conversion follows the same formula-safe extraction.
asset = staged._save_asset(xlsx_path, TMP / "assets")
csv_file = Path(asset["csv_files"][0]["path"])
with csv_file.open(encoding="utf-8-sig", newline="") as fh:
    csv_rows = list(csv.reader(fh))
assert csv_rows[2][1] == "[公式，无缓存结果] =1+1" and csv_rows[3][1] == "6", csv_rows
ok("旁路 CSV 同样保留未缓存公式", csv_rows[2][1])

real_xlsx = SI_ROOT / "s41467-025-66140-w-si" / "41467_2025_66140_MOESM3_ESM.xlsx"
real_sheets = extract._xlsx_sheets(real_xlsx)
real_rows = sum(len(rows) for _, rows in real_sheets)
real_placeholders = sum(str(cell).startswith("[公式，无缓存结果]") for _, rows in real_sheets for row in rows for cell in row)
print("REAL_XLSX", real_xlsx.name, "sheets", len(real_sheets), "rows", real_rows, "uncached_formula_placeholders", real_placeholders)
assert len(real_sheets) > 0 and real_rows > 0
ok("真实 XRD 坐标工作簿回归读取成功", f"sheets={len(real_sheets)}, rows={real_rows}, formulas_without_cache={real_placeholders}")

# ---------- 3. ZIP: actual garbled names and synthetic encodings ----------
real_zip = SI_ROOT / "s41467-025-66673-0-si" / "41467_2025_66673_MOESM3_ESM.zip"
before_names = []
with zipfile.ZipFile(real_zip) as z:
    for info in z.infolist():
        before_names.append(info.filename)
parts_zip = extract._zip_parts(real_zip)
zip_text = "\n".join(p["text"] for p in parts_zip if p["type"] == "text")
assert "ΓÇÆ" not in zip_text and "ΓÇ" not in zip_text
assert "C–C coupling" in zip_text or "C‒C coupling" in zip_text or "C—C coupling" in zip_text, zip_text[:1200]
assert "[文件名解码警告]" not in zip_text
recovered = [line for line in zip_text.splitlines() if "coupling" in line]
ok("真实有乱码的 ZIP 文件名已恢复", f"原乱码条目={sum('ΓÇ' in x for x in before_names)}，恢复示例={recovered[0][:120]}")

# Synthetic legacy ZIPs with truly unmarked raw filename bytes (Python's zipfile
# writer always sets the UTF-8 flag for non-ASCII names, so emit the bytes manually).
def cp437_legacy(raw: bytes) -> str:
    return raw.decode("cp437")


syn_zip = TMP / "zip_names_synthetic.zip"
import struct, zlib
raw_entries = [
    (b"report-\xe2\x80\x93-utf8.txt", b"utf8", b""),
    ("测试数据.txt".encode("gb18030"), b"gbk", b""),
    (b"bad-\x81", b"bad", b""),
]
raw = b"ascii_fallback.txt"
uni = "Unicode路径文件.txt".encode("utf-8")
payload = struct.pack("<BI", 1, zlib.crc32(raw) & 0xFFFFFFFF) + uni
extra = struct.pack("<HH", 0x7075, len(payload)) + payload
raw_entries.append((raw, b"unicode-extra", extra))
local_blob = b""
central_blob = b""
offset = 0
for name, data, extra in raw_entries:
    crc = zlib.crc32(data) & 0xFFFFFFFF
    local = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0, crc, len(data), len(data), len(name), len(extra)) + name + extra + data
    central = struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 0, 0, 0, crc, len(data), len(data), len(name), len(extra), 0, 0, 0, 0, offset) + name + extra
    local_blob += local
    central_blob += central
    offset += len(local)
eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(raw_entries), len(raw_entries), len(central_blob), len(local_blob), 0)
syn_zip.write_bytes(local_blob + central_blob + eocd)
with zipfile.ZipFile(syn_zip) as z:
    assert all((i.flag_bits & 0x800) == 0 for i in z.infolist()), [(i.filename, i.flag_bits) for i in z.infolist()]
syn_text = "\n".join(p["text"] for p in extract._zip_parts(syn_zip) if p["type"] == "text")
assert "report-–-utf8.txt" in syn_text
assert "测试数据.txt" in syn_text
assert "Unicode路径文件.txt" in syn_text
assert "[文件名解码警告]" in syn_text
ok("合成 ZIP：未标 UTF-8、GB18030、Unicode Path 扩展均正确解码；坏字节有显式警告")

print("\nSUMMARY", json.dumps({"passed": len(checks), "checks": checks, "tmp": str(TMP)}, ensure_ascii=False))
