"""Markdown -> DOCX converter for the report (subset: headings, tables, images,
bullets, code fences, display math, inline bold/code).

    python tools/md_to_docx.py report/report.md report/report.docx

Kept deliberately small: the input is our own report.md, not arbitrary markdown.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(".").resolve()
BODY_FONT = "宋体"
HEAD_FONT = "黑体"
ASCII_FONT = "Times New Roman"
MONO_FONT = "Consolas"


def set_run_font(run, ascii_font=ASCII_FONT, east_asia=BODY_FONT, size=None, bold=None):
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_inline(paragraph, text: str, base_size=10.5):
    """Render **bold** and `code` inside a paragraph."""
    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
    for chunk in token_re.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            set_run_font(run, size=base_size, bold=True)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            set_run_font(run, ascii_font=MONO_FONT, east_asia=MONO_FONT, size=base_size - 1)
        else:
            run = paragraph.add_run(chunk)
            set_run_font(run, size=base_size)



def _mark_row(row, header: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    if header:
        tr_pr.append(OxmlElement("w:tblHeader"))

def add_code_block(doc, lines):
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Inches(0.25)
        run = p.add_run(line if line else " ")
        set_run_font(run, ascii_font=MONO_FONT, east_asia=BODY_FONT, size=9)


def add_math(doc, lines):
    text = " ".join(line.strip() for line in lines).strip()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, ascii_font="Cambria Math", east_asia=BODY_FONT, size=11)


def add_table(doc, rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = []
    for raw in rows[1:]:
        cells = [c.strip().replace("\\|", "|") for c in raw.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        body.append(cells)

    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _mark_row(table.rows[0], header=True)
    for i, cell_text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(cell_text.replace("**", ""))
        set_run_font(run, size=9.5, bold=True)
    for cells in body:
        row = table.add_row()
        _mark_row(row)
        for i, cell_text in enumerate(cells[: len(header)]):
            cell = row.cells[i]
            cell.text = ""
            add_inline(cell.paragraphs[0], cell_text.replace("**", ""), base_size=9.5)
    doc.add_paragraph()


def convert(md_path: Path, docx_path: Path) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = ASCII_FONT
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.25

    for name, size in (("Heading 1", 18), ("Heading 2", 14), ("Heading 3", 12)):
        style = doc.styles[name]
        style.font.name = ASCII_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("$$"):
            block = [stripped[2:]]
            if stripped.endswith("$$") and len(stripped) > 4:
                add_math(doc, [stripped[2:-2]])
                i += 1
                continue
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("$$"):
                block.append(lines[i])
                i += 1
            i += 1
            add_math(doc, block)
            continue

        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            add_code_block(doc, block)
            continue

        if stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if match:
                alt, rel = match.groups()
                image_path = (ROOT / rel).resolve()
                if image_path.exists():
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(image_path), width=Inches(6.1))
                    caption = doc.add_paragraph()
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = caption.add_run(alt)
                    set_run_font(run, size=9)
                    run.italic = True
                else:
                    print(f"[warn] missing image: {image_path}")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            add_table(doc, rows)
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(text)
                set_run_font(run, ascii_font=HEAD_FONT, east_asia=HEAD_FONT, size=20, bold=True)
                run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
            else:
                doc.add_heading(text, level=min(level - 1, 3))
            i += 1
            continue

        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, stripped[2:])
            i += 1
            continue

        if re.match(r"^\d+\.\s", stripped):
            # explicit numbers: Word's List Number style keeps counting across
            # separate lists in the document, so headings like "9. 结论" would
            # start at 4 instead of 1.
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            add_inline(p, stripped)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        p = doc.add_paragraph()
        add_inline(p, stripped)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "report/report.md")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "report/report.docx")
    convert(src, dst)
    print(f"wrote {dst} ({dst.stat().st_size/1024:.0f} KB)")
