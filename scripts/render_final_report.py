#!/usr/bin/env python3
"""Render the full report or a compact Markdown section using ReportLab and system fonts.

Use a Python with reportlab and Pillow installed (the Codex bundled runtime works).
Supports the report's paragraphs, headings, tables, links, images and page breaks.
"""
import argparse
import html
import re
from pathlib import Path
from urllib.parse import quote

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/FINAL_REPORT.md"
OUTPUT = ROOT / "output/pdf/dppo-correlated-noise-final-report.pdf"
REPO = "https://github.com/yluo5820/DRL-dppo-extension/blob/main/"


def register_fonts():
    candidates = [
        (Path("/System/Library/Fonts/Supplemental"), "Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"),
    ]
    for folder, normal, bold, italic in candidates:
        if all((folder / p).exists() for p in [normal, bold, italic]):
            for name, file in [("Report", normal), ("Report-Bold", bold), ("Report-Italic", italic)]:
                pdfmetrics.registerFont(TTFont(name, str(folder / file)))
            pdfmetrics.registerFontFamily("Report", normal="Report", bold="Report-Bold", italic="Report-Italic", boldItalic="Report-Bold")
            return
    raise RuntimeError("Install Arial or DejaVu Sans fonts before rendering")


def link_url(target):
    if "://" in target:
        return target
    path, sep, anchor = target.partition("#")
    resolved = (SOURCE.parent / path).resolve().relative_to(ROOT)
    return REPO + quote(str(resolved)) + (sep + anchor if sep else "")


def inline(text):
    text = text.replace("—", " - ").replace("–", "-").replace("−", "-").replace("‑", "-")
    text = html.escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: '<link href="' + html.escape(link_url(html.unescape(m[2])), quote=True) + '" color="#2259a6">' + m[1] + '</link>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" size="8.4">\1</font>', text)
    return text


def main():
    global SOURCE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--compact", action="store_true", help="Use a dense manuscript-section layout")
    args = parser.parse_args()
    SOURCE, OUTPUT = args.source.resolve(), args.output.resolve()
    register_fonts()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    width, height = A4
    content_width = width - 88
    body = ParagraphStyle("Body", fontName="Report", fontSize=10.1, leading=14.1, spaceAfter=8, textColor=colors.HexColor("#202b38"), alignment=TA_LEFT)
    styles = {
        "body": body,
        "title": ParagraphStyle("Title", parent=body, fontName="Report-Bold", fontSize=20, leading=25, spaceAfter=13, textColor=colors.HexColor("#132f51")),
        "heading": ParagraphStyle("Heading", parent=body, fontName="Report-Bold", fontSize=13.3, leading=18, spaceBefore=9, spaceAfter=9, keepWithNext=True, textColor=colors.HexColor("#132f51")),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=8.4, leading=11.3, spaceAfter=0),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8.3, leading=11.2, textColor=colors.HexColor("#566273"), spaceAfter=10),
    }
    if args.compact:
        body.fontSize, body.leading, body.spaceAfter = 10.1, 13.2, 6
        styles["title"].fontSize, styles["title"].leading, styles["title"].spaceAfter = 16, 20, 8
        styles["cell"].leading = 10.3
        styles["caption"].fontSize, styles["caption"].leading, styles["caption"].spaceAfter = 8, 10, 6
    lines = SOURCE.read_text().splitlines()
    story, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- pagebreak -->":
            story.append(PageBreak()); i += 1; continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["title"])); i += 1; continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["heading"])); i += 1; continue
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip()); i += 1
            cells = [[s.strip() for s in row.strip("|").split("|")] for row in table_lines]
            cells = [row for row in cells if not all(re.fullmatch(r":?-+:?", c) for c in row)]
            ncols = len(cells[0])
            proportions = ({2: [.36, .64], 3: [.4, .3, .3], 4: [.17, .38, .14, .31],
                            5: [.24, .18, .18, .17, .23], 7: [.27, .105, .105, .105, .14, .14, .135]}).get(ncols, [1/ncols]*ncols)
            # Comparison and conclusion tables benefit from balanced prose columns.
            if cells[0][0].startswith("Supported"):
                proportions = [.5, .5]
            if args.compact:
                proportions = {3: [.25, .4, .35], 4: [.32, .24, .19, .25]}.get(ncols, proportions)
            rendered = [[Paragraph(inline(("**"+c+"**") if j==0 else c), styles["cell"]) for c in row] for j,row in enumerate(cells)]
            table = Table(rendered, colWidths=[content_width*p for p in proportions], repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e9eff7")),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f7f9fb")]),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
                ("LEFTPADDING", (0,0), (-1,-1), 6), ("RIGHTPADDING", (0,0), (-1,-1), 6),
                ("TOPPADDING", (0,0), (-1,-1), 4 if args.compact else 6),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4 if args.compact else 6),
                ("LINEBELOW", (0,0), (-1,0), .5, colors.HexColor("#b9c9de")),
            ]))
            story.extend([table, Spacer(1, 6 if args.compact else 10)]); continue
        match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if match:
            path = (SOURCE.parent / match[2]).resolve()
            picture = Image(str(path))
            picture.drawHeight *= content_width / picture.drawWidth
            picture.drawWidth = content_width
            story.extend([picture, Spacer(1, 4 if args.compact else 7)])
            i += 1; continue
        paragraph = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![", "<!--")):
            paragraph.append(lines[i].strip()); i += 1
        style = "caption" if args.compact and line.startswith(("Figure ", "Sources:")) else "body"
        story.append(Paragraph(inline(" ".join(paragraph)), styles[style]))

    def page_frame(canvas, doc):
        canvas.saveState()
        canvas.setFont("Report", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(44, height-28, "DPPO / Course project" if args.compact else "DPPO / Correlated-noise investigation")
        canvas.drawRightString(width-44, height-28, "Working project section" if args.compact else "Final report - December 5, 2026")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.line(44, 33, width-44, 33)
        canvas.drawString(44, 21, "December 5, 2026" if args.compact else "Released-checkpoint fine-tuning and controlled mechanism analysis")
        canvas.drawRightString(width-44, 21, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=45, bottomMargin=45,
                            title=next((line[2:] for line in lines if line.startswith("# ")), SOURCE.stem),
                            author="DRL course project", subject="DPPO reproduction and correlated-noise mechanism study")
    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    print(OUTPUT)


if __name__ == "__main__":
    main()
