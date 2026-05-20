from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parent
REPORT_MD = ROOT / "report.md"
REPORT_PDF = ROOT / "report.pdf"

NAME = "BRAHIMI AKRAM"
MATRICULE = "212131095399"


def build_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=26,
        alignment=TA_CENTER,
        textColor=HexColor("#111827"),
        spaceAfter=16,
    ))
    styles.add(ParagraphStyle(
        name="CoverMeta",
        parent=styles["Normal"],
        fontSize=12,
        leading=18,
        alignment=TA_CENTER,
        textColor=HexColor("#374151"),
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodyTextSimple",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Heading2Simple",
        parent=styles["Heading2"],
        fontSize=15,
        leading=19,
        textColor=HexColor("#111827"),
        spaceBefore=10,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Heading3Simple",
        parent=styles["Heading3"],
        fontSize=12,
        leading=16,
        textColor=HexColor("#1f2937"),
        spaceBefore=8,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="ListSimple",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        leftIndent=14,
        firstLineIndent=0,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="CodeSimple",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=9,
        leading=12,
        leftIndent=10,
        spaceBefore=4,
        spaceAfter=8,
    ))
    return styles


def parse_markdown(text, styles):
    story = []
    in_code = False
    code_lines = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()

        if line.strip().startswith("```"):
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["CodeSimple"]))
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 0.12 * cm))
            continue

        if stripped.startswith("**Student:**") or stripped.startswith("**Matricule:**"):
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(escape_inline(stripped[2:].strip()), styles["Title"]))
            continue

        if stripped.startswith("## "):
            story.append(Paragraph(escape_inline(stripped[3:].strip()), styles["Heading2Simple"]))
            continue

        if stripped.startswith("### "):
            story.append(Paragraph(escape_inline(stripped[4:].strip()), styles["Heading3Simple"]))
            continue

        if stripped.startswith("- "):
            story.append(Paragraph("• " + escape_inline(stripped[2:].strip()), styles["ListSimple"]))
            continue

        if is_numbered_item(stripped):
            number, rest = stripped.split(".", 1)
            story.append(Paragraph(f"{number}. {escape_inline(rest.strip())}", styles["ListSimple"]))
            continue

        story.append(Paragraph(escape_inline(stripped), styles["BodyTextSimple"]))

    return story


def is_numbered_item(text):
    if "." not in text:
        return False
    left, _right = text.split(".", 1)
    return left.isdigit()


def escape_inline(text):
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("**", "")
        .replace("`", "")
    )


def build_pdf():
    styles = build_styles()
    body_text = REPORT_MD.read_text(encoding="utf-8")

    doc = SimpleDocTemplate(
        str(REPORT_PDF),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="Multimedia Mini Project Report",
        author=NAME,
    )

    story = [
        Spacer(1, 5.5 * cm),
        Paragraph("Multimedia Mini Project Report", styles["CoverTitle"]),
        Paragraph("Simplified MPEG-4 Video Encoder Pipeline", styles["CoverMeta"]),
        Spacer(1, 1.2 * cm),
        Paragraph(f"Name: {NAME}", styles["CoverMeta"]),
        Paragraph(f"Matricule: {MATRICULE}", styles["CoverMeta"]),
        PageBreak(),
    ]
    story.extend(parse_markdown(body_text, styles))

    doc.build(story)


if __name__ == "__main__":
    build_pdf()
