from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "documents" / "lenta-50-articles"
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_BOLD_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text

    _, metadata_text, body = text.split("---", 2)
    metadata = {}
    for line in metadata_text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()
    return metadata, body.strip()


def paragraphs_from_text(text: str) -> list[str]:
    paragraphs = []
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if paragraph:
            paragraphs.append(paragraph)
    return paragraphs


def convert_file(path: Path) -> Path:
    text = path.read_text(encoding="utf-8")
    metadata, body = split_front_matter(text)
    output_path = path.with_suffix(".pdf")

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=metadata.get("title", path.stem),
        author="lenta.ru",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ArticleTitle",
        parent=styles["Title"],
        fontName="DejaVuSans-Bold",
        fontSize=16,
        leading=20,
        spaceAfter=8,
    )
    meta_style = ParagraphStyle(
        "ArticleMeta",
        parent=styles["Normal"],
        fontName="DejaVuSans",
        fontSize=9,
        leading=12,
        textColor="#555555",
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "ArticleBody",
        parent=styles["BodyText"],
        fontName="DejaVuSans",
        fontSize=11,
        leading=15,
        spaceAfter=7,
    )

    story = []
    title = metadata.get("title") or path.stem
    story.append(Paragraph(title, title_style))

    meta_parts = [
        metadata.get("date"),
        metadata.get("topic"),
        metadata.get("url"),
    ]
    meta_line = " | ".join(part for part in meta_parts if part)
    if meta_line:
        story.append(Paragraph(meta_line, meta_style))
        story.append(Spacer(1, 3 * mm))

    for paragraph in paragraphs_from_text(body):
        story.append(Paragraph(paragraph, body_style))

    doc.build(story)
    return output_path


def main() -> None:
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(FONT_PATH)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(FONT_BOLD_PATH)))

    converted = [convert_file(path) for path in sorted(SOURCE_DIR.glob("*.txt"))]
    print(f"Converted {len(converted)} files in {SOURCE_DIR}")


if __name__ == "__main__":
    main()
