import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document


DATE_RE = re.compile(r"(19|20)\d{2}[-_.](0[1-9]|1[0-2])[-_.](0[1-9]|[12]\d|3[01])")
WIKI_HEADER_RE = re.compile(r"^={2,6}\s*(.+?)\s*={2,6}$")
# Дата в формате DD.MM.YYYY (например, "Дата: 13.12.2026" в корпоративных правилах).
TXT_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[.\-/](\d{1,2})[.\-/]((?:19|20)\d{2})(?!\d)")
# Строка-метаданные с датой в текстовом файле: "Дата: 13.12.2026" или "Date: ...".
DATE_LINE_RE = re.compile(r"^\s*(?:дата|date)\s*[:\-]\s*(?P<value>.+?)\s*$", re.IGNORECASE)

# Минимум значимых символов (букв/цифр), чтобы считать текст содержательным.
MIN_CHUNK_CHARS = 30


def _normalize_date(value: str | None) -> str | None:
    if not value:
        return None

    value = value.strip()
    filename_match = DATE_RE.search(value)
    if filename_match:
        return filename_match.group(0).replace("_", "-").replace(".", "-")

    day_first_match = TXT_DATE_RE.search(value)
    if day_first_match:
        day, month, year = day_first_match.groups()
        try:
            return datetime(int(year), int(month), int(day)).date().isoformat()
        except ValueError:
            return None

    if value.startswith("D:"):
        value = value[2:10]
        if len(value) == 8 and value.isdigit():
            return f"{value[:4]}-{value[4:6]}-{value[6:8]}"

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return None


def _file_modified_date(file_path: Path) -> str:
    return datetime.fromtimestamp(file_path.stat().st_mtime).date().isoformat()


def _base_metadata(
    file_path: Path,
    header: str | None = None,
    page: int | None = None,
    date: str | None = None,
) -> dict:
    # Приоритет даты: имя файла -> дата из содержимого -> mtime файла.
    date = _normalize_date(file_path.name) or date or _file_modified_date(file_path)
    metadata = {
        "source": file_path.name,
        "path": str(file_path),
        "date": date,
        "header": header or file_path.stem,
        "document_type": file_path.suffix.lower().lstrip(".") or "txt",
    }
    if page is not None:
        metadata["page"] = page
    return metadata


def _compact_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


def _first_line(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:160]
    return fallback


def _meaningful_chars(text: str) -> int:
    """Количество значимых символов: буквы и цифры без разметки и пунктуации."""
    return len(re.sub(r"[\W_]+", "", text))


def has_meaningful_content(text: str, min_chars: int = MIN_CHUNK_CHARS) -> bool:
    """True, если в тексте есть содержимое помимо заголовков и разметки."""
    return _meaningful_chars(text) >= min_chars


def is_meaningful_chunk(chunk: Document, min_chars: int = MIN_CHUNK_CHARS) -> bool:
    """False для чанков из одного заголовка или без значимого текста.

    Сплиттер может оторвать заголовок секции от тела (например, когда
    заголовок + первый абзац чуть больше chunk_size). Такой чанк не несёт
    информации: заголовок уже сохранён в metadata["header"].
    """
    content = chunk.page_content.strip()
    title = _extract_text_header(content)
    if title and title == str(chunk.metadata.get("header") or "") and len(content) <= 160:
        return False
    return has_meaningful_content(content, min_chars)


def _split_sections(
    text: str,
    fallback_header: str,
    extract_header: Callable[[str], str | None],
) -> list[tuple[str, str]]:
    """Делит текст на секции по заголовкам, пропуская пустые секции.

    Заголовок входит в текст секции, но не учитывается при проверке на
    содержательность: секция из одного заголовка (частый случай после
    нарезки MediaWiki-разметки) отбрасывается.
    """
    sections: list[tuple[str, str]] = []
    header = fallback_header
    header_line: str | None = None
    body_parts: list[str] = []

    def flush() -> None:
        body = _compact_text("\n".join(body_parts))
        if not has_meaningful_content(body):
            return
        content = f"{header_line}\n{body}" if header_line else body
        sections.append((header, content))

    for line in text.splitlines():
        stripped = line.strip()
        new_header = extract_header(stripped)
        if new_header:
            flush()
            header = new_header
            header_line = stripped
            body_parts = []
        else:
            body_parts.append(line)
    flush()
    return sections


def load_documents(docs_dir: str) -> list[Document]:
    documents: list[Document] = []
    for file_path in sorted(Path(docs_dir).rglob("*")):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            documents.extend(_load_pdf(file_path))
        elif suffix in {".html", ".htm"}:
            documents.extend(_load_html(file_path))
        elif suffix == ".xml":
            documents.extend(_load_xml(file_path))
        elif suffix == ".txt":
            documents.extend(_load_text(file_path))

    return documents


def _load_pdf(file_path: Path) -> list[Document]:
    import fitz

    docs: list[Document] = []
    with fitz.open(file_path) as pdf:
        file_name_date = _normalize_date(file_path.name)
        pdf_date = file_name_date or _normalize_date(pdf.metadata.get("creationDate")) or _normalize_date(
            pdf.metadata.get("modDate")
        )
        for page_index, page in enumerate(pdf, start=1):
            text = _compact_text(page.get_text("text"))
            if not text:
                continue
            metadata = _base_metadata(
                file_path,
                header=_first_line(text, file_path.stem),
                page=page_index,
            )
            if pdf_date:
                metadata["date"] = pdf_date
            docs.append(Document(page_content=text, metadata=metadata))
    return docs


def _load_html(file_path: Path) -> list[Document]:
    soup = BeautifulSoup(file_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    date = _normalize_date(file_path.name) or _normalize_date(
        _html_meta(soup, ["article:published_time", "date", "dc.date"])
    )
    title = _compact_text(soup.title.get_text(" ", strip=True)) if soup.title else file_path.stem

    docs: list[Document] = []
    current_header = title
    current_parts: list[str] = []

    def flush() -> None:
        text = _compact_text("\n\n".join(current_parts))
        if not text or not has_meaningful_content(text):
            return
        metadata = _base_metadata(file_path, header=current_header)
        if date:
            metadata["date"] = date
        docs.append(Document(page_content=text, metadata=metadata))

    for node in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = node.get_text(" ", strip=True)
        if not text:
            continue
        if node.name in {"h1", "h2", "h3", "h4"}:
            flush()
            current_header = text[:160]
            current_parts = [text]
        else:
            current_parts.append(text)
    flush()
    return docs


def _html_meta(soup: BeautifulSoup, names: list[str]) -> str | None:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return str(tag["content"])
    return None


def _load_xml(file_path: Path) -> list[Document]:
    try:
        root = ET.parse(file_path).getroot()
    except ET.ParseError:
        return _load_text(file_path)

    ns_match = re.match(r"\{(.+)}", root.tag)
    ns = {"mw": ns_match.group(1)} if ns_match else {}
    prefix = "mw:" if ns else ""

    docs: list[Document] = []
    for page in root.findall(f".//{prefix}page", ns):
        title = page.findtext(f"{prefix}title", default=file_path.stem, namespaces=ns)
        timestamp = page.findtext(f".//{prefix}timestamp", default="", namespaces=ns)
        text = page.findtext(f".//{prefix}text", default="", namespaces=ns)
        date = _normalize_date(timestamp)

        for header, content in _split_sections(
            _compact_text(text), title, _extract_wiki_header
        ):
            metadata = _base_metadata(file_path, header=header)
            if date:
                metadata["date"] = date
            docs.append(Document(page_content=content, metadata=metadata))
    return docs or _load_text(file_path)


def _load_text(file_path: Path) -> list[Document]:
    text, text_date = _extract_text_date(
        file_path.read_text(encoding="utf-8", errors="ignore")
    )
    text = _compact_text(text)
    if not text:
        return []

    return [
        Document(
            page_content=content,
            metadata=_base_metadata(file_path, header, date=text_date),
        )
        for header, content in _split_sections(text, file_path.stem, _extract_text_header)
    ]


def _extract_text_date(text: str) -> tuple[str, str | None]:
    """Отделяет строку с датой ("Дата: DD.MM.YYYY") от тела текстового документа.

    Возвращает текст без строки-даты и саму дату в ISO-формате. Нужно для
    текстовых документов без даты в имени файла (например, корпоративные
    правила вида "Дата: 13.12.2026\\n\\n<текст правила>").
    """
    date_value: str | None = None
    kept_lines: list[str] = []
    for line in text.splitlines():
        match = DATE_LINE_RE.match(line)
        if date_value is None and match:
            parsed = _normalize_date(match.group("value"))
            if parsed:
                date_value = parsed
                continue
        kept_lines.append(line)
    return "\n".join(kept_lines), date_value


def _extract_text_header(line: str) -> str | None:
    if not line:
        return None
    markdown = re.match(r"^#{1,6}\s+(.+)$", line)
    if markdown:
        return markdown.group(1)[:160]
    return _extract_wiki_header(line)


def _extract_wiki_header(line: str) -> str | None:
    match = WIKI_HEADER_RE.match(line)
    return match.group(1)[:160] if match else None
