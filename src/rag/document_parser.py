import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document


DATE_RE = re.compile(r"(19|20)\d{2}[-_.](0[1-9]|1[0-2])[-_.](0[1-9]|[12]\d|3[01])")


def _normalize_date(value: str | None) -> str | None:
    if not value:
        return None

    value = value.strip()
    filename_match = DATE_RE.search(value)
    if filename_match:
        return filename_match.group(0).replace("_", "-").replace(".", "-")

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


def _base_metadata(file_path: Path, header: str | None = None, page: int | None = None) -> dict:
    date = _normalize_date(file_path.name) or _file_modified_date(file_path)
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
        if not text:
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
        content = _compact_text(text)
        if not content:
            continue
        metadata = _base_metadata(file_path, header=title)
        date = _normalize_date(timestamp)
        if date:
            metadata["date"] = date
        docs.append(Document(page_content=content, metadata=metadata))
    return docs or _load_text(file_path)


def _load_text(file_path: Path) -> list[Document]:
    text = _compact_text(file_path.read_text(encoding="utf-8", errors="ignore"))
    if not text:
        return []

    docs: list[Document] = []
    current_header = file_path.stem
    current_parts: list[str] = []

    def flush() -> None:
        content = _compact_text("\n".join(current_parts))
        if content:
            docs.append(Document(page_content=content, metadata=_base_metadata(file_path, current_header)))

    for line in text.splitlines():
        stripped = line.strip()
        header = _extract_text_header(stripped)
        if header:
            flush()
            current_header = header
            current_parts = [stripped]
        else:
            current_parts.append(line)
    flush()
    return docs


def _extract_text_header(line: str) -> str | None:
    if not line:
        return None
    markdown = re.match(r"^#{1,6}\s+(.+)$", line)
    if markdown:
        return markdown.group(1)[:160]
    wiki = re.match(r"^={2,6}\s*(.+?)\s*={2,6}$", line)
    if wiki:
        return wiki.group(1)[:160]
    return None
