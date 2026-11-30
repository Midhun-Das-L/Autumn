"""Document parsing and chunking.

Every parser returns a list of ``Page`` objects so citations can point to a page
(PDF) or a section (Markdown / DOCX / plain text).
"""
from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm", ".csv", ".json"}


class UnsupportedFile(ValueError):
    pass


@dataclass
class Page:
    number: int  # 1-based page / section index
    text: str


@dataclass
class Chunk:
    index: int
    page: int
    section: str
    text: str


# --------------------------------------------------------------------------- parsing
def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(data: bytes) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # pragma: no cover - malformed pages
            text = ""
        # re-join words hyphenated across line breaks
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        pages.append(Page(i, _clean(text)))
    return pages


def _parse_docx(data: bytes) -> list[Page]:
    import docx

    document = docx.Document(io.BytesIO(data))
    lines: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            level = re.findall(r"\d", style)
            lines.append("#" * int(level[0] if level else 2) + " " + text)
        else:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [Page(1, _clean("\n\n".join(lines)))]


def _parse_html(data: bytes) -> list[Page]:
    text = data.decode("utf-8", errors="ignore")
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", text)
    text = re.sub(r"(?i)<h([1-6])[^>]*>", lambda m: "\n\n" + "#" * int(m.group(1)) + " ", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|tr|br|section|article)>|<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return [Page(1, _clean(html.unescape(text)))]


def parse_document(filename: str, data: bytes) -> list[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFile(f"Unsupported file type '{ext or filename}'. Try PDF, DOCX, Markdown, TXT or HTML.")
    if ext == ".pdf":
        pages = _parse_pdf(data)
    elif ext == ".docx":
        pages = _parse_docx(data)
    elif ext in {".html", ".htm"}:
        pages = _parse_html(data)
    else:
        pages = [Page(1, _clean(data.decode("utf-8", errors="ignore")))]
    pages = [p for p in pages if p.text]
    if not pages:
        raise UnsupportedFile("No readable text found. Scanned PDFs need OCR before uploading.")
    return pages


# --------------------------------------------------------------------------- chunking
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries (or hard-wrap as a last resort)."""
    if len(paragraph) <= limit:
        return [paragraph]
    parts, buf = [], ""
    for sentence in _SENTENCE_SPLIT.split(paragraph):
        while len(sentence) > limit:
            parts.append(sentence[:limit])
            sentence = sentence[limit:]
        if len(buf) + len(sentence) + 1 > limit and buf:
            parts.append(buf.strip())
            buf = ""
        buf += sentence + " "
    if buf.strip():
        parts.append(buf.strip())
    return parts


def chunk_pages(pages: list[Page], chunk_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    """Paragraph-aware chunking that keeps the nearest heading as context and
    carries a small tail of the previous chunk forward for continuity."""
    chunks: list[Chunk] = []
    section = ""
    for page in pages:
        buf: list[str] = []
        size = 0
        buf_section = section

        def flush():
            nonlocal buf, size
            text = "\n\n".join(buf).strip()
            if text:
                chunks.append(Chunk(len(chunks), page.number, buf_section, text))
                tail = text[-overlap:]
                cut = tail.find(" ")
                tail = tail[cut + 1 :] if 0 <= cut < len(tail) - 1 else tail
                buf, size = ([tail], len(tail)) if overlap and len(text) > overlap else ([], 0)
            else:
                buf, size = [], 0

        for raw in re.split(r"\n\s*\n", page.text):
            para = raw.strip()
            if not para:
                continue
            m = _HEADING.match(para.split("\n", 1)[0])
            if m:
                # a new heading starts a new chunk so sections stay coherent
                if size > overlap * 1.5:
                    flush()
                    buf, size = [], 0
                section = m.group(2).strip()
                buf_section = section
            for piece in _split_long(para, chunk_chars):
                if size + len(piece) > chunk_chars and size > 0:
                    flush()
                    buf_section = section
                buf.append(piece)
                size += len(piece) + 2
        if buf and "\n\n".join(buf).strip():
            text = "\n\n".join(buf).strip()
            # avoid emitting a chunk that is only the carried-over overlap
            if not chunks or not chunks[-1].text.endswith(text) or chunks[-1].page != page.number:
                chunks.append(Chunk(len(chunks), page.number, buf_section, text))
    return chunks


def guess_title(filename: str, pages: list[Page]) -> str:
    for page in pages[:1]:
        for line in page.text.splitlines()[:5]:
            m = _HEADING.match(line.strip())
            if m:
                return m.group(2).strip()[:120]
    stem = Path(filename).stem
    return re.sub(r"[_\-]+", " ", stem).strip().title()[:120] or "Untitled document"
