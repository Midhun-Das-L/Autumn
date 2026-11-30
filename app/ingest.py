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
# Method 01 (structure-aware segmentation) + groundwork for 10 (parent expansion).
#
# Documents are split into a two-level hierarchy:
#   section  → the text under one heading
#   parent   → a section (or a piece of a long section) of up to ~1,800 chars;
#              this is what the LLM eventually reads
#   child    → ~420-char, sentence-aligned windows inside a parent with a small
#              overlap; these are what we embed and search
# Small, focused children give precise matches; returning the parent gives the
# model the surrounding context it needs to answer well.
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class ParentChunk:
    index: int
    page: int
    section: str
    text: str
    children: list["Chunk"]


def _sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if block:
            out += [s.strip() for s in _SENTENCE_SPLIT.split(block) if s.strip()]
    return out


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries (hard-wrap as a last resort)."""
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


def _sections(pages: list[Page]) -> list[tuple[int, str, list[str]]]:
    """(page, heading, paragraphs) groups — a new group starts at every heading."""
    groups: list[tuple[int, str, list[str]]] = []
    heading = ""
    for page in pages:
        current: list[str] = []
        for raw in re.split(r"\n\s*\n", page.text):
            para = raw.strip()
            if not para:
                continue
            first, _, rest = para.partition("\n")
            m = _HEADING.match(first.strip())
            if m:
                if current:
                    groups.append((page.number, heading, current))
                heading = m.group(2).strip()
                current = []
                para = rest.strip()
                if not para:
                    continue
            current.append(para)
        if current:
            groups.append((page.number, heading, current))
    return groups


def _children(text: str, limit: int, overlap: int) -> list[str]:
    sents = _sentences(text)
    windows, buf = [], []
    size = 0
    for s in sents:
        for piece in _split_long(s, limit):
            if size + len(piece) > limit and buf:
                windows.append(" ".join(buf))
                # carry trailing sentences forward as overlap
                carry, csize = [], 0
                for prev in reversed(buf):
                    if csize + len(prev) > overlap:
                        break
                    carry.insert(0, prev)
                    csize += len(prev)
                buf, size = carry, csize
            buf.append(piece)
            size += len(piece) + 1
    if buf:
        tail = " ".join(buf)
        if not windows or not windows[-1].endswith(tail):
            windows.append(tail)
    return windows or [text]


def build_hierarchy(pages: list[Page], parent_chars: int = 1800, child_chars: int = 420, child_overlap: int = 80) -> list[ParentChunk]:
    parents: list[ParentChunk] = []
    child_idx = 0
    for page_no, heading, paras in _sections(pages):
        buf: list[str] = []
        size = 0
        blocks: list[str] = []
        for para in paras:
            for piece in _split_long(para, parent_chars):
                if size + len(piece) > parent_chars and buf:
                    blocks.append("\n\n".join(buf))
                    buf, size = [], 0
                buf.append(piece)
                size += len(piece) + 2
        if buf:
            blocks.append("\n\n".join(buf))
        for block in blocks:
            kids = []
            for text in _children(block, child_chars, child_overlap):
                kids.append(Chunk(child_idx, page_no, heading, text))
                child_idx += 1
            parents.append(ParentChunk(len(parents), page_no, heading, block, kids))
    return parents


def chunk_pages(pages: list[Page], chunk_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    """Flat chunking (children only) — kept for simple use and tests."""
    return [c for p in build_hierarchy(pages, max(chunk_chars * 2, 400), chunk_chars, overlap) for c in p.children]


def guess_title(filename: str, pages: list[Page]) -> str:
    for page in pages[:1]:
        for line in page.text.splitlines()[:5]:
            m = _HEADING.match(line.strip())
            if m:
                return m.group(2).strip()[:120]
    stem = Path(filename).stem
    return re.sub(r"[_\-]+", " ", stem).strip().title()[:120] or "Untitled document"
