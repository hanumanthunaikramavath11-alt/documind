"""Page-local PDF extraction, optional Tesseract OCR and table serialization."""
import hashlib
import logging
import re
import unicodedata
from pathlib import Path

import pymupdf

from .config import Settings
from .types import Chunk, Document, Page

log = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in text.splitlines())).strip()


def extract_pdf(raw: bytes, name: str, settings: Settings) -> tuple[Document, list[Page]]:
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError("PDF exceeds configured upload limit")
    if not raw.startswith(b"%PDF-"):
        raise ValueError("Not a valid PDF header")
    doc_id = hashlib.sha256(raw).hexdigest()
    safe_name = Path(name.replace("\\", "/")).name[:240] or "document.pdf"
    pages = []
    warnings = []
    try:
        pdf = pymupdf.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise ValueError("Could not open PDF") from exc
    with pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDFs are not supported")
        if not 0 < len(pdf) <= settings.max_pages:
            raise ValueError("PDF has no pages or exceeds page limit")
        metadata = pdf.metadata or {}
        for i, p in enumerate(pdf, 1):
            text = p.get_text(sort=True)
            method = "text"
            issues = []
            if len(clean_text(text)) < settings.ocr_min_chars and settings.ocr_enabled:
                try:
                    tp = p.get_textpage_ocr(language=settings.ocr_language,
                                            dpi=settings.ocr_dpi, full=True)
                    ocr_text = p.get_text(textpage=tp, sort=True)
                    if len(clean_text(ocr_text)) > len(clean_text(text)):
                        text, method = ocr_text, "ocr"
                except Exception as exc:
                    log.warning("OCR failed on page %s: %s", i, type(exc).__name__)
                    issues.append("OCR unavailable or failed")
            table_count = 0
            if settings.table_extraction and method == "text":
                try:
                    for table in p.find_tables().tables:
                        rows = table.extract()
                        if rows:
                            table_count += 1
                            text += "\nTable:\n" + "\n".join(" | ".join(
                                clean_text(str(v)) if v is not None else "" for v in row
                            ) for row in rows)
                except Exception as exc:
                    log.warning("Table extraction failed on page %s: %s", i, type(exc).__name__)
                    issues.append("Table extraction failed")
            text = clean_text(text)
            if not text:
                issues.append("No extractable text")
            warning = "; ".join(issues)
            if warning:
                warnings.append(f"Page {i}: {warning}")
            pages.append(Page(i, text, method, table_count, warning))
        document = Document(doc_id, safe_name, len(pdf), metadata.get("title") or "",
                            metadata.get("author") or "", 0, warnings)
    return document, pages


def chunk_pages(doc: Document, pages: list[Page], settings: Settings) -> list[Chunk]:
    """Word windows that never cross pages. Offsets refer to normalized page text."""
    chunks = []
    for page in pages:
        words = list(re.finditer(r"\S+", page.text))
        step = settings.chunk_words - settings.overlap_words
        for i in range(0, len(words), step):
            stop = min(i + settings.chunk_words, len(words))
            start_char, end_char = words[i].start(), words[stop - 1].end()
            chunk_id = f"{doc.id}:{page.number}:{start_char}"
            chunks.append(Chunk(chunk_id, doc.id, doc.name, page.number,
                                page.text[start_char:end_char], start_char, end_char))
            if stop == len(words):
                break
    return chunks


def render_page(raw: bytes, page: int, quote: str = "") -> bytes:
    """Render a physical PDF page; highlight literal matches when PDF text permits."""
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        if page < 1 or page > len(pdf):
            raise ValueError("Page out of range")
        p = pdf[page - 1]
        if quote:
            for quad in p.search_for(" ".join(quote.split()), quads=True)[:30]:
                p.add_highlight_annot(quad)
        scale = min(1.5, 1800 / max(p.rect.width, p.rect.height, 1))
        return p.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
