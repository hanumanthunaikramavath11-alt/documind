import pymupdf
import pytest

from documind.pdf import clean_text, extract_pdf, chunk_pages, render_page
from documind.types import Document, Page
from conftest import pdf_bytes


def test_cleaning():
    assert clean_text("mul-\n tiple\x00\n\n\nA   B") == "multiple\n\nA B"


def test_extraction_metadata(settings):
    doc, pages = extract_pdf(pdf_bytes("First page content", "Second page content"), "../sample.pdf", settings)
    assert doc.name == "sample.pdf"
    assert doc.pages == 2 and len(doc.id) == 64
    assert pages[1].number == 2 and "Second" in pages[1].text


def test_invalid_pdf(settings):
    with pytest.raises(ValueError, match="PDF header"):
        extract_pdf(b"not pdf", "bad.pdf", settings)


def test_chunk_boundaries(settings):
    doc = Document("a", "test.pdf", 2, "", "", 0)
    pages = [Page(1, " ".join(f"word{i}" for i in range(90)), "text"), Page(2, "last page", "text")]
    chunks = chunk_pages(doc, pages, settings)
    assert len(chunks) == 4
    assert [c.page for c in chunks] == [1, 1, 1, 2]
    assert chunks[0].text.split()[-8:] == chunks[1].text.split()[:8]
    assert all(c.text == pages[c.page - 1].text[c.start:c.end] for c in chunks)


def test_render_page():
    assert render_page(pdf_bytes("The quick brown fox."), 1, "quick brown fox").startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="range"):
        render_page(pdf_bytes("Example"), 2)


def test_scanned_pdf_ocr(settings):
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable not installed")
    with pymupdf.open(stream=pdf_bytes("Scanned document contains the code ALPHA 4921."), filetype="pdf") as source:
        pix = source[0].get_pixmap(matrix=pymupdf.Matrix(2, 2))
        with pymupdf.open() as scanned:
            page = scanned.new_page()
            page.insert_image(page.rect, pixmap=pix)
            raw = scanned.tobytes()
    settings.ocr_enabled = True
    doc, pages = extract_pdf(raw, "scan.pdf", settings)
    assert pages[0].method == "ocr", pages[0].warning
    assert "4921" in pages[0].text


def test_table_extraction(settings):
    settings.table_extraction = True
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        for x in (60, 210, 360):
            p.draw_line((x, 60), (x, 150))
        for y in (60, 90, 120, 150):
            p.draw_line((60, y), (360, y))
        for pos, value in [((70, 79), "Item"), ((220, 79), "Quantity"), ((70,109), "Blue"), ((220,109), "12"),
                           ((70,139), "Green"), ((220,139), "18")]:
            p.insert_text(pos, value)
        raw = pdf.tobytes()
    _, pages = extract_pdf(raw, "table.pdf", settings)
    assert pages[0].tables >= 1
    assert "Blue | 12" in pages[0].text
