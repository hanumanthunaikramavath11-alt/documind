from pathlib import Path
import pymupdf
import pytest
from documind.config import Settings
from documind.service import DocuMind


def pdf_bytes(*texts: str) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 550, 780), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture
def settings(tmp_path: Path):
    return Settings(profile="offline", data_dir=tmp_path / "store", table_extraction=False,
                    ocr_enabled=False, chunk_words=40, overlap_words=8, top_k=4)


@pytest.fixture
def engine(settings):
    service = DocuMind(settings)
    service.ingest("aurora.pdf", pdf_bytes("Aurora battery capacity is 4500 mAh.",
                                           "Aurora return period is 30 days."))
    service.ingest("boreal.pdf", pdf_bytes("Boreal battery capacity is 5200 mAh.",
                                           "Boreal return period is 14 days."))
    return service
