# tests/test_bid_extract_text.py
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium

from benchmarks.bid_extract_text import extract_pdfplumber_text


def _blank_pdf(path: Path) -> None:
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(path))
    doc.close()


def test_blank_pdf_flags_low_text(tmp_path):
    src = tmp_path / "scan.pdf"
    _blank_pdf(src)
    out = extract_pdfplumber_text(src)
    assert out["text"] == "" or len(out["text"].strip()) < 50
    assert out["low_text_pages"] == out["page_count"]  # every page is thin
    assert out["needs_ocr_backup"] is True
