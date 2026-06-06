# tests/test_olmocr_sidecar.py
from __future__ import annotations

import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from scripts.olmocr_sidecar import app, ocr_pdf_bytes


def _blank_pdf() -> bytes:
    import io

    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_health():
    c = TestClient(app)
    assert c.get("/health").status_code == 200


def test_ocr_pdf_bytes_returns_markdown(monkeypatch):
    import scripts.olmocr_sidecar as mod

    monkeypatch.setattr(
        mod, "_transcribe", lambda pdf_path, model, max_pages: "# OCR\nTotal $5.00"
    )
    md = ocr_pdf_bytes(_blank_pdf(), model="m", max_pages=8)
    assert "Total $5.00" in md
