# benchmarks/bid_extract_text.py
"""Tier-0 'traditional' text: pdfplumber extraction + the <50-char low-text
signal that triggers the olmOCR backup. Mirrors the suite TextExtractor's
pdfplumber path and its per-page <50-char OCR-fallback trigger (without the
tesseract fallback — olmOCR is the backup in our cascade)."""

from __future__ import annotations

from pathlib import Path

LOW_TEXT_CHARS = 50


def extract_pdfplumber_text(source: Path) -> dict:
    """Return {'text', 'page_count', 'low_text_pages', 'needs_ocr_backup'}.
    A page with <50 chars is 'thin'; any thin page sets needs_ocr_backup."""
    import pdfplumber

    pages_text: list[str] = []
    low = 0
    with pdfplumber.open(str(source)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            t = page.extract_text() or ""
            if len(t.strip()) < LOW_TEXT_CHARS:
                low += 1
            if t.strip():
                pages_text.append(t)
    return {
        "text": "\n\n".join(pages_text),
        "page_count": page_count,
        "low_text_pages": low,
        "needs_ocr_backup": low > 0,
    }
