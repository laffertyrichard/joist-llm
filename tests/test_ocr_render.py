from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

from benchmarks.ocr_render import page_count, render_page, render_pdf_to_pngs


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """A 2-page US-Letter blank PDF (no text layer)."""
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.new_page(612, 792)
    out = tmp_path / "blank.pdf"
    doc.save(str(out))
    doc.close()
    return out


def test_page_count(blank_pdf: Path) -> None:
    assert page_count(blank_pdf) == 2


def test_render_page_returns_image(blank_pdf: Path) -> None:
    img = render_page(blank_pdf, 1, dpi=100)
    assert isinstance(img, Image.Image)
    # 612pt @ 100dpi = 850px wide, 1100px tall; long side 1100 < 2048 ceiling -> unscaled
    assert max(img.size) == 1100


def test_render_page_downscales_above_ceiling(blank_pdf: Path) -> None:
    img = render_page(blank_pdf, 1, dpi=400, max_side=1000)
    assert max(img.size) == 1000


def test_render_pdf_to_pngs_writes_one_per_page(blank_pdf: Path, tmp_path: Path) -> None:
    out = render_pdf_to_pngs(blank_pdf, tmp_path / "pages", dpi=100)
    assert len(out) == 2
    assert all(p.exists() and p.suffix == ".png" for p in out)
