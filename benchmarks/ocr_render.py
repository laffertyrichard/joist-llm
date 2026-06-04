"""Render PDF pages to PNGs for the OCR benchmark, via pypdfium2 (pure-wheel, no
poppler/system dep). One PNG per page bounds peak memory to a single page; pages
whose long side exceeds `max_side` are downscaled to the ceiling for memory safety.
"""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def page_count(pdf_path: Path) -> int:
    """Number of pages in a PDF."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def render_page(pdf_path: Path, page: int, dpi: int = 200, max_side: int = 2048) -> Image.Image:
    """Render a 1-based page to an RGB PIL image at `dpi`, downscaled so the long
    side is at most `max_side`."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        pil = doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()
    w, h = pil.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)))
    return pil


def render_pdf_to_pngs(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 200,
    max_side: int = 2048,
    max_pages: int | None = None,
) -> list[Path]:
    """Render each page (up to `max_pages`) to `out_dir/<stem>_pNNN.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = page_count(pdf_path)
    if max_pages is not None:
        n = min(n, max_pages)
    paths: list[Path] = []
    for i in range(1, n + 1):
        img = render_page(pdf_path, i, dpi=dpi, max_side=max_side)
        out = out_dir / f"{pdf_path.stem}_p{i:03d}.png"
        img.save(out, "PNG")
        paths.append(out)
    return paths
