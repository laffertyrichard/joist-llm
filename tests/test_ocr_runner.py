from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.run_ocr_mlx import score_doc


def test_is_renderable_pdf_only() -> None:
    from benchmarks.run_ocr_mlx import is_renderable

    assert is_renderable(Path("a/b/scan.pdf")) is True
    assert is_renderable(Path("a/b/scan.PDF")) is True
    assert is_renderable(Path("a/b/spec.docx")) is False


def test_score_doc_against_silver(tmp_path: Path) -> None:
    silver = tmp_path / "doc.pdf.md"
    silver.write_text("Foundation $1,250.00 due 03/18/25. 16 joists.")
    out = score_doc("Foundation $1,250.00 due 03/18/25. 16 joists.", silver)
    assert out["f1"] == 1.0
    assert "md_similarity" in out


def test_score_doc_missing_silver_is_zero(tmp_path: Path) -> None:
    out = score_doc("some text 123", tmp_path / "nope.md")
    assert out["f1"] == 0.0
    assert out["has_gold"] is False


def test_score_doc_gold_surfaces_local_beating_silver(tmp_path: Path) -> None:
    """When local matches gold and silver has an OCR digit error, the calibration
    delta is positive (local closer to truth than LlamaParse)."""
    silver = tmp_path / "doc.pdf.md"
    silver.write_text("Amount due $1,260.00 on 03/18/25.")  # OCR misread
    gold = tmp_path / "doc.gold.md"
    gold.write_text("Amount due $1,250.00 on 03/18/25.")  # truth
    local = "Amount due $1,250.00 on 03/18/25."  # local read it right
    out = score_doc(local, silver, gold)
    assert out["has_gold"] is True
    assert out["local_minus_silver_vs_gold"] > 0


@pytest.mark.slow
def test_end_to_end_one_doc(tmp_path: Path) -> None:
    """Hardware/model-dependent: render -> MLX-VLM -> score on one blank PDF.
    Skipped unless `-m slow` and an MLX model is available."""
    import pypdfium2 as pdfium

    from benchmarks.run_ocr_mlx import transcribe_doc

    src = tmp_path / "scan.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(src))
    doc.close()
    from benchmarks.run_vision_mlx import DEFAULT_MODEL, MLX_VLM_PYTHON

    if not MLX_VLM_PYTHON.exists():
        pytest.skip("mlx-vlm not installed")
    md, cells = transcribe_doc(
        DEFAULT_MODEL, src, "Transcribe.", dpi=100, max_side=1024, max_pages=1, timeout_s=120
    )
    assert len(cells) == 1
    assert isinstance(md, str)
    assert "page" in cells[0]


def test_page_fraction_truncates_reference(tmp_path: Path) -> None:
    """A page-capped local parse (only early pages) should score higher against the
    truncated reference than against the whole multi-page silver — recall isn't
    penalized for pages the model never transcribed."""
    from benchmarks.run_ocr_mlx import score_doc

    silver = tmp_path / "d.md"
    silver.write_text(
        "Alpha 111 Beta 222. " + " ".join(f"extra{i} {1000 + i}" for i in range(200))
    )
    local = "Alpha 111 Beta 222."  # only the first page was transcribed
    full = score_doc(local, silver, None, 1.0)
    capped = score_doc(local, silver, None, 0.02)  # ~first 2% ≈ page 1 of many
    assert capped["f1"] > full["f1"]
    assert capped["page_fraction"] == 0.02
    assert full["page_fraction"] == 1.0


def test_select_docs_tier_and_ids() -> None:
    from benchmarks.run_ocr_mlx import select_docs

    docs = [
        {"id": "proj/bid_docs/a.pdf", "tier": "ocr_hard"},
        {"id": "proj/contract_proposal/b.pdf", "tier": "sample", "gold_candidate": True},
        {"id": "proj/arch_admin/c.pdf", "tier": "ocr_hard"},
    ]
    assert len(select_docs(docs, "ocr_hard")) == 2
    assert len(select_docs(docs, "gold_candidate")) == 1
    assert len(select_docs(docs, "all")) == 3
    # ids overrides tier, matches by substring
    picked = select_docs(docs, "ocr_hard", ids="contract_proposal/b,arch_admin/c")
    assert {d["id"] for d in picked} == {"proj/contract_proposal/b.pdf", "proj/arch_admin/c.pdf"}
