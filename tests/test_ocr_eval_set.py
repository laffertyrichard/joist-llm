from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium

from benchmarks.build_ocr_eval_set import build_manifest, is_ocr_hard, silver_path


def test_is_ocr_hard_predicate() -> None:
    assert is_ocr_hard(local_text="", silver_text="x" * 200, min_bytes=50) is True
    assert is_ocr_hard(local_text="y" * 200, silver_text="x" * 200, min_bytes=50) is False
    assert is_ocr_hard(local_text="", silver_text="", min_bytes=50) is False


def test_silver_path_mirrors_source(tmp_path: Path) -> None:
    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src = root / "(01) proj" / "bid_docs" / "plan.pdf"
    assert silver_path(src, root, cache) == cache / "(01) proj" / "bid_docs" / "plan.pdf.md"


def test_build_manifest_classifies_blank_pdf_as_ocr_hard(tmp_path: Path) -> None:
    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src_dir = root / "(01) proj" / "bid_docs"
    src_dir.mkdir(parents=True)
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(src_dir / "scan.pdf"))
    doc.close()
    sp = cache / "(01) proj" / "bid_docs" / "scan.pdf.md"
    sp.parent.mkdir(parents=True)
    sp.write_text("# Scan\nFoundation $1,000.00 on 03/18/25.\n" * 5)

    manifest = build_manifest(root, cache, sample_size=0, gold_size=0)
    hard = [d for d in manifest["docs"] if d["tier"] == "ocr_hard"]
    assert len(hard) == 1
    assert hard[0]["source"].endswith("scan.pdf")
    assert hard[0]["id"] == "(01) proj/bid_docs/scan.pdf"
    assert manifest["counts"]["ocr_hard"] == 1


def test_unreadable_pdf_excluded_not_counted_ocr_hard(tmp_path: Path) -> None:
    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src_dir = root / "(01) proj" / "bid_docs"
    src_dir.mkdir(parents=True)
    (src_dir / "corrupt.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")
    sp = cache / "(01) proj" / "bid_docs" / "corrupt.pdf.md"
    sp.parent.mkdir(parents=True)
    sp.write_text("# Real silver content here, plenty of bytes.\n" * 5)

    manifest = build_manifest(root, cache, sample_size=0, gold_size=0)
    assert manifest["counts"]["ocr_hard"] == 0
    assert manifest["counts"]["unreadable"] == 1


def test_stratified_hits_size_with_uneven_folders() -> None:
    from benchmarks.build_ocr_eval_set import _stratified

    recs = [{"source": f"a/arch_admin/{i}", "folder": "arch_admin"} for i in range(2)] + [
        {"source": f"a/bid_docs/{i}", "folder": "bid_docs"} for i in range(30)
    ]
    picked = _stratified(recs, 10)
    assert len(picked) == 10
    # deterministic across calls
    assert [d["source"] for d in _stratified(recs, 10)] == [d["source"] for d in picked]


def test_stratified_returns_all_when_pool_smaller_than_size() -> None:
    from benchmarks.build_ocr_eval_set import _stratified

    recs = [{"source": f"a/bid_docs/{i}", "folder": "bid_docs"} for i in range(3)]
    assert len(_stratified(recs, 10)) == 3


def test_build_manifest_samples_text_layer(tmp_path: Path) -> None:
    import docx

    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src_dir = root / "(01) proj" / "bid_docs"
    src_dir.mkdir(parents=True)
    for i in range(3):
        d = docx.Document()
        for _ in range(5):
            d.add_paragraph("Lorem ipsum dolor sit amet consectetur adipiscing elit.")
        d.save(str(src_dir / f"spec_{i}.docx"))
        sp = cache / "(01) proj" / "bid_docs" / f"spec_{i}.docx.md"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text("Lorem ipsum dolor sit amet consectetur adipiscing elit.\n" * 5)

    manifest = build_manifest(root, cache, sample_size=2, gold_size=1)
    sampled = [d for d in manifest["docs"] if d["tier"] == "sample"]
    assert len(sampled) == 2
    assert manifest["counts"]["sample"] == 2
    assert manifest["counts"]["gold_candidates"] == 1
    assert any(d.get("gold_candidate") for d in manifest["docs"])


def test_stratified_size_smaller_than_folder_count() -> None:
    """Regression: size < number of folders must not divide-by-zero. With size=1 and
    3 folders, `remaining` hits 0 before the last folders, giving them quota 0."""
    from benchmarks.build_ocr_eval_set import _stratified

    recs = (
        [{"source": f"a/arch_admin/{i}", "folder": "arch_admin"} for i in range(5)]
        + [{"source": f"a/bid_docs/{i}", "folder": "bid_docs"} for i in range(5)]
        + [{"source": f"a/contract_proposal/{i}", "folder": "contract_proposal"} for i in range(5)]
    )
    picked = _stratified(recs, 1)
    assert len(picked) == 1
    # size=2 across 3 folders also fine (no zero-quota crash)
    assert len(_stratified(recs, 2)) == 2
