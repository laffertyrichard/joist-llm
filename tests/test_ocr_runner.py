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


def _touch_pdfs(root: Path, names: list[str]) -> None:
    for n in names:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


def test_select_pdfs_all_sorted_recursive(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import select_pdfs

    _touch_pdfs(
        tmp_path,
        ["b/electrical_a.pdf", "a/tile_b.pdf", "tile_c.PDF", "notes.txt"],
    )
    got = select_pdfs(tmp_path)
    assert [p.name for p in got] == ["tile_b.pdf", "electrical_a.pdf", "tile_c.PDF"]
    # .PDF matched case-insensitively; .txt excluded; sorted by full path.
    assert got == sorted(got)


def test_select_pdfs_skip_tilde_on_basename(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import select_pdfs

    _touch_pdfs(tmp_path, ["~tile_wip.pdf", "tile_final.pdf", "sub/~e_draft.pdf"])
    kept = select_pdfs(tmp_path, skip_tilde=True)
    assert [p.name for p in kept] == ["tile_final.pdf"]
    # without skip, all three return
    assert len(select_pdfs(tmp_path, skip_tilde=False)) == 3


def test_select_pdfs_sample_none_or_oversized_returns_all_sorted(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import select_pdfs

    names = ["electrical_a.pdf", "tile_b.pdf", "plumbing_c.pdf"]
    _touch_pdfs(tmp_path, names)
    assert select_pdfs(tmp_path, sample=None) == select_pdfs(tmp_path)
    assert select_pdfs(tmp_path, sample=99) == select_pdfs(tmp_path)


def test_select_pdfs_sample_deterministic_and_stratified(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import select_pdfs

    # 3 trades x 3 files each; a flat random draw could grab 5 of one trade.
    names = [f"{trade}_{i}.pdf" for trade in ("electrical", "tile", "plumbing") for i in range(3)]
    _touch_pdfs(tmp_path, names)

    draw1 = select_pdfs(tmp_path, sample=6, seed=0)
    draw2 = select_pdfs(tmp_path, sample=6, seed=0)
    assert draw1 == draw2  # reproducible
    assert len(draw1) == 6
    trades = {p.stem.split("_")[0] for p in draw1}
    assert len(trades) >= 2  # spread across trades, not one bucket
    # round-robin stratification: 6 across 3 trades = 2 each
    counts = {t: sum(1 for p in draw1 if p.stem.startswith(t)) for t in trades}
    assert all(c == 2 for c in counts.values())


def test_compare_parse_dirs_pairs_and_flags(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import compare_parse_dirs

    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    doc1 = "Foundation bid for the project totals $1,250.00 due 03/18/25 for 16 joists."
    (da / "doc1.md").write_text(doc1)
    (db / "doc1.md").write_text(doc1)
    doc2 = "Structural steel beam package priced at $9,400 with delivery on 04/01/25."
    (da / "doc2.md").write_text(doc2)
    (db / "doc2.md").write_text(doc2)
    (da / "only_a.md").write_text("Concrete order $500.")  # missing in b
    (db / "empty_b.md").write_text("x")  # < 50 chars -> b_empty
    (da / "empty_b.md").write_text("Long enough content here padded out to pass fifty chars.")

    out = compare_parse_dirs(da, db)
    paired_ids = {p["doc_id"] for p in out["paired"]}
    assert paired_ids == {"doc1.md", "doc2.md", "empty_b.md"}
    assert out["only_in_a"] == ["only_a.md"]
    assert out["only_in_b"] == []
    # doc1/doc2 agree perfectly; empty_b disagrees (long vs near-empty) -> drags mean down.
    d1 = next(p for p in out["paired"] if p["doc_id"] == "doc1.md")
    assert d1["f1"] == 1.0
    assert out["mean_f1_all"] < 1.0
    # empty_b is excluded from the nonempty mean (b side empty) -> 1.0 over doc1/doc2.
    assert out["mean_f1_nonempty"] == 1.0
    assert out["nonempty_pairs"] == 2
    eb = next(p for p in out["paired"] if p["doc_id"] == "empty_b.md")
    assert eb["b_empty"] is True
    assert eb["a_empty"] is False
    assert out["b_empty"] == 1
    assert out["a_empty"] == 0


def test_compare_parse_dirs_empty_dirs_zero_mean(tmp_path: Path) -> None:
    from benchmarks.run_ocr_mlx import compare_parse_dirs

    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    out = compare_parse_dirs(da, db)
    assert out["paired"] == []
    assert out["mean_f1_all"] == 0.0
    assert out["mean_f1_nonempty"] == 0.0
    assert out["mean_num_f1_nonempty"] == 0.0


def test_compare_double_empty_excluded_from_nonempty_means(tmp_path: Path) -> None:
    """fact_f1("","") == 1.0, so two simultaneous empty-output failures look like
    perfect agreement. The nonempty-aware means must NOT reward that double-failure,
    while the doc is still flagged a_empty/b_empty."""
    from benchmarks.run_ocr_mlx import compare_parse_dirs

    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    good = "Foundation bid totals $1,250.00 due 03/18/25 for 16 joists overall."
    (da / "good.md").write_text(good)
    (db / "good.md").write_text(good)
    (da / "both_empty.md").write_text("")  # both models failed
    (db / "both_empty.md").write_text("")

    out = compare_parse_dirs(da, db)
    be = next(p for p in out["paired"] if p["doc_id"] == "both_empty.md")
    assert be["a_empty"] is True and be["b_empty"] is True
    assert be["f1"] == 1.0  # raw fact_f1 still 1.0 — that's why we exclude it
    # mean over ALL pairs is inflated by the double-failure; nonempty mean is not.
    assert out["mean_f1_all"] == 1.0
    assert out["mean_f1_nonempty"] == 1.0  # only the 'good' pair counts -> 1.0
    assert out["nonempty_pairs"] == 1
    assert "mean_num_f1_nonempty" in out


def test_compare_nonempty_mean_drops_disagreement(tmp_path: Path) -> None:
    """A genuine model disagreement (both non-empty, different facts) lowers the
    nonempty mean — the metric we actually trust."""
    from benchmarks.run_ocr_mlx import compare_parse_dirs

    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    (da / "d.md").write_text("Steel beam package priced at $9,400 delivery 04/01/25 confirmed.")
    (db / "d.md").write_text("Steel beam package priced at $7,100 delivery 09/02/25 revised.")
    out = compare_parse_dirs(da, db)
    assert out["nonempty_pairs"] == 1
    assert out["mean_f1_nonempty"] < 1.0
    assert out["mean_num_f1_nonempty"] < 1.0


def test_empty_md_chars_constant_shared() -> None:
    from benchmarks.run_ocr_mlx import EMPTY_MD_CHARS

    assert EMPTY_MD_CHARS == 50


def test_parse_default_excludes_tilde(tmp_path: Path) -> None:
    """A bare `--parse-dir … --sample N` run (no --keep-tilde) must drop ~-prefixed
    working copies. The CLI computes skip_tilde = not args.keep_tilde, so the default
    selection excludes tilde files."""
    from benchmarks.run_ocr_mlx import select_pdfs

    _touch_pdfs(tmp_path, ["~tile_wip.pdf", "tile_final.pdf", "electrical_a.pdf"])
    # default (keep_tilde False) -> skip_tilde True
    keep_tilde = False
    kept = select_pdfs(tmp_path, skip_tilde=not keep_tilde)
    assert "~tile_wip.pdf" not in {p.name for p in kept}
    assert {p.name for p in kept} == {"electrical_a.pdf", "tile_final.pdf"}
    # opt-in keep -> tilde included
    keep_tilde = True
    assert len(select_pdfs(tmp_path, skip_tilde=not keep_tilde)) == 3


def test_resolve_prompt_returns_stable_identifier(tmp_path: Path) -> None:
    """The manifest needs a stable prompt id so two model runs can be verified to share
    a prompt. Default → "ocr_extract"; a file path → its resolved absolute path."""
    from benchmarks.run_ocr_mlx import _resolve_prompt

    text, ident = _resolve_prompt(None)
    assert ident == "ocr_extract"
    assert isinstance(text, str) and text

    pf = tmp_path / "custom_prompt.txt"
    pf.write_text("Transcribe everything verbatim.")
    text2, ident2 = _resolve_prompt(str(pf))
    assert text2 == "Transcribe everything verbatim."
    assert ident2 == str(pf.resolve())
