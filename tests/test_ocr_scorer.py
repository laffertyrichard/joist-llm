from __future__ import annotations


from benchmarks.ocr_scorer import extract_facts, fact_f1, markdown_similarity


def test_extract_facts_pulls_numbers_dates_codes_words() -> None:
    facts = extract_facts("Foundation slab $1,250.00 due 03/18/25 per drawing DC2102.")
    assert "cur:1250.00" in facts
    assert "date:03/18/25" in facts
    assert "code:dc2102" in facts
    assert "w:foundation" in facts


def test_identical_markdown_scores_one() -> None:
    md = "Wall detail: 16 studs @ $24.50 each, dated 05/12/26."
    assert fact_f1(md, md)["f1"] == 1.0


def test_reordered_lines_score_one() -> None:
    a = "Line one: 12 joists.\nLine two: $300 total."
    b = "Line two: $300 total.\nLine one: 12 joists."
    assert fact_f1(a, b)["f1"] == 1.0


def test_numeric_difference_lowers_score() -> None:
    a = "Total contract value $250,000.00."
    b = "Total contract value $260,000.00."
    assert fact_f1(a, b)["f1"] < 1.0


def test_both_empty_scores_one_local_empty_scores_zero() -> None:
    assert fact_f1("", "")["f1"] == 1.0
    assert fact_f1("", "Roof load 40 psf.")["f1"] == 0.0


def test_gold_beats_noisy_silver_when_local_is_correct() -> None:
    """The gold anchor surfaces local-beats-silver: local matches truth (gold);
    silver carries an OCR digit error, so local agrees with gold more than silver."""
    gold = "Amount due $1,250.00 on 03/18/25."
    silver = "Amount due $1,260.00 on 03/18/25."  # OCR misread 5 -> 6
    local = gold  # local read it correctly
    assert fact_f1(local, gold)["f1"] > fact_f1(local, silver)["f1"]


def test_markdown_similarity_is_ratio() -> None:
    assert markdown_similarity("abcd", "abcd") == 1.0
    assert 0.0 <= markdown_similarity("abcd", "abxy") < 1.0


def test_num_f1_isolates_numeric_signal() -> None:
    """num_f1 ignores prose words so a numeric OCR error is not swamped by matching
    boilerplate text — this is the signal that decides keep/kill on OCR-hard docs."""
    boilerplate = "the contractor shall provide materials per the approved drawings "
    a = boilerplate + "total $250,000.00"
    b = boilerplate + "total $260,000.00"  # one wrong digit amid identical prose
    sc = fact_f1(a, b)
    assert sc["num_f1"] < sc["f1"]  # numeric-only metric is harsher, not diluted


def test_date_error_scores_zero_not_inflated() -> None:
    """A wrong date must not be partially credited by its component integers."""
    sc = fact_f1("Due 03/19/25", "Due 03/18/25")
    assert sc["num_f1"] == 0.0
