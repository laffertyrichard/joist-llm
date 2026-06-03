from joist_llm.domain.subbids import (
    SubBid,
    build_subbid_reference,
    parse_subbid_filename,
    resolve_current,
    trade_priors,
)


def test_parse_subbid_filename():
    sb = parse_subbid_filename("framing_leblanc_20251014_32,230.00_10.14.25.docx")
    assert sb.trade == "framing"
    assert sb.amount == 32230.0
    assert sb.superseded is False
    assert sb.revision is False


def test_parse_superseded_and_revision():
    assert parse_subbid_filename("~demo_dustsharkz_20251021_53,201.80_10.21.25.pdf").superseded is True
    assert parse_subbid_filename("countertops_accent_24176_109,627.91_rev_05.07.26.pdf").revision is True


def test_parse_trade_alias_and_artifact():
    assert parse_subbid_filename("doors_acme_1_500.00_01.01.26.pdf").trade == "door"
    assert parse_subbid_filename("x_weird_name.pdf") is None  # no amount -> unparseable


def test_bare_date_or_id_token_is_not_an_amount():
    # A bare 8-digit YYYYMMDD date (or long bare id) must not be misread as money;
    # with no currency-formatted token present, the file is dropped, not guessed.
    assert parse_subbid_filename("staking_ldg_20250918_09.18.25.pdf") is None
    assert parse_subbid_filename("specsheets_build_512596223.pdf") is None
    # A real formatted amount appearing after a date token is still recovered.
    assert parse_subbid_filename("staking_ldg_20250918_6,239.00_09.18.25.pdf").amount == 6239.0


def test_formatted_large_amount_survives():
    # Boundary guard: the bare-integer rejection must NOT reject a comma/decimal
    # formatted million-dollar amount (only bare unformatted ids/dates are dropped).
    sb = parse_subbid_filename("sitework_apex_1,250,000.00_03.14.26.pdf")
    assert sb.amount == 1250000.0


def test_resolve_current_drops_superseded():
    bids = [
        SubBid(trade="tile", vendor="vbs", amount=210754.41, superseded=False, revision=False),
        SubBid(trade="tile", vendor="vbs", amount=15647.42, superseded=True, revision=True),
    ]
    current = resolve_current(bids)
    assert len(current) == 1
    assert current[0].amount == 210754.41


def test_build_and_query(tmp_path):
    sb_dir = tmp_path / "2515R_demo" / "sub_bids"
    sb_dir.mkdir(parents=True)
    (sb_dir / "framing_leblanc_20251014_32,230.00_10.14.25.pdf").write_text("x")
    (sb_dir / "plumbing_accent_1_34,950.00_10.15.25.pdf").write_text("x")
    db = tmp_path / "construction.db"

    n = build_subbid_reference(tmp_path, db)
    assert n == 2

    framing = trade_priors(db, "framing")
    assert len(framing) == 1
    assert framing[0]["amount"] == 32230.0
