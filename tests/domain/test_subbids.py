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
