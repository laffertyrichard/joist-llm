import openpyxl

from joist_llm.domain.catalog import (
    build_catalog,
    dedupe_catalog,
    normalize_item,
    query_catalog,
    read_catalog_xlsx,
)


def test_normalize_item():
    assert normalize_item("  Portable Toilet ") == "portable toilet"
    assert normalize_item("Dumpster\n") == "dumpster"


def test_dedupe_catalog_keeps_one_per_item_with_provenance():
    rows = [
        {"item": "Dumpster", "cost_low": 610, "cost_high": 610, "unit": "Monthly", "markup": 70},
        {"item": "dumpster", "cost_low": 600, "cost_high": 620, "unit": "Monthly", "markup": 70},
        {"item": "Portable Toilet", "cost_low": 350, "cost_high": 350, "unit": "Monthly", "markup": 70},
    ]
    deduped = dedupe_catalog(rows)
    assert len(deduped) == 2
    dump = next(r for r in deduped if r["item_key"] == "dumpster")
    assert dump["sources"] == 2  # both Dumpster rows collapsed
    assert dump["cost_low"] == 610  # frequency tie -> first-inserted value wins


def test_read_catalog_xlsx(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Cost (High)", "Unit", "Markup"])
    ws.append(["Portable Toilet", 350, 350, "Monthly", 70])
    ws.append([None, None, None, None, None])  # blank row ignored
    f = tmp_path / "cat.xlsx"
    wb.save(f)
    rows = read_catalog_xlsx(f)
    assert rows == [
        {"item": "Portable Toilet", "cost_low": 350.0, "cost_high": 350.0, "unit": "Monthly", "markup": 70.0}
    ]


def test_build_and_query_catalog(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Cost (High)", "Unit", "Markup"])
    ws.append(["Dumpster", 610, 610, "Monthly", 70])
    proj = tmp_path / "2515R_demo" / "cost_catalog"
    proj.mkdir(parents=True)
    wb.save(proj / "catalog.xlsx")

    db = tmp_path / "construction.db"
    n = build_catalog(tmp_path, db)
    assert n == 1

    row = query_catalog(db, "dumpster")
    assert row["cost_low"] == 610.0
    assert row["unit"] == "Monthly"
    assert query_catalog(db, "nonexistent") is None


def _catalog_at(path, item, low, high):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Cost (High)", "Unit", "Markup"])
    ws.append([item, low, high, "Monthly", 70])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def test_build_catalog_dedup_winner_is_deterministic_across_files(tmp_path):
    # Two projects define the same item at different costs (each appears once, a
    # frequency tie). The sorted(rglob) walk fixes insertion order, so the winner
    # is the lexicographically-first project's value, deterministically.
    _catalog_at(tmp_path / "2513R_a" / "cost_catalog" / "c.xlsx", "Dumpster", 610, 610)
    _catalog_at(tmp_path / "2599R_b" / "cost_catalog" / "c.xlsx", "Dumpster", 900, 900)
    db = tmp_path / "construction.db"
    assert build_catalog(tmp_path, db) == 1
    row = query_catalog(db, "dumpster")
    assert row["sources"] == 2
    assert row["cost_low"] == 610.0  # 2513R_a sorts before 2599R_b
