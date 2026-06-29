"""Integrity review of sub-bids.db: malformed rows, referential integrity, range
sanity across bids / line_items / trade_allocations / projects. Read-only.
Usage: python scripts/review_subbids_db.py"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "training-data" / "_derived" / "sub-bids.db"

CHECKS = [
    ("── TABLE COUNTS", None),
    ("projects", "SELECT COUNT(*) FROM projects"),
    ("bids", "SELECT COUNT(*) FROM bids"),
    ("line_items", "SELECT COUNT(*) FROM line_items"),
    ("trade_allocations", "SELECT COUNT(*) FROM trade_allocations"),
    ("── REFERENTIAL INTEGRITY", None),
    ("line_items orphan bid_id", "SELECT COUNT(*) FROM line_items WHERE bid_id NOT IN (SELECT id FROM bids)"),
    ("trade_alloc orphan bid_id", "SELECT COUNT(*) FROM trade_allocations WHERE bid_id NOT IN (SELECT id FROM bids)"),
    ("bids folder not in projects", "SELECT COUNT(*) FROM bids WHERE folder_path NOT IN (SELECT folder_path FROM projects)"),
    ("duplicate doc_id", "SELECT COUNT(*)-COUNT(DISTINCT doc_id) FROM bids"),
    ("── BIDS malformed/suspicious", None),
    ("trade NULL/empty", "SELECT COUNT(*) FROM bids WHERE trade IS NULL OR trade=''"),
    ("trade purely numeric", "SELECT COUNT(*) FROM bids WHERE trade GLOB '[0-9]*'"),
    ("vendor NULL", "SELECT COUNT(*) FROM bids WHERE vendor IS NULL"),
    ("amount looks like YEAR(1990-2030)", "SELECT COUNT(*) FROM bids WHERE amount=ROUND(amount) AND amount BETWEEN 1990 AND 2030"),
    ("amount looks like DATE(6-8 digit int)", "SELECT COUNT(*) FROM bids WHERE amount=ROUND(amount) AND amount>=100000 AND amount<100000000"),
    ("amount negative", "SELECT COUNT(*) FROM bids WHERE amount<0"),
    ("amount absurd >5M", "SELECT COUNT(*) FROM bids WHERE amount>5000000"),
    ("extracted_total negative", "SELECT COUNT(*) FROM bids WHERE extracted_total<0"),
    ("extracted_total absurd >5M", "SELECT COUNT(*) FROM bids WHERE extracted_total>5000000"),
    ("ok but extracted_total NULL", "SELECT COUNT(*) FROM bids WHERE extract_status='ok' AND extracted_total IS NULL"),
    ("ok but extracted_total=0", "SELECT COUNT(*) FROM bids WHERE extract_status='ok' AND extracted_total=0"),
    ("bid_date malformed", "SELECT COUNT(*) FROM bids WHERE bid_date IS NOT NULL AND bid_date NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'"),
    ("── LINE_ITEMS malformed/range", None),
    ("description NULL/empty", "SELECT COUNT(*) FROM line_items WHERE description IS NULL OR description=''"),
    ("total NULL", "SELECT COUNT(*) FROM line_items WHERE total IS NULL"),
    ("total negative", "SELECT COUNT(*) FROM line_items WHERE total<0"),
    ("quantity negative", "SELECT COUNT(*) FROM line_items WHERE quantity<0"),
    ("unit_price negative", "SELECT COUNT(*) FROM line_items WHERE unit_price<0"),
    ("qty*price != total (>2% & >$1)", "SELECT COUNT(*) FROM line_items WHERE quantity IS NOT NULL AND unit_price IS NOT NULL AND total IS NOT NULL AND total<>0 AND abs(quantity*unit_price-total)>0.02*abs(total) AND abs(quantity*unit_price-total)>1"),
    ("absurd line total >2M", "SELECT COUNT(*) FROM line_items WHERE total>2000000"),
    ("── TRADE_ALLOCATIONS", None),
    ("amount NULL", "SELECT COUNT(*) FROM trade_allocations WHERE amount IS NULL"),
    ("amount negative", "SELECT COUNT(*) FROM trade_allocations WHERE amount<0"),
    ("trade NULL/empty", "SELECT COUNT(*) FROM trade_allocations WHERE trade IS NULL OR trade=''"),
    ("── PROJECTS", None),
    ("code NULL", "SELECT COUNT(*) FROM projects WHERE code IS NULL"),
    ("name NULL", "SELECT COUNT(*) FROM projects WHERE name IS NULL"),
    ("duplicate folder_path", "SELECT COUNT(*)-COUNT(DISTINCT folder_path) FROM projects"),
]


def main() -> None:
    con = sqlite3.connect(DB)
    for label, sql in CHECKS:
        if sql is None:
            print(f"\n══════ {label[3:]} ══════")
        else:
            print(f"  {label:38} {con.execute(sql).fetchone()[0]}")

    print("\n══════ SAMPLES: amounts that look like dates/years ══════")
    for r in con.execute(
        "SELECT filename, amount FROM bids WHERE amount=ROUND(amount) AND "
        "((amount BETWEEN 1990 AND 2030) OR (amount>=100000 AND amount<100000000)) LIMIT 10"
    ):
        print(f"     {r[1]!s:>12}  {r[0][:62]}")

    print("\n══════ SAMPLES: short/numeric trades ══════")
    for r in con.execute(
        "SELECT trade, COUNT(*) n FROM bids WHERE trade GLOB '[0-9]*' OR length(trade)<=2 "
        "GROUP BY trade ORDER BY n DESC LIMIT 12"
    ):
        print(f"     {r[0]!r:20} x{r[1]}")

    mx = con.execute("SELECT bid_id, COUNT(*) n FROM line_items GROUP BY bid_id ORDER BY n DESC LIMIT 1").fetchone()
    print(f"\n  max line_items on one bid: {mx[1]} (bid_id {mx[0]})")


if __name__ == "__main__":
    main()
