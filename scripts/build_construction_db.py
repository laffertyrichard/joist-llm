"""Build the local construction data layer (catalog + sub-bid priors) into one
gitignored SQLite DB from the project folders under training-data/.

Usage:
    python scripts/build_construction_db.py
    python scripts/build_construction_db.py --root training-data --db training-data/_derived/construction.db
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.domain.catalog import build_catalog
from joist_llm.domain.subbids import build_subbid_reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--db", default="training-data/_derived/construction.db")
    args = ap.parse_args()

    root, db = Path(args.root), Path(args.db)
    n_cat = build_catalog(root, db)
    n_bid = build_subbid_reference(root, db)
    print(f"catalog: {n_cat} canonical items  ·  subbid_priors: {n_bid} current bids")
    print(f"wrote {db}")


if __name__ == "__main__":
    main()
