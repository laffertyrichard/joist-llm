"""Build training-data/_derived/materials.db from sub-bids.db.

  python scripts/build_materials_db.py \
    --src training-data/_derived/sub-bids.db \
    --dst training-data/_derived/materials.db \
    --base-url http://127.0.0.1:7003/v1 \
    --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit

materials is rebuilt each run; llm_cache persists so re-runs skip judged rows.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from joist_llm.domain.materials_db import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    build_materials_db,
    llm_adjudicate,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mine finish-material line items from sub-bids.db into materials.db."
    )
    ap.add_argument("--src", type=Path, default=Path("training-data/_derived/sub-bids.db"))
    ap.add_argument("--dst", type=Path, default=Path("training-data/_derived/materials.db"))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    llm = partial(llm_adjudicate, base_url=args.base_url, model=args.model)
    n = build_materials_db(args.src, args.dst, llm=llm)

    con = sqlite3.connect(args.dst)
    by = dict(con.execute(
        "SELECT classified_by, COUNT(*) FROM materials GROUP BY classified_by"
    ))
    priced = con.execute("SELECT COUNT(*) FROM materials WHERE has_price=1").fetchone()[0]
    print(f"materials.db: {n} rows  (heuristic={by.get('heuristic', 0)} "
          f"llm={by.get('llm', 0)}  priced={priced})")


if __name__ == "__main__":
    main()
