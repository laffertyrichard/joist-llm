"""2-hourly health check for the full-corpus sub-bids.db build.
Reports progress, match-rate, errors, server status, and a few sample
extractions so a human (or agent) can confirm the run is on track.
Read-only. Usage: python scripts/subbids_monitor.py"""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
D = REPO / "training-data" / "_derived"
DB = D / "sub-bids.db"
LOG = REPO / "scratchpad_fullrun.log"


def _alive() -> str:
    out = subprocess.run(["pgrep", "-f", "build_subbids_db"], capture_output=True, text=True)
    return f"RUNNING (pids {out.stdout.split()})" if out.returncode == 0 else "NOT RUNNING"


def _server() -> str:
    try:
        urllib.request.urlopen("http://127.0.0.1:7003/v1/models", timeout=5)
        return "alive"
    except Exception as e:  # noqa: BLE001
        return f"DOWN ({e})"


def _count(pattern: str) -> int:
    return len(list(D.glob(pattern)))


def main() -> None:
    print("=== sub-bids.db build monitor ===")
    print(f"build process : {_alive()}")
    print(f"extractor 7003: {_server()}")
    print(f"md sidecars   : {_count('subbid_md/*.md')}")
    print(f"json sidecars : {_count('subbid_json/*.json')}")

    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    total = con.execute("SELECT COUNT(*) FROM bids").fetchone()[0]
    ok = con.execute("SELECT COUNT(*) FROM bids WHERE extract_status='ok'").fetchone()[0]
    matched = con.execute(
        "SELECT COUNT(*) FROM bids WHERE total_matches_filename=1"
    ).fetchone()[0]
    items = con.execute("SELECT COUNT(*) FROM line_items").fetchone()[0]
    zeros = con.execute(
        "SELECT COUNT(*) FROM bids WHERE extract_status='ok' AND extracted_total=0"
    ).fetchone()[0]
    print(f"\nbids (spine)     : {total}")
    print(f"extracted ok     : {ok}  ({100*ok//max(total,1)}% of corpus)")
    print(f"total match truth: {matched}/{ok}" + (f" ({100*matched//ok}%)" if ok else ""))
    print(f"extracted_total=0: {zeros}  (hard-fail extractions to watch)")
    print(f"line items       : {items}")

    print("\nper-project extract progress (done/total):")
    rows = con.execute(
        "SELECT project_code, "
        "SUM(extract_status='ok') AS done, COUNT(*) AS n "
        "FROM bids GROUP BY project_code ORDER BY done*1.0/n, project_code"
    ).fetchall()
    for r in rows[:12]:
        bar = "#" * int(12 * (r["done"] / max(r["n"], 1)))
        print(f"  {str(r['project_code'] or '—'):8} {r['done']:3}/{r['n']:<3} {bar}")
    if len(rows) > 12:
        print(f"  ... +{len(rows)-12} more projects")

    print("\nrecent errors in log (last 8):")
    if LOG.exists():
        errs = [ln for ln in LOG.read_text(errors="ignore").splitlines()
                if "ERROR" in ln][-8:]
        print("\n".join("  " + e for e in errs) or "  (none)")
    else:
        print("  (no log yet)")

    print("\nsample extractions (5 most recent ok):")
    samp = con.execute(
        "SELECT filename, amount, extracted_total, total_matches_filename AS m "
        "FROM bids WHERE extract_status='ok' ORDER BY id DESC LIMIT 5"
    ).fetchall()
    for s in samp:
        flag = "OK " if s["m"] == 1 else "DIFF"
        print(f"  [{flag}] {s['filename'][:50]:52} fname={s['amount']} extr={s['extracted_total']}")

    print(f"\ndisk free: {shutil.disk_usage(REPO).free // 2**30} GB")


if __name__ == "__main__":
    main()
