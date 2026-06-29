"""Parse sub-bid filenames ({trade}_{vendor}_{ref}_{amount}_{date}) into a local
cost-prior reference (SQLite). Filename is the label source; PDF scope extraction
is deferred to Phase A.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

_TRADE_ALIASES = {
    "doors": "door", "windows": "window", "roofing": "roof", "cabinet": "cabinets",
    "countertop": "countertops", "appliance": "appliances", "fireplace": "fire", "chimney": "fire",
}
_MONEY = re.compile(r"^\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^\d+(?:\.\d+)?$")


class SubBid(BaseModel):
    trade: str
    vendor: str | None = None
    amount: float | None = None
    superseded: bool = False
    revision: bool = False


_PROJECT_CODE = re.compile(r"^(?:\(\d{1,2}\.\d{1,2}\.\d{2,4}\)\s*)?(\d{4}[A-Za-z])_(.*)$")


def parse_project_folder(folder_name: str) -> dict:
    """Parse a training-data project folder name into code/name/address.

    e.g. "(06.06.26) 2425C_summit_sales_center_5010_n_camelback_ridge_dr"
         -> {code: "2425C", name: "summit sales center", address: "5010 n camelback ridge dr"}
    Folders without a \\d{4}[A-Z] code (e.g. _inventory) return code=None.
    """
    m = _PROJECT_CODE.match(folder_name)
    if not m:
        return {"code": None, "name": folder_name.strip("_ ").replace("_", " ") or None,
                "address": None}
    code, rest = m.group(1).upper(), m.group(2)
    tokens = rest.split("_")
    # address = from the first all-digit token onward (street numbers lead addresses)
    addr_start = next((i for i, t in enumerate(tokens) if t.isdigit()), len(tokens))
    name = " ".join(tokens[:addr_start]).strip() or None
    address = " ".join(tokens[addr_start:]).strip() or None
    return {"code": code, "name": name, "address": address}


_EXTRACTABLE = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}


def iter_subbid_docs(root: Path):
    """Yield one dict per extractable doc under any */sub_bids/ directory.

    dict keys: path, filename, file_format, folder_name, folder_path, doc_id.
    doc_id = "<folder_name>__<stem>" (slashes flattened) — unique across projects.
    """
    for sub in sorted(root.rglob("sub_bids")):
        if not sub.is_dir():
            continue
        folder = sub.parent
        for path in sorted(sub.rglob("*")):
            if path.is_dir() or path.suffix.lower() not in _EXTRACTABLE:
                continue
            stem = path.stem
            doc_id = f"{folder.name}__{stem}".replace("/", "__")
            yield {
                "path": path,
                "filename": path.name,
                "file_format": path.suffix.lower().lstrip("."),
                "folder_name": folder.name,
                "folder_path": str(folder),
                "doc_id": doc_id,
            }


def parse_subbid_filename(name: str) -> SubBid | None:
    stem = Path(name).stem
    superseded = stem.startswith("~")
    tokens = stem.lstrip("~").split("_")
    if len(tokens) < 2:
        return None
    amount = None
    for tok in reversed(tokens):
        cleaned = tok.replace(",", "")
        if not (_MONEY.match(tok) and any(c.isdigit() for c in tok) and len(cleaned) >= 3):
            continue
        # Reject a bare integer (no ',' or '.') of 7+ digits: that is a YYYYMMDD
        # date or a reference/order id misread as money (e.g. 20250918, 512596223),
        # never a residential sub-bid amount. Real amounts in this corpus are always
        # currency-formatted ("32,230.00"), so this can't reach a legitimate value.
        if "." not in tok and "," not in tok and len(cleaned) >= 7:
            continue
        amount = float(cleaned)
        break
    if amount is None:
        return None
    trade = tokens[0].lower()
    trade = _TRADE_ALIASES.get(trade, trade)
    if len(trade) <= 1 or trade.isdigit():
        return None
    vendor = tokens[1].lower() if len(tokens) > 1 else None
    revision = bool(re.search(r"(?<![a-z])(co\d*|rev)(?![a-z])", stem.lower()))
    return SubBid(trade=trade, vendor=vendor, amount=amount, superseded=superseded, revision=revision)


def resolve_current(bids: list[SubBid]) -> list[SubBid]:
    """Drop `~`-prefixed superseded bids; keep the rest as current priors."""
    return [b for b in bids if not b.superseded]


def build_subbid_reference(root: Path, db: Path) -> int:
    bids: list[SubBid] = []
    for path in root.rglob("*"):
        if path.suffix.lower() in {".pdf", ".docx"} and "sub_bid" in str(path.parent).lower():
            parsed = parse_subbid_filename(path.name)
            if parsed:
                bids.append(parsed)
    current = resolve_current(bids)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.execute("DROP TABLE IF EXISTS subbid_priors")
        con.execute(
            "CREATE TABLE subbid_priors (trade TEXT, vendor TEXT, amount REAL, revision INTEGER)"
        )
        con.executemany(
            "INSERT INTO subbid_priors VALUES (?,?,?,?)",
            [(b.trade, b.vendor, b.amount, int(b.revision)) for b in current],
        )
        con.commit()
    return len(current)


def trade_priors(db: Path, trade: str) -> list[dict]:
    with closing(sqlite3.connect(db)) as con:
        con.row_factory = sqlite3.Row
        cur = con.execute(
            "SELECT * FROM subbid_priors WHERE trade = ? ORDER BY amount DESC", (trade.lower(),)
        )
        rows = [dict(r) for r in cur.fetchall()]
    return rows
