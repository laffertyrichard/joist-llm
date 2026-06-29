"""Mine pure finish-material line items from sub-bids.db into materials.db.

The heuristic classifier (classify) is the money/correctness path — pure and
unit-tested. The LLM call is injected so build_materials_db is hermetic in tests.
materials is rebuilt each run; llm_cache persists for resumability.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable

import httpx

MATERIALS_SCHEMA = """
CREATE TABLE materials(
  id INTEGER PRIMARY KEY,
  src_line_item_id INTEGER, doc_id TEXT, project_code TEXT,
  vendor TEXT, bid_date TEXT, trade TEXT,
  description TEXT, quantity REAL, unit TEXT, unit_price REAL, total REAL,
  has_price INTEGER, classified_by TEXT
);
"""
CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache(
  src_line_item_id INTEGER PRIMARY KEY, verdict TEXT
);
"""


# A line item is NOT pure material if it names labor/service/fee work.
LABOR_TOKENS = (
    "install", "labor", "demo", "prep", "freight", "remove", "haul",
    "service", "rental", "trip charge", "delivery", "flat fee",
)
# Units that are material-specific by themselves.
MATERIAL_UNITS = {"SF", "LF", "SLAB", "ROLL", "SY", "SQF"}
# Count units: material only when paired with a product noun.
COUNT_UNITS = {"EA", "EACH", "PC", "PCS", "PIECE", "SET"}
PRODUCT_NOUNS = (
    "tile", "stone", "quartz", "granite", "marble", "porcelain", "lvp",
    "vinyl", "plank", "faucet", "sink", "toilet", "tub", "shower", "fixture",
    "sconce", "pendant", "chandelier", "light", "fan", "cabinet", "vanity",
    "countertop", "appliance", "oven", "range", "refrigerator", "fridge",
    "dishwasher", "hood", "mirror", "glass", "window", "door", "hardware",
    "pull", "knob", "hinge", "handle",
)


DEFAULT_BASE_URL = "http://127.0.0.1:7003/v1"
DEFAULT_MODEL = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"

_ADJUDICATE_SYSTEM = (
    "You classify one construction bid line item. Answer with exactly one word: "
    "KEEP if it is a pure finish-MATERIAL cost (the product/material only). "
    "DROP if it is labor, installation, a service/fee, or a bundled material+labor "
    "line where material is not separated. When unsure, answer DROP."
)


def _verdict_from_text(text: str) -> str:
    """Parse the model's reply. KEEP only on an explicit keep with no drop signal;
    everything else (including ambiguity) -> drop."""
    t = (text or "").lower()
    if "keep" in t and "drop" not in t:
        return "keep"
    return "drop"


def llm_adjudicate(
    row: dict, *, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
    timeout_s: float = 60.0,
) -> str:
    """Live MLX adjudication for one ambiguous row -> 'keep'|'drop'.
    Network failure -> 'drop' (conservative; never invents a material)."""
    user = f"trade={row.get('trade')} unit={row.get('unit')} desc={row.get('description')}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _ADJUDICATE_SYSTEM},
            {"role": "user", "content": user},
        ],
        "max_tokens": 4,
        "temperature": 0.0,
    }
    try:
        r = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=timeout_s)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError):
        return "drop"
    return _verdict_from_text(text)


def classify(description: str | None, unit: str | None) -> str:
    """Return 'keep' | 'drop' | 'ambiguous' for one line item. Deterministic.
    Order matters: labor check first so 'Material & Labor ...' drops."""
    d = (description or "").lower().strip()
    u = (unit or "").upper().strip()
    if any(tok in d for tok in LABOR_TOKENS):
        return "drop"
    if d.startswith("material"):
        return "keep"
    if u in MATERIAL_UNITS:
        return "keep"
    if u in COUNT_UNITS and any(n in d for n in PRODUCT_NOUNS):
        return "keep"
    return "ambiguous"


IN_TRADES = (
    "tile", "flooring", "countertops", "appliances", "cabinets", "glass",
    "plumbing", "electrical", "windows_doors", "specialty",
)

_SELECT = f"""
SELECT li.id AS src_line_item_id, b.doc_id, b.project_code, b.vendor, b.bid_date,
       li.trade, li.description, li.quantity, li.unit, li.unit_price, li.total
FROM line_items li JOIN bids b ON li.bid_id = b.id
WHERE li.trade IN ({",".join("?" * len(IN_TRADES))})
ORDER BY li.id
"""


def _has_price(unit_price, total) -> int:
    return int((unit_price or 0) > 0 or (total or 0) > 0)


# Finish-material descriptors beyond PRODUCT_NOUNS, used to tell a real material
# callout from a bare room/area lump sum (e.g. "Kitchen", "Jill's Closet").
_MATERIAL_CALLOUT_EXTRA = (
    "veneer", "frameless", "oak", "laminate", "wainscot", "ditra", "slab",
    "panel", "shaker", "blum", "backsplash", "stained", "finish",
)


def _has_material_callout(description: str | None) -> bool:
    d = (description or "").lower()
    return (any(n in d for n in PRODUCT_NOUNS)
            or any(k in d for k in _MATERIAL_CALLOUT_EXTRA))


def init_materials_db(db: Path) -> None:
    """Drop+recreate materials (cheap, deterministic rebuild); keep llm_cache."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.executescript("DROP TABLE IF EXISTS materials;" + MATERIALS_SCHEMA + CACHE_SCHEMA)
        con.commit()


def build_materials_db(
    src_db: Path, dst_db: Path, llm: Callable[[dict], str]
) -> int:
    """Mine IN-trade line items from src_db into dst_db. Returns rows written.
    llm(row) -> 'keep'|'drop' is called only on ambiguous, cache-miss rows."""
    init_materials_db(dst_db)
    with closing(sqlite3.connect(src_db)) as scon:
        scon.row_factory = sqlite3.Row
        rows = [dict(r) for r in scon.execute(_SELECT, IN_TRADES).fetchall()]

    with closing(sqlite3.connect(dst_db)) as dcon:
        cache = dict(dcon.execute("SELECT src_line_item_id, verdict FROM llm_cache"))
        written = 0
        judged = 0
        for r in rows:
            verdict = classify(r["description"], r["unit"])
            classified_by = "heuristic"
            if verdict == "ambiguous":
                classified_by = "llm"
                sid = r["src_line_item_id"]
                if sid in cache:
                    verdict = cache[sid]
                else:
                    verdict = llm(r)
                    dcon.execute(
                        "INSERT OR REPLACE INTO llm_cache(src_line_item_id, verdict) "
                        "VALUES (?,?)", (sid, verdict))
                    cache[sid] = verdict
                    judged += 1
                    # persist verdicts mid-run so a crash in the ~5k-call LLM pass
                    # resumes from the cache instead of redoing everything
                    if judged % 50 == 0:
                        dcon.commit()
            if verdict != "keep":
                continue
            # A bare lump sum (a room/area total with no product callout) serves
            # neither use case — no per-unit price for a cost prior, no product
            # callout for the catalog — and is the likeliest bundled material+labor
            # row. Drop it even when upstream said keep.
            if (r["unit"] or "").upper() == "LS" and not _has_material_callout(r["description"]):
                continue
            dcon.execute(
                "INSERT INTO materials(src_line_item_id, doc_id, project_code, vendor, "
                "bid_date, trade, description, quantity, unit, unit_price, total, "
                "has_price, classified_by) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["src_line_item_id"], r["doc_id"], r["project_code"], r["vendor"],
                 r["bid_date"], r["trade"], r["description"], r["quantity"], r["unit"],
                 r["unit_price"], r["total"], _has_price(r["unit_price"], r["total"]),
                 classified_by),
            )
            written += 1
        dcon.commit()
    return written
