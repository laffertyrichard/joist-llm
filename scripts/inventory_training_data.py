"""Read-only inventory of the construction project folders under training-data/.

Surveys every project to answer one question: how many *trainable* input->output
pairs actually exist, and where. Classifies content into three buckets:

  (1) directly trainable   — scope-description -> quantity/unit/price rows
  (2) labelable-with-effort — sub-bid filenames (trade/vendor/amount) + scope in PDF
  (3) raw context / RAG     — plans, drawings, PDFs, images, audio (not text pairs)

Never modifies project files. Writes a JSON (full detail) + Markdown (counts-only
summary) to training-data/_inventory/, which is gitignored — so vendor pricing and
client names never reach git.

Usage:
    /opt/homebrew/anaconda3/bin/python scripts/inventory_training_data.py
    python scripts/inventory_training_data.py --root training-data --out training-data/_inventory
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path

try:
    import pandas as pd
except ImportError:  # pragma: no cover - surfaced at runtime
    pd = None

# --- taxonomy normalization -------------------------------------------------

CANON_FOLDERS = {
    "sub_bids": "sub_bids", "soft_bids": "sub_bids", "bidding_documents": "bid_docs",
    "bid_docs": "bid_docs", "contract_proposal": "contract_proposal",
    "cost_catalog": "cost_catalog", "cost_catalogs": "cost_catalog",
    "arch_admin": "arch_admin", "architectural": "arch_admin",
    "permits_inspections": "permits_inspections", "inspections_permits": "permits_inspections",
    "hoa_precon": "hoa_precon", "wreca_hoa": "hoa_precon", "email": "email",
    "mls": "mls", "invoices": "invoices", "invoices_cos": "invoices",
    "lien_waivers": "lien_waivers", "notes_pics_video": "notes_pics_video",
}

# extension -> trainability bucket
BUCKET_BY_EXT = {
    "xlsx": "structured", "xlsm": "structured", "csv": "structured", "docx": "structured",
    "pdf": "rag", "msg": "rag", "txt": "rag",
    "jpg": "vision", "jpeg": "vision", "png": "vision", "dwg": "vision",
    "rvt": "vision", "ifc": "vision", "m4a": "audio", "zip": "archive",
}

# sheet types that are genuine scope->output training pairs (exclude cost_catalog:
# it's a shared reference catalog, duplicated across projects, and pricing belongs
# in retrieval/tooling, not the fine-tune).
TRAINABLE_TYPES = {"takeoff", "scope_price", "materials"}

# merge singular/plural and obvious sub-bid trade variants
TRADE_ALIASES = {
    "doors": "door", "windows": "window", "roofing": "roof", "cabinet": "cabinets",
    "countertop": "countertops", "appliance": "appliances", "heater": "heaters",
    "shade": "shades", "fireplace": "fire", "chimney": "fire",
}

# header keyword -> directly-trainable sheet type (bucket 1)
SHEET_SIGNATURES = {
    "takeoff": ({"classification"}, {"quantity", "uom", "qty"}),
    "scope_price": ({"area", "room", "scope"}, {"price", "install"}),
    "cost_catalog": ({"item"}, {"cost", "markup"}),
    "materials": ({"material", "selection", "sku", "product"}, {"qty", "price", "cost", "unit"}),
}

MONEY = re.compile(r"^\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^\d+(?:\.\d+)?$")


def canon_folder(name: str) -> str:
    return CANON_FOLDERS.get(name.strip().lower(), "other")


def classify_sheet(headers: list[str]) -> str | None:
    """Return a bucket-1 sheet type if the header row matches a known signature."""
    hset = {str(h).strip().lower() for h in headers if str(h) != "nan"}

    def hit(keys: set[str]) -> bool:
        return any(any(k in h for h in hset) for k in keys)

    for stype, (must, also) in SHEET_SIGNATURES.items():
        if hit(must) and hit(also):
            return stype
    return None


def parse_subbid(filename: str) -> dict | None:
    """Parse `{trade}_{vendor}_{ref}_{amount}_{date}.ext`; tolerant of `~`/`co`/`rev`."""
    stem = Path(filename).stem
    superseded = stem.startswith("~")
    tokens = stem.lstrip("~").split("_")
    if len(tokens) < 2:
        return None
    amount = None
    for tok in reversed(tokens):
        cleaned = tok.replace(",", "")
        if MONEY.match(tok) and any(c.isdigit() for c in tok) and len(cleaned) >= 3:
            amount = float(cleaned)
            break
    revision = bool(re.search(r"\b(co\d*|rev)\b", stem.lower()))
    trade = tokens[0].lower()
    trade = TRADE_ALIASES.get(trade, trade)
    if len(trade) <= 1 or trade.isdigit():  # parse artifact, not a real trade
        trade = "unparsed"
    return {
        "trade": trade,
        "amount": amount,
        "revision": revision,
        "superseded": superseded,
        "parsed_amount": amount is not None,
    }


def inventory_spreadsheet(path: Path) -> list[dict]:
    """Per-sheet: row count, bucket-1 type (if any), and clean-pair estimate."""
    if pd is None:
        return [{"error": "pandas unavailable"}]
    out: list[dict] = []
    try:
        xl = pd.ExcelFile(path)
    except Exception as exc:  # corrupt / locked / password-protected
        return [{"error": f"{type(exc).__name__}"}]
    for sheet in xl.sheet_names:
        try:
            df = xl.parse(sheet, header=0)
        except Exception:
            continue
        df = df.dropna(how="all")
        rows = int(df.shape[0])
        stype = classify_sheet(list(df.columns))
        pairs = 0
        if stype and df.shape[1] >= 2:
            # label text may sit behind an optional ID column; require a label cell in
            # the first two columns plus at least one other populated (value) cell.
            has_label = df.iloc[:, :2].notna().any(axis=1)
            has_value = df.notna().sum(axis=1) >= 2
            pairs = int((has_label & has_value).sum())
        out.append({"sheet": str(sheet)[:40], "rows": rows, "type": stype, "pairs": pairs})
    return out


def inventory_project(proj: Path) -> dict:
    files = [p for p in proj.rglob("*") if p.is_file() and p.name != ".DS_Store"]
    ext_hist: Counter = Counter()
    bucket_files: Counter = Counter()
    folders: Counter = Counter()
    sheets: list[dict] = []
    subbids: list[dict] = []

    for f in files:
        ext = f.suffix.lower().lstrip(".")
        ext_hist[ext] += 1
        bucket_files[BUCKET_BY_EXT.get(ext, "other")] += 1
        top = f.relative_to(proj).parts[0]
        folders[canon_folder(top)] += 1
        if ext in {"xlsx", "xlsm"}:
            sheets.extend({**s, "file": f.name} for s in inventory_spreadsheet(f))
        if "sub_bid" in str(f.parent).lower() and ext in {"pdf", "docx"}:
            parsed = parse_subbid(f.name)
            if parsed:
                subbids.append(parsed)

    clean_pairs = sum(s.get("pairs", 0) for s in sheets if s.get("type") in TRAINABLE_TYPES)
    catalog_rows = sum(s.get("rows", 0) for s in sheets if s.get("type") == "cost_catalog")
    subbid_pairs = sum(1 for s in subbids if not s["superseded"])
    return {
        "files": len(files),
        "ext_hist": dict(ext_hist.most_common()),
        "bucket_files": dict(bucket_files),
        "folders": dict(folders.most_common()),
        "sheets": sheets,
        "subbids": subbids,
        "clean_pairs": clean_pairs,
        "catalog_rows": catalog_rows,
        "subbid_pairs": subbid_pairs,
    }


def render_markdown(agg: dict, projects: dict) -> str:
    lines = ["# Training-Data Inventory (counts only — no PII)\n"]
    lines.append(f"- Projects: **{agg['n_projects']}**  ·  files: **{agg['n_files']:,}**")
    lines.append(f"- **Directly-trainable scope->output pairs (LoRA): ~{agg['clean_pairs']:,}**")
    lines.append(f"- Sub-bid records (cost RAG / bucket 2): ~{agg['subbid_pairs']:,}")
    lines.append(f"- Cost-catalog rows (shared reference, dedupe needed — NOT pairs): ~{agg['catalog_rows']:,}")
    lines.append("\n## File buckets (trainability)\n")
    for b, n in sorted(agg["bucket_files"].items(), key=lambda x: -x[1]):
        lines.append(f"- {b}: {n:,}")
    lines.append("\n## Bucket-1 sheet types (clean pairs by type)\n")
    for t, n in sorted(agg["pairs_by_type"].items(), key=lambda x: -x[1]):
        lines.append(f"- {t}: ~{n:,} pairs")
    lines.append("\n## Sub-bids by trade (current, non-superseded)\n")
    for trade, n in sorted(agg["subbids_by_trade"].items(), key=lambda x: -x[1])[:25]:
        lines.append(f"- {trade}: {n}")
    lines.append("\n## Per-project clean-pair yield\n")
    for name, p in sorted(projects.items(), key=lambda x: -x[1]["clean_pairs"]):
        lines.append(f"- {name[:40]}: {p['clean_pairs']} clean + {p['subbid_pairs']} sub-bid")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--out", default="training-data/_inventory")
    ap.add_argument("--match", default="*", help="fnmatch glob to filter project dirs (e.g. '(*' for warranty)")
    args = ap.parse_args()

    root = Path(args.root)
    projects = {
        d.name: inventory_project(d)
        for d in sorted(root.iterdir())
        if d.is_dir() and not d.name.startswith("_") and fnmatch(d.name, args.match)
    }

    pairs_by_type: Counter = Counter()
    subbids_by_trade: Counter = Counter()
    bucket_files: Counter = Counter()
    for p in projects.values():
        for s in p["sheets"]:
            if s.get("type"):
                pairs_by_type[s["type"]] += s.get("pairs", 0)
        for sb in p["subbids"]:
            if not sb["superseded"]:
                subbids_by_trade[sb["trade"]] += 1
        for b, n in p["bucket_files"].items():
            bucket_files[b] += n

    agg = {
        "n_projects": len(projects),
        "n_files": sum(p["files"] for p in projects.values()),
        "clean_pairs": sum(p["clean_pairs"] for p in projects.values()),
        "catalog_rows": sum(p["catalog_rows"] for p in projects.values()),
        "subbid_pairs": sum(p["subbid_pairs"] for p in projects.values()),
        "pairs_by_type": dict(pairs_by_type),
        "subbids_by_trade": dict(subbids_by_trade),
        "bucket_files": dict(bucket_files),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inventory.json").write_text(json.dumps({"agg": agg, "projects": projects}, indent=1))
    (out / "inventory.md").write_text(render_markdown(agg, projects))

    print(f"projects={agg['n_projects']}  files={agg['n_files']:,}")
    print(f"TRAINABLE scope->output pairs (LoRA) ~{agg['clean_pairs']:,}")
    print(f"sub-bid records (cost RAG) ~{agg['subbid_pairs']:,}")
    print(f"cost-catalog rows (shared ref, dedupe needed) ~{agg['catalog_rows']:,}")
    print("trainable pairs by type:", {k: v for k, v in pairs_by_type.most_common() if k in TRAINABLE_TYPES})
    print(f"wrote {out/'inventory.json'} and {out/'inventory.md'}")


if __name__ == "__main__":
    main()
