"""Build the held-out eval set: walk trainable spreadsheets, validate gold units with
the dimension parser, dedup by normalized scope, and freeze to eval.jsonl + a
manifest (counts + content checksum). Pure-ish: only filesystem I/O at the edges.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from joist_llm.domain import parse_dimension
from joist_llm.eval.schema import EvalItem
from joist_llm.eval.sheets import iter_eval_rows


def _norm_scope(scope: str) -> str:
    return " ".join(scope.lower().split())


def _is_invalid_dimension(unit: str | None) -> bool:
    """A unit that looks dimensional (has a ' or ") but won't parse is garbage gold."""
    if unit and ('"' in unit or "'" in unit):
        return parse_dimension(unit) is None
    return False


def _item_id(sheet_type: str, norm_scope: str) -> str:
    return hashlib.sha1(f"{sheet_type}|{norm_scope}".encode()).hexdigest()[:16]


def build_eval_set(root: Path, out: Path) -> dict:
    """Walk root for trainable sheets -> validated, deduped eval.jsonl + manifest."""
    seen: dict[str, EvalItem] = {}
    dropped = 0
    n_deduped = 0
    by_type: Counter = Counter()

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".xlsx", ".xlsm"}:
            continue
        try:
            rows = iter_eval_rows(path)
        except Exception as exc:  # corrupt / locked workbook
            logging.warning("skipping unreadable workbook %s: %s", path, exc)
            continue
        project = path.relative_to(root).parts[0]
        for row in rows:
            unit = row["unit"]
            if _is_invalid_dimension(unit):
                dropped += 1
                continue
            norm = _norm_scope(row["scope"])
            item_id = _item_id(row["sheet_type"], norm)
            if item_id in seen:
                n_deduped += 1
                continue
            parsed = parse_dimension(unit) if unit else None
            seen[item_id] = EvalItem(
                id=item_id,
                source_project=project,
                sheet_type=row["sheet_type"],
                scope=row["scope"],
                quantity=row["quantity"],
                unit=unit,
                unit_inches=parsed.inches if parsed else None,
                price=row["price"],
                raw=row["raw"],
            )
            by_type[row["sheet_type"]] += 1

    items = list(seen.values())
    out.mkdir(parents=True, exist_ok=True)
    lines = [it.model_dump_json() for it in items]
    content = "\n".join(lines) + ("\n" if lines else "")
    (out / "eval.jsonl").write_text(content, encoding="utf-8", newline="\n")
    checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = {
        "n_items": len(items),
        "by_type": dict(by_type),
        "n_dropped": dropped,
        "n_deduped": n_deduped,
        "checksum": checksum,
    }
    (out / "eval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
