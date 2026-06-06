"""Bid-extraction cascade benchmark orchestrator.

Runs a backend/model over the Dickmann sub_bids (olmOCR markdown or pdfplumber
text), writing per-doc extraction records to a timestamped sidecar dir; supports
the two-phase in-session cloud oracle (--emit-requests / --ingest-session) and a
--funnel mode that aggregates the cascade. See
docs/superpowers/specs/2026-06-05-local-bid-extraction-cascade-design.md.

Usage:
  # local candidate over olmOCR markdown:
  python3 benchmarks/run_bid_extract.py --backend mlx --model mlx-community/Qwen3-32B-4bit \
      --input olmocr --md-dir benchmarks/results/ocr-md-20260605-151127 --base-url http://127.0.0.1:7100/v1
  # session oracle (cloud tier), two phases:
  python3 benchmarks/run_bid_extract.py --emit-requests --md-dir <dir> --out results/bid-session-<ts>
  #   (agent fills responses/, then)
  python3 benchmarks/run_bid_extract.py --ingest-session results/bid-session-<ts>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.bid_extract_backends import (  # noqa: E402
    extract_bid_mlx,
    session_request_dict,
)
from benchmarks.bid_extract_gate import evaluate_gate  # noqa: E402
from benchmarks.bid_extract_prompt import (  # noqa: E402
    VENDOR_ATTRIBUTION_RULE,
    parse_and_postprocess,
)
from benchmarks.bid_extract_scorer import (  # noqa: E402
    score_against_reference,
    score_against_truth,
)
from benchmarks.bid_extract_truth import parse_filename_truth  # noqa: E402
from benchmarks.run_benchmarks import RESULTS_DIR  # noqa: E402


def list_doc_ids(md_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(md_dir).glob("*.md"))


def build_doc_record(doc_id: str, *, raw: str, finish_reason: str | None,
                    wall_s: float, reference: dict | None = None) -> dict:
    try:
        parsed = parse_and_postprocess(raw)
        postprocess_error = ""
    except Exception as e:  # noqa: BLE001 — malformed model output must escalate, not crash
        parsed = None
        postprocess_error = f"postprocess {type(e).__name__}: {e}"
    gate = evaluate_gate(parsed, raw, finish_reason=finish_reason)
    truth = parse_filename_truth(doc_id + ".pdf")
    reasons = list(gate.reasons)
    if postprocess_error:
        reasons.append(postprocess_error)
    rec = {
        "doc_id": doc_id,
        "parsed": parsed,
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "gate_passed": gate.passed,
        "gate_reasons": reasons,
        "truth": score_against_truth(parsed or {}, truth),
    }
    if reference is not None:
        rec["agreement"] = score_against_reference(parsed or {}, reference)
    return rec


def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))


def run_mlx(md_dir: Path, model: str, base_url: str, label: str,
            chat_template_kwargs: dict | None = None, extra_system: str | None = None) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / f"bid-{label}-{ts}"
    out_dir.mkdir()
    records = []
    for doc_id in list_doc_ids(md_dir):
        text = (md_dir / f"{doc_id}.md").read_text(errors="ignore")
        res = extract_bid_mlx(text, model=model, base_url=base_url,
                              chat_template_kwargs=chat_template_kwargs, extra_system=extra_system)
        rec = build_doc_record(doc_id, raw=res["raw"],
                               finish_reason=res["finish_reason"], wall_s=res["wall_s"])
        rec["error"] = res["error"]
        records.append(rec)
        _save(out_dir / f"{doc_id}.json", rec)
        print(f"  {doc_id}: gate={rec['gate_passed']} "
              f"critical={rec['truth']['critical_pass']} {res['wall_s']}s {res['error']}")
    _save(out_dir / "_results.json", {"model": model, "label": label, "records": records})
    print(f"saved: {out_dir}")
    return out_dir


def emit_requests(md_dir: Path, out_dir: Path) -> None:
    (out_dir / "requests").mkdir(parents=True, exist_ok=True)
    (out_dir / "responses").mkdir(parents=True, exist_ok=True)
    ids = list_doc_ids(md_dir)
    for doc_id in ids:
        text = (md_dir / f"{doc_id}.md").read_text(errors="ignore")
        _save(out_dir / "requests" / f"{doc_id}.json",
              session_request_dict(doc_id, text))
    _save(out_dir / "MANIFEST.json", {"md_dir": str(md_dir), "doc_ids": ids})
    print(f"emitted {len(ids)} requests to {out_dir}/requests — agent fills responses/")


def ingest_session(session_dir: Path) -> Path:
    manifest = json.loads((session_dir / "MANIFEST.json").read_text())
    records = []
    for doc_id in manifest["doc_ids"]:
        resp_path = session_dir / "responses" / f"{doc_id}.json"
        raw = resp_path.read_text(errors="ignore") if resp_path.exists() else ""
        rec = build_doc_record(doc_id, raw=raw, finish_reason="stop", wall_s=0.0)
        records.append(rec)
    _save(session_dir / "_results.json", {"label": "session-oracle", "records": records})
    print(f"ingested {len(records)} session responses")
    return session_dir


_AGREE_F1 = (
    "line_items_f1",
    "inclusions_f1",
    "exclusions_f1",
    "vendor_name_sim",
    "scope_summary_sim",
)
_AGREE_BOOL = ("includes_materials_match", "includes_labor_match")


def score_agreement(run_dir: Path, ref_dir: Path) -> dict:
    """Rich-field agreement of a local run vs a reference run (the cloud oracle), over the
    fields with no filename truth: line_items/inclusions/exclusions/scope/vendor/booleans.
    These are exactly the fields that justify an LLM (vs the filename-derivable trade+amount).
    A post-hoc re-score over saved `parsed` outputs — no model calls."""
    run = {r["doc_id"]: r for r in json.loads((run_dir / "_results.json").read_text())["records"]}
    ref = {r["doc_id"]: r for r in json.loads((ref_dir / "_results.json").read_text())["records"]}
    ids = sorted(set(run) & set(ref))
    rows = [score_against_reference(run[d]["parsed"] or {}, ref[d]["parsed"] or {}) for d in ids]
    out = {f: round(sum(r[f] for r in rows) / len(rows), 3) for f in _AGREE_F1} if rows else {}
    for b in _AGREE_BOOL:
        out[b] = sum(1 for r in rows if r[b])
    out["n"] = len(ids)
    print(f"agreement {run_dir.name} vs {ref_dir.name} (n={len(ids)}): {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx"])
    ap.add_argument("--model")
    ap.add_argument("--base-url", default="http://127.0.0.1:7100/v1")
    ap.add_argument("--input", choices=["olmocr", "pdfplumber"], default="olmocr")
    ap.add_argument("--md-dir")
    ap.add_argument("--label")
    ap.add_argument("--emit-requests", action="store_true")
    ap.add_argument("--ingest-session")
    ap.add_argument("--out")
    ap.add_argument(
        "--agreement",
        nargs=2,
        metavar=("RUN_DIR", "REF_DIR"),
        help="rich-field agreement of a local run vs a reference (oracle) run",
    )
    ap.add_argument(
        "--no-think",
        action="store_true",
        help="pass chat_template_kwargs={enable_thinking: False} (Qwen3 dense models)",
    )
    ap.add_argument(
        "--vendor-fix",
        action="store_true",
        help="append VENDOR_ATTRIBUTION_RULE to the system prompt (proposed prompt fix)",
    )
    args = ap.parse_args()

    if args.emit_requests:
        emit_requests(Path(args.md_dir), Path(args.out))
        return 0
    if args.ingest_session:
        ingest_session(Path(args.ingest_session))
        return 0
    if args.agreement:
        score_agreement(Path(args.agreement[0]), Path(args.agreement[1]))
        return 0
    if args.backend == "mlx":
        label = args.label or f"{Path(args.model).name}-{args.input}"
        ctk = {"enable_thinking": False} if args.no_think else None
        extra = VENDOR_ATTRIBUTION_RULE if args.vendor_fix else None
        run_mlx(Path(args.md_dir), args.model, args.base_url, label,
                chat_template_kwargs=ctk, extra_system=extra)
        return 0
    ap.error("nothing to do — pass --backend, --emit-requests, or --ingest-session")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
