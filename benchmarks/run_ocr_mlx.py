"""OCR-suite runner for MLX vision-language models.

For each doc in ocr_eval_manifest.json: render its pages to PNGs (pypdfium2),
transcribe each page with the model via the existing MLX-VLM subprocess worker,
join the page markdown, and score the result against the LlamaParse silver label
with the fact-agreement metric. Applies an explicit, LOGGED per-doc page budget and
Tier-B doc cap — no silent truncation.

Run from the repo root when using default manifest/path args.

Usage:
    python benchmarks/run_ocr_mlx.py --tier ocr_hard --max-docs 20
    python benchmarks/run_ocr_mlx.py --model mlx-community/<ocr-model> --tier sample
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
# NOTE: _stratified is imported lazily inside main() — it pulls benchmarks.build_ocr_eval_set
# -> joist_llm.rag, which we must NOT drag into transcribe_doc's import path (the olmOCR
# sidecar imports transcribe_doc in a leaner env). See scripts/olmocr_sidecar.py.
from benchmarks.ocr_render import render_pdf_to_pngs  # noqa: E402
from benchmarks.ocr_scorer import fact_f1, markdown_similarity  # noqa: E402
from benchmarks.run_benchmarks import RESULTS_DIR, load_prompt  # noqa: E402
from benchmarks.run_vision_mlx import DEFAULT_MODEL, run_one  # noqa: E402

MANIFEST = Path(__file__).parent / "prompts" / "ocr_eval_manifest.json"
GOLD_DIR = Path(__file__).parent / "prompts" / "ocr_gold"

# Below this many non-whitespace chars a markdown sidecar is treated as an empty/failed
# parse. Shared by parse-time and compare-time so the two definitions can't drift.
EMPTY_MD_CHARS = 50


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def gold_path_for(doc_id: str, gold_dir: Path) -> Path:
    """Human-verified gold markdown for a doc id (slashes flattened to '__')."""
    return gold_dir / (doc_id.replace("/", "__") + ".md")


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""


def _truncate(text: str, fraction: float) -> str:
    """First `fraction` of the reference by characters. When a doc is longer than the
    per-doc page budget, the local parse only covers the first N of M pages; scoring it
    against the WHOLE silver/gold unfairly tanks recall. Truncating the reference to the
    transcribed page fraction approximates a first-N-pages comparison (assumes roughly
    uniform text density across pages — an approximation, not exact page alignment)."""
    if fraction >= 1.0 or not text:
        return text
    return text[: max(1, int(len(text) * fraction))]


def is_renderable(source: Path) -> bool:
    """The vision pipeline rasterizes PDFs only; .docx etc. already have a text layer
    and are not OCR targets, so they are skipped (logged) rather than rendered."""
    return source.suffix.lower() == ".pdf"


def score_doc(
    local_md: str,
    silver_path: Path,
    gold_path: Path | None = None,
    page_fraction: float = 1.0,
) -> dict:
    """Score local markdown against the silver label, and — when a hand-verified gold
    file exists — ALSO against gold for both local and silver. The gold comparison is
    the spec-required calibration: it shows whether silver-agreement tracks truth and
    whether the local model beats LlamaParse on the hard cases.

    `page_fraction` (transcribed pages / total pages) truncates the silver/gold
    reference to a comparable slice when the doc was page-capped, so long docs are not
    penalized for pages the model never saw."""
    silver_md = _truncate(_read(silver_path), page_fraction)
    out = fact_f1(local_md, silver_md)
    out["md_similarity"] = markdown_similarity(local_md, silver_md)
    out["page_fraction"] = round(page_fraction, 4)
    if gold_path is not None and gold_path.exists():
        gold_md = _truncate(_read(gold_path), page_fraction)
        local_vs_gold = fact_f1(local_md, gold_md)
        silver_vs_gold = fact_f1(silver_md, gold_md)
        out["has_gold"] = True
        out["local_vs_gold_f1"] = local_vs_gold["f1"]
        out["local_vs_gold_num_f1"] = local_vs_gold["num_f1"]
        out["silver_vs_gold_f1"] = silver_vs_gold["f1"]
        out["silver_vs_gold_num_f1"] = silver_vs_gold["num_f1"]
        # > 0 means the LOCAL parse is closer to truth than LlamaParse on this doc.
        out["local_minus_silver_vs_gold"] = round(local_vs_gold["f1"] - silver_vs_gold["f1"], 4)
    else:
        out["has_gold"] = False
    return out


def transcribe_doc(
    model: str,
    source: Path,
    prompt: str,
    *,
    dpi: int,
    max_side: int,
    max_pages: int,
    timeout_s: int,
) -> tuple[str, list[dict]]:
    """Render + transcribe a doc; return (joined_markdown, per_page_cells)."""
    with tempfile.TemporaryDirectory() as td:
        pages = render_pdf_to_pngs(
            source, Path(td), dpi=dpi, max_side=max_side, max_pages=max_pages
        )
        parts: list[str] = []
        cells: list[dict] = []
        for png in pages:
            r = run_one(model, png, prompt, max_tokens=4096, timeout_s=timeout_s)
            parts.append(r.get("answer", ""))
            cells.append(
                {
                    "page": png.name,
                    "error": r.get("error", ""),
                    "wall_s": r.get("wall_s"),
                    "stats": r.get("stats", {}),
                }
            )
        return "\n\n".join(parts), cells


def select_docs(docs: list[dict], tier: str, ids: str | None = None) -> list[dict]:
    """Pick which manifest docs to run. `ids` (comma-separated substrings of doc ids)
    overrides the tier filter — used for targeted calibration runs over an exact set
    of hand-verified gold docs, regardless of which tier they sit in."""
    if ids:
        wanted = [s for s in ids.split(",") if s]
        return [d for d in docs if any(w in d["id"] for w in wanted)]
    if tier == "gold_candidate":
        return [d for d in docs if d.get("gold_candidate")]
    if tier != "all":
        return [d for d in docs if d["tier"] == tier]
    return list(docs)


def select_pdfs(
    source_dir: Path | str,
    *,
    skip_tilde: bool = True,
    sample: int | None = None,
    seed: int = 0,
) -> list[Path]:
    """Pick PDFs under `source_dir` for a parse-only run over unlabeled vendor bids.

    rglob order is unspecified, so the list is always `sorted` — the same draw must
    reproduce across the two separate processes that OCR with model A and model B.
    `.pdf` is matched case-insensitively (FS-independent). `skip_tilde` drops working
    copies whose *basename* starts with `~`.

    When `sample` is an int below the available count, return a deterministic,
    trade-prefix-stratified draw: group by the first `_`-token of the stem, shuffle
    each group with one `random.Random(seed)`, then round-robin across groups in
    sorted-key order until `sample` files are taken. Same args → identical list.
    """
    pdfs = sorted(p for p in Path(source_dir).rglob("*") if p.suffix.lower() == ".pdf")
    if skip_tilde:
        pdfs = [p for p in pdfs if not p.name.startswith("~")]
    if sample is None or sample >= len(pdfs):
        return pdfs

    rng = random.Random(seed)
    groups: dict[str, list[Path]] = {}
    for p in pdfs:
        groups.setdefault(p.stem.split("_")[0], []).append(p)
    for items in groups.values():
        rng.shuffle(items)

    queues = [groups[k] for k in sorted(groups)]
    drawn: list[Path] = []
    while len(drawn) < sample and any(queues):
        for q in queues:
            if q:
                drawn.append(q.pop())
                if len(drawn) >= sample:
                    break
    return drawn


def _resolve_prompt(name_or_path: str | None) -> tuple[str, str]:
    """`--prompt` → (prompt_text, identifier). None falls back to the existing
    ocr_extract prompt; an existing path is read verbatim; anything else is a prompt
    name via load_prompt. The identifier is a stable string (prompt name or resolved
    path) recorded in the manifest so two model runs can be verified to share a prompt."""
    if name_or_path is None:
        return load_prompt("ocr_extract"), "ocr_extract"
    p = Path(name_or_path)
    if p.exists():
        return p.read_text(encoding="utf-8"), str(p.resolve())
    return load_prompt(name_or_path), name_or_path


def _flatten_id(source: Path, parse_dir: Path) -> str:
    """Doc-id for a sidecar .md: the path relative to parse_dir, '/'→'__', '.pdf'→'.md'."""
    rel = source.relative_to(parse_dir).as_posix()
    return rel[:-4].replace("/", "__") + ".md" if rel.lower().endswith(".pdf") else rel


def compare_parse_dirs(dir_a: Path | str, dir_b: Path | str) -> dict:
    """Compare two `ocr-md-<ts>/` dirs of unlabeled markdown by fact agreement.

    With no ground truth, model-vs-model `fact_f1` is the signal: low f1 or an empty
    sidecar flags a doc where the two models disagree (a likely hard/failed parse).
    Docs present in only one dir are surfaced too — a hard failure shows up as a
    missing OR empty file, so both are reported.

    `fact_f1("","") == 1.0`, so two SIMULTANEOUS empty-output failures look like perfect
    agreement. Since detecting empty failures is the whole point, the headline mean must
    not reward that: report `mean_f1_all` (every pair) AND `mean_f1_nonempty` (only pairs
    where neither side is empty) — the latter is the metric to trust. Same for num_f1.
    """
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    files_a = {p.name: p for p in dir_a.glob("*.md")}
    files_b = {p.name: p for p in dir_b.glob("*.md")}

    paired: list[dict] = []
    a_empty = b_empty = 0
    for name in sorted(files_a.keys() & files_b.keys()):
        md_a = files_a[name].read_text(encoding="utf-8", errors="ignore")
        md_b = files_b[name].read_text(encoding="utf-8", errors="ignore")
        sc = fact_f1(md_a, md_b)
        a_e = len(md_a.strip()) < EMPTY_MD_CHARS
        b_e = len(md_b.strip()) < EMPTY_MD_CHARS
        a_empty += a_e
        b_empty += b_e
        paired.append(
            {
                "doc_id": name,
                "f1": sc["f1"],
                "num_f1": sc["num_f1"],
                "a_chars": len(md_a.strip()),
                "b_chars": len(md_b.strip()),
                "a_empty": a_e,
                "b_empty": b_e,
            }
        )

    def _mean(rows: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0

    nonempty = [p for p in paired if not (p["a_empty"] or p["b_empty"])]
    return {
        "paired": paired,
        "only_in_a": sorted(files_a.keys() - files_b.keys()),
        "only_in_b": sorted(files_b.keys() - files_a.keys()),
        "mean_f1_all": _mean(paired, "f1"),
        "mean_f1_nonempty": _mean(nonempty, "f1"),
        "mean_num_f1_nonempty": _mean(nonempty, "num_f1"),
        "nonempty_pairs": len(nonempty),
        "a_empty": a_empty,
        "b_empty": b_empty,
    }


def run_parse_only(args: argparse.Namespace) -> int:
    """Parse-only branch: OCR a folder of unlabeled PDFs with one model, write markdown
    sidecars and a manifest recording the exact drawn set. No scoring (no silver/gold)."""
    parse_dir = Path(args.parse_dir)
    skip_tilde = not args.keep_tilde  # exclude ~-prefixed WIP copies by DEFAULT
    pdfs = select_pdfs(parse_dir, skip_tilde=skip_tilde, sample=args.sample, seed=args.seed)
    prompt, prompt_id = _resolve_prompt(args.prompt)

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    md_dir = RESULTS_DIR / f"ocr-md-{ts}"
    md_dir.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"ocr-parse-{ts}.json"

    docs: list[dict] = []
    log(
        f"PARSE-ONLY model={args.model} dir={parse_dir} pdfs={len(pdfs)} "
        f"skip_tilde={skip_tilde} sample={args.sample} seed={args.seed} prompt={prompt_id}"
    )

    def _save() -> None:
        out.write_text(
            json.dumps(
                {
                    "mode": "parse-only",
                    "model": args.model,
                    "parse_dir": str(parse_dir),
                    "skip_tilde": skip_tilde,
                    "sample": args.sample,
                    "seed": args.seed,
                    "max_pages": args.max_pages,
                    "dpi": args.dpi,
                    # Resolved prompt identity (name or path), not the raw flag, so two
                    # model runs can be verified to have used the same prompt.
                    "prompt": prompt_id,
                    "ts": ts,
                    # Exact drawn set: lets a second-model run verify identical draw.
                    "drawn": [str(p.relative_to(parse_dir).as_posix()) for p in pdfs],
                    "docs": docs,
                },
                indent=1,
            )
        )

    _save()
    empty_n = 0
    for i, src in enumerate(pdfs, 1):
        rel = src.relative_to(parse_dir).as_posix()
        print(f"  [{i}/{len(pdfs)}] {rel}...", end=" ", flush=True)
        if not is_renderable(src):
            print("SKIP non-pdf")
            docs.append({"source_rel": rel, "source": str(src), "error": "non-pdf skipped"})
            _save()
            continue
        try:
            md, cells = transcribe_doc(
                args.model,
                src,
                prompt,
                dpi=args.dpi,
                max_side=args.max_side,
                max_pages=args.max_pages,
                timeout_s=args.timeout,
            )
            md_name = _flatten_id(src, parse_dir)
            (md_dir / md_name).write_text(md)
            char_len = len(md.strip())
            is_empty = char_len < EMPTY_MD_CHARS
            empty_n += is_empty
            page_errors = sum(1 for c in cells if c["error"])
            docs.append(
                {
                    "source_rel": rel,
                    "source": str(src),
                    "md": md_name,
                    "char_len": char_len,
                    "pages_run": len(cells),
                    "page_errors": page_errors,
                    "empty": is_empty,
                }
            )
            print(
                f"chars={char_len} pages={len(cells)} page_err={page_errors}"
                f"{' EMPTY' if is_empty else ''}"
            )
        except Exception as e:  # one bad doc must not lose the whole run
            print(f"ERROR {type(e).__name__}")
            docs.append(
                {"source_rel": rel, "source": str(src), "error": f"{type(e).__name__}: {e}"}
            )
        _save()

    print("\n" + "=" * 70)
    print(f"PARSE-ONLY — {args.model}  dir={parse_dir}")
    print(f"  docs parsed: {len(docs)}   empty: {empty_n}")
    print("=" * 70)
    print(f"saved: {out}  (markdown: {md_dir})")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    """`--compare A B`: model-vs-model agreement table over two ocr-md dirs."""
    dir_a, dir_b = Path(args.compare[0]), Path(args.compare[1])
    rep = compare_parse_dirs(dir_a, dir_b)
    print(f"COMPARE {dir_a}  vs  {dir_b}")
    print(f"{'doc_id':<48} {'f1':>6} {'num_f1':>7} {'a_ch':>6} {'b_ch':>6}")
    for p in rep["paired"]:
        flag = " EMPTY" if (p["a_empty"] or p["b_empty"]) else ""
        print(
            f"{p['doc_id']:<48} {p['f1']:>6} {p['num_f1']:>7} "
            f"{p['a_chars']:>6} {p['b_chars']:>6}{flag}"
        )
    print(
        f"\nmean_f1_nonempty={rep['mean_f1_nonempty']}  "
        f"mean_num_f1_nonempty={rep['mean_num_f1_nonempty']}  "
        f"mean_f1_all={rep['mean_f1_all']}  "
        f"paired={len(rep['paired'])} (nonempty={rep['nonempty_pairs']})  "
        f"a_empty={rep['a_empty']}  b_empty={rep['b_empty']}"
    )
    if rep["only_in_a"]:
        print(f"only_in_a ({len(rep['only_in_a'])}): {rep['only_in_a']}")
    if rep["only_in_b"]:
        print(f"only_in_b ({len(rep['only_in_b'])}): {rep['only_in_b']}")

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = dir_a.parent / f"ocr-compare-{ts}.json"
    out.write_text(json.dumps({"dir_a": str(dir_a), "dir_b": str(dir_b), **rep}, indent=1))
    print(f"saved: {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--tier", default="ocr_hard", choices=["ocr_hard", "sample", "gold_candidate", "all"]
    )
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--max-docs", type=int, default=None, help="Tier-B/run doc cap")
    ap.add_argument("--max-pages", type=int, default=8, help="Per-doc page budget")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument(
        "--gold-dir",
        default=str(GOLD_DIR),
        help="dir of hand-verified gold .md for the calibration tier",
    )
    ap.add_argument(
        "--ids",
        default=None,
        help="comma-separated doc-id substrings; run exactly these docs (overrides --tier)",
    )
    # Parse-only mode (additive; does not touch the scoring path above).
    ap.add_argument("--parse-dir", default=None, help="OCR an unlabeled PDF folder (no scoring)")
    ap.add_argument(
        "--keep-tilde",
        action="store_true",
        help="include ~-prefixed WIP/superseded copies (excluded by default)",
    )
    ap.add_argument("--sample", type=int, default=None, help="stratified random draw of N pdfs")
    ap.add_argument("--seed", type=int, default=0, help="draw seed (reproducible)")
    ap.add_argument(
        "--prompt", default=None, help="prompt name or path; default ocr_extract prompt"
    )
    ap.add_argument(
        "--compare",
        nargs=2,
        default=None,
        metavar=("DIR_A", "DIR_B"),
        help="model-vs-model agreement over two ocr-md dirs",
    )
    args = ap.parse_args()

    if args.compare:
        return run_compare(args)
    if args.parse_dir:
        return run_parse_only(args)

    manifest = json.loads(Path(args.manifest).read_text())
    docs = select_docs(manifest["docs"], args.tier, args.ids)

    # Build the output path up front so partial results survive a mid-run crash.
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"ocr-suite-mlx-{ts}.json"
    # Persist each doc's transcription so the metric can be re-scored later WITHOUT
    # re-running the model (e.g. if the scoring rule changes).
    md_dir = RESULTS_DIR / f"ocr-md-{ts}"
    md_dir.mkdir(exist_ok=True)

    total = len(docs)
    if args.max_docs is not None and len(docs) > args.max_docs:
        from benchmarks.build_ocr_eval_set import _stratified  # lazy: pulls joist_llm.rag

        capped = _stratified(docs, args.max_docs)  # folder-balanced, deterministic
        by_folder: dict[str, int] = {}
        for d in capped:
            by_folder[d["folder"]] = by_folder.get(d["folder"], 0) + 1
        log(
            f"CAP: tier={args.tier} has {total} docs; running {len(capped)} via "
            f"folder-balanced stratified draw {by_folder} "
            f"(skipping {total - len(capped)}). Not silent — see results JSON."
        )
        docs = capped

    prompt = load_prompt("ocr_extract")
    results: list[dict] = []
    log(
        f"Model: {args.model}  tier={args.tier}  docs={len(docs)}/{total}  "
        f"max_pages={args.max_pages}  dpi={args.dpi}"
    )

    def _save() -> None:
        ok_rows = [r for r in results if "f1" in r]
        m_f1 = round(sum(r["f1"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0
        m_num = round(sum(r["num_f1"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0
        gold = [r for r in ok_rows if r.get("has_gold")]
        perr = sum(1 for r in ok_rows if r.get("page_errors", 0) > 0)
        out.write_text(
            json.dumps(
                {
                    "runtime": "mlx-vlm",
                    "model": args.model,
                    "tier": args.tier,
                    "tier_total": total,
                    "docs_run": len(docs),
                    "dpi": args.dpi,
                    "max_pages": args.max_pages,
                    "mean_f1": m_f1,
                    "mean_num_f1": m_num,
                    "gold_docs": len(gold),
                    "page_error_docs": perr,
                    "results": results,
                },
                indent=1,
            )
        )

    for i, d in enumerate(docs, 1):
        source = Path(d["source"])
        print(f"  [{i}/{len(docs)}] {source.name} ({d['pages']}p)...", end=" ", flush=True)
        if not source.exists():
            print("MISSING source")
            results.append({**d, "error": "missing source"})
            _save()
            continue
        if not is_renderable(source):
            print("SKIP non-pdf")
            results.append({**d, "error": "non-pdf skipped"})
            _save()
            continue
        try:
            local_md, cells = transcribe_doc(
                args.model,
                source,
                prompt,
                dpi=args.dpi,
                max_side=args.max_side,
                max_pages=args.max_pages,
                timeout_s=args.timeout,
            )
            gp = gold_path_for(d["id"], Path(args.gold_dir))
            pages_run = len(cells)
            total_pages = d.get("pages") or pages_run or 1
            page_fraction = min(1.0, pages_run / total_pages) if total_pages else 1.0
            sc = score_doc(local_md, Path(d["silver"]), gp, page_fraction)
            (md_dir / (d["id"].replace("/", "__") + ".md")).write_text(local_md)
            page_errors = sum(1 for c in cells if c["error"])
            row = {
                **d,
                **sc,
                "pages_run": pages_run,
                "page_errors": page_errors,
                "cells": cells,
            }
            results.append(row)
            cap = "" if sc["page_fraction"] >= 1.0 else f" frac={sc['page_fraction']}"
            gold_note = f" gold_delta={sc['local_minus_silver_vs_gold']}" if sc["has_gold"] else ""
            print(
                f"f1={sc['f1']} num_f1={sc['num_f1']} sim={sc['md_similarity']} "
                f"page_err={page_errors}{cap}{gold_note}"
            )
        except Exception as e:  # one bad doc must not lose the whole run
            print(f"ERROR {type(e).__name__}")
            results.append({**d, "error": f"{type(e).__name__}: {e}"})
        _save()

    ok = [r for r in results if "f1" in r]
    mean_f1 = round(sum(r["f1"] for r in ok) / len(ok), 4) if ok else 0.0
    mean_num_f1 = round(sum(r["num_f1"] for r in ok) / len(ok), 4) if ok else 0.0
    gold_rows = [r for r in ok if r.get("has_gold")]
    page_error_docs = sum(1 for r in ok if r.get("page_errors", 0) > 0)
    skipped = sum(1 for r in results if r.get("error"))
    print("\n" + "=" * 70)
    print(f"OCR-SUITE (MLX) — {args.model}  tier={args.tier}")
    print(
        f"  docs scored: {len(ok)}/{len(docs)} (of {total} in tier)   errored/skipped: {skipped}"
    )
    print(
        f"  mean F1: {mean_f1}   mean num_F1: {mean_num_f1}   "
        f"docs with page errors: {page_error_docs}/{len(ok)}"
    )
    if gold_rows:
        local_wins = sum(1 for r in gold_rows if r["local_minus_silver_vs_gold"] > 0)
        mean_lvg = round(sum(r["local_vs_gold_f1"] for r in gold_rows) / len(gold_rows), 4)
        mean_svg = round(sum(r["silver_vs_gold_f1"] for r in gold_rows) / len(gold_rows), 4)
        print(
            f"  GOLD calibration ({len(gold_rows)} docs): "
            f"local-vs-gold {mean_lvg} | silver(LlamaParse)-vs-gold {mean_svg} | "
            f"local beats LlamaParse on {local_wins}/{len(gold_rows)}"
        )
    print("=" * 70)
    _save()
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
