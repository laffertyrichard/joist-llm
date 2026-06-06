# Local Bid-Extraction Cascade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and measure a local-first bid-extraction cascade in `joist-llm` that replaces the construction-suite's cloud Haiku step, reporting the cloud-call rate (the cost win) and end-to-end accuracy over the 15-doc Dickmann sub_bids sample.

**Architecture:** Five focused modules in `benchmarks/` plus a CLI orchestrator, mirroring `run_ocr_mlx.py` conventions (sequential runs, crash-safe incremental save, timestamped sidecar dirs). Local candidates are served by an OpenAI-compatible MLX server; the cloud reference + last-resort tier is served free by the in-session Claude oracle via a two-phase file handoff. Scoring is field-typed against filename truth + the cloud reference; an integrity-aware gate drives escalation.

**Tech Stack:** Python 3, pytest, pdfplumber, httpx, the existing `benchmarks/ocr_scorer.py` fact-bag helpers, MLX (`mlx_lm.server`), the `anthropic` SDK (retained but unused this cycle).

**Spec:** `docs/superpowers/specs/2026-06-05-local-bid-extraction-cascade-design.md`

**Branch:** `feat/local-bid-extraction-cascade` (already created).

---

## File Structure

| File | Responsibility |
|---|---|
| `benchmarks/bid_extract_truth.py` | Parse filename-encoded ground truth (`trade`, `total_amount`, `bid_date`) from sub_bid filenames. Pure. |
| `benchmarks/bid_extract_gate.py` | The escalation gate: completeness + integrity/corruption checks on a parsed extraction. Pure. |
| `benchmarks/bid_extract_prompt.py` | The suite's extraction contract, copied verbatim (provenance-tagged) + `build_messages` / `parse_and_postprocess`. |
| `benchmarks/bid_extract_text.py` | Tier-0 traditional text: pdfplumber extraction + the `<50`-char low-text signal that triggers the OCR backup. |
| `benchmarks/bid_extract_backends.py` | `extract_bid(...)` for `backend="mlx"` (OpenAI-compatible POST) + the session request/response file format. |
| `benchmarks/bid_extract_scorer.py` | Field-typed scoring of a candidate extraction vs cloud reference + filename truth. |
| `benchmarks/bid_extract_funnel.py` | Walk the cascade ladder per doc → tier resolution, cloud-call rate, accuracy summary. |
| `benchmarks/run_bid_extract.py` | CLI orchestrator: run a backend/model/input over the docs; `--emit-requests`/`--ingest-session`; funnel + findings. |
| `tests/test_bid_extract_truth.py` … `tests/test_bid_extract_funnel.py` | Unit tests per module. |

Shared types (defined in Task 2, referenced everywhere): `GateResult` is a dataclass `{passed: bool, reasons: list[str]}`.

Doc-id convention (matches `run_ocr_mlx.py`): a doc's id is its olmOCR sidecar filename stem, e.g. `cabinets_public_house_2629_120,791.86_10.16.25`. The olmOCR markdown lives in `benchmarks/results/ocr-md-20260605-151127/<docid>.md`.

---

## Task 1: Filename-truth parser

**Files:**
- Create: `benchmarks/bid_extract_truth.py`
- Test: `tests/test_bid_extract_truth.py`

Sub_bid filenames encode trade (first `_`-token of the stem), a dollar amount, and a date.
Examples: `cabinets_public_house_2629_120,791.86_10.16.25.pdf`,
`doors_gfb_20260331_2,972.01_03.31.26.pdf`, `flooring_pucketts_es517289_59.579.42_10.24.25.pdf`
(note: `59.579.42` is a malformed `$59,579.42`), `demojunk_away_2042_650.00_03.05.26.pdf`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_truth.py
from __future__ import annotations

from benchmarks.bid_extract_truth import parse_filename_truth


def test_trade_prefix_and_amount_and_date():
    t = parse_filename_truth("cabinets_public_house_2629_120,791.86_10.16.25.pdf")
    assert t["trade"] == "cabinets"
    assert t["total_amount"] == 120791.86
    assert t["bid_date"] == "2025-10-16"


def test_doors_with_iso_token_in_name():
    t = parse_filename_truth("doors_gfb_20260331_2,972.01_03.31.26.pdf")
    assert t["trade"] == "doors"
    assert t["total_amount"] == 2972.01
    assert t["bid_date"] == "2026-03-31"


def test_malformed_amount_dotted_thousands():
    # 59.579.42 -> $59,579.42 (two dots: first is a thousands sep)
    t = parse_filename_truth("flooring_pucketts_es517289_59.579.42_10.24.25.pdf")
    assert t["total_amount"] == 59579.42


def test_missing_amount_or_date_is_none():
    t = parse_filename_truth("appliances_az_appl_131669_full_specs_03.06.26.pdf")
    assert t["trade"] == "appliances"
    assert t["total_amount"] is None  # 131669 is an id, not a $ amount with cents
    assert t["bid_date"] == "2026-03-06"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_truth.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_truth`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_truth.py
"""Filename-encoded ground truth for sub_bid docs.

Sub_bid filenames carry trade (first '_'-token of the stem), a dollar amount
(a number WITH cents, e.g. 120,791.86 — or the malformed 59.579.42), and a
date (mm.dd.yy / mm.dd.yyyy). These are the objective fields we score the
extractors' output against — independent of any model.
"""

from __future__ import annotations

import re
from pathlib import Path

# Amount = digits with optional thousands separators then REQUIRED cents.
# Accepts 120,791.86 and the malformed 59.579.42 (dots as thousands sep).
_AMOUNT = re.compile(r"(?<![\d.])(\d{1,3}(?:[.,]\d{3})*[.,]\d{2})(?![\d])")
_DATE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{2,4})(?!\d)")


def _to_amount(tok: str) -> float:
    """120,791.86 / 59.579.42 -> float. Last separator is the decimal point;
    all earlier separators are thousands and dropped."""
    # Split on the LAST separator (',' or '.') as the decimal.
    m = re.search(r"[.,](\d{2})$", tok)
    cents = m.group(1)
    whole = re.sub(r"[.,]", "", tok[: m.start()])
    return float(f"{whole}.{cents}")


def parse_filename_truth(filename: str) -> dict:
    """Return {'trade', 'total_amount', 'bid_date'} from a sub_bid filename.
    Missing pieces are None. trade is the first '_'-token of the stem."""
    stem = Path(filename).name.rsplit(".", 1)[0]  # strip extension only
    trade = stem.split("_", 1)[0].lower() or None

    amount = None
    am = _AMOUNT.search(stem)
    if am:
        amount = _to_amount(am.group(1))

    bid_date = None
    dm = _DATE.search(stem)
    if dm:
        mm, dd, yy = dm.groups()
        year = int(yy) if len(yy) == 4 else 2000 + int(yy)
        bid_date = f"{year:04d}-{int(mm):02d}-{int(dd):02d}"

    return {"trade": trade, "total_amount": amount, "bid_date": bid_date}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_truth.py -q`
Expected: PASS (4 passed)

Note: `Path(filename).name.rsplit(".", 1)[0]` strips only the extension. For
`appliances_az_appl_131669_full_specs_03.06.26.pdf` the stem keeps `131669` (a 6-digit
id, no cents → not matched by `_AMOUNT`) and the date `03.06.26` matches `_DATE`. Verify
the `total_amount is None` case passes; if `131669` is wrongly matched, the `(?![\d])`
lookahead and required `\d{2}$` cents guard already exclude it.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_truth.py tests/test_bid_extract_truth.py
git commit -m "feat(bid-extract): filename-truth parser for trade/amount/date"
```

---

## Task 2: The escalation gate

**Files:**
- Create: `benchmarks/bid_extract_gate.py`
- Test: `tests/test_bid_extract_gate.py`

The gate decides pass-vs-escalate. `parsed` is the post-processed dict (or `None` if JSON
failed to parse). `finish_reason` comes from the backend (`"length"` = truncated).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_gate.py
from __future__ import annotations

from benchmarks.bid_extract_gate import evaluate_gate


def _ok():
    return {
        "trade": "cabinets",
        "total_amount": 120791.86,
        "line_items": [{"description": "boxes", "total": 120791.86, "trade": "cabinets"}],
        "trade_allocations": [{"trade": "cabinets", "amount": 120791.86}],
    }


def test_clean_output_passes():
    r = evaluate_gate(_ok(), raw='{"trade": "..."}', finish_reason="stop")
    assert r.passed is True
    assert r.reasons == []


def test_unparseable_json_fails():
    r = evaluate_gate(None, raw="{trade: cabinets, ", finish_reason="stop")
    assert r.passed is False
    assert "parse" in " ".join(r.reasons)


def test_missing_required_fields_fails():
    r = evaluate_gate({"trade": "cabinets"}, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("total_amount" in x for x in r.reasons)


def test_truncation_fails():
    r = evaluate_gate(_ok(), raw="{...", finish_reason="length")
    assert r.passed is False
    assert any("truncat" in x for x in r.reasons)


def test_runaway_repetition_fails():
    bad = _ok()
    bad["line_items"] = [{"description": "", "total": None}] * 300  # padded empties
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("repetition" in x or "empty" in x for x in r.reasons)


def test_non_reconciling_totals_fails():
    bad = _ok()
    bad["line_items"] = [{"description": "x", "total": 5.0, "trade": "cabinets"}]
    bad["trade_allocations"] = [{"trade": "cabinets", "amount": 5.0}]
    # total_amount 120791.86 but allocations sum to 5.0 -> mismatch
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("reconcil" in x for x in r.reasons)


def test_negative_amount_fails():
    bad = _ok()
    bad["total_amount"] = -10.0
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_gate.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_gate`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_gate.py
"""Escalation gate: completeness + integrity checks on a parsed bid extraction.

A tier 'passes' only if its output clears every check; otherwise the cascade
escalates (ultimately to the cloud last-resort tier). The integrity checks are
the LLM-generation analog of the dots.ocr loop/truncation corruption surfaced
in docs/ocr-dickmann-subbids-comparison-2026-06-05.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RECONCILE_TOL = 1.0           # dollars
MAX_EMPTY_LINE_ITEMS = 20     # more empty/dup rows than this == runaway repetition
ABSURD_AMOUNT = 1e9


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def _is_empty_item(it: dict) -> bool:
    desc = (it.get("description") or "").strip()
    total = it.get("total") or it.get("amount")
    return not desc and not total


def evaluate_gate(parsed: dict | None, raw: str, *, finish_reason: str | None) -> GateResult:
    reasons: list[str] = []

    if finish_reason == "length":
        reasons.append("truncated: generation hit max_tokens")

    if parsed is None:
        reasons.append("parse: output is not valid JSON")
        return GateResult(False, reasons)  # nothing more to check

    # Completeness (suite's existing required fields)
    if not parsed.get("trade"):
        reasons.append("missing required field: trade")
    amt = parsed.get("total_amount")
    if amt is None:
        reasons.append("missing required field: total_amount")

    # Integrity: amounts sane
    if isinstance(amt, (int, float)) and (amt < 0 or amt > ABSURD_AMOUNT):
        reasons.append(f"absurd total_amount: {amt}")

    # Integrity: runaway repetition (padded empty/dup line items)
    items = parsed.get("line_items") or []
    empties = sum(1 for it in items if isinstance(it, dict) and _is_empty_item(it))
    if empties > MAX_EMPTY_LINE_ITEMS:
        reasons.append(f"repetition: {empties} empty line_items")

    # Integrity: numbers reconcile (allocations sum ~ total_amount)
    allocs = parsed.get("trade_allocations") or []
    if isinstance(amt, (int, float)) and amt > 0 and allocs:
        alloc_sum = sum(
            a.get("amount", 0) or 0 for a in allocs if isinstance(a, dict)
        )
        if abs(alloc_sum - amt) > RECONCILE_TOL:
            reasons.append(
                f"reconcile: trade_allocations sum {alloc_sum:.2f} != total {amt:.2f}"
            )

    return GateResult(not reasons, reasons)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_gate.py -q`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_gate.py tests/test_bid_extract_gate.py
git commit -m "feat(bid-extract): integrity-aware escalation gate"
```

---

## Task 3: Copy the extraction contract + message builder

**Files:**
- Create: `benchmarks/bid_extract_prompt.py`
- Test: `tests/test_bid_extract_prompt.py`

Copy the suite's prompt + post-processing **verbatim** so the local models are tested on
the exact contract the cloud path uses. A sync-check test guards against drift.

Source files (suite commit `7b112bef`):
- `shared-libraries/utilities/llm_extraction_prompts.py` → `BID_EXTRACTION_SYSTEM_PROMPT`, `BID_EXTRACTION_EXAMPLES`, `build_extraction_prompt` (or `BID_EXTRACTION_USER_PROMPT`)
- `shared-libraries/utilities/llm_extraction.py` → `_truncate_terms_and_conditions`, `_ensure_trade_allocations`
- `shared-libraries/utilities/claude_client.py` → `_try_parse_json`

- [ ] **Step 1: Copy the contract into `benchmarks/bid_extract_prompt.py`**

Read each suite source file and copy the named symbols verbatim into
`benchmarks/bid_extract_prompt.py` under this provenance header. Rename the two private
helpers to public (`truncate_terms_and_conditions`, `ensure_trade_allocations`,
`try_parse_json`) but keep their bodies byte-identical. Add `build_messages`.

```python
# benchmarks/bid_extract_prompt.py
"""Bid-extraction contract — COPIED VERBATIM from the construction suite so local
models are tested on the exact prompt the cloud Haiku path uses.

PROVENANCE (do not edit the copied bodies; re-sync if the suite changes):
  suite repo:   mccully-construction-suite-test @ 7b112bef
  - BID_EXTRACTION_SYSTEM_PROMPT, BID_EXTRACTION_EXAMPLES, build_extraction_prompt
      <- shared-libraries/utilities/llm_extraction_prompts.py
  - truncate_terms_and_conditions  <- llm_extraction.py:_truncate_terms_and_conditions
  - ensure_trade_allocations       <- llm_extraction.py:_ensure_trade_allocations
  - try_parse_json                 <- claude_client.py:_try_parse_json
tests/test_bid_extract_prompt.py asserts these still match the suite source.
"""
from __future__ import annotations

# <<< paste BID_EXTRACTION_SYSTEM_PROMPT (the pre-formatted DEFAULT_BID_VOCABULARY
#     variant), BID_EXTRACTION_EXAMPLES, build_extraction_prompt here, verbatim >>>
# <<< paste truncate_terms_and_conditions, ensure_trade_allocations, try_parse_json
#     here, bodies byte-identical to the suite (just de-underscored names) >>>


def build_messages(document_text: str, vendor_hint: str | None = None,
                   project_hint: str | None = None) -> tuple[str, list[dict]]:
    """Return (system_prompt, messages) — the few-shot user/assistant pairs from
    BID_EXTRACTION_EXAMPLES followed by the actual extraction request. Mirrors
    BidExtractionService.extract_from_text message assembly exactly."""
    import json

    cleaned = truncate_terms_and_conditions(document_text)
    user_prompt = build_extraction_prompt(cleaned, vendor_hint, project_hint)
    messages: list[dict] = []
    for ex in BID_EXTRACTION_EXAMPLES:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"])})
    messages.append({"role": "user", "content": user_prompt})
    return BID_EXTRACTION_SYSTEM_PROMPT, messages


def parse_and_postprocess(raw: str) -> dict | None:
    """try_parse_json -> ensure_trade_allocations. Returns None if unparseable."""
    parsed = try_parse_json(raw, "bid_extraction")
    if parsed is None:
        return None
    return ensure_trade_allocations(parsed)
```

Note: `build_extraction_prompt` in the suite is the function that fills
`BID_EXTRACTION_USER_PROMPT`'s `{context_hint}` and `{document_text}` slots. If the suite
exposes only `BID_EXTRACTION_USER_PROMPT` (not a `build_extraction_prompt` function), copy
the string and write a one-line `build_extraction_prompt(text, vendor_hint, project_hint)`
that formats it (context_hint = a line naming the hints, or empty). Read the suite file to
confirm which exists before copying.

- [ ] **Step 2: Write the sync-check + behavior test**

```python
# tests/test_bid_extract_prompt.py
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.bid_extract_prompt import (
    BID_EXTRACTION_SYSTEM_PROMPT,
    build_messages,
    parse_and_postprocess,
)

SUITE = Path("/Users/mccully/projects/mccully-construction-suite-test")


def test_build_messages_has_fewshot_and_final_user():
    system, messages = build_messages("Total $1,000.00 cabinets", vendor_hint="ACME")
    assert "construction bid extraction" in system.lower()
    assert messages[-1]["role"] == "user"
    assert "Total $1,000.00" in messages[-1]["content"]
    # few-shot pairs precede the final request
    assert any(m["role"] == "assistant" for m in messages[:-1])


def test_parse_and_postprocess_fills_trade_allocations():
    raw = '{"trade": "cabinets", "total_amount": 1000.0, "line_items": []}'
    out = parse_and_postprocess(raw)
    assert out["trade_allocations"]  # ensure_trade_allocations populated it


def test_parse_and_postprocess_handles_garbage():
    assert parse_and_postprocess("not json at all") is None


@pytest.mark.skipif(not SUITE.exists(), reason="suite repo not present")
def test_system_prompt_matches_suite_source():
    """Guard against silent drift from the copied contract."""
    src = (SUITE / "shared-libraries/utilities/llm_extraction_prompts.py").read_text()
    # The system prompt's load-bearing schema line must be present verbatim in both.
    anchor = '"trade_allocations":'
    assert anchor in BID_EXTRACTION_SYSTEM_PROMPT
    assert anchor in src
    # Standard trade vocab must match (catches a vocabulary edit upstream).
    assert "windows_doors" in BID_EXTRACTION_SYSTEM_PROMPT
    assert "windows_doors" in src
```

- [ ] **Step 3: Run tests to verify pass**

Run: `python3 -m pytest tests/test_bid_extract_prompt.py -q`
Expected: PASS (4 passed). If the skip fires, the suite path is wrong — fix `SUITE`.

- [ ] **Step 4: Commit**

```bash
git add benchmarks/bid_extract_prompt.py tests/test_bid_extract_prompt.py
git commit -m "feat(bid-extract): copy suite extraction contract + message builder"
```

---

## Task 4: Tier-0 traditional text (pdfplumber + low-text signal)

**Files:**
- Create: `benchmarks/bid_extract_text.py`
- Test: `tests/test_bid_extract_text.py`

Produces the Tier-0 input and the per-doc signal that triggers the OCR backup.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_text.py
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
import pytest

from benchmarks.bid_extract_text import extract_pdfplumber_text


def _blank_pdf(path: Path) -> None:
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(path))
    doc.close()


def test_blank_pdf_flags_low_text(tmp_path):
    src = tmp_path / "scan.pdf"
    _blank_pdf(src)
    out = extract_pdfplumber_text(src)
    assert out["text"] == "" or len(out["text"].strip()) < 50
    assert out["low_text_pages"] == out["page_count"]  # every page is thin
    assert out["needs_ocr_backup"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_text.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_text`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_text.py
"""Tier-0 'traditional' text: pdfplumber extraction + the <50-char low-text
signal that triggers the olmOCR backup. Mirrors the suite TextExtractor's
pdfplumber path and its per-page <50-char OCR-fallback trigger (without the
tesseract fallback — olmOCR is the backup in our cascade)."""

from __future__ import annotations

from pathlib import Path

LOW_TEXT_CHARS = 50


def extract_pdfplumber_text(source: Path) -> dict:
    """Return {'text', 'page_count', 'low_text_pages', 'needs_ocr_backup'}.
    A page with <50 chars is 'thin'; any thin page sets needs_ocr_backup."""
    import pdfplumber

    pages_text: list[str] = []
    low = 0
    with pdfplumber.open(str(source)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            t = page.extract_text() or ""
            if len(t.strip()) < LOW_TEXT_CHARS:
                low += 1
            if t.strip():
                pages_text.append(t)
    return {
        "text": "\n\n".join(pages_text),
        "page_count": page_count,
        "low_text_pages": low,
        "needs_ocr_backup": low > 0,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_text.py -q`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_text.py tests/test_bid_extract_text.py
git commit -m "feat(bid-extract): pdfplumber Tier-0 text + OCR-backup signal"
```

---

## Task 5: MLX backend + session request format

**Files:**
- Create: `benchmarks/bid_extract_backends.py`
- Test: `tests/test_bid_extract_backends.py`

`extract_bid` runs the `mlx` backend (OpenAI-compatible POST). The `session` cloud tier is
a file format (written by the runner, filled by the agent), so this module only defines its
serialization helpers — no network for the session path.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_backends.py
from __future__ import annotations

import json

from benchmarks.bid_extract_backends import (
    build_openai_payload,
    parse_openai_response,
    session_request_dict,
)


def test_build_openai_payload_shapes_messages():
    payload = build_openai_payload(
        "Total $5.00 cabinets", model="Qwen3-32B", vendor_hint="ACME", max_tokens=4096
    )
    assert payload["model"] == "Qwen3-32B"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 4096
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][-1]["role"] == "user"
    assert "Total $5.00" in payload["messages"][-1]["content"]


def test_parse_openai_response_extracts_text_and_finish():
    resp = {
        "choices": [
            {"message": {"content": '{"trade": "cabinets"}'}, "finish_reason": "stop"}
        ]
    }
    text, finish = parse_openai_response(resp)
    assert text == '{"trade": "cabinets"}'
    assert finish == "stop"


def test_session_request_roundtrip():
    req = session_request_dict("doc1", "Total $5.00", vendor_hint="ACME")
    assert req["doc_id"] == "doc1"
    assert req["system"]
    assert req["messages"][-1]["content"].startswith("Extract") or "Total $5.00" in req[
        "messages"
    ][-1]["content"]
    # must be JSON-serializable
    json.dumps(req)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_backends.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_backends`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_backends.py
"""Extraction backends. `mlx` = OpenAI-compatible local server (the candidates).
`session` = the in-session Claude oracle, served via a two-phase file handoff:
the runner writes session_request_dict(...) per doc; the agent writes the JSON
answer; the runner ingests it. This module owns payload shaping + response parse.
"""

from __future__ import annotations

import time

import httpx

from benchmarks.bid_extract_prompt import build_messages

DEFAULT_BASE_URL = "http://127.0.0.1:7100/v1"
TEMPERATURE = 0.0


def build_openai_payload(document_text, model, *, vendor_hint=None, project_hint=None,
                        max_tokens=4096) -> dict:
    system, messages = build_messages(document_text, vendor_hint, project_hint)
    return {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, *messages],
    }


def parse_openai_response(resp: dict) -> tuple[str, str | None]:
    choice = resp["choices"][0]
    return choice["message"]["content"] or "", choice.get("finish_reason")


def session_request_dict(doc_id, document_text, *, vendor_hint=None, project_hint=None) -> dict:
    """The handoff bundle the agent fills. Keeps system+messages so the agent
    applies the exact same prompt as the mlx backend."""
    system, messages = build_messages(document_text, vendor_hint, project_hint)
    return {"doc_id": doc_id, "system": system, "messages": messages}


def extract_bid_mlx(document_text, *, model, base_url=DEFAULT_BASE_URL, vendor_hint=None,
                   project_hint=None, max_tokens=4096, timeout_s=300) -> dict:
    """Call the local OpenAI-compatible MLX server. Returns
    {raw, finish_reason, wall_s, error}."""
    payload = build_openai_payload(
        document_text, model, vendor_hint=vendor_hint, project_hint=project_hint,
        max_tokens=max_tokens,
    )
    start = time.perf_counter()
    try:
        r = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=timeout_s)
        r.raise_for_status()
        raw, finish = parse_openai_response(r.json())
        return {"raw": raw, "finish_reason": finish,
                "wall_s": round(time.perf_counter() - start, 1), "error": ""}
    except Exception as e:  # noqa: BLE001 — one bad doc must not kill the run
        return {"raw": "", "finish_reason": None,
                "wall_s": round(time.perf_counter() - start, 1),
                "error": f"{type(e).__name__}: {e}"}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_backends.py -q`
Expected: PASS (3 passed). `extract_bid_mlx` is covered by the slow smoke in Task 9.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_backends.py tests/test_bid_extract_backends.py
git commit -m "feat(bid-extract): mlx backend + session handoff serialization"
```

---

## Task 6: Field-typed scorer

**Files:**
- Create: `benchmarks/bid_extract_scorer.py`
- Test: `tests/test_bid_extract_scorer.py`

Scores a candidate extraction against (a) filename truth (objective) and (b) the cloud
reference (agreement). Reuses `benchmarks/ocr_scorer.py`'s fact-bag idea for list fields.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_scorer.py
from __future__ import annotations

from benchmarks.bid_extract_scorer import score_against_truth, score_against_reference


def test_truth_hits_amount_trade_date():
    cand = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    truth = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    s = score_against_truth(cand, truth)
    assert s["amount_hit"] is True
    assert s["trade_hit"] is True
    assert s["date_hit"] is True
    assert s["critical_pass"] is True  # amount + trade both correct


def test_truth_amount_tolerance_and_miss():
    cand = {"trade": "tile", "total_amount": 120000.00, "bid_date": None}
    truth = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    s = score_against_truth(cand, truth)
    assert s["amount_hit"] is False  # outside $1 tolerance
    assert s["trade_hit"] is False
    assert s["critical_pass"] is False


def test_reference_list_field_f1():
    cand = {"exclusions": ["permits", "tax"], "inclusions": []}
    ref = {"exclusions": ["permits", "taxes"], "inclusions": []}
    s = score_against_reference(cand, ref)
    # 'permits' overlaps; 'tax' vs 'taxes' normalize-different -> partial F1
    assert 0.0 < s["exclusions_f1"] <= 1.0
    assert s["inclusions_f1"] == 1.0  # both empty -> perfect agreement


def test_reference_boolean_and_scalar():
    cand = {"includes_materials": True, "vendor_name": "ACME Inc"}
    ref = {"includes_materials": True, "vendor_name": "ACME, Inc."}
    s = score_against_reference(cand, ref)
    assert s["includes_materials_match"] is True
    assert s["vendor_name_sim"] > 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_scorer.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_scorer`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_scorer.py
"""Field-typed scoring of a candidate bid extraction.

score_against_truth: objective fields (total_amount, trade, bid_date) vs the
filename-encoded ground truth — the only hard truth we have.
score_against_reference: agreement vs the cloud-oracle reference for fields with
no independent truth (lists via set-F1, scalars via token-set similarity).
"""

from __future__ import annotations

import re

AMOUNT_TOL = 1.0


def _norm_tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2}


def _set_f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    p = inter / len(a) if a else 0.0
    r = inter / len(b) if b else 0.0
    return round((2 * p * r / (p + r)) if (p + r) else 0.0, 4)


def _list_f1(a: list, b: list) -> float:
    # bag of normalized significant tokens across the list items
    sa = set().union(*[_norm_tokens(str(x)) for x in a]) if a else set()
    sb = set().union(*[_norm_tokens(str(x)) for x in b]) if b else set()
    return _set_f1(sa, sb)


def score_against_truth(cand: dict, truth: dict) -> dict:
    ca, ta = cand.get("total_amount"), truth.get("total_amount")
    amount_hit = (
        ta is not None and isinstance(ca, (int, float)) and abs(ca - ta) <= AMOUNT_TOL
    )
    trade_hit = bool(truth.get("trade")) and (
        (cand.get("trade") or "").lower() == truth["trade"].lower()
    )
    td, cd = truth.get("bid_date"), cand.get("bid_date")
    date_hit = bool(td) and cd == td
    return {
        "amount_hit": bool(amount_hit),
        "trade_hit": bool(trade_hit),
        "date_hit": bool(date_hit),
        "critical_pass": bool(amount_hit and trade_hit),
    }


def score_against_reference(cand: dict, ref: dict) -> dict:
    out = {
        "exclusions_f1": _list_f1(cand.get("exclusions") or [], ref.get("exclusions") or []),
        "inclusions_f1": _list_f1(cand.get("inclusions") or [], ref.get("inclusions") or []),
        "line_items_f1": _list_f1(cand.get("line_items") or [], ref.get("line_items") or []),
        "vendor_name_sim": _set_f1(
            _norm_tokens(cand.get("vendor_name") or ""),
            _norm_tokens(ref.get("vendor_name") or ""),
        ),
        "scope_summary_sim": _set_f1(
            _norm_tokens(cand.get("scope_summary") or ""),
            _norm_tokens(ref.get("scope_summary") or ""),
        ),
    }
    for b in ("includes_materials", "includes_labor"):
        out[f"{b}_match"] = cand.get(b) == ref.get(b)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_scorer.py -q`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_scorer.py tests/test_bid_extract_scorer.py
git commit -m "feat(bid-extract): field-typed scorer (truth + reference)"
```

---

## Task 7: The cascade funnel

**Files:**
- Create: `benchmarks/bid_extract_funnel.py`
- Test: `tests/test_bid_extract_funnel.py`

Given each doc's per-tier gate results, decide where it resolves and aggregate the
cloud-call rate + accuracy. A "tier result" is `{tier, gate_passed, critical_pass}`.

Tiers in order: `0` pdfplumber+fast, `1` olmOCR+fast, `2` olmOCR+big, `3` cloud.
Tier 1 only applies when the doc's Tier-0 text needed the OCR backup; otherwise it is
skipped (the doc had good traditional text). Tier 3 always "passes" (cloud last resort).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_funnel.py
from __future__ import annotations

from benchmarks.bid_extract_funnel import resolve_doc, summarize


def test_resolves_at_tier0_when_fast_local_passes():
    tiers = [
        {"tier": 0, "gate_passed": True, "critical_pass": True},
        {"tier": 3, "gate_passed": True, "critical_pass": True},
    ]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 0
    assert r["used_cloud"] is False
    assert r["correct"] is True


def test_escalates_to_cloud_when_locals_fail():
    tiers = [
        {"tier": 0, "gate_passed": False, "critical_pass": False},
        {"tier": 2, "gate_passed": False, "critical_pass": False},
        {"tier": 3, "gate_passed": True, "critical_pass": True},
    ]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 3
    assert r["used_cloud"] is True


def test_gate_pass_but_wrong_is_still_resolved_but_incorrect():
    # gate passed locally (valid JSON, has fields) but the answer is wrong vs truth
    tiers = [{"tier": 0, "gate_passed": True, "critical_pass": False},
             {"tier": 3, "gate_passed": True, "critical_pass": True}]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 0
    assert r["used_cloud"] is False
    assert r["correct"] is False  # silently-wrong local pass — the danger case


def test_summarize_cloud_call_rate():
    docs = [
        {"resolved_tier": 0, "used_cloud": False, "correct": True},
        {"resolved_tier": 3, "used_cloud": True, "correct": True},
        {"resolved_tier": 2, "used_cloud": False, "correct": True},
        {"resolved_tier": 0, "used_cloud": False, "correct": False},
    ]
    s = summarize(docs)
    assert s["n"] == 4
    assert s["cloud_call_rate"] == 0.25
    assert s["accuracy"] == 0.75
    assert s["tier_counts"][0] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_funnel.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.bid_extract_funnel`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/bid_extract_funnel.py
"""Cascade resolution + aggregation. A doc resolves at the first tier whose gate
passes; if every local tier fails the gate it falls to the cloud last resort
(tier 3). 'correct' is judged by the resolving tier's critical_pass vs filename
truth — a gate-pass that is nonetheless wrong is resolved-but-incorrect (the
silent-failure case worth surfacing)."""

from __future__ import annotations

CLOUD_TIER = 3


def resolve_doc(tiers: list[dict]) -> dict:
    """tiers: ordered list of {tier, gate_passed, critical_pass}. Returns
    {resolved_tier, used_cloud, correct}."""
    for t in tiers:
        if t["tier"] == CLOUD_TIER:
            continue
        if t.get("gate_passed"):
            return {"resolved_tier": t["tier"], "used_cloud": False,
                    "correct": bool(t.get("critical_pass"))}
    # fell through every local tier -> cloud last resort
    cloud = next((t for t in tiers if t["tier"] == CLOUD_TIER), None)
    return {"resolved_tier": CLOUD_TIER, "used_cloud": True,
            "correct": bool(cloud and cloud.get("critical_pass"))}


def summarize(docs: list[dict]) -> dict:
    n = len(docs)
    if not n:
        return {"n": 0, "cloud_call_rate": 0.0, "accuracy": 0.0, "tier_counts": {}}
    cloud = sum(1 for d in docs if d["used_cloud"])
    correct = sum(1 for d in docs if d["correct"])
    tier_counts: dict[int, int] = {}
    for d in docs:
        tier_counts[d["resolved_tier"]] = tier_counts.get(d["resolved_tier"], 0) + 1
    return {
        "n": n,
        "cloud_call_rate": round(cloud / n, 4),
        "accuracy": round(correct / n, 4),
        "tier_counts": tier_counts,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_funnel.py -q`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bid_extract_funnel.py tests/test_bid_extract_funnel.py
git commit -m "feat(bid-extract): cascade funnel resolution + cloud-call-rate summary"
```

---

## Task 8: CLI orchestrator

**Files:**
- Create: `benchmarks/run_bid_extract.py`
- Test: `tests/test_bid_extract_runner.py`

Wires the modules together. Modes:
- `--backend mlx --model <id> --input {olmocr|pdfplumber} --md-dir <dir>` → run a backend over the docs, write per-doc extraction JSON to `results/bid-<label>-<ts>/` + a results JSON.
- `--emit-requests --out <dir>` → write session request bundles for the agent.
- `--ingest-session <dir>` → fold agent-written responses into an extraction result set.
- `--funnel <tier0_dir> <tier1_dir> <tier2_dir> <cloud_dir>` → produce the findings JSON.

Unit-test only the pure orchestration seams (doc selection, sidecar IO, per-doc record
assembly) with a stub backend; the live runs are Task 9.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bid_extract_runner.py
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_bid_extract import build_doc_record, list_doc_ids


def test_list_doc_ids_from_md_dir(tmp_path):
    md = tmp_path / "ocr-md"
    md.mkdir()
    (md / "cabinets_public_house_2629_120,791.86_10.16.25.md").write_text("Total $120,791.86")
    (md / "doors_gfb_20260331_2,972.01_03.31.26.md").write_text("Total $2,972.01")
    ids = list_doc_ids(md)
    assert "doors_gfb_20260331_2,972.01_03.31.26" in ids
    assert len(ids) == 2


def test_build_doc_record_applies_gate_and_truth(tmp_path):
    # stub extraction: valid JSON, correct amount+trade for the doc
    doc_id = "doors_gfb_20260331_2,972.01_03.31.26"
    raw = json.dumps({
        "trade": "doors", "total_amount": 2972.01,
        "line_items": [{"description": "door", "total": 2972.01, "trade": "doors"}],
        "trade_allocations": [{"trade": "doors", "amount": 2972.01}],
    })
    rec = build_doc_record(doc_id, raw=raw, finish_reason="stop", wall_s=1.2)
    assert rec["gate_passed"] is True
    assert rec["truth"]["critical_pass"] is True
    assert rec["parsed"]["trade"] == "doors"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bid_extract_runner.py -q`
Expected: FAIL with `ModuleNotFoundError: benchmarks.run_bid_extract`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/run_bid_extract.py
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
from benchmarks.bid_extract_prompt import parse_and_postprocess  # noqa: E402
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
    parsed = parse_and_postprocess(raw)
    gate = evaluate_gate(parsed, raw, finish_reason=finish_reason)
    truth = parse_filename_truth(doc_id + ".pdf")
    rec = {
        "doc_id": doc_id,
        "parsed": parsed,
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "gate_passed": gate.passed,
        "gate_reasons": gate.reasons,
        "truth": score_against_truth(parsed or {}, truth),
    }
    if reference is not None:
        rec["agreement"] = score_against_reference(parsed or {}, reference)
    return rec


def _hints_for(doc_id: str) -> dict:
    t = parse_filename_truth(doc_id + ".pdf")
    return {"vendor_hint": None, "project_hint": None, "trade_hint": t["trade"]}


def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))


def run_mlx(md_dir: Path, model: str, base_url: str, label: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / f"bid-{label}-{ts}"
    out_dir.mkdir()
    records = []
    for doc_id in list_doc_ids(md_dir):
        text = (md_dir / f"{doc_id}.md").read_text(errors="ignore")
        res = extract_bid_mlx(text, model=model, base_url=base_url)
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
    args = ap.parse_args()

    if args.emit_requests:
        emit_requests(Path(args.md_dir), Path(args.out))
        return 0
    if args.ingest_session:
        ingest_session(Path(args.ingest_session))
        return 0
    if args.backend == "mlx":
        label = args.label or f"{Path(args.model).name}-{args.input}"
        run_mlx(Path(args.md_dir), args.model, args.base_url, label)
        return 0
    ap.error("nothing to do — pass --backend, --emit-requests, or --ingest-session")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_bid_extract_runner.py -q`
Expected: PASS (2 passed)

- [ ] **Step 5: Run the whole module suite + ruff**

Run: `python3 -m pytest tests/test_bid_extract_*.py -q && ruff check benchmarks/bid_extract_*.py benchmarks/run_bid_extract.py`
Expected: all green, ruff clean.

- [ ] **Step 6: Commit**

```bash
git add benchmarks/run_bid_extract.py tests/test_bid_extract_runner.py
git commit -m "feat(bid-extract): CLI orchestrator (mlx run, session handoff)"
```

---

## Task 9: Generate the funnel report (live benchmark run)

**Files:**
- Create: `docs/bid-extraction-local-vs-haiku-findings.md`
- Uses: all modules above; the olmOCR markdown at `benchmarks/results/ocr-md-20260605-151127`.

This task is the actual benchmark execution + write-up — not TDD. It is run by the
controller/agent (the MLX runs are sequential and the session tier is filled in-session).

- [ ] **Step 1: Generate pdfplumber Tier-0 text for the 15 docs**

Write a tiny one-off (or extend `run_bid_extract.py` `--input pdfplumber` to read source
PDFs via `bid_extract_text.extract_pdfplumber_text`): for each doc id, resolve its source
PDF (the `source` path is recorded in `benchmarks/results/ocr-parse-20260605-151127.json`),
run `extract_pdfplumber_text`, and write the text + `needs_ocr_backup` flag to
`benchmarks/results/pdfplumber-text-151127/<doc_id>.md` and a `_signals.json`.

- [ ] **Step 2: Run the cloud-oracle reference (in-session, free)**

```bash
TS=$(date +%Y%m%d-%H%M%S)
python3 benchmarks/run_bid_extract.py --emit-requests \
  --md-dir benchmarks/results/ocr-md-20260605-151127 \
  --out benchmarks/results/bid-session-$TS
```
The agent then reads each `requests/<doc_id>.json`, applies the system+messages as the
cloud extractor, and writes the JSON object to `responses/<doc_id>.json`. Then:
```bash
python3 benchmarks/run_bid_extract.py --ingest-session benchmarks/results/bid-session-$TS
```
This `_results.json` is the cloud reference AND the Tier-3 last-resort outputs.

- [ ] **Step 3: Start the MLX server for the fast model and run Tiers 0 & 1**

```bash
PY="$HOME/.local/share/uv/tools/mlx-lm/bin/python"
nohup "$PY" benchmarks/_mlx_server_no_mpi.py \
  --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --port 7100 --host 127.0.0.1 \
  --trust-remote-code --log-level WARNING >/tmp/mlx_bid_fast.log 2>&1 &
# wait for /v1/models to respond, then:
python3 benchmarks/run_bid_extract.py --backend mlx \
  --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --input olmocr \
  --md-dir benchmarks/results/ocr-md-20260605-151127 --base-url http://127.0.0.1:7100/v1 --label fast-olmocr
python3 benchmarks/run_bid_extract.py --backend mlx \
  --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --input pdfplumber \
  --md-dir benchmarks/results/pdfplumber-text-151127 --base-url http://127.0.0.1:7100/v1 --label fast-pdfplumber
```
Stop the server (free memory) before the next model.

- [ ] **Step 4: Start the MLX server for the big model and run Tier 2**

Same as Step 3 with `mlx-community/Qwen3-32B-4bit` (`--input olmocr --label big-olmocr`).
Run one model at a time (64 GB / ~61 GB OOM ceiling).

- [ ] **Step 5: Assemble the funnel + write findings**

Build the four per-tier dirs into the funnel: Tier 0 = `fast-pdfplumber`, Tier 1 =
`fast-olmocr` (only counted for docs whose `_signals.json` `needs_ocr_backup` is true),
Tier 2 = `big-olmocr`, Tier 3 = `session-oracle`. For each doc assemble the ordered
`tiers` list of `{tier, gate_passed, critical_pass}` and run `resolve_doc` + `summarize`.

Write `docs/bid-extraction-local-vs-haiku-findings.md`: the **cloud-call rate** and
cascade accuracy (headline), per-model corruption rate (gate-fail breakdown by reason),
JSON-reliability (raw vs post-repair parse), per-tier resolution counts, latency per model,
the olmOCR-vs-pdfplumber rescue delta (Tier 0 vs Tier 1), the recorded Opus-oracle caveat,
and the recommended tier config + the `BidExtractionService` backend-swap seam.

- [ ] **Step 6: Commit**

```bash
git add docs/bid-extraction-local-vs-haiku-findings.md
git commit -m "docs(bid-extract): local cascade vs Haiku findings — cloud-call rate"
```

---

## Self-Review (completed by plan author)

**Spec coverage:** cascade (Tasks 4,7,9) · integrity gate incl. corruption (Task 2) · field-typed scoring + filename truth + reference (Tasks 1,6) · in-session cloud oracle two-phase handoff (Tasks 5,8,9) · pdfplumber-vs-olmOCR ablation as Tier 0/1 (Tasks 4,7,9) · model sweep Qwen3-A3B/32B sequential (Task 9) · findings with cloud-call rate (Task 9) · prompt copied + sync-tested (Task 3). All spec sections map to a task.

**Type consistency:** `GateResult{passed,reasons}` (Task 2) consumed in Task 8. `parse_and_postprocess`/`build_messages` (Task 3) used in Tasks 5,8. Tier record shape `{tier,gate_passed,critical_pass}` (Task 7) produced in Task 9 from `build_doc_record`'s `gate_passed` + `truth.critical_pass` (Task 8). `parse_filename_truth(filename)->{trade,total_amount,bid_date}` (Task 1) used in Tasks 6,8.

**Out of scope (per spec):** no suite-repo edits; no olmOCR sidecar; no re-OCR (reuse run 151127).
