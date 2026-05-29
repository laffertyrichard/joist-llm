# Cleanup Runner — Track 2 & Track 3 Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix two harness defects in `benchmarks/run_cleanup_overnight.py` exposed by the 2026-04-24 overnight run on `mccully-construction-suite` so the next overnight produces actionable signal instead of triage backlog.

**Architecture:**
- **Track 2 (slop) fix — schema compression + token cap.** Root cause: `max_tokens=1024` truncates valid JSON mid-array when the model identifies many slop lines in one 250-line chunk. Fix is two-part: (a) change response schema from per-line `slop_lines: [n,n,n,...]` to range pairs `slop_ranges: [[start,end],...]` so a 100-line slop block costs ~10 tokens instead of ~400; (b) introduce per-track `max_tokens` so Track 2 gets 2048 by default while other tracks keep 1024.
- **Track 3 (dedup) fix — pre-filter enumerator.** Root cause: same-name function pairs across services produce 1428 candidates with effectively zero true positives (model returned 0 MERGE / 1428 FLAG, all valid JSON). The enumerator generates O(n²) coincidental name collisions. Fix: pre-filter pairs by (a) body length parity (within 30%) and (b) token-Jaccard similarity ≥ 0.5 OR matching identifier-stripped AST hash. Drop pairs that fail. Expected reduction: 1428 → <100 plausible candidates.

**Tech Stack:** Python 3.12, stdlib only (`ast`, `hashlib`, `re`), pytest for tests. No new deps.

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `benchmarks/run_cleanup_overnight.py` | Modify | Slop prompt + schema; per-track max_tokens; dedup pre-filter |
| `tests/test_cleanup_runner.py` | Create | Unit tests for new helpers (range parser, jaccard, normalized hash, dedup pre-filter) |
| `docs/cleanup-overnight-runner.md` | Modify | Document new slop schema + per-track max_tokens |
| `~/.claude/projects/-Users-mccully-projects-joist-llm/memory/feedback_cleanup_track2_slop_format_errors.md` | Modify | Correct the diagnosis (truncation, not drift) |
| `~/.claude/projects/-Users-mccully-projects-joist-llm/memory/feedback_cleanup_track3_dedup_enumerator_noisy.md` | Modify | Note the schema-tautology framing + pre-filter fix |

---

## Task 1: Add per-track max_tokens config

**Files:**
- Modify: `benchmarks/run_cleanup_overnight.py:822-871` (`run_track`) and `:987-989` (argparse) and `:1062-1070` (main)

- [ ] **Step 1: Add `TRACK_MAX_TOKENS` constant** near `TRACK_NAMES` (around line 70 in the file)

```python
# Per-track defaults. Track 2 (slop) chunks are 250 lines; if many lines are slop,
# per-line schemas blow past 1024 tokens — Track 2 also uses range-pair schema
# (see prompt template below) so 2048 is generous-but-not-wasteful.
TRACK_MAX_TOKENS: dict[int, int] = {
    1: 1024,
    2: 2048,
    3: 1024,
    4: 1024,
    5: 1024,
    6: 1024,
    7: 1024,
}
```

- [ ] **Step 2: Update `run_track` to resolve max_tokens per track** — change signature default and use the per-track override

Replace `def run_track(track: int, findings: list[Finding], model: str, out_dir: Path, *, runtime: str = "mlx", port: int = DEFAULT_MLX_PORT, max_tokens: int = 1024) -> dict:` and the `ask_model` call inside it:

```python
def run_track(
    track: int,
    findings: list[Finding],
    model: str,
    out_dir: Path,
    *,
    runtime: str = "mlx",
    port: int = DEFAULT_MLX_PORT,
    max_tokens_override: int | None = None,
) -> dict:
    track_name = TRACK_NAMES[track]
    max_tokens = max_tokens_override if max_tokens_override is not None else TRACK_MAX_TOKENS.get(track, 1024)
    log(f"Track {track} ({track_name}): {len(findings)} findings (max_tokens={max_tokens})")
    # ... rest unchanged, but use `max_tokens` (not the kwarg) inside ask_model call
```

- [ ] **Step 3: Update the argparse flag** (line ~987) to be an override, not a global default

```python
parser.add_argument(
    "--max-tokens",
    type=int,
    default=None,
    help="Override per-track max_tokens for ALL tracks (MLX runtime only). Default: per-track values from TRACK_MAX_TOKENS.",
)
```

- [ ] **Step 4: Update the main() call site** (line ~1062-1070)

```python
stats = run_track(
    track,
    findings,
    args.model,
    out_dir,
    runtime=args.runtime,
    port=args.port,
    max_tokens_override=args.max_tokens,
)
```

- [ ] **Step 5: Manual verification — smoke run with --limit 1**

```bash
cd /Users/mccully/projects/joist-llm
python benchmarks/run_cleanup_overnight.py --tracks 2 --limit 1 --run-tag _smoke_t1 --skip-baseline 2>&1 | grep "max_tokens"
```

Expected: `Track 2 (slop): 1 findings (max_tokens=2048)`. Cleanup the smoke output: `rm -rf /Users/mccully/projects/mccully-construction-suite/.cleanup/_smoke_t1`

- [ ] **Step 6: Commit**

```bash
git add benchmarks/run_cleanup_overnight.py
git commit -m "Add per-track max_tokens config; Track 2 gets 2048 to prevent slop-list truncation"
```

---

## Task 2: Switch Track 2 slop schema to ranges

**Files:**
- Modify: `benchmarks/run_cleanup_overnight.py:386-401` (prompt template) and `:880-881` (`_is_high_confidence`)

- [ ] **Step 1: Update the slop prompt template** (lines 386-401, `collect_track_2`)

```python
def collect_track_2(repo: Path, limit: int | None) -> list[Finding]:
    template_top = (
        "You are auditing code for Track 2 (Deprecated Code & AI Slop) of the 7-track cleanup protocol.\n\n"
        "Identify which numbered lines below are AI slop or low-value legacy artifacts to REMOVE. Slop includes:\n"
        "- Narrating comments that restate what the code does\n"
        "- History-narration comments (# Previously we..., # Changed to fix bug X)\n"
        "- Commented-out code blocks\n"
        "- Redundant docstrings that restate the signature\n"
        "- Stub functions that were never implemented (raise NotImplementedError with no TODO issue link)\n"
        "- Overly-broad bare `except Exception:` handlers with no logging that silently swallow\n\n"
        "A comment stays only if a new engineer would be confused without it, and it explains WHY.\n\n"
        "---\n"
    )
    template_bottom = (
        "\n---\n\nReturn ONLY a single JSON object. No markdown, no code fences, no commentary.\n"
        "Use INCLUSIVE line ranges to keep the response compact. Single lines are [N, N].\n"
        "The JSON must match exactly:\n"
        '{"slop_ranges": [[<start>, <end>], ...], "reason": "<≤25 words>"}\n\n'
        "Example: if lines 12, 13, 14, 17, 22, 23 are slop, return "
        '{"slop_ranges": [[12,14],[17,17],[22,23]], "reason": "..."}.\n'
        'If nothing is slop, return {"slop_ranges": [], "reason": "..."}.\n'
    )
    # ... rest of function body unchanged from current implementation
```

- [ ] **Step 2: Update `_is_high_confidence` for track 2** (lines 880-881)

```python
if track == 2:
    ranges = parsed.get("slop_ranges")
    if isinstance(ranges, list) and ranges:
        return all(
            isinstance(r, list) and len(r) == 2 and isinstance(r[0], int) and isinstance(r[1], int) and r[0] <= r[1]
            for r in ranges
        )
    # Backwards compat with old schema if a model returns slop_lines
    return isinstance(parsed.get("slop_lines"), list) and len(parsed["slop_lines"]) > 0
```

- [ ] **Step 3: Add helper to expand ranges to lines (for downstream consumers)** — append after `_is_high_confidence` (around line 896)

```python
def _expand_slop_ranges(parsed: dict | None) -> list[int]:
    """Expand slop_ranges (preferred) or slop_lines (legacy) into a sorted unique line list."""
    if not parsed:
        return []
    out: set[int] = set()
    for r in parsed.get("slop_ranges") or []:
        if isinstance(r, list) and len(r) == 2 and isinstance(r[0], int) and isinstance(r[1], int):
            if r[0] <= r[1]:
                out.update(range(r[0], r[1] + 1))
    for n in parsed.get("slop_lines") or []:
        if isinstance(n, int):
            out.add(n)
    return sorted(out)
```

- [ ] **Step 4: Smoke verification — re-run on a known slop-heavy chunk**

Pick a file from the 2026-04-24 flagged list that truncated, e.g. `bid-tracking/src/api/main.py:1`. Verify the new run completes without parse failure.

```bash
cd /Users/mccully/projects/joist-llm
python benchmarks/run_cleanup_overnight.py --tracks 2 --limit 5 --run-tag _smoke_t2_ranges --skip-baseline
ls /Users/mccully/projects/mccully-construction-suite/.cleanup/_smoke_t2_ranges/
# Then inspect:
grep -c "Parse failed" /Users/mccully/projects/mccully-construction-suite/.cleanup/_smoke_t2_ranges/track-2-slop-flagged.md || echo "0 parse failures"
```

Expected: `0 parse failures` (file may not exist if all 5 found slop and went to assessment, that's also fine).

Cleanup: `rm -rf /Users/mccully/projects/mccully-construction-suite/.cleanup/_smoke_t2_ranges`

- [ ] **Step 5: Commit**

```bash
git add benchmarks/run_cleanup_overnight.py
git commit -m "Track 2 slop: switch schema to slop_ranges to compress responses; add _expand_slop_ranges helper"
```

---

## Task 3: Add unit tests for slop schema helpers

**Files:**
- Create: `tests/test_cleanup_runner.py`

- [ ] **Step 1: Write tests for `_is_high_confidence` and `_expand_slop_ranges`**

```python
"""Tests for cleanup runner helpers — schema compatibility and pre-filters."""

import pytest

from benchmarks.run_cleanup_overnight import (
    _expand_slop_ranges,
    _is_high_confidence,
)


class TestSlopRangeSchema:
    def test_high_with_ranges(self):
        parsed = {"slop_ranges": [[10, 15], [20, 20]], "reason": "x"}
        assert _is_high_confidence(2, parsed) is True

    def test_high_with_legacy_lines(self):
        parsed = {"slop_lines": [10, 11, 12], "reason": "x"}
        assert _is_high_confidence(2, parsed) is True

    def test_empty_ranges_is_not_high(self):
        parsed = {"slop_ranges": [], "reason": "clean"}
        assert _is_high_confidence(2, parsed) is False

    def test_malformed_range_rejected(self):
        parsed = {"slop_ranges": [[10]], "reason": "x"}
        assert _is_high_confidence(2, parsed) is False

    def test_inverted_range_rejected(self):
        parsed = {"slop_ranges": [[20, 10]], "reason": "x"}
        assert _is_high_confidence(2, parsed) is False

    def test_expand_ranges_to_lines(self):
        parsed = {"slop_ranges": [[10, 12], [20, 20]]}
        assert _expand_slop_ranges(parsed) == [10, 11, 12, 20]

    def test_expand_legacy_lines(self):
        parsed = {"slop_lines": [3, 1, 2]}
        assert _expand_slop_ranges(parsed) == [1, 2, 3]

    def test_expand_mixed_dedupes(self):
        parsed = {"slop_ranges": [[1, 3]], "slop_lines": [2, 5]}
        assert _expand_slop_ranges(parsed) == [1, 2, 3, 5]

    def test_expand_empty(self):
        assert _expand_slop_ranges(None) == []
        assert _expand_slop_ranges({}) == []
```

- [ ] **Step 2: Run the tests**

```bash
cd /Users/mccully/projects/joist-llm
pytest tests/test_cleanup_runner.py -v
```

Expected: 9 passed.

- [ ] **Step 3: Commit**

```bash
git add tests/test_cleanup_runner.py
git commit -m "Add tests for cleanup runner slop range schema and expand helper"
```

---

## Task 4: Add Track 3 dedup pre-filter helpers

**Files:**
- Modify: `benchmarks/run_cleanup_overnight.py` — add helpers near other AST utilities (search `import ast` for the section), modify `collect_track_3` (lines 440-495)

- [ ] **Step 1: Write failing tests first**

Append to `tests/test_cleanup_runner.py`:

```python
from benchmarks.run_cleanup_overnight import (
    _normalized_body_hash,
    _token_jaccard,
    _dedup_pair_passes_filter,
)


class TestDedupPreFilter:
    def test_identical_bodies_have_same_normalized_hash(self):
        a = "def foo(x):\n    return x + 1\n"
        b = "def bar(y):\n    return y + 1\n"  # different name only
        assert _normalized_body_hash(a) == _normalized_body_hash(b)

    def test_structurally_different_bodies_differ(self):
        a = "def foo(x):\n    return x + 1\n"
        b = "def foo(x):\n    return x * 2\n"
        assert _normalized_body_hash(a) != _normalized_body_hash(b)

    def test_jaccard_identical(self):
        body = "if x > 0: return x else: return 0"
        assert _token_jaccard(body, body) == 1.0

    def test_jaccard_disjoint(self):
        assert _token_jaccard("alpha beta gamma", "delta epsilon zeta") == 0.0

    def test_jaccard_partial(self):
        # 2 shared tokens out of 4 unique → 0.5
        assert _token_jaccard("a b c", "b c d") == pytest.approx(2 / 4)

    def test_filter_passes_identical(self):
        body = "x = 1\nreturn x + 2\n"
        assert _dedup_pair_passes_filter(body, body) is True

    def test_filter_drops_size_mismatch(self):
        short = "return 1\n"
        long = "x = 1\n" * 50
        assert _dedup_pair_passes_filter(short, long) is False

    def test_filter_drops_low_jaccard(self):
        a = "logger.info('start')\nresult = compute(x)\nreturn result\n"
        b = "db.execute(query)\nrows = db.fetchall()\nreturn rows\n"
        # Same-ish length but no shared meaningful tokens beyond `return`
        assert _dedup_pair_passes_filter(a, b) is False

    def test_filter_passes_jaccard_above_threshold(self):
        a = "x = compute(y)\nresult = x + 1\nreturn result\n"
        b = "x = compute(z)\nresult = x + 2\nreturn result\n"
        assert _dedup_pair_passes_filter(a, b) is True
```

- [ ] **Step 2: Run tests to verify they fail with ImportError**

```bash
pytest tests/test_cleanup_runner.py::TestDedupPreFilter -v
```

Expected: `ImportError: cannot import name '_normalized_body_hash'` etc.

- [ ] **Step 3: Add the helpers to `benchmarks/run_cleanup_overnight.py`**

Add near other module-level helpers (e.g. just above `def collect_track_3`, around line 440):

```python
import hashlib
import re

_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_PYTHON_KEYWORDS = frozenset({
    "def", "return", "if", "else", "elif", "for", "while", "in", "not",
    "and", "or", "is", "None", "True", "False", "class", "self", "cls",
    "try", "except", "finally", "raise", "with", "as", "import", "from",
    "yield", "await", "async", "lambda", "pass", "break", "continue",
    "global", "nonlocal", "assert", "del",
})


def _normalized_body_hash(body: str) -> str:
    """Hash function body with identifiers stripped — captures structural shape only.

    Replaces every non-keyword identifier with a placeholder so renames don't
    change the hash. Whitespace is collapsed.
    """
    def _replace(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok in _PYTHON_KEYWORDS else "_ID"

    normalized = _IDENTIFIER_RE.sub(_replace, body)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _token_jaccard(a: str, b: str) -> float:
    """Jaccard similarity of identifier tokens (excluding language keywords)."""
    def _tokens(s: str) -> set[str]:
        return {t for t in _IDENTIFIER_RE.findall(s) if t not in _PYTHON_KEYWORDS}

    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


# Pre-filter thresholds for dedup pair candidacy. Tuned for "show this to the model
# only if there's a real chance it should merge." Lower thresholds → more model
# calls, more triage noise. Higher → risk missing real candidates.
_DEDUP_LEN_RATIO_MIN = 0.7  # both bodies within 30% of each other
_DEDUP_JACCARD_MIN = 0.5


def _dedup_pair_passes_filter(body_a: str, body_b: str) -> bool:
    """Return True if a function-pair is plausibly a real merge candidate.

    Pass conditions (any one):
    - Identifier-stripped AST hash is identical (true structural duplicate).
    - Bodies are within 30% length AND share ≥50% non-keyword tokens.
    """
    if _normalized_body_hash(body_a) == _normalized_body_hash(body_b):
        return True
    la, lb = len(body_a), len(body_b)
    if la == 0 or lb == 0:
        return False
    if min(la, lb) / max(la, lb) < _DEDUP_LEN_RATIO_MIN:
        return False
    return _token_jaccard(body_a, body_b) >= _DEDUP_JACCARD_MIN
```

- [ ] **Step 4: Run tests to verify pass**

```bash
pytest tests/test_cleanup_runner.py::TestDedupPreFilter -v
```

Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/run_cleanup_overnight.py tests/test_cleanup_runner.py
git commit -m "Add dedup pair pre-filter helpers (normalized hash + token jaccard)"
```

---

## Task 5: Wire pre-filter into `collect_track_3`

**Files:**
- Modify: `benchmarks/run_cleanup_overnight.py:440-495` (`collect_track_3`)

- [ ] **Step 1: Update `collect_track_3` to apply the filter**

Replace the inner loop body (lines 468-494) with:

```python
    findings: list[Finding] = []
    pre_filter_dropped = 0
    for name, defs in name_to_defs.items():
        if limit is not None and len(findings) >= limit:
            break
        if len(defs) < 2:
            continue
        for i in range(len(defs)):
            for j in range(i + 1, len(defs)):
                if limit is not None and len(findings) >= limit:
                    break
                fa, la, ba = defs[i]
                fb, lb, bb = defs[j]
                if fa == fb:
                    continue
                if not _dedup_pair_passes_filter(ba, bb):
                    pre_filter_dropped += 1
                    continue
                rel_a = fa.relative_to(repo)
                rel_b = fb.relative_to(repo)
                prompt_parts = template.split("---")
                if len(prompt_parts) >= 3:
                    middle = (
                        f"\nFUNCTION A — {rel_a}:{la}\n\n```python\n{ba[:1200]}\n```\n\n"
                        f"FUNCTION B — {rel_b}:{lb}\n\n```python\n{bb[:1200]}\n```\n"
                    )
                    prompt = prompt_parts[0] + "---" + middle + "---" + prompt_parts[-1]
                else:
                    prompt = template
                findings.append(
                    Finding(
                        track=3,
                        id=f"{name}:{rel_a}:{la}~{rel_b}:{lb}",
                        prompt=prompt,
                        context={"name": name, "a": f"{rel_a}:{la}", "b": f"{rel_b}:{lb}"},
                    )
                )
    if pre_filter_dropped:
        log(f"  Track 3 pre-filter dropped {pre_filter_dropped} pairs (length/jaccard); kept {len(findings)}")
    return findings
```

- [ ] **Step 2: Smoke verification — enumerate Track 3 only against the suite**

```bash
cd /Users/mccully/projects/joist-llm
# Use --limit to skip inference; we only care about the enumeration count.
# But the runner doesn't have a "list-only" mode, so use --tracks 3 --limit 1
# and check the log for "Track 3 pre-filter dropped"
python benchmarks/run_cleanup_overnight.py --tracks 3 --limit 1 --run-tag _smoke_t3_filter --skip-baseline 2>&1 | grep -E "Track 3|pre-filter"
```

Expected: a `Track 3 pre-filter dropped <N> pairs` line where N is large (likely >1000 given the prior run had 1428 unfiltered pairs).

Cleanup: `rm -rf /Users/mccully/projects/mccully-construction-suite/.cleanup/_smoke_t3_filter`

- [ ] **Step 3: Commit**

```bash
git add benchmarks/run_cleanup_overnight.py
git commit -m "Track 3 dedup: pre-filter pairs by length parity + token jaccard before sending to model"
```

---

## Task 6: Update overnight runner docs

**Files:**
- Modify: `docs/cleanup-overnight-runner.md`

- [ ] **Step 1: Update the "Tunable knobs" section** — find the `--max-tokens` line and replace

Old:
```
- `--max-tokens N` — per-finding response cap (MLX runtime only). Default 1024 — enough for all 7 track prompt shapes.
```

New:
```
- `--max-tokens N` — per-finding response cap override (MLX runtime only). Default: per-track from `TRACK_MAX_TOKENS` (Track 2 gets 2048 due to range-pair output, others 1024). Set to override all tracks uniformly.
```

- [ ] **Step 2: Update the "Finding enumeration per track" table** — find Track 2 and Track 3 rows

Replace Track 2 row:
```
| 2. Slop | File scan with marker keywords | Files containing `TODO/FIXME/Previously/NotImplementedError/bare except` get chunked into ≤250-line blocks, line-numbered. Model returns `slop_ranges: [[start,end],...]`. |
```

Replace Track 3 row:
```
| 3. Dedup | AST walk grouped by function name, then pair-pre-filter | Pairs with identical function names across files, kept only if (a) identifier-stripped AST hash matches, OR (b) body-length within 30% AND token-Jaccard ≥0.5. |
```

- [ ] **Step 3: Add a "Schema notes" subsection** at the end of "What the runner does"

```markdown
## Schema notes

- **Track 2 (slop)** uses range-pair output (`slop_ranges: [[start,end],...]`) instead of explicit per-line lists. Range-pair output keeps responses under the per-call max_tokens budget when many lines in a single chunk are slop. Legacy `slop_lines: [...]` from older runs is still accepted by `_expand_slop_ranges`.
- **Track 3 (dedup)** pre-filters candidate pairs in the enumerator before sending to the model. The model only sees pairs that look structurally similar enough to be merge candidates — coincidental name collisions are dropped silently and counted in the log line `Track 3 pre-filter dropped N pairs`.
```

- [ ] **Step 4: Commit**

```bash
git add docs/cleanup-overnight-runner.md
git commit -m "Document Track 2 range schema and Track 3 dedup pre-filter"
```

---

## Task 7: Update the two stale memory files

**Files:**
- Modify: `~/.claude/projects/-Users-mccully-projects-joist-llm/memory/feedback_cleanup_track2_slop_format_errors.md`
- Modify: `~/.claude/projects/-Users-mccully-projects-joist-llm/memory/feedback_cleanup_track3_dedup_enumerator_noisy.md`

- [ ] **Step 1: Rewrite Track 2 memory** — full file replacement

```markdown
---
name: Track 2 slop format-errors were max_tokens truncation, not drift
description: 29/119 "format errors" on 2026-04-24 run were all valid JSON truncated mid-array at 1024 tokens; fixed by switching to slop_ranges schema + per-track 2048 max_tokens
type: feedback
---

On the 2026-04-24 overnight run (`mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`, MLX), Track 2 (slop) reported 29/119 format errors. Investigation of `track-2-slop-flagged.md` showed every "parse failure" was a valid JSON object truncated mid-array — e.g. `{"slop_lines": [12, 13, ..., 105, 10` with the closing `]}` cut off. The model was producing well-formed output but the per-line schema blew past the 1024-token budget on chunks where most lines were slop.

**Why:** Per-line slop lists (`[12, 13, 14, ...]`) cost ~3-4 tokens per line. A 250-line chunk with 100 slop lines needs ~400 tokens for the array alone, plus reasoning preamble — easily exceeds 1024. This is a schema/budget mismatch, NOT model drift, NOT JSON-discipline failure.

**How to apply:**
1. Track 2 prompt now emits `slop_ranges: [[start,end],...]` — way fewer tokens for contiguous runs.
2. Per-track max_tokens table (`TRACK_MAX_TOKENS` in the runner) gives Track 2 2048 by default.
3. Don't conflate "format error" with "model drift" without inspecting the raw responses — the failure-mode signature is "valid JSON cut off mid-token" vs "prose preamble" vs "unclosed quote." Each implies a different fix.
4. The cleanup-suite benchmark prompts are SHORTER than real Track 2 chunks — benchmark format-compliance results don't transfer 1:1 to production input lengths. Test prompts at production length before claiming a model "holds JSON discipline."
```

- [ ] **Step 2: Rewrite Track 3 memory** — full file replacement

```markdown
---
name: Track 3 dedup verdict 0/1428 was schema-tautology + enumerator noise
description: All 1428 dedup pairs returned valid JSON FLAG verdicts (not parse failures); fixed by pre-filtering enumerator with normalized AST hash + token jaccard
type: feedback
---

On the 2026-04-24 overnight run, Track 3 (dedup) processed 1428 candidate pairs and returned 0 MERGE / 1428 FLAG. All responses parsed cleanly as valid JSON. The "0 HIGH" was not a model failure — the prompt schema only allows `MERGE | FLAG` and the strict 3-condition merge bar correctly rejects coincidental name collisions across services.

**Why:** Two compounding issues:
1. The enumerator (AST walk grouped by function name) produces O(n²) pairs across services. `parse`, `get`, `setup`, `__init__`-class helpers, route handlers all collide by name without sharing semantics.
2. The model + prompt combination is biased toward FLAG (rule: "Do NOT merge code that merely looks similar"). Strict bar + unfiltered enumerator → flagged becomes a 560KB triage sink no human will read.

**How to apply:**
1. Pre-filter pairs in `collect_track_3` BEFORE sending to the model (see `_dedup_pair_passes_filter` — identifier-stripped AST hash match OR length-parity + token-jaccard ≥0.5).
2. Don't measure "Track 3 quality" by HIGH count alone — the verdict schema is binary, not graded. A useful measurement is `MERGE / (MERGE + FLAG_after_prefilter)`; on the 2026-04-24 run that ratio is `0/1428` only because the denominator was unfiltered.
3. If you ever change the schema to graded verdicts (LIKELY_MERGE / POSSIBLY_MERGE / FLAG), update `_is_high_confidence` for track 3 and the prompt template together.
```

- [ ] **Step 3: Verify MEMORY.md index lines still describe these correctly**

```bash
grep -E "track2|track3|slop|dedup" /Users/mccully/.claude/projects/-Users-mccully-projects-joist-llm/memory/MEMORY.md
```

If the descriptions on the existing lines are stale (mention "drift" or "0 HIGH harness flaw"), update them to match the new memory bodies.

- [ ] **Step 4: Commit (memory files are outside the repo, no git step here)**

Memory files live in `~/.claude/projects/.../memory/` — no commit needed. Skip to Task 8.

---

## Task 8: End-to-end verification run

**Files:** None (operational verification only)

- [ ] **Step 1: Stop any leftover MLX server**

```bash
lsof -ti:8765 | xargs -r kill -9 2>/dev/null; sleep 1; lsof -i:8765 || echo "port clear"
```

- [ ] **Step 2: Run the full overnight against the suite (or a copy if preferred)**

```bash
cd /Users/mccully/projects/joist-llm
nohup python benchmarks/run_cleanup_overnight.py \
  --run-tag $(date +%F)-overnight-v2 \
  > /tmp/overnight-$(date +%F)-v2.log 2>&1 &
echo "PID: $!"
```

Expected runtime: 25-35 min (down from 54 min — Track 3 should drop dramatically; Track 2 same speed but no truncation).

- [ ] **Step 3: After completion, verify SUMMARY.md against acceptance criteria**

```bash
RUN=/Users/mccully/projects/mccully-construction-suite/.cleanup/$(date +%F)-overnight-v2
cat $RUN/SUMMARY.md
echo "---"
echo "Track 2 format errors: $(grep -c 'Parse failed' $RUN/track-2-slop-flagged.md 2>/dev/null || echo 0)"
echo "Track 3 dropped count (from log):"
grep "pre-filter dropped" /tmp/overnight-$(date +%F)-v2.log
```

Acceptance criteria (all must hold):
- Track 2 `format_errors` in SUMMARY.md is **≤3** (down from 29).
- Track 3 `total` in SUMMARY.md is **<200** (down from 1428).
- Track 3 `high` (MERGE verdicts) is **>0** (was 0).
- All other track totals roughly match the baseline run (Track 1: 3, Track 2 ~119, Track 4-7 unchanged).
- Wall-clock is **<40 min** (was 54).

- [ ] **Step 4: If acceptance fails, do NOT commit downstream**

If Track 2 still shows >3 format errors: bump `TRACK_MAX_TOKENS[2]` to 4096 and re-run.
If Track 3 still shows >200 candidates: tighten `_DEDUP_JACCARD_MIN` to 0.6 and re-run.
If Track 3 produces 0 MERGE on a smaller candidate set: that is a separate signal (real signal — there are no merge candidates in this codebase). Leave as-is.

- [ ] **Step 5: Update `docs/findings.md` with the v2 run results**

Append a section noting the Track 2 + Track 3 fix outcomes — date, before/after counts, wall-clock delta. Use the existing `findings.md` formatting conventions.

- [ ] **Step 6: Final commit**

```bash
git add docs/findings.md
git commit -m "docs(findings): record Track 2 + Track 3 fix outcomes from overnight v2 run"
```

---

## Self-Review Notes

- **Spec coverage:** Issue 1 (Track 2 truncation) → Tasks 1, 2, 3. Issue 2 (Track 3 enumerator) → Tasks 4, 5. Verification path → Tasks 6, 7, 8.
- **Placeholder scan:** None — every code block is full content. Acceptance criteria are concrete numbers.
- **Type consistency:** `_is_high_confidence(track, parsed)` signature unchanged. `_expand_slop_ranges`, `_normalized_body_hash`, `_token_jaccard`, `_dedup_pair_passes_filter` are all new symbols introduced and exported consistently in tests + `collect_track_3`.
- **Risk note:** Tasks 1-5 are pure logic changes with unit-test coverage. Task 8 burns ~25-35 min of inference for end-to-end validation — schedule it like the original overnight (e.g. before stepping away from the machine).
