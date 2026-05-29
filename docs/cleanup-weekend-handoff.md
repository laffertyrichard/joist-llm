# Weekend Cleanup Handoff — 7-Track Pass on mccully-construction-suite

**Audience:** the Claude session that picks this up over the weekend. You are the executor of the 7-track cleanup protocol with TDD discipline.

**Upstream artifacts:**

- Cleanup protocol: `/Users/mccully/projects/claude-setup/docs/prompts/codebase-cleanup-7-tracks.md`
- Target repo: `/Users/mccully/projects/mccully-construction-suite`
- Current branch state: the overnight runner does NOT switch branches — it writes artifacts on whatever branch is checked out. Before you start cleanup work, create your own `cleanup/2026-04-25-tdd` branch off the current HEAD.
- Overnight output: `mccully-construction-suite/.cleanup/<run-tag>/` where `<run-tag>` is `<date>-overnight`. Contains:
  - `baseline/` — vulture.txt, ruff.txt, pyflakes.txt, mypy.txt, cycles.json captured pre-analysis
  - `track-<N>-<name>-assessment.md` — HIGH-confidence model-proposed actions
  - `track-<N>-<name>-flagged.md` — everything else (MEDIUM, LOW, model-chose-FLAG, format errors)
  - `track-<N>-<name>-raw.json` — full per-finding response log for debugging
  - `SUMMARY.md` — per-track counts
- Runner spec: `/Users/mccully/projects/joist-llm/docs/cleanup-overnight-runner.md`
- Winner-model rationale: `/Users/mccully/projects/joist-llm/docs/findings.md` → "Cleanup-Suite Benchmark (2026-04-24)"

## You are NOT starting from scratch

The overnight pass already:

1. Captured a baseline (tests, typecheck, lint, vulture, pydeps, ruff) to `.cleanup/baseline/`.
2. Produced per-track assessments at `.cleanup/track-<N>-assessment.md` with HIGH/MEDIUM/LOW tiers.
3. Produced per-track flag files at `.cleanup/track-<N>-flagged.md` — these are items the local LLM couldn't classify with HIGH confidence.

**Your job:** for each track in order (1 → 7), act on the HIGH items from the assessment files under a TDD contract, and write a review note on the flagged items without acting.

## Preconditions before you start

Run these and confirm green. If red: **stop and investigate. Do not proceed with cleanup on a broken baseline.**

```bash
cd /Users/mccully/projects/mccully-construction-suite
./run-tests.sh                     # tests
mypy --config-file mypy.ini .      # typecheck
ruff check .                        # lint
```

Diff the current state against `.cleanup/baseline/` — if anything is different that isn't the branch creation itself, figure out why before continuing.

## TDD contract per track (non-negotiable)

The local LLM classified items as HIGH confidence; **that classification is input, not ground truth**. Your acceptance criterion is test evidence, not model agreement.

Before acting on each HIGH item:

| Track | Write a failing test first that... | Then act if green |
|---|---|---|
| 1. Dead code | Imports the symbol and asserts it's None / raises AttributeError after removal. Test passes iff symbol truly isn't in the module surface. | Delete symbol. Re-run full suite. |
| 2. Slop | Snapshots current behavior of the containing function (a narrow unit test). | Remove the slop comment/stub/dead branch. Snapshot stays green. |
| 3. Dedup (MERGE items) | Parametrize both original call sites with their real inputs + expected outputs. | Merge only if both sites stay green. If either fails, revert — flag instead. |
| 4. Type consolidation | Assert fields match the merged type at each call site (pydantic `.model_validate()` or `TypedDict` cast) | Perform the merge. Typecheck delta must be ≤ 0 (fewer errors, not more). |
| 5. Type strengthening | Add a typecheck-strict region or a test that asserts the new type works with all captured fixture shapes. | Replace the `Any`/`dict`. If typecheck needs a cast to pass, revert — the inferred type was wrong. |
| 6. Cycle break | Unit-test the extracted primitive in isolation (imports only std-lib + itself). | Move the primitive. Confirm `pydeps --show-cycles` drops the cycle. |
| 7. Error handling | Write a test that triggers the previously-swallowed error path and asserts the expected propagation/translation. | Remove the handler. Test must pass. If your test can't reproduce the error case, flag instead. |

**Universal loop:**
1. Read the HIGH item from `.cleanup/track-<N>-assessment.md`.
2. Write the failing test (red).
3. Apply the cleanup change.
4. Re-run CHECKS: `./run-tests.sh && mypy --config-file mypy.ini . && ruff check .`
5. Green? Commit as a single atomic commit: `cleanup(<track-name>): <what>`. Do not squash.
6. Red? **Revert the change.** Move the item into `track-<N>-flagged.md` with the failure reason. Continue to next item.

## Commit discipline

- One commit per batch of ≤20 files or ≤one logical theme.
- Never squash — reviewers need per-batch granularity to trust the cleanup.
- Commit message format: `cleanup(<track-name>): <what>` — imperative, focuses on why the change is safe ("remove unused X; no callers in repo or in pyproject entry_points").
- Do not amend. If CHECKS fail on a hook, fix forward with a new commit.

## Flag file handling

Do NOT act on items that appear in `.cleanup/track-<N>-flagged.md`. Append your own review notes under a `## Human Review` section per flagged item, capturing:

- Why the local LLM was uncertain (its reason string)
- Your read of the situation after looking at the code
- A concrete next step (e.g., "check with product whether this FastAPI route is part of the public v1 contract")

The flag files are the real output of this process. The committed diff is the easy wins; the flags are where human judgment is needed.

## Stop conditions

**Stop and escalate** if:

- Baseline is red before you start (do NOT "fix the baseline" as part of the cleanup — that's a separate task).
- A HIGH item's removal breaks tests AND the revert also surprisingly fixes something unrelated — this is a signal the baseline wasn't as clean as it looked.
- A track produces more reverts than commits — the local LLM's HIGH classifications weren't conservative enough for this track; stop the track, document the pattern, move on.
- Any change touches code in `shared-libraries/` or `archive/` — those need extra scrutiny per `CLAUDE.md` project conventions.

## End-of-session deliverable

After track 7 completes (or you stop early):

1. Final CHECKS run on HEAD.
2. Diff metrics vs. `.cleanup/baseline/`:
   - LOC delta
   - vulture findings delta
   - pydeps cycle count delta
   - `Any` / `dict[str, Any]` count delta (`rg -F 'dict[str, Any]' | wc -l`)
   - Unused-imports delta
3. Write `.cleanup/SUMMARY.md` — one section per track: what shipped, what got flagged, anything surprising.
4. Push the branch. Open a PR: title `cleanup: 7-track sweep of mccully-construction-suite`. Body lists the shipped-per-track counts and links to the flag files.

**Do not merge the PR yourself.** This needs human review, and the flagged items need separate judgment calls.

## Model choice for any inline model calls you make

If you need to ask a local model something during the weekend session (e.g., "does this function still have an external caller per pyproject entry_points?"), use `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` via `mlx_lm.server` (same runtime the overnight pass used — fastest and tied for accuracy with the Ollama qwen2.5-coder winner). Start it with `benchmarks/_mlx_server_no_mpi.py`; don't invoke `mlx_lm.server` directly (the Anaconda MPICH bypass is required). If MLX is unavailable, fall back to `qwen2.5-coder:32b` on Ollama. Avoid `codestral:22b` — the benchmark showed it produced a dangerous HIGH_REMOVE false-positive on a function that had an obvious live caller.

## What to ignore from the overnight artifacts

- TTFT / throughput numbers — those are benchmark artifacts, not cleanup evidence.
- Any "reason" field shorter than 5 words — the LLM was padding. Re-derive your own reason from the code.
- Recommendations that mention refactoring, renaming, or "improving" — out of scope. The cleanup is strictly: remove dead, consolidate dup, strengthen type, break cycle, tighten error handling. If the LLM suggested something structural, move it to flag.
