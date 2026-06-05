# OCR Head-to-Head — olmOCR vs dots.ocr on Dickmann Sub-Bids (field coverage)

**Date:** 2026-06-05
**Suite:** `benchmarks/run_ocr_mlx.py` parse-only mode + model-vs-model compare
**Goal:** On *real* vendor sub-bid PDFs, which local VLM better preserves the fields
downstream bid extraction needs — and does dots.ocr's known brittleness reproduce?

> **Revised 2026-06-05 (v2):** after running the dots.ocr **native-prompt** retest the
> handoff asked for. The v1 verdict was confounded by a prompt mismatch — the
> "JSON-bbox-leakage" degeneration was a **prompt artifact and is gone under the native
> prompt**. This is now a *tradeoff*, not a clean olmOCR win. See "Native-prompt retest"
> below; the v1 generic-prompt findings are retained but marked as such.

## Verdict (v2)

**This is a tradeoff, not a clean win.** **olmOCR is the safe default** — 14/14 priced
totals, clean markdown, **zero degeneration of any kind**, but thinner on header
metadata and per-line detail. **dots.ocr under its native prompt
(`"Extract the text content from this image."`) is a viable *richer* alternative** — it
captures more headers/dates/terms and far richer per-room line items (e.g. `cabinets`
now emits every room's QTY/RATE/AMOUNT plus the Payment Schedule, beating olmOCR on that
doc), its mean fact-F1 vs olmOCR **rises to 0.8555** (num-F1 0.8219, both up from the
generic run), and the **JSON-bbox-block leakage that sank v1's recommendation is
entirely gone** (0/15 docs). Its remaining blocker is **not** prompt mismatch and **not**
JSON leakage but a **prompt-independent greedy-decode loop**: on exactly 2/15 docs
(`doors_gfb`=320, `castconcrete`=232 empty `<tr>` rows, identical to the generic run)
the model repeats blank table rows. That loop is structurally strippable (rows are
appended *after* real content) **except** on `doors_gfb`, where it truncates the output
before the footer and **permanently loses the `$2,972.01` total** — so dots-native is
**13/14 totals vs olmOCR's 14/14**. Established finding #1 holds in both runs: **0/15
empties** either model; the prior empty-output brittleness did not reproduce.
**Recommendation: olmOCR as the safe default parser; dots.ocr-native as a richer option
*if* paired with a loop mitigation** (repetition penalty / `max_tokens` guard /
empty-row early-stop). The v1 "JSON-buried, don't deploy even with a stripper" objection
is **retracted** — it was the generic-prompt confound.

## Setup

- **Models:** `mlx-community/olmOCR-7B-0725-8bit` (run `151127`) and
  `mlx-community/dots.ocr-8bit` (runs `153133` generic-prompt and `160438` native-prompt),
  all via mlx-vlm. olmOCR + dots-generic used our `ocr_extract` prompt; dots-native used
  upstream's `"Extract the text content from this image."` (see Native-prompt retest).
- **Sample:** seeded random 15-doc draw (`seed=0`, `sample=15`, `skip_tilde=true`) from
  `training-data/.../2515R_dickmann.../sub_bids`. The `drawn[]` lists in both parse
  manifests are **byte-identical** — same 15 PDFs, same order, confirmed.
- **Render:** `max_pages=8`, `dpi=200`.
- **Frame:** parse-only, **no ground truth.** We compare the two models' markdown to
  each other (`ocr-compare-20260605-155215.json`) and anchor *Total Amount* against the
  dollar figure encoded in each filename.
- One doc, `appliances_az_appl_131669_full_specs`, is a **multi-appliance spec sheet,
  not a priced bid** — no contract total exists; excluded from the 14 total-recall docs.

## Quantitative results

Model-vs-model agreement (olmOCR=A, dots=B), 15 paired docs, **0 empties either side**:

| metric | value |
|---|---|
| mean fact-F1 (non-empty) | 0.8373 |
| mean num-F1 (non-empty) | 0.7829 |
| empties (olm / dots) | 0 / 0 |

Lowest-agreement docs (where the models diverge most) are exactly the dots-degenerate
ones: `castconcrete` F1 0.579 (olm 601c vs dots 9,546c), `ceiling_cruz` 0.593,
`appliances` 0.700 (spec sheet), `flooring` 0.798. High agreement (>0.93) on the clean
invoice-style docs (`drywall` 0.971, `demojunk` 0.929, `electric` 0.932, `cabinets`
0.933). Divergence is driven almost entirely by dots' degeneration + extra header text,
not by olmOCR missing content.

### dots.ocr degeneration counts (verified by grep, row-anchored)

| doc | empty-`<tr>` loop rows | JSON bbox-blocks | effect |
|---|---|---|---|
| `doors_gfb` | **320** | 0 | output **truncated before Total** — `$2,972.01` lost |
| `castconcrete` | **231** | 0 | 9,546c output, ~10–16× inflation; Total survives |
| `cabinets_public_house` | 0 | **7** | line-item tables buried inside raw JSON blocks |
| `framing_cornerstone` | 1* | **10** | trailing scope rows + Total dumped as JSON bbox array |
| `flooring_pucketts` | 1* | 0 | single incidental empty row (not a loop) |
| all other 10 docs | 0 | 0 | clean |

\* `framing`=1 and `flooring`=1 are single incidental empty rows, **not** loops. (An
earlier unanchored `<td></td><td></td>` count reported 57/15/2/1 on cabinets/framing/
chimney/flooring; those are legitimate *description-only rows* in 4-column tables —
real content with empty trailing cells — not degeneration. Only **doors_gfb and
castconcrete** truly loop.) **olmOCR loops on 0/15 and leaks JSON on 0/15.**

> The counts above are the **generic-prompt** dots run (`153133`), our `ocr_extract`
> prompt. The native-prompt retest below shows the JSON-bbox column was a prompt artifact.

## Native-prompt retest (dots.ocr) — the v1-correcting result

The v1 handoff explicitly warned that dots.ocr was driven through the generic mlx-vlm
worker with our `ocr_extract` prompt, and that its failures might be prompt/template
mismatch. We sourced dots.ocr's **native** text prompt from upstream
(`rednote-hilab/dots.ocr`, `dots_ocr/utils/prompts.py`:
`prompt_ocr = "Extract the text content from this image."`, saved to
`benchmarks/prompts/dots_native_ocr.txt`) and re-ran **dots.ocr only**, same
`seed=0`/`sample=15`/`max_pages=8`, with `--prompt benchmarks/prompts/dots_native_ocr.txt`
(run `160438`). olmOCR is unchanged. New compare: `ocr-compare-20260605-162634.json`.

**Before → after (generic `153133` → native `160438`), grep-verified:**

| signal | generic prompt | native prompt | verdict |
|---|---|---|---|
| mean fact-F1 vs olmOCR | 0.8373 | **0.8555** | up |
| mean num-F1 vs olmOCR | 0.7829 | **0.8219** | up |
| empties (dots) | 0/15 | 0/15 | unchanged — finding #1 holds |
| **JSON-bbox-block leakage** | cabinets=7, framing=10 | **0/15** | **prompt artifact — GONE** |
| empty-`<tr>` looping (row-anchored) | doors=320, castconcrete=232 | **doors=320, castconcrete=232** | **identical — prompt-independent** |
| priced totals captured | 13/14 (loses doors_gfb) | **13/14 (loses doors_gfb)** | unchanged |

Two things flipped, two held:

1. **JSON-bbox leakage was a prompt artifact and is now gone (0/15).** Under the native
   prompt, `cabinets` and `framing` produce **clean, rich markdown tables**, not raw
   `[{"bbox":…,"category":…,"text":…}]` blocks. Spot-checked native `cabinets`: full
   per-room line items with QTY/RATE/AMOUNT (Kitchen Perimeter `32,109.53`, Island
   `9,506.70`, Laundry, Game Room, Casita Bath, …) **plus a Payment Schedule** — genuinely
   *richer than olmOCR* on that doc. Native `framing` carries the `Total: $15,960` cleanly,
   no JSON. **This retracts v1's "JSON-buried, not strippable" degeneration mode** — it was
   exactly the generic-prompt confound the handoff cautioned against.

2. **Empty-row looping is real and prompt-independent.** Counts are byte-for-byte
   identical across prompts (doors=320, castconcrete=232; 0 elsewhere). Both models ran
   greedy (temp=0.0); olmOCR never loops, dots loops on these two specific table grids.
   This is a **decode-time repetition fragility**, not a prompt issue.

3. **`doors_gfb` total still lost under the native prompt** — no `2,972.01`, no "Total";
   the 320-row loop still truncates before the footer. So **dots-native = 13/14 priced
   totals, olmOCR = 14/14** (unchanged from v1, but the cause is confirmed prompt-
   independent).

## Per-doc field coverage

`✓` present & correct · `~` partial/garbled · `✗` absent. **T** = filename Total
present verbatim.

| doc (trade) | model | Vendor | Total (T) | Date | Pay terms | Line items | Incl/Excl | notes |
|---|---|---|---|---|---|---|---|---|
| cabinets (cabinetry) | olm | ✓ | ✓ 120,791.86 | ✗ | ✓ | ✓ clean tables | scope notes | full, clean markdown |
| | dots | ✓ | ✓ 120,791.86 | ✓ 10/16/25 | ✓ | generic: ~ JSON blocks → **native: ✓ rich tables** | ✓ scope + Pay Sched | **native: clean, richer than olm**; generic leaked 7 bbox blocks |
| castconcrete (concrete) | olm | ✗ vendor | ✓ 8,296.00 | ✗ | ✗ | ✓ 1 item | note | terse 601c, no header |
| | dots | ✓ ACS | ✓ 8,296.00 | ✓ 10/24/25 | ✓ **50% DN 50% at Del** | ✓ + REP table | note | richer header, then 231-row loop |
| ceiling (fascia) | olm | ~ no co. | ✓ 5,155.00 | ✗ | ✗ | ✓ | — | bare table |
| | dots | ✓ Cruz Dev | ✓ 5,155.00 | ✓ 10/22/25 | ✗ | ✓ | — | vendor block + est# |
| chimney (fireplace) | olm | ✓ AZ Fire | ✓ 27,375.00 | ✓ | ✗ | ✓ 2 items | warnings | clean |
| | dots | ✓ AZ Fire | ✓ 27,375.00 | ✓ | ✗ | ✓ + scope line | warnings | adds GREAT ROOM scope row |
| countertops (stone) | olm | ✓ Northman | ✓ 68,403 | ✓ 10/16 | ✓ | ✓ + breakout | **✓ Incl/Excl** | both strong |
| | dots | ✓ Northman | ✓ 68,403 | ✓ 10/16 | ✓ | ✓ | **✓ Incl/Excl** | both strong |
| demo_junk_co (demo) | olm | ✓ Junk Away | ✓ 9,250.00 | ✓ | ✗ | ✓ 1 item | — | clean |
| | dots | ✓ Junk Away | ✓ 9,250.00 | ✓ | ✗ | ✓ + fuller scope | — | richer scope text |
| demojunk (demo) | olm | ✓ | ✓ 650.00 | ✓ | ✗ | ✓ | — | clean |
| | dots | ✓ | ✓ 650.00 | ✓ | ✗ | ✓ | — | clean |
| **doors_gfb (doors)** | olm | ✓ GFB | **✓ 2,972.01** | ✗ | ✗ | ✓ 3 items | — | clean, complete |
| | dots | ✓ GFB | **✗ TRUNCATED** | ✓ 3/31 | ✗ | ~ 3 items, cut off | — | **320-row loop truncated before Total** |
| drywall (drywall) | olm | ✓ Sundance | ✓ 13,589.00 | ✓ | ✓ rich | ✓ ins+dry | **✓ Excl** | both strong |
| | dots | ✓ Sundance | ✓ 13,589.00 | ✓ | ✓ rich | ✓ ins+dry | **✓ Excl** | both strong |
| electric (electrical) | olm | ✓ Inline | ✓ 59,800.00 | ✓ | ✓ | ✓ scope+allow | **✓ Excl(10)** | both strong |
| | dots | ✓ Inline | ✓ 59,800.00 | ✓ | ✓ | ✓ scope+allow | **✓ Excl(14)** | dots lists more exclusions |
| fire_suppr (fire) | olm | ✓ Valley | ✓ 1,485.00 | ✓ | ✓ | qual list | **✓ Excl** | both strong |
| | dots | ✓ Valley | ✓ 1,485.00 | ✓ | ✓ | qual list | **✓ Excl** | both strong |
| fireplace (fireplace) | olm | ✓ AZ Fire | ✓ 26,950.00 | ✓ | ✗ | ✓ 2 items | warnings | clean |
| | dots | ✓ AZ Fire | ✓ 26,950.00 | ✓ | ✗ | ✓ + scope rows | warnings | adds est#, scope rows |
| flooring (flooring) | olm | ~ no co. | ✓ 59,579.42 | ✓ | ✗ | ✓ 13 rows | — | clean table |
| | dots | ~ no co. | ✓ 59,579.42 | ✓ | ✗ | ~ **diverges** | — | richer table but line items differ from olm |
| framing (framing) | olm | ✓ Cornerstone | ✓ 15,960 | ✓ | ✗ | ✓ scope rows | — | clean |
| | dots | ✓ Cornerstone | ✓ 15,960 | ✓ | ✗ | generic: ~ split JSON → **native: ✓ clean rows + Total** | — | generic dumped half the rows as bbox JSON; **native is clean** |
| appliances (spec sheet) | olm | ✓ AZ Appl | — n/a | ✗ | ✗ | spec contents | — | not a priced bid |
| | dots | ✓ AZ Appl | — n/a | ✓ 3/6/26 | ✗ | spec contents | — | richer spec table |

**Total recall: olmOCR 14/14, dots.ocr 13/14** (dots misses `doors_gfb`; unchanged under
the native prompt). dots rows above reflect the **generic** run except where a
**native:** outcome is called out — `cabinets` and `framing` move from JSON-leaked to
clean rich markdown under the native prompt; the `doors_gfb` truncation and `castconcrete`
loop are identical across prompts.

## Qualitative findings

**Line-item tables + quantities + amounts (extraction-critical): olmOCR is safest; dots
is often richer once prompted natively.** olmOCR got every priced total and never lost a
table to runaway generation. dots.ocr under the **native** prompt is frequently *richer*
on line items (full per-room QTY/RATE/AMOUNT on `cabinets` — beating olmOCR there — plus
scope rows on `chimney`/`fireplace`/`demo`), and its prior `cabinets`/`framing` JSON-block
breakage **disappears** under the native prompt. Its one surviving structured-table
failure is the greedy-decode loop: `doors_gfb` still truncates before the total. (The
v1-era JSON-layout-block leakage described as a second degeneration mode was a
**generic-prompt artifact** — see Native-prompt retest — and is retracted.)

**Header metadata + inclusions/exclusions: dots.ocr.** It is consistently thicker on the
header band — it caught dates olmOCR dropped (`cabinets`, `doors`, `castconcrete`),
the `REP / Terms: 50% DN 50% at Delivery` table on `castconcrete`, vendor address/license
blocks (`ceiling_cruz`, `chimney`, `fireplace` est #), and 14 vs 10 exclusions on
`electric`. olmOCR tends to be compact and occasionally drops the vendor company name
entirely (`castconcrete`, `flooring` lose the issuing company). On the two clean
contract docs both already nail Inclusions/Exclusions (`countertops`, `drywall`,
`electric`, `fire_suppr`).

**Is the looping strippable or corrupting? (prompt-independent — holds in both runs.)**
*Structurally* strippable, *but already caused loss on one doc.* The empty rows are
**appended after the real line items inside a single `<tbody>`** — never interleaved with
real data — so a column-agnostic regex (`<tr>(<td>\s*</td>)+</tr>` → delete) cleans
`castconcrete` perfectly and its total survives. **However, on `doors_gfb` the 320-row
loop consumed the generation budget and the output was cut off mid-loop, before the Total
line was ever emitted** — so there is nothing to recover by stripping; the `$2,972.01` is
simply gone. Net: the loop is benign *only when it finishes generating the real content
first*; when it fires before the document's footer, it costs real fields. This is the
**single remaining dots blocker** — a greedy-decode (temp=0.0) repetition fragility on
specific table grids, identical under both prompts; it needs a *decode-time* mitigation
(repetition penalty / `max_tokens` guard / empty-row early-stop), not a prompt change and
not just a post-hoc stripper.

**Number fidelity flag (not adjudicated).** On `flooring` the two models *disagree* on
several line items — dots emits `MIDNIGHT OIL 220 SF @ 41.10 = 9,042.00`, an
`INSTALL RUBBER FLOORING` row, and a `MAPEI ECO 570` row that olmOCR's table lacks,
while olmOCR has `3,633 SF @ 4.30 = 15,621.90`. Both still land the same `$59,579.42`
grand total. Which line-item set is correct cannot be decided without the source PDF;
flag it for the gold-set pass, don't assume either is invented.

## Recommendation (v2 — tradeoff)

1. **olmOCR-7B as the safe default parser.** 14/14 totals, **zero degeneration ever**
   (0 loops, 0 leaks, 0 truncations), clean markdown that downstream extraction reads
   directly. Its only weakness is being occasionally thin on header band — dropping the
   vendor company name (`castconcrete`, `flooring`) and some dates — additive metadata,
   not extraction-critical line items.
2. **dots.ocr (native prompt) is a viable *richer* alternative — gated on a loop
   mitigation.** Once driven with its native prompt it leaks no JSON, scores higher vs
   olmOCR (F1 0.8555, num-F1 0.8219), and is frequently *richer* on both headers
   (dates, REP/Terms `50% DN 50% at Delivery`, vendor blocks, more exclusions) and line
   items (`cabinets` per-room detail + Payment Schedule). Its **only** remaining blocker
   is the 2/15 greedy-decode loop, one instance of which (`doors_gfb`) loses a total. Pair
   it with a decode-time loop guard and it becomes the higher-recall option. The v1
   "don't deploy even with a stripper / JSON-buried" objection is **retracted** —
   that was the generic-prompt confound.
3. **Established finding #1 holds in both runs:** dots.ocr's prior empty-output
   brittleness did **not** reproduce — 0/15 empties, generic *and* native. Real priced
   bids are standard enough that it always emits *something*; the failure mode here is
   over-generation, not silence.

### Follow-ups

1. **Mitigate the greedy-decode table loop** (the key dots blocker): add a repetition
   penalty, a `max_tokens` guard, or an empty-row early-stop, then re-run `doors_gfb` /
   `castconcrete` and confirm the `doors_gfb` total is recovered. This is what stands
   between dots-native and being the higher-recall pipeline parser.
2. **Build the empty-row sanitizer** (`<tr>(<td>\s*</td>)+</tr>` → delete) as a cheap
   post-process for dots output; cleans `castconcrete` losslessly (does *not* recover a
   loop that truncated first — see item 1).
3. **Gold-verify the divergent docs** (`flooring` line items, `castconcrete`/`flooring`
   vendor name) against source PDFs to settle which model's table is right — small set,
   high leverage.
4. **Backfill olmOCR's header gaps**: a cheap second pass (or header-targeted prompt) to
   recover vendor name + date on the ~4 docs where olmOCR went too terse — or just route
   those to dots-native once the loop is mitigated.

*(The native-prompt eval is **done** — run `160438` — and is no longer a follow-up.)*
