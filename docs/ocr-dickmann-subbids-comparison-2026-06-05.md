# OCR Head-to-Head — olmOCR vs dots.ocr on Dickmann Sub-Bids (field coverage)

**Date:** 2026-06-05
**Suite:** `benchmarks/run_ocr_mlx.py` parse-only mode + model-vs-model compare
**Goal:** On *real* vendor sub-bid PDFs, which local VLM better preserves the fields
downstream bid extraction needs — and does dots.ocr's known brittleness reproduce?

## Verdict

**olmOCR wins for the bid pipeline.** It transcribed the correct contract total on
**14/14 priced docs**, never looped, and never leaked model scaffolding. dots.ocr got
**13/14 totals** — it lost `doors_gfb`'s `$2,972.01` because a 320-row empty-`<tr>`
loop ran out the token budget and **truncated the output mid-table, before the Total
line**. So the looping is not just cosmetic noise: on at least one doc it caused real
data loss. dots.ocr does capture *more header metadata* than olmOCR (dates, REP/Terms,
vendor blocks, deposit schedules) and on clean docs its tables are slightly richer, but
it pays for that with **two degeneration modes** — empty-row looping (2 docs, severe)
and **raw JSON bbox-block leakage** (2 docs) — neither of which olmOCR exhibits. The
prior empty-output brittleness did **not** reproduce: both models produced non-empty
output on all 15 docs. Recommendation: **olmOCR as the pipeline parser.** dots.ocr's
extra header capture is not worth its degeneration risk, even with an empty-row stripper,
because stripping does not recover the truncated total and does not touch the JSON leak.

## Setup

- **Models:** `mlx-community/olmOCR-7B-0725-8bit` (run `151127`) and
  `mlx-community/dots.ocr-8bit` (run `153133`), both via mlx-vlm with our
  `ocr_extract` prompt.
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

## Per-doc field coverage

`✓` present & correct · `~` partial/garbled · `✗` absent. **T** = filename Total
present verbatim.

| doc (trade) | model | Vendor | Total (T) | Date | Pay terms | Line items | Incl/Excl | notes |
|---|---|---|---|---|---|---|---|---|
| cabinets (cabinetry) | olm | ✓ | ✓ 120,791.86 | ✗ | ✓ | ✓ clean tables | scope notes | full, clean markdown |
| | dots | ✓ | ✓ 120,791.86 | ✓ 10/16/25 | ✓ | ~ **in JSON blocks** | scope notes | 7 bbox-leak blocks; extraction-hostile |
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
| | dots | ✓ Cornerstone | ✓ 15,960 | ✓ | ✗ | ~ **split JSON** | — | half the rows dumped as bbox JSON |
| appliances (spec sheet) | olm | ✓ AZ Appl | — n/a | ✗ | ✗ | spec contents | — | not a priced bid |
| | dots | ✓ AZ Appl | — n/a | ✓ 3/6/26 | ✗ | spec contents | — | richer spec table |

**Total recall: olmOCR 14/14, dots.ocr 13/14** (dots misses `doors_gfb`).

## Qualitative findings

**Line-item tables + quantities + amounts (extraction-critical): olmOCR.** It got every
priced total and never lost a table to runaway generation. dots.ocr is *competitive on
clean docs* and sometimes richer (more line rows on `flooring`/`cabinets`, scope rows on
`chimney`/`fireplace`), but on the two structured-table docs it degenerates: `doors_gfb`
truncated before the total, and `cabinets`/`framing` shoved the line-item tables inside
raw JSON layout blocks (`[{"bbox":[…],"category":"Table","text":"<table>…"}]`) that a
naive markdown parser will not read.

**Header metadata + inclusions/exclusions: dots.ocr.** It is consistently thicker on the
header band — it caught dates olmOCR dropped (`cabinets`, `doors`, `castconcrete`),
the `REP / Terms: 50% DN 50% at Delivery` table on `castconcrete`, vendor address/license
blocks (`ceiling_cruz`, `chimney`, `fireplace` est #), and 14 vs 10 exclusions on
`electric`. olmOCR tends to be compact and occasionally drops the vendor company name
entirely (`castconcrete`, `flooring` lose the issuing company). On the two clean
contract docs both already nail Inclusions/Exclusions (`countertops`, `drywall`,
`electric`, `fire_suppr`).

**Is the looping strippable or corrupting?** *Structurally* strippable, *but already
caused loss.* The empty rows are **appended after the real line items inside a single
`<tbody>`** — never interleaved with real data — so a column-agnostic regex
(`<tr>(<td>\s*</td>)+</tr>` → delete) cleans `castconcrete` perfectly and its total
survives. **However, on `doors_gfb` the 320-row loop consumed the generation budget and
the output was cut off mid-loop, before the Total line was ever emitted** — so there is
nothing to recover by stripping; the `$2,972.01` is simply gone. Net: the loop is
benign *only when it finishes generating the real content first*; when it fires before
the document's footer, it costs real fields. The **JSON bbox-leakage** (`cabinets`,
`framing`) is a separate, worse problem — it is not noise to strip but the model's
internal layout-detector output leaking in place of markdown; recovering the tables
means parsing nested JSON, and on `framing` the Total line lives inside that JSON.

**Number fidelity flag (not adjudicated).** On `flooring` the two models *disagree* on
several line items — dots emits `MIDNIGHT OIL 220 SF @ 41.10 = 9,042.00`, an
`INSTALL RUBBER FLOORING` row, and a `MAPEI ECO 570` row that olmOCR's table lacks,
while olmOCR has `3,633 SF @ 4.30 = 15,621.90`. Both still land the same `$59,579.42`
grand total. Which line-item set is correct cannot be decided without the source PDF;
flag it for the gold-set pass, don't assume either is invented.

## Recommendation

1. **Adopt olmOCR-7B as the sub-bid pipeline parser.** 14/14 totals, 0 loops, 0 JSON
   leaks, 0 truncations, clean markdown that downstream extraction can read directly.
   Its only real weakness is occasionally dropping the vendor company name and header
   dates — additive metadata, not the extraction-critical line items.
2. **Do not deploy dots.ocr for structured-table bids,** even with an empty-row stripper.
   The stripper handles `castconcrete` but cannot recover `doors_gfb`'s truncated total
   or `cabinets`/`framing`'s JSON-buried tables. Its richer header capture is real but
   not worth two degeneration modes plus a total loss.
3. **Established finding #1 holds:** dots.ocr's prior empty-output brittleness did **not**
   reproduce — 0/15 empties. Real priced bids are standard enough that it always emits
   *something*; the failure mode here is over-generation, not silence.

### Follow-ups

1. **Build the empty-row + JSON-block sanitizer** anyway (`<tr>(<td>\s*</td>)+</tr>`
   delete; unwrap `[{"bbox":…,"text":"…"}]` → its `text`) so dots.ocr stays usable as a
   fallback and so we can A/B its richer headers against olmOCR.
2. **Gold-verify the divergent docs** (`flooring` line items, `castconcrete`/`flooring`
   vendor name) against source PDFs to settle which model's table is right — small set,
   high leverage.
3. **Backfill olmOCR's header gaps**: a cheap second pass (or a header-targeted prompt)
   to recover vendor name + date on the ~4 docs where olmOCR went too terse.
4. **Investigate dots' truncation trigger** — whether raising `max_tokens` lets it finish
   the `doors_gfb` loop and reach the Total (it would still need stripping), or whether
   the loop is unbounded. Informs whether dots is salvageable at all for tables.
